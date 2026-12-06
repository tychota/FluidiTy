// The per-item steps that build the equations of the pressure solve: one equation for each cell that holds liquid or
// gas, and one connection for each open face piece beside such a cell.
//
// Purpose: give each cell place and each face place of BuildPressureEquations one function, so the CPU loop (and later
//   the GPU half) write the same equations, the same connections and find the same first failure.
//
// Idea: a cell has an equation when its centre holds liquid or gas (ComputeHasEquation). The equations are numbered
//   in ascending cell place, so the number of an equation is the count of the equation cells before it. A face piece
//   joins two cells; when it is open (open_area above 0) and touches an equation cell, it is a connection. Its other
//   end is another equation cell, or air: a cell of air, or the grid's edge, which holds no equation. At an air end the
//   pressure is a number given beforehand, the reference pressure of that end, and at an end between two liquids it
//   is the unknown of the other equation. The liquid on the path between two cell centres has one density, the two
//   halves in series, so the path's mass per area is that of the liquid in it. A cell with no particle has density 0,
//   and borrows the density of the lowest-numbered touching liquid cell that has mass.
//   Each equation also has its squeeze allowance (how much the cell's volume answers a pressure), the flow
//   imbalance of the velocities before pressure, and an own weight: the squeeze allowance plus the flow per pressure of
//   its connections. A free solid adds a term to the equations of the cells that push on it, dt (K J) (J^T M J)^-1 (K
//   J)^T: the pushes of a cell give the force and torque the solid feels per pascal, G turns them into a change of the
//   solid's velocity, and the same pushes read it back as a flow.
//   Air end, in order of precedence: the pressure of the tracked gas in the air cell when that cell holds tracked
//   gas, else the pressure of the air pocket the air cell belongs to, else the atmosphere (0 Pa above it, also beyond
//   the grid's edge). The surface tension adds sigma times the curvature of the liquid cell on the other end.
//   Example: a liquid cell of density 1000 kg/m3 and width 0.05 m under an air cell in an enclosed pocket of
//   200 Pa, with a surface curvature of 2 1/m and sigma 0.03 N/m: the connection is a face piece between them; its
//   face density is 1000 kg/m3 and its reference pressure 200 + 0.03 x 2 = 200.06 Pa.
//
// Words:
//   equation cell      a cell of content kLiquid or kGas
//   air end            the end of a connection that has no equation: an air cell or the grid's edge
//   reference pressure the pressure above the atmosphere at an air end, Pa, surface tension included
//   connection         a face piece with open area above 0 that touches an equation cell and is not blocked by a
//                      solid cell at its other end
// Owns:    kPassEquations, kPassConnections, EquationArrays, EquationCall, ComputeHasEquation, CellEquationResult,
//          ComputeCellEquationAt, DensityResult, ComputeDensityOfCell, FindMaterialBoundaryAt, AirPressureResult,
//          ComputeAirPressure, ConnectionResult, EquationEndResult, ComputeEquationOfEnd, PieceEnds, ComputePieceEnds,
//          PieceCheck, CheckPieceValues, ApplyAirEndTerms, ApplyBetweenCellTerms, ComputeConnectionAt,
//          ComputeEquationFailureKey, ComputeConnectionFailureKey, ToEquationItemFailure, ToConnectionItemFailure,
//          kPassBalances, kPassBalanceSums, kPassFreeSolids, kPassPushes, FreeSolidPushSum, ApplyFacePieceToBalances,
//          ComputeFreeSolidPushSums, ReadSixEntry, ComputeFreeSolidTermOfRow, ComputeRowOfProduct,
//          ComputeRightHandSideOfRow, ComputeBalanceFailureKey, ComputeBalanceSumFailureKey,
//          ComputeFreeSolidFailureKey, ComputePushFailureKey,
//          ToFreeSolidItemFailure, ToPushItemFailure, kPassBlobs, ComputeBlobFailureKey, ToBlobItemFailure,
//          ComputeStrongerBlobClass, ComputeStartOfRightHandSide, ApplyConnectionToRightHandSides,
//          ComputeSealedBlobError
// Uses:    FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h), math::IsFinite (base/scalar_math.h), GridTables, FacePieceKind,
//          ComputeCellWidth, ToSizeLevel, FindCellLow, FindCellHigh (grid/grid_tables.h), FindFacePieces
//          (grid/touching_cells.h), the id types (grid/grid_ids.h), ComputeFaceDensity, ComputeConnectionCoefficients
//          (pressure/cell_equation_math.h), CellGeometry, FacePieceGeometry, CellContent (pressure/geometry_types.h),
//          CellEquation, CellConnection, MaterialBoundary, FreeSolidPush, kNoEquation
//          (pressure/pressure_equation_types.h), GuidedInverseMass (pressure/free_solid_guide_math.h), Vec3
//          (base/vec3.h), PressureError, PressureFailure (pressure/pressure_error.h), ToPressureFailureKey,
//          kFailureKeyPassLimit (pressure/pressure_status_record.h)
// Used by: the CPU half of BuildPressureEquations (pressure/pressure_equations_cpu.cc) and the tests of the steps
// Read:    docs/method-paper/fluidity-method.typ <sec-pressure>

#pragma once

#include <cstdint>

#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/touching_cells.h"
#include "fluidity/pressure/cell_equation_math.h"
#include "fluidity/pressure/free_solid_guide_math.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_status_record.h"

namespace fluidity::pressure {

// The passes of the items of BuildPressureEquations, as the failure key names them, in the order the CPU half runs
// them: the equations (cell place), then the connections (face place).
inline constexpr std::uint32_t kPassEquations = 1;
inline constexpr std::uint32_t kPassConnections = 2;
static_assert(kPassEquations < kFailureKeyPassLimit, "a pass number must fit the failure key");
static_assert(kPassConnections < kFailureKeyPassLimit, "a pass number must fit the failure key");
// The passes that follow, in the order the CPU half runs them: the balances (face place: flow imbalance from every
// face piece, own weight from the connections), the check of each cell's sums (cell place: after every piece is
// added), the free solids (solid index: G) and the pushes (push index: the sorted list).
inline constexpr std::uint32_t kPassBalances = 3;
inline constexpr std::uint32_t kPassBalanceSums = 4;
inline constexpr std::uint32_t kPassFreeSolids = 5;
inline constexpr std::uint32_t kPassPushes = 6;
static_assert(
    kPassConnections < kPassBalances && kPassBalances < kPassBalanceSums && kPassBalanceSums < kPassFreeSolids
    && kPassFreeSolids < kPassPushes
);
static_assert(kPassPushes < kFailureKeyPassLimit, "a pass number must fit the failure key");
// The pass of the blobs (blob item: the blob's first cell place: the sealed check, after the pushes).
inline constexpr std::uint32_t kPassBlobs = 7;
static_assert(kPassPushes < kPassBlobs && kPassBlobs < kFailureKeyPassLimit, "a pass number must fit the failure key");

// The pocket index of a cell that is in no air pocket: the value of kNoAirPocket (pressure/air_pockets.h), which
// this shared header cannot include.
inline constexpr std::uint32_t kNoPocketIndex = 0xFFFFFFFFU;

// The push sums of one free solid for one pressure vector: the sum over its pushes, in their sorted order, of
// force_per_pressure and torque_per_pressure times the pressure of the push's cell. 48 bytes.
struct FreeSolidPushSum {
  Vec3 force{};  // N.
  Vec3 torque{};  // N m, about the solid's origin_at_start.
};
static_assert(sizeof(FreeSolidPushSum) == 48, "the CPU and the GPU read one layout of FreeSolidPushSum");

// The arrays of the equations inside the buffers, as plain pointers, and the count of builds. Private to the module:
// PressureEquations::arrays points at the one the buffers keep.
struct EquationArrays {
  CellEquation* cell_equations = nullptr;  // equation_count entries, by equation index.
  CellConnection* connections = nullptr;  // connection_count entries, by ascending face_piece_index.
  std::uint32_t* equation_of_cell = nullptr;  // By cell place: the equation index, or kNoEquation.
  std::uint32_t* first_equation_of_block = nullptr;  // By cell block: the equation index of its first equation cell.
  std::uint32_t equation_count = 0;
  std::uint32_t connection_count = 0;
  // G of each free solid, in the order of EquationInputs::free_solids; free_solid_count entries, built once per build.
  GuidedInverseMass* guided_inverse_masses = nullptr;
  // Room for the push sums of each free solid, written by ComputeFreeSolidPushSums for one pressure vector at a time.
  FreeSolidPushSum* free_solid_push_sums = nullptr;
  std::uint32_t free_solid_count = 0;
  std::uint32_t cell_block_count = 0;  // The cell blocks of the grid: equation_of_cell has 64 of each.
  // The buffers' own build number (PressureArrays::equations_build_number): the equations of a build are valid while it
  // equals their build_number. Set by the build; null before the first build finished.
  const std::uint64_t* build_number_in_buffers = nullptr;
  // Builds that finished on these buffers. A failed build leaves the build number 0 and does not count here, so only
  // a finished build hands out a number, and no two finished builds share one.
  std::uint64_t builds_finished = 0;
};

// Everything the per-item functions read, valid on the processor they run on.
struct EquationCall {
  grid::GridTables tables{};
  std::uint32_t cell_place_count = 0;  // The cell places of the grid: every cell index is below it.
  std::uint32_t equation_count = 0;  // The equations of the call: every equation index is below it.
  const CellGeometry* cells = nullptr;  // By cell place.
  const FacePieceGeometry* face_pieces = nullptr;  // By face place.
  const double* mixture_density = nullptr;  // kg/m3, by cell place. 0: no particle in the cell.
  const double* carried_pressure = nullptr;  // Pa, by cell place.
  const double* bulk_stiffness = nullptr;  // Pa, by cell place; +infinity: cannot be squeezed.
  const double* added_volume_rate = nullptr;  // m3/s, by cell place; null: 0.
  const double* velocity_before_pressure = nullptr;  // m/s along +axis, by face place.
  // By cell place: the equation index of an equation cell, kNoEquation elsewhere. Written by the equation pass, read
  // by the connection pass.
  const std::uint32_t* equation_of_cell = nullptr;
  // By cell place: the index of the air pocket of an air cell or kNoPocketIndex; null: no pockets.
  const std::uint32_t* pocket_of_cell = nullptr;
  const double* pocket_pressure_above_atmosphere = nullptr;  // Pa, by pocket index.
  std::uint32_t pocket_count = 0;
  // By cell place: the pressure of the tracked gas above the atmosphere (Pa), and 1 for a cell that holds tracked gas.
  // Both null: the scene has no gas.
  const double* gas_pressure_above_atmosphere = nullptr;
  const std::uint8_t* holds_tracked_gas = nullptr;
  const MaterialBoundary* material_boundaries = nullptr;  // Sorted by face_piece_index.
  std::uint32_t material_boundary_count = 0;
  double step_duration = 0;  // s, finite and above 0.
  double surface_tension_with_air = 0;  // N/m, finite and not negative.
  double lightest_density = 0;  // kg/m3. The density of a cell that has no particle and no neighbour with mass.
};

// Says whether a cell of this content has an equation: a cell of liquid or gas.
FLUIDITY_CPU_AND_GPU constexpr bool ComputeHasEquation(CellContent content) noexcept {
  return content == CellContent::kLiquid || content == CellContent::kGas;
}

// The equation of one cell as the equation pass writes it, or the error that stopped it.
struct CellEquationResult {
  PressureError error = PressureError::kNone;
  double magnitude = 0;  // The offending value when error is not kNone.
  // cell_index, filled_volume, added_volume_rate, squeeze_allowance, carried_pressure and own_weight (the squeeze
  // allowance alone for now); flow_imbalance_before_pressure is 0 and blob_index is 0.
  CellEquation equation{};
};

// Computes the equation of the cell at `cell_place`: its place, its filled volume (m3), the pressure it carried in
// (Pa), its added volume rate (m3/s; 0 without the array), its squeeze allowance filled_volume / (bulk_stiffness
// step_duration) (m3/(Pa s); exactly 0 for a bulk stiffness of +infinity) and its own weight, which starts as the
// squeeze allowance and grows by the flow_per_pressure of its connections (ApplyFacePieceToBalances). The other fields
// are 0.
// Fails: kInternalFault  the cell place is not below cell_place_count, the cell has no equation, or it is not an
//                        active cell place of the tables (a snapshot that is not a result of FindLiquidSurface)
//        kNotFinite      filled_volume of the cell is not finite; the squeeze allowance is not finite
//        kBadInput       filled_volume is negative; the mixture density is not finite or is below 0; the carried
//                        pressure or the added volume rate is not finite
//        kPressureLawOutOfRange  the bulk stiffness is not above 0 (NaN included)
FLUIDITY_CPU_AND_GPU inline CellEquationResult
ComputeCellEquationAt(const EquationCall& call, std::uint32_t cell_place) noexcept {
  if (cell_place >= call.cell_place_count || !ComputeHasEquation(call.cells[cell_place].content)) {
    return {.error = PressureError::kInternalFault, .magnitude = static_cast<double>(cell_place)};
  }
  // A cell that holds liquid or gas lies in an active cell place.
  if (!grid::ComputeIsActiveCellPlace(call.tables, {.value = cell_place})) {
    return {.error = PressureError::kInternalFault, .magnitude = static_cast<double>(cell_place)};
  }
  const double filled_volume = call.cells[cell_place].filled_volume;
  if (!math::IsFinite(filled_volume)) {
    return {.error = PressureError::kNotFinite, .magnitude = filled_volume};
  }
  if (filled_volume < 0.0) {
    return {.error = PressureError::kBadInput, .magnitude = filled_volume};
  }
  const double mixture_density = call.mixture_density[cell_place];
  if (!math::IsFinite(mixture_density) || mixture_density < 0.0) {
    return {.error = PressureError::kBadInput, .magnitude = mixture_density};
  }
  const double carried_pressure = call.carried_pressure[cell_place];
  if (!math::IsFinite(carried_pressure)) {
    return {.error = PressureError::kBadInput, .magnitude = carried_pressure};
  }
  const double bulk_stiffness = call.bulk_stiffness[cell_place];
  if (!(bulk_stiffness > 0.0)) {
    return {.error = PressureError::kPressureLawOutOfRange, .magnitude = bulk_stiffness};
  }
  const double added_volume_rate = call.added_volume_rate != nullptr ? call.added_volume_rate[cell_place] : 0.0;
  if (!math::IsFinite(added_volume_rate)) {
    return {.error = PressureError::kBadInput, .magnitude = added_volume_rate};
  }
  const double squeeze_allowance = ComputeSqueezeAllowance(filled_volume, bulk_stiffness, call.step_duration);
  if (!math::IsFinite(squeeze_allowance)) {
    return {.error = PressureError::kNotFinite, .magnitude = squeeze_allowance};
  }
  CellEquation equation;
  equation.cell_index = {.value = cell_place};
  equation.filled_volume = filled_volume;
  equation.added_volume_rate = added_volume_rate;
  equation.squeeze_allowance = squeeze_allowance;
  equation.carried_pressure = carried_pressure;
  equation.own_weight = squeeze_allowance;
  return {.equation = equation};
}

// The density of one equation cell, or the error that stopped it.
struct DensityResult {
  PressureError error = PressureError::kNone;
  double magnitude = 0;  // The offending value when error is not kNone.
  double density = 0;  // kg/m3, above 0 when error is kNone.
};

// Computes the density that an equation cell contributes to the liquid on a path (kg/m3): its own mixture density
// when that is above 0. A cell with no particle (density 0) takes the density of the touching kLiquid cell that has
// mass (density above 0) and the lowest cell place, through any face piece with open area above 0; with none, the
// lightest density.
// Requires: the cell at `cell_place` is below cell_place_count and its mixture density is finite and not negative
//   (ComputeCellEquationAt checks it), and so is that of every kLiquid cell.
// Fails: kBadInput  the cell has no particle, no touching cell has mass, and lightest_density is not finite or not
//                   above 0
FLUIDITY_CPU_AND_GPU inline DensityResult
ComputeDensityOfCell(const EquationCall& call, std::uint32_t cell_place) noexcept {
  const double own_density = call.mixture_density[cell_place];
  if (own_density > 0.0) {
    return {.density = own_density};
  }
  const grid::CellFacePieces pieces = grid::FindFacePieces(call.tables, {.value = cell_place});
  std::uint32_t lowest_neighbour = grid::kNoIndex;
  for (int piece = 0; piece < pieces.count; ++piece) {
    const grid::FacePlaceIndex face_place = pieces.faces[piece];
    if (!(call.face_pieces[face_place.value].open_area > 0.0)) {
      continue;
    }
    const std::uint32_t cell_low = grid::FindCellLow(call.tables, face_place).value;
    const std::uint32_t cell_high = grid::FindCellHigh(call.tables, face_place).value;
    const std::uint32_t neighbour = cell_low == cell_place ? cell_high : cell_low;
    const bool is_cell_of_grid = neighbour != grid::kNoIndex && neighbour < call.cell_place_count;
    if (!is_cell_of_grid || neighbour == cell_place) {
      continue;
    }
    const bool has_mass =
        call.cells[neighbour].content == CellContent::kLiquid && call.mixture_density[neighbour] > 0.0;
    if (has_mass && neighbour < lowest_neighbour) {
      lowest_neighbour = neighbour;
    }
  }
  if (lowest_neighbour != grid::kNoIndex) {
    return {.density = call.mixture_density[lowest_neighbour]};
  }
  const bool is_lightest_density_usable = math::IsFinite(call.lightest_density) && call.lightest_density > 0.0;
  if (!is_lightest_density_usable) {
    return {.error = PressureError::kBadInput, .magnitude = call.lightest_density};
  }
  return {.density = call.lightest_density};
}

// Finds the entry of the material boundary at `face_place` in the entries sorted by face_piece_index (binary search),
// or null when the piece is no material boundary.
FLUIDITY_CPU_AND_GPU inline const MaterialBoundary* FindMaterialBoundaryAt(
    const MaterialBoundary* boundaries,
    std::uint32_t boundary_count,
    std::uint32_t face_place
) noexcept {
  std::uint32_t low = 0;
  std::uint32_t high = boundary_count;
  while (low < high) {
    const std::uint32_t middle = low + ((high - low) / 2);
    if (boundaries[middle].face_piece_index.value < face_place) {
      low = middle + 1;
    } else {
      high = middle;
    }
  }
  const bool is_found = low < boundary_count && boundaries[low].face_piece_index.value == face_place;
  return is_found ? &boundaries[low] : nullptr;
}

// The pressure at an air end, or the error that stopped it.
struct AirPressureResult {
  PressureError error = PressureError::kNone;
  double magnitude = 0;  // The offending value when error is not kNone.
  double pressure = 0;  // Pa above the atmosphere, surface tension not included.
};

// Computes the pressure above the atmosphere at an air end (Pa), without surface tension, in this order of precedence:
// the pressure of the tracked gas in the air cell when that cell holds tracked gas; else the pressure of the air
// pocket the air cell belongs to; else 0. `air_cell` is the cell place of the air end, or kNoIndex beyond the grid's
// edge, which gives 0. The liquid cell's own pocket is never read: a liquid surface cell may carry a pocket index.
// Fails: kBadInput  a pocket index that names no pocket (not below pocket_count), or a pressure that is not finite
FLUIDITY_CPU_AND_GPU inline AirPressureResult
ComputeAirPressure(const EquationCall& call, std::uint32_t air_cell) noexcept {
  if (air_cell == grid::kNoIndex) {
    return {};
  }
  double pressure = 0.0;
  const bool does_cell_hold_gas = call.holds_tracked_gas != nullptr && call.holds_tracked_gas[air_cell] != 0;
  if (does_cell_hold_gas) {
    pressure = call.gas_pressure_above_atmosphere[air_cell];
  } else if (call.pocket_of_cell != nullptr && call.pocket_of_cell[air_cell] != kNoPocketIndex) {
    const std::uint32_t pocket = call.pocket_of_cell[air_cell];
    if (pocket >= call.pocket_count) {
      return {.error = PressureError::kBadInput, .magnitude = static_cast<double>(pocket)};
    }
    pressure = call.pocket_pressure_above_atmosphere[pocket];
  }
  if (!math::IsFinite(pressure)) {
    return {.error = PressureError::kBadInput, .magnitude = pressure};
  }
  return {.pressure = pressure};
}

// The connection of one face piece as the connection pass writes it, or the error that stopped it.
struct ConnectionResult {
  PressureError error = PressureError::kNone;
  double magnitude = 0;  // The offending value when error is not kNone.
  bool is_connection = false;  // false: the piece is no connection, and `connection` is not set.
  CellConnection connection{};
};

// The equation of one end of a face piece, or the error that stopped it.
struct EquationEndResult {
  PressureError error = PressureError::kNone;
  std::uint32_t equation_index = kNoEquation;  // kNoEquation: the end is not an equation cell.
};

// Reads the equation of the cell at `cell_place` (kNoIndex: beyond the grid's edge, no equation). A cell that has an
// equation by its content has an equation index below equation_count, and every other cell has kNoEquation.
// Fails: kInternalFault  the equation index disagrees with the content, or is not below equation_count
FLUIDITY_CPU_AND_GPU inline EquationEndResult
ComputeEquationOfEnd(const EquationCall& call, std::uint32_t cell_place) noexcept {
  if (cell_place == grid::kNoIndex) {
    return {};
  }
  const std::uint32_t equation_index = call.equation_of_cell[cell_place];
  const bool has_equation = ComputeHasEquation(call.cells[cell_place].content);
  const bool is_numbered = equation_index != kNoEquation;
  if (has_equation != is_numbered || (is_numbered && equation_index >= call.equation_count)) {
    return {.error = PressureError::kInternalFault, .equation_index = equation_index};
  }
  return {.equation_index = equation_index};
}

// The two cells of a face piece and their equations, or the error that stopped it.
struct PieceEnds {
  PressureError error = PressureError::kNone;
  double magnitude = 0;  // The offending value when error is not kNone.
  std::uint32_t cell_low = grid::kNoIndex;  // kNoIndex: the grid's edge.
  std::uint32_t cell_high = grid::kNoIndex;
  std::uint32_t equation_low = kNoEquation;
  std::uint32_t equation_high = kNoEquation;
};

// Finds the two cells of the face piece at `face_place` (a piece of kind kNotAPiece has none: both kNoIndex) and the
// equation of each.
// Fails: kBadInput      a piece of kind kOutsidePiece (the grid is a grid piece, which this call does not take)
//        kInternalFault  ends that disagree with the piece's kind, a cell place that is not below cell_place_count, or
//                        an equation index that disagrees with the cell's content
FLUIDITY_CPU_AND_GPU inline PieceEnds ComputePieceEnds(const EquationCall& call, std::uint32_t face_place) noexcept {
  const grid::FacePieceKind kind = call.tables.face_piece_kinds[face_place];
  if (kind == grid::FacePieceKind::kNotAPiece) {
    return {};
  }
  if (kind == grid::FacePieceKind::kOutsidePiece) {
    return {.error = PressureError::kBadInput, .magnitude = static_cast<double>(face_place)};
  }
  const grid::FacePlaceIndex face = {.value = face_place};
  PieceEnds ends;
  ends.cell_low = grid::FindCellLow(call.tables, face).value;
  ends.cell_high = grid::FindCellHigh(call.tables, face).value;
  const bool has_low_cell = ends.cell_low != grid::kNoIndex;
  const bool has_high_cell = ends.cell_high != grid::kNoIndex;
  const bool are_ends_of_kind = (kind == grid::FacePieceKind::kBetweenCells && has_low_cell && has_high_cell)
      || (kind == grid::FacePieceKind::kGridEdgeLow && !has_low_cell && has_high_cell)
      || (kind == grid::FacePieceKind::kGridEdgeHigh && has_low_cell && !has_high_cell);
  const bool is_low_in_grid = !has_low_cell || ends.cell_low < call.cell_place_count;
  const bool is_high_in_grid = !has_high_cell || ends.cell_high < call.cell_place_count;
  if (!are_ends_of_kind || !is_low_in_grid || !is_high_in_grid) {
    return {.error = PressureError::kInternalFault, .magnitude = static_cast<double>(face_place)};
  }
  const EquationEndResult low_end = ComputeEquationOfEnd(call, ends.cell_low);
  const EquationEndResult high_end = ComputeEquationOfEnd(call, ends.cell_high);
  if (low_end.error != PressureError::kNone || high_end.error != PressureError::kNone) {
    return {.error = PressureError::kInternalFault, .magnitude = static_cast<double>(face_place)};
  }
  ends.equation_low = low_end.equation_index;
  ends.equation_high = high_end.equation_index;
  return ends;
}

// The error of a check of one piece's values, or kNone.
struct PieceCheck {
  PressureError error = PressureError::kNone;
  double magnitude = 0;
};

// Checks the values a connection copies from the piece at `face_place`: the open area (not negative), the pressure
// distance (above 0), the solid volume rate and the velocity before pressure; each must be finite.
// Fails: kNotFinite  open_area, pressure_distance or solid_volume_rate is not finite
//        kBadInput   open_area is negative, pressure_distance is not above 0, or the velocity is not finite
FLUIDITY_CPU_AND_GPU inline PieceCheck CheckPieceValues(const EquationCall& call, std::uint32_t face_place) noexcept {
  const FacePieceGeometry piece = call.face_pieces[face_place];
  if (!math::IsFinite(piece.open_area)) {
    return {.error = PressureError::kNotFinite, .magnitude = piece.open_area};
  }
  if (!math::IsFinite(piece.pressure_distance)) {
    return {.error = PressureError::kNotFinite, .magnitude = piece.pressure_distance};
  }
  if (!math::IsFinite(piece.solid_volume_rate)) {
    return {.error = PressureError::kNotFinite, .magnitude = piece.solid_volume_rate};
  }
  if (piece.open_area < 0.0) {
    return {.error = PressureError::kBadInput, .magnitude = piece.open_area};
  }
  if (!(piece.pressure_distance > 0.0)) {
    return {.error = PressureError::kBadInput, .magnitude = piece.pressure_distance};
  }
  const double velocity_before_pressure = call.velocity_before_pressure[face_place];
  if (!math::IsFinite(velocity_before_pressure)) {
    return {.error = PressureError::kBadInput, .magnitude = velocity_before_pressure};
  }
  return {};
}

// Fills the face density and the reference pressure of a connection between an equation cell and an air end: the
// liquid cell's density alone, no jump, and ComputeAirPressure plus sigma_with_air x the liquid cell's curvature.
// clang-tidy: the liquid cell and the air end are two cell places, in that order.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline PieceCheck ApplyAirEndTerms(
    const EquationCall& call,
    std::uint32_t liquid_cell,
    std::uint32_t air_cell,
    CellConnection* connection
) noexcept {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  const DensityResult liquid_density = ComputeDensityOfCell(call, liquid_cell);
  if (liquid_density.error != PressureError::kNone) {
    return {.error = liquid_density.error, .magnitude = liquid_density.magnitude};
  }
  const AirPressureResult air_pressure = ComputeAirPressure(call, air_cell);
  if (air_pressure.error != PressureError::kNone) {
    return {.error = air_pressure.error, .magnitude = air_pressure.magnitude};
  }
  const double surface_curvature = call.cells[liquid_cell].surface_curvature;
  if (!math::IsFinite(surface_curvature)) {
    return {.error = PressureError::kNotFinite, .magnitude = surface_curvature};
  }
  connection->face_density = liquid_density.density;
  connection->reference_pressure = air_pressure.pressure + (call.surface_tension_with_air * surface_curvature);
  return {};
}

// Fills the face density and the pressure jump of a connection between two equation cells: the two halves in series,
// the half width of each cell as its part of the pressure distance, or, at a material boundary (`boundary` not null),
// low_share and 1 - low_share of it with the jump - sigma x curvature.
FLUIDITY_CPU_AND_GPU inline PieceCheck ApplyBetweenCellTerms(
    const EquationCall& call,
    const PieceEnds& ends,
    const MaterialBoundary* boundary,
    CellConnection* connection
) noexcept {
  const DensityResult low_density = ComputeDensityOfCell(call, ends.cell_low);
  const DensityResult high_density = ComputeDensityOfCell(call, ends.cell_high);
  if (low_density.error != PressureError::kNone || high_density.error != PressureError::kNone) {
    const DensityResult& failed = low_density.error != PressureError::kNone ? low_density : high_density;
    return {.error = failed.error, .magnitude = failed.magnitude};
  }
  const double pressure_distance = call.face_pieces[connection->face_piece_index.value].pressure_distance;
  double distance_in_low_cell = 0.0;
  double distance_in_high_cell = 0.0;
  if (boundary != nullptr) {
    const bool is_share_valid =
        math::IsFinite(boundary->low_share) && boundary->low_share >= 0.0 && boundary->low_share <= 1.0;
    const bool is_tension_valid = math::IsFinite(boundary->surface_tension) && boundary->surface_tension >= 0.0
        && math::IsFinite(boundary->surface_curvature);
    if (!is_share_valid || !is_tension_valid) {
      return {.error = PressureError::kBadInput, .magnitude = boundary->low_share};
    }
    distance_in_low_cell = boundary->low_share * pressure_distance;
    distance_in_high_cell = (1.0 - boundary->low_share) * pressure_distance;
    connection->pressure_jump = 0.0 - (boundary->surface_tension * boundary->surface_curvature);
  } else {
    const grid::CellBlockIndex low_block = grid::ToCellBlockIndex(grid::CellPlaceIndex{.value = ends.cell_low});
    const grid::CellBlockIndex high_block = grid::ToCellBlockIndex(grid::CellPlaceIndex{.value = ends.cell_high});
    distance_in_low_cell = grid::ComputeCellWidth(call.tables.frame, grid::ToSizeLevel(call.tables, low_block)) / 2.0;
    distance_in_high_cell = grid::ComputeCellWidth(call.tables.frame, grid::ToSizeLevel(call.tables, high_block)) / 2.0;
  }
  connection->face_density =
      ComputeFaceDensity(low_density.density, distance_in_low_cell, high_density.density, distance_in_high_cell);
  return {};
}

// Computes the connection of the face piece at `face_place`, if the piece is one.
//
// Method: the two cells of the piece (FindCellLow, FindCellHigh; none beyond the grid's edge) and their equations.
//   The piece is no connection when it is no face piece, when neither end has an equation, when its open area is 0, or
//   when the end without an equation is a solid cell (the flow there is the solid's: ApplyFacePieceToBalances reads
//   it as solid_volume_rate). Between two equation cells the face density is that of the two halves in series, the half
//   width of each cell as its part of the pressure distance, or, at a material boundary, low_share and 1 - low_share
//   of the pressure distance, and the pressure jump is - sigma x curvature of the boundary. At an air end the face
//   density is the liquid cell's alone, there is no jump, and the reference pressure is ComputeAirPressure plus
//   sigma_with_air x the surface curvature of the liquid cell, so the surface tension is counted once.
// Units: m2, kg/m3, (m/s)/Pa, m3/(Pa s), Pa, m3/s, m/s as the fields of CellConnection say.
// Requires: `face_place` is below the face places of the grid; the arrays of `call` hold every place they are read at.
// Fails: kInternalFault  the ends of the piece disagree with its kind, a cell place that is not below cell_place_count,
//                        or an equation index that disagrees with the cell's content
//        kNotFinite      open_area, pressure_distance, solid_volume_rate or the surface curvature of a piece that is a
//                        connection is not finite; the face density or a coefficient is not finite
//        kBadInput       a piece of kind kOutsidePiece; open_area is negative; pressure_distance is not above 0; the
//                        velocity before pressure is not finite; a material boundary at a piece that is not a
//                        connection between two equation cells (checked first, before any piece that is no connection
//                        returns), or one whose low_share is not in 0..1, or whose surface tension is negative or any
//                        value is not finite; the failures of ComputeDensityOfCell and ComputeAirPressure
FLUIDITY_CPU_AND_GPU inline ConnectionResult
ComputeConnectionAt(const EquationCall& call, std::uint32_t face_place) noexcept {
  const PieceEnds ends = ComputePieceEnds(call, face_place);
  if (ends.error != PressureError::kNone) {
    return {.error = ends.error, .magnitude = ends.magnitude};
  }
  const bool has_low_equation = ends.equation_low != kNoEquation;
  const bool has_high_equation = ends.equation_high != kNoEquation;
  const bool is_between_equations = has_low_equation && has_high_equation;
  // A material boundary belongs on a connection between two equation cells, so it is looked up before any piece that
  // is no connection returns: a misplaced boundary fails at its own piece, with that piece's failure key.
  const MaterialBoundary* boundary =
      FindMaterialBoundaryAt(call.material_boundaries, call.material_boundary_count, face_place);
  const bool is_boundary_misplaced =
      boundary != nullptr && (!is_between_equations || call.face_pieces[face_place].open_area == 0.0);
  if (is_boundary_misplaced) {
    return {.error = PressureError::kBadInput, .magnitude = static_cast<double>(face_place)};
  }
  if (!has_low_equation && !has_high_equation) {
    return {};
  }
  // The liquid cell of an air end is the one with an equation; the air end is the other, a cell or the grid's edge.
  const std::uint32_t liquid_cell = has_low_equation ? ends.cell_low : ends.cell_high;
  const std::uint32_t air_cell = has_low_equation ? ends.cell_high : ends.cell_low;
  const bool is_air_end_solid =
      !is_between_equations && air_cell != grid::kNoIndex && call.cells[air_cell].content == CellContent::kSolid;
  if (is_air_end_solid || call.face_pieces[face_place].open_area == 0.0) {
    return {};
  }
  const PieceCheck checked = CheckPieceValues(call, face_place);
  if (checked.error != PressureError::kNone) {
    return {.error = checked.error, .magnitude = checked.magnitude};
  }
  const FacePieceGeometry piece = call.face_pieces[face_place];

  CellConnection connection;
  connection.face_piece_index = {.value = face_place};
  connection.equation_low = ends.equation_low;
  connection.equation_high = ends.equation_high;
  connection.open_area = piece.open_area;
  connection.solid_volume_rate = piece.solid_volume_rate;
  connection.velocity_before_pressure = call.velocity_before_pressure[face_place];
  const PieceCheck terms = is_between_equations ? ApplyBetweenCellTerms(call, ends, boundary, &connection)
                                                : ApplyAirEndTerms(call, liquid_cell, air_cell, &connection);
  if (terms.error != PressureError::kNone) {
    return {.error = terms.error, .magnitude = terms.magnitude};
  }
  if (!math::IsFinite(connection.face_density) || !(connection.face_density > 0.0)) {
    return {.error = PressureError::kNotFinite, .magnitude = connection.face_density};
  }
  const ConnectionCoefficients coefficients = ComputeConnectionCoefficients(
      connection.open_area,
      connection.face_density,
      piece.pressure_distance,
      call.step_duration
  );
  if (!math::IsFinite(coefficients.velocity_per_pressure) || !math::IsFinite(coefficients.flow_per_pressure)) {
    return {.error = PressureError::kNotFinite, .magnitude = coefficients.flow_per_pressure};
  }
  connection.velocity_per_pressure = coefficients.velocity_per_pressure;
  connection.flow_per_pressure = coefficients.flow_per_pressure;
  return {.is_connection = true, .connection = connection};
}

// Adds the face piece at `face_place` to the balances of the equations at its ends. Called for every face place in
// ascending order, so each equation sums its pieces in that order:
//   flow_imbalance_before_pressure = - sum of s (open_area velocity_before_pressure + solid_volume_rate)
// over every face piece of the cell, with s = +1 at the low cell and -1 at the high cell: m3/s, inflow minus outflow.
// A piece that is no connection counts too: a piece a solid covers has open_area 0 and brings its solid_volume_rate,
// and the piece to a solid cell brings the flow of the solid. A piece with no equation end, or of kind kNotAPiece, adds
// nothing and its values are not read. `connection` is the piece's connection, or null when it is none: only a
// connection adds its flow_per_pressure to the own weight of each end, so own_weight is the squeeze allowance plus
// those weights in ascending face_piece_index.
// Fails: kNotFinite  open_area or solid_volume_rate of a piece with an equation end is not finite (magnitude the value)
//        kBadInput   the velocity before pressure of such a piece is not finite (it is an input), or its open_area is
//                    negative, as on a connection
//        kInternalFault  the ends of the piece disagree with its kind or an equation (the failures of
//                    ComputePieceEnds)
FLUIDITY_CPU_AND_GPU inline PieceCheck ApplyFacePieceToBalances(
    const EquationCall& call,
    std::uint32_t face_place,
    const CellConnection* connection,
    CellEquation* equations
) noexcept {
  const PieceEnds ends = ComputePieceEnds(call, face_place);
  if (ends.error != PressureError::kNone) {
    return {.error = ends.error, .magnitude = ends.magnitude};
  }
  const bool has_low_equation = ends.equation_low != kNoEquation;
  const bool has_high_equation = ends.equation_high != kNoEquation;
  if (!has_low_equation && !has_high_equation) {
    return {};
  }
  const FacePieceGeometry piece = call.face_pieces[face_place];
  const double velocity_before_pressure = call.velocity_before_pressure[face_place];
  if (!math::IsFinite(piece.open_area)) {
    return {.error = PressureError::kNotFinite, .magnitude = piece.open_area};
  }
  if (!math::IsFinite(piece.solid_volume_rate)) {
    return {.error = PressureError::kNotFinite, .magnitude = piece.solid_volume_rate};
  }
  if (!math::IsFinite(velocity_before_pressure)) {
    return {.error = PressureError::kBadInput, .magnitude = velocity_before_pressure};
  }
  if (piece.open_area < 0.0) {
    return {.error = PressureError::kBadInput, .magnitude = piece.open_area};
  }
  const double flow = (piece.open_area * velocity_before_pressure) + piece.solid_volume_rate;
  if (has_low_equation) {
    CellEquation& low = equations[ends.equation_low];
    low.flow_imbalance_before_pressure = low.flow_imbalance_before_pressure - flow;
    if (connection != nullptr) {
      low.own_weight = low.own_weight + connection->flow_per_pressure;
    }
  }
  if (has_high_equation) {
    CellEquation& high = equations[ends.equation_high];
    high.flow_imbalance_before_pressure = high.flow_imbalance_before_pressure + flow;
    if (connection != nullptr) {
      high.own_weight = high.own_weight + connection->flow_per_pressure;
    }
  }
  return {};
}

// Writes the push sums of every free solid for the pressure vector `pressures` (Pa, by equation index): for solid s,
// force = sum over its pushes of force_per_pressure x p and torque likewise, the pushes taken in their sorted order, so
// the sums are the same bits on every call. `pushes` is sorted by solid_index, then equation_index, every solid_index
// is below free_solid_count and every equation_index below the length of `pressures`.
// Units: N and N m (N/Pa times Pa).
// clang-tidy: the number of pushes and the number of free solids are two counts, in that order.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline void ComputeFreeSolidPushSums(
    const FreeSolidPush* pushes,
    std::uint32_t push_count,
    std::uint32_t free_solid_count,
    const double* pressures,
    FreeSolidPushSum* sums
) noexcept {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  for (std::uint32_t solid = 0; solid < free_solid_count; ++solid) {
    sums[solid] = FreeSolidPushSum{};
  }
  for (std::uint32_t push = 0; push < push_count; ++push) {
    const double pressure = pressures[pushes[push].equation_index];
    FreeSolidPushSum& sum = sums[pushes[push].solid_index];
    sum.force = sum.force + (pushes[push].force_per_pressure * pressure);
    sum.torque = sum.torque + (pushes[push].torque_per_pressure * pressure);
  }
}

// Reads entry `index` (0..5) of a 6-vector given as its linear part (entries 0..2) and angular part (entries 3..5).
FLUIDITY_CPU_AND_GPU constexpr double ReadSixEntry(Vec3 linear, Vec3 angular, int index) noexcept {
  switch (index) {
    case 0:
      return linear.x;
    case 1:
      return linear.y;
    case 2:
      return linear.z;
    case 3:
      return angular.x;
    case 4:
      return angular.y;
    default:
      return angular.z;
  }
}

// Computes the free-solid term of the row of the equation `equation_index` (m3/s): the sum over the pushes on that
// equation, in their sorted order, of step_duration x (push^T G P), with push = (force_per_pressure,
// torque_per_pressure) as 6 numbers (V then Omega), G the solid's inverse mass and P its push sums
// (ComputeFreeSolidPushSums). G P is the change of the solid's velocity per second (m/s2 then rad/s2); push . G P is a
// rate of flow per second (m3/s2), and only its product with step_duration is the flow (m3/s) that push's cell gains
// from it. Each 6-term sum runs in ascending index, with no contraction. Without a push on the equation the term is 0.
// The result is not checked for overflow: the solve that calls it must check it is finite (kNotFinite, with the
// cell of the equation).
// clang-tidy: the step duration (s) and the equation index follow the order of the formula and of the calls.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline double ComputeFreeSolidTermOfRow(
    const FreeSolidPush* pushes,
    std::uint32_t push_count,
    const GuidedInverseMass* inverse_masses,
    const FreeSolidPushSum* sums,
    double step_duration,
    std::uint32_t equation_index
) noexcept {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  double term = 0.0;
  for (std::uint32_t push = 0; push < push_count; ++push) {
    if (pushes[push].equation_index != equation_index) {
      continue;
    }
    const GuidedInverseMass& inverse_mass = inverse_masses[pushes[push].solid_index];
    const FreeSolidPushSum& sum = sums[pushes[push].solid_index];
    double push_response = 0.0;
    for (int row = 0; row < 6; ++row) {
      double velocity_change_per_second = 0.0;
      for (int column = 0; column < 6; ++column) {
        const double sum_entry = ReadSixEntry(sum.force, sum.torque, column);
        velocity_change_per_second = velocity_change_per_second + (inverse_mass.values[row][column] * sum_entry);
      }
      const double push_entry = ReadSixEntry(pushes[push].force_per_pressure, pushes[push].torque_per_pressure, row);
      push_response = push_response + (push_entry * velocity_change_per_second);
    }
    term = term + (step_duration * push_response);
  }
  return term;
}

// Computes the left-hand side of the equation `equation_index` for the pressure vector `pressures` (Pa, by equation
// index), without the free-solid term, which the caller gives as `free_solid_term` (m3/s, ComputeFreeSolidTermOfRow):
//   squeeze_allowance p + sum over the cell's connections, by ascending face_piece_index, of flow_per_pressure (p -
//   p_other) + free_solid_term, added in that order,
// with p_other the pressure of the other equation, or 0 at an air end: the operator is linear, and the reference
// pressure of an air end is in the right-hand side (ComputeRightHandSideOfRow). Reads every connection, so a loop over
// the equations costs equation_count x connection_count: this is the reference form, not the one of the solve.
// Units: m3/s. The result is not checked for overflow: the solve must check it is finite (kNotFinite, with the cell).
FLUIDITY_CPU_AND_GPU inline double ComputeRowOfProduct(
    const EquationArrays& arrays,
    std::uint32_t equation_index,
    const double* pressures,
    double free_solid_term
) noexcept {
  const double own_pressure = pressures[equation_index];
  double row = arrays.cell_equations[equation_index].squeeze_allowance * own_pressure;
  for (std::uint32_t index = 0; index < arrays.connection_count; ++index) {
    const CellConnection& connection = arrays.connections[index];
    const bool is_low = connection.equation_low == equation_index;
    const bool is_high = connection.equation_high == equation_index;
    if (!is_low && !is_high) {
      continue;
    }
    const std::uint32_t other = is_low ? connection.equation_high : connection.equation_low;
    const double other_pressure = other == kNoEquation ? 0.0 : pressures[other];
    row = row + (connection.flow_per_pressure * (own_pressure - other_pressure));
  }
  return row + free_solid_term;
}

// Computes the right-hand side of the equation `equation_index` (m3/s), in the design's order:
//   added_volume_rate + flow_imbalance_before_pressure + squeeze_allowance carried_pressure, then for each connection
//   of the cell by ascending face_piece_index - s flow_per_pressure pressure_jump, and at an air end
//   + flow_per_pressure reference_pressure.
// s = +1 at the low cell of a piece and -1 at the high cell. The free-solid term is not here: its motion before
// pressure is in solid_volume_rate (and the joint solve's own right-hand side).
// The build does not compute this value, so it does not check it: a product that overflows (squeeze_allowance times
// carried_pressure, flow_per_pressure times reference_pressure or pressure_jump) gives a right-hand side that is not
// finite, and the solve that calls this must check it is finite (kNotFinite, with the cell of the equation).
FLUIDITY_CPU_AND_GPU inline double
ComputeRightHandSideOfRow(const EquationArrays& arrays, std::uint32_t equation_index) noexcept {
  const CellEquation& equation = arrays.cell_equations[equation_index];
  double rhs = equation.added_volume_rate + equation.flow_imbalance_before_pressure;
  rhs = rhs + (equation.squeeze_allowance * equation.carried_pressure);
  for (std::uint32_t index = 0; index < arrays.connection_count; ++index) {
    const CellConnection& connection = arrays.connections[index];
    const bool is_low = connection.equation_low == equation_index;
    const bool is_high = connection.equation_high == equation_index;
    if (!is_low && !is_high) {
      continue;
    }
    const double side = is_low ? 1.0 : -1.0;
    rhs = rhs - (side * connection.flow_per_pressure * connection.pressure_jump);
    const std::uint32_t other = is_low ? connection.equation_high : connection.equation_low;
    if (other == kNoEquation) {
      rhs = rhs + (connection.flow_per_pressure * connection.reference_pressure);
    }
  }
  return rhs;
}

// The order of BlobClass is the order of strength: the smaller value is the stronger class.
static_assert(
    BlobClass::kHasReferencePressure < BlobClass::kCanBeSqueezed && BlobClass::kCanBeSqueezed < BlobClass::kSealed
);

// Gives the class with more to say about a blob's pressure: kHasReferencePressure over kCanBeSqueezed over kSealed. A
// blob takes the strongest class offered by its connections and cells.
FLUIDITY_CPU_AND_GPU constexpr BlobClass ComputeStrongerBlobClass(BlobClass first, BlobClass second) noexcept {
  return static_cast<std::uint8_t>(first) <= static_cast<std::uint8_t>(second) ? first : second;
}

// Starts the right-hand side of the equation of `equation` (m3/s): added_volume_rate + flow_imbalance_before_pressure +
// squeeze_allowance carried_pressure, added in that order, as ComputeRightHandSideOfRow starts it.
// The result is not checked for overflow: the caller checks it is finite.
FLUIDITY_CPU_AND_GPU constexpr double ComputeStartOfRightHandSide(const CellEquation& equation) noexcept {
  double rhs = equation.added_volume_rate + equation.flow_imbalance_before_pressure;
  rhs = rhs + (equation.squeeze_allowance * equation.carried_pressure);
  return rhs;
}

// Adds the terms of one connection to the right-hand sides (m3/s, by equation index) of its ends: at an equation end,
// - s flow_per_pressure pressure_jump with s = +1 at the low end and -1 at the high end, and at an air end the
// equation cell's + flow_per_pressure reference_pressure. A caller that visits the connections in ascending
// face_piece_index adds the terms to each right-hand side in the order of ComputeRightHandSideOfRow, so the result is
// the same bits, in one pass over the connections and not one pass for each equation.
// Requires: rhs holds an entry for each equation end of the connection (the ends are equation indexes or kNoEquation).
FLUIDITY_CPU_AND_GPU inline void
ApplyConnectionToRightHandSides(const CellConnection& connection, double* rhs) noexcept {
  if (connection.equation_low != kNoEquation) {
    const double side = 1.0;
    rhs[connection.equation_low] =
        rhs[connection.equation_low] - (side * connection.flow_per_pressure * connection.pressure_jump);
    if (connection.equation_high == kNoEquation) {
      rhs[connection.equation_low] =
          rhs[connection.equation_low] + (connection.flow_per_pressure * connection.reference_pressure);
    }
  }
  if (connection.equation_high != kNoEquation) {
    const double side = -1.0;
    rhs[connection.equation_high] =
        rhs[connection.equation_high] - (side * connection.flow_per_pressure * connection.pressure_jump);
    if (connection.equation_low == kNoEquation) {
      rhs[connection.equation_high] =
          rhs[connection.equation_high] + (connection.flow_per_pressure * connection.reference_pressure);
    }
  }
}

// The sealed check of one blob (design step 16): kNotFinite when the blob's incompatible_volume_rate is not finite;
// kSealedBlobVolumeMismatch when |incompatible_volume_rate| is above max_volume_error_rate filled_volume (the limit,
// m3/s); else kNone. For a kSealed blob; the other classes report a rate of 0 and always pass.
FLUIDITY_CPU_AND_GPU inline PressureError
ComputeSealedBlobError(const PressureBlob& blob, double max_volume_error_rate) noexcept {
  const double rate = blob.incompatible_volume_rate;
  if (!math::IsFinite(rate)) {
    return PressureError::kNotFinite;
  }
  const double limit = max_volume_error_rate * blob.filled_volume;
  const double magnitude = rate < 0.0 ? -rate : rate;
  return magnitude > limit ? PressureError::kSealedBlobVolumeMismatch : PressureError::kNone;
}

// The failure key of the equation of the cell at `cell_place` (pass kPassEquations).
FLUIDITY_CPU_AND_GPU constexpr std::uint64_t ComputeEquationFailureKey(std::uint64_t cell_place) noexcept {
  return ToPressureFailureKey(kPassEquations, cell_place, 0, 1);
}

// The failure key of the connection of the face piece at `face_place` (pass kPassConnections).
FLUIDITY_CPU_AND_GPU constexpr std::uint64_t ComputeConnectionFailureKey(std::uint64_t face_place) noexcept {
  return ToPressureFailureKey(kPassConnections, face_place, 0, 1);
}

// The failure key of the balances of the face piece at `face_place` (pass kPassBalances).
FLUIDITY_CPU_AND_GPU constexpr std::uint64_t ComputeBalanceFailureKey(std::uint64_t face_place) noexcept {
  return ToPressureFailureKey(kPassBalances, face_place, 0, 1);
}

// The failure key of the sums of the cell at `cell_place` (pass kPassBalanceSums): after the key of every face piece.
FLUIDITY_CPU_AND_GPU constexpr std::uint64_t ComputeBalanceSumFailureKey(std::uint64_t cell_place) noexcept {
  return ToPressureFailureKey(kPassBalanceSums, cell_place, 0, 1);
}

// The failure key of the free solid `solid_index` (pass kPassFreeSolids).
FLUIDITY_CPU_AND_GPU constexpr std::uint64_t ComputeFreeSolidFailureKey(std::uint64_t solid_index) noexcept {
  return ToPressureFailureKey(kPassFreeSolids, solid_index, 0, 1);
}

// The failure key of the push `push_index` of the sorted list (pass kPassPushes).
FLUIDITY_CPU_AND_GPU constexpr std::uint64_t ComputePushFailureKey(std::uint64_t push_index) noexcept {
  return ToPressureFailureKey(kPassPushes, push_index, 0, 1);
}

// The failure key of the blob whose first cell is the cell place `first_cell_place` (pass kPassBlobs): the lower blob
// has the lower key, so the lower blob's failure is the one reported.
FLUIDITY_CPU_AND_GPU constexpr std::uint64_t ComputeBlobFailureKey(std::uint64_t first_cell_place) noexcept {
  return ToPressureFailureKey(kPassBlobs, first_cell_place, 0, 1);
}

// The failure of the blob whose first cell is `first_cell_place` whose check returned `error`: cell_index is that
// place, magnitude the blob's incompatible_volume_rate (m3/s, signed) and limit max_volume_error_rate x filled_volume
// (m3/s). Requires: error is not kNone.
FLUIDITY_CPU_AND_GPU constexpr PressureFailure
ToBlobItemFailure(PressureError error, double magnitude, double limit, std::uint32_t first_cell_place) noexcept {
  return {.error = error, .cell_index = {.value = first_cell_place}, .magnitude = magnitude, .limit = limit};
}

// The failure of the free solid `solid_index` whose step returned `error`. A PressureFailure has no field for a solid,
// so the index is the magnitude. Requires: error is not kNone.
FLUIDITY_CPU_AND_GPU constexpr PressureFailure
ToFreeSolidItemFailure(PressureError error, std::uint32_t solid_index) noexcept {
  return {.error = error, .magnitude = static_cast<double>(solid_index)};
}

// The failure of the push `push_index` of the sorted list whose step returned `error`; the index is the magnitude, as
// for a free solid. Requires: error is not kNone.
FLUIDITY_CPU_AND_GPU constexpr PressureFailure
ToPushItemFailure(PressureError error, std::uint32_t push_index) noexcept {
  return {.error = error, .magnitude = static_cast<double>(push_index)};
}

// The failure of the equation at `cell_place` whose step returned `error`: cell_index is the place, magnitude the
// value. Requires: error is not kNone.
FLUIDITY_CPU_AND_GPU constexpr PressureFailure
ToEquationItemFailure(PressureError error, double magnitude, std::uint32_t cell_place) noexcept {
  return {.error = error, .cell_index = {.value = cell_place}, .magnitude = magnitude};
}

// The failure of the connection at `face_place` whose step returned `error`: face_piece_index is the place, magnitude
// the value.
// Requires: error is not kNone.
FLUIDITY_CPU_AND_GPU constexpr PressureFailure
ToConnectionItemFailure(PressureError error, double magnitude, std::uint32_t face_place) noexcept {
  return {.error = error, .face_piece_index = {.value = face_place}, .magnitude = magnitude};
}

}  // namespace fluidity::pressure
