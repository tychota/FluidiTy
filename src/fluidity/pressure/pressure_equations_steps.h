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
//   Air end, in order of precedence: the sealed gas blob the air cell belongs to (its gas pressure above the
//   background; the blob's own pressure is one more unknown, which the solve eliminates), else the pressure of the
//   tracked gas in the air cell when that cell holds tracked gas, else the pressure of the air pocket the air cell
//   belongs to, else the atmosphere (0 Pa above it, also beyond the grid's edge). The surface tension adds sigma times
//   the curvature at the crossing of the connection (ComputeCurvatureOfAirEnd, weighted by the unraised share of the
//   two cells' distances). A sealed gas blob j has a squeeze allowance S_j, a divisor D_j =
//   S_j + the sum of g over its connections and a right side r_j. Eliminating its pressure leaves each cell row that
//   touches it the right-side term g r_j / D_j and, in the operator, the rank-one term - (g / D_j) (the sum of g p over
//   the blob's connections); the cell keeps each g in its own weight once, as for any air end. Example: a liquid cell
//   of density 1000 kg/m3 and width 0.05 m under an air cell in an enclosed pocket of 200 Pa, with a surface curvature
//   of 2 1/m and sigma 0.03 N/m: the connection is a face piece between them; its face density is 1000 kg/m3 and its
//   reference pressure 200 + 0.03 x 2 = 200.06 Pa.
//
// Words:
//   equation cell      a cell of content kLiquid or kGas
//   air end            the end of a connection that has no equation: an air cell or the grid's edge
//   reference pressure the pressure above the atmosphere at an air end, Pa, surface tension included
//   connection         a face piece with open area above 0 that touches an equation cell and is not blocked by a
//                      solid cell at its other end
// Owns:    kPassMaterialFaces, MaterialFaceRun, FindMaterialFacesOfPiece, ComputeSumOverListedBlobConnections,
//          MaterialFaceResult, ComputeMaterialFaceAt, ApplyMaterialFaceToBalances, ComputeMaterialFaceTermOfRow,
//          kPassEquations, kPassConnections, EquationArrays, EquationCall, ComputeHasEquation, CellEquationResult,
//          ComputeCellEquationAt, DensityResult, ComputeDensityOfCell, FindMaterialBoundaryAt, AirPressureResult,
//          ComputeAirPressure, ConnectionResult, EquationEndResult, ComputeEquationOfEnd, PieceEnds, ComputePieceEnds,
//          PieceCheck, CheckPieceValues, AirEndCurvature, ComputeCurvatureAtCrossing, ReadAirEndCurvature,
//          ComputeCurvatureOfAirEnd, ApplyAirEndTerms,
//          ApplyBetweenCellTerms, ComputeConnectionAt, ComputeEquationFailureKey, ComputeConnectionFailureKey,
//          ToEquationItemFailure, ToConnectionItemFailure, kPassBalances, kPassBalanceSums, kPassFreeSolids,
//          kPassPushes, FreeSolidPushSum, FreeSolidArrays, ApplyFacePieceToBalances, ComputeFreeSolidPushSums,
//          ReadSixEntry, ComputeFreeSolidTermOfRow, ComputeRowOfProduct, ComputeRightHandSideOfRow,
//          ComputeBalanceFailureKey, ComputeBalanceSumFailureKey, ComputeFreeSolidFailureKey, ComputePushFailureKey,
//          ToFreeSolidItemFailure, ToPushItemFailure, kPassBlobRightHandSides, kPassBlobs,
//          ComputeBlobRightHandSideFailureKey, ComputeBlobFailureKey, ToBlobItemFailure, ComputeStrongerBlobClass,
//          ComputeStartOfRightHandSide, ApplyConnectionToRightHandSides, ComputeSealedBlobError, kPassAddedRates,
//          kPassBlobOfCells, ComputeFlowOfPiece, ComputeEquationCountOfBlockAt, ApplyEquationAt,
//          ApplyConnectionChoiceAt, ComputeConnectionCountOfBlockAt, ApplyConnectionEntryAt, FindConnectionAt,
//          ApplyPiecesToBalanceOfEquation, CheckBalanceSumsOfEquation, ComputeHasSurfaceTensionTerm,
//          ComputeSurfaceTensionTermCountOfChunkAt, ApplyJoinedPairAt, ApplyJoinedConnectionAt, ApplyBlobNumberAt,
//          FindBlobOfAirEndAt, ComputeIsBlobRunStartAt, ComputeRunPartialOfBlobAt, ComputeTotalOfBlobAt,
//          ComputeRightHandSideOfEquation, ApplyRightHandSideAt, ApplyBlobRateAt, ApplyAddedRateCheckAt,
//          ApplyBlobOfCellAt, kPassBoundaryList, ComputeBoundaryListFailureKey, ApplyBoundaryListCheckAt,
//          WriteEquationCountOfBlockAt, ApplyEquationCountsToOffsets, ApplyEquationIndexesOfBlockAt,
//          ComputeSealedGasBlobOfCell, ComputeSumOverBlobConnections, SealedGasBlobResult, ComputeSealedGasBlobAt,
//          ComputeSealedGasTermOfRow, ComputeSealedGasRightSideOfRow, ComputeLiquidEquationOfConnection,
//          kPassSealedGasBlobs, ComputeSealedGasBlobFailureKey and the Find...FailureIfKeyMatches of each pass
// Uses:    FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h), math::IsFinite (base/scalar_math.h), GridTables, FacePieceKind,
//          ComputeCellWidth, ToSizeLevel, FindCellLow, FindCellHigh (grid/grid_tables.h), FindFacePieces
//          (grid/touching_cells.h), the id types (grid/grid_ids.h), ComputeFaceDensity, ComputeConnectionCoefficients,
//          ComputeMaterialFaceCoefficients, ComputeGasSqueezeAllowance (pressure/cell_equation_math.h), CellGeometry,
//          FacePieceGeometry, CellContent (pressure/geometry_types.h), ComputeUnraisedLiquidShare,
//          ComputeShareCentreDistances (pressure/geometry_clip_math.h), CellEquation, CellConnection, MaterialBoundary,
//          FreeSolidPush, SealedGasBlob, kNoEquation, kNoBlob (pressure/pressure_equation_types.h), math::TreeSumOf
//          (base/tree_sum.h), GuidedInverseMass (pressure/free_solid_guide_math.h), Vec3 (base/vec3.h),
//          PressureError, PressureFailure (pressure/pressure_error.h), ToPressureFailureKey, kFailureKeyPassLimit
//          (pressure/pressure_status_record.h)
// Used by: the CPU half of BuildPressureEquations (pressure/pressure_equations_cpu.cc), its GPU half
//          (pressure/pressure_equations_gpu.cu) and the tests of the steps
// Read:    docs/method-paper/fluidity-method.typ <sec-pressure>

#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>

#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/base/tree_sum.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/touching_cells.h"
#include "fluidity/pressure/cell_equation_math.h"
#include "fluidity/pressure/free_solid_guide_math.h"
#include "fluidity/pressure/geometry_clip_math.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/label_propagation.h"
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
// face piece, own weight from the connections), the blocking-material faces (face index in the input list: the
// face's coefficients and flow, added to the balances of its solved ends), the check of each cell's sums (cell place:
// after every piece and face is added), the free solids (solid index: G) and the pushes (push index: the sorted list).
inline constexpr std::uint32_t kPassBalances = 3;
inline constexpr std::uint32_t kPassMaterialFaces = 4;
inline constexpr std::uint32_t kPassBalanceSums = 5;
inline constexpr std::uint32_t kPassFreeSolids = 6;
inline constexpr std::uint32_t kPassPushes = 7;
static_assert(
    kPassConnections < kPassBalances && kPassBalances < kPassMaterialFaces && kPassMaterialFaces < kPassBalanceSums
    && kPassBalanceSums < kPassFreeSolids && kPassFreeSolids < kPassPushes
);
static_assert(kPassPushes < kFailureKeyPassLimit, "a pass number must fit the failure key");
// The two passes of the blobs, after the pushes. kPassBlobRightHandSides: the check of the right-hand side of each
// equation of a kSealed blob (cell place). kPassBlobs: the sealed check of each blob's total (the blob's first cell
// place), after every right-hand side is checked.
inline constexpr std::uint32_t kPassBlobRightHandSides = 8;
inline constexpr std::uint32_t kPassBlobs = 9;
static_assert(
    kPassPushes < kPassBlobRightHandSides && kPassBlobRightHandSides < kPassBlobs && kPassBlobs < kFailureKeyPassLimit,
    "a pass number must fit the failure key"
);
// The pass of the sealed gas blobs, after the blobs' own pass: the divisor and the right side of each sealed gas blob
// (the blob index), whose sums need every connection and every class of the build.
inline constexpr std::uint32_t kPassSealedGasBlobs = 10;
static_assert(kPassBlobs < kPassSealedGasBlobs && kPassSealedGasBlobs < kFailureKeyPassLimit, "a pass number must fit");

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

// The free solids' arrays on the GPU, built once for a build from the sorted pushes (the pushes are the input of the
// build, in CPU memory, and are copied): the pushes themselves; for each equation the pushes of its cell in ascending
// push index (push_starts, push_order); the groups of the push sums (one group is the run of one solid's pushes in one
// cell block, group_first_push, and solid_first_group lists each solid's groups); the partial of each group and entry
// (group_partials, entry after entry); the velocity change of each solid; and the copy of the solids' motion before
// the pressure that the build wrote. All null on the CPU.
struct FreeSolidArrays {
  const FreeSolidPush* pushes = nullptr;
  const std::uint32_t* push_starts = nullptr;  // equation_count + 1 entries.
  const std::uint32_t* push_order = nullptr;  // push_count entries: push indexes by equation, ascending in each.
  const std::uint32_t* group_first_push = nullptr;  // group_count + 1 entries.
  const std::uint32_t* solid_first_group = nullptr;  // free_solid_count + 1 entries.
  double* group_partials = nullptr;  // 6 * group_count entries.
  FreeSolidPushSum* velocity_changes = nullptr;  // free_solid_count entries.
  // 6 * free_solid_count entries (V in m/s then Omega in rad/s of each solid, as EquationInputs gives them) when the
  // input gave them, else null: the build copies them once, and the forms with given terms read them there.
  const double* motion_before_pressure = nullptr;
  std::uint32_t push_count = 0;
  std::uint32_t group_count = 0;
};

// The arrays of the equations inside the buffers, as plain pointers, and the count of builds. Private to the module:
// PressureEquations::arrays points at the one the buffers keep.
struct EquationArrays {
  CellEquation* cell_equations = nullptr;  // equation_count entries, by equation index.
  CellConnection* connections = nullptr;  // connection_count entries, by ascending face_piece_index.
  std::uint32_t* equation_of_cell = nullptr;  // By cell place: the equation index, or kNoEquation.
  std::uint32_t* first_equation_of_block = nullptr;  // By cell block: the equation index of its first equation cell.
  std::uint32_t equation_count = 0;
  std::uint32_t connection_count = 0;
  // The connections that carry a surface tension term: a non-zero pressure_jump, or at an air end a non-zero surface
  // tension with air times the curvature at the crossing (the term reference_pressure holds with the air pressure).
  // A flat surface has curvature 0 and adds none. Set by the build; the stop rule reads it (CheckFlowImbalance).
  std::uint32_t surface_tension_term_count = 0;
  // G of each free solid, in the order of EquationInputs::free_solids; free_solid_count entries, built once per build.
  GuidedInverseMass* guided_inverse_masses = nullptr;
  // Room for the push sums of each free solid, written by ComputeFreeSolidPushSums for one pressure vector at a time.
  FreeSolidPushSum* free_solid_push_sums = nullptr;
  std::uint32_t free_solid_count = 0;
  // GPU only: max_blocking_material_faces doubles of scratch (m/s) for ComputeBlockingMaterialVelocities; null on the
  // CPU and without faces.
  double* material_face_scratch = nullptr;
  // The free solids' pushes and the lists the GPU half gathers them by (the buffers' own, filled by the GPU build; all
  // null on the CPU), so a piece without buffers (ComputeCoupledPush, the volume error with given free-solid motions)
  // reads them from the equations alone.
  FreeSolidArrays free_solids{};
  // The blocking-material faces of the build, in input order, which is ascending (face_piece_index, material_set):
  // material_face_count entries in each array, 0 without faces. The coefficients are dt A / m and dt A^2 / m of each
  // face; the end arrays hold the equation of its low and high end, kNoEquation for an end that is no equation cell.
  const BlockingMaterialFace* material_faces = nullptr;
  const ConnectionCoefficients* material_face_coefficients = nullptr;
  const std::uint32_t* material_face_end_low = nullptr;
  const std::uint32_t* material_face_end_high = nullptr;
  std::uint32_t material_face_count = 0;
  // The sealed gas blobs of the build: sealed_gas_blob_count entries in each of the first three arrays, 0 and
  // null pointers without blobs. The input blobs; the divisor D = S + the sum of g over the blob's connections, in
  // m3/(Pa s); the right side r, in m3/s. blob_of_connection has one entry for each face place: the blob that the
  // connection at that face place leads to, kNoBlob for every other face place.
  const SealedGasBlob* sealed_gas_blobs = nullptr;
  const double* sealed_gas_divisors = nullptr;
  const double* sealed_gas_right_sides = nullptr;
  const std::uint32_t* blob_of_connection = nullptr;
  std::uint32_t sealed_gas_blob_count = 0;
  // The connections listed by sealed gas blob, which only the GPU half fills (null on the CPU, where
  // ComputeSumOverBlobConnections scans the connections): connection indexes, each blob's in ascending index, the
  // blobs in ascending order (BuildGroupsByDestination), and for each blob the first position of its connections in
  // that list, sealed_gas_blob_count + 1 entries. The sums over a blob's connections then read only its own.
  const std::uint32_t* blob_connection_order = nullptr;
  const std::uint32_t* blob_connection_starts = nullptr;
  std::uint32_t cell_block_count = 0;  // The cell blocks of the grid: equation_of_cell has 64 of each.
  // The grid's tables on the processor of the build, kept for the GPU half of ApplyAddedVolumeRate, whose right-hand
  // sides read the face pieces of each cell. Valid while the equations are.
  grid::GridTables tables{};
  RunOn run_on = RunOn::kCpu;  // The processor the arrays above are on.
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
  // The blocking-material faces of the call, by input order; null with a count of 0 for none.
  const BlockingMaterialFace* blocking_material_faces = nullptr;
  std::uint32_t blocking_material_face_count = 0;
  // The sealed gas blobs of the call: by cell place, the index of the blob an air cell belongs to, kNoBlob
  // elsewhere, and the gas pressure above the background of each cell (Pa). Both null: no blobs. Every index is below
  // sealed_gas_blob_count.
  const std::uint32_t* sealed_gas_blob_of_cell = nullptr;
  const double* gas_pressure_above_background = nullptr;
  std::uint32_t sealed_gas_blob_count = 0;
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

// Gives the sealed gas blob that the cell at `cell_place` belongs to, or kNoBlob: for a cell beyond the grid's edge
// (kNoIndex), for a call with no sealed gas blobs, and for a cell that belongs to none. Reads no value of the blob.
FLUIDITY_CPU_AND_GPU constexpr std::uint32_t
ComputeSealedGasBlobOfCell(const EquationCall& call, std::uint32_t cell_place) noexcept {
  const bool has_blobs = call.sealed_gas_blob_of_cell != nullptr && call.gas_pressure_above_background != nullptr;
  if (!has_blobs || cell_place == grid::kNoIndex) {
    return kNoBlob;
  }
  return call.sealed_gas_blob_of_cell[cell_place];
}

// Computes the pressure above the atmosphere at an air end (Pa), without surface tension, in this order of precedence:
// the gas pressure above the background of the air cell when the cell belongs to a sealed gas blob (the blob's own
// pressure is not in it: the connection is a blob connection, whose other end is that pressure plus this one); else
// the pressure of the tracked gas in the air cell when that cell holds tracked gas; else the pressure of the air
// pocket the air cell belongs to; else 0. `air_cell` is the cell place of the air end, or kNoIndex beyond the grid's
// edge, which gives 0. The liquid cell's own pocket is never read: a liquid surface cell may carry a pocket index.
// Fails: kBadInput  a blob index or a pocket index that names no blob or pocket (not below the count), or a pressure
//                   that is not finite
FLUIDITY_CPU_AND_GPU inline AirPressureResult
ComputeAirPressure(const EquationCall& call, std::uint32_t air_cell) noexcept {
  if (air_cell == grid::kNoIndex) {
    return {};
  }
  const std::uint32_t sealed_gas_blob = ComputeSealedGasBlobOfCell(call, air_cell);
  if (sealed_gas_blob != kNoBlob) {
    if (sealed_gas_blob >= call.sealed_gas_blob_count) {
      return {.error = PressureError::kBadInput, .magnitude = static_cast<double>(sealed_gas_blob)};
    }
    const double gas_pressure = call.gas_pressure_above_background[air_cell];
    if (!math::IsFinite(gas_pressure)) {
      return {.error = PressureError::kBadInput, .magnitude = gas_pressure};
    }
    return {.pressure = gas_pressure};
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
  // The sealed gas blob whose air cell is the connection's air end, kNoBlob for any other connection.
  std::uint32_t sealed_gas_blob = kNoBlob;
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

// The curvature of the cell at an air end of a connection, when it has one.
struct AirEndCurvature {
  // True when the air cell holds a curvature (CellGeometry::has_surface_curvature). False for an air cell with no
  // curvature points or no clean distance field around them, and at the grid edge, which has no cell.
  bool has_curvature = false;
  double surface_curvature = 0;  // 1/m. Meaningful when has_curvature.
};

// The curvature of the surface at the crossing of a connection between a liquid cell and an air end, in 1/m:
// (1 - liquid_share) x liquid_cell_curvature + liquid_share x air_end.surface_curvature, the two centre curvatures
// weighted by where the crossing lies on the line between the centres (liquid_share from the liquid centre). An air end
// with no curvature (a cell without curvature points or with no clean distance field, or the grid edge) takes the
// liquid cell's curvature. An air curvature of exactly 0 is a curvature like any other (a flat surface there) and is
// interpolated.
// Example: 2 1/m in the liquid, 4 1/m in the air and a share of 0.25 give 0.75 x 2 + 0.25 x 4 = 2.5 1/m; an air end
// with no curvature gives 2 1/m; an air curvature of 0 gives 0.75 x 2 = 1.5 1/m.
// Units: both curvatures 1/m, liquid_share no unit, in 0 to 1; the result 1/m.
FLUIDITY_CPU_AND_GPU constexpr double
ComputeCurvatureAtCrossing(double liquid_cell_curvature, const AirEndCurvature& air_end, double liquid_share) noexcept {
  if (!air_end.has_curvature) {
    return liquid_cell_curvature;
  }
  return ((1.0 - liquid_share) * liquid_cell_curvature) + (liquid_share * air_end.surface_curvature);
}

// Reads the curvature of the air end `air_cell` (kNoIndex at the grid's edge, which has none).
FLUIDITY_CPU_AND_GPU inline AirEndCurvature
ReadAirEndCurvature(const EquationCall& call, std::uint32_t air_cell) noexcept {
  if (air_cell == grid::kNoIndex) {
    return {};
  }
  return {
      .has_curvature = call.cells[air_cell].has_surface_curvature,
      .surface_curvature = call.cells[air_cell].surface_curvature,
  };
}

// The curvature of the surface at the crossing of the connection between the equation cell `liquid_cell` and the air
// end `air_cell` (kNoIndex at the grid's edge, which has no curvature), in 1/m: ComputeCurvatureAtCrossing of the two
// cells' curvatures, weighted by the share of the line between the centres that lies in liquid before it is raised
// (ComputeUnraisedLiquidShare of the centres ComputeShareCentreDistances takes from the two cells, the same ones that
// FindLiquidSurface took the piece's share from), not by the piece's liquid_share, which is raised to kMinLiquidShare
// for the pressure distance only; the raised share would put the crossing off its place by up to 0.05 of the distance,
// a first order error. Reads the cells' values as they are: ApplyAirEndTerms checks that they are
// finite, and the count of surface tension terms asks again for a connection already built.
// clang-tidy: the liquid cell and the air end are two cell places, in that order.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline double
ComputeCurvatureOfAirEnd(const EquationCall& call, std::uint32_t liquid_cell, std::uint32_t air_cell) noexcept {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  const AirEndCurvature air_end = ReadAirEndCurvature(call, air_cell);
  if (!air_end.has_curvature) {
    return call.cells[liquid_cell].surface_curvature;
  }
  const CellGeometry& liquid_geometry = call.cells[liquid_cell];
  const CellGeometry& air_geometry = call.cells[air_cell];
  const ShareCentreDistances centres = ComputeShareCentreDistances(
      liquid_geometry.distance_to_surface,
      liquid_geometry.smoothed_centre_shift,
      air_geometry.distance_to_surface,
      air_geometry.smoothed_centre_shift
  );
  const double unraised_liquid_share = ComputeUnraisedLiquidShare(centres.liquid, centres.other);
  return ComputeCurvatureAtCrossing(call.cells[liquid_cell].surface_curvature, air_end, unraised_liquid_share);
}

// Fills the face density and the reference pressure of a connection between an equation cell and an air end: the
// liquid cell's density alone, no jump, and ComputeAirPressure plus sigma_with_air x the curvature at the crossing
// (ComputeCurvatureOfAirEnd) for the piece. `liquid_share`, the piece's raised liquid share, is only checked: the
// crossing is weighted by the unraised share of the two cells' distances.
// Fails: the failures of ComputeDensityOfCell and ComputeAirPressure; kBadInput (magnitude liquid_share) when the share
// is not in 0 to 1; kNotFinite (magnitude the value) when the liquid cell's or the air cell's curvature is not finite.
// clang-tidy: the liquid cell and the air end are two cell places, in that order.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline PieceCheck ApplyAirEndTerms(
    const EquationCall& call,
    std::uint32_t liquid_cell,
    std::uint32_t air_cell,
    double liquid_share,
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
  const bool is_share_valid = liquid_share >= 0.0 && liquid_share <= 1.0;
  if (!is_share_valid) {
    return {.error = PressureError::kBadInput, .magnitude = liquid_share};
  }
  const double liquid_cell_curvature = call.cells[liquid_cell].surface_curvature;
  if (!math::IsFinite(liquid_cell_curvature)) {
    return {.error = PressureError::kNotFinite, .magnitude = liquid_cell_curvature};
  }
  const AirEndCurvature air_end = ReadAirEndCurvature(call, air_cell);
  if (!math::IsFinite(air_end.surface_curvature)) {
    return {.error = PressureError::kNotFinite, .magnitude = air_end.surface_curvature};
  }
  const double curvature_at_crossing = ComputeCurvatureOfAirEnd(call, liquid_cell, air_cell);
  connection->face_density = liquid_density.density;
  connection->reference_pressure = air_pressure.pressure + (call.surface_tension_with_air * curvature_at_crossing);
  return {};
}

// Fills the face density and the pressure jump of a connection between two equation cells: the two halves in series,
// the half width of each cell as its part of the pressure distance, or, at a material boundary (`boundary` not null),
// low_share and 1 - low_share of it with the jump - sigma x curvature, the boundary's curvature at its crossing
// (FindMaterialBoundaries weights the two cells' curvatures by the unraised share).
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
//   sigma_with_air x the curvature at the crossing of the piece (ComputeCurvatureOfAirEnd, weighted by the unraised
//   share of the two cells' distances, not the piece's liquid_share), so the surface tension is counted once, at the
//   surface and not at the centre of the liquid cell. An air end whose air cell belongs to a sealed gas blob makes a
//   blob connection: `sealed_gas_blob` of the result is that blob, and the reference pressure holds the blob's gas
//   pressure above the background, not its own pressure.
// Units: m2, kg/m3, (m/s)/Pa, m3/(Pa s), Pa, m3/s, m/s as the fields of CellConnection say.
// Requires: `face_place` is below the face places of the grid; the arrays of `call` hold every place they are read at.
// Fails: kInternalFault  the ends of the piece disagree with its kind, a cell place that is not below cell_place_count,
//                        or an equation index that disagrees with the cell's content
//        kNotFinite      open_area, pressure_distance, solid_volume_rate or the surface curvature of a piece that is a
//                        connection (of the liquid cell, and of the air cell at an air end) is not finite; the face
//                        density or a coefficient is not finite
//        kBadInput       a piece of kind kOutsidePiece; the liquid_share of an air end's piece is not in 0 to 1;
//                        open_area is negative; pressure_distance is not above 0; the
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
  const PieceCheck terms = is_between_equations
      ? ApplyBetweenCellTerms(call, ends, boundary, &connection)
      : ApplyAirEndTerms(call, liquid_cell, air_cell, piece.liquid_share, &connection);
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
  return {
      .is_connection = true,
      .connection = connection,
      .sealed_gas_blob = is_between_equations ? kNoBlob : ComputeSealedGasBlobOfCell(call, air_cell),
  };
}

// The flow of one face piece before pressure, or the error that stopped it.
struct PieceFlow {
  PressureError error = PressureError::kNone;
  double magnitude = 0;  // The offending value when error is not kNone.
  bool has_equation_end = false;  // false: neither end has an equation, `ends` and `flow` are not set.
  PieceEnds ends{};
  double flow = 0;  // m3/s along +axis: open_area x velocity_before_pressure + solid_volume_rate.
};

// Computes the flow before pressure through the face piece at `face_place` (m3/s along +axis) and finds its ends. A
// piece with no equation end, or of kind kNotAPiece, has none of its values read. Fails: kNotFinite  open_area or
// solid_volume_rate of a piece with an equation end is not finite (magnitude the value)
//        kBadInput   the velocity before pressure of such a piece is not finite, or its open_area is negative
//        kInternalFault  the failures of ComputePieceEnds
FLUIDITY_CPU_AND_GPU inline PieceFlow ComputeFlowOfPiece(const EquationCall& call, std::uint32_t face_place) noexcept {
  const PieceEnds ends = ComputePieceEnds(call, face_place);
  if (ends.error != PressureError::kNone) {
    return {.error = ends.error, .magnitude = ends.magnitude};
  }
  if (ends.equation_low == kNoEquation && ends.equation_high == kNoEquation) {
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
  return {
      .has_equation_end = true,
      .ends = ends,
      .flow = (piece.open_area * velocity_before_pressure) + piece.solid_volume_rate,
  };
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
  const PieceFlow piece_flow = ComputeFlowOfPiece(call, face_place);
  if (piece_flow.error != PressureError::kNone) {
    return {.error = piece_flow.error, .magnitude = piece_flow.magnitude};
  }
  if (!piece_flow.has_equation_end) {
    return {};
  }
  const PieceEnds& ends = piece_flow.ends;
  const double flow = piece_flow.flow;
  if (ends.equation_low != kNoEquation) {
    CellEquation& low = equations[ends.equation_low];
    low.flow_imbalance_before_pressure = low.flow_imbalance_before_pressure - flow;
    if (connection != nullptr) {
      low.own_weight = low.own_weight + connection->flow_per_pressure;
    }
  }
  if (ends.equation_high != kNoEquation) {
    CellEquation& high = equations[ends.equation_high];
    high.flow_imbalance_before_pressure = high.flow_imbalance_before_pressure + flow;
    if (connection != nullptr) {
      high.own_weight = high.own_weight + connection->flow_per_pressure;
    }
  }
  return {};
}

// One blocking-material face as the material pass reads it, or the error that stopped it.
struct MaterialFaceResult {
  PressureError error = PressureError::kNone;
  double magnitude = 0;  // The offending value when error is not kNone.
  std::uint32_t equation_low = kNoEquation;  // kNoEquation: the low end is not an equation cell.
  std::uint32_t equation_high = kNoEquation;
  ConnectionCoefficients coefficients{};  // dt A / m in (m/s)/Pa and dt A^2 / m in m3/(Pa s).
  double flow_before_pressure = 0;  // m3/s along +axis: A velocity_before_pressure - coverage_volume_rate.
};

// Reads the blocking-material face `face`: finds the equations of the two ends of its piece, checks its
// values and computes its coefficients and its flow before pressure. An end is solved when its cell has an equation.
// Requires: face.face_piece_index is below the face places of the grid.
// Fails: kBadInput   blocked_area or face_mass is not finite and above 0, the velocity before pressure or the coverage
//                    volume rate is not finite, or neither end is solved (magnitude the offending value, or the face
//                    place for no solved end); a piece of kind kOutsidePiece
//        kNotFinite  a coefficient or the flow is not finite
//        kInternalFault  the failures of ComputePieceEnds
FLUIDITY_CPU_AND_GPU inline MaterialFaceResult
ComputeMaterialFaceAt(const EquationCall& call, const BlockingMaterialFace& face) noexcept {
  const std::uint32_t face_place = face.face_piece_index.value;
  const PieceEnds ends = ComputePieceEnds(call, face_place);
  if (ends.error != PressureError::kNone) {
    return {.error = ends.error, .magnitude = ends.magnitude};
  }
  const bool is_area_valid = math::IsFinite(face.blocked_area) && face.blocked_area > 0.0;
  if (!is_area_valid) {
    return {.error = PressureError::kBadInput, .magnitude = face.blocked_area};
  }
  const bool is_mass_valid = math::IsFinite(face.face_mass) && face.face_mass > 0.0;
  if (!is_mass_valid) {
    return {.error = PressureError::kBadInput, .magnitude = face.face_mass};
  }
  if (!math::IsFinite(face.velocity_before_pressure)) {
    return {.error = PressureError::kBadInput, .magnitude = face.velocity_before_pressure};
  }
  if (!math::IsFinite(face.coverage_volume_rate)) {
    return {.error = PressureError::kBadInput, .magnitude = face.coverage_volume_rate};
  }
  if (ends.equation_low == kNoEquation && ends.equation_high == kNoEquation) {
    return {.error = PressureError::kBadInput, .magnitude = static_cast<double>(face_place)};
  }
  const ConnectionCoefficients coefficients =
      ComputeMaterialFaceCoefficients(face.blocked_area, face.face_mass, call.step_duration);
  if (!math::IsFinite(coefficients.velocity_per_pressure) || !math::IsFinite(coefficients.flow_per_pressure)) {
    return {.error = PressureError::kNotFinite, .magnitude = coefficients.flow_per_pressure};
  }
  const double flow_before_pressure = (face.blocked_area * face.velocity_before_pressure) - face.coverage_volume_rate;
  if (!math::IsFinite(flow_before_pressure)) {
    return {.error = PressureError::kNotFinite, .magnitude = flow_before_pressure};
  }
  return {
      .equation_low = ends.equation_low,
      .equation_high = ends.equation_high,
      .coefficients = coefficients,
      .flow_before_pressure = flow_before_pressure,
  };
}

// Adds one blocking-material face to the balances of its solved ends: each solved end gets
// own_weight += g and flow_imbalance_before_pressure += -s (A u - coverage_volume_rate), s = +1 at the low end and -1
// at the high end. Called for the faces in input order, after every piece is added, so each own weight sums its terms
// in step 15's row order (own term, connections, material faces).
FLUIDITY_CPU_AND_GPU inline void
ApplyMaterialFaceToBalances(const MaterialFaceResult& face, CellEquation* equations) noexcept {
  if (face.equation_low != kNoEquation) {
    CellEquation& low = equations[face.equation_low];
    low.flow_imbalance_before_pressure = low.flow_imbalance_before_pressure - face.flow_before_pressure;
    low.own_weight = low.own_weight + face.coefficients.flow_per_pressure;
  }
  if (face.equation_high != kNoEquation) {
    CellEquation& high = equations[face.equation_high];
    high.flow_imbalance_before_pressure = high.flow_imbalance_before_pressure + face.flow_before_pressure;
    high.own_weight = high.own_weight + face.coefficients.flow_per_pressure;
  }
}

// The faces of a list sorted by (face_piece_index, material_set) that lie on one face piece: the entries [first, end)
// of the list (an empty run, first == end, for a piece with no face).
struct MaterialFaceRun {
  std::uint32_t first = 0;
  std::uint32_t end = 0;
};

// Finds the run of blocking-material faces on the face piece `face_place` in `faces` (`face_count` entries sorted by
// face_piece_index, then material_set), by two binary searches. A cell that visits its pieces in ascending face place
// and takes each piece's run meets its faces in input order, whatever the thread that gathers them.
// clang-tidy: a count of faces and a face place, named for what they are.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline MaterialFaceRun FindMaterialFacesOfPiece(
    const BlockingMaterialFace* faces,
    std::uint32_t face_count,
    std::uint32_t face_place
) noexcept {
  std::uint32_t low = 0;
  std::uint32_t high = face_count;
  while (low < high) {
    const std::uint32_t middle = low + ((high - low) / 2);
    if (faces[middle].face_piece_index.value < face_place) {
      low = middle + 1;
    } else {
      high = middle;
    }
  }
  const std::uint32_t first = low;
  high = face_count;
  while (low < high) {
    const std::uint32_t middle = low + ((high - low) / 2);
    if (faces[middle].face_piece_index.value <= face_place) {
      low = middle + 1;
    } else {
      high = middle;
    }
  }
  return {.first = first, .end = low};
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// Computes the term of the blocking-material faces in the row of the equation `equation_index` (m3/s): the sum over
// the faces with that equation at an end, in input order, of g (p_own - p_other), with p_other the pressure of the
// other solved end or 0 for an unsolved end (`pressures` is Pa by equation index). 0 without such a face.
FLUIDITY_CPU_AND_GPU inline double ComputeMaterialFaceTermOfRow(
    const EquationArrays& arrays,
    std::uint32_t equation_index,
    const double* pressures
) noexcept {
  const double own_pressure = pressures[equation_index];
  double term = 0.0;
  for (std::uint32_t face = 0; face < arrays.material_face_count; ++face) {
    const std::uint32_t low = arrays.material_face_end_low[face];
    const std::uint32_t high = arrays.material_face_end_high[face];
    const bool is_low = low == equation_index;
    const bool is_high = high == equation_index;
    if (!is_low && !is_high) {
      continue;
    }
    const std::uint32_t other = is_low ? high : low;
    const double other_pressure = other == kNoEquation ? 0.0 : pressures[other];
    term = term + (arrays.material_face_coefficients[face].flow_per_pressure * (own_pressure - other_pressure));
  }
  return term;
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

// Gives the equation of the liquid end of a connection that has an air end: the low equation when the low end is an
// equation cell, else the high one.
FLUIDITY_CPU_AND_GPU constexpr std::uint32_t ComputeLiquidEquationOfConnection(
    const CellConnection& connection
) noexcept {
  return connection.equation_low != kNoEquation ? connection.equation_low : connection.equation_high;
}

// The sum of ComputeSumOverBlobConnections for equations that list the connections by blob (the GPU half): the same
// partials, cut from the blob's own list. One run of listed connections in one cell block is one partial.
// Cost: the callers run one thread for each blob (as the blob totals do), so one thread walks all the connections of
// its blob twice, once to count the partials and once to sum them: a serial walk whose length is the blob's
// connection count, on every application of the operator. The runs could be summed by parallel threads and then
// tree-summed by one, with the same bits; the module keeps one thread for each blob, as its existing blob totals do.
template <typename TermOf>
  requires std::invocable<TermOf&, const CellConnection&>
FLUIDITY_CPU_AND_GPU double
ComputeSumOverListedBlobConnections(const EquationArrays& arrays, std::uint32_t blob, TermOf& term_of) noexcept {
  const std::uint32_t first_position = arrays.blob_connection_starts[blob];
  const std::uint32_t end_position = arrays.blob_connection_starts[blob + 1];
  std::uint32_t listed_partial_count = 0;
  std::uint32_t last_listed_block = grid::kNoIndex;
  for (std::uint32_t position = first_position; position < end_position; ++position) {
    const grid::FacePlaceIndex face = arrays.connections[arrays.blob_connection_order[position]].face_piece_index;
    const std::uint32_t block = grid::ToCellBlockIndex(face).value;
    if (block != last_listed_block) {
      ++listed_partial_count;
      last_listed_block = block;
    }
  }
  std::uint32_t next_position = first_position;
  return math::TreeSumOf(listed_partial_count, [&arrays, &term_of, &next_position, end_position](std::size_t) {
    double partial_sum = 0.0;
    std::uint32_t block_of_run = grid::kNoIndex;
    while (next_position < end_position) {
      const CellConnection& connection = arrays.connections[arrays.blob_connection_order[next_position]];
      const std::uint32_t block = grid::ToCellBlockIndex(connection.face_piece_index).value;
      if (block_of_run != grid::kNoIndex && block != block_of_run) {
        break;
      }
      block_of_run = block;
      partial_sum = partial_sum + term_of(connection);
      ++next_position;
    }
    return partial_sum;
  });
}

// Adds term_of(connection) over the connections of the sealed gas blob `blob` in the fixed order of the per-group rule
// (design step 20): one partial for each cell block that holds a face place of one of the blob's connections, the
// block's connections in ascending face place, then math::TreeSumOf over the partials in ascending cell block. The
// block of a connection is the cell block of its face place (ToCellBlockIndex). A blob with no connection gives +0.0.
// Method: step 1 counts the partials (a run of connections of one block is one partial) and step 2 hands them to the
//   tree one at a time, in order, each partial being the sum of the next run. No array of partials is kept. With
//   arrays.blob_connection_starts (the GPU half's lists by blob) both steps read only the blob's own listed
//   connections, in the same order, so the partials and the bits are the scan's.
// Units: those of term_of, which is called once for each connection of the blob, in ascending face place.
// Requires: arrays.blob_of_connection holds an entry for every face place of the connections, and arrays.connections
//   ascend by face place (the build's order).
// clang-tidy: the blob index and the term function are two different arguments.
template <typename TermOf>
  requires std::invocable<TermOf&, const CellConnection&>
FLUIDITY_CPU_AND_GPU double
ComputeSumOverBlobConnections(const EquationArrays& arrays, std::uint32_t blob, TermOf term_of) noexcept {
  if (arrays.blob_connection_starts != nullptr) {
    return ComputeSumOverListedBlobConnections(arrays, blob, term_of);
  }
  // Step 1: the number of runs of one cell block among the blob's connections.
  std::uint32_t partial_count = 0;
  std::uint32_t last_block = grid::kNoIndex;
  for (std::uint32_t index = 0; index < arrays.connection_count; ++index) {
    const grid::FacePlaceIndex face = arrays.connections[index].face_piece_index;
    if (arrays.blob_of_connection[face.value] != blob) {
      continue;
    }
    const std::uint32_t block = grid::ToCellBlockIndex(face).value;
    if (block != last_block) {
      ++partial_count;
      last_block = block;
    }
  }
  // Step 2: the tree reads the partials in index order, so one cursor over the connections serves every call.
  std::uint32_t next_connection = 0;
  return math::TreeSumOf(partial_count, [&arrays, blob, &term_of, &next_connection](std::size_t /*partial*/) {
    double partial_sum = 0.0;
    std::uint32_t block_of_run = grid::kNoIndex;
    while (next_connection < arrays.connection_count) {
      const CellConnection& connection = arrays.connections[next_connection];
      if (arrays.blob_of_connection[connection.face_piece_index.value] != blob) {
        ++next_connection;
        continue;
      }
      const std::uint32_t block = grid::ToCellBlockIndex(connection.face_piece_index).value;
      if (block_of_run != grid::kNoIndex && block != block_of_run) {
        break;
      }
      block_of_run = block;
      partial_sum = partial_sum + term_of(connection);
      ++next_connection;
    }
    return partial_sum;
  });
}

// The divisor and the right side of one sealed gas blob, or the error that stopped it.
struct SealedGasBlobResult {
  PressureError error = PressureError::kNone;
  double magnitude = 0;  // The offending value when error is not kNone.
  double divisor = 0;  // m3/(Pa s): D = S + the sum of g over the blob's connections, above 0.
  double right_side = 0;  // m3/s: r = inflow + heat + boundary + S c - the sum of g ref.
};

// Computes the divisor D and the right side r of the sealed gas blob number `blob_index`, from the
// connections of `arrays` that lead to it (arrays.blob_of_connection): with S = ComputeGasSqueezeAllowance of the blob,
// c = its pressure_above_atmosphere and, for each connection c, g = flow_per_pressure and ref = reference_pressure,
//   D = S + sum of g,
//   r = inflow + heat_volume_rate + boundary_volume_rate + S c - sum of g ref, added in this order,
//   inflow = sum of - s (open_area velocity_before_pressure + solid_volume_rate), s = +1 when the air end of the
//   connection is its low end (the flow along +axis then leaves the gas), else -1.
// Each sum is ComputeSumOverBlobConnections. The build checks the values of the blob before this runs: gas_volume,
// background_pressure and heat_ratio finite and above 0, the pressure and the two rates finite.
// Units: m3/(Pa s) for D, m3/s for r; step_duration in s.
// Fails: kNotFinite  S, D or r is not finite, or D is not above 0 (magnitude the value)
// clang-tidy: the blob's index and the step duration are two different quantities, in that order.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline SealedGasBlobResult ComputeSealedGasBlobAt(
    const EquationArrays& arrays,
    const SealedGasBlob& blob,
    std::uint32_t blob_index,
    double step_duration
) noexcept {
  const double squeeze_allowance =
      ComputeGasSqueezeAllowance(blob.gas_volume, blob.background_pressure, blob.heat_ratio, step_duration);
  if (!math::IsFinite(squeeze_allowance)) {
    return {.error = PressureError::kNotFinite, .magnitude = squeeze_allowance};
  }
  const double weight_sum = ComputeSumOverBlobConnections(arrays, blob_index, [](const CellConnection& connection) {
    return connection.flow_per_pressure;
  });
  const double divisor = squeeze_allowance + weight_sum;
  if (!math::IsFinite(divisor) || !(divisor > 0.0)) {
    return {.error = PressureError::kNotFinite, .magnitude = divisor};
  }
  const double inflow = ComputeSumOverBlobConnections(arrays, blob_index, [](const CellConnection& connection) {
    const double flow = (connection.open_area * connection.velocity_before_pressure) + connection.solid_volume_rate;
    return connection.equation_low == kNoEquation ? 0.0 - flow : flow;
  });
  const double reference_sum = ComputeSumOverBlobConnections(arrays, blob_index, [](const CellConnection& connection) {
    return connection.flow_per_pressure * connection.reference_pressure;
  });
  double right_side = inflow + blob.heat_volume_rate;
  right_side = right_side + blob.boundary_volume_rate;
  right_side = right_side + (squeeze_allowance * blob.pressure_above_atmosphere);
  right_side = right_side - reference_sum;
  if (!math::IsFinite(right_side)) {
    return {.error = PressureError::kNotFinite, .magnitude = right_side};
  }
  return {.divisor = divisor, .right_side = right_side};
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// Computes the rank-one term of the sealed gas blobs in the row of the equation `equation_index` (m3/s): for each
// connection of the cell that leads to a blob j, by ascending face_piece_index, - (g / D_j) (the sum over the blob's
// connections of g p), the sum being ComputeSumOverBlobConnections of g times the pressure of each connection's liquid
// cell (`pressures` is Pa by equation index). 0 for a cell with no blob connection. The own weight of the cell holds
// each g already, once, so this term only takes away the part that the blob's pressure carries. The full row of the
// operator is ComputeRowOfProduct plus this term; the ladder leaves it out.
// Units: m3/s. Reads every connection, so a loop over the equations is the reference form, not the one of the solve.
FLUIDITY_CPU_AND_GPU inline double ComputeSealedGasTermOfRow(
    const EquationArrays& arrays,
    std::uint32_t equation_index,
    const double* pressures
) noexcept {
  double term = 0.0;
  if (arrays.sealed_gas_blob_count == 0) {
    return term;
  }
  for (std::uint32_t index = 0; index < arrays.connection_count; ++index) {
    const CellConnection& connection = arrays.connections[index];
    const std::uint32_t blob = arrays.blob_of_connection[connection.face_piece_index.value];
    if (blob == kNoBlob || ComputeLiquidEquationOfConnection(connection) != equation_index) {
      continue;
    }
    const double blob_sum = ComputeSumOverBlobConnections(arrays, blob, [pressures](const CellConnection& other) {
      return other.flow_per_pressure * pressures[ComputeLiquidEquationOfConnection(other)];
    });
    term = term - ((connection.flow_per_pressure / arrays.sealed_gas_divisors[blob]) * blob_sum);
  }
  return term;
}

// Computes the right-side term of the sealed gas blobs in the row of the equation `equation_index` (m3/s): for each
// connection of the cell that leads to a blob j, by ascending face_piece_index, + g r_j / D_j, with r_j and D_j the
// blob's right side and divisor. 0 for a cell with no blob connection. The term g ref of the connection is not here: it
// is the air-end term of the row, as for any air end.
FLUIDITY_CPU_AND_GPU inline double
ComputeSealedGasRightSideOfRow(const EquationArrays& arrays, std::uint32_t equation_index) noexcept {
  double term = 0.0;
  if (arrays.sealed_gas_blob_count == 0) {
    return term;
  }
  for (std::uint32_t index = 0; index < arrays.connection_count; ++index) {
    const CellConnection& connection = arrays.connections[index];
    const std::uint32_t blob = arrays.blob_of_connection[connection.face_piece_index.value];
    if (blob == kNoBlob || ComputeLiquidEquationOfConnection(connection) != equation_index) {
      continue;
    }
    term = term
        + ((connection.flow_per_pressure * arrays.sealed_gas_right_sides[blob]) / arrays.sealed_gas_divisors[blob]);
  }
  return term;
}

// Computes the left-hand side of the equation `equation_index` for the pressure vector `pressures` (Pa, by equation
// index), without the free-solid term, which the caller gives as `free_solid_term` (m3/s, ComputeFreeSolidTermOfRow):
//   squeeze_allowance p + sum over the cell's connections, by ascending face_piece_index, of flow_per_pressure (p -
//   p_other) + the term of its blocking-material faces (ComputeMaterialFaceTermOfRow) + free_solid_term, added in that
//   order,
// with p_other the pressure of the other equation, or 0 at an air end: the operator is linear, and the reference
// pressure of an air end is in the right-hand side (ComputeRightHandSideOfRow). A connection to a sealed gas blob is
// an air end here, so its g is in the product once; the blob's rank-one term is not: the caller adds
// ComputeSealedGasTermOfRow, or leaves it out, as the ladder does. Reads every connection, so a loop over the
// equations costs equation_count x connection_count: this is the reference form, not the one of the solve.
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
  row = row + ComputeMaterialFaceTermOfRow(arrays, equation_index, pressures);
  return row + free_solid_term;
}

// Computes the right-hand side of the equation `equation_index` (m3/s), in the design's order:
//   added_volume_rate + flow_imbalance_before_pressure + squeeze_allowance carried_pressure, then for each connection
//   of the cell by ascending face_piece_index - s flow_per_pressure pressure_jump, and at an air end
//   + flow_per_pressure reference_pressure, then the terms of its sealed gas blobs (ComputeSealedGasRightSideOfRow),
//   g r_j / D_j for each connection to blob j.
// s = +1 at the low cell of a piece and -1 at the high cell. The free-solid term is not here: its motion before
// pressure is in solid_volume_rate (and the joint solve's own right-hand side).
// Pairing: this value includes the sealed gas blob term g r_j / D_j, so it belongs with an operator that includes the
// blob's rank-one term. ComputeRowOfProduct does not: a residual b - A y for a cell with a blob connection needs
// ComputeRowOfProduct plus ComputeSealedGasTermOfRow, and the ladder, which leaves the rank-one term out, must not be
// paired with this right-hand side.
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
  return rhs + ComputeSealedGasRightSideOfRow(arrays, equation_index);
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

// The failure key of the right-hand side of the cell at `cell_place` (pass kPassBlobRightHandSides): after the key of
// every push, before the key of every blob.
FLUIDITY_CPU_AND_GPU constexpr std::uint64_t ComputeBlobRightHandSideFailureKey(std::uint64_t cell_place) noexcept {
  return ToPressureFailureKey(kPassBlobRightHandSides, cell_place, 0, 1);
}

// The failure key of the blob whose first cell is the cell place `first_cell_place` (pass kPassBlobs): the lower blob
// has the lower key, so the lower blob's failure is the one reported.
FLUIDITY_CPU_AND_GPU constexpr std::uint64_t ComputeBlobFailureKey(std::uint64_t first_cell_place) noexcept {
  return ToPressureFailureKey(kPassBlobs, first_cell_place, 0, 1);
}

// The failure key of the sealed gas blob number `blob_index` (pass kPassSealedGasBlobs): the lower blob has the lower
// key, so the lower blob's failure is the one reported.
FLUIDITY_CPU_AND_GPU constexpr std::uint64_t ComputeSealedGasBlobFailureKey(std::uint64_t blob_index) noexcept {
  return ToPressureFailureKey(kPassSealedGasBlobs, blob_index, 0, 1);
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

// ---- The steps of the GPU half ----
//
// The GPU half runs one launch for each parallel phase, one thread for each item of the phase. The steps below are what
// a thread does. Each writes only the entries of its own item; the sums that the CPU half adds in one loop are summed
// for each cell, each equation or each run, in the same order, so every value is the CPU's bits.

// The pass of ApplyAddedVolumeRate (cell place: the added volume rate must be finite). A call of its own, so its key
// number does not meet kPassEquations. The blobs' keys (kPassBlobRightHandSides and kPassBlobs) are those of the build.
inline constexpr std::uint32_t kPassAddedRates = 1;
// The pass of ComputeBlobOfCell (cell place: the blob of the cell's equation must be in the list).
inline constexpr std::uint32_t kPassBlobOfCells = 1;
static_assert(kPassAddedRates < kFailureKeyPassLimit && kPassBlobOfCells < kFailureKeyPassLimit);

// The cell places of a cell block and the face places of a cell block, as the arrays of the call index them.
inline constexpr std::uint32_t kEquationCellsPerBlock = 64;
inline constexpr std::uint32_t kEquationFacesPerBlock = 240;
static_assert(
    kEquationCellsPerBlock == grid::kCellPlacesPerBlock && kEquationFacesPerBlock == grid::kFacePlacesPerBlock
);

// Counts the cells of cell block `block` that have an equation (cells holding liquid or gas).
FLUIDITY_CPU_AND_GPU inline std::uint32_t
ComputeEquationCountOfBlockAt(const CellGeometry* cells, std::uint32_t block) {
  const std::uint32_t first_place = block * kEquationCellsPerBlock;
  std::uint32_t count = 0;
  for (std::uint32_t place_in_block = 0; place_in_block < kEquationCellsPerBlock; ++place_in_block) {
    count += ComputeHasEquation(cells[first_place + place_in_block].content) ? 1U : 0U;
  }
  return count;
}

// The equation pass for the cell at `cell_place`. `equation_index_of_block` holds, for each cell block, the exclusive
// prefix sum of ComputeEquationCountOfBlockAt over the blocks: the equation index of the block's first equation cell. A
// cell without an equation gets kNoEquation; a cell with one gets that index plus the count of equation cells before it
// in its block, and its equation. The thread of a block's first cell also writes first_equation_of_block[block].
// Returns the key of the cell's failure (ComputeEquationFailureKey) or kNoFailureKey; a failing cell writes no
// equation. Requires: equation_index_of_block holds a value for every block of the call's cell places.
// clang-tidy: adjacent parameters of one type name different arrays or counts, in the order of the call.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline std::uint64_t ApplyEquationAt(
    const EquationCall& call,
    const std::uint32_t* equation_index_of_block,
    std::uint32_t cell_place,
    CellEquation* cell_equations,
    std::uint32_t* equation_of_cell,
    std::uint32_t* first_equation_of_block
) {
  const std::uint32_t block = cell_place / kEquationCellsPerBlock;
  const std::uint32_t place_in_block = cell_place % kEquationCellsPerBlock;
  const std::uint32_t first_equation = equation_index_of_block[block];
  if (place_in_block == 0) {
    first_equation_of_block[block] = first_equation;
  }
  if (!ComputeHasEquation(call.cells[cell_place].content)) {
    equation_of_cell[cell_place] = kNoEquation;
    return kNoFailureKey;
  }
  const CellEquationResult result = ComputeCellEquationAt(call, cell_place);
  if (result.error != PressureError::kNone) {
    return ComputeEquationFailureKey(cell_place);
  }
  std::uint32_t equations_before = 0;
  const std::uint32_t first_place = block * kEquationCellsPerBlock;
  for (std::uint32_t place = first_place; place < cell_place; ++place) {
    equations_before += ComputeHasEquation(call.cells[place].content) ? 1U : 0U;
  }
  const std::uint32_t equation_index = first_equation + equations_before;
  equation_of_cell[cell_place] = equation_index;
  cell_equations[equation_index] = result.equation;
  return kNoFailureKey;
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// The failure of the equation at `cell_place` when `failure_key` is its key, else a failure with error kNone.
FLUIDITY_CPU_AND_GPU inline PressureFailure
FindEquationFailureIfKeyMatches(const EquationCall& call, std::uint32_t cell_place, std::uint64_t failure_key) {
  if (failure_key != ComputeEquationFailureKey(cell_place)) {
    return {};
  }
  const CellEquationResult result = ComputeCellEquationAt(call, cell_place);
  if (result.error == PressureError::kNone) {
    return {};
  }
  return ToEquationItemFailure(result.error, result.magnitude, cell_place);
}

// The choice of the connection pass for the face piece at `face_place`: writes flags[face_place], 1 for a piece that is
// a connection and 0 for any other, and returns the key of the piece's failure (ComputeConnectionFailureKey) or
// kNoFailureKey. With `blob_of_connection` (null: none) it also writes that array's entry for the face place: the
// sealed gas blob of a blob connection, kNoBlob for every other place, as the CPU's connection pass does.
// clang-tidy: the flags and the blobs are two arrays of the call, named for what they hold.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline std::uint64_t ApplyConnectionChoiceAt(
    const EquationCall& call,
    std::uint32_t face_place,
    std::uint32_t* flags,
    std::uint32_t* blob_of_connection = nullptr
) {
  const ConnectionResult result = ComputeConnectionAt(call, face_place);
  if (result.error != PressureError::kNone) {
    flags[face_place] = 0;
    return ComputeConnectionFailureKey(face_place);
  }
  flags[face_place] = result.is_connection ? 1U : 0U;
  if (blob_of_connection != nullptr) {
    blob_of_connection[face_place] = result.is_connection ? result.sealed_gas_blob : kNoBlob;
  }
  return kNoFailureKey;
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// Counts the connections among the face places of cell block `block`: the sum of its 240 flags.
FLUIDITY_CPU_AND_GPU inline std::uint32_t
ComputeConnectionCountOfBlockAt(const std::uint32_t* flags, std::uint32_t block) {
  const std::uint32_t first_place = block * kEquationFacesPerBlock;
  std::uint32_t count = 0;
  for (std::uint32_t place_in_block = 0; place_in_block < kEquationFacesPerBlock; ++place_in_block) {
    count += flags[first_place + place_in_block];
  }
  return count;
}

// Says whether `connection` carries a surface tension term: a pressure_jump other than 0, or, at an air end (an end
// with no equation), a surface tension with air times the curvature at the crossing that is not 0. The second term is
// part of reference_pressure, so it is recomputed here from the same two factors ApplyAirEndTerms multiplies
// (ComputeCurvatureOfAirEnd). A flat surface has curvature 0 and
// no term, however large the surface tension is. `cell_equations` are the equations of the call, by equation index.
FLUIDITY_CPU_AND_GPU inline bool ComputeHasSurfaceTensionTerm(
    const EquationCall& call,
    const CellEquation* cell_equations,
    const CellConnection& connection
) noexcept {
  if (connection.pressure_jump != 0.0) {
    return true;
  }
  const bool has_low_equation = connection.equation_low != kNoEquation;
  const bool has_high_equation = connection.equation_high != kNoEquation;
  const bool is_air_end = has_low_equation != has_high_equation;
  if (!is_air_end) {
    return false;
  }
  const std::uint32_t liquid_equation = has_low_equation ? connection.equation_low : connection.equation_high;
  const std::uint32_t liquid_cell = cell_equations[liquid_equation].cell_index.value;
  const grid::FacePlaceIndex face = connection.face_piece_index;
  const std::uint32_t cell_low = grid::FindCellLow(call.tables, face).value;
  const std::uint32_t cell_high = grid::FindCellHigh(call.tables, face).value;
  const std::uint32_t air_cell = has_low_equation ? cell_high : cell_low;
  const double curvature_at_crossing = ComputeCurvatureOfAirEnd(call, liquid_cell, air_cell);
  const double surface_tension_term = call.surface_tension_with_air * curvature_at_crossing;
  return surface_tension_term != 0.0;
}

// Counts the connections with a surface tension term (ComputeHasSurfaceTensionTerm) among those of chunk `chunk`: the
// connections at index chunk x kEquationFacesPerBlock up to the next chunk or `connection_count`, whichever is first.
// A chunk past the last connection counts 0. There are as many chunks as cell blocks, since a block has at most
// kEquationFacesPerBlock connections.
// clang-tidy: the number of connections and the chunk are two counts, in that order.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline std::uint32_t ComputeSurfaceTensionTermCountOfChunkAt(
    const EquationCall& call,
    const CellEquation* cell_equations,
    const CellConnection* connections,
    std::uint32_t connection_count,
    std::uint32_t chunk
) noexcept {
  const std::uint32_t first_connection = chunk * kEquationFacesPerBlock;
  std::uint32_t count = 0;
  for (std::uint32_t place_in_chunk = 0; place_in_chunk < kEquationFacesPerBlock; ++place_in_chunk) {
    const std::uint32_t connection_index = first_connection + place_in_chunk;
    if (connection_index >= connection_count) {
      break;
    }
    if (ComputeHasSurfaceTensionTerm(call, cell_equations, connections[connection_index])) {
      ++count;
    }
  }
  return count;
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// Writes the connection of the face piece at `face_place` to its place in the list: the exclusive prefix sum of the
// block counts (`connection_index_of_block`) plus the flags set before it in its block. A piece with flag 0 writes
// nothing. Returns kInternalFaultFailureKey when the flag says connection and the piece is none (the choice and this
// step compute one function), else kNoFailureKey.
// clang-tidy: adjacent parameters of one type name different arrays or counts, in the order of the call.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline std::uint64_t ApplyConnectionEntryAt(
    const EquationCall& call,
    const std::uint32_t* flags,
    const std::uint32_t* connection_index_of_block,
    std::uint32_t face_place,
    CellConnection* connections
) {
  if (flags[face_place] == 0) {
    return kNoFailureKey;
  }
  const std::uint32_t block = face_place / kEquationFacesPerBlock;
  std::uint32_t connection_index = connection_index_of_block[block];
  for (std::uint32_t place = block * kEquationFacesPerBlock; place < face_place; ++place) {
    connection_index += flags[place];
  }
  const ConnectionResult result = ComputeConnectionAt(call, face_place);
  if (result.error != PressureError::kNone || !result.is_connection) {
    return kInternalFaultFailureKey;
  }
  connections[connection_index] = result.connection;
  return kNoFailureKey;
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// The failure of the connection of the face piece at `face_place` when `failure_key` is its key, else error kNone.
FLUIDITY_CPU_AND_GPU inline PressureFailure
FindConnectionFailureIfKeyMatches(const EquationCall& call, std::uint32_t face_place, std::uint64_t failure_key) {
  if (failure_key != ComputeConnectionFailureKey(face_place)) {
    return {};
  }
  const ConnectionResult result = ComputeConnectionAt(call, face_place);
  if (result.error == PressureError::kNone) {
    return {};
  }
  return ToConnectionItemFailure(result.error, result.magnitude, face_place);
}

// Finds the connection of the face piece at `face_place` in the connections sorted by face_piece_index (binary search),
// or null when the piece is no connection.
FLUIDITY_CPU_AND_GPU inline const CellConnection*
FindConnectionAt(const CellConnection* connections, std::uint32_t connection_count, std::uint32_t face_place) noexcept {
  std::uint32_t low = 0;
  std::uint32_t high = connection_count;
  while (low < high) {
    const std::uint32_t middle = low + ((high - low) / 2);
    if (connections[middle].face_piece_index.value < face_place) {
      low = middle + 1;
    } else {
      high = middle;
    }
  }
  const bool is_found = low < connection_count && connections[low].face_piece_index.value == face_place;
  return is_found ? &connections[low] : nullptr;
}

// What the balance of one equation found: the error and the face place of the first piece, in ascending face place,
// that stopped it.
struct BalanceResult {
  PressureError error = PressureError::kNone;
  double magnitude = 0;  // The offending value when error is not kNone.
  std::uint32_t face_place = grid::kNoIndex;  // The failing piece.
};

// Sums the face pieces of the equation `equation_index` into its flow imbalance and own weight, in ascending face
// place: the same additions, in the same order, that ApplyFacePieceToBalances does to this equation over every face
// place. The equation's own_weight starts as its squeeze allowance and its flow_imbalance_before_pressure at 0.
// `connections` is the connection list, sorted by face_piece_index, which says which pieces add their
// flow_per_pressure. Writes only this equation, so no two threads write one value. Fails: the failures of
// ComputeFlowOfPiece, at the first failing piece; kInternalFault at a piece of the cell that has
//        no end at this equation (the tables contradict themselves)
// clang-tidy: adjacent parameters of one type name different arrays or counts, in the order of the call.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline BalanceResult ApplyPiecesToBalanceOfEquation(
    const EquationCall& call,
    const CellConnection* connections,
    std::uint32_t connection_count,
    std::uint32_t equation_index,
    CellEquation* cell_equations
) {
  CellEquation& equation = cell_equations[equation_index];
  double flow_imbalance = 0.0;
  double own_weight = equation.squeeze_allowance;
  const grid::CellFacePieces pieces = grid::FindFacePieces(call.tables, equation.cell_index);
  for (int piece = 0; piece < pieces.count; ++piece) {
    const std::uint32_t face_place = pieces.faces[piece].value;
    const PieceFlow piece_flow = ComputeFlowOfPiece(call, face_place);
    if (piece_flow.error != PressureError::kNone) {
      return {.error = piece_flow.error, .magnitude = piece_flow.magnitude, .face_place = face_place};
    }
    const bool is_low = piece_flow.ends.equation_low == equation_index;
    const bool is_high = piece_flow.ends.equation_high == equation_index;
    if (!piece_flow.has_equation_end || (!is_low && !is_high)) {
      return {
          .error = PressureError::kInternalFault,
          .magnitude = static_cast<double>(face_place),
          .face_place = face_place,
      };
    }
    flow_imbalance = is_low ? flow_imbalance - piece_flow.flow : flow_imbalance + piece_flow.flow;
    const CellConnection* connection = FindConnectionAt(connections, connection_count, face_place);
    if (connection != nullptr) {
      own_weight = own_weight + connection->flow_per_pressure;
    }
  }
  equation.flow_imbalance_before_pressure = flow_imbalance;
  equation.own_weight = own_weight;
  return {};
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// The failure of the balances of the face piece at `face_place` when `failure_key` is its key
// (ComputeBalanceFailureKey), else error kNone.
FLUIDITY_CPU_AND_GPU inline PressureFailure
FindBalanceFailureIfKeyMatches(const EquationCall& call, std::uint32_t face_place, std::uint64_t failure_key) {
  if (failure_key != ComputeBalanceFailureKey(face_place)) {
    return {};
  }
  const PieceFlow piece_flow = ComputeFlowOfPiece(call, face_place);
  if (piece_flow.error == PressureError::kNone) {
    return {};
  }
  return ToConnectionItemFailure(piece_flow.error, piece_flow.magnitude, face_place);
}

// Checks that the flow imbalance and the own weight of one equation are finite: a sum of finite pieces can overflow.
// Fails: kNotFinite  one of the two is not finite (magnitude the value; the flow imbalance is checked first)
FLUIDITY_CPU_AND_GPU inline PieceCheck CheckBalanceSumsOfEquation(const CellEquation& cell) noexcept {
  if (!math::IsFinite(cell.flow_imbalance_before_pressure)) {
    return {.error = PressureError::kNotFinite, .magnitude = cell.flow_imbalance_before_pressure};
  }
  if (!math::IsFinite(cell.own_weight)) {
    return {.error = PressureError::kNotFinite, .magnitude = cell.own_weight};
  }
  return {};
}

// The failure of the sums of the cell at `cell_place` when `failure_key` is its key (ComputeBalanceSumFailureKey), else
// error kNone.
FLUIDITY_CPU_AND_GPU inline PressureFailure FindBalanceSumFailureIfKeyMatches(
    const CellEquation* cell_equations,
    const std::uint32_t* equation_of_cell,
    std::uint32_t cell_place,
    std::uint64_t failure_key
) {
  if (failure_key != ComputeBalanceSumFailureKey(cell_place) || equation_of_cell[cell_place] == kNoEquation) {
    return {};
  }
  const PieceCheck checked = CheckBalanceSumsOfEquation(cell_equations[equation_of_cell[cell_place]]);
  if (checked.error == PressureError::kNone) {
    return {};
  }
  return ToEquationItemFailure(checked.error, checked.magnitude, cell_place);
}

// ---- The blobs ----

// Packs the two equations of one join (two cells that push one free solid) into one 64-bit word: low in the low half.
FLUIDITY_CPU_AND_GPU constexpr std::uint64_t
ToJoinPair(std::uint32_t first_equation, std::uint32_t second_equation) noexcept {
  return (std::uint64_t{second_equation} << 32U) | std::uint64_t{first_equation};
}

// Lowers the labels of the two equations of a join to the smaller of the two, through `lower_label` (an atomic minimum
// on the device, PlainLabelLowering for one thread at a time). Returns true when a label was lowered.
template <typename LowerLabel>
FLUIDITY_CPU_AND_GPU inline bool
ApplyJoinedPairAt(std::uint32_t* labels, std::uint64_t join_pair, LowerLabel lower_label) {
  const auto first_equation = static_cast<std::uint32_t>(join_pair & 0xFFFFFFFFULL);
  const auto second_equation = static_cast<std::uint32_t>(join_pair >> 32U);
  const bool is_first_lowered = ApplySmallestLabel(labels, first_equation, &second_equation, 1, lower_label);
  const bool is_second_lowered = ApplySmallestLabel(labels, second_equation, &first_equation, 1, lower_label);
  return is_first_lowered || is_second_lowered;
}

// Lowers the labels of the two ends of `connection` when both are equations: the connections between two equation cells
// join them, an air end joins nothing. Returns true when a label was lowered.
template <typename LowerLabel>
FLUIDITY_CPU_AND_GPU inline bool
ApplyJoinedConnectionAt(std::uint32_t* labels, const CellConnection& connection, LowerLabel lower_label) {
  if (connection.equation_low == kNoEquation || connection.equation_high == kNoEquation) {
    return false;
  }
  return ApplyJoinedPairAt(labels, ToJoinPair(connection.equation_low, connection.equation_high), lower_label);
}

// Says whether the equation is the label of its own blob: its label is its own index.
FLUIDITY_CPU_AND_GPU constexpr bool ComputeIsBlobRootAt(const std::uint32_t* labels, std::uint32_t equation) noexcept {
  return labels[equation] == equation;
}

// Numbers the blob of `equation` after the label passes settled: the blob index is the count of roots below the label
// (`root_index`, the exclusive prefix sum of the root flags), the same index the CPU's numbering gives, since the
// roots ascend with the equations. A root also starts its PressureBlob: first cell, class kSealed, no volume. Returns
// kInternalFaultFailureKey for a label above its equation or one that is no root, which settled labels never are.
// clang-tidy: adjacent parameters of one type name different arrays or counts, in the order of the call.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline std::uint64_t ApplyBlobNumberAt(
    const std::uint32_t* labels,
    const std::uint32_t* root_index,
    std::uint32_t equation,
    CellEquation* cell_equations,
    PressureBlob* blobs
) {
  const std::uint32_t label = labels[equation];
  if (label > equation || labels[label] != label) {
    return kInternalFaultFailureKey;
  }
  const std::uint32_t blob = root_index[label];
  cell_equations[equation].blob_index = blob;
  if (label == equation) {
    blobs[blob] = PressureBlob{.first_cell_index = cell_equations[equation].cell_index};
  }
  return kNoFailureKey;
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// The rank of a class: 0 for the strongest. A blob takes the smallest rank its connections and cells offer, an integer
// minimum, so the class does not depend on the order of the threads.
FLUIDITY_CPU_AND_GPU constexpr std::uint32_t ToBlobRank(BlobClass blob_class) noexcept {
  return static_cast<std::uint32_t>(blob_class);
}

// The class of a rank (a rank above the weakest is the weakest).
FLUIDITY_CPU_AND_GPU constexpr BlobClass ToBlobClass(std::uint32_t blob_rank) noexcept {
  if (blob_rank == ToBlobRank(BlobClass::kHasReferencePressure)) {
    return BlobClass::kHasReferencePressure;
  }
  return blob_rank == ToBlobRank(BlobClass::kCanBeSqueezed) ? BlobClass::kCanBeSqueezed : BlobClass::kSealed;
}

// The blob of the equation at the one equation end of `connection` when its other end is an air end, else kNoBlob.
FLUIDITY_CPU_AND_GPU inline std::uint32_t
FindBlobOfAirEndAt(const CellConnection& connection, const CellEquation* cell_equations) noexcept {
  const bool is_low_air = connection.equation_low == kNoEquation;
  const bool is_high_air = connection.equation_high == kNoEquation;
  if (is_low_air == is_high_air) {
    return kNoBlob;
  }
  const std::uint32_t equation = is_low_air ? connection.equation_high : connection.equation_low;
  return cell_equations[equation].blob_index;
}

// Says whether position `position` of the equations listed by blob (BuildGroupsByDestination: ascending blob, each in
// ascending equation) starts a run: the first position of a blob, or of a cell block within the blob. A run is the
// equations of one blob in one cell block, which is one partial of the blob's sum (design step 20).
FLUIDITY_CPU_AND_GPU inline bool ComputeIsBlobRunStartAt(
    const CellEquation* cell_equations,
    const std::uint32_t* order_by_blob,
    std::uint32_t position
) noexcept {
  if (position == 0) {
    return true;
  }
  const CellEquation& current = cell_equations[order_by_blob[position]];
  const CellEquation& previous = cell_equations[order_by_blob[position - 1]];
  const bool is_other_blob = current.blob_index != previous.blob_index;
  const bool is_other_block =
      (current.cell_index.value / kEquationCellsPerBlock) != (previous.cell_index.value / kEquationCellsPerBlock);
  return is_other_blob || is_other_block;
}

// The partial of the run that starts at `position`: the `values` of its equations in ascending equation, one running
// sum that starts at +0.0, in the unit of the values. The run ends where the blob or the cell block changes or the list
// ends. Requires: ComputeIsBlobRunStartAt is true at `position`. clang-tidy: the number of equations and the position
// are two counts of the list, in that order. NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline double ComputeRunPartialOfBlobAt(
    const CellEquation* cell_equations,
    const std::uint32_t* order_by_blob,
    std::uint32_t equation_count,
    const double* values,
    std::uint32_t position
) noexcept {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  const CellEquation& first = cell_equations[order_by_blob[position]];
  const std::uint32_t blob = first.blob_index;
  const std::uint32_t block = first.cell_index.value / kEquationCellsPerBlock;
  double run_partial = 0.0;
  for (std::uint32_t entry = position; entry < equation_count; ++entry) {
    const std::uint32_t equation = order_by_blob[entry];
    const CellEquation& member = cell_equations[equation];
    if (member.blob_index != blob || (member.cell_index.value / kEquationCellsPerBlock) != block) {
      break;
    }
    run_partial += values[equation];
  }
  return run_partial;
}

// The total of one blob: math::TreeSum over its run partials, the entries [first_run, end_run) of `run_partials`, in
// ascending cell block. A blob with no run has the total +0.0.
FLUIDITY_CPU_AND_GPU inline double
ComputeTotalOfBlobAt(const double* run_partials, std::uint32_t first_run, std::uint32_t end_run) noexcept {
  return math::TreeSum(run_partials + first_run, end_run - first_run);
}

// Computes the right-hand side of the equation `equation_index` (m3/s) for the GPU half: the same terms, in the same
// order, as ComputeRightHandSideOfRow, which ApplyConnectionToRightHandSides builds for every equation in one pass over
// the connections. Here one thread visits the pieces of its own cell in ascending face place and adds the term of each
// connection it has an end of: start, then for each connection - s flow_per_pressure pressure_jump and, at an air end,
// + flow_per_pressure reference_pressure.
FLUIDITY_CPU_AND_GPU inline double ComputeRightHandSideOfEquation(
    const EquationCall& call,
    const CellConnection* connections,
    std::uint32_t connection_count,
    const CellEquation* cell_equations,
    std::uint32_t equation_index
) {
  const CellEquation& equation = cell_equations[equation_index];
  double rhs = ComputeStartOfRightHandSide(equation);
  const grid::CellFacePieces pieces = grid::FindFacePieces(call.tables, equation.cell_index);
  for (int piece = 0; piece < pieces.count; ++piece) {
    const CellConnection* connection = FindConnectionAt(connections, connection_count, pieces.faces[piece].value);
    if (connection == nullptr) {
      continue;
    }
    if (connection->equation_low == equation_index) {
      const double side = 1.0;
      rhs = rhs - (side * connection->flow_per_pressure * connection->pressure_jump);
      if (connection->equation_high == kNoEquation) {
        rhs = rhs + (connection->flow_per_pressure * connection->reference_pressure);
      }
    } else if (connection->equation_high == equation_index) {
      const double side = -1.0;
      rhs = rhs - (side * connection->flow_per_pressure * connection->pressure_jump);
      if (connection->equation_low == kNoEquation) {
        rhs = rhs + (connection->flow_per_pressure * connection->reference_pressure);
      }
    }
  }
  return rhs;
}

// The right-hand side step of the blob rates for `equation`: writes values[equation] = its right-hand side when its
// blob is kSealed, else 0 (a blob of another class reports a rate of 0). A right-hand side that is not finite in a
// kSealed blob is kept and returns the key of its cell (ComputeBlobRightHandSideFailureKey of the cell place, pass
// kPassBlobRightHandSides; the blob's total has its own pass, kPassBlobs).
FLUIDITY_CPU_AND_GPU inline std::uint64_t ApplyRightHandSideAt(
    const EquationCall& call,
    const CellConnection* connections,
    std::uint32_t connection_count,
    const CellEquation* cell_equations,
    const PressureBlob* blobs,
    std::uint32_t equation_index,
    double* values
) {
  const CellEquation& equation = cell_equations[equation_index];
  const double rhs =
      ComputeRightHandSideOfEquation(call, connections, connection_count, cell_equations, equation_index);
  const bool is_sealed = blobs[equation.blob_index].blob_class == BlobClass::kSealed;
  if (is_sealed && !math::IsFinite(rhs)) {
    values[equation_index] = rhs;
    return ComputeBlobRightHandSideFailureKey(equation.cell_index.value);
  }
  values[equation_index] = is_sealed ? rhs : 0.0;
  return kNoFailureKey;
}

// The failure of the right-hand side of the cell at `cell_place` when `failure_key` is its key and the value kept in
// `values` is not finite, else error kNone: kNotFinite at the cell, the value as magnitude.
FLUIDITY_CPU_AND_GPU inline PressureFailure FindBlobCellFailureIfKeyMatches(
    const std::uint32_t* equation_of_cell,
    const double* values,
    std::uint32_t cell_place,
    std::uint64_t failure_key
) {
  const std::uint32_t equation = equation_of_cell[cell_place];
  if (failure_key != ComputeBlobRightHandSideFailureKey(cell_place) || equation == kNoEquation
      || math::IsFinite(values[equation])) {
    return {};
  }
  return ToEquationItemFailure(PressureError::kNotFinite, values[equation], cell_place);
}

// Whether a blob's rate above its limit is a failure: kChecked when the build checks it (SealedBlobCheck::kWhenBuilt)
// or ApplyAddedVolumeRate does (kWhenRatesApplied), else a rate above the limit is only recorded.
enum class MismatchCheck : std::uint8_t {
  kChecked,
  kNotChecked,
};

// Says whether a blob's check is a failure: its rate is not finite, or above the limit while the mismatch is checked.
FLUIDITY_CPU_AND_GPU constexpr bool
ComputeIsBlobCheckFailure(PressureError error, MismatchCheck mismatch_check) noexcept {
  return error == PressureError::kNotFinite
      || (error == PressureError::kSealedBlobVolumeMismatch && mismatch_check == MismatchCheck::kChecked);
}

// The rate step of one blob: sets incompatible_volume_rate = `total` (the blob's sum of right-hand sides) for a kSealed
// blob, else 0, and checks a kSealed blob (ComputeSealedBlobError). Returns the key of the blob's failure
// (ComputeBlobFailureKey of its first cell place) or kNoFailureKey.
// clang-tidy: adjacent parameters of one type name different arrays or counts, in the order of the call.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline std::uint64_t ApplyBlobRateAt(
    PressureBlob* blobs,
    std::uint32_t blob,
    double total,
    double max_volume_error_rate,
    MismatchCheck mismatch_check
) {
  const bool is_sealed = blobs[blob].blob_class == BlobClass::kSealed;
  blobs[blob].incompatible_volume_rate = is_sealed ? total : 0.0;
  if (!is_sealed) {
    return kNoFailureKey;
  }
  const PressureError error = ComputeSealedBlobError(blobs[blob], max_volume_error_rate);
  if (!ComputeIsBlobCheckFailure(error, mismatch_check)) {
    return kNoFailureKey;
  }
  return ComputeBlobFailureKey(blobs[blob].first_cell_index.value);
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// The failure of the blob whose first cell is `first_cell_place` when `failure_key` is its key, else error kNone.
// clang-tidy: the arrays, the limit and the key follow the order of ApplyBlobRateAt.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline PressureFailure FindBlobFailureIfKeyMatches(
    const PressureBlob* blobs,
    const CellEquation* cell_equations,
    const std::uint32_t* equation_of_cell,
    std::uint32_t first_cell_place,
    double max_volume_error_rate,
    MismatchCheck mismatch_check,
    std::uint64_t failure_key
) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  const std::uint32_t equation = equation_of_cell[first_cell_place];
  if (failure_key != ComputeBlobFailureKey(first_cell_place) || equation == kNoEquation) {
    return {};
  }
  const PressureBlob& blob = blobs[cell_equations[equation].blob_index];
  if (blob.blob_class != BlobClass::kSealed || blob.first_cell_index.value != first_cell_place) {
    return {};
  }
  const PressureError error = ComputeSealedBlobError(blob, max_volume_error_rate);
  if (!ComputeIsBlobCheckFailure(error, mismatch_check)) {
    return {};
  }
  return ToBlobItemFailure(
      error,
      blob.incompatible_volume_rate,
      max_volume_error_rate * blob.filled_volume,
      first_cell_place
  );
}

// ---- ApplyAddedVolumeRate and ComputeBlobOfCell ----

// The check of the added volume rate of `equation_index` (kPassAddedRates, cell place): it must be finite. Returns the
// key of the cell or kNoFailureKey.
FLUIDITY_CPU_AND_GPU inline std::uint64_t ApplyAddedRateCheckAt(
    const CellEquation* cell_equations,
    const double* added_volume_rate,
    std::uint32_t equation_index
) {
  const std::uint32_t cell_place = cell_equations[equation_index].cell_index.value;
  if (math::IsFinite(added_volume_rate[cell_place])) {
    return kNoFailureKey;
  }
  return ToPressureFailureKey(kPassAddedRates, cell_place, 0, 1);
}

// The failure of the added volume rate at `cell_place` when `failure_key` is its key, else error kNone: kBadInput at
// the cell, the rate as magnitude.
FLUIDITY_CPU_AND_GPU inline PressureFailure
FindAddedRateFailureIfKeyMatches(const double* added_volume_rate, std::uint32_t cell_place, std::uint64_t failure_key) {
  const bool is_this_item = failure_key == ToPressureFailureKey(kPassAddedRates, cell_place, 0, 1);
  if (!is_this_item || math::IsFinite(added_volume_rate[cell_place])) {
    return {};
  }
  return ToEquationItemFailure(PressureError::kBadInput, added_volume_rate[cell_place], cell_place);
}

// The blob of one cell place for ComputeBlobOfCell (kPassBlobOfCells, cell place): kNoBlob for a cell without an
// equation, else the blob_index of its equation, which must be below `blob_count`. Writes blob_of_cell[cell_place] and
// returns kNoFailureKey, or returns the cell's key for an equation past `equation_count` or a blob past the list.
// clang-tidy: adjacent parameters of one type name different arrays or counts, in the order of the call.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline std::uint64_t ApplyBlobOfCellAt(
    const std::uint32_t* equation_of_cell,
    const CellEquation* cell_equations,
    std::uint32_t equation_count,
    std::uint32_t blob_count,
    std::uint32_t cell_place,
    std::uint32_t* blob_of_cell
) {
  const std::uint32_t equation = equation_of_cell[cell_place];
  if (equation == kNoEquation) {
    blob_of_cell[cell_place] = kNoBlob;
    return kNoFailureKey;
  }
  const std::uint32_t blob = equation < equation_count ? cell_equations[equation].blob_index : kNoBlob;
  if (blob >= blob_count) {
    return ToPressureFailureKey(kPassBlobOfCells, cell_place, 0, 1);
  }
  blob_of_cell[cell_place] = blob;
  return kNoFailureKey;
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// The failure of the cell at `cell_place` when `failure_key` is its key, else error kNone: kInternalFault with the blob
// index as magnitude.
// clang-tidy: adjacent parameters of one type name different arrays or counts, in the order of the call.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline PressureFailure FindBlobOfCellFailureIfKeyMatches(
    const std::uint32_t* equation_of_cell,
    const CellEquation* cell_equations,
    std::uint32_t equation_count,
    std::uint32_t cell_place,
    std::uint64_t failure_key
) {
  const std::uint32_t equation = equation_of_cell[cell_place];
  if (failure_key != ToPressureFailureKey(kPassBlobOfCells, cell_place, 0, 1) || equation == kNoEquation) {
    return {};
  }
  const std::uint32_t blob = equation < equation_count ? cell_equations[equation].blob_index : kNoBlob;
  return ToEquationItemFailure(PressureError::kInternalFault, static_cast<double>(blob), cell_place);
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// ---- The list of material boundaries on the GPU, and the equation indexes of a geometry alone ----

// The pass of the check of the list of material boundaries (the index of the entry in the list). A stage of its own,
// before every pass of the build, so its key number does not meet kPassEquations.
inline constexpr std::uint32_t kPassBoundaryList = 1;
static_assert(kPassBoundaryList < kFailureKeyPassLimit);

// The failure key of the entry `entry_index` of the list of material boundaries (pass kPassBoundaryList). The
// entry index orders the keys as the CPU's walk over the list does, which stops at the first entry that fails.
FLUIDITY_CPU_AND_GPU constexpr std::uint64_t ComputeBoundaryListFailureKey(std::uint64_t entry_index) noexcept {
  return ToPressureFailureKey(kPassBoundaryList, entry_index, 0, 1);
}

// Checks the entry `entry_index` of the list `boundaries`, which must be sorted by face_piece_index, strictly
// ascending, each below `face_place_count`: the entry fails when its face place is not below the face places of the
// grid, or is not above the face place of the entry before it. Returns its key
// (ComputeBoundaryListFailureKey) or kNoFailureKey. An entry is compared with the entry before it as the list
// holds it, so when an entry fails the first failing entry of the list is the one with the smallest key.
// clang-tidy: the entry index and the number of face places are an index and a count, in that order.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline std::uint64_t ApplyBoundaryListCheckAt(
    const MaterialBoundary* boundaries,
    std::uint32_t entry_index,
    std::uint32_t face_place_count
) noexcept {
  const std::uint32_t face_place = boundaries[entry_index].face_piece_index.value;
  const bool is_in_order = entry_index == 0 || face_place > boundaries[entry_index - 1].face_piece_index.value;
  if (face_place >= face_place_count || !is_in_order) {
    return ComputeBoundaryListFailureKey(entry_index);
  }
  return kNoFailureKey;
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// The failure of the entry `entry_index` when `failure_key` is its key, else error kNone: kBadInput at the entry's face
// piece, with the face place as magnitude, as the CPU's walk reports it.
FLUIDITY_CPU_AND_GPU inline PressureFailure FindBoundaryListFailureIfKeyMatches(
    const MaterialBoundary* boundaries,
    std::uint32_t entry_index,
    std::uint64_t failure_key
) noexcept {
  if (failure_key != ComputeBoundaryListFailureKey(entry_index)) {
    return {};
  }
  const std::uint32_t face_place = boundaries[entry_index].face_piece_index.value;
  return ToConnectionItemFailure(PressureError::kBadInput, static_cast<double>(face_place), face_place);
}

// ComputeEquationIndexes on the GPU keeps no scratch of its own: it uses the output `equation_of_cell`, in three
// launches, and the three steps below are what they do. The first cell place of each cell block holds, in turn, the
// block's count of equation cells, then (after the one-thread sum) the index of the block's first equation, and its
// own thread alone reads and then overwrites it, so no two threads share an entry.

// Writes the count of equation cells of cell block `block` at its first cell place, equation_of_cell[block x 64].
FLUIDITY_CPU_AND_GPU inline void
WriteEquationCountOfBlockAt(const CellGeometry* cells, std::uint32_t block, std::uint32_t* equation_of_cell) {
  equation_of_cell[std::size_t{block} * kEquationCellsPerBlock] = ComputeEquationCountOfBlockAt(cells, block);
}

// One thread: turns the counts at the first cell places of the `block_count` blocks into their exclusive prefix sums,
// in ascending block, and writes the total, the number of equations, at cell place 1 (the place of no count). Returns
// the total. Requires: block_count is at least 1 (the total is written at cell place 1 whatever block_count is).
FLUIDITY_CPU_AND_GPU inline std::uint32_t
ApplyEquationCountsToOffsets(std::uint32_t* equation_of_cell, std::uint32_t block_count) {
  std::uint32_t equations_before = 0;
  for (std::uint32_t block = 0; block < block_count; ++block) {
    const std::size_t first_place = std::size_t{block} * kEquationCellsPerBlock;
    const std::uint32_t count = equation_of_cell[first_place];
    equation_of_cell[first_place] = equations_before;
    equations_before += count;
  }
  equation_of_cell[1] = equations_before;
  return equations_before;
}

// Numbers the cells of cell block `block`: reads the index of the block's first equation from its first cell place,
// then writes, in ascending cell place, the index of each cell that has an equation and kNoEquation for the others.
FLUIDITY_CPU_AND_GPU inline void
ApplyEquationIndexesOfBlockAt(const CellGeometry* cells, std::uint32_t block, std::uint32_t* equation_of_cell) {
  const std::size_t first_place = std::size_t{block} * kEquationCellsPerBlock;
  std::uint32_t equation_index = equation_of_cell[first_place];
  for (std::size_t place = first_place; place < first_place + kEquationCellsPerBlock; ++place) {
    if (ComputeHasEquation(cells[place].content)) {
      equation_of_cell[place] = equation_index;
      ++equation_index;
    } else {
      equation_of_cell[place] = kNoEquation;
    }
  }
}

}  // namespace fluidity::pressure
