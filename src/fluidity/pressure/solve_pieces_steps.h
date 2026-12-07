// The per-item steps of the pieces of the pressure solve: face inertia, push, velocity change, flow, own weight and
// volume error of one connection or one cell.
//
// Purpose: give each connection and each equation cell of the solve pieces (pressure/flow_imbalance.h and
//   pressure/coupled_solve_pieces.h) one function, so the CPU loops and the later GPU half write the same numbers and
//   find the same first failure.
//
// Idea: the equations hold, for each connection, how much its velocity and flow change per pascal. A piece asks one
//   question of every connection: what push do these pressures give the liquid of the face piece (a push is a change
//   of momentum, in N s), by how much does its velocity change, how much flows through it. A cell then adds up the
//   answers of its connections. The pieces take the pressure as a number for each cell place, so the pressure of an
//   equation end is read at the cell place of its equation, and the pressure of an end that is no equation cell is the
//   reference pressure of the connection, or 0 when the given terms are left out (GivenTerms).
//   Example: a connection of open area 0.0025 m2 and velocity_per_pressure 2e-5 (m/s)/Pa in a step of 0.001 s, with 100
//   Pa in its low cell and 40 Pa in its high cell, no jump: push = 0.001 x 0.0025 x 60 = 1.5e-4 N s, face inertia =
//   0.001 x 0.0025 / 2e-5 = 0.125 kg, velocity change = 1.5e-4 / 0.125 = 1.2e-3 m/s = 2e-5 x 60.
//
// Words:
//   push           N s. What the pressures change in the momentum of the liquid in one face piece in one step: step
//                  duration x open area x (p_low - p_high + pressure_jump).
//   face inertia   kg. The mass of the liquid of a connection that one push accelerates: open area x pressure
//                  distance x face density.
//   given terms    the part of an input that does not depend on the unknown pressure and velocity: the reference
//                  pressures, the pressure jumps, the solid volume rates, the added volume rate and the carried
//                  pressure. GivenTerms::kLeftOut drops them, for a search direction.
// Owns:    GivenTerms, kPassSolveFacePieces, kPassSolveCells, ComputeSolveFacePieceFailureKey,
//          ComputeSolveCellFailureKey, PieceValue, ComputePressureAtEnd, ComputeFaceInertiaOfConnection,
//          ComputePushOfConnection, ComputeVelocityChangeOfConnection, ComputeOpenFlowOfConnection,
//          ComputeFlowChangeOfConnection, ApplyFlowToEnds, ComputeOwnWeightTermOfConnection, ApplyTermToEnds,
//          ComputeVolumeErrorOfEquation, ComputeCheckedSum, kPassCheckCells, ComputeCheckCellFailureKey,
//          ComputeVolumeErrorRate, ComputeIsAboveVolumeErrorLimit
// Uses:    FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h), math::IsFinite (base/scalar_math.h), CellEquation,
//          CellConnection, kNoEquation (pressure/pressure_equation_types.h),
//          EquationArrays (pressure/pressure_equations_steps.h),
//          ComputeVolumeErrorOfCell (pressure/cell_equation_math.h), PressureError (pressure/pressure_error.h),
//          ToPressureFailureKey, kFailureKeyPassLimit (pressure/pressure_status_record.h)
// Used by: the CPU half of the solve pieces (pressure/solve_pieces_cpu.cc) and its tests
// Read:    docs/method-paper/fluidity-method.typ <sec-pressure-solve>

#pragma once

#include <cstdint>

#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/pressure/cell_equation_math.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations_steps.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_status_record.h"

namespace fluidity::pressure {

// Which part of the input a piece counts.
enum class GivenTerms : std::uint8_t {
  kIncluded,  // The physical candidate: reference pressures, jumps, solid volume rates, added volume rate and
              // carried pressure all count.
  kLeftOut,  // A search direction: only the part that is linear in the pressure and velocity passed in.
};

// The passes of the items of one piece, as the failure key names them, in the order the CPU half runs them: the
// connections (face place of the connection's face piece), then the cells (cell place). A piece that writes a face
// array runs the first pass only; a piece that sums over connections runs both.
inline constexpr std::uint32_t kPassSolveFacePieces = 1;
inline constexpr std::uint32_t kPassSolveCells = 2;
static_assert(kPassSolveFacePieces < kPassSolveCells && kPassSolveCells < kFailureKeyPassLimit);

// The failure key of the connection at `face_place` (pass kPassSolveFacePieces).
FLUIDITY_CPU_AND_GPU constexpr std::uint64_t ComputeSolveFacePieceFailureKey(std::uint64_t face_place) noexcept {
  return ToPressureFailureKey(kPassSolveFacePieces, face_place, 0, 1);
}

// The failure key of the cell at `cell_place` (pass kPassSolveCells): after the key of every connection.
FLUIDITY_CPU_AND_GPU constexpr std::uint64_t ComputeSolveCellFailureKey(std::uint64_t cell_place) noexcept {
  return ToPressureFailureKey(kPassSolveCells, cell_place, 0, 1);
}

// The pass of the check of the volume errors (CheckFlowImbalance), after the passes above: the cells (cell place).
inline constexpr std::uint32_t kPassCheckCells = 3;
static_assert(kPassSolveCells < kPassCheckCells && kPassCheckCells < kFailureKeyPassLimit);

// The failure key of the cell at `cell_place` in the check of the volume errors (pass kPassCheckCells).
FLUIDITY_CPU_AND_GPU constexpr std::uint64_t ComputeCheckCellFailureKey(std::uint64_t cell_place) noexcept {
  return ToPressureFailureKey(kPassCheckCells, cell_place, 0, 1);
}

// One number of an item, or the error that stopped it.
struct PieceValue {
  PressureError error = PressureError::kNone;
  double magnitude = 0;  // The offending value when error is not kNone.
  double value = 0;  // The result when error is kNone.
};

// Gives the pressure at one end of a connection (Pa): the pressure of the end's cell when it is an equation cell,
// else the reference pressure (kIncluded) or 0 (kLeftOut).
// Requires: `equation_index` is kNoEquation or below the equation count of `arrays`; `pressure` holds a value for the
//   cell place of every equation.
//
// clang-tidy: the equation index and the reference pressure are an index and a pressure in the order of the lookup; the
// swappable-parameters check flags the two convertible numbers.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline double ComputePressureAtEnd(
    const EquationArrays& arrays,
    const double* pressure,
    std::uint32_t equation_index,
    double reference_pressure,
    GivenTerms given_terms
) noexcept {
  if (equation_index != kNoEquation) {
    return pressure[arrays.cell_equations[equation_index].cell_index.value];
  }
  return given_terms == GivenTerms::kIncluded ? reference_pressure : 0.0;
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// Computes the face inertia of a connection (kg): step_duration x open_area / velocity_per_pressure, which equals
// open_area x pressure_distance x face_density up to rounding, since velocity_per_pressure = step_duration /
// (face_density x pressure_distance); a connection does not keep its pressure distance.
// Fails: kNotFinite  the result is not finite (magnitude the result)
FLUIDITY_CPU_AND_GPU inline PieceValue
ComputeFaceInertiaOfConnection(const CellConnection& connection, double step_duration) noexcept {
  const double face_inertia = step_duration * connection.open_area / connection.velocity_per_pressure;
  if (!math::IsFinite(face_inertia)) {
    return {.error = PressureError::kNotFinite, .magnitude = face_inertia};
  }
  return {.value = face_inertia};
}

// Computes the push of a connection (N s): step_duration x open_area x (p_low - p_high + pressure_jump), with the
// reference pressure at an end that is no equation cell. With kLeftOut the reference pressure and the jump count as 0.
// Fails: kBadInput   the pressure of an equation end is not finite (magnitude the value)
//        kNotFinite  the push is not finite (magnitude the push)
FLUIDITY_CPU_AND_GPU inline PieceValue ComputePushOfConnection(
    const EquationArrays& arrays,
    const double* pressure,
    const CellConnection& connection,
    double step_duration,
    GivenTerms given_terms
) noexcept {
  const double pressure_low =
      ComputePressureAtEnd(arrays, pressure, connection.equation_low, connection.reference_pressure, given_terms);
  const double pressure_high =
      ComputePressureAtEnd(arrays, pressure, connection.equation_high, connection.reference_pressure, given_terms);
  if (!math::IsFinite(pressure_low)) {
    return {.error = PressureError::kBadInput, .magnitude = pressure_low};
  }
  if (!math::IsFinite(pressure_high)) {
    return {.error = PressureError::kBadInput, .magnitude = pressure_high};
  }
  const double pressure_jump = given_terms == GivenTerms::kIncluded ? connection.pressure_jump : 0.0;
  const double lifted_pressure_difference = pressure_low - pressure_high + pressure_jump;
  const double push = step_duration * connection.open_area * lifted_pressure_difference;
  if (!math::IsFinite(push)) {
    return {.error = PressureError::kNotFinite, .magnitude = push};
  }
  return {.value = push};
}

// Computes the change of the velocity of a connection's face piece that the pressures cause (m/s): the push of the
// kIncluded form divided by the face inertia.
// Fails: as ComputePushOfConnection; kNotFinite also when the change is not finite
FLUIDITY_CPU_AND_GPU inline PieceValue ComputeVelocityChangeOfConnection(
    const EquationArrays& arrays,
    const double* pressure,
    const CellConnection& connection,
    double step_duration
) noexcept {
  const PieceValue push = ComputePushOfConnection(arrays, pressure, connection, step_duration, GivenTerms::kIncluded);
  if (push.error != PressureError::kNone) {
    return push;
  }
  const PieceValue face_inertia = ComputeFaceInertiaOfConnection(connection, step_duration);
  if (face_inertia.error != PressureError::kNone) {
    return face_inertia;
  }
  const double velocity_change = push.value / face_inertia.value;
  if (!math::IsFinite(velocity_change)) {
    return {.error = PressureError::kNotFinite, .magnitude = velocity_change};
  }
  return {.value = velocity_change};
}

// Computes the flow of `velocity` (m/s along +axis) through the open area of a connection (m3/s along +axis).
// Fails: kBadInput   the velocity is not finite (magnitude the value)
//        kNotFinite  the flow is not finite
FLUIDITY_CPU_AND_GPU inline PieceValue
ComputeOpenFlowOfConnection(const CellConnection& connection, double velocity) noexcept {
  if (!math::IsFinite(velocity)) {
    return {.error = PressureError::kBadInput, .magnitude = velocity};
  }
  const double flow = connection.open_area * velocity;
  if (!math::IsFinite(flow)) {
    return {.error = PressureError::kNotFinite, .magnitude = flow};
  }
  return {.value = flow};
}

// Computes how much the flow through a connection changed from its velocity before pressure to `velocity` (m3/s along
// +axis): open_area x (velocity - velocity_before_pressure). The rest of the flow through the face piece, its solid
// volume rate, stays in flow_imbalance_before_pressure.
// Fails: as ComputeOpenFlowOfConnection
FLUIDITY_CPU_AND_GPU inline PieceValue
ComputeFlowChangeOfConnection(const CellConnection& connection, double velocity) noexcept {
  if (!math::IsFinite(velocity)) {
    return {.error = PressureError::kBadInput, .magnitude = velocity};
  }
  const double flow_change = connection.open_area * (velocity - connection.velocity_before_pressure);
  if (!math::IsFinite(flow_change)) {
    return {.error = PressureError::kNotFinite, .magnitude = flow_change};
  }
  return {.value = flow_change};
}

// Adds `flow` (m3/s along +axis through a connection) to the flow imbalances of its ends, by cell place: the low end
// loses it (the flow leaves the low cell), the high end gains it. A caller that visits the connections in ascending
// face_piece_index adds the flows of each cell in that order.
// Not for one thread per connection: it writes both ends, so two connections of a cell would race. The GPU half
// sums per cell, adding the cell's connections in ascending face place.
FLUIDITY_CPU_AND_GPU inline void
ApplyFlowToEnds(const EquationArrays& arrays, const CellConnection& connection, double flow, double* sums) noexcept {
  if (connection.equation_low != kNoEquation) {
    const std::uint32_t cell_place = arrays.cell_equations[connection.equation_low].cell_index.value;
    sums[cell_place] = sums[cell_place] - flow;
  }
  if (connection.equation_high != kNoEquation) {
    const std::uint32_t cell_place = arrays.cell_equations[connection.equation_high].cell_index.value;
    sums[cell_place] = sums[cell_place] + flow;
  }
}

// Computes what a connection adds to the own weight of each of its equation ends (m3/(Pa s)): flow_per_pressure x
// connection_scale, with the scale 1 when `connection_scale` is null. The scale is read at the connection's face place.
// Fails: kBadInput   the scale is not finite or is negative (magnitude the value)
//        kNotFinite  the product is not finite
FLUIDITY_CPU_AND_GPU inline PieceValue
ComputeOwnWeightTermOfConnection(const CellConnection& connection, const double* connection_scale) noexcept {
  const double scale = connection_scale == nullptr ? 1.0 : connection_scale[connection.face_piece_index.value];
  if (!math::IsFinite(scale) || scale < 0.0) {
    return {.error = PressureError::kBadInput, .magnitude = scale};
  }
  const double term = connection.flow_per_pressure * scale;
  if (!math::IsFinite(term)) {
    return {.error = PressureError::kNotFinite, .magnitude = term};
  }
  return {.value = term};
}

// Adds `term` to the sums of both equation ends of a connection, by cell place (an end that is no equation cell has
// none). A caller that visits the connections in ascending face_piece_index adds the terms of each cell in that order.
// Not for one thread per connection: it writes both ends (see ApplyFlowToEnds); the GPU half sums per cell.
FLUIDITY_CPU_AND_GPU inline void
ApplyTermToEnds(const EquationArrays& arrays, const CellConnection& connection, double term, double* sums) noexcept {
  if (connection.equation_low != kNoEquation) {
    const std::uint32_t cell_place = arrays.cell_equations[connection.equation_low].cell_index.value;
    sums[cell_place] = sums[cell_place] + term;
  }
  if (connection.equation_high != kNoEquation) {
    const std::uint32_t cell_place = arrays.cell_equations[connection.equation_high].cell_index.value;
    sums[cell_place] = sums[cell_place] + term;
  }
}

// Computes the volume error of the equation `equation_index` (m3/s) from the flow imbalance `flow_imbalance` of its
// cell after the pressure (m3/s) and the pressure `pressure_in_cell` (Pa) of the cell: flow_imbalance +
// added_volume_rate - squeeze_allowance (pressure_in_cell - carried_pressure). With kLeftOut the added volume rate
// and the carried pressure count as 0.
// Fails: kBadInput   `pressure_in_cell` is not finite (magnitude the value)
//        kNotFinite  the volume error is not finite
FLUIDITY_CPU_AND_GPU inline PieceValue ComputeVolumeErrorOfEquation(
    const CellEquation& equation,
    double flow_imbalance,
    double pressure_in_cell,
    GivenTerms given_terms
) noexcept {
  if (!math::IsFinite(pressure_in_cell)) {
    return {.error = PressureError::kBadInput, .magnitude = pressure_in_cell};
  }
  const bool is_included = given_terms == GivenTerms::kIncluded;
  const double added_volume_rate = is_included ? equation.added_volume_rate : 0.0;
  const double carried_pressure = is_included ? equation.carried_pressure : 0.0;
  const double volume_error = ComputeVolumeErrorOfCell(
      flow_imbalance,
      added_volume_rate,
      equation.squeeze_allowance,
      pressure_in_cell,
      carried_pressure
  );
  if (!math::IsFinite(volume_error)) {
    return {.error = PressureError::kNotFinite, .magnitude = volume_error};
  }
  return {.value = volume_error};
}

// Computes the volume error rate of the equation `equation` for its volume error `volume_error` (m3/s): |volume_error|
// divided by filled_volume (1/s). A cell with an equation holds liquid or gas, so its filled volume is above 0.
// Fails: kInternalFault  filled_volume is not above 0 (magnitude the value)
//        kNotFinite      the rate is not finite (magnitude the rate)
FLUIDITY_CPU_AND_GPU inline PieceValue
ComputeVolumeErrorRate(const CellEquation& equation, double volume_error) noexcept {
  if (!(equation.filled_volume > 0.0)) {
    return {.error = PressureError::kInternalFault, .magnitude = equation.filled_volume};
  }
  const double absolute_volume_error = volume_error < 0.0 ? -volume_error : volume_error;
  const double rate = absolute_volume_error / equation.filled_volume;
  if (!math::IsFinite(rate)) {
    return {.error = PressureError::kNotFinite, .magnitude = rate};
  }
  return {.value = rate};
}

// Whether the volume error `volume_error` (m3/s) of the equation `equation` is above the limit of the cell:
// |volume_error| > max_volume_error_rate (1/s) x filled_volume (m3), the form of step 21 (no division).
// clang-tidy: the volume error (m3/s) and the rate (1/s) are two numbers whose names say which is which.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU constexpr bool ComputeIsAboveVolumeErrorLimit(
    const CellEquation& equation,
    double volume_error,
    double max_volume_error_rate
) noexcept {
  const double absolute_volume_error = volume_error < 0.0 ? -volume_error : volume_error;
  return absolute_volume_error > max_volume_error_rate * equation.filled_volume;
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// Checks that the sum of a cell is finite, for a result that is a plain sum of the terms of its connections.
// Fails: kNotFinite  the sum is not finite (magnitude the sum)
FLUIDITY_CPU_AND_GPU inline PieceValue ComputeCheckedSum(double sum) noexcept {
  if (!math::IsFinite(sum)) {
    return {.error = PressureError::kNotFinite, .magnitude = sum};
  }
  return {.value = sum};
}

// clang-tidy: the steps below take the arrays of a call (pressure, velocity, scale, outputs) and indexes in the order
// of the item they run for; the names say which is which. NOLINTBEGIN(bugprone-easily-swappable-parameters)

// ---- The steps of the sums over the cells ----
//
// A piece that writes both ends of a connection runs on the CPU as one loop over the connections (ApplyFlowToEnds,
// ApplyTermToEnds). On the GPU a thread for each connection would race, so each equation cell gathers instead: one
// thread visits the face pieces of its cell in ascending face place, finds the connection of each by binary search,
// and adds the terms in that order. Each cell then adds the same terms in the same order as the CPU loop, so every
// value is the same bits.

// Which value the weighted sums of the blob means read: the `values` the caller gives, or the carried pressure of each
// equation.
enum class ValueSource : std::uint8_t {
  kGivenValues,
  kCarriedPressure,
};

// One value of an equation, or the error that stopped it.
struct EquationValue {
  PressureError error = PressureError::kNone;
  double magnitude = 0;  // The offending value when error is not kNone.
  // The connection that stopped the gather (a face place), or grid::kNoIndex when the cell's own value did.
  std::uint32_t face_place = grid::kNoIndex;
  double value = 0;  // The result when error is kNone.
};

// The failure key of an equation value that failed: the key of its connection (pass kPassSolveFacePieces) when a
// connection stopped it, else the key of its cell (pass kPassSolveCells).
FLUIDITY_CPU_AND_GPU constexpr std::uint64_t
ComputeEquationValueFailureKey(const EquationValue& failed, std::uint32_t cell_place) noexcept {
  if (failed.face_place != grid::kNoIndex) {
    return ComputeSolveFacePieceFailureKey(failed.face_place);
  }
  return ComputeSolveCellFailureKey(cell_place);
}

// The failure of an equation value that failed, at its connection or at its cell, as ComputeEquationValueFailureKey
// says. Requires: failed.error is not kNone.
FLUIDITY_CPU_AND_GPU constexpr PressureFailure
ToEquationValueFailure(const EquationValue& failed, std::uint32_t cell_place) noexcept {
  if (failed.face_place != grid::kNoIndex) {
    return ToConnectionItemFailure(failed.error, failed.magnitude, failed.face_place);
  }
  return ToEquationItemFailure(failed.error, failed.magnitude, cell_place);
}

// Computes the flow imbalance of the equation `equation_index` (m3/s) from `velocity` (m/s along +axis, by face place),
// gathered over its connections in ascending face place. kIncluded: the cell's flow_imbalance_before_pressure plus,
// for each connection, open_area x (velocity - velocity_before_pressure) (ComputeFlowChangeOfConnection), added with
// the sign of ApplyFlowToEnds: minus at the low end, plus at the high end. kLeftOut: the open flow of the connections
// alone (ComputeOpenFlowOfConnection), starting from +0.0. Fails: the failures of the flow step, at the first failing
// connection in ascending face place (face_place the
//   connection)
FLUIDITY_CPU_AND_GPU inline EquationValue ComputeFlowOfEquation(
    const EquationArrays& arrays,
    const double* velocity,
    std::uint32_t equation_index,
    GivenTerms given_terms
) noexcept {
  const CellEquation& equation = arrays.cell_equations[equation_index];
  double flow = given_terms == GivenTerms::kIncluded ? equation.flow_imbalance_before_pressure : 0.0;
  const grid::CellFacePieces pieces = grid::FindFacePieces(arrays.tables, equation.cell_index);
  for (int piece = 0; piece < pieces.count; ++piece) {
    const std::uint32_t face_place = pieces.faces[piece].value;
    const CellConnection* connection = FindConnectionAt(arrays.connections, arrays.connection_count, face_place);
    if (connection == nullptr) {
      continue;
    }
    const PieceValue term = given_terms == GivenTerms::kIncluded
        ? ComputeFlowChangeOfConnection(*connection, velocity[face_place])
        : ComputeOpenFlowOfConnection(*connection, velocity[face_place]);
    if (term.error != PressureError::kNone) {
      return {.error = term.error, .magnitude = term.magnitude, .face_place = face_place};
    }
    flow = connection->equation_low == equation_index ? flow - term.value : flow + term.value;
  }
  return {.value = flow};
}

// Computes the flow imbalance of the equation `equation_index` as the piece ComputeFlowImbalance writes it: the
// kIncluded flow of ComputeFlowOfEquation, checked to be finite. Fails: as ComputeFlowOfEquation; kNotFinite  the sum
// is not finite (at the cell)
FLUIDITY_CPU_AND_GPU inline EquationValue ComputeCheckedFlowImbalanceOfEquation(
    const EquationArrays& arrays,
    const double* velocity,
    std::uint32_t equation_index
) noexcept {
  const EquationValue flow = ComputeFlowOfEquation(arrays, velocity, equation_index, GivenTerms::kIncluded);
  if (flow.error != PressureError::kNone) {
    return flow;
  }
  const PieceValue checked = ComputeCheckedSum(flow.value);
  if (checked.error != PressureError::kNone) {
    return {.error = checked.error, .magnitude = checked.magnitude};
  }
  return {.value = checked.value};
}

// Computes the volume error of the equation `equation_index` (m3/s) from `pressure` (Pa, by cell place) and `velocity`:
// the flow of ComputeFlowOfEquation, then ComputeVolumeErrorOfEquation at the cell.
// Fails: as ComputeFlowOfEquation; the failures of ComputeVolumeErrorOfEquation (at the cell)
FLUIDITY_CPU_AND_GPU inline EquationValue ComputeVolumeErrorOfEquationAt(
    const EquationArrays& arrays,
    const double* pressure,
    const double* velocity,
    std::uint32_t equation_index,
    GivenTerms given_terms
) noexcept {
  const EquationValue flow = ComputeFlowOfEquation(arrays, velocity, equation_index, given_terms);
  if (flow.error != PressureError::kNone) {
    return flow;
  }
  const CellEquation& equation = arrays.cell_equations[equation_index];
  const PieceValue error =
      ComputeVolumeErrorOfEquation(equation, flow.value, pressure[equation.cell_index.value], given_terms);
  if (error.error != PressureError::kNone) {
    return {.error = error.error, .magnitude = error.magnitude};
  }
  return {.value = error.value};
}

// Computes the own weight of the equation `equation_index` (m3/(Pa s)): its squeeze allowance plus, for each connection
// in ascending face place, flow_per_pressure x connection_scale (ComputeOwnWeightTermOfConnection), checked to be
// finite. `connection_scale` is by face place, or null for 1.
// Fails: the failures of the term step, at the first failing connection (face_place the connection); kNotFinite  the
// sum
//   is not finite (at the cell)
FLUIDITY_CPU_AND_GPU inline EquationValue ComputeOwnWeightOfEquation(
    const EquationArrays& arrays,
    const double* connection_scale,
    std::uint32_t equation_index
) noexcept {
  const CellEquation& equation = arrays.cell_equations[equation_index];
  double own_weight = equation.squeeze_allowance;
  const grid::CellFacePieces pieces = grid::FindFacePieces(arrays.tables, equation.cell_index);
  for (int piece = 0; piece < pieces.count; ++piece) {
    const std::uint32_t face_place = pieces.faces[piece].value;
    const CellConnection* connection = FindConnectionAt(arrays.connections, arrays.connection_count, face_place);
    if (connection == nullptr) {
      continue;
    }
    const PieceValue term = ComputeOwnWeightTermOfConnection(*connection, connection_scale);
    if (term.error != PressureError::kNone) {
      return {.error = term.error, .magnitude = term.magnitude, .face_place = face_place};
    }
    own_weight = own_weight + term.value;
  }
  const PieceValue checked = ComputeCheckedSum(own_weight);
  if (checked.error != PressureError::kNone) {
    return {.error = checked.error, .magnitude = checked.magnitude};
  }
  return {.value = checked.value};
}

// Computes the velocity of a connection's face piece after the pressures (m/s): `velocity_in` plus the change of
// ComputeVelocityChangeOfConnection, checked to be finite.
// Fails: kBadInput   `velocity_in` is not finite (magnitude the value), or as ComputePushOfConnection
//        kNotFinite  the change or the sum is not finite
FLUIDITY_CPU_AND_GPU inline PieceValue ComputeVelocityAfterPressureOfConnection(
    const EquationArrays& arrays,
    const double* pressure,
    const CellConnection& connection,
    double step_duration,
    double velocity_in
) noexcept {
  if (!math::IsFinite(velocity_in)) {
    return {.error = PressureError::kBadInput, .magnitude = velocity_in};
  }
  const PieceValue change = ComputeVelocityChangeOfConnection(arrays, pressure, connection, step_duration);
  if (change.error != PressureError::kNone) {
    return change;
  }
  return ComputeCheckedSum(velocity_in + change.value);
}

// What the stop rule reads of one equation cell for its volume error: the rate, the absolute and squared volume error
// (m3/s and m^6/s^2), and whether the error is above the cell's limit.
struct CellErrorTerms {
  PressureError error = PressureError::kNone;
  double magnitude = 0;  // The offending value when error is not kNone.
  double rate = 0;  // 1/s.
  double absolute_error = 0;  // m3/s.
  double squared_error = 0;  // m^6/s^2.
  bool is_above_limit = false;
};

// Computes the terms of the stop rule of the equation `equation` for its volume error `volume_error` (m3/s).
// Fails: the failures of ComputeVolumeErrorRate, then kNotFinite when the square is not finite
FLUIDITY_CPU_AND_GPU inline CellErrorTerms
ComputeErrorTermsOfEquation(const CellEquation& equation, double volume_error, double max_volume_error_rate) noexcept {
  const PieceValue rate = ComputeVolumeErrorRate(equation, volume_error);
  if (rate.error != PressureError::kNone) {
    return {.error = rate.error, .magnitude = rate.magnitude};
  }
  const PieceValue squared = ComputeCheckedSum(volume_error * volume_error);
  if (squared.error != PressureError::kNone) {
    return {.error = squared.error, .magnitude = squared.magnitude};
  }
  return {
      .rate = rate.value,
      .absolute_error = volume_error < 0.0 ? -volume_error : volume_error,
      .squared_error = squared.value,
      .is_above_limit = ComputeIsAboveVolumeErrorLimit(equation, volume_error, max_volume_error_rate),
  };
}

// Computes the square of the right side of the equation `equation_index` (m^6/s^2), the right side gathered over the
// cell's connections in ascending face place as ComputeRightHandSideOfEquation does, which equals the CPU's one pass
// over the connections (ApplyConnectionToRightHandSides).
// Fails: kNotFinite  the square is not finite (at the cell)
FLUIDITY_CPU_AND_GPU inline PieceValue
ComputeRightSideSquareOfEquation(const EquationArrays& arrays, std::uint32_t equation_index) noexcept {
  EquationCall call;
  call.tables = arrays.tables;
  const double right_side = ComputeRightHandSideOfEquation(
      call,
      arrays.connections,
      arrays.connection_count,
      arrays.cell_equations,
      equation_index
  );
  return ComputeCheckedSum(right_side * right_side);
}

// Finds the largest of the `values_per_block` values of one block (the values are not negative and not NaN). Exact in
// any order, since no comparison rounds. Requires: values holds (block + 1) x values_per_block values.
// clang-tidy: the block's size and its index are both counts, and each name says which it is.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline double
ComputeLargestOfBlock(const double* values, std::uint32_t values_per_block, std::uint32_t block) noexcept {
  const std::uint64_t first_place = static_cast<std::uint64_t>(block) * values_per_block;
  double largest = 0.0;
  for (std::uint32_t place_in_block = 0; place_in_block < values_per_block; ++place_in_block) {
    const double value = values[first_place + place_in_block];
    largest = value > largest ? value : largest;
  }
  return largest;
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// ---- The steps of the blob means ----

// The pass of the checks of the blobs of a mean or an offset (blob index), after the passes above.
inline constexpr std::uint32_t kPassBlobMeans = 4;
static_assert(kPassCheckCells < kPassBlobMeans && kPassBlobMeans < kFailureKeyPassLimit);

// The failure key of the blob `blob_index` in the means of the blobs (pass kPassBlobMeans).
FLUIDITY_CPU_AND_GPU constexpr std::uint64_t ComputeBlobMeanFailureKey(std::uint64_t blob_index) noexcept {
  return ToPressureFailureKey(kPassBlobMeans, blob_index, 0, 1);
}

// Computes what the equation `equation_index` adds to the volume-weighted sum of its blob (Pa m3 or the unit of the
// values times m3): filled_volume x value, with value the equation's carried pressure (ValueSource::kCarriedPressure)
// or `values` at its cell place. Fails: kBadInput  the value is not finite in a kSealed blob (magnitude the value);
// other blobs read no failure
FLUIDITY_CPU_AND_GPU inline PieceValue ComputeWeightedValueOfEquation(
    const EquationArrays& arrays,
    const PressureBlob* blobs,
    const double* values,
    std::uint32_t equation_index,
    ValueSource value_source
) noexcept {
  const CellEquation& equation = arrays.cell_equations[equation_index];
  const double value =
      value_source == ValueSource::kCarriedPressure ? equation.carried_pressure : values[equation.cell_index.value];
  const bool is_sealed = blobs[equation.blob_index].blob_class == BlobClass::kSealed;
  if (is_sealed && !math::IsFinite(value)) {
    return {.error = PressureError::kBadInput, .magnitude = value};
  }
  return {.value = equation.filled_volume * value};
}

// Computes the volume-weighted mean of a kSealed blob from the sum `weighted_total` of its weighted values: the sum
// divided by the blob's filled volume.
// Fails: kInternalFault  filled_volume is not above 0 (magnitude the value)
//        kNotFinite      the mean is not finite
FLUIDITY_CPU_AND_GPU inline PieceValue ComputeMeanOfBlob(const PressureBlob& blob, double weighted_total) noexcept {
  if (!(blob.filled_volume > 0.0)) {
    return {.error = PressureError::kInternalFault, .magnitude = blob.filled_volume};
  }
  const double mean = weighted_total / blob.filled_volume;
  if (!math::IsFinite(mean)) {
    return {.error = PressureError::kNotFinite, .magnitude = mean};
  }
  return {.value = mean};
}

// Computes the shift of a kSealed blob (Pa): the mean carried pressure minus the mean pressure.
// Fails: kNotFinite  the shift is not finite
FLUIDITY_CPU_AND_GPU inline PieceValue
ComputeOffsetOfBlob(double mean_carried_pressure, double mean_pressure) noexcept {
  const double offset = mean_carried_pressure - mean_pressure;
  if (!math::IsFinite(offset)) {
    return {.error = PressureError::kNotFinite, .magnitude = offset};
  }
  return {.value = offset};
}

// ---- The steps of one GPU thread ----
//
// Each GPU function of the solve pieces (pressure/solve_pieces_gpu.h) is a grid-stride loop that calls one of the
// functions below for each item: a connection, an equation cell or a blob. The function does the whole item: it reads
// only what its item names, writes the item's own output entry, and reports a failing item by its failure key and
// failure. A thread offers the key to the status record with an integer minimum, and a second launch of the same
// function lets the item whose key is the smallest copy its failure. The failing item writes no output.

// The outcome of one item: nothing, or the key and the failure of the item that stopped.
struct OfferedFailure {
  std::uint64_t failure_key = kNoFailureKey;  // kNoFailureKey when the item succeeded.
  PressureFailure failure{};
};

// The outcome of a connection whose step returned `failed`: its key and failure, at its face place.
FLUIDITY_CPU_AND_GPU inline OfferedFailure
ToConnectionOffer(const PieceValue& failed, const CellConnection& connection) noexcept {
  const std::uint32_t face_place = connection.face_piece_index.value;
  return {
      .failure_key = ComputeSolveFacePieceFailureKey(face_place),
      .failure = ToConnectionItemFailure(failed.error, failed.magnitude, face_place),
  };
}

// The outcome of an equation whose gather returned `failed`: the key and failure of its connection or of its cell.
FLUIDITY_CPU_AND_GPU inline OfferedFailure
ToEquationOffer(const EquationValue& failed, const CellEquation& equation) noexcept {
  const std::uint32_t cell_place = equation.cell_index.value;
  return {
      .failure_key = ComputeEquationValueFailureKey(failed, cell_place),
      .failure = ToEquationValueFailure(failed, cell_place),
  };
}

// Writes the face inertia (kg) of the connection `connection_index` to face_inertia[its face place].
FLUIDITY_CPU_AND_GPU inline OfferedFailure ApplyFaceInertiaAt(
    const EquationArrays& arrays,
    double step_duration,
    std::uint32_t connection_index,
    double* face_inertia
) noexcept {
  const CellConnection& connection = arrays.connections[connection_index];
  const PieceValue value = ComputeFaceInertiaOfConnection(connection, step_duration);
  if (value.error != PressureError::kNone) {
    return ToConnectionOffer(value, connection);
  }
  face_inertia[connection.face_piece_index.value] = value.value;
  return {};
}

// Writes the push (N s) of the connection `connection_index` to push[its face place].
FLUIDITY_CPU_AND_GPU inline OfferedFailure ApplyPushAt(
    const EquationArrays& arrays,
    const double* pressure,
    GivenTerms given_terms,
    double step_duration,
    std::uint32_t connection_index,
    double* push
) noexcept {
  const CellConnection& connection = arrays.connections[connection_index];
  const PieceValue value = ComputePushOfConnection(arrays, pressure, connection, step_duration, given_terms);
  if (value.error != PressureError::kNone) {
    return ToConnectionOffer(value, connection);
  }
  push[connection.face_piece_index.value] = value.value;
  return {};
}

// Replaces velocity[face place] of the connection `connection_index` by its velocity after the pressures (m/s).
FLUIDITY_CPU_AND_GPU inline OfferedFailure ApplyPressureAt(
    const EquationArrays& arrays,
    const double* pressure,
    double step_duration,
    std::uint32_t connection_index,
    double* velocity
) noexcept {
  const CellConnection& connection = arrays.connections[connection_index];
  const std::uint32_t face_place = connection.face_piece_index.value;
  const PieceValue value =
      ComputeVelocityAfterPressureOfConnection(arrays, pressure, connection, step_duration, velocity[face_place]);
  if (value.error != PressureError::kNone) {
    return ToConnectionOffer(value, connection);
  }
  velocity[face_place] = value.value;
  return {};
}

// Writes the flow imbalance (m3/s) of the equation `equation_index` to flow_imbalance[its cell place].
FLUIDITY_CPU_AND_GPU inline OfferedFailure ApplyFlowImbalanceAt(
    const EquationArrays& arrays,
    const double* velocity,
    std::uint32_t equation_index,
    double* flow_imbalance
) noexcept {
  const CellEquation& equation = arrays.cell_equations[equation_index];
  const EquationValue value = ComputeCheckedFlowImbalanceOfEquation(arrays, velocity, equation_index);
  if (value.error != PressureError::kNone) {
    return ToEquationOffer(value, equation);
  }
  flow_imbalance[equation.cell_index.value] = value.value;
  return {};
}

// Writes the volume error (m3/s) of the equation `equation_index` to volume_error[its cell place].
FLUIDITY_CPU_AND_GPU inline OfferedFailure ApplyVolumeErrorAt(
    const EquationArrays& arrays,
    const double* pressure,
    const double* velocity,
    GivenTerms given_terms,
    std::uint32_t equation_index,
    double* volume_error
) noexcept {
  const CellEquation& equation = arrays.cell_equations[equation_index];
  const EquationValue value = ComputeVolumeErrorOfEquationAt(arrays, pressure, velocity, equation_index, given_terms);
  if (value.error != PressureError::kNone) {
    return ToEquationOffer(value, equation);
  }
  volume_error[equation.cell_index.value] = value.value;
  return {};
}

// Writes the own weight (m3/(Pa s)) of the equation `equation_index` to own_weight[its cell place].
FLUIDITY_CPU_AND_GPU inline OfferedFailure ApplyOwnWeightAt(
    const EquationArrays& arrays,
    const double* connection_scale,
    std::uint32_t equation_index,
    double* own_weight
) noexcept {
  const CellEquation& equation = arrays.cell_equations[equation_index];
  const EquationValue value = ComputeOwnWeightOfEquation(arrays, connection_scale, equation_index);
  if (value.error != PressureError::kNone) {
    return ToEquationOffer(value, equation);
  }
  own_weight[equation.cell_index.value] = value.value;
  return {};
}

// Writes the carried pressure (Pa) of the equation `equation_index` to pressure[its cell place].
FLUIDITY_CPU_AND_GPU inline void
ApplyStartPressureAt(const EquationArrays& arrays, std::uint32_t equation_index, double* pressure) noexcept {
  const CellEquation& equation = arrays.cell_equations[equation_index];
  pressure[equation.cell_index.value] = equation.carried_pressure;
}

// Writes 1 to was_solved[face place] of the connection `connection_index`.
FLUIDITY_CPU_AND_GPU inline void ApplyWasSolvedOfConnectionAt(
    const EquationArrays& arrays,
    std::uint32_t connection_index,
    std::uint8_t* was_solved
) noexcept {
  was_solved[arrays.connections[connection_index].face_piece_index.value] = 1;
}

// Writes 1 to cell_was_solved[cell place] of the equation `equation_index`.
FLUIDITY_CPU_AND_GPU inline void ApplyWasSolvedOfEquationAt(
    const EquationArrays& arrays,
    std::uint32_t equation_index,
    std::uint8_t* cell_was_solved
) noexcept {
  cell_was_solved[arrays.cell_equations[equation_index].cell_index.value] = 1;
}

// The arrays the stop rule's terms are written to, one double for each cell place.
struct ErrorTermArrays {
  double* rate = nullptr;  // 1/s.
  double* absolute_error = nullptr;  // m3/s.
  double* squared_error = nullptr;  // m^6/s^2.
};

// Writes the rate, the absolute and the squared volume error of the equation `equation_index` to their arrays at its
// cell place, and sets *is_any_above_limit to 1 when its error is above its limit (every thread that sets it stores the
// same 1). The failure of a rate or a square that is not finite is at the cell, in pass kPassCheckCells.
FLUIDITY_CPU_AND_GPU inline OfferedFailure ApplyErrorTermsAt(
    const EquationArrays& arrays,
    const double* volume_error,
    double max_volume_error_rate,
    std::uint32_t equation_index,
    ErrorTermArrays terms,
    std::uint32_t* is_any_above_limit
) noexcept {
  const CellEquation& equation = arrays.cell_equations[equation_index];
  const std::uint32_t cell_place = equation.cell_index.value;
  const CellErrorTerms found = ComputeErrorTermsOfEquation(equation, volume_error[cell_place], max_volume_error_rate);
  if (found.error != PressureError::kNone) {
    return {
        .failure_key = ComputeCheckCellFailureKey(cell_place),
        .failure = ToEquationItemFailure(found.error, found.magnitude, cell_place),
    };
  }
  terms.rate[cell_place] = found.rate;
  terms.absolute_error[cell_place] = found.absolute_error;
  terms.squared_error[cell_place] = found.squared_error;
  if (found.is_above_limit) {
    *is_any_above_limit = 1;
  }
  return {};
}

// Writes the square of the right side (m^6/s^2) of the equation `equation_index` to squares[its cell place]. The
// failure of a square that is not finite is at the cell, in pass kPassCheckCells.
FLUIDITY_CPU_AND_GPU inline OfferedFailure
ApplyRightSideSquareAt(const EquationArrays& arrays, std::uint32_t equation_index, double* squares) noexcept {
  const CellEquation& equation = arrays.cell_equations[equation_index];
  const std::uint32_t cell_place = equation.cell_index.value;
  const PieceValue square = ComputeRightSideSquareOfEquation(arrays, equation_index);
  if (square.error != PressureError::kNone) {
    return {
        .failure_key = ComputeCheckCellFailureKey(cell_place),
        .failure = ToEquationItemFailure(square.error, square.magnitude, cell_place),
    };
  }
  squares[cell_place] = square.value;
  return {};
}

// Gives the cell place of the equation `equation_index` when its rate (`rates` by cell place) is `largest_rate`, else
// grid::kNoIndex. The thread takes the minimum over the equations, which is the lowest cell place that holds the
// largest rate, since the equations ascend in cell place.
FLUIDITY_CPU_AND_GPU inline std::uint32_t ComputeWorstCandidateAt(
    const EquationArrays& arrays,
    const double* rates,
    double largest_rate,
    std::uint32_t equation_index
) noexcept {
  const std::uint32_t cell_place = arrays.cell_equations[equation_index].cell_index.value;
  return rates[cell_place] == largest_rate ? cell_place : grid::kNoIndex;
}

// Writes filled_volume x value (the unit of the values times m3) of the equation `equation_index` to
// weighted[equation_index], with value the equation's carried pressure (ValueSource::kCarriedPressure) or `values` at
// its cell place. The failure of a value that is not finite in a kSealed blob is at the cell, in pass kPassSolveCells.
// clang-tidy: the flag says which value is read, and the index is the item.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline OfferedFailure ApplyWeightedValueAt(
    const EquationArrays& arrays,
    const PressureBlob* blobs,
    const double* values,
    ValueSource value_source,
    std::uint32_t equation_index,
    double* weighted
) noexcept {
  const PieceValue value = ComputeWeightedValueOfEquation(arrays, blobs, values, equation_index, value_source);
  if (value.error != PressureError::kNone) {
    const std::uint32_t cell_place = arrays.cell_equations[equation_index].cell_index.value;
    return {
        .failure_key = ComputeSolveCellFailureKey(cell_place),
        .failure = ToEquationItemFailure(value.error, value.magnitude, cell_place),
    };
  }
  weighted[equation_index] = value.value;
  return {};
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// Replaces totals[blob] by the volume-weighted mean (the unit of the values) when the blob is kSealed; another blob
// keeps its entry. The failure is at the blob's first cell, in pass kPassBlobMeans.
FLUIDITY_CPU_AND_GPU inline OfferedFailure
ApplyMeanOfBlobAt(const PressureBlob* blobs, std::uint32_t blob_index, double* totals) noexcept {
  const PressureBlob& blob = blobs[blob_index];
  if (blob.blob_class != BlobClass::kSealed) {
    return {};
  }
  const PieceValue mean = ComputeMeanOfBlob(blob, totals[blob_index]);
  if (mean.error != PressureError::kNone) {
    return {
        .failure_key = ComputeBlobMeanFailureKey(blob_index),
        .failure = ToEquationItemFailure(mean.error, mean.magnitude, blob.first_cell_index.value),
    };
  }
  totals[blob_index] = mean.value;
  return {};
}

// Subtracts means[blob] (the unit of the values) from values[cell place] of the equation `equation_index` when its blob
// is kSealed.
FLUIDITY_CPU_AND_GPU inline void ApplyMeanRemovalAt(
    const EquationArrays& arrays,
    const PressureBlob* blobs,
    const double* means,
    std::uint32_t equation_index,
    double* values
) noexcept {
  const CellEquation& equation = arrays.cell_equations[equation_index];
  if (blobs[equation.blob_index].blob_class == BlobClass::kSealed) {
    values[equation.cell_index.value] = values[equation.cell_index.value] - means[equation.blob_index];
  }
}

// Replaces shifts[blob] (in: the mean pressure, Pa) by the shift of a kSealed blob: carried_means[blob] - shifts[blob].
// The failure is at the blob's first cell, in pass kPassBlobMeans.
FLUIDITY_CPU_AND_GPU inline OfferedFailure ApplyOffsetOfBlobAt(
    const PressureBlob* blobs,
    std::uint32_t blob_index,
    const double* carried_means,
    double* shifts
) noexcept {
  const PressureBlob& blob = blobs[blob_index];
  if (blob.blob_class != BlobClass::kSealed) {
    return {};
  }
  const PieceValue offset = ComputeOffsetOfBlob(carried_means[blob_index], shifts[blob_index]);
  if (offset.error != PressureError::kNone) {
    return {
        .failure_key = ComputeBlobMeanFailureKey(blob_index),
        .failure = ToEquationItemFailure(offset.error, offset.magnitude, blob.first_cell_index.value),
    };
  }
  shifts[blob_index] = offset.value;
  return {};
}

// Adds shifts[blob] (Pa) to pressure[cell place] of the equation `equation_index` when its blob is kSealed.
FLUIDITY_CPU_AND_GPU inline void ApplyOffsetAt(
    const EquationArrays& arrays,
    const PressureBlob* blobs,
    const double* shifts,
    std::uint32_t equation_index,
    double* pressure
) noexcept {
  const CellEquation& equation = arrays.cell_equations[equation_index];
  if (blobs[equation.blob_index].blob_class == BlobClass::kSealed) {
    pressure[equation.cell_index.value] = pressure[equation.cell_index.value] + shifts[equation.blob_index];
  }
}

// Writes the shift of a kSealed blob (Pa) to the blob's pressure_offset.
FLUIDITY_CPU_AND_GPU inline void
WriteOffsetOfBlobAt(PressureBlob* blobs, const double* shifts, std::uint32_t blob_index) noexcept {
  if (blobs[blob_index].blob_class == BlobClass::kSealed) {
    blobs[blob_index].pressure_offset = shifts[blob_index];
  }
}

// NOLINTEND(bugprone-easily-swappable-parameters)

}  // namespace fluidity::pressure
