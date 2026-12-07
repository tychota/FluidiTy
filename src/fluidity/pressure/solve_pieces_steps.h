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

}  // namespace fluidity::pressure
