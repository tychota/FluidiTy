// The per-item steps of the conjugate gradient of the pressure solve: the operator, the right side, the correction of
// the velocity and the rank-one term of a free solid, for one equation cell, one connection or one push.
//
// Purpose: give each equation cell, connection and push of the solve one function, so the CPU loops of
//   pressure/pressure_solve_cpu.cc and the GPU half that follows it write the same numbers.
//
// Idea: the solve looks for the pressure p with A p = b, where A holds, for each cell, its squeeze allowance and the
//   flow_per_pressure of each connection (the weight of its pressure difference), plus one more term when a free solid
//   is pushed by the cell. The product A d of a search direction d is gathered cell by cell: the own term first, then
//   the cell's connections in ascending face place, so no connection is scanned twice and no two threads write one
//   cell. A free solid adds a rank-one term: its push sums P (the force and torque that d gives it) change its
//   velocity by dt G P (G the solid's inverse mass), and each cell pushed by the solid gains push . (dt G P).
//   Example: two cells joined by one connection of 5e-8 m3/(Pa s), no squeeze, directions 3 and 1 Pa: the product
//   is 5e-8 x (3 - 1) = +1e-7 m3/s in the first cell and 5e-8 x (1 - 3) = -1e-7 m3/s in the second.
//
// Words:
//   direction        the vector d of the conjugate gradient, one pressure (Pa) for each cell place
//   product          the vector q = A d, one volume rate (m3/s) for each cell place
//   push sums        see FreeSolidPushSum (pressure/pressure_equations_steps.h): the force (N) and torque (N m) a
//                    vector of pressures gives one free solid
//   velocity change  the change dt G P of a free solid's velocity (m/s then rad/s) that the push sums P cause
// Owns:    ComputeLocalProductOfEquation, ComputeRightSideOfEquation, ComputeCorrectedVelocityOfConnection,
//          ComputeErrorLessSealedShare, ComputeSolidVelocityChange, ComputeResponseOfPush, ComputeDotOfSolid,
//          ComputeIsWithinVolumeErrorLimit
// Uses:    FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h), math::IsFinite (base/scalar_math.h), CellEquation,
// CellConnection,
//          PressureBlob, FreeSolidPush (pressure/pressure_equation_types.h), EquationArrays, FindConnectionAt,
//          FreeSolidPushSum, ComputeRightHandSideOfEquation (pressure/pressure_equations_steps.h), GuidedInverseMass
//          (pressure/free_solid_guide_math.h), EquationValue, PieceValue, ComputeCheckedSum, ComputePressureAtEnd,
//          ComputeAbsoluteVolumeError (pressure/solve_pieces_steps.h), grid::FindFacePieces
//          (grid/touching_cells.h)
// Used by: the CPU half of the pressure solve (pressure/pressure_solve_cpu.cc) and its tests
// Read:    docs/method-paper/fluidity-method.typ <sec-pressure-solve>

#pragma once

#include <cstdint>

#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/touching_cells.h"
#include "fluidity/pressure/free_solid_guide_math.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations_steps.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/solve_pieces_steps.h"

namespace fluidity::pressure {

// Computes the product of the equation `equation_index` with the direction `direction` (Pa, by cell place) without the
// free-solid term, gathered over the cell (m3/s): squeeze_allowance x d + the sum over the cell's connections, in
// ascending face place, of flow_per_pressure x (d - d_other), with d_other the direction of the other equation, or 0 at
// an air end (the reference pressure of an air end is in the right side).
// Fails: kNotFinite  the product is not finite (magnitude the value; at the cell)
FLUIDITY_CPU_AND_GPU inline EquationValue ComputeLocalProductOfEquation(
    const EquationArrays& arrays,
    const double* direction,
    std::uint32_t equation_index
) noexcept {
  const CellEquation& equation = arrays.cell_equations[equation_index];
  const double own_direction = direction[equation.cell_index.value];
  double product = equation.squeeze_allowance * own_direction;
  const grid::CellFacePieces pieces = grid::FindFacePieces(arrays.tables, equation.cell_index);
  for (int piece = 0; piece < pieces.count; ++piece) {
    const std::uint32_t face_place = pieces.faces[piece].value;
    const CellConnection* connection = FindConnectionAt(arrays.connections, arrays.connection_count, face_place);
    if (connection == nullptr) {
      continue;
    }
    const std::uint32_t other_equation =
        connection->equation_low == equation_index ? connection->equation_high : connection->equation_low;
    const double other_direction =
        other_equation == kNoEquation ? 0.0 : direction[arrays.cell_equations[other_equation].cell_index.value];
    product = product + (connection->flow_per_pressure * (own_direction - other_direction));
  }
  const PieceValue checked = ComputeCheckedSum(product);
  if (checked.error != PressureError::kNone) {
    return {.error = checked.error, .magnitude = checked.magnitude};
  }
  return {.value = checked.value};
}

// Computes the right side of the equation `equation_index` (m3/s) as ComputeRightHandSideOfRow orders it, gathered over
// the cell's connections in ascending face place. Not checked for overflow: the caller checks the value is finite.
FLUIDITY_CPU_AND_GPU inline double
ComputeRightSideOfEquation(const EquationArrays& arrays, std::uint32_t equation_index) noexcept {
  EquationCall call;
  call.tables = arrays.tables;
  return ComputeRightHandSideOfEquation(
      call,
      arrays.connections,
      arrays.connection_count,
      arrays.cell_equations,
      equation_index
  );
}

// Computes the velocity of a connection's face piece after the pressure `pressure` (m/s along +axis), the correction of
// step 21: velocity_in + velocity_per_pressure x (p_low - p_high + pressure_jump), with reference_pressure at an end
// that is no equation cell. `velocity_in` is the velocity before pressure.
// Fails: kBadInput   `velocity_in` or a pressure of an equation end is not finite (magnitude the value)
//        kNotFinite  the result is not finite
FLUIDITY_CPU_AND_GPU inline PieceValue ComputeCorrectedVelocityOfConnection(
    const EquationArrays& arrays,
    const double* pressure,
    const CellConnection& connection,
    double velocity_in
) noexcept {
  const double pressure_low = ComputePressureAtEnd(
      arrays,
      pressure,
      connection.equation_low,
      connection.reference_pressure,
      GivenTerms::kIncluded
  );
  const double pressure_high = ComputePressureAtEnd(
      arrays,
      pressure,
      connection.equation_high,
      connection.reference_pressure,
      GivenTerms::kIncluded
  );
  if (!math::IsFinite(velocity_in)) {
    return {.error = PressureError::kBadInput, .magnitude = velocity_in};
  }
  if (!math::IsFinite(pressure_low)) {
    return {.error = PressureError::kBadInput, .magnitude = pressure_low};
  }
  if (!math::IsFinite(pressure_high)) {
    return {.error = PressureError::kBadInput, .magnitude = pressure_high};
  }
  const double velocity_change =
      connection.velocity_per_pressure * (pressure_low - pressure_high + connection.pressure_jump);
  const double velocity_after = velocity_in + velocity_change;
  if (!math::IsFinite(velocity_after)) {
    return {.error = PressureError::kNotFinite, .magnitude = velocity_after};
  }
  return {.value = velocity_after};
}

// Takes from the volume error `error` (m3/s) of the equation's cell its share of the blob's volume rate that the blob
// cannot absorb, when the blob is kSealed: error - filled_volume x incompatible_volume_rate / blob filled_volume. The
// shares of a blob add up to its incompatible_volume_rate, so the shared error of a sealed blob sums to 0 and the
// equations of the blob are compatible. The error of a cell of another blob class is returned as it is.
// Example: a sealed blob of two cells of 1 and 3 m3 that cannot absorb +4 m3/s, errors +3 and +1 m3/s: the shares are
//   +1 and +3 m3/s, the errors become +2 and -2 m3/s.
FLUIDITY_CPU_AND_GPU constexpr double
ComputeErrorLessSealedShare(const CellEquation& equation, const PressureBlob& blob, double error) noexcept {
  if (blob.blob_class != BlobClass::kSealed) {
    return error;
  }
  const double share = equation.filled_volume * (blob.incompatible_volume_rate / blob.filled_volume);
  return error - share;
}

// Computes the change of the velocity of a free solid (m/s for the three linear entries, rad/s for the three angular
// ones) that its push sums `push_sums` cause in one step: step_duration x G P, entry by entry with each sum in
// ascending column and no contraction. `push_sums` holds the force (N) and the torque (N m) that a vector of pressures
// gives the solid.
// Example: a solid of 0.5 kg, G = 2 1/kg in the three linear entries, a force sum of 0.01 N in x, step 0.001 s: the
//   linear velocity changes by 0.001 x 2 x 0.01 = 2e-5 m/s in x.
FLUIDITY_CPU_AND_GPU inline FreeSolidPushSum ComputeSolidVelocityChange(
    const GuidedInverseMass& inverse_mass,
    const FreeSolidPushSum& push_sums,
    double step_duration
) noexcept {
  double change[6];  // NOLINT(modernize-avoid-c-arrays): GPU code cannot call std::array's members.
  for (int row = 0; row < 6; ++row) {
    double acceleration = 0.0;
    for (int column = 0; column < 6; ++column) {
      const double sum_entry = ReadSixEntry(push_sums.force, push_sums.torque, column);
      acceleration = acceleration + (inverse_mass.values[row][column] * sum_entry);
    }
    change[row] = step_duration * acceleration;
  }
  return {
      .force = {.x = change[0], .y = change[1], .z = change[2]},
      .torque = {.x = change[3], .y = change[4], .z = change[5]},
  };
}

// Computes what one push adds to the product of its cell with a direction (m3/s): force_per_pressure and
// torque_per_pressure of the push, dotted with the velocity change of its solid, each in ascending entry.
FLUIDITY_CPU_AND_GPU inline double
ComputeResponseOfPush(const FreeSolidPush& push, const FreeSolidPushSum& velocity_change) noexcept {
  double response = 0.0;
  for (int entry = 0; entry < 6; ++entry) {
    const double push_entry = ReadSixEntry(push.force_per_pressure, push.torque_per_pressure, entry);
    const double change_entry = ReadSixEntry(velocity_change.force, velocity_change.torque, entry);
    response = response + (push_entry * change_entry);
  }
  return response;
}

// Computes the part of d . A d that one free solid brings (Pa m3/s): its push sums dotted with its velocity change,
// each in ascending entry. The sum of this over the solids, added to d . q_local, is the same number as the sum of
// d_c x q_c over the cells, with q_c as ComputeResponseOfPush adds to the cells.
FLUIDITY_CPU_AND_GPU inline double
ComputeDotOfSolid(const FreeSolidPushSum& push_sums, const FreeSolidPushSum& velocity_change) noexcept {
  double dot = 0.0;
  for (int entry = 0; entry < 6; ++entry) {
    const double sum_entry = ReadSixEntry(push_sums.force, push_sums.torque, entry);
    const double change_entry = ReadSixEntry(velocity_change.force, velocity_change.torque, entry);
    dot = dot + (sum_entry * change_entry);
  }
  return dot;
}

// Whether the volume error `volume_error` (m3/s) of the equation `equation` is within the limit of its cell:
// |volume_error| <= max_volume_error_rate (1/s) x filled_volume (m3), the form of step 21 (no division). NaN is not
// within the limit.
// clang-tidy: the volume error (m3/s) and the rate (1/s) are two numbers whose names say which is which.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU constexpr bool ComputeIsWithinVolumeErrorLimit(
    const CellEquation& equation,
    double volume_error,
    double max_volume_error_rate
) noexcept {
  const double absolute_volume_error = ComputeAbsoluteVolumeError(volume_error);
  return absolute_volume_error <= max_volume_error_rate * equation.filled_volume;
}
// NOLINTEND(bugprone-easily-swappable-parameters)

}  // namespace fluidity::pressure
