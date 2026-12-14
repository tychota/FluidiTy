// The per-item steps of the pieces of the pressure solve: face inertia, push, velocity change, flow, own weight and
// volume error of one connection or one cell.
//
// Purpose: give each connection and each equation cell of the solve pieces (pressure/flow_imbalance.h and
//   pressure/coupled_solve_pieces.h) one function, so the CPU loops and the GPU half (pressure/solve_pieces_gpu.cu)
//   write the same numbers and find the same first failure.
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
// Owns:    SolveLaunchState, kSolveLaunchStateBytes, ApplyOutflowToVolumeErrorAt, GivenTerms, kPassSolveFacePieces,
//          kPassSolveCells, kPassCheckCells, kPassSealedGasEquations, kPassBlobMeans,
//          ComputeSealedGasEquationFailureKey, ApplyMaterialFaceFlowChangesOfEquation, ComputeSolveFacePieceFailureKey,
//          ComputeSolveCellFailureKey, ComputeCheckCellFailureKey, ComputeBlobMeanFailureKey, PieceValue,
//          ComputePressureAtEnd, ComputeFaceInertiaOfConnection, ComputePushOfEndPressures, ComputePushOfConnection,
//          ComputePushOfBlobConnection, ComputeVelocityChangeOfConnection, ComputeOpenFlowOfConnection,
//          ComputeFlowChangeOfConnection, ApplyFlowToEnds, ComputeOwnWeightTermOfConnection, ApplyTermToEnds,
//          ComputeVolumeErrorOfEquation, ComputeAbsoluteVolumeError, ComputeVolumeErrorRate,
//          ComputeIsAboveVolumeErrorLimit, ComputeCheckedSum, ValueSource, EquationValue,
//          ComputeEquationValueFailureKey, ToEquationValueFailure, ComputeFlowOfEquation,
//          ComputeCheckedFlowImbalanceOfEquation, GivenMotion, ApplyFreeSolidFlowsOfEquation,
//          ComputeVolumeErrorOfEquationWithPushFlows, ComputeVolumeErrorOfEquationAt,
//          ApplyMaterialFaceWeightsOfEquation, ComputeOwnWeightOfEquation,
//          ComputeVelocityAfterPressureOfConnection, CellErrorTerms, ComputeErrorTermsOfEquation,
//          ComputeRightSideSquareOfEquation, ComputeSealedGasRightSideOfCell, ComputeSealedGasPressureOfBlob,
//          SealedGasEquationResult, ComputeSealedGasVolumeErrorOfBlob, ComputeSealedGasEquationOfBlob,
//          ComputeSealedGasOwnWeightOfBlob, ComputeMaterialVelocityOfFace, ComputeFlowChangeOfMaterialFace,
//          ComputePushOfMaterialFace, ComputeMotionFlowOfPush, ComputeLargestOfBlock,
//          ComputeWeightedValueOfEquation, ComputeMeanOfBlob, ComputeOffsetOfBlob, OfferedFailure, ToConnectionOffer,
//          ToEquationOffer, ApplyFaceInertiaAt, ApplyPressureAt, ApplyFlowImbalanceAt, ApplyVolumeErrorAt,
//          ApplyOwnWeightAt, ApplyStartPressureAt, ApplyWasSolvedOfConnectionAt, ApplyWasSolvedOfEquationAt,
//          ErrorTermArrays, ApplyErrorTermsAt, ApplyRightSideSquareAt, ComputeWorstCandidateAt,
//          CheckWeightedValueAt, ComputeWeightedRunPartialOfBlobAt, ApplyMeanOfBlobAt, ApplyMeanRemovalAt,
//          ApplyOffsetOfBlobAt, ApplyOffsetAt, WriteOffsetOfBlobAt
// Uses:    FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h), math::IsFinite (base/scalar_math.h), CellEquation,
//          CellConnection, PressureBlob, BlobClass, kNoEquation (pressure/pressure_equation_types.h),
//          EquationArrays, FindConnectionAt, ComputeRightHandSideOfEquation, kEquationCellsPerBlock,
//          ToEquationItemFailure (pressure/pressure_equations_steps.h), grid::FindFacePieces (grid/touching_cells.h),
//          ComputeVolumeErrorOfCell (pressure/cell_equation_math.h), PressureError (pressure/pressure_error.h),
//          ToPressureFailureKey, kFailureKeyPassLimit (pressure/pressure_status_record.h)
// Used by: the CPU half of the solve pieces (pressure/solve_pieces_cpu.cc), the GPU half
//          (pressure/solve_pieces_gpu.cu), their tests, and the replay of every launch on the CPU
//          (tests/pressure/solve_pieces_steps_in_every_thread_order.test.cc)
// Read:    docs/method-paper/fluidity-method.typ <sec-pressure-solve>

#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>

#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/pressure/cell_equation_math.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations_steps.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_status_record.h"

namespace fluidity::pressure {

// What the launches of one piece keep in one record between launches (on the GPU, in the buffers): the status record
// (the smallest failure key offered; its count is not used), the failure that the launch with write_key set writes,
// the flag of the stop rule and the lowest cell place of the worst rate. The failure starts as kInternalFault, so a key
// that no thread holds, which no input gives, reports a fault. 56 bytes.
struct SolveLaunchState {
  PressureStatusRecord status;
  PressureFailure failure;
  std::uint32_t is_any_above_limit = 0;  // 1 once a cell is above its limit.
  std::uint32_t worst_cell_place = 0xFFFFFFFFU;  // The lowest cell place among the cells that hold the largest rate.
};

// Bytes. The 16-byte status record, the 32-byte failure and two 4-byte words. Checked below.
inline constexpr std::uint64_t kSolveLaunchStateBytes = 56;
static_assert(sizeof(SolveLaunchState) == kSolveLaunchStateBytes, "the header states the state's size");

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

// The pass of the equations of the sealed gas blobs in the check of the volume errors (the blob index), after the cells
// of the check, as the CPU half checks them.
inline constexpr std::uint32_t kPassSealedGasEquations = 4;
static_assert(kPassCheckCells < kPassSealedGasEquations && kPassSealedGasEquations < kFailureKeyPassLimit);

// The failure key of the equation of the sealed gas blob `blob_index` in the check of the volume errors (pass
// kPassSealedGasEquations).
FLUIDITY_CPU_AND_GPU constexpr std::uint64_t ComputeSealedGasEquationFailureKey(std::uint64_t blob_index) noexcept {
  return ToPressureFailureKey(kPassSealedGasEquations, blob_index, 0, 1);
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

// Computes the push of a face piece (N s) from the pressures at its two ends: step_duration x open_area x (p_low -
// p_high + pressure_jump). With kLeftOut the jump counts as 0; the caller has put the reference pressure into an end
// that is no equation cell (kIncluded) or left it out (kLeftOut).
// Fails: kBadInput   an end pressure is not finite (magnitude the value)
//        kNotFinite  the push is not finite (magnitude the push)
// clang-tidy: the two end pressures are a low and a high pressure, in that order.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline PieceValue ComputePushOfEndPressures(
    const CellConnection& connection,
    double pressure_low,
    double pressure_high,
    double step_duration,
    GivenTerms given_terms
) noexcept {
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
// NOLINTEND(bugprone-easily-swappable-parameters)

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
  return ComputePushOfEndPressures(connection, pressure_low, pressure_high, step_duration, given_terms);
}

// Computes the push of a connection whose air end is a cell of a sealed gas blob (N s): as ComputePushOfConnection with
// the air end, the end that is no equation cell, at the blob's pressure `sealed_gas_pressure` (Pa above the atmosphere)
// plus the connection's reference_pressure (kIncluded) or at `sealed_gas_pressure` alone (kLeftOut).
// Fails: as ComputePushOfConnection; kBadInput also when `sealed_gas_pressure` is not finite
// clang-tidy: the pressure array and the pressure of the blob are two quantities, in the order of the formula.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline PieceValue ComputePushOfBlobConnection(
    const EquationArrays& arrays,
    const double* pressure,
    const CellConnection& connection,
    double sealed_gas_pressure,
    double step_duration,
    GivenTerms given_terms
) noexcept {
  const double air_end_pressure =
      given_terms == GivenTerms::kIncluded ? sealed_gas_pressure + connection.reference_pressure : sealed_gas_pressure;
  const double pressure_low = connection.equation_low == kNoEquation
      ? air_end_pressure
      : pressure[arrays.cell_equations[connection.equation_low].cell_index.value];
  const double pressure_high = connection.equation_high == kNoEquation
      ? air_end_pressure
      : pressure[arrays.cell_equations[connection.equation_high].cell_index.value];
  return ComputePushOfEndPressures(connection, pressure_low, pressure_high, step_duration, given_terms);
}
// NOLINTEND(bugprone-easily-swappable-parameters)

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

// The absolute value of a volume error (m3/s), +0.0 for both zeros: x + 0.0 turns -0.0 into +0.0 and changes no other
// value. The worst rate is reported by both halves, and the GPU's largest rate starts at +0.0, so no rate may be -0.0.
FLUIDITY_CPU_AND_GPU constexpr double ComputeAbsoluteVolumeError(double volume_error) noexcept {
  return volume_error < 0.0 ? -volume_error : volume_error + 0.0;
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
  const double absolute_volume_error = ComputeAbsoluteVolumeError(volume_error);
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
  const double absolute_volume_error = ComputeAbsoluteVolumeError(volume_error);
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

// Adds to `own_weight` (m3/(Pa s), the own weight of the equation `equation_index` after its connections) g =
// flow_per_pressure of every blocking-material face at the equation, gathered over the cell's face pieces in ascending
// face place and, on one piece, in input order, which is the order the CPU half adds them in (after every connection):
// each face adds g x material_face_scale[face] (null: g, bit for bit) once for each of its solved ends that is this
// equation. Returns `own_weight` unchanged for a cell with no face.
FLUIDITY_CPU_AND_GPU inline double ApplyMaterialFaceWeightsOfEquation(
    const EquationArrays& arrays,
    const double* material_face_scale,
    std::uint32_t equation_index,
    double own_weight
) noexcept {
  if (arrays.material_face_count == 0) {
    return own_weight;
  }
  const grid::CellFacePieces pieces =
      grid::FindFacePieces(arrays.tables, arrays.cell_equations[equation_index].cell_index);
  for (int piece = 0; piece < pieces.count; ++piece) {
    const MaterialFaceRun run =
        FindMaterialFacesOfPiece(arrays.material_faces, arrays.material_face_count, pieces.faces[piece].value);
    for (std::uint32_t face = run.first; face < run.end; ++face) {
      const double face_weight = arrays.material_face_coefficients[face].flow_per_pressure;
      const double weight = material_face_scale == nullptr ? face_weight : face_weight * material_face_scale[face];
      if (arrays.material_face_end_low[face] == equation_index) {
        own_weight = own_weight + weight;
      }
      if (arrays.material_face_end_high[face] == equation_index) {
        own_weight = own_weight + weight;
      }
    }
  }
  return own_weight;
}

// Computes the own weight of the equation `equation_index` (m3/(Pa s)): its squeeze allowance plus, for each connection
// in ascending face place, flow_per_pressure x connection_scale (ComputeOwnWeightTermOfConnection), plus g of each
// blocking-material face at the cell (ApplyMaterialFaceWeightsOfEquation, scaled by `material_face_scale` when it is
// given), checked to be finite. `connection_scale` is by face place and `material_face_scale` by face, each null for 1.
// Fails: the failures of the term step, at the first failing connection (face_place the connection); kNotFinite  the
// sum is not finite (at the cell)
FLUIDITY_CPU_AND_GPU inline EquationValue ComputeOwnWeightOfEquation(
    const EquationArrays& arrays,
    const double* connection_scale,
    const double* material_face_scale,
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
  own_weight = ApplyMaterialFaceWeightsOfEquation(arrays, material_face_scale, equation_index, own_weight);
  const PieceValue checked = ComputeCheckedSum(own_weight);
  if (checked.error != PressureError::kNone) {
    return {.error = checked.error, .magnitude = checked.magnitude};
  }
  return {.value = checked.value};
}

// ComputeOwnWeightOfEquation with the faces' g unscaled.
FLUIDITY_CPU_AND_GPU inline EquationValue ComputeOwnWeightOfEquation(
    const EquationArrays& arrays,
    const double* connection_scale,
    std::uint32_t equation_index
) noexcept {
  return ComputeOwnWeightOfEquation(arrays, connection_scale, nullptr, equation_index);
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
      .absolute_error = ComputeAbsoluteVolumeError(volume_error),
      .squared_error = squared.value,
      .is_above_limit = ComputeIsAboveVolumeErrorLimit(equation, volume_error, max_volume_error_rate),
  };
}

// Computes the right-side term of the sealed gas blobs in the equation `equation_index` (m3/s), gathered
// over the cell's pieces in ascending face place: + g r_j / D_j for each connection of the cell that leads to sealed
// gas blob j, with r_j and D_j the blob's right side and divisor. The bits of ComputeSealedGasRightSideOfRow, which
// reads every connection for each cell; 0 for a cell with no such connection, and for equations with no sealed gas
// blob, where no array of a blob is read.
FLUIDITY_CPU_AND_GPU inline double
ComputeSealedGasRightSideOfCell(const EquationArrays& arrays, std::uint32_t equation_index) noexcept {
  double term = 0.0;
  if (arrays.sealed_gas_blob_count == 0) {
    return term;
  }
  const grid::CellFacePieces pieces =
      grid::FindFacePieces(arrays.tables, arrays.cell_equations[equation_index].cell_index);
  for (int piece = 0; piece < pieces.count; ++piece) {
    const std::uint32_t face_place = pieces.faces[piece].value;
    const CellConnection* connection = FindConnectionAt(arrays.connections, arrays.connection_count, face_place);
    if (connection == nullptr) {
      continue;
    }
    const std::uint32_t blob = arrays.blob_of_connection[face_place];
    if (blob == kNoBlob || ComputeLiquidEquationOfConnection(*connection) != equation_index) {
      continue;
    }
    term = term
        + ((connection->flow_per_pressure * arrays.sealed_gas_right_sides[blob]) / arrays.sealed_gas_divisors[blob]);
  }
  return term;
}

// Computes the square of the right side of the equation `equation_index` (m^6/s^2), the right side gathered over the
// cell's connections in ascending face place as ComputeRightHandSideOfEquation does, then the term of its sealed gas
// blobs (ComputeSealedGasRightSideOfCell), which equals the CPU's one pass over the connections
// (ApplyConnectionToRightHandSides) and its blob term.
// Fails: kNotFinite  the square is not finite (at the cell)
FLUIDITY_CPU_AND_GPU inline PieceValue
ComputeRightSideSquareOfEquation(const EquationArrays& arrays, std::uint32_t equation_index) noexcept {
  EquationCall call;
  call.tables = arrays.tables;
  const double connection_right_side = ComputeRightHandSideOfEquation(
      call,
      arrays.connections,
      arrays.connection_count,
      arrays.cell_equations,
      equation_index
  );
  const double right_side = arrays.sealed_gas_blob_count == 0
      ? connection_right_side
      : connection_right_side + ComputeSealedGasRightSideOfCell(arrays, equation_index);
  return ComputeCheckedSum(right_side * right_side);
}

// Computes the pressure of the sealed gas blob `blob_index` (Pa above the atmosphere) after the pressure `pressure`
// (Pa, by cell place): p_j = (r_j + the sum over the blob's connections of g p_c) / D_j, with p_c the pressure of the
// liquid cell of connection c, g its flow_per_pressure, and r_j and D_j the blob's right side and divisor (step 21, C2
// (b)). The sum is ComputeSumOverBlobConnections, the per-group rule of design step 20. Not checked for overflow: the
// caller checks the result is finite. Requires: `blob_index` is below sealed_gas_blob_count; `pressure` is finite in
// the liquid cell of every connection of
//   the blob.
FLUIDITY_CPU_AND_GPU inline double ComputeSealedGasPressureOfBlob(
    const EquationArrays& arrays,
    std::uint32_t blob_index,
    const double* pressure
) noexcept {
  const double weighted_sum =
      ComputeSumOverBlobConnections(arrays, blob_index, [&arrays, pressure](const CellConnection& connection) {
        const std::uint32_t liquid_equation = ComputeLiquidEquationOfConnection(connection);
        return connection.flow_per_pressure * pressure[arrays.cell_equations[liquid_equation].cell_index.value];
      });
  return (arrays.sealed_gas_right_sides[blob_index] + weighted_sum) / arrays.sealed_gas_divisors[blob_index];
}

// The equation of one sealed gas blob after the solve, or the error that stopped it.
struct SealedGasEquationResult {
  PressureError error = PressureError::kNone;
  double magnitude = 0;  // The offending value when error is not kNone.
  double volume_error = 0;  // m3/s: inflow after the solve + heat + boundary - S (p_j - c_j).
  double rate = 0;  // 1/s: |volume_error| / gas_volume.
};

// Computes the volume error of the equation of the sealed gas blob `blob_index` (m3/s) from the velocity `velocity`
// (m/s along +axis, by face place) and the blob's pressure `sealed_gas_pressure` (Pa above the atmosphere), with
// S = ComputeGasSqueezeAllowance of the blob, c its pressure_above_atmosphere and inflow = the sum over the blob's
// connections (ComputeSumOverBlobConnections) of - s (open_area velocity + solid_volume_rate), s = +1 when the air end
// of the connection is its low end, else -1.
//   kIncluded  inflow + heat_volume_rate + boundary_volume_rate - S (q - c), added in this order
//   kLeftOut   inflow of the open areas only (no solid_volume_rate) - S q: a search direction has no given rate
// Fails: kNotFinite  the squeeze allowance or the volume error is not finite (magnitude the value)
// clang-tidy: the step duration, the pressure and the array are distinct quantities, in the order of the formula.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline PieceValue ComputeSealedGasVolumeErrorOfBlob(
    const EquationArrays& arrays,
    std::uint32_t blob_index,
    double step_duration,
    double sealed_gas_pressure,
    const double* velocity,
    GivenTerms given_terms
) noexcept {
  const SealedGasBlob& blob = arrays.sealed_gas_blobs[blob_index];
  const bool is_included = given_terms == GivenTerms::kIncluded;
  const double squeeze_allowance =
      ComputeGasSqueezeAllowance(blob.gas_volume, blob.background_pressure, blob.heat_ratio, step_duration);
  const double inflow =
      ComputeSumOverBlobConnections(arrays, blob_index, [velocity, is_included](const CellConnection& connection) {
        const double open_flow = connection.open_area * velocity[connection.face_piece_index.value];
        const double flow = is_included ? open_flow + connection.solid_volume_rate : open_flow;
        return connection.equation_low == kNoEquation ? 0.0 - flow : flow;
      });
  double volume_error = inflow;
  if (is_included) {
    volume_error = volume_error + blob.heat_volume_rate;
    volume_error = volume_error + blob.boundary_volume_rate;
    volume_error = volume_error - (squeeze_allowance * (sealed_gas_pressure - blob.pressure_above_atmosphere));
  } else {
    volume_error = volume_error - (squeeze_allowance * sealed_gas_pressure);
  }
  if (!math::IsFinite(volume_error)) {
    return {.error = PressureError::kNotFinite, .magnitude = volume_error};
  }
  return {.value = volume_error};
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// Computes the volume error and its rate of the equation of the sealed gas blob `blob_index` (step 21) from the
// velocity after pressure `velocity` (m/s along +axis, by face place) and the blob's pressure `sealed_gas_pressure` (Pa
// above the atmosphere): the volume error is ComputeSealedGasVolumeErrorOfBlob with kIncluded. The rate is its
// absolute value over the gas volume.
// Fails: kNotFinite  the squeeze allowance, the volume error or the rate is not finite (magnitude the value)
// clang-tidy: the step duration, the pressure and the two arrays are distinct quantities, in the order of the formula.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline SealedGasEquationResult ComputeSealedGasEquationOfBlob(
    const EquationArrays& arrays,
    std::uint32_t blob_index,
    double step_duration,
    double sealed_gas_pressure,
    const double* velocity
) noexcept {
  const PieceValue error = ComputeSealedGasVolumeErrorOfBlob(
      arrays,
      blob_index,
      step_duration,
      sealed_gas_pressure,
      velocity,
      GivenTerms::kIncluded
  );
  if (error.error != PressureError::kNone) {
    return {.error = error.error, .magnitude = error.magnitude};
  }
  const double rate = ComputeAbsoluteVolumeError(error.value) / arrays.sealed_gas_blobs[blob_index].gas_volume;
  if (!math::IsFinite(rate)) {
    return {.error = PressureError::kNotFinite, .magnitude = rate};
  }
  return {.volume_error = error.value, .rate = rate};
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// Computes the own weight of the sealed gas blob `blob_index` (m3/(Pa s)): S + the sum over its connections
// (ComputeSumOverBlobConnections, the per-group rule of design step 20) of flow_per_pressure x connection_scale, the
// scale read at the connection's face place (null: 1). With a null scale it is the divisor D of the build, bit for bit.
// Requires: each scale at a connection of the blob is finite and not negative (the caller has checked it).
// Fails: kNotFinite  the squeeze allowance or the own weight is not finite (magnitude the value)
FLUIDITY_CPU_AND_GPU inline PieceValue ComputeSealedGasOwnWeightOfBlob(
    const EquationArrays& arrays,
    std::uint32_t blob_index,
    double step_duration,
    const double* connection_scale
) noexcept {
  const SealedGasBlob& blob = arrays.sealed_gas_blobs[blob_index];
  const double squeeze_allowance =
      ComputeGasSqueezeAllowance(blob.gas_volume, blob.background_pressure, blob.heat_ratio, step_duration);
  const double weight_sum =
      ComputeSumOverBlobConnections(arrays, blob_index, [connection_scale](const CellConnection& connection) {
        return ComputeOwnWeightTermOfConnection(connection, connection_scale).value;
      });
  const double own_weight = squeeze_allowance + weight_sum;
  if (!math::IsFinite(own_weight)) {
    return {.error = PressureError::kNotFinite, .magnitude = own_weight};
  }
  return {.value = own_weight};
}

// Computes the velocity after pressure of the blocking-material face `face_index` (m/s along +axis): its velocity
// before pressure plus (step_duration blocked_area / face_mass) (p_low - p_high) of the pressure `pressure` (Pa, by
// cell place), an end that is no equation cell at pressure 0 (ComputeMaterialVelocityAfterPressure). Reads the pressure
// and nothing else a solver keeps. Requires: `face_index` is below material_face_count; `pressure` is finite at the
// face's solved ends.
FLUIDITY_CPU_AND_GPU inline double
ComputeMaterialVelocityOfFace(const EquationArrays& arrays, std::uint32_t face_index, const double* pressure) noexcept {
  const std::uint32_t low = arrays.material_face_end_low[face_index];
  const std::uint32_t high = arrays.material_face_end_high[face_index];
  const double pressure_low = low == kNoEquation ? 0.0 : pressure[arrays.cell_equations[low].cell_index.value];
  const double pressure_high = high == kNoEquation ? 0.0 : pressure[arrays.cell_equations[high].cell_index.value];
  return ComputeMaterialVelocityAfterPressure(
      arrays.material_faces[face_index].velocity_before_pressure,
      arrays.material_face_coefficients[face_index].velocity_per_pressure,
      pressure_low,
      pressure_high
  );
}

// Computes the flow that blocking-material face `face_index` adds to the balance of its ends, relative to the flow
// the build counted at the face's velocity before pressure (m3/s, from the low end to the high end of the face's
// piece): the low end loses it and the high end gains it. The one place where a form picks the face's velocity after
// pressure, the way SolvePressure eliminates it or a given velocity.
//   given_velocity == nullptr  A (velocity after pressure - velocity before pressure) with the velocity after pressure
//                              recovered from `pressure`, an end that is no equation cell at pressure 0:
//                              A dt A / m (p_low - p_high), whatever the given terms. `pressure` is read.
//   given_velocity != nullptr  the velocity w = given_velocity[face_index] (m/s along +axis, by face) is given and
//                              `pressure` is not read: kIncluded A (w - velocity before pressure), which added to the
//                              build's A velocity before pressure - coverage_volume_rate makes A w -
//                              coverage_volume_rate; kLeftOut A w, a search direction with no velocity or coverage rate
//                              before pressure. The given velocity is the unknown of the joint solve, so no term in
//                              g (p_low - p_high) is added to it.
// Requires: `face_index` is below material_face_count; `pressure` is finite at the face's solved ends when it is read;
//   the given velocity is finite.
// clang-tidy: the pressure and the given velocity are two arrays of the call, named for what they hold.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline double ComputeFlowChangeOfMaterialFace(
    const EquationArrays& arrays,
    std::uint32_t face_index,
    const double* pressure,
    const double* given_velocity,
    GivenTerms given_terms
) noexcept {
  const BlockingMaterialFace& face = arrays.material_faces[face_index];
  if (given_velocity != nullptr) {
    const double velocity_change = given_terms == GivenTerms::kIncluded
        ? given_velocity[face_index] - face.velocity_before_pressure
        : given_velocity[face_index];
    return face.blocked_area * velocity_change;
  }
  const std::uint32_t low = arrays.material_face_end_low[face_index];
  const std::uint32_t high = arrays.material_face_end_high[face_index];
  const double pressure_low = low == kNoEquation ? 0.0 : pressure[arrays.cell_equations[low].cell_index.value];
  const double pressure_high = high == kNoEquation ? 0.0 : pressure[arrays.cell_equations[high].cell_index.value];
  const double velocity_change = ComputeMaterialVelocityAfterPressure(
      0.0,
      arrays.material_face_coefficients[face_index].velocity_per_pressure,
      pressure_low,
      pressure_high
  );
  return face.blocked_area * velocity_change;
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// Computes the push that `pressure` (Pa, by cell place) gives blocking-material face `face_index` (N s along +axis):
// step_duration x blocked_area x (p_low - p_high), an end that is no equation cell at pressure 0. Pressure only: no
// reference pressure, jump or velocity enters.
// Requires: `face_index` is below material_face_count; `pressure` is finite at the face's solved ends.
FLUIDITY_CPU_AND_GPU inline double ComputePushOfMaterialFace(
    const EquationArrays& arrays,
    std::uint32_t face_index,
    const double* pressure,
    double step_duration
) noexcept {
  const std::uint32_t low = arrays.material_face_end_low[face_index];
  const std::uint32_t high = arrays.material_face_end_high[face_index];
  const double pressure_low = low == kNoEquation ? 0.0 : pressure[arrays.cell_equations[low].cell_index.value];
  const double pressure_high = high == kNoEquation ? 0.0 : pressure[arrays.cell_equations[high].cell_index.value];
  return (step_duration * arrays.material_faces[face_index].blocked_area) * (pressure_low - pressure_high);
}

// Adds to `flow` (m3/s, the flow imbalance of the equation `equation_index` after its connections) the flow change of
// every blocking-material face at the equation, gathered over the cell's face pieces in ascending face place and, on
// one piece, in input order, which is the order ApplyMaterialFaceFlowChanges of the CPU half adds them in: the low end
// of a face loses ComputeFlowChangeOfMaterialFace, the high end gains it. The faces' velocity after pressure is
// `given_velocity` (m/s along +axis, by face) when it is given, else recovered from `pressure` (Pa, by cell place).
// Returns `flow` unchanged for a cell with no face.
// clang-tidy: the pressure and the given velocity are two arrays of the call, named for what they hold.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline double ApplyMaterialFaceFlowChangesOfEquation(
    const EquationArrays& arrays,
    const double* pressure,
    const double* given_velocity,
    std::uint32_t equation_index,
    GivenTerms given_terms,
    double flow
) noexcept {
  const grid::CellFacePieces pieces =
      grid::FindFacePieces(arrays.tables, arrays.cell_equations[equation_index].cell_index);
  for (int piece = 0; piece < pieces.count; ++piece) {
    const MaterialFaceRun run =
        FindMaterialFacesOfPiece(arrays.material_faces, arrays.material_face_count, pieces.faces[piece].value);
    for (std::uint32_t face = run.first; face < run.end; ++face) {
      const bool is_low = arrays.material_face_end_low[face] == equation_index;
      const bool is_high = arrays.material_face_end_high[face] == equation_index;
      if (!is_low && !is_high) {
        continue;
      }
      const double flow_change = ComputeFlowChangeOfMaterialFace(arrays, face, pressure, given_velocity, given_terms);
      flow = is_low ? flow - flow_change : flow + flow_change;
    }
  }
  return flow;
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// ApplyMaterialFaceFlowChangesOfEquation with every face's velocity recovered from the pressure.
FLUIDITY_CPU_AND_GPU inline double ApplyMaterialFaceFlowChangesOfEquation(
    const EquationArrays& arrays,
    const double* pressure,
    std::uint32_t equation_index,
    GivenTerms given_terms,
    double flow
) noexcept {
  return ApplyMaterialFaceFlowChangesOfEquation(arrays, pressure, nullptr, equation_index, given_terms, flow);
}

// Computes the volume rate that the free solid of `push` takes out of the push's cell for the given motion (m3/s):
// push . (xi - xi_before) = the sum over the six entries, in ascending entry, of (force_per_pressure,
// torque_per_pressure) x (xi - xi_before), with xi = free_solid_motion[6 s, 6 s + 6) (V m/s then Omega rad/s, world
// axes) for the solid s of the push, and xi_before the same entries of `free_solid_motion_before_pressure` (null:
// xi_before counts as 0, the form of a search direction). Each product is rounded alone and the six are added one after
// the other, with no contraction. Sign: SolvePressure eliminates the solid with xi - xi_before = dt G P, P = the sum of
// push_e p_e. The cell of push e then has the volume error ... - push_e . dt G P, so the coefficient of p_e' in the
// error of cell e is -dt push_e^T G push_e', that is minus the operator's +dt push^T G push (error = b - A p). The
// caller subtracts this flow from the cell's volume error and the given xi reproduces that term when xi = xi_before +
// dt G P.
// Requires: `free_solid_motion` holds 6 numbers for the solid of the push (finite), and the same for the motion before
//   pressure when it is given.
FLUIDITY_CPU_AND_GPU inline double ComputeMotionFlowOfPush(
    const FreeSolidPush& push,
    const double* free_solid_motion,
    const double* free_solid_motion_before_pressure
) noexcept {
  const std::size_t first_entry = std::size_t{6} * push.solid_index;
  double flow = 0.0;
  for (int entry = 0; entry < 6; ++entry) {
    const double motion = free_solid_motion[first_entry + static_cast<std::size_t>(entry)];
    const double motion_change = free_solid_motion_before_pressure == nullptr
        ? motion
        : motion - free_solid_motion_before_pressure[first_entry + static_cast<std::size_t>(entry)];
    const double push_entry = ReadSixEntry(push.force_per_pressure, push.torque_per_pressure, entry);
    flow = flow + (push_entry * motion_change);
  }
  return flow;
}

// The velocities of a coupled form that are given (CoupledVelocities of pressure/coupled_solve_pieces.h) as plain
// pointers on the processor the step runs on. A null pointer means the part is not given: the material faces are then
// eliminated (their velocity is recovered from the pressure) and the free solids have no term of their own in the
// cells.
struct GivenMotion {
  const double* material_velocity = nullptr;  // m/s along +axis, one for each BlockingMaterialFace, input order.
  const double* free_solid_motion = nullptr;  // V (m/s) then Omega (rad/s), 6 for each free solid.
  // The same layout, read with GivenTerms::kIncluded; null counts as 0, as a search direction has no motion before.
  const double* free_solid_motion_before_pressure = nullptr;
};

// Takes from `flow` (m3/s, the flow imbalance of the equation `equation_index` after its faces) the flow of the given
// free-solid motion at every push of the cell, in ascending push index (the order of the sorted pushes: ascending
// solid, then cell, so a cell with several pushes takes them by ascending solid): push . (xi - xi_before) with
// GivenTerms::kIncluded, push . xi with kLeftOut (ComputeMotionFlowOfPush), exactly as the CPU half subtracts them one
// push after the other. The cell's pushes are those listed in arrays.free_solids.push_order. Returns `flow` unchanged
// for a cell with no push.
// Requires: arrays.free_solids lists the pushes (the build on the GPU fills it); `given.free_solid_motion` holds 6
//   numbers for each solid, and the same for the motion before pressure when it is read.
FLUIDITY_CPU_AND_GPU inline double ApplyFreeSolidFlowsOfEquation(
    const EquationArrays& arrays,
    const GivenMotion& given,
    GivenTerms given_terms,
    std::uint32_t equation_index,
    double flow
) noexcept {
  const double* motion_before_pressure =
      given_terms == GivenTerms::kIncluded ? given.free_solid_motion_before_pressure : nullptr;
  const FreeSolidArrays& solids = arrays.free_solids;
  for (std::uint32_t entry = solids.push_starts[equation_index]; entry < solids.push_starts[equation_index + 1];
       ++entry) {
    const FreeSolidPush& push = solids.pushes[solids.push_order[entry]];
    flow = flow - ComputeMotionFlowOfPush(push, given.free_solid_motion, motion_before_pressure);
  }
  return flow;
}

// Computes the volume error of the equation `equation_index` (m3/s) from `pressure` (Pa, by cell place) and `velocity`:
// the flow of ComputeFlowOfEquation, the flow change of the cell's blocking-material faces
// (ApplyMaterialFaceFlowChangesOfEquation with `given.material_velocity`, none without faces), the flow of the given
// free-solid motion (`apply_push_flows`, only when `given.free_solid_motion` is not null), then
// ComputeVolumeErrorOfEquation at the cell. This is the one copy of that arithmetic: a caller gives the step that
// takes the cell's pushes from the flow, because the lists that find a cell's pushes (arrays.free_solids.push_order)
// are filled by the GPU build only.
// Requires: `apply_push_flows(flow)` returns `flow` (m3/s) less the motion flow of each push of the cell, in ascending
//   solid, as ApplyFreeSolidFlowsOfEquation does.
// Fails: as ComputeFlowOfEquation; the failures of ComputeVolumeErrorOfEquation (at the cell)
template <typename ApplyPushFlows>
  requires std::invocable<ApplyPushFlows&, double>
FLUIDITY_CPU_AND_GPU inline EquationValue ComputeVolumeErrorOfEquationWithPushFlows(
    const EquationArrays& arrays,
    const double* pressure,
    const double* velocity,
    const GivenMotion& given,
    std::uint32_t equation_index,
    GivenTerms given_terms,
    ApplyPushFlows apply_push_flows
) noexcept {
  const EquationValue flow = ComputeFlowOfEquation(arrays, velocity, equation_index, given_terms);
  if (flow.error != PressureError::kNone) {
    return flow;
  }
  const CellEquation& equation = arrays.cell_equations[equation_index];
  double flow_with_given = flow.value;
  if (arrays.material_face_count > 0) {
    flow_with_given = ApplyMaterialFaceFlowChangesOfEquation(
        arrays,
        pressure,
        given.material_velocity,
        equation_index,
        given_terms,
        flow_with_given
    );
  }
  if (given.free_solid_motion != nullptr) {
    flow_with_given = apply_push_flows(flow_with_given);
  }
  const PieceValue error =
      ComputeVolumeErrorOfEquation(equation, flow_with_given, pressure[equation.cell_index.value], given_terms);
  if (error.error != PressureError::kNone) {
    return {.error = error.error, .magnitude = error.magnitude};
  }
  return {.value = error.value};
}

// Computes the volume error of the equation `equation_index` (m3/s), with the pushes of the free solids taken from
// arrays.free_solids (ComputeVolumeErrorOfEquationWithPushFlows with ApplyFreeSolidFlowsOfEquation).
// Fails: as ComputeVolumeErrorOfEquationWithPushFlows
FLUIDITY_CPU_AND_GPU inline EquationValue ComputeVolumeErrorOfEquationAt(
    const EquationArrays& arrays,
    const double* pressure,
    const double* velocity,
    const GivenMotion& given,
    std::uint32_t equation_index,
    GivenTerms given_terms
) noexcept {
  return ComputeVolumeErrorOfEquationWithPushFlows(
      arrays,
      pressure,
      velocity,
      given,
      equation_index,
      given_terms,
      [&arrays, &given, given_terms, equation_index](double flow) {
        return ApplyFreeSolidFlowsOfEquation(arrays, given, given_terms, equation_index, flow);
      }
  );
}

// ComputeVolumeErrorOfEquationAt with nothing given: the faces' velocity is recovered from the pressure and the free
// solids add no term.
FLUIDITY_CPU_AND_GPU inline EquationValue ComputeVolumeErrorOfEquationAt(
    const EquationArrays& arrays,
    const double* pressure,
    const double* velocity,
    std::uint32_t equation_index,
    GivenTerms given_terms
) noexcept {
  const GivenMotion nothing_given;
  return ComputeVolumeErrorOfEquationAt(arrays, pressure, velocity, nothing_given, equation_index, given_terms);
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
inline constexpr std::uint32_t kPassBlobMeans = 5;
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
  // Whether this item writes the failure when its key is the smallest. Every item is the writer of its own key, except
  // the cells of a connection that fails in a gather: both end cells offer the connection's key, and only the cell of
  // its low end (of its high end when it has no low equation) writes, so each key has one writer.
  bool is_failure_writer = true;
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

// The outcome of the equation `equation_index` whose gather returned `failed`: the key and failure of its connection or
// of its cell. A connection's failure is written by one end only: the equation of its low end, else that of its high
// end (is_failure_writer); both ends still offer the key.
FLUIDITY_CPU_AND_GPU inline OfferedFailure
ToEquationOffer(const EquationArrays& arrays, const EquationValue& failed, std::uint32_t equation_index) noexcept {
  const std::uint32_t cell_place = arrays.cell_equations[equation_index].cell_index.value;
  OfferedFailure offered = {
      .failure_key = ComputeEquationValueFailureKey(failed, cell_place),
      .failure = ToEquationValueFailure(failed, cell_place),
  };
  if (failed.face_place != grid::kNoIndex) {
    const CellConnection* connection = FindConnectionAt(arrays.connections, arrays.connection_count, failed.face_place);
    if (connection != nullptr) {
      const std::uint32_t writer_equation =
          connection->equation_low != kNoEquation ? connection->equation_low : connection->equation_high;
      offered.is_failure_writer = writer_equation == equation_index;
    }
  }
  return offered;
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
    return ToEquationOffer(arrays, value, equation_index);
  }
  flow_imbalance[equation.cell_index.value] = value.value;
  return {};
}

// Writes the volume error (m3/s) of the equation `equation_index` to volume_error[its cell place], with the velocities
// of `given` (ComputeVolumeErrorOfEquationAt).
FLUIDITY_CPU_AND_GPU inline OfferedFailure ApplyVolumeErrorAt(
    const EquationArrays& arrays,
    const double* pressure,
    const double* velocity,
    const GivenMotion& given,
    GivenTerms given_terms,
    std::uint32_t equation_index,
    double* volume_error
) noexcept {
  const CellEquation& equation = arrays.cell_equations[equation_index];
  const EquationValue value =
      ComputeVolumeErrorOfEquationAt(arrays, pressure, velocity, given, equation_index, given_terms);
  if (value.error != PressureError::kNone) {
    return ToEquationOffer(arrays, value, equation_index);
  }
  volume_error[equation.cell_index.value] = value.value;
  return {};
}

// Writes the volume error (m3/s) of the equation `equation_index` to volume_error[its cell place], with nothing given.
FLUIDITY_CPU_AND_GPU inline OfferedFailure ApplyVolumeErrorAt(
    const EquationArrays& arrays,
    const double* pressure,
    const double* velocity,
    GivenTerms given_terms,
    std::uint32_t equation_index,
    double* volume_error
) noexcept {
  const GivenMotion nothing_given;
  return ApplyVolumeErrorAt(arrays, pressure, velocity, nothing_given, given_terms, equation_index, volume_error);
}

// Writes the own weight (m3/(Pa s)) of the equation `equation_index` to own_weight[its cell place], the faces' g scaled
// by `material_face_scale` (by face, null: unscaled).
FLUIDITY_CPU_AND_GPU inline OfferedFailure ApplyOwnWeightAt(
    const EquationArrays& arrays,
    const double* connection_scale,
    const double* material_face_scale,
    std::uint32_t equation_index,
    double* own_weight
) noexcept {
  const CellEquation& equation = arrays.cell_equations[equation_index];
  const EquationValue value = ComputeOwnWeightOfEquation(arrays, connection_scale, material_face_scale, equation_index);
  if (value.error != PressureError::kNone) {
    return ToEquationOffer(arrays, value, equation_index);
  }
  own_weight[equation.cell_index.value] = value.value;
  return {};
}

// Writes the own weight (m3/(Pa s)) of the equation `equation_index` to own_weight[its cell place], the faces' g
// unscaled.
FLUIDITY_CPU_AND_GPU inline OfferedFailure ApplyOwnWeightAt(
    const EquationArrays& arrays,
    const double* connection_scale,
    std::uint32_t equation_index,
    double* own_weight
) noexcept {
  return ApplyOwnWeightAt(arrays, connection_scale, nullptr, equation_index, own_weight);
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

// Offers the failure of the weighted value of the equation `equation_index` (a value that is not finite in a kSealed
// blob, at the cell, in pass kPassSolveCells) and writes nothing: the weighted values are never stored. The run
// partials of the blob means sum filled_volume x value (ComputeWeightedRunPartialOfBlobAt) straight from the input, so
// no array holds them and no solve vector is borwas_applied. The value is the equation's carried pressure
// (ValueSource::kCarriedPressure) or `values` at its cell place.
FLUIDITY_CPU_AND_GPU inline OfferedFailure CheckWeightedValueAt(
    const EquationArrays& arrays,
    const PressureBlob* blobs,
    const double* values,
    ValueSource value_source,
    std::uint32_t equation_index
) noexcept {
  const PieceValue value = ComputeWeightedValueOfEquation(arrays, blobs, values, equation_index, value_source);
  if (value.error != PressureError::kNone) {
    const std::uint32_t cell_place = arrays.cell_equations[equation_index].cell_index.value;
    return {
        .failure_key = ComputeSolveCellFailureKey(cell_place),
        .failure = ToEquationItemFailure(value.error, value.magnitude, cell_place),
    };
  }
  return {};
}

// The partial of the run that starts at `position` of the equations listed by blob (order_by_blob), for the weighted
// values: filled_volume x value of each equation of the run, added in ascending equation index to one running sum that
// starts at +0.0 (the unit of the values times m3). A run is the equations of one blob in one cell block, as
// ComputeRunPartialOfBlobAt takes it, and the weighted value of each equation is the one
// ComputeWeightedValueOfEquation gives, read from `values` or the carried pressure here, so the CPU's partials
// (ApplyGroupTotalsOfBlobs) and these are the same bits. Requires: ComputeIsBlobRunStartAt is true at `position`; no
// value is a failure (CheckWeightedValueAt offered none).
// clang-tidy: the number of equations and the position are two counts of the list, in that order.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline double ComputeWeightedRunPartialOfBlobAt(
    const EquationArrays& arrays,
    const PressureBlob* blobs,
    const double* values,
    ValueSource value_source,
    const std::uint32_t* order_by_blob,
    std::uint32_t equation_count,
    std::uint32_t position
) noexcept {
  const CellEquation& first = arrays.cell_equations[order_by_blob[position]];
  const std::uint32_t blob = first.blob_index;
  const std::uint32_t block = first.cell_index.value / kEquationCellsPerBlock;
  double run_partial = 0.0;
  for (std::uint32_t entry = position; entry < equation_count; ++entry) {
    const std::uint32_t equation_index = order_by_blob[entry];
    const CellEquation& member = arrays.cell_equations[equation_index];
    if (member.blob_index != blob || (member.cell_index.value / kEquationCellsPerBlock) != block) {
      break;
    }
    run_partial += ComputeWeightedValueOfEquation(arrays, blobs, values, equation_index, value_source).value;
  }
  return run_partial;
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

// Takes from volume_error[cell place] of the equation `equation_index` the volume rate that the free solids' motion
// takes out of its cell, outflow_rate[cell place] (m3/s, both by cell place). Offers the failure of a result that is
// not finite (kNotFinite at the cell, pass kPassSolveCells); the entry is then not written.
FLUIDITY_CPU_AND_GPU inline OfferedFailure ApplyOutflowToVolumeErrorAt(
    const EquationArrays& arrays,
    const double* outflow_rate,
    std::uint32_t equation_index,
    double* volume_error
) noexcept {
  const std::uint32_t cell_place = arrays.cell_equations[equation_index].cell_index.value;
  const double reduced = volume_error[cell_place] - outflow_rate[cell_place];
  if (!math::IsFinite(reduced)) {
    return {
        .failure_key = ComputeSolveCellFailureKey(cell_place),
        .failure = ToEquationItemFailure(PressureError::kNotFinite, reduced, cell_place),
    };
  }
  volume_error[cell_place] = reduced;
  return {};
}

}  // namespace fluidity::pressure
