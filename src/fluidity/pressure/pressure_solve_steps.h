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
//          ComputeCorrectedVelocityOfBlobConnection,
//          ComputeErrorLessSealedShare, ComputeSolidVelocityChange, ComputeResponseOfPush, ComputeDotOfSolid,
//          ComputeIsWithinVolumeErrorLimit, SolveEnd, ProgressRecord, kProgressRecordBytes, SolveScalars,
//          kSolveScalarsBytes, FreeSolidArrays, kPassInputPressures, kPassOperatorCells, kPassMaterialFaceTerms,
//          kPassSealedGasTerms, kPassSealedGasPressures, kPassPushResponses,
//          kPassTrueError, kPassRightSides, kPassRunningError, kPassLadder, kPassCorrections, ToSolveFailureKey,
//          ToSettledLadderFailureKey, ToLadderFailureKeyOfSettled,
//          CheckInputPressureAt, ApplyLocalProductAt, ApplyPushGroupPartialAt, ApplyPushSumOfSolidAt,
//          ApplySolidChangeAt, ApplyPushResponsesAt, ComputeDotOfFreeSolids, ApplyRightSideAt, ApplyTrueErrorAt,
//          CheckRunningErrorAt, ApplyCorrectionAt, ApplyDirectionAt, ApplyStepAt, ScalarStep, ComputeCarryRatioOfRz,
//          ComputeOperatorDot, ComputeStepLengthOfDq, ComputeEndOfRunningError
// Uses:    FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h), math::IsFinite (base/scalar_math.h), CellEquation,
//          CellConnection, PressureBlob, FreeSolidPush (pressure/pressure_equation_types.h), EquationArrays,
//          FindConnectionAt, FreeSolidPushSum, ComputeRightHandSideOfEquation (pressure/pressure_equations_steps.h),
//          GuidedInverseMass (pressure/free_solid_guide_math.h), EquationValue, PieceValue, ComputeCheckedSum,
//          ComputePressureAtEnd, ComputeAbsoluteVolumeError (pressure/solve_pieces_steps.h), grid::FindFacePieces
//          (grid/touching_cells.h)
// Used by: the CPU half of the pressure solve (pressure/pressure_solve_cpu.cc) and its tests
// Read:    docs/method-paper/fluidity-method.typ <sec-pressure-solve>

#pragma once

#include <cstddef>
#include <cstdint>

#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/base/tree_sum.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/touching_cells.h"
#include "fluidity/pressure/free_solid_guide_math.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations_steps.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_status_record.h"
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
// the cell's connections in ascending face place, then the term of the cell's sealed gas blobs
// (ComputeSealedGasRightSideOfCell: g r_j / D_j for each connection to blob j, 0 without sealed gas blobs). Not checked
// for overflow: the caller checks the value is finite.
FLUIDITY_CPU_AND_GPU inline double
ComputeRightSideOfEquation(const EquationArrays& arrays, std::uint32_t equation_index) noexcept {
  EquationCall call;
  call.tables = arrays.tables;
  const double connection_right_side = ComputeRightHandSideOfEquation(
      call,
      arrays.connections,
      arrays.connection_count,
      arrays.cell_equations,
      equation_index
  );
  if (arrays.sealed_gas_blob_count == 0) {
    return connection_right_side;  // The bits of the equations without sealed gas, a -0.0 included.
  }
  return connection_right_side + ComputeSealedGasRightSideOfCell(arrays, equation_index);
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

// Computes the velocity after the pressure `pressure` of a connection whose air end is a cell of a sealed gas blob (m/s
// along +axis), the correction of step 21 with the far end at the blob's pressure plus the connection's offset:
// velocity_in + velocity_per_pressure x (p_low - p_high + pressure_jump), with p_gas + reference_pressure at the air
// end. `velocity_in` is the velocity before pressure and `sealed_gas_pressure` the blob's pressure p_gas (Pa above the
// atmosphere), the value ComputeSealedGasPressureOfBlob gives. A connection that is no blob connection takes
// ComputeCorrectedVelocityOfConnection.
// Fails: kBadInput   `velocity_in`, `sealed_gas_pressure` or a pressure of an equation end is not finite (magnitude the
//                    value)
//        kNotFinite  the result is not finite
// clang-tidy: the velocity before pressure and the pressure of the blob are two numbers named for what they hold.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline PieceValue ComputeCorrectedVelocityOfBlobConnection(
    const EquationArrays& arrays,
    const double* pressure,
    const CellConnection& connection,
    double velocity_in,
    double sealed_gas_pressure
) noexcept {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  const double air_end_pressure = sealed_gas_pressure + connection.reference_pressure;
  const double pressure_low = connection.equation_low == kNoEquation
      ? air_end_pressure
      : pressure[arrays.cell_equations[connection.equation_low].cell_index.value];
  const double pressure_high = connection.equation_high == kNoEquation
      ? air_end_pressure
      : pressure[arrays.cell_equations[connection.equation_high].cell_index.value];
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

// ---- The steps of the GPU half of the solve ----
//
// The GPU half runs the same loop as the CPU, one launch for each parallel phase, one thread for each item. The scalars
// of the loop (rz, dq, the step sizes) stay in the two records below, on the GPU; every launch of the loop reads the
// progress record first and returns at once when the solve has ended. The CPU half reads the progress record every
// iterations_per_progress_read iterations.

// Why the solve has stopped, or kRunning. Written by the scalar steps and the stage that settles a failure.
enum class SolveEnd : std::uint8_t {
  kRunning,  // The loop goes on.
  kWithinLimits,  // The kept error passes the stop rule: the CPU half corrects the velocity and runs the check.
  kIterationLimit,  // max_iterations iterations were made, or max_iterations is 0.
  kFailed,  // A failure: in `failure` when failure_key is kNoFailureKey, else the item with that key writes it.
};

// The progress record of the solve loop, in the buffers: what the CPU half reads every iterations_per_progress_read
// iterations. 64 bytes.
struct ProgressRecord {
  std::uint32_t iteration = 0;  // Iterations made.
  SolveEnd end = SolveEnd::kRunning;  // The finished flag: kRunning until the solve has ended.
  PressureFailure failure{};  // Valid when end is kFailed and failure_key is kNoFailureKey, or after the second launch.
  double rz = 0;  // Pa m3/s, error . z of the last iteration.
  double dq = 0;  // Pa m3/s, d . A d of the last iteration.
  std::uint64_t failure_key = kNoFailureKey;  // The smallest key an item of a failing stage offered.
};

// Bytes. The 4-byte count, the 1-byte flag and 3 bytes of padding, the 32-byte failure, two doubles and the 8-byte
// key. Checked below.
inline constexpr std::uint32_t kProgressRecordBytes = 64;
static_assert(sizeof(ProgressRecord) == kProgressRecordBytes, "the estimate and the type of the record agree");

// The numbers of the loop that the CPU half never reads, on the GPU, in the buffers. 64 bytes.
struct SolveScalars {
  double rz_before = 0;  // Pa m3/s, rz of the iteration before; valid when has_rz_before.
  double step_length = 0;  // No unit, rz / dq.
  double carry_ratio = 0;  // No unit, rz / rz_before, or 0 without an iteration before.
  double right_side_norm = 0;  // m3/s, the 2-norm of the right side; only read with a surface tension term.
  double dot_total = 0;  // The total of the last dot product: Pa m3/s, or (m3/s)^2 for a norm.
  double local_dot = 0;  // Pa m3/s, d . q_local.
  double solid_dot = 0;  // Pa m3/s, the part of d . A d that the free solids bring.
  std::uint32_t has_rz_before = 0;  // 1 once an iteration made an rz before; 0 at the start and after a restart.
  std::uint32_t is_any_above_limit = 0;  // 1 once a cell of the kept error is above its limit in this test.
};

// Bytes. Seven doubles and two 4-byte flags. Checked below.
inline constexpr std::uint32_t kSolveScalarsBytes = 64;
static_assert(sizeof(SolveScalars) == kSolveScalarsBytes, "the estimate and the type of the scalars agree");

// The free solids' arrays on the GPU, built once for a call from the sorted pushes (the pushes are the input of the
// build, in CPU memory, and are copied): the pushes themselves; for each equation the pushes of its cell in ascending
// push index (push_starts, push_order); the groups of the push sums (one group is the run of one solid's pushes in one
// cell block, group_first_push, and solid_first_group lists each solid's groups); the partial of each group and entry
// (group_partials, entry after entry); and the velocity change of each solid.
struct FreeSolidArrays {
  const FreeSolidPush* pushes = nullptr;
  const std::uint32_t* push_starts = nullptr;  // equation_count + 1 entries.
  const std::uint32_t* push_order = nullptr;  // push_count entries: push indexes by equation, ascending in each.
  const std::uint32_t* group_first_push = nullptr;  // group_count + 1 entries.
  const std::uint32_t* solid_first_group = nullptr;  // free_solid_count + 1 entries.
  double* group_partials = nullptr;  // 6 * group_count entries.
  FreeSolidPushSum* velocity_changes = nullptr;  // free_solid_count entries.
  std::uint32_t push_count = 0;
  std::uint32_t group_count = 0;
};

// The passes of the failure keys of the solve, one for each kind of item that can fail, in the order the CPU half
// checks them: the pressure given to the free solids' term of each cell, the operator of each cell, the term of the
// blocking-material faces in each cell, the term of the sealed gas blobs in each cell, the response of the pushes to
// each cell, the true error of each cell, the right side of each cell, the running error of each cell, the pass of the
// ladder (its failure, settled into the record: see ToSettledLadderFailureKey), the pressure of each sealed gas blob
// and the corrected velocity of each connection. The ladder's pass follows the running error and comes before the
// operator of the iteration.
inline constexpr std::uint32_t kPassInputPressures = 1;
inline constexpr std::uint32_t kPassOperatorCells = 2;
inline constexpr std::uint32_t kPassMaterialFaceTerms = 3;
inline constexpr std::uint32_t kPassSealedGasTerms = 4;
inline constexpr std::uint32_t kPassPushResponses = 5;
inline constexpr std::uint32_t kPassTrueError = 6;
inline constexpr std::uint32_t kPassRightSides = 7;
inline constexpr std::uint32_t kPassRunningError = 8;
inline constexpr std::uint32_t kPassLadder = 9;
inline constexpr std::uint32_t kPassSealedGasPressures = 10;
inline constexpr std::uint32_t kPassCorrections = 11;
static_assert(kPassInputPressures < kPassOperatorCells, "the passes are in the order the CPU half checks them");
static_assert(kPassOperatorCells < kPassMaterialFaceTerms, "the passes are in the CPU order");
static_assert(kPassMaterialFaceTerms < kPassSealedGasTerms, "the passes are in the CPU order");
static_assert(kPassSealedGasTerms < kPassPushResponses, "the passes are in the CPU order");
static_assert(kPassPushResponses < kPassTrueError, "the passes are in the CPU order");
static_assert(kPassTrueError < kPassRightSides, "the passes are in the CPU order");
static_assert(kPassRightSides < kPassRunningError, "the passes are in the CPU order");
static_assert(kPassRunningError < kPassLadder, "the passes are in the CPU order");
static_assert(kPassLadder < kPassSealedGasPressures, "the passes are in the CPU order");
static_assert(kPassSealedGasPressures < kPassCorrections, "the passes are in the CPU order");
static_assert(kPassCorrections < kFailureKeyPassLimit, "a pass number must fit the failure key");

// The failure key of item `item` (a cell place, a push index or a face place, as the pass says) of pass `pass`.
FLUIDITY_CPU_AND_GPU constexpr std::uint64_t ToSolveFailureKey(std::uint32_t pass, std::uint64_t item) noexcept {
  return ToPressureFailureKey(pass, item, 0, 1);
}

// The bits of a settled ladder key that hold the item of the ladder's own key: the ladder's pass number sits above
// them.
inline constexpr std::uint32_t kSettledLadderItemBits = 48;

// Gives the key under which the record holds a failure of the ladder's pass: the ladder's own key (its pass number from
// pressure/pressure_ladder_steps.h in bits 56 and up, an item below) packed into the item of pass kPassLadder, the
// ladder's pass number above the low 48 bits of its item. The launch that writes the failure needs the ladder's key
// back (ToLadderFailureKeyOfSettled). A key that cannot be packed, and the ladder's internal fault key, give the
// internal fault key.
// Example: the ladder's pass 9 and item 5 (the correction of the cell place 5) give pass kPassLadder with the item
//   9 x 2^48 + 5.
FLUIDITY_CPU_AND_GPU constexpr std::uint64_t ToSettledLadderFailureKey(std::uint64_t ladder_key) noexcept {
  constexpr std::uint64_t kItemMask = (std::uint64_t{1} << kSettledLadderItemBits) - 1;
  const std::uint64_t ladder_pass = ladder_key >> 56U;
  const std::uint64_t ladder_item = ladder_key & ((std::uint64_t{1} << 56U) - 1);
  const bool is_packable = ladder_key < kInternalFaultFailureKey && ladder_item <= kItemMask;
  if (!is_packable) {
    return kInternalFaultFailureKey;
  }
  return ToSolveFailureKey(kPassLadder, (ladder_pass << kSettledLadderItemBits) | ladder_item);
}

// Gives the ladder's own key back from the key ToSettledLadderFailureKey made, of pass kPassLadder.
FLUIDITY_CPU_AND_GPU constexpr std::uint64_t ToLadderFailureKeyOfSettled(std::uint64_t settled_key) noexcept {
  constexpr std::uint64_t kItemMask = (std::uint64_t{1} << kSettledLadderItemBits) - 1;
  const std::uint64_t packed_item = settled_key & ((std::uint64_t{1} << 56U) - 1);
  return ((packed_item >> kSettledLadderItemBits) << 56U) | (packed_item & kItemMask);
}

// Offers the failure of a pressure that is not finite in the cell of the equation `equation_index` (kBadInput, pass
// kPassInputPressures, the cell place): the check that precedes the free solids' term of the check.
FLUIDITY_CPU_AND_GPU inline OfferedFailure
CheckInputPressureAt(const EquationArrays& arrays, const double* pressure, std::uint32_t equation_index) noexcept {
  const std::uint32_t cell_place = arrays.cell_equations[equation_index].cell_index.value;
  if (math::IsFinite(pressure[cell_place])) {
    return {};
  }
  return {
      .failure_key = ToSolveFailureKey(kPassInputPressures, cell_place),
      .failure = ToEquationItemFailure(PressureError::kBadInput, pressure[cell_place], cell_place),
  };
}

// Writes the product of the equation `equation_index` with `direction`, without the free solids' term, to
// product[its cell place] (ComputeLocalProductOfEquation). Offers the failure of a direction that is not finite
// (kBadInput) or of a product that is not finite, at the cell (pass kPassOperatorCells, the cell place).
FLUIDITY_CPU_AND_GPU inline OfferedFailure ApplyLocalProductAt(
    const EquationArrays& arrays,
    const double* direction,
    std::uint32_t equation_index,
    double* product
) noexcept {
  const std::uint32_t cell_place = arrays.cell_equations[equation_index].cell_index.value;
  const std::uint64_t failure_key = ToSolveFailureKey(kPassOperatorCells, cell_place);
  const double own_direction = direction[cell_place];
  if (!math::IsFinite(own_direction)) {
    return {
        .failure_key = failure_key,
        .failure = ToEquationItemFailure(PressureError::kBadInput, own_direction, cell_place),
    };
  }
  const EquationValue local = ComputeLocalProductOfEquation(arrays, direction, equation_index);
  if (local.error != PressureError::kNone) {
    return {.failure_key = failure_key, .failure = ToEquationItemFailure(local.error, local.magnitude, cell_place)};
  }
  product[cell_place] = local.value;
  return {};
}

// Writes the partial of push group `group` for each of the six entries of a push: the sum, in ascending push, of the
// entry of the push times the direction of the push's cell, one running sum from 0.0 (design step 20), to
// solids.group_partials[entry * group_count + group].
FLUIDITY_CPU_AND_GPU inline void ApplyPushGroupPartialAt(
    const EquationArrays& arrays,
    const FreeSolidArrays& solids,
    const double* direction,
    std::uint32_t group
) noexcept {
  // NOLINTNEXTLINE(modernize-avoid-c-arrays): a plain array, since GPU code cannot call std::array's member functions.
  double partials[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  for (std::uint32_t push_index = solids.group_first_push[group]; push_index < solids.group_first_push[group + 1];
       ++push_index) {
    const FreeSolidPush& push = solids.pushes[push_index];
    const double pressure = direction[arrays.cell_equations[push.equation_index].cell_index.value];
    for (int entry = 0; entry < 6; ++entry) {
      const double entry_per_pressure = ReadSixEntry(push.force_per_pressure, push.torque_per_pressure, entry);
      partials[entry] = partials[entry] + (entry_per_pressure * pressure);
    }
  }
  for (int entry = 0; entry < 6; ++entry) {
    solids.group_partials[(static_cast<std::size_t>(entry) * solids.group_count) + group] = partials[entry];
  }
}

// Writes the push sums of solid `solid` to arrays.free_solid_push_sums: for each entry math::TreeSum over the partials
// of the solid's groups in ascending cell block (design step 20). A solid with no push sums to 0.
FLUIDITY_CPU_AND_GPU inline void
ApplyPushSumOfSolidAt(const EquationArrays& arrays, const FreeSolidArrays& solids, std::uint32_t solid) noexcept {
  const std::uint32_t first_group = solids.solid_first_group[solid];
  const std::uint32_t touched_group_count = solids.solid_first_group[solid + 1] - first_group;
  // NOLINTNEXTLINE(modernize-avoid-c-arrays): a plain array, since GPU code cannot call std::array's member functions.
  double totals[6];
  for (int entry = 0; entry < 6; ++entry) {
    const double* partials =
        solids.group_partials + (static_cast<std::size_t>(entry) * solids.group_count) + first_group;
    totals[entry] = math::TreeSum(partials, touched_group_count);
  }
  arrays.free_solid_push_sums[solid] = {
      .force = {.x = totals[0], .y = totals[1], .z = totals[2]},
      .torque = {.x = totals[3], .y = totals[4], .z = totals[5]},
  };
}

// Writes the velocity change of solid `solid` for its push sums (ComputeSolidVelocityChange) to
// solids.velocity_changes[solid].
FLUIDITY_CPU_AND_GPU inline void ApplySolidChangeAt(
    const EquationArrays& arrays,
    const FreeSolidArrays& solids,
    double step_duration,
    std::uint32_t solid
) noexcept {
  solids.velocity_changes[solid] = ComputeSolidVelocityChange(
      arrays.guided_inverse_masses[solid],
      arrays.free_solid_push_sums[solid],
      step_duration
  );
}

// Adds to product[cell place] of the equation `equation_index` the response of each push of its cell, in ascending push
// index (ComputeResponseOfPush with the solid's velocity change), as the CPU adds the pushes in their sorted order.
// Offers the failure of a sum that is not finite after a push (kNotFinite at the cell; pass kPassPushResponses, the
// push index); the cell's product is then not written.
FLUIDITY_CPU_AND_GPU inline OfferedFailure ApplyPushResponsesAt(
    const EquationArrays& arrays,
    const FreeSolidArrays& solids,
    std::uint32_t equation_index,
    double* product
) noexcept {
  const std::uint32_t first_entry = solids.push_starts[equation_index];
  const std::uint32_t end_entry = solids.push_starts[equation_index + 1];
  if (first_entry == end_entry) {
    return {};
  }
  const std::uint32_t cell_place = arrays.cell_equations[equation_index].cell_index.value;
  double value = product[cell_place];
  for (std::uint32_t entry = first_entry; entry < end_entry; ++entry) {
    const std::uint32_t push_index = solids.push_order[entry];
    const FreeSolidPush& push = solids.pushes[push_index];
    value = value + ComputeResponseOfPush(push, solids.velocity_changes[push.solid_index]);
    if (!math::IsFinite(value)) {
      return {
          .failure_key = ToSolveFailureKey(kPassPushResponses, push_index),
          .failure = ToEquationItemFailure(PressureError::kNotFinite, value, cell_place),
      };
    }
  }
  product[cell_place] = value;
  return {};
}

// Computes the part of d . A d that the free solids bring (Pa m3/s): the sum over the solids, in ascending solid, of
// their push sums dotted with their velocity change, one running sum from 0.0.
FLUIDITY_CPU_AND_GPU inline double ComputeDotOfFreeSolids(const EquationArrays& arrays, double step_duration) noexcept {
  double dot = 0.0;
  for (std::uint32_t solid = 0; solid < arrays.free_solid_count; ++solid) {
    const FreeSolidPushSum velocity_change = ComputeSolidVelocityChange(
        arrays.guided_inverse_masses[solid],
        arrays.free_solid_push_sums[solid],
        step_duration
    );
    dot = dot + ComputeDotOfSolid(arrays.free_solid_push_sums[solid], velocity_change);
  }
  return dot;
}

// Writes the right side of the equation `equation_index` (m3/s) to values[its cell place]. Offers the failure of a
// right side that is not finite (pass kPassRightSides, the cell place).
FLUIDITY_CPU_AND_GPU inline OfferedFailure
ApplyRightSideAt(const EquationArrays& arrays, std::uint32_t equation_index, double* values) noexcept {
  const std::uint32_t cell_place = arrays.cell_equations[equation_index].cell_index.value;
  const double right_side = ComputeRightSideOfEquation(arrays, equation_index);
  if (!math::IsFinite(right_side)) {
    return {
        .failure_key = ToSolveFailureKey(kPassRightSides, cell_place),
        .failure = ToEquationItemFailure(PressureError::kNotFinite, right_side, cell_place),
    };
  }
  values[cell_place] = right_side;
  return {};
}

// Writes the true error of the equation `equation_index` (m3/s) to error[its cell place]: the right side less
// product[cell place], less the share of a kSealed blob (ComputeErrorLessSealedShare). `blobs` is by blob index.
// Offers the failure of an error that is not finite (pass kPassTrueError, the cell place).
FLUIDITY_CPU_AND_GPU inline OfferedFailure ApplyTrueErrorAt(
    const EquationArrays& arrays,
    const PressureBlob* blobs,
    const double* product,
    std::uint32_t equation_index,
    double* error
) noexcept {
  const CellEquation& equation = arrays.cell_equations[equation_index];
  const std::uint32_t cell_place = equation.cell_index.value;
  const double true_error = ComputeRightSideOfEquation(arrays, equation_index) - product[cell_place];
  const double shared_error = ComputeErrorLessSealedShare(equation, blobs[equation.blob_index], true_error);
  if (!math::IsFinite(shared_error)) {
    return {
        .failure_key = ToSolveFailureKey(kPassTrueError, cell_place),
        .failure = ToEquationItemFailure(PressureError::kNotFinite, shared_error, cell_place),
    };
  }
  error[cell_place] = shared_error;
  return {};
}

// Tests the kept error of the equation `equation_index` against its limit: sets *is_any_above_limit to 1 when the cell
// is above max_volume_error_rate x filled_volume (every thread that sets it stores the same 1). Offers the failure of
// an error that is not finite (pass kPassRunningError, the cell place).
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: the error array, the limit and the flag are named for what they hold.
FLUIDITY_CPU_AND_GPU inline OfferedFailure CheckRunningErrorAt(
    const EquationArrays& arrays,
    const double* error,
    double max_volume_error_rate,
    std::uint32_t equation_index,
    std::uint32_t* is_any_above_limit
) noexcept {
  const CellEquation& equation = arrays.cell_equations[equation_index];
  const std::uint32_t cell_place = equation.cell_index.value;
  const double kept_error = error[cell_place];
  if (!math::IsFinite(kept_error)) {
    return {
        .failure_key = ToSolveFailureKey(kPassRunningError, cell_place),
        .failure = ToEquationItemFailure(PressureError::kNotFinite, kept_error, cell_place),
    };
  }
  if (!ComputeIsWithinVolumeErrorLimit(equation, kept_error, max_volume_error_rate)) {
    *is_any_above_limit = 1;
  }
  return {};
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// Writes the velocity after the pressure of the connection `connection_index` (m/s along +axis) to
// velocity_after[its face place], from velocity_before[face place] and `pressure`
// (ComputeCorrectedVelocityOfConnection). Offers the failure of the correction (pass kPassCorrections, the face place).
FLUIDITY_CPU_AND_GPU inline OfferedFailure ApplyCorrectionAt(
    const EquationArrays& arrays,
    const double* pressure,
    const double* velocity_before,
    std::uint32_t connection_index,
    double* velocity_after
) noexcept {
  const CellConnection& connection = arrays.connections[connection_index];
  const std::uint32_t face_place = connection.face_piece_index.value;
  const PieceValue corrected =
      ComputeCorrectedVelocityOfConnection(arrays, pressure, connection, velocity_before[face_place]);
  if (corrected.error != PressureError::kNone) {
    return {
        .failure_key = ToSolveFailureKey(kPassCorrections, face_place),
        .failure = ToConnectionItemFailure(corrected.error, corrected.magnitude, face_place),
    };
  }
  velocity_after[face_place] = corrected.value;
  return {};
}

// Writes the search direction of the equation `equation_index` (Pa) to direction[its cell place]: z + carry_ratio x d
// when an iteration came before (has_rz_before is 1, the old d), else z.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: the correction z and the direction d are two arrays of the call, named for what they hold.
FLUIDITY_CPU_AND_GPU inline void ApplyDirectionAt(
    const EquationArrays& arrays,
    const double* correction,
    double carry_ratio,
    std::uint32_t has_rz_before,
    std::uint32_t equation_index,
    double* direction
) noexcept {
  const std::uint32_t cell_place = arrays.cell_equations[equation_index].cell_index.value;
  direction[cell_place] =
      has_rz_before != 0 ? correction[cell_place] + (carry_ratio * direction[cell_place]) : correction[cell_place];
}

// Moves the pressure and the error of the equation `equation_index` along the direction and the product: p + step x d
// (Pa) and error - step x q (m3/s).
FLUIDITY_CPU_AND_GPU inline void ApplyStepAt(
    const EquationArrays& arrays,
    double step_length,
    const double* direction,
    const double* product,
    std::uint32_t equation_index,
    double* pressure,
    double* error
) noexcept {
  const std::uint32_t cell_place = arrays.cell_equations[equation_index].cell_index.value;
  pressure[cell_place] = pressure[cell_place] + (step_length * direction[cell_place]);
  error[cell_place] = error[cell_place] - (step_length * product[cell_place]);
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// What a scalar step of the loop gives: the failure that stopped it, or its value.
struct ScalarStep {
  PressureError error = PressureError::kNone;
  double magnitude = 0;  // The offending number when error is not kNone.
  double value = 0;  // The result when error is kNone.
  double dot = 0;  // For ComputeStepLengthOfDq and ComputeOperatorDot: d . A d.
};

// Computes the carry ratio of the iteration from rz = error . z (Pa m3/s): rz / rz_before, or 0 when no iteration came
// before (has_rz_before is 0; 1 otherwise). Fails: kNotFinite  rz is not finite; kEquationsNotPositive  rz is not above
// 0 (magnitude rz)
FLUIDITY_CPU_AND_GPU inline ScalarStep
ComputeCarryRatioOfRz(double rz, std::uint32_t has_rz_before, double rz_before) noexcept {
  if (!math::IsFinite(rz)) {
    return {.error = PressureError::kNotFinite, .magnitude = rz};
  }
  if (!(rz > 0.0)) {
    return {.error = PressureError::kEquationsNotPositive, .magnitude = rz};
  }
  return {.value = has_rz_before != 0 ? rz / rz_before : 0.0};
}

// Computes d . A d (Pa m3/s) of the operator: d . q_local + the free solids' part - the sealed gas blobs' part
// (`gas_dot`, the sum of G_j h_j; 0 without blobs, which leaves the sum as it was). Fails: kNotFinite  the sum is not
// finite (magnitude the sum)
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: the two parts of the dot, named for what they hold.
FLUIDITY_CPU_AND_GPU inline ScalarStep
ComputeOperatorDot(double local_dot, double solid_dot, double gas_dot = 0.0) noexcept {
  const double dot = (local_dot + solid_dot) - gas_dot;
  if (!math::IsFinite(dot)) {
    return {.error = PressureError::kNotFinite, .magnitude = dot};
  }
  return {.value = dot, .dot = dot};
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// Computes the step length rz / dq of the iteration (no unit) from the operator's dot dq. Fails: as ComputeOperatorDot;
// kEquationsNotPositive  dq is not above 0 (magnitude dq)
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: the doubles of the loop, named for what they hold.
FLUIDITY_CPU_AND_GPU inline ScalarStep
ComputeStepLengthOfDq(double local_dot, double solid_dot, double rz, double gas_dot = 0.0) noexcept {
  const ScalarStep operator_dot = ComputeOperatorDot(local_dot, solid_dot, gas_dot);
  if (operator_dot.error != PressureError::kNone) {
    return operator_dot;
  }
  if (!(operator_dot.dot > 0.0)) {
    return {.error = PressureError::kEquationsNotPositive, .magnitude = operator_dot.dot};
  }
  return {.value = rz / operator_dot.dot, .dot = operator_dot.dot};
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// Computes whether the loop ends at the test of the running error: kWithinLimits when max_iterations is above 0, no
// cell is above its limit (is_any_above_limit is 0; 1 otherwise) and, with a surface tension term
// (has_surface_tension_term is 1), the 2-norm of the error (the square root of error_square_sum, (m3/s)^2) is within
// jump_error_fraction of right_side_norm (m3/s); else kIterationLimit when `iteration` has reached max_iterations; else
// kRunning.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: counts and limits of the stop rule, each named for what it is.
FLUIDITY_CPU_AND_GPU inline SolveEnd ComputeEndOfRunningError(
    std::uint32_t iteration,
    std::uint32_t max_iterations,
    std::uint32_t is_any_above_limit,
    std::uint32_t has_surface_tension_term,
    double error_square_sum,
    double jump_error_fraction,
    double right_side_norm
) noexcept {
  bool is_within_limits = is_any_above_limit == 0;
  if (is_within_limits && has_surface_tension_term != 0) {
    is_within_limits = math::Sqrt(error_square_sum) <= jump_error_fraction * right_side_norm;
  }
  if (max_iterations > 0 && is_within_limits) {
    return SolveEnd::kWithinLimits;
  }
  return iteration >= max_iterations ? SolveEnd::kIterationLimit : SolveEnd::kRunning;
}
// NOLINTEND(bugprone-easily-swappable-parameters)

}  // namespace fluidity::pressure
