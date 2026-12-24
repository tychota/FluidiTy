// The per-thread steps of the joint solve of viscosity and pressure on the GPU that are not the inner solve: one cell
// place, one face place, one cell block or one scalar step, shared by the GPU function and the CPU replay.
//
// Purpose: give the launches of viscosity/solve_viscosity_and_pressure_gpu.cu and the CPU replay test the same code for
//   the steps of the outer loop that the CPU joint solve (viscosity/solve_viscosity_and_pressure.h) does between the
//   pieces of pressure's module: the connection scale, the base momentum, the direction of a correction, the
//   orthonormal pair, the step and the move of the pressure, and the volume error less the share of a kSealed blob.
//
// Idea: as viscosity/velocity_solve_device_steps.h, whose control record these steps share: a step reads what an
//   earlier launch wrote, a step that fails offers a failure key, and the one-thread step kSettle turns the smallest
//   key into the record's failure and sets is_failed, so that every later launch of the call returns at once. A dot
//   product of two cell arrays is one partial for each cell block (64 cell places, in place order, one running sum from
//   +0.0), written by one thread for each block, and the sum of the partials in the fixed tree by one thread, so the
//   dot has the CPU's bits. A call with sealed gas blobs, near material faces or free solids adds their entries in the
//   CPU's order: a joint dot is the cell part (block partials, then the tree), then the blob part (one tree over the
//   blobs in index order), added once; the base momentum of a free solid is one partial for each cell block, then the
//   tree over the blocks, by one thread for each value, as the operator's momentum is.
//
// Words:
//   direction        the correction's search direction in the pressure, volume error over the diagonal of each cell
//   response         the volume error's change for a unit of that direction, from an inner solve
//   kept pair        a (direction, response) pair kept to make the next pair orthogonal to the earlier ones
// Owns:    kPassJointDirection, kPassJointMove, kPassJointBlobDirection, kPassJointBlobMove, JointState, JointStage,
//          JointStageArgs, ApplyJointStageAt, ComputeCellDotOfBlock, ComputeBlobDot, ApplyBaseSolidPartialAt,
//          ComputeBaseMomentumOfSolidValue
// Uses:    FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h), math::Sqrt, math::IsFinite (base/scalar_math.h), math::TreeSumOf
//          (base/tree_sum.h), kCellPlacesPerBlock (grid/grid_ids.h), CellEquation, PressureBlob
//          (pressure/pressure_equation_types.h), ComputeErrorLessSealedShare (pressure/pressure_solve_steps.h),
//          InnerSolveState, InnerSolveControl (viscosity/velocity_solve_device_steps.h), DeformationRatePoint
//          (viscosity/deformation_rate.h)
// Used by: viscosity/solve_viscosity_and_pressure_gpu.cu, viscosity/solve_viscosity_and_pressure_loop.h, and the tests
//          of the steps
// Read:    docs/method-paper/fluidity-method.typ <sec-viscosity-solve>

#pragma once

#include <cstdint>

#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/base/tree_sum.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_solve_steps.h"
#include "fluidity/viscosity/deformation_rate.h"
#include "fluidity/viscosity/velocity_solve_device_steps.h"
#include "fluidity/viscosity/viscosity_error.h"
#include "fluidity/viscosity/viscosity_status_record.h"

namespace fluidity::viscosity {

// The pass numbers of the joint steps' failure keys, after those of the inner solve (1 to 14). kPassJointDirection has
// 2 details for a cell place (0 a diagonal that is not above 0 at a volume error that is not 0, 1 a direction that is
// not finite), kPassJointMove 1; the blob passes are the same for a blob. The smallest key is the failure of the CPU's
// loop, which meets the cell places in order, then the blobs.
inline constexpr std::uint32_t kPassJointDirection = 15;
inline constexpr std::uint32_t kPassJointMove = 16;
inline constexpr std::uint32_t kPassJointBlobDirection = 17;
inline constexpr std::uint32_t kPassJointBlobMove = 18;

// The steps of the joint solve outside the inner solve.
enum class JointStage : std::uint8_t {
  kConnectionScale,  // A thread for each face place: face inertia over the diagonal, 0 at a given face.
  kFillCells,  // A thread for each cell place (or each blob, for a blob array): args.output = 0.
  kBaseMomentum,  // A thread for each face place: the base momentum.
  kAddBase,  // A thread for each face place: momentum += base momentum.
  kDirection,  // A thread for each cell place: args.output = volume error over the diagonal.
  kSettle,  // 1 thread: the smallest offered key becomes the failure; args.output is the direction, to read its values.
  kCellDotBlocks,  // A thread for each block: the dot of args.first and args.second over its cell places.
  kOverlap,  // 1 thread: control->overlap from the partials.
  kRemoveOverlap,  // A thread for each cell place: response and direction minus the overlap times the earlier pair.
  kNormOfResponse,  // 1 thread: control->norm from the partials; fails when it is not finite or not above 0.
  kDivideByNorm,  // A thread for each cell place: response and direction over the norm.
  kPressureStep,  // 1 thread: control->pressure_step from the partials.
  kMovePressure,  // A thread for each cell place: the pressure minus the step times args.output (the direction).
  kBlockingScale,  // A thread for each near face: the scale of its blocking face, face mass over its diagonal.
  kMaterialBase,  // A thread for each near face: the base momentum of its unknown.
  kSolidBasePartials,  // A thread for each (cell block, free solid): the six partials of the base momentum.
  kSolidBase,  // A thread for each free solid value: the base momentum of the solid, from the partials.
  kMaterialMomentum,  // A thread for each near face: its push (0 with no blocking face), plus the base if wanted.
  kSolidMomentum,  // A thread for each free solid value: its push, plus the base if wanted.
  kCopyBlockingVelocity,  // A thread for each near face: its w, copied to the blocking face it points at.
  kBlobDirection,  // A thread for each blob: args.output = volume error over the diagonal; also the blob direction.
  kCopyBlobResponse,  // A thread for each blob: args.output = the blob response.
  kRemoveBlobOverlap,  // A thread for each blob: the blob response and direction minus the overlap times the earlier.
  kDivideBlobsByNorm,  // A thread for each blob: the blob response and direction over the norm.
  kMoveBlobPressure,  // A thread for each blob: the blob pressure minus the step times args.output (the direction).
  // A thread for each equation: the volume error of its cell less the cell's share of its blob's
  // incompatible_volume_rate when the blob is kSealed (pressure's ComputeErrorLessSealedShare), in place.
  kErrorLessSealedShare,
};

// What a launch needs beside the state. Cell arrays hold one value for each cell place. kRemoveOverlap:
// output the response, first the earlier response, output_second the direction, second the earlier direction.
// kDivideByNorm: output the response, output_second the direction. kCellDotBlocks: first and second. The blob stages
// take blob arrays in the same fields: kBlobDirection output the kept direction's blob entries; kCopyBlobResponse
// output the kept response's; kRemoveBlobOverlap and kDivideBlobsByNorm as the two cell stages; kMoveBlobPressure
// output the direction's. kOverlap, kNormOfResponse and kPressureStep add the blob part of the dot of first_blob and
// second_blob (nothing for a call without a blob). is_base_included: 1 for kMaterialMomentum and kSolidMomentum when
// the base momentum is added.
struct JointStageArgs {
  const double* first = nullptr;
  const double* second = nullptr;
  const double* first_blob = nullptr;
  const double* second_blob = nullptr;
  double* output = nullptr;
  double* output_second = nullptr;
  std::uint32_t is_base_included = 0;
};

// What the joint steps read and write beside the inner solve's state, as plain pointers on one processor.
struct JointState {
  InnerSolveState inner;
  const double* velocity_before_pressure = nullptr;  // m/s, the equations'.
  double* base_momentum = nullptr;  // kg m/s: holds the push of zero pressure before kBaseMomentum, the base after.
  double* momentum = nullptr;  // kg m/s: the buffers' momentum, the inner solve's right side.
  // m3/s, the volume error of the candidate pressure, by cell place; kErrorLessSealedShare takes the share of a kSealed
  // blob out of it.
  double* imbalance = nullptr;
  const double* pressure_diagonal = nullptr;
  double* pressure_candidate = nullptr;  // Pa
  std::uint32_t cell_place_count = 0;
  // The equations and the blobs of liquid (pressure's PressureEquations::blobs, by blob index), on the processor.
  const pressure::CellEquation* cell_equations = nullptr;  // equation_count entries.
  std::uint32_t equation_count = 0;
  const pressure::PressureBlob* liquid_blobs = nullptr;
  // The sealed gas blobs, one entry each (the buffers' blob vectors); null with a count of 0 for a call without one.
  std::uint32_t blob_count = 0;
  double* blob_pressure = nullptr;  // Pa
  const double* blob_volume_error = nullptr;  // m3/s
  double* blob_direction = nullptr;  // The direction's blob entries, as the pieces of pressure take them.
  const double* blob_response = nullptr;
  const double* blob_diagonal = nullptr;
  // The near faces and the free solids (null with a count of 0 for a call without them).
  const std::uint32_t* material_blocking_index = nullptr;  // Per near face: its blocking face, or kNoBlockingFace.
  // Per blocking face: first its scale, the face mass over the diagonal of the near face that points at it
  // (kBlockingScale), then its push dt A (p_low - p_high), N s (pressure's ComputeCoupledPush), as the CPU solve reuses
  // the array.
  double* blocking_material_push = nullptr;
  double* blocking_material_velocity = nullptr;  // Per blocking face: the w of the near face that points at it.
  const double* material_velocity_before_pressure = nullptr;  // m/s along +axis, per near face.
  double* material_base_momentum = nullptr;  // Per near face: the base momentum.
  double* material_momentum = nullptr;  // Per near face: the inner solve's right side.
  const double* material_velocity = nullptr;  // Per near face: the solved w.
  const double* motion_before_pressure = nullptr;  // Six per free solid, the equations'.
  double* solid_base_momentum = nullptr;  // Six per free solid: the base momentum.
  const double* solid_push = nullptr;  // Six per free solid: the push of the pressure.
  double* solid_momentum = nullptr;  // Six per free solid: the inner solve's right side.
};

// The arguments of a joint launch: the state and the arguments, by value (CUDA allows 4 KB of them).
static_assert(sizeof(JointState) + sizeof(JointStageArgs) < 4096, "a joint launch passes its arguments by value");

// The partial of the dot product of two cell arrays over cell block `block`: the products of the block's cell places,
// in place order, one running sum from +0.0.
FLUIDITY_CPU_AND_GPU inline double
ComputeCellDotOfBlock(const double* first, const double* second, std::uint32_t block) {
  const std::uint32_t first_place = block * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  const std::uint32_t end_place = first_place + static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  double block_dot = 0.0;
  for (std::uint32_t place = first_place; place < end_place; ++place) {
    block_dot += first[place] * second[place];
  }
  return block_dot;
}

// A failure of kind `error` at cell place `cell_place` with the measured number `value`.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: the cell place and the measured number are different quantities that the call sites name.
FLUIDITY_CPU_AND_GPU inline ViscosityFailure
BuildJointCellFailure(ViscosityError error, std::uint32_t cell_place, double value) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  ViscosityFailure failure;
  failure.error = error;
  failure.cell_index.value = cell_place;
  failure.magnitude = value;
  return failure;
}

// The dot product of two blob vectors: math::TreeSumOf over the blobs in index order (pressure design step 20).
FLUIDITY_CPU_AND_GPU inline double ComputeBlobDot(const double* first, const double* second, std::uint32_t blob_count) {
  return math::TreeSumOf(blob_count, [first, second](std::size_t blob) {
    return first[blob] * second[blob];
  });
}

// The joint dot of the stage that sums the partials of the cell blocks: the cell part, then, for a call with blobs, the
// blob part added once, as the CPU solve's ComputeJointDot adds them.
FLUIDITY_CPU_AND_GPU inline double ComputeJointDotOfPartials(const JointState& state, const JointStageArgs& args) {
  double joint_dot = ComputeTreeSumOfPartials(state.inner.partials, state.inner.block_count);
  if (state.blob_count != 0) {
    joint_dot += ComputeBlobDot(args.first_blob, args.second_blob, state.blob_count);
  }
  return joint_dot;
}

// Writes the six partials of the base momentum of free solid `free_solid` over cell block `block` to
// call.solid_partials: for each matrix row the stored R of each rate point of the block that stores the solid times
// sqrt(step duration x weight) x rate_from_solids, in point order, one running sum from +0.0. The sum over the blocks
// follows in ComputeBaseMomentumOfSolidValue.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: the block and the free solid are different indexes that the call sites name.
FLUIDITY_CPU_AND_GPU inline void
ApplyBaseSolidPartialAt(const ViscosityPassCall& call, std::uint32_t block, std::uint32_t free_solid) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  double* partials = call.solid_partials + (((std::uint64_t{block} * call.solid_stride) + free_solid) * 6U);
  const std::int32_t solid_entry = call.free_solid_entries[free_solid];
  for (std::uint32_t matrix_row = 0; matrix_row < 6U; ++matrix_row) {
    double block_partial = 0.0;
    for (std::uint32_t point_index = call.first_point_of_block[block];
         point_index < call.first_point_of_block[block + 1];
         ++point_index) {
      if (call.solid_index_of_point[point_index] != solid_entry) {
        continue;
      }
      const DeformationRatePoint& point = call.points[point_index];
      const double scale = math::Sqrt(call.step_duration * point.point_weight);
      const double stored_coefficient = call.solid_point_coefficients[(std::uint64_t{point_index} * 6U) + matrix_row];
      block_partial += stored_coefficient * (scale * point.rate_from_solids);
    }
    partials[matrix_row] = block_partial;
  }
}

// The base momentum of matrix row `matrix_row` of free solid `free_solid`: the matrix row of its 6 x 6 mass block times
// its motion before pressure (one running sum), less the tree over the cell blocks of the partials of
// ApplyBaseSolidPartialAt.
//
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: the free solid and the matrix row are different indexes that the call sites name.
FLUIDITY_CPU_AND_GPU inline double ComputeBaseMomentumOfSolidValue(
    const ViscosityPassCall& call,
    const double* motion_before_pressure,
    std::uint32_t free_solid,
    std::uint32_t matrix_row
) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  const double* mass_row =
      call.free_solid_blocks + (std::uint64_t{free_solid} * 36U) + (std::uint64_t{matrix_row} * 6U);
  const double* motion = motion_before_pressure + (std::uint64_t{free_solid} * 6U);
  double mass_part = 0.0;
  for (int column = 0; column < 6; ++column) {
    mass_part += mass_row[column] * motion[column];
  }
  const double point_part = math::TreeSumOf(call.block_count, [&call, free_solid, matrix_row](std::size_t block) {
    return call.solid_partials[(((std::uint64_t{block} * call.solid_stride) + free_solid) * 6U) + matrix_row];
  });
  return mass_part - point_part;
}

// Finds again the failure of the item whose key is `failure_key`, for a joint step's key (passes 9 and 10) or an inner
// step's (passes 1 to 14). `direction` holds the values kDirection wrote and kMovePressure read, `blob_direction` the
// kept direction's blob entries (null for a call without a blob).
FLUIDITY_CPU_AND_GPU inline ViscosityFailure FindJointFailureOfKey(
    const JointState& state,
    const double* direction,
    std::uint64_t failure_key,
    const double* blob_direction = nullptr
) {
  const auto pass = static_cast<std::uint32_t>(failure_key >> 56U);
  const std::uint64_t item = failure_key & (kFailureKeyItemLimit - 1);
  if (pass == kPassJointDirection && item / 2U < state.cell_place_count) {
    const auto cell_place = static_cast<std::uint32_t>(item / 2U);
    if (item % 2U == 0) {
      return BuildJointCellFailure(
          ViscosityError::kPressureSolveDidNotConverge,
          cell_place,
          state.imbalance[cell_place]
      );
    }
    return BuildJointCellFailure(ViscosityError::kNotFinite, cell_place, direction[cell_place]);
  }
  if (pass == kPassJointMove && item < state.cell_place_count) {
    const auto cell_place = static_cast<std::uint32_t>(item);
    const double moved_pressure =
        state.pressure_candidate[cell_place] - (state.inner.control->pressure_step * direction[cell_place]);
    return BuildJointCellFailure(ViscosityError::kNotFinite, cell_place, moved_pressure);
  }
  if (pass == kPassJointBlobDirection && item / 2U < state.blob_count) {
    const auto blob = static_cast<std::uint32_t>(item / 2U);
    if (item % 2U == 0) {
      return BuildJointCellFailure(
          ViscosityError::kPressureSolveDidNotConverge,
          grid::kNoIndex,
          state.blob_volume_error[blob]
      );
    }
    return BuildJointCellFailure(ViscosityError::kNotFinite, grid::kNoIndex, blob_direction[blob]);
  }
  if (pass == kPassJointBlobMove && item < state.blob_count) {
    const auto blob = static_cast<std::uint32_t>(item);
    const double moved_blob_pressure =
        state.blob_pressure[blob] - (state.inner.control->pressure_step * blob_direction[blob]);
    return BuildJointCellFailure(ViscosityError::kNotFinite, grid::kNoIndex, moved_blob_pressure);
  }
  if (pass < kPassJointDirection) {
    return FindSolveFailureOfKey(state.inner, failure_key);
  }
  ViscosityFailure fault;
  fault.error = ViscosityError::kInternalFault;
  return fault;
}

// Runs thread `thread` of the launch of `stage` and gives the failure key the thread offers, or kNoFailureKey. As
// ApplyInnerStageAt: the caller runs the threads below the stage's count and applies the key with an atomic minimum
// into control->status.failure_key. Every step returns at once when the record says is_failed.
//
// Requires: the arrays of `state` and `args` are on the processor that runs the step and hold the sizes the stage
//   says. Order: a step reads only what an earlier launch wrote, except those that read and write one place of their
//   own, so the values do not depend on the order of a launch's threads.
//
// NOLINTBEGIN(readability-function-cognitive-complexity)
// clang-tidy: one case for each step.
FLUIDITY_CPU_AND_GPU inline std::uint64_t
ApplyJointStageAt(const JointState& state, JointStage stage, const JointStageArgs& args, std::uint32_t thread) {
  InnerSolveControl* control = state.inner.control;
  if (control->is_failed != 0) {
    return kNoFailureKey;
  }
  const double* face_inertia = state.inner.direction_call.face_inertia;
  switch (stage) {
    case JointStage::kConnectionScale: {
      const double place_inertia = face_inertia[thread];
      state.inner.scaled_error[thread] = place_inertia == 0.0 ? 0.0 : place_inertia / state.inner.diagonal[thread];
      return kNoFailureKey;
    }
    case JointStage::kFillCells: {
      args.output[thread] = 0.0;
      return kNoFailureKey;
    }
    case JointStage::kBaseMomentum: {
      const double place_inertia = face_inertia[thread];
      if (place_inertia == 0.0) {
        state.base_momentum[thread] = 0.0;
        return kNoFailureKey;
      }
      const ViscosityPassCall& call = state.inner.direction_call;
      double base_momentum = (place_inertia * state.velocity_before_pressure[thread]) + state.base_momentum[thread];
      const std::uint32_t first_use = call.first_use_of_face[thread];
      const std::uint32_t end_use = call.first_use_of_face[thread + 1];
      for (std::uint32_t use = first_use; use < end_use; ++use) {
        const RatePointUse& point_use = call.point_uses[use];
        const DeformationRatePoint& point = call.points[point_use.point_index];
        const double scale = math::Sqrt(call.step_duration * point.point_weight);
        base_momentum -= point_use.coefficient * (scale * point.rate_from_solids);
      }
      state.base_momentum[thread] = base_momentum;
      return kNoFailureKey;
    }
    case JointStage::kAddBase: {
      state.momentum[thread] += state.base_momentum[thread];
      return kNoFailureKey;
    }
    case JointStage::kDirection: {
      const double volume_error = state.imbalance[thread];
      const double diagonal = state.pressure_diagonal[thread];
      if (diagonal > 0.0) {
        args.output[thread] = volume_error / diagonal;
      } else if (volume_error == 0.0) {
        args.output[thread] = 0.0;
      } else {
        return ToViscosityFailureKey(kPassJointDirection, thread, 0, 2);
      }
      return math::IsFinite(args.output[thread]) ? kNoFailureKey
                                                 : ToViscosityFailureKey(kPassJointDirection, thread, 1, 2);
    }
    case JointStage::kSettle: {
      if (control->status.failure_key == kNoFailureKey) {
        return kNoFailureKey;
      }
      if (control->status.failure_key == kInternalFaultFailureKey) {
        ViscosityFailure fault;
        fault.error = ViscosityError::kInternalFault;
        ApplySolveFailure(control, fault);
        return kNoFailureKey;
      }
      ApplySolveFailure(
          control,
          FindJointFailureOfKey(state, args.output, control->status.failure_key, args.output_second)
      );
      return kNoFailureKey;
    }
    case JointStage::kCellDotBlocks: {
      state.inner.partials[thread] = ComputeCellDotOfBlock(args.first, args.second, thread);
      return kNoFailureKey;
    }
    case JointStage::kOverlap: {
      control->overlap = ComputeJointDotOfPartials(state, args);
      return kNoFailureKey;
    }
    case JointStage::kRemoveOverlap: {
      args.output[thread] -= control->overlap * args.first[thread];
      args.output_second[thread] -= control->overlap * args.second[thread];
      return kNoFailureKey;
    }
    case JointStage::kNormOfResponse: {
      const double norm = math::Sqrt(ComputeJointDotOfPartials(state, args));
      if (!math::IsFinite(norm) || norm <= 0.0) {
        ApplySolveFailure(control, BuildSolveNumberFailure(ViscosityError::kPressureSolveDidNotConverge, norm));
        return kNoFailureKey;
      }
      control->norm = norm;
      return kNoFailureKey;
    }
    case JointStage::kDivideByNorm: {
      args.output[thread] /= control->norm;
      args.output_second[thread] /= control->norm;
      return kNoFailureKey;
    }
    case JointStage::kPressureStep: {
      control->pressure_step = ComputeJointDotOfPartials(state, args);
      return kNoFailureKey;
    }
    case JointStage::kMovePressure: {
      const double moved_pressure = state.pressure_candidate[thread] - (control->pressure_step * args.output[thread]);
      if (!math::IsFinite(moved_pressure)) {
        return ToViscosityFailureKey(kPassJointMove, thread, 0, 1);
      }
      state.pressure_candidate[thread] = moved_pressure;
      return kNoFailureKey;
    }
    case JointStage::kBlockingScale: {
      const std::uint32_t blocking_index = state.material_blocking_index[thread];
      if (blocking_index != kNoBlockingFace) {
        const double face_mass = FindMassOfMaterialFace(state.inner.material_words[thread].second_word);
        state.blocking_material_push[blocking_index] = face_mass / state.inner.material_diagonal[thread];
      }
      return kNoFailureKey;
    }
    case JointStage::kMaterialBase: {
      const ViscosityPassCall& call = state.inner.direction_call;
      const double face_mass = FindMassOfMaterialFace(state.inner.material_words[thread].second_word);
      double momentum = face_mass * state.material_velocity_before_pressure[thread];
      const std::uint32_t unknown = state.inner.face_place_count + thread;
      for (std::uint32_t use = call.first_use_of_face[unknown]; use < call.first_use_of_face[unknown + 1]; ++use) {
        const RatePointUse& point_use = call.point_uses[use];
        const DeformationRatePoint& point = call.points[point_use.point_index];
        const double scale = math::Sqrt(call.step_duration * point.point_weight);
        momentum -= point_use.coefficient * (scale * point.rate_from_solids);
      }
      state.material_base_momentum[thread] = momentum;
      return kNoFailureKey;
    }
    case JointStage::kSolidBasePartials: {
      const std::uint32_t solid_count = state.inner.free_solid_count;
      ApplyBaseSolidPartialAt(state.inner.direction_call, thread / solid_count, thread % solid_count);
      return kNoFailureKey;
    }
    case JointStage::kSolidBase: {
      state.solid_base_momentum[thread] = ComputeBaseMomentumOfSolidValue(
          state.inner.direction_call,
          state.motion_before_pressure,
          thread / 6U,
          thread % 6U
      );
      return kNoFailureKey;
    }
    case JointStage::kMaterialMomentum: {
      const std::uint32_t blocking_index = state.material_blocking_index[thread];
      double momentum = blocking_index == kNoBlockingFace ? 0.0 : state.blocking_material_push[blocking_index];
      if (args.is_base_included != 0) {
        momentum += state.material_base_momentum[thread];
      }
      state.material_momentum[thread] = momentum;
      return kNoFailureKey;
    }
    case JointStage::kSolidMomentum: {
      double momentum = state.solid_push[thread];
      if (args.is_base_included != 0) {
        momentum += state.solid_base_momentum[thread];
      }
      state.solid_momentum[thread] = momentum;
      return kNoFailureKey;
    }
    case JointStage::kCopyBlockingVelocity: {
      const std::uint32_t blocking_index = state.material_blocking_index[thread];
      if (blocking_index != kNoBlockingFace) {
        state.blocking_material_velocity[blocking_index] = state.material_velocity[thread];
      }
      return kNoFailureKey;
    }
    case JointStage::kBlobDirection: {
      const double volume_error = state.blob_volume_error[thread];
      const double diagonal = state.blob_diagonal[thread];
      if (diagonal > 0.0) {
        args.output[thread] = volume_error / diagonal;
      } else if (volume_error == 0.0) {
        args.output[thread] = 0.0;
      } else {
        return ToViscosityFailureKey(kPassJointBlobDirection, thread, 0, 2);
      }
      state.blob_direction[thread] = args.output[thread];
      return math::IsFinite(args.output[thread]) ? kNoFailureKey
                                                 : ToViscosityFailureKey(kPassJointBlobDirection, thread, 1, 2);
    }
    case JointStage::kCopyBlobResponse: {
      args.output[thread] = state.blob_response[thread];
      return kNoFailureKey;
    }
    case JointStage::kRemoveBlobOverlap: {
      args.output[thread] -= control->overlap * args.first[thread];
      args.output_second[thread] -= control->overlap * args.second[thread];
      return kNoFailureKey;
    }
    case JointStage::kDivideBlobsByNorm: {
      args.output[thread] /= control->norm;
      args.output_second[thread] /= control->norm;
      return kNoFailureKey;
    }
    case JointStage::kMoveBlobPressure: {
      const double moved_pressure = state.blob_pressure[thread] - (control->pressure_step * args.output[thread]);
      if (!math::IsFinite(moved_pressure)) {
        return ToViscosityFailureKey(kPassJointBlobMove, thread, 0, 1);
      }
      state.blob_pressure[thread] = moved_pressure;
      return kNoFailureKey;
    }
    case JointStage::kErrorLessSealedShare: {
      // A sealed blob's errors sum to its incompatible_volume_rate whatever the pressure, so the loop works on the
      // error less each cell's share of it by filled volume, as the pressure solve does: its errors then sum to 0.
      const pressure::CellEquation& equation = state.cell_equations[thread];
      const std::uint32_t cell_place = equation.cell_index.value;
      state.imbalance[cell_place] = pressure::ComputeErrorLessSealedShare(
          equation,
          state.liquid_blobs[equation.blob_index],
          state.imbalance[cell_place]
      );
      return kNoFailureKey;
    }
  }
  return kNoFailureKey;
}
// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace fluidity::viscosity
