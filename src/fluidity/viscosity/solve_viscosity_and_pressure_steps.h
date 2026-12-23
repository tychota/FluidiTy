// The per-thread steps of the joint solve of viscosity and pressure on the GPU that are not the inner solve: one cell
// place, one face place, one cell block or one scalar step, shared by the GPU function and the CPU replay.
//
// Purpose: give the launches of viscosity/solve_viscosity_and_pressure_gpu.cu and the CPU replay test the same code for
//   the steps of the outer loop that the CPU joint solve (viscosity/solve_viscosity_and_pressure.h) does between the
//   pieces of pressure's module: the connection scale, the base momentum, the direction of a correction, the
//   orthonormal pair, the step and the move of the pressure.
//
// Idea: as viscosity/velocity_solve_device_steps.h, whose control record these steps share: a step reads what an
//   earlier launch wrote, a step that fails offers a failure key, and the one-thread step kSettle turns the smallest
//   key into the record's failure and sets is_failed, so that every later launch of the call returns at once. A dot
//   product of two cell arrays is one partial for each cell block (64 cell places, in place order, one running sum from
//   +0.0), written by one thread for each block, and the sum of the partials in the fixed tree by one thread, so the
//   dot has the CPU's bits. The calls without a sealed gas blob, a near material face or a free solid are the only ones
//   the GPU solves, so no step here reads a blob or a near face.
//
// Words:
//   direction        the correction's search direction in the pressure, volume error over the diagonal of each cell
//   response         the volume error's change for a unit of that direction, from an inner solve
//   kept pair        a (direction, response) pair kept to make the next pair orthogonal to the earlier ones
// Owns:    kPassJointDirection, kPassJointMove, JointState, JointStage, JointStageArgs, ApplyJointStageAt,
//          ComputeCellDotOfBlock
// Uses:    FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h), math::Sqrt, math::IsFinite (base/scalar_math.h), math::TreeSumOf
//          (base/tree_sum.h), kCellPlacesPerBlock (grid/grid_ids.h), InnerSolveState, InnerSolveControl
//          (viscosity/velocity_solve_device_steps.h), DeformationRatePoint (viscosity/deformation_rate.h)
// Used by: viscosity/solve_viscosity_and_pressure_gpu.cu, viscosity/solve_viscosity_and_pressure_loop.h, and the tests
//          of the steps
// Read:    docs/method-paper/fluidity-method.typ <sec-viscosity-solve>

#pragma once

#include <cstdint>

#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/base/tree_sum.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/viscosity/deformation_rate.h"
#include "fluidity/viscosity/velocity_solve_device_steps.h"
#include "fluidity/viscosity/viscosity_error.h"
#include "fluidity/viscosity/viscosity_status_record.h"

namespace fluidity::viscosity {

// The pass numbers of the joint steps' failure keys, after those of the inner solve. kPassJointDirection has 2 details
// for a cell place (0 a diagonal that is not above 0 at a volume error that is not 0, 1 a direction that is not
// finite), kPassJointMove 1. The smallest key is the failure of the CPU's loop, which meets the cell places in order.
inline constexpr std::uint32_t kPassJointDirection = 9;
inline constexpr std::uint32_t kPassJointMove = 10;

// The steps of the joint solve outside the inner solve.
enum class JointStage : std::uint8_t {
  kConnectionScale,  // A thread for each face place: face inertia over the diagonal, 0 at a given face.
  kFillCells,  // A thread for each cell place: args.output = 0.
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
};

// What a launch needs beside the state. Cell arrays hold one value for each cell place. kRemoveOverlap:
// output the response, first the earlier response, output_second the direction, second the earlier direction.
// kDivideByNorm: output the response, output_second the direction. kCellDotBlocks: first and second.
struct JointStageArgs {
  const double* first = nullptr;
  const double* second = nullptr;
  double* output = nullptr;
  double* output_second = nullptr;
};

// What the joint steps read and write beside the inner solve's state, as plain pointers on one processor.
struct JointState {
  InnerSolveState inner;
  const double* velocity_before_pressure = nullptr;  // m/s, the equations'.
  double* base_momentum = nullptr;  // kg m/s: holds the push of zero pressure before kBaseMomentum, the base after.
  double* momentum = nullptr;  // kg m/s: the buffers' momentum, the inner solve's right side.
  const double* imbalance = nullptr;  // m3/s, the volume error of the candidate pressure.
  const double* pressure_diagonal = nullptr;
  double* pressure_candidate = nullptr;  // Pa
  std::uint32_t cell_place_count = 0;
};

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

// Finds again the failure of the item whose key is `failure_key`, for a joint step's key (passes 9 and 10) or an inner
// step's (passes 1 to 8). `direction` holds the values kDirection wrote and kMovePressure read.
FLUIDITY_CPU_AND_GPU inline ViscosityFailure
FindJointFailureOfKey(const JointState& state, const double* direction, std::uint64_t failure_key) {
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
// NOLINTNEXTLINE(readability-function-cognitive-complexity): one case for each step.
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
      ApplySolveFailure(control, FindJointFailureOfKey(state, args.output, control->status.failure_key));
      return kNoFailureKey;
    }
    case JointStage::kCellDotBlocks: {
      state.inner.partials[thread] = ComputeCellDotOfBlock(args.first, args.second, thread);
      return kNoFailureKey;
    }
    case JointStage::kOverlap: {
      control->overlap = ComputeTreeSumOfPartials(state.inner.partials, state.inner.block_count);
      return kNoFailureKey;
    }
    case JointStage::kRemoveOverlap: {
      args.output[thread] -= control->overlap * args.first[thread];
      args.output_second[thread] -= control->overlap * args.second[thread];
      return kNoFailureKey;
    }
    case JointStage::kNormOfResponse: {
      const double norm = math::Sqrt(ComputeTreeSumOfPartials(state.inner.partials, state.inner.block_count));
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
      control->pressure_step = ComputeTreeSumOfPartials(state.inner.partials, state.inner.block_count);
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
  }
  return kNoFailureKey;
}

}  // namespace fluidity::viscosity
