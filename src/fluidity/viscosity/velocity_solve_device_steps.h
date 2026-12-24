// The per-thread steps of the inner solve of the viscous velocity on the GPU: one face place, one cell block or one
// scalar step, shared by the GPU function and the CPU replay.
//
// Purpose: give the GPU's launches of viscosity/velocity_solve_gpu.cu and the CPU replay test the same code for each
//   step of the conjugate gradient solve of viscosity/velocity_solve.h, so the GPU adds the same numbers in the same
//   order as the CPU and writes the same bits, with no read of the GPU by the CPU inside the solve (the one read is the
//   control record, after the launches).
//
// Idea: the CPU solve is a loop whose every decision is a number the CPU has just computed. Here each decision is made
//   by a one-thread step that reads the numbers an earlier launch left in the control record (InnerSolveControl) and
//   writes the decision there, and each launch after it reads the record before it works. The caller starts the
//   iterations one after the other, max_iterations of them, without waiting. Once the solve is accepted or has failed,
//   every later launch finds is_finished or is_failed set and returns at once, so the extra iterations cost the
//   launches only. The record is read by the CPU once, after the solves it wants to know about. A failure follows the
//   rule of the passes (viscosity/viscosity_pass_steps.h): an item that fails offers its failure key, the smallest key
//   is the failure the CPU finds first (the pass, then the face place, then the detail), and the one-thread step
//   kSettle after the launch finds that item again, writes its failure to the record and sets is_failed, so the
//   failure does not depend on the order of the threads. A decision step that fails writes its failure itself.
//   The dot product of two face arrays is one partial for each cell block (kDotBlocks), written by one thread for each
//   block in the place order of the CPU, and one thread that adds the partials with math::TreeSumOf in block order
//   (kNextProduct, kCurvature), the same tree as the CPU's, so the sum has the CPU's bits. A largest magnitude is a
//   maximum, which does not depend on the order: one partial for each block (kLargestOfBlocks), then one thread that
//   takes the largest (kFoldLargest). No floating-point atomic is used anywhere.
//   The solve handles the face places alone: the GPU rate points hold no near material face and no free solid.
//
// Steps of one inner solve, in launch order (the loop is viscosity/velocity_solve_loop.h):
//   begin   kBeginSolve, kStart (diagonal, velocity 0, error = momentum, one thread for each face place), kSettle,
//           kLargestOfBlocks, kFoldLargest, kZeroMomentum (a momentum of 0 ends the solve with 0 iterations),
//           kScaledError, kDotBlocks, kNextProduct (the first error product), kDirection (the scaled error itself).
//   each iteration (max_iterations times)
//           kCheckProduct, the point pass and the face pass on the direction, kSettle, kDotBlocks, kCurvature (the
//           step), kStep, kSettle, kLargestOfBlocks, kFoldLargest, kAfterStep (is the true error wanted), the two
//           passes on the velocity, kSettle, kTrueError, kSettle, kLargestOfBlocks, kFoldLargest, kAccept,
//           kScaledError, kDotBlocks, kNextProduct, kDirection.
//
// Words:
//   control record   the one InnerSolveControl the steps share, in GPU memory; the CPU reads it back whole
//   settle           the one-thread step that turns the smallest offered failure key into the record's failure
//   solved face      a face place whose face inertia is above 0
// Owns:    InnerSolveControl, InnerSolveState, InnerSolveStage, InnerStageArgs, ApplyInnerStageAt,
//          kPassSolveStart, kPassSolveStep, kPassSolveTrueError, FindSolveFailureOfKey, ApplySolveFailure,
//          BuildSolveFaceFailure, BuildSolveNumberFailure, ComputeIsSolveRunning, ComputeIsNormalNumber,
//          ApplyDiagonalAt
// Uses:    FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h), math::Abs, math::Max, math::IsFinite (base/scalar_math.h),
//          math::TreeSumOf (base/tree_sum.h), kFacePlacesPerBlock (grid/grid_ids.h), ViscosityPassCall and the pass
//          steps (viscosity/viscosity_pass_steps.h), ComputeDiagonalOfFace, ComputeDotOfBlock,
//          ComputeScaledErrorOfFace, ComputeNextDirectionOfFace (viscosity/velocity_solve_steps.h),
//          ViscosityStatusRecord (viscosity/viscosity_status_record.h)
// Used by: viscosity/velocity_solve_gpu.cu, viscosity/velocity_solve_loop.h, viscosity/solve_viscosity_and_pressure_
//          steps.h, and the tests of the steps
// Read:    docs/method-paper/fluidity-method.typ <sec-viscosity-solve>

#pragma once

#include <cstddef>
#include <cstdint>

#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/base/tree_sum.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/viscosity/deformation_rate.h"
#include "fluidity/viscosity/velocity_solve_steps.h"
#include "fluidity/viscosity/viscosity_error.h"
#include "fluidity/viscosity/viscosity_pass_steps.h"
#include "fluidity/viscosity/viscosity_status_record.h"

namespace fluidity::viscosity {

// The pass numbers of the inner solve's failure keys, after the passes' own (viscosity_pass_steps.h gives 1 to 5). A
// key is (pass, face place, detail): kPassSolveStart has 3 details for a place (0 a face inertia that is negative or
// NaN, 1 a diagonal that is not finite, 2 a momentum that is not finite), kPassSolveStep 2 (0 the moved velocity, 1 the
// moved error), kPassSolveTrueError 1. The smallest key is the failure of the CPU's loop, which meets the places in
// order and checks the details of a place in that order.
inline constexpr std::uint32_t kPassSolveStart = 6;
inline constexpr std::uint32_t kPassSolveStep = 7;
inline constexpr std::uint32_t kPassSolveTrueError = 8;

// The smallest positive number that is a normal number (not subnormal): std::isnormal's limit.
inline constexpr double kSmallestNormalNumber = 2.2250738585072014e-308;

// The control record of the GPU solves of one call, 160 bytes: what the one-thread steps decide and the launches read,
// and what the CPU reads back. Written by the GPU only, after the CPU wrote its start (a record of defaults).
struct InnerSolveControl {
  ViscosityStatusRecord status;  // The smallest offered failure key, and the failure once settled.
  std::uint32_t is_failed = 0;  // 1 once a failure is written to status.failure; every later launch returns at once.
  std::uint32_t is_finished = 0;  // 1 once the running solve is accepted; every later launch of it returns at once.
  std::uint32_t operator_wanted = 0;  // 0 none, 1 the operator on the direction, 2 on the velocity: gates the passes.
  std::uint32_t is_direction_fresh = 0;  // 1: the next direction is the scaled error, 0: it adds the conjugacy term.
  std::uint32_t is_true_error_wanted = 0;  // 1 in an iteration whose true error is computed.
  std::int32_t iteration_count = 0;  // Iterations started by the running solve.
  std::int32_t velocity_solve_count = 0;  // Accepted solves since the call started.
  std::int32_t velocity_iteration_count = 0;  // Iterations of the accepted solves since the call started.
  double largest_momentum_entry = 0;  // kg m/s: the largest |momentum| at a solved face.
  double largest_running_error = 0;  // kg m/s: after the step of the running iteration.
  double largest_true_error = 0;  // kg m/s: of the running iteration's true error.
  double error_limit = 0;  // kg m/s: the tolerance times largest_momentum_entry.
  double error_product = 0;  // error . scaled error.
  double conjugacy_coefficient = 0;  // error product now over error product before.
  double step = 0;  // The step of the running iteration.
  double largest_momentum_error = 0;  // kg m/s: the true error of the last accepted solve.
  double overlap = 0;  // The joint solve's overlap of two responses.
  double norm = 0;  // The joint solve's norm of a response.
  double pressure_step = 0;  // The joint solve's step of the pressure.
};
static_assert(sizeof(InnerSolveControl) == 160, "the CPU and the GPU read one layout of InnerSolveControl");

// The steps of the inner solve; the launch of each is told by viscosity/velocity_solve_loop.h.
enum class InnerSolveStage : std::uint8_t {
  kBeginSolve,  // 1 thread: resets the running solve's fields.
  kDiagonal,  // A thread for each face place: the diagonal alone (the joint solve's step 3).
  kStart,  // A thread for each face place: diagonal, velocity 0, error = momentum.
  kSettle,  // 1 thread: the smallest offered key becomes the failure.
  kLargestOfBlocks,  // A thread for each block: the largest |args.first| over its solved faces, into the partials.
  kFoldLargest,  // 1 thread: the largest partial into the record field named by args.which.
  kZeroMomentum,  // 1 thread: a momentum of 0 ends the solve; else the error limit.
  kScaledError,  // A thread for each face place.
  kDotBlocks,  // A thread for each block: the dot of args.first and args.second over its face places.
  kNextProduct,  // 1 thread: the error product from the partials, the conjugacy coefficient.
  kDirection,  // A thread for each face place: the fresh or the next direction.
  kCheckProduct,  // 1 thread: starts an iteration, checks the error product.
  kPointRates,  // A thread for each rate point: the point pass of the operator args.which names.
  kFaceMomentum,  // A thread for each face place: the face pass.
  kCurvature,  // 1 thread: the curvature from the partials and the step.
  kStep,  // A thread for each face place: moves the velocity and the error.
  kAfterStep,  // 1 thread: whether the true error is wanted.
  kTrueError,  // A thread for each face place: the momentum minus the operator's output.
  kAccept,  // 1 thread: accepts the solve, or fails it at the last iteration.
};

// What a launch needs beside the state: the two arrays of a dot or a largest, and `which`: for kFoldLargest the
// field to write (0 largest_momentum_entry, 1 largest_running_error, 2 largest_true_error), for the passes the
// operator's input (1 the direction, 2 the velocity).
struct InnerStageArgs {
  const double* first = nullptr;
  const double* second = nullptr;
  std::uint32_t which = 0;
};

// What the steps read and write, as plain pointers on one processor: the buffers' arrays and the caller's momentum
// and velocity. The two calls are the operator's input (the direction and the velocity); both write the operator's
// output. The solve owns none of them.
struct InnerSolveState {
  InnerSolveControl* control = nullptr;
  ViscosityPassCall direction_call;  // velocity = the direction, momentum = the operator output.
  ViscosityPassCall velocity_call;  // velocity = the solved velocity, momentum = the operator output.
  const double* momentum = nullptr;  // kg m/s, the caller's.
  double* velocity = nullptr;  // m/s, the caller's.
  double* diagonal = nullptr;
  double* error = nullptr;
  double* scaled_error = nullptr;
  double* direction = nullptr;
  double* operator_output = nullptr;
  double* partials = nullptr;  // block_count entries: the partials of a dot or a largest.
  std::uint32_t block_count = 0;
  std::uint32_t face_place_count = 0;
  std::int32_t max_iterations = 0;
  double tolerance = 0;
};

// Whether the running solve goes on: no failure and not accepted.
FLUIDITY_CPU_AND_GPU inline bool ComputeIsSolveRunning(const InnerSolveControl* control) {
  return control->is_failed == 0 && control->is_finished == 0;
}

// A failure of kind `error` at face place `face_place` with the measured number `value`.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: the face place and the measured number are different quantities that the call sites name.
FLUIDITY_CPU_AND_GPU inline ViscosityFailure
BuildSolveFaceFailure(ViscosityError error, std::uint32_t face_place, double value) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  ViscosityFailure failure;
  failure.error = error;
  failure.face_piece_index.value = face_place;
  failure.magnitude = value;
  return failure;
}

// A failure of kind `error` that names no place, with the measured number `value`: a dot, a curvature, a step.
FLUIDITY_CPU_AND_GPU inline ViscosityFailure BuildSolveNumberFailure(ViscosityError error, double value) {
  ViscosityFailure failure;
  failure.error = error;
  failure.magnitude = value;
  return failure;
}

// Writes `failure` to the record and stops every later launch of the solve.
FLUIDITY_CPU_AND_GPU inline void ApplySolveFailure(InnerSolveControl* control, const ViscosityFailure& failure) {
  control->status.failure = failure;
  control->is_failed = 1;
  control->operator_wanted = 0;
}

// Whether `value` is a normal number: finite, not 0, not subnormal (std::isnormal, which is not a GPU function).
FLUIDITY_CPU_AND_GPU inline bool ComputeIsNormalNumber(double value) {
  return math::IsFinite(value) && math::Abs(value) >= kSmallestNormalNumber;
}

// Finds again the failure of the item whose key is `failure_key`, for a key of the passes of the operator and of the
// solve (passes 1 to 8), from the arrays the launches wrote. Gives kInternalFault for a key that names no failing item.
FLUIDITY_CPU_AND_GPU inline ViscosityFailure
FindSolveFailureOfKey(const InnerSolveState& state, std::uint64_t failure_key) {
  const auto pass = static_cast<std::uint32_t>(failure_key >> 56U);
  const std::uint64_t item = failure_key & (kFailureKeyItemLimit - 1);
  if (pass <= kPassFaceMomentum) {
    return FindPassFailureOfKey(state.direction_call, failure_key);
  }
  if (pass == kPassSolveStart) {
    const auto face_place = static_cast<std::uint32_t>(item / 3U);
    const std::uint64_t detail = item % 3U;
    if (face_place < state.face_place_count) {
      if (detail == 0) {
        return BuildSolveFaceFailure(
            ViscosityError::kBadInput,
            face_place,
            state.direction_call.face_inertia[face_place]
        );
      }
      if (detail == 1) {
        return BuildSolveFaceFailure(ViscosityError::kNotFinite, face_place, state.diagonal[face_place]);
      }
      return BuildSolveFaceFailure(ViscosityError::kNotFinite, face_place, state.momentum[face_place]);
    }
  }
  if (pass == kPassSolveStep) {
    const auto face_place = static_cast<std::uint32_t>(item / 2U);
    const std::uint64_t detail = item % 2U;
    if (face_place < state.face_place_count) {
      const double value = detail == 0 ? state.velocity[face_place] : state.error[face_place];
      return BuildSolveFaceFailure(ViscosityError::kNotFinite, face_place, value);
    }
  }
  if (pass == kPassSolveTrueError && item < state.face_place_count) {
    return BuildSolveFaceFailure(ViscosityError::kNotFinite, static_cast<std::uint32_t>(item), state.error[item]);
  }
  ViscosityFailure fault;
  fault.error = ViscosityError::kInternalFault;
  return fault;
}

// The largest magnitude of `values` over the solved faces of cell block `block` (face inertia above 0, as the CPU
// loops skip a given face), from +0.0. A maximum does not depend on the order.
// NOLINTBEGIN(bugprone-easily-swappable-parameters): the face inertia and the values are named at the calls.
FLUIDITY_CPU_AND_GPU inline double
ComputeLargestOfBlock(const double* face_inertia, const double* values, std::uint32_t block) {
  const std::uint32_t first_place = block * static_cast<std::uint32_t>(grid::kFacePlacesPerBlock);
  const std::uint32_t end_place = first_place + static_cast<std::uint32_t>(grid::kFacePlacesPerBlock);
  double largest = 0.0;
  for (std::uint32_t place = first_place; place < end_place; ++place) {
    if (face_inertia[place] != 0.0) {
      largest = math::Max(largest, math::Abs(values[place]));
    }
  }
  return largest;
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// The sum of `partials` over `block_count` blocks in the fixed tree, in block order.
FLUIDITY_CPU_AND_GPU inline double ComputeTreeSumOfPartials(const double* partials, std::uint32_t block_count) {
  return math::TreeSumOf(block_count, [partials](std::size_t block) {
    return partials[block];
  });
}

// Writes the diagonal of face place `place` and gives the failure key of a face inertia that is negative or NaN
// (detail 0) or a diagonal that is not finite (detail 1), as the CPU's ApplyDiagonalOfFacePlace fails; else
// kNoFailureKey.
FLUIDITY_CPU_AND_GPU inline std::uint64_t ApplyDiagonalAt(const InnerSolveState& state, std::uint32_t place) {
  const double place_inertia = state.direction_call.face_inertia[place];
  if (!(place_inertia >= 0.0)) {
    return ToViscosityFailureKey(kPassSolveStart, place, 0, 3);
  }
  const std::uint32_t first_use = state.direction_call.first_use_of_face[place];
  const std::uint32_t use_count = state.direction_call.first_use_of_face[place + 1] - first_use;
  const double place_diagonal =
      ComputeDiagonalOfFace(place_inertia, state.direction_call.point_uses + first_use, use_count);
  state.diagonal[place] = place_diagonal;
  return math::IsFinite(place_diagonal) ? kNoFailureKey : ToViscosityFailureKey(kPassSolveStart, place, 1, 3);
}

// Runs thread `thread` of the launch of `stage` and gives the failure key the thread offers, or kNoFailureKey. The
// launch's threads are numbered from 0; the caller runs those below the stage's count (see InnerSolveStage). The
// caller applies the key with an atomic minimum into control->status.failure_key.
//
// Requires: the arrays of `state` are on the processor that runs the step and hold the sizes InnerSolveState says.
// Order: a step reads only what an earlier launch wrote, except kStart, kStep and kTrueError, each of which reads
//   and writes one face place of its own, so the values do not depend on the order of a launch's threads.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): one case for each step of the solve.
FLUIDITY_CPU_AND_GPU inline std::uint64_t ApplyInnerStageAt(
    const InnerSolveState& state,
    InnerSolveStage stage,
    const InnerStageArgs& args,
    std::uint32_t thread
) {
  InnerSolveControl* control = state.control;
  const double* face_inertia = state.direction_call.face_inertia;
  switch (stage) {
    case InnerSolveStage::kBeginSolve: {
      if (control->is_failed != 0) {
        return kNoFailureKey;
      }
      control->is_finished = 0;
      control->operator_wanted = 0;
      control->is_direction_fresh = 1;
      control->is_true_error_wanted = 0;
      control->iteration_count = 0;
      control->largest_momentum_entry = 0.0;
      control->largest_running_error = 0.0;
      control->largest_true_error = 0.0;
      control->error_limit = 0.0;
      control->error_product = 0.0;
      control->conjugacy_coefficient = 0.0;
      control->step = 0.0;
      return kNoFailureKey;
    }
    case InnerSolveStage::kDiagonal: {
      return control->is_failed == 0 ? ApplyDiagonalAt(state, thread) : kNoFailureKey;
    }
    case InnerSolveStage::kStart: {
      if (!ComputeIsSolveRunning(control)) {
        return kNoFailureKey;
      }
      const std::uint32_t place = thread;
      const std::uint64_t diagonal_key = ApplyDiagonalAt(state, place);
      if (diagonal_key != kNoFailureKey) {
        return diagonal_key;
      }
      if (face_inertia[place] == 0.0) {
        state.error[place] = 0.0;
        return kNoFailureKey;
      }
      const double momentum_entry = state.momentum[place];
      if (!math::IsFinite(momentum_entry)) {
        return ToViscosityFailureKey(kPassSolveStart, place, 2, 3);
      }
      state.velocity[place] = 0.0;
      state.error[place] = momentum_entry;
      return kNoFailureKey;
    }
    case InnerSolveStage::kSettle: {
      if (control->is_failed != 0 || control->status.failure_key == kNoFailureKey) {
        return kNoFailureKey;
      }
      if (control->status.failure_key == kInternalFaultFailureKey) {
        ViscosityFailure fault;
        fault.error = ViscosityError::kInternalFault;
        ApplySolveFailure(control, fault);
        return kNoFailureKey;
      }
      ApplySolveFailure(control, FindSolveFailureOfKey(state, control->status.failure_key));
      return kNoFailureKey;
    }
    case InnerSolveStage::kLargestOfBlocks: {
      if (ComputeIsSolveRunning(control)) {
        state.partials[thread] = ComputeLargestOfBlock(face_inertia, args.first, thread);
      }
      return kNoFailureKey;
    }
    case InnerSolveStage::kFoldLargest: {
      if (!ComputeIsSolveRunning(control)) {
        return kNoFailureKey;
      }
      double largest = 0.0;
      for (std::uint32_t block = 0; block < state.block_count; ++block) {
        largest = math::Max(largest, state.partials[block]);
      }
      double* field = &control->largest_momentum_entry;
      if (args.which == 1) {
        field = &control->largest_running_error;
      } else if (args.which == 2) {
        field = &control->largest_true_error;
      }
      *field = largest;
      return kNoFailureKey;
    }
    case InnerSolveStage::kZeroMomentum: {
      if (!ComputeIsSolveRunning(control)) {
        return kNoFailureKey;
      }
      if (control->largest_momentum_entry == 0.0) {
        control->is_finished = 1;
        control->iteration_count = 0;
        control->largest_momentum_error = 0.0;
        control->velocity_solve_count += 1;
        return kNoFailureKey;
      }
      control->error_limit = state.tolerance * control->largest_momentum_entry;
      return kNoFailureKey;
    }
    case InnerSolveStage::kScaledError: {
      if (ComputeIsSolveRunning(control)) {
        state.scaled_error[thread] =
            ComputeScaledErrorOfFace(face_inertia[thread], state.error[thread], state.diagonal[thread]);
      }
      return kNoFailureKey;
    }
    case InnerSolveStage::kDotBlocks: {
      if (ComputeIsSolveRunning(control)) {
        state.partials[thread] = ComputeDotOfBlock(args.first, args.second, thread);
      }
      return kNoFailureKey;
    }
    case InnerSolveStage::kNextProduct: {
      if (!ComputeIsSolveRunning(control)) {
        return kNoFailureKey;
      }
      const double next_error_product = ComputeTreeSumOfPartials(state.partials, state.block_count);
      control->conjugacy_coefficient = next_error_product / control->error_product;
      control->error_product = next_error_product;
      return kNoFailureKey;
    }
    case InnerSolveStage::kDirection: {
      if (!ComputeIsSolveRunning(control)) {
        return kNoFailureKey;
      }
      if (control->is_direction_fresh != 0) {
        state.direction[thread] = state.scaled_error[thread];
      } else {
        state.direction[thread] = ComputeNextDirectionOfFace(
            state.scaled_error[thread],
            control->conjugacy_coefficient,
            state.direction[thread]
        );
      }
      return kNoFailureKey;
    }
    case InnerSolveStage::kCheckProduct: {
      if (!ComputeIsSolveRunning(control)) {
        return kNoFailureKey;
      }
      control->iteration_count += 1;
      const double error_product = control->error_product;
      if (!math::IsFinite(error_product) || error_product <= 0.0) {
        ApplySolveFailure(control, BuildSolveNumberFailure(ViscosityError::kNotFinite, error_product));
        return kNoFailureKey;
      }
      control->operator_wanted = 1;
      return kNoFailureKey;
    }
    case InnerSolveStage::kPointRates: {
      if (!ComputeIsSolveRunning(control) || control->operator_wanted != args.which) {
        return kNoFailureKey;
      }
      const ViscosityPassCall& call = args.which == 1 ? state.direction_call : state.velocity_call;
      return ApplyPointRateAt(call, thread) ? kNoFailureKey : ComputePointRateFailureKey(thread);
    }
    case InnerSolveStage::kFaceMomentum: {
      if (!ComputeIsSolveRunning(control) || control->operator_wanted != args.which) {
        return kNoFailureKey;
      }
      const ViscosityPassCall& call = args.which == 1 ? state.direction_call : state.velocity_call;
      return ApplyFaceMomentumAt(call, thread) ? kNoFailureKey : ComputeFaceMomentumFailureKey(thread);
    }
    case InnerSolveStage::kCurvature: {
      if (!ComputeIsSolveRunning(control)) {
        return kNoFailureKey;
      }
      const double curvature = ComputeTreeSumOfPartials(state.partials, state.block_count);
      if (!math::IsFinite(curvature) || curvature <= 0.0) {
        ApplySolveFailure(control, BuildSolveNumberFailure(ViscosityError::kNotFinite, curvature));
        return kNoFailureKey;
      }
      const double step = control->error_product / curvature;
      if (!ComputeIsNormalNumber(step)) {
        ApplySolveFailure(control, BuildSolveNumberFailure(ViscosityError::kNotFinite, step));
        return kNoFailureKey;
      }
      control->step = step;
      control->operator_wanted = 0;
      return kNoFailureKey;
    }
    case InnerSolveStage::kStep: {
      if (!ComputeIsSolveRunning(control) || face_inertia[thread] == 0.0) {
        return kNoFailureKey;
      }
      const double step = control->step;
      const double moved_velocity = state.velocity[thread] + (step * state.direction[thread]);
      const double moved_error = state.error[thread] - (step * state.operator_output[thread]);
      state.velocity[thread] = moved_velocity;
      state.error[thread] = moved_error;
      if (!math::IsFinite(moved_velocity)) {
        return ToViscosityFailureKey(kPassSolveStep, thread, 0, 2);
      }
      if (!math::IsFinite(moved_error)) {
        return ToViscosityFailureKey(kPassSolveStep, thread, 1, 2);
      }
      return kNoFailureKey;
    }
    case InnerSolveStage::kAfterStep: {
      if (!ComputeIsSolveRunning(control)) {
        return kNoFailureKey;
      }
      const bool is_last_iteration = control->iteration_count == state.max_iterations;
      const bool is_true_error_wanted = control->largest_running_error <= control->error_limit || is_last_iteration;
      control->is_true_error_wanted = is_true_error_wanted ? 1U : 0U;
      control->is_direction_fresh = is_true_error_wanted ? 1U : 0U;
      control->operator_wanted = is_true_error_wanted ? 2U : 0U;
      return kNoFailureKey;
    }
    case InnerSolveStage::kTrueError: {
      if (!ComputeIsSolveRunning(control) || control->is_true_error_wanted == 0 || face_inertia[thread] == 0.0) {
        return kNoFailureKey;
      }
      const double true_error = state.momentum[thread] - state.operator_output[thread];
      state.error[thread] = true_error;
      return math::IsFinite(true_error) ? kNoFailureKey : ToViscosityFailureKey(kPassSolveTrueError, thread, 0, 1);
    }
    case InnerSolveStage::kAccept: {
      if (!ComputeIsSolveRunning(control) || control->is_true_error_wanted == 0) {
        return kNoFailureKey;
      }
      const double largest_true_error = control->largest_true_error;
      if (largest_true_error <= control->error_limit) {
        control->is_finished = 1;
        control->largest_momentum_error = largest_true_error;
        control->velocity_solve_count += 1;
        control->velocity_iteration_count += control->iteration_count;
        return kNoFailureKey;
      }
      if (control->iteration_count == state.max_iterations) {
        ViscosityFailure failure;
        failure.error = ViscosityError::kVelocitySolveDidNotConverge;
        failure.magnitude = largest_true_error;
        failure.limit = control->error_limit;
        ApplySolveFailure(control, failure);
      }
      return kNoFailureKey;
    }
  }
  return kNoFailureKey;
}

}  // namespace fluidity::viscosity
