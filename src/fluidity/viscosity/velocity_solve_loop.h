// The loop of the GPU inner solve: which launches, in which order, for the steps of
// viscosity/velocity_solve_device_steps.h.
//
// Purpose: write the order of the launches of one inner solve once, for the GPU and for the CPU replay that tests it.
//
// Idea: the GPU solve is a fixed list of launches (the begin of the solve, then max_iterations iterations, each
// ending in a new direction). The caller starts them all without waiting; the steps gate themselves on the control
// record, so the iterations after an accepted solve or a failure do nothing. ApplyInnerSolveLaunches is a template over
// anything that launches a stage: the GPU's launcher (viscosity/velocity_solve_gpu.h) starts a GPU function, and the
// replay test runs every thread of the launch on the CPU in launch order or in reverse, over CPU arrays. The same
// function runs both, so the test checks the order of the launches, their thread counts and their arguments, which
// the GPU test then repeats on a GPU. The CPU never reads the GPU inside the list.
//
// Owns:    InnerSolveLaunches, ApplyInnerSolveLaunches, InnerSolveRecords, BuildInnerSolveState
// Uses:    CPU-only guard (base/cpu_only.h), RunOnCallStatus (base/run_on_call.h), InnerSolveState and
//          InnerSolveStage (viscosity/velocity_solve_device_steps.h), ViscosityBuffers
//          (viscosity/viscosity_buffers.h), VelocitySolveSettings (viscosity/velocity_solve.h)
// Used by: viscosity/velocity_solve_cpu.cc, viscosity/solve_viscosity_and_pressure_cpu.cc, viscosity/
//          solve_viscosity_and_pressure_loop.h and the replay tests of the solves
// Read:    docs/method-paper/fluidity-method.typ <sec-viscosity-solve>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <concepts>
#include <cstdint>

#include "fluidity/base/run_on_call.h"
#include "fluidity/viscosity/velocity_solve.h"
#include "fluidity/viscosity/velocity_solve_device_steps.h"
#include "fluidity/viscosity/viscosity_buffers.h"

namespace fluidity::viscosity {

// A launcher of the stages of the inner solve: Launch starts (or, in a replay, runs) `thread_count` threads of `stage`
// with `args`, and gives how the start went: kDone, or the status of the failed start.
template <typename Launches>
concept InnerSolveLaunches =
    requires(Launches& launches, InnerSolveStage stage, const InnerStageArgs& args, std::uint32_t thread_count) {
      { launches.Launch(stage, args, thread_count) } -> std::same_as<RunOnCallStatus>;
    };

// Starts the launches of one inner solve over `state`, in the order that velocity_solve_device_steps.h lists, and
// returns at once (on the GPU) with how the starts went. The first launch that does not start ends the list, and its
// status is returned. The solve's result is in state.control after the launches have run: is_failed with
// status.failure, or is_finished with velocity_solve_count, velocity_iteration_count and largest_momentum_error.
// Requires: the control record holds no failure (is_failed 0) for a solve that is to run; state holds at least one
//   cell block.
// Fails: the status of the first launch that did not start.
template <InnerSolveLaunches Launches>
RunOnCallStatus ApplyInnerSolveLaunches(Launches& launches, const InnerSolveState& state) {
  const std::uint32_t unknowns = ComputeUnknownCount(state);
  const std::uint32_t values = ComputeValueCount(state);
  const std::uint32_t solid_pairs = state.block_count * state.free_solid_count;
  const std::uint32_t blocks = state.block_count;
  const std::uint32_t points = state.direction_call.point_count;
  RunOnCallStatus status = RunOnCallStatus::kDone;
  const auto launch = [&launches, &status](InnerSolveStage stage, const InnerStageArgs& args, std::uint32_t count) {
    if (status == RunOnCallStatus::kDone && count > 0) {
      status = launches.Launch(stage, args, count);
    }
  };
  const InnerStageArgs no_args;
  const InnerStageArgs momentum_args = {
      .first = state.momentum,
      .first_materials = state.material_momentum,
      .first_solids = state.solid_momentum,
  };
  const InnerStageArgs error_args = {
      .first = state.error,
      .first_materials = state.material_error,
      .first_solids = state.solid_error,
  };
  const InnerStageArgs error_dot_args = {
      .first = state.error,
      .second = state.scaled_error,
      .first_materials = state.material_error,
      .second_materials = state.material_scaled_error,
      .first_solids = state.solid_error,
      .second_solids = state.solid_scaled_error,
  };
  const InnerStageArgs direction_dot_args = {
      .first = state.direction,
      .second = state.operator_output,
      .first_materials = state.material_direction,
      .second_materials = state.material_operator_output,
      .first_solids = state.solid_direction,
      .second_solids = state.solid_operator_output,
  };
  const InnerStageArgs running_error_args = {
      .first_materials = state.material_error,
      .first_solids = state.solid_error,
      .which = 1,
  };
  const InnerStageArgs true_error_args = {
      .first_materials = state.material_error,
      .first_solids = state.solid_error,
      .which = 2,
  };
  const InnerStageArgs direction_operator_args = {.which = 1};
  const InnerStageArgs velocity_operator_args = {.which = 2};

  // The begin of the solve: the diagonal, the start x = 0 with the error the momentum, the largest momentum entry, the
  // first scaled error, error product and direction.
  launch(InnerSolveStage::kBeginSolve, no_args, 1);
  launch(InnerSolveStage::kStart, no_args, unknowns);
  launch(InnerSolveStage::kSettle, no_args, 1);
  launch(InnerSolveStage::kLargestOfBlocks, momentum_args, blocks);
  launch(InnerSolveStage::kFoldLargest, momentum_args, 1);
  launch(InnerSolveStage::kZeroMomentum, no_args, 1);
  launch(InnerSolveStage::kScaledError, no_args, unknowns);
  launch(InnerSolveStage::kDotBlocks, error_dot_args, blocks);
  launch(InnerSolveStage::kNextProduct, error_dot_args, 1);
  launch(InnerSolveStage::kDirection, no_args, values);

  // The iterations: max_iterations of them, each a no-op once the solve is accepted or has failed.
  for (std::int32_t iteration = 0; iteration < state.max_iterations; ++iteration) {
    launch(InnerSolveStage::kCheckProduct, no_args, 1);
    launch(InnerSolveStage::kPointRates, direction_operator_args, points);
    launch(InnerSolveStage::kSolidPartials, direction_operator_args, solid_pairs);
    launch(InnerSolveStage::kFaceMomentum, direction_operator_args, values);
    launch(InnerSolveStage::kSettle, no_args, 1);
    launch(InnerSolveStage::kDotBlocks, direction_dot_args, blocks);
    launch(InnerSolveStage::kCurvature, direction_dot_args, 1);
    launch(InnerSolveStage::kStep, no_args, values);
    launch(InnerSolveStage::kSettle, no_args, 1);
    launch(InnerSolveStage::kLargestOfBlocks, error_args, blocks);
    launch(InnerSolveStage::kFoldLargest, running_error_args, 1);
    launch(InnerSolveStage::kAfterStep, no_args, 1);
    launch(InnerSolveStage::kPointRates, velocity_operator_args, points);
    launch(InnerSolveStage::kSolidPartials, velocity_operator_args, solid_pairs);
    launch(InnerSolveStage::kFaceMomentum, velocity_operator_args, values);
    launch(InnerSolveStage::kSettle, no_args, 1);
    launch(InnerSolveStage::kTrueError, no_args, values);
    launch(InnerSolveStage::kSettle, no_args, 1);
    launch(InnerSolveStage::kLargestOfBlocks, error_args, blocks);
    launch(InnerSolveStage::kFoldLargest, true_error_args, 1);
    launch(InnerSolveStage::kAccept, no_args, 1);
    launch(InnerSolveStage::kScaledError, no_args, unknowns);
    launch(InnerSolveStage::kDotBlocks, error_dot_args, blocks);
    launch(InnerSolveStage::kNextProduct, error_dot_args, 1);
    launch(InnerSolveStage::kDirection, no_args, values);
  }
  return status;
}

// The caller's arrays of the near faces and free solids of one solve, as plain pointers on the buffers' processor: null
// where the rate points hold none. The momentum arrays are read; the velocity and motion are written by the solve.
struct InnerSolveRecords {
  const double* material_face_momentum = nullptr;  // kg m/s, one for each near face.
  double* material_face_velocity = nullptr;  // m/s, one for each near face.
  const double* free_solid_momentum = nullptr;  // six for each free solid.
  double* free_solid_motion = nullptr;  // six for each free solid: the velocity, then the turning velocity.
};

// Gives the state of a solve over the arrays of `buffers` (the rate points built, the face inertia written) and
// the caller's `momentum` and `velocity` (face arrays of the buffers' processor) and `records`: the two operator calls,
// the working arrays, the power partials as the scratch of the dots, and `control` as the record. The sizes and limits
// are those of `settings`. Allocates nothing; the arrays are bound to the rate points' grid by the caller. Requires:
// the rate points of `buffers` were built; `control` is not null.
InnerSolveState BuildInnerSolveState(
    ViscosityBuffers& buffers,
    const grid::FaceValues<double>& momentum,
    grid::FaceValues<double>& velocity,
    const VelocitySolveSettings& settings,
    const InnerSolveRecords& records,
    InnerSolveControl* control
);

}  // namespace fluidity::viscosity
