// The loop of the GPU joint solve of viscosity and pressure: the outer loop, written once for the GPU and for the
// CPU replay that tests it.
//
// Purpose: run steps 3 to 7 of the joint solve (viscosity/solve_viscosity_and_pressure.h) on arrays that live on one
//   processor, with viscosity's own CPU reads of the processor once for each outer iteration and none inside an inner
//   solve.
//
// Idea: the outer loop of the CPU solve is a list of calls, each of which uses the result of the one before. Here each
//   call is a launch of a step of viscosity/solve_viscosity_and_pressure_steps.h or of the inner solve
//   (viscosity/velocity_solve_loop.h), or one of pressure's pieces (pressure/coupled_solve_pieces.h), which run on the
//   processor of the equations and return when they have finished. The launches return at once and gate themselves on
//   the control record, so a failure on the GPU stops every later launch and leaves the first failure in the record.
//   Viscosity reads its 160-byte control record once for each outer iteration, after the flow imbalance check of the
//   pressure module, and once before it returns any other failure, so that a failure the GPU found earlier than the
//   caller's wins. Between two reads, launches and pieces may run on garbage after a failure; they return no failure
//   that the read does not override and write nothing the call returns. The flag `cancel_requested` is read by the CPU
//   before each inner solve, the candidate's and the direction's, as the CPU solve does. The callbacks of the private
//   forms are told as the CPU solve tells them; the finished callback reads the record first, so it hears of a solve
//   that finished. Pressure's pieces are not counted in that cadence: each allocates its own one-entry state and reads
//   its stage states on every call, as the pressure design accepts (decision 43); viscosity adds no read of its own.
//   The loop is a template over a launcher, so the CPU replay test runs the whole outer loop on CPU arrays, thread by
//   thread in launch order or in reverse, and compares it with the CPU solve bit for bit.
//
// Owns:    JointLaunches, JointBlobBuffers, JointSolveRun, JointResult, ApplyJointSolveLoop, BuildJointState
// Uses:    CPU-only guard (base/cpu_only.h), the pieces of pressure/coupled_solve_pieces.h and CheckFlowImbalance,
//          InnerSolveLaunches and ApplyInnerSolveLaunches (viscosity/velocity_solve_loop.h), JointState and JointStage
//          (viscosity/solve_viscosity_and_pressure_steps.h)
// Used by: viscosity/solve_viscosity_and_pressure_cpu.cc and the replay test of the joint solve
// Read:    docs/method-paper/fluidity-method.typ <sec-viscosity-solve>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <atomic>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <span>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on_call.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/pressure/coupled_solve_pieces.h"
#include "fluidity/pressure/flow_imbalance.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/viscosity/failure_mapping.h"
#include "fluidity/viscosity/pressure_failure_mapping.h"
#include "fluidity/viscosity/solve_viscosity_and_pressure.h"
#include "fluidity/viscosity/solve_viscosity_and_pressure_steps.h"
#include "fluidity/viscosity/velocity_solve_device_steps.h"
#include "fluidity/viscosity/velocity_solve_loop.h"
#include "fluidity/viscosity/viscosity_buffers.h"
#include "fluidity/viscosity/viscosity_error.h"

namespace fluidity::viscosity {

// A launcher of the joint solve: the launcher of the inner solve's stages, the launch of a joint stage, and the two
// accesses to the control record (a write of its start, and a read that waits for the processor).
template <typename Launches>
concept JointLaunches = InnerSolveLaunches<Launches>
    && requires(Launches& launches,
                JointStage stage,
                const JointStageArgs& args,
                std::uint32_t thread_count,
                const InnerSolveControl& start_control,
                InnerSolveControl& control) {
         { launches.LaunchJoint(stage, args, thread_count) } -> std::same_as<RunOnCallStatus>;
         { launches.WriteControl(start_control) } -> std::same_as<std::expected<void, ViscosityFailure>>;
         { launches.ReadControl(control) } -> std::same_as<std::expected<void, ViscosityFailure>>;
       };

// The sealed gas blob buffers the pieces of pressure take. The GPU solve has no blob (the call that has one gets
// kRunOnCallFailed), so each holds no value that a step reads; the pieces take them as the CPU solve gives them.
struct JointBlobBuffers {
  Buffer<double>& zero_pressure;
  Buffer<double>& pressure;
  Buffer<double>& volume_error;
  Buffer<double>& diagonal;
  Buffer<double>& direction;
  Buffer<double>& response;
};

// What the loop works on: the equations and buffers of both modules, the blob buffers, the state, the settings
// and the cancel flag and callbacks of the call. The loop owns none of them.
struct JointSolveRun {
  const pressure::PressureEquations& equations;
  pressure::PressureBuffers& pressure_buffers;
  ViscosityBuffers& buffers;
  const JointBlobBuffers& blobs;
  const JointState& state;
  const ViscositySettings& settings;
  const std::atomic<bool>* cancel_requested = nullptr;
  const OnInnerSolveStarting* on_inner_solve_starting = nullptr;
  const OnInnerSolveFinished* on_inner_solve_finished = nullptr;
};

// What the loop found when the pressure was accepted.
struct JointResult {
  pressure::FlowImbalanceReport flow_imbalance;
  int pressure_iteration_count = 0;
  int velocity_solve_count = 0;
  int velocity_iteration_count = 0;
  double largest_momentum_error = 0;  // kg m/s: the true error of the accepted candidate velocity.
};

namespace joint_loop_detail {

// Which momentum a call of ApplyMomentum builds: the candidate velocity's (the base momentum included) or a
// direction's.
enum class MomentumOf : std::uint8_t {
  kCandidate,
  kDirection,
};

// The cell places and face places one launch of a step covers, and the blocks.
struct Counts {
  std::uint32_t cell_places = 0;
  std::uint32_t face_places = 0;
  std::uint32_t blocks = 0;
};

// The loop's state: the launcher, the call and the number of inner solves started, for the callbacks. Every member
// that returns a failure returns the one the caller should return: when the processor found a failure before the
// caller's, that one.
template <typename Launches>
class Runner {
 public:
  Runner(Launches& launches, const JointSolveRun& run)
      : launches_(launches),
        run_(run),
        counts_{
            .cell_places = run.state.cell_place_count,
            .face_places = run.state.inner.face_place_count,
            .blocks = run.state.inner.block_count,
        } {
  }

  // The failure to return when the caller found `caller_failure`: the record's failure when the processor found one
  // first (the read waits for the processor), else `caller_failure`.
  ViscosityFailure ComputeEarlierFailure(const ViscosityFailure& caller_failure) {
    InnerSolveControl control;
    const std::expected<void, ViscosityFailure> read = launches_.ReadControl(control);
    if (!read.has_value()) {
      return read.error();
    }
    return control.is_failed != 0 ? control.status.failure : caller_failure;
  }

  // Starts one launch of a joint step.
  std::expected<void, ViscosityFailure>
  Launch(JointStage stage, const JointStageArgs& args, std::uint32_t thread_count) {
    if (thread_count == 0) {
      return {};
    }
    return CheckStatus(launches_.LaunchJoint(stage, args, thread_count));
  }

  // Starts one launch of a step of the inner solve.
  std::expected<void, ViscosityFailure>
  LaunchInner(InnerSolveStage stage, const InnerStageArgs& args, std::uint32_t thread_count) {
    return CheckStatus(launches_.Launch(stage, args, thread_count));
  }

  // The result of a pressure piece, with the record's failure preferred.
  std::expected<void, ViscosityFailure> Check(const std::expected<void, pressure::PressureFailure>& result) {
    if (result.has_value()) {
      return {};
    }
    return std::unexpected(ComputeEarlierFailure(ToViscosityFailure(result.error())));
  }

  // Step 3: the velocity diagonal, the connection scale of each face and the pressure diagonal (the pressure's own
  // weight with that scale).
  std::expected<void, ViscosityFailure> ApplyDiagonals() {
    ViscosityArrays& arrays = run_.buffers.arrays();
    const JointStageArgs no_args;
    const InnerStageArgs no_inner_args;
    if (const std::expected<void, ViscosityFailure> diagonal =
            LaunchInner(InnerSolveStage::kDiagonal, no_inner_args, counts_.face_places);
        !diagonal.has_value()) {
      return diagonal;
    }
    if (const std::expected<void, ViscosityFailure> settled = LaunchInner(InnerSolveStage::kSettle, no_inner_args, 1);
        !settled.has_value()) {
      return settled;
    }
    if (const std::expected<void, ViscosityFailure> scaled =
            Launch(JointStage::kConnectionScale, no_args, counts_.face_places);
        !scaled.has_value()) {
      return scaled;
    }
    return Check(
        pressure::ComputeOwnWeight(
            run_.equations,
            &arrays.scaled_error,
            nullptr,
            arrays.pressure_diagonal,
            run_.blobs.diagonal
        )
    );
  }

  // Step 4: the base momentum of every face place: the push of zero pressure, then the base from it.
  std::expected<void, ViscosityFailure> ApplyBaseMomentum() {
    ViscosityArrays& arrays = run_.buffers.arrays();
    JointStageArgs fill_args;
    fill_args.output = run_.state.pressure_candidate;
    if (const std::expected<void, ViscosityFailure> filled =
            Launch(JointStage::kFillCells, fill_args, counts_.cell_places);
        !filled.has_value()) {
      return filled;
    }
    if (const std::expected<void, ViscosityFailure> pushed = Check(
            pressure::ComputePressurePush(
                run_.equations,
                arrays.pressure_candidate,
                run_.blobs.zero_pressure,
                pressure::GivenTerms::kIncluded,
                arrays.base_momentum
            )
        );
        !pushed.has_value()) {
      return pushed;
    }
    const JointStageArgs no_args;
    return Launch(JointStage::kBaseMomentum, no_args, counts_.face_places);
  }

  // The velocities that pressure's pieces take as given: the buffers' arrays of the blocking faces and the free solids,
  // which hold no value the call reads (it has none of either).
  pressure::CoupledVelocities FindCoupledVelocities() {
    const ViscosityArrays& arrays = run_.buffers.arrays();
    return {
        .blocking_material_velocity = &arrays.blocking_material_velocity,
        .free_solid_motion = &arrays.free_solid_motion,
    };
  }

  // The momentum of the candidate (the base momentum included) or of a direction (left out): the push of `pressure`
  // into the buffers' momentum, and the base momentum added for MomentumOf::kCandidate.
  std::expected<void, ViscosityFailure>
  ApplyMomentum(const grid::CellValues<double>& pressure, const Buffer<double>& blob_pressure, MomentumOf momentum_of) {
    ViscosityArrays& arrays = run_.buffers.arrays();
    if (const std::expected<void, ViscosityFailure> pushed = Check(
            pressure::ComputePressurePush(
                run_.equations,
                pressure,
                blob_pressure,
                pressure::GivenTerms::kLeftOut,
                arrays.momentum
            )
        );
        !pushed.has_value()) {
      return pushed;
    }
    if (const std::expected<void, ViscosityFailure> coupled = Check(
            pressure::ComputeCoupledPush(
                run_.equations,
                pressure,
                arrays.blocking_material_push,
                arrays.free_solid_push
            )
        );
        !coupled.has_value()) {
      return coupled;
    }
    if (momentum_of == MomentumOf::kDirection) {
      return {};
    }
    const JointStageArgs no_args;
    return Launch(JointStage::kAddBase, no_args, counts_.face_places);
  }

  // One inner solve of the momentum in the buffers' momentum into the candidate velocity: reads the cancel flag first,
  // tells the starting callback, starts the launches, and (when the call has a finished callback) reads the record and
  // tells the callback the number of solves finished.
  std::expected<void, ViscosityFailure> ApplyInnerSolve() {
    if (run_.cancel_requested != nullptr && run_.cancel_requested->load()) {
      return std::unexpected(ComputeEarlierFailure(ViscosityFailure{.error = ViscosityError::kCancelled}));
    }
    if (run_.on_inner_solve_starting != nullptr && *run_.on_inner_solve_starting) {
      (*run_.on_inner_solve_starting)(started_solve_count_ + 1);
    }
    if (const std::expected<void, ViscosityFailure> enqueued =
            CheckStatus(ApplyInnerSolveLaunches(launches_, run_.state.inner));
        !enqueued.has_value()) {
      return enqueued;
    }
    ++started_solve_count_;
    if (run_.on_inner_solve_finished != nullptr && *run_.on_inner_solve_finished) {
      InnerSolveControl control;
      const std::expected<void, ViscosityFailure> read = launches_.ReadControl(control);
      if (!read.has_value()) {
        return std::unexpected(read.error());
      }
      if (control.is_failed != 0) {
        return std::unexpected(control.status.failure);
      }
      (*run_.on_inner_solve_finished)(control.velocity_solve_count);
    }
    return {};
  }

  // Makes the pair (direction, response) at kept index `kept_index` orthogonal to the pairs before it, in the order
  // they were kept, then divides both by the norm of the response.
  std::expected<void, ViscosityFailure> ApplyOrthonormalPair(std::size_t kept_index) {
    ViscosityArrays& arrays = run_.buffers.arrays();
    grid::CellValues<double>& direction = arrays.kept_directions[kept_index];
    grid::CellValues<double>& response = arrays.kept_responses[kept_index];
    const JointStageArgs no_args;
    for (std::size_t previous = 0; previous < kept_index; ++previous) {
      JointStageArgs overlap_args;
      overlap_args.first = response.data();
      overlap_args.second = arrays.kept_responses[previous].data();
      JointStageArgs remove_args;
      remove_args.first = arrays.kept_responses[previous].data();
      remove_args.second = arrays.kept_directions[previous].data();
      remove_args.output = response.data();
      remove_args.output_second = direction.data();
      if (const std::expected<void, ViscosityFailure> dotted =
              Launch(JointStage::kCellDotBlocks, overlap_args, counts_.blocks);
          !dotted.has_value()) {
        return dotted;
      }
      if (const std::expected<void, ViscosityFailure> overlapped = Launch(JointStage::kOverlap, no_args, 1);
          !overlapped.has_value()) {
        return overlapped;
      }
      if (const std::expected<void, ViscosityFailure> removed =
              Launch(JointStage::kRemoveOverlap, remove_args, counts_.cell_places);
          !removed.has_value()) {
        return removed;
      }
    }
    JointStageArgs norm_args;
    norm_args.first = response.data();
    norm_args.second = response.data();
    JointStageArgs divide_args;
    divide_args.output = response.data();
    divide_args.output_second = direction.data();
    if (const std::expected<void, ViscosityFailure> dotted =
            Launch(JointStage::kCellDotBlocks, norm_args, counts_.blocks);
        !dotted.has_value()) {
      return dotted;
    }
    if (const std::expected<void, ViscosityFailure> normed = Launch(JointStage::kNormOfResponse, no_args, 1);
        !normed.has_value()) {
      return normed;
    }
    return Launch(JointStage::kDivideByNorm, divide_args, counts_.cell_places);
  }

  // Steps 6 and 7 of one outer iteration that was not accepted: the direction, its inner solve, its response, the
  // orthonormal pair and the move of the pressure.
  std::expected<void, ViscosityFailure> ApplyPressureCorrection(int& kept_count) {
    ViscosityArrays& arrays = run_.buffers.arrays();
    if (kept_count == run_.settings.kept_response_count) {
      kept_count = 0;
    }
    const auto kept_index = static_cast<std::size_t>(kept_count);
    grid::CellValues<double>& direction = arrays.kept_directions[kept_index];
    grid::CellValues<double>& response = arrays.kept_responses[kept_index];
    JointStageArgs direction_args;
    direction_args.output = direction.data();
    if (const std::expected<void, ViscosityFailure> found =
            Launch(JointStage::kDirection, direction_args, counts_.cell_places);
        !found.has_value()) {
      return found;
    }
    if (const std::expected<void, ViscosityFailure> settled = Launch(JointStage::kSettle, direction_args, 1);
        !settled.has_value()) {
      return settled;
    }
    if (const std::expected<void, ViscosityFailure> mean_removed =
            Check(pressure::ApplyZeroMeanToSealedBlobs(run_.equations, direction, run_.pressure_buffers));
        !mean_removed.has_value()) {
      return mean_removed;
    }
    if (const std::expected<void, ViscosityFailure> momentum_found =
            ApplyMomentum(direction, run_.blobs.direction, MomentumOf::kDirection);
        !momentum_found.has_value()) {
      return momentum_found;
    }
    if (const std::expected<void, ViscosityFailure> solved = ApplyInnerSolve(); !solved.has_value()) {
      return solved;
    }
    if (const std::expected<void, ViscosityFailure> response_found = Check(
            pressure::ComputeVolumeError(
                run_.equations,
                direction,
                run_.blobs.direction,
                arrays.candidate_velocity,
                FindCoupledVelocities(),
                pressure::GivenTerms::kLeftOut,
                response,
                run_.blobs.response
            )
        );
        !response_found.has_value()) {
      return response_found;
    }
    if (const std::expected<void, ViscosityFailure> pair_made = ApplyOrthonormalPair(kept_index);
        !pair_made.has_value()) {
      return pair_made;
    }
    JointStageArgs step_args;
    step_args.first = arrays.imbalance.data();
    step_args.second = response.data();
    const JointStageArgs no_args;
    if (const std::expected<void, ViscosityFailure> dotted =
            Launch(JointStage::kCellDotBlocks, step_args, counts_.blocks);
        !dotted.has_value()) {
      return dotted;
    }
    if (const std::expected<void, ViscosityFailure> stepped = Launch(JointStage::kPressureStep, no_args, 1);
        !stepped.has_value()) {
      return stepped;
    }
    if (const std::expected<void, ViscosityFailure> moved =
            Launch(JointStage::kMovePressure, direction_args, counts_.cell_places);
        !moved.has_value()) {
      return moved;
    }
    if (const std::expected<void, ViscosityFailure> settled = Launch(JointStage::kSettle, direction_args, 1);
        !settled.has_value()) {
      return settled;
    }
    ++kept_count;
    return {};
  }

  // Steps 5 to 7: the outer loop; gives the accepted check's report and the counts, or the failure.
  std::expected<JointResult, ViscosityFailure> RunOuterLoop() {
    ViscosityArrays& arrays = run_.buffers.arrays();
    if (const std::expected<void, ViscosityFailure> started =
            Check(pressure::ComputeStartPressure(run_.equations, arrays.pressure_candidate, run_.blobs.pressure));
        !started.has_value()) {
      return std::unexpected(started.error());
    }
    const std::expected<void, BufferError> velocity_started = CopyBuffer(
        run_.equations.velocity_before_pressure->buffer(),
        0,
        counts_.face_places,
        arrays.candidate_velocity.buffer(),
        0
    );
    if (!velocity_started.has_value()) {
      return std::unexpected(ComputeEarlierFailure(ToViscosityFailure(velocity_started.error(), 0)));
    }
    int kept_count = 0;
    for (int outer_iteration = 0;; ++outer_iteration) {
      // Step 6: the candidate.
      if (const std::expected<void, ViscosityFailure> momentum_found =
              ApplyMomentum(arrays.pressure_candidate, run_.blobs.pressure, MomentumOf::kCandidate);
          !momentum_found.has_value()) {
        return std::unexpected(momentum_found.error());
      }
      if (const std::expected<void, ViscosityFailure> solved = ApplyInnerSolve(); !solved.has_value()) {
        return std::unexpected(solved.error());
      }
      if (const std::expected<void, ViscosityFailure> measured = Check(
              pressure::ComputeVolumeError(
                  run_.equations,
                  arrays.pressure_candidate,
                  run_.blobs.pressure,
                  arrays.candidate_velocity,
                  FindCoupledVelocities(),
                  pressure::GivenTerms::kIncluded,
                  arrays.imbalance,
                  run_.blobs.volume_error
              )
          );
          !measured.has_value()) {
        return std::unexpected(measured.error());
      }
      const std::expected<pressure::FlowImbalanceReport, pressure::PressureFailure> checked =
          pressure::CheckFlowImbalance(
              run_.equations,
              arrays.pressure_candidate,
              run_.blobs.pressure,
              arrays.candidate_velocity,
              FindCoupledVelocities(),
              run_.settings.pressure_acceptance,
              run_.pressure_buffers
          );
      // The one read of the record for this outer iteration: the counts, and the failure the processor found, which
      // comes before whatever the check made of what it read.
      InnerSolveControl control;
      const std::expected<void, ViscosityFailure> read = launches_.ReadControl(control);
      if (!read.has_value()) {
        return std::unexpected(read.error());
      }
      if (control.is_failed != 0) {
        return std::unexpected(control.status.failure);
      }
      if (checked.has_value()) {
        return JointResult{
            .flow_imbalance = *checked,
            .pressure_iteration_count = outer_iteration,
            .velocity_solve_count = control.velocity_solve_count,
            .velocity_iteration_count = control.velocity_iteration_count,
            .largest_momentum_error = control.largest_momentum_error,
        };
      }
      const bool is_not_yet = checked.error().error == pressure::PressureError::kNotConverged;
      if (!is_not_yet || outer_iteration == run_.settings.max_pressure_iterations) {
        return std::unexpected(ToViscosityFailure(checked.error()));
      }
      // Step 7: the correction.
      if (const std::expected<void, ViscosityFailure> corrected = ApplyPressureCorrection(kept_count);
          !corrected.has_value()) {
        return std::unexpected(corrected.error());
      }
    }
  }

 private:
  // The failure of a launch that did not start (the status), with the record's preferred; none for kDone.
  std::expected<void, ViscosityFailure> CheckStatus(RunOnCallStatus status) {
    if (status == RunOnCallStatus::kDone) {
      return {};
    }
    return std::unexpected(ComputeEarlierFailure(ToViscosityFailure(ToBufferError(status), 0)));
  }

  Launches& launches_;
  const JointSolveRun& run_;
  Counts counts_;
  int started_solve_count_ = 0;
};

}  // namespace joint_loop_detail

// Steps 3 to 7 of the joint solve over `run`, with `launches` for the launches and the reads of the control record:
// writes the record's start, the diagonals and the base momentum, then the outer loop. Gives the report of the accepted
// check with the solve counts of the record, or the failure.
//
// Requires: BuildRatePoints succeeded for the call's inputs and the checks of the joint solve passed (the arrays are
//   bound to one grid and all on the processor the launcher runs on); the call has no sealed gas blob, no blocking
//   material face, no free solid push, no near material face and no free solid.
// Fails: the failure of the first launch that did not start, of a piece of pressure, of the inner solve (as
//   SolveVelocity), kCancelled when the flag is set before an inner solve, kPressureSolveDidNotConverge, and the
//   failures of the check of the flow imbalance; a failure the processor found before the caller's wins. Every array
//   holds unspecified values after a failure.
template <JointLaunches Launches>
std::expected<JointResult, ViscosityFailure> ApplyJointSolveLoop(Launches& launches, const JointSolveRun& run) {
  joint_loop_detail::Runner<Launches> runner(launches, run);
  const InnerSolveControl start_control = {};
  if (const std::expected<void, ViscosityFailure> written = launches.WriteControl(start_control);
      !written.has_value()) {
    return std::unexpected(written.error());
  }
  if (const std::expected<void, ViscosityFailure> diagonals = runner.ApplyDiagonals(); !diagonals.has_value()) {
    return std::unexpected(diagonals.error());
  }
  if (const std::expected<void, ViscosityFailure> base = runner.ApplyBaseMomentum(); !base.has_value()) {
    return std::unexpected(base.error());
  }
  return runner.RunOuterLoop();
}

// The replay of the launch loop on CPU buffers, for the tests: `control` is a control record in CPU memory that the
// replay's launcher reads and writes, and `run_steps` runs ApplyJointSolveLoop with the test's launcher (which runs
// every thread of each launch in a chosen order). Nothing else of the call differs from the CPU solve.
struct JointLoopReplay {
  InnerSolveControl* control = nullptr;
  std::function<std::expected<JointResult, ViscosityFailure>(const JointSolveRun&)> run_steps;
};

// The private form of SolveViscosityAndPressure for the tests: the solve of the CPU buffers with steps 3 to 7 run by
// `replay` instead of by the CPU's own code, and the callbacks of SolveViscosityAndPressureReportingSolves (either may
// be empty). The result is the same as the public call's when the launch loop is a faithful copy of the CPU's.
std::expected<ViscosityResult, ViscosityFailure> SolveViscosityAndPressureThroughLoop(
    const ViscosityInputs& inputs,
    const ViscositySettings& settings,
    const std::atomic<bool>* cancel_requested,
    ViscosityBuffers& buffers,
    pressure::SolvedArrays& outputs,
    ViscousCouplingArrays extra,
    const OnInnerSolveStarting& on_inner_solve_starting,
    const OnInnerSolveFinished& on_inner_solve_finished,
    const JointLoopReplay& replay
);

// Gives the joint state over the arrays of `buffers`, for the equations `equations`: the inner solve's state
// (the buffers' momentum solved into the buffers' candidate velocity), the arrays of the joint steps and `control`.
// Allocates nothing. Requires: the rate points of `buffers` were built and the work arrays bound to their grid.
JointState BuildJointState(
    ViscosityBuffers& buffers,
    const pressure::PressureEquations& equations,
    const VelocitySolveSettings& settings,
    InnerSolveControl* control
);

}  // namespace fluidity::viscosity
