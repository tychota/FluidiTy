// Functional test: the joint solve of the GPU, run as the GPU runs it, gives what the CPU joint solve gives.
//
// The GPU joint solve is the loop of viscosity/solve_viscosity_and_pressure_loop.h (ApplyJointSolveLoop) over a
// launcher: the inner solve's stages (viscosity/velocity_solve_device_steps.h) and the joint stages
// (viscosity/solve_viscosity_and_pressure_steps.h), each a thin loop over a per-thread step. This test runs that loop
// on the CPU with a launcher that runs every thread of each launch in launch order and in reverse, with the GPU's own
// number of threads and with 7 threads that each take several items, through
// SolveViscosityAndPressureThroughLoop, and compares the pressure and velocity words, the report and the counts
// bit for bit with the CPU joint solve, and the order of the callbacks and the cancel (the flag is read before each
// inner solve) with the CPU's.
//
// The replay shares the steps with the GPU, so a GPU half that drops or wrongly indexes its own copy of a pointer does
// not show here: only the GPU test checks that. What shows here: a joint step that reads a value another thread of its
// launch writes, a dot product that is not block partials then the fixed tree, a different order of the launches of an
// outer iteration, a gate that lets a launch after the accepted solve or the failure change a value, and a host loop
// that reads the control record at another time than the CPU reads its flags.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/run_on_call.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/testing/thread_replay.h"
#include "fluidity/pressure/pressure_solve.h"
#include "fluidity/viscosity/solve_viscosity_and_pressure.h"
#include "fluidity/viscosity/solve_viscosity_and_pressure_loop.h"
#include "fluidity/viscosity/solve_viscosity_and_pressure_steps.h"
#include "fluidity/viscosity/testing/rate_point_fixture.h"
#include "fluidity/viscosity/testing/viscosity_scenes.h"
#include "fluidity/viscosity/velocity_solve_device_steps.h"
#include "fluidity/viscosity/viscosity_error.h"
#include "fluidity/viscosity/viscosity_status_record.h"

namespace fluidity::viscosity {
namespace {

// NOLINTBEGIN(readability-function-cognitive-complexity): a test expands one branch for each EXPECT_ macro.

using testing::BuildRatePointFixture;
using testing::HeldSolvedArrays;
using testing::RatePointFixture;

// The threads of a replay: the GPU's own number (0), and 7, so that each thread takes several items.
constexpr std::size_t kSmallThreadCount = 7;

// The launcher of ApplyJointSolveLoop that runs every thread of a launch on the CPU, in the order of `launch`, over a
// control record in CPU memory.
class ReplayJointLaunches {
 public:
  ReplayJointLaunches(const JointState& state, grid::ReplayLaunch launch) : device_(state), launch_(launch) {
  }

  [[nodiscard]] RunOnCallStatus
  Launch(InnerSolveStage stage, const InnerStageArgs& args, std::uint32_t thread_count) const {
    grid::ApplyEveryThreadOfLaunch(thread_count, launch_, [&](std::size_t item) {
      OfferKey(ApplyInnerStageAt(device_.inner, stage, args, static_cast<std::uint32_t>(item)));
      return true;
    });
    return RunOnCallStatus::kDone;
  }

  [[nodiscard]] RunOnCallStatus
  LaunchJoint(JointStage stage, const JointStageArgs& args, std::uint32_t thread_count) const {
    grid::ApplyEveryThreadOfLaunch(thread_count, launch_, [&](std::size_t item) {
      OfferKey(ApplyJointStageAt(device_, stage, args, static_cast<std::uint32_t>(item)));
      return true;
    });
    return RunOnCallStatus::kDone;
  }

  [[nodiscard]] std::expected<void, ViscosityFailure> WriteControl(const InnerSolveControl& start_control) const {
    *device_.inner.control = start_control;
    return {};
  }

  [[nodiscard]] std::expected<void, ViscosityFailure> ReadControl(InnerSolveControl& control) const {
    control = *device_.inner.control;
    return {};
  }

 private:
  void OfferKey(std::uint64_t failure_key) const {
    if (failure_key != kNoFailureKey) {
      InnerSolveControl* control = device_.inner.control;
      control->status.failure_key = std::min(control->status.failure_key, failure_key);
    }
  }

  const JointState& device_;
  grid::ReplayLaunch launch_;
};

struct JointRun {
  std::unique_ptr<RatePointFixture> fixture;
  std::unique_ptr<HeldSolvedArrays> solved;
};

// The channel of 2 x 2 x 4 cells between the fixed base and the plate that moves at 1 m/s.
std::unique_ptr<JointRun> BuildChannelRun() {
  auto run = std::make_unique<JointRun>();
  run->fixture = BuildRatePointFixture(
      testing::ShearChannelSettings{
          .n = 4,
          .top_speed = 1.0,
          .profile = [](double height) {
            return height;
          },
      }
  );
  if (run->fixture == nullptr) {
    ADD_FAILURE() << "the scene did not build";
    return nullptr;
  }
  run->solved = testing::BuildHeldSolvedArrays(run->fixture->staggered_grid());
  if (run->solved == nullptr) {
    ADD_FAILURE() << "the solved arrays did not build";
    return nullptr;
  }
  return run;
}

// What a call gave: its result or failure, the output arrays' words, the mark and the callbacks it made.
struct CallResult {
  std::expected<ViscosityResult, ViscosityFailure> result = std::unexpected(ViscosityFailure{});
  std::vector<std::uint64_t> pressure_words;
  std::vector<std::uint64_t> velocity_words;
  std::uint64_t step_try = 0;
  std::vector<std::string> callbacks;
};

// When a call ends: the number of finished inner solves after which the cancel flag is set (0 never).
struct Cancel {
  int after_finished_solve = 0;
};
constexpr Cancel kNoCancel = {.after_finished_solve = 0};
constexpr Cancel kCancelAfterFirstSolve = {.after_finished_solve = 1};

CallResult BuildCallResult(JointRun& run, std::expected<ViscosityResult, ViscosityFailure> result) {
  CallResult call;
  call.result = std::move(result);
  const pressure::SolvedArrays& outputs = run.solved->arrays;
  const std::size_t cell_places = std::size_t{outputs.pressure->block_count()} * grid::kCellPlacesPerBlock;
  const std::size_t face_places =
      std::size_t{outputs.velocity_after_pressure->block_count()} * grid::kFacePlacesPerBlock;
  for (std::size_t place = 0; place < cell_places; ++place) {
    call.pressure_words.push_back(std::bit_cast<std::uint64_t>(outputs.pressure->data()[place]));
  }
  for (std::size_t place = 0; place < face_places; ++place) {
    call.velocity_words.push_back(std::bit_cast<std::uint64_t>(outputs.velocity_after_pressure->data()[place]));
  }
  call.step_try = outputs.step_try;
  return call;
}

// The callbacks of a call: they log each start and finish, and set the flag after the finish `cancel` names.
struct Callbacks {
  std::atomic<bool> cancel_requested = false;
  std::vector<std::string> log;
  OnInnerSolveStarting starting;
  OnInnerSolveFinished finished;

  explicit Callbacks(Cancel cancel) {
    starting = [this](int number) {
      log.push_back("start " + std::to_string(number));
    };
    finished = [this, cancel](int count) {
      log.push_back("finish " + std::to_string(count));
      if (count == cancel.after_finished_solve) {
        cancel_requested = true;
      }
    };
  }
};

CallResult SolveOnCpu(JointRun& run, const ViscositySettings& settings, Cancel cancel) {
  const Callbacks callbacks(cancel);
  const ViscousCouplingArrays no_coupling;
  CallResult call = BuildCallResult(
      run,
      SolveViscosityAndPressureReportingSolves(
          run.fixture->ToViscosityInputs(),
          settings,
          &callbacks.cancel_requested,
          run.fixture->buffers(),
          run.solved->arrays,
          no_coupling,
          callbacks.starting,
          callbacks.finished
      )
  );
  call.callbacks = callbacks.log;
  return call;
}

CallResult SolveOnReplay(JointRun& run, const ViscositySettings& settings, Cancel cancel, grid::ReplayLaunch launch) {
  const Callbacks callbacks(cancel);
  InnerSolveControl control;
  const JointLoopReplay replay = {
      .control = &control,
      .run_steps = [launch](const JointSolveRun& joint_run) {
        ReplayJointLaunches launches(joint_run.state, launch);
        return ApplyJointSolveLoop(launches, joint_run);
      },
  };
  const ViscousCouplingArrays no_coupling;
  CallResult call = BuildCallResult(
      run,
      SolveViscosityAndPressureThroughLoop(
          run.fixture->ToViscosityInputs(),
          settings,
          &callbacks.cancel_requested,
          run.fixture->buffers(),
          run.solved->arrays,
          no_coupling,
          callbacks.starting,
          callbacks.finished,
          replay
      )
  );
  call.callbacks = callbacks.log;
  return call;
}

std::array<grid::ReplayLaunch, 4> BuildLaunches() {
  const grid::ReplayLaunch forward_full = {.order = grid::LaunchOrder::kForward, .thread_count = 0};
  const grid::ReplayLaunch reverse_full = {.order = grid::LaunchOrder::kReverse, .thread_count = 0};
  const grid::ReplayLaunch forward_small = {.order = grid::LaunchOrder::kForward, .thread_count = kSmallThreadCount};
  const grid::ReplayLaunch reverse_small = {.order = grid::LaunchOrder::kReverse, .thread_count = kSmallThreadCount};
  return {forward_full, reverse_full, forward_small, reverse_small};
}

void CheckSameCall(const CallResult& replay, const CallResult& cpu, const std::string& what) {
  ASSERT_EQ(replay.result.has_value(), cpu.result.has_value()) << what;
  EXPECT_EQ(replay.callbacks, cpu.callbacks) << what;
  EXPECT_EQ(replay.step_try, cpu.step_try) << what;
  if (!cpu.result.has_value()) {
    EXPECT_EQ(replay.result.error().error, cpu.result.error().error) << what;
    EXPECT_EQ(replay.result.error().face_piece_index.value, cpu.result.error().face_piece_index.value) << what;
    return;
  }
  EXPECT_EQ(replay.pressure_words, cpu.pressure_words) << what;
  EXPECT_EQ(replay.velocity_words, cpu.velocity_words) << what;
  const ViscosityResult& replay_result = *replay.result;
  const ViscosityResult& cpu_result = *cpu.result;
  EXPECT_EQ(replay_result.pressure_iteration_count, cpu_result.pressure_iteration_count) << what;
  EXPECT_EQ(replay_result.velocity_solve_count, cpu_result.velocity_solve_count) << what;
  EXPECT_EQ(replay_result.velocity_iteration_count, cpu_result.velocity_iteration_count) << what;
  EXPECT_EQ(
      std::bit_cast<std::uint64_t>(replay_result.largest_momentum_error),
      std::bit_cast<std::uint64_t>(cpu_result.largest_momentum_error)
  ) << what;
  EXPECT_EQ(
      std::bit_cast<std::uint64_t>(replay_result.power_lost_to_viscosity),
      std::bit_cast<std::uint64_t>(cpu_result.power_lost_to_viscosity)
  ) << what;
  EXPECT_EQ(
      std::bit_cast<std::uint64_t>(replay_result.flow_imbalance.max_volume_error_rate),
      std::bit_cast<std::uint64_t>(cpu_result.flow_imbalance.max_volume_error_rate)
  ) << what;
}

std::string ToLaunchMessage(grid::ReplayLaunch launch) {
  return "order " + std::to_string(static_cast<int>(launch.order)) + ", threads " + std::to_string(launch.thread_count);
}

TEST(SolveViscosityAndPressureStepsInEveryThreadOrder, Accepted_MatchesTheCpuCall) {
  const std::unique_ptr<JointRun> run = BuildChannelRun();
  ASSERT_NE(run, nullptr);
  const ViscositySettings settings;
  const CallResult cpu = SolveOnCpu(*run, settings, kNoCancel);
  ASSERT_TRUE(cpu.result.has_value());
  EXPECT_GE(cpu.result->velocity_solve_count, 1);
  for (const grid::ReplayLaunch launch : BuildLaunches()) {
    CheckSameCall(SolveOnReplay(*run, settings, kNoCancel, launch), cpu, ToLaunchMessage(launch));
  }
}

TEST(SolveViscosityAndPressureStepsInEveryThreadOrder, CancelAfterTheFirstInnerSolve_IsCancelledBeforeTheNext) {
  const std::unique_ptr<JointRun> run = BuildChannelRun();
  ASSERT_NE(run, nullptr);
  const ViscositySettings settings;
  const CallResult cpu = SolveOnCpu(*run, settings, kCancelAfterFirstSolve);
  ASSERT_FALSE(cpu.result.has_value());
  EXPECT_EQ(cpu.result.error().error, ViscosityError::kCancelled);
  for (const grid::ReplayLaunch launch : BuildLaunches()) {
    CheckSameCall(SolveOnReplay(*run, settings, kCancelAfterFirstSolve, launch), cpu, ToLaunchMessage(launch));
  }
}

TEST(SolveViscosityAndPressureStepsInEveryThreadOrder, InnerSolveWithOneIteration_FailsAsOnTheCpu) {
  const std::unique_ptr<JointRun> run = BuildChannelRun();
  ASSERT_NE(run, nullptr);
  ViscositySettings settings;
  settings.velocity_solve.max_iterations = 1;
  const CallResult cpu = SolveOnCpu(*run, settings, kNoCancel);
  ASSERT_FALSE(cpu.result.has_value());
  EXPECT_EQ(cpu.result.error().error, ViscosityError::kVelocitySolveDidNotConverge);
  for (const grid::ReplayLaunch launch : BuildLaunches()) {
    CheckSameCall(SolveOnReplay(*run, settings, kNoCancel, launch), cpu, ToLaunchMessage(launch));
  }
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::viscosity
