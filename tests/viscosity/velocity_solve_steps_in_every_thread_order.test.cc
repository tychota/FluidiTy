// Functional test: the inner solve of the GPU, run as the GPU runs it, gives what the CPU solve gives.
//
// The GPU half of the inner solve is one thin loop over the per-thread step of viscosity/velocity_solve_device_steps.h,
// started about 23 times for each iteration by viscosity/velocity_solve_loop.h (ApplyInnerSolveLaunches) with no read
// in between. This test runs the same list of launches on the CPU, every thread of each launch in launch order and in
// reverse, with the GPU's own number of threads and with 7 threads that each take several items, over the buffers'
// arrays and a control record in CPU memory, and compares the velocity words, the iteration count and the largest
// momentum error (bit for bit) and the failure (its error and face) with what SolveVelocity gives on the same momentum.
//
// The replay shares the steps with the GPU, so a GPU half that drops or wrongly indexes its own copy of a pointer does
// not show here: only the GPU test checks that. What shows here: a step that reads a value another thread of its launch
// writes, a dot product that is not block partials then the fixed tree, a failure that is the first to finish instead
// of the smallest key, a launch order that is wrong for the data flow, and a gate that lets a launch after the
// accepted solve or the failure change a value.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <memory>
#include <vector>

#include "fluidity/base/run_on_call.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/testing/thread_replay.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/viscosity/testing/rate_point_fixture.h"
#include "fluidity/viscosity/testing/viscosity_scenes.h"
#include "fluidity/viscosity/velocity_solve.h"
#include "fluidity/viscosity/velocity_solve_device_steps.h"
#include "fluidity/viscosity/velocity_solve_loop.h"
#include "fluidity/viscosity/viscosity_buffers.h"
#include "fluidity/viscosity/viscosity_error.h"
#include "fluidity/viscosity/viscosity_status_record.h"

namespace fluidity::viscosity {
namespace {

// NOLINTBEGIN(readability-function-cognitive-complexity): a test expands one branch for each EXPECT_ macro.

using testing::RatePointFixture;

// The threads of a replay: the GPU's own number (0), and 7, so that each thread takes several items.
constexpr std::size_t kSmallThreadCount = 7;

// The launcher of ApplyInnerSolveLaunches that runs every thread of a launch on the CPU, in the order of `launch`.
class ReplayInnerLaunches {
 public:
  ReplayInnerLaunches(const InnerSolveState& state, grid::ReplayLaunch launch) : device_(state), launch_(launch) {
  }

  [[nodiscard]] RunOnCallStatus
  Launch(InnerSolveStage stage, const InnerStageArgs& args, std::uint32_t thread_count) const {
    InnerSolveControl* control = device_.control;
    grid::ApplyEveryThreadOfLaunch(thread_count, launch_, [&](std::size_t item) {
      const std::uint64_t failure_key = ApplyInnerStageAt(device_, stage, args, static_cast<std::uint32_t>(item));
      if (failure_key != kNoFailureKey) {
        control->status.failure_key = std::min(control->status.failure_key, failure_key);
      }
      return true;
    });
    return RunOnCallStatus::kDone;
  }

 private:
  const InnerSolveState& device_;
  grid::ReplayLaunch launch_;
};

// A scene with its momentum: a fixed pseudo-random momentum at every solved face (face inertia above 0), 0 elsewhere.
struct Scene {
  std::unique_ptr<RatePointFixture> fixture;
  std::unique_ptr<pressure::HeldFaceValues<double>> momentum;
  std::unique_ptr<pressure::HeldFaceValues<double>> velocity;
};

std::size_t ComputeFacePlaceCount(const RatePointFixture& fixture) {
  return std::size_t{fixture.staggered_grid().counts().cell_blocks} * grid::kFacePlacesPerBlock;
}

std::unique_ptr<Scene> BuildScene() {
  auto scene = std::make_unique<Scene>();
  scene->fixture = testing::BuildRatePointFixture(
      testing::ShearChannelSettings{
          .n = 4,
          .top_speed = 1.0,
          .profile = [](double height) {
            return height;
          },
      }
  );
  if (scene->fixture == nullptr || !testing::ApplyRatePointsAndWorkArrays(*scene->fixture).has_value()) {
    ADD_FAILURE() << "the scene did not build";
    return nullptr;
  }
  scene->momentum = pressure::BuildHeldFaceValuesOnHeap<double>(scene->fixture->staggered_grid(), 0.0);
  scene->velocity = pressure::BuildHeldFaceValuesOnHeap<double>(scene->fixture->staggered_grid(), 0.0);
  if (scene->momentum == nullptr || scene->velocity == nullptr) {
    ADD_FAILURE() << "the arrays did not build";
    return nullptr;
  }
  for (std::size_t place = 0; place < ComputeFacePlaceCount(*scene->fixture); ++place) {
    if (scene->fixture->buffers().arrays().face_inertia.data()[place] > 0.0) {
      const auto hash = static_cast<std::uint32_t>((place + 1) * 2654435761U);
      scene->momentum->values.data()[place] = ((static_cast<double>(hash % 1000U) / 1000.0) - 0.5) * 20.0;
    }
  }
  return scene;
}

void ApplyZeroVelocity(Scene& scene) {
  for (std::size_t place = 0; place < ComputeFacePlaceCount(*scene.fixture); ++place) {
    scene.velocity->values.data()[place] = 0.0;
  }
}

// What a replay left.
struct ReplayResult {
  InnerSolveControl control;
};

ReplayResult BuildReplayResult(Scene& scene, const VelocitySolveSettings& settings, grid::ReplayLaunch launch) {
  ApplyZeroVelocity(scene);
  ReplayResult result;
  const InnerSolveState state = BuildInnerSolveState(
      scene.fixture->buffers(),
      scene.momentum->values,
      scene.velocity->values,
      settings,
      &result.control
  );
  ReplayInnerLaunches launches(state, launch);
  EXPECT_EQ(ApplyInnerSolveLaunches(launches, state), RunOnCallStatus::kDone);
  return result;
}

std::expected<VelocitySolveReport, ViscosityFailure> SolveOnCpu(Scene& scene, const VelocitySolveSettings& settings) {
  ApplyZeroVelocity(scene);
  return SolveVelocity(
      scene.fixture->buffers(),
      settings,
      scene.momentum->values,
      nullptr,
      nullptr,
      scene.velocity->values,
      nullptr,
      nullptr
  );
}

std::array<grid::ReplayLaunch, 4> BuildLaunches() {
  const grid::ReplayLaunch forward_full = {.order = grid::LaunchOrder::kForward, .thread_count = 0};
  const grid::ReplayLaunch reverse_full = {.order = grid::LaunchOrder::kReverse, .thread_count = 0};
  const grid::ReplayLaunch forward_small = {.order = grid::LaunchOrder::kForward, .thread_count = kSmallThreadCount};
  const grid::ReplayLaunch reverse_small = {.order = grid::LaunchOrder::kReverse, .thread_count = kSmallThreadCount};
  return {forward_full, reverse_full, forward_small, reverse_small};
}

TEST(VelocitySolveStepsInEveryThreadOrder, Accepted_MatchesTheCpuSolve) {
  const std::unique_ptr<Scene> scene = BuildScene();
  ASSERT_NE(scene, nullptr);
  const VelocitySolveSettings settings;
  const std::expected<VelocitySolveReport, ViscosityFailure> cpu = SolveOnCpu(*scene, settings);
  ASSERT_TRUE(cpu.has_value());
  EXPECT_GT(cpu->iteration_count, 0);
  const std::size_t place_count = ComputeFacePlaceCount(*scene->fixture);
  std::vector<double> cpu_velocity(scene->velocity->values.data(), scene->velocity->values.data() + place_count);
  for (const grid::ReplayLaunch launch : BuildLaunches()) {
    const ReplayResult replay = BuildReplayResult(*scene, settings, launch);
    EXPECT_EQ(replay.control.is_failed, 0U);
    EXPECT_EQ(replay.control.is_finished, 1U);
    EXPECT_EQ(replay.control.velocity_iteration_count, cpu->iteration_count);
    EXPECT_EQ(
        std::bit_cast<std::uint64_t>(replay.control.largest_momentum_error),
        std::bit_cast<std::uint64_t>(cpu->largest_momentum_error)
    );
    for (std::size_t place = 0; place < place_count; ++place) {
      ASSERT_EQ(
          std::bit_cast<std::uint64_t>(scene->velocity->values.data()[place]),
          std::bit_cast<std::uint64_t>(cpu_velocity[place])
      ) << "face place "
        << place << ", order " << static_cast<int>(launch.order) << ", threads " << launch.thread_count;
    }
  }
}

TEST(VelocitySolveStepsInEveryThreadOrder, TwoIterationsOfASolveThatNeedsMore_IsDidNotConvergeAsOnTheCpu) {
  const std::unique_ptr<Scene> scene = BuildScene();
  ASSERT_NE(scene, nullptr);
  const VelocitySolveSettings settings = {.max_iterations = 2, .tolerance = 1.0e-10};
  const std::expected<VelocitySolveReport, ViscosityFailure> cpu = SolveOnCpu(*scene, settings);
  ASSERT_FALSE(cpu.has_value());
  EXPECT_EQ(cpu.error().error, ViscosityError::kVelocitySolveDidNotConverge);
  for (const grid::ReplayLaunch launch : BuildLaunches()) {
    const ReplayResult replay = BuildReplayResult(*scene, settings, launch);
    EXPECT_EQ(replay.control.is_failed, 1U);
    EXPECT_EQ(replay.control.status.failure.error, cpu.error().error);
    EXPECT_EQ(replay.control.status.failure.face_piece_index.value, cpu.error().face_piece_index.value);
    EXPECT_EQ(
        std::bit_cast<std::uint64_t>(replay.control.status.failure.magnitude),
        std::bit_cast<std::uint64_t>(cpu.error().magnitude)
    );
  }
}

TEST(VelocitySolveStepsInEveryThreadOrder, MomentumOfNaNAtTwoFaces_IsTheFailureOfTheSmallestKeyAsOnTheCpu) {
  const std::unique_ptr<Scene> scene = BuildScene();
  ASSERT_NE(scene, nullptr);
  std::size_t first_solved = 0;
  std::size_t last_solved = 0;
  bool is_first_found = false;
  for (std::size_t place = 0; place < ComputeFacePlaceCount(*scene->fixture); ++place) {
    if (scene->fixture->buffers().arrays().face_inertia.data()[place] > 0.0) {
      first_solved = is_first_found ? first_solved : place;
      last_solved = place;
      is_first_found = true;
    }
  }
  ASSERT_TRUE(is_first_found);
  scene->momentum->values.data()[first_solved] = std::numeric_limits<double>::quiet_NaN();
  scene->momentum->values.data()[last_solved] = std::numeric_limits<double>::quiet_NaN();
  const VelocitySolveSettings settings;
  const std::expected<VelocitySolveReport, ViscosityFailure> cpu = SolveOnCpu(*scene, settings);
  ASSERT_FALSE(cpu.has_value());
  EXPECT_EQ(cpu.error().error, ViscosityError::kNotFinite);
  for (const grid::ReplayLaunch launch : BuildLaunches()) {
    const ReplayResult replay = BuildReplayResult(*scene, settings, launch);
    EXPECT_EQ(replay.control.is_failed, 1U);
    EXPECT_EQ(replay.control.status.failure.error, cpu.error().error);
    EXPECT_EQ(replay.control.status.failure.face_piece_index.value, cpu.error().face_piece_index.value)
        << "order " << static_cast<int>(launch.order) << ", threads " << launch.thread_count;
  }
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::viscosity
