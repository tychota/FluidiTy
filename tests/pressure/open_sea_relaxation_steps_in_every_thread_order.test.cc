// Functional test: the per-face step of the open-sea relaxation, run as the GPU runs it, gives what the CPU gives.
//
// The GPU half of ApplyOpenSeaRelaxation is a thin loop over one function (pressure/open_sea_relaxation_steps.h): the
// relaxation of one face place, which reads and writes only that place, and the first failure is the smallest failure
// key. This test replays that loop on the CPU, thread by thread, in launch order and in reverse, with the GPU's own
// number of threads and with fewer threads that each take several items. It compares what the replay writes and the
// failure it finds with what ApplyOpenSeaRelaxation gives on the CPU for the same scene, for every scene of
// pressure/testing/open_sea_relaxation_scenes.h, and for each scene again with a face that is not finite in each zone.
// A bit-for-bit comparison of the velocity of every face place of every block is the field words of the result.
//
// After a failed relaxation launch the replay also runs the launch that reads the failure
// (FindRelaxationFailureIfKeyMatches) and takes the failure from the one thread that holds the smallest key. The replay
// builds its own call, with zones worked out from the settings, so a wrong set-up of the zones in
// ApplyOpenSeaRelaxation shows here; the indexing is the shared step that the CPU function also runs, so a GPU half
// that drops or wrongly indexes its own copy of a pointer does not show here; only the GPU test checks that.
//
// Which wrong GPU half each test rejects: a thread that relaxes a face other than its own, or a face relaxed twice,
// gives other words in one of the orders; a failure that is the first to finish instead of the smallest key gives
// another failure in the reverse order; a key that does not order by face place gives another face; a write launch
// that matches the wrong key gives no failure, another one, or two writers. A key that no item holds gives
// kInternalFault with no writer (the private form of that fault, which the GPU half also gives).

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/base/testing/base_support.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/testing/thread_replay.h"
#include "fluidity/pressure/open_sea.h"
#include "fluidity/pressure/open_sea_relaxation_steps.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_status_record.h"
#include "fluidity/pressure/testing/open_sea_relaxation_scenes.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

// The threads of a replay: the GPU's own number (0), and 7, so that each thread takes several items.
constexpr std::size_t kSmallThreadCount = 7;

// What one relaxation gave: the failure, or the bits of the velocity of every face place.
struct RelaxationResult {
  std::optional<PressureFailure> failure;
  std::vector<std::uint64_t> words;
};

void WriteVelocity(RelaxationScene& scene, const std::vector<double>& velocity) {
  ASSERT_TRUE(grid::WriteValues<double>(velocity, &scene.velocity).has_value());
}

// The outcome of ApplyOpenSeaRelaxation on `scene`, whose velocity is the start given.
RelaxationResult ApplyOnCpu(RelaxationScene& scene, const std::vector<double>& velocity) {
  WriteVelocity(scene, velocity);
  const std::expected<void, PressureFailure> result = ApplyOpenSeaRelaxation(
      scene.open_sea,
      scene.test_grid.grid,
      scene.blocks,
      scene.step_end_time,
      scene.step_duration,
      scene.velocity
  );
  if (!result.has_value()) {
    return {.failure = result.error(), .words = {}};
  }
  const std::expected<std::vector<double>, PressureFailure> read = ReadFaceVelocity(scene);
  EXPECT_TRUE(read.has_value());
  return {.failure = std::nullopt, .words = read.has_value() ? ToBits(*read) : std::vector<std::uint64_t>{}};
}

std::size_t ComputeItemCount(const OpenSeaRelaxationCall& call) {
  return std::size_t{call.blocks.block_count} * grid::kFacePlacesPerBlock;
}

// What the launch that reads the failure left in the record, and how many threads wrote to it.
struct FailureRead {
  PressureFailure failure_in_record;
  std::size_t writer_count = 0;
};

// Reads the failure with the smallest key `first_key` as the GPU half does: one launch over the items, in which the
// thread that holds the key writes its failure. A key that is held gives one writer; a key that no thread holds gives
// no writer and leaves kInternalFault, as the GPU half does.
FailureRead ReadFailureInReplay(const OpenSeaRelaxationCall& call, grid::ReplayLaunch launch, std::uint64_t first_key) {
  PressureFailure failure_in_record = {.error = PressureError::kInternalFault};
  std::size_t writer_count = 0;
  grid::ApplyEveryThreadOfLaunch(ComputeItemCount(call), launch, [&](std::size_t item) {
    const PressureFailure failure = FindRelaxationFailureIfKeyMatches(call, item, first_key);
    if (failure.error != PressureError::kNone) {
      failure_in_record = failure;
      ++writer_count;
    }
    return true;
  });
  return {.failure_in_record = failure_in_record, .writer_count = writer_count};
}

// Runs the relaxation launch over every thread of `launch`, as the GPU half does, then reads the outcome. The scene's
// velocity is set to the start first.
RelaxationResult ApplyInReplay(RelaxationScene& scene, const std::vector<double>& velocity, grid::ReplayLaunch launch) {
  WriteVelocity(scene, velocity);
  const OpenSeaRelaxationCall call = BuildReplayCall(scene);
  std::uint64_t first_key = kNoFailureKey;
  grid::ApplyEveryThreadOfLaunch(ComputeItemCount(call), launch, [&](std::size_t item) {
    const PressureFailure failure = ApplyRelaxationAt(call, item);
    if (failure.error != PressureError::kNone) {
      first_key = std::min(first_key, ComputeRelaxationFailureKey(call, item));
    }
    return true;
  });
  if (first_key != kNoFailureKey) {
    const FailureRead read_failure = ReadFailureInReplay(call, launch, first_key);
    EXPECT_EQ(read_failure.writer_count, 1U);
    return {.failure = read_failure.failure_in_record, .words = {}};
  }
  const std::expected<std::vector<double>, PressureFailure> read = ReadFaceVelocity(scene);
  EXPECT_TRUE(read.has_value());
  return {.failure = std::nullopt, .words = read.has_value() ? ToBits(*read) : std::vector<std::uint64_t>{}};
}

// Checks that the replay of `launch` equals `expected`: the failure by its field words, or the velocity bits.
void CheckReplayEqualsCpu(
    const std::string& label,
    RelaxationScene& scene,
    const std::vector<double>& velocity,
    const RelaxationResult& expected,
    grid::ReplayLaunch launch
) {
  const RelaxationResult replayed = ApplyInReplay(scene, velocity, launch);
  const std::string where = label + (launch.order == grid::LaunchOrder::kForward ? ", forward" : ", reverse") + ", "
      + std::to_string(launch.thread_count) + " threads";
  ASSERT_EQ(replayed.failure.has_value(), expected.failure.has_value()) << where;
  if (replayed.failure.has_value() && expected.failure.has_value()) {
    EXPECT_EQ(ToFieldWords(*replayed.failure), ToFieldWords(*expected.failure)) << where;
    return;
  }
  EXPECT_TRUE(replayed.words == expected.words) << where;
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(OpenSeaRelaxationSteps, InEveryThreadOrder_MatchTheCpu) {
  for (const RelaxationCase& relaxation_case : BuildRelaxationCases()) {
    std::expected<RelaxationScene, PressureFailure> cpu_scene = BuildRelaxationScene(RunOn::kCpu, relaxation_case);
    std::expected<RelaxationScene, PressureFailure> replay_scene = BuildRelaxationScene(RunOn::kCpu, relaxation_case);
    ASSERT_TRUE(cpu_scene.has_value()) << relaxation_case.name;
    ASSERT_TRUE(replay_scene.has_value()) << relaxation_case.name;
    const std::vector<double> start = cpu_scene->starting_velocity;
    const RelaxationResult expected = ApplyOnCpu(*cpu_scene, start);
    ASSERT_FALSE(expected.failure.has_value()) << relaxation_case.name;
    // The scene must move something, or every replay that relaxes nothing would pass.
    ASSERT_FALSE(expected.words == ToBits(start)) << relaxation_case.name;
    for (const grid::LaunchOrder order : grid::kLaunchOrders) {
      for (const std::size_t thread_count : {std::size_t{0}, kSmallThreadCount}) {
        CheckReplayEqualsCpu(
            relaxation_case.name,
            *replay_scene,
            start,
            expected,
            {.order = order, .thread_count = thread_count}
        );
      }
    }
  }
}

// The places whose velocity the relaxation changes, in ascending order, from the reference.
std::vector<std::size_t> FindMovedPlaces(const RelaxationScene& scene) {
  const std::vector<double> reference = ComputeReferenceVelocity(scene);
  std::vector<std::size_t> moved;
  for (std::size_t place = 0; place < reference.size(); ++place) {
    if (reference[place] != scene.starting_velocity[place]) {
      moved.push_back(place);
    }
  }
  return moved;
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(OpenSeaRelaxationSteps, TwoFacesNotFinite_ReportTheLowerPlaceInEveryThreadOrder) {
  for (const RelaxationCase& relaxation_case : BuildRelaxationCases()) {
    std::expected<RelaxationScene, PressureFailure> cpu_scene = BuildRelaxationScene(RunOn::kCpu, relaxation_case);
    std::expected<RelaxationScene, PressureFailure> replay_scene = BuildRelaxationScene(RunOn::kCpu, relaxation_case);
    ASSERT_TRUE(cpu_scene.has_value()) << relaxation_case.name;
    ASSERT_TRUE(replay_scene.has_value()) << relaxation_case.name;
    const std::vector<std::size_t> moved = FindMovedPlaces(*cpu_scene);
    ASSERT_GT(moved.size(), 2U) << relaxation_case.name;
    // The lowest and the highest face of the zones fail, and so does one in the middle that is not finite either way.
    std::vector<double> start = cpu_scene->starting_velocity;
    start[moved.front()] = std::numeric_limits<double>::quiet_NaN();
    start[moved[moved.size() / 2]] = std::numeric_limits<double>::infinity();
    start[moved.back()] = -std::numeric_limits<double>::infinity();
    const RelaxationResult expected = ApplyOnCpu(*cpu_scene, start);
    ASSERT_TRUE(expected.failure.has_value()) << relaxation_case.name;
    EXPECT_EQ(expected.failure->error, PressureError::kNotFinite) << relaxation_case.name;
    EXPECT_EQ(expected.failure->face_piece_index.value, moved.front()) << relaxation_case.name;
    for (const grid::LaunchOrder order : grid::kLaunchOrders) {
      for (const std::size_t thread_count : {std::size_t{0}, kSmallThreadCount}) {
        CheckReplayEqualsCpu(
            relaxation_case.name,
            *replay_scene,
            start,
            expected,
            {.order = order, .thread_count = thread_count}
        );
      }
    }
  }
}

// A key that no item holds is a state no input produces: the launch that reads the failure has no writer and the record
// keeps kInternalFault, in every thread order.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(OpenSeaRelaxationSteps, KeyNoItemHolds_GivesInternalFaultWithNoWriter) {
  const std::vector<RelaxationCase> cases = BuildRelaxationCases();
  ASSERT_FALSE(cases.empty());
  std::expected<RelaxationScene, PressureFailure> scene = BuildRelaxationScene(RunOn::kCpu, cases.front());
  ASSERT_TRUE(scene.has_value());
  const OpenSeaRelaxationCall call = BuildReplayCall(*scene);
  const std::uint64_t key_past_the_last_item = ComputeRelaxationFailureKey(call, ComputeItemCount(call));
  for (const grid::LaunchOrder order : grid::kLaunchOrders) {
    for (const std::size_t thread_count : {std::size_t{0}, kSmallThreadCount}) {
      const FailureRead read_failure =
          ReadFailureInReplay(call, {.order = order, .thread_count = thread_count}, key_past_the_last_item);
      EXPECT_EQ(read_failure.writer_count, 0U);
      EXPECT_EQ(read_failure.failure_in_record.error, PressureError::kInternalFault);
    }
  }
}

}  // namespace
}  // namespace fluidity::pressure
