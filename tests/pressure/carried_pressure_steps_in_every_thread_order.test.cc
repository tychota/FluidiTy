// Functional test: the per-cell step of the carried pressure, run as the GPU runs it, gives what the CPU gives.
//
// The GPU half of ComputeCarriedPressure is a thin loop over one function (pressure/carried_pressure_steps.h): the
// carried pressure of one cell place, which reads the committed arrays and writes only that place, and the first
// failure is the smallest failure key. This test replays that loop on the CPU, thread by thread, in launch order and in
// reverse, with the GPU's own number of threads and with fewer threads that each take several items, and once more with
// the cells in a shuffled order. It compares what the replay writes and the failure it finds with what
// ComputeCarriedPressure gives on the CPU for the same scene, for every scene of
// pressure/testing/carried_pressure_scenes.h. A bit-for-bit comparison of the carried pressure of every cell place of
// every block is the field words of the result.
//
// After a failed carrying launch the replay also runs the launch that reads the failure
// (FindCarriedFailureIfKeyMatches) and takes the failure from the one thread that holds the smallest key. The replay
// builds its own call from the scene's arrays; the indexing is the shared step that the CPU function also runs, so a
// GPU half that drops or wrongly indexes its own copy of a pointer does not show here; only the GPU test checks that.
//
// Which wrong GPU half each test rejects: a thread that carries a cell other than its own, or a cell written twice,
// gives other words in one of the orders; a cell that reads a value another thread has just written (the carried
// pressure instead of the committed one) gives other words in the reverse or the shuffled order; a failure that is the
// first to finish instead of the smallest key gives another failure in the reverse order; a key that does not order by
// cell place gives another cell; a write launch that matches the wrong key gives no failure, another one, or two
// writers. A key that no item holds gives kInternalFault with no writer.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/base/testing/base_support.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/testing/thread_replay.h"
#include "fluidity/pressure/carried_pressure_steps.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_status_record.h"
#include "fluidity/pressure/testing/carried_pressure_scenes.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

// The threads of a replay: the GPU's own number (0), and 7, so that each thread takes several items.
constexpr std::size_t kSmallThreadCount = 7;

// What one carrying gave: the failure, or the bits of the carried pressure of every cell place.
struct CarriedResult {
  std::optional<PressureFailure> failure;
  std::vector<std::uint64_t> words;
};

std::unique_ptr<CarriedScene> BuildCpuScene(const CarriedCase& carried_case) {
  std::expected<std::unique_ptr<CarriedScene>, PressureFailure> scene = BuildCarriedScene(RunOn::kCpu, carried_case);
  EXPECT_TRUE(scene.has_value()) << carried_case.name;
  return scene.has_value() ? std::move(*scene) : nullptr;
}

// The words of the carried pressure of the scene, or none when the read failed.
std::vector<std::uint64_t> ReadWords(const CarriedScene& scene) {
  const std::expected<std::vector<double>, PressureFailure> read = ReadCarriedPressure(scene);
  EXPECT_TRUE(read.has_value());
  return read.has_value() ? ToBits(*read) : std::vector<std::uint64_t>{};
}

// The outcome of ComputeCarriedPressure on `scene`, whose arrays are written from its vectors first.
CarriedResult ApplyOnCpu(CarriedScene& scene) {
  EXPECT_TRUE(WriteCarriedFields(scene).has_value());
  const std::expected<void, PressureFailure> result = ComputeCarriedInScene(scene, scene.blocks);
  if (!result.has_value()) {
    return {.failure = result.error(), .words = {}};
  }
  return {.failure = std::nullopt, .words = ReadWords(scene)};
}

std::size_t ComputeItemCount(const CarriedPressureCall& call) {
  return std::size_t{call.blocks.block_count} * grid::kCellPlacesPerBlock;
}

// What the launch that reads the failure left in the record, and how many threads wrote to it.
struct FailureRead {
  PressureFailure failure_in_record;
  std::size_t writer_count = 0;
};

// Reads the failure with the smallest key `first_key` as the GPU half does: one launch over the items, in which the
// thread that holds the key writes its failure. A key that is held gives one writer; a key that no thread holds gives
// no writer and leaves kInternalFault, as the GPU half does.
FailureRead ReadFailureInReplay(const CarriedPressureCall& call, grid::ReplayLaunch launch, std::uint64_t first_key) {
  PressureFailure failure_in_record = {.error = PressureError::kInternalFault};
  std::size_t writer_count = 0;
  grid::ApplyEveryThreadOfLaunch(ComputeItemCount(call), launch, [&](std::size_t item) {
    const PressureFailure failure = FindCarriedFailureIfKeyMatches(call, item, first_key);
    if (failure.error != PressureError::kNone) {
      failure_in_record = failure;
      ++writer_count;
    }
    return true;
  });
  return {.failure_in_record = failure_in_record, .writer_count = writer_count};
}

// Runs the carrying launch over every thread of `launch`, as the GPU half does, then reads the outcome. The scene's
// arrays are written from its vectors first.
CarriedResult ApplyInReplay(CarriedScene& scene, grid::ReplayLaunch launch) {
  EXPECT_TRUE(WriteCarriedFields(scene).has_value());
  const CarriedPressureCall call = BuildCarriedReplayCall(scene, scene.blocks);
  std::uint64_t first_key = kNoFailureKey;
  grid::ApplyEveryThreadOfLaunch(ComputeItemCount(call), launch, [&](std::size_t item) {
    const PressureFailure failure = ApplyCarriedPressureAt(call, item);
    if (failure.error != PressureError::kNone) {
      first_key = std::min(first_key, ComputeCarriedFailureKey(call, item));
    }
    return true;
  });
  if (first_key != kNoFailureKey) {
    const FailureRead read_failure = ReadFailureInReplay(call, launch, first_key);
    EXPECT_EQ(read_failure.writer_count, 1U);
    return {.failure = read_failure.failure_in_record, .words = {}};
  }
  return {.failure = std::nullopt, .words = ReadWords(scene)};
}

// Runs the items of the carrying one after the other in a shuffled order, with the one seed.
CarriedResult ApplyInShuffledOrder(CarriedScene& scene) {
  EXPECT_TRUE(WriteCarriedFields(scene).has_value());
  const CarriedPressureCall call = BuildCarriedReplayCall(scene, scene.blocks);
  std::vector<std::size_t> items(ComputeItemCount(call));
  for (std::size_t item = 0; item < items.size(); ++item) {
    items[item] = item;
  }
  // The order must be the same in every run, so the generator has a fixed seed.
  // NOLINTNEXTLINE(bugprone-random-generator-seed)
  std::mt19937 generator(20261207);
  std::ranges::shuffle(items, generator);
  std::uint64_t first_key = kNoFailureKey;
  for (const std::size_t item : items) {
    const PressureFailure failure = ApplyCarriedPressureAt(call, item);
    if (failure.error != PressureError::kNone) {
      first_key = std::min(first_key, ComputeCarriedFailureKey(call, item));
    }
  }
  if (first_key != kNoFailureKey) {
    const FailureRead read_failure = ReadFailureInReplay(call, {.order = grid::LaunchOrder::kForward}, first_key);
    EXPECT_EQ(read_failure.writer_count, 1U);
    return {.failure = read_failure.failure_in_record, .words = {}};
  }
  return {.failure = std::nullopt, .words = ReadWords(scene)};
}

// Checks that `replayed` equals `expected`: the failure by its field words, or the carried pressure bits.
void CheckSameOutcome(const std::string& where, const CarriedResult& replayed, const CarriedResult& expected) {
  ASSERT_EQ(replayed.failure.has_value(), expected.failure.has_value()) << where;
  if (replayed.failure.has_value() && expected.failure.has_value()) {
    EXPECT_EQ(ToFieldWords(*replayed.failure), ToFieldWords(*expected.failure)) << where;
    return;
  }
  EXPECT_TRUE(replayed.words == expected.words) << where;
}

std::string ToLaunchName(const std::string& case_name, grid::ReplayLaunch launch) {
  return case_name + (launch.order == grid::LaunchOrder::kForward ? ", forward" : ", reverse") + ", "
      + std::to_string(launch.thread_count) + " threads";
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(CarriedPressureSteps, InEveryThreadOrder_MatchTheCpu) {
  for (const CarriedCase& carried_case : BuildCarriedCases()) {
    std::unique_ptr<CarriedScene> cpu_scene = BuildCpuScene(carried_case);
    std::unique_ptr<CarriedScene> replay_scene = BuildCpuScene(carried_case);
    ASSERT_NE(cpu_scene, nullptr) << carried_case.name;
    ASSERT_NE(replay_scene, nullptr) << carried_case.name;
    const CarriedResult expected = ApplyOnCpu(*cpu_scene);
    ASSERT_FALSE(expected.failure.has_value()) << carried_case.name;
    // The scene must carry something, or every replay that writes nothing would pass.
    ASSERT_FALSE(expected.words.empty()) << carried_case.name;
    ASSERT_TRUE(expected.words != ToBits(std::vector<double>(expected.words.size(), kCarriedStartingPressure)))
        << carried_case.name;
    for (const grid::LaunchOrder order : grid::kLaunchOrders) {
      for (const std::size_t thread_count : {std::size_t{0}, kSmallThreadCount}) {
        const grid::ReplayLaunch launch = {.order = order, .thread_count = thread_count};
        CheckSameOutcome(ToLaunchName(carried_case.name, launch), ApplyInReplay(*replay_scene, launch), expected);
      }
    }
    CheckSameOutcome(carried_case.name + ", shuffled", ApplyInShuffledOrder(*replay_scene), expected);
  }
}

// Three cells fail: the cell of the lowest place is the failure, in every thread order.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(CarriedPressureSteps, ThreeCellsFail_ReportTheLowestPlaceInEveryThreadOrder) {
  for (const CarriedCase& carried_case : BuildCarriedCases()) {
    std::unique_ptr<CarriedScene> cpu_scene = BuildCpuScene(carried_case);
    std::unique_ptr<CarriedScene> replay_scene = BuildCpuScene(carried_case);
    ASSERT_NE(cpu_scene, nullptr) << carried_case.name;
    ASSERT_NE(replay_scene, nullptr) << carried_case.name;
    for (CarriedScene* scene : {cpu_scene.get(), replay_scene.get()}) {
      // The marked cells with the lowest, a middle and the highest place read their own value first.
      std::vector<std::uint32_t> marked_places;
      for (std::uint32_t place = 0; place < scene->has_committed_pressure_values.size(); ++place) {
        const grid::GridTables tables = scene->test_grid.grid.tables(RunOn::kCpu);
        if (scene->has_committed_pressure_values[place] == 1 && tables.cell_states[place] == grid::CellState::kActive) {
          marked_places.push_back(place);
        }
      }
      ASSERT_GT(marked_places.size(), 3U) << carried_case.name;
      scene->committed_pressure_values[marked_places[marked_places.size() / 2]] =
          std::numeric_limits<double>::infinity();
      scene->has_committed_pressure_values[marked_places.back()] = 2;
      scene->committed_pressure_values[marked_places[1]] = std::numeric_limits<double>::quiet_NaN();
    }
    const CarriedResult expected = ApplyOnCpu(*cpu_scene);
    ASSERT_TRUE(expected.failure.has_value()) << carried_case.name;
    EXPECT_EQ(expected.failure->error, PressureError::kBadInput) << carried_case.name;
    for (const grid::LaunchOrder order : grid::kLaunchOrders) {
      for (const std::size_t thread_count : {std::size_t{0}, kSmallThreadCount}) {
        const grid::ReplayLaunch launch = {.order = order, .thread_count = thread_count};
        CheckSameOutcome(ToLaunchName(carried_case.name, launch), ApplyInReplay(*replay_scene, launch), expected);
      }
    }
    CheckSameOutcome(carried_case.name + ", shuffled", ApplyInShuffledOrder(*replay_scene), expected);
  }
}

// A key that no item holds is a state no input produces: the launch that reads the failure has no writer and the record
// keeps kInternalFault, in every thread order.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(CarriedPressureSteps, KeyNoItemHolds_GivesInternalFaultWithNoWriter) {
  const std::vector<CarriedCase> cases = BuildCarriedCases();
  ASSERT_FALSE(cases.empty());
  std::unique_ptr<CarriedScene> scene = BuildCpuScene(cases.front());
  ASSERT_NE(scene, nullptr);
  const CarriedPressureCall call = BuildCarriedReplayCall(*scene, scene->blocks);
  const std::uint64_t key_past_the_last_item = ComputeCarriedFailureKey(call, ComputeItemCount(call));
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
