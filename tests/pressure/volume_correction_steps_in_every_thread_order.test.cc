// Functional test: the per-item steps of ComputeVolumeCorrectionRate, run as the GPU runs them, give what the CPU
// gives.
//
// The GPU half of ComputeVolumeCorrectionRate is a chain of launches over the steps of
// pressure/volume_correction_steps.h: the raw rates, the start labels, label passes of two launches each and a device
// flag, the air ends, the sealed keys, the run flags, the run extremes, the brackets, 64 bisections of two launches
// each (the partials of the runs, then the move of each blob's bracket) and the contributions. Between them stand a
// stable order and an exclusive prefix sum, which belong to base and are tested there. This test replays every launch
// on the CPU, thread by thread, in launch order and in reverse, with the GPU's own number of threads and with fewer
// threads that each take several items, and puts the stable order and the prefix sum between the launches with its own
// code (a stable sort of indexes by key, and a running sum). It compares the added volume rate of every cell place, to
// the bit, and the failure of every case of pressure/testing/volume_correction_scenes.h with what
// ComputeVolumeCorrectionRate gives on the CPU.
//
// After a failed launch the replay also runs the launch that reads the failure: one thread decodes the pass and the
// place from the smallest key and rebuilds that item's failure. The replay builds its own call and its own work arrays
// from the scene, so a wrong set-up in ComputeVolumeCorrectionRate shows here only when the CPU half sets up the same
// call as the replay does; the steps are the shared ones that the CPU function also runs, so a GPU half that drops or
// wrongly indexes its own copy of a pointer does not show here; only the GPU test checks that.
//
// Which wrong GPU half each test rejects: a label step that reads a label as final when another thread may still lower
// it gives other blobs in one order; an air end that is dropped when the thread that offers it runs first gives a
// sealed blob where there is none; a failure that is the first to finish instead of the smallest key gives another
// failure in the reverse order. This replay runs the threads one after another, so it cannot see a sum that follows the
// order in which threads arrive (an atomicAdd of the volumes); what it and the GPU test can catch is a sum that is not
// the steps' sum, because the cells of the cases hold unequal rates and another order of the cells gives other bits.

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "fluidity/grid/testing/thread_replay.h"
#include "fluidity/pressure/label_propagation.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_status_record.h"
#include "fluidity/pressure/testing/pressure_scenes.h"
#include "fluidity/pressure/testing/volume_correction_scenes.h"
#include "fluidity/pressure/volume_correction_steps.h"

namespace fluidity::pressure {
namespace {

// The threads of a replay: the GPU's own number (0), and 7, so that each thread takes several items.
constexpr std::size_t kSmallThreadCount = 7;

// What one call gave: the failure, or the bits of the added volume rate of every cell place.
struct CallResult {
  std::optional<PressureFailure> failure;
  std::vector<std::uint64_t> words;
};

// The arrays the replay's work points at, one entry for each cell place (the run flags one more).
struct ReplayArrays {
  std::vector<double> raw_rates;
  std::vector<std::uint32_t> labels;
  std::vector<std::uint32_t> has_air_end;
  std::vector<std::uint64_t> sealed_keys;
  std::vector<std::uint32_t> order;
  std::vector<std::uint32_t> run_indexes;
  std::vector<double> run_partials;
  std::vector<double> run_lowest_rates;
  std::vector<double> run_highest_rates;
  std::vector<double> lower_shifts;
  std::vector<double> upper_shifts;
  std::vector<double> middle_shifts;
};

ReplayArrays BuildReplayArrays(std::size_t cell_place_count) {
  return {
      .raw_rates = std::vector<double>(cell_place_count, 0.0),
      .labels = std::vector<std::uint32_t>(cell_place_count, 0),
      .has_air_end = std::vector<std::uint32_t>(cell_place_count, 0),
      .sealed_keys = std::vector<std::uint64_t>(cell_place_count, 0),
      .order = std::vector<std::uint32_t>(cell_place_count, 0),
      .run_indexes = std::vector<std::uint32_t>(cell_place_count + 1, 0),
      .run_partials = std::vector<double>(cell_place_count, 0.0),
      .run_lowest_rates = std::vector<double>(cell_place_count, 0.0),
      .run_highest_rates = std::vector<double>(cell_place_count, 0.0),
      .lower_shifts = std::vector<double>(cell_place_count, 0.0),
      .upper_shifts = std::vector<double>(cell_place_count, 0.0),
      .middle_shifts = std::vector<double>(cell_place_count, 0.0),
  };
}

VolumeCorrectionWork BuildReplayWork(ReplayArrays& arrays, double* added_volume_rate) {
  return {
      .raw_rates = arrays.raw_rates.data(),
      .labels = arrays.labels.data(),
      .has_air_end = arrays.has_air_end.data(),
      .sealed_keys = arrays.sealed_keys.data(),
      .order = arrays.order.data(),
      .run_indexes = arrays.run_indexes.data(),
      .run_partials = arrays.run_partials.data(),
      .run_lowest_rates = arrays.run_lowest_rates.data(),
      .run_highest_rates = arrays.run_highest_rates.data(),
      .lower_shifts = arrays.lower_shifts.data(),
      .upper_shifts = arrays.upper_shifts.data(),
      .middle_shifts = arrays.middle_shifts.data(),
      .added_volume_rate = added_volume_rate,
  };
}

// The outcome of ComputeVolumeCorrectionRate on `scene`, whose added volume rate is the starting one.
CallResult ComputeOnCpu(VolumeScene& scene) {
  const std::expected<void, PressureFailure> result = ComputeVolumeRatesInScene(scene);
  if (!result.has_value()) {
    return {.failure = result.error(), .words = {}};
  }
  const std::expected<std::vector<double>, PressureFailure> read = ReadAddedRates(scene);
  EXPECT_TRUE(read.has_value());
  std::vector<std::uint64_t> words;
  if (read.has_value()) {
    for (const double rate : *read) {
      words.push_back(std::bit_cast<std::uint64_t>(rate));
    }
  }
  return {.failure = std::nullopt, .words = words};
}

// The failure of the item that the smallest key `failure_key` names, as the launch that reads the failure rebuilds it:
// one thread decodes the pass and the item. A key that no item holds leaves the fault the state starts with.
PressureFailure
ReadFailureInReplay(const VolumeCorrectionCall& call, const VolumeCorrectionWork& work, std::uint64_t failure_key) {
  PressureFailure failure_in_state = {.error = PressureError::kInternalFault};
  const auto pass = static_cast<std::uint32_t>(failure_key >> 56U);
  const auto item = static_cast<std::uint32_t>(failure_key & (kFailureKeyItemLimit - 1));
  PressureFailure failure;
  if (pass == kPassVolumeCells) {
    failure = FindRawRateFailureIfKeyMatches(call, item, failure_key);
  } else if (pass == kPassVolumePieces) {
    failure = FindVolumePieceFailureIfKeyMatches(call, item, failure_key);
  } else if (pass == kPassVolumeContributions) {
    failure = FindContributionFailureIfKeyMatches(call, work, item, failure_key);
  }
  if (failure.error != PressureError::kNone) {
    failure_in_state = failure;
  }
  return failure_in_state;
}

// Runs the chain of launches over every thread of `launch`, as the GPU half does, on a replay scene whose added volume
// rate is the starting one, then reads the outcome.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): one chain of launches, each a loop with one branch.
CallResult ApplyInReplay(VolumeScene& scene, grid::ReplayLaunch launch) {
  const VolumeCorrectionCall call = BuildVolumeCall(scene);
  ReplayArrays arrays = BuildReplayArrays(call.cell_place_count);
  const VolumeCorrectionWork work = BuildReplayWork(arrays, scene.added_volume_rate.data());
  const std::size_t cell_count = call.cell_place_count;
  const std::size_t face_count = call.face_place_count;

  // Pass kPassVolumeCells.
  std::uint64_t first_key = kNoFailureKey;
  grid::ApplyEveryThreadOfLaunch(cell_count, launch, [&](std::size_t item) {
    const std::uint64_t failure_key = ApplyRawRateAt(call, static_cast<std::uint32_t>(item), work.raw_rates);
    first_key = std::min(first_key, failure_key);
    return true;
  });
  if (first_key != kNoFailureKey) {
    return {.failure = ReadFailureInReplay(call, work, first_key), .words = {}};
  }

  // The label passes. The threads run one after another, so the store of a label is the atomic minimum.
  grid::ApplyEveryThreadOfLaunch(cell_count, launch, [&](std::size_t item) {
    WriteStartVolumeLabelAt(call, static_cast<std::uint32_t>(item), work.labels);
    return true;
  });
  const std::uint64_t pass_limit = std::uint64_t{call.cell_place_count} + 2;
  bool is_settled = false;
  for (std::uint64_t pass = 0; pass < pass_limit && !is_settled; ++pass) {
    bool is_changed = false;
    grid::ApplyEveryThreadOfLaunch(face_count, launch, [&](std::size_t item) {
      bool has_lowered = false;
      const auto face_place = static_cast<std::uint32_t>(item);
      const PressureError error = ApplyJoinedVolumeLabelsAt(
          call,
          face_place,
          work.labels,
          PlainLabelLowering{.labels = work.labels},
          &has_lowered
      );
      if (error != PressureError::kNone) {
        first_key = std::min(first_key, ComputeVolumePieceFailureKey(face_place));
      }
      is_changed = is_changed || has_lowered;
      return true;
    });
    grid::ApplyEveryThreadOfLaunch(cell_count, launch, [&](std::size_t item) {
      is_changed = ApplyVolumePointerJumpAt(work.labels, static_cast<std::uint32_t>(item)) || is_changed;
      return true;
    });
    if (first_key != kNoFailureKey) {
      return {.failure = ReadFailureInReplay(call, work, first_key), .words = {}};
    }
    is_settled = !is_changed;
  }
  EXPECT_TRUE(is_settled);

  // The air ends.
  grid::ApplyEveryThreadOfLaunch(cell_count, launch, [&](std::size_t item) {
    work.has_air_end[item] = 0;
    return true;
  });
  grid::ApplyEveryThreadOfLaunch(face_count, launch, [&](std::size_t item) {
    const std::uint32_t blob = FindAirEndBlobAt(call, work.labels, static_cast<std::uint32_t>(item));
    if (blob != kNoVolumeLabel) {
      work.has_air_end[blob] = std::max<std::uint32_t>(work.has_air_end[blob], 1);
    }
    return true;
  });

  // The sealed keys, the stable order of the cells by key and the run flags with their prefix sum.
  grid::ApplyEveryThreadOfLaunch(cell_count, launch, [&](std::size_t item) {
    WriteSealedKeyAt(work.labels, work.has_air_end, static_cast<std::uint32_t>(item), work.sealed_keys);
    return true;
  });
  for (std::uint32_t position = 0; position < call.cell_place_count; ++position) {
    arrays.order[position] = position;
  }
  std::ranges::stable_sort(arrays.order, [&arrays](std::uint32_t first, std::uint32_t second) {
    return arrays.sealed_keys[first] < arrays.sealed_keys[second];
  });
  grid::ApplyEveryThreadOfLaunch(cell_count, launch, [&](std::size_t item) {
    const auto position = static_cast<std::uint32_t>(item);
    work.run_indexes[position] = ComputeIsVolumeRunStartAt(work.sealed_keys, work.order, position) ? 1U : 0U;
    return true;
  });
  std::uint32_t running_sum = 0;
  for (std::size_t position = 0; position <= cell_count; ++position) {
    const std::uint32_t flag = position < cell_count ? work.run_indexes[position] : 0U;
    work.run_indexes[position] = running_sum;
    running_sum += flag;
  }

  // The run extremes and the brackets.
  grid::ApplyEveryThreadOfLaunch(cell_count, launch, [&](std::size_t item) {
    const auto position = static_cast<std::uint32_t>(item);
    if (ComputeIsVolumeRunStartAt(work.sealed_keys, work.order, position)) {
      ApplyRunExtremesAt(call, work, position);
    }
    return true;
  });
  grid::ApplyEveryThreadOfLaunch(cell_count, launch, [&](std::size_t item) {
    ApplyBracketAt(call, work, static_cast<std::uint32_t>(item));
    return true;
  });

  // The 64 bisections.
  for (std::uint32_t bisection = 0; bisection < kBisectionCount; ++bisection) {
    grid::ApplyEveryThreadOfLaunch(cell_count, launch, [&](std::size_t item) {
      WriteRunPartialAt(call, work, static_cast<std::uint32_t>(item));
      return true;
    });
    grid::ApplyEveryThreadOfLaunch(cell_count, launch, [&](std::size_t item) {
      ApplyBisectionStepAt(call, work, static_cast<std::uint32_t>(item));
      return true;
    });
  }

  // Pass kPassVolumeContributions.
  grid::ApplyEveryThreadOfLaunch(cell_count, launch, [&](std::size_t item) {
    first_key = std::min(first_key, ApplyContributionAt(call, work, static_cast<std::uint32_t>(item)));
    return true;
  });
  if (first_key != kNoFailureKey) {
    return {.failure = ReadFailureInReplay(call, work, first_key), .words = {}};
  }
  const std::expected<std::vector<double>, PressureFailure> read = ReadAddedRates(scene);
  EXPECT_TRUE(read.has_value());
  std::vector<std::uint64_t> words;
  if (read.has_value()) {
    for (const double rate : *read) {
      words.push_back(std::bit_cast<std::uint64_t>(rate));
    }
  }
  return {.failure = std::nullopt, .words = words};
}

// Checks that the replay of `launch` equals `expected`: the failure by its field words, or the bits of the rates.
void CheckReplayEqualsCpu(
    const std::string& label,
    const VolumeCase& volume_case,
    const CallResult& expected,
    grid::ReplayLaunch launch
) {
  std::unique_ptr<VolumeScene> replay_scene = BuildVolumeScene(volume_case);
  ASSERT_NE(replay_scene, nullptr) << label;
  const CallResult replayed = ApplyInReplay(*replay_scene, launch);
  const std::string where = label + (launch.order == grid::LaunchOrder::kForward ? ", forward" : ", reverse") + ", "
      + std::to_string(launch.thread_count) + " threads";
  ASSERT_EQ(replayed.failure.has_value(), expected.failure.has_value()) << where;
  if (replayed.failure.has_value() && expected.failure.has_value()) {
    EXPECT_EQ(ToFieldWords(*replayed.failure), ToFieldWords(*expected.failure)) << where;
    return;
  }
  EXPECT_TRUE(replayed.words == expected.words) << where;
}

// The bits of the rates before the call, for the check that a case changes something.
std::vector<std::uint64_t> ToStartingWords(const VolumeScene& scene) {
  std::vector<std::uint64_t> words;
  words.reserve(scene.starting_added_volume_rate.size());
  for (const double rate : scene.starting_added_volume_rate) {
    words.push_back(std::bit_cast<std::uint64_t>(rate));
  }
  return words;
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(VolumeCorrectionSteps, InEveryThreadOrder_MatchTheCpu) {
  for (const VolumeCase& volume_case : BuildVolumeCases()) {
    std::unique_ptr<VolumeScene> cpu_scene = BuildVolumeScene(volume_case);
    ASSERT_NE(cpu_scene, nullptr) << volume_case.name;
    const CallResult expected = ComputeOnCpu(*cpu_scene);
    ASSERT_FALSE(expected.failure.has_value()) << volume_case.name;
    // The case must move something, or every replay that adds nothing would pass.
    ASSERT_FALSE(expected.words == ToStartingWords(*cpu_scene)) << volume_case.name;
    for (const grid::LaunchOrder order : grid::kLaunchOrders) {
      for (const std::size_t thread_count : {std::size_t{0}, kSmallThreadCount}) {
        CheckReplayEqualsCpu(volume_case.name, volume_case, expected, {.order = order, .thread_count = thread_count});
      }
    }
  }
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(VolumeCorrectionSteps, FailingCases_ReportTheCpuFailureInEveryThreadOrder) {
  for (const VolumeCase& volume_case : BuildFailingVolumeCases()) {
    std::unique_ptr<VolumeScene> cpu_scene = BuildVolumeScene(volume_case);
    ASSERT_NE(cpu_scene, nullptr) << volume_case.name;
    const CallResult expected = ComputeOnCpu(*cpu_scene);
    ASSERT_TRUE(expected.failure.has_value()) << volume_case.name;
    for (const grid::LaunchOrder order : grid::kLaunchOrders) {
      for (const std::size_t thread_count : {std::size_t{0}, kSmallThreadCount}) {
        CheckReplayEqualsCpu(volume_case.name, volume_case, expected, {.order = order, .thread_count = thread_count});
      }
    }
  }
}

// A key that no item holds is a state no input produces: the launch that reads the failure finds no error and the
// record keeps kInternalFault.
TEST(VolumeCorrectionSteps, KeyNoItemHolds_GivesInternalFault) {
  const std::vector<VolumeCase> cases = BuildVolumeCases();
  ASSERT_FALSE(cases.empty());
  std::unique_ptr<VolumeScene> scene = BuildVolumeScene(cases.front());
  ASSERT_NE(scene, nullptr);
  const VolumeCorrectionCall call = BuildVolumeCall(*scene);
  ReplayArrays arrays = BuildReplayArrays(call.cell_place_count);
  const VolumeCorrectionWork work = BuildReplayWork(arrays, scene->added_volume_rate.data());
  for (const std::uint64_t failure_key : {
           ToPressureFailureKey(kPassVolumeCells, 0, 0, 1),
           ToPressureFailureKey(kPassVolumePieces, 0, 0, 1),
           ToPressureFailureKey(kPassVolumeContributions, 0, 0, 1),
       }) {
    const PressureFailure failure = ReadFailureInReplay(call, work, failure_key);
    EXPECT_EQ(failure.error, PressureError::kInternalFault);
  }
}

}  // namespace
}  // namespace fluidity::pressure
