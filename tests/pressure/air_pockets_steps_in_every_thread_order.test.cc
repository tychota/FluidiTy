// Functional test: the per-item steps of FindAirPockets, run as the GPU runs them, give what the CPU gives.
//
// The GPU half of FindAirPockets is a chain of launches over the steps of pressure/air_pockets_steps.h: the start
// labels, label passes of two launches each and a device flag, the root flags, the pocket indexes in two launches, the
// class offers, the size levels, the keys, the run flags and partials, the volumes of the pockets, the overlap keys,
// the entry flags and entries, and one thread for the history and the pressures. Between them stand a stable order and
// exclusive prefix sums, which belong to base and are tested there. This test replays every launch on the CPU, thread
// by thread, in launch order and in reverse, with the GPU's own number of threads and with fewer threads that each take
// several items, and puts the stable order and the prefix sums between the launches with its own code (a stable sort of
// indexes by key, and a running sum). It compares the pockets, the pocket of each cell, the history, the step limit and
// the failure of every step of every case of pressure/testing/air_pockets_scenes.h with what FindAirPockets gives on
// the CPU, to the bit.
//
// After a failed launch the replay also runs the launch that reads the failure: one thread decodes the pass and the
// place from the smallest key and rebuilds that item's failure. The replay builds its own call from the arrays of the
// scene, so a wrong set-up in FindAirPockets shows here only when the CPU half sets up the same call as the replay
// does; the steps are the shared ones that the CPU function also runs, so a GPU half that drops or wrongly indexes its
// own copy of a pointer does not show here; only the GPU test checks that. The two stages that are not per-item
// launches, the numbering by prefix sum and the history in one thread, are checked here against the CPU's own numbering
// (ApplyAirPocketIndexes) and sequence.
//
// Which wrong GPU half each test rejects: a label step that reads a label as final when another thread may still lower
// it gives other pockets in one order; an offer that overwrites the class of a pocket instead of keeping the largest
// gives another class in the reverse order; a failure that is the first to finish instead of the smallest key gives
// another failure in the reverse order. This replay runs the threads one after another, so it cannot see a sum that
// follows the order in which threads arrive (an atomicAdd of cell volumes); what it and the GPU test can catch is a
// sum that is not the steps' sum, because the cells of the case UnequalVolumes hold unequal volumes and another order
// of the cells gives other bits (a test requires that of the scenes). A store of a label that is not an atomic
// minimum shows only in a schedule where every thread reads the labels of the start of the launch, which a test
// of the label passes replays on its own (LabelPassesOfEightItems). The label passes of the chain case also need a
// different number of passes in the two orders: a test requires it, so a half that visits the face pieces in an order
// that suits the labels would not show.

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/run_on_call.h"
#include "fluidity/base/tree_sum.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/testing/thread_replay.h"
#include "fluidity/pressure/air_pockets.h"
#include "fluidity/pressure/air_pockets_steps.h"
#include "fluidity/pressure/label_propagation.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_status_record.h"
#include "fluidity/pressure/testing/air_pockets_scenes.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

// The threads of a replay: the GPU's own number (0), and 7, so that each thread takes several items.
constexpr std::size_t kSmallThreadCount = 7;

// A value that no step writes: a replay that leaves an item unwritten shows it.
constexpr std::uint32_t kUnwritten = 0xDEADBEEFU;

// What one step gave in a replay.
struct ReplayResult {
  std::optional<PressureFailure> failure;
  std::vector<std::uint32_t> pocket_of_cell;
  std::vector<AirPocketFields> pocket_fields;  // The pockets of the step.
  GasHistory history;
  double step_limit = 0;  // s.
  std::size_t pass_count = 0;  // The label passes, the last one included.
};

// The class of a rank, as the CPU half names it.
AirPocketClass ToClassOfRank(std::uint32_t class_rank) {
  if (class_rank == kClassRankVented) {
    return AirPocketClass::kVented;
  }
  return class_rank == kClassRankUnknownFrontier ? AirPocketClass::kUnknownFrontier : AirPocketClass::kEnclosed;
}

AirPocket ToPocket(const AirPocketFields& record) {
  return {
      .blob_id = record.blob_id,
      .first_cell_index = {.value = record.first_cell_place},
      .pocket_class = ToClassOfRank(record.class_rank),
      .air_volume = record.air_volume,
      .rest_volume = record.rest_volume,
      .rest_pressure = record.rest_pressure,
      .pressure = record.pressure,
      .pressure_above_atmosphere = record.pressure_above_atmosphere,
      .is_resolved = record.is_resolved != 0,
  };
}

// The exclusive prefix sum of `values`, in place: values[i] becomes the sum of the values before i, and the entry past
// the end the total.
void ApplyExclusivePrefixSum(std::vector<std::uint32_t>& values) {
  std::uint32_t sum = 0;
  for (std::uint32_t& value : values) {
    const std::uint32_t flag = value;
    value = sum;
    sum += flag;
  }
}

// Sets values[i] to i. A loop, because the standard library of Xcode 16.4 has no std::ranges::iota and clang-tidy
// rejects std::iota.
void ApplyAscendingIndexes(std::vector<std::uint32_t>& values) {
  for (std::size_t index = 0; index < values.size(); ++index) {
    values[index] = static_cast<std::uint32_t>(index);
  }
}

// The cell places in ascending key, ties in ascending place: this test's own stable order.
std::vector<std::uint32_t> BuildStableOrderOfKeys(const std::vector<std::uint64_t>& keys) {
  std::vector<std::uint32_t> order(keys.size());
  ApplyAscendingIndexes(order);
  std::ranges::stable_sort(order, [&keys](std::uint32_t first, std::uint32_t second) {
    return keys[first] < keys[second];
  });
  return order;
}

// The failure of the item named by `failure_key`: one thread decodes the pass and the place from the key, as the GPU's
// launch that writes the failure does.
PressureFailure FindFailureOfKey(
    const AirPocketCall& call,
    const std::vector<std::uint32_t>& labels,
    const std::vector<AirPocketFields>& pocket_fields,
    const std::vector<std::uint32_t>* old_pocket_of_cell,
    std::uint32_t old_pocket_count,
    std::uint64_t failure_key
) {
  const auto pass = static_cast<std::uint32_t>(failure_key >> 56U);
  const auto item = static_cast<std::uint32_t>(failure_key & (kFailureKeyItemLimit - 1));
  if (pass == kPassOpenings) {
    return FindOpeningFailureIfKeyMatches(call, item, failure_key);
  }
  if (pass == kPassPocketIndexes) {
    return FindPocketIndexFailureIfKeyMatches(labels.data(), item, failure_key);
  }
  if (pass == kPassAirVolumes) {
    return FindAirVolumeFailureIfKeyMatches(pocket_fields.data(), item, failure_key);
  }
  if (pass == kPassOverlapKeys && old_pocket_of_cell != nullptr) {
    return FindOverlapKeyFailureIfKeyMatches(old_pocket_of_cell->data(), old_pocket_count, item, failure_key);
  }
  return {};
}

// Runs every launch of one step in the replay, as the GPU half does, then reads the outcome.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): one launch after the other, each a short loop.
ReplayResult ApplyStepInReplay(
    const AirScene& scene,
    const ReplayResult* previous,
    std::size_t storage_size,
    grid::ReplayLaunch launch
) {
  const AirPocketCall call = BuildAirPocketCall(scene);
  const std::size_t cell_count = call.cell_place_count;
  const std::size_t face_count = call.face_place_count;
  ReplayResult outcome;
  std::vector<std::uint32_t> labels(cell_count, kUnwritten);
  std::vector<std::uint32_t> pocket_of_cell(cell_count, kUnwritten);
  std::vector<std::uint32_t> prefix_sums(cell_count + 1, kUnwritten);
  const std::vector<std::uint32_t> no_old_pockets;

  // Step 7: the start labels, then passes until a pass lowers no label.
  grid::ApplyEveryThreadOfLaunch(cell_count, launch, [&](std::size_t item) {
    WriteStartLabelAt(call, static_cast<std::uint32_t>(item), labels.data());
    return true;
  });
  for (;;) {
    ++outcome.pass_count;
    bool is_lowered = false;
    std::uint64_t first_key = kNoFailureKey;
    grid::ApplyEveryThreadOfLaunch(face_count, launch, [&](std::size_t item) {
      const auto face_place = static_cast<std::uint32_t>(item);
      if (ApplyJoinedLabelsAt(call, face_place, labels.data(), &is_lowered) != PressureError::kNone) {
        first_key = std::min(first_key, ComputeOpeningFailureKey(face_place));
      }
      return true;
    });
    grid::ApplyEveryThreadOfLaunch(cell_count, launch, [&](std::size_t item) {
      if (ApplyPointerJumpAt(labels.data(), static_cast<std::uint32_t>(item))) {
        is_lowered = true;
      }
      return true;
    });
    if (first_key != kNoFailureKey) {
      outcome.failure = FindFailureOfKey(call, labels, outcome.pocket_fields, nullptr, 0, first_key);
      return outcome;
    }
    if (!is_lowered) {
      break;
    }
    if (outcome.pass_count >= cell_count + 2) {
      outcome.failure = PressureFailure{.error = PressureError::kInternalFault};
      return outcome;
    }
  }

  // Step 8: the root flags, their prefix sum, then the indexes of the roots and of every other cell.
  std::uint64_t first_key = kNoFailureKey;
  grid::ApplyEveryThreadOfLaunch(cell_count, launch, [&](std::size_t item) {
    first_key =
        std::min(first_key, ApplyPocketRootFlagAt(labels.data(), static_cast<std::uint32_t>(item), prefix_sums.data()));
    return true;
  });
  if (first_key != kNoFailureKey) {
    outcome.failure = FindFailureOfKey(call, labels, outcome.pocket_fields, nullptr, 0, first_key);
    return outcome;
  }
  prefix_sums[cell_count] = 0;
  ApplyExclusivePrefixSum(prefix_sums);
  const std::uint32_t pocket_count = prefix_sums[cell_count];
  if (pocket_count > storage_size) {
    outcome.failure = PressureFailure{
        .error = PressureError::kBadInput,
        .magnitude = static_cast<double>(pocket_count),
        .limit = static_cast<double>(storage_size),
    };
    return outcome;
  }
  std::vector<AirPocketFields> pocket_fields(pocket_count);
  grid::ApplyEveryThreadOfLaunch(cell_count, launch, [&](std::size_t item) {
    ApplyRootPocketAt(
        labels.data(),
        static_cast<std::uint32_t>(item),
        prefix_sums.data(),
        pocket_of_cell.data(),
        pocket_fields.data()
    );
    return true;
  });
  grid::ApplyEveryThreadOfLaunch(cell_count, launch, [&](std::size_t item) {
    ApplyOtherPocketAt(labels.data(), static_cast<std::uint32_t>(item), pocket_of_cell.data());
    return true;
  });
  EXPECT_EQ(std::ranges::count(pocket_of_cell, kUnwritten), 0);

  // Step 9: every face piece offers its class rank, and keeps the largest.
  grid::ApplyEveryThreadOfLaunch(face_count, launch, [&](std::size_t item) {
    const auto face_place = static_cast<std::uint32_t>(item);
    const ClassOffer offer = ComputeClassOfferAt(call, pocket_of_cell.data(), face_place);
    if (offer.error != PressureError::kNone) {
      first_key = std::min(first_key, ComputeOpeningFailureKey(face_place));
    } else if (offer.pocket != kNoAirLabel) {
      pocket_fields[offer.pocket].class_rank = std::max(pocket_fields[offer.pocket].class_rank, offer.class_rank);
    }
    return true;
  });
  if (first_key != kNoFailureKey) {
    outcome.failure = FindFailureOfKey(call, labels, pocket_fields, nullptr, 0, first_key);
    return outcome;
  }

  // Step 10: the size levels, the keys and the stable order, the runs, their partials and the volumes of the pockets.
  grid::ApplyEveryThreadOfLaunch(cell_count, launch, [&](std::size_t item) {
    const auto cell_place = static_cast<std::uint32_t>(item);
    const std::uint32_t pocket = pocket_of_cell[cell_place];
    if (pocket != kNoAirLabel) {
      pocket_fields[pocket].smallest_size_level =
          std::min(pocket_fields[pocket].smallest_size_level, ComputeCellSizeLevelAt(call, cell_place));
    }
    return true;
  });
  std::vector<std::uint64_t> keys(cell_count, kNoOverlapKey);
  grid::ApplyEveryThreadOfLaunch(cell_count, launch, [&](std::size_t item) {
    keys[item] = pocket_of_cell[item];
    return true;
  });
  std::vector<std::uint32_t> order = BuildStableOrderOfKeys(keys);
  grid::ApplyEveryThreadOfLaunch(cell_count, launch, [&](std::size_t item) {
    const auto position = static_cast<std::uint32_t>(item);
    prefix_sums[position] = ComputeIsRunStartAt(pocket_of_cell.data(), order.data(), position) ? 1U : 0U;
    return true;
  });
  prefix_sums[cell_count] = 0;
  ApplyExclusivePrefixSum(prefix_sums);
  std::vector<double> run_partials(cell_count, std::numeric_limits<double>::quiet_NaN());
  grid::ApplyEveryThreadOfLaunch(cell_count, launch, [&](std::size_t item) {
    const auto position = static_cast<std::uint32_t>(item);
    if (ComputeIsRunStartAt(pocket_of_cell.data(), order.data(), position)) {
      run_partials[prefix_sums[position]] = ComputeRunPartialAt(call, pocket_of_cell.data(), order.data(), position);
    }
    return true;
  });
  grid::ApplyEveryThreadOfLaunch(pocket_count, launch, [&](std::size_t item) {
    first_key = std::min(
        first_key,
        ApplyAirVolumeOfPocketAt(
            call,
            pocket_of_cell.data(),
            order.data(),
            prefix_sums.data(),
            run_partials.data(),
            scene.settings.min_radius_in_cells,
            static_cast<std::uint32_t>(item),
            pocket_fields.data()
        )
    );
    return true;
  });
  if (first_key != kNoFailureKey) {
    outcome.failure = FindFailureOfKey(call, labels, pocket_fields, nullptr, 0, first_key);
    return outcome;
  }

  // Step 11: the overlap list, from last step's pockets.
  const AirPocketLaw law = {
      .atmosphere_pressure = scene.settings.atmosphere_pressure,
      .heat_ratio = scene.settings.heat_ratio,
      .lightest_density = scene.lightest_density,
      .step_duration = scene.snapshot_arrays.step_duration,
  };
  std::vector<std::uint64_t> entry_keys(cell_count, 0);
  std::vector<double> entry_volumes(cell_count, 0.0);
  std::uint32_t entry_count = 0;
  const std::vector<std::uint32_t>& old_pocket_of_cell =
      previous != nullptr ? previous->pocket_of_cell : no_old_pockets;
  const auto old_pocket_count = static_cast<std::uint32_t>(previous != nullptr ? previous->pocket_fields.size() : 0);
  if (previous != nullptr) {
    grid::ApplyEveryThreadOfLaunch(cell_count, launch, [&](std::size_t item) {
      first_key = std::min(
          first_key,
          ApplyOverlapKeyAt(
              old_pocket_of_cell.data(),
              pocket_of_cell.data(),
              static_cast<std::uint32_t>(item),
              old_pocket_count,
              keys.data()
          )
      );
      return true;
    });
    if (first_key != kNoFailureKey) {
      outcome.failure = FindFailureOfKey(call, labels, pocket_fields, &old_pocket_of_cell, old_pocket_count, first_key);
      return outcome;
    }
    order = BuildStableOrderOfKeys(keys);
    grid::ApplyEveryThreadOfLaunch(cell_count, launch, [&](std::size_t item) {
      const auto position = static_cast<std::uint32_t>(item);
      prefix_sums[position] = ComputeIsOverlapEntryStartAt(keys.data(), order.data(), position) ? 1U : 0U;
      return true;
    });
    prefix_sums[cell_count] = 0;
    ApplyExclusivePrefixSum(prefix_sums);
    entry_count = prefix_sums[cell_count];
    grid::ApplyEveryThreadOfLaunch(cell_count, launch, [&](std::size_t item) {
      const auto position = static_cast<std::uint32_t>(item);
      if (ComputeIsOverlapEntryStartAt(keys.data(), order.data(), position)) {
        ApplyOverlapEntryAt(
            call,
            keys.data(),
            order.data(),
            position,
            prefix_sums[position],
            entry_keys.data(),
            entry_volumes.data()
        );
      }
      return true;
    });
  }

  // Steps 11 and 12: one thread, the history, the pressures and the step limit.
  GasHistory history;
  StepLimit step_limit;
  PressureFailure failure;
  if (previous != nullptr) {
    history.next_blob_id = previous->history.next_blob_id;
    failure = ApplyGasHistory(
        law,
        previous->pocket_fields.data(),
        old_pocket_count,
        entry_keys.data(),
        entry_volumes.data(),
        entry_count,
        pocket_fields.data(),
        &history
    );
  }
  if (failure.error == PressureError::kNone) {
    failure = ApplyPressures(law, pocket_fields.data(), pocket_count, &history, &step_limit);
  }
  if (failure.error == PressureError::kNone) {
    failure = FindStepTooLongFailure(law, step_limit);
  }
  if (failure.error != PressureError::kNone) {
    outcome.failure = failure;
    return outcome;
  }
  outcome.pocket_of_cell = std::move(pocket_of_cell);
  outcome.pocket_fields = std::move(pocket_fields);
  outcome.history = history;
  outcome.step_limit = step_limit.value;
  return outcome;
}

// What FindAirPockets gave on the CPU for one step.
struct CpuResult {
  std::optional<PressureFailure> failure;
  std::vector<std::uint32_t> pocket_of_cell;
  std::vector<AirPocket> pockets;
  BlobHistory history;
  double step_limit = 0;
};

CpuResult ReadCpuResult(const AirScene& scene, const std::expected<AirPockets, PressureFailure>& result) {
  CpuResult outcome;
  if (!result.has_value()) {
    outcome.failure = result.error();
    return outcome;
  }
  const std::size_t cell_place_count =
      std::size_t{scene.test_grid.grid.counts().cell_blocks} * grid::kCellPlacesPerBlock;
  const std::expected<std::vector<std::uint32_t>, PressureFailure> pockets =
      ReadPocketOfCells(*result->pocket_of_cell, cell_place_count);
  EXPECT_TRUE(pockets.has_value());
  if (pockets.has_value()) {
    outcome.pocket_of_cell = *pockets;
  }
  outcome.pockets.reserve(result->pockets.size());
  for (const AirPocket& pocket : result->pockets) {
    outcome.pockets.push_back(pocket);
  }
  outcome.history = result->history;
  outcome.step_limit = result->step_limit;
  return outcome;
}

// Checks that a replay equals what the CPU gave: the failure by its field words, or everything a step returns.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
void CheckReplayEqualsCpu(const std::string& where, const CpuResult& expected, const ReplayResult& replayed) {
  ASSERT_EQ(replayed.failure.has_value(), expected.failure.has_value()) << where;
  if (replayed.failure.has_value() && expected.failure.has_value()) {
    EXPECT_EQ(ToFieldWords(*replayed.failure), ToFieldWords(*expected.failure)) << where;
    return;
  }
  EXPECT_EQ(replayed.pocket_of_cell, expected.pocket_of_cell) << where;
  ASSERT_EQ(replayed.pocket_fields.size(), expected.pockets.size()) << where;
  for (std::size_t pocket = 0; pocket < replayed.pocket_fields.size(); ++pocket) {
    EXPECT_EQ(ToFieldWords(ToPocket(replayed.pocket_fields[pocket])), ToFieldWords(expected.pockets[pocket]))
        << where << ": pocket " << pocket;
  }
  EXPECT_EQ(replayed.history.vented, expected.history.vented) << where;
  EXPECT_EQ(replayed.history.too_small, expected.history.too_small) << where;
  EXPECT_EQ(replayed.history.unmatched, expected.history.unmatched) << where;
  EXPECT_EQ(replayed.history.next_blob_id, expected.history.next_blob_id) << where;
  EXPECT_EQ(replayed.step_limit, expected.step_limit) << where;
}

std::string ToDescriptionOfLaunch(const std::string& name, std::size_t step, const grid::ReplayLaunch& launch) {
  return name + ", step " + std::to_string(step)
      + (launch.order == grid::LaunchOrder::kForward ? ", forward" : ", reverse") + ", "
      + std::to_string(launch.thread_count) + " threads";
}

// Runs every step of `air_case` on the CPU and in the replay of `launch`, each step with the history the step before it
// left, and compares them. Returns the label passes of the first step in the replay.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
std::size_t CheckCaseInReplay(const AirCase& air_case, grid::ReplayLaunch launch) {
  const std::unique_ptr<AirScene> scene = BuildAirCaseScene(air_case);
  EXPECT_NE(scene, nullptr) << air_case.name;
  if (scene == nullptr) {
    return 0;
  }
  std::optional<std::expected<AirPockets, PressureFailure>> committed;
  std::optional<ReplayResult> previous;
  std::size_t first_pass_count = 0;
  for (std::size_t step = 0; step < air_case.steps.size(); ++step) {
    const AirStepSpec& spec = air_case.steps[step];
    ApplyStep(*scene, spec);
    if (spec.has_corrupt_history && step > 0) {
      TryCopies& previous_copies = ToCopiesOfStep(*scene, step - 1);
      EXPECT_TRUE(WritePocketOfCell(previous_copies, ToCellPlace(*scene, {.x = 2, .y = 2, .z = 2}), 1000).has_value());
      if (previous.has_value()) {
        previous->pocket_of_cell[ToCellPlace(*scene, {.x = 2, .y = 2, .z = 2})] = 1000;
      }
    }
    const AirPockets* committed_pockets = committed.has_value() && committed->has_value() ? &**committed : nullptr;
    const std::expected<AirPockets, PressureFailure> result =
        FindInScene(*scene, ToCopiesOfStep(*scene, step), committed_pockets);
    const CpuResult expected = ReadCpuResult(*scene, result);
    const ReplayResult replayed =
        ApplyStepInReplay(*scene, previous.has_value() ? &*previous : nullptr, air_case.pocket_storage_size, launch);
    const std::string where = ToDescriptionOfLaunch(air_case.name, step, launch);
    CheckReplayEqualsCpu(where, expected, replayed);
    if (step == 0) {
      first_pass_count = replayed.pass_count;
    }
    if (!result.has_value()) {
      EXPECT_EQ(step + 1, air_case.steps.size()) << where << ": only the last step of a case may fail";
      break;
    }
    committed = result;
    previous = replayed;
  }
  return first_pass_count;
}

void CheckEveryThreadOrder(const AirCase& air_case) {
  for (const grid::LaunchOrder order : grid::kLaunchOrders) {
    for (const std::size_t thread_count : {std::size_t{0}, kSmallThreadCount}) {
      CheckCaseInReplay(air_case, {.order = order, .thread_count = thread_count});
    }
  }
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(AirPocketSteps, InEveryThreadOrder_MatchTheCpu) {
  const std::vector<AirCase> cases = BuildAirCases();
  ASSERT_FALSE(cases.empty());
  for (const AirCase& air_case : cases) {
    CheckEveryThreadOrder(air_case);
  }
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(AirPocketSteps, FailingCases_ReportTheCpuFailureInEveryThreadOrder) {
  const std::vector<AirCase> cases = BuildFailingAirCases();
  ASSERT_FALSE(cases.empty());
  for (const AirCase& air_case : cases) {
    CheckEveryThreadOrder(air_case);
  }
}

// The cases hold what their flags say: a pocket in several thread blocks of the launch over the cell places, and more
// pockets than one thread block of a launch over the pockets holds, so a numbering or a sum that kept to one thread
// block would show.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(AirPocketSteps, CasesFlaggedForSeveralThreadBlocks_HoldWhatTheyClaim) {
  for (const AirCase& air_case : BuildAirCases()) {
    if (!air_case.has_pocket_in_several_thread_blocks && !air_case.has_many_pockets) {
      continue;
    }
    const std::unique_ptr<AirScene> scene = BuildAirCaseScene(air_case);
    ASSERT_NE(scene, nullptr) << air_case.name;
    ApplyStep(*scene, air_case.steps.front());
    const std::expected<AirPockets, PressureFailure> result = FindInScene(*scene, scene->first_copies);
    ASSERT_TRUE(result.has_value()) << air_case.name;
    const std::size_t cell_place_count =
        std::size_t{scene->test_grid.grid.counts().cell_blocks} * grid::kCellPlacesPerBlock;
    const std::size_t thread_block_size = ComputeLaunchSize(cell_place_count).thread_block_size;
    const std::expected<std::vector<std::uint32_t>, PressureFailure> pockets =
        ReadPocketOfCells(*result->pocket_of_cell, cell_place_count);
    ASSERT_TRUE(pockets.has_value()) << air_case.name;
    std::vector<std::size_t> thread_blocks_of_pocket0;
    for (std::size_t place = 0; place < cell_place_count; ++place) {
      if ((*pockets)[place] == 0) {
        thread_blocks_of_pocket0.push_back(place / thread_block_size);
      }
    }
    if (air_case.has_pocket_in_several_thread_blocks) {
      ASSERT_FALSE(thread_blocks_of_pocket0.empty()) << air_case.name;
      EXPECT_GT(thread_blocks_of_pocket0.back(), thread_blocks_of_pocket0.front()) << air_case.name;
    }
    if (air_case.has_many_pockets) {
      EXPECT_GT(result->pockets.size(), thread_block_size) << air_case.name;
    }
  }
}

// The chain of the label passes: a column of air through the cell blocks of a tall grid is settled in a different
// number of passes when the threads run forward and when they run in reverse, so the pass count depends on the schedule
// while the pockets do not.
TEST(AirPocketSteps, ColumnOfAir_NeedsAnotherNumberOfPassesInReverse) {
  for (const AirCase& air_case : BuildAirCases()) {
    if (air_case.name != "TallColumn") {
      continue;
    }
    const std::size_t forward_passes = CheckCaseInReplay(air_case, {.order = grid::LaunchOrder::kForward});
    const std::size_t reverse_passes = CheckCaseInReplay(air_case, {.order = grid::LaunchOrder::kReverse});
    EXPECT_GT(forward_passes, 1U);
    EXPECT_GT(reverse_passes, 1U);
    EXPECT_NE(forward_passes, reverse_passes);
    return;
  }
  FAIL() << "the case TallColumn is missing";
}

// A label pass in the worst schedule for the store of a label: every thread of the pair launch reads the labels of the
// start of the launch and stores one value for each cell it lowers, and `store_of_cell` picks which stored value stays.
// What `PairStore` does to the values stored to one cell in one launch:
//   kMinimum   the smallest stays: the result of atomicMin, whatever the order of the threads
//   kLargest   the largest lands last: what a plain store can leave, in a schedule where the larger value is the later
enum class PairStore : std::uint8_t {
  kMinimum,
  kLargest,
};

// A lowering that records what a thread would store instead of storing it.
struct RecordingLabelLowering {
  std::vector<std::vector<std::uint32_t>>* stored_values;

  bool operator()(std::uint32_t item, std::uint32_t label) const {
    (*stored_values)[item].push_back(label);
    return true;
  }
};

// The passes that the pairs of `pairs` need to settle `item_count` items, the last (unchanged) pass included, with the
// final labels in `labels`. A pass is the pair launch in `order`, then the jump launch (every thread reads the labels
// of the start of that launch).
std::size_t ComputePassCountOfPairs(
    const std::vector<std::pair<std::uint32_t, std::uint32_t>>& pairs,
    std::uint32_t item_count,
    PairStore pair_store,
    grid::LaunchOrder order,
    std::vector<std::uint32_t>* labels
) {
  labels->assign(item_count, 0);
  ApplyAscendingIndexes(*labels);
  std::size_t pass_count = 0;
  for (;;) {
    ++pass_count;
    bool is_lowered = false;
    const std::vector<std::uint32_t> start_labels = *labels;
    std::vector<std::vector<std::uint32_t>> stored_values(item_count);
    grid::ApplyEveryThreadOfLaunch(pairs.size(), {.order = order}, [&](std::size_t item) {
      const auto [first_item, second_item] = pairs[item];
      ApplySmallestLabel(start_labels.data(), first_item, &second_item, 1, RecordingLabelLowering{&stored_values});
      ApplySmallestLabel(start_labels.data(), second_item, &first_item, 1, RecordingLabelLowering{&stored_values});
      return true;
    });
    for (std::uint32_t item = 0; item < item_count; ++item) {
      const std::vector<std::uint32_t>& values = stored_values[item];
      if (values.empty()) {
        continue;
      }
      const std::uint32_t kept =
          pair_store == PairStore::kMinimum ? *std::ranges::min_element(values) : *std::ranges::max_element(values);
      if (kept != (*labels)[item]) {
        (*labels)[item] = kept;
        is_lowered = true;
      }
    }
    const std::vector<std::uint32_t> labels_before_jump = *labels;
    for (std::uint32_t item = 0; item < item_count; ++item) {
      const std::uint32_t jumped = labels_before_jump[labels_before_jump[item]];
      if (jumped != labels_before_jump[item]) {
        (*labels)[item] = jumped;
        is_lowered = true;
      }
    }
    if (!is_lowered) {
      return pass_count;
    }
    if (pass_count > std::size_t{item_count} * 4) {
      return pass_count;
    }
  }
}

// Eight items joined 0-6, 1-7, 2-5, 3-4, 3-7, 4-5, 5-6: one set, so every label ends 0. When two faces of one cell
// store at once and the larger value lands last, a label rises and the passes take 11 (the limit is n + 2 = 10); with
// an atomic minimum they take 7, in either order of the threads. This is the schedule that the replay of the steps,
// which runs the threads one after another, cannot reach.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(AirPocketSteps, LabelPassesOfEightItems_SettleWithinTheLimitWithAnAtomicMinimum) {
  const std::vector<std::pair<std::uint32_t, std::uint32_t>> pairs =
      {{0, 6}, {1, 7}, {2, 5}, {3, 4}, {3, 7}, {4, 5}, {5, 6}};
  constexpr std::uint32_t kItemCount = 8;
  const std::vector<std::uint32_t> expected_labels(kItemCount, 0U);
  for (const grid::LaunchOrder order : grid::kLaunchOrders) {
    std::vector<std::uint32_t> labels;
    const std::size_t passes = ComputePassCountOfPairs(pairs, kItemCount, PairStore::kMinimum, order, &labels);
    EXPECT_LE(passes, std::size_t{kItemCount} + 2);
    EXPECT_EQ(passes, 7U);
    EXPECT_EQ(labels, expected_labels);
  }
  std::vector<std::uint32_t> labels;
  const std::size_t passes_of_larger_last =
      ComputePassCountOfPairs(pairs, kItemCount, PairStore::kLargest, grid::LaunchOrder::kForward, &labels);
  EXPECT_GT(passes_of_larger_last, std::size_t{kItemCount} + 2);
  EXPECT_EQ(labels, expected_labels);
}

// The openings that fail: two face pieces of kind kOutsidePiece (a grid piece, which the call does not take) in the
// tables of a copy. In every thread order the smallest face place gives the key, FindOpeningFailureIfKeyMatches
// rebuilds its failure (kBadInput at that piece) and the other piece's failure is not written; no label is lowered.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(AirPocketSteps, OutsidePieces_ReportTheSmallestFacePlaceInEveryThreadOrder) {
  const std::unique_ptr<AirScene> scene = BuildAirScene();
  ASSERT_NE(scene, nullptr);
  WriteGeometry(*scene, {{.x_low = 2, .x_high = 4, .y_low = 2, .y_high = 4, .z_low = 2, .z_high = 4}});
  AirPocketCall call = BuildAirPocketCall(*scene);
  std::vector<grid::FacePieceKind> kinds;
  kinds.reserve(call.face_place_count);
  for (std::uint32_t place = 0; place < call.face_place_count; ++place) {
    kinds.push_back(call.tables.face_piece_kinds[place]);
  }
  std::vector<std::uint32_t> broken_places;
  for (std::uint32_t place = 0; place < call.face_place_count && broken_places.size() < 2; ++place) {
    if (kinds[place] == grid::FacePieceKind::kBetweenCells && place > call.face_place_count / 2) {
      broken_places.push_back(place);
    }
  }
  ASSERT_EQ(broken_places.size(), 2U);
  for (const std::uint32_t place : broken_places) {
    kinds[place] = grid::FacePieceKind::kOutsidePiece;
  }
  call.tables.face_piece_kinds = kinds.data();
  for (const grid::LaunchOrder order : grid::kLaunchOrders) {
    for (const std::size_t thread_count : {std::size_t{0}, kSmallThreadCount}) {
      std::vector<std::uint32_t> labels(call.cell_place_count, kUnwritten);
      std::uint64_t first_key = kNoFailureKey;
      bool is_lowered = false;
      grid::ApplyEveryThreadOfLaunch(
          call.face_place_count,
          {.order = order, .thread_count = thread_count},
          [&](std::size_t item) {
            const auto face_place = static_cast<std::uint32_t>(item);
            if (ApplyJoinedLabelsAt(call, face_place, labels.data(), &is_lowered) != PressureError::kNone) {
              first_key = std::min(first_key, ComputeOpeningFailureKey(face_place));
            }
            return true;
          }
      );
      EXPECT_FALSE(is_lowered);
      EXPECT_EQ(first_key, ComputeOpeningFailureKey(broken_places[0]));
      const PressureFailure failure = FindOpeningFailureIfKeyMatches(call, broken_places[0], first_key);
      EXPECT_EQ(failure.error, PressureError::kBadInput);
      EXPECT_EQ(failure.face_piece_index.value, broken_places[0]);
      EXPECT_EQ(FindOpeningFailureIfKeyMatches(call, broken_places[1], first_key).error, PressureError::kNone);
    }
  }
}

// What a sum in another order gives: the cells of every pocket (and of every overlap of a pocket with the pocket of
// the step before) added in descending place instead of the steps' ascending place. The pockets are summed by the
// partials of their cell blocks in ascending block, as the steps do.
struct OrderSensitivity {
  bool has_pocket_volume =
      false;  // Some pocket's volume has other bits when the cells of a block add in descending place.
  bool has_overlap_entry = false;  // Some overlap entry has other bits when its cells add in descending place.
};

// NOLINTNEXTLINE(readability-function-cognitive-complexity): two sums of each kind over the cells, one loop each.
OrderSensitivity ComputeOrderSensitivity(const AirCase& air_case) {
  OrderSensitivity sensitivity;
  const std::unique_ptr<AirScene> scene = BuildAirCaseScene(air_case);
  EXPECT_NE(scene, nullptr);
  if (scene == nullptr) {
    return sensitivity;
  }
  const std::size_t cell_place_count =
      std::size_t{scene->test_grid.grid.counts().cell_blocks} * grid::kCellPlacesPerBlock;
  std::optional<std::expected<AirPockets, PressureFailure>> committed;
  std::vector<std::uint32_t> previous_pocket_of_cell;
  for (std::size_t step = 0; step < air_case.steps.size(); ++step) {
    ApplyStep(*scene, air_case.steps[step]);
    const AirPockets* committed_pockets = committed.has_value() && committed->has_value() ? &**committed : nullptr;
    const std::expected<AirPockets, PressureFailure> result =
        FindInScene(*scene, ToCopiesOfStep(*scene, step), committed_pockets);
    if (!result.has_value()) {
      break;
    }
    const std::expected<std::vector<std::uint32_t>, PressureFailure> pocket_of_cell =
        ReadPocketOfCells(*result->pocket_of_cell, cell_place_count);
    EXPECT_TRUE(pocket_of_cell.has_value());
    if (!pocket_of_cell.has_value()) {
      break;
    }
    const auto* cells = scene->snapshot_arrays.stored->cells.data();
    std::vector<std::map<std::uint32_t, double>> partials_of_pocket(result->pockets.size());
    std::map<std::uint64_t, std::pair<double, double>> sums_of_overlap;  // Ascending and descending place.
    for (std::size_t place = cell_place_count; place-- > 0;) {
      const std::uint32_t pocket = (*pocket_of_cell)[place];
      if (pocket != kNoAirLabel) {
        partials_of_pocket[pocket][ToBlockOfCellPlace(static_cast<std::uint32_t>(place))] += cells[place].air_volume;
      }
    }
    for (std::size_t pocket = 0; pocket < partials_of_pocket.size(); ++pocket) {
      std::vector<double> partials;
      for (const auto& [block, partial] : partials_of_pocket[pocket]) {
        partials.push_back(partial);
      }
      const double other_order_volume = math::TreeSum(partials.data(), partials.size());
      if (std::bit_cast<std::uint64_t>(other_order_volume)
          != std::bit_cast<std::uint64_t>(result->pockets[pocket].air_volume)) {
        sensitivity.has_pocket_volume = true;
      }
    }
    if (step > 0) {
      for (std::size_t place = 0; place < cell_place_count; ++place) {
        const std::uint32_t old_pocket = previous_pocket_of_cell[place];
        const std::uint32_t new_pocket = (*pocket_of_cell)[place];
        if (old_pocket != kNoAirLabel && new_pocket != kNoAirLabel) {
          sums_of_overlap[(std::uint64_t{old_pocket} << 32U) | new_pocket].first += cells[place].air_volume;
        }
      }
      for (std::size_t place = cell_place_count; place-- > 0;) {
        const std::uint32_t old_pocket = previous_pocket_of_cell[place];
        const std::uint32_t new_pocket = (*pocket_of_cell)[place];
        if (old_pocket != kNoAirLabel && new_pocket != kNoAirLabel) {
          sums_of_overlap[(std::uint64_t{old_pocket} << 32U) | new_pocket].second += cells[place].air_volume;
        }
      }
      for (const auto& [key, sums] : sums_of_overlap) {
        if (std::bit_cast<std::uint64_t>(sums.first) != std::bit_cast<std::uint64_t>(sums.second)) {
          sensitivity.has_overlap_entry = true;
        }
      }
    }
    previous_pocket_of_cell = *pocket_of_cell;
    committed = result;
  }
  return sensitivity;
}

// The scenes can tell a sum in the order of the steps from a sum in another order: some case has a pocket volume and
// some case an overlap entry whose bits change with the order of the cells. A GPU half that adds partials or entries
// with atomicAdd (any arrival order) would then differ from the CPU in OnGpu_MatchesCpu.
TEST(AirPocketSteps, UnequalVolumes_ChangeTheBitsWithTheOrderOfTheSum) {
  bool has_pocket_volume = false;
  bool has_overlap_entry = false;
  for (const AirCase& air_case : BuildAirCases()) {
    const OrderSensitivity sensitivity = ComputeOrderSensitivity(air_case);
    has_pocket_volume = has_pocket_volume || sensitivity.has_pocket_volume;
    has_overlap_entry = has_overlap_entry || sensitivity.has_overlap_entry;
  }
  EXPECT_TRUE(has_pocket_volume);
  EXPECT_TRUE(has_overlap_entry);
}

}  // namespace
}  // namespace fluidity::pressure
