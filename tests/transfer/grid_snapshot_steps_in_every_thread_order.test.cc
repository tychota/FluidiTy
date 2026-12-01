// Functional test: the per-item steps of the two grid snapshot stages, run as the GPU runs them, give what the CPU
// stages give.
//
// The GPU half of the snapshot stages is a thin loop over two functions (transfer/grid_snapshot_steps.h): the copy of
// one face place and the fill of one plate side of one face place, each writing only its own entries, and the first
// failure is the smallest failure key. This test replays that loop on the CPU, thread by thread, in launch order and in
// reverse, with the GPU's own number of threads and with fewer threads that each take several items. The fill launch
// starts after the copy launch has covered every thread, as the GPU's default stream orders them. It compares what the
// replay writes and the failure it finds with what SaveGridBeforeForces and SaveGridAfterPressure give on the CPU for
// the same scene, for every scene of the unit tests of the two stages and of the functional test of the fills
// (transfer/testing/grid_snapshot_cases.h), including the scenes that end in a failure, the stage after the pressure
// solve with the flags of the faces a solve wrote, and the scene beside an oblique floor at a size step, where the fill
// is not exact (design 5.4) and both processors must give the same inexact value. It compares the field words of every
// face place of the range: the saved values, the sides, the entries of `filled` and, with a solve, of
// `filled_from_solved`.
//
// After a failed fill launch the replay also runs the write launch that reads the failure
// (ApplyFillFailureIfKeyMatches) and takes the failure from the one thread that holds the smallest key. The replay
// builds its own call, and the indexing is the shared ApplyFillAt that the CPU stage also runs, so a GPU half that
// drops or wrongly indexes its own copy of a pointer does not show here; only the GPU test checks that.
//
// Which wrong GPU half each test rejects: a thread that writes an entry of another item, or a fill that reads a place
// before the copy launch has saved it, gives other field words in one of the orders; a failure that is the first to
// finish instead of the smallest key gives another failure in the reverse order; a key that orders by face place alone
// gives two threads the one key for the face whose two sides both fail (the scene TwoSidesOfAFaceFailDifferently), so
// two threads write the failure, and the test of that scene fails on the count of writers; a write launch that matches
// the wrong key gives no failure, another one, or two writers.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <string>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/testing/thread_replay.h"
#include "fluidity/transfer/face_value_types.h"
#include "fluidity/transfer/grid_from_particles.h"
#include "fluidity/transfer/grid_snapshot.h"
#include "fluidity/transfer/grid_snapshot_steps.h"
#include "fluidity/transfer/particles_to_grid_steps.h"
#include "fluidity/transfer/solids_at_faces.h"
#include "fluidity/transfer/testing/grid_snapshot_cases.h"
#include "fluidity/transfer/testing/transfer_scenes.h"
#include "fluidity/transfer/transfer_arrays.h"
#include "fluidity/transfer/transfer_error.h"
#include "fluidity/transfer/transfer_settings.h"
#include "fluidity/transfer/transfer_status_record.h"

namespace fluidity::transfer {
namespace {

// The call of the steps on the CPU for one snapshot of `scene`: `own_velocity` is the velocity the snapshot saves and
// `was_solved` is null before the forces and without a solve.
GridSnapshotCall BuildReplayCall(
    const SnapshotScene& scene,
    GridSnapshot& snapshot,
    const SolidsAtFaces& solids,
    const double* own_velocity,
    const std::uint8_t* was_solved
) {
  const GridFromParticles& values = scene.scene_arrays.grid_from_particles;
  return {
      .tables = scene.grid_on_cpu().tables(RunOn::kCpu),
      .blocks = scene.blocks,
      .face_values =
          {
              .velocity = own_velocity,
              .value_kind = values.value_kind.data(),
              .sides_reaching = values.sides_reaching.data(),
              .was_solved = was_solved,
          },
      .solids = ToSolidsAtFacesOnProcessor(solids),
      .outputs = {
          .velocity = snapshot.velocity.data(),
          .value_kind = snapshot.value_kind.data(),
          .is_source = snapshot.is_source.data(),
          .side = snapshot.side.data(),
          .outside_solid = snapshot.outside_solid.data(),
          .filled = snapshot.filled.data(),
          .filled_from_solved = was_solved == nullptr ? nullptr : snapshot.filled_from_solved.data(),
      },
  };
}

// The number of face places of every block of the grid, and of the fill items of the range.
std::size_t ComputePlaceCount(const GridSnapshotCall& call) {
  return std::size_t{call.tables.block_count} * grid::kFacePlacesPerBlock;
}

std::size_t ComputeItemCount(const GridSnapshotCall& call) {
  return std::size_t{call.blocks.block_count} * grid::kFacePlacesPerBlock * kMaxSidesAtFace;
}

// Reads the failure with the smallest key `first_key` as the GPU half does: one launch over the fill items, in which
// the thread that holds the key writes its failure to a buffer of one entry. Exactly one thread must write; a key that
// no thread holds leaves kInternalFault, as the GPU half does.
TransferFailure ReadFailureInReplay(const GridSnapshotCall& call, grid::ReplayLaunch launch, std::uint64_t first_key) {
  TransferFailure failure_in_buffer = {.error = TransferError::kInternalFault};
  std::size_t writer_count = 0;
  grid::ApplyEveryThreadOfLaunch(ComputeItemCount(call), launch, [&](std::size_t item) {
    const TransferFailure failure = ApplyFillFailureIfKeyMatches(call, item, first_key);
    if (failure.error != TransferError::kNone) {
      failure_in_buffer = failure;
      ++writer_count;
    }
    return true;
  });
  EXPECT_EQ(writer_count, 1U);
  return failure_in_buffer;
}

// Runs the copy launch over every thread of `launch`, then the fill launch, as the GPU half does, and gives the failure
// with the smallest key, or nothing.
std::optional<TransferFailure> ApplyStepsInReplay(const GridSnapshotCall& call, grid::ReplayLaunch launch) {
  grid::ApplyEveryThreadOfLaunch(ComputePlaceCount(call), launch, [&](std::size_t place) {
    ApplyFaceCopyAt(call, place);
    return true;
  });
  std::uint64_t first_key = kNoFailureKey;
  grid::ApplyEveryThreadOfLaunch(ComputeItemCount(call), launch, [&](std::size_t item) {
    const TransferFailure failure = ApplyFillAt(call, item);
    if (failure.error != TransferError::kNone) {
      first_key = std::min(first_key, ComputeFillFailureKey(call, item));
    }
    return true;
  });
  if (first_key == kNoFailureKey) {
    return std::nullopt;
  }
  return ReadFailureInReplay(call, launch, first_key);
}

// What one stage gave on the CPU, for the replay to equal: the failure, or the field words of the range.
struct StageResult {
  std::optional<TransferFailure> failure;
  std::vector<std::uint64_t> words;
};

StageResult ReadOutcome(
    const SnapshotScene& scene,
    const GridSnapshot& snapshot,
    const std::expected<void, TransferFailure>& result
) {
  if (!result.has_value()) {
    return {.failure = result.error(), .words = {}};
  }
  return {.failure = std::nullopt, .words = ToFieldWords(scene.grid_on_cpu(), scene.blocks, snapshot)};
}

// Replays one snapshot of `scene` and checks it against `expected`: the same failure, or the same field words.
void CheckReplayEqualsCpu(
    const std::string& label,
    const SnapshotScene& scene,
    GridSnapshot& snapshot,
    const GridSnapshot& expected_snapshot,
    const StageResult& expected,
    const GridSnapshotCall& call,
    grid::ReplayLaunch launch
) {
  const std::optional<TransferFailure> failure = ApplyStepsInReplay(call, launch);
  if (expected.failure.has_value()) {
    ASSERT_TRUE(failure.has_value()) << label;
    EXPECT_EQ(ToFieldWords(*failure), ToFieldWords(*expected.failure)) << label;
    return;
  }
  ASSERT_FALSE(failure.has_value()) << label;
  // The key, the version and the try of the output are the stage's to set when the steps succeed, not the steps'. They
  // are set here as the stage sets them, so the field words compare the faces.
  snapshot.material_set = expected_snapshot.material_set;
  snapshot.grid_version = expected_snapshot.grid_version;
  snapshot.step_try = expected_snapshot.step_try;
  const std::vector<std::uint64_t> replay_words = ToFieldWords(scene.grid_on_cpu(), scene.blocks, snapshot);
  EXPECT_GT(expected.words.size(), 1U) << label;
  EXPECT_EQ(replay_words, expected.words) << label;
}

// Replays both stages of a case over every order and thread count, against the CPU stages on a scene of their own.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
void CheckCaseInEveryThreadOrder(
    const SnapshotCase& snapshot_case,
    const SnapshotInputs& inputs,
    std::size_t& failing_stage_count
) {
  auto cpu_scene = BuildSnapshotScene(RunOn::kCpu, snapshot_case, inputs);
  ASSERT_TRUE(cpu_scene.has_value()) << snapshot_case.name;
  const std::expected<void, TransferFailure> before_result = ApplySaveGridBeforeForcesToScene(*cpu_scene);
  const std::expected<void, TransferFailure> after_result = ApplySaveGridAfterPressureToScene(*cpu_scene);
  failing_stage_count += before_result.has_value() ? 0 : 1;
  failing_stage_count += after_result.has_value() ? 0 : 1;
  const StageResult expected_before = ReadOutcome(*cpu_scene, cpu_scene->scene_arrays.before_forces, before_result);
  const StageResult expected_after = ReadOutcome(*cpu_scene, cpu_scene->scene_arrays.after_pressure, after_result);

  for (const grid::LaunchOrder order : grid::kLaunchOrders) {
    for (const std::size_t thread_count : {std::size_t{0}, std::size_t{5}}) {
      const grid::ReplayLaunch launch = {.order = order, .thread_count = thread_count};
      const std::string label = snapshot_case.name + (order == grid::LaunchOrder::kForward ? " forward " : " reverse ")
          + std::to_string(thread_count);
      // A fresh scene for each replay, so a place that no thread wrote cannot keep an older value.
      auto replay_scene = BuildSnapshotScene(RunOn::kCpu, snapshot_case, inputs);
      ASSERT_TRUE(replay_scene.has_value()) << label;
      SceneArrays& arrays = replay_scene->scene_arrays;
      const GridSnapshotCall before_call = BuildReplayCall(
          *replay_scene,
          arrays.before_forces,
          arrays.solids_at_start,
          arrays.grid_from_particles.velocity.data(),
          nullptr
      );
      CheckReplayEqualsCpu(
          label + " before forces",
          *replay_scene,
          arrays.before_forces,
          cpu_scene->scene_arrays.before_forces,
          expected_before,
          before_call,
          launch
      );
      const GridSnapshotCall after_call = BuildReplayCall(
          *replay_scene,
          arrays.after_pressure,
          arrays.solids_at_end,
          replay_scene->velocity_after_pressure.data(),
          replay_scene->has_solve ? replay_scene->was_solved.data() : nullptr
      );
      CheckReplayEqualsCpu(
          label + " after pressure",
          *replay_scene,
          arrays.after_pressure,
          cpu_scene->scene_arrays.after_pressure,
          expected_after,
          after_call,
          launch
      );
    }
  }
}

TEST(GridSnapshotSteps, EveryThreadBlockAndThread_SameFieldsAsCpu) {
  const std::vector<SnapshotCase> cases = BuildSnapshotCases();
  ASSERT_EQ(cases.size(), 27U);
  std::size_t failing_stage_count = 0;
  for (const SnapshotCase& snapshot_case : cases) {
    const auto inputs = BuildSnapshotInputs(snapshot_case);
    ASSERT_TRUE(inputs.has_value()) << snapshot_case.name;
    CheckCaseInEveryThreadOrder(snapshot_case, *inputs, failing_stage_count);
  }
  // Four scenes fail on both snapshots, and the replay must give their failure.
  EXPECT_EQ(failing_stage_count, 8U);
}

// A face that reaches three sides is a fault of FluidiTy: the item of side 0 reports it with the number of sides and
// the other items write nothing, on every order of the threads.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(GridSnapshotSteps, ThreeSidesAtAFace_IsInternalFaultInEveryThreadOrder) {
  const std::vector<SnapshotCase> cases = BuildSnapshotCases();
  const auto found = std::ranges::find_if(cases, [](const SnapshotCase& snapshot_case) {
    return snapshot_case.name == "LinearFieldAcrossPlate";
  });
  ASSERT_NE(found, cases.end());
  const auto built = BuildSnapshotInputs(*found);
  ASSERT_TRUE(built.has_value());
  SnapshotInputs inputs = *built;
  const auto is_two_sided = [](const SidesAtFace& sides) {
    return sides.count == 2;
  };
  const auto face_with_two_sides = std::ranges::find_if(inputs.faces.sides_reaching, is_two_sided);
  ASSERT_NE(face_with_two_sides, inputs.faces.sides_reaching.end());
  face_with_two_sides->count = 3;
  const auto face_place = static_cast<std::uint32_t>(face_with_two_sides - inputs.faces.sides_reaching.begin());

  auto cpu_scene = BuildSnapshotScene(RunOn::kCpu, *found, inputs);
  ASSERT_TRUE(cpu_scene.has_value());
  const std::expected<void, TransferFailure> before_result = ApplySaveGridBeforeForcesToScene(*cpu_scene);
  ASSERT_FALSE(before_result.has_value());
  EXPECT_EQ(before_result.error().error, TransferError::kInternalFault);
  EXPECT_EQ(before_result.error().face.value, face_place);
  EXPECT_EQ(before_result.error().magnitude, 3.0);

  for (const grid::LaunchOrder order : grid::kLaunchOrders) {
    for (const std::size_t thread_count : {std::size_t{0}, std::size_t{5}}) {
      auto replay_scene = BuildSnapshotScene(RunOn::kCpu, *found, inputs);
      ASSERT_TRUE(replay_scene.has_value());
      SceneArrays& arrays = replay_scene->scene_arrays;
      const GridSnapshotCall call = BuildReplayCall(
          *replay_scene,
          arrays.before_forces,
          arrays.solids_at_start,
          arrays.grid_from_particles.velocity.data(),
          nullptr
      );
      const std::optional<TransferFailure> failure =
          ApplyStepsInReplay(call, {.order = order, .thread_count = thread_count});
      ASSERT_TRUE(failure.has_value());
      EXPECT_EQ(ToFieldWords(*failure), ToFieldWords(before_result.error()));
    }
  }
}

// Both sides of one face fail, with different errors: the item of side 0 reads a source that holds a NaN (kNotFinite)
// and the item of side 1 finds no source of its side (kFaceCannotBeFilled). The failure is that of side 0 in every
// order of the threads, and exactly one thread writes it: a key of the face place alone gives both items one key, so
// two threads write, and ReadFailureInReplay counts them.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(GridSnapshotSteps, TwoSidesOfAFaceFailDifferently_ReportSideZeroInEveryThreadOrder) {
  const std::vector<SnapshotCase> cases = BuildSnapshotCases();
  const auto found = std::ranges::find_if(cases, [](const SnapshotCase& snapshot_case) {
    return snapshot_case.name == "TwoSidesOfAFaceFailDifferently";
  });
  ASSERT_NE(found, cases.end());
  const auto inputs = BuildSnapshotInputs(*found);
  ASSERT_TRUE(inputs.has_value());
  auto cpu_scene = BuildSnapshotScene(RunOn::kCpu, *found, *inputs);
  ASSERT_TRUE(cpu_scene.has_value());
  const std::expected<void, TransferFailure> before_result = ApplySaveGridBeforeForcesToScene(*cpu_scene);
  ASSERT_FALSE(before_result.has_value());
  EXPECT_EQ(before_result.error().error, TransferError::kNotFinite);

  for (const grid::LaunchOrder order : grid::kLaunchOrders) {
    for (const std::size_t thread_count : {std::size_t{0}, std::size_t{5}}) {
      auto replay_scene = BuildSnapshotScene(RunOn::kCpu, *found, *inputs);
      ASSERT_TRUE(replay_scene.has_value());
      SceneArrays& arrays = replay_scene->scene_arrays;
      const GridSnapshotCall call = BuildReplayCall(
          *replay_scene,
          arrays.before_forces,
          arrays.solids_at_start,
          arrays.grid_from_particles.velocity.data(),
          nullptr
      );
      const std::optional<TransferFailure> failure =
          ApplyStepsInReplay(call, {.order = order, .thread_count = thread_count});
      ASSERT_TRUE(failure.has_value());
      EXPECT_EQ(ToFieldWords(*failure), ToFieldWords(before_result.error()));
    }
  }
}

TEST(GridSnapshotSteps, FailureKeys_OrderByFaceThenSide) {
  const GridSnapshotCall call = {.blocks = {.first_block = 2, .block_count = 3}};
  constexpr std::uint64_t kSidesPerPlace = kMaxSidesAtFace;
  constexpr std::uint64_t kFirstItem = 2ULL * grid::kFacePlacesPerBlock * kSidesPerPlace;
  EXPECT_EQ(ComputeFillFailureKey(call, 0), ToTransferFailureKey(kPassFills, kFirstItem));
  EXPECT_EQ(ComputeFillFailureKey(call, 3), ToTransferFailureKey(kPassFills, kFirstItem + 3));
  // The second side of a face comes after its first side and before the first side of the next face.
  EXPECT_LT(ComputeFillFailureKey(call, 4), ComputeFillFailureKey(call, 5));
  EXPECT_LT(ComputeFillFailureKey(call, 5), ComputeFillFailureKey(call, 6));
  EXPECT_EQ(ToTransferFailureKey(kPassFills, 35), (std::uint64_t{1} << 56U) + 35U);
  EXPECT_LT(ComputeFillFailureKey(call, 100), kInternalFaultFailureKey);
}

}  // namespace
}  // namespace fluidity::transfer
