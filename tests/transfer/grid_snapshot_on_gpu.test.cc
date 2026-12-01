// Needs a CUDA GPU: label gpu. Built in the CUDA container, run only on the owner's machine with a GPU.
//
// Runs SaveGridBeforeForces and SaveGridAfterPressure on the GPU for the scenes of the two stages
// (transfer/testing/grid_snapshot_cases.h: every scene of the unit tests of the stages and of the functional test of
// the fills, the stage after pressure with the flags of the faces a solve wrote) and compares each result with the
// CPU's on the same scene, within the GPU bounds of design 04, section 7: the filled velocities within 1e-9 + 1e-9
// |value|, the saved velocities within 1e-12 + 1e-12 |value|, and the kinds, the sides, the flags and the failure
// exactly (as field words). Since both processors run the same formulas in the same order with contraction off, the
// expected difference is zero: a difference that is not zero is written to the notes file, so the hardware run shows
// it, and only a difference past the bounds fails. The results are also run twice, and in two ranges of cell blocks,
// and must come out as the same field words. The field words of every result go to WriteResultDigest, so a repeat run
// shows that the GPU wrote the same bytes twice.
//
// The scene beside an oblique floor at a size step is the one where the fill is not exact (design 5.4, an open
// question): the GPU must give the CPU's inexact value, so it runs here like every other scene.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <iostream>
#include <span>
#include <string>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/base/run_on_call.h"
#include "fluidity/base/testing/base_support.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/transfer/face_value_types.h"
#include "fluidity/transfer/grid_snapshot.h"
#include "fluidity/transfer/grid_snapshot_gpu.h"
#include "fluidity/transfer/testing/grid_snapshot_cases.h"
#include "fluidity/transfer/testing/transfer_scenes.h"
#include "fluidity/transfer/transfer_error.h"
#include "fluidity/transfer/transfer_settings.h"

namespace fluidity::transfer {
namespace {

// Every place of a face array, read to the CPU.
template <typename Value>
std::vector<Value> ReadFaces(const grid::FaceValues<Value>& values) {
  std::vector<Value> everything(std::size_t{values.block_count()} * grid::kFacePlacesPerBlock);
  const std::expected<void, grid::GridFailure> read = grid::ReadValues(values, everything);
  EXPECT_TRUE(read.has_value());
  return everything;
}

// Checks every entry of `found` against `expected`: the side and the kind exactly, the velocity within `tolerance`.
// Reports the first entry that fails, and writes the largest difference to the notes file when it is not 0.
void CheckEntriesWithinBounds(
    const std::string& label,
    const std::vector<FilledVelocitiesAtFace>& expected,
    const std::vector<FilledVelocitiesAtFace>& found,
    Tolerance tolerance
) {
  ASSERT_EQ(expected.size(), found.size()) << label;
  double largest_difference = 0.0;
  bool is_reported = false;
  for (std::size_t place = 0; place < expected.size(); ++place) {
    for (int side_entry = 0; side_entry < kMaxSidesAtFace; ++side_entry) {
      const FilledVelocity& expected_entry = expected[place].at_side[side_entry];
      const FilledVelocity& found_entry = found[place].at_side[side_entry];
      const bool is_same_label = expected_entry.side == found_entry.side && expected_entry.kind == found_entry.kind;
      const ::testing::AssertionResult within =
          CheckWithinTolerance(expected_entry.velocity, found_entry.velocity, tolerance);
      largest_difference = std::max(largest_difference, std::abs(expected_entry.velocity - found_entry.velocity));
      if ((!is_same_label || !within) && !is_reported) {
        ADD_FAILURE() << label << " place " << place << " side " << side_entry << ": "
                      << (is_same_label ? within.message() : "another side or kind");
        is_reported = true;
      }
    }
  }
  if (largest_difference != 0.0) {
    WriteResultNote("SaveGrid on the GPU, " + label + ": largest difference " + std::to_string(largest_difference));
  }
}

// Checks that the snapshot of the GPU scene equals that of the CPU scene within the bounds above.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
void CheckSameSnapshot(const std::string& label, const GridSnapshot& expected, const GridSnapshot& found) {
  EXPECT_EQ(found.step_try, expected.step_try) << label;
  EXPECT_EQ(found.grid_version.value, expected.grid_version.value) << label;
  EXPECT_EQ(found.time, expected.time) << label;
  EXPECT_TRUE(ReadFaces(found.value_kind) == ReadFaces(expected.value_kind)) << label << ": value_kind";
  EXPECT_TRUE(ReadFaces(found.is_source) == ReadFaces(expected.is_source)) << label << ": is_source";
  EXPECT_TRUE(ReadFaces(found.outside_solid) == ReadFaces(expected.outside_solid)) << label << ": outside_solid";
  const std::vector<contact::PlateSide> expected_sides = ReadFaces(expected.side);
  const std::vector<contact::PlateSide> found_sides = ReadFaces(found.side);
  EXPECT_TRUE(expected_sides == found_sides) << label << ": side";
  const std::vector<double> expected_velocity = ReadFaces(expected.velocity);
  const std::vector<double> found_velocity = ReadFaces(found.velocity);
  ASSERT_EQ(expected_velocity.size(), found_velocity.size()) << label;
  for (std::size_t place = 0; place < expected_velocity.size(); ++place) {
    const ::testing::AssertionResult within = CheckWithinTolerance(
        expected_velocity[place],
        found_velocity[place],
        {.absolute_floor = 1e-12, .relative_term = 1e-12}
    );
    EXPECT_TRUE(within) << label << ": velocity at place " << place << ": " << within.message();
  }
  const Tolerance fill_bounds = {.absolute_floor = 1e-9, .relative_term = 1e-9};
  CheckEntriesWithinBounds(label + ": filled", ReadFaces(expected.filled), ReadFaces(found.filled), fill_bounds);
  if (expected.filled_from_solved.max_cell_blocks() != 0) {
    CheckEntriesWithinBounds(
        label + ": filled_from_solved",
        ReadFaces(expected.filled_from_solved),
        ReadFaces(found.filled_from_solved),
        fill_bounds
    );
  }
}

// Compares the result of one stage of the CPU scene and the GPU scene: the failure as field words, or the snapshot.
void CheckSameStage(
    const std::string& label,
    const SnapshotScene& cpu_scene,
    const SnapshotScene& gpu_scene,
    const GridSnapshot& expected,
    const GridSnapshot& found,
    const std::expected<void, TransferFailure>& cpu_result,
    const std::expected<void, TransferFailure>& gpu_result
) {
  ASSERT_EQ(cpu_result.has_value(), gpu_result.has_value()) << label;
  if (!cpu_result.has_value()) {
    EXPECT_EQ(ToFieldWords(gpu_result.error()), ToFieldWords(cpu_result.error())) << label;
    EXPECT_EQ(found.step_try, 0U) << label;
    WriteResultDigest(
        "SaveGrid on the GPU, " + label + " failure",
        std::span<const std::uint64_t>(ToFieldWords(gpu_result.error()))
    );
    return;
  }
  CheckSameSnapshot(label, expected, found);
  const std::vector<std::uint64_t> gpu_words = ToFieldWords(gpu_scene.grid_on_cpu(), gpu_scene.blocks, found);
  if (gpu_words != ToFieldWords(cpu_scene.grid_on_cpu(), cpu_scene.blocks, expected)) {
    WriteResultNote("SaveGrid on the GPU, " + label + ": the fields differ from the CPU's in bits");
  }
  WriteResultDigest("SaveGrid on the GPU, " + label + " fields", std::span<const std::uint64_t>(gpu_words));
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(SaveGridSnapshots, OnGpu_MatchesCpu) {
  const std::vector<SnapshotCase> cases = BuildSnapshotCases();
  ASSERT_EQ(cases.size(), 27U);
  for (const SnapshotCase& snapshot_case : cases) {
    const auto inputs = BuildSnapshotInputs(snapshot_case);
    ASSERT_TRUE(inputs.has_value()) << snapshot_case.name;
    auto cpu_scene = BuildSnapshotScene(RunOn::kCpu, snapshot_case, *inputs);
    auto gpu_scene = BuildSnapshotScene(RunOn::kGpu, snapshot_case, *inputs);
    ASSERT_TRUE(cpu_scene.has_value()) << snapshot_case.name;
    ASSERT_TRUE(gpu_scene.has_value()) << snapshot_case.name;
    const auto cpu_before = ApplySaveGridBeforeForcesToScene(*cpu_scene);
    const auto gpu_before = ApplySaveGridBeforeForcesToScene(*gpu_scene);
    CheckSameStage(
        snapshot_case.name + " before forces",
        *cpu_scene,
        *gpu_scene,
        cpu_scene->scene_arrays.before_forces,
        gpu_scene->scene_arrays.before_forces,
        cpu_before,
        gpu_before
    );
    const auto cpu_after = ApplySaveGridAfterPressureToScene(*cpu_scene);
    const auto gpu_after = ApplySaveGridAfterPressureToScene(*gpu_scene);
    CheckSameStage(
        snapshot_case.name + " after pressure",
        *cpu_scene,
        *gpu_scene,
        cpu_scene->scene_arrays.after_pressure,
        gpu_scene->scene_arrays.after_pressure,
        cpu_after,
        gpu_after
    );
  }
}

// Finds the case with `name` among `cases`.
const SnapshotCase* FindCase(const std::vector<SnapshotCase>& cases, const std::string& name) {
  const auto found = std::ranges::find_if(cases, [&name](const SnapshotCase& snapshot_case) {
    return snapshot_case.name == name;
  });
  return found == cases.end() ? nullptr : &*found;
}

// The words of the snapshots of `scene` over `blocks`: before the forces, then after the pressure.
std::vector<std::uint64_t> ReadSnapshotWords(const SnapshotScene& scene, grid::CellBlockRange blocks) {
  std::vector<std::uint64_t> words = ToFieldWords(scene.grid_on_cpu(), blocks, scene.scene_arrays.before_forces);
  const std::vector<std::uint64_t> after_words =
      ToFieldWords(scene.grid_on_cpu(), blocks, scene.scene_arrays.after_pressure);
  words.insert(words.end(), after_words.begin(), after_words.end());
  return words;
}

TEST(SaveGridSnapshots, OnGpuRunTwice_SameFields) {
  const std::vector<SnapshotCase> cases = BuildSnapshotCases();
  const SnapshotCase* const snapshot_case = FindCase(cases, "HolesOnTheUniformGridWithPlate");
  ASSERT_NE(snapshot_case, nullptr);
  const auto inputs = BuildSnapshotInputs(*snapshot_case);
  ASSERT_TRUE(inputs.has_value());
  auto scene = BuildSnapshotScene(RunOn::kGpu, *snapshot_case, *inputs);
  ASSERT_TRUE(scene.has_value());
  ASSERT_TRUE(ApplySaveGridBeforeForcesToScene(*scene).has_value());
  ASSERT_TRUE(ApplySaveGridAfterPressureToScene(*scene).has_value());
  const std::vector<std::uint64_t> first_words = ReadSnapshotWords(*scene, scene->blocks);
  ASSERT_TRUE(ApplySaveGridBeforeForcesToScene(*scene).has_value());
  ASSERT_TRUE(ApplySaveGridAfterPressureToScene(*scene).has_value());
  EXPECT_GT(first_words.size(), 1000U);
  EXPECT_EQ(first_words, ReadSnapshotWords(*scene, scene->blocks));
}

// Runs `snapshot_case` on the GPU in one call and in two calls over the halves of its blocks, and checks that the
// fields are the same words.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
void CheckSplitIntoTwoRanges(const SnapshotCase& snapshot_case) {
  const auto inputs = BuildSnapshotInputs(snapshot_case);
  ASSERT_TRUE(inputs.has_value()) << snapshot_case.name;
  auto whole_scene = BuildSnapshotScene(RunOn::kGpu, snapshot_case, *inputs);
  auto split_scene = BuildSnapshotScene(RunOn::kGpu, snapshot_case, *inputs);
  ASSERT_TRUE(whole_scene.has_value()) << snapshot_case.name;
  ASSERT_TRUE(split_scene.has_value()) << snapshot_case.name;
  const grid::CellBlockRange all_blocks = whole_scene->test_grid->grid.all_blocks();
  whole_scene->blocks = all_blocks;
  ASSERT_TRUE(ApplySaveGridBeforeForcesToScene(*whole_scene).has_value()) << snapshot_case.name;
  ASSERT_TRUE(ApplySaveGridAfterPressureToScene(*whole_scene).has_value()) << snapshot_case.name;
  const std::uint32_t half = all_blocks.block_count / 2;
  for (const grid::CellBlockRange range : {
           grid::CellBlockRange{.first_block = 0, .block_count = half},
           grid::CellBlockRange{.first_block = half, .block_count = all_blocks.block_count - half},
       }) {
    split_scene->blocks = range;
    ASSERT_TRUE(ApplySaveGridBeforeForcesToScene(*split_scene).has_value()) << snapshot_case.name;
    ASSERT_TRUE(ApplySaveGridAfterPressureToScene(*split_scene).has_value()) << snapshot_case.name;
  }
  EXPECT_EQ(ReadSnapshotWords(*split_scene, all_blocks), ReadSnapshotWords(*whole_scene, all_blocks))
      << snapshot_case.name;
}

TEST(SaveGridSnapshots, OnGpuSplitIntoTwoRanges_SameFields) {
  const std::vector<SnapshotCase> cases = BuildSnapshotCases();
  const SnapshotCase* const size_step_case = FindCase(cases, "HolesOnTheSizeStepGrid");
  const SnapshotCase* const plate_case = FindCase(cases, "HolesOnTheUniformGridWithPlate");
  ASSERT_NE(size_step_case, nullptr);
  ASSERT_NE(plate_case, nullptr);
  CheckSplitIntoTwoRanges(*size_step_case);
  CheckSplitIntoTwoRanges(*plate_case);
}

TEST(SaveGridSnapshots, OnGpuNothingToFillFrom_ReportsTheCpuFailure) {
  const std::vector<SnapshotCase> cases = BuildSnapshotCases();
  const SnapshotCase* const snapshot_case = FindCase(cases, "NothingToFillFrom");
  ASSERT_NE(snapshot_case, nullptr);
  const auto inputs = BuildSnapshotInputs(*snapshot_case);
  ASSERT_TRUE(inputs.has_value());
  auto cpu_scene = BuildSnapshotScene(RunOn::kCpu, *snapshot_case, *inputs);
  auto gpu_scene = BuildSnapshotScene(RunOn::kGpu, *snapshot_case, *inputs);
  ASSERT_TRUE(cpu_scene.has_value());
  ASSERT_TRUE(gpu_scene.has_value());
  const auto cpu_result = ApplySaveGridBeforeForcesToScene(*cpu_scene);
  const auto gpu_result = ApplySaveGridBeforeForcesToScene(*gpu_scene);
  ASSERT_FALSE(cpu_result.has_value());
  ASSERT_FALSE(gpu_result.has_value());
  EXPECT_EQ(cpu_result.error().error, TransferError::kFaceCannotBeFilled);
  EXPECT_EQ(gpu_result.error().error, TransferError::kFaceCannotBeFilled);
  EXPECT_EQ(ToFieldWords(gpu_result.error()), ToFieldWords(cpu_result.error()));
  EXPECT_EQ(gpu_scene->scene_arrays.before_forces.step_try, 0U);
}

// Both sides of one face fail with different errors: side 0 kNotFinite, side 1 kFaceCannotBeFilled. The GPU must give
// side 0's failure, the one with the smaller key, whichever thread finishes last. A key of the face place alone leaves
// the answer to the thread order.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(SaveGridSnapshots, OnGpuTwoSidesOfAFaceFailDifferently_ReportsSideZero) {
  const std::vector<SnapshotCase> cases = BuildSnapshotCases();
  const SnapshotCase* const snapshot_case = FindCase(cases, "TwoSidesOfAFaceFailDifferently");
  ASSERT_NE(snapshot_case, nullptr);
  const auto inputs = BuildSnapshotInputs(*snapshot_case);
  ASSERT_TRUE(inputs.has_value());
  auto cpu_scene = BuildSnapshotScene(RunOn::kCpu, *snapshot_case, *inputs);
  auto gpu_scene = BuildSnapshotScene(RunOn::kGpu, *snapshot_case, *inputs);
  ASSERT_TRUE(cpu_scene.has_value());
  ASSERT_TRUE(gpu_scene.has_value());
  const auto cpu_result = ApplySaveGridBeforeForcesToScene(*cpu_scene);
  ASSERT_FALSE(cpu_result.has_value());
  EXPECT_EQ(cpu_result.error().error, TransferError::kNotFinite);
  // Run it several times: with one key for the face, which thread wins would vary from run to run.
  for (int run = 0; run < 5; ++run) {
    const auto gpu_result = ApplySaveGridBeforeForcesToScene(*gpu_scene);
    ASSERT_FALSE(gpu_result.has_value());
    EXPECT_EQ(gpu_result.error().error, TransferError::kNotFinite);
    EXPECT_EQ(ToFieldWords(gpu_result.error()), ToFieldWords(cpu_result.error()));
  }
}

// The input checks are host code shared by both processors, but they read arrays that live on the GPU: a stage that
// follows no successful ParticlesToGrid (step try 0) is kWrongStageOrder, and a call for the solved flags of a snapshot
// built without room for them is kBadInput with magnitude -1, whose empty filled_from_solved is on the CPU.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(SaveGridSnapshots, OnGpuInputChecks_GiveTheCpuFailures) {
  const std::vector<SnapshotCase> cases = BuildSnapshotCases();
  const SnapshotCase* const stage_order_case = FindCase(cases, "NothingToFillFrom");
  const SnapshotCase* const solve_case = FindCase(cases, "SolvedOnlyFillWithHugeUnsolvedValue");
  ASSERT_NE(stage_order_case, nullptr);
  ASSERT_NE(solve_case, nullptr);

  const auto stage_order_inputs = BuildSnapshotInputs(*stage_order_case);
  ASSERT_TRUE(stage_order_inputs.has_value());
  auto stage_order_scene = BuildSnapshotScene(RunOn::kGpu, *stage_order_case, *stage_order_inputs);
  ASSERT_TRUE(stage_order_scene.has_value());
  stage_order_scene->scene_arrays.grid_from_particles.step_try = 0;
  const auto stage_order_result = ApplySaveGridBeforeForcesToScene(*stage_order_scene);
  ASSERT_FALSE(stage_order_result.has_value());
  EXPECT_EQ(stage_order_result.error().error, TransferError::kWrongStageOrder);

  const auto solve_inputs = BuildSnapshotInputs(*solve_case);
  ASSERT_TRUE(solve_inputs.has_value());
  auto solve_scene = BuildSnapshotScene(RunOn::kGpu, *solve_case, *solve_inputs);
  ASSERT_TRUE(solve_scene.has_value());
  ASSERT_TRUE(solve_scene->has_solve);
  solve_scene->scene_arrays.after_pressure.filled_from_solved = {};
  const auto no_room_result = ApplySaveGridAfterPressureToScene(*solve_scene);
  ASSERT_FALSE(no_room_result.has_value());
  EXPECT_EQ(no_room_result.error().error, TransferError::kBadInput);
  EXPECT_EQ(no_room_result.error().magnitude, -1.0);
}

TEST(SaveGridSnapshots, StackOfTheGpuFunctions_IsWrittenToTheNotes) {
  std::uint64_t largest_bytes = 0;
  ASSERT_EQ(ReadGridSnapshotStackOnGpu(&largest_bytes), RunOnCallStatus::kDone);
  std::cout << "SaveGrid: the GPU function that keeps the most local memory keeps " << largest_bytes
            << " bytes per thread\n";
  WriteResultNote(
      "SaveGrid on the GPU: the most local memory per thread of its GPU functions is " + std::to_string(largest_bytes)
      + " bytes; the driver's default stack is 1024"
  );
  EXPECT_GT(largest_bytes, 0U);
  EXPECT_LE(largest_bytes, kGridSnapshotStackBytes);
}

}  // namespace
}  // namespace fluidity::transfer
