// Functional test: the per-item steps of FindLiquidSurface, run as the GPU runs them, give what the CPU gives.
//
// The GPU half of FindLiquidSurface is a chain of thin loops over the shared steps (pressure/liquid_surface_steps.h):
// the clip of the cells (pass 1), of the face pieces (pass 2), the cell eighths (pass 3), the face piece centres
// (pass 4) and the curvature of the surface cells (pass 5). Each item reads and writes only its own entries, the first
// failure is the smallest failure key, and the two totals the GPU keeps are order free: the count of lengthened
// distances is an integer sum and the step limit an exact minimum (a block reduction, then one integer atomic). This
// test replays that chain on the CPU, thread by thread, in launch order and in reverse, with the GPU's own number of
// threads and with fewer threads that each take several items. It compares the geometry, the count, the limit and the
// failure it finds with what FindLiquidSurface gives on the CPU for the same scene, for every scene of
// pressure/testing/liquid_surface_scenes.h, for a range of some blocks, and for the cases that fail in each pass.
//
// After a failed pass the replay also runs the launch that reads the failure (FindLiquidSurfaceFailureIfKeyMatches)
// and takes the failure from the one thread that holds the smallest key. The replay builds its own call from the
// arrays of the scene, so a wrong set-up in FindLiquidSurface shows here; the indexing is the shared step that the CPU
// function also runs, so a GPU half that drops or wrongly indexes its own copy of a pointer does not show here; only
// the GPU test checks that.
//
// Which wrong GPU half each test rejects: a thread that writes an entry other than its own, or an item written twice,
// gives other words in one of the orders; a failure that is the first to finish instead of the smallest key gives
// another failure in the reverse order; a key that does not order by pass and place gives another failure; a write
// launch that matches the wrong key gives no failure, another one, or two writers. A key that no item holds gives no
// writer, and the state keeps kInternalFault.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/grid/cell_corners.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/testing/thread_replay.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/liquid_surface.h"
#include "fluidity/pressure/liquid_surface_steps.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_status_record.h"
#include "fluidity/pressure/testing/liquid_surface_scenes.h"
#include "fluidity/pressure/testing/pressure_scenes.h"
#include "fluidity/pressure/viscosity_geometry.h"

namespace fluidity::pressure {
namespace {

// The threads of a replay: the GPU's own number (0), and 7, so that each thread takes several items.
constexpr std::size_t kSmallThreadCount = 7;

// What one call gave: the failure, or the words of the geometry with the count and the limit.
struct SurfaceCallResult {
  std::optional<PressureFailure> failure;
  std::vector<std::uint64_t> words;
  std::uint32_t lengthened_distance_count = 0;
  double surface_tension_step_limit = 0;  // s.
  std::size_t liquid_cell_count = 0;
  std::size_t covered_eighth_count = 0;  // Eighths with liquid, in a viscous scene.
};

// Resets every entry outside the range to its default value: a call writes the cell places of its range and the face
// places of their blocks and leaves the other entries as they were, which are zero bytes in the buffers of a scene and
// default values in the arrays of a replay. What the call wrote is what the two are compared by.
template <typename Value>
void ApplyDefaultsOutsideRange(std::vector<Value>& values, std::size_t first, std::size_t end) {
  for (std::size_t index = 0; index < values.size(); ++index) {
    if (index < first || index >= end) {
      values[index] = Value{};
    }
  }
}

void ApplyDefaultsToFieldsOutsideRange(SurfaceFieldsOnCpu& fields, grid::CellBlockRange blocks) {
  const std::size_t first_cell = std::size_t{blocks.first_block} * grid::kCellPlacesPerBlock;
  const std::size_t end_cell = first_cell + (std::size_t{blocks.block_count} * grid::kCellPlacesPerBlock);
  const std::size_t first_face = std::size_t{blocks.first_block} * grid::kFacePlacesPerBlock;
  const std::size_t end_face = first_face + (std::size_t{blocks.block_count} * grid::kFacePlacesPerBlock);
  ApplyDefaultsOutsideRange(fields.cells, first_cell, end_cell);
  ApplyDefaultsOutsideRange(fields.face_pieces, first_face, end_face);
  ApplyDefaultsOutsideRange(fields.cell_eighths, first_cell, end_cell);
  ApplyDefaultsOutsideRange(fields.face_piece_centres, first_face, end_face);
}

SurfaceCallResult ToResultOfFields(SurfaceFieldsOnCpu fields, grid::CellBlockRange blocks) {
  ApplyDefaultsToFieldsOutsideRange(fields, blocks);
  SurfaceCallResult result;
  result.words = ToFieldWords(fields);
  result.liquid_cell_count = static_cast<std::size_t>(std::ranges::count_if(fields.cells, [](const CellGeometry& cell) {
    return cell.content == CellContent::kLiquid;
  }));
  for (const CellEighthGeometry& eighths : fields.cell_eighths) {
    for (const double volume : eighths.filled_volume_in_cell_eighth) {
      result.covered_eighth_count += volume > 0.0 ? 1U : 0U;
    }
  }
  return result;
}

// The outcome of FindLiquidSurface on `scene` over `blocks`.
SurfaceCallResult ApplyOnCpu(SurfaceScene& scene, grid::CellBlockRange blocks) {
  LiquidSurfaceInputs inputs = BuildSurfaceInputs(scene);
  inputs.blocks = blocks;
  const std::expected<GeometrySnapshot, PressureFailure> snapshot = FindLiquidSurface(inputs, *scene.held.buffers);
  if (!snapshot.has_value()) {
    SurfaceCallResult failed;
    failed.failure = snapshot.error();
    return failed;
  }
  const std::expected<SurfaceFieldsOnCpu, PressureFailure> fields = ReadSurfaceFields(
      *scene.held.buffers,
      scene.grid->counts().cell_blocks,
      scene.surface_case.has_viscous_ingredient ? ViscousArrays::kRead : ViscousArrays::kLeaveOut
  );
  EXPECT_TRUE(fields.has_value());
  if (!fields.has_value()) {
    return {};
  }
  SurfaceCallResult result = ToResultOfFields(*fields, blocks);
  result.lengthened_distance_count = snapshot->lengthened_distance_count;
  result.surface_tension_step_limit = snapshot->surface_tension_step_limit;
  return result;
}

// What the launch that reads a failure left in the state, and how many threads wrote to it.
struct FailureRead {
  PressureFailure failure_in_state{.error = PressureError::kInternalFault};
  std::size_t writer_count = 0;
};

std::size_t ComputeFirstCellPlace(const LiquidSurfaceCall& call) {
  return std::size_t{call.blocks.first_block} * grid::kCellPlacesPerBlock;
}

std::size_t ComputeCellItemCount(const LiquidSurfaceCall& call) {
  return std::size_t{call.blocks.block_count} * grid::kCellPlacesPerBlock;
}

std::size_t ComputeFirstFacePlace(const LiquidSurfaceCall& call) {
  return std::size_t{call.blocks.first_block} * grid::kFacePlacesPerBlock;
}

std::size_t ComputeFaceItemCount(const LiquidSurfaceCall& call) {
  return std::size_t{call.blocks.block_count} * grid::kFacePlacesPerBlock;
}

bool ComputeIsFacePass(std::uint64_t pass) {
  return pass == kPassClipFacePieces || pass == kPassFacePieceCentres;
}

// Reads the failure of the passes with the smallest key `first_key`, as the GPU half does: the one launch over the
// places of the key's pass, in which the thread that holds the key writes its failure. A key of another pass runs no
// launch.
FailureRead ReadFailureInReplay(const SurfaceReplay& replay, grid::ReplayLaunch launch, std::uint64_t first_key) {
  FailureRead read;
  const std::uint64_t pass = first_key >> 56U;
  const bool is_known_pass = pass >= kPassClipCells && pass <= kPassCurvature;
  if (!is_known_pass) {
    return read;
  }
  const LiquidSurfaceCall& call = replay.call;
  const std::size_t first_place = ComputeIsFacePass(pass) ? ComputeFirstFacePlace(call) : ComputeFirstCellPlace(call);
  const std::size_t item_count = ComputeIsFacePass(pass) ? ComputeFaceItemCount(call) : ComputeCellItemCount(call);
  grid::ApplyEveryThreadOfLaunch(item_count, launch, [&](std::size_t item) {
    const PressureFailure failure = FindLiquidSurfaceFailureIfKeyMatches(
        call,
        replay.curvature,
        static_cast<std::uint32_t>(pass),
        static_cast<std::uint32_t>(first_place + item),
        first_key
    );
    if (failure.error != PressureError::kNone) {
      read.failure_in_state = failure;
      ++read.writer_count;
    }
    return true;
  });
  return read;
}

// A failure found by the replay, read by the second launch, or nothing when the key is no failure.
std::optional<SurfaceCallResult>
ReadFailureOfKey(const SurfaceReplay& replay, grid::ReplayLaunch launch, std::uint64_t first_key) {
  if (first_key == kNoFailureKey) {
    return std::nullopt;
  }
  const FailureRead read = ReadFailureInReplay(replay, launch, first_key);
  EXPECT_EQ(read.writer_count, 1U);
  SurfaceCallResult failed;
  failed.failure = read.failure_in_state;
  return failed;
}

// Passes 1 and 2 of the replay: the smallest key and the count of raised shares, which are order free sums.
std::optional<SurfaceCallResult>
ApplyClipPassesInReplay(const SurfaceReplay& replay, grid::ReplayLaunch launch, std::uint32_t* lengthened_count) {
  const LiquidSurfaceCall& call = replay.call;
  std::uint64_t first_key = kNoFailureKey;
  grid::ApplyEveryThreadOfLaunch(ComputeCellItemCount(call), launch, [&](std::size_t item) {
    first_key =
        std::min(first_key, ApplyClipCellAt(call, static_cast<std::uint32_t>(ComputeFirstCellPlace(call) + item)));
    return true;
  });
  *lengthened_count = 0;
  grid::ApplyEveryThreadOfLaunch(ComputeFaceItemCount(call), launch, [&](std::size_t item) {
    bool was_share_raised = false;
    first_key = std::min(
        first_key,
        ApplyClipFacePieceAt(call, static_cast<std::uint32_t>(ComputeFirstFacePlace(call) + item), was_share_raised)
    );
    *lengthened_count += was_share_raised ? 1U : 0U;
    return true;
  });
  return ReadFailureOfKey(replay, launch, first_key);
}

// Passes 3 and 4 of the replay.
std::optional<SurfaceCallResult> ApplyEighthPassesInReplay(const SurfaceReplay& replay, grid::ReplayLaunch launch) {
  const LiquidSurfaceCall& call = replay.call;
  std::uint64_t first_key = kNoFailureKey;
  grid::ApplyEveryThreadOfLaunch(ComputeCellItemCount(call), launch, [&](std::size_t item) {
    first_key =
        std::min(first_key, ApplyCellEighthAt(call, static_cast<std::uint32_t>(ComputeFirstCellPlace(call) + item)));
    return true;
  });
  grid::ApplyEveryThreadOfLaunch(ComputeFaceItemCount(call), launch, [&](std::size_t item) {
    first_key = std::min(
        first_key,
        ApplyFacePieceCentreAt(call, static_cast<std::uint32_t>(ComputeFirstFacePlace(call) + item))
    );
    return true;
  });
  return ReadFailureOfKey(replay, launch, first_key);
}

// Pass 5 of the replay: the smallest key, and the smallest step limit, an exact minimum in any order.
std::optional<SurfaceCallResult>
ApplyCurvatureInReplay(const SurfaceReplay& replay, grid::ReplayLaunch launch, double* smallest_step_limit) {
  const LiquidSurfaceCall& call = replay.call;
  std::uint64_t first_key = kNoFailureKey;
  *smallest_step_limit = math::kPositiveInfinity;
  grid::ApplyEveryThreadOfLaunch(ComputeCellItemCount(call), launch, [&](std::size_t item) {
    double step_limit = 0;
    first_key = std::min(
        first_key,
        ApplyCurvatureAt(
            call,
            replay.curvature,
            static_cast<std::uint32_t>(ComputeFirstCellPlace(call) + item),
            step_limit
        )
    );
    *smallest_step_limit = std::min(*smallest_step_limit, step_limit);
    return true;
  });
  return ReadFailureOfKey(replay, launch, first_key);
}

// Runs the passes over every thread of `launch`, as the GPU half does, then reads the outcome.
SurfaceCallResult ApplyInReplay(const SurfaceScene& scene, grid::CellBlockRange blocks, grid::ReplayLaunch launch) {
  const std::unique_ptr<SurfaceReplay> replay = BuildSurfaceReplay(scene);
  replay->call.blocks = blocks;
  SurfaceCallResult result;
  if (const std::optional<SurfaceCallResult> failed =
          ApplyClipPassesInReplay(*replay, launch, &result.lengthened_distance_count);
      failed) {
    return *failed;
  }
  const bool has_viscous_ingredient = scene.surface_case.has_viscous_ingredient;
  if (has_viscous_ingredient) {
    if (const std::optional<SurfaceCallResult> failed = ApplyEighthPassesInReplay(*replay, launch); failed) {
      return *failed;
    }
  }
  result.surface_tension_step_limit = math::kPositiveInfinity;
  const double surface_tension_max = scene.surface_case.surface_tension_max;
  if (surface_tension_max > 0.0) {
    if (const std::optional<SurfaceCallResult> failed =
            ApplyCurvatureInReplay(*replay, launch, &result.surface_tension_step_limit);
        failed) {
      return *failed;
    }
    if (scene.surface_case.step_duration > result.surface_tension_step_limit) {
      result.failure = PressureFailure{
          .error = PressureError::kStepTooLongForSurfaceTension,
          .magnitude = scene.surface_case.step_duration,
          .limit = result.surface_tension_step_limit,
      };
      return result;
    }
  }
  SurfaceFieldsOnCpu fields;
  fields.cells = replay->cells;
  fields.face_pieces = replay->face_pieces;
  if (has_viscous_ingredient) {
    fields.cell_eighths = replay->cell_eighths;
    fields.face_piece_centres = replay->face_piece_centres;
  }
  SurfaceCallResult written = ToResultOfFields(std::move(fields), blocks);
  written.lengthened_distance_count = result.lengthened_distance_count;
  written.surface_tension_step_limit = result.surface_tension_step_limit;
  return written;
}

// Checks that the replay of `launch` equals `expected`: the failure by its field words, or the words of the geometry
// with the count and the limit.
void CheckReplayEqualsCpu(
    const std::string& label,
    const SurfaceScene& scene,
    grid::CellBlockRange blocks,
    const SurfaceCallResult& expected,
    grid::ReplayLaunch launch
) {
  const SurfaceCallResult replayed = ApplyInReplay(scene, blocks, launch);
  const std::string where = label + (launch.order == grid::LaunchOrder::kForward ? ", forward" : ", reverse") + ", "
      + std::to_string(launch.thread_count) + " threads";
  ASSERT_EQ(replayed.failure.has_value(), expected.failure.has_value()) << where;
  if (replayed.failure.has_value() && expected.failure.has_value()) {
    EXPECT_EQ(ToFieldWords(*replayed.failure), ToFieldWords(*expected.failure)) << where;
    return;
  }
  EXPECT_EQ(replayed.lengthened_distance_count, expected.lengthened_distance_count) << where;
  EXPECT_EQ(replayed.surface_tension_step_limit, expected.surface_tension_step_limit) << where;
  EXPECT_TRUE(replayed.words == expected.words) << where;
}

void CheckEveryThreadOrder(
    const std::string& label,
    const SurfaceScene& replay_scene,
    grid::CellBlockRange blocks,
    const SurfaceCallResult& expected
) {
  for (const grid::LaunchOrder order : grid::kLaunchOrders) {
    for (const std::size_t thread_count : {std::size_t{0}, kSmallThreadCount}) {
      CheckReplayEqualsCpu(label, replay_scene, blocks, expected, {.order = order, .thread_count = thread_count});
    }
  }
}

std::unique_ptr<SurfaceScene> BuildCpuScene(const SurfaceCase& surface_case) {
  std::expected<std::unique_ptr<SurfaceScene>, PressureFailure> scene = BuildSurfaceScene(RunOn::kCpu, surface_case);
  EXPECT_TRUE(scene.has_value()) << surface_case.name;
  return scene.has_value() ? std::move(*scene) : nullptr;
}

// A successful outcome is not all one value: some cell is liquid, a viscous scene has liquid in some eighth, a scene
// with surface tension has a finite step limit, and a scene with raised shares has a count above 0 (without it a sum
// that dropped every item would match). A replay that wrote nothing would equal an outcome of zeros.
bool CheckOutcomeIsNotEmpty(const SurfaceCase& surface_case, const SurfaceCallResult& outcome) {
  const bool has_eighths = !surface_case.has_viscous_ingredient || outcome.covered_eighth_count > 0;
  const bool has_limit = surface_case.surface_tension_max <= 0 || std::isfinite(outcome.surface_tension_step_limit);
  const bool has_count = !surface_case.has_raised_shares || outcome.lengthened_distance_count > 0;
  return outcome.liquid_cell_count > 0 && has_eighths && has_limit && has_count;
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(LiquidSurfaceSteps, InEveryThreadOrder_MatchTheCpu) {
  for (const SurfaceCase& surface_case : BuildSurfaceCases()) {
    const std::unique_ptr<SurfaceScene> cpu_scene = BuildCpuScene(surface_case);
    const std::unique_ptr<SurfaceScene> replay_scene = BuildCpuScene(surface_case);
    ASSERT_NE(cpu_scene, nullptr) << surface_case.name;
    ASSERT_NE(replay_scene, nullptr) << surface_case.name;
    const SurfaceCallResult expected = ApplyOnCpu(*cpu_scene, cpu_scene->grid->all_blocks());
    ASSERT_FALSE(expected.failure.has_value()) << surface_case.name;
    ASSERT_TRUE(CheckOutcomeIsNotEmpty(surface_case, expected)) << surface_case.name;
    CheckEveryThreadOrder(surface_case.name, *replay_scene, replay_scene->grid->all_blocks(), expected);
  }
}

// A range of some blocks: the passes write only the range, and the curvature reads the cells beside it.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(LiquidSurfaceSteps, RangeOfSomeBlocks_InEveryThreadOrder_MatchTheCpu) {
  for (const SurfaceCase& surface_case : BuildSurfaceCases()) {
    const std::unique_ptr<SurfaceScene> cpu_scene = BuildCpuScene(surface_case);
    const std::unique_ptr<SurfaceScene> replay_scene = BuildCpuScene(surface_case);
    ASSERT_NE(cpu_scene, nullptr) << surface_case.name;
    ASSERT_NE(replay_scene, nullptr) << surface_case.name;
    const std::uint32_t block_count = cpu_scene->grid->counts().cell_blocks;
    ASSERT_GE(block_count, 3U) << surface_case.name;
    const grid::CellBlockRange blocks = {.first_block = 1, .block_count = block_count / 2};
    const SurfaceCallResult expected = ApplyOnCpu(*cpu_scene, blocks);
    ASSERT_FALSE(expected.failure.has_value()) << surface_case.name;
    CheckEveryThreadOrder(surface_case.name + " range", *replay_scene, blocks, expected);
  }
}

// The cases that fail, each in another pass: the replay reports the CPU's failure, the first item of the first failing
// pass, whichever thread finishes last, and the step limit and the step duration for the last case.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(LiquidSurfaceSteps, FailingCases_ReportTheCpuFailureInEveryThreadOrder) {
  const std::vector<PressureError> expected_errors = {
      PressureError::kCellSplitBySolid,
      PressureError::kNotFinite,
      PressureError::kSurfaceDirectionUnclear,
      PressureError::kStepTooLongForSurfaceTension,
  };
  const std::vector<SurfaceCase> cases = BuildFailingSurfaceCases();
  ASSERT_EQ(cases.size(), expected_errors.size());
  for (std::size_t index = 0; index < cases.size(); ++index) {
    const SurfaceCase& surface_case = cases[index];
    const std::unique_ptr<SurfaceScene> cpu_scene = BuildCpuScene(surface_case);
    const std::unique_ptr<SurfaceScene> replay_scene = BuildCpuScene(surface_case);
    ASSERT_NE(cpu_scene, nullptr) << surface_case.name;
    ASSERT_NE(replay_scene, nullptr) << surface_case.name;
    const SurfaceCallResult expected = ApplyOnCpu(*cpu_scene, cpu_scene->grid->all_blocks());
    ASSERT_TRUE(expected.failure.has_value()) << surface_case.name;
    EXPECT_EQ(expected.failure->error, expected_errors[index]) << surface_case.name;
    CheckEveryThreadOrder(surface_case.name, *replay_scene, replay_scene->grid->all_blocks(), expected);
  }
}

// A key that no item holds is a state no input produces: the launch that reads the failure has no writer and the state
// keeps kInternalFault, in every thread order, for the first place past the last item of every pass.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(LiquidSurfaceSteps, KeyNoItemHolds_GivesInternalFaultWithNoWriter) {
  const std::vector<SurfaceCase> cases = BuildSurfaceCases();
  const std::unique_ptr<SurfaceScene> scene = BuildCpuScene(cases.front());
  ASSERT_NE(scene, nullptr);
  const std::unique_ptr<SurfaceReplay> replay = BuildSurfaceReplay(*scene);
  const std::uint64_t cell_count = ComputeCellItemCount(replay->call);
  const std::uint64_t face_count = ComputeFaceItemCount(replay->call);
  const std::vector<std::uint64_t> keys_past_the_last_item = {
      ComputeLiquidSurfaceFailureKey(kPassClipCells, cell_count),
      ComputeLiquidSurfaceFailureKey(kPassClipFacePieces, face_count),
      ComputeLiquidSurfaceFailureKey(kPassCellEighths, cell_count),
      ComputeLiquidSurfaceFailureKey(kPassFacePieceCentres, face_count),
      ComputeLiquidSurfaceFailureKey(kPassCurvature, cell_count),
  };
  for (const grid::LaunchOrder order : grid::kLaunchOrders) {
    for (const std::size_t thread_count : {std::size_t{0}, kSmallThreadCount}) {
      const grid::ReplayLaunch launch = {.order = order, .thread_count = thread_count};
      for (const std::uint64_t key : keys_past_the_last_item) {
        const FailureRead read = ReadFailureInReplay(*replay, launch, key);
        EXPECT_EQ(read.writer_count, 0U);
        EXPECT_EQ(read.failure_in_state.error, PressureError::kInternalFault);
      }
    }
  }
}

// A corner distance that is not finite fails every pass that reads it, and each pass names its own first item: the
// cell place in passes 1 and 3, the face place in passes 2 and 4. The key of one pass is no failure for another pass.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(LiquidSurfaceSteps, NotFiniteCorner_EveryPassNamesItsFirstItem) {
  const std::vector<SurfaceCase> cases = BuildSurfaceCases();
  const SurfaceCase& surface_case = cases[3];
  ASSERT_TRUE(surface_case.has_viscous_ingredient);
  const std::unique_ptr<SurfaceScene> scene = BuildCpuScene(surface_case);
  ASSERT_NE(scene, nullptr);
  std::unique_ptr<SurfaceReplay> replay = BuildSurfaceReplay(*scene);
  const std::size_t corner_count = std::size_t{replay->call.tables.block_count} * grid::kCornerPlacesPerBlock;
  std::vector<double> corners(corner_count);
  std::ranges::copy(std::span<const double>(replay->call.corner_distance_to_surface, corner_count), corners.begin());
  const grid::CellCorners corner_places = grid::FindCornerPlaces(replay->call.tables, grid::CellPlaceIndex{70});
  ASSERT_NE(corner_places.corners[3].value, grid::kNoIndex);
  corners[corner_places.corners[3].value] = std::numeric_limits<double>::quiet_NaN();
  replay->call.corner_distance_to_surface = corners.data();
  const grid::ReplayLaunch launch = {.order = grid::LaunchOrder::kReverse, .thread_count = 0};

  std::uint64_t first_cell_key = kNoFailureKey;
  std::uint64_t first_eighth_key = kNoFailureKey;
  grid::ApplyEveryThreadOfLaunch(ComputeCellItemCount(replay->call), launch, [&](std::size_t place) {
    const auto cell_place = static_cast<std::uint32_t>(place);
    first_cell_key = std::min(first_cell_key, ApplyClipCellAt(replay->call, cell_place));
    first_eighth_key = std::min(first_eighth_key, ApplyCellEighthAt(replay->call, cell_place));
    return true;
  });
  std::uint64_t first_piece_key = kNoFailureKey;
  std::uint64_t first_centre_key = kNoFailureKey;
  grid::ApplyEveryThreadOfLaunch(ComputeFaceItemCount(replay->call), launch, [&](std::size_t place) {
    const auto face_place = static_cast<std::uint32_t>(place);
    bool was_share_raised = false;
    first_piece_key = std::min(first_piece_key, ApplyClipFacePieceAt(replay->call, face_place, was_share_raised));
    first_centre_key = std::min(first_centre_key, ApplyFacePieceCentreAt(replay->call, face_place));
    return true;
  });

  ASSERT_NE(first_cell_key, kNoFailureKey);
  ASSERT_NE(first_eighth_key, kNoFailureKey);
  ASSERT_NE(first_piece_key, kNoFailureKey);
  ASSERT_NE(first_centre_key, kNoFailureKey);
  EXPECT_EQ(first_cell_key >> 56U, kPassClipCells);
  EXPECT_EQ(first_eighth_key >> 56U, kPassCellEighths);
  EXPECT_EQ(first_piece_key >> 56U, kPassClipFacePieces);
  EXPECT_EQ(first_centre_key >> 56U, kPassFacePieceCentres);
  const auto to_place = [](std::uint64_t key) {
    return static_cast<std::uint32_t>(key & (kFailureKeyItemLimit - 1));
  };
  // The cells that pass 1 and pass 3 read are the same, so both name one cell.
  EXPECT_EQ(to_place(first_cell_key), to_place(first_eighth_key));
  for (const std::uint64_t key : {first_cell_key, first_eighth_key}) {
    const auto pass = static_cast<std::uint32_t>(key >> 56U);
    const PressureFailure found =
        FindLiquidSurfaceFailureIfKeyMatches(replay->call, replay->curvature, pass, to_place(key), key);
    EXPECT_EQ(found.error, PressureError::kNotFinite);
    EXPECT_EQ(found.cell_index.value, to_place(key));
    const PressureFailure other_place =
        FindLiquidSurfaceFailureIfKeyMatches(replay->call, replay->curvature, pass, to_place(key) + 1, key);
    EXPECT_EQ(other_place.error, PressureError::kNone);
  }
  for (const std::uint64_t key : {first_piece_key, first_centre_key}) {
    const auto pass = static_cast<std::uint32_t>(key >> 56U);
    const PressureFailure found =
        FindLiquidSurfaceFailureIfKeyMatches(replay->call, replay->curvature, pass, to_place(key), key);
    EXPECT_EQ(found.error, PressureError::kNotFinite);
    EXPECT_EQ(found.face_piece_index.value, to_place(key));
  }
  // The key of one pass asked of the same place in another pass is no match.
  const PressureFailure wrong_pass = FindLiquidSurfaceFailureIfKeyMatches(
      replay->call,
      replay->curvature,
      kPassCellEighths,
      to_place(first_cell_key),
      first_cell_key
  );
  EXPECT_EQ(wrong_pass.error, PressureError::kNone);
}

// The step limit of a thread of pass 5: the cell's own limit, +infinity for a cell that is not a surface cell.
double ComputeStepLimitOfItem(const SurfaceReplay& replay, std::size_t item) {
  double step_limit = math::kPositiveInfinity;
  static_cast<void>(ApplyCurvatureAt(replay.call, replay.curvature, static_cast<std::uint32_t>(item), step_limit));
  return step_limit;
}

// The block minimum is exact only when it reads every warp. The case's smallest step limit lies at cell places that no
// thread of warp 0 of thread block 0 holds (a launch over 576 cell places, 9 cell blocks, gives each thread one item,
// and warp 0 holds places 0 to 31), while warp 0 itself holds surface cells with a larger limit, so a minimum that read
// warp 0 alone gives a larger limit than the CPU's. The CPU steps show that the scene has that property. A minimum that
// read thread block 0 alone is not caught here, since place 106 lies in it; `BlockReductions_AreExactOverAllThreads`
// catches it.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(LiquidSurfaceSteps, SmallestLimitBeyondFirstWarp_IsHeldOnlyByLaterWarps) {
  constexpr std::size_t kWarpSize = 32;
  bool has_case = false;
  for (const SurfaceCase& surface_case : BuildSurfaceCases()) {
    if (!surface_case.has_smallest_limit_beyond_first_warp) {
      continue;
    }
    has_case = true;
    const std::unique_ptr<SurfaceScene> scene = BuildCpuScene(surface_case);
    ASSERT_NE(scene, nullptr) << surface_case.name;
    const SurfaceCallResult expected = ApplyOnCpu(*scene, scene->grid->all_blocks());
    ASSERT_FALSE(expected.failure.has_value()) << surface_case.name;
    const std::unique_ptr<SurfaceReplay> replay = BuildSurfaceReplay(*scene);
    const std::size_t item_count = ComputeCellItemCount(replay->call);
    // Pass 5 reads the cells that pass 1 wrote.
    for (std::size_t item = 0; item < item_count; ++item) {
      static_cast<void>(ApplyClipCellAt(replay->call, static_cast<std::uint32_t>(item)));
    }
    ASSERT_GT(item_count, 2 * kWarpSize) << surface_case.name;
    double smallest_in_first_warp = math::kPositiveInfinity;
    double smallest_after_first_warp = math::kPositiveInfinity;
    for (std::size_t item = 0; item < item_count; ++item) {
      const double step_limit = ComputeStepLimitOfItem(*replay, item);
      double& smallest = item < kWarpSize ? smallest_in_first_warp : smallest_after_first_warp;
      smallest = std::min(smallest, step_limit);
    }
    EXPECT_TRUE(std::isfinite(smallest_in_first_warp)) << surface_case.name;
    EXPECT_LT(smallest_after_first_warp, smallest_in_first_warp) << surface_case.name;
    EXPECT_EQ(smallest_after_first_warp, expected.surface_tension_step_limit) << surface_case.name;
  }
  EXPECT_TRUE(has_case);
}

}  // namespace
}  // namespace fluidity::pressure
