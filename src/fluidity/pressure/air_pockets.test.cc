#include "fluidity/pressure/air_pockets.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <memory>
#include <numbers>
#include <span>
#include <vector>

#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/air_pocket_math.h"
#include "fluidity/pressure/air_pockets_internal.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/pressure/liquid_surface.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/testing/air_pockets_scenes.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

constexpr double kTolerance = 1e-12;  // Relative: a few operations on doubles.

std::uint32_t ReadPocketOfCell(const AirPockets& result, std::uint32_t place) {
  return result.pocket_of_cell->data()[place];
}

// clang-tidy: each ASSERT_ and EXPECT_ adds to the complexity of a test body; the bodies are lines of checks.
// NOLINTBEGIN(readability-function-cognitive-complexity)

TEST(FindAirPockets, ClosedBubble_IsEnclosed) {
  const std::unique_ptr<AirScene> scene = BuildAirScene();
  ASSERT_NE(scene, nullptr);
  WriteGeometry(*scene, {{.x_low = 2, .x_high = 4, .y_low = 2, .y_high = 4, .z_low = 2, .z_high = 4}});

  const std::expected<AirPockets, PressureFailure> result = FindInScene(*scene, scene->first_copies);

  ASSERT_TRUE(result.has_value());
  ASSERT_EQ(result->pockets.size(), 1U);
  const AirPocket& pocket = result->pockets[0];
  EXPECT_EQ(pocket.pocket_class, AirPocketClass::kEnclosed);
  EXPECT_EQ(pocket.first_cell_index.value, ToCellPlace(*scene, {.x = 2, .y = 2, .z = 2}));
  EXPECT_NEAR(pocket.air_volume, 27 * kAirCellVolume, kTolerance * 27 * kAirCellVolume);
  // The 27 cells of the bubble belong to the pocket and nothing else does.
  std::size_t cells_in_the_pocket = 0;
  const std::uint32_t cell_place_count = scene->test_grid.grid.counts().cell_blocks * 64U;
  for (std::uint32_t place = 0; place < cell_place_count; ++place) {
    if (ReadPocketOfCell(*result, place) == 0) {
      ++cells_in_the_pocket;
    } else {
      EXPECT_EQ(ReadPocketOfCell(*result, place), kNoAirPocket);
    }
  }
  EXPECT_EQ(cells_in_the_pocket, 27U);
  EXPECT_EQ(result->history.next_blob_id, 1U);
}

TEST(FindAirPockets, BubbleUnderOpenTop_IsVented) {
  const std::unique_ptr<AirScene> scene = BuildAirScene();
  ASSERT_NE(scene, nullptr);
  WriteGeometry(*scene, {{.x_low = 2, .x_high = 4, .y_low = 2, .y_high = 4, .z_low = 5, .z_high = 7}});
  ApplySkyMarkOnTop(*scene);

  const std::expected<AirPockets, PressureFailure> result = FindInScene(*scene, scene->first_copies);

  ASSERT_TRUE(result.has_value());
  ASSERT_EQ(result->pockets.size(), 1U);
  EXPECT_EQ(result->pockets[0].pocket_class, AirPocketClass::kVented);
  EXPECT_EQ(result->pockets[0].pressure, kAirAtmosphere);
  EXPECT_EQ(result->pockets[0].pressure_above_atmosphere, 0.0);
  EXPECT_EQ(result->pockets[0].blob_id, 0U);
}

TEST(FindAirPockets, BubbleBesideMissingBlock_IsUnknownFrontier) {
  // The bubble touches the low x side of the grid, where no cell block is kept. No mark says that side leads to the
  // atmosphere, so nobody knows where the opening goes.
  const std::unique_ptr<AirScene> scene = BuildAirScene();
  ASSERT_NE(scene, nullptr);
  WriteGeometry(*scene, {{.x_low = 0, .x_high = 2, .y_low = 2, .y_high = 4, .z_low = 2, .z_high = 4}});

  const std::expected<AirPockets, PressureFailure> result = FindInScene(*scene, scene->first_copies);

  ASSERT_TRUE(result.has_value());
  ASSERT_EQ(result->pockets.size(), 1U);
  EXPECT_EQ(result->pockets[0].pocket_class, AirPocketClass::kUnknownFrontier);
  EXPECT_EQ(result->pockets[0].pressure, kAirAtmosphere);
}

TEST(FindAirPockets, TopOfDomainWithoutMark_IsUnknownFrontier) {
  // The same bubble as under the open top, with the top not marked: the mark alone decides between vent and frontier.
  const std::unique_ptr<AirScene> scene = BuildAirScene();
  ASSERT_NE(scene, nullptr);
  WriteGeometry(*scene, {{.x_low = 2, .x_high = 4, .y_low = 2, .y_high = 4, .z_low = 5, .z_high = 7}});

  const std::expected<AirPockets, PressureFailure> result = FindInScene(*scene, scene->first_copies);

  ASSERT_TRUE(result.has_value());
  ASSERT_EQ(result->pockets.size(), 1U);
  EXPECT_EQ(result->pockets[0].pocket_class, AirPocketClass::kUnknownFrontier);
}

// A pocket along the low x side and up to the top, and a closed pocket of 8 cells: the first has a vent and an unknown
// frontier, the second neither.
void WriteVentedAndEnclosedPockets(AirScene& scene) {
  WriteGeometry(
      scene,
      {
          {.x_low = 0, .x_high = 0, .y_low = 3, .y_high = 3, .z_low = 3, .z_high = 7},
          {.x_low = 5, .x_high = 6, .y_low = 5, .y_high = 6, .z_low = 1, .z_high = 2},
      }
  );
  ApplySkyMarkOnTop(scene);
}

TEST(FindAirPockets, PocketWithVentAndUnknownFrontier_IsVented) {
  const std::unique_ptr<AirScene> scene = BuildAirScene();
  ASSERT_NE(scene, nullptr);
  WriteVentedAndEnclosedPockets(*scene);

  const std::expected<AirPockets, PressureFailure> result = FindInScene(*scene, scene->first_copies);

  ASSERT_TRUE(result.has_value());
  ASSERT_EQ(result->pockets.size(), 2U);
  EXPECT_EQ(result->pockets[0].pocket_class, AirPocketClass::kVented);
  EXPECT_EQ(result->pockets[1].pocket_class, AirPocketClass::kEnclosed);
}

TEST(FindAirPockets, TwoPockets_AreOrderedByFirstCell) {
  const std::unique_ptr<AirScene> scene = BuildAirScene();
  ASSERT_NE(scene, nullptr);
  WriteVentedAndEnclosedPockets(*scene);

  const std::expected<AirPockets, PressureFailure> result = FindInScene(*scene, scene->first_copies);

  ASSERT_TRUE(result.has_value());
  ASSERT_EQ(result->pockets.size(), 2U);
  EXPECT_EQ(result->pockets[0].first_cell_index.value, ToCellPlace(*scene, {.x = 0, .y = 3, .z = 3}));
  EXPECT_EQ(result->pockets[1].first_cell_index.value, ToCellPlace(*scene, {.x = 5, .y = 5, .z = 1}));
  EXPECT_LT(result->pockets[0].first_cell_index.value, result->pockets[1].first_cell_index.value);
  EXPECT_EQ(ReadPocketOfCell(*result, ToCellPlace(*scene, {.x = 0, .y = 3, .z = 7})), 0U);
  EXPECT_EQ(ReadPocketOfCell(*result, ToCellPlace(*scene, {.x = 6, .y = 6, .z = 2})), 1U);
}

TEST(FindAirPockets, SmallPocket_IsNotResolvedAndAtAtmosphere) {
  // 27 cells: the radius is 0.093 m, below 2 widths of 0.05 m = 0.1 m.
  const std::unique_ptr<AirScene> scene = BuildAirScene();
  ASSERT_NE(scene, nullptr);
  WriteGeometry(*scene, {{.x_low = 2, .x_high = 4, .y_low = 2, .y_high = 4, .z_low = 2, .z_high = 4}});

  const std::expected<AirPockets, PressureFailure> result = FindInScene(*scene, scene->first_copies);

  ASSERT_TRUE(result.has_value());
  ASSERT_EQ(result->pockets.size(), 1U);
  const AirPocket& pocket = result->pockets[0];
  EXPECT_FALSE(pocket.is_resolved);
  EXPECT_EQ(pocket.pressure, kAirAtmosphere);
  EXPECT_EQ(pocket.pressure_above_atmosphere, 0.0);
  EXPECT_EQ(pocket.blob_id, 0U);
  EXPECT_EQ(pocket.rest_volume, 0.0);
  EXPECT_EQ(pocket.rest_pressure, 0.0);
  EXPECT_EQ(result->step_limit, std::numeric_limits<double>::infinity());
  EXPECT_EQ(result->history.next_blob_id, 1U);
}

TEST(FindAirPockets, NewResolvedEnclosedPocket_StartsAtAtmosphereWithNextBlobId) {
  // 4 x 4 x 4 cells: the radius is 0.124 m, at least 0.1 m.
  const std::unique_ptr<AirScene> scene = BuildAirScene();
  ASSERT_NE(scene, nullptr);
  WriteGeometry(*scene, {{.x_low = 2, .x_high = 5, .y_low = 2, .y_high = 5, .z_low = 2, .z_high = 5}});

  const std::expected<AirPockets, PressureFailure> result = FindInScene(*scene, scene->first_copies);

  ASSERT_TRUE(result.has_value());
  ASSERT_EQ(result->pockets.size(), 1U);
  const AirPocket& pocket = result->pockets[0];
  const double air_volume = 64 * kAirCellVolume;
  EXPECT_TRUE(pocket.is_resolved);
  EXPECT_EQ(pocket.blob_id, 1U);
  EXPECT_EQ(result->history.next_blob_id, 2U);
  EXPECT_EQ(pocket.rest_pressure, kAirAtmosphere);
  EXPECT_NEAR(pocket.rest_volume, air_volume, kTolerance * air_volume);
  EXPECT_NEAR(pocket.pressure, kAirAtmosphere, kTolerance * kAirAtmosphere);
  EXPECT_NEAR(pocket.pressure_above_atmosphere, 0.0, kTolerance * kAirAtmosphere);
  const double expected_limit = ComputeAirPocketStepLimit(
      ComputeEquivalentRadius(air_volume),
      kAirLightestDensity,
      pocket.pressure,
      kAirHeatRatio
  );
  EXPECT_NEAR(result->step_limit, expected_limit, kTolerance * expected_limit);
  EXPECT_EQ(result->history.vented, 0.0);
  EXPECT_EQ(result->history.too_small, 0.0);
  EXPECT_EQ(result->history.unmatched, 0.0);
}

TEST(FindAirPockets, StepLongerThanPocketLimit_IsStepTooLongForAirPocket) {
  const std::unique_ptr<AirScene> scene = BuildAirScene();
  ASSERT_NE(scene, nullptr);
  WriteGeometry(*scene, {{.x_low = 2, .x_high = 5, .y_low = 2, .y_high = 5, .z_low = 2, .z_high = 5}});
  scene->snapshot_arrays.step_duration = 0.01;

  const std::expected<AirPockets, PressureFailure> result = FindInScene(*scene, scene->first_copies);

  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().error, PressureError::kStepTooLongForAirPocket);
  EXPECT_EQ(result.error().cell_index.value, ToCellPlace(*scene, {.x = 2, .y = 2, .z = 2}));
  EXPECT_EQ(result.error().magnitude, 0.01);
  EXPECT_NEAR(result.error().limit, 3.0e-3, 0.1e-3);
}

TEST(FindAirPockets, SplitBubble_LargerPartKeepsBlobId) {
  // One bubble of 6 x 5 x 5 = 150 cells (x 1..6) is tracked. Then a layer of liquid at x = 4 splits it into a part of
  // 3 x 25 = 75 cells (x 1..3) and a part of 2 x 25 = 50 cells (x 5..6); the 25 cells of the layer hold liquid now.
  // The overlaps are 75 and 50 cell volumes, so the gas shares are 0.6 and 0.4. Gas is stored at atmosphere pressure,
  // so the rest volumes are 0.6 x 150 = 90 and 0.4 x 150 = 60 cell volumes. The parts hold 75 and 50 cells of air,
  // so both are at 101325 x 1.2^1.4 Pa.
  const std::unique_ptr<AirScene> scene = BuildAirScene();
  ASSERT_NE(scene, nullptr);
  WriteGeometry(*scene, {{.x_low = 1, .x_high = 6, .y_low = 1, .y_high = 5, .z_low = 1, .z_high = 5}});
  const std::expected<AirPockets, PressureFailure> before = FindInScene(*scene, scene->first_copies);
  ASSERT_TRUE(before.has_value());
  ASSERT_EQ(before->pockets.size(), 1U);
  ASSERT_EQ(before->pockets[0].blob_id, 1U);
  WriteGeometry(
      *scene,
      {
          {.x_low = 1, .x_high = 3, .y_low = 1, .y_high = 5, .z_low = 1, .z_high = 5},
          {.x_low = 5, .x_high = 6, .y_low = 1, .y_high = 5, .z_low = 1, .z_high = 5},
      }
  );

  const std::expected<AirPockets, PressureFailure> after = FindInScene(*scene, scene->second_copies, &*before);

  ASSERT_TRUE(after.has_value());
  ASSERT_EQ(after->pockets.size(), 2U);
  const AirPocket& larger_part = after->pockets[0];
  const AirPocket& smaller_part = after->pockets[1];
  EXPECT_EQ(larger_part.first_cell_index.value, ToCellPlace(*scene, {.x = 1, .y = 1, .z = 1}));
  EXPECT_NEAR(larger_part.air_volume, 75 * kAirCellVolume, kTolerance * 75 * kAirCellVolume);
  EXPECT_NEAR(smaller_part.air_volume, 50 * kAirCellVolume, kTolerance * 50 * kAirCellVolume);
  EXPECT_EQ(larger_part.blob_id, 1U);
  EXPECT_EQ(smaller_part.blob_id, 2U);
  EXPECT_EQ(after->history.next_blob_id, 3U);
  EXPECT_TRUE(larger_part.is_resolved);
  EXPECT_TRUE(smaller_part.is_resolved);
  EXPECT_NEAR(larger_part.rest_volume, 90 * kAirCellVolume, kTolerance * 90 * kAirCellVolume);
  EXPECT_NEAR(smaller_part.rest_volume, 60 * kAirCellVolume, kTolerance * 60 * kAirCellVolume);
  EXPECT_EQ(larger_part.rest_pressure, kAirAtmosphere);
  const double expected_pressure = kAirAtmosphere * std::pow(1.2, kAirHeatRatio);
  EXPECT_NEAR(larger_part.pressure, expected_pressure, kTolerance * expected_pressure);
  EXPECT_NEAR(smaller_part.pressure, expected_pressure, kTolerance * expected_pressure);
  EXPECT_NEAR(
      larger_part.pressure_above_atmosphere,
      expected_pressure - kAirAtmosphere,
      kTolerance * expected_pressure
  );
  EXPECT_EQ(after->history.vented, 0.0);
  EXPECT_EQ(after->history.too_small, 0.0);
  EXPECT_EQ(after->history.unmatched, 0.0);
}

// Two tracked bubbles of 75 cells (x 1..3, blob_id 1) and 50 cells (x 5..6, blob_id 2), then the layer at x = 4 turns
// into air: one pocket of 150 cells. Returns the pocket of the second step; `scene->first_copies` holds the first.
struct MergeOfTwoBubbles {
  std::expected<AirPockets, PressureFailure> before;
  std::expected<AirPockets, PressureFailure> after;
};

MergeOfTwoBubbles BuildMergeOfTwoBubbles(AirScene& scene) {
  WriteGeometry(
      scene,
      {
          {.x_low = 1, .x_high = 3, .y_low = 1, .y_high = 5, .z_low = 1, .z_high = 5},
          {.x_low = 5, .x_high = 6, .y_low = 1, .y_high = 5, .z_low = 1, .z_high = 5},
      }
  );
  MergeOfTwoBubbles merge = {.before = FindInScene(scene, scene.first_copies), .after = {}};
  if (!merge.before.has_value()) {
    return merge;
  }
  WriteGeometry(scene, {{.x_low = 1, .x_high = 6, .y_low = 1, .y_high = 5, .z_low = 1, .z_high = 5}});
  merge.after = FindInScene(scene, scene.second_copies, &*merge.before);
  return merge;
}

TEST(FindAirPockets, MergedBubbles_KeepBlobIdOfLargerOverlap) {
  // Both nominate the merged pocket; the overlap with the first, 75 cells, is the larger, so the pocket keeps
  // blob_id 1. The history stays empty and the next blob_id is the one after the two bubbles'.
  const std::unique_ptr<AirScene> scene = BuildAirScene();
  ASSERT_NE(scene, nullptr);

  const MergeOfTwoBubbles merge = BuildMergeOfTwoBubbles(*scene);

  ASSERT_TRUE(merge.before.has_value());
  ASSERT_EQ(merge.before->pockets.size(), 2U);
  EXPECT_EQ(merge.before->pockets[0].blob_id, 1U);
  EXPECT_EQ(merge.before->pockets[1].blob_id, 2U);
  ASSERT_TRUE(merge.after.has_value());
  ASSERT_EQ(merge.after->pockets.size(), 1U);
  EXPECT_EQ(merge.after->pockets[0].blob_id, 1U);
  EXPECT_EQ(merge.after->history.next_blob_id, 3U);
  EXPECT_EQ(merge.after->history.vented, 0.0);
  EXPECT_EQ(merge.after->history.too_small, 0.0);
  EXPECT_EQ(merge.after->history.unmatched, 0.0);
}

TEST(FindAirPockets, MergedBubbles_GasAmountsAdd) {
  // (75 + 50) cell volumes of gas at atmosphere pressure now fill 150 cells: the pressure is 101325 (125 / 150)^1.4 Pa.
  const std::unique_ptr<AirScene> scene = BuildAirScene();
  ASSERT_NE(scene, nullptr);

  const MergeOfTwoBubbles merge = BuildMergeOfTwoBubbles(*scene);

  ASSERT_TRUE(merge.after.has_value());
  ASSERT_EQ(merge.after->pockets.size(), 1U);
  const AirPocket& merged = merge.after->pockets[0];
  EXPECT_NEAR(merged.rest_volume, 125 * kAirCellVolume, kTolerance * 125 * kAirCellVolume);
  EXPECT_EQ(merged.rest_pressure, kAirAtmosphere);
  const double expected_pressure = kAirAtmosphere * std::pow(125.0 / 150.0, kAirHeatRatio);
  EXPECT_NEAR(merged.pressure, expected_pressure, kTolerance * expected_pressure);
  EXPECT_NEAR(merged.pressure_above_atmosphere, expected_pressure - kAirAtmosphere, kTolerance * kAirAtmosphere);
}

TEST(FindAirPockets, MergedBubblesOfEqualOverlap_KeepLowerBlobId) {
  // Three steps. Step 1: the bubble at x 5..6 is tracked, blob_id 1. Step 2: it stays and a bubble at x 1..2 appears
  // beside it, blob_id 2; the new bubble has the lower first cell, so it is pocket 0 with the larger blob_id. Step 3:
  // the layer at x 3..4 turns into air: both bubbles overlap the merged pocket in 50 cells. The tie goes to the lower
  // blob_id, 1, though the pocket with blob_id 2 comes first in the order of pockets.
  const std::unique_ptr<AirScene> scene = BuildAirScene();
  ASSERT_NE(scene, nullptr);
  const CellBox right_bubble = {.x_low = 5, .x_high = 6, .y_low = 1, .y_high = 5, .z_low = 1, .z_high = 5};
  const CellBox left_bubble = {.x_low = 1, .x_high = 2, .y_low = 1, .y_high = 5, .z_low = 1, .z_high = 5};
  WriteGeometry(*scene, {right_bubble});
  const std::expected<AirPockets, PressureFailure> first_step = FindInScene(*scene, scene->first_copies);
  ASSERT_TRUE(first_step.has_value());
  ASSERT_EQ(first_step->pockets.size(), 1U);
  ASSERT_EQ(first_step->pockets[0].blob_id, 1U);
  WriteGeometry(*scene, {left_bubble, right_bubble});
  const std::expected<AirPockets, PressureFailure> second_step =
      FindInScene(*scene, scene->second_copies, &*first_step);
  ASSERT_TRUE(second_step.has_value());
  ASSERT_EQ(second_step->pockets.size(), 2U);
  ASSERT_EQ(second_step->pockets[0].blob_id, 2U);
  ASSERT_EQ(second_step->pockets[1].blob_id, 1U);
  WriteGeometry(*scene, {{.x_low = 1, .x_high = 6, .y_low = 1, .y_high = 5, .z_low = 1, .z_high = 5}});

  const std::expected<AirPockets, PressureFailure> third_step = FindInScene(*scene, scene->first_copies, &*second_step);

  ASSERT_TRUE(third_step.has_value());
  ASSERT_EQ(third_step->pockets.size(), 1U);
  EXPECT_EQ(third_step->pockets[0].blob_id, 1U);
  EXPECT_EQ(third_step->history.next_blob_id, 3U);
  EXPECT_NEAR(third_step->pockets[0].rest_volume, 100 * kAirCellVolume, kTolerance * 100 * kAirCellVolume);
}

TEST(FindAirPockets, RingOfAirAcrossBlocks_IsOnePocketLabelledByItsSmallestCell) {
  // A ring of air at z = 1 around x 1..6, y 1..6, across the four blocks of the layer. Its labels come from passes in
  // the order of face pieces, which meet the ring in blocks far from the smallest cell first.
  const std::unique_ptr<AirScene> scene = BuildAirScene();
  ASSERT_NE(scene, nullptr);
  WriteGeometry(
      *scene,
      {
          {.x_low = 1, .x_high = 6, .y_low = 1, .y_high = 1, .z_low = 1, .z_high = 1},
          {.x_low = 6, .x_high = 6, .y_low = 1, .y_high = 6, .z_low = 1, .z_high = 1},
          {.x_low = 1, .x_high = 6, .y_low = 6, .y_high = 6, .z_low = 1, .z_high = 1},
          {.x_low = 1, .x_high = 1, .y_low = 1, .y_high = 6, .z_low = 1, .z_high = 1},
      }
  );

  const std::expected<AirPockets, PressureFailure> result = FindInScene(*scene, scene->first_copies);

  ASSERT_TRUE(result.has_value());
  ASSERT_EQ(result->pockets.size(), 1U);
  std::uint32_t smallest_place = kNoAirPocket;
  std::size_t cells_in_the_pocket = 0;
  const std::uint32_t cell_place_count = scene->test_grid.grid.counts().cell_blocks * 64U;
  for (std::uint32_t place = cell_place_count; place > 0; --place) {
    if (ReadPocketOfCell(*result, place - 1) == 0) {
      smallest_place = place - 1;
      ++cells_in_the_pocket;
    }
  }
  EXPECT_EQ(cells_in_the_pocket, 20U);
  EXPECT_EQ(result->pockets[0].first_cell_index.value, smallest_place);
  EXPECT_EQ(smallest_place, ToCellPlace(*scene, {.x = 1, .y = 1, .z = 1}));
}

TEST(FindAirPockets, TrackedGasReachesFrontier_IsAirPocketFateUnknown) {
  const std::unique_ptr<AirScene> scene = BuildAirScene();
  ASSERT_NE(scene, nullptr);
  WriteGeometry(*scene, {{.x_low = 2, .x_high = 5, .y_low = 2, .y_high = 5, .z_low = 2, .z_high = 5}});
  const std::expected<AirPockets, PressureFailure> before = FindInScene(*scene, scene->first_copies);
  ASSERT_TRUE(before.has_value());
  ASSERT_EQ(before->pockets[0].blob_id, 1U);
  // The bubble grows to the low x side of the grid, which no mark says leads to the atmosphere.
  WriteGeometry(*scene, {{.x_low = 0, .x_high = 5, .y_low = 2, .y_high = 5, .z_low = 2, .z_high = 5}});

  const std::expected<AirPockets, PressureFailure> after = FindInScene(*scene, scene->second_copies, &*before);

  ASSERT_FALSE(after.has_value());
  EXPECT_EQ(after.error().error, PressureError::kAirPocketFateUnknown);
  EXPECT_EQ(after.error().cell_index.value, ToCellPlace(*scene, {.x = 0, .y = 2, .z = 2}));
  EXPECT_GT(after.error().magnitude, 0.0);
}

TEST(FindAirPockets, TrackedGasReachesVent_IsRecordedAsVented) {
  const std::unique_ptr<AirScene> scene = BuildAirScene();
  ASSERT_NE(scene, nullptr);
  WriteGeometry(*scene, {{.x_low = 2, .x_high = 5, .y_low = 2, .y_high = 5, .z_low = 2, .z_high = 5}});
  ApplySkyMarkOnTop(*scene);
  const std::expected<AirPockets, PressureFailure> before = FindInScene(*scene, scene->first_copies);
  ASSERT_TRUE(before.has_value());
  ASSERT_EQ(before->pockets[0].blob_id, 1U);
  // The bubble rises to the open top: all its gas goes to the vented pocket.
  WriteGeometry(*scene, {{.x_low = 2, .x_high = 5, .y_low = 2, .y_high = 5, .z_low = 2, .z_high = 7}});

  const std::expected<AirPockets, PressureFailure> after = FindInScene(*scene, scene->second_copies, &*before);

  ASSERT_TRUE(after.has_value());
  ASSERT_EQ(after->pockets.size(), 1U);
  EXPECT_EQ(after->pockets[0].pocket_class, AirPocketClass::kVented);
  EXPECT_EQ(after->pockets[0].blob_id, 0U);
  const double gas_amount = ComputeGasAmount(64 * kAirCellVolume, kAirAtmosphere, kAirHeatRatio);
  EXPECT_NEAR(after->history.vented, gas_amount, kTolerance * gas_amount);
  EXPECT_EQ(after->history.too_small, 0.0);
  EXPECT_EQ(after->history.unmatched, 0.0);
  EXPECT_EQ(after->history.next_blob_id, 2U);
}

TEST(FindAirPockets, TrackedGasInSmallPocket_IsRecordedAsTooSmall) {
  const std::unique_ptr<AirScene> scene = BuildAirScene();
  ASSERT_NE(scene, nullptr);
  WriteGeometry(*scene, {{.x_low = 2, .x_high = 5, .y_low = 2, .y_high = 5, .z_low = 2, .z_high = 5}});
  const std::expected<AirPockets, PressureFailure> before = FindInScene(*scene, scene->first_copies);
  ASSERT_TRUE(before.has_value());
  // The bubble shrinks to 8 cells: its radius 0.062 m is below 0.1 m.
  WriteGeometry(*scene, {{.x_low = 3, .x_high = 4, .y_low = 3, .y_high = 4, .z_low = 3, .z_high = 4}});

  const std::expected<AirPockets, PressureFailure> after = FindInScene(*scene, scene->second_copies, &*before);

  ASSERT_TRUE(after.has_value());
  ASSERT_EQ(after->pockets.size(), 1U);
  EXPECT_FALSE(after->pockets[0].is_resolved);
  EXPECT_EQ(after->pockets[0].blob_id, 0U);
  const double gas_amount = ComputeGasAmount(64 * kAirCellVolume, kAirAtmosphere, kAirHeatRatio);
  EXPECT_NEAR(after->history.too_small, gas_amount, kTolerance * gas_amount);
  EXPECT_EQ(after->history.vented, 0.0);
  EXPECT_EQ(after->history.unmatched, 0.0);
}

TEST(FindAirPockets, TrackedGasWithNoPocketLeft_IsRecordedAsUnmatched) {
  const std::unique_ptr<AirScene> scene = BuildAirScene();
  ASSERT_NE(scene, nullptr);
  WriteGeometry(*scene, {{.x_low = 2, .x_high = 5, .y_low = 2, .y_high = 5, .z_low = 2, .z_high = 5}});
  const std::expected<AirPockets, PressureFailure> before = FindInScene(*scene, scene->first_copies);
  ASSERT_TRUE(before.has_value());
  // The bubble is gone; a new one forms elsewhere and shares no cell with it.
  WriteGeometry(*scene, {{.x_low = 0, .x_high = 0, .y_low = 6, .y_high = 6, .z_low = 6, .z_high = 6}});

  const std::expected<AirPockets, PressureFailure> after = FindInScene(*scene, scene->second_copies, &*before);

  ASSERT_TRUE(after.has_value());
  const double gas_amount = ComputeGasAmount(64 * kAirCellVolume, kAirAtmosphere, kAirHeatRatio);
  EXPECT_NEAR(after->history.unmatched, gas_amount, kTolerance * gas_amount);
  EXPECT_EQ(after->history.vented, 0.0);
  EXPECT_EQ(after->history.too_small, 0.0);
}

TEST(FindAirPockets, TrackedGasCells_BelongToNoPocket) {
  // A line of 5 air cells with a cell of tracked gas in the middle: the gas cell is in no pocket and joins nothing, so
  // the two ends are two pockets.
  const std::unique_ptr<AirScene> scene = BuildAirScene();
  ASSERT_NE(scene, nullptr);
  WriteGeometry(*scene, {{.x_low = 1, .x_high = 5, .y_low = 3, .y_high = 3, .z_low = 3, .z_high = 3}});
  ApplyTrackedGas(*scene, {.x = 3, .y = 3, .z = 3});

  const std::expected<AirPockets, PressureFailure> result = FindInScene(*scene, scene->first_copies);

  ASSERT_TRUE(result.has_value());
  ASSERT_EQ(result->pockets.size(), 2U);
  EXPECT_EQ(ReadPocketOfCell(*result, ToCellPlace(*scene, {.x = 3, .y = 3, .z = 3})), kNoAirPocket);
  EXPECT_EQ(ReadPocketOfCell(*result, ToCellPlace(*scene, {.x = 1, .y = 3, .z = 3})), 0U);
  EXPECT_EQ(ReadPocketOfCell(*result, ToCellPlace(*scene, {.x = 2, .y = 3, .z = 3})), 0U);
  EXPECT_EQ(ReadPocketOfCell(*result, ToCellPlace(*scene, {.x = 4, .y = 3, .z = 3})), 1U);
  EXPECT_EQ(ReadPocketOfCell(*result, ToCellPlace(*scene, {.x = 5, .y = 3, .z = 3})), 1U);
  EXPECT_NEAR(result->pockets[0].air_volume, 2 * kAirCellVolume, kTolerance * kAirCellVolume);
  // The gas does not decide a class: each end is closed in by liquid and the gas.
  EXPECT_EQ(result->pockets[0].pocket_class, AirPocketClass::kEnclosed);
}

TEST(FindAirPockets, MorePocketsThanStorage_IsBadInput) {
  const std::unique_ptr<AirScene> scene = BuildAirScene({.x = 8, .y = 8, .z = 8}, 1);
  ASSERT_NE(scene, nullptr);
  WriteGeometry(
      *scene,
      {
          {.x_low = 1, .x_high = 2, .y_low = 1, .y_high = 2, .z_low = 1, .z_high = 2},
          {.x_low = 5, .x_high = 6, .y_low = 5, .y_high = 6, .z_low = 5, .z_high = 6},
      }
  );

  const std::expected<AirPockets, PressureFailure> result = FindInScene(*scene, scene->first_copies);

  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().error, PressureError::kBadInput);
  EXPECT_EQ(result.error().magnitude, 2.0);
  EXPECT_EQ(result.error().limit, 1.0);
}

TEST(FindAirPockets, StaleGeometry_IsWrongStageOrder) {
  const std::unique_ptr<AirScene> scene = BuildAirScene();
  ASSERT_NE(scene, nullptr);
  WriteGeometry(*scene, {{.x_low = 2, .x_high = 4, .y_low = 2, .y_high = 4, .z_low = 2, .z_high = 4}});
  scene->snapshot_arrays.stored->arrays_step_try = kAirStepTry + 1;

  const std::expected<AirPockets, PressureFailure> stale = FindInScene(*scene, scene->first_copies);

  ASSERT_FALSE(stale.has_value());
  EXPECT_EQ(stale.error().error, PressureError::kWrongStageOrder);

  scene->snapshot_arrays.stored->arrays_step_try = kAirStepTry;
  scene->snapshot_arrays.step_try = 0;
  const std::expected<AirPockets, PressureFailure> unwritten = FindInScene(*scene, scene->first_copies);

  ASSERT_FALSE(unwritten.has_value());
  EXPECT_EQ(unwritten.error().error, PressureError::kWrongStageOrder);
}

TEST(FindAirPockets, OutputsOfAnotherGridVersion_AreWrongGridVersion) {
  const std::unique_ptr<AirScene> scene = BuildAirScene();
  ASSERT_NE(scene, nullptr);
  WriteGeometry(*scene, {{.x_low = 2, .x_high = 4, .y_low = 2, .y_high = 4, .z_low = 2, .z_high = 4}});
  scene->first_copies.pocket_of_cell = grid::CellValues<std::uint32_t>();

  const std::expected<AirPockets, PressureFailure> result = FindInScene(*scene, scene->first_copies);

  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().error, PressureError::kWrongGridVersion);
}

TEST(FindAirPockets, BubbleFromTheLiquidSurface_IsEnclosed) {
  // The geometry of FindLiquidSurface for a spherical bubble of radius 0.12 m at the centre of the box: the cells
  // whose centre is in the bubble hold air, the cells on its surface hold liquid and some air.
  const std::unique_ptr<AirScene> scene = BuildAirScene();
  ASSERT_NE(scene, nullptr);
  const auto distance_to_surface = [](Vec3 position, const void* /*context*/) {
    const Vec3 offset = {.x = position.x - 0.2, .y = position.y - 0.2, .z = position.z - 0.2};
    return 0.12 - std::sqrt((offset.x * offset.x) + (offset.y * offset.y) + (offset.z * offset.z));
  };
  const auto distance_to_no_solid = [](Vec3 /*position*/, const void* /*context*/) {
    return 1.0;
  };
  auto surface = BuildSurfaceFromFunction(scene->test_grid.grid, distance_to_surface, nullptr, 0.0);
  auto solids = BuildSolidFromFunction(scene->test_grid.grid, distance_to_no_solid, nullptr, nullptr);
  ASSERT_TRUE(surface.has_value());
  ASSERT_TRUE(solids.has_value());
  const LiquidSurfaceInputs surface_inputs = {
      .grid = &scene->test_grid.grid,
      .blocks = scene->test_grid.grid.all_blocks(),
      .distance_to_surface = surface->distances(),
      .solids = solids->coverage(),
      .step_start_time = 0.0,
      .step_duration = kAirStepDuration,
      .lightest_density = kAirLightestDensity,
      .step_try = kAirStepTry,
  };
  const std::expected<GeometrySnapshot, PressureFailure> snapshot =
      FindLiquidSurface(surface_inputs, *scene->held.buffers);
  ASSERT_TRUE(snapshot.has_value());
  AirPocketInputs inputs = BuildInputs(*scene, nullptr);
  inputs.geometry = *snapshot;

  const std::expected<AirPockets, PressureFailure> result =
      FindAirPockets(inputs, BuildOutputs(scene->first_copies), *scene->held.buffers);

  ASSERT_TRUE(result.has_value());
  ASSERT_EQ(result->pockets.size(), 1U);
  EXPECT_EQ(result->pockets[0].pocket_class, AirPocketClass::kEnclosed);
  EXPECT_GT(result->pockets[0].air_volume, 0.0);
  EXPECT_LT(result->pockets[0].air_volume, (4.0 / 3.0) * std::numbers::pi * 0.12 * 0.12 * 0.12);
}

TEST(ApplyAirPocketIndexes, LabelsOfSmallestCells_GivePocketIndexesInAscendingOrder) {
  const std::vector<std::uint32_t> labels = {0, 0, kNoAirPocket, 3, 0, 3};
  std::vector<std::uint32_t> pocket_of_cell(labels.size(), 99);

  const std::expected<std::uint32_t, PressureFailure> count = ApplyAirPocketIndexes(labels, pocket_of_cell);

  ASSERT_TRUE(count.has_value());
  EXPECT_EQ(*count, 2U);
  EXPECT_EQ(pocket_of_cell, (std::vector<std::uint32_t>{0, 0, kNoAirPocket, 1, 0, 1}));
}

TEST(ApplyAirPocketIndexes, LabelsInVisitingOrder_AreNotTheSmallestCells) {
  // Cell 3 names cell 2, but cell 2 is labelled 1, not 2: labels that follow the order of a search are not the
  // smallest cell of each set.
  const std::vector<std::uint32_t> labels = {0, 1, 1, 2, 4, 2};
  std::vector<std::uint32_t> pocket_of_cell(labels.size(), 0);

  const std::expected<std::uint32_t, PressureFailure> count = ApplyAirPocketIndexes(labels, pocket_of_cell);

  ASSERT_FALSE(count.has_value());
  EXPECT_EQ(count.error().error, PressureError::kInternalFault);
  EXPECT_EQ(count.error().cell_index.value, 3U);
}

TEST(FindAirPockets, PrivateForm_LabelPastTheGrid_IsInternalFault) {
  const std::vector<std::uint32_t> labels = {0, 0, 9};
  std::vector<std::uint32_t> pocket_of_cell(labels.size(), 0);

  const std::expected<std::uint32_t, PressureFailure> count = ApplyAirPocketIndexes(labels, pocket_of_cell);

  ASSERT_FALSE(count.has_value());
  EXPECT_EQ(count.error().error, PressureError::kInternalFault);
  EXPECT_EQ(count.error().cell_index.value, 2U);
  EXPECT_EQ(count.error().magnitude, 9.0);
}

TEST(ApplyAirPocketIndexes, SpansOfDifferentSizes_AreBadInput) {
  const std::vector<std::uint32_t> labels = {0, 0, 0};
  std::vector<std::uint32_t> pocket_of_cell(2, 0);

  const std::expected<std::uint32_t, PressureFailure> count = ApplyAirPocketIndexes(labels, pocket_of_cell);

  ASSERT_FALSE(count.has_value());
  EXPECT_EQ(count.error().error, PressureError::kBadInput);
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::pressure
