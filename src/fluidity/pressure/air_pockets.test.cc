#include "fluidity/pressure/air_pockets.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <memory>
#include <numbers>
#include <queue>
#include <random>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/air_pocket_math.h"
#include "fluidity/pressure/air_pockets_internal.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/pressure/geometry_types.h"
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

// Gives the cell at `coord` the content `content` and `air_volume` m3 of air, the rest of its volume liquid. Its face
// pieces keep the air_open_area that WriteGeometry gave them: WriteAirBetweenCells opens one.
void WriteCellWithAir(AirScene& scene, grid::CellCoord coord, CellContent content, double air_volume) {
  scene.snapshot_arrays.stored->cells.data()[ToCellPlace(scene, coord)] = {
      .filled_volume = kAirCellVolume - air_volume,
      .air_volume = air_volume,
      .open_volume = kAirCellVolume,
      .content = content,
  };
}

// Opens the face piece between two cells that touch along an axis, `low_cell` on the low side, to air all over.
// clang-tidy: the two cells are two places of one kind, and the names say which is the low side.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
void WriteAirBetweenCells(AirScene& scene, grid::CellCoord low_cell, grid::CellCoord high_cell) {
  const grid::GridTables tables = scene.test_grid.grid.tables(RunOn::kCpu);
  const std::uint32_t low_place = ToCellPlace(scene, low_cell);
  const std::uint32_t high_place = ToCellPlace(scene, high_cell);
  const std::uint32_t face_place_count = tables.block_count * static_cast<std::uint32_t>(grid::kFacePlacesPerBlock);
  for (std::uint32_t place = 0; place < face_place_count; ++place) {
    if (tables.face_piece_kinds[place] != grid::FacePieceKind::kBetweenCells) {
      continue;
    }
    const grid::FacePlaceIndex face = {.value = place};
    if (grid::FindCellLow(tables, face).value == low_place && grid::FindCellHigh(tables, face).value == high_place) {
      scene.snapshot_arrays.stored->face_pieces.data()[place].air_open_area = kAirCellWidth * kAirCellWidth;
      return;
    }
  }
  ADD_FAILURE() << "no face piece between the two cells";
}

// Gives every cell of `box` the content kAir and `air_volume` m3 of air.
void WriteBoxWithAir(AirScene& scene, const CellBox& box, double air_volume) {
  for (int z = box.z_low; z <= box.z_high; ++z) {
    for (int y = box.y_low; y <= box.y_high; ++y) {
      for (int x = box.x_low; x <= box.x_high; ++x) {
        WriteCellWithAir(scene, {.x = x, .y = y, .z = z}, CellContent::kAir, air_volume);
      }
    }
  }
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
  // A ring of air at z = 1 around x 1..6, y 1..6, across the four blocks of the layer: one pocket of 20 cells whose
  // label is the cell (1, 1, 1). This test checks the result only; that the labels do not depend on the order of the
  // passes is the test of label_propagation.h, and RandomAirMasks_GivePocketsOfAFloodFill checks the pockets of many
  // shapes against a flood fill.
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

TEST(FindAirPockets, SurfaceCellBesideBubble_JoinsItsPocket) {
  // A bubble of 4 x 4 x 4 = 64 air cells at x, y, z 2..5. The cell (6, 2, 2) is a surface cell of the liquid: its
  // centre is in liquid, 0.49 cell volumes of it are air, and its face towards (5, 2, 2) is open to that air. The air
  // of the cell counts whatever holds its centre, so the pocket has 64.49 cell volumes. Next step the centre crosses
  // the surface: the cell holds kAir and 0.5 cell volumes, the pocket 64.5, and its pressure moves by a hair, not by
  // the 1,098 Pa that a pocket which ignored the surface cell's air would show.
  const std::unique_ptr<AirScene> scene = BuildAirScene();
  ASSERT_NE(scene, nullptr);
  const CellBox bubble = {.x_low = 2, .x_high = 5, .y_low = 2, .y_high = 5, .z_low = 2, .z_high = 5};
  WriteGeometry(*scene, {bubble});
  WriteCellWithAir(*scene, {.x = 6, .y = 2, .z = 2}, CellContent::kLiquid, 0.49 * kAirCellVolume);
  WriteAirBetweenCells(*scene, {.x = 5, .y = 2, .z = 2}, {.x = 6, .y = 2, .z = 2});

  const std::expected<AirPockets, PressureFailure> before = FindInScene(*scene, scene->first_copies);

  ASSERT_TRUE(before.has_value());
  ASSERT_EQ(before->pockets.size(), 1U);
  EXPECT_NEAR(before->pockets[0].air_volume, 64.49 * kAirCellVolume, kTolerance * 64.49 * kAirCellVolume);
  EXPECT_EQ(ReadPocketOfCell(*before, ToCellPlace(*scene, {.x = 6, .y = 2, .z = 2})), 0U);
  EXPECT_EQ(before->pockets[0].first_cell_index.value, ToCellPlace(*scene, {.x = 2, .y = 2, .z = 2}));
  ASSERT_EQ(before->pockets[0].blob_id, 1U);
  WriteGeometry(*scene, {bubble});
  WriteCellWithAir(*scene, {.x = 6, .y = 2, .z = 2}, CellContent::kAir, 0.5 * kAirCellVolume);
  WriteAirBetweenCells(*scene, {.x = 5, .y = 2, .z = 2}, {.x = 6, .y = 2, .z = 2});

  const std::expected<AirPockets, PressureFailure> after = FindInScene(*scene, scene->second_copies, &*before);

  ASSERT_TRUE(after.has_value());
  ASSERT_EQ(after->pockets.size(), 1U);
  EXPECT_NEAR(after->pockets[0].air_volume, 64.5 * kAirCellVolume, kTolerance * 64.5 * kAirCellVolume);
  const double expected_pressure = kAirAtmosphere * std::pow(64.49 / 64.5, kAirHeatRatio);
  EXPECT_NEAR(after->pockets[0].pressure, expected_pressure, kTolerance * expected_pressure);
  EXPECT_LT(std::abs(after->pockets[0].pressure - kAirAtmosphere), 50.0);
}

TEST(FindAirPockets, ThinAirChannelInLiquidCell_JoinsTwoBubbles) {
  // Two cubes of 2 x 2 x 2 air cells at x 1..2 and x 4..5 (y, z 1..2). The cell (3, 1, 1) between them holds liquid at
  // its centre and 0.2 cell volumes of air, a channel thinner than half a cell; its faces to (2, 1, 1) and (4, 1, 1)
  // are open to that air. The air joins the cubes into one pocket of 16.2 cell volumes.
  const std::unique_ptr<AirScene> scene = BuildAirScene();
  ASSERT_NE(scene, nullptr);
  WriteGeometry(
      *scene,
      {
          {.x_low = 1, .x_high = 2, .y_low = 1, .y_high = 2, .z_low = 1, .z_high = 2},
          {.x_low = 4, .x_high = 5, .y_low = 1, .y_high = 2, .z_low = 1, .z_high = 2},
      }
  );
  WriteCellWithAir(*scene, {.x = 3, .y = 1, .z = 1}, CellContent::kLiquid, 0.2 * kAirCellVolume);
  WriteAirBetweenCells(*scene, {.x = 2, .y = 1, .z = 1}, {.x = 3, .y = 1, .z = 1});
  WriteAirBetweenCells(*scene, {.x = 3, .y = 1, .z = 1}, {.x = 4, .y = 1, .z = 1});

  const std::expected<AirPockets, PressureFailure> result = FindInScene(*scene, scene->first_copies);

  ASSERT_TRUE(result.has_value());
  ASSERT_EQ(result->pockets.size(), 1U);
  EXPECT_NEAR(result->pockets[0].air_volume, 16.2 * kAirCellVolume, kTolerance * 16.2 * kAirCellVolume);
  EXPECT_EQ(ReadPocketOfCell(*result, ToCellPlace(*scene, {.x = 5, .y = 2, .z = 2})), 0U);
  EXPECT_EQ(ReadPocketOfCell(*result, ToCellPlace(*scene, {.x = 3, .y = 1, .z = 1})), 0U);
}

TEST(FindAirPockets, LiquidCellWithoutAir_JoinsNoPocket) {
  // As above, but the cell between the cubes holds no air: its faces are open, yet it is no air cell, so the cubes stay
  // two pockets and the cell is in none.
  const std::unique_ptr<AirScene> scene = BuildAirScene();
  ASSERT_NE(scene, nullptr);
  WriteGeometry(
      *scene,
      {
          {.x_low = 1, .x_high = 2, .y_low = 1, .y_high = 2, .z_low = 1, .z_high = 2},
          {.x_low = 4, .x_high = 5, .y_low = 1, .y_high = 2, .z_low = 1, .z_high = 2},
      }
  );
  WriteAirBetweenCells(*scene, {.x = 2, .y = 1, .z = 1}, {.x = 3, .y = 1, .z = 1});
  WriteAirBetweenCells(*scene, {.x = 3, .y = 1, .z = 1}, {.x = 4, .y = 1, .z = 1});

  const std::expected<AirPockets, PressureFailure> result = FindInScene(*scene, scene->first_copies);

  ASSERT_TRUE(result.has_value());
  EXPECT_EQ(result->pockets.size(), 2U);
  EXPECT_EQ(ReadPocketOfCell(*result, ToCellPlace(*scene, {.x = 3, .y = 1, .z = 1})), kNoAirPocket);
}

// The tracked bubble of 150 cells (x 1..6, y, z 1..5) that the split tests cut; blob_id 1, in `scene->first_copies`.
std::expected<AirPockets, PressureFailure> FindTrackedBubbleOf150(AirScene& scene) {
  WriteGeometry(scene, {{.x_low = 1, .x_high = 6, .y_low = 1, .y_high = 5, .z_low = 1, .z_high = 5}});
  return FindInScene(scene, scene.first_copies);
}

TEST(FindAirPockets, SplitBubbleWithLargerPartLast_LargerPartKeepsBlobId) {
  // The layer of liquid at x = 3 splits the bubble into x 1..2 (50 cells, pocket 0, the lowest first cell) and x 4..6
  // (75 cells, pocket 1). The larger part is the second pocket, so a rule that gives the blob_id to the first receiver
  // gives it to the wrong part: the larger part takes blob_id 1, the smaller one the next, 2. The shares are 0.4 and
  // 0.6 of 150 cell volumes: rest volumes 60 and 90.
  const std::unique_ptr<AirScene> scene = BuildAirScene();
  ASSERT_NE(scene, nullptr);
  const std::expected<AirPockets, PressureFailure> before = FindTrackedBubbleOf150(*scene);
  ASSERT_TRUE(before.has_value());
  ASSERT_EQ(before->pockets[0].blob_id, 1U);
  WriteGeometry(
      *scene,
      {
          {.x_low = 1, .x_high = 2, .y_low = 1, .y_high = 5, .z_low = 1, .z_high = 5},
          {.x_low = 4, .x_high = 6, .y_low = 1, .y_high = 5, .z_low = 1, .z_high = 5},
      }
  );

  const std::expected<AirPockets, PressureFailure> after = FindInScene(*scene, scene->second_copies, &*before);

  ASSERT_TRUE(after.has_value());
  ASSERT_EQ(after->pockets.size(), 2U);
  const AirPocket& smaller_part = after->pockets[0];
  const AirPocket& larger_part = after->pockets[1];
  EXPECT_NEAR(smaller_part.air_volume, 50 * kAirCellVolume, kTolerance * 50 * kAirCellVolume);
  EXPECT_NEAR(larger_part.air_volume, 75 * kAirCellVolume, kTolerance * 75 * kAirCellVolume);
  EXPECT_EQ(larger_part.blob_id, 1U);
  EXPECT_EQ(smaller_part.blob_id, 2U);
  EXPECT_EQ(after->history.next_blob_id, 3U);
  EXPECT_NEAR(smaller_part.rest_volume, 60 * kAirCellVolume, kTolerance * 60 * kAirCellVolume);
  EXPECT_NEAR(larger_part.rest_volume, 90 * kAirCellVolume, kTolerance * 90 * kAirCellVolume);
}

TEST(FindAirPockets, SplitBubbleWithVentedLargerPart_SmallerEnclosedPartKeepsBlobId) {
  // The layer at x = 4 splits the bubble. The left part reaches the open top (x 1..3, z 1..7: 105 cells, 75 of them in
  // the old bubble) and is vented; the right part (x 5..6, 50 cells) is enclosed and resolved. The left part has the
  // larger overlap, 75 cell volumes against 50, but a vented pocket cannot take the blob_id: the right part keeps it.
  // The gas goes 0.6 to the vent (history.vented) and 0.4 to the right part, whose rest volume is 60 cell volumes.
  const std::unique_ptr<AirScene> scene = BuildAirScene();
  ASSERT_NE(scene, nullptr);
  const std::expected<AirPockets, PressureFailure> before = FindTrackedBubbleOf150(*scene);
  ASSERT_TRUE(before.has_value());
  ASSERT_EQ(before->pockets[0].blob_id, 1U);
  WriteGeometry(
      *scene,
      {
          {.x_low = 1, .x_high = 3, .y_low = 1, .y_high = 5, .z_low = 1, .z_high = 7},
          {.x_low = 5, .x_high = 6, .y_low = 1, .y_high = 5, .z_low = 1, .z_high = 5},
      }
  );
  ApplySkyMarkOnTop(*scene);

  const std::expected<AirPockets, PressureFailure> after = FindInScene(*scene, scene->second_copies, &*before);

  ASSERT_TRUE(after.has_value());
  ASSERT_EQ(after->pockets.size(), 2U);
  EXPECT_EQ(after->pockets[0].pocket_class, AirPocketClass::kVented);
  EXPECT_EQ(after->pockets[0].blob_id, 0U);
  EXPECT_EQ(after->pockets[1].pocket_class, AirPocketClass::kEnclosed);
  EXPECT_EQ(after->pockets[1].blob_id, 1U);
  EXPECT_EQ(after->history.next_blob_id, 2U);
  EXPECT_NEAR(after->pockets[1].rest_volume, 60 * kAirCellVolume, kTolerance * 60 * kAirCellVolume);
  const double gas_amount = ComputeGasAmount(150 * kAirCellVolume, kAirAtmosphere, kAirHeatRatio);
  EXPECT_NEAR(after->history.vented, 0.6 * gas_amount, 1e-9 * gas_amount);
  EXPECT_EQ(after->history.too_small, 0.0);
  EXPECT_EQ(after->history.unmatched, 0.0);
}

TEST(FindAirPockets, OverlapWithShrunkenCells_UsesTheNewAirVolumeOfSharedCells) {
  // min_radius_in_cells is 1 so that the small parts are resolved. Last step: bubble A at x 1..3 (75 cells, 75 cell
  // volumes) and bubble B at x 5..6 (50 cells, 50), blob_id 1 and 2. This step: a layer at x = 2 is liquid, so A splits
  // into R1 (x = 1) and R2 (x 3..6), which also takes B. The cells at x = 3 and x 5..6 shrink to half a cell volume of
  // air, the cells at x = 4 are new. Every shared cell holds less than before, so the smaller of the old and the new
  // air_volume is the new one; the overlaps are
  //   A with R1: 25 x 1 = 25,  A with R2: 25 x 0.5 = 12.5,  B with R2: 50 x 0.5 = 25
  // (the old volumes would give 25, 25 and 50; the whole volume of R2, 62.5, gives other shares again). A shares its 75
  // out 25 / 37.5 and 12.5 / 37.5: 50 to R1 and 25 to R2; B's 50 all goes to R2. R1 keeps A's blob_id 1 (its overlap
  // is the larger of A's two), R2 takes B's, 2.
  const std::unique_ptr<AirScene> scene = BuildAirScene();
  ASSERT_NE(scene, nullptr);
  scene->settings.min_radius_in_cells = 1.0;
  WriteGeometry(
      *scene,
      {
          {.x_low = 1, .x_high = 3, .y_low = 1, .y_high = 5, .z_low = 1, .z_high = 5},
          {.x_low = 5, .x_high = 6, .y_low = 1, .y_high = 5, .z_low = 1, .z_high = 5},
      }
  );
  const std::expected<AirPockets, PressureFailure> before = FindInScene(*scene, scene->first_copies);
  ASSERT_TRUE(before.has_value());
  ASSERT_EQ(before->pockets.size(), 2U);
  ASSERT_EQ(before->pockets[0].blob_id, 1U);
  ASSERT_EQ(before->pockets[1].blob_id, 2U);
  WriteGeometry(
      *scene,
      {
          {.x_low = 1, .x_high = 1, .y_low = 1, .y_high = 5, .z_low = 1, .z_high = 5},
          {.x_low = 3, .x_high = 6, .y_low = 1, .y_high = 5, .z_low = 1, .z_high = 5},
      }
  );
  WriteBoxWithAir(
      *scene,
      {.x_low = 3, .x_high = 3, .y_low = 1, .y_high = 5, .z_low = 1, .z_high = 5},
      0.5 * kAirCellVolume
  );
  WriteBoxWithAir(
      *scene,
      {.x_low = 5, .x_high = 6, .y_low = 1, .y_high = 5, .z_low = 1, .z_high = 5},
      0.5 * kAirCellVolume
  );

  const std::expected<AirPockets, PressureFailure> after = FindInScene(*scene, scene->second_copies, &*before);

  ASSERT_TRUE(after.has_value());
  ASSERT_EQ(after->pockets.size(), 2U);
  const AirPocket& first_part = after->pockets[0];
  const AirPocket& second_part = after->pockets[1];
  EXPECT_NEAR(first_part.air_volume, 25 * kAirCellVolume, kTolerance * 25 * kAirCellVolume);
  EXPECT_NEAR(second_part.air_volume, 62.5 * kAirCellVolume, kTolerance * 62.5 * kAirCellVolume);
  EXPECT_NEAR(first_part.rest_volume, 50 * kAirCellVolume, 1e-9 * 50 * kAirCellVolume);
  EXPECT_NEAR(second_part.rest_volume, 75 * kAirCellVolume, 1e-9 * 75 * kAirCellVolume);
  EXPECT_EQ(first_part.blob_id, 1U);
  EXPECT_EQ(second_part.blob_id, 2U);
  EXPECT_EQ(after->history.next_blob_id, 3U);
  const double expected_first_pressure = kAirAtmosphere * std::pow(50.0 / 25.0, kAirHeatRatio);
  EXPECT_NEAR(first_part.pressure, expected_first_pressure, 1e-9 * expected_first_pressure);
}

TEST(FindAirPockets, LargestOverlapIntoUnresolvedPocket_LeavesTheBlobIdToTheResolvedReceiver) {
  // min_radius_in_cells is 1 (a pocket of 3 cell volumes has the radius 0.9 widths: not resolved; one of 8 has 1.24).
  // Last step: a tracked bubble of 8 cells, x 1..4, y 1..2, z = 1, blob_id 1. This step a layer at x = 3 and the cell
  // (2, 2, 1) are liquid, so the bubble becomes
  //   U: the cells (1, 1, 1), (1, 2, 1), (2, 1, 1): 3 cell volumes, not resolved, overlap 3 with the old bubble;
  //   R: the cells (4, 1, 1), (4, 2, 1) of the old bubble, overlap 2, and 60 new cells (x 4..6, y 1..5, z 2..5):
  //      62 cell volumes, resolved.
  // U has the largest overlap but is not resolved, so it cannot take the blob_id: R, whose overlap is smaller and whose
  // total volume is larger because it grew into new cells, keeps blob_id 1 (the next id stays 2). The gas of 8 cell
  // volumes goes 3 / 5 to history.too_small and 2 / 5 to R: its rest volume is 3.2 cell volumes.
  const std::unique_ptr<AirScene> scene = BuildAirScene();
  ASSERT_NE(scene, nullptr);
  scene->settings.min_radius_in_cells = 1.0;
  WriteGeometry(*scene, {{.x_low = 1, .x_high = 4, .y_low = 1, .y_high = 2, .z_low = 1, .z_high = 1}});
  const std::expected<AirPockets, PressureFailure> before = FindInScene(*scene, scene->first_copies);
  ASSERT_TRUE(before.has_value());
  ASSERT_EQ(before->pockets.size(), 1U);
  ASSERT_EQ(before->pockets[0].blob_id, 1U);
  WriteGeometry(
      *scene,
      {
          {.x_low = 1, .x_high = 1, .y_low = 1, .y_high = 2, .z_low = 1, .z_high = 1},
          {.x_low = 2, .x_high = 2, .y_low = 1, .y_high = 1, .z_low = 1, .z_high = 1},
          {.x_low = 4, .x_high = 4, .y_low = 1, .y_high = 2, .z_low = 1, .z_high = 1},
          {.x_low = 4, .x_high = 6, .y_low = 1, .y_high = 5, .z_low = 2, .z_high = 5},
      }
  );

  const std::expected<AirPockets, PressureFailure> after = FindInScene(*scene, scene->second_copies, &*before);

  ASSERT_TRUE(after.has_value());
  ASSERT_EQ(after->pockets.size(), 2U);
  const AirPocket& unresolved_part = after->pockets[0];
  const AirPocket& resolved_part = after->pockets[1];
  ASSERT_FALSE(unresolved_part.is_resolved);
  ASSERT_TRUE(resolved_part.is_resolved);
  EXPECT_NEAR(unresolved_part.air_volume, 3 * kAirCellVolume, kTolerance * 3 * kAirCellVolume);
  EXPECT_NEAR(resolved_part.air_volume, 62 * kAirCellVolume, kTolerance * 62 * kAirCellVolume);
  EXPECT_EQ(unresolved_part.blob_id, 0U);
  EXPECT_EQ(resolved_part.blob_id, 1U);
  EXPECT_EQ(after->history.next_blob_id, 2U);
  EXPECT_NEAR(resolved_part.rest_volume, 3.2 * kAirCellVolume, 1e-9 * 3.2 * kAirCellVolume);
  const double gas_amount = ComputeGasAmount(8 * kAirCellVolume, kAirAtmosphere, kAirHeatRatio);
  EXPECT_NEAR(after->history.too_small, 0.6 * gas_amount, 1e-9 * gas_amount);
}

TEST(FindAirPockets, StepLimitOfCompressedPocket_UsesItsCurrentPressure) {
  // The split of 150 cells into 75 and 50 compresses each part to 1.2^1.4 atmospheres. The limit of the part of 50
  // cells, of radius cbrt(3 x 50 v / 4 pi), is 2.44e-3 s at that pressure and 2.77e-3 s at the atmosphere; a step
  // of 2.6e-3 s is too long for the first only.
  const std::unique_ptr<AirScene> scene = BuildAirScene();
  ASSERT_NE(scene, nullptr);
  const std::expected<AirPockets, PressureFailure> before = FindTrackedBubbleOf150(*scene);
  ASSERT_TRUE(before.has_value());
  WriteGeometry(
      *scene,
      {
          {.x_low = 1, .x_high = 3, .y_low = 1, .y_high = 5, .z_low = 1, .z_high = 5},
          {.x_low = 5, .x_high = 6, .y_low = 1, .y_high = 5, .z_low = 1, .z_high = 5},
      }
  );
  scene->snapshot_arrays.step_duration = 2.6e-3;

  const std::expected<AirPockets, PressureFailure> after = FindInScene(*scene, scene->second_copies, &*before);

  ASSERT_FALSE(after.has_value());
  EXPECT_EQ(after.error().error, PressureError::kStepTooLongForAirPocket);
  EXPECT_EQ(after.error().cell_index.value, ToCellPlace(*scene, {.x = 5, .y = 1, .z = 1}));
  const double radius = ComputeEquivalentRadius(50 * kAirCellVolume);
  const double pressure = kAirAtmosphere * std::pow(1.2, kAirHeatRatio);
  const double expected_limit = ComputeAirPocketStepLimit(radius, kAirLightestDensity, pressure, kAirHeatRatio);
  EXPECT_NEAR(after.error().limit, expected_limit, 1e-9 * expected_limit);
  EXPECT_NEAR(expected_limit, 2.44e-3, 0.01e-3);
}

TEST(FindAirPockets, CommittedGasAtOtherPressure_CarriesItsAmountNotItsVolume) {
  // The committed pocket (x 1..3, 75 cells) holds 30 cell volumes at 2 atmospheres. Its gas amount is that of
  // 30 x 2^(1 / 1.4) = 49.2 cell volumes at the atmosphere, which is the rest volume the same pocket has this step (the
  // gas is stored at the atmosphere), so its pressure is 101325 x (49.2 / 75)^1.4 Pa.
  const std::unique_ptr<AirScene> scene = BuildAirScene();
  ASSERT_NE(scene, nullptr);
  const AirCells bubble = {{.x_low = 1, .x_high = 3, .y_low = 1, .y_high = 5, .z_low = 1, .z_high = 5}};
  WriteGeometry(*scene, bubble);
  const std::expected<AirPockets, PressureFailure> before = FindInScene(*scene, scene->first_copies);
  ASSERT_TRUE(before.has_value());
  ASSERT_EQ(before->pockets.size(), 1U);
  std::vector<AirPocket> committed_pockets;
  committed_pockets.reserve(before->pockets.size());
  for (const AirPocket& pocket : before->pockets) {
    committed_pockets.push_back(pocket);
  }
  ASSERT_EQ(committed_pockets[0].blob_id, 1U);
  committed_pockets[0].rest_volume = 30 * kAirCellVolume;
  committed_pockets[0].rest_pressure = 2 * kAirAtmosphere;
  AirPockets committed = *before;
  committed.pockets = committed_pockets;

  const std::expected<AirPockets, PressureFailure> after = FindInScene(*scene, scene->second_copies, &committed);

  ASSERT_TRUE(after.has_value());
  ASSERT_EQ(after->pockets.size(), 1U);
  const double expected_rest_volume = 30 * kAirCellVolume * std::pow(2.0, 1.0 / kAirHeatRatio);
  EXPECT_NEAR(after->pockets[0].rest_volume, expected_rest_volume, 1e-9 * expected_rest_volume);
  EXPECT_EQ(after->pockets[0].blob_id, 1U);
  const double expected_pressure =
      kAirAtmosphere * std::pow(expected_rest_volume / (75 * kAirCellVolume), kAirHeatRatio);
  EXPECT_NEAR(after->pockets[0].pressure, expected_pressure, 1e-9 * expected_pressure);
}

TEST(FindAirPockets, CommittedGasAmountThatOverflows_IsNotFiniteAtTheFirstCellOfThatPocket) {
  // Every committed value passes its check (finite and above 0), but the gas amount V p^(1 / 1.4) = 1e200 x 1e214 is
  // infinite. The failure names the first cell of the committed pocket, as the header says.
  const std::unique_ptr<AirScene> scene = BuildAirScene();
  ASSERT_NE(scene, nullptr);
  const AirCells bubble = {{.x_low = 1, .x_high = 3, .y_low = 1, .y_high = 5, .z_low = 1, .z_high = 5}};
  WriteGeometry(*scene, bubble);
  const std::expected<AirPockets, PressureFailure> before = FindInScene(*scene, scene->first_copies);
  ASSERT_TRUE(before.has_value());
  ASSERT_EQ(before->pockets.size(), 1U);
  std::vector<AirPocket> committed_pockets;
  committed_pockets.push_back(before->pockets[0]);
  ASSERT_EQ(committed_pockets[0].blob_id, 1U);
  committed_pockets[0].rest_volume = 1e200;
  committed_pockets[0].rest_pressure = 1e300;
  AirPockets committed = *before;
  committed.pockets = committed_pockets;

  const std::expected<AirPockets, PressureFailure> after = FindInScene(*scene, scene->second_copies, &committed);

  ASSERT_FALSE(after.has_value());
  EXPECT_EQ(after.error().error, PressureError::kNotFinite);
  EXPECT_EQ(after.error().cell_index.value, before->pockets[0].first_cell_index.value);
  EXPECT_EQ(after.error().cell_index.value, ToCellPlace(*scene, {.x = 1, .y = 1, .z = 1}));
}

TEST(FindAirPockets, RandomAirMasks_GivePocketsOfAFloodFill) {
  // A reference that shares no code with the passes: a flood fill over the 6 neighbours of the air cells of random
  // masks of 8 x 8 x 8 cells (45 percent air, three seeds). Its groups, ordered by smallest cell place, must be the
  // pockets, each cell's pocket_of_cell must be its group's index and each pocket's volume its cells' volume.
  for (const std::uint32_t seed : {1U, 2U, 3U}) {
    const std::unique_ptr<AirScene> scene = BuildAirScene({.x = 8, .y = 8, .z = 8}, 512);
    ASSERT_NE(scene, nullptr);
    std::mt19937 random_source(seed);
    std::vector<int> is_air(512, 0);
    AirCells air_cells;
    for (int index = 0; index < 512; ++index) {
      if (random_source() % 100U < 45U) {
        is_air[static_cast<std::size_t>(index)] = 1;
        const int x = index % 8;
        const int y = (index / 8) % 8;
        const int z = index / 64;
        air_cells.push_back({.x_low = x, .x_high = x, .y_low = y, .y_high = y, .z_low = z, .z_high = z});
      }
    }
    WriteGeometry(*scene, air_cells);

    const std::expected<AirPockets, PressureFailure> result = FindInScene(*scene, scene->first_copies);

    ASSERT_TRUE(result.has_value());
    std::vector<int> group_of(512, -1);
    std::vector<std::uint32_t> smallest_place_of_group;
    std::vector<int> cell_count_of_group;
    for (int start = 0; start < 512; ++start) {
      if (is_air[static_cast<std::size_t>(start)] == 0 || group_of[static_cast<std::size_t>(start)] >= 0) {
        continue;
      }
      const int group = static_cast<int>(smallest_place_of_group.size());
      smallest_place_of_group.push_back(kNoAirPocket);
      cell_count_of_group.push_back(0);
      std::queue<int> waiting;
      waiting.push(start);
      group_of[static_cast<std::size_t>(start)] = group;
      while (!waiting.empty()) {
        const int index = waiting.front();
        waiting.pop();
        const int x = index % 8;
        const int y = (index / 8) % 8;
        const int z = index / 64;
        const std::uint32_t place = ToCellPlace(*scene, {.x = x, .y = y, .z = z});
        smallest_place_of_group[static_cast<std::size_t>(group)] =
            std::min(smallest_place_of_group[static_cast<std::size_t>(group)], place);
        ++cell_count_of_group[static_cast<std::size_t>(group)];
        for (int step = 0; step < 6; ++step) {
          const int direction = step % 2 == 0 ? -1 : 1;
          const int next_x = x + (step / 2 == 0 ? direction : 0);
          const int next_y = y + (step / 2 == 1 ? direction : 0);
          const int next_z = z + (step / 2 == 2 ? direction : 0);
          if (next_x < 0 || next_x > 7 || next_y < 0 || next_y > 7 || next_z < 0 || next_z > 7) {
            continue;
          }
          const int next_index = next_x + (8 * next_y) + (64 * next_z);
          const auto next = static_cast<std::size_t>(next_index);
          if (is_air[next] != 0 && group_of[next] < 0) {
            group_of[next] = group;
            waiting.push(static_cast<int>(next));
          }
        }
      }
    }
    std::vector<std::uint32_t> places_in_order = smallest_place_of_group;
    std::ranges::sort(places_in_order);
    ASSERT_EQ(result->pockets.size(), places_in_order.size());
    for (std::size_t pocket = 0; pocket < places_in_order.size(); ++pocket) {
      EXPECT_EQ(result->pockets[pocket].first_cell_index.value, places_in_order[pocket]);
    }
    for (int index = 0; index < 512; ++index) {
      const std::uint32_t place = ToCellPlace(*scene, {.x = index % 8, .y = (index / 8) % 8, .z = index / 64});
      const int group = group_of[static_cast<std::size_t>(index)];
      if (group < 0) {
        EXPECT_EQ(ReadPocketOfCell(*result, place), kNoAirPocket);
        continue;
      }
      const auto found = std::ranges::find(places_in_order, smallest_place_of_group[static_cast<std::size_t>(group)]);
      const auto expected_pocket = static_cast<std::uint32_t>(found - places_in_order.begin());
      EXPECT_EQ(ReadPocketOfCell(*result, place), expected_pocket);
      const double expected_volume = cell_count_of_group[static_cast<std::size_t>(group)] * kAirCellVolume;
      EXPECT_NEAR(result->pockets[expected_pocket].air_volume, expected_volume, 1e-9 * expected_volume);
    }
  }
}

// The place of every active cell of `scene` whose block has the size level `size_level`.
std::vector<std::uint32_t> FindCellPlacesOfSizeLevel(const AirScene& scene, int size_level) {
  const grid::GridTables tables = scene.test_grid.grid.tables(RunOn::kCpu);
  std::vector<std::uint32_t> places;
  const std::uint32_t cell_place_count = tables.block_count * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  for (std::uint32_t place = 0; place < cell_place_count; ++place) {
    const grid::CellBlockIndex block = grid::ToCellBlockIndex(grid::CellPlaceIndex{.value = place});
    if (tables.cell_states[place] == grid::CellState::kActive
        && static_cast<int>(grid::ToSizeLevel(tables, block)) == size_level) {
      places.push_back(place);
    }
  }
  return places;
}

// Writes the geometry of a scene on any grid: the cells in `air_places` hold kAir and `air_volume_of_each` m3 of air,
// every other active cell holds liquid; a face piece between two cells is open to air when both hold air.
void WriteAirAtPlaces(AirScene& scene, const std::vector<std::uint32_t>& air_places, double air_volume_of_each) {
  const grid::GridTables tables = scene.test_grid.grid.tables(RunOn::kCpu);
  auto& cells = scene.snapshot_arrays.stored->cells;
  auto& face_pieces = scene.snapshot_arrays.stored->face_pieces;
  const std::uint32_t cell_place_count = tables.block_count * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  std::vector<std::uint8_t> holds_air(cell_place_count, 0);
  for (const std::uint32_t place : air_places) {
    holds_air[place] = 1;
  }
  for (std::uint32_t place = 0; place < cell_place_count; ++place) {
    if (tables.cell_states[place] != grid::CellState::kActive) {
      cells.data()[place] = CellGeometry{.content = CellContent::kSolid};
    } else if (holds_air[place] != 0) {
      cells.data()[place] = {
          .air_volume = air_volume_of_each,
          .open_volume = air_volume_of_each,
          .content = CellContent::kAir,
      };
    } else {
      cells.data()[place] = {
          .filled_volume = kAirCellVolume,
          .open_volume = kAirCellVolume,
          .content = CellContent::kLiquid,
      };
    }
  }
  const std::uint32_t face_place_count = tables.block_count * static_cast<std::uint32_t>(grid::kFacePlacesPerBlock);
  for (std::uint32_t place = 0; place < face_place_count; ++place) {
    face_pieces.data()[place] = FacePieceGeometry{};
    if (tables.face_piece_kinds[place] != grid::FacePieceKind::kBetweenCells) {
      continue;
    }
    const std::uint32_t cell_low = grid::FindCellLow(tables, {.value = place}).value;
    const std::uint32_t cell_high = grid::FindCellHigh(tables, {.value = place}).value;
    const bool is_air_on_both_sides = cell_low != grid::kNoIndex && cell_high != grid::kNoIndex
        && holds_air[cell_low] != 0 && holds_air[cell_high] != 0;
    const double area = kAirCellWidth * kAirCellWidth;
    face_pieces.data()[place] = {.open_area = area, .air_open_area = is_air_on_both_sides ? area : 0.0};
  }
  scene.snapshot_arrays.stored->arrays_step_try = kAirStepTry;
}

TEST(FindAirPockets, PocketWithABigCell_IsResolvedByTheWidthOfItsWidestCell) {
  // A grid of two size levels: big cells of 0.1 m, and the 8 big cells at the middle split into 64 small cells of
  // 0.05 m. min_radius_in_cells is 2 and every pocket holds 0.01414 m3 = 4/3 pi 0.15^3, so its radius is 0.15 m: enough
  // for small cells (0.10 m needed) and not for a pocket with a big cell in it (0.20 m needed).
  const contact::DomainBox split_box = {
      .low_corner = {.x = -0.2, .y = -0.2, .z = -0.2},
      .high_corner = {.x = 0.2, .y = 0.2, .z = 0.2},
  };
  constexpr double kPocketVolume = (4.0 / 3.0) * std::numbers::pi * 0.15 * 0.15 * 0.15;
  for (const bool has_big_cell : {false, true}) {
    auto built_grid =
        BuildTwoLevelGrid(RunOn::kCpu, {.x = -0.4, .y = -0.4, .z = -0.4}, 0.05, {.x = 4, .y = 4, .z = 4}, split_box);
    ASSERT_TRUE(built_grid.has_value());
    const std::unique_ptr<AirScene> scene = BuildAirSceneOnGrid(std::move(*built_grid), {.x = 8, .y = 8, .z = 8});
    ASSERT_NE(scene, nullptr);
    std::vector<std::uint32_t> air_places = FindCellPlacesOfSizeLevel(*scene, 1);
    ASSERT_EQ(air_places.size(), 64U);
    if (has_big_cell) {
      // A big cell that shares a face with a small cell.
      const grid::GridTables tables = scene->test_grid.grid.tables(RunOn::kCpu);
      const std::vector<std::uint32_t> big_places = FindCellPlacesOfSizeLevel(*scene, 0);
      std::uint32_t touching_big_place = grid::kNoIndex;
      const std::uint32_t face_place_count = tables.block_count * static_cast<std::uint32_t>(grid::kFacePlacesPerBlock);
      for (std::uint32_t place = 0; place < face_place_count && touching_big_place == grid::kNoIndex; ++place) {
        if (tables.face_piece_kinds[place] != grid::FacePieceKind::kBetweenCells) {
          continue;
        }
        const std::uint32_t cell_low = grid::FindCellLow(tables, {.value = place}).value;
        const std::uint32_t cell_high = grid::FindCellHigh(tables, {.value = place}).value;
        const bool is_low_big = std::ranges::find(big_places, cell_low) != big_places.end();
        const bool is_high_big = std::ranges::find(big_places, cell_high) != big_places.end();
        const bool is_low_small = std::ranges::find(air_places, cell_low) != air_places.end();
        const bool is_high_small = std::ranges::find(air_places, cell_high) != air_places.end();
        if (is_low_big && is_high_small) {
          touching_big_place = cell_low;
        } else if (is_high_big && is_low_small) {
          touching_big_place = cell_high;
        }
      }
      ASSERT_NE(touching_big_place, grid::kNoIndex);
      air_places.push_back(touching_big_place);
    }
    WriteAirAtPlaces(*scene, air_places, kPocketVolume / static_cast<double>(air_places.size()));

    const std::expected<AirPockets, PressureFailure> result = FindInScene(*scene, scene->first_copies);

    ASSERT_TRUE(result.has_value());
    ASSERT_EQ(result->pockets.size(), 1U);
    EXPECT_NEAR(result->pockets[0].air_volume, kPocketVolume, 1e-9 * kPocketVolume);
    EXPECT_EQ(result->pockets[0].is_resolved, !has_big_cell);
  }
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::pressure
