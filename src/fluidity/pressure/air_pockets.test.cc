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
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/buffer.h"
#include "fluidity/base/memory_count.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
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
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

constexpr double kCellWidth = 0.05;  // m: 8 x 8 x 8 cells, 2 x 2 x 2 cell blocks.
constexpr double kCellVolume = kCellWidth * kCellWidth * kCellWidth;  // m3.
constexpr double kAtmosphere = 101325.0;  // Pa, absolute.
constexpr double kHeatRatio = 1.4;
constexpr double kLightestDensity = 1000.0;  // kg/m3, water.
constexpr double kStepDuration = 1e-3;  // s, below the limit of every pocket of these scenes.
constexpr std::uint64_t kStepTry = 7;
constexpr double kTolerance = 1e-12;  // Relative: a few operations on doubles.

// A block of cells by coordinate, ends included: the cells with x_low <= x <= x_high and so on.
struct CellBox {
  int x_low = 0;
  int x_high = 0;
  int y_low = 0;
  int y_high = 0;
  int z_low = 0;
  int z_high = 0;
};

// The cells that hold air. A cell outside every box holds liquid.
using AirCells = std::vector<CellBox>;

bool ComputeIsInBox(grid::CellCoord coord, const CellBox& box) {
  return coord.x >= box.x_low && coord.x <= box.x_high && coord.y >= box.y_low && coord.y <= box.y_high
      && coord.z >= box.z_low && coord.z <= box.z_high;
}

bool ComputeIsInAnyBox(grid::CellCoord coord, const AirCells& boxes) {
  return std::ranges::any_of(boxes, [coord](const CellBox& box) {
    return ComputeIsInBox(coord, box);
  });
}

// What a call of FindAirPockets writes: the pocket of each cell and the pockets.
struct TryCopies {
  grid::CellValues<std::uint32_t> pocket_of_cell;
  std::vector<AirPocket> pocket_storage;
};

// The grid with its geometry, the sky marks, the tracked gas, the buffers and the memory they live in.
struct Scene {
  grid::TestGrid test_grid;
  std::unique_ptr<RunMemory> run_memory;  // Declared before the values that are pieces of it.
  SnapshotArrays snapshot_arrays;
  grid::FaceValues<std::uint8_t> grid_edge_is_open_to_sky;
  grid::CellValues<std::uint8_t> holds_tracked_gas;
  TryCopies first_copies;
  TryCopies second_copies;
  PressureBuffersHeld held;
  bool has_gas = false;  // Whether the inputs give holds_tracked_gas.
  AirPocketSettings settings;
  double lightest_density = kLightestDensity;
};

BufferSizes BuildSizesForBlocks(std::uint32_t block_count) {
  return {
      .max_cells = block_count * 64,
      .max_face_pieces = block_count * 240,
      .max_corners = block_count * 125,
      .max_air_pockets = 8,
      .max_free_solids = 1,
  };
}

std::size_t ComputePieceBytes(std::uint32_t room, std::size_t places_per_block, std::size_t value_bytes) {
  return ComputeRunMemoryPieceBytes(std::size_t{room} * places_per_block * value_bytes);
}

std::unique_ptr<Scene> BuildScene(std::size_t pocket_storage_size = 8) {
  auto test_grid = BuildBoxGrid(RunOn::kCpu, {}, kCellWidth, {.x = 8, .y = 8, .z = 8});
  EXPECT_TRUE(test_grid.has_value());
  if (!test_grid.has_value()) {
    return nullptr;
  }
  const std::uint32_t block_count = test_grid->grid.counts().cell_blocks;
  const std::size_t byte_count = ComputePieceBytes(block_count, grid::kFacePlacesPerBlock, sizeof(std::uint8_t))
      + (3 * ComputePieceBytes(block_count, grid::kCellPlacesPerBlock, sizeof(std::uint32_t)));
  std::expected<RunMemory, BufferError> block = BuildRunMemory(RunOn::kCpu, byte_count);
  EXPECT_TRUE(block.has_value());
  if (!block.has_value()) {
    return nullptr;
  }
  auto run_memory = std::make_unique<RunMemory>(std::move(*block));
  auto snapshot = BuildEmptySnapshot(test_grid->grid, kStepDuration, kStepTry);
  auto sky = grid::BuildFaceValues<std::uint8_t>(test_grid->grid, *run_memory);
  auto gas = grid::BuildCellValues<std::uint8_t>(test_grid->grid, *run_memory);
  auto first = grid::BuildCellValues<std::uint32_t>(test_grid->grid, *run_memory);
  auto second = grid::BuildCellValues<std::uint32_t>(test_grid->grid, *run_memory);
  auto held = BuildHeldPressureBuffers(BuildSizesForBlocks(block_count), RunOn::kCpu);
  EXPECT_TRUE(snapshot.has_value() && sky.has_value() && gas.has_value() && first.has_value() && second.has_value());
  EXPECT_TRUE(held.has_value());
  if (!snapshot.has_value() || !sky.has_value() || !gas.has_value() || !first.has_value() || !second.has_value()
      || !held.has_value()) {
    return nullptr;
  }
  auto scene = std::make_unique<Scene>(Scene{
      .test_grid = std::move(*test_grid),
      .run_memory = std::move(run_memory),
      .snapshot_arrays = std::move(*snapshot),
      .grid_edge_is_open_to_sky = std::move(*sky),
      .holds_tracked_gas = std::move(*gas),
      .first_copies =
          {.pocket_of_cell = std::move(*first), .pocket_storage = std::vector<AirPocket>(pocket_storage_size)},
      .second_copies =
          {.pocket_of_cell = std::move(*second), .pocket_storage = std::vector<AirPocket>(pocket_storage_size)},
      .held = std::move(*held),
      .has_gas = false,
      .settings = {.atmosphere_pressure = kAtmosphere, .heat_ratio = kHeatRatio, .min_radius_in_cells = 2.0},
      .lightest_density = kLightestDensity,
  });
  const std::size_t cell_place_count = std::size_t{block_count} * grid::kCellPlacesPerBlock;
  for (std::size_t place = 0; place < cell_place_count; ++place) {
    scene->holds_tracked_gas.data()[place] = 0;
  }
  const std::size_t face_place_count = std::size_t{block_count} * grid::kFacePlacesPerBlock;
  for (std::size_t place = 0; place < face_place_count; ++place) {
    scene->grid_edge_is_open_to_sky.data()[place] = 0;
  }
  return scene;
}

// The place of the cell at `coord`.
std::uint32_t ToCellPlace(const Scene& scene, grid::CellCoord coord) {
  const grid::GridTables tables = scene.test_grid.grid.tables(RunOn::kCpu);
  return grid::FindCellPlace(tables, grid::ToCellId(grid::SizeLevel{0}, coord)).value;
}

// Writes the geometry of the scene: a cell of a box holds air (centre in air, no liquid), every other cell holds
// liquid. A face piece is open all over; its air_open_area is its area when every cell it touches holds air.
void WriteGeometry(Scene& scene, const AirCells& air_cells) {
  const grid::GridTables tables = scene.test_grid.grid.tables(RunOn::kCpu);
  auto& cells = scene.snapshot_arrays.stored->cells;
  auto& face_pieces = scene.snapshot_arrays.stored->face_pieces;
  const std::uint32_t cell_place_count = tables.block_count * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  for (std::uint32_t place = 0; place < cell_place_count; ++place) {
    if (tables.cell_states[place] != grid::CellState::kActive) {
      cells.data()[place] = CellGeometry{.content = CellContent::kSolid};
      continue;
    }
    const grid::CellCoord coord = grid::ToCellCoord(grid::ToCellId(tables, {.value = place}));
    if (ComputeIsInAnyBox(coord, air_cells)) {
      cells.data()[place] = {.air_volume = kCellVolume, .open_volume = kCellVolume, .content = CellContent::kAir};
    } else {
      cells.data()[place] = {.filled_volume = kCellVolume, .open_volume = kCellVolume, .content = CellContent::kLiquid};
    }
  }
  const std::uint32_t face_place_count = tables.block_count * static_cast<std::uint32_t>(grid::kFacePlacesPerBlock);
  for (std::uint32_t place = 0; place < face_place_count; ++place) {
    face_pieces.data()[place] = FacePieceGeometry{};
    if (tables.face_piece_kinds[place] == grid::FacePieceKind::kNotAPiece) {
      continue;
    }
    const grid::CellPlaceIndex cell_low = grid::FindCellLow(tables, {.value = place});
    const grid::CellPlaceIndex cell_high = grid::FindCellHigh(tables, {.value = place});
    const bool is_low_air =
        cell_low.value == grid::kNoIndex || cells.data()[cell_low.value].content == CellContent::kAir;
    const bool is_high_air =
        cell_high.value == grid::kNoIndex || cells.data()[cell_high.value].content == CellContent::kAir;
    const double area = kCellWidth * kCellWidth;
    face_pieces.data()[place] = {
        .open_area = area,
        .air_open_area = (is_low_air && is_high_air) ? area : 0.0,
    };
  }
  scene.snapshot_arrays.stored->arrays_step_try = kStepTry;
}

// Marks the face pieces on the high z side of the grid as open to the sky: the open top of the domain.
void ApplySkyMarkOnTop(Scene& scene) {
  const grid::GridTables tables = scene.test_grid.grid.tables(RunOn::kCpu);
  const std::uint32_t face_place_count = tables.block_count * static_cast<std::uint32_t>(grid::kFacePlacesPerBlock);
  for (std::uint32_t place = 0; place < face_place_count; ++place) {
    const bool is_top = tables.face_piece_kinds[place] == grid::FacePieceKind::kGridEdgeHigh
        && grid::ToAxis({.value = place}) == Axis::kZ;
    scene.grid_edge_is_open_to_sky.data()[place] = is_top ? 1 : 0;
  }
}

void ApplyTrackedGas(Scene& scene, grid::CellCoord coord) {
  scene.holds_tracked_gas.data()[ToCellPlace(scene, coord)] = 1;
  scene.has_gas = true;
}

AirPocketInputs BuildInputs(const Scene& scene, const AirPockets* committed) {
  return {
      .grid = &scene.test_grid.grid,
      .blocks = scene.test_grid.grid.all_blocks(),
      .geometry = scene.snapshot_arrays.snapshot(),
      .committed = committed,
      .grid_edge_is_open_to_sky = &scene.grid_edge_is_open_to_sky,
      .holds_tracked_gas = scene.has_gas ? &scene.holds_tracked_gas : nullptr,
      .settings = scene.settings,
      .lightest_density = scene.lightest_density,
  };
}

AirPocketArrays BuildOutputs(TryCopies& copies) {
  return {.pocket_of_cell = &copies.pocket_of_cell, .pocket_storage = std::span<AirPocket>(copies.pocket_storage)};
}

std::expected<AirPockets, PressureFailure>
FindInScene(Scene& scene, TryCopies& copies, const AirPockets* committed = nullptr) {
  return FindAirPockets(BuildInputs(scene, committed), BuildOutputs(copies), *scene.held.buffers);
}

std::uint32_t ReadPocketOfCell(const AirPockets& result, std::uint32_t place) {
  return result.pocket_of_cell->data()[place];
}

// clang-tidy: each ASSERT_ and EXPECT_ adds to the complexity of a test body; the bodies are lines of checks.
// NOLINTBEGIN(readability-function-cognitive-complexity)

TEST(FindAirPockets, ClosedBubble_IsEnclosed) {
  const std::unique_ptr<Scene> scene = BuildScene();
  ASSERT_NE(scene, nullptr);
  WriteGeometry(*scene, {{.x_low = 2, .x_high = 4, .y_low = 2, .y_high = 4, .z_low = 2, .z_high = 4}});

  const std::expected<AirPockets, PressureFailure> result = FindInScene(*scene, scene->first_copies);

  ASSERT_TRUE(result.has_value());
  ASSERT_EQ(result->pockets.size(), 1U);
  const AirPocket& pocket = result->pockets[0];
  EXPECT_EQ(pocket.pocket_class, AirPocketClass::kEnclosed);
  EXPECT_EQ(pocket.first_cell_index.value, ToCellPlace(*scene, {.x = 2, .y = 2, .z = 2}));
  EXPECT_NEAR(pocket.air_volume, 27 * kCellVolume, kTolerance * 27 * kCellVolume);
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
  const std::unique_ptr<Scene> scene = BuildScene();
  ASSERT_NE(scene, nullptr);
  WriteGeometry(*scene, {{.x_low = 2, .x_high = 4, .y_low = 2, .y_high = 4, .z_low = 5, .z_high = 7}});
  ApplySkyMarkOnTop(*scene);

  const std::expected<AirPockets, PressureFailure> result = FindInScene(*scene, scene->first_copies);

  ASSERT_TRUE(result.has_value());
  ASSERT_EQ(result->pockets.size(), 1U);
  EXPECT_EQ(result->pockets[0].pocket_class, AirPocketClass::kVented);
  EXPECT_EQ(result->pockets[0].pressure, kAtmosphere);
  EXPECT_EQ(result->pockets[0].pressure_above_atmosphere, 0.0);
  EXPECT_EQ(result->pockets[0].blob_id, 0U);
}

TEST(FindAirPockets, BubbleBesideMissingBlock_IsUnknownFrontier) {
  // The bubble touches the low x side of the grid, where no cell block is kept. No mark says that side leads to the
  // atmosphere, so nobody knows where the opening goes.
  const std::unique_ptr<Scene> scene = BuildScene();
  ASSERT_NE(scene, nullptr);
  WriteGeometry(*scene, {{.x_low = 0, .x_high = 2, .y_low = 2, .y_high = 4, .z_low = 2, .z_high = 4}});

  const std::expected<AirPockets, PressureFailure> result = FindInScene(*scene, scene->first_copies);

  ASSERT_TRUE(result.has_value());
  ASSERT_EQ(result->pockets.size(), 1U);
  EXPECT_EQ(result->pockets[0].pocket_class, AirPocketClass::kUnknownFrontier);
  EXPECT_EQ(result->pockets[0].pressure, kAtmosphere);
}

TEST(FindAirPockets, TopOfDomainWithoutMark_IsUnknownFrontier) {
  // The same bubble as under the open top, with the top not marked: the mark alone decides between vent and frontier.
  const std::unique_ptr<Scene> scene = BuildScene();
  ASSERT_NE(scene, nullptr);
  WriteGeometry(*scene, {{.x_low = 2, .x_high = 4, .y_low = 2, .y_high = 4, .z_low = 5, .z_high = 7}});

  const std::expected<AirPockets, PressureFailure> result = FindInScene(*scene, scene->first_copies);

  ASSERT_TRUE(result.has_value());
  ASSERT_EQ(result->pockets.size(), 1U);
  EXPECT_EQ(result->pockets[0].pocket_class, AirPocketClass::kUnknownFrontier);
}

// A pocket along the low x side and up to the top, and a closed pocket of 8 cells: the first has a vent and an unknown
// frontier, the second neither.
void WriteVentedAndEnclosedPockets(Scene& scene) {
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
  const std::unique_ptr<Scene> scene = BuildScene();
  ASSERT_NE(scene, nullptr);
  WriteVentedAndEnclosedPockets(*scene);

  const std::expected<AirPockets, PressureFailure> result = FindInScene(*scene, scene->first_copies);

  ASSERT_TRUE(result.has_value());
  ASSERT_EQ(result->pockets.size(), 2U);
  EXPECT_EQ(result->pockets[0].pocket_class, AirPocketClass::kVented);
  EXPECT_EQ(result->pockets[1].pocket_class, AirPocketClass::kEnclosed);
}

TEST(FindAirPockets, TwoPockets_AreOrderedByFirstCell) {
  const std::unique_ptr<Scene> scene = BuildScene();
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
  const std::unique_ptr<Scene> scene = BuildScene();
  ASSERT_NE(scene, nullptr);
  WriteGeometry(*scene, {{.x_low = 2, .x_high = 4, .y_low = 2, .y_high = 4, .z_low = 2, .z_high = 4}});

  const std::expected<AirPockets, PressureFailure> result = FindInScene(*scene, scene->first_copies);

  ASSERT_TRUE(result.has_value());
  ASSERT_EQ(result->pockets.size(), 1U);
  const AirPocket& pocket = result->pockets[0];
  EXPECT_FALSE(pocket.is_resolved);
  EXPECT_EQ(pocket.pressure, kAtmosphere);
  EXPECT_EQ(pocket.pressure_above_atmosphere, 0.0);
  EXPECT_EQ(pocket.blob_id, 0U);
  EXPECT_EQ(pocket.rest_volume, 0.0);
  EXPECT_EQ(pocket.rest_pressure, 0.0);
  EXPECT_EQ(result->step_limit, std::numeric_limits<double>::infinity());
  EXPECT_EQ(result->history.next_blob_id, 1U);
}

TEST(FindAirPockets, NewResolvedEnclosedPocket_StartsAtAtmosphereWithNextBlobId) {
  // 4 x 4 x 4 cells: the radius is 0.124 m, at least 0.1 m.
  const std::unique_ptr<Scene> scene = BuildScene();
  ASSERT_NE(scene, nullptr);
  WriteGeometry(*scene, {{.x_low = 2, .x_high = 5, .y_low = 2, .y_high = 5, .z_low = 2, .z_high = 5}});

  const std::expected<AirPockets, PressureFailure> result = FindInScene(*scene, scene->first_copies);

  ASSERT_TRUE(result.has_value());
  ASSERT_EQ(result->pockets.size(), 1U);
  const AirPocket& pocket = result->pockets[0];
  const double air_volume = 64 * kCellVolume;
  EXPECT_TRUE(pocket.is_resolved);
  EXPECT_EQ(pocket.blob_id, 1U);
  EXPECT_EQ(result->history.next_blob_id, 2U);
  EXPECT_EQ(pocket.rest_pressure, kAtmosphere);
  EXPECT_NEAR(pocket.rest_volume, air_volume, kTolerance * air_volume);
  EXPECT_NEAR(pocket.pressure, kAtmosphere, kTolerance * kAtmosphere);
  EXPECT_NEAR(pocket.pressure_above_atmosphere, 0.0, kTolerance * kAtmosphere);
  const double expected_limit =
      ComputeAirPocketStepLimit(ComputeEquivalentRadius(air_volume), kLightestDensity, pocket.pressure, kHeatRatio);
  EXPECT_NEAR(result->step_limit, expected_limit, kTolerance * expected_limit);
  EXPECT_EQ(result->history.vented, 0.0);
  EXPECT_EQ(result->history.too_small, 0.0);
  EXPECT_EQ(result->history.unmatched, 0.0);
}

TEST(FindAirPockets, StepLongerThanPocketLimit_IsStepTooLongForAirPocket) {
  const std::unique_ptr<Scene> scene = BuildScene();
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
  const std::unique_ptr<Scene> scene = BuildScene();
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
  EXPECT_NEAR(larger_part.air_volume, 75 * kCellVolume, kTolerance * 75 * kCellVolume);
  EXPECT_NEAR(smaller_part.air_volume, 50 * kCellVolume, kTolerance * 50 * kCellVolume);
  EXPECT_EQ(larger_part.blob_id, 1U);
  EXPECT_EQ(smaller_part.blob_id, 2U);
  EXPECT_EQ(after->history.next_blob_id, 3U);
  EXPECT_TRUE(larger_part.is_resolved);
  EXPECT_TRUE(smaller_part.is_resolved);
  EXPECT_NEAR(larger_part.rest_volume, 90 * kCellVolume, kTolerance * 90 * kCellVolume);
  EXPECT_NEAR(smaller_part.rest_volume, 60 * kCellVolume, kTolerance * 60 * kCellVolume);
  EXPECT_EQ(larger_part.rest_pressure, kAtmosphere);
  const double expected_pressure = kAtmosphere * std::pow(1.2, kHeatRatio);
  EXPECT_NEAR(larger_part.pressure, expected_pressure, kTolerance * expected_pressure);
  EXPECT_NEAR(smaller_part.pressure, expected_pressure, kTolerance * expected_pressure);
  EXPECT_NEAR(larger_part.pressure_above_atmosphere, expected_pressure - kAtmosphere, kTolerance * expected_pressure);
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

MergeOfTwoBubbles BuildMergeOfTwoBubbles(Scene& scene) {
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
  const std::unique_ptr<Scene> scene = BuildScene();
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
  const std::unique_ptr<Scene> scene = BuildScene();
  ASSERT_NE(scene, nullptr);

  const MergeOfTwoBubbles merge = BuildMergeOfTwoBubbles(*scene);

  ASSERT_TRUE(merge.after.has_value());
  ASSERT_EQ(merge.after->pockets.size(), 1U);
  const AirPocket& merged = merge.after->pockets[0];
  EXPECT_NEAR(merged.rest_volume, 125 * kCellVolume, kTolerance * 125 * kCellVolume);
  EXPECT_EQ(merged.rest_pressure, kAtmosphere);
  const double expected_pressure = kAtmosphere * std::pow(125.0 / 150.0, kHeatRatio);
  EXPECT_NEAR(merged.pressure, expected_pressure, kTolerance * expected_pressure);
  EXPECT_NEAR(merged.pressure_above_atmosphere, expected_pressure - kAtmosphere, kTolerance * kAtmosphere);
}

TEST(FindAirPockets, MergedBubblesOfEqualOverlap_KeepLowerBlobId) {
  // Three steps. Step 1: the bubble at x 5..6 is tracked, blob_id 1. Step 2: it stays and a bubble at x 1..2 appears
  // beside it, blob_id 2; the new bubble has the lower first cell, so it is pocket 0 with the larger blob_id. Step 3:
  // the layer at x 3..4 turns into air: both bubbles overlap the merged pocket in 50 cells. The tie goes to the lower
  // blob_id, 1, though the pocket with blob_id 2 comes first in the order of pockets.
  const std::unique_ptr<Scene> scene = BuildScene();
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
  EXPECT_NEAR(third_step->pockets[0].rest_volume, 100 * kCellVolume, kTolerance * 100 * kCellVolume);
}

TEST(FindAirPockets, RingOfAirAcrossBlocks_IsOnePocketLabelledByItsSmallestCell) {
  // A ring of air at z = 1 around x 1..6, y 1..6, across the four blocks of the layer. Its labels come from passes in
  // the order of face pieces, which meet the ring in blocks far from the smallest cell first.
  const std::unique_ptr<Scene> scene = BuildScene();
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
  const std::unique_ptr<Scene> scene = BuildScene();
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
  const std::unique_ptr<Scene> scene = BuildScene();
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
  const double gas_amount = ComputeGasAmount(64 * kCellVolume, kAtmosphere, kHeatRatio);
  EXPECT_NEAR(after->history.vented, gas_amount, kTolerance * gas_amount);
  EXPECT_EQ(after->history.too_small, 0.0);
  EXPECT_EQ(after->history.unmatched, 0.0);
  EXPECT_EQ(after->history.next_blob_id, 2U);
}

TEST(FindAirPockets, TrackedGasInSmallPocket_IsRecordedAsTooSmall) {
  const std::unique_ptr<Scene> scene = BuildScene();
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
  const double gas_amount = ComputeGasAmount(64 * kCellVolume, kAtmosphere, kHeatRatio);
  EXPECT_NEAR(after->history.too_small, gas_amount, kTolerance * gas_amount);
  EXPECT_EQ(after->history.vented, 0.0);
  EXPECT_EQ(after->history.unmatched, 0.0);
}

TEST(FindAirPockets, TrackedGasWithNoPocketLeft_IsRecordedAsUnmatched) {
  const std::unique_ptr<Scene> scene = BuildScene();
  ASSERT_NE(scene, nullptr);
  WriteGeometry(*scene, {{.x_low = 2, .x_high = 5, .y_low = 2, .y_high = 5, .z_low = 2, .z_high = 5}});
  const std::expected<AirPockets, PressureFailure> before = FindInScene(*scene, scene->first_copies);
  ASSERT_TRUE(before.has_value());
  // The bubble is gone; a new one forms elsewhere and shares no cell with it.
  WriteGeometry(*scene, {{.x_low = 0, .x_high = 0, .y_low = 6, .y_high = 6, .z_low = 6, .z_high = 6}});

  const std::expected<AirPockets, PressureFailure> after = FindInScene(*scene, scene->second_copies, &*before);

  ASSERT_TRUE(after.has_value());
  const double gas_amount = ComputeGasAmount(64 * kCellVolume, kAtmosphere, kHeatRatio);
  EXPECT_NEAR(after->history.unmatched, gas_amount, kTolerance * gas_amount);
  EXPECT_EQ(after->history.vented, 0.0);
  EXPECT_EQ(after->history.too_small, 0.0);
}

TEST(FindAirPockets, TrackedGasCells_BelongToNoPocket) {
  // A line of 5 air cells with a cell of tracked gas in the middle: the gas cell is in no pocket and joins nothing, so
  // the two ends are two pockets.
  const std::unique_ptr<Scene> scene = BuildScene();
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
  EXPECT_NEAR(result->pockets[0].air_volume, 2 * kCellVolume, kTolerance * kCellVolume);
  // The gas does not decide a class: each end is closed in by liquid and the gas.
  EXPECT_EQ(result->pockets[0].pocket_class, AirPocketClass::kEnclosed);
}

TEST(FindAirPockets, MorePocketsThanStorage_IsBadInput) {
  const std::unique_ptr<Scene> scene = BuildScene(1);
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
  const std::unique_ptr<Scene> scene = BuildScene();
  ASSERT_NE(scene, nullptr);
  WriteGeometry(*scene, {{.x_low = 2, .x_high = 4, .y_low = 2, .y_high = 4, .z_low = 2, .z_high = 4}});
  scene->snapshot_arrays.stored->arrays_step_try = kStepTry + 1;

  const std::expected<AirPockets, PressureFailure> stale = FindInScene(*scene, scene->first_copies);

  ASSERT_FALSE(stale.has_value());
  EXPECT_EQ(stale.error().error, PressureError::kWrongStageOrder);

  scene->snapshot_arrays.stored->arrays_step_try = kStepTry;
  scene->snapshot_arrays.step_try = 0;
  const std::expected<AirPockets, PressureFailure> unwritten = FindInScene(*scene, scene->first_copies);

  ASSERT_FALSE(unwritten.has_value());
  EXPECT_EQ(unwritten.error().error, PressureError::kWrongStageOrder);
}

TEST(FindAirPockets, OutputsOfAnotherGridVersion_AreWrongGridVersion) {
  const std::unique_ptr<Scene> scene = BuildScene();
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
  const std::unique_ptr<Scene> scene = BuildScene();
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
      .step_duration = kStepDuration,
      .lightest_density = kLightestDensity,
      .step_try = kStepTry,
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
