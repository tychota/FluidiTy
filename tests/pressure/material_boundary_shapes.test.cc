#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/geometry_clip_math.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/pressure/liquid_surface.h"
#include "fluidity/pressure/material_boundary.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

// clang-tidy: a test and a checker expand one branch for each EXPECT_ macro, so a loop of checks counts as complex.
// NOLINTBEGIN(readability-function-cognitive-complexity)

constexpr double kShareTolerance = 1e-12;  // No unit: low_share is a quotient of a few exact binary fractions.
constexpr double kSurfaceTension = 0.03;  // N/m, between the two liquids.
constexpr std::uint64_t kStepTry = 5;
constexpr double kBoxWidth = 0.4;  // m, x and y of the closed box of the layered scenes.

// ---- The scenes ----

// A scene of two liquids: the grid, the three fields, no solid, the buffers and the geometry of the try.
struct BoundaryScene {
  GeometrySnapshot geometry;  // Pointers into the buffers below; written once the buffers hold the try.
  grid::TestGrid test_grid;
  SurfaceArrays all_liquids;  // Both liquids together.
  SurfaceArrays low_material;  // Material 0.
  SurfaceArrays high_material;  // Material 1.
  SolidArrays solids;
  PressureBuffersHeld held;

  [[nodiscard]] MaterialBoundaryInputs inputs(double surface_tension) const {
    return {
        .grid = &test_grid.grid,
        .blocks = test_grid.grid.all_blocks(),
        .geometry = geometry,
        .low_material = low_material.distances(),
        .high_material = high_material.distances(),
        .surface_tension = surface_tension,
    };
  }
};

double ComputeDistanceToNoSolid(Vec3 /*position*/, const void* /*context*/) {
  return 1.0;
}

// Liquid everywhere: -1 m.
double ComputeDistanceInsideLiquid(Vec3 /*position*/, const void* /*context*/) {
  return -1.0;
}

BufferSizes BuildSizesForBlocks(std::uint32_t block_count) {
  return {
      .max_cells = block_count * 64,
      .max_face_pieces = block_count * 240,
      .max_corners = block_count * 125,
      .max_air_pockets = 8,
      .max_free_solids = 3,
      .max_boundary_materials = 2,
  };
}

// Builds the buffers and the geometry of the try for a grid whose three fields are given.
std::unique_ptr<BoundaryScene> BuildScene(
    grid::TestGrid test_grid,
    SurfaceArrays all_liquids,
    SurfaceArrays low_material,
    SurfaceArrays high_material
) {
  auto solids = BuildSolidFromFunction(test_grid.grid, ComputeDistanceToNoSolid, nullptr, nullptr);
  auto held = BuildHeldPressureBuffers(BuildSizesForBlocks(test_grid.grid.counts().cell_blocks), RunOn::kCpu);
  EXPECT_TRUE(solids.has_value());
  EXPECT_TRUE(held.has_value());
  if (!solids.has_value() || !held.has_value()) {
    return nullptr;
  }
  const GeometrySnapshot no_geometry;  // Replaced below, once the buffers hold the try.
  auto scene = std::make_unique<BoundaryScene>(BoundaryScene{
      .geometry = no_geometry,
      .test_grid = std::move(test_grid),
      .all_liquids = std::move(all_liquids),
      .low_material = std::move(low_material),
      .high_material = std::move(high_material),
      .solids = std::move(*solids),
      .held = std::move(*held),
  });
  const LiquidSurfaceInputs surface_inputs = {
      .grid = &scene->test_grid.grid,
      .blocks = scene->test_grid.grid.all_blocks(),
      .distance_to_surface = scene->all_liquids.distances(),
      .solids = scene->solids.coverage(),
      .step_start_time = 0.0,
      .step_duration = 0.01,
      .step_try = kStepTry,
  };
  const std::expected<GeometrySnapshot, PressureFailure> geometry =
      FindLiquidSurface(surface_inputs, *scene->held.buffers);
  EXPECT_TRUE(geometry.has_value());
  if (!geometry.has_value()) {
    return nullptr;
  }
  scene->geometry = *geometry;
  return scene;
}

// Water below `boundary_height`, oil from there to `top_height`, on `test_grid`, from exact planes.
std::unique_ptr<BoundaryScene> BuildLayeredScene(grid::TestGrid test_grid, double boundary_height, double top_height) {
  auto fields = BuildTwoLiquidSurfaces(test_grid.grid, boundary_height, top_height);
  EXPECT_TRUE(fields.has_value());
  if (!fields.has_value()) {
    return nullptr;
  }
  return BuildScene(
      std::move(test_grid),
      std::move(fields->all_liquids),
      std::move(fields->low_material),
      std::move(fields->high_material)
  );
}

// The oil drop: water fills the box and oil the sphere of radius kDropRadius at kDropCentre. The fields are exact: the
// water's distance is R - r and the oil's r - R, so the boundary distance is R - r, positive inside the drop.
constexpr double kDropRadius = 0.1;  // m, 8 cell widths of 0.0125 m.
constexpr Vec3 kDropCentre = {.x = 0.15, .y = 0.15, .z = 0.2};  // m.

double ComputeDropRadiusOf(Vec3 position) {
  const double dx = position.x - kDropCentre.x;
  const double dy = position.y - kDropCentre.y;
  const double dz = position.z - kDropCentre.z;
  return std::sqrt((dx * dx) + (dy * dy) + (dz * dz));
}

double ComputeDistanceToWaterAroundDrop(Vec3 position, const void* /*context*/) {
  return kDropRadius - ComputeDropRadiusOf(position);
}

double ComputeDistanceToOilDrop(Vec3 position, const void* /*context*/) {
  return ComputeDropRadiusOf(position) - kDropRadius;
}

std::unique_ptr<BoundaryScene> BuildDropScene(grid::TestGrid test_grid) {
  auto all_liquids = BuildSurfaceFromFunction(test_grid.grid, ComputeDistanceInsideLiquid, nullptr, 0.0);
  auto water = BuildOneMaterialSurfaceFromFunction(
      test_grid.grid,
      0,
      ComputeDistanceToWaterAroundDrop,
      nullptr,
      kSurfaceTension
  );
  auto oil = BuildOneMaterialSurfaceFromFunction(test_grid.grid, 1, ComputeDistanceToOilDrop, nullptr, kSurfaceTension);
  EXPECT_TRUE(all_liquids.has_value());
  EXPECT_TRUE(water.has_value());
  EXPECT_TRUE(oil.has_value());
  if (!all_liquids.has_value() || !water.has_value() || !oil.has_value()) {
    return nullptr;
  }
  return BuildScene(std::move(test_grid), std::move(*all_liquids), std::move(*water), std::move(*oil));
}

// The box of 0.4 x 0.4 x 0.8 m of cells of 0.05 m: 8 x 8 x 16 = 1,024 cells.
std::expected<grid::TestGrid, grid::GridFailure> BuildLayeredBoxGrid() {
  return BuildBoxGrid(RunOn::kCpu, {.x = 0.0, .y = 0.0, .z = 0.0}, 0.05, {.x = 8, .y = 8, .z = 16});
}

// The same box with 4 x 4 x 8 big cells of 0.1 m, the part of [0, 0.4) x [0, 0.4) x [0.1, 0.4) split into cells of
// 0.05 m: 464 cells.
std::expected<grid::TestGrid, grid::GridFailure> BuildLayeredTwoLevelGrid() {
  const contact::DomainBox split_box = {
      .low_corner = {.x = 0.0, .y = 0.0, .z = 0.1},
      .high_corner = {.x = kBoxWidth, .y = kBoxWidth, .z = 0.4},
  };
  return BuildTwoLevelGrid(RunOn::kCpu, {.x = 0.0, .y = 0.0, .z = 0.0}, 0.05, {.x = 4, .y = 4, .z = 8}, split_box);
}

// The oil drop grid of one size level: 24 x 24 x 32 cells of 0.0125 m, 18,432 cells.
std::expected<grid::TestGrid, grid::GridFailure> BuildDropBoxGrid() {
  return BuildBoxGrid(RunOn::kCpu, {.x = 0.0, .y = 0.0, .z = 0.0}, 0.0125, {.x = 24, .y = 24, .z = 32});
}

// The oil drop grid of two size levels: 12 x 12 x 16 big cells of 0.025 m, those whose centre lies in
// [0.025, 0.275)^2 x [0.075, 0.325) split into cells of 0.0125 m: 8,000 + 1,304 = 9,304 cells.
std::expected<grid::TestGrid, grid::GridFailure> BuildDropTwoLevelGrid() {
  const contact::DomainBox split_box = {
      .low_corner = {.x = 0.025, .y = 0.025, .z = 0.075},
      .high_corner = {.x = 0.275, .y = 0.275, .z = 0.325},
  };
  return BuildTwoLevelGrid(RunOn::kCpu, {.x = 0.0, .y = 0.0, .z = 0.0}, 0.0125, {.x = 12, .y = 12, .z = 16}, split_box);
}

// ---- The reference: the crossed pieces from the geometry of the cells alone ----

// A piece as the reference names it: the low cell's place and the axis the piece is normal to.
struct PieceKey {
  std::uint32_t low_cell_place = 0;
  int axis = 0;

  auto operator<=>(const PieceKey&) const = default;
};

// The key of each crossed piece, ascending. Method: every active cell centre, as a point in whole half small widths;
// for each axis the cell one small width farther along it, when it is also an active cell centre of the list, is the
// high cell, and the piece is crossed when `boundary_distance` has a different sign (0 counts as 0 or below) at the two
// centres. This needs the crossed pieces to lie between cells of one size, which the scenes are built so, and it reads
// no field array, no snapshot and no piece table.
// `small_width`: m, the width of the cells at the boundary.
std::vector<PieceKey> FindCrossedPiecesFromCentres(
    const grid::StaggeredGrid& staggered_grid,
    double small_width,
    double (*boundary_distance)(Vec3 position)
) {
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  const double half_width = small_width / 2.0;
  const auto to_half_widths = [&](Vec3 position) {
    return std::array<std::int64_t, 3>{
        std::llround(position.x / half_width),
        std::llround(position.y / half_width),
        std::llround(position.z / half_width),
    };
  };
  std::vector<std::pair<std::array<std::int64_t, 3>, std::uint32_t>> centres;
  const std::uint32_t cell_place_count = tables.block_count * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  for (std::uint32_t place = 0; place < cell_place_count; ++place) {
    if (grid::ComputeIsActiveCellPlace(tables, {.value = place})) {
      centres.emplace_back(to_half_widths(grid::ComputeCellCenter(tables, {.value = place})), place);
    }
  }
  std::ranges::sort(centres);
  std::vector<PieceKey> crossed;
  for (const auto& [half_widths, place] : centres) {
    const Vec3 centre = grid::ComputeCellCenter(tables, {.value = place});
    for (int axis = 0; axis < 3; ++axis) {
      std::array<std::int64_t, 3> high_half_widths = half_widths;
      high_half_widths[static_cast<std::size_t>(axis)] += 2;
      const auto high = std::ranges::lower_bound(centres, high_half_widths, {}, [](const auto& entry) {
        return entry.first;
      });
      if (high == centres.end() || high->first != high_half_widths) {
        continue;
      }
      std::array<double, 3> high_coords = {centre.x, centre.y, centre.z};
      high_coords[static_cast<std::size_t>(axis)] += small_width;
      const Vec3 high_centre = {.x = high_coords[0], .y = high_coords[1], .z = high_coords[2]};
      const bool is_low_on_low_side = boundary_distance(centre) <= 0.0;
      const bool is_high_on_low_side = boundary_distance(high_centre) <= 0.0;
      if (is_low_on_low_side != is_high_on_low_side) {
        crossed.push_back({.low_cell_place = place, .axis = axis});
      }
    }
  }
  std::ranges::sort(crossed);
  return crossed;
}

// The keys of the entries of `boundaries`, ascending (the order of the list is checked by CheckInFaceOrder).
std::vector<PieceKey>
ToPieceKeys(const grid::StaggeredGrid& staggered_grid, std::span<const MaterialBoundary> boundaries) {
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  std::vector<PieceKey> keys;
  for (const MaterialBoundary& boundary : boundaries) {
    keys.push_back({
        .low_cell_place = grid::FindCellLow(tables, boundary.face_piece_index).value,
        .axis = static_cast<int>(grid::ToAxis(boundary.face_piece_index)),
    });
  }
  std::ranges::sort(keys);
  return keys;
}

// Expects the list to be sorted by face_piece_index, each index once.
void CheckInFaceOrder(std::span<const MaterialBoundary> boundaries) {
  for (std::size_t entry = 1; entry < boundaries.size(); ++entry) {
    EXPECT_LT(boundaries[entry - 1].face_piece_index.value, boundaries[entry].face_piece_index.value);
  }
}

double ComputeFlatBoundaryDistance(Vec3 position) {
  return position.z - 0.2375;
}

double ComputeDropBoundaryDistance(Vec3 position) {
  return kDropRadius - ComputeDropRadiusOf(position);
}

// ---- The tests ----

// 64 face pieces, one for each of the 8 x 8 cell columns, in the layer at z = 0.25 m between the cell centres 0.225 m
// and 0.275 m.
constexpr std::size_t kColumnsOfTheLayeredBox = 64;

void CheckFlatBoundary(const BoundaryScene& scene, std::span<const MaterialBoundary> boundaries) {
  ASSERT_EQ(boundaries.size(), kColumnsOfTheLayeredBox);
  const std::vector<PieceKey> expected =
      FindCrossedPiecesFromCentres(scene.test_grid.grid, 0.05, ComputeFlatBoundaryDistance);
  EXPECT_EQ(ToPieceKeys(scene.test_grid.grid, boundaries), expected);
  CheckInFaceOrder(boundaries);
  const grid::GridTables tables = scene.test_grid.grid.tables(RunOn::kCpu);
  for (const MaterialBoundary& boundary : boundaries) {
    // The boundary distances at the two centres are -0.0125 m and 0.0375 m: the low share is 0.0125 / 0.05.
    EXPECT_NEAR(boundary.low_share, 0.25, kShareTolerance);
    EXPECT_EQ(boundary.surface_tension, kSurfaceTension);
    EXPECT_NEAR(boundary.surface_curvature, 0.0, 1e-9);
    EXPECT_EQ(grid::ToAxis(boundary.face_piece_index), Axis::kZ);
    EXPECT_NEAR(grid::ComputeFacePosition(tables, boundary.face_piece_index).z, 0.25, 1e-12);
  }
}

TEST(FindMaterialBoundaries, FlatBoundary_LowShareExact) {
  // The boundary at z = 0.2375 m, between the cell centres 0.225 m and 0.275 m of cells of 0.05 m.
  auto test_grid = BuildLayeredBoxGrid();
  ASSERT_TRUE(test_grid.has_value());
  EXPECT_EQ(test_grid->grid.counts().active_cells, 1024U);
  const std::unique_ptr<BoundaryScene> scene = BuildLayeredScene(std::move(*test_grid), 0.2375, 0.6);
  ASSERT_NE(scene, nullptr);

  const std::expected<std::span<const MaterialBoundary>, PressureFailure> boundaries =
      FindMaterialBoundaries(scene->inputs(kSurfaceTension), *scene->held.buffers);

  ASSERT_TRUE(boundaries.has_value());
  CheckFlatBoundary(*scene, *boundaries);
}

TEST(FindMaterialBoundaries, FlatBoundaryOnTwoSizeLevels_LowShareExact) {
  auto test_grid = BuildLayeredTwoLevelGrid();
  ASSERT_TRUE(test_grid.has_value());
  EXPECT_EQ(test_grid->grid.counts().active_cells, 464U);
  const std::unique_ptr<BoundaryScene> scene = BuildLayeredScene(std::move(*test_grid), 0.2375, 0.6);
  ASSERT_NE(scene, nullptr);

  const std::expected<std::span<const MaterialBoundary>, PressureFailure> boundaries =
      FindMaterialBoundaries(scene->inputs(kSurfaceTension), *scene->held.buffers);

  ASSERT_TRUE(boundaries.has_value());
  CheckFlatBoundary(*scene, *boundaries);
}

TEST(FindMaterialBoundaries, BoundaryAtASizeStep_CurvatureUsesTheLowCellsWidth) {
  // The boundary at z = 0.0625 m, between a big low cell (centre z = 0.05 m, width 0.1 m) and the small cells above it
  // (centre z = 0.125 m, width 0.05 m): the boundary distances are -0.0125 m and 0.0625 m, so the low share is
  // 0.0125 / 0.075 = 1/6. Each of the 16 big cells has 4 small pieces on its top: 64 pieces.
  auto test_grid = BuildLayeredTwoLevelGrid();
  ASSERT_TRUE(test_grid.has_value());
  const std::unique_ptr<BoundaryScene> scene = BuildLayeredScene(std::move(*test_grid), 0.0625, 0.6);
  ASSERT_NE(scene, nullptr);

  const std::expected<std::span<const MaterialBoundary>, PressureFailure> boundaries =
      FindMaterialBoundaries(scene->inputs(kSurfaceTension), *scene->held.buffers);

  ASSERT_TRUE(boundaries.has_value());
  ASSERT_EQ(boundaries->size(), 64U);
  CheckInFaceOrder(*boundaries);
  const grid::GridTables tables = scene->test_grid.grid.tables(RunOn::kCpu);
  for (const MaterialBoundary& boundary : *boundaries) {
    EXPECT_NEAR(boundary.low_share, 1.0 / 6.0, kShareTolerance);
    EXPECT_NEAR(boundary.surface_curvature, 0.0, 1e-9);
    EXPECT_NEAR(grid::ComputeFacePosition(tables, boundary.face_piece_index).z, 0.1, 1e-12);
  }
}

TEST(FindMaterialBoundaries, LowShareBelowTheLeastShare_IsRaised) {
  // The boundary at z = 0.2255 m, 0.0005 m above the cell centre 0.225 m: the low share 0.0005 / 0.05 = 0.01 is raised.
  auto test_grid = BuildLayeredBoxGrid();
  ASSERT_TRUE(test_grid.has_value());
  const std::unique_ptr<BoundaryScene> scene = BuildLayeredScene(std::move(*test_grid), 0.2255, 0.6);
  ASSERT_NE(scene, nullptr);

  const std::expected<std::span<const MaterialBoundary>, PressureFailure> boundaries =
      FindMaterialBoundaries(scene->inputs(kSurfaceTension), *scene->held.buffers);

  ASSERT_TRUE(boundaries.has_value());
  ASSERT_EQ(boundaries->size(), kColumnsOfTheLayeredBox);
  for (const MaterialBoundary& boundary : *boundaries) {
    EXPECT_EQ(boundary.low_share, kMinLiquidShare);
  }
}

// What the crossed pieces of a drop show, split by which material the low cell holds.
struct DropStatistics {
  std::size_t oil_low_count = 0;  // Pieces whose low cell holds oil: inside the sphere, positive curvature.
  std::size_t water_low_count = 0;  // Pieces whose low cell holds water: outside the sphere, negative curvature.
  double oil_low_mean_curvature = 0;  // 1/m.
  double water_low_mean_curvature = 0;  // 1/m.
  std::size_t wrong_sign_count = 0;  // Pieces whose curvature has the sign the other material would give.
};

DropStatistics ComputeDropStatistics(const BoundaryScene& scene, std::span<const MaterialBoundary> boundaries) {
  const grid::GridTables tables = scene.test_grid.grid.tables(RunOn::kCpu);
  DropStatistics statistics;
  for (const MaterialBoundary& boundary : boundaries) {
    const Vec3 low_centre = grid::ComputeCellCenter(tables, grid::FindCellLow(tables, boundary.face_piece_index));
    const bool is_low_cell_oil = ComputeDropRadiusOf(low_centre) < kDropRadius;
    if (is_low_cell_oil) {
      ++statistics.oil_low_count;
      statistics.oil_low_mean_curvature += boundary.surface_curvature;
    } else {
      ++statistics.water_low_count;
      statistics.water_low_mean_curvature += boundary.surface_curvature;
    }
    const bool is_positive = boundary.surface_curvature > 0.0;
    statistics.wrong_sign_count += is_positive == is_low_cell_oil ? 0 : 1;
  }
  statistics.oil_low_mean_curvature /= static_cast<double>(std::max<std::size_t>(statistics.oil_low_count, 1));
  statistics.water_low_mean_curvature /= static_cast<double>(std::max<std::size_t>(statistics.water_low_count, 1));
  return statistics;
}

void CheckDropBoundaries(const BoundaryScene& scene) {
  const std::expected<std::span<const MaterialBoundary>, PressureFailure> boundaries =
      FindMaterialBoundaries(scene.inputs(kSurfaceTension), *scene.held.buffers);
  ASSERT_TRUE(boundaries.has_value());
  ASSERT_FALSE(boundaries->empty());
  // The set of crossed pieces, from the cell centres alone.
  EXPECT_EQ(
      ToPieceKeys(scene.test_grid.grid, *boundaries),
      FindCrossedPiecesFromCentres(scene.test_grid.grid, 0.0125, ComputeDropBoundaryDistance)
  );
  CheckInFaceOrder(*boundaries);

  const grid::GridTables tables = scene.test_grid.grid.tables(RunOn::kCpu);
  for (const MaterialBoundary& boundary : *boundaries) {
    // The low share of the exact boundary distance R - r at the two centres.
    const double low_distance = kDropRadius
        - ComputeDropRadiusOf(grid::ComputeCellCenter(tables, grid::FindCellLow(tables, boundary.face_piece_index)));
    const double high_distance = kDropRadius
        - ComputeDropRadiusOf(grid::ComputeCellCenter(tables, grid::FindCellHigh(tables, boundary.face_piece_index)));
    const double expected_share = std::max(low_distance / (low_distance - high_distance), kMinLiquidShare);
    EXPECT_NEAR(boundary.low_share, expected_share, kShareTolerance);
    EXPECT_EQ(boundary.surface_tension, kSurfaceTension);
    // The curvature is read at the low cell's centre, at radius r from the drop's centre: the exact value there is
    // 2 / r, positive for a low cell of oil (inside the sphere) and negative for one of water. Centred differences at
    // 8 cells to the radius come within 1 %.
    const Vec3 low_centre = grid::ComputeCellCenter(tables, grid::FindCellLow(tables, boundary.face_piece_index));
    const double low_radius = ComputeDropRadiusOf(low_centre);
    const double exact_curvature = (low_radius < kDropRadius ? 2.0 : -2.0) / low_radius;
    EXPECT_NEAR(boundary.surface_curvature, exact_curvature, 0.01 * std::abs(exact_curvature));
  }

  const DropStatistics statistics = ComputeDropStatistics(scene, *boundaries);
  // Both materials appear in the low cell: on the high-coordinate side of the sphere the low cell is oil, on its
  // low-coordinate side water.
  EXPECT_GT(statistics.oil_low_count, 0U);
  EXPECT_GT(statistics.water_low_count, 0U);
  // A low cell of oil (the low cell's liquid bulges out) is positive, a low cell of water is negative: no flip for it.
  EXPECT_EQ(statistics.wrong_sign_count, 0U);
  // The low cell's centre is up to a cell width from the boundary, so one piece is off 2 / R by up to 2 w / R = 25 %,
  // and each material's mean is off by about 4 % the same way (2 / r is larger inside the sphere, smaller outside it).
  // The mean magnitude over both is the curvature of the boundary, 2 / R, within 2 %.
  const double expected_curvature = 2.0 / kDropRadius;
  const double mean_magnitude = 0.5 * (statistics.oil_low_mean_curvature - statistics.water_low_mean_curvature);
  EXPECT_NEAR(mean_magnitude, expected_curvature, 0.02 * expected_curvature);
  EXPECT_GT(statistics.oil_low_mean_curvature, expected_curvature);
  EXPECT_LT(statistics.water_low_mean_curvature, 0.0);
}

TEST(FindMaterialBoundaries, OilDrop_CurvatureTwoOverRadius) {
  auto test_grid = BuildDropBoxGrid();
  ASSERT_TRUE(test_grid.has_value());
  EXPECT_EQ(test_grid->grid.counts().active_cells, 18432U);
  const std::unique_ptr<BoundaryScene> scene = BuildDropScene(std::move(*test_grid));
  ASSERT_NE(scene, nullptr);

  CheckDropBoundaries(*scene);
}

TEST(FindMaterialBoundaries, OilDropOnTwoSizeLevels_CurvatureTwoOverRadius) {
  auto test_grid = BuildDropTwoLevelGrid();
  ASSERT_TRUE(test_grid.has_value());
  EXPECT_EQ(test_grid->grid.counts().active_cells, 9304U);
  const std::unique_ptr<BoundaryScene> scene = BuildDropScene(std::move(*test_grid));
  ASSERT_NE(scene, nullptr);

  CheckDropBoundaries(*scene);
}

TEST(FindMaterialBoundaries, CrossedPieces_ReturnedInFaceOrder) {
  // The drop of the box grid crosses pieces of all three axes, so the list interleaves them by face place.
  auto test_grid = BuildDropBoxGrid();
  ASSERT_TRUE(test_grid.has_value());
  const std::unique_ptr<BoundaryScene> scene = BuildDropScene(std::move(*test_grid));
  ASSERT_NE(scene, nullptr);

  const std::expected<std::span<const MaterialBoundary>, PressureFailure> boundaries =
      FindMaterialBoundaries(scene->inputs(kSurfaceTension), *scene->held.buffers);

  ASSERT_TRUE(boundaries.has_value());
  CheckInFaceOrder(*boundaries);
  std::array<std::size_t, 3> count_of_axis = {0, 0, 0};
  for (const MaterialBoundary& boundary : *boundaries) {
    ++count_of_axis[static_cast<std::size_t>(grid::ToAxis(boundary.face_piece_index))];
  }
  EXPECT_GT(count_of_axis[0], 0U);
  EXPECT_GT(count_of_axis[1], 0U);
  EXPECT_GT(count_of_axis[2], 0U);
  // The box and the sphere are alike in x and y, so those two axes cross the same number of pieces.
  EXPECT_EQ(count_of_axis[0], count_of_axis[1]);
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::pressure
