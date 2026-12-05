#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <iostream>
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
#include "fluidity/pressure/surface_tension.h"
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

// A sphere of oil in water: water fills the box and oil the sphere. The fields are exact: the water's distance is
// R - r and the oil's r - R, so the boundary distance is R - r, positive inside the sphere.
struct Sphere {
  Vec3 centre{};  // m.
  double radius = 0;  // m.
};

// The oil drop of the drop grids: R 8 cell widths of 0.0125 m.
constexpr double kDropRadius = 0.1;  // m.
constexpr Vec3 kDropCentre = {.x = 0.15, .y = 0.15, .z = 0.2};  // m.
constexpr Sphere kDrop = {.centre = kDropCentre, .radius = kDropRadius};

// The oil sphere of the size step: it crosses the size steps at z = 0.1 m and z = 0.4 m of the layered grid of two size
// levels, at the bottom and the top of the sphere.
constexpr Sphere kStepSphere = {.centre = {.x = 0.2, .y = 0.2, .z = 0.25}, .radius = 0.18};

// The small oil sphere of the least-share test, on cells of 0.1 m.
constexpr Sphere kSmallSphere = {.centre = {.x = 0.13, .y = 0.15, .z = 0.15}, .radius = 0.079};

double ComputeRadiusAbout(const Sphere& sphere, Vec3 position) {
  const double dx = position.x - sphere.centre.x;
  const double dy = position.y - sphere.centre.y;
  const double dz = position.z - sphere.centre.z;
  return std::sqrt((dx * dx) + (dy * dy) + (dz * dz));
}

double ComputeDropRadiusOf(Vec3 position) {
  return ComputeRadiusAbout(kDrop, position);
}

double ComputeDistanceToWaterAroundSphere(Vec3 position, const void* context) {
  const Sphere& sphere = *static_cast<const Sphere*>(context);
  return sphere.radius - ComputeRadiusAbout(sphere, position);
}

double ComputeDistanceToOilSphere(Vec3 position, const void* context) {
  const Sphere& sphere = *static_cast<const Sphere*>(context);
  return ComputeRadiusAbout(sphere, position) - sphere.radius;
}

// The three fields of a scene, each a function of position as BuildSurfaceFromFunction takes it.
struct SceneFunctions {
  SurfaceDistanceFunction distance_to_all_liquids = nullptr;
  SurfaceDistanceFunction distance_to_water = nullptr;  // Material 0.
  SurfaceDistanceFunction distance_to_oil = nullptr;  // Material 1.
};

// Builds the scene of `functions` on `test_grid`; `context` is passed to all three. The two material fields carry
// curvature points.
std::unique_ptr<BoundaryScene>
BuildSceneFromFunctions(grid::TestGrid test_grid, const SceneFunctions& functions, const void* context) {
  auto all_liquids = BuildSurfaceFromFunction(test_grid.grid, functions.distance_to_all_liquids, context, 0.0);
  auto water =
      BuildOneMaterialSurfaceFromFunction(test_grid.grid, 0, functions.distance_to_water, context, kSurfaceTension);
  auto oil =
      BuildOneMaterialSurfaceFromFunction(test_grid.grid, 1, functions.distance_to_oil, context, kSurfaceTension);
  EXPECT_TRUE(all_liquids.has_value());
  EXPECT_TRUE(water.has_value());
  EXPECT_TRUE(oil.has_value());
  if (!all_liquids.has_value() || !water.has_value() || !oil.has_value()) {
    return nullptr;
  }
  return BuildScene(std::move(test_grid), std::move(*all_liquids), std::move(*water), std::move(*oil));
}

std::unique_ptr<BoundaryScene> BuildSphereScene(grid::TestGrid test_grid, const Sphere& sphere) {
  const SceneFunctions functions = {
      .distance_to_all_liquids = ComputeDistanceInsideLiquid,
      .distance_to_water = ComputeDistanceToWaterAroundSphere,
      .distance_to_oil = ComputeDistanceToOilSphere,
  };
  return BuildSceneFromFunctions(std::move(test_grid), functions, &sphere);
}

std::unique_ptr<BoundaryScene> BuildDropScene(grid::TestGrid test_grid) {
  return BuildSphereScene(std::move(test_grid), kDrop);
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

TEST(FindMaterialBoundaries, PlaneAtASizeStep_ShareExactCurvatureZero) {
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

// The curvature of the exact boundary distance at the centre of `cell`, as ComputeSurfaceCurvature reads it at the
// cell's own width, in 1/m, signed as the low cell's liquid sees it: positive when that liquid bulges out. `boundary`
// is the exact boundary distance, and `is_low_cell_on_low_material_side` says which side the low cell's liquid is on.
template <typename BoundaryDistance>
double ComputeCurvatureOfCellFromFunction(
    const grid::GridTables& tables,
    grid::CellPlaceIndex cell,
    bool is_low_cell_on_low_material_side,
    BoundaryDistance boundary_distance
) {
  const double cell_width =
      grid::ComputeCellWidth(tables.frame, grid::ToSizeLevel(tables, grid::ToCellBlockIndex(cell)));
  const Vec3 centre = grid::ComputeCellCenter(tables, cell);
  std::array<double, kCurvaturePointCount> around{};
  for (int point = 0; point < kCurvaturePointCount; ++point) {
    const grid::CellCoord offset = ToCurvaturePointOffset(point);
    around[static_cast<std::size_t>(point)] = boundary_distance({
        .x = centre.x + (static_cast<double>(offset.x) * cell_width),
        .y = centre.y + (static_cast<double>(offset.y) * cell_width),
        .z = centre.z + (static_cast<double>(offset.z) * cell_width),
    });
  }
  double curvature_of_zero_surface = 0;
  EXPECT_EQ(
      ComputeSurfaceCurvature(boundary_distance(centre), around.data(), cell_width, &curvature_of_zero_surface),
      PressureError::kNone
  );
  return is_low_cell_on_low_material_side ? curvature_of_zero_surface : -curvature_of_zero_surface;
}

// What one entry must hold, from the exact boundary distance alone: the unraised share, the raised share,
// and the curvature at the crossing point, the low cell's and the high cell's curvature weighted by that share.
struct ExpectedEntry {
  double unraised_share = 0;  // No unit: b_low_cell / (b_low_cell - b_high_cell), the weight of the curvatures.
  double low_share = 0;  // No unit: the unraised share, raised to kMinLiquidShare.
  double low_cell_curvature = 0;  // 1/m, at the low cell's centre, positive when the low cell's liquid bulges out.
  double high_cell_curvature = 0;  // 1/m, at the high cell's centre, with the sign of the low cell's liquid.
  double surface_curvature = 0;  // 1/m: (1 - unraised_share) x low cell's + unraised_share x high cell's.
};

template <typename BoundaryDistance>
ExpectedEntry ComputeExpectedEntry(
    const grid::GridTables& tables,
    const MaterialBoundary& boundary,
    BoundaryDistance boundary_distance
) {
  const grid::CellPlaceIndex low_cell = grid::FindCellLow(tables, boundary.face_piece_index);
  const grid::CellPlaceIndex high_cell = grid::FindCellHigh(tables, boundary.face_piece_index);
  const double low_distance = boundary_distance(grid::ComputeCellCenter(tables, low_cell));
  const double high_distance = boundary_distance(grid::ComputeCellCenter(tables, high_cell));
  const bool is_low_cell_on_low_material_side = low_distance <= 0.0;
  ExpectedEntry expected;
  expected.unraised_share = low_distance / (low_distance - high_distance);
  expected.low_share = std::max(expected.unraised_share, kMinLiquidShare);
  expected.low_cell_curvature =
      ComputeCurvatureOfCellFromFunction(tables, low_cell, is_low_cell_on_low_material_side, boundary_distance);
  expected.high_cell_curvature =
      ComputeCurvatureOfCellFromFunction(tables, high_cell, is_low_cell_on_low_material_side, boundary_distance);
  expected.surface_curvature = ((1.0 - expected.unraised_share) * expected.low_cell_curvature)
      + (expected.unraised_share * expected.high_cell_curvature);
  return expected;
}

// Expects every entry to hold its share and its curvature at the crossing point, from the exact boundary distance. The
// curvature tolerance is a relative 1e-9: the expected value is computed from the same formula and the same points.
template <typename BoundaryDistance>
void CheckEntriesFromFunction(
    const grid::StaggeredGrid& staggered_grid,
    std::span<const MaterialBoundary> boundaries,
    BoundaryDistance boundary_distance
) {
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  for (const MaterialBoundary& boundary : boundaries) {
    const ExpectedEntry expected = ComputeExpectedEntry(tables, boundary, boundary_distance);
    EXPECT_NEAR(boundary.low_share, expected.low_share, kShareTolerance);
    EXPECT_NEAR(
        boundary.surface_curvature,
        expected.surface_curvature,
        1e-9 * std::max(1.0, std::abs(expected.surface_curvature))
    );
  }
}

// What the crossed pieces of a drop show, split by which material the low cell holds.
struct DropStatistics {
  std::size_t oil_low_count = 0;  // Pieces whose low cell holds oil: inside the sphere, positive curvature.
  std::size_t water_low_count = 0;  // Pieces whose low cell holds water: outside the sphere, negative curvature.
  double oil_low_mean_curvature = 0;  // 1/m.
  double water_low_mean_curvature = 0;  // 1/m.
  std::size_t wrong_sign_count = 0;  // Pieces whose curvature has the sign the other material would give.
  double largest_piece_error = 0;  // No unit: the largest |curvature - (+-2 / R)| / (2 / R) of one piece.
};

DropStatistics ComputeDropStatistics(const BoundaryScene& scene, std::span<const MaterialBoundary> boundaries) {
  const grid::GridTables tables = scene.test_grid.grid.tables(RunOn::kCpu);
  const double expected_curvature = 2.0 / kDropRadius;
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
    const double exact_curvature = is_low_cell_oil ? expected_curvature : -expected_curvature;
    statistics.largest_piece_error = std::max(
        statistics.largest_piece_error,
        std::abs(boundary.surface_curvature - exact_curvature) / expected_curvature
    );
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
  // The share and the curvature of each piece: the low cell's and the high cell's curvature weighted by the unraised
  // share.
  CheckEntriesFromFunction(scene.test_grid.grid, *boundaries, ComputeDropBoundaryDistance);
  for (const MaterialBoundary& boundary : *boundaries) {
    EXPECT_EQ(boundary.surface_tension, kSurfaceTension);
  }

  const DropStatistics statistics = ComputeDropStatistics(scene, *boundaries);
  // Both materials appear in the low cell: on the high-coordinate side of the sphere the low cell is oil, on its
  // low-coordinate side water.
  EXPECT_GT(statistics.oil_low_count, 0U);
  EXPECT_GT(statistics.water_low_count, 0U);
  // A low cell of oil (the low cell's liquid bulges out) is positive, a low cell of water is negative: no flip for it.
  EXPECT_EQ(statistics.wrong_sign_count, 0U);
  // The curvature is read at the crossing point, where the boundary is: the mean of each material's low cells is 2 / R
  // within 2 % (oil low cells positive, water low cells negative).
  const double expected_curvature = 2.0 / kDropRadius;
  EXPECT_NEAR(statistics.oil_low_mean_curvature, expected_curvature, 0.02 * expected_curvature);
  EXPECT_NEAR(statistics.water_low_mean_curvature, -expected_curvature, 0.02 * expected_curvature);
  // The largest error of one piece, relative to 2 / R, is reported and held to the same 2 %: what remains is the
  // centred difference at the cell's width and the linear blend of the two centres, not a bias between the two sides
  // of the sphere (a curvature read at the low cell alone is off by up to w / R = 12.5 % on this grid).
  EXPECT_LT(statistics.largest_piece_error, 0.02);
  std::cout << "[ INFO ] largest single-piece curvature error: " << 100.0 * statistics.largest_piece_error << " %\n";
  ::testing::Test::RecordProperty("largest_piece_error_percent", 100.0 * statistics.largest_piece_error);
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

double ComputeStepSphereBoundaryDistance(Vec3 position) {
  return kStepSphere.radius - ComputeRadiusAbout(kStepSphere, position);
}

TEST(FindMaterialBoundaries, SphereAcrossASizeStep_CurvatureUsesEachCellsOwnWidth) {
  // The oil sphere of radius 0.18 m at (0.2, 0.2, 0.25) m on the layered grid of two size levels: its bottom (z = 0.07
  // m) lies under the size step at z = 0.1 m, where the low cells are big (0.1 m) and the high cells small (0.05 m);
  // its top (z = 0.43 m) lies over the size step at z = 0.4 m, where the low cells are small and the high cells big.
  // The curvature of each piece is the low cell's, at 0.1 m or 0.05 m, and the high cell's, at the other, weighted by
  // the share: a width taken from the face's block, or from the high cell, gives other values.
  auto test_grid = BuildLayeredTwoLevelGrid();
  ASSERT_TRUE(test_grid.has_value());
  const std::unique_ptr<BoundaryScene> scene = BuildSphereScene(std::move(*test_grid), kStepSphere);
  ASSERT_NE(scene, nullptr);

  const std::expected<std::span<const MaterialBoundary>, PressureFailure> boundaries =
      FindMaterialBoundaries(scene->inputs(kSurfaceTension), *scene->held.buffers);

  ASSERT_TRUE(boundaries.has_value());
  ASSERT_FALSE(boundaries->empty());
  CheckInFaceOrder(*boundaries);
  CheckEntriesFromFunction(scene->test_grid.grid, *boundaries, ComputeStepSphereBoundaryDistance);
  const grid::GridTables tables = scene->test_grid.grid.tables(RunOn::kCpu);
  const auto width_of = [&](grid::CellPlaceIndex cell) {
    return grid::ComputeCellWidth(tables.frame, grid::ToSizeLevel(tables, grid::ToCellBlockIndex(cell)));
  };
  std::size_t big_low_count = 0;
  std::size_t small_low_count = 0;
  for (const MaterialBoundary& boundary : *boundaries) {
    const double low_width = width_of(grid::FindCellLow(tables, boundary.face_piece_index));
    const double high_width = width_of(grid::FindCellHigh(tables, boundary.face_piece_index));
    big_low_count += low_width > high_width ? 1 : 0;
    small_low_count += low_width < high_width ? 1 : 0;
  }
  EXPECT_GT(big_low_count, 0U);
  EXPECT_GT(small_low_count, 0U);
}

TEST(FindMaterialBoundaries, LowShareBelowTheLeastShare_WeighsTheCurvaturesByTheUnraisedShare) {
  // Oil sphere of radius 0.079 m at (0.13, 0.15, 0.15) m on cells of 0.1 m. The piece along x between the cells with
  // centre x = 0.05 m (water, r = 0.08 m, boundary distance -0.001 m) and x = 0.15 m (oil, r = 0.02 m, +0.059 m) has
  // the unraised share 0.001 / 0.06 = 1/60, which is raised to 0.05 for the pressure distance; the curvatures are
  // weighted by 1/60 (the low cell's is 2 / 0.08 = 25 1/m, the high cell's 2 / 0.02 = 100 1/m, so the weights differ
  // by 2.5 1/m).
  auto test_grid = BuildBoxGrid(RunOn::kCpu, {.x = 0.0, .y = 0.0, .z = 0.0}, 0.1, {.x = 4, .y = 4, .z = 4});
  ASSERT_TRUE(test_grid.has_value());
  const std::unique_ptr<BoundaryScene> scene = BuildSphereScene(std::move(*test_grid), kSmallSphere);
  ASSERT_NE(scene, nullptr);

  const std::expected<std::span<const MaterialBoundary>, PressureFailure> boundaries =
      FindMaterialBoundaries(scene->inputs(kSurfaceTension), *scene->held.buffers);

  ASSERT_TRUE(boundaries.has_value());
  const auto boundary_distance_of_small_sphere = [](Vec3 position) {
    return kSmallSphere.radius - ComputeRadiusAbout(kSmallSphere, position);
  };
  CheckEntriesFromFunction(scene->test_grid.grid, *boundaries, boundary_distance_of_small_sphere);
  const grid::GridTables tables = scene->test_grid.grid.tables(RunOn::kCpu);
  std::size_t raised_count = 0;
  for (const MaterialBoundary& boundary : *boundaries) {
    const ExpectedEntry expected = ComputeExpectedEntry(tables, boundary, boundary_distance_of_small_sphere);
    if (expected.unraised_share < kMinLiquidShare) {
      ++raised_count;
      EXPECT_EQ(boundary.low_share, kMinLiquidShare);
      // The raised share as the weight would give a curvature that differs by far more than the tolerance.
      const double curvature_at_raised_weight =
          ((1.0 - kMinLiquidShare) * expected.low_cell_curvature) + (kMinLiquidShare * expected.high_cell_curvature);
      EXPECT_GT(std::abs(curvature_at_raised_weight - boundary.surface_curvature), 1e-3);
    }
  }
  EXPECT_GT(raised_count, 0U);
}

// ---- Fields that real particles give: a third liquid, unequal fields, air between the liquids ----

constexpr double kSurfaceCap = 0.1;  // m, 2 cell widths of 0.05 m: where a field stops at its cap.
constexpr double kInsideFloor = -0.025;  // m, half a cell width: where a field inside its own liquid stops.

// The liquid everywhere up to z = 0.6 m: z - 0.6 m.
double ComputeDistanceToTopAt0Point6(Vec3 position, const void* /*context*/) {
  return position.z - 0.6;
}

// Water below z = 0 and a third liquid on [0, 0.5] m: the water's distance, z, floored inside the water and capped.
double ComputeDistanceToWaterBelowZero(Vec3 position, const void* /*context*/) {
  return std::clamp(position.z, kInsideFloor, kSurfaceCap);
}

// Oil above z = 0.5 m, with the third liquid under it: the oil's distance, 0.5 - z, floored inside the oil and capped.
double ComputeDistanceToOilAbove0Point5(Vec3 position, const void* /*context*/) {
  return std::clamp(0.5 - position.z, kInsideFloor, kSurfaceCap);
}

TEST(FindMaterialBoundaries, ThirdLiquidBetweenTheMaterials_IsNotCrossed) {
  // Water below z = 0, a third liquid on [0, 0.5] m, oil above, cells of 0.05 m, from z = -0.2 m to 0.6 m. In the
  // third liquid both fields sit at their cap of 0.1 m, so the boundary distance is 0, and it turns positive at the
  // centre z = 0.425 m (the oil is 0.075 m away): the sign changes across the piece at z = 0.4 m, whose low cell holds
  // neither water nor oil. No piece touches both liquids, so the list is empty, and no failure is reported for the
  // missing curvature points of the third liquid.
  auto test_grid = BuildBoxGrid(RunOn::kCpu, {.x = 0.0, .y = 0.0, .z = -0.2}, 0.05, {.x = 8, .y = 8, .z = 16});
  ASSERT_TRUE(test_grid.has_value());
  const std::unique_ptr<BoundaryScene> scene = BuildSceneFromFunctions(
      std::move(*test_grid),
      {
          .distance_to_all_liquids = ComputeDistanceToTopAt0Point6,
          .distance_to_water = ComputeDistanceToWaterBelowZero,
          .distance_to_oil = ComputeDistanceToOilAbove0Point5,
      },
      nullptr
  );
  ASSERT_NE(scene, nullptr);

  const std::expected<std::span<const MaterialBoundary>, PressureFailure> boundaries =
      FindMaterialBoundaries(scene->inputs(kSurfaceTension), *scene->held.buffers);

  ASSERT_TRUE(boundaries.has_value());
  EXPECT_TRUE(boundaries->empty());
}

// The water's field of the unequal scene: its surface at z = 0.2575 m, the bottom of the oil's overlap region.
double ComputeDistanceToWaterTo0Point2575(Vec3 position, const void* /*context*/) {
  return position.z - 0.2575;
}

// The oil's field of the unequal scene: its surface at z = 0.2175 m, 0.04 m under the water's, and its top at 0.6 m.
double ComputeDistanceToOilFrom0Point2175(Vec3 position, const void* /*context*/) {
  return std::max(0.2175 - position.z, position.z - 0.6);
}

// The boundary distance of the unequal scene, (water - oil) / 2 near the boundary: z - 0.2375.
double ComputeUnequalBoundaryDistance(Vec3 position) {
  return position.z - 0.2375;
}

TEST(FindMaterialBoundaries, UnequalFields_ShareFromTheHalfDifference) {
  // The two fields overlap by 0.04 m (the water reaches z = 0.2575 m, the oil starts at z = 0.2175 m), so they are not
  // mirrors of each other: water + oil is -0.04 m. At the centres z = 0.225 m and 0.275 m the water's distances are
  // -0.0325 m and +0.0175 m and the oil's -0.0075 m and -0.0575 m, so the boundary distances are -0.0125 m and
  // +0.0375 m and the low share is 0.25. The water's field alone would give 0.0325 / 0.05 = 0.65; the oil's alone
  // crosses between the centres z = 0.175 m and 0.225 m.
  auto test_grid = BuildLayeredBoxGrid();
  ASSERT_TRUE(test_grid.has_value());
  const std::unique_ptr<BoundaryScene> scene = BuildSceneFromFunctions(
      std::move(*test_grid),
      {
          .distance_to_all_liquids = ComputeDistanceToTopAt0Point6,
          .distance_to_water = ComputeDistanceToWaterTo0Point2575,
          .distance_to_oil = ComputeDistanceToOilFrom0Point2175,
      },
      nullptr
  );
  ASSERT_NE(scene, nullptr);

  const std::expected<std::span<const MaterialBoundary>, PressureFailure> boundaries =
      FindMaterialBoundaries(scene->inputs(kSurfaceTension), *scene->held.buffers);

  ASSERT_TRUE(boundaries.has_value());
  ASSERT_EQ(boundaries->size(), kColumnsOfTheLayeredBox);
  EXPECT_EQ(
      ToPieceKeys(scene->test_grid.grid, *boundaries),
      FindCrossedPiecesFromCentres(scene->test_grid.grid, 0.05, ComputeUnequalBoundaryDistance)
  );
  const grid::GridTables tables = scene->test_grid.grid.tables(RunOn::kCpu);
  for (const MaterialBoundary& boundary : *boundaries) {
    EXPECT_NEAR(boundary.low_share, 0.25, kShareTolerance);
    EXPECT_NEAR(boundary.surface_curvature, 0.0, 1e-9);
    EXPECT_NEAR(grid::ComputeFacePosition(tables, boundary.face_piece_index).z, 0.25, 1e-12);
  }
}

// Water below z = 0.24 m, air, oil above z = 0.28 m: the water's field, z - 0.24 m.
double ComputeDistanceToWaterBelow0Point24(Vec3 position, const void* /*context*/) {
  return position.z - 0.24;
}

// The oil's field: negative above z = 0.28 m up to the top at 0.6 m.
double ComputeDistanceToOilAbove0Point28(Vec3 position, const void* /*context*/) {
  return std::max(0.28 - position.z, position.z - 0.6);
}

// Both liquids: the smaller of the two distances, negative in the water and in the oil, positive in the air between.
double ComputeDistanceToWaterAndOilWithAir(Vec3 position, const void* context) {
  return std::min(
      ComputeDistanceToWaterBelow0Point24(position, context),
      ComputeDistanceToOilAbove0Point28(position, context)
  );
}

TEST(FindMaterialBoundaries, AirBetweenTheMaterials_IsEmpty) {
  // Water below z = 0.24 m, one layer of air cells (centre z = 0.275 m), oil above z = 0.28 m. The boundary distance
  // is -0.035 m at the water cell z = 0.225 m and +0.015 m at the air cell z = 0.275 m: it changes sign across a piece
  // that lies between a liquid cell and an air cell, which is not a piece between two liquids, so nothing is crossed.
  auto test_grid = BuildLayeredBoxGrid();
  ASSERT_TRUE(test_grid.has_value());
  const std::unique_ptr<BoundaryScene> scene = BuildSceneFromFunctions(
      std::move(*test_grid),
      {
          .distance_to_all_liquids = ComputeDistanceToWaterAndOilWithAir,
          .distance_to_water = ComputeDistanceToWaterBelow0Point24,
          .distance_to_oil = ComputeDistanceToOilAbove0Point28,
      },
      nullptr
  );
  ASSERT_NE(scene, nullptr);

  const std::expected<std::span<const MaterialBoundary>, PressureFailure> boundaries =
      FindMaterialBoundaries(scene->inputs(kSurfaceTension), *scene->held.buffers);

  ASSERT_TRUE(boundaries.has_value());
  EXPECT_TRUE(boundaries->empty());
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
