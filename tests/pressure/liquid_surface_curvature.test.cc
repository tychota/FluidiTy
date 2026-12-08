#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <memory>
#include <utility>

#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/liquid_surface.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/testing/liquid_surface_scenes.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

constexpr double kCellWidth = kCurvatureCellWidth;  // m, the cells of the sphere scene (liquid_surface_scenes.h).
constexpr double kSphereRadius = kCurvatureSphereRadius;  // m.
constexpr double kSurfaceTension = 0.0728;  // N/m, water against air.
constexpr double kWaterDensity = 1000.0;  // kg/m3.
constexpr double kCurvatureTolerance = 0.01;  // Relative, at 8 cell widths: the worst of the scene is 0.46 %.
constexpr double kLimitTolerance = 1e-4;  // Relative: the limit is a closed formula.
constexpr double kStepDuration = 1e-4;  // s, shorter than every limit of these scenes.
constexpr std::uint64_t kStepTry = 5;
// 5 cell blocks per axis, so the sphere and its curvature points fit.
constexpr std::int32_t kCellsPerAxis = kCurvatureCellsPerAxis;

// The sphere of radius 8 w of BuildCurvatureSphereCentre (the lattice corner (10, 10, 10) w plus (0.3, 0.1, 0.2) w, so
// that no cell centre lies on a symmetry plane of the sphere), which the GPU test also runs. The distance is negative
// inside.
double ComputeDistanceToSphere(Vec3 position, const void* /*context*/) {
  const Vec3 centre = BuildCurvatureSphereCentre();
  const double dx = position.x - centre.x;
  const double dy = position.y - centre.y;
  const double dz = position.z - centre.z;
  return std::sqrt((dx * dx) + (dy * dy) + (dz * dz)) - kSphereRadius;
}

// Liquid fills the box [-0.2, 0.2]^3 m exactly: the distance is the largest absolute coordinate minus 0.2 m.
double ComputeDistanceToBox(Vec3 position, const void* /*context*/) {
  return std::max({std::abs(position.x), std::abs(position.y), std::abs(position.z)}) - 0.2;
}

// Air fills the box [-0.2, 0.2]^3 m exactly and the liquid is outside it: the distance is 0.2 m minus the largest
// absolute coordinate.
double ComputeDistanceToBoxOfAir(Vec3 position, const void* /*context*/) {
  return 0.2 - std::max({std::abs(position.x), std::abs(position.y), std::abs(position.z)});
}

// Liquid below the plane z = 10 m, far above the grid: every cell is liquid, and only the cells at the grid edge touch
// air or the edge.
double ComputeDistanceToFarPlane(Vec3 position, const void* /*context*/) {
  return position.z - 10.0;
}

double ComputeDistanceToNoSolid(Vec3 /*position*/, const void* /*context*/) {
  return 1.0;
}

BufferSizes BuildSizesForBlocks(std::uint32_t block_count) {
  return {
      .max_cells = block_count * 64,
      .max_face_pieces = block_count * 240,
      .max_corners = block_count * 125,
      .max_air_pockets = 8,
      .max_free_solids = 3,
      .max_free_solid_pushes = 64,
      .max_boundary_materials = 2,
      .size_level_count = 1,
  };
}

// A grid with its distance and solid arrays and its buffers, and the result of FindLiquidSurface on all its blocks.
struct SurfaceRun {
  grid::TestGrid test_grid;
  SurfaceArrays surface;
  SolidArrays solids;
  PressureBuffersHeld held;
  std::expected<GeometrySnapshot, PressureFailure> snapshot = std::unexpected(PressureFailure{});
};

std::unique_ptr<SurfaceRun>
BuildSurfaceRun(grid::TestGrid test_grid, SurfaceDistanceFunction distance_to_surface, double surface_tension_max) {
  auto surface = BuildSurfaceFromFunction(test_grid.grid, distance_to_surface, nullptr, surface_tension_max);
  auto solids = BuildSolidFromFunction(test_grid.grid, ComputeDistanceToNoSolid, nullptr, nullptr);
  auto held = BuildHeldPressureBuffers(BuildSizesForBlocks(test_grid.grid.counts().cell_blocks), RunOn::kCpu);
  EXPECT_TRUE(surface.has_value());
  EXPECT_TRUE(solids.has_value());
  EXPECT_TRUE(held.has_value());
  if (!surface.has_value() || !solids.has_value() || !held.has_value()) {
    return nullptr;
  }
  auto run = std::make_unique<SurfaceRun>(SurfaceRun{
      .test_grid = std::move(test_grid),
      .surface = std::move(*surface),
      .solids = std::move(*solids),
      .held = std::move(*held),
  });
  const LiquidSurfaceInputs inputs = {
      .grid = &run->test_grid.grid,
      .blocks = run->test_grid.grid.all_blocks(),
      .distance_to_surface = run->surface.distances(),
      .solids = run->solids.coverage(),
      .step_start_time = 0.0,
      .step_duration = kStepDuration,
      .surface_tension_max = surface_tension_max,
      .lightest_density = surface_tension_max > 0 ? kWaterDensity : 0.0,
      .step_try = kStepTry,
  };
  run->snapshot = FindLiquidSurface(inputs, *run->held.buffers);
  return run;
}

std::unique_ptr<SurfaceRun> BuildSphereRun(double surface_tension_max) {
  auto test_grid =
      BuildBoxGrid(RunOn::kCpu, {}, kCellWidth, {.x = kCellsPerAxis, .y = kCellsPerAxis, .z = kCellsPerAxis});
  EXPECT_TRUE(test_grid.has_value());
  if (!test_grid.has_value()) {
    return nullptr;
  }
  return BuildSurfaceRun(std::move(*test_grid), ComputeDistanceToSphere, surface_tension_max);
}

// The reference for the surface cells of the sphere grid, from the analytic distance alone: a cell whose centre is
// inside the sphere and that has one of the six points one cell width from its centre outside it. The sphere lies
// inside the grid, so no cell touches the grid edge.
bool ComputeIsSurfaceCellOfSphere(Vec3 centre) {
  if (ComputeDistanceToSphere(centre, nullptr) >= 0) {
    return false;
  }
  const std::array<Vec3, 6> neighbours = {
      Vec3{.x = centre.x - kCellWidth, .y = centre.y, .z = centre.z},
      Vec3{.x = centre.x + kCellWidth, .y = centre.y, .z = centre.z},
      Vec3{.x = centre.x, .y = centre.y - kCellWidth, .z = centre.z},
      Vec3{.x = centre.x, .y = centre.y + kCellWidth, .z = centre.z},
      Vec3{.x = centre.x, .y = centre.y, .z = centre.z - kCellWidth},
      Vec3{.x = centre.x, .y = centre.y, .z = centre.z + kCellWidth},
  };
  return std::ranges::any_of(neighbours, [](const Vec3& neighbour) {
    return ComputeDistanceToSphere(neighbour, nullptr) >= 0;
  });
}

// The reference for the air cells beside liquid of the sphere grid: a cell whose centre is outside the sphere or on it
// and that has one of the six points one cell width from its centre inside it.
bool ComputeIsAirCellBesideLiquidOfSphere(Vec3 centre) {
  if (ComputeDistanceToSphere(centre, nullptr) < 0) {
    return false;
  }
  const std::array<Vec3, 6> neighbours = {
      Vec3{.x = centre.x - kCellWidth, .y = centre.y, .z = centre.z},
      Vec3{.x = centre.x + kCellWidth, .y = centre.y, .z = centre.z},
      Vec3{.x = centre.x, .y = centre.y - kCellWidth, .z = centre.z},
      Vec3{.x = centre.x, .y = centre.y + kCellWidth, .z = centre.z},
      Vec3{.x = centre.x, .y = centre.y, .z = centre.z - kCellWidth},
      Vec3{.x = centre.x, .y = centre.y, .z = centre.z + kCellWidth},
  };
  return std::ranges::any_of(neighbours, [](const Vec3& neighbour) {
    return ComputeDistanceToSphere(neighbour, nullptr) < 0;
  });
}

// What a cell of the sphere grid is for the curvature.
enum class SphereCellKind : std::uint8_t {
  kSurfaceCell,  // Liquid beside air.
  kAirBesideLiquid,
  kOther,
};

// Checks the curvature of the cell at `place`: for a surface cell of the reference and for an air cell beside liquid,
// near that of the sphere through its centre, 2 / (R + centre distance): a liquid centre lies up to 1 w inside the
// surface (a point at 1 w is outside), so that is up to 14 % above 2 / R = 250 1/m (13.3 % in this scene), which stays
// a lower bound; an air centre lies up to 1 w outside (a point at 1 w is inside), so it is below 2 / R; for any other
// cell, 0. Returns the kind of the cell.
// NOLINTBEGIN(readability-function-cognitive-complexity)
// clang-tidy: each EXPECT_ macro expands to a branch, and this function checks four things of a cell.
SphereCellKind
CheckCurvatureOfCell(const grid::GridTables& tables, const GeometrySnapshot& snapshot, std::uint32_t place) {
  const grid::CellPlaceIndex cell = {.value = place};
  const double surface_curvature = snapshot.cells->data()[place].surface_curvature;
  const bool has_surface_curvature = snapshot.cells->data()[place].has_surface_curvature;
  const Vec3 centre = grid::ComputeCellCenter(tables, cell);
  const bool is_surface_cell = ComputeIsSurfaceCellOfSphere(centre);
  const bool is_air_beside_liquid = ComputeIsAirCellBesideLiquidOfSphere(centre);
  if (!is_surface_cell && !is_air_beside_liquid) {
    EXPECT_EQ(surface_curvature, 0.0) << "other cell at place " << place;
    EXPECT_FALSE(has_surface_curvature) << "other cell at place " << place;
    return SphereCellKind::kOther;
  }
  const double centre_distance = ComputeDistanceToSphere(centre, nullptr);
  const double expected_curvature = 2.0 / (kSphereRadius + centre_distance);
  EXPECT_NEAR(surface_curvature, expected_curvature, kCurvatureTolerance * expected_curvature)
      << "cell beside the surface at place " << place;
  EXPECT_TRUE(has_surface_curvature) << "cell beside the surface at place " << place;
  if (is_surface_cell) {
    EXPECT_GT(surface_curvature, (1.0 - kCurvatureTolerance) * 2.0 / kSphereRadius) << "place " << place;
    return SphereCellKind::kSurfaceCell;
  }
  EXPECT_LT(surface_curvature, (1.0 + kCurvatureTolerance) * 2.0 / kSphereRadius) << "place " << place;
  return SphereCellKind::kAirBesideLiquid;
}
// NOLINTEND(readability-function-cognitive-complexity)

// How many cells of each kind of the sphere grid a run has.
struct SphereCellCounts {
  std::size_t surface_cell_count = 0;
  std::size_t air_cell_count = 0;
};

// Checks the curvature of every active cell of the sphere run and counts the surface cells and the air cells beside
// liquid.
SphereCellCounts CheckCurvatureOfSphereCells(const SurfaceRun& run) {
  const grid::GridTables tables = run.test_grid.grid.tables(RunOn::kCpu);
  const std::uint32_t cell_place_count = tables.block_count * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  SphereCellCounts counts;
  for (std::uint32_t place = 0; place < cell_place_count; ++place) {
    if (!grid::ComputeIsActiveCellPlace(tables, {.value = place})) {
      continue;
    }
    const SphereCellKind kind = CheckCurvatureOfCell(tables, *run.snapshot, place);
    counts.surface_cell_count += kind == SphereCellKind::kSurfaceCell ? 1U : 0U;
    counts.air_cell_count += kind == SphereCellKind::kAirBesideLiquid ? 1U : 0U;
  }
  return counts;
}

TEST(FindLiquidSurface, SphereSurfaceCells_CurvatureNearTwoOverRadius) {
  const std::unique_ptr<SurfaceRun> run = BuildSphereRun(kSurfaceTension);
  ASSERT_NE(run, nullptr);
  ASSERT_TRUE(run->snapshot.has_value());
  const SphereCellCounts counts = CheckCurvatureOfSphereCells(*run);
  // 4 pi R^2 / w^2 = 804 cells of area w^2 would cover the sphere; the cells that touch air by a face are fewer, and
  // the air cells that touch liquid by a face are about as many.
  EXPECT_GT(counts.surface_cell_count, 500U);
  EXPECT_LT(counts.surface_cell_count, 1000U);
  EXPECT_GT(counts.air_cell_count, 500U);
  EXPECT_LT(counts.air_cell_count, 1000U);
}

// Liquid below the plane z = 9 w and above the plane z = 10 w, w the cell width: an air layer of one cell, the layer of
// cells at z 9 w to 10 w. The distance is the smaller of the two distances to the planes, negative in the liquid.
double ComputeDistanceOutsideAirLayerOfOneCell(Vec3 position, const void* /*context*/) {
  return std::min(position.z - (9.0 * kCellWidth), (10.0 * kCellWidth) - position.z);
}

// Checks every active cell of the run of the air layer: an air cell holds 0 exactly and has no curvature
// (has_surface_curvature false), a liquid cell next to it is on a flat surface and holds 0 within 1e-6 1/m. Returns how
// many air cells it saw.
// NOLINTBEGIN(readability-function-cognitive-complexity)
// clang-tidy: each EXPECT_ macro expands to a branch, and this function checks each cell of a loop.
std::size_t CheckCurvatureOfAirLayerCells(const SurfaceRun& run) {
  const grid::GridTables tables = run.test_grid.grid.tables(RunOn::kCpu);
  const std::uint32_t cell_place_count = tables.block_count * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  std::size_t air_cell_count = 0;
  for (std::uint32_t place = 0; place < cell_place_count; ++place) {
    if (!grid::ComputeIsActiveCellPlace(tables, {.value = place})) {
      continue;
    }
    const CellGeometry& cell = run.snapshot->cells->data()[place];
    if (cell.content == CellContent::kAir) {
      ++air_cell_count;
      EXPECT_EQ(cell.surface_curvature, 0.0) << "place " << place;
      EXPECT_FALSE(cell.has_surface_curvature) << "place " << place;
    } else {
      EXPECT_NEAR(cell.surface_curvature, 0.0, 1e-6) << "place " << place;
    }
  }
  return air_cell_count;
}
// NOLINTEND(readability-function-cognitive-complexity)

TEST(FindLiquidSurface, AirCellWithNoSurfaceDirection_HoldsZeroAndTheStepSucceeds) {
  // At the middle of an air layer of one cell the two planes are equally near, so the centred difference along z is 0
  // and the gradient has no direction: the air cell has no curvature and holds 0, and the step does not fail for it.
  // The liquid cells above and below, whose gradient has a direction, are surface cells of a flat surface.
  auto test_grid =
      BuildBoxGrid(RunOn::kCpu, {}, kCellWidth, {.x = kCellsPerAxis, .y = kCellsPerAxis, .z = kCellsPerAxis});
  ASSERT_TRUE(test_grid.has_value());
  const std::unique_ptr<SurfaceRun> run =
      BuildSurfaceRun(std::move(*test_grid), ComputeDistanceOutsideAirLayerOfOneCell, kSurfaceTension);
  ASSERT_NE(run, nullptr);
  ASSERT_TRUE(run->snapshot.has_value()) << static_cast<int>(run->snapshot.error().error);
  EXPECT_EQ(CheckCurvatureOfAirLayerCells(*run), std::size_t{kCellsPerAxis} * kCellsPerAxis);
}

TEST(FindLiquidSurface, SphereAtZeroSurfaceTension_EveryCurvatureIsZero) {
  const std::unique_ptr<SurfaceRun> run = BuildSphereRun(0.0);
  ASSERT_NE(run, nullptr);
  ASSERT_TRUE(run->snapshot.has_value());
  const grid::GridTables tables = run->test_grid.grid.tables(RunOn::kCpu);
  const std::uint32_t cell_place_count = tables.block_count * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  for (std::uint32_t place = 0; place < cell_place_count; ++place) {
    EXPECT_EQ(run->snapshot->cells->data()[place].surface_curvature, 0.0);
  }
}

TEST(FindLiquidSurface, SphereAtZeroSurfaceTension_StepLimitIsInfinite) {
  const std::unique_ptr<SurfaceRun> run = BuildSphereRun(0.0);
  ASSERT_NE(run, nullptr);
  ASSERT_TRUE(run->snapshot.has_value());
  EXPECT_EQ(run->snapshot->surface_tension_step_limit, std::numeric_limits<double>::infinity());
}

TEST(FindLiquidSurface, SphereStepLimit_IsTheClosedFormAtTheCellWidth) {
  // Water, sigma 0.0728, w = 1 mm: sqrt(1000 x 1e-9 / (4 pi x 0.0728)) = 1.0455e-3 s.
  const std::unique_ptr<SurfaceRun> run = BuildSphereRun(kSurfaceTension);
  ASSERT_NE(run, nullptr);
  ASSERT_TRUE(run->snapshot.has_value());
  EXPECT_NEAR(run->snapshot->surface_tension_step_limit, 1.0455e-3, kLimitTolerance * 1.0455e-3);
}

TEST(FindLiquidSurface, StepLimit_IsSmallestOverSurfaceCells) {
  // Big cells of 0.2 m wide, the 8 middle ones split into cells of 0.1 m wide. The liquid fills the grid, so the only
  // surface cells are the big cells at the grid edge: the limit is that of 0.2 m, 1.0455 s x 2^1.5 = 2.957 s. A limit
  // over every cell would be that of the small cells, 1.0455 s, which are smaller and are not surface cells.
  auto test_grid = BuildTwoLevelGrid(
      RunOn::kCpu,
      {.x = -0.4, .y = -0.4, .z = -0.4},
      0.1,
      {.x = 4, .y = 4, .z = 4},
      {.low_corner = {.x = -0.2, .y = -0.2, .z = -0.2}, .high_corner = {.x = 0.2, .y = 0.2, .z = 0.2}}
  );
  ASSERT_TRUE(test_grid.has_value());
  const std::unique_ptr<SurfaceRun> run =
      BuildSurfaceRun(std::move(*test_grid), ComputeDistanceToFarPlane, kSurfaceTension);
  ASSERT_NE(run, nullptr);
  ASSERT_TRUE(run->snapshot.has_value());
  const double big_cell_limit = 1.0455 * std::pow(2.0, 1.5);
  EXPECT_NEAR(run->snapshot->surface_tension_step_limit, big_cell_limit, kLimitTolerance * big_cell_limit);
}

TEST(FindLiquidSurface, AirCellsOfTheSmallSizeLevel_DoNotLowerTheStepLimit) {
  // The air fills the split box [-0.2, 0.2]^3 m exactly and the liquid is the big cells around it. The 56 outer small
  // air cells touch liquid and have a curvature, but the step limit is over the liquid surface cells, which are big: it
  // is that of 0.2 m, 2.957 s. A limit over the small air cells would be 1.0455 s.
  auto test_grid = BuildTwoLevelGrid(
      RunOn::kCpu,
      {.x = -0.4, .y = -0.4, .z = -0.4},
      0.1,
      {.x = 4, .y = 4, .z = 4},
      {.low_corner = {.x = -0.2, .y = -0.2, .z = -0.2}, .high_corner = {.x = 0.2, .y = 0.2, .z = 0.2}}
  );
  ASSERT_TRUE(test_grid.has_value());
  const std::unique_ptr<SurfaceRun> run =
      BuildSurfaceRun(std::move(*test_grid), ComputeDistanceToBoxOfAir, kSurfaceTension);
  ASSERT_NE(run, nullptr);
  ASSERT_TRUE(run->snapshot.has_value()) << static_cast<int>(run->snapshot.error().error);
  const double big_cell_limit = 1.0455 * std::pow(2.0, 1.5);
  EXPECT_NEAR(run->snapshot->surface_tension_step_limit, big_cell_limit, kLimitTolerance * big_cell_limit);
}

TEST(FindLiquidSurface, SurfaceCellsOfTheSmallSizeLevel_StepLimitUsesTheirOwnWidth) {
  // The liquid fills the split box exactly: its 4 x 4 x 4 cells of 0.1 m are liquid and the 56 outer ones touch the air
  // of the big cells around them, so every surface cell is small and the limit is 1.0455 s. A base width of 0.2 m for
  // every cell would give 2.957 s.
  auto test_grid = BuildTwoLevelGrid(
      RunOn::kCpu,
      {.x = -0.4, .y = -0.4, .z = -0.4},
      0.1,
      {.x = 4, .y = 4, .z = 4},
      {.low_corner = {.x = -0.2, .y = -0.2, .z = -0.2}, .high_corner = {.x = 0.2, .y = 0.2, .z = 0.2}}
  );
  ASSERT_TRUE(test_grid.has_value());
  const std::unique_ptr<SurfaceRun> run = BuildSurfaceRun(std::move(*test_grid), ComputeDistanceToBox, kSurfaceTension);
  ASSERT_NE(run, nullptr);
  ASSERT_TRUE(run->snapshot.has_value());
  EXPECT_NEAR(run->snapshot->surface_tension_step_limit, 1.0455, kLimitTolerance * 1.0455);
}

}  // namespace
}  // namespace fluidity::pressure
