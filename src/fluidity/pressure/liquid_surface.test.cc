#include "fluidity/pressure/liquid_surface.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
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
#include "fluidity/base/run_on.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/geometry_clip_math.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/liquid_surface_steps.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_status_record.h"
#include "fluidity/pressure/surface_tension.h"
#include "fluidity/pressure/testing/pressure_scenes.h"
#include "fluidity/pressure/viscosity_geometry.h"

namespace fluidity::pressure {
namespace {

constexpr double kCellWidth = 0.1;  // m, the cells of the box scenes: 4 x 4 x 4 of them in one cell block.
constexpr double kCellVolume = kCellWidth * kCellWidth * kCellWidth;  // m3.
constexpr double kPieceArea = kCellWidth * kCellWidth;  // m2.
constexpr double kTolerance = 1e-14;  // Areas and volumes of a few operations on numbers of the size of 1e-3.
constexpr double kLightestDensity = 1000.0;  // kg/m3, water.
constexpr std::uint64_t kStepTry = 7;
constexpr std::uint64_t kMarkBefore = 9;  // A mark that a check leaves alone and a write sets to 0.

// A distance as a function of position, for the plane z = *context (liquid below it): z minus the height.
double ComputeDistanceToHorizontalPlane(Vec3 position, const void* context) {
  return position.z - *static_cast<const double*>(context);
}

// Liquid everywhere: the distance to the surface is -1 m.
double ComputeDistanceInsideLiquid(Vec3 /*position*/, const void* /*context*/) {
  return -1.0;
}

// No solid anywhere: the distance to the solid is +1 m.
double ComputeDistanceToNoSolid(Vec3 /*position*/, const void* /*context*/) {
  return 1.0;
}

// The solid half space x < 0.15 m: positive outside it, negative inside.
double ComputeDistanceToLowXHalfSpace(Vec3 position, const void* /*context*/) {
  return position.x - 0.15;
}

// A thin diagonal sheet of thickness 0.02 m along x + y = 0.3 m, the same in every z: negative inside the sheet.
double ComputeDistanceToDiagonalSheet(Vec3 position, const void* /*context*/) {
  return (std::abs(position.x + position.y - 0.3) / std::numbers::sqrt2) - 0.01;
}

// A plate of thickness 0.002 m on the plane x = 0.2 m, which is a face of the box scenes: negative inside the plate.
double ComputeDistanceToPlateOnFace(Vec3 position, const void* /*context*/) {
  return std::abs(position.x - 0.2) - 0.001;
}

// Open only within 0.02 m of the point (-0.1, -0.1, 0.2) m, and solid everywhere else: that point is a corner of the
// small cells of the scenes with two cell sizes and the centre of the bottom face of the big cell above, not a corner
// of it.
double ComputeDistanceToOpenSpotAtHangingCorner(Vec3 position, const void* /*context*/) {
  const double dx = position.x + 0.1;
  const double dy = position.y + 0.1;
  const double dz = position.z - 0.2;
  return 0.02 - std::sqrt((dx * dx) + (dy * dy) + (dz * dz));
}

// 0.3 m/s along x, -0.2 m/s along y, 0.1 m/s along z.
double ComputeSolidNormalVelocity(Vec3 /*face_position*/, Axis axis, const void* /*context*/) {
  switch (axis) {
    case Axis::kX:
      return 0.3;
    case Axis::kY:
      return -0.2;
    case Axis::kZ:
      return 0.1;
  }
  return 0.0;
}

BufferSizes BuildSizesForBlocks(std::uint32_t block_count, bool has_viscous_ingredient = false) {
  return {
      .max_cells = block_count * 64,
      .max_face_pieces = block_count * 240,
      .max_corners = block_count * 125,
      .max_air_pockets = 8,
      .max_free_solids = 3,
      .max_free_solid_pushes = 64,
      .max_boundary_materials = 2,
      .has_viscous_ingredient = has_viscous_ingredient,
      .size_level_count = 1,
  };
}

// The functions that make a scene: the distance to the surface, the distance to the solid and the solid velocity.
struct SceneFunctions {
  SurfaceDistanceFunction distance_to_surface = nullptr;
  const void* surface_context = nullptr;
  SurfaceDistanceFunction distance_to_solid = ComputeDistanceToNoSolid;
  const void* solid_context = nullptr;
  SolidNormalVelocityFunction solid_normal_velocity = nullptr;
  double surface_tension_max = 0;  // N/m: above 0 writes the curvature cells and asks FindLiquidSurface for curvature.
  bool has_viscous_ingredient = false;  // Builds the buffers with the cell eighths and asks for them.
  bool has_viscous_buffers = false;  // Builds the buffers with the cell eighths, the call not asking for them.
};

// A grid, its distance and solid arrays written from functions, and buffers for the grid's blocks.
struct Scene {
  grid::TestGrid test_grid;
  SurfaceArrays surface;
  SolidArrays solids;
  PressureBuffersHeld held;
  double surface_tension_max = 0;  // N/m.
  double step_duration = 0.01;  // s.
  bool has_viscous_ingredient = false;  // What the call asks for.

  [[nodiscard]] LiquidSurfaceInputs inputs() const {
    return {
        .grid = &test_grid.grid,
        .blocks = test_grid.grid.all_blocks(),
        .distance_to_surface = surface.distances(),
        .solids = solids.coverage(),
        .step_start_time = 0.25,
        .step_duration = step_duration,
        .surface_tension_max = surface_tension_max,
        .lightest_density = surface_tension_max > 0 ? kLightestDensity : 0.0,
        .has_viscous_ingredient = has_viscous_ingredient,
        .step_try = kStepTry,
    };
  }
};

std::unique_ptr<Scene> BuildSceneOnGrid(grid::TestGrid test_grid, const SceneFunctions& functions) {
  auto surface = BuildSurfaceFromFunction(
      test_grid.grid,
      functions.distance_to_surface,
      functions.surface_context,
      functions.surface_tension_max
  );
  EXPECT_TRUE(surface.has_value());
  auto solids = BuildSolidFromFunction(
      test_grid.grid,
      functions.distance_to_solid,
      functions.solid_normal_velocity,
      functions.solid_context
  );
  EXPECT_TRUE(solids.has_value());
  const bool has_viscous_buffers = functions.has_viscous_ingredient || functions.has_viscous_buffers;
  auto held = BuildHeldPressureBuffers(
      BuildSizesForBlocks(test_grid.grid.counts().cell_blocks, has_viscous_buffers),
      RunOn::kCpu
  );
  EXPECT_TRUE(held.has_value());
  if (!surface.has_value() || !solids.has_value() || !held.has_value()) {
    return nullptr;
  }
  return std::make_unique<Scene>(Scene{
      .test_grid = std::move(test_grid),
      .surface = std::move(*surface),
      .solids = std::move(*solids),
      .held = std::move(*held),
      .surface_tension_max = functions.surface_tension_max,
      .has_viscous_ingredient = functions.has_viscous_ingredient,
  });
}

// The box of 4 x 4 x 4 cells of 0.1 m: one cell block.
std::unique_ptr<Scene> BuildBoxScene(const SceneFunctions& functions) {
  auto test_grid = BuildBoxGrid(RunOn::kCpu, {}, kCellWidth, {.x = 4, .y = 4, .z = 4});
  EXPECT_TRUE(test_grid.has_value());
  if (!test_grid.has_value()) {
    return nullptr;
  }
  return BuildSceneOnGrid(std::move(*test_grid), functions);
}

std::uint64_t& ToGeometryMark(Scene& scene) {
  return ToPressureArrays(*scene.held.buffers).geometry_step_try;
}

// The place of the cell at `coord` in the one cell block of the box scenes.
std::uint32_t ToCellPlace(grid::CellCoord coord) {
  return static_cast<std::uint32_t>((((coord.z * 4) + coord.y) * 4) + coord.x);
}

// The face place of a face piece of `axis` whose centre is at `position`, within 1e-9 m; kNoIndex when none.
std::uint32_t FindPieceAt(const grid::GridTables& tables, Axis axis, Vec3 position) {
  const std::uint32_t face_place_count = tables.block_count * static_cast<std::uint32_t>(grid::kFacePlacesPerBlock);
  for (std::uint32_t place = 0; place < face_place_count; ++place) {
    const grid::FacePlaceIndex face = {.value = place};
    if (tables.face_piece_kinds[place] == grid::FacePieceKind::kNotAPiece || grid::ToAxis(face) != axis) {
      continue;
    }
    const Vec3 centre = grid::ComputeFacePosition(tables, face);
    const bool is_there = std::abs(centre.x - position.x) < 1e-9 && std::abs(centre.y - position.y) < 1e-9
        && std::abs(centre.z - position.z) < 1e-9;
    if (is_there) {
      return place;
    }
  }
  return grid::kNoIndex;
}

const CellGeometry& ReadCell(const GeometrySnapshot& snapshot, std::uint32_t place) {
  return snapshot.cells->data()[place];
}

const FacePieceGeometry& ReadPiece(const GeometrySnapshot& snapshot, std::uint32_t place) {
  return snapshot.face_pieces->data()[place];
}

TEST(FindLiquidSurface, FlatPlaneBetweenLayers_HalfwayPressureDistance) {
  // Liquid below z = 0.2 m: cell layers 0 and 1 have centre distances -0.15 m and -0.05 m, layers 2 and 3 +0.05 m and
  // +0.15 m. Layer 1 and layer 2 meet at the plane: the share is 0.05 / 0.10 = 0.5 and the pressure distance 0.05 m.
  double height = 0.2;
  const std::unique_ptr<Scene> scene = BuildBoxScene({
      .distance_to_surface = ComputeDistanceToHorizontalPlane,
      .surface_context = &height,
  });
  ASSERT_NE(scene, nullptr);

  const std::expected<GeometrySnapshot, PressureFailure> snapshot =
      FindLiquidSurface(scene->inputs(), *scene->held.buffers);

  ASSERT_TRUE(snapshot.has_value());
  const grid::GridTables tables = scene->test_grid.grid.tables(RunOn::kCpu);
  EXPECT_EQ(ReadCell(*snapshot, ToCellPlace({.x = 1, .y = 2, .z = 1})).content, CellContent::kLiquid);
  EXPECT_NEAR(
      ReadCell(*snapshot, ToCellPlace({.x = 1, .y = 2, .z = 1})).filled_volume,
      kCellVolume,
      kTolerance * kCellWidth
  );
  EXPECT_NEAR(ReadCell(*snapshot, ToCellPlace({.x = 1, .y = 2, .z = 1})).distance_to_surface, -0.05, kTolerance);
  EXPECT_EQ(ReadCell(*snapshot, ToCellPlace({.x = 1, .y = 2, .z = 2})).content, CellContent::kAir);
  EXPECT_NEAR(
      ReadCell(*snapshot, ToCellPlace({.x = 1, .y = 2, .z = 2})).air_volume,
      kCellVolume,
      kTolerance * kCellWidth
  );
  const std::uint32_t between_layers = FindPieceAt(tables, Axis::kZ, {.x = 0.25, .y = 0.15, .z = 0.2});
  ASSERT_NE(between_layers, grid::kNoIndex);
  const FacePieceGeometry& piece = ReadPiece(*snapshot, between_layers);
  EXPECT_EQ(piece.ends, FacePieceEnds::kLiquidToAir);
  EXPECT_NEAR(piece.liquid_share, 0.5, kTolerance);
  EXPECT_NEAR(piece.pressure_distance, 0.05, kTolerance);
  EXPECT_NEAR(piece.open_area, kPieceArea, kTolerance * kPieceArea);
  // The piece lies in the plane of the surface: its corner distances are 0, which is not air.
  EXPECT_EQ(piece.air_open_area, 0.0);
  const std::uint32_t inside_liquid = FindPieceAt(tables, Axis::kZ, {.x = 0.25, .y = 0.15, .z = 0.1});
  ASSERT_NE(inside_liquid, grid::kNoIndex);
  EXPECT_EQ(ReadPiece(*snapshot, inside_liquid).ends, FacePieceEnds::kLiquidToLiquid);
  EXPECT_NEAR(ReadPiece(*snapshot, inside_liquid).pressure_distance, kCellWidth, kTolerance);
  const std::uint32_t inside_air = FindPieceAt(tables, Axis::kZ, {.x = 0.25, .y = 0.15, .z = 0.3});
  ASSERT_NE(inside_air, grid::kNoIndex);
  EXPECT_EQ(ReadPiece(*snapshot, inside_air).ends, FacePieceEnds::kNoLiquid);
  EXPECT_EQ(snapshot->lengthened_distance_count, 0U);
}

TEST(FindLiquidSurface, Success_SnapshotCarriesTheCallsValues) {
  double height = 0.2;
  const std::unique_ptr<Scene> scene = BuildBoxScene({
      .distance_to_surface = ComputeDistanceToHorizontalPlane,
      .surface_context = &height,
  });
  ASSERT_NE(scene, nullptr);
  ToGeometryMark(*scene) = kMarkBefore;

  const std::expected<GeometrySnapshot, PressureFailure> snapshot =
      FindLiquidSurface(scene->inputs(), *scene->held.buffers);

  ASSERT_TRUE(snapshot.has_value());
  EXPECT_EQ(snapshot->step_try, kStepTry);
  EXPECT_EQ(snapshot->arrays_step_try, &ToGeometryMark(*scene));
  EXPECT_EQ(*snapshot->arrays_step_try, kStepTry);
  EXPECT_EQ(snapshot->step_start_time, 0.25);
  EXPECT_EQ(snapshot->step_duration, 0.01);
  EXPECT_EQ(snapshot->grid_version.value, scene->test_grid.grid.version().value);
  EXPECT_EQ(snapshot->surface_tension_step_limit, std::numeric_limits<double>::infinity());
  EXPECT_EQ(snapshot->cell_eighths, nullptr);
  EXPECT_EQ(snapshot->face_piece_centres, nullptr);
  EXPECT_EQ(snapshot->cells->grid_version().value, scene->test_grid.grid.version().value);
  EXPECT_EQ(snapshot->face_pieces->block_count(), scene->test_grid.grid.counts().cell_blocks);
}

TEST(FindLiquidSurface, SolidOfOtherGridVersion_IsWrongGridVersion) {
  // Solid arrays written for a grid of 8 cell blocks are bound to another block count than the box of 1 block.
  double height = 0.2;
  const SceneFunctions functions = {
      .distance_to_surface = ComputeDistanceToHorizontalPlane,
      .surface_context = &height,
  };
  const std::unique_ptr<Scene> scene = BuildBoxScene(functions);
  ASSERT_NE(scene, nullptr);
  auto bigger_grid = BuildBoxGrid(RunOn::kCpu, {}, kCellWidth, {.x = 8, .y = 8, .z = 8});
  ASSERT_TRUE(bigger_grid.has_value());
  auto other_solids = BuildSolidFromFunction(bigger_grid->grid, ComputeDistanceToNoSolid, nullptr, nullptr);
  ASSERT_TRUE(other_solids.has_value());
  LiquidSurfaceInputs inputs = scene->inputs();
  inputs.solids = other_solids->coverage();
  ToGeometryMark(*scene) = kMarkBefore;

  const std::expected<GeometrySnapshot, PressureFailure> snapshot = FindLiquidSurface(inputs, *scene->held.buffers);

  ASSERT_FALSE(snapshot.has_value());
  EXPECT_EQ(snapshot.error().error, PressureError::kWrongGridVersion);
  EXPECT_EQ(ToGeometryMark(*scene), kMarkBefore);
}

TEST(FindLiquidSurface, DistancesOfOtherGridVersion_IsWrongGridVersion) {
  double height = 0.2;
  const SceneFunctions functions = {
      .distance_to_surface = ComputeDistanceToHorizontalPlane,
      .surface_context = &height,
  };
  const std::unique_ptr<Scene> scene = BuildBoxScene(functions);
  ASSERT_NE(scene, nullptr);
  auto bigger_grid = BuildBoxGrid(RunOn::kCpu, {}, kCellWidth, {.x = 8, .y = 8, .z = 8});
  ASSERT_TRUE(bigger_grid.has_value());
  auto other_surface = BuildSurfaceFromFunction(bigger_grid->grid, ComputeDistanceToHorizontalPlane, &height, 0);
  ASSERT_TRUE(other_surface.has_value());
  LiquidSurfaceInputs inputs = scene->inputs();
  inputs.distance_to_surface = other_surface->distances();

  const std::expected<GeometrySnapshot, PressureFailure> snapshot = FindLiquidSurface(inputs, *scene->held.buffers);

  ASSERT_FALSE(snapshot.has_value());
  EXPECT_EQ(snapshot.error().error, PressureError::kWrongGridVersion);
}

TEST(FindLiquidSurface, StepTryZero_IsBadInput) {
  double height = 0.2;
  const std::unique_ptr<Scene> scene = BuildBoxScene({
      .distance_to_surface = ComputeDistanceToHorizontalPlane,
      .surface_context = &height,
  });
  ASSERT_NE(scene, nullptr);
  LiquidSurfaceInputs inputs = scene->inputs();
  inputs.step_try = 0;
  ToGeometryMark(*scene) = kMarkBefore;

  const std::expected<GeometrySnapshot, PressureFailure> snapshot = FindLiquidSurface(inputs, *scene->held.buffers);

  ASSERT_FALSE(snapshot.has_value());
  EXPECT_EQ(snapshot.error().error, PressureError::kBadInput);
  EXPECT_EQ(ToGeometryMark(*scene), kMarkBefore);
}

// NOLINTBEGIN(readability-function-cognitive-complexity)
// clang-tidy: each ASSERT_ and EXPECT_ macro expands to a branch.
TEST(FindLiquidSurface, ValuesOutOfRange_AreBadInput) {
  double height = 0.2;
  const std::unique_ptr<Scene> scene = BuildBoxScene({
      .distance_to_surface = ComputeDistanceToHorizontalPlane,
      .surface_context = &height,
  });
  ASSERT_NE(scene, nullptr);
  const double not_a_number = std::numeric_limits<double>::quiet_NaN();
  const LiquidSurfaceInputs good = scene->inputs();
  LiquidSurfaceInputs bad_start_time = good;
  bad_start_time.step_start_time = not_a_number;
  LiquidSurfaceInputs zero_duration = good;
  zero_duration.step_duration = 0;
  LiquidSurfaceInputs negative_tension = good;
  negative_tension.surface_tension_max = -1;
  LiquidSurfaceInputs tension_without_density = good;
  tension_without_density.surface_tension_max = 0.0728;
  tension_without_density.lightest_density = 0;
  LiquidSurfaceInputs bad_density = good;
  bad_density.lightest_density = std::numeric_limits<double>::infinity();
  LiquidSurfaceInputs no_grid = good;
  no_grid.grid = nullptr;
  LiquidSurfaceInputs no_solids = good;
  no_solids.solids.distance_to_solid = nullptr;
  LiquidSurfaceInputs no_corner_distances = good;
  no_corner_distances.distance_to_surface.at_corners = nullptr;
  LiquidSurfaceInputs range_past_the_grid = good;
  range_past_the_grid.blocks = {.first_block = 0, .block_count = 2};
  LiquidSurfaceInputs empty_range = good;
  empty_range.blocks = {.first_block = 0, .block_count = 0};
  const std::array<const LiquidSurfaceInputs*, 10> bad_inputs = {
      &bad_start_time,
      &zero_duration,
      &negative_tension,
      &tension_without_density,
      &bad_density,
      &no_grid,
      &no_solids,
      &no_corner_distances,
      &range_past_the_grid,
      &empty_range,
  };
  ToGeometryMark(*scene) = kMarkBefore;

  for (const LiquidSurfaceInputs* bad : bad_inputs) {
    const std::expected<GeometrySnapshot, PressureFailure> snapshot = FindLiquidSurface(*bad, *scene->held.buffers);
    ASSERT_FALSE(snapshot.has_value());
    EXPECT_EQ(snapshot.error().error, PressureError::kBadInput);
    EXPECT_EQ(ToGeometryMark(*scene), kMarkBefore);
  }
}
// NOLINTEND(readability-function-cognitive-complexity)

TEST(FindLiquidSurface, ThinSolidWallInCell_IsCellSplitBySolid) {
  // The sheet x + y = 0.3 m is thin: it blocks the corners on that line, such as (0.2, 0.1) and (0.1, 0.2), and leaves
  // the corners (0.1, 0.1) and (0.2, 0.2) of cell {1, 1, z} open and not joined by any edge, with liquid at both. The
  // first cell of ascending place that the sheet splits is {2, 0, 0}, whose open corners are (0.2, 0) and (0.3, 0.1).
  const std::unique_ptr<Scene> scene = BuildBoxScene({
      .distance_to_surface = ComputeDistanceInsideLiquid,
      .distance_to_solid = ComputeDistanceToDiagonalSheet,
  });
  ASSERT_NE(scene, nullptr);
  ToGeometryMark(*scene) = kMarkBefore;

  const std::expected<GeometrySnapshot, PressureFailure> snapshot =
      FindLiquidSurface(scene->inputs(), *scene->held.buffers);

  ASSERT_FALSE(snapshot.has_value());
  EXPECT_EQ(snapshot.error().error, PressureError::kCellSplitBySolid);
  EXPECT_EQ(snapshot.error().cell_index.value, ToCellPlace({.x = 2, .y = 0, .z = 0}));
  EXPECT_EQ(ToGeometryMark(*scene), 0U);
}

TEST(FindLiquidSurface, ThinSolidWallWithoutLiquid_IsNotASplit) {
  // The same sheet with the surface at z = 0.03 m. Every cell centre is in air (the lowest is at z = 0.05 m), but the
  // bottom corners of cell {2, 0, 0}, (0.2, 0) and (0.3, 0.1) at z = 0, are wet, open and not joined: the cell is
  // split in its wet part only, and the call must not report it because its centre is dry.
  double height = 0.03;
  const std::unique_ptr<Scene> scene = BuildBoxScene({
      .distance_to_surface = ComputeDistanceToHorizontalPlane,
      .surface_context = &height,
      .distance_to_solid = ComputeDistanceToDiagonalSheet,
  });
  ASSERT_NE(scene, nullptr);

  const std::expected<GeometrySnapshot, PressureFailure> snapshot =
      FindLiquidSurface(scene->inputs(), *scene->held.buffers);

  ASSERT_TRUE(snapshot.has_value());
  EXPECT_EQ(ReadCell(*snapshot, ToCellPlace({.x = 2, .y = 0, .z = 0})).content, CellContent::kAir);
}

TEST(FindLiquidSurface, SolidVolumeRate_IsBlockedAreaTimesNormalVelocity) {
  // The solid x < 0.15 m, liquid everywhere. The x pieces at x = 0.1 m are blocked whole: rate 0.01 m2 x 0.3 m/s. The
  // y and z pieces of the cells x in [0.1, 0.2] are blocked on the half x < 0.15: 0.005 m2 x -0.2 m/s and x 0.1 m/s.
  const std::unique_ptr<Scene> scene = BuildBoxScene({
      .distance_to_surface = ComputeDistanceInsideLiquid,
      .distance_to_solid = ComputeDistanceToLowXHalfSpace,
      .solid_normal_velocity = ComputeSolidNormalVelocity,
  });
  ASSERT_NE(scene, nullptr);

  const std::expected<GeometrySnapshot, PressureFailure> snapshot =
      FindLiquidSurface(scene->inputs(), *scene->held.buffers);

  ASSERT_TRUE(snapshot.has_value());
  const grid::GridTables tables = scene->test_grid.grid.tables(RunOn::kCpu);
  const std::uint32_t blocked_whole = FindPieceAt(tables, Axis::kX, {.x = 0.1, .y = 0.15, .z = 0.15});
  const std::uint32_t blocked_half_in_y = FindPieceAt(tables, Axis::kY, {.x = 0.15, .y = 0.2, .z = 0.15});
  const std::uint32_t blocked_half_in_z = FindPieceAt(tables, Axis::kZ, {.x = 0.15, .y = 0.15, .z = 0.2});
  const std::uint32_t open_whole = FindPieceAt(tables, Axis::kX, {.x = 0.2, .y = 0.15, .z = 0.15});
  ASSERT_NE(blocked_whole, grid::kNoIndex);
  ASSERT_NE(blocked_half_in_y, grid::kNoIndex);
  ASSERT_NE(blocked_half_in_z, grid::kNoIndex);
  ASSERT_NE(open_whole, grid::kNoIndex);
  EXPECT_NEAR(ReadPiece(*snapshot, blocked_whole).open_area, 0.0, kTolerance);
  EXPECT_NEAR(ReadPiece(*snapshot, blocked_whole).solid_volume_rate, kPieceArea * 0.3, kTolerance);
  EXPECT_NEAR(ReadPiece(*snapshot, blocked_half_in_y).open_area, 0.5 * kPieceArea, kTolerance);
  EXPECT_NEAR(ReadPiece(*snapshot, blocked_half_in_y).solid_volume_rate, 0.5 * kPieceArea * -0.2, kTolerance);
  EXPECT_NEAR(ReadPiece(*snapshot, blocked_half_in_z).open_area, 0.5 * kPieceArea, kTolerance);
  EXPECT_NEAR(ReadPiece(*snapshot, blocked_half_in_z).solid_volume_rate, 0.5 * kPieceArea * 0.1, kTolerance);
  EXPECT_NEAR(ReadPiece(*snapshot, open_whole).open_area, kPieceArea, kTolerance);
  EXPECT_EQ(ReadPiece(*snapshot, open_whole).solid_volume_rate, 0.0);
}

TEST(FindLiquidSurface, LiquidAgainstASolid_IsLiquidToSolidWithNoPressureDistance) {
  const std::unique_ptr<Scene> scene = BuildBoxScene({
      .distance_to_surface = ComputeDistanceInsideLiquid,
      .distance_to_solid = ComputeDistanceToLowXHalfSpace,
  });
  ASSERT_NE(scene, nullptr);

  const std::expected<GeometrySnapshot, PressureFailure> snapshot =
      FindLiquidSurface(scene->inputs(), *scene->held.buffers);

  ASSERT_TRUE(snapshot.has_value());
  const grid::GridTables tables = scene->test_grid.grid.tables(RunOn::kCpu);
  // The cells x in [0, 0.1] lie wholly inside the solid.
  EXPECT_EQ(ReadCell(*snapshot, ToCellPlace({.x = 0, .y = 1, .z = 1})).content, CellContent::kSolid);
  EXPECT_EQ(ReadCell(*snapshot, ToCellPlace({.x = 0, .y = 1, .z = 1})).open_volume, 0.0);
  EXPECT_EQ(ReadCell(*snapshot, ToCellPlace({.x = 1, .y = 1, .z = 1})).content, CellContent::kLiquid);
  const FacePieceGeometry& at_the_solid =
      ReadPiece(*snapshot, FindPieceAt(tables, Axis::kX, {.x = 0.1, .y = 0.15, .z = 0.15}));
  EXPECT_EQ(at_the_solid.ends, FacePieceEnds::kLiquidToSolid);
  EXPECT_EQ(at_the_solid.pressure_distance, 0.0);
  EXPECT_EQ(at_the_solid.liquid_share, 1.0);
  // The low x edge of the grid beside the solid cells holds no liquid cell at all.
  const FacePieceGeometry& at_the_edge =
      ReadPiece(*snapshot, FindPieceAt(tables, Axis::kX, {.x = 0.0, .y = 0.15, .z = 0.15}));
  EXPECT_EQ(at_the_edge.ends, FacePieceEnds::kNoLiquid);
}

TEST(FindLiquidSurface, LiquidBesideAPlateOnAFace_IsLiquidToSolidWithOpenAreaZero) {
  // The plate on the plane x = 0.2 m blocks the four corners of each piece there and no corner of any cell else. The
  // cells {1, y, z} and {2, y, z} are both liquid, not solid, and each keeps its open corners in one group, so neither
  // is split. The piece at x = 0.2 m has open area 0, so it ends at a solid: it does not join the two cells.
  const std::unique_ptr<Scene> scene = BuildBoxScene({
      .distance_to_surface = ComputeDistanceInsideLiquid,
      .distance_to_solid = ComputeDistanceToPlateOnFace,
  });
  ASSERT_NE(scene, nullptr);

  const std::expected<GeometrySnapshot, PressureFailure> snapshot =
      FindLiquidSurface(scene->inputs(), *scene->held.buffers);

  ASSERT_TRUE(snapshot.has_value());
  const grid::GridTables tables = scene->test_grid.grid.tables(RunOn::kCpu);
  EXPECT_EQ(ReadCell(*snapshot, ToCellPlace({.x = 1, .y = 1, .z = 1})).content, CellContent::kLiquid);
  EXPECT_EQ(ReadCell(*snapshot, ToCellPlace({.x = 2, .y = 1, .z = 1})).content, CellContent::kLiquid);
  const std::uint32_t plate_piece = FindPieceAt(tables, Axis::kX, {.x = 0.2, .y = 0.15, .z = 0.15});
  ASSERT_NE(plate_piece, grid::kNoIndex);
  const FacePieceGeometry& at_the_plate = ReadPiece(*snapshot, plate_piece);
  EXPECT_EQ(at_the_plate.open_area, 0.0);
  EXPECT_EQ(at_the_plate.ends, FacePieceEnds::kLiquidToSolid);
  EXPECT_EQ(at_the_plate.liquid_share, 1.0);
  EXPECT_EQ(at_the_plate.pressure_distance, 0.0);
  const std::uint32_t open_piece = FindPieceAt(tables, Axis::kX, {.x = 0.3, .y = 0.15, .z = 0.15});
  ASSERT_NE(open_piece, grid::kNoIndex);
  EXPECT_EQ(ReadPiece(*snapshot, open_piece).ends, FacePieceEnds::kLiquidToLiquid);
}

TEST(FindLiquidSurface, SolidBigCellBesideAnOpenCorner_IsLiquidToSolid) {
  // Cells of 0.1 m in the box [-0.2, 0.2) m on each axis, cells of 0.2 m around it. The solid fills everything but a
  // ball of 0.02 m around (-0.1, -0.1, 0.2), a corner of four small cells and only the centre of the bottom face of
  // the big cell above, whose 8 own corners are all inside the solid: that big cell is kSolid. The small cell {-0.15,
  // -0.15, 0.15} below the piece at z = 0.2 m has the open corner, so the piece has open area above 0 and still ends at
  // a solid, because the cell across it is kSolid.
  auto test_grid = BuildTwoLevelGrid(
      RunOn::kCpu,
      {.x = -0.4, .y = -0.4, .z = -0.4},
      kCellWidth,
      {.x = 4, .y = 4, .z = 4},
      {.low_corner = {.x = -0.2, .y = -0.2, .z = -0.2}, .high_corner = {.x = 0.2, .y = 0.2, .z = 0.2}}
  );
  ASSERT_TRUE(test_grid.has_value());
  const std::unique_ptr<Scene> scene = BuildSceneOnGrid(
      std::move(*test_grid),
      {
          .distance_to_surface = ComputeDistanceInsideLiquid,
          .distance_to_solid = ComputeDistanceToOpenSpotAtHangingCorner,
      }
  );
  ASSERT_NE(scene, nullptr);

  const std::expected<GeometrySnapshot, PressureFailure> snapshot =
      FindLiquidSurface(scene->inputs(), *scene->held.buffers);

  ASSERT_TRUE(snapshot.has_value());
  const grid::GridTables tables = scene->test_grid.grid.tables(RunOn::kCpu);
  const std::uint32_t step_piece = FindPieceAt(tables, Axis::kZ, {.x = -0.15, .y = -0.15, .z = 0.2});
  ASSERT_NE(step_piece, grid::kNoIndex);
  const FacePieceGeometry& piece = ReadPiece(*snapshot, step_piece);
  EXPECT_GT(piece.open_area, 0.0);
  EXPECT_EQ(piece.ends, FacePieceEnds::kLiquidToSolid);
  EXPECT_EQ(piece.liquid_share, 1.0);
  EXPECT_EQ(piece.pressure_distance, 0.0);
}

TEST(FindLiquidSurface, LiquidAtTheGridEdge_IsLiquidToAirOverHalfAWidth) {
  const std::unique_ptr<Scene> scene = BuildBoxScene({.distance_to_surface = ComputeDistanceInsideLiquid});
  ASSERT_NE(scene, nullptr);

  const std::expected<GeometrySnapshot, PressureFailure> snapshot =
      FindLiquidSurface(scene->inputs(), *scene->held.buffers);

  ASSERT_TRUE(snapshot.has_value());
  const grid::GridTables tables = scene->test_grid.grid.tables(RunOn::kCpu);
  const FacePieceGeometry& low_edge =
      ReadPiece(*snapshot, FindPieceAt(tables, Axis::kX, {.x = 0.0, .y = 0.15, .z = 0.15}));
  const FacePieceGeometry& high_edge =
      ReadPiece(*snapshot, FindPieceAt(tables, Axis::kX, {.x = 0.4, .y = 0.15, .z = 0.15}));
  EXPECT_EQ(low_edge.ends, FacePieceEnds::kLiquidToAir);
  EXPECT_EQ(low_edge.liquid_share, 1.0);
  EXPECT_EQ(low_edge.pressure_distance, 0.05);
  EXPECT_EQ(high_edge.ends, FacePieceEnds::kLiquidToAir);
  EXPECT_EQ(high_edge.pressure_distance, 0.05);
  EXPECT_EQ(snapshot->lengthened_distance_count, 0U);
}

TEST(FindLiquidSurface, SurfaceJustAboveCentre_ShareRaisedAndCounted) {
  // The surface at the centre of layer 1 plus 1e-9 m: the centre distance there is -1e-9 m, so the cell is liquid
  // with half of it filled, and the layer 2 centre is 0.1 m - 1e-9 m away. The share 1e-9 / 0.1 = 1e-8 is raised to
  // 0.05 for each of the 16 pieces between the two layers, and the pressure distance is 0.05 x 0.1 m = 0.005 m.
  double height = 0.15 + 1e-9;
  const std::unique_ptr<Scene> scene = BuildBoxScene({
      .distance_to_surface = ComputeDistanceToHorizontalPlane,
      .surface_context = &height,
  });
  ASSERT_NE(scene, nullptr);

  const std::expected<GeometrySnapshot, PressureFailure> snapshot =
      FindLiquidSurface(scene->inputs(), *scene->held.buffers);

  ASSERT_TRUE(snapshot.has_value());
  const grid::GridTables tables = scene->test_grid.grid.tables(RunOn::kCpu);
  const CellGeometry& surface_cell = ReadCell(*snapshot, ToCellPlace({.x = 1, .y = 1, .z = 1}));
  EXPECT_EQ(surface_cell.content, CellContent::kLiquid);
  EXPECT_NEAR(surface_cell.distance_to_surface, -1e-9, 1e-15);
  EXPECT_NEAR(surface_cell.filled_volume, 0.5 * kCellVolume, 1e-9 * kPieceArea + kTolerance * kCellWidth);
  const std::uint32_t raised = FindPieceAt(tables, Axis::kZ, {.x = 0.15, .y = 0.15, .z = 0.2});
  ASSERT_NE(raised, grid::kNoIndex);
  EXPECT_EQ(ReadPiece(*snapshot, raised).ends, FacePieceEnds::kLiquidToAir);
  EXPECT_EQ(ReadPiece(*snapshot, raised).liquid_share, kMinLiquidShare);
  EXPECT_NEAR(ReadPiece(*snapshot, raised).pressure_distance, 0.005, kTolerance);
  EXPECT_EQ(snapshot->lengthened_distance_count, 16U);
}

// NOLINTBEGIN(readability-function-cognitive-complexity)
// clang-tidy: each ASSERT_ and EXPECT_ macro expands to a branch.
TEST(FindLiquidSurface, SizeStepPiece_PressureDistanceUsesBothHalfWidths) {
  // Cells of 0.1 m in the box [-0.2, 0.2) m on each axis, cells of 0.2 m around it. The piece at z = 0.2 m, centre
  // (-0.15, -0.15), lies between the small cell below (centre z 0.15 m) and the big cell above (centre z 0.3 m), so
  // the centre distance is 0.05 + 0.10 = 0.15 m. With liquid below z = 0.17 m the small cell has distance -0.02 m
  // and the big cell +0.13 m: the share is 0.02 / 0.15 and the pressure distance share x 0.15 m = 0.02 m. With
  // liquid below z = 0.5 m both are liquid, and the pressure distance is the centre distance 0.15 m.
  for (const double surface_height : {0.17, 0.5}) {
    double height = surface_height;
    auto test_grid = BuildTwoLevelGrid(
        RunOn::kCpu,
        {.x = -0.4, .y = -0.4, .z = -0.4},
        kCellWidth,
        {.x = 4, .y = 4, .z = 4},
        {.low_corner = {.x = -0.2, .y = -0.2, .z = -0.2}, .high_corner = {.x = 0.2, .y = 0.2, .z = 0.2}}
    );
    ASSERT_TRUE(test_grid.has_value());
    const std::unique_ptr<Scene> scene = BuildSceneOnGrid(
        std::move(*test_grid),
        {.distance_to_surface = ComputeDistanceToHorizontalPlane, .surface_context = &height}
    );
    ASSERT_NE(scene, nullptr);

    const std::expected<GeometrySnapshot, PressureFailure> snapshot =
        FindLiquidSurface(scene->inputs(), *scene->held.buffers);

    ASSERT_TRUE(snapshot.has_value());
    const grid::GridTables tables = scene->test_grid.grid.tables(RunOn::kCpu);
    const std::uint32_t step_piece = FindPieceAt(tables, Axis::kZ, {.x = -0.15, .y = -0.15, .z = 0.2});
    ASSERT_NE(step_piece, grid::kNoIndex);
    const FacePieceGeometry& piece = ReadPiece(*snapshot, step_piece);
    EXPECT_NEAR(piece.open_area, kPieceArea, kTolerance * kPieceArea);
    if (surface_height < 0.2) {
      EXPECT_EQ(piece.ends, FacePieceEnds::kLiquidToAir);
      EXPECT_NEAR(piece.liquid_share, 0.02 / 0.15, kTolerance);
      EXPECT_NEAR(piece.pressure_distance, 0.02, kTolerance);
    } else {
      EXPECT_EQ(piece.ends, FacePieceEnds::kLiquidToLiquid);
      EXPECT_NEAR(piece.pressure_distance, 0.15, kTolerance);
    }
  }
}

// NOLINTEND(readability-function-cognitive-complexity)

TEST(FindLiquidSurface, PrivateForm_FacePlacePastTheGrid_IsInternalFault) {
  double height = 0.2;
  const std::unique_ptr<Scene> scene = BuildBoxScene({
      .distance_to_surface = ComputeDistanceToHorizontalPlane,
      .surface_context = &height,
  });
  ASSERT_NE(scene, nullptr);
  const LiquidSurfaceCall call = {
      .tables = scene->test_grid.grid.tables(RunOn::kCpu),
      .blocks = scene->test_grid.grid.all_blocks(),
  };
  const std::uint32_t first_place_past_the_grid =
      scene->test_grid.grid.counts().cell_blocks * static_cast<std::uint32_t>(grid::kFacePlacesPerBlock);

  const FacePieceResult face_piece = ComputeFacePieceGeometryAt(call, first_place_past_the_grid);
  const CellGeometryResult cell = ComputeCellGeometryAt(
      call,
      scene->test_grid.grid.counts().cell_blocks * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock)
  );

  EXPECT_EQ(face_piece.error, PressureError::kInternalFault);
  EXPECT_EQ(cell.error, PressureError::kInternalFault);
  const PressureFailure failure =
      ToLiquidSurfaceItemFailure(face_piece.error, kPassClipFacePieces, first_place_past_the_grid);
  EXPECT_EQ(failure.error, PressureError::kInternalFault);
  EXPECT_EQ(failure.face_piece_index.value, first_place_past_the_grid);
}

TEST(FindLiquidSurface, NotFiniteCorner_IsNotFiniteAtThePlace) {
  double height = 0.2;
  const std::unique_ptr<Scene> scene = BuildBoxScene({
      .distance_to_surface = ComputeDistanceToHorizontalPlane,
      .surface_context = &height,
  });
  ASSERT_NE(scene, nullptr);
  // Corner place 0 is the lattice point (0, 0, 0) of block 0, a corner of cell place 0.
  scene->solids.stored->distance_to_solid.data()[0] = std::numeric_limits<double>::quiet_NaN();
  ToGeometryMark(*scene) = kMarkBefore;

  const std::expected<GeometrySnapshot, PressureFailure> snapshot =
      FindLiquidSurface(scene->inputs(), *scene->held.buffers);

  ASSERT_FALSE(snapshot.has_value());
  EXPECT_EQ(snapshot.error().error, PressureError::kNotFinite);
  EXPECT_EQ(snapshot.error().cell_index.value, 0U);
  EXPECT_EQ(ToGeometryMark(*scene), 0U);
}

constexpr double kWaterSurfaceTension = 0.0728;  // N/m.

TEST(FindLiquidSurface, StepLongerThanLimit_IsStepTooLongForSurfaceTension) {
  // Cells of 0.1 m, water: sqrt(1000 x 0.1^3 / (4 pi x 0.0728)) = 1.0455 s, from 1.0455e-3 s at 1 mm and the scaling
  // w^(3/2). A step of 2 s is longer.
  double height = 0.2;
  const std::unique_ptr<Scene> scene = BuildBoxScene({
      .distance_to_surface = ComputeDistanceToHorizontalPlane,
      .surface_context = &height,
      .surface_tension_max = kWaterSurfaceTension,
  });
  ASSERT_NE(scene, nullptr);
  scene->step_duration = 2.0;
  ToGeometryMark(*scene) = kMarkBefore;

  const std::expected<GeometrySnapshot, PressureFailure> snapshot =
      FindLiquidSurface(scene->inputs(), *scene->held.buffers);

  ASSERT_FALSE(snapshot.has_value());
  EXPECT_EQ(snapshot.error().error, PressureError::kStepTooLongForSurfaceTension);
  EXPECT_EQ(snapshot.error().magnitude, 2.0);
  EXPECT_NEAR(snapshot.error().limit, 1.0455, 1.0455e-4);
  EXPECT_EQ(ToGeometryMark(*scene), 0U);
}

TEST(FindLiquidSurface, StepShorterThanLimit_SnapshotCarriesTheLimit) {
  double height = 0.2;
  const std::unique_ptr<Scene> scene = BuildBoxScene({
      .distance_to_surface = ComputeDistanceToHorizontalPlane,
      .surface_context = &height,
      .surface_tension_max = kWaterSurfaceTension,
  });
  ASSERT_NE(scene, nullptr);

  const std::expected<GeometrySnapshot, PressureFailure> snapshot =
      FindLiquidSurface(scene->inputs(), *scene->held.buffers);

  ASSERT_TRUE(snapshot.has_value());
  EXPECT_NEAR(snapshot->surface_tension_step_limit, 1.0455, 1.0455e-4);
  EXPECT_EQ(ToGeometryMark(*scene), kStepTry);
}

TEST(FindLiquidSurface, DistancesMadeWithoutCurvaturePoints_AreBadInput) {
  // The distances are made at sigma 0 (no curvature cells), then the call asks for sigma 0.0728: the first surface
  // cell, {0, 0, 0} at the grid edge, would have no record.
  double height = 0.2;
  const std::unique_ptr<Scene> scene = BuildBoxScene({
      .distance_to_surface = ComputeDistanceToHorizontalPlane,
      .surface_context = &height,
      .surface_tension_max = 0.0,
  });
  ASSERT_NE(scene, nullptr);
  scene->surface_tension_max = kWaterSurfaceTension;
  ToGeometryMark(*scene) = kMarkBefore;

  const std::expected<GeometrySnapshot, PressureFailure> snapshot =
      FindLiquidSurface(scene->inputs(), *scene->held.buffers);

  ASSERT_FALSE(snapshot.has_value());
  EXPECT_EQ(snapshot.error().error, PressureError::kBadInput);
  EXPECT_EQ(ToGeometryMark(*scene), kMarkBefore);
}

TEST(FindLiquidSurface, DistancesOfOneMaterial_AreBadInput) {
  double height = 0.2;
  const std::unique_ptr<Scene> scene = BuildBoxScene({
      .distance_to_surface = ComputeDistanceToHorizontalPlane,
      .surface_context = &height,
      .surface_tension_max = kWaterSurfaceTension,
  });
  ASSERT_NE(scene, nullptr);
  LiquidSurfaceInputs inputs = scene->inputs();
  inputs.distance_to_surface.material_index = 0;
  ToGeometryMark(*scene) = kMarkBefore;

  const std::expected<GeometrySnapshot, PressureFailure> snapshot = FindLiquidSurface(inputs, *scene->held.buffers);

  ASSERT_FALSE(snapshot.has_value());
  EXPECT_EQ(snapshot.error().error, PressureError::kBadInput);
  EXPECT_EQ(ToGeometryMark(*scene), kMarkBefore);
}

// Liquid inside the sphere of radius 0.7 m around (0.2, 0.2, -0.5) m: the top of the liquid in the box is a curved
// surface near z = 0.2 m, with curvature 2 / 0.7 = 2.9 1/m, not 0.
double ComputeDistanceToLargeSphere(Vec3 position, const void* /*context*/) {
  const double dx = position.x - 0.2;
  const double dy = position.y - 0.2;
  const double dz = position.z + 0.5;
  return std::sqrt((dx * dx) + (dy * dy) + (dz * dz)) - 0.7;
}

// Solid in the box [0.1, 0.2]^3 m grown by 0.01 m: it covers the 8 corners of cell {1, 1, 1} only.
double ComputeDistanceToSolidCoveringOneCell(Vec3 position, const void* /*context*/) {
  const double dx = std::abs(position.x - 0.15);
  const double dy = std::abs(position.y - 0.15);
  const double dz = std::abs(position.z - 0.15);
  return std::max({dx, dy, dz}) - 0.06;
}

TEST(FindLiquidSurface, SolidCoveringALiquidCellBesideAir_HasARecordButIsNotASurfaceCell) {
  // Cell {1, 1, 1} has centre distance -0.0462 m and air above it, so ComputeDistanceToSurface writes its record, but
  // the solid makes it kSolid: it keeps surface_curvature 0, while the liquid cell {2, 2, 1} beside air has a value.
  const std::unique_ptr<Scene> scene = BuildBoxScene({
      .distance_to_surface = ComputeDistanceToLargeSphere,
      .distance_to_solid = ComputeDistanceToSolidCoveringOneCell,
      .surface_tension_max = kWaterSurfaceTension,
  });
  ASSERT_NE(scene, nullptr);
  const std::uint32_t covered_place = ToCellPlace({.x = 1, .y = 1, .z = 1});
  const std::span<const DistancesAtCurvaturePoints> records = scene->surface.distances().around_surface_cells;
  ASSERT_TRUE(std::ranges::any_of(records, [covered_place](const DistancesAtCurvaturePoints& record) {
    return record.cell_index.value == covered_place;
  }));

  const std::expected<GeometrySnapshot, PressureFailure> snapshot =
      FindLiquidSurface(scene->inputs(), *scene->held.buffers);

  ASSERT_TRUE(snapshot.has_value());
  EXPECT_EQ(ReadCell(*snapshot, covered_place).content, CellContent::kSolid);
  EXPECT_EQ(ReadCell(*snapshot, covered_place).surface_curvature, 0.0);
  const CellGeometry& beside_air = ReadCell(*snapshot, ToCellPlace({.x = 2, .y = 2, .z = 1}));
  EXPECT_EQ(beside_air.content, CellContent::kLiquid);
  EXPECT_GT(beside_air.surface_curvature, 1.0);
}

TEST(FindLiquidSurface, FlatDistanceAtSurfaceCell_IsSurfaceDirectionUnclear) {
  // Liquid everywhere, so the distance is -1 m at every point: the cells at the grid edge are surface cells, and their
  // gradient is 0. The first in ascending cell place is cell {0, 0, 0}.
  const std::unique_ptr<Scene> scene = BuildBoxScene({
      .distance_to_surface = ComputeDistanceInsideLiquid,
      .surface_tension_max = kWaterSurfaceTension,
  });
  ASSERT_NE(scene, nullptr);
  ToGeometryMark(*scene) = kMarkBefore;

  const std::expected<GeometrySnapshot, PressureFailure> snapshot =
      FindLiquidSurface(scene->inputs(), *scene->held.buffers);

  ASSERT_FALSE(snapshot.has_value());
  EXPECT_EQ(snapshot.error().error, PressureError::kSurfaceDirectionUnclear);
  EXPECT_EQ(snapshot.error().cell_index.value, ToCellPlace({.x = 0, .y = 0, .z = 0}));
  EXPECT_EQ(ToGeometryMark(*scene), 0U);
}

// ---- Cell eighths, liquid-covered centres and face piece centres (viscous scenes) ----

constexpr double kRelativeTolerance = 1e-12;  // Of the cell's width, its area or its volume.

// The solid below the plane z = plane_height + slope_x (x - x_anchor) + slope_y (y - y_anchor), in m, world.
struct SlantedSolid {
  double plane_height = 0;  // m, the plane's height at (x_anchor, y_anchor).
  double slope_x = 0;  // m of height per m along x.
  double slope_y = 0;  // m of height per m along y.
  double x_anchor = 0;  // m
  double y_anchor = 0;  // m

  [[nodiscard]] double ComputeHeightAt(double x, double y) const {
    return plane_height + (slope_x * (x - x_anchor)) + (slope_y * (y - y_anchor));
  }
};

// The distance to the slanted solid: positive above the plane, negative below it.
double ComputeDistanceToSlantedSolid(Vec3 position, const void* context) {
  const auto& solid = *static_cast<const SlantedSolid*>(context);
  const double height_above_plane = position.z - solid.ComputeHeightAt(position.x, position.y);
  return height_above_plane / std::sqrt(1.0 + (solid.slope_x * solid.slope_x) + (solid.slope_y * solid.slope_y));
}

struct PlanePoint {
  double x = 0;
  double y = 0;
};

// The part of a convex polygon where `keep_value(point)` is at most 0 (Sutherland-Hodgman against one half plane).
template <typename KeepValue>
std::vector<PlanePoint> ComputeClippedPolygon(const std::vector<PlanePoint>& polygon, const KeepValue& keep_value) {
  std::vector<PlanePoint> clipped;
  for (std::size_t index = 0; index < polygon.size(); ++index) {
    const PlanePoint current = polygon[index];
    const PlanePoint next = polygon[(index + 1) % polygon.size()];
    const double current_value = keep_value(current);
    const double next_value = keep_value(next);
    if (current_value <= 0.0) {
      clipped.push_back(current);
    }
    if ((current_value < 0.0 && next_value > 0.0) || (current_value > 0.0 && next_value < 0.0)) {
      const double along = current_value / (current_value - next_value);
      clipped.push_back(
          {.x = current.x + (along * (next.x - current.x)), .y = current.y + (along * (next.y - current.y))}
      );
    }
  }
  return clipped;
}

struct PolygonMoments {
  double area = 0;  // m2
  PlanePoint centre{};  // m
};

PolygonMoments ComputePolygonMoments(const std::vector<PlanePoint>& polygon) {
  PolygonMoments moments;
  if (polygon.size() < 3) {
    return moments;
  }
  double centre_x_sum = 0.0;
  double centre_y_sum = 0.0;
  // Measured from the first point, so the products stay small when the polygon is far from the origin.
  const PlanePoint origin = polygon[0];
  for (std::size_t index = 0; index < polygon.size(); ++index) {
    const PlanePoint current = {.x = polygon[index].x - origin.x, .y = polygon[index].y - origin.y};
    const PlanePoint following = polygon[(index + 1) % polygon.size()];
    const PlanePoint next = {.x = following.x - origin.x, .y = following.y - origin.y};
    const double cross = (current.x * next.y) - (next.x * current.y);
    moments.area += 0.5 * cross;
    centre_x_sum += (current.x + next.x) * cross;
    centre_y_sum += (current.y + next.y) * cross;
  }
  if (moments.area > 0.0) {
    moments.centre = {
        .x = origin.x + (centre_x_sum / (6.0 * moments.area)),
        .y = origin.y + (centre_y_sum / (6.0 * moments.area)),
    };
  }
  return moments;
}

// An axis-aligned box of space, in m, world.
struct SpaceBox {
  Vec3 low{};
  Vec3 high{};
};

std::vector<PlanePoint> BuildRectangle(const SpaceBox& box) {
  return {
      {.x = box.low.x, .y = box.low.y},
      {.x = box.high.x, .y = box.low.y},
      {.x = box.high.x, .y = box.high.y},
      {.x = box.low.x, .y = box.high.y},
  };
}

// The area, in m2, of the box's footprint where the solid lies below height z: the footprint clipped by s(x, y) < z.
double ComputeFootprintAreaAboveSolid(const SpaceBox& box, const SlantedSolid& solid, double height) {
  const auto solid_below_height = [&](PlanePoint point) {
    return solid.ComputeHeightAt(point.x, point.y) - height;
  };
  return ComputePolygonMoments(ComputeClippedPolygon(BuildRectangle(box), solid_below_height)).area;
}

// The exact liquid volume, in m3, of the box: the part below the liquid plane z = liquid_height and above the solid.
// The footprint area is piecewise quadratic in the height, so Simpson's rule on each stretch between the heights of the
// solid at the four corners is exact.
double ComputeExactLiquidVolume(const SpaceBox& box, const SlantedSolid& solid, double liquid_height) {
  const double top = std::min(box.high.z, liquid_height);
  if (top <= box.low.z) {
    return 0.0;
  }
  std::vector<double> heights = {box.low.z, top};
  for (const double x : {box.low.x, box.high.x}) {
    for (const double y : {box.low.y, box.high.y}) {
      const double corner_height = solid.ComputeHeightAt(x, y);
      if (corner_height > box.low.z && corner_height < top) {
        heights.push_back(corner_height);
      }
    }
  }
  std::ranges::sort(heights);
  double volume = 0.0;
  for (std::size_t index = 0; index + 1 < heights.size(); ++index) {
    const double low = heights[index];
    const double high = heights[index + 1];
    const double middle = 0.5 * (low + high);
    volume += (high - low)
        * (ComputeFootprintAreaAboveSolid(box, solid, low) + (4.0 * ComputeFootprintAreaAboveSolid(box, solid, middle))
           + ComputeFootprintAreaAboveSolid(box, solid, high))
        / 6.0;
  }
  return volume;
}

// The exact solid surface in the cell box that lies below the liquid plane: the footprint where the solid's height is
// inside [box.low.z, top], tilted back into the plane. Area in m2, centre in m, world; area 0 when there is none.
struct ExactCoveredSolid {
  double area = 0;
  Vec3 centre{};
};

ExactCoveredSolid ComputeExactCoveredSolid(const SpaceBox& box, const SlantedSolid& solid, double liquid_height) {
  const double top = std::min(box.high.z, liquid_height);
  const auto solid_below_floor = [&](PlanePoint point) {
    return box.low.z - solid.ComputeHeightAt(point.x, point.y);
  };
  const auto solid_above_top = [&](PlanePoint point) {
    return solid.ComputeHeightAt(point.x, point.y) - top;
  };
  const PolygonMoments footprint = ComputePolygonMoments(
      ComputeClippedPolygon(ComputeClippedPolygon(BuildRectangle(box), solid_below_floor), solid_above_top)
  );
  ExactCoveredSolid covered;
  const double tilt_factor = std::sqrt(1.0 + (solid.slope_x * solid.slope_x) + (solid.slope_y * solid.slope_y));
  covered.area = footprint.area * tilt_factor;
  covered.centre = {
      .x = footprint.centre.x,
      .y = footprint.centre.y,
      .z = solid.ComputeHeightAt(footprint.centre.x, footprint.centre.y),
  };
  return covered;
}

// The box of the active cell at `cell_place`, in m, world, from the cell's centre and width.
SpaceBox FindCellBox(const grid::GridTables& tables, std::uint32_t cell_place) {
  const grid::CellPlaceIndex cell = {.value = cell_place};
  const double cell_width =
      grid::ComputeCellWidth(tables.frame, grid::ToSizeLevel(tables, grid::ToCellBlockIndex(cell)));
  const Vec3 centre = grid::ComputeCellCenter(tables, cell);
  const double half = 0.5 * cell_width;
  return {
      .low = {.x = centre.x - half, .y = centre.y - half, .z = centre.z - half},
      .high = {.x = centre.x + half, .y = centre.y + half, .z = centre.z + half},
  };
}

// The eighth of `box` that bit 0 (high x), bit 1 (high y) and bit 2 (high z) of `eighth` name.
SpaceBox FindEighthBox(const SpaceBox& box, unsigned eighth) {
  const Vec3 middle = {
      .x = 0.5 * (box.low.x + box.high.x),
      .y = 0.5 * (box.low.y + box.high.y),
      .z = 0.5 * (box.low.z + box.high.z),
  };
  const bool is_x_high = (eighth & 1U) != 0U;
  const bool is_y_high = (eighth & 2U) != 0U;
  const bool is_z_high = (eighth & 4U) != 0U;
  return {
      .low =
          {
              .x = is_x_high ? middle.x : box.low.x,
              .y = is_y_high ? middle.y : box.low.y,
              .z = is_z_high ? middle.z : box.low.z,
          },
      .high = {
          .x = is_x_high ? box.high.x : middle.x,
          .y = is_y_high ? box.high.y : middle.y,
          .z = is_z_high ? box.high.z : middle.z,
      },
  };
}

// A box of 4 x 4 x 4 cells of 0.1 m whose low corner is not the world origin, or the two-size grid of the other tests.
enum class ViscousGrid : std::uint8_t {
  kBox,
  kTwoSizes,
};

struct ViscousScene {
  std::unique_ptr<Scene> scene;
  SlantedSolid solid;
  double liquid_height = 0;  // m, world: the liquid is below this plane.
};

// Builds a viscous scene: liquid below `liquid_height_in_floor` m above the floor of the small cells, and a solid
// slanted through the cell {1, 2, 0} of the box (or the cell of the two-size grid that holds the anchor (-0.25, -0.15)
// m) at 0.4 of that height.
ViscousScene BuildViscousScene(ViscousGrid kind, double liquid_height_in_floor) {
  const Vec3 origin =
      kind == ViscousGrid::kBox ? Vec3{.x = 0.37, .y = -0.21, .z = 0.12} : Vec3{.x = -0.4, .y = -0.4, .z = -0.4};
  const double floor_height = kind == ViscousGrid::kBox ? origin.z : -0.2;
  ViscousScene result;
  result.liquid_height = floor_height + liquid_height_in_floor;
  result.solid = {
      .plane_height = floor_height + (0.4 * liquid_height_in_floor),
      .slope_x = 0.3,
      .slope_y = -0.2,
      .x_anchor = origin.x + 0.15,
      .y_anchor = origin.y + 0.25,
  };
  auto test_grid = kind == ViscousGrid::kBox
      ? BuildBoxGrid(RunOn::kCpu, origin, kCellWidth, {.x = 4, .y = 4, .z = 4})
      : BuildTwoLevelGrid(
            RunOn::kCpu,
            origin,
            kCellWidth,
            {.x = 4, .y = 4, .z = 4},
            {.low_corner = {.x = -0.2, .y = -0.2, .z = -0.2}, .high_corner = {.x = 0.2, .y = 0.2, .z = 0.2}}
        );
  EXPECT_TRUE(test_grid.has_value());
  if (!test_grid.has_value()) {
    return result;
  }
  result.scene = BuildSceneOnGrid(
      std::move(*test_grid),
      {
          .distance_to_surface = ComputeDistanceToHorizontalPlane,
          .surface_context = &result.liquid_height,
          .distance_to_solid = ComputeDistanceToSlantedSolid,
          .solid_context = &result.solid,
          .has_viscous_ingredient = true,
      }
  );
  return result;
}

// Calls FindLiquidSurface on the scene. The caller keeps `scene` alive while it reads the snapshot.
std::expected<GeometrySnapshot, PressureFailure> FindSurfaceOf(ViscousScene& viscous) {
  return FindLiquidSurface(viscous.scene->inputs(), *viscous.scene->held.buffers);
}

// NOLINTBEGIN(readability-function-cognitive-complexity)
// clang-tidy: each ASSERT_ and EXPECT_ macro expands to a branch.
TEST(FindLiquidSurface, CellEighths_SumToFilledVolume) {
  // Liquid up to 0.013, 0.05 and 0.087 m above the floor of the small cells in a 0.1 m cell, over a solid slanted along
  // x and y. Every active cell: the 8 eighths add to filled_volume and each equals the exact polyhedron, found by
  // integrating the footprint area of the box over the height (Simpson, exact for the piecewise quadratic).
  for (const ViscousGrid kind : {ViscousGrid::kBox, ViscousGrid::kTwoSizes}) {
    for (const double height_in_floor : {0.013, 0.05, 0.087}) {
      ViscousScene viscous = BuildViscousScene(kind, height_in_floor);
      ASSERT_NE(viscous.scene, nullptr);
      const std::expected<GeometrySnapshot, PressureFailure> snapshot = FindSurfaceOf(viscous);
      ASSERT_TRUE(snapshot.has_value());
      ASSERT_NE(snapshot->cell_eighths, nullptr);
      const grid::GridTables tables = viscous.scene->test_grid.grid.tables(RunOn::kCpu);
      const std::uint32_t cell_place_count = tables.block_count * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
      int cell_with_liquid_count = 0;
      for (std::uint32_t place = 0; place < cell_place_count; ++place) {
        if (!grid::ComputeIsActiveCellPlace(tables, grid::CellPlaceIndex{place})) {
          continue;
        }
        const SpaceBox box = FindCellBox(tables, place);
        const double cell_width = box.high.x - box.low.x;
        const double cell_volume = cell_width * cell_width * cell_width;
        const CellEighthGeometry& eighths = snapshot->cell_eighths->data()[place];
        double eighth_sum = 0.0;
        for (unsigned eighth = 0; eighth < 8U; ++eighth) {
          const SpaceBox part = FindEighthBox(box, eighth);
          const double exact = ComputeExactLiquidVolume(part, viscous.solid, viscous.liquid_height);
          EXPECT_NEAR(eighths.filled_volume_in_cell_eighth[eighth], exact, kRelativeTolerance * cell_volume)
              << "cell place " << place << " eighth " << eighth << " liquid height " << height_in_floor;
          eighth_sum += eighths.filled_volume_in_cell_eighth[eighth];
        }
        EXPECT_NEAR(eighth_sum, ReadCell(*snapshot, place).filled_volume, kRelativeTolerance * cell_volume);
        cell_with_liquid_count += eighth_sum > 0.0 ? 1 : 0;
      }
      EXPECT_GT(cell_with_liquid_count, 4);
    }
  }
}

TEST(FindLiquidSurface, CoveredCentresAndArea_Exact) {
  // The solid surface the liquid touches in each cell: area and centre against the exact polygon (the cell box cut by
  // the slanted plane, below the liquid plane). The centre is a world position: the grid's low corner is not 0, so a
  // centre in cell coordinates is off by more than a cell.
  for (const ViscousGrid kind : {ViscousGrid::kBox, ViscousGrid::kTwoSizes}) {
    for (const double height_in_floor : {0.013, 0.05, 0.087}) {
      ViscousScene viscous = BuildViscousScene(kind, height_in_floor);
      ASSERT_NE(viscous.scene, nullptr);
      const std::expected<GeometrySnapshot, PressureFailure> snapshot = FindSurfaceOf(viscous);
      ASSERT_TRUE(snapshot.has_value());
      ASSERT_NE(snapshot->cell_eighths, nullptr);
      const grid::GridTables tables = viscous.scene->test_grid.grid.tables(RunOn::kCpu);
      const std::uint32_t cell_place_count = tables.block_count * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
      int covered_cell_count = 0;
      for (std::uint32_t place = 0; place < cell_place_count; ++place) {
        if (!grid::ComputeIsActiveCellPlace(tables, grid::CellPlaceIndex{place})) {
          continue;
        }
        const SpaceBox box = FindCellBox(tables, place);
        const double cell_width = box.high.x - box.low.x;
        const ExactCoveredSolid exact = ComputeExactCoveredSolid(box, viscous.solid, viscous.liquid_height);
        const CellEighthGeometry& eighths = snapshot->cell_eighths->data()[place];
        EXPECT_NEAR(eighths.liquid_covered_area, exact.area, kRelativeTolerance * cell_width * cell_width)
            << "cell place " << place;
        if (exact.area > 0.0) {
          ++covered_cell_count;
          EXPECT_NEAR(eighths.liquid_covered_solid_centre.x, exact.centre.x, kRelativeTolerance * cell_width);
          EXPECT_NEAR(eighths.liquid_covered_solid_centre.y, exact.centre.y, kRelativeTolerance * cell_width);
          EXPECT_NEAR(eighths.liquid_covered_solid_centre.z, exact.centre.z, kRelativeTolerance * cell_width);
        } else {
          // Nothing is covered: the centre is the cell's own centre.
          const double tolerance = kRelativeTolerance * cell_width;
          EXPECT_NEAR(eighths.liquid_covered_solid_centre.x, 0.5 * (box.low.x + box.high.x), tolerance);
          EXPECT_NEAR(eighths.liquid_covered_solid_centre.y, 0.5 * (box.low.y + box.high.y), tolerance);
          EXPECT_NEAR(eighths.liquid_covered_solid_centre.z, 0.5 * (box.low.z + box.high.z), tolerance);
        }
      }
      EXPECT_GT(covered_cell_count, 0);
    }
  }
}

TEST(FindLiquidSurface, FacePieceCentres_AreWorldCentresOfTheWetOpenPart) {
  // No solid, liquid below the plane z = 0.12 + 0.05 m in a box whose low corner is (0.37, -0.21, 0.12) m. A piece of
  // axis x or y in the bottom layer is cut by the plane at half its height, so its wet part is the lower half, with
  // centre z = 0.12 + 0.025 m. A piece of axis z at the floor lies wholly in the liquid and one two layers up wholly in
  // air: both keep their own centre.
  double height = 0.12 + 0.05;
  auto test_grid = BuildBoxGrid(RunOn::kCpu, {.x = 0.37, .y = -0.21, .z = 0.12}, kCellWidth, {.x = 4, .y = 4, .z = 4});
  ASSERT_TRUE(test_grid.has_value());
  const std::unique_ptr<Scene> scene = BuildSceneOnGrid(
      std::move(*test_grid),
      {
          .distance_to_surface = ComputeDistanceToHorizontalPlane,
          .surface_context = &height,
          .has_viscous_ingredient = true,
      }
  );
  ASSERT_NE(scene, nullptr);
  const std::expected<GeometrySnapshot, PressureFailure> snapshot =
      FindLiquidSurface(scene->inputs(), *scene->held.buffers);
  ASSERT_TRUE(snapshot.has_value());
  ASSERT_NE(snapshot->face_piece_centres, nullptr);
  const grid::GridTables tables = scene->test_grid.grid.tables(RunOn::kCpu);
  const auto centre_of = [&](std::uint32_t place) {
    return snapshot->face_piece_centres->data()[place].liquid_covered_open_centre;
  };

  // Axis x, the piece between the cells x = 1 and x = 2 at y = 2, in the bottom layer.
  const Vec3 side_position = {.x = 0.37 + 0.2, .y = -0.21 + 0.25, .z = 0.12 + 0.05};
  const std::uint32_t side_piece = FindPieceAt(tables, Axis::kX, side_position);
  ASSERT_NE(side_piece, grid::kNoIndex);
  EXPECT_NEAR(centre_of(side_piece).x, 0.37 + 0.2, 1e-12);
  EXPECT_NEAR(centre_of(side_piece).y, -0.21 + 0.25, 1e-12);
  EXPECT_NEAR(centre_of(side_piece).z, 0.12 + 0.025, 1e-12);
  // Axis y, between the cells y = 2 and y = 3 at x = 1, in the bottom layer.
  const std::uint32_t front_piece =
      FindPieceAt(tables, Axis::kY, {.x = 0.37 + 0.15, .y = -0.21 + 0.3, .z = 0.12 + 0.05});
  ASSERT_NE(front_piece, grid::kNoIndex);
  EXPECT_NEAR(centre_of(front_piece).x, 0.37 + 0.15, 1e-12);
  EXPECT_NEAR(centre_of(front_piece).y, -0.21 + 0.3, 1e-12);
  EXPECT_NEAR(centre_of(front_piece).z, 0.12 + 0.025, 1e-12);
  // Axis z at z = 0.32 m, above the plane: the wet part is empty, so the piece's own centre.
  const Vec3 air_position = {.x = 0.37 + 0.25, .y = -0.21 + 0.15, .z = 0.12 + 0.2};
  const std::uint32_t air_piece = FindPieceAt(tables, Axis::kZ, air_position);
  ASSERT_NE(air_piece, grid::kNoIndex);
  EXPECT_NEAR(centre_of(air_piece).x, air_position.x, 1e-12);
  EXPECT_NEAR(centre_of(air_piece).y, air_position.y, 1e-12);
  EXPECT_NEAR(centre_of(air_piece).z, air_position.z, 1e-12);
  // Axis z at the floor, wholly wet: the piece's own centre again.
  const Vec3 floor_position = {.x = 0.37 + 0.25, .y = -0.21 + 0.15, .z = 0.12};
  const std::uint32_t floor_piece = FindPieceAt(tables, Axis::kZ, floor_position);
  ASSERT_NE(floor_piece, grid::kNoIndex);
  EXPECT_NEAR(centre_of(floor_piece).x, floor_position.x, 1e-12);
  EXPECT_NEAR(centre_of(floor_piece).y, floor_position.y, 1e-12);
  EXPECT_NEAR(centre_of(floor_piece).z, floor_position.z, 1e-12);
}

TEST(FindLiquidSurface, FacePieceCentres_TwoSizeGridAcrossAStep) {
  // Box [-0.2, 0.2) m with cells of 0.1 m inside cells of 0.2 m, no solid, liquid below z = -0.2 + 0.03 m: the piece of
  // axis x at x = 0.2 m, the step between the cells of 0.1 m and the cells of 0.2 m beyond, centre (y, z) = (-0.15,
  // -0.15), is wet below z = -0.17 m: wet part centre z = -0.2 + 0.015 m. A centre placed from the corner 0 and the
  // width of the high (big) cell would give y = -0.1 m.
  double height = -0.2 + 0.03;
  auto test_grid = BuildTwoLevelGrid(
      RunOn::kCpu,
      {.x = -0.4, .y = -0.4, .z = -0.4},
      kCellWidth,
      {.x = 4, .y = 4, .z = 4},
      {.low_corner = {.x = -0.2, .y = -0.2, .z = -0.2}, .high_corner = {.x = 0.2, .y = 0.2, .z = 0.2}}
  );
  ASSERT_TRUE(test_grid.has_value());
  const std::unique_ptr<Scene> scene = BuildSceneOnGrid(
      std::move(*test_grid),
      {
          .distance_to_surface = ComputeDistanceToHorizontalPlane,
          .surface_context = &height,
          .has_viscous_ingredient = true,
      }
  );
  ASSERT_NE(scene, nullptr);
  const std::expected<GeometrySnapshot, PressureFailure> snapshot =
      FindLiquidSurface(scene->inputs(), *scene->held.buffers);
  ASSERT_TRUE(snapshot.has_value());
  const grid::GridTables tables = scene->test_grid.grid.tables(RunOn::kCpu);
  const std::uint32_t piece = FindPieceAt(tables, Axis::kX, {.x = 0.2, .y = -0.15, .z = -0.15});
  ASSERT_NE(piece, grid::kNoIndex);
  const Vec3 centre = snapshot->face_piece_centres->data()[piece].liquid_covered_open_centre;
  EXPECT_NEAR(centre.x, 0.2, 1e-12);
  EXPECT_NEAR(centre.y, -0.15, 1e-12);
  EXPECT_NEAR(centre.z, -0.2 + 0.015, 1e-12);
}

TEST(FindLiquidSurface, WithoutViscosity_EighthsAndCentresNull) {
  // The buffers hold the viscous arrays, the call does not ask for them: the snapshot points at none and the arrays
  // keep their zeros.
  double height = 0.2;
  const std::unique_ptr<Scene> scene = BuildBoxScene({
      .distance_to_surface = ComputeDistanceToHorizontalPlane,
      .surface_context = &height,
      .has_viscous_buffers = true,
  });
  ASSERT_NE(scene, nullptr);

  const std::expected<GeometrySnapshot, PressureFailure> snapshot =
      FindLiquidSurface(scene->inputs(), *scene->held.buffers);

  ASSERT_TRUE(snapshot.has_value());
  EXPECT_EQ(snapshot->cell_eighths, nullptr);
  EXPECT_EQ(snapshot->face_piece_centres, nullptr);
  const PressureArrays& arrays = ToPressureArrays(*scene->held.buffers);
  for (std::uint32_t place = 0; place < 64; ++place) {
    const CellEighthGeometry& eighths = arrays.cell_eighths.data()[place];
    EXPECT_EQ(eighths.liquid_covered_area, 0.0);
    for (const double volume : eighths.filled_volume_in_cell_eighth) {
      EXPECT_EQ(volume, 0.0);
    }
  }
  for (std::uint32_t place = 0; place < 240; ++place) {
    EXPECT_EQ(arrays.face_piece_centres.data()[place].liquid_covered_open_centre.z, 0.0);
  }
}

TEST(FindLiquidSurface, ViscosityAskedWithoutTheArrays_IsBadInput) {
  // The call asks for the eighths but the buffers were built without the viscous arrays.
  double height = 0.2;
  const std::unique_ptr<Scene> scene = BuildBoxScene({
      .distance_to_surface = ComputeDistanceToHorizontalPlane,
      .surface_context = &height,
  });
  ASSERT_NE(scene, nullptr);
  LiquidSurfaceInputs inputs = scene->inputs();
  inputs.has_viscous_ingredient = true;
  ToGeometryMark(*scene) = kMarkBefore;

  const std::expected<GeometrySnapshot, PressureFailure> snapshot = FindLiquidSurface(inputs, *scene->held.buffers);

  ASSERT_FALSE(snapshot.has_value());
  EXPECT_EQ(snapshot.error().error, PressureError::kBadInput);
  EXPECT_EQ(ToGeometryMark(*scene), kMarkBefore);
}

TEST(FindLiquidSurface, ViscosityOnAGridWithMoreBlocksThanTheBuffers_IsWrongGridVersion) {
  // The buffers were built with the viscous arrays for one block; the grid has more. The block count is the failure,
  // not the size of the viscous arrays.
  double height = 0.2;
  auto test_grid = BuildBoxGrid(RunOn::kCpu, {}, kCellWidth, {.x = 8, .y = 4, .z = 4});
  ASSERT_TRUE(test_grid.has_value());
  ASSERT_GT(test_grid->grid.counts().cell_blocks, 1U);
  const std::unique_ptr<Scene> scene = BuildSceneOnGrid(
      std::move(*test_grid),
      {
          .distance_to_surface = ComputeDistanceToHorizontalPlane,
          .surface_context = &height,
          .has_viscous_ingredient = true,
      }
  );
  ASSERT_NE(scene, nullptr);
  auto small_buffers = BuildHeldPressureBuffers(BuildSizesForBlocks(1, true), RunOn::kCpu);
  ASSERT_TRUE(small_buffers.has_value());

  const std::expected<GeometrySnapshot, PressureFailure> snapshot =
      FindLiquidSurface(scene->inputs(), *small_buffers->buffers);

  ASSERT_FALSE(snapshot.has_value());
  EXPECT_EQ(snapshot.error().error, PressureError::kWrongGridVersion);
}

TEST(LiquidSurfacePasses, EighthsAndCentres_HaveTheDesignKeys) {
  EXPECT_EQ(kPassCellEighths, 3U);
  EXPECT_EQ(kPassFacePieceCentres, 4U);
  const PressureFailure cell_failure = ToLiquidSurfaceItemFailure(PressureError::kNotFinite, kPassCellEighths, 17);
  EXPECT_EQ(cell_failure.cell_index.value, 17U);
  const PressureFailure face_failure = ToLiquidSurfaceItemFailure(PressureError::kNotFinite, kPassFacePieceCentres, 29);
  EXPECT_EQ(face_failure.face_piece_index.value, 29U);
}

// ---- The per-item steps the GPU half runs ----

TEST(LiquidSurfacePasses, FailureKey_IsPassThenPlace) {
  EXPECT_EQ(ComputeLiquidSurfaceFailureKey(kPassClipCells, 5), ToPressureFailureKey(kPassClipCells, 5, 0, 1));
  EXPECT_EQ(ComputeLiquidSurfaceFailureKey(kPassCurvature, 70), (std::uint64_t{kPassCurvature} << 56U) | 70U);
  // A place of a lower pass is a smaller key than any place of a higher pass.
  EXPECT_LT(ComputeLiquidSurfaceFailureKey(kPassClipFacePieces, 1U << 30U), ComputeLiquidSurfaceFailureKey(3, 0));
  EXPECT_EQ(ComputeLiquidSurfaceFailureKey(255, 0), kInternalFaultFailureKey);
}

TEST(LiquidSurfacePasses, FindRecordOfCell_FindsOnlyTheRecordOfThatCell) {
  std::array<DistancesAtCurvaturePoints, 3> records{};
  records[0].cell_index = {.value = 3};
  records[1].cell_index = {.value = 9};
  records[2].cell_index = {.value = 40};
  const CurvatureCall curvature = {.records = records.data(), .record_count = records.size()};
  for (const DistancesAtCurvaturePoints& record : records) {
    EXPECT_EQ(FindRecordOfCell(curvature, record.cell_index.value), &record);
  }
  for (const std::uint32_t missing : {0U, 4U, 10U, 41U}) {
    EXPECT_EQ(FindRecordOfCell(curvature, missing), nullptr) << missing;
  }
  const CurvatureCall empty = {.records = nullptr, .record_count = 0};
  EXPECT_EQ(FindRecordOfCell(empty, 3), nullptr);
}

// The call of the steps over the arrays of a box scene, with output arrays of its own.
struct StepsOfScene {
  std::vector<CellGeometry> cells = std::vector<CellGeometry>(64);
  std::vector<FacePieceGeometry> face_pieces = std::vector<FacePieceGeometry>(240);
  LiquidSurfaceCall call;
  CurvatureCall curvature;
};

StepsOfScene BuildStepsOfScene(const Scene& scene) {
  StepsOfScene steps;
  const SurfaceArrays::Stored& surface = *scene.surface.stored;
  const SolidArrays::Stored& solids = *scene.solids.stored;
  steps.call = {
      .tables = scene.test_grid.grid.tables(RunOn::kCpu),
      .blocks = scene.test_grid.grid.all_blocks(),
      .corner_distance_to_surface = surface.at_corners.data(),
      .centre_distance_to_surface = surface.at_centers.data(),
      .corner_distance_to_solid = solids.distance_to_solid.data(),
      .solid_normal_velocity = solids.solid_normal_velocity.data(),
      .cells = steps.cells.data(),
      .face_pieces = steps.face_pieces.data(),
  };
  steps.curvature = {
      .records = surface.around_surface_cells.data(),
      .record_count = surface.around_surface_cells.size(),
      .surface_tension = scene.surface_tension_max,
      .lightest_density = kLightestDensity,
  };
  return steps;
}

TEST(LiquidSurfacePasses, ApplyAt_GoodItems_WriteTheirEntries) {
  // Liquid below z = 0.2 m: the 16 cells of layer 1 (centre z = 0.15 m) are liquid under air, and the 16 cells of layer
  // 0 touch the grid edge below, so all 32 liquid cells are surface cells.
  double height = 0.2;
  const std::unique_ptr<Scene> scene = BuildBoxScene({
      .distance_to_surface = ComputeDistanceToHorizontalPlane,
      .surface_context = &height,
      .surface_tension_max = kWaterSurfaceTension,
  });
  ASSERT_NE(scene, nullptr);
  StepsOfScene steps = BuildStepsOfScene(*scene);
  for (std::uint32_t place = 0; place < 64; ++place) {
    EXPECT_EQ(ApplyClipCellAt(steps.call, place), kNoFailureKey);
    EXPECT_EQ(ToFieldWords(steps.cells[place]), ToFieldWords(ComputeCellGeometryAt(steps.call, place).geometry));
  }
  std::uint32_t raised_count = 0;
  for (std::uint32_t place = 0; place < 240; ++place) {
    bool was_share_raised = true;
    EXPECT_EQ(ApplyClipFacePieceAt(steps.call, place, was_share_raised), kNoFailureKey);
    EXPECT_EQ(
        ToFieldWords(steps.face_pieces[place]),
        ToFieldWords(ComputeFacePieceGeometryAt(steps.call, place).geometry)
    );
    raised_count += was_share_raised ? 1U : 0U;
  }
  EXPECT_EQ(raised_count, 0U);
  const double expected_limit = ComputeSurfaceTensionStepLimit(0.0, kLightestDensity, kCellWidth, kWaterSurfaceTension);
  std::uint32_t surface_cell_count = 0;
  for (std::uint32_t place = 0; place < 64; ++place) {
    double step_limit = 0.0;
    EXPECT_EQ(ApplyCurvatureAt(steps.call, steps.curvature, place, step_limit), kNoFailureKey);
    const bool is_surface_cell = ComputeIsSurfaceCell(steps.call, place);
    surface_cell_count += is_surface_cell ? 1U : 0U;
    EXPECT_EQ(step_limit, is_surface_cell ? expected_limit : math::kPositiveInfinity) << place;
  }
  EXPECT_EQ(surface_cell_count, 32U);
}

TEST(LiquidSurfacePasses, ApplyAt_FailingItem_GivesItsKey) {
  // Liquid everywhere and a thin sheet: cell {2, 0, 0} is split (the split cell test above).
  const std::unique_ptr<Scene> scene = BuildBoxScene({
      .distance_to_surface = ComputeDistanceInsideLiquid,
      .distance_to_solid = ComputeDistanceToDiagonalSheet,
  });
  ASSERT_NE(scene, nullptr);
  StepsOfScene steps = BuildStepsOfScene(*scene);
  const std::uint32_t split_place = ToCellPlace({.x = 2, .y = 0, .z = 0});
  const std::uint64_t failure_key = ApplyClipCellAt(steps.call, split_place);
  EXPECT_EQ(failure_key, ComputeLiquidSurfaceFailureKey(kPassClipCells, split_place));
  EXPECT_EQ(ToFieldWords(steps.cells[split_place]), ToFieldWords(CellGeometry{}));
  const PressureFailure failure =
      FindLiquidSurfaceFailureIfKeyMatches(steps.call, steps.curvature, kPassClipCells, split_place, failure_key);
  EXPECT_EQ(failure.error, PressureError::kCellSplitBySolid);
  EXPECT_EQ(failure.cell_index.value, split_place);
  // The key of another place, or of another pass, is no failure of this item.
  EXPECT_EQ(
      FindLiquidSurfaceFailureIfKeyMatches(steps.call, steps.curvature, kPassClipCells, split_place, failure_key + 1)
          .error,
      PressureError::kNone
  );
  EXPECT_EQ(
      FindLiquidSurfaceFailureIfKeyMatches(steps.call, steps.curvature, kPassCurvature, split_place, failure_key).error,
      PressureError::kNone
  );
  EXPECT_EQ(
      FindLiquidSurfaceFailureIfKeyMatches(steps.call, steps.curvature, 99, split_place, failure_key).error,
      PressureError::kNone
  );
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::pressure
