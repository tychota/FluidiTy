#include "fluidity/pressure/material_boundary.h"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <span>
#include <utility>

#include "fluidity/base/axis.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/geometry_clip_math.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/pressure/liquid_surface.h"
#include "fluidity/pressure/material_boundary_steps.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/surface_tension.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

// clang-tidy: a test expands one branch for each EXPECT_ macro, so a loop of checks counts as complex.
// NOLINTBEGIN(readability-function-cognitive-complexity)

constexpr double kCellWidth = 0.1;  // m, the cells of the box scene: 4 x 4 x 4 of them in one cell block.
constexpr double kTolerance = 1e-12;
constexpr double kSurfaceTension = 0.05;  // N/m.
constexpr std::uint64_t kStepTry = 7;
constexpr std::uint64_t kStaleMark = 9;  // A mark that is not kStepTry.
constexpr double kSentinel = 123.0;  // A boundary list entry that a check which fails must leave alone.

// No solid anywhere: the distance to the solid is +1 m.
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

// The box of 4 x 4 x 4 cells of 0.1 m with water below `boundary_height` and oil above it up to the top of the box,
// the fields of both materials, the geometry of the try and buffers for the grid.
struct Scene {
  GeometrySnapshot geometry;  // Pointers into the buffers below; written once the buffers hold the try.
  grid::TestGrid test_grid;
  TwoLiquidSurfaces fields;
  SolidArrays solids;
  PressureBuffersHeld held;

  [[nodiscard]] MaterialBoundaryInputs inputs(double surface_tension) const {
    return {
        .grid = &test_grid.grid,
        .blocks = test_grid.grid.all_blocks(),
        .geometry = geometry,
        .low_material = fields.low_material.distances(),
        .high_material = fields.high_material.distances(),
        .surface_tension = surface_tension,
    };
  }
};

std::unique_ptr<Scene> BuildScene(double boundary_height) {
  auto test_grid = BuildBoxGrid(RunOn::kCpu, {}, kCellWidth, {.x = 4, .y = 4, .z = 4});
  EXPECT_TRUE(test_grid.has_value());
  if (!test_grid.has_value()) {
    return nullptr;
  }
  auto fields = BuildTwoLiquidSurfaces(test_grid->grid, boundary_height, 0.4);
  auto solids = BuildSolidFromFunction(test_grid->grid, ComputeDistanceToNoSolid, nullptr, nullptr);
  auto held = BuildHeldPressureBuffers(BuildSizesForBlocks(test_grid->grid.counts().cell_blocks), RunOn::kCpu);
  EXPECT_TRUE(fields.has_value());
  EXPECT_TRUE(solids.has_value());
  EXPECT_TRUE(held.has_value());
  if (!fields.has_value() || !solids.has_value() || !held.has_value()) {
    return nullptr;
  }
  const GeometrySnapshot no_geometry;  // Replaced below, once the buffers hold the try.
  auto scene = std::make_unique<Scene>(Scene{
      .geometry = no_geometry,
      .test_grid = std::move(*test_grid),
      .fields = std::move(*fields),
      .solids = std::move(*solids),
      .held = std::move(*held),
  });
  const LiquidSurfaceInputs surface_inputs = {
      .grid = &scene->test_grid.grid,
      .blocks = scene->test_grid.grid.all_blocks(),
      .distance_to_surface = scene->fields.all_liquids.distances(),
      .solids = scene->solids.coverage(),
      .step_start_time = 0.25,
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

std::uint64_t& ToGeometryMark(Scene& scene) {
  return ToPressureArrays(*scene.held.buffers).geometry_step_try;
}

// Fills the first `count` entries of the boundary list with a sentinel, to see whether a call writes.
void ApplySentinelEntries(Scene& scene, std::size_t count) {
  MaterialBoundary* entries = ToPressureArrays(*scene.held.buffers).material_boundaries.data();
  for (std::size_t entry = 0; entry < count; ++entry) {
    entries[entry] = {
        .face_piece_index = {.value = 0},
        .low_share = kSentinel,
        .surface_tension = kSentinel,
        .surface_curvature = kSentinel,
    };
  }
}

// How many of the first `count` entries of the boundary list still hold the sentinel.
std::size_t ComputeSentinelCount(Scene& scene, std::size_t count) {
  const MaterialBoundary* entries = ToPressureArrays(*scene.held.buffers).material_boundaries.data();
  std::size_t sentinels = 0;
  for (std::size_t entry = 0; entry < count; ++entry) {
    sentinels += entries[entry].low_share == kSentinel ? 1 : 0;
  }
  return sentinels;
}

TEST(ComputeBoundaryDistance, LowMaterialNearer_IsNegative) {
  // Inside the low material (its distance -0.03 m, the high material's +0.07 m): (-0.03 - 0.07) / 2 = -0.05 m.
  EXPECT_NEAR(ComputeBoundaryDistance(-0.03, 0.07), -0.05, kTolerance);
  // Inside the high material: (0.07 - (-0.03)) / 2 = +0.05 m.
  EXPECT_NEAR(ComputeBoundaryDistance(0.07, -0.03), 0.05, kTolerance);
}

TEST(ComputeIsPieceCrossed, ZeroIsOnTheLowMaterialSide) {
  EXPECT_TRUE(ComputeIsPieceCrossed(-0.01, 0.02));
  EXPECT_TRUE(ComputeIsPieceCrossed(0.02, -0.01));
  EXPECT_FALSE(ComputeIsPieceCrossed(-0.01, -0.02));
  EXPECT_FALSE(ComputeIsPieceCrossed(0.01, 0.02));
  // 0 counts as the low side: with a negative neighbour no crossing, with a positive neighbour a crossing.
  EXPECT_FALSE(ComputeIsPieceCrossed(0.0, -0.01));
  EXPECT_TRUE(ComputeIsPieceCrossed(0.0, 0.01));
  EXPECT_TRUE(ComputeIsPieceCrossed(0.01, 0.0));
  EXPECT_FALSE(ComputeIsPieceCrossed(0.0, 0.0));
}

TEST(ComputeLowShare, LowCellOnTheLowMaterialSide_IsItsPartOfTheLine) {
  // Boundary distances -0.0125 m and 0.0375 m: the zero is 0.0125 of the 0.05 m between the centres from the low one.
  EXPECT_NEAR(ComputeLowShare(-0.0125, 0.0375), 0.25, kTolerance);
}

TEST(ComputeLowShare, LowCellOnTheHighMaterialSide_IsItsPartOfTheLine) {
  // The low cell holds the other material: 0.0375 m and -0.0125 m. The low cell's part of the line is 0.75.
  EXPECT_NEAR(ComputeLowShare(0.0375, -0.0125), 0.75, kTolerance);
}

TEST(ComputeLowShare, BoundaryAtTheLowCentre_IsRaisedToTheLeastShare) {
  EXPECT_EQ(ComputeLowShare(-0.001, 0.1), kMinLiquidShare);
  EXPECT_EQ(ComputeLowShare(0.0, 0.1), kMinLiquidShare);
}

TEST(ComputeLowShare, FloorOnTheLowPartOnly_MirroredPieceGivesAnotherShare) {
  // The floor raises the low cell's part only, as the design says. The same line seen from the other side: 0.001 m of
  // 0.1 m in the low cell is raised from 0.01 to 0.05, while 0.099 m of 0.1 m in the low cell (the mirrored piece, the
  // other liquid's part 0.01) stays 0.99, so the two orientations give face densities that do not mirror.
  EXPECT_EQ(ComputeLowShare(-0.001, 0.099), kMinLiquidShare);
  EXPECT_NEAR(ComputeLowShare(0.099, -0.001), 0.99, kTolerance);
}

TEST(ComputeLowShare, BoundaryAtTheHighCentre_IsOne) {
  EXPECT_EQ(ComputeLowShare(0.1, 0.0), 1.0);
}

// The distances at the centre of a cell inside the water (the low material), the oil (the high material) and a third
// liquid, in m: the particles of a liquid are at a distance below 0 in that liquid's field only. The third liquid is
// 0.05 m from the water's and from the oil's particles.
constexpr DistancesToTheTwoMaterials kInsideTheWater = {.to_low_material = -0.01, .to_high_material = 0.01};
constexpr DistancesToTheTwoMaterials kInsideTheOil = {.to_low_material = 0.01, .to_high_material = -0.01};
constexpr DistancesToTheTwoMaterials kInsideAThirdLiquid = {.to_low_material = 0.05, .to_high_material = 0.05};

TEST(ComputeHoldTheTwoMaterials, OneEachInEitherOrder_IsTrue) {
  EXPECT_TRUE(ComputeHoldTheTwoMaterials(kInsideTheWater, kInsideTheOil));
  EXPECT_TRUE(ComputeHoldTheTwoMaterials(kInsideTheOil, kInsideTheWater));
}

TEST(ComputeHoldTheTwoMaterials, WaterBesideAThirdLiquid_IsFalse) {
  // One cell holds one of the two materials and the other holds neither: a rule that asks for one of the cells to hold
  // a material, instead of one each, says true for all four of these.
  EXPECT_FALSE(ComputeHoldTheTwoMaterials(kInsideTheWater, kInsideAThirdLiquid));
  EXPECT_FALSE(ComputeHoldTheTwoMaterials(kInsideAThirdLiquid, kInsideTheWater));
  EXPECT_FALSE(ComputeHoldTheTwoMaterials(kInsideTheOil, kInsideAThirdLiquid));
  EXPECT_FALSE(ComputeHoldTheTwoMaterials(kInsideAThirdLiquid, kInsideTheOil));
}

TEST(ComputeHoldTheTwoMaterials, SameMaterialOnBothSides_IsFalse) {
  EXPECT_FALSE(ComputeHoldTheTwoMaterials(kInsideTheWater, kInsideTheWater));
  EXPECT_FALSE(ComputeHoldTheTwoMaterials(kInsideTheOil, kInsideTheOil));
  EXPECT_FALSE(ComputeHoldTheTwoMaterials(kInsideAThirdLiquid, kInsideAThirdLiquid));
}

// The 18 values of `field` at the curvature points around the centre `centre`, at spacing `cell_width`.
template <typename Field>
std::array<double, kCurvaturePointCount> ReadAroundCentre(Field field, Vec3 centre, double cell_width) {
  std::array<double, kCurvaturePointCount> around{};
  for (int point = 0; point < kCurvaturePointCount; ++point) {
    const grid::CellCoord offset = ToCurvaturePointOffset(point);
    around[static_cast<std::size_t>(point)] = field({
        .x = centre.x + (static_cast<double>(offset.x) * cell_width),
        .y = centre.y + (static_cast<double>(offset.y) * cell_width),
        .z = centre.z + (static_cast<double>(offset.z) * cell_width),
    });
  }
  return around;
}

// The distance from the origin, in m.
double ComputeRadius(Vec3 position) {
  return std::sqrt((position.x * position.x) + (position.y * position.y) + (position.z * position.z));
}

// The boundary distance of a drop of radius 1 m at the origin, in m: drop_sign x (1 - r). For the oil drop of material
// 1 in water (material 0) drop_sign is +1: positive inside the drop (the high material's side), negative outside. For a
// water drop in oil it is -1.
double ComputeDropBoundaryDistance(double drop_sign, Vec3 position) {
  return drop_sign * (1.0 - ComputeRadius(position));
}

// Which liquid is the drop of radius 1 m: oil in water (the boundary distance 1 - r) or water in oil (r - 1).
enum class DropOf : std::uint8_t {
  kOil,
  kWater,
};

// The curvature of the boundary at a low cell whose centre is on the x axis at `centre_radius` m, for the boundary
// distance of ComputeDropBoundaryDistance.
double ComputeCurvatureAtRadius(DropOf drop, double centre_radius) {
  const double drop_sign = drop == DropOf::kOil ? 1.0 : -1.0;
  constexpr double kWidth = 0.05;  // m, 1 / 20 of the radius.
  const Vec3 centre = {.x = centre_radius, .y = 0.0, .z = 0.0};
  const auto field = [&](Vec3 position) {
    return ComputeDropBoundaryDistance(drop_sign, position);
  };
  const std::array<double, kCurvaturePointCount> around = ReadAroundCentre(field, centre, kWidth);
  double surface_curvature = 0;
  EXPECT_EQ(
      ComputeBoundaryCurvature(field(centre), around.data(), kWidth, ToLowCellSide(field(centre)), &surface_curvature),
      PressureError::kNone
  );
  return surface_curvature;
}

TEST(ComputeBoundaryCurvature, OilLowCellOfADrop_IsPositive) {
  // Oil drop in water: the boundary distance is positive inside the drop (the high material's side), 1 - r. The low
  // cell is oil, at r = 0.99 m, value +0.01 m: the curvature of 1 - r is -2 / r, negated to +2 / 0.99 = 2.0202.
  EXPECT_NEAR(ComputeCurvatureAtRadius(DropOf::kOil, 0.99), 2.0 / 0.99, 0.04);
}

TEST(ComputeBoundaryCurvature, WaterLowCellOfADrop_IsNegative) {
  // The low cell is water at r = 1.01 m, value -0.01 m: -2 / r = -1.9802 is kept as it is (no flip for a low cell on
  // the low material's side).
  EXPECT_NEAR(ComputeCurvatureAtRadius(DropOf::kOil, 1.01), -2.0 / 1.01, 0.04);
}

TEST(ComputeBoundaryCurvature, WaterDropInOilWaterLowCell_IsPositive) {
  // Water drop in oil: the boundary distance is r - 1, negative inside the drop. The low cell is water at r = 0.99 m,
  // value -0.01 m, no flip: the curvature of r - 1 is +2 / r.
  EXPECT_NEAR(ComputeCurvatureAtRadius(DropOf::kWater, 0.99), 2.0 / 0.99, 0.04);
}

TEST(ComputeBoundaryCurvature, WaterDropInOilOilLowCell_IsNegative) {
  // The low cell is oil at r = 1.01 m, value +0.01 m: the curvature of r - 1 is +2 / r, negated to -2 / 1.01.
  EXPECT_NEAR(ComputeCurvatureAtRadius(DropOf::kWater, 1.01), -2.0 / 1.01, 0.04);
}

TEST(FindMaterialBoundaries, LiquidsApart_IsEmpty) {
  // Oil from the floor to the top: the boundary lies at z = -0.5 m, below the box, so no piece is crossed.
  const std::unique_ptr<Scene> scene = BuildScene(-0.5);
  ASSERT_NE(scene, nullptr);

  const std::expected<std::span<const MaterialBoundary>, PressureFailure> boundaries =
      FindMaterialBoundaries(scene->inputs(kSurfaceTension), *scene->held.buffers);

  ASSERT_TRUE(boundaries.has_value());
  EXPECT_TRUE(boundaries->empty());
}

TEST(FindMaterialBoundaries, OneFlatLayer_GivesOneEntryPerPieceInFaceOrder) {
  // Water below z = 0.18 m. The cell centres at z = 0.15 m and 0.25 m have boundary distances -0.03 m and +0.07 m: the
  // 16 face pieces between layer 1 and layer 2 each have low_share 0.03 / 0.10 = 0.3, and the plane has curvature 0.
  const std::unique_ptr<Scene> scene = BuildScene(0.18);
  ASSERT_NE(scene, nullptr);

  const std::expected<std::span<const MaterialBoundary>, PressureFailure> boundaries =
      FindMaterialBoundaries(scene->inputs(kSurfaceTension), *scene->held.buffers);

  ASSERT_TRUE(boundaries.has_value());
  ASSERT_EQ(boundaries->size(), 16U);
  const grid::GridTables tables = scene->test_grid.grid.tables(RunOn::kCpu);
  for (std::size_t entry = 0; entry < boundaries->size(); ++entry) {
    const MaterialBoundary& boundary = (*boundaries)[entry];
    if (entry > 0) {
      EXPECT_LT((*boundaries)[entry - 1].face_piece_index.value, boundary.face_piece_index.value);
    }
    EXPECT_EQ(grid::ToAxis(boundary.face_piece_index), Axis::kZ);
    const Vec3 position = grid::ComputeFacePosition(tables, boundary.face_piece_index);
    EXPECT_NEAR(position.z, 0.2, kTolerance);
    EXPECT_NEAR(boundary.low_share, 0.3, kTolerance);
    EXPECT_EQ(boundary.surface_tension, kSurfaceTension);
    EXPECT_NEAR(boundary.surface_curvature, 0.0, 1e-9);
  }
}

TEST(FindMaterialBoundaries, NoSurfaceTension_GivesZeroCurvature) {
  const std::unique_ptr<Scene> scene = BuildScene(0.18);
  ASSERT_NE(scene, nullptr);

  const std::expected<std::span<const MaterialBoundary>, PressureFailure> boundaries =
      FindMaterialBoundaries(scene->inputs(0.0), *scene->held.buffers);

  ASSERT_TRUE(boundaries.has_value());
  ASSERT_EQ(boundaries->size(), 16U);
  EXPECT_EQ((*boundaries)[0].surface_tension, 0.0);
  EXPECT_EQ((*boundaries)[0].surface_curvature, 0.0);
}

TEST(FindMaterialBoundaries, FieldsOfOtherGridVersion_IsWrongGridVersion) {
  // A field written for a grid of 8 cell blocks is bound to another block count than the box of 1 block.
  const std::unique_ptr<Scene> scene = BuildScene(0.18);
  ASSERT_NE(scene, nullptr);
  auto bigger_grid = BuildBoxGrid(RunOn::kCpu, {}, kCellWidth, {.x = 8, .y = 8, .z = 8});
  ASSERT_TRUE(bigger_grid.has_value());
  auto other_fields = BuildTwoLiquidSurfaces(bigger_grid->grid, 0.18, 0.4);
  ASSERT_TRUE(other_fields.has_value());
  MaterialBoundaryInputs inputs = scene->inputs(kSurfaceTension);
  inputs.high_material = other_fields->high_material.distances();
  ApplySentinelEntries(*scene, 4);

  const std::expected<std::span<const MaterialBoundary>, PressureFailure> boundaries =
      FindMaterialBoundaries(inputs, *scene->held.buffers);

  ASSERT_FALSE(boundaries.has_value());
  EXPECT_EQ(boundaries.error().error, PressureError::kWrongGridVersion);
  EXPECT_EQ(ComputeSentinelCount(*scene, 4), 4U);
}

TEST(FindMaterialBoundaries, StaleGeometry_IsWrongStageOrder) {
  // The mark beside the geometry's arrays is another try's: a writer set it after the snapshot was taken.
  const std::unique_ptr<Scene> scene = BuildScene(0.18);
  ASSERT_NE(scene, nullptr);
  ToGeometryMark(*scene) = kStaleMark;
  ApplySentinelEntries(*scene, 4);

  const std::expected<std::span<const MaterialBoundary>, PressureFailure> boundaries =
      FindMaterialBoundaries(scene->inputs(kSurfaceTension), *scene->held.buffers);

  ASSERT_FALSE(boundaries.has_value());
  EXPECT_EQ(boundaries.error().error, PressureError::kWrongStageOrder);
  EXPECT_EQ(ComputeSentinelCount(*scene, 4), 4U);
}

TEST(FindMaterialBoundaries, GeometryOfTryZero_IsWrongStageOrder) {
  const std::unique_ptr<Scene> scene = BuildScene(0.18);
  ASSERT_NE(scene, nullptr);
  MaterialBoundaryInputs inputs = scene->inputs(kSurfaceTension);
  inputs.geometry.step_try = 0;

  const std::expected<std::span<const MaterialBoundary>, PressureFailure> boundaries =
      FindMaterialBoundaries(inputs, *scene->held.buffers);

  ASSERT_FALSE(boundaries.has_value());
  EXPECT_EQ(boundaries.error().error, PressureError::kWrongStageOrder);
}

TEST(FindMaterialBoundaries, LowMaterialAfterHighMaterial_IsBadInput) {
  const std::unique_ptr<Scene> scene = BuildScene(0.18);
  ASSERT_NE(scene, nullptr);
  MaterialBoundaryInputs inputs = scene->inputs(kSurfaceTension);
  std::swap(inputs.low_material, inputs.high_material);
  ApplySentinelEntries(*scene, 4);

  const std::expected<std::span<const MaterialBoundary>, PressureFailure> boundaries =
      FindMaterialBoundaries(inputs, *scene->held.buffers);

  ASSERT_FALSE(boundaries.has_value());
  EXPECT_EQ(boundaries.error().error, PressureError::kBadInput);
  EXPECT_EQ(ComputeSentinelCount(*scene, 4), 4U);
}

TEST(FindMaterialBoundaries, AllLiquidsFieldAsLowMaterial_IsBadInput) {
  const std::unique_ptr<Scene> scene = BuildScene(0.18);
  ASSERT_NE(scene, nullptr);
  MaterialBoundaryInputs inputs = scene->inputs(kSurfaceTension);
  inputs.low_material = scene->fields.all_liquids.distances();

  const std::expected<std::span<const MaterialBoundary>, PressureFailure> boundaries =
      FindMaterialBoundaries(inputs, *scene->held.buffers);

  ASSERT_FALSE(boundaries.has_value());
  EXPECT_EQ(boundaries.error().error, PressureError::kBadInput);
}

TEST(FindMaterialBoundaries, SurfaceTensionWithoutCurvaturePoints_IsBadInput) {
  const std::unique_ptr<Scene> scene = BuildScene(0.18);
  ASSERT_NE(scene, nullptr);
  MaterialBoundaryInputs inputs = scene->inputs(kSurfaceTension);
  inputs.high_material.has_curvature_points = false;

  const std::expected<std::span<const MaterialBoundary>, PressureFailure> boundaries =
      FindMaterialBoundaries(inputs, *scene->held.buffers);

  ASSERT_FALSE(boundaries.has_value());
  EXPECT_EQ(boundaries.error().error, PressureError::kBadInput);
}

TEST(FindMaterialBoundaries, NegativeSurfaceTension_IsBadInput) {
  const std::unique_ptr<Scene> scene = BuildScene(0.18);
  ASSERT_NE(scene, nullptr);

  const std::expected<std::span<const MaterialBoundary>, PressureFailure> boundaries =
      FindMaterialBoundaries(scene->inputs(-0.01), *scene->held.buffers);

  ASSERT_FALSE(boundaries.has_value());
  EXPECT_EQ(boundaries.error().error, PressureError::kBadInput);
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::pressure
