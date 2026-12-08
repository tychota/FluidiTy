#include "fluidity/pressure/testing/blob_scenes.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>

#include "fluidity/base/axis.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/testing/drop_scenes.h"
#include "fluidity/pressure/testing/material_boundary_scenes.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

// Writes `velocity` m/s on every face place of the axis `axis` of the scene's grid.
void WriteVelocityBeforePressure(EquationScene& scene, Axis axis, double velocity) {
  const std::size_t face_place_count =
      std::size_t{scene.test_grid.grid.counts().cell_blocks} * grid::kFacePlacesPerBlock;
  for (std::size_t place = 0; place < face_place_count; ++place) {
    if (grid::ToAxis(grid::FacePlaceIndex{static_cast<std::uint32_t>(place)}) == axis) {
      scene.arrays.velocity_before_pressure.data()[place] = velocity;
    }
  }
}

// The distance, m, from `position` to the rectangle with corners `low_corner` and `high_corner`, which has no
// thickness: one of its extents is 0.
double ComputeDistanceToRectangle(Vec3 position, Vec3 low_corner, Vec3 high_corner) {
  const double excess_x = std::max({low_corner.x - position.x, position.x - high_corner.x, 0.0});
  const double excess_y = std::max({low_corner.y - position.y, position.y - high_corner.y, 0.0});
  const double excess_z = std::max({low_corner.z - position.z, position.z - high_corner.z, 0.0});
  return std::sqrt((excess_x * excess_x) + (excess_y * excess_y) + (excess_z * excess_z));
}

constexpr std::int32_t kBoxCellCount = 4;  // Cells on each axis of the sealed container.

// The distance, m, to the six sides of the closed box [0, kSealedBoxSide]^3: the smallest distance to its six
// rectangles.
double ComputeDistanceToClosedBox(Vec3 position, const void* /*context*/) {
  const double side = kSealedBoxSide;
  return std::min({
      ComputeDistanceToRectangle(position, {.x = 0.0, .y = 0.0, .z = 0.0}, {.x = 0.0, .y = side, .z = side}),
      ComputeDistanceToRectangle(position, {.x = side, .y = 0.0, .z = 0.0}, {.x = side, .y = side, .z = side}),
      ComputeDistanceToRectangle(position, {.x = 0.0, .y = 0.0, .z = 0.0}, {.x = side, .y = 0.0, .z = side}),
      ComputeDistanceToRectangle(position, {.x = 0.0, .y = side, .z = 0.0}, {.x = side, .y = side, .z = side}),
      ComputeDistanceToRectangle(position, {.x = 0.0, .y = 0.0, .z = 0.0}, {.x = side, .y = side, .z = 0.0}),
      ComputeDistanceToRectangle(position, {.x = 0.0, .y = 0.0, .z = side}, {.x = side, .y = side, .z = side}),
  });
}

// The normal velocity of the six sides, m/s along +axis: the sides move at (kSealedBoxSpeed, 0, 0), so an x face place
// has kSealedBoxSpeed and a y or z face place has 0.
double ComputeBoxSolidVelocity(Vec3 /*face_position*/, Axis axis, const void* /*context*/) {
  return axis == Axis::kX ? kSealedBoxSpeed : 0.0;
}

constexpr std::int32_t kSceneCellCountAlongX = 8;  // Cells along x; y and z have kSceneCellCountAcross.
constexpr std::int32_t kSceneCellCountAcross = 4;  // Cells along y and along z.
constexpr double kSceneHeight =
    static_cast<double>(kSceneCellCountAcross) * kBlobCellWidth;  // m, extent along y and z.

// True when `position_x` m lies in the chamber. The wall's own plane counts with the chamber, on both sides, so the
// wall's corners read as liquid in both scenes and the one is the mirror image of the other.
bool ComputeIsInChamber(double position_x, ChamberSide chamber_side) {
  return chamber_side == ChamberSide::kHighX ? position_x > kBlobWallX - (0.5 * kBlobCellWidth)
                                             : position_x < kBlobWallX + (0.5 * kBlobCellWidth);
}

// The distance to the liquid surface, m: the water's surface z - kBlobWaterHeight outside the chamber, and -1 (all
// liquid) in it. `context` is a `const ChamberSide*`.
double ComputeDistanceToWaterAndChamber(Vec3 position, const void* context) {
  const ChamberSide chamber_side = *static_cast<const ChamberSide*>(context);
  return ComputeIsInChamber(position.x, chamber_side) ? -1.0 : position.z - kBlobWaterHeight;
}

// The distance, m, to the solids of the scene: the open-top box around the whole grid, the wall at x = kBlobWallX
// across it, and the lid over the chamber at z = kSceneHeight. `context` is a `const ChamberSide*`.
double ComputeDistanceToWallsAndLid(Vec3 position, const void* context) {
  const ChamberSide chamber_side = *static_cast<const ChamberSide*>(context);
  const contact::DomainBox box = {
      .low_corner = {.x = 0.0, .y = 0.0, .z = 0.0},
      .high_corner = {.x = kBlobSceneLength, .y = kSceneHeight, .z = kSceneHeight},
  };
  const double lid_low_x = chamber_side == ChamberSide::kHighX ? kBlobWallX : 0.0;
  const double lid_high_x = chamber_side == ChamberSide::kHighX ? kBlobSceneLength : kBlobWallX;
  return std::min({
      DistanceToOpenTopBox(position, &box),
      ComputeDistanceToRectangle(
          position,
          {.x = kBlobWallX, .y = 0.0, .z = 0.0},
          {.x = kBlobWallX, .y = kSceneHeight, .z = kSceneHeight}
      ),
      ComputeDistanceToRectangle(
          position,
          {.x = lid_low_x, .y = 0.0, .z = kSceneHeight},
          {.x = lid_high_x, .y = kSceneHeight, .z = kSceneHeight}
      ),
  });
}

}  // namespace

// The scene of the full closed box 4 x 4 x 4 cells of 0.1 m, the liquid at rest relative to the sides: every x face
// place has kSealedBoxSpeed m/s before pressure, and there is no gravity. Null when a builder failed.
std::unique_ptr<EquationScene> BuildSealedBoxScene() {
  const SceneSpec spec = {
      .distance_to_surface = ComputeDistanceInsideLiquid,
      .surface_context = nullptr,
      .distance_to_solid = ComputeDistanceToClosedBox,
      .solid_normal_velocity = ComputeBoxSolidVelocity,
      .solid_context = nullptr,
      .step_duration = kBlobStepDuration,
  };
  std::unique_ptr<EquationScene> scene = BuildLiquidScene(
      BuildBoxGrid(
          RunOn::kCpu,
          {.x = 0.0, .y = 0.0, .z = 0.0},
          kBlobCellWidth,
          {.x = kBoxCellCount, .y = kBoxCellCount, .z = kBoxCellCount}
      ),
      spec
  );
  if (scene == nullptr) {
    return nullptr;
  }
  WriteVelocityBeforePressure(*scene, Axis::kX, kSealedBoxSpeed);
  return scene;
}

// The scene of the open water to kBlobWaterHeight beside the full closed chamber, 8 x 4 x 4 cells of 0.1 m, under
// gravity (every z face place has -g dt m/s before pressure), with kBlobChamberPressure carried by every chamber cell.
// Null when a builder failed.
std::unique_ptr<EquationScene> BuildTwoBlobScene(ChamberSide chamber_side) {
  const SceneSpec spec = {
      .distance_to_surface = ComputeDistanceToWaterAndChamber,
      .surface_context = &chamber_side,
      .distance_to_solid = ComputeDistanceToWallsAndLid,
      .solid_normal_velocity = nullptr,
      .solid_context = &chamber_side,
      .step_duration = kBlobStepDuration,
  };
  std::unique_ptr<EquationScene> scene = BuildLiquidScene(
      BuildBoxGrid(
          RunOn::kCpu,
          {.x = 0.0, .y = 0.0, .z = 0.0},
          kBlobCellWidth,
          {.x = kSceneCellCountAlongX, .y = kSceneCellCountAcross, .z = kSceneCellCountAcross}
      ),
      spec
  );
  if (scene == nullptr) {
    return nullptr;
  }
  WriteVelocityBeforePressure(*scene, Axis::kZ, -kEquationGravity * kBlobStepDuration);
  const grid::GridTables tables = scene->test_grid.grid.tables(RunOn::kCpu);
  const std::size_t cell_place_count =
      std::size_t{scene->test_grid.grid.counts().cell_blocks} * grid::kCellPlacesPerBlock;
  for (std::size_t place = 0; place < cell_place_count; ++place) {
    const double centre_x = grid::ComputeCellCenter(tables, grid::CellPlaceIndex{static_cast<std::uint32_t>(place)}).x;
    const bool is_chamber_cell = chamber_side == ChamberSide::kHighX ? centre_x > kBlobWallX : centre_x < kBlobWallX;
    if (is_chamber_cell) {
      scene->arrays.carried_pressure.data()[place] = kBlobChamberPressure;
    }
  }
  return scene;
}

}  // namespace fluidity::pressure
