#include "fluidity/pressure/testing/drop_scenes.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <utility>

#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/pressure/liquid_surface.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/solve_batches.h"
#include "fluidity/pressure/testing/distance_to_surface_scenes.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

constexpr std::int32_t kTwoDropCellCountOnX = 40;  // A multiple of 4, the cells of a cell block on one axis.
constexpr std::int32_t kAirCellsBesideDrop = 2;  // Cells of air between a drop and the edge of its box.

// Copies the corner values, the centre values and the curvature records of `measured` into `surface`, which was built
// for the same grid. False when the counts of places differ from the grid's (`block_count` blocks).
bool ApplyMeasuredDistances(const DistanceFieldsOnCpu& measured, std::uint32_t block_count, SurfaceArrays& surface) {
  const std::size_t corner_count = std::size_t{block_count} * grid::kCornerPlacesPerBlock;
  const std::size_t centre_count = std::size_t{block_count} * grid::kCellPlacesPerBlock;
  if (measured.at_corners.size() != corner_count || measured.at_centers.size() != centre_count) {
    return false;
  }
  std::ranges::copy(measured.at_corners, surface.stored->at_corners.data());
  std::ranges::copy(measured.at_centers, surface.stored->at_centers.data());
  surface.stored->around_surface_cells = measured.around_surface_cells;
  return true;
}

}  // namespace

BufferSizes
BuildLiquidSceneSizes(std::uint32_t block_count, std::uint32_t size_level_count, std::uint32_t max_loaded_blocks) {
  return {
      .max_cells = block_count * 64,
      .max_face_pieces = block_count * 240,
      .max_corners = block_count * 125,
      .max_air_pockets = 8,
      .max_free_solids = 1,
      .max_free_solid_pushes = 64,
      .size_level_count = size_level_count,
      .max_loaded_blocks = max_loaded_blocks,
  };
}

std::unique_ptr<EquationScene>
BuildLiquidScene(std::expected<grid::TestGrid, grid::GridFailure> built_grid, const SceneSpec& spec) {
  if (!built_grid.has_value()) {
    return nullptr;
  }
  auto scene = std::make_unique<EquationScene>(std::move(*built_grid));
  const grid::StaggeredGrid& staggered_grid = scene->test_grid.grid;
  auto surface = BuildSurfaceFromFunction(
      staggered_grid,
      spec.distance_to_surface,
      spec.surface_context,
      spec.surface_tension_max
  );
  auto solid =
      BuildSolidFromFunction(staggered_grid, spec.distance_to_solid, spec.solid_normal_velocity, spec.solid_context);
  const std::uint32_t block_count = staggered_grid.counts().cell_blocks;
  if (surface.has_value() && spec.measured_distances != nullptr
      && !ApplyMeasuredDistances(*spec.measured_distances, block_count, *surface)) {
    return nullptr;
  }
  const BufferSizes sizes = BuildLiquidSceneSizes(block_count, spec.size_level_count, spec.max_loaded_blocks);
  auto held = BuildHeldPressureBuffers(sizes, RunOn::kCpu);
  auto arrays = BuildEquationSceneArrays(staggered_grid);
  if (!surface.has_value() || !solid.has_value() || !held.has_value() || !arrays.has_value()) {
    return nullptr;
  }
  scene->surface = std::move(*surface);
  scene->solid = std::move(*solid);
  scene->held = std::move(*held);
  scene->arrays = std::move(*arrays);
  const LiquidSurfaceInputs surface_inputs = {
      .grid = &staggered_grid,
      .blocks = staggered_grid.all_blocks(),
      .distance_to_surface = scene->surface.distances(),
      .solids = scene->solid.coverage(),
      .step_start_time = 0.0,
      .step_duration = spec.step_duration,
      .surface_tension_max = spec.surface_tension_max,
      .lightest_density = kEquationDensity,
      .step_try = kEquationStepTry,
  };
  const std::expected<GeometrySnapshot, PressureFailure> geometry =
      FindLiquidSurface(surface_inputs, *scene->held.buffers);
  if (!geometry.has_value()) {
    return nullptr;
  }
  scene->geometry = *geometry;
  if (spec.max_loaded_blocks > 0) {
    // The geometry is whole in the batched layout too; the batches are cut for the grid once, here.
    const std::expected<void, PressureFailure> cut =
        ApplySolveBatches(staggered_grid, *FindMutableSolveBatches(*scene->held.buffers));
    if (!cut.has_value()) {
      return nullptr;
    }
  }
  return scene;
}

double ComputeDistanceToDropSurface(Vec3 position, const void* context) {
  const DropShape& drop = *static_cast<const DropShape*>(context);
  const double dx = position.x - drop.centre.x;
  const double dy = position.y - drop.centre.y;
  const double dz = position.z - drop.centre.z;
  return std::sqrt((dx * dx) + (dy * dy) + (dz * dz)) - drop.radius;
}

double ComputeDistanceToTwoDropSurfaces(Vec3 position, const void* context) {
  const TwoDropShapes& drops = *static_cast<const TwoDropShapes*>(context);
  return std::min(
      ComputeDistanceToDropSurface(position, &drops.first),
      ComputeDistanceToDropSurface(position, &drops.second)
  );
}

double ComputeDistanceToAbsentSolid(Vec3 /*position*/, const void* /*context*/) {
  return 1.0;
}

std::int32_t ComputeDropCellCount(std::int32_t radius_in_cells) {
  return (2 * radius_in_cells) + (2 * kAirCellsBesideDrop);
}

DropShape BuildDropShape(std::int32_t radius_in_cells) {
  const double half_extent = 0.5 * ComputeDropCellCount(radius_in_cells) * kDropCellWidth;
  return {
      .centre = {.x = half_extent, .y = half_extent, .z = half_extent},
      .radius = radius_in_cells * kDropCellWidth,
  };
}

TwoDropShapes BuildTwoDropShapes(const TwoDropCase& drop_case) {
  const double centre_yz = 0.5 * ComputeDropCellCount(drop_case.radius_in_cells) * kDropCellWidth;
  const double radius = drop_case.radius_in_cells * kDropCellWidth;
  const double first_centre_x = (kAirCellsBesideDrop * kDropCellWidth) + radius;
  const double second_centre_x = first_centre_x + (2 * radius) + (drop_case.separation_in_cells * kDropCellWidth);
  return {
      .first = {.centre = {.x = first_centre_x, .y = centre_yz, .z = centre_yz}, .radius = radius},
      .second = {.centre = {.x = second_centre_x, .y = centre_yz, .z = centre_yz}, .radius = radius},
  };
}

grid::CellCoord ComputeTwoDropCellCounts(const TwoDropCase& drop_case) {
  const std::int32_t cell_count_yz = ComputeDropCellCount(drop_case.radius_in_cells);
  return {.x = kTwoDropCellCountOnX, .y = cell_count_yz, .z = cell_count_yz};
}

namespace {

// For this file only: the scene of the distance field `distance_to_surface` over a box of `cell_counts` cells of
// kDropCellWidth, with surface tension and no solid.
std::unique_ptr<EquationScene> BuildSceneOfDrops(
    SurfaceDistanceFunction distance_to_surface,
    const void* surface_context,
    const grid::CellCoord& cell_counts
) {
  const SceneSpec spec = {
      .distance_to_surface = distance_to_surface,
      .surface_context = surface_context,
      .surface_tension_max = kDropSurfaceTension,
      .distance_to_solid = ComputeDistanceToAbsentSolid,
      .solid_normal_velocity = nullptr,
      .solid_context = nullptr,
      .step_duration = kDropStepDuration,
      .size_level_count = 1,
  };
  std::unique_ptr<EquationScene> scene = BuildLiquidScene(
      BuildBoxGrid(
          RunOn::kCpu,
          {.x = 0.0, .y = 0.0, .z = 0.0},
          kDropCellWidth,
          {.x = cell_counts.x, .y = cell_counts.y, .z = cell_counts.z}
      ),
      spec
  );
  if (scene == nullptr) {
    return nullptr;
  }
  scene->arrays.surface_tension_with_air = kDropSurfaceTension;
  return scene;
}

}  // namespace

std::unique_ptr<EquationScene> BuildDropScene(std::int32_t radius_in_cells) {
  const DropShape drop = BuildDropShape(radius_in_cells);
  const std::int32_t cell_count = ComputeDropCellCount(radius_in_cells);
  return BuildSceneOfDrops(ComputeDistanceToDropSurface, &drop, {.x = cell_count, .y = cell_count, .z = cell_count});
}

std::unique_ptr<EquationScene> BuildTwoDropScene(const TwoDropCase& drop_case) {
  const TwoDropShapes drops = BuildTwoDropShapes(drop_case);
  return BuildSceneOfDrops(ComputeDistanceToTwoDropSurfaces, &drops, ComputeTwoDropCellCounts(drop_case));
}

}  // namespace fluidity::pressure
