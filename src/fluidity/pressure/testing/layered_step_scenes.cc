#include "fluidity/pressure/testing/layered_step_scenes.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <numbers>
#include <span>
#include <utility>

#include "fluidity/base/axis.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/pressure/liquid_surface.h"
#include "fluidity/pressure/material_boundary.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/testing/gas_and_layer_scenes.h"
#include "fluidity/pressure/testing/material_boundary_scenes.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

// The number of cell places of the scene's grid.
std::size_t ComputeCellPlaceCount(const EquationScene& scene) {
  return std::size_t{scene.test_grid.grid.counts().cell_blocks} * grid::kCellPlacesPerBlock;
}

// The distance to the lower liquid, m: z minus the boundary's height at x, negative below it. `context` is a `const
// BoundaryPlace*`.
double ComputeDistanceToLowLiquid(Vec3 position, const void* context) {
  return position.z - ComputeBoundaryHeight(*static_cast<const BoundaryPlace*>(context), position.x);
}

// The distance to the upper liquid, m, negative between the boundary and the top. `context` is a `const
// BoundaryPlace*`.
double ComputeDistanceToHighLiquid(Vec3 position, const void* context) {
  const double boundary_height = ComputeBoundaryHeight(*static_cast<const BoundaryPlace*>(context), position.x);
  return std::max(boundary_height - position.z, position.z - kStepsTopHeight);
}

// The distance to the surface of both liquids together, m: z minus kStepsTopHeight. `context` is not read.
double ComputeDistanceToAllLiquids(Vec3 position, const void* /*context*/) {
  return position.z - kStepsTopHeight;
}

}  // namespace

// The x of the cell centres of column `column`, m.
double ComputeColumnCentreX(std::size_t column) {
  return (static_cast<double>(column) + 0.5) * kStepsCellWidth;
}

// The boundary's height at `position_x` m: linear between the column centres, the end columns' height beyond them. At a
// column centre it is that column's height.
double ComputeBoundaryHeight(const BoundaryPlace& place, double position_x) {
  const double position_in_columns = (position_x / kStepsCellWidth) - 0.5;
  if (position_in_columns <= 0.0) {
    return place.column_height.front();
  }
  if (position_in_columns >= static_cast<double>(kStepsColumnCount - 1)) {
    return place.column_height.back();
  }
  const auto low_column = static_cast<std::size_t>(std::floor(position_in_columns));
  const double fraction = position_in_columns - static_cast<double>(low_column);
  return place.column_height[low_column] * (1.0 - fraction) + place.column_height[low_column + 1] * fraction;
}

// A flat boundary at `height` m.
BoundaryPlace BuildFlatBoundary(double height) {
  BoundaryPlace place;
  place.column_height.fill(height);
  return place;
}

// The bump of the bump tests: kStepsRestHeight + amplitude cos(2 pi x / 0.4) at each column centre, amplitude in m.
BoundaryPlace BuildBumpBoundary(double amplitude) {
  BoundaryPlace place;
  for (std::size_t column = 0; column < kStepsColumnCount; ++column) {
    place.column_height[column] =
        kStepsRestHeight + amplitude * std::cos(2.0 * std::numbers::pi * ComputeColumnCentreX(column) / kStepsBoxSide);
  }
  return place;
}

// The mean height of the boundary over the columns, m.
double ComputeMeanHeight(const BoundaryPlace& place) {
  double sum = 0.0;
  for (const double height : place.column_height) {
    sum += height;
  }
  return sum / static_cast<double>(kStepsColumnCount);
}

// The amplitude of the boundary's cos(2 pi x / 0.4) part, m: the cosine component of its height above the mean on the
// cosine at the column centres (the squares of the 8 cosines sum to 4). It is the amplitude that BuildBumpBoundary was
// given.
double ComputeBumpAmplitude(const BoundaryPlace& place) {
  const double mean_height = ComputeMeanHeight(place);
  double cosine_sum = 0.0;
  for (std::size_t column = 0; column < kStepsColumnCount; ++column) {
    cosine_sum += (place.column_height[column] - mean_height)
        * std::cos(2.0 * std::numbers::pi * ComputeColumnCentreX(column) / kStepsBoxSide);
  }
  return cosine_sum / 4.0;
}

// Builds the scene of the box without a boundary: the all-liquids field of the surface at kStepsTopHeight, the open-top
// box of solid, the buffers, the arrays at their defaults and the liquid geometry (FindLiquidSurface with
// kStepsStepDuration as the step). Null when a builder or the stage failed.
std::unique_ptr<EquationScene> BuildLayeredStepsBoxScene() {
  auto built_grid = BuildLayeredBoxGrid(RunOn::kCpu);
  if (!built_grid.has_value()) {
    return nullptr;
  }
  auto surface = BuildSurfaceFromFunction(built_grid->grid, ComputeDistanceToAllLiquids, nullptr, 0.0);
  if (!surface.has_value()) {
    return nullptr;
  }
  auto scene = std::make_unique<EquationScene>(std::move(*built_grid));
  const grid::StaggeredGrid& staggered_grid = scene->test_grid.grid;
  const contact::DomainBox box = {
      .low_corner = {.x = 0.0, .y = 0.0, .z = 0.0},
      .high_corner = {.x = kStepsBoxSide, .y = kStepsBoxSide, .z = kStepsBoxHeight},
  };
  auto solid = BuildSolidFromFunction(staggered_grid, DistanceToOpenTopBox, nullptr, &box);
  const std::uint32_t block_count = staggered_grid.counts().cell_blocks;
  const BufferSizes sizes = {
      .max_cells = block_count * 64,
      .max_face_pieces = block_count * 240,
      .max_corners = block_count * 125,
      .max_air_pockets = 8,
      .max_free_solids = 1,
      .max_free_solid_pushes = 64,
      .max_boundary_materials = 2,
      .size_level_count = 1,
  };
  auto held = BuildHeldPressureBuffers(sizes, RunOn::kCpu);
  auto arrays = BuildEquationSceneArrays(staggered_grid);
  if (!solid.has_value() || !held.has_value() || !arrays.has_value()) {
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
      .step_duration = kStepsStepDuration,
      .surface_tension_max = 0.0,
      .lightest_density = kEquationDensity,
      .step_try = kEquationStepTry,
  };
  const std::expected<GeometrySnapshot, PressureFailure> geometry =
      FindLiquidSurface(surface_inputs, *scene->held.buffers);
  if (!geometry.has_value()) {
    return nullptr;
  }
  scene->geometry = *geometry;
  return scene;
}

void ApplyGravityToLayeredStepsVelocity(EquationScene& scene) {
  const std::size_t face_place_count =
      std::size_t{scene.test_grid.grid.counts().cell_blocks} * grid::kFacePlacesPerBlock;
  double* velocity_before = scene.arrays.velocity_before_pressure.data();
  for (std::size_t place = 0; place < face_place_count; ++place) {
    if (grid::ToAxis(grid::FacePlaceIndex{static_cast<std::uint32_t>(place)}) == Axis::kZ) {
      velocity_before[place] -= kEquationGravity * kStepsStepDuration;
    }
  }
}

bool BuildBoundaryFieldsAndList(
    EquationScene& scene,
    const BoundaryPlace& place_of_boundary,
    const LiquidDensities& densities
) {
  const grid::StaggeredGrid& staggered_grid = scene.test_grid.grid;
  const auto low_field = BuildOneMaterialSurfaceFromFunction(
      staggered_grid,
      0,
      ComputeDistanceToLowLiquid,
      &place_of_boundary,
      kBoundarySurfaceTension
  );
  const auto high_field = BuildOneMaterialSurfaceFromFunction(
      staggered_grid,
      1,
      ComputeDistanceToHighLiquid,
      &place_of_boundary,
      kBoundarySurfaceTension
  );
  if (!low_field.has_value() || !high_field.has_value()) {
    return false;
  }
  const MaterialBoundaryInputs boundary_inputs = {
      .grid = &staggered_grid,
      .blocks = staggered_grid.all_blocks(),
      .geometry = scene.geometry,
      .low_material = low_field->distances(),
      .high_material = high_field->distances(),
      .surface_tension = kBoundarySurfaceTension,
  };
  const std::expected<std::span<const MaterialBoundary>, PressureFailure> boundaries =
      FindMaterialBoundaries(boundary_inputs, *scene.held.buffers);
  if (!boundaries.has_value()) {
    return false;
  }
  scene.arrays.material_boundaries.clear();
  for (const MaterialBoundary& boundary : *boundaries) {
    scene.arrays.material_boundaries.push_back(boundary);
  }
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  for (std::size_t place = 0; place < ComputeCellPlaceCount(scene); ++place) {
    const Vec3 centre = grid::ComputeCellCenter(tables, grid::CellPlaceIndex{static_cast<std::uint32_t>(place)});
    const bool is_low_liquid = centre.z <= ComputeBoundaryHeight(place_of_boundary, centre.x);
    scene.arrays.mixture_density.data()[place] = is_low_liquid ? densities.low : densities.high;
  }
  return true;
}

std::unique_ptr<EquationScene> BuildOilDropScene(double curvature_sign) {
  auto built_grid = BuildDropBoxGrid(RunOn::kCpu);
  if (!built_grid.has_value()) {
    return nullptr;
  }
  Sphere drop = kDrop;
  auto all_liquids = BuildSurfaceFromFunction(built_grid->grid, ComputeDistanceInsideLiquid, &drop, 0.0);
  auto water = BuildOneMaterialSurfaceFromFunction(
      built_grid->grid,
      0,
      ComputeDistanceToWaterAroundSphere,
      &drop,
      kBoundarySurfaceTension
  );
  auto oil = BuildOneMaterialSurfaceFromFunction(
      built_grid->grid,
      1,
      ComputeDistanceToOilSphere,
      &drop,
      kBoundarySurfaceTension
  );
  if (!all_liquids.has_value() || !water.has_value() || !oil.has_value()) {
    return nullptr;
  }
  auto scene_owner = std::make_unique<EquationScene>(std::move(*built_grid));
  EquationScene& scene = *scene_owner;
  const grid::StaggeredGrid& staggered_grid = scene.test_grid.grid;
  const contact::DomainBox box = {
      .low_corner = {.x = 0.0, .y = 0.0, .z = 0.0},
      .high_corner = {.x = 0.3, .y = 0.3, .z = 0.4},
  };
  auto solid = BuildSolidFromFunction(staggered_grid, DistanceToOpenTopBox, nullptr, &box);
  const std::uint32_t block_count = staggered_grid.counts().cell_blocks;
  const BufferSizes sizes = {
      .max_cells = block_count * 64,
      .max_face_pieces = block_count * 240,
      .max_corners = block_count * 125,
      .max_air_pockets = 8,
      .max_free_solids = 1,
      .max_free_solid_pushes = 64,
      .max_boundary_materials = 2,
      .size_level_count = 1,
  };
  auto held = BuildHeldPressureBuffers(sizes, RunOn::kCpu);
  auto arrays = BuildEquationSceneArrays(staggered_grid);
  if (!solid.has_value() || !held.has_value() || !arrays.has_value()) {
    return nullptr;
  }
  scene.surface = std::move(*all_liquids);
  scene.solid = std::move(*solid);
  scene.held = std::move(*held);
  scene.arrays = std::move(*arrays);
  const LiquidSurfaceInputs surface_inputs = {
      .grid = &staggered_grid,
      .blocks = staggered_grid.all_blocks(),
      .distance_to_surface = scene.surface.distances(),
      .solids = scene.solid.coverage(),
      .step_start_time = 0.0,
      .step_duration = kStepsStepDuration,
      .surface_tension_max = 0.0,
      .lightest_density = kEquationDensity,
      .step_try = kEquationStepTry,
  };
  const std::expected<GeometrySnapshot, PressureFailure> geometry =
      FindLiquidSurface(surface_inputs, *scene.held.buffers);
  if (!geometry.has_value()) {
    return nullptr;
  }
  scene.geometry = *geometry;
  const MaterialBoundaryInputs boundary_inputs = {
      .grid = &staggered_grid,
      .blocks = staggered_grid.all_blocks(),
      .geometry = scene.geometry,
      .low_material = water->distances(),
      .high_material = oil->distances(),
      .surface_tension = kBoundarySurfaceTension,
  };
  const std::expected<std::span<const MaterialBoundary>, PressureFailure> boundaries =
      FindMaterialBoundaries(boundary_inputs, *scene.held.buffers);
  if (!boundaries.has_value()) {
    return nullptr;
  }
  for (const MaterialBoundary& boundary : *boundaries) {
    MaterialBoundary entry = boundary;
    entry.surface_curvature *= curvature_sign;
    scene.arrays.material_boundaries.push_back(entry);
  }
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  for (std::size_t place = 0; place < ComputeCellPlaceCount(scene); ++place) {
    const Vec3 centre = grid::ComputeCellCenter(tables, grid::CellPlaceIndex{static_cast<std::uint32_t>(place)});
    scene.arrays.mixture_density.data()[place] =
        ComputeRadiusAbout(drop, centre) < kDropRadius ? kLayeredOilDensity : kLayeredWaterDensity;
  }
  return scene_owner;
}

}  // namespace fluidity::pressure
