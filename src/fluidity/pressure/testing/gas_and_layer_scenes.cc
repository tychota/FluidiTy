#include "fluidity/pressure/testing/gas_and_layer_scenes.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <numbers>
#include <optional>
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
#include "fluidity/particles/particles.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/liquid_surface.h"
#include "fluidity/pressure/material_boundary.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/pressure/testing/material_boundary_scenes.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

constexpr double kUnreadGasPressure = 7.0e7;  // Pa, in every cell place of the gas array that holds no gas.

// The number of cell places of the scene's grid.
std::size_t ComputeCellPlaceCount(const EquationScene& scene) {
  return std::size_t{scene.test_grid.grid.counts().cell_blocks} * grid::kCellPlacesPerBlock;
}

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

// The distance fields and the geometry of one scene, built with a function of position for the solid.
struct SolidSpec {
  SurfaceDistanceFunction distance_to_solid = nullptr;
  const void* solid_context = nullptr;
};

// Builds the scene of `built_grid` without a distance field: the solid of `solid_spec`, the buffers (room for two
// one-material fields) and the arrays at their defaults. `size_level_count` is the grid's number of size levels. Null
// when a builder failed.
std::unique_ptr<EquationScene> BuildSceneShell(
    std::expected<grid::TestGrid, grid::GridFailure> built_grid,
    const SolidSpec& solid_spec,
    std::uint32_t size_level_count
) {
  if (!built_grid.has_value()) {
    return nullptr;
  }
  auto scene = std::make_unique<EquationScene>(std::move(*built_grid));
  const grid::StaggeredGrid& staggered_grid = scene->test_grid.grid;
  auto solid = BuildSolidFromFunction(staggered_grid, solid_spec.distance_to_solid, nullptr, solid_spec.solid_context);
  const std::uint32_t block_count = staggered_grid.counts().cell_blocks;
  const BufferSizes sizes = {
      .max_cells = block_count * 64,
      .max_face_pieces = block_count * 240,
      .max_corners = block_count * 125,
      .max_air_pockets = 8,
      .max_free_solids = 1,
      .max_free_solid_pushes = 64,
      .max_boundary_materials = 2,
      .size_level_count = size_level_count,
  };
  auto held = BuildHeldPressureBuffers(sizes, RunOn::kCpu);
  auto arrays = BuildEquationSceneArrays(staggered_grid);
  if (!solid.has_value() || !held.has_value() || !arrays.has_value()) {
    return nullptr;
  }
  scene->solid = std::move(*solid);
  scene->held = std::move(*held);
  scene->arrays = std::move(*arrays);
  return scene;
}

// Runs FindLiquidSurface on `scene` from `all_liquids_distances` (the all-liquids field), with kGasScenesStepDuration
// as the step, and keeps the geometry in the scene. False when the stage failed.
bool FindSceneGeometry(EquationScene& scene, const SurfaceDistances& all_liquids_distances) {
  const grid::StaggeredGrid& staggered_grid = scene.test_grid.grid;
  const LiquidSurfaceInputs surface_inputs = {
      .grid = &staggered_grid,
      .blocks = staggered_grid.all_blocks(),
      .distance_to_surface = all_liquids_distances,
      .solids = scene.solid.coverage(),
      .step_start_time = 0.0,
      .step_duration = kGasScenesStepDuration,
      .surface_tension_max = 0.0,
      .lightest_density = kEquationDensity,
      .step_try = kEquationStepTry,
  };
  const std::expected<GeometrySnapshot, PressureFailure> geometry =
      FindLiquidSurface(surface_inputs, *scene.held.buffers);
  if (!geometry.has_value()) {
    return false;
  }
  scene.geometry = *geometry;
  return true;
}

// Builds the scene of `built_grid`: the all-liquids field `surface` (moved in), the solid of `solid_spec`, the buffers,
// the arrays at their defaults and the liquid geometry of the try (FindLiquidSurface, the first stage of the chain),
// with kGasScenesStepDuration as the step. `size_level_count` is the grid's number of size levels. Null when a builder
// or the stage failed.
std::unique_ptr<EquationScene> BuildLiquidScene(
    std::expected<grid::TestGrid, grid::GridFailure> built_grid,
    std::expected<SurfaceArrays, grid::GridFailure> surface,
    const SolidSpec& solid_spec,
    std::uint32_t size_level_count
) {
  if (!surface.has_value()) {
    return nullptr;
  }
  std::unique_ptr<EquationScene> scene = BuildSceneShell(std::move(built_grid), solid_spec, size_level_count);
  if (scene == nullptr) {
    return nullptr;
  }
  scene->surface = std::move(*surface);
  if (!FindSceneGeometry(*scene, scene->surface.distances())) {
    return nullptr;
  }
  return scene;
}

// The distance, m, from `position` to the rectangle with corners `low_corner` and `high_corner`, which has no
// thickness: one of its extents is 0.
double ComputeDistanceToRectangle(Vec3 position, Vec3 low_corner, Vec3 high_corner) {
  const double excess_x = std::max({low_corner.x - position.x, position.x - high_corner.x, 0.0});
  const double excess_y = std::max({low_corner.y - position.y, position.y - high_corner.y, 0.0});
  const double excess_z = std::max({low_corner.z - position.z, position.z - high_corner.z, 0.0});
  return std::sqrt((excess_x * excess_x) + (excess_y * excess_y) + (excess_z * excess_z));
}

// The distance, m, to the six sides of the box `context` (a `const contact::DomainBox*`): the smallest distance to its
// six rectangles.
double ComputeDistanceToClosedBox(Vec3 position, const void* context) {
  const contact::DomainBox& box = *static_cast<const contact::DomainBox*>(context);
  const Vec3 low = box.low_corner;
  const Vec3 high = box.high_corner;
  return std::min({
      ComputeDistanceToRectangle(position, low, {.x = low.x, .y = high.y, .z = high.z}),
      ComputeDistanceToRectangle(position, {.x = high.x, .y = low.y, .z = low.z}, high),
      ComputeDistanceToRectangle(position, low, {.x = high.x, .y = low.y, .z = high.z}),
      ComputeDistanceToRectangle(position, {.x = low.x, .y = high.y, .z = low.z}, high),
      ComputeDistanceToRectangle(position, low, {.x = high.x, .y = high.y, .z = low.z}),
      ComputeDistanceToRectangle(position, {.x = low.x, .y = low.y, .z = high.z}, high),
  });
}

// The distance to the water's surface, m: z minus the height `context` points at (a `const double*`).
double ComputeDistanceBelowHeight(Vec3 position, const void* context) {
  return position.z - *static_cast<const double*>(context);
}

// The density of the liquid at `centre_height`, kg/m3: water below the boundary plane, oil above it.
double ComputeLayeredDensity(double centre_height, const Layers& layers) {
  return centre_height < layers.boundary_height ? kLayeredWaterDensity : kLayeredOilDensity;
}

// Builds the scene of oil over water in an open-top box 0.4 x 0.4 x 0.8 m on `built_grid` (the open top stands for the
// closed box of the design table: the air over the oil is at atmosphere either way): the three fields of
// BuildTwoLiquidSurfaces (the plane at kLayeredBoundaryHeight, the oil to kLayeredTopHeight), FindLiquidSurface from
// the all-liquids field, then FindMaterialBoundaries from the two material fields with kBoundarySurfaceTension. The
// list it found is copied to the arrays' material_boundaries (ascending face place); every cell has the density of its
// liquid by the height of its centre; every z face place has -g dt m/s before pressure. Null when a builder or a stage
// failed.
std::unique_ptr<EquationScene>
BuildTwoLiquidScene(std::expected<grid::TestGrid, grid::GridFailure> built_grid, std::uint32_t size_level_count) {
  if (!built_grid.has_value()) {
    return nullptr;
  }
  auto fields = BuildTwoLiquidSurfaces(built_grid->grid, kLayeredBoundaryHeight, kLayeredTopHeight);
  if (!fields.has_value()) {
    return nullptr;
  }
  const contact::DomainBox box = {
      .low_corner = {.x = 0.0, .y = 0.0, .z = 0.0},
      .high_corner = {.x = kLayeredBoxSide, .y = kLayeredBoxSide, .z = kLayeredBoxHeight},
  };
  const SolidSpec solid_spec = {.distance_to_solid = DistanceToOpenTopBox, .solid_context = &box};
  std::unique_ptr<EquationScene> scene = BuildLiquidScene(
      std::move(built_grid),
      std::expected<SurfaceArrays, grid::GridFailure>(std::move(fields->all_liquids)),
      solid_spec,
      size_level_count
  );
  if (scene == nullptr) {
    return nullptr;
  }
  const grid::StaggeredGrid& staggered_grid = scene->test_grid.grid;
  const MaterialBoundaryInputs boundary_inputs = {
      .grid = &staggered_grid,
      .blocks = staggered_grid.all_blocks(),
      .geometry = scene->geometry,
      .low_material = fields->low_material.distances(),
      .high_material = fields->high_material.distances(),
      .surface_tension = kBoundarySurfaceTension,
  };
  const std::expected<std::span<const MaterialBoundary>, PressureFailure> boundaries =
      FindMaterialBoundaries(boundary_inputs, *scene->held.buffers);
  if (!boundaries.has_value()) {
    return nullptr;
  }
  for (const MaterialBoundary& boundary : *boundaries) {
    scene->arrays.material_boundaries.push_back(boundary);
  }
  WriteVelocityBeforePressure(*scene, Axis::kZ, -kEquationGravity * kGasScenesStepDuration);
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  for (std::size_t place = 0; place < ComputeCellPlaceCount(*scene); ++place) {
    const double centre_height =
        grid::ComputeCellCenter(tables, grid::CellPlaceIndex{static_cast<std::uint32_t>(place)}).z;
    scene->arrays.mixture_density.data()[place] = ComputeLayeredDensity(centre_height, kFormulaLayers);
  }
  return scene;
}

}  // namespace

// Builds the scene of oil over water from particles in the open-top box on `built_grid`, through the public path:
// BuildLayeredCellEighthParticles with a split at kParticleSplitHeight (water below it, oil from there up, cells to
// kLayeredTopHeight), ComputeDistanceToSurface for all liquids and then for each material (surface_tension_max
// kBoundarySurfaceTension, so the curvature points exist), FindLiquidSurface from the all-liquids field, then
// FindMaterialBoundaries from the two material fields. The boundary list goes to the arrays as BuildTwoLiquidScene does
// it; every cell has the density of its liquid by the height of its centre; every z face place has -g dt m/s before
// pressure.
//
// The calls are made in the step's order, all liquids, water, oil, and nothing is copied: each field keeps its own
// buffers, curvature records included, so all three SurfaceDistances are live when FindLiquidSurface reads the
// all-liquids one and FindMaterialBoundaries the other two. Null when a builder or a stage failed.
std::unique_ptr<EquationScene> BuildTwoLiquidParticleScene(
    std::expected<grid::TestGrid, grid::GridFailure> built_grid,
    std::uint32_t size_level_count
) {
  const contact::DomainBox box = {
      .low_corner = {.x = 0.0, .y = 0.0, .z = 0.0},
      .high_corner = {.x = kLayeredBoxSide, .y = kLayeredBoxSide, .z = kLayeredBoxHeight},
  };
  const SolidSpec solid_spec = {.distance_to_solid = DistanceToOpenTopBox, .solid_context = &box};
  std::unique_ptr<EquationScene> scene = BuildSceneShell(std::move(built_grid), solid_spec, size_level_count);
  if (scene == nullptr) {
    return nullptr;
  }
  const grid::StaggeredGrid& staggered_grid = scene->test_grid.grid;
  const std::vector<particles::MaterialParticlesSettings> materials = {
      {.material_id = 1, .ingredient_count = 1},
      {.material_id = 2, .ingredient_count = 1},
  };
  const MaterialSplit split = {.upper_from_height = kParticleSplitHeight, .upper_density = kLayeredOilDensity};
  auto eighths = BuildLayeredCellEighthParticles(staggered_grid, kLayeredTopHeight, materials, split);
  if (!eighths.has_value()) {
    return nullptr;
  }
  const std::array<std::uint8_t, 2> both_counted = {1, 1};
  const auto compute_field = [&](std::uint32_t material_index) {
    const SurfaceDistanceInputs inputs = {
        .grid = &staggered_grid,
        .blocks = staggered_grid.all_blocks(),
        .particles_try = &eighths->particles_try,
        .material_is_counted = both_counted,
        .material_index = material_index,
        .particle_radius_in_cell_widths = 0.5,
        .surface_tension_max = kBoundarySurfaceTension,
    };
    return ComputeDistanceToSurface(inputs, *scene->held.buffers);
  };
  const std::expected<SurfaceDistances, PressureFailure> all_liquids = compute_field(kAllLiquidMaterials);
  const std::expected<SurfaceDistances, PressureFailure> water = compute_field(0);
  const std::expected<SurfaceDistances, PressureFailure> oil = compute_field(1);
  if (!all_liquids.has_value() || !water.has_value() || !oil.has_value()) {
    return nullptr;
  }
  if (!FindSceneGeometry(*scene, *all_liquids)) {
    return nullptr;
  }
  const MaterialBoundaryInputs boundary_inputs = {
      .grid = &staggered_grid,
      .blocks = staggered_grid.all_blocks(),
      .geometry = scene->geometry,
      .low_material = *water,
      .high_material = *oil,
      .surface_tension = kBoundarySurfaceTension,
  };
  const std::expected<std::span<const MaterialBoundary>, PressureFailure> boundaries =
      FindMaterialBoundaries(boundary_inputs, *scene->held.buffers);
  if (!boundaries.has_value()) {
    return nullptr;
  }
  for (const MaterialBoundary& boundary : *boundaries) {
    scene->arrays.material_boundaries.push_back(boundary);
  }
  WriteVelocityBeforePressure(*scene, Axis::kZ, -kEquationGravity * kGasScenesStepDuration);
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  for (std::size_t place = 0; place < ComputeCellPlaceCount(*scene); ++place) {
    const double centre_height =
        grid::ComputeCellCenter(tables, grid::CellPlaceIndex{static_cast<std::uint32_t>(place)}).z;
    scene->arrays.mixture_density.data()[place] =
        centre_height < kParticleSplitHeight ? kLayeredWaterDensity : kLayeredOilDensity;
  }
  return scene;
}

// The scene of the closed box 0.4 x 0.4 x 0.6 m of cells of 0.1 m with water to kGasWaterSurfaceHeight, at rest but for
// gravity: every z face place has -g dt m/s before pressure. The cells above the water are air cells. Null when a
// builder failed.
std::unique_ptr<EquationScene> BuildGasBoxScene() {
  const contact::DomainBox box = {
      .low_corner = {.x = 0.0, .y = 0.0, .z = 0.0},
      .high_corner = {.x = kGasBoxSide, .y = kGasBoxSide, .z = kGasBoxHeight},
  };
  auto built_grid = BuildBoxGrid(RunOn::kCpu, box.low_corner, kGasCellWidth, {.x = 4, .y = 4, .z = 6});
  if (!built_grid.has_value()) {
    return nullptr;
  }
  double surface_height = kGasWaterSurfaceHeight;
  auto surface = BuildSurfaceFromFunction(built_grid->grid, ComputeDistanceBelowHeight, &surface_height, 0.0);
  const SolidSpec solid_spec = {.distance_to_solid = ComputeDistanceToClosedBox, .solid_context = &box};
  std::unique_ptr<EquationScene> scene = BuildLiquidScene(std::move(built_grid), std::move(surface), solid_spec, 1);
  if (scene == nullptr) {
    return nullptr;
  }
  WriteVelocityBeforePressure(*scene, Axis::kZ, -kEquationGravity * kGasScenesStepDuration);
  return scene;
}

// Builds the gas arrays of the gas box: holds_tracked_gas is 1 in every active cell that holds air (air_volume above 0
// in the snapshot), and 0 in every other cell place. pressure_above_atmosphere is `pressure` Pa in those cells and
// kUnreadGasPressure in every other, which the pressure stages must not read. Empty when a builder failed.
std::optional<GasArrays> BuildGasArrays(const EquationScene& scene, double pressure) {
  const grid::StaggeredGrid& staggered_grid = scene.test_grid.grid;
  auto gas_pressure = BuildHeldCellValues<double>(staggered_grid, kUnreadGasPressure);
  auto holds_gas = BuildHeldCellValues<std::uint8_t>(staggered_grid, std::uint8_t{0});
  if (!gas_pressure.has_value() || !holds_gas.has_value()) {
    return std::nullopt;
  }
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  for (std::size_t place = 0; place < ComputeCellPlaceCount(scene); ++place) {
    const bool is_active = tables.cell_states[place] == grid::CellState::kActive;
    if (is_active && scene.geometry.cells->data()[place].air_volume > 0.0) {
      gas_pressure->values.data()[place] = pressure;
      holds_gas->values.data()[place] = 1;
    }
  }
  return GasArrays{.pressure_above_atmosphere = std::move(*gas_pressure), .holds_tracked_gas = std::move(*holds_gas)};
}

// The pressure of the layered liquids at rest at `height` m, Pa: g times the oil above the height plus the water above
// it, from the top surface at layers.top_height (no air pressure).
double ComputeLayeredPressure(double height, const Layers& layers) {
  const double oil_depth = layers.top_height - std::max(height, layers.boundary_height);
  const double water_depth = std::max(layers.boundary_height - height, 0.0);
  return kEquationGravity * ((kLayeredOilDensity * oil_depth) + (kLayeredWaterDensity * water_depth));
}

std::unique_ptr<EquationScene> BuildLayeredBoxScene() {
  return BuildTwoLiquidScene(BuildLayeredBoxGrid(RunOn::kCpu), 1);
}

std::unique_ptr<EquationScene> BuildLayeredTwoSizeLevelScene() {
  return BuildTwoLiquidScene(BuildLayeredTwoSizeLevelGrid(RunOn::kCpu), 2);
}

// The layers that the particle field of the scenes below gives, from the field, not from the split height. Particles
// sit at a quarter width from the centre of their cell, with radius half a width, so the distance field at a cell
// centre is (distance to the nearest particle) - radius. Of the water's field and the oil's field, which mirror each
// other about z = kParticleSplitHeight, the boundary distance (water - oil) / 2 is 0 at the split, and the two cell
// centres 0.025 m below and above it have it equal and opposite: low_share 0.5. The top surface lies where the
// all-liquids field crosses 0 between the centre of the highest cell of particles (its value -(1/2 - sqrt(3)/4) w for
// a cell width w, the nearest particle being sqrt(3) w / 4 away) and the centre of the air cell above it (its value
// sqrt((3/4)^2 + 2 (1/4)^2) w - w/2, the nearest particle being 3/4 w up and 1/4 w to the side in x and y), one width
// apart: linear between the two, which is 0.169 of a width above the centre of the highest cell. `top_cell_width` is
// that cell's width, m: 0.05 m on the grid of one size level, 0.1 m on the grid of two (the oil's top cells are big).
Layers BuildParticleLayers(double top_cell_width) {
  const double value_in_cell = (0.5 - (std::numbers::sqrt3 / 4.0));  // In widths, the field's value is minus this.
  const double value_in_air_cell = std::sqrt((0.75 * 0.75) + (2.0 * 0.25 * 0.25)) - 0.5;  // In widths.
  const double crossing_in_widths = value_in_cell / (value_in_cell + value_in_air_cell);
  const double top_cell_centre = kLayeredTopHeight - (top_cell_width / 2.0);  // m.
  return {
      .boundary_height = kParticleSplitHeight,
      .top_height = top_cell_centre + (crossing_in_widths * top_cell_width),
      .low_share = 0.5,
  };
}

}  // namespace fluidity::pressure
