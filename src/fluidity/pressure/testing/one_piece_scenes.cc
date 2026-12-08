#include "fluidity/pressure/testing/one_piece_scenes.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <utility>

#include "fluidity/base/axis.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/liquid_surface.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/testing/distance_to_surface_scenes.h"
#include "fluidity/pressure/testing/drop_scenes.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

constexpr double kColumnSide = 0.4;  // m, the box's two horizontal extents.
constexpr double kColumnHeight = 0.6;  // m, the box's height; the liquid fills it only up to the surface height.
constexpr double kBathLength = 0.8;  // m, the bath's extent along x.
constexpr double kBathBoxHeight = 0.4;  // m, the box's height; the liquid fills it only up to kBathDepth.
constexpr double kPlaneX = 0.05;  // m, the driven plane's position; the solid lies below it in x.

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

// The distance to the liquid's surface, m: z minus the height that `context` points at (a `const double*`).
double ComputeDistanceBelowHeight(Vec3 position, const void* context) {
  return position.z - *static_cast<const double*>(context);
}

// The distance to the solid of the bath, m: the open-top box's sides and the driven plane x = kPlaneX, the solid below
// it.
double ComputeDistanceToBathSolid(Vec3 position, const void* context) {
  return std::min(DistanceToOpenTopBox(position, context), position.x - kPlaneX);
}

// The normal velocity of the bath's solid, m/s along +axis: the plane's on an x face place at or below the plane (the
// plane stands in for the domain's side_left), 0 on every other face place.
double ComputeBathSolidVelocity(Vec3 face_position, Axis axis, const void* /*context*/) {
  return axis == Axis::kX && face_position.x <= kPlaneX ? kPlaneSpeed : 0.0;
}

}  // namespace

std::unique_ptr<EquationScene> BuildColumnScene(ColumnLayout layout, double surface_height) {
  const contact::DomainBox box = {
      .low_corner = {.x = 0.0, .y = 0.0, .z = 0.0},
      .high_corner = {.x = kColumnSide, .y = kColumnSide, .z = kColumnHeight},
  };
  const contact::DomainBox small_cells = {
      .low_corner = {.x = 0.0, .y = 0.0, .z = 0.4},
      .high_corner = {.x = kColumnSide, .y = kColumnSide, .z = kColumnHeight},
  };
  const Vec3 origin = {.x = 0.0, .y = 0.0, .z = 0.0};
  auto built_grid = layout == ColumnLayout::kUniform
      ? BuildBoxGrid(RunOn::kCpu, origin, kColumnCellWidth, {.x = 4, .y = 4, .z = 6})
      : BuildTwoLevelGrid(RunOn::kCpu, origin, kColumnCellWidth, {.x = 2, .y = 2, .z = 3}, small_cells);
  const SceneSpec spec = {
      .distance_to_surface = ComputeDistanceBelowHeight,
      .surface_context = &surface_height,
      .surface_tension_max = 0.0,
      .distance_to_solid = DistanceToOpenTopBox,
      .solid_normal_velocity = nullptr,
      .solid_context = &box,
      .step_duration = kOnePieceStepDuration,
      .size_level_count = layout == ColumnLayout::kUniform ? 1U : 2U,
  };
  std::unique_ptr<EquationScene> scene = BuildLiquidScene(std::move(built_grid), spec);
  if (scene == nullptr) {
    return nullptr;
  }
  WriteVelocityBeforePressure(*scene, Axis::kZ, -kEquationGravity * kOnePieceStepDuration);
  return scene;
}

std::unique_ptr<EquationScene> BuildDrivenSolidScene() {
  const contact::DomainBox box = {
      .low_corner = {.x = 0.0, .y = 0.0, .z = 0.0},
      .high_corner = {.x = kBathLength, .y = kBathWidth, .z = kBathBoxHeight},
  };
  const double surface_height = kBathDepth;
  const SceneSpec spec = {
      .distance_to_surface = ComputeDistanceBelowHeight,
      .surface_context = &surface_height,
      .surface_tension_max = 0.0,
      .distance_to_solid = ComputeDistanceToBathSolid,
      .solid_normal_velocity = ComputeBathSolidVelocity,
      .solid_context = &box,
      .step_duration = kOnePieceStepDuration,
      .size_level_count = 1,
  };
  return BuildLiquidScene(
      BuildBoxGrid(RunOn::kCpu, {.x = 0.0, .y = 0.0, .z = 0.0}, kColumnCellWidth, {.x = 8, .y = 4, .z = 4}),
      spec
  );
}

std::unique_ptr<EquationScene> BuildDropFromParticlesScene(std::int32_t radius_in_cells, const EighthJitter& jitter) {
  const DropShape drop = BuildDropShape(radius_in_cells);
  const std::int32_t cell_count = ComputeDropCellCount(radius_in_cells);
  const grid::CellCoord cell_counts = {.x = cell_count, .y = cell_count, .z = cell_count};
  const DistanceCase distance_case = {
      .name = "DropFromParticles",
      .grid_kind = DistanceGridKind::kBox,
      .box_cell_width = kDropCellWidth,
      .box_cell_counts = cell_counts,
      .material_is_counted = {1, 1},
      .material_index = kAllLiquidMaterials,
      .surface_tension_max = kDropSurfaceTension,
      .drops = {drop},
      .particle_jitter = jitter,
  };
  const std::expected<std::unique_ptr<DistanceScene>, PressureFailure> particles_scene =
      BuildDistanceScene(RunOn::kCpu, distance_case);
  if (!particles_scene.has_value()) {
    return nullptr;
  }
  const DistanceScene& built_particles = **particles_scene;
  const std::expected<SurfaceDistances, PressureFailure> distances =
      ComputeDistanceToSurface(BuildDistanceInputs(built_particles), *built_particles.held.buffers);
  if (!distances.has_value()) {
    return nullptr;
  }
  const std::expected<DistanceFieldsOnCpu, PressureFailure> measured =
      ReadDistanceFields(*distances, *built_particles.held.buffers);
  if (!measured.has_value()) {
    return nullptr;
  }
  const SceneSpec spec = {
      .distance_to_surface = ComputeDistanceToDropSurface,
      .surface_context = &drop,
      .surface_tension_max = kDropSurfaceTension,
      .distance_to_solid = ComputeDistanceToAbsentSolid,
      .solid_normal_velocity = nullptr,
      .solid_context = nullptr,
      .step_duration = kDropStepDuration,
      .size_level_count = 1,
      .measured_distances = &*measured,
  };
  std::unique_ptr<EquationScene> scene =
      BuildLiquidScene(BuildBoxGrid(RunOn::kCpu, {.x = 0.0, .y = 0.0, .z = 0.0}, kDropCellWidth, cell_counts), spec);
  if (scene == nullptr) {
    return nullptr;
  }
  scene->arrays.surface_tension_with_air = kDropSurfaceTension;
  return scene;
}

}  // namespace fluidity::pressure
