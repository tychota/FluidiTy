#include "fluidity/pressure/testing/snow_layer_scene.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <utility>

#include "fluidity/base/axis.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

// z - H: negative in the water.
double ComputeDistanceBelowWaterTop(Vec3 position, const void* context) {
  return position.z - static_cast<const SnowLayerGeometry*>(context)->water_top_height;
}

// The domain sides and floor, and the snow layer as the half space below its top: negative inside the layer.
double ComputeDistanceToWallsAndSnow(Vec3 position, const void* context) {
  const SnowLayerGeometry& layout = *static_cast<const SnowLayerGeometry*>(context);
  return std::min(DistanceToOpenTopBox(position, &layout.box), position.z - layout.snow_top_height);
}

// The velocity of the snow's top faces: `snow_velocity` on the Z faces of the layer's top plane inside the domain
// sides.
double ComputeSnowTopVelocity(Vec3 face_position, Axis axis, const void* context) {
  const SnowLayerGeometry& layout = *static_cast<const SnowLayerGeometry*>(context);
  const bool is_snow_top_face = axis == Axis::kZ && std::abs(face_position.z - layout.snow_top_height) < 1e-9
      && face_position.x > layout.box.low_corner.x && face_position.x < layout.box.high_corner.x
      && face_position.y > layout.box.low_corner.y && face_position.y < layout.box.high_corner.y;
  return is_snow_top_face ? layout.snow_velocity : 0.0;
}

}  // namespace

SnowLayerGeometry BuildSnowLayerGeometry(double snow_velocity, const SnowLayerGrid& grid) {
  const double width = grid.cell_count.x * grid.cell_width;
  return {
      .box =
          {
              .low_corner = {.x = 0.0, .y = 0.0, .z = 0.0},
              .high_corner = {.x = width, .y = width, .z = grid.cell_count.z * grid.cell_width},
          },
      .snow_top_height = kSnowTopHeight,
      .water_top_height = kWaterTopHeight,
      .snow_velocity = snow_velocity,
  };
}

std::unique_ptr<EquationScene>
BuildSnowLayerScene(const SnowLayerGeometry& layout, const SnowLayerGrid& grid, std::uint32_t max_loaded_blocks) {
  auto test_grid = BuildBoxGrid(RunOn::kCpu, {.x = 0.0, .y = 0.0, .z = 0.0}, grid.cell_width, grid.cell_count);
  EXPECT_TRUE(test_grid.has_value());
  if (!test_grid.has_value()) {
    return nullptr;
  }
  auto scene = BuildEquationSceneFromFunctions(
      std::move(*test_grid),
      {
          .distance_to_surface = ComputeDistanceBelowWaterTop,
          .surface_context = &layout,
          .distance_to_solid = ComputeDistanceToWallsAndSnow,
          .solid_normal_velocity = ComputeSnowTopVelocity,
          .solid_context = &layout,
      },
      {
          .max_blocking_material_faces = static_cast<std::uint32_t>(grid.cell_count.x * grid.cell_count.y),
          .max_loaded_blocks = max_loaded_blocks,
      }
  );
  EXPECT_TRUE(scene.has_value());
  return scene.has_value() ? std::move(*scene) : nullptr;
}

}  // namespace fluidity::pressure
