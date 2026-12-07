// Needs a build with GPU code on a machine without a usable GPU: label no_gpu. Runs in the CUDA container only.

#include "fluidity/pressure/pressure_ladder.h"

#include <gtest/gtest.h>

#include <expected>
#include <memory>

#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/pressure/testing/ladder_scenes.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

bool ComputeIsAllLiquid(grid::CellId /*cell*/, Vec3 /*centre*/) {
  return true;
}

// A machine without a GPU holds no GPU array, so neither function of the ladder is ever handed GPU buffers: the grid
// and the buffers on the GPU fail to build with kRunOnCallFailed, before either call is reached, and the same scene on
// the CPU builds its ladder and applies a pass in a build with GPU code (the GPU branch of both functions is compiled,
// not run). The processor check of each call itself (kRunOnCallFailed for buffers or arrays that are not on one
// processor) cannot be reached with GPU buffers here.
TEST(PressureLadder, GpuWithoutAGpu_IsRunOnCallFailed) {
  const std::expected<grid::TestGrid, grid::GridFailure> gpu_grid =
      BuildBoxGrid(RunOn::kGpu, {}, 0.1, {.x = 4, .y = 4, .z = 4});
  ASSERT_FALSE(gpu_grid.has_value());
  EXPECT_EQ(gpu_grid.error().error, grid::GridError::kRunOnCallFailed);

  const BufferSizes sizes = BuildLadderBufferSizes(1, 0);
  const std::expected<PressureBuffersHeld, PressureFailure> gpu_buffers = BuildHeldPressureBuffers(sizes, RunOn::kGpu);
  ASSERT_FALSE(gpu_buffers.has_value());
  EXPECT_EQ(gpu_buffers.error().error, PressureError::kRunOnCallFailed);

  const std::expected<grid::TestGrid, grid::GridFailure> cpu_grid =
      BuildBoxGrid(RunOn::kCpu, {}, 0.1, {.x = 4, .y = 4, .z = 4});
  ASSERT_TRUE(cpu_grid.has_value());
  const std::unique_ptr<LadderScene> scene = BuildLadderScene(cpu_grid->grid, sizes, ComputeIsAllLiquid);
  ASSERT_NE(scene, nullptr);
  const std::expected<PressureEquations, PressureFailure> equations =
      BuildPressureEquations(scene->inputs(), *scene->held.buffers);
  ASSERT_TRUE(equations.has_value());
  const std::expected<int, PressureFailure> rung_count = BuildPressureLadder(*equations, nullptr, *scene->held.buffers);
  ASSERT_TRUE(rung_count.has_value());
  EXPECT_EQ(*rung_count, 2);

  auto volume_error = BuildHeldCellValues<double>(cpu_grid->grid, 1e-6);
  auto pressure_change = BuildHeldCellValues<double>(cpu_grid->grid, 0.0);
  ASSERT_TRUE(volume_error.has_value() && pressure_change.has_value());
  const std::expected<void, PressureFailure> applied =
      ApplyPressureLadder(*equations, volume_error->values, pressure_change->values, *scene->held.buffers);
  EXPECT_TRUE(applied.has_value());
}

}  // namespace
}  // namespace fluidity::pressure
