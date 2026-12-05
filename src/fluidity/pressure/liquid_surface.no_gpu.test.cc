// Needs a build with GPU code on a machine without a usable GPU: label no_gpu. Runs in the CUDA container only.

#include "fluidity/pressure/liquid_surface.h"

#include <gtest/gtest.h>

#include <expected>
#include <memory>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/testing/liquid_surface_scenes.h"

namespace fluidity::pressure {
namespace {

// A machine without a GPU holds no GPU array, so FindLiquidSurface is never handed one: the scene of a GPU fails to
// build with kRunOnCallFailed, before the call is reached, and the same scene on the CPU runs the call without the GPU.
// The processor check of the call itself (the grid, the buffers and the arrays on one processor, and that processor
// able to run) cannot be reached with a GPU array here, so the GPU half is compiled, not run; the check on its own is
// tested with the processors named (CheckCallIsOnOneProcessor).
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(FindLiquidSurface, GpuWithoutAGpu_IsRunOnCallFailed) {
  const std::vector<SurfaceCase> cases = BuildSurfaceCases();
  ASSERT_FALSE(cases.empty());
  const std::expected<std::unique_ptr<SurfaceScene>, PressureFailure> gpu_scene =
      BuildSurfaceScene(RunOn::kGpu, cases.front());
  ASSERT_FALSE(gpu_scene.has_value());
  EXPECT_EQ(gpu_scene.error().error, PressureError::kRunOnCallFailed);

  const std::expected<void, PressureFailure> gpu_check =
      CheckCallIsOnOneProcessor(RunOn::kGpu, RunOn::kGpu, RunOn::kGpu);
  ASSERT_FALSE(gpu_check.has_value());
  EXPECT_EQ(gpu_check.error().error, PressureError::kRunOnCallFailed);

  std::expected<std::unique_ptr<SurfaceScene>, PressureFailure> cpu_scene =
      BuildSurfaceScene(RunOn::kCpu, cases.front());
  ASSERT_TRUE(cpu_scene.has_value());
  const std::expected<GeometrySnapshot, PressureFailure> snapshot =
      FindLiquidSurface(BuildSurfaceInputs(**cpu_scene), *(*cpu_scene)->held.buffers);
  EXPECT_TRUE(snapshot.has_value());
}

}  // namespace
}  // namespace fluidity::pressure
