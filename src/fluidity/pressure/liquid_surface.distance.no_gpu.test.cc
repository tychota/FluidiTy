// Needs a build with GPU code on a machine without a usable GPU: label no_gpu. Runs in the CUDA container only.

#include "fluidity/pressure/liquid_surface.h"

#include <gtest/gtest.h>

#include <expected>
#include <memory>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/testing/distance_to_surface_scenes.h"

namespace fluidity::pressure {
namespace {

// A machine without a GPU holds no GPU array, so the distance is never handed one: the scene of a GPU fails to build
// with kRunOnCallFailed, before ComputeDistanceToSurface is reached, and the same scene on the CPU runs the call
// without the GPU. The processor check of the call itself (the grid, the buffers and the particles on one processor,
// and that processor able to run) cannot be reached with a GPU array here, so the GPU half is compiled, not run; the
// check on its own is tested with the processors named (CheckCallIsOnOneProcessor).
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ComputeDistanceToSurface, GpuWithoutAGpu_IsRunOnCallFailed) {
  const std::vector<DistanceCase> cases = BuildDistanceCases();
  ASSERT_FALSE(cases.empty());
  const std::expected<std::unique_ptr<DistanceScene>, PressureFailure> gpu_scene =
      BuildDistanceScene(RunOn::kGpu, cases.front());
  ASSERT_FALSE(gpu_scene.has_value());
  EXPECT_EQ(gpu_scene.error().error, PressureError::kRunOnCallFailed);

  const std::expected<void, PressureFailure> gpu_check =
      CheckCallIsOnOneProcessor(RunOn::kGpu, RunOn::kGpu, RunOn::kGpu);
  ASSERT_FALSE(gpu_check.has_value());
  EXPECT_EQ(gpu_check.error().error, PressureError::kRunOnCallFailed);

  std::expected<std::unique_ptr<DistanceScene>, PressureFailure> cpu_scene =
      BuildDistanceScene(RunOn::kCpu, cases.front());
  ASSERT_TRUE(cpu_scene.has_value());
  const std::expected<SurfaceDistances, PressureFailure> distances =
      ComputeDistanceToSurface(BuildDistanceInputs(**cpu_scene), *(*cpu_scene)->held.buffers);
  EXPECT_TRUE(distances.has_value());
}

}  // namespace
}  // namespace fluidity::pressure
