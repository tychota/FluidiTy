// Needs a build with GPU code on a machine without a usable GPU: label no_gpu. Runs in the CUDA container only.

#include <gtest/gtest.h>

#include <expected>
#include <memory>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/pressure/liquid_surface.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/testing/volume_correction_scenes.h"

namespace fluidity::pressure {
namespace {

// A machine without a GPU holds no GPU array, so ComputeVolumeCorrectionRate is never handed one: the twin of a scene
// on the GPU fails to build with kRunOnCallFailed, before the call is reached, and the same scene on the CPU runs the
// call without the GPU. The processor check of the call itself (the grid, the buffers and the arrays on one processor,
// and that processor able to run) cannot be reached with a GPU array here, so the GPU half is compiled, not run; the
// check on its own is tested with the processors named (CheckCallIsOnOneProcessor).
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ComputeVolumeCorrectionRate, GpuWithoutAGpu_IsRunOnCallFailed) {
  const std::vector<VolumeCase> cases = BuildVolumeCases();
  ASSERT_FALSE(cases.empty());
  const std::unique_ptr<VolumeScene> cpu_scene = BuildVolumeScene(cases.front());
  ASSERT_NE(cpu_scene, nullptr);

  const std::expected<std::unique_ptr<VolumeGpuScene>, PressureFailure> gpu_scene = BuildVolumeGpuScene(*cpu_scene);
  ASSERT_FALSE(gpu_scene.has_value());
  EXPECT_EQ(gpu_scene.error().error, PressureError::kRunOnCallFailed);

  const std::expected<void, PressureFailure> gpu_check =
      CheckCallIsOnOneProcessor(RunOn::kGpu, RunOn::kGpu, RunOn::kGpu);
  ASSERT_FALSE(gpu_check.has_value());
  EXPECT_EQ(gpu_check.error().error, PressureError::kRunOnCallFailed);

  EXPECT_TRUE(ComputeVolumeRatesInScene(*cpu_scene).has_value());
}

}  // namespace
}  // namespace fluidity::pressure
