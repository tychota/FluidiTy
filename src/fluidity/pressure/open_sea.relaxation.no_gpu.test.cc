// Needs a build with GPU code on a machine without a usable GPU: label no_gpu. Runs in the CUDA container only.

#include "fluidity/pressure/open_sea.h"

#include <gtest/gtest.h>

#include <expected>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/testing/open_sea_relaxation_scenes.h"

namespace fluidity::pressure {
namespace {

// A machine without a GPU holds no GPU array, so the relaxation is never handed one: the scene of a GPU fails to build
// with kRunOnCallFailed, before ApplyOpenSeaRelaxation is reached, and the same scene on the CPU runs the relaxation
// without the GPU. The processor check of the relaxation itself (the velocity on the processor of the grid, and the
// processor able to run) cannot be reached with a GPU array here, so the GPU half is compiled, not run.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ApplyOpenSeaRelaxation, GpuWithoutAGpu_IsRunOnCallFailed) {
  const std::vector<RelaxationCase> cases = BuildRelaxationCases();
  ASSERT_FALSE(cases.empty());
  const std::expected<RelaxationScene, PressureFailure> gpu_scene = BuildRelaxationScene(RunOn::kGpu, cases.front());
  ASSERT_FALSE(gpu_scene.has_value());
  EXPECT_EQ(gpu_scene.error().error, PressureError::kRunOnCallFailed);

  std::expected<RelaxationScene, PressureFailure> cpu_scene = BuildRelaxationScene(RunOn::kCpu, cases.front());
  ASSERT_TRUE(cpu_scene.has_value());
  const std::expected<void, PressureFailure> relaxed = ApplyOpenSeaRelaxation(
      cpu_scene->open_sea,
      cpu_scene->test_grid.grid,
      cpu_scene->blocks,
      cpu_scene->step_end_time,
      cpu_scene->step_duration,
      cpu_scene->velocity
  );
  EXPECT_TRUE(relaxed.has_value());
}

}  // namespace
}  // namespace fluidity::pressure
