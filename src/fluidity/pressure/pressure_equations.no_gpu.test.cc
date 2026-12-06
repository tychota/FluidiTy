// Needs a build with GPU code on a machine without a usable GPU: label no_gpu. Runs in the CUDA container only.

#include "fluidity/pressure/pressure_equations.h"

#include <gtest/gtest.h>

#include <expected>
#include <memory>

#include "fluidity/base/run_on.h"
#include "fluidity/pressure/liquid_surface.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

// A machine without a GPU holds no GPU array, so BuildPressureEquations is never handed one: the scenes of a GPU fail
// to build with kRunOnCallFailed before the call is reached, and the same scenes on the CPU build their equations
// without the GPU. The scenes build on the CPU only: the GPU test copies a scene to the GPU (tests/pressure/
// pressure_equations_on_gpu.test.cc). The processor check of the call itself (the grid, the buffers and the arrays on
// one processor, and that processor able to run) cannot be reached with a GPU array here, so the GPU half is compiled,
// not run; the check on its own is tested with the processors named (CheckCallIsOnOneProcessor).
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(BuildPressureEquations, GpuWithoutAGpu_IsRunOnCallFailed) {
  const std::expected<std::unique_ptr<EquationScene>, PressureFailure> gpu_column =
      BuildHydrostaticColumn(RunOn::kGpu, 4);
  ASSERT_FALSE(gpu_column.has_value());
  EXPECT_EQ(gpu_column.error().error, PressureError::kRunOnCallFailed);
  const std::expected<std::unique_ptr<EquationScene>, PressureFailure> gpu_scene =
      BuildMixedSizeScene(RunOn::kGpu, {.x = 4, .y = 4, .z = 4}, 0.0);
  ASSERT_FALSE(gpu_scene.has_value());
  EXPECT_EQ(gpu_scene.error().error, PressureError::kRunOnCallFailed);

  const std::expected<void, PressureFailure> gpu_check =
      CheckCallIsOnOneProcessor(RunOn::kGpu, RunOn::kGpu, RunOn::kGpu);
  ASSERT_FALSE(gpu_check.has_value());
  EXPECT_EQ(gpu_check.error().error, PressureError::kRunOnCallFailed);

  const std::expected<std::unique_ptr<EquationScene>, PressureFailure> cpu_scene =
      BuildMixedSizeScene(RunOn::kCpu, {.x = 4, .y = 4, .z = 4}, 0.0);
  ASSERT_TRUE(cpu_scene.has_value());
  const std::expected<PressureEquations, PressureFailure> built =
      BuildPressureEquations((*cpu_scene)->inputs(), *(*cpu_scene)->held.buffers);
  ASSERT_TRUE(built.has_value());
  EXPECT_GT(built->equation_count, 0U);
}

}  // namespace
}  // namespace fluidity::pressure
