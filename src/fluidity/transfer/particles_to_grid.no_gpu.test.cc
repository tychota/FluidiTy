// Needs a build with GPU code on a machine without a usable GPU: label no_gpu. Runs in the CUDA container only.

#include "fluidity/transfer/particles_to_grid.h"

#include <gtest/gtest.h>

#include <expected>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/transfer/testing/transfer_scenes.h"
#include "fluidity/transfer/transfer_error.h"

namespace fluidity::transfer {
namespace {

// A machine without a GPU holds no GPU array, so ParticlesToGrid is never handed one: the scene of a GPU fails to build
// with kRunOnCallFailed, before the stage is reached, and the same scene on the CPU runs the stage without the GPU. The
// processor check of the stage itself (every array on the processor of the grid, and the processor able to run) cannot
// be reached with a GPU array here, so the GPU half is compiled, not run.
TEST(ParticlesToGrid, GpuWithoutAGpu_IsRunOnCallFailed) {
  const std::vector<ParticlesToGridCase> cases = BuildParticlesToGridCases();
  ASSERT_FALSE(cases.empty());
  const auto gpu_scene = BuildParticlesToGridScene(RunOn::kGpu, cases.front());
  ASSERT_FALSE(gpu_scene.has_value());
  EXPECT_EQ(gpu_scene.error().error, TransferError::kRunOnCallFailed);

  auto cpu_scene = BuildParticlesToGridScene(RunOn::kCpu, cases.front());
  ASSERT_TRUE(cpu_scene.has_value());
  const auto result = ApplyParticlesToGridToScene(*cpu_scene, cpu_scene->test_grid->grid.all_blocks());
  ASSERT_TRUE(result.has_value());
  EXPECT_GT(result->face_count_from_particles, 0U);
}

}  // namespace
}  // namespace fluidity::transfer
