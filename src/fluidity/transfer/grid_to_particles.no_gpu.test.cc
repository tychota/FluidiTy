// Needs a build with GPU code on a machine without a usable GPU: label no_gpu. Runs in the CUDA container only.

#include "fluidity/transfer/grid_to_particles.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <expected>
#include <vector>

#include "fluidity/transfer/grid_at_particle.h"
#include "fluidity/transfer/testing/grid_to_particles_cases.h"
#include "fluidity/transfer/transfer_error.h"

namespace fluidity::transfer {
namespace {

// A machine without a GPU holds no GPU array, so GridToParticles is never handed one: the twin of a scene on the GPU
// fails to build with kRunOnCallFailed, before the stage is reached, and the same scene on the CPU runs the stage
// without the GPU. The processor check of the stage itself (every array on the processor of the grid, and the processor
// able to run) cannot be reached with a GPU array here, so the GPU half is compiled, not run.
TEST(GridToParticles, GpuWithoutAGpu_IsRunOnCallFailed) {
  const std::vector<StageCase> cases = BuildStageCases();
  ASSERT_FALSE(cases.empty());
  auto cpu_scene = BuildStageSceneOnCpu(cases.front());
  ASSERT_TRUE(cpu_scene.has_value());
  const auto gpu_scene = BuildStageSceneOnGpu(*cpu_scene);
  ASSERT_FALSE(gpu_scene.has_value());
  EXPECT_EQ(gpu_scene.error().error, TransferError::kRunOnCallFailed);

  const auto result = ApplyGridToParticlesToStageScene(*cpu_scene, cpu_scene->test_grid->grid.all_blocks());
  ASSERT_TRUE(result.has_value());
  EXPECT_EQ(result->particle_count_by_reason[static_cast<std::size_t>(GridOnlyReason::kNone)], 1U);
}

}  // namespace
}  // namespace fluidity::transfer
