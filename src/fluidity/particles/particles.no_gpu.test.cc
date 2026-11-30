// Checks the behaviour of the particles on a machine without a usable GPU: label no_gpu.

#include "fluidity/particles/particles.h"

#include <gtest/gtest.h>

#include <array>
#include <expected>
#include <utility>

#include "fluidity/base/buffer.h"
#include "fluidity/base/memory_count.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/particles/adjust_particle_count.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/particles_snapshot.h"
#include "fluidity/particles/testing/particles_support.h"

namespace fluidity::particles {
namespace {

// A machine without a GPU cannot run GPU particles: the check of the processor fails before the block is looked at,
// so even a block of the CPU is not touched.
TEST(BuildParticles, OnGpuWithoutAGpu_IsRunOnCallFailed) {
  const std::array<MaterialParticlesSettings, 1> materials = {{{.material_id = 1, .max_particle_count = 10}}};
  const ParticlesSettings settings = {
      .materials = materials,
      .max_added_per_try = 1,
      .max_cell_blocks = 1,
      .run_on = RunOn::kGpu,
  };
  std::expected<RunMemory, BufferError> run_memory = BuildRunMemory(RunOn::kCpu, 4096);
  ASSERT_TRUE(run_memory.has_value());
  const std::expected<Particles, ParticlesFailure> particles = BuildParticles(settings, *run_memory);
  ASSERT_FALSE(particles.has_value());
  EXPECT_EQ(particles.error().error, ParticlesError::kRunOnCallFailed);
  EXPECT_EQ(run_memory->handed_out_bytes(), 0U);
}

// The snapshot and the grid are checked first and are right; then BuildParticles finds no GPU and the call fails before
// it takes a piece of the block.
TEST(BuildParticlesFromSnapshot, OnGpuWithoutAGpu_IsRunOnCallFailed) {
  const auto grid = BuildThreeBlockGrid({.value = 1}, RunOn::kCpu);
  ASSERT_TRUE(grid.has_value());
  const std::array<MaterialParticlesSettings, 1> materials = {{{.material_id = 1, .max_particle_count = 10}}};
  ParticlesSnapshot::Material empty_material;
  empty_material.material_id = 1;
  ParticlesSnapshot snapshot;
  snapshot.is_full = true;
  snapshot.materials.push_back(std::move(empty_material));
  const ParticlesSettings settings = {
      .materials = materials,
      .max_added_per_try = 1,
      .max_cell_blocks = kTestGridCellBlocks,
      .run_on = RunOn::kGpu,
  };
  std::expected<RunMemory, BufferError> run_memory = BuildRunMemory(RunOn::kCpu, 4096);
  ASSERT_TRUE(run_memory.has_value());
  const std::expected<Particles, ParticlesFailure> particles =
      BuildParticlesFromSnapshot(settings, snapshot, grid->grid, *run_memory);
  ASSERT_FALSE(particles.has_value());
  EXPECT_EQ(particles.error().error, ParticlesError::kRunOnCallFailed);
  EXPECT_EQ(run_memory->handed_out_bytes(), 0U);
}

// The check of the processor comes before any GPU memory is asked for, so a machine without a GPU says
// kRunOnCallFailed, not kOutOfMemory, and leaves the caller's partials as they were.
TEST(ComputeAmounts, OnGpuWithoutAGpu_IsRunOnCallFailed) {
  const ParticleFields fields = {.cell_blocks = {.first_block = 0, .block_count = 2}, .run_on = RunOn::kGpu};
  const std::expected<ParticleAmounts, ParticlesFailure> amounts = ComputeAmounts(fields);
  ASSERT_FALSE(amounts.has_value());
  EXPECT_EQ(amounts.error().error, ParticlesError::kRunOnCallFailed);

  std::array<ParticleAmounts, 2> per_block = {ParticleAmounts{.mass = 7}, ParticleAmounts{.mass = 8}};
  const std::expected<void, ParticlesFailure> result = ComputeAmountsPerBlock(fields, per_block);
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().error, ParticlesError::kRunOnCallFailed);
  EXPECT_EQ(per_block[0].mass, 7.0);
  EXPECT_EQ(per_block[1].mass, 8.0);
}

// The stack entry of the count rule asks the GPU, so a machine without one says kRunOnCallFailed.
TEST(BuildCountRuleStackEstimate, GpuWithoutAGpu_IsRunOnCallFailed) {
  const std::expected<MemoryEstimateEntry, ParticlesFailure> entry = BuildCountRuleStackEstimate(RunOn::kGpu);
  ASSERT_FALSE(entry.has_value());
  EXPECT_EQ(entry.error().error, ParticlesError::kRunOnCallFailed);
}

}  // namespace
}  // namespace fluidity::particles
