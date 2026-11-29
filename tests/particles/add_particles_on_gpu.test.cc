// Needs a CUDA GPU: label gpu. Built in the CUDA container, run only on a machine with a GPU.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/memory_count.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/testing/base_support.h"
#include "fluidity/particles/add_particles.h"
#include "fluidity/particles/particle_memory_estimate.h"
#include "fluidity/particles/particles.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/particles_try.h"
#include "fluidity/particles/testing/particles_support.h"

namespace fluidity::particles {
namespace {

constexpr std::size_t kMaxAddedPerTry = 100;
constexpr std::uint32_t kMaxCellBlocks = 64;
constexpr std::size_t kFiveParticles = 5;

// The arrays a liquid's waiting list holds, and the bytes of one particle's values in them: id 8, position 24, velocity
// 24, fitted velocity change 72, mass 8, rest volume 8, volume ratio 8, flags 1, size level 1, merge wait passes 1.
constexpr std::uint32_t kLiquidWaitingArrays = 10;
constexpr std::uint64_t kLiquidWaitingBytesPerParticle = 155;

std::array<MaterialParticlesSettings, 1> BuildLiquid() {
  return {{{.material_id = 1, .max_particle_count = 1000}}};
}

// Builds the liquid on the GPU in a run memory of exactly the estimate's bytes. The memory comes first so it outlives
// the particles.
struct GpuParticles {
  RunMemory run_memory;
  Particles particles;
};

std::expected<GpuParticles, ParticlesFailure> BuildGpuParticles() {
  const std::array<MaterialParticlesSettings, 1> materials = BuildLiquid();
  const ParticlesSettings settings = {
      .materials = materials,
      .max_added_per_try = kMaxAddedPerTry,
      .max_cell_blocks = kMaxCellBlocks,
      .run_on = RunOn::kGpu,
  };
  const std::vector<MemoryEstimateEntry> estimate = BuildParticlesMemoryEstimate(settings);
  const MemoryCounts no_counts;
  const std::size_t bytes = ComputeRunMemoryBytes(estimate, no_counts, MemoryWhere::kRunOn);
  std::expected<RunMemory, BufferError> run_memory = BuildRunMemory(RunOn::kGpu, bytes);
  if (!run_memory.has_value()) {
    return std::unexpected(ParticlesFailure{.error = ParticlesError::kOutOfMemory});
  }
  std::expected<Particles, ParticlesFailure> particles = BuildParticles(settings, *run_memory);
  if (!particles.has_value()) {
    return std::unexpected(particles.error());
  }
  return GpuParticles{.run_memory = std::move(*run_memory), .particles = std::move(*particles)};
}

TEST(AddParticles, OnGpu_CopiesCountedPerArray) {
  std::expected<GpuParticles, ParticlesFailure> gpu_particles = BuildGpuParticles();
  ASSERT_TRUE(gpu_particles.has_value());
  const std::vector<TestParticle> five = [] {
    std::vector<TestParticle> six = BuildSixOnThreeBlocks();
    six.resize(kFiveParticles);
    return six;
  }();
  const NewParticlesArrays arrays = BuildNewParticlesArrays(five);
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(gpu_particles->particles);
  ASSERT_TRUE(particles_try.has_value());
  const std::expected<AddParticlesResult, ParticlesFailure> added =
      AddParticles(*particles_try, 0, arrays.ToNewParticles(), AddReason::kFromSource);
  ASSERT_TRUE(added.has_value());
  // One slice write for each array of the waiting list, the two defaults (volume_ratio and merge_wait_passes) and the
  // ids and flags included.
  EXPECT_EQ(added->copy_count, kLiquidWaitingArrays);
  EXPECT_EQ(added->bytes_copied, kFiveParticles * kLiquidWaitingBytesPerParticle);
  const std::array<std::uint64_t, 2> result = {added->copy_count, added->bytes_copied};
  WriteResultDigest("AddParticles on the GPU, five liquid particles", std::span<const std::uint64_t>(result));
}

TEST(AddParticles, OnGpu_SameIdsAndAmountsAsCpu) {
  std::expected<GpuParticles, ParticlesFailure> gpu_particles = BuildGpuParticles();
  ASSERT_TRUE(gpu_particles.has_value());
  const std::array<MaterialParticlesSettings, 1> materials = BuildLiquid();
  std::expected<TestParticles, ParticlesFailure> cpu_particles =
      BuildTestParticles(materials, kMaxAddedPerTry, kMaxCellBlocks);
  ASSERT_TRUE(cpu_particles.has_value());
  const std::vector<TestParticle> six = BuildSixOnThreeBlocks();
  const NewParticlesArrays arrays = BuildNewParticlesArrays(six);

  std::expected<ParticlesTry, ParticlesFailure> gpu_try = BuildTry(gpu_particles->particles);
  std::expected<ParticlesTry, ParticlesFailure> cpu_try = BuildTry(cpu_particles->particles);
  ASSERT_TRUE(gpu_try.has_value());
  ASSERT_TRUE(cpu_try.has_value());
  const std::expected<AddParticlesResult, ParticlesFailure> on_gpu =
      AddParticles(*gpu_try, 0, arrays.ToNewParticles(), AddReason::kFromSource);
  const std::expected<AddParticlesResult, ParticlesFailure> on_cpu =
      AddParticles(*cpu_try, 0, arrays.ToNewParticles(), AddReason::kFromSource);
  ASSERT_TRUE(on_gpu.has_value());
  ASSERT_TRUE(on_cpu.has_value());
  EXPECT_EQ(on_gpu->first_id, on_cpu->first_id);
  EXPECT_EQ(on_gpu->added.mass, on_cpu->added.mass);
  EXPECT_EQ(on_gpu->added.rest_volume, on_cpu->added.rest_volume);
  EXPECT_EQ(on_gpu->added.current_volume, on_cpu->added.current_volume);
  EXPECT_EQ(on_gpu->added.momentum.x, on_cpu->added.momentum.x);
  EXPECT_EQ(gpu_try->waiting_count(), cpu_try->waiting_count());
  const std::array<double, 4> amounts = {
      on_gpu->added.mass,
      on_gpu->added.rest_volume,
      on_gpu->added.current_volume,
      on_gpu->added.momentum.x,
  };
  WriteResultDigest("AddParticles on the GPU, amounts of six", std::span<const double>(amounts));
  const std::array<std::uint64_t, 2> ids = {on_gpu->first_id, on_cpu->first_id};
  WriteResultDigest("AddParticles on the GPU, first ids", std::span<const std::uint64_t>(ids));
}

}  // namespace
}  // namespace fluidity::particles
