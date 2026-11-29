// Needs a CUDA GPU: label gpu. Built in the CUDA container, run only on a machine with a GPU.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/memory_count.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/testing/base_support.h"
#include "fluidity/particles/particle_memory_estimate.h"
#include "fluidity/particles/particles.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/testing/particles_support.h"

namespace fluidity::particles {
namespace {

// Builds the six materials on the GPU into a run memory of exactly the estimate's bytes, and writes the digest of the
// bytes handed out and the pieces taken.
TEST(BuildParticles, OnGpu_HandsOutExactlyTheEstimate) {
  std::array<MaterialParticlesSettings, 6> materials = BuildSixMaterials();
  for (MaterialParticlesSettings& material : materials) {
    material.max_particle_count = 1000;
  }
  const ParticlesSettings settings = {
      .materials = materials,
      .max_added_per_try = 100,
      .max_cell_blocks = 64,
      .run_on = RunOn::kGpu,
  };
  const std::vector<MemoryEstimateEntry> estimate = BuildParticlesMemoryEstimate(settings);
  const MemoryCounts no_counts;
  const std::size_t bytes = ComputeRunMemoryBytes(estimate, no_counts, MemoryWhere::kRunOn);
  std::expected<RunMemory, BufferError> run_memory = BuildRunMemory(RunOn::kGpu, bytes);
  ASSERT_TRUE(run_memory.has_value());
  const std::expected<Particles, ParticlesFailure> particles = BuildParticles(settings, *run_memory);
  ASSERT_TRUE(particles.has_value());
  EXPECT_EQ(particles->run_on(), RunOn::kGpu);
  EXPECT_EQ(run_memory->handed_out_bytes(), bytes);
  EXPECT_EQ(run_memory->unused_bytes(), 0U);
  const std::array<std::uint64_t, 3> result = {bytes, run_memory->handed_out_bytes(), run_memory->live_piece_count()};
  WriteResultDigest("BuildParticles on the GPU, six materials", std::span<const std::uint64_t>(result));
}

}  // namespace
}  // namespace fluidity::particles
