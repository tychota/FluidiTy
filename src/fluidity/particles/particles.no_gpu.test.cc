// Checks the behaviour of the particles on a machine without a usable GPU: label no_gpu.

#include "fluidity/particles/particles.h"

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <expected>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/particles/particles_error.h"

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

}  // namespace
}  // namespace fluidity::particles
