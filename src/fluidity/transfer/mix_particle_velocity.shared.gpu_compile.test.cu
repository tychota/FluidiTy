// Proves that the shared header transfer/mix_particle_velocity.h compiles as GPU code: label no_gpu.
//
// The GPU function below is never launched. Compiling it in the CUDA container makes the CUDA compiler generate GPU
// code for the mixing formula, which it does only where GPU code calls it. The compile is the proof; the test only
// takes the function's address, which needs no GPU.

#include <gtest/gtest.h>

#include "fluidity/base/vec3.h"
#include "fluidity/transfer/grid_at_particle.h"
#include "fluidity/transfer/mix_particle_velocity.h"

namespace fluidity::transfer {
namespace {

// Mixes one particle and writes the x of each velocity to `results`.
__global__ void ComputeMixedVelocity(const Vec3* grid_velocities, const Vec3* own_motions, double* results) {
  const MixResult mixed = MixParticleVelocity({
      .grid_velocity_at_particle = grid_velocities[0],
      .own_motion = own_motions[0],
      .own_motion_kept = 0.5,
      .own_motion_in_travel = 0.25,
      .grid_only_reason = GridOnlyReason::kNone,
  });
  results[0] = mixed.velocity.for_next_step.x;
  results[1] = mixed.used_grid_only ? 0.0 : mixed.velocity.for_this_step.x;
}

TEST(ComputeMixedVelocity, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &ComputeMixedVelocity;
  EXPECT_NE(function_address, nullptr);
}

}  // namespace
}  // namespace fluidity::transfer
