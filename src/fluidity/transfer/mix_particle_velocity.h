// The velocity a particle keeps and the velocity that moves it, mixed from the grid and the particle's own motion.
//
// Purpose: give the step one shared formula for the two velocities of a particle after the grid-to-particle stage.
//
// Idea: a particle takes the grid velocity at its position and adds back a share of its own motion. The share it
//   keeps for the next step and the share that moves it in this step are two independent numbers: a particle may
//   keep its own motion but not travel with it, or travel with it and keep little. When the particle follows the
//   grid only, both shares are zero, whatever the caller passed, and the result says so.
//
// Words:
//   own motion          a particle's velocity minus the grid velocity at its position before the forces
//   own_motion_kept     share of own motion that the particle keeps for the next step
//   own_motion_in_travel  share of own motion that moves the particle in this step. An effective share of own
//                       motion, not a share of the kept part.
// Owns:    MixInputs, MixResult, MixParticleVelocity
// Uses:    Vec3 (base/vec3.h), PerParticleVelocity (base/per_particle_velocity.h), GridOnlyReason
//          (transfer/grid_at_particle.h), FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h)
// Used by: the step's move of particles
// Read:    docs/method-paper/fluidity-method.typ <sec-transfer>

#pragma once

#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/base/per_particle_velocity.h"
#include "fluidity/base/vec3.h"
#include "fluidity/transfer/grid_at_particle.h"

namespace fluidity::transfer {

// What the mixing of one particle reads.
struct MixInputs {
  Vec3 grid_velocity_at_particle;  // m/s.
  Vec3 own_motion;  // m/s.
  double own_motion_kept;  // 0 to 1. Share of own_motion saved on the particle.
  double own_motion_in_travel;  // 0 to 1. Share of own_motion that moves the particle in this step.
  GridOnlyReason grid_only_reason;
};

// What the mixing of one particle gives.
struct MixResult {
  PerParticleVelocity<Vec3> velocity;  // m/s. for_next_step is kept on the particle; for_this_step moves it.
  bool used_grid_only;  // True exactly when grid_only_reason is not kNone: both shares were set to 0.
};

// Computes for_next_step = grid + own_motion_kept * own_motion and for_this_step = grid + own_motion_in_travel *
// own_motion. When `inputs.grid_only_reason` is not kNone, both shares are 0 (both velocities equal the grid
// velocity) and used_grid_only is true. The shares are not checked: the caller gives values from 0 to 1. Every
// product and sum is one rounded double operation, in the order written above.
FLUIDITY_CPU_AND_GPU constexpr MixResult MixParticleVelocity(const MixInputs& inputs) noexcept {
  const bool follows_grid_only = inputs.grid_only_reason != GridOnlyReason::kNone;
  const double kept_share = follows_grid_only ? 0.0 : inputs.own_motion_kept;
  const double travel_share = follows_grid_only ? 0.0 : inputs.own_motion_in_travel;
  const Vec3 velocity_for_next_step = inputs.grid_velocity_at_particle + kept_share * inputs.own_motion;
  const Vec3 velocity_for_this_step = inputs.grid_velocity_at_particle + travel_share * inputs.own_motion;
  return {
      .velocity =
          {
              .for_next_step = velocity_for_next_step,
              .for_this_step = velocity_for_this_step,
          },
      .used_grid_only = follows_grid_only,
  };
}

}  // namespace fluidity::transfer
