// What the grid says at one particle after a step's solves.
//
// Purpose: declare the record that the grid-to-particle stage writes for each particle, and the reasons that make a
//   particle follow the grid velocity alone.
//
// Idea: after the solves, a particle takes the grid velocity at its position. It also keeps part of its own motion,
//   the velocity it had beyond what the grid gave it before the forces. When the nearby faces cannot hold that, the
//   particle follows the grid only, and GridOnlyReason says why. Both the grid-to-particle stage and the mixing of
//   particle velocity read this record, so the types are shared by both processors.
//
// Words:
//   own motion  a particle's velocity minus the grid velocity at its position before the forces
//   grid only  a particle that follows the grid velocity and keeps no own motion
// Owns:    GridOnlyReason, kGridOnlyReasonCount, GridAtParticle
// Uses:    Vec3 (base/vec3.h), Mat3 (base/mat3.h)
// Used by: the grid-to-particle stage and the mixing of particle velocity (transfer/)
// Read:    docs/method-paper/fluidity-method.typ <sec-transfer>

#pragma once

#include <cstdint>

#include "fluidity/base/mat3.h"
#include "fluidity/base/vec3.h"

namespace fluidity::transfer {

// Why a particle follows the grid velocity only. The first reason that applies, in this order.
enum class GridOnlyReason : std::uint8_t {
  kNone,
  kNewParticle,  // Added this step: it has no own motion yet.
  kTooFewParticlesNearby,  // A nearby face has too few particles in either snapshot.
  kFilledWithoutFitBeforeForces,  // A nearby filled face is kNearestSource or kSolidVelocity.
  kFilledWithoutFitAfterPressure,
  kSpreadNotInvertible,  // The nearby faces do not span three directions on some axis.
};
inline constexpr int kGridOnlyReasonCount = 6;

// What the grid gives one particle. Zero bytes when built; the step reuses the buffer, so an entry the step did not
// write holds an earlier step's values.
struct GridAtParticle {
  Vec3 grid_velocity_at_particle{};  // m/s, after pressure.
  // m/s. Particle velocity minus grid velocity before forces at the particle. Zero when grid_only_reason is not kNone.
  Vec3 own_motion{};
  // 1/s. Best linear fit of the nearby after-pressure face velocities. Papers: APIC matrix C. Zero when not carried.
  Mat3 fitted_velocity_change{};
  // 1/s. Derivative of the interpolated after-pressure velocity. Papers: velocity gradient L.
  Mat3 exact_velocity_change{};
  GridOnlyReason grid_only_reason = GridOnlyReason::kNone;
  bool carries_fitted_change = false;  // False when the reason is not kNone.
};
static_assert(sizeof(GridAtParticle) == 200, "the CPU and the GPU read one layout of GridAtParticle, 200 bytes");

}  // namespace fluidity::transfer
