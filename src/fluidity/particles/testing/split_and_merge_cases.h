// Reference amounts of a set of particles, typed from the design, for the tests of split, merge and refill.
//
// Purpose: give the unit tests and the functional tests of split_and_merge_math.h one written-once copy of the kinetic
//   energy and angular momentum formulas, written without the header under test.
// Idea: the energy of a particle is its motion plus the motion its fitted velocity change adds over its spread; the
// angular
//   momentum adds the turning of that fitted part to the orbit of the particle about the origin.
// Owns:    ComputeReferenceEnergy, ComputeReferenceEnergySum, ComputeReferenceAngularMomentum
// Uses:    OneParticle (particles/split_and_merge_math.h), Vec3, Mat3
// Used by: split_and_merge_math.test.cc, tests/particles/merge_energy_on_many_cases.test.cc
// Read:    docs/method-paper/fluidity-method.typ <sec-particles>

#pragma once

#include <vector>

#include "fluidity/base/mat3.h"
#include "fluidity/base/vec3.h"
#include "fluidity/particles/split_and_merge_math.h"

namespace fluidity::particles {

// energy(p) = m / 2 (|v|^2 + width^2 / 4 * the sum of the squares of the nine entries of C), in J.
inline double ComputeReferenceEnergy(const OneParticle& particle, double particle_width) {
  const Vec3 velocity = particle.velocity;
  const Mat3 change = particle.fitted_velocity_change;
  const double change_squares = change.xx * change.xx + change.xy * change.xy + change.xz * change.xz
      + change.yx * change.yx + change.yy * change.yy + change.yz * change.yz + change.zx * change.zx
      + change.zy * change.zy + change.zz * change.zz;
  const double speed_squared = velocity.x * velocity.x + velocity.y * velocity.y + velocity.z * velocity.z;
  return 0.5 * particle.mass * (speed_squared + 0.25 * particle_width * particle_width * change_squares);
}

// The sum of the energy of particles that all have the same width, in J.
inline double ComputeReferenceEnergySum(const std::vector<OneParticle>& particles, double particle_width) {
  double energy_sum = 0;
  for (const OneParticle& particle : particles) {
    energy_sum += ComputeReferenceEnergy(particle, particle_width);
  }
  return energy_sum;
}

// Angular momentum about the origin in kg m2/s: sum m x cross v, plus the fitted part
// m width^2 / 4 * (C.zy - C.yz, C.xz - C.zx, C.yx - C.xy). The fitted part is the mean of r cross (C r) over a spread
// of width^2 / 4, times the mass.
inline Vec3 ComputeReferenceAngularMomentum(const std::vector<OneParticle>& particles, double particle_width) {
  Vec3 total{};
  for (const OneParticle& particle : particles) {
    const Vec3 position = particle.position;
    const Vec3 velocity = particle.velocity;
    const Mat3 change = particle.fitted_velocity_change;
    const double fitted_scale = particle.mass * 0.25 * particle_width * particle_width;
    total.x +=
        particle.mass * (position.y * velocity.z - position.z * velocity.y) + fitted_scale * (change.zy - change.yz);
    total.y +=
        particle.mass * (position.z * velocity.x - position.x * velocity.z) + fitted_scale * (change.xz - change.zx);
    total.z +=
        particle.mass * (position.x * velocity.y - position.y * velocity.x) + fitted_scale * (change.yx - change.xy);
  }
  return total;
}

}  // namespace fluidity::particles
