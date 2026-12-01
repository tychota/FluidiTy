// The check of the values of a range of particles before they are spread onto the grid.
//
// Purpose: give the stages that read particle values one shared check that every value it reads from a particle is
//   usable, and that names the same particle whatever order the particles are grouped in.
//
// Idea: a position, a velocity, a fitted velocity change or a mass that is not finite or not above 0 would spread
//   garbage onto many faces (a face of mass-0 particles would get a NaN velocity). The check walks the range once
//   and keeps the failing particle with the lowest stable id. Grouped order is not id order, so "the first failing
//   index" would name a particle that depends on the grouping; the lowest id does not.
//
// Owns:    CheckParticleInput
// Uses:    FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h), Vec3, Mat3, math::IsFinite (base/vec3.h, base/mat3.h,
//          base/scalar_math.h), ParticleFields, kCarriesFittedChange (particles/particle_fields.h), TransferError,
//          TransferFailure (transfer/transfer_error.h)
// Used by: the first pass of the particle-to-grid, grid-to-particle and cells-from-particles stages, through their
//          per-item steps
// Read:    docs/method-paper/fluidity-method.typ <sec-transfer>

#pragma once

#include <cassert>
#include <cstddef>
#include <cstdint>

#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/base/mat3.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/base/vec3.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/transfer/transfer_error.h"

namespace fluidity::transfer {

// For this header's functions only: the first component of a vector that is not finite, or 0 when all are.
FLUIDITY_CPU_AND_GPU inline double ComputeFirstNonFiniteComponent(Vec3 vector) noexcept {
  if (!math::IsFinite(vector.x)) {
    return vector.x;
  }
  if (!math::IsFinite(vector.y)) {
    return vector.y;
  }
  if (!math::IsFinite(vector.z)) {
    return vector.z;
  }
  return 0;
}

// For this header's functions only: the first entry of a matrix that is not finite, in the order xx, xy, xz, yx, ...,
// zz, or 0 when all are finite.
FLUIDITY_CPU_AND_GPU inline double ComputeFirstNonFiniteEntry(Mat3 matrix) noexcept {
  const Vec3 row_x = {.x = matrix.xx, .y = matrix.xy, .z = matrix.xz};
  const Vec3 row_y = {.x = matrix.yx, .y = matrix.yy, .z = matrix.yz};
  const Vec3 row_z = {.x = matrix.zx, .y = matrix.zy, .z = matrix.zz};
  if (!math::IsFinite(row_x)) {
    return ComputeFirstNonFiniteComponent(row_x);
  }
  if (!math::IsFinite(row_y)) {
    return ComputeFirstNonFiniteComponent(row_y);
  }
  if (!math::IsFinite(row_z)) {
    return ComputeFirstNonFiniteComponent(row_z);
  }
  return 0;
}

// Checks the particles with indexes first_index to end_index - 1 and reports the failing one with the lowest id.
//
// A particle fails when its position is not finite, its velocity.for_next_step is not finite, its fitted velocity
// change is not finite while its flags carry one (kCarriesFittedChange), or its mass is not finite or not above 0
// (0 and -0.0 fail: a face decides its kind from weights alone, so it needs a mass above 0). A particle with several
// bad values reports the first in that order. Nothing else is read: not for_this_step, not the grouping.
// Units: the offending value in its own unit: m, m/s, 1/s or kg.
// Requires: `particle_fields` has id, position, velocity.for_next_step, mass and flags arrays, and
//   fitted_velocity_change when any particle carries one, valid for the indexes
//   first_index <= i < end_index <= particle_fields.particle_count. `failure` is not null. Particle ids are
//   distinct, as particles guarantees.
// Fails: kBadInput  `failure` gets error kBadInput, particle_id the id of the failing particle with the lowest id of
//        the range, and magnitude the first offending value (for a vector or a matrix, its first non-finite
//        component, which may be NaN or infinite; for a bad mass, the mass: 0, -0.0, negative, infinite or NaN).
//        On success `failure` is untouched and the answer is kNone.
// clang-tidy: first_index and end_index are the two ends of one range; the swappable-parameters check flags them.
FLUIDITY_CPU_AND_GPU inline TransferError CheckParticleInput(
    const particles::ParticleFields& particle_fields,
    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
    std::size_t first_index,
    std::size_t end_index,
    TransferFailure* failure
) noexcept {
  assert(failure != nullptr);
  assert(first_index <= end_index && end_index <= particle_fields.particle_count);
  bool has_failure = false;
  std::uint64_t failing_id = 0;
  double failing_magnitude = 0;
  for (std::size_t particle = first_index; particle < end_index; ++particle) {
    const std::uint64_t particle_id = particle_fields.id[particle];
    if (has_failure && particle_id > failing_id) {
      continue;
    }
    const double particle_mass = particle_fields.mass[particle];
    const bool is_good_mass = math::IsFinite(particle_mass) && particle_mass > 0;
    bool has_bad_value = false;
    double bad_value = 0;
    if (!math::IsFinite(particle_fields.position[particle])) {
      has_bad_value = true;
      bad_value = ComputeFirstNonFiniteComponent(particle_fields.position[particle]);
    } else if (!math::IsFinite(particle_fields.velocity.for_next_step[particle])) {
      has_bad_value = true;
      bad_value = ComputeFirstNonFiniteComponent(particle_fields.velocity.for_next_step[particle]);
    } else if (
        (particle_fields.flags[particle] & particles::kCarriesFittedChange) != 0
        && !math::IsFinite(particle_fields.fitted_velocity_change[particle])
    ) {
      has_bad_value = true;
      bad_value = ComputeFirstNonFiniteEntry(particle_fields.fitted_velocity_change[particle]);
    } else if (!is_good_mass) {
      has_bad_value = true;
      bad_value = particle_mass;
    }
    if (has_bad_value) {
      has_failure = true;
      failing_id = particle_id;
      failing_magnitude = bad_value;
    }
  }
  if (!has_failure) {
    return TransferError::kNone;
  }
  *failure = {
      .error = TransferError::kBadInput,
      .particle_id = failing_id,
      .magnitude = failing_magnitude,
  };
  return TransferError::kBadInput;
}

}  // namespace fluidity::transfer
