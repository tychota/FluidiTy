// The per-item functions of checking particle values and of summing their amounts: one rule for both processors.
//
// Purpose: give the CPU loop and the GPU thread of CheckParticles and of ComputeAmounts the same functions, so a
//   particle fails the same rule, and a block sums to the same bits, on either processor.
//
// Idea: CheckParticles gives one item to each cell place of the range. The item walks the particles of its cell place
//   in grouped order and, for each, applies the value rules in a fixed order (position, position when grouped, both
//   velocities, fitted velocity change, mass, rest volume, volume ratio, size level, ingredient fractions, springy
//   deformation, permanent volume change) and then the id rule (the id is above the id before it in the cell place).
//   The failure of the item is the one of its failing particle with the lowest id; a particle that breaks several
//   rules reports the first in that order. The processors then pick the lowest id over the items, so the answer does
//   not depend on the order of the threads. ComputeAmounts gives one item to each cell block: the amounts of its
//   particles in grouped order, added from 0 one particle after the other. The tree sum over the blocks is not here:
//   both processors run it on the CPU.
//   Example: a cell place whose particles have the ids 4, 7, 6 and whose mass is NaN for the id 7 reports the id 6
//   with magnitude 7: the id 6 is not above the id 7 before it, and 6 is the lower of the two failing ids. With the ids
//   4, 7, 9 and the NaN for the id 7 it reports the id 7 with the NaN as magnitude.
//
// Words:
//   cell place item  the cell place of a range, counted from the range's first block: block * 64 + place in block
// Owns:    kNoFailingParticleId, ComputeValueFailureAt, ComputeCellPlaceFailureAt, ComputeBlockAmountsAt
// Uses:    FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h), Vec3, Mat3, math::IsFinite (base/scalar_math.h), math::Abs,
//          kCellPlacesPerBlock and kMaxSizeLevels (grid/grid_ids.h), ParticleFields, ParticleAmounts,
//          kCarriesFittedChange and kFractionSumTolerance (particles/particle_fields.h), ParticlesFailure
//          (particles/particles_error.h)
// Used by: CheckParticles and ComputeAmounts on the CPU, their GPU threads (particles/check_particles_gpu.cu,
//          particles/compute_amounts_gpu.cu), and the tests of the particles module
// Read:    docs/method-paper/fluidity-method.typ <sec-particle-checks>

#pragma once

#include <cstddef>
#include <cstdint>

#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/base/mat3.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles_error.h"

namespace fluidity::particles {

// The lowest failing id when no particle fails: the largest 64-bit number, which no id is (ids count up from 1).
inline constexpr std::uint64_t kNoFailingParticleId = ~std::uint64_t{0};

namespace checks_internal {

FLUIDITY_CPU_AND_GPU inline ParticlesFailure ComputeBadInput(std::uint64_t particle_id, double magnitude) noexcept {
  return {.error = ParticlesError::kBadInput, .particle_id = particle_id, .magnitude = magnitude};
}

// The first entry of a vector that is not finite, in the order x, y, z. Requires: the vector is not finite.
FLUIDITY_CPU_AND_GPU inline double ComputeFirstNotFinite(Vec3 vector) noexcept {
  if (!math::IsFinite(vector.x)) {
    return vector.x;
  }
  return math::IsFinite(vector.y) ? vector.z : vector.y;
}

// The first entry of a matrix that is not finite, in matrix-row order. Requires: the matrix is not finite.
FLUIDITY_CPU_AND_GPU inline double ComputeFirstNotFinite(Mat3 matrix) noexcept {
  const Vec3 row_x = {.x = matrix.xx, .y = matrix.xy, .z = matrix.xz};
  const Vec3 row_y = {.x = matrix.yx, .y = matrix.yy, .z = matrix.yz};
  if (!math::IsFinite(row_x)) {
    return ComputeFirstNotFinite(row_x);
  }
  if (!math::IsFinite(row_y)) {
    return ComputeFirstNotFinite(row_y);
  }
  return ComputeFirstNotFinite({.x = matrix.zx, .y = matrix.zy, .z = matrix.zz});
}

// The failure of the ingredient fractions of one particle, or none: every fraction finite and at least 0, and their
// sum within kFractionSumTolerance of 1.
FLUIDITY_CPU_AND_GPU inline ParticlesFailure
ComputeFractionsFailure(const ParticleFields& fields, std::size_t particle_index) noexcept {
  const std::uint64_t particle_id = fields.id[particle_index];
  const double* fractions = fields.ingredient_fractions + (particle_index * fields.ingredient_count);
  double fraction_sum = 0;
  for (std::uint32_t ingredient = 0; ingredient < fields.ingredient_count; ++ingredient) {
    const double fraction = fractions[ingredient];
    if (!math::IsFinite(fraction) || fraction < 0) {
      return ComputeBadInput(particle_id, fraction);
    }
    fraction_sum += fraction;
  }
  // Every fraction is finite, so the sum is a number; a sum too big to be a number fails this test too.
  if (math::Abs(fraction_sum - 1.0) > kFractionSumTolerance) {
    return ComputeBadInput(particle_id, fraction_sum);
  }
  return {};
}

// The failure of a double that must be finite and above 0, or none.
FLUIDITY_CPU_AND_GPU inline ParticlesFailure ComputePositiveFailure(std::uint64_t particle_id, double value) noexcept {
  // A NaN is not finite, so it is reported with the values that are not above 0.
  if (!math::IsFinite(value) || value <= 0) {
    return ComputeBadInput(particle_id, value);
  }
  return {};
}

}  // namespace checks_internal

// The failure of the first value rule that one particle breaks, or ParticlesFailure{} when it breaks none. A failure
// is kBadInput with particle_id the particle's id and magnitude the offending value: the first entry of a vector or
// matrix that is not finite, the mass, rest volume or volume ratio, the size level, the fraction that is not finite or
// below 0 or else the sum of the fractions, the other finite-only values. material_index stays 0 for the caller.
//
// Method: the rules, in this order. position, position_when_grouped, velocity.for_next_step and, when it is not null,
//   velocity.for_this_step are finite. fitted_velocity_change is finite when the particle's kCarriesFittedChange flag
//   is set, since it is ignored otherwise. mass, rest_volume and volume_ratio are finite and above 0. The size level is
//   below grid::kMaxSizeLevels. When ingredient_count is above 1 the fractions are finite, at least 0, and sum to 1
//   within kFractionSumTolerance. springy_deformation and permanent_volume_change are finite when the material
//   carries them. The first that fails is reported; the rest are not read.
// Units: those of ParticleFields; the magnitude is in the unit of the value it names.
// Example: a particle with mass 0 reports kBadInput with magnitude 0; one with velocity.for_next_step {1, NaN, NaN}
//   reports magnitude NaN, the entry y.
// Requires: particle_index is an index of a particle of the arrays of `fields` (they start at particle 0 of the
//   material); every array that ParticleFields says every material carries is not null.
FLUIDITY_CPU_AND_GPU inline ParticlesFailure
ComputeValueFailureAt(const ParticleFields& fields, std::size_t particle_index) noexcept {
  const std::uint64_t particle_id = fields.id[particle_index];
  if (!math::IsFinite(fields.position[particle_index])) {
    return checks_internal::ComputeBadInput(
        particle_id,
        checks_internal::ComputeFirstNotFinite(fields.position[particle_index])
    );
  }
  if (fields.position_when_grouped != nullptr && !math::IsFinite(fields.position_when_grouped[particle_index])) {
    return checks_internal::ComputeBadInput(
        particle_id,
        checks_internal::ComputeFirstNotFinite(fields.position_when_grouped[particle_index])
    );
  }
  if (!math::IsFinite(fields.velocity.for_next_step[particle_index])) {
    return checks_internal::ComputeBadInput(
        particle_id,
        checks_internal::ComputeFirstNotFinite(fields.velocity.for_next_step[particle_index])
    );
  }
  if (fields.velocity.for_this_step != nullptr && !math::IsFinite(fields.velocity.for_this_step[particle_index])) {
    return checks_internal::ComputeBadInput(
        particle_id,
        checks_internal::ComputeFirstNotFinite(fields.velocity.for_this_step[particle_index])
    );
  }
  const bool carries_fitted_change = (fields.flags[particle_index] & kCarriesFittedChange) != 0;
  if (carries_fitted_change && !math::IsFinite(fields.fitted_velocity_change[particle_index])) {
    return checks_internal::ComputeBadInput(
        particle_id,
        checks_internal::ComputeFirstNotFinite(fields.fitted_velocity_change[particle_index])
    );
  }
  ParticlesFailure positive_failure = checks_internal::ComputePositiveFailure(particle_id, fields.mass[particle_index]);
  if (positive_failure.error == ParticlesError::kNone) {
    positive_failure = checks_internal::ComputePositiveFailure(particle_id, fields.rest_volume[particle_index]);
  }
  if (positive_failure.error == ParticlesError::kNone) {
    positive_failure = checks_internal::ComputePositiveFailure(particle_id, fields.volume_ratio[particle_index]);
  }
  if (positive_failure.error != ParticlesError::kNone) {
    return positive_failure;
  }
  if (static_cast<int>(fields.size_level[particle_index]) >= grid::kMaxSizeLevels) {
    return checks_internal::ComputeBadInput(particle_id, static_cast<double>(fields.size_level[particle_index]));
  }
  if (fields.ingredient_count > 1 && fields.ingredient_fractions != nullptr) {
    const ParticlesFailure failure = checks_internal::ComputeFractionsFailure(fields, particle_index);
    if (failure.error != ParticlesError::kNone) {
      return failure;
    }
  }
  if (fields.springy_deformation != nullptr && !math::IsFinite(fields.springy_deformation[particle_index])) {
    return checks_internal::ComputeBadInput(
        particle_id,
        checks_internal::ComputeFirstNotFinite(fields.springy_deformation[particle_index])
    );
  }
  if (fields.permanent_volume_change != nullptr && !math::IsFinite(fields.permanent_volume_change[particle_index])) {
    return checks_internal::ComputeBadInput(particle_id, fields.permanent_volume_change[particle_index]);
  }
  return {};
}

// The failure of one cell place of a range, or ParticlesFailure{} when no particle of it fails: of the particles of the
// cell place that break a value rule (ComputeValueFailureAt) or the id rule, the one with the lowest id. The id rule:
// a particle's id is above the id of the particle before it in the cell place; the failure is kBadInput with
// particle_id the later particle's id and magnitude the earlier one's. A particle that breaks a value rule reports
// that one, not the id rule. material_index stays 0 for the caller.
//
// Method: the particles of the cell place at `cell_place_index` (counted from the range's first block, block * 64 +
//   place in block) are [group_begin[block] + cell_begin[cell_place_index], end), where end is the begin of the next
//   cell place of the block, or group_begin[block + 1] for the last. The walk keeps the failure with the lowest id.
//   The end is never above group_begin[block + 1], so a table that is not a grouping's cannot take the walk outside
//   the block's group.
// Example: the file header.
// Requires: cell_place_index is below fields.cell_blocks.block_count * 64; fields.group_begin and fields.cell_begin
//   are those of a grouping (cell_begin does not decrease inside a block and ends inside its group).
FLUIDITY_CPU_AND_GPU inline ParticlesFailure
ComputeCellPlaceFailureAt(const ParticleFields& fields, std::size_t cell_place_index) noexcept {
  constexpr std::size_t kPlacesPerBlock = grid::kCellPlacesPerBlock;
  const std::size_t block = cell_place_index / kPlacesPerBlock;
  const std::size_t place_in_block = cell_place_index % kPlacesPerBlock;
  const std::uint64_t group_first = fields.group_begin[block];
  const std::uint64_t group_end = fields.group_begin[block + 1];
  const std::uint64_t first = group_first + fields.cell_begin[cell_place_index];
  const bool is_last_place = place_in_block + 1 == kPlacesPerBlock;
  const std::uint64_t next_place_first =
      is_last_place ? group_end : group_first + fields.cell_begin[cell_place_index + 1];
  const std::uint64_t end = next_place_first < group_end ? next_place_first : group_end;

  ParticlesFailure lowest_failure{};
  for (std::uint64_t particle_index = first; particle_index < end; ++particle_index) {
    ParticlesFailure failure = ComputeValueFailureAt(fields, static_cast<std::size_t>(particle_index));
    if (failure.error == ParticlesError::kNone && particle_index > first) {
      const std::uint64_t earlier_id = fields.id[particle_index - 1];
      if (fields.id[particle_index] <= earlier_id) {
        failure = checks_internal::ComputeBadInput(fields.id[particle_index], static_cast<double>(earlier_id));
      }
    }
    if (failure.error == ParticlesError::kNone) {
      continue;
    }
    const bool is_first_failure = lowest_failure.error == ParticlesError::kNone;
    if (is_first_failure || failure.particle_id < lowest_failure.particle_id) {
      lowest_failure = failure;
    }
  }
  return lowest_failure;
}

// The amounts of the particles of one cell block of a range, added in grouped order, each sum from 0 one particle after
// the other: mass, rest_volume, volume_ratio * rest_volume, and mass * velocity.for_next_step for each axis.
//
// Method: the particles of the block are [group_begin[block], group_begin[block + 1]) and the sums are plain running
//   sums over them. The library is built so that no product and sum fuse (-ffp-contract=off on the CPU, --fmad=false on
//   the GPU), so each product is rounded before it is added, on either processor.
// Units: kg, m3, kg m/s.
// Example: two particles of mass 2 and 3 kg and velocity {1, 0, 0} and {0, 1, 0} m/s give mass 5 kg and momentum
//   {2, 3, 0} kg m/s.
// Requires: block is below fields.cell_blocks.block_count (counted from the range's first block); fields.group_begin
//   and the arrays mass, rest_volume, volume_ratio and velocity.for_next_step are not null.
FLUIDITY_CPU_AND_GPU inline ParticleAmounts
ComputeBlockAmountsAt(const ParticleFields& fields, std::size_t block) noexcept {
  ParticleAmounts amounts{};
  for (std::uint64_t particle_index = fields.group_begin[block]; particle_index < fields.group_begin[block + 1];
       ++particle_index) {
    const double mass = fields.mass[particle_index];
    const double rest_volume = fields.rest_volume[particle_index];
    const Vec3 velocity = fields.velocity.for_next_step[particle_index];
    const double current_volume = fields.volume_ratio[particle_index] * rest_volume;
    amounts.mass += mass;
    amounts.rest_volume += rest_volume;
    amounts.current_volume += current_volume;
    amounts.momentum.x += mass * velocity.x;
    amounts.momentum.y += mass * velocity.y;
    amounts.momentum.z += mass * velocity.z;
  }
  return amounts;
}

}  // namespace fluidity::particles
