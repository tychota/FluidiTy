// The formulas that split one particle into eight, merge two to eight into one, and seed the particles of a cell.
//
// Purpose: give the count rule (AdjustParticleCount) and the seeding of a cell one place for the arithmetic that
//   changes how many particles carry an amount, so the amounts are kept by algebra and the CPU and the GPU run the
//   same operations.
//
// Idea: a particle of cell width H stands for the values on the faces of its cell. Its spread, the mean squared
//   distance its weights reach, is spread(H) = H^2 / 4 (ComputeCompleteWeightedSpread). Eight children of width H / 2
//   each have spread(H / 2) = H^2 / 16 of their own; placing them at +-offset on every axis adds offset^2 of spread
//   between them, and offset^2 = spread(H) - spread(H / 2) gives back exactly spread(H). So a split keeps mass, rest
//   volume, momentum, angular momentum and kinetic energy. A merge of n particles of width h reverses it: the merged
//   particle of width 2h takes the weighted mean position and velocity, and a fitted velocity change C* that keeps
//   angular momentum. It cannot gain kinetic energy when the gap is positive, that is when the children's spread fits
//   inside the cell of the merged particle; the gap says how much room is left, and a merge is done only when the
//   gap is above kMergeGapFloor. Seeding a cell puts n particles at the centres of its eighths (or its centre), in
//   pairs on opposite sides.
//
// Words:
//   spread        h^2 / 4 for a particle of width h, in m^2
//   gap           of a merge, no unit: 3/4 minus the largest row sum of the children's spread matrix in widths of the
//                 small cell, where the off-diagonal entries enter as absolute values; see kMergeGapFloor
//   cell eighth   one of the 8 sub-boxes of a cell, numbered x + 2 y + 4 z
// Owns:    OneParticle, kMergeGapFloor, ComputeSplitOffset, ComputeSplitChild, MergedParticle, ComputeMergedParticle,
//          ComputeMergedFractions, RefillCell, ComputeRefillParticle
// Uses:    FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h), Vec3, Mat3, math::Sqrt, math::Abs, math::Max and math::Dot
//          (base/scalar_math.h, base/vec3.h), grid::ComputeCompleteWeightedSpread (grid/weight_curve.h)
// Used by: AdjustParticleCount, the seeding of a cell, and every test of the amounts a size change keeps
// Read:    docs/method-paper/fluidity-method.typ <sec-particles>, <eq-merge-gap>

#pragma once

#include <cassert>
#include <cstdint>

#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/base/mat3.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/weight_curve.h"

namespace fluidity::particles {

// The values split, merge and refill work on.
struct OneParticle {
  Vec3 position{};  // m.
  Vec3 velocity{};  // m/s. velocity.for_next_step.
  Mat3 fitted_velocity_change{};  // 1/s.
  double mass = 0;  // kg.
  double rest_volume = 0;  // m3.
  double volume_ratio = 1;  // No unit. Current volume / rest volume.
};

// A merge is done only when its gap is above this: no unit. It is far above the rounding of the at most 8 outer
// products that form the gap (each about 1e-16 of the size of the spread matrix, in cell widths squared), so a gap
// above it is real room.
inline constexpr double kMergeGapFloor = 1e-9;

namespace split_and_merge_internal {

// The sum of the squares of the nine entries of a matrix.
FLUIDITY_CPU_AND_GPU constexpr double ComputeSumOfSquares(Mat3 matrix) noexcept {
  return matrix.xx * matrix.xx + matrix.xy * matrix.xy + matrix.xz * matrix.xz + matrix.yx * matrix.yx
      + matrix.yy * matrix.yy + matrix.yz * matrix.yz + matrix.zx * matrix.zx + matrix.zy * matrix.zy
      + matrix.zz * matrix.zz;
}

// The matrix of the products of the entries of a vector with the entries of another: entry (a, b) is first[a] *
// second[b].
FLUIDITY_CPU_AND_GPU constexpr Mat3 ComputeOuterProduct(Vec3 first, Vec3 second) noexcept {
  return {
      .xx = first.x * second.x,
      .xy = first.x * second.y,
      .xz = first.x * second.z,
      .yx = first.y * second.x,
      .yy = first.y * second.y,
      .yz = first.y * second.z,
      .zx = first.z * second.x,
      .zy = first.z * second.y,
      .zz = first.z * second.z,
  };
}

}  // namespace split_and_merge_internal

// Computes how far from the parent's position each child of a split sits on every axis: sqrt(3) / 4 of the parent's
// cell width, which is sqrt(spread(H) - spread(H / 2)).
// Unit: m. Example: a parent cell width of 1 gives 0.4330127018922193.
// Requires: `parent_cell_width` is positive and finite.
FLUIDITY_CPU_AND_GPU inline double ComputeSplitOffset(double parent_cell_width) noexcept {
  const double parent_spread = grid::ComputeCompleteWeightedSpread(parent_cell_width);
  const double child_spread = grid::ComputeCompleteWeightedSpread(parent_cell_width * 0.5);
  return math::Sqrt(parent_spread - child_spread);
}

// Computes child `child_index` of a split: the parent's position moved by `split_offset` on every axis, the sign of
// x, y and z being bit 0, bit 1 and bit 2 of the index (0 is the low side). The child's velocity is the parent's plus
// the fitted velocity change times the move; its mass and rest volume are an eighth of the parent's; its volume ratio
// and fitted velocity change are the parent's.
// Order: the eight children of one parent are index 0 to 7.
// Requires: `child_index` is 0..7, checked by assert; a release build does not check it.
// clang-tidy: the module fixes this signature: the parent, the offset and the index, in the order the split reads them.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline OneParticle
ComputeSplitChild(const OneParticle& parent, double split_offset, int child_index) noexcept {
  assert(child_index >= 0 && child_index < 8);
  const auto child_bits = static_cast<unsigned int>(child_index);
  const Vec3 move = {
      .x = (child_bits & 1U) != 0 ? split_offset : -split_offset,
      .y = (child_bits & 2U) != 0 ? split_offset : -split_offset,
      .z = (child_bits & 4U) != 0 ? split_offset : -split_offset,
  };
  return {
      .position = parent.position + move,
      .velocity = parent.velocity + parent.fitted_velocity_change * move,
      .fitted_velocity_change = parent.fitted_velocity_change,
      .mass = parent.mass / 8.0,
      .rest_volume = parent.rest_volume / 8.0,
      .volume_ratio = parent.volume_ratio,
  };
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// What a merge of several particles gives.
struct MergedParticle {
  OneParticle particle{};
  // No unit. Section 5.5: the room left for the children's position spread. Above kMergeGapFloor to merge.
  double gap = 0;
  double kinetic_energy_lost = 0;  // J. Children's energy minus the merged particle's. Zero or more when gap > 0.
};

// Computes the one particle that stands for 2 to 8 particles of one material, the gap of the merge, and the
// kinetic energy it loses.
//
// Method: with M the total mass, w_c = m_c / M, `h` the small cell width, spread(w) = w^2 / 4:
//   position = sum w_c x_c        velocity = sum w_c v_c        r_c = x_c - position
//   S = sum w_c r_c r_c^T / h^2   gap = (spread(2h) - spread(h)) / h^2 - the largest over the three axes a of
//                                       S_aa + the sum of |S_ab| over the other axes b
//   C* = sum m_c (v_c - velocity) r_c^T / (M spread(2h)) + spread(h) / spread(2h) * sum w_c C_c
//   rest_volume* = sum rest_volume_c   volume_ratio* = sum (volume_ratio_c rest_volume_c) / rest_volume*
//   kinetic_energy_lost = sum energy_c - energy*, energy(p) = m_p / 2 (|v_p|^2 + spread(width_p) * sum of the squares
//   of the entries of C_p), children of width h and the merged particle of width 2h.
// Order: every sum runs over `particles` in the given order, which the caller sorts by id. Positions and velocities
//   are taken relative to the first particle before they are weighted, so a far-away origin does not eat the digits;
//   the energy lost is worked out from those relative velocities too, which gives the same number because the
//   momentum is kept.
// Requires: 2 <= `particle_count` <= 8, checked by assert; positive finite masses and rest volumes; `small_cell_width`
//   positive and finite. All particles are of one material and one size level. A release build does not check them.
// Example: two 1 kg particles at x = -0.25 and +0.25 with x velocity -1 and +1, C = 0, h = 1: mass 2, position 0,
//   velocity 0, C*.xx = 0.25, gap 0.6875, energy lost 0.9375 J.
// clang-tidy: the module fixes this signature: the particles, their count and the small cell width.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline MergedParticle
ComputeMergedParticle(const OneParticle* particles, int particle_count, double small_cell_width) noexcept {
  assert(particle_count >= 2 && particle_count <= 8);
  const double merged_spread = grid::ComputeCompleteWeightedSpread(small_cell_width * 2.0);
  const double small_spread = grid::ComputeCompleteWeightedSpread(small_cell_width);

  double mass_sum = 0;
  double rest_volume_sum = 0;
  double current_volume_sum = 0;
  for (int index = 0; index < particle_count; ++index) {
    mass_sum += particles[index].mass;
    rest_volume_sum += particles[index].rest_volume;
    current_volume_sum += particles[index].volume_ratio * particles[index].rest_volume;
  }

  // Weighted offsets from the first particle.
  Vec3 position_offset{};
  Vec3 velocity_offset{};
  Mat3 weighted_fitted_change{};
  for (int index = 0; index < particle_count; ++index) {
    const double weight = particles[index].mass / mass_sum;
    position_offset = position_offset + (particles[index].position - particles[0].position) * weight;
    velocity_offset = velocity_offset + (particles[index].velocity - particles[0].velocity) * weight;
    weighted_fitted_change = weighted_fitted_change + particles[index].fitted_velocity_change * weight;
  }

  Mat3 position_spread{};  // sum w r r^T, in m^2.
  Mat3 velocity_position_moment{};  // sum m (v - velocity) r^T.
  double children_energy = 0;  // Of the relative velocities.
  for (int index = 0; index < particle_count; ++index) {
    const double weight = particles[index].mass / mass_sum;
    const Vec3 offset_from_position = (particles[index].position - particles[0].position) - position_offset;
    const Vec3 velocity_from_mean = (particles[index].velocity - particles[0].velocity) - velocity_offset;
    position_spread = position_spread
        + split_and_merge_internal::ComputeOuterProduct(offset_from_position, offset_from_position) * weight;
    velocity_position_moment = velocity_position_moment
        + split_and_merge_internal::ComputeOuterProduct(velocity_from_mean, offset_from_position)
            * particles[index].mass;
    const double fitted_energy =
        small_spread * split_and_merge_internal::ComputeSumOfSquares(particles[index].fitted_velocity_change);
    children_energy +=
        0.5 * particles[index].mass * (math::Dot(velocity_from_mean, velocity_from_mean) + fitted_energy);
  }

  const double small_width_squared = small_cell_width * small_cell_width;
  const Mat3 scaled_spread = position_spread * (1.0 / small_width_squared);
  const double x_absolute_sum = scaled_spread.xx + math::Abs(scaled_spread.xy) + math::Abs(scaled_spread.xz);
  const double y_absolute_sum = scaled_spread.yy + math::Abs(scaled_spread.xy) + math::Abs(scaled_spread.yz);
  const double z_absolute_sum = scaled_spread.zz + math::Abs(scaled_spread.xz) + math::Abs(scaled_spread.yz);
  const double largest_absolute_sum = math::Max(x_absolute_sum, math::Max(y_absolute_sum, z_absolute_sum));

  const Mat3 merged_fitted_change = velocity_position_moment * (1.0 / (mass_sum * merged_spread))
      + weighted_fitted_change * (small_spread / merged_spread);
  // Its velocity is the mean, which is zero relative to the mean, so only the fitted part is left.
  const double merged_energy =
      0.5 * mass_sum * merged_spread * split_and_merge_internal::ComputeSumOfSquares(merged_fitted_change);

  MergedParticle merged{};
  merged.particle = {
      .position = particles[0].position + position_offset,
      .velocity = particles[0].velocity + velocity_offset,
      .fitted_velocity_change = merged_fitted_change,
      .mass = mass_sum,
      .rest_volume = rest_volume_sum,
      .volume_ratio = current_volume_sum / rest_volume_sum,
  };
  merged.gap = (merged_spread - small_spread) / small_width_squared - largest_absolute_sum;
  merged.kinetic_energy_lost = children_energy - merged_energy;
  return merged;
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// Computes the ingredient fractions of a merged particle: for each ingredient, the sum over the children of the
// fraction times the child's current volume, divided by the sum of the current volumes.
// Layout: `fractions` is [particle * ingredient_count + ingredient]; `current_volumes[particle]` is volume_ratio times
//   rest_volume in m3; `merged[ingredient]` is written for every ingredient, and the fractions sum to 1 when each
//   child's do.
// Order: the sums run in particle order, which the caller sorts by id.
// Requires: 2 <= `particle_count` <= 8 (assert); `ingredient_count` >= 1; positive current volumes; `merged` does
//   not overlap the inputs.
// clang-tidy: two arrays read in the order of the layout line above, then the two counts.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline void ComputeMergedFractions(
    const double* fractions,
    const double* current_volumes,
    int particle_count,
    std::uint32_t ingredient_count,
    double* merged
) noexcept {
  assert(particle_count >= 2 && particle_count <= 8);
  double current_volume_sum = 0;
  for (int particle = 0; particle < particle_count; ++particle) {
    current_volume_sum += current_volumes[particle];
  }
  for (std::uint32_t ingredient = 0; ingredient < ingredient_count; ++ingredient) {
    double ingredient_volume_sum = 0;
    for (int particle = 0; particle < particle_count; ++particle) {
      ingredient_volume_sum += fractions[particle * ingredient_count + ingredient] * current_volumes[particle];
    }
    merged[ingredient] = ingredient_volume_sum / current_volume_sum;
  }
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// What the particles of a cell are seeded from.
struct RefillCell {
  Vec3 cell_center{};  // m.
  double cell_width = 0;  // m.
  // m3: the volume the cell's particles hold (seeding a cell; the grid-only region's hand-over is not in the first
  // version).
  double current_volume = 0;
  double density = 0;  // kg/m3.
  double volume_ratio = 1;  // At the cell centre.
  Vec3 velocity{};  // m/s, at the cell centre.
  Mat3 fitted_velocity_change{};  // 1/s.
};

// Computes particle `particle_index` of `particle_count` particles that seed a cell. When the count is odd, particle 0
// sits at the cell centre. The others go in pairs to opposite cell eighths, +-cell_width/4 on every axis from the
// centre, the lowest eighth first (x is bit 0): the first of a pair is eighth j and the second is eighth 7 - j. With
// a count of 8 the order is eighths 0, 7, 1, 6, 2, 5, 3, 4. Each particle has mass = density * current_volume / n,
// rest_volume = current_volume / (n * volume_ratio), and velocity = the cell velocity plus the fitted velocity change
// times its offset from the centre. The offsets of a count sum to zero, so the amounts of the cell are kept.
// Example: n = 8, h = 1, current_volume = 1, density 1000, volume_ratio 1: each particle has mass 125 and rest volume
//   0.125 = (h/2)^3.
// Requires: 1 <= `particle_count` <= 9 and 0 <= `particle_index` < `particle_count`, checked by assert; a release
//   build does not check them.
// NOLINTBEGIN(bugprone-easily-swappable-parameters): the count of particles of a cell and the index of one of them.
FLUIDITY_CPU_AND_GPU inline OneParticle
ComputeRefillParticle(const RefillCell& cell, int particle_count, int particle_index) noexcept {
  assert(particle_count >= 1 && particle_count <= 9);
  assert(particle_index >= 0 && particle_index < particle_count);
  const double particle_current_volume = cell.current_volume / static_cast<double>(particle_count);
  Vec3 offset{};
  int pair_position = particle_index;  // Counted from the first particle that is not the centre one.
  const bool has_centre_particle = particle_count % 2 != 0;
  const bool is_centre_particle = has_centre_particle && particle_index == 0;
  if (has_centre_particle) {
    pair_position = particle_index - 1;
  }
  if (!is_centre_particle) {
    const int low_eighth = pair_position / 2;
    const int cell_eighth = pair_position % 2 == 0 ? low_eighth : 7 - low_eighth;
    const double quarter_width = cell.cell_width / 4.0;
    const auto eighth_bits = static_cast<unsigned int>(cell_eighth);
    offset = {
        .x = (eighth_bits & 1U) != 0 ? quarter_width : -quarter_width,
        .y = (eighth_bits & 2U) != 0 ? quarter_width : -quarter_width,
        .z = (eighth_bits & 4U) != 0 ? quarter_width : -quarter_width,
    };
  }
  return {
      .position = cell.cell_center + offset,
      .velocity = cell.velocity + cell.fitted_velocity_change * offset,
      .fitted_velocity_change = cell.fitted_velocity_change,
      .mass = cell.density * particle_current_volume,
      .rest_volume = particle_current_volume / cell.volume_ratio,
      .volume_ratio = cell.volume_ratio,
  };
}
// NOLINTEND(bugprone-easily-swappable-parameters)

}  // namespace fluidity::particles
