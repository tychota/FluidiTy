// The work AdjustParticleCount does for one particle, written once so the CPU loop and a GPU thread run the same code.
//
// Purpose: give both halves of the count rule (particles/adjust_particle_count.h) one description of how many
//   generations a too large particle splits, which descendant a place in the waiting list holds, and what energy a
//   particle carries.
//
// Idea: a particle that is wider than its cell splits into eight, and in a cell of the smallest size level the split
//   repeats until the descendants match the cell, so the 8^k descendants of k generations are made in one go and the
//   generations between are never written. Descendant d of a parent is found by walking down the generations: the
//   first generation's child index is the most significant octal digit of d, the last generation's the least
//   significant, so descendant 0 is the low side child of the low side child, and descendants 8 j to 8 j + 7 are the
//   children of generation k - 1 particle j. Each generation is one ComputeSplitChild of split_and_merge_math.h, so
//   the descendants are exactly a split of a split.
//   Example: a parent of size level 0 in a cell of size level 2 splits for 2 generations into 64 descendants of
//   size level 2; descendant 11 is child 3 of the parent's child 1, since 11 = 1 * 8 + 3.
//
// Words:
//   generation  one split of a particle into eight, so k generations give 8^k descendants
//   descendant  one of the particles a parent turns into after all its generations
// Owns:    kReplacedRemovalMark, ComputeSplitGenerations, ComputeDescendantCount, ComputeDescendant,
//          ComputeParticleEnergy
// Uses:    FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h), ParticleSizeLevel (particles/particle_fields.h), SizeLevel and
//          kMaxSizeLevels (grid/grid_ids.h), ComputeCompleteWeightedSpread (grid/weight_curve.h), OneParticle,
//          ComputeSplitOffset and ComputeSplitChild (particles/split_and_merge_math.h), ComputeSumOfSquares
//          (split_and_merge_internal of the same header)
// Used by: AdjustParticleCount on the CPU, its GPU half, and the tests of the count rule
// Read:    docs/method-paper/fluidity-method.typ <sec-particles>

#pragma once

#include <cassert>
#include <cstdint>

#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/weight_curve.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/split_and_merge_math.h"

namespace fluidity::particles {

// The removal mark of a particle that a split or a merge replaced: not a removal and in no removed amount.
inline constexpr std::uint8_t kReplacedRemovalMark = 255;

// Computes how many generations a particle splits in this pass. 0 when the particle is not too large for its cell, that
// is when its size level is not below the cell's. A too large particle splits k = cell size level - particle size level
// generations in a cell of the smallest size level, so that no descendant is left too large at the surface, and one
// generation in any other cell.
// Example: particle size level 0, cell size level 2, smallest size level 2: 2. The same particle and cell with
//   smallest size level 3: 1. Particle size level 2 in a cell of size level 2: 0.
// Requires: `cell_size_level` is at most `smallest_size_level`, which is below grid::kMaxSizeLevels. A release build
//   does not check it.
FLUIDITY_CPU_AND_GPU constexpr int ComputeSplitGenerations(
    ParticleSizeLevel particle_size_level,
    grid::SizeLevel cell_size_level,
    int smallest_size_level
) noexcept {
  const int particle_value = static_cast<int>(ToSizeLevel(particle_size_level));
  const int cell_value = static_cast<int>(cell_size_level);
  assert(cell_value <= smallest_size_level && smallest_size_level < grid::kMaxSizeLevels);
  if (particle_value >= cell_value) {
    return 0;
  }
  return cell_value == smallest_size_level ? cell_value - particle_value : 1;
}

// Computes the number of descendants of `generations` generations: 8^generations.
// Requires: `generations` is 0 to 20, so the count fits 64 bits with room to add. A release build does not check it.
FLUIDITY_CPU_AND_GPU constexpr std::uint64_t ComputeDescendantCount(int generations) noexcept {
  assert(generations >= 0 && generations <= 20);
  return std::uint64_t{1} << static_cast<unsigned>(3 * generations);
}

// Computes descendant `descendant_index` of `parent` after `generations` generations of splitting: the parent split by
// ComputeSplitChild, then the chosen child split again, and so on. The index of the child taken at generation g
// (counted from 1) is octal digit generations - g of `descendant_index`, so the first generation's child index is the
// most significant. Each generation halves the cell width its offset is taken from.
// Units: m for the width and the positions, as OneParticle.
// Order: descendants are 0 to 8^generations - 1; consecutive indexes are children of one particle of the generation
//   before, the last digit varying fastest.
// Example: with generations 2, descendant 11 is child 3 of child 1 of the parent: its position is the parent's moved
//   by the offset of width H towards the high x side and the low y and z sides (the bits of 1), then by the offset of
//   width H / 2 towards the high x and y sides and the low z side (the bits of 3).
// Requires: 1 <= `generations` <= grid::kMaxSizeLevels - 1; `descendant_index` < ComputeDescendantCount(generations);
//   `parent_cell_width` is the width of the parent's own size level, positive and finite; the parent's fitted velocity
//   change is zero when its kCarriesFittedChange is off. Checked by assert; a release build does not check them.
// clang-tidy: the module fixes this signature: the parent, its width, the generations and the descendant index.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline OneParticle ComputeDescendant(
    const OneParticle& parent,
    double parent_cell_width,
    int generations,
    std::uint64_t descendant_index
) noexcept {
  assert(generations >= 1 && generations <= grid::kMaxSizeLevels - 1);
  assert(descendant_index < ComputeDescendantCount(generations));
  OneParticle descendant = parent;
  double cell_width = parent_cell_width;
  for (int generation = 0; generation < generations; ++generation) {
    const auto digit_shift = static_cast<unsigned>(3 * (generations - 1 - generation));
    const auto child_index = static_cast<int>((descendant_index >> digit_shift) & 7U);
    descendant = ComputeSplitChild(descendant, ComputeSplitOffset(cell_width), child_index);
    cell_width *= 0.5;
  }
  return descendant;
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// Computes the kinetic energy of a particle, the motion of its centre plus the motion its fitted velocity change adds
// over its spread: (m / 2) (|v|^2 + spread(width) |C|_F^2), in J, with spread = grid::ComputeCompleteWeightedSpread.
// Method: the squares of the velocity entries are added in the order x, y, z, and the squares of the nine entries of C
//   in the order xx, xy, xz, yx, ..., zz, the same order as ComputeSumOfSquares.
// Requires: `particle_cell_width` is the width of the particle's own size level; the fitted velocity change is zero
//   when kCarriesFittedChange is off.
FLUIDITY_CPU_AND_GPU constexpr double
ComputeParticleEnergy(const OneParticle& particle, double particle_cell_width) noexcept {
  const double speed_squared = (particle.velocity.x * particle.velocity.x) + (particle.velocity.y * particle.velocity.y)
      + (particle.velocity.z * particle.velocity.z);
  const double fitted_energy = grid::ComputeCompleteWeightedSpread(particle_cell_width)
      * split_and_merge_internal::ComputeSumOfSquares(particle.fitted_velocity_change);
  return 0.5 * particle.mass * (speed_squared + fitted_energy);
}

}  // namespace fluidity::particles
