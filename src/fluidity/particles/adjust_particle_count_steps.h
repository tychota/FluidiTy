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
//   The too small particles of one active cell are cut into chunks by one visit of the cell's run, which is in
//   grouped order (ascending id). A class is the particles of the run with one plate side, flags and size level; the
//   classes are in the order of their first member, which is the order of their lowest ids since the run ascends. Each
//   class is cut into runs of eight in run order, the remainder last, and the chunks are numbered class by class.
//   The visit keeps nothing but the chunk number it writes for each particle of the run, so a GPU thread can run it
//   on the run of its cell. A chunk of eight merges at once; a chunk of two to seven merges once its first member has
//   waited kMaxMergeWaitPasses passes (counting this pass); a chunk of one stays.
//   Example: eleven too small particles of one class, ids 1 to 11, are chunk 0 (ids 1 to 8) and chunk 1 (ids 9 to
//   11). When ids 2 and 5 have another plate side, the first class is ids 1, 3, 4, 6 to 11 (chunk 0 holds ids 1, 3, 4,
//   6, 7, 8, 9, 10 and chunk 1 holds id 11) and the second class is chunk 2 (ids 2 and 5).
//
// Words:
//   generation  one split of a particle into eight, so k generations give 8^k descendants
//   descendant  one of the particles a parent turns into after all its generations
//   run         the particles of one active cell, as the grouping places them: ascending id
//   class       the too small particles of one run with one plate side, flags and size level
//   chunk       up to eight particles of one class that merge into one, wait, or stay alone
// Owns:    kReplacedRemovalMark, ComputeSplitGenerations, ComputeDescendantCount, ComputeDescendant,
//          ComputeParticleEnergy, kNoChunk, kMaxChunkMembers, CellRun, ComputeCellChunks, ComputeIncreasedWaitPasses,
//          ComputeIsMergeDue
// Uses:    FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h), ParticleSizeLevel (particles/particle_fields.h), SizeLevel and
//          kMaxSizeLevels (grid/grid_ids.h), ComputeCompleteWeightedSpread (grid/weight_curve.h), OneParticle,
//          ComputeSplitOffset and ComputeSplitChild (particles/split_and_merge_math.h), ComputeSumOfSquares
//          (split_and_merge_internal of the same header), PlateSide (contact/solid_shapes.h)
// Used by: AdjustParticleCount on the CPU, its GPU half, and the tests of the count rule
// Read:    docs/method-paper/fluidity-method.typ <sec-particles>

#pragma once

#include <cassert>
#include <cstdint>

#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/contact/solid_shapes.h"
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

// The chunk number of a particle that is in no chunk: it matches its cell, or it is too large.
inline constexpr std::uint32_t kNoChunk = 0xFFFFFFFFU;

// Most particles of one chunk.
inline constexpr std::uint32_t kMaxChunkMembers = 8;

// The arrays of one active cell's run that the chunk visit reads. Each pointer is that of the run's first particle.
struct CellRun {
  const ParticleSizeLevel* size_level = nullptr;
  const std::uint8_t* flags = nullptr;
  // Null when the material carries no plate side: all its particles then have the same one.
  const contact::PlateSide* plate_side = nullptr;
  std::uint32_t particle_count = 0;  // The run's length.
};

// Writes, for each particle of `run`, the number of the chunk it belongs to, or kNoChunk when it is not too small for
// the cell, and returns the number of chunks of the cell.
//
// Method: for each particle in run order that is too small and has no earlier particle of its class, a class starts.
//   One sweep over the run per class, from the class's first member to the end of the run, numbers the members of
//   the class 0, 1, 2, ... in run order and gives member j the chunk number first_chunk_of_class + j / 8. The next
//   class starts at first_chunk_of_class + the members rounded up to a multiple of 8, divided by 8. Classes therefore
//   come in the order of their first member, which is the order of the ids, and a class of n members is ceil(n / 8)
//   chunks, the last holding the remainder.
// Order: chunk numbers grow with the class, then with the run position inside the class.
// Requires: `chunk_number` has room for run.particle_count entries and does not alias the run's arrays; the run is in
//   ascending id (the grouping's order), which this function does not check.
// Example: a run of ten particles in a cell of size level 1, the third of size level 1 and the other nine of size level
//   2 with one plate side and one flags value: the third gets kNoChunk, the first eight of the nine are chunk 0 and
//   the ninth is chunk 1; the function returns 2.
// Cost: the number of classes times the run length, which is small for the particles a cell holds.
FLUIDITY_CPU_AND_GPU inline std::uint32_t
ComputeCellChunks(const CellRun& run, grid::SizeLevel cell_size_level, std::uint32_t* chunk_number) noexcept {
  const int cell_value = static_cast<int>(cell_size_level);
  const auto is_same_class = [&run](std::uint32_t first, std::uint32_t second) {
    const bool is_same_plate_side = run.plate_side == nullptr || run.plate_side[first] == run.plate_side[second];
    return run.size_level[first] == run.size_level[second] && run.flags[first] == run.flags[second]
        && is_same_plate_side;
  };
  for (std::uint32_t index = 0; index < run.particle_count; ++index) {
    chunk_number[index] = kNoChunk;
  }
  std::uint32_t chunk_count = 0;
  for (std::uint32_t leader = 0; leader < run.particle_count; ++leader) {
    const bool is_too_small = static_cast<int>(ToSizeLevel(run.size_level[leader])) > cell_value;
    if (!is_too_small || chunk_number[leader] != kNoChunk) {
      continue;
    }
    std::uint32_t member_count = 0;
    for (std::uint32_t index = leader; index < run.particle_count; ++index) {
      if (is_same_class(leader, index)) {
        chunk_number[index] = chunk_count + (member_count / kMaxChunkMembers);
        member_count += 1;
      }
    }
    chunk_count += (member_count + kMaxChunkMembers - 1) / kMaxChunkMembers;
  }
  return chunk_count;
}

// Adds one pass to a merge_wait_passes value, saturating at 255.
FLUIDITY_CPU_AND_GPU constexpr std::uint8_t ComputeIncreasedWaitPasses(std::uint8_t wait_passes) noexcept {
  return wait_passes == 255 ? wait_passes : static_cast<std::uint8_t>(wait_passes + 1U);
}

// Says whether a chunk of `member_count` (2 to 8) too small particles merges in this pass, before the `gap` test: eight
// do; two to seven do when the merge_wait_passes of the chunk's first member, after this pass's increase, is at least
// `max_wait_passes`.
// Example: 3 members whose first has waited 15 passes before this one: its count after the increase is 16, so with
//   max_wait_passes 16 the chunk merges. With 14 it does not.
FLUIDITY_CPU_AND_GPU constexpr bool ComputeIsMergeDue(
    std::uint32_t member_count,
    std::uint8_t first_member_wait_passes_after_increase,
    std::uint8_t max_wait_passes
) noexcept {
  return member_count >= kMaxChunkMembers || first_member_wait_passes_after_increase >= max_wait_passes;
}

}  // namespace fluidity::particles
