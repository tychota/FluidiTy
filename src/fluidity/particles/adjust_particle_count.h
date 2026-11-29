// The count rule: particles that are too large for their cell are split, so every cell holds particles of its own size.
//
// Purpose: keep about eight particles of the cell's own size in every liquid cell after the cells were resized, and
//   report what the pass did, without changing the mass, volume, momentum or kinetic energy that the particles carry.
//
// Idea: a particle's size level should be that of its active cell on the grid (the words "particle size follows the
//   cell"). A particle wider than its cell is split into eight children with the formulas of split_and_merge_math.h,
//   and in a cell of the smallest size level the split repeats until the descendants match the cell, so no too large
//   particle reaches the next transfer at the surface. The parent is marked 255 in the try's removal marks and its
//   descendants wait in the try's waiting list with new ids; the next grouping of the try drops the parent and places
//   the descendants. A particle that matches its cell gets merge_wait_passes 0. The too small particles are counted
//   as mismatched and left as they are in this version, so no merge is made and every merge count of the result is 0.
//   A material that keeps its count is never read or changed.
//   Example: one particle of size level 0 grouped in a cell of size level 1 gives split_count 1, eight waiting
//   children of size level 1 with ids first_id to first_id + 7, mass an eighth each, and removal mark 255 for the
//   parent.
//
// Words:
//   too large   a particle whose size level is below that of its active cell: it is wider than the cell
//   too small   a particle whose size level is above that of its active cell
// Owns:    kMaxMergeWaitPasses, AdjustParticleCountResult, AdjustParticleCount
// Uses:    CPU-only guard (base/cpu_only.h), StaggeredGrid (grid/staggered_grid.h), CellBlockRange (grid/grid_ids.h),
//          ParticlesTry (particles/particles_try.h), ParticlesFailure (particles/particles_error.h)
// Implementation uses: ComputeSplitGenerations, ComputeDescendant, ComputeParticleEnergy
//          (particles/adjust_particle_count_steps.h), BuildFieldsToRead, BuildMergeWaitPassesToChange
//          (particles/particles_try.h, particles/particles_storage.h), ComputeExclusivePrefixSum
//          (base/stable_order.h), math::TreeSumOf (base/tree_sum.h)
// Used by: ResizeCells at every resize pass, and the tests of the particles module
// Read:    docs/method-paper/fluidity-method.typ <sec-particles>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstddef>
#include <cstdint>
#include <expected>

#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/particles_try.h"

namespace fluidity::particles {

// Passes a group of two to seven too small particles waits for an eighth before it is merged anyway.
// Starting value: about 16 committed steps, since ResizeCells runs once per committed step.
inline constexpr std::uint8_t kMaxMergeWaitPasses = 16;

// Counts are integer sums of block partials; energies are block partials then math::TreeSum over blocks.
struct AdjustParticleCountResult {
  std::size_t split_count = 0;  // Particles split (a repeated split of one particle counts once).
  std::size_t merged_group_count = 0;
  // Chunks left unmerged because their children's spread does not fit the merged cell; retried next pass.
  std::size_t skipped_too_spread_count = 0;
  double kinetic_energy_lost = 0;  // J, zero or more. Merges only: sum of their kinetic_energy_lost.
  // Candidates at the start of the pass: size_level != the size level of their active cell on grid.
  std::size_t mismatched_particle_count = 0;
  // Too small particles left after the pass in chunks of two to seven (waiting, or left unmerged for their spread).
  std::size_t waiting_particle_count = 0;
  std::size_t lone_particle_count = 0;  // Too small particles left alone in their chunk (cannot merge).
  // J, energy(after) - energy(before) over every split and merge: 0 up to rounding for splits, <= 0 for merges.
  double kinetic_energy_change = 0;
};

// Applies the count rule to every material that may be split and merged, in the given cell blocks of `grid`, the grid
// the try is grouped for: every particle whose size_level differs from its active cell's size level on grid is split
// (too large); every other particle's merge_wait_passes becomes 0. Too small particles are only counted in this
// version. The result's merge counts and kinetic_energy_lost are 0.
//
// Method: per material, per cell block of the range in block order, the particles of the block in grouped order (cell
//   place, then id). The try grouped for `grid` itself (a flag the grouping sets), so every particle lies in the block
//   of the cell its position is in, and the size level of its active cell is that of the block. A too large particle
//   splits ComputeSplitGenerations generations: in a cell of the smallest size level of the frame, as many as the cell
//   is smaller, so that the 8^k descendants of the last generation are made at once (descendant order, the first
//   generation's child index most significant); in any other cell one. Each descendant is a split of a split by
//   split_and_merge_math.h, with the parent's fitted velocity change read as zero when kCarriesFittedChange is off (the
//   children keep the parent's stored matrix and flags). The parent gets removal mark 255. Children are written to the
//   material's waiting list, at the places that come from an exclusive prefix sum of the parents' descendant counts, in
//   grouped order, after the particles already waiting; they get consecutive new ids from the try's next id, materials
//   in order, so a pass over blocks 0..n - 1 in one call gives the ids in block order. Every check, the room and the
//   ids included, is made for every material before anything is written. kinetic_energy_change is, per block, the sum
//   over its splits in grouped order of the energy of the descendants minus that of the parent, and then
//   math::TreeSumOf over the block partials in block order; the partial of a block adds the materials in order. Integer
//   counts are sums over blocks.
// Units: J for the energies.
// Order: split descendants of one parent have consecutive ids in descendant order; parents are in grouped order, and
//   blocks in block order.
// Example: see the file header.
// Requires: GroupParticlesByBlock ran in this same try for `grid` (its grid version) and no stage moved, added or
//   removed a particle since, and nothing waits or is marked; `grid` and the particles are on the CPU. A grouping that
//   an earlier try committed does not do: particles may have moved since, so group again first.
// Fails: kBadInput          `grid` is not on the CPU, or `cell_blocks` is not inside the blocks of the try's grouping,
//                           or is empty while the grouping has a block (A116)
//        kGroupingStale     this try did not group (the grouping is an earlier try's), or it grouped for another grid
//                           version than `grid`'s (material 0, magnitude 0), or a particle waits or is marked
//                           (material_index; magnitude the particles that wait plus the marks set)
//        kTooManyParticles  the descendants do not fit the material's waiting list (max_added_per_try), or the
//                           material would have more than max_particle_count particles after the next grouping: the
//                           particles it holds that no split replaces, plus the waiting ones, plus the descendants
//                           (material_index; magnitude the excess)
//        kIdsExhausted      the new ids would pass the largest 64-bit number (material 0; magnitude the try's next
//                           id)
//        kRunOnCallFailed   the particles are on the GPU
//        kInternalFault, kOutOfMemory  a read of the arrays, the removal marks or the prefix sum failed in a way no
//                           call produces, or the memory of the prefix sum could not be had (magnitude the bytes
//                           asked)
//        On failure the try is unchanged: nothing waits that did not before, no id was given, no mark or
//        merge_wait_passes was written.
// Read: docs/method-paper/fluidity-method.typ <sec-particles>
std::expected<AdjustParticleCountResult, ParticlesFailure>
AdjustParticleCount(ParticlesTry& particles_try, const grid::StaggeredGrid& grid, grid::CellBlockRange cell_blocks);

}  // namespace fluidity::particles
