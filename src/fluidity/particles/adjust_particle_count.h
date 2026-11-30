// The count rule: particles that are too large for their cell are split and those too small are merged, so every cell
// holds particles of its own size.
//
// Purpose: keep about eight particles of the cell's own size in every liquid cell after the cells were resized, and
//   report what the pass did, without changing the mass, volume or momentum that the particles carry.
//
// Idea: a particle's size level should be that of its active cell on the grid (the words "particle size follows the
//   cell"). A particle wider than its cell is split into eight children with the formulas of split_and_merge_math.h,
//   and in a cell of the smallest size level the split repeats until the descendants match the cell, so no too large
//   particle reaches the next transfer at the surface. The too small particles of one cell are cut into chunks (see
//   adjust_particle_count_steps.h): eight merge into one at once, two to seven wait for company and merge after
//   kMaxMergeWaitPasses passes, one stays. A merge is made only when the children's spread fits the merged cell (the
//   `gap` of the merge is above kMergeGapFloor). The parent of a split and the members of a merge are marked 255 in the
//   try's removal marks and the new particles wait in the try's waiting list with new ids; the next grouping of the
//   try drops the marked particles and places the new ones. A particle that matches its cell gets merge_wait_passes 0.
//   A material that keeps its count is never read or changed.
//   Example: one particle of size level 0 grouped in a cell of size level 1 gives split_count 1, eight waiting
//   children of size level 1 with ids first_id to first_id + 7, mass an eighth each, and removal mark 255 for the
//   parent. Eight close particles of size level 1 in a cell of size level 0 give merged_group_count 1, one waiting
//   particle of size level 0 with mass the sum, and removal mark 255 for the eight.
//
// Words:
//   too large   a particle whose size level is below that of its active cell: it is wider than the cell
//   too small   a particle whose size level is above that of its active cell
//   class       the too small particles of one cell with the same plate side, flags and size level
//   chunk       up to eight particles of one class that merge into one, wait for company, or, alone, stay
// Owns:    kMaxMergeWaitPasses, AdjustParticleCountResult, AdjustParticleCount, BuildCountRuleStackEstimate
// Uses:    CPU-only guard (base/cpu_only.h), StaggeredGrid (grid/staggered_grid.h), CellBlockRange (grid/grid_ids.h),
//          ParticlesTry (particles/particles_try.h), ParticlesFailure (particles/particles_error.h),
//          MemoryEstimateEntry (base/memory_count.h), RunOn (base/run_on.h)
// On both processors: the pass is a chain of launches over the steps of particles/adjust_particle_count_steps.h, each a
//   loop with one item for each particle, cell place or block; the GPU runs each loop as one thread for each item
//   (particles/adjust_particle_count_gpu.h), the CPU as a loop in order, so both processors cut, decide, write and add
//   up with the same functions. One item for each particle counts the descendants it makes and one for each active cell
//   counts its merged chunks; the host reads the tallies, checks the room and the ids, and makes the places with one
//   exclusive prefix sum of each count array; then the same items write their own places of the waiting list, their own
//   removal marks and their own merge_wait_passes. An item's place is a sum of integers, so the bytes do not depend on
//   the order of the threads, and the ids are block by block and inside a block material by material. The working
//   arrays are the storage's, counted in the memory estimate: the material's count_rule_counts (one entry for each
//   particle) and count_rule_cell_counts (one for each cell place), and, for all materials, a status record for each
//   material, one number of new particles for each block and material, and two energy partials for each block; the
//   order buffers serve the prefix sums. No run memory or GPU memory is allocated while a pass runs. The call may be
//   made with the grid and the particles on either processor, the same for both.
// Implementation uses: ComputeSplitGenerations, ComputeDescendant, ComputeParticleEnergy, ApplyToEachChunkOfRun,
//          ComputeIsMergeDue, ComputeDescendantTotal, ComputeRoomExcess (particles/adjust_particle_count_steps.h),
//          ComputeMergedParticle, ComputeMergedFractions (particles/split_and_merge_math.h), BuildFieldsToRead,
//          BuildMergeWaitPassesToChange (particles/particles_try.h, particles/particles_storage.h),
//          ComputeExclusivePrefixSum (base/stable_order.h), math::TreeSumOf (base/tree_sum.h)
// Used by: ResizeCells at every resize pass, and the tests of the particles module
// Read:    docs/method-paper/fluidity-method.typ <sec-particles>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstddef>
#include <cstdint>
#include <expected>

#include "fluidity/base/memory_count.h"
#include "fluidity/base/run_on.h"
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
  std::size_t merged_group_count = 0;  // Chunks merged into one particle.
  // Chunks left unmerged because their children's spread does not fit the merged cell; retried next pass.
  std::size_t skipped_too_spread_count = 0;
  // J, zero or more. Merges only: sum of their kinetic_energy_lost, per block in chunk order and then math::TreeSumOf
  // over the blocks in block order. For a class without kCarriesFittedChange the merged particle keeps no fitted part,
  // so the fitted energy of the merged particle counts as lost too.
  double kinetic_energy_lost = 0;
  // Candidates at the start of the pass: size_level != the size level of their active cell on grid.
  std::size_t mismatched_particle_count = 0;
  // Too small particles left after the pass in chunks of two to seven (waiting) and in chunks, of eight included, that
  // the `gap` test left unmerged.
  std::size_t waiting_particle_count = 0;
  std::size_t lone_particle_count = 0;  // Too small particles left alone in their chunk (cannot merge).
  // J, energy(after) - energy(before) over every split and merge: 0 up to rounding for splits, <= 0 for merges.
  double kinetic_energy_change = 0;
};

// Applies the count rule to every material that may be split and merged, in the given cell blocks of `grid`, the grid
// the try is grouped for: every particle whose size_level differs from its active cell's size level on grid is a
// candidate. Too large ones are split. The too small ones of a cell are cut into chunks that merge, wait or stay. Every
// other particle's merge_wait_passes becomes 0.
//
// Method: per material, per cell block of the range in block order, the particles of the block in grouped order (cell
//   place, then id). The try grouped for `grid` itself (a flag the grouping sets), so every particle lies in the block
//   of the cell its position is in, and the size level of its active cell is that of the block.
//   Splits: a too large particle splits ComputeSplitGenerations generations: in a cell of the smallest size level of
//   the frame, as many as the cell is smaller, so that the 8^k descendants of the last generation are made at once
//   (descendant order, the first generation's child index most significant); in any other cell one. Each descendant is
//   a split of a split by split_and_merge_math.h, with the parent's fitted velocity change read as zero when
//   kCarriesFittedChange is off (the children keep the parent's stored matrix and flags). The parent gets removal mark
//   255.
//   Merges: per active cell of the block in cell place order, ApplyToEachChunkOfRun cuts the too small particles into
//   chunks (classes in the order of their first member, each class in runs of eight by ascending id, the remainder
//   last). A chunk of eight is due now. In a chunk of two to seven every member's merge_wait_passes grows by one
//   (saturating at 255), and the chunk is due when its first member's count has reached kMaxMergeWaitPasses; a chunk
//   not due waits (waiting_particle_count). A particle alone grows its count likewise and stays
//   (lone_particle_count). A due chunk is merged by ComputeMergedParticle with the width of its particles' size level,
//   and the ingredient fractions by ComputeMergedFractions, when the `gap` of the merge is above kMergeGapFloor;
//   otherwise it is counted in skipped_too_spread_count and in waiting_particle_count, its members keep their counts
//   (a chunk of eight its old ones, a chunk of two to seven the increased ones) and it is tried again at the next
//   pass. The merged particle has size level one less, the class's flags and plate side, and merge_wait_passes 0; the
//   members get removal mark 255. The fitted velocity change of a class without kCarriesFittedChange is read as zero;
//   the merged particle stores the matrix the formula gives and keeps the flag off.
//   Places and ids: the new particles are written to the material's waiting list, after the particles already
//   waiting. Inside a block first the descendants of the parents in grouped order, then the merged particles in chunk
//   order; blocks in block order. The places come from an exclusive prefix sum of the number of particles each parent
//   and each merge makes; they are per material. The ids are consecutive from the try's next id block by block, and
//   inside a block material by material (each its descendants, then its merged particles), so the ids do not depend on
//   how the blocks are cut into ranges: calls over consecutive ranges, in block order, give the ids of one call over
//   their union, for any number of materials. Every check, the room and the ids included, is made for every material
//   before anything is written.
//   Energies: kinetic_energy_change is, per block, the sum over its splits in grouped order of the energy of the
//   descendants minus that of the parent, then minus the kinetic_energy_lost of its merges in chunk order, and then
//   math::TreeSumOf over the block partials in block order; the partial of a block adds the materials in order,
//   each its splits then its merges. Integer counts are sums over blocks. The CPU and the GPU give the same bits for
//   every number of the result: one function adds each block's partial in one order, and the build forbids contraction
//   of multiply and add on both processors.
//   Across range cuts the arrays, ids and counts are equal bytes; the energies are equal within the float
//   tolerance, |a - b| <= floor + 1e-13 max(|a|, |b|), since each call tree-sums its own blocks and the caller adds
//   the calls; the cut test takes as floor 1e-13 times the largest energy of its case.
// Units: J for the energies.
// Order: new particles are in id order in the waiting list (see Places and ids); blocks in block order.
// Example: see the file header.
// Requires: GroupParticlesByBlock ran in this same try for `grid` (its grid version) and no stage moved, added or
//   removed a particle since (a move after the grouping is not detected; the call reads the particles as grouped);
//   `grid` and the particles are on one processor, which is the CPU or the GPU. A grouping
//   that an earlier try committed does not do: particles may have moved since, so group again first. A block is
//   adjusted once between two groupings: the try keeps a byte for every block, set by a successful call for its range
//   and cleared by each successful grouping. Calls may follow each other over other blocks (a range cut into pieces),
//   but a call over a block already adjusted is stale, whatever the first call did there.
// Fails: kBadInput          `grid` is not on the processor of the particles, or `cell_blocks` is not inside the blocks
//                           of the try's grouping, or is empty while the grouping has a block
//        kGroupingStale     this try did not group (the grouping is an earlier try's), or it grouped for another grid
//                           version than `grid`'s (material 0, magnitude 0), or a block of the range was
//                           adjusted since the grouping (material 0; magnitude the blocks adjusted in the range), or
//                           a particle of the range is marked (material_index; magnitude the particles marked)
//        kTooManyParticles  the new particles do not fit the material's waiting list (max_added_per_try), or the
//                           material would have more than max_particle_count particles after the next grouping: the
//                           particles it holds that no split or merge replaces, plus the waiting ones, plus the new
//                           ones (material_index; magnitude the excess over the first limit that fails, in that
//                           order). The waiting-list check also holds the new particles of a material below 2^32 - 1,
//                           the width of the counts and places, because BuildParticles bounds
//                           max_particle_count + max_added_per_try by 2^32 - 1
//        kIdsExhausted      the new ids would pass the largest 64-bit number (material 0; magnitude the try's next
//                           id)
//        kRunOnCallFailed   a GPU call failed (the particles are on the GPU)
//        kInternalFault     a read of the arrays, the removal marks or the prefix sum failed in a way no call
//                           produces; also when the try's adjusted-block array does not have one byte per block of the
//                           grouping, or the storage lacks a working record for the range, or a pass would make
//                           more than 2^32 - 1 new particles of a material past the room checks, which no call
//                           produces
//        No failure of a pass is kOutOfMemory: the prefix sum allocates nothing.
//        Every check is made before the first write, and no run memory or GPU memory is allocated while the pass runs
//        (the host builds small lists of one entry for each material or block), so a failure leaves the try unchanged:
//        nothing waits that did not before, no id was given, no mark or merge_wait_passes was written, and no block is
//        marked adjusted. The exception is a failure of the merge_wait_passes arrays or of a launch or a read after
//        them (kRunOnCallFailed, or kInternalFault from the arrays): the arrays may be partly written and written marks
//        may be set, so the caller rejects the try.
// Read: docs/method-paper/fluidity-method.typ <sec-particles>
std::expected<AdjustParticleCountResult, ParticlesFailure>
AdjustParticleCount(ParticlesTry& particles_try, const grid::StaggeredGrid& grid, grid::CellBlockRange cell_blocks);

// Builds the estimate entry of the stack the GPU's count rule needs: "particles: GPU stack of the count rule",
// kGivenCount, kWholeRun, MemoryWhere::kDriverStack, the local bytes per thread of its largest GPU function
// (bytes_each) for every thread the GPU can hold at once (given_count: threads per multiprocessor x multiprocessors).
// For RunOn::kCpu the entry counts nothing. A plan that runs the count rule on the GPU adds this entry to the
// estimate of the particles; the driver keeps one stack, so the plan's total takes the largest driver-stack entry of
// its modules, not their sum (base/memory_count.h).
//
// Method: the thread that decides a chunk keeps its eight particles and the merge made from them as locals, more than
//   the driver's default stack of 1,024 B per thread (particles/adjust_particle_count_gpu.h states the bytes), and the
//   driver gives each resident thread that stack. The bytes per thread come from the compiled functions
//   (cudaFuncGetAttributes). BuildParticles reserves the stack at setup when the particles are on the GPU and a
//   material may be split and merged, so a GPU too full for it fails there with kOutOfMemory. A plan that runs the
//   count rule and the contact stage on the GPU adds both entries, this one and BuildContactStackEstimate's.
// Example: 55,296 resident threads of a 36-multiprocessor sm_120 card, times the bytes per thread of the compiled
//   function (kCountRuleStackBytes at most). RunOn::kCpu: 0.
// Fails: kRunOnCallFailed  RunOn::kGpu cannot run (CheckCanRunOn), or a query of the GPU failed.
std::expected<MemoryEstimateEntry, ParticlesFailure> BuildCountRuleStackEstimate(RunOn run_on);

}  // namespace fluidity::particles
