// The particles' memory estimate: how many bytes the particle arrays need, array by array, before any buffer exists.
//
// Purpose: let the step add up the memory of its particles and compare it with the memory of the processor before it
//   builds anything, and let BuildParticles take exactly the memory the estimate names.
//
// Idea: one function, BuildParticlesArrayPlan, walks the settings material by material and lists every array that
//   BuildParticles takes as memory pieces: the array, the material it belongs to, how many items each buffer holds and
//   the entry that counts its bytes. BuildParticlesMemoryEstimate is that list without the extra columns, and
//   BuildParticles takes its pieces from the same list, so the estimate and the buffers cannot drift. Each entry stands
//   for whole buffers: `copies` is their number, and every copy is one memory piece of the run's block. An array that
//   the next step changes keeps two copies, the committed one and the one the try writes. Arrays that only a try uses
//   keep one, and so do the working buffers of grouping and the waiting list.
//   Example: one liquid takes 407 bytes for each particle of its limit: 2 x 179 for the committed and try copies of
//   its common arrays, 25 for the try (the velocity for this step and the removal mark), and 16 + 8 for the grouping
//   keys, the two orders and the regroup working array. Each cell block of the limit adds 2 x (8 + 256) + 2 bytes, and
//   a liquid adds 4 x 64 = 256 more for the count rule counts of its cell places (on both processors).
//
// Per particle of max_particle_count, from method paper <tab-particle-memory>:
//   committed + try (2 copies)  id 8, position 24, position_when_grouped 24, velocity for next step 24,
//                               fitted_velocity_change 72, mass 8, rest_volume 8, volume_ratio 8, flags 1,
//                               size_level 1; merge_wait_passes 1 (count rule: may be split and merged);
//                               ingredient_fractions 8 N (N above 1); springy_deformation 72;
//                               permanent_volume_change 8; plate_side 8
//   try only (1 copy)           velocity for this step 24, removal marks 1
//   working buffers (1 copy)    grouping keys 8 and two orders 4 + 4 (per particle of the limit plus the most waiting),
//                               regroup working array 8
// Per cell block of max_cell_blocks: group_begin 8 (one item more than the blocks), cell_begin 256, written marks 2
//   (try only).
// Once per Particles: the order buffers, the sum buffers, the lowest failing id (8) and the GPU failure
//   (sizeof(ParticlesFailure)). A material that may be split and merged also takes 4 bytes for each particle and 4 for
//   each cell place (max_particle_count and max_cell_blocks x 64), for the counts and places of the count rule's prefix
//   sums. When some material may be split and merged, the count rule's working records are once per Particles too: one
//   status record (sizeof(CountRuleStatus)) for each such material, one 8-byte number of new particles for each cell
//   block and such material, and two 8-byte energy partials for each cell block.
//
// Words:
//   memory estimate  the list of entries of a module or a run: every array it will allocate
//   entry            one line of a memory estimate: one array (or a group of identical arrays) and its size
//   waiting list     particles that were given an id and have no index yet
//   written marks    which arrays were written in this try, for each cell block
// Owns:    ParticlesArray, ParticlesArrayPlan, BuildParticlesArrayPlan, BuildParticlesMemoryEstimate
// Uses:    CPU-only guard (base/cpu_only.h), MemoryEstimateEntry (base/memory_count.h), ParticlesSettings
//          (particles/particles.h)
// Implementation uses: ComputeOrderBuffersSize (base/stable_order.h), ComputeSumBuffersSize (base/ordered_sums.h),
//          ParticlesFailure (particles/particles_error.h)
// Used by: the step's memory budget, BuildParticles and ApplyParticleLimits, which take one memory piece for each
//          entry, and the tests of the particles module
// Read:    docs/method-paper/fluidity-method.typ <sec-particles>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstdint>
#include <vector>

#include "fluidity/base/memory_count.h"
#include "fluidity/particles/particles.h"

namespace fluidity::particles {

// An array that BuildParticles takes as memory pieces. The first group is kept for each material with two copies, the
// second with one copy for a try, the third with one copy as working buffers (the count rule's two arrays of counts are
// of this group too); the last eight exist once for a whole Particles, four of them (the count rule's records) only
// when some material may be split and merged. A waiting list entry names the array of the first group that the waiting
// list holds too.
enum class ParticlesArray : std::uint8_t {
  kId,
  kPosition,
  kPositionWhenGrouped,
  kVelocityForNextStep,
  kFittedVelocityChange,
  kMass,
  kRestVolume,
  kVolumeRatio,
  kFlags,
  kSizeLevel,
  kMergeWaitPasses,
  kIngredientFractions,
  kSpringyDeformation,
  kPermanentVolumeChange,
  kPlateSide,
  kGroupBegin,
  kCellBegin,
  kVelocityForThisStep,
  kRemovalMarks,
  kWrittenMarks,
  kGroupingKeys,
  kFirstOrder,
  kSecondOrder,
  kRegroupWorkingArray,
  kCountRuleCounts,
  kCountRuleCellCounts,
  kOrderBuffers,
  kSumBuffers,
  kLowestFailingId,
  kRunOnFailure,
  kCountRuleStatuses,
  kCountRuleBlockItems,
  kCountRuleEnergyChange,
  kCountRuleEnergyLost,
};

// One step of the walk: an array, the material it belongs to, the items of each of its buffers and the entry that
// counts it.
struct ParticlesArrayPlan {
  ParticlesArray array = ParticlesArray::kId;
  bool is_waiting_list = false;  // The array is the waiting list's copy of `array`, sized by max_added_per_try.
  std::uint32_t material_index = 0;  // 0 for the arrays that exist once.
  // Values in each buffer of the entry. For the order buffers and the sum buffers: their max_count.
  std::uint64_t item_count = 0;
  MemoryEstimateEntry entry;
};

// Lists every array BuildParticles takes as a memory piece, in the order it takes them: material by material, each
// material's arrays as the per-particle table of the header comment lists them, then the arrays that exist once.
//
// Method: for each material, the committed + try arrays, then the try-only arrays, the working buffers, the waiting
//   list (every carried array except position_when_grouped and the velocity for this step) and, for a material
//   that may be split and merged, on both processors, the count rule counts of its particles and those of its cell
//   places. Then the order buffers, sized for the larger of the most particles one material groups at once
//   (max_particle_count + max_added_per_try) and the cell places of max_cell_blocks plus one, which a prefix sum
//   writes; the sum buffers, sized for the larger of the largest max_particle_count and max_cell_blocks; the lowest
//   failing id; the GPU failure.
//   Before the order buffers, when some material may be split and merged, come the count rule's statuses, numbers of
//   new particles for each block and two energy partials for each block.
//   ingredient_count is read as at most kMaxIngredientCount, so a settings value out of range still gives an estimate.
//   Each entry is CountedPer::kGivenCount, MemoryWhere::kRunOn and KeptFor::kWholeRun, except the try-only arrays,
//   which are KeptFor::kOneStepTry. The order buffers and the sum buffers are one entry of their exact bytes
//   (bytes_each 1).
// Example: one liquid lists 13 entries with two copies (its 11 arrays and group_begin and cell_begin), 3 try-only
//   entries, 4 working entries, 10 waiting list entries and the two entries of the count rule counts (one for the
//   particles, one for the cell places): 32 entries. Then come, for the liquid, the 4 entries of the count rule's
//   working records, and the 4 entries that exist once.
// Requires: nothing. Counts saturate instead of wrapping.
// Fails: never.
std::vector<ParticlesArrayPlan> BuildParticlesArrayPlan(const ParticlesSettings& settings);

// Builds the memory estimate of the particles `settings` describes: the entries of BuildParticlesArrayPlan, in the same
// order. BuildParticles hands out exactly these entries, one memory piece for each copy, so a RunMemory of
// ComputeRunMemoryBytes(estimate, {}, MemoryWhere::kRunOn) bytes is used up to the byte.
// Units: bytes, through ComputeMemoryBytes.
// Example: one liquid of 1,000 particles with no waiting list on a grid of room for 1 cell block: the entries add up
//   to 411 x 1,000 bytes for the particles (407 for its arrays and 4 for the count rule counts of the particles),
//   2 x (8 + 256) + 2 = 530 for the one block, plus 4 x 64 = 256 for the count rule counts of its cell places, 8 for
//   its new particles of the block and 2 x 8 for the energy partials, the order buffers and sum buffers of
//   ComputeOrderBuffersSize and ComputeSumBuffersSize, and the entries kept once: 200 for the status of the count
//   rule, 8 + 8 + 8 for the new particles and the two energies of the block (one block), and 8 + 24 for the lowest
//   failing id and the GPU failure.
// Requires: nothing. Fails: never.
std::vector<MemoryEstimateEntry> BuildParticlesMemoryEstimate(const ParticlesSettings& settings);

}  // namespace fluidity::particles
