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
//   The GPU half runs the pass as launches over the steps at the end of this file, each a loop with one thread for
//   each item: counting steps for each particle and each cell place, two exclusive prefix sums of the counts (one for
//   the descendants of each particle, one for the merged particles of each cell place), then writing steps for each
//   particle and each cell place that write only the places the sums give them. A cell's chunks are made by one thread
//   (ApplyToEachChunkOfRun), whatever the number of particles of the cell and however the particles fall into thread
//   blocks. The CPU runs the same steps in a loop over the items, so both processors cut, decide, write and add up with
//   one coding. The merge of a chunk is worked out in each launch that needs it (the counting step, the energy step,
//   the writing step) from the values of before the pass: only the writing launches write, and a writing thread reads
//   what it writes before it writes it, so no thread keeps the merge.
//
// Words:
//   generation  one split of a particle into eight, so k generations give 8^k descendants
//   descendant  one of the particles a parent turns into after all its generations
//   run         the particles of one active cell, as the grouping places them: ascending id
//   class       the too small particles of one run with one plate side, flags and size level
//   chunk       up to eight particles of one class that merge into one, wait, or stay alone
//   tally       the counts one counting step adds to the status record of the pass
// Owns:    kReplacedRemovalMark, ComputeSplitGenerations, ComputeDescendantCount, ComputeDescendant,
//          ComputeParticleEnergy, kNoChunk, kMaxChunkMembers, CellRun, ComputeCellChunks, ComputeIncreasedWaitPasses,
//          ComputeIsMergeDue, CountRuleStatus, ApplyStatusSum, ComputeDescendantTotal, kNewParticleTotalCeiling,
//          kLargestNewParticleCountPerMaterial, RoomOfMaterial, ComputeRoomExcess, CountRuleInputs,
//          CountRuleOutputs, CountRulePlaces, FindBlockOffsetOfParticle, ToBlockSizeLevel, CellRunBounds, FindCellRun,
//          ApplyToEachChunkOfRun, ChunkKind, ChunkDecision, ComputeNewMemberWaitPasses, ToOneParticle,
//          ComputeChunkDecision, ApplyToEachDecidedChunkOfCell, ComputeParticleCountAt, ComputeCellCountAt,
//          ComputeDescendantsBefore, ComputeMergesBefore, ComputeBlockBeginRank, ComputeNewParticlesOfBlock,
//          CopyWhenCarried, ComputeSplitEnergyChange, WriteDescendantsToWaitingList, WriteMergedParticleToWaitingList,
//          ApplyParticleWriteAt, ApplyCellWriteAt, ApplyBlockEnergiesAt
// Uses:    FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h), ParticleSizeLevel and ParticleFields
//          (particles/particle_fields.h), SizeLevel, CellBlockIndex, kCellPlacesPerBlock and kMaxSizeLevels
//          (grid/grid_ids.h), GridTables, ToSizeLevel and ComputeCellWidth (grid/grid_tables.h),
//          ComputeCompleteWeightedSpread (grid/weight_curve.h), OneParticle, MergedParticle, ComputeSplitOffset,
//          ComputeSplitChild, ComputeMergedParticle, ComputeMergedFractions and kMergeGapFloor
//          (particles/split_and_merge_math.h), ComputeSumOfSquares (split_and_merge_internal of the same header),
//          PlateSide (contact/solid_shapes.h)
// Used by: AdjustParticleCount on the CPU, its GPU half, and the tests of the count rule
// Read:    docs/method-paper/fluidity-method.typ <sec-particles>

#pragma once

#include <cassert>
#include <cstddef>
#include <cstdint>

#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/base/mat3.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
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
// the cell, and returns the number of chunks of the cell. The pass itself cuts with ApplyToEachChunkOfRun, which keeps
// a frame of fixed size; this function is the reference the tests compare it with.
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

// ---- The GPU half's per-item steps ----------------------------------------------------------------------------------
//
// One pass over a range of cell blocks is a chain of launches, each a loop over one of the steps below. Counting steps
// (one thread for each particle, one for each cell place) write the number of particles each thread will make and add
// their tallies to a status record; the host reads the record and checks the room; two exclusive prefix sums turn the
// counts into places; writing steps (again one thread for each particle and one for each cell place) write their own
// places of the waiting list, their own removal marks and their own merge_wait_passes. No thread reads what another
// thread of the same launch writes, and no step adds floating-point numbers across threads.

// A tally of one pass over one material. The counting steps return one for each item and the loop adds them with
// integer additions, which give the same total in any order. Every field is a count of particles unless it says
// chunks or parents.
struct CountRuleStatus {
  std::uint64_t marked_particle_count = 0;  // Particles of the range whose removal mark is not 0.
  std::uint64_t mismatched_particle_count = 0;  // Candidates: size level differs from the cell's.
  std::uint64_t split_parent_count = 0;  // Particles that split (parents).
  // Parents by generations: entry g is the number of parents that split g generations (entries 1 to
  // grid::kMaxSizeLevels - 1; entry 0 stays 0). ComputeDescendantTotal turns them into the number of descendants.
  // A plain array, since GPU code cannot call std::array's member functions.
  // NOLINTNEXTLINE(modernize-avoid-c-arrays)
  std::uint64_t split_parent_count_by_generation[grid::kMaxSizeLevels] = {};
  std::uint64_t merged_chunk_count = 0;  // Chunks (not particles) that merge.
  std::uint64_t merged_member_count = 0;  // Particles the merges replace.
  std::uint64_t skipped_chunk_count = 0;  // Chunks (not particles) whose merge the `gap` test turned down.
  std::uint64_t waiting_particle_count = 0;
  std::uint64_t lone_particle_count = 0;
  // Particles whose merge_wait_passes after the pass differs from the one before it.
  std::uint64_t changed_wait_passes_count = 0;
};

// Adds `part` to `total`, field by field.
FLUIDITY_CPU_AND_GPU inline void ApplyStatusSum(CountRuleStatus& total, const CountRuleStatus& part) noexcept {
  total.marked_particle_count += part.marked_particle_count;
  total.mismatched_particle_count += part.mismatched_particle_count;
  total.split_parent_count += part.split_parent_count;
  for (int generations = 0; generations < grid::kMaxSizeLevels; ++generations) {
    total.split_parent_count_by_generation[generations] += part.split_parent_count_by_generation[generations];
  }
  total.merged_chunk_count += part.merged_chunk_count;
  total.merged_member_count += part.merged_member_count;
  total.skipped_chunk_count += part.skipped_chunk_count;
  total.waiting_particle_count += part.waiting_particle_count;
  total.lone_particle_count += part.lone_particle_count;
  total.changed_wait_passes_count += part.changed_wait_passes_count;
}

// A count of new particles never grows past this, so adding the counts of many parents or materials cannot wrap, and a
// total that passes it is far above any room: 2^60.
inline constexpr std::uint64_t kNewParticleTotalCeiling = std::uint64_t{1} << 60U;

// The most new particles (descendants and merged particles) one material may make in one pass: the counts and places of
// the prefix sums are 32-bit. No pass of a Particles reaches it: BuildParticles keeps max_particle_count +
// max_added_per_try within 2^32 - 1, so the waiting-list check of ComputeRoomExcess already holds the new particles of
// a material below it. The count of one parent saturates at this number.
inline constexpr std::uint64_t kLargestNewParticleCountPerMaterial = 0xFFFFFFFFULL;

// Computes the number of descendants of all the parents of `tally`, saturating at kNewParticleTotalCeiling: the sum
// over the generation counts g of (parents that split g generations) x 8^g. It is what a loop that adds 8^g for each
// parent, saturating after each addition, gives, in any order of the parents. Example: 3 parents of 1 generation and 2
// of 2 generations: 3 x 8 + 2 x 64 = 152. One parent of 11 generations:
//   8^11 = 8,589,934,592, above the 32-bit counts of a thread.
FLUIDITY_CPU_AND_GPU inline std::uint64_t ComputeDescendantTotal(const CountRuleStatus& tally) noexcept {
  std::uint64_t total = 0;
  for (int generations = 1; generations < grid::kMaxSizeLevels; ++generations) {
    const std::uint64_t descendants_of_parent = ComputeDescendantCount(generations);
    const std::uint64_t parent_count = tally.split_parent_count_by_generation[generations];
    const std::uint64_t term = parent_count > kNewParticleTotalCeiling / descendants_of_parent
        ? kNewParticleTotalCeiling
        : parent_count * descendants_of_parent;
    total = total + term < kNewParticleTotalCeiling ? total + term : kNewParticleTotalCeiling;
  }
  return total;
}

// What the try holds of one material and what it may hold, for the room check of one pass. Counts of particles.
struct RoomOfMaterial {
  std::uint64_t waiting_count = 0;  // Particles in the waiting list now.
  std::uint64_t removal_mark_count = 0;  // Entries of removal_marks that are not 0: replaced by earlier calls.
  std::uint64_t particle_count = 0;  // Particles in the try's arrays.
  std::uint64_t max_added_per_try = 0;  // The waiting list's size.
  std::uint64_t max_particle_count = 0;  // The particles of the material after the next grouping.
};

// What ComputeRoomExcess found for one material in one pass.
struct RoomCheck {
  double excess = 0;  // Particles over the first limit that failed, in the order of the checks; 0 when they fit.
  bool is_beyond_32_bit_counts = false;  // The new particles passed kLargestNewParticleCountPerMaterial.
};

// Gives the excess over the room for the new particles of one material in one pass, or 0 when they fit. Checks in this
// order: the waiting list holds max_added_per_try particles; the grouping that follows keeps the particles no split or
// merge replaces, the waiting ones and the new ones, which must stay within max_particle_count; and the new particles
// of the pass are at most kLargestNewParticleCountPerMaterial. The first check that fails gives its excess.
// The third check cannot fail for the room of a Particles: BuildParticles rejects settings whose
// max_particle_count + max_added_per_try is above 2^32 - 1, so the first check already keeps the new particles below
// it. A caller treats is_beyond_32_bit_counts as an internal fault.
// Units: particles.
// Requires: `new_particle_total` is at most kNewParticleTotalCeiling; `replaced_by_this_pass` is the number of parents
//   and merged members of the pass, at most the particles of the try.
// NOLINTBEGIN(bugprone-easily-swappable-parameters): two counts of particles, as the callers name them.
inline RoomCheck
ComputeRoomExcess(std::uint64_t new_particle_total, std::uint64_t replaced_by_this_pass, const RoomOfMaterial& room) {
  const std::uint64_t waiting_after = room.waiting_count + new_particle_total;
  if (waiting_after > room.max_added_per_try) {
    return {.excess = static_cast<double>(waiting_after - room.max_added_per_try)};
  }
  const std::uint64_t replaced_total = room.removal_mark_count + replaced_by_this_pass;
  const std::uint64_t particles_after = room.particle_count - replaced_total + waiting_after;
  if (particles_after > room.max_particle_count) {
    return {.excess = static_cast<double>(particles_after - room.max_particle_count)};
  }
  if (new_particle_total > kLargestNewParticleCountPerMaterial) {
    return {
        .excess = static_cast<double>(new_particle_total - kLargestNewParticleCountPerMaterial),
        .is_beyond_32_bit_counts = true,
    };
  }
  return {};
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// What the steps read of one material for a range of cell blocks. Every pointer is on the processor that runs the
// step.
struct CountRuleInputs {
  // The material's arrays for the range, as BuildFieldsToRead gives them: the newest values, group_begin and
  // cell_begin counted from the range's first block.
  ParticleFields fields{};
  const std::uint8_t* removal_marks = nullptr;  // One byte for each particle of the material.
  grid::GridTables tables{};  // For the size level of each block and the frame.
  int smallest_size_level = 0;  // size_level_count - 1 of the frame.
  std::uint8_t max_merge_wait_passes = 0;  // kMaxMergeWaitPasses.
};

// Where the steps write. A null pointer means the material does not carry the array.
struct CountRuleOutputs {
  // The waiting list's arrays: an item of the list is a place; the first free item is `first_item` of CountRulePlaces.
  std::uint64_t* waiting_id = nullptr;
  Vec3* waiting_position = nullptr;
  Vec3* waiting_velocity_for_next_step = nullptr;
  Mat3* waiting_fitted_velocity_change = nullptr;
  double* waiting_mass = nullptr;
  double* waiting_rest_volume = nullptr;
  double* waiting_volume_ratio = nullptr;
  std::uint8_t* waiting_flags = nullptr;
  ParticleSizeLevel* waiting_size_level = nullptr;
  std::uint8_t* waiting_merge_wait_passes = nullptr;
  double* waiting_ingredient_fractions = nullptr;
  Mat3* waiting_springy_deformation = nullptr;
  double* waiting_permanent_volume_change = nullptr;
  contact::PlateSide* waiting_plate_side = nullptr;
  std::uint8_t* removal_marks = nullptr;  // One byte for each particle of the material.
  // The try's merge_wait_passes for the whole material, or null when no value of the range changes: then nothing is
  // written to it. Aliasing: this is the same buffer as input.fields.merge_wait_passes whenever every block of the
  // range was already written in this try, so the steps read and write one array. That is safe: a
  // thread writes merge_wait_passes only of the particles it owns (the particle of a particle thread, the particles
  // of the chunks of a cell thread), reads those values before it writes them, and no other thread of its launch reads
  // them; the counting and energy launches, which read every value, run before the writing launches.
  std::uint8_t* merge_wait_passes_to_write = nullptr;
};

// Where the new particles of one material go. The counts of the two prefix sums are exclusive: particle_places[i] is
// the number of descendants of the particles before particle i of the range, and cell_places[c] the number of merged
// particles of the cell places before cell place c of the range.
struct CountRulePlaces {
  const std::uint32_t* particle_places = nullptr;  // One entry for each particle of the range.
  const std::uint32_t* cell_places = nullptr;  // 64 entries for each block of the range.
  // The sum of all descendant counts: the entry after the last of particle_places. It is ComputeDescendantTotal of the
  // pass's tally, which is below the cap of a thread's count whenever the room check has passed.
  std::uint64_t descendant_total = 0;
  std::uint64_t merged_total = 0;  // The sum of all merge counts: the entry after the last of cell_places.
  // The ids given before the material's first particle of each block, counted from first_id: the new particles of
  // earlier blocks of every material and of earlier materials in this block. Entry [block_offset * id_stride +
  // material_rank].
  const std::uint64_t* block_id_offsets = nullptr;
  std::uint32_t id_stride = 0;  // The number of materials of the pass that may be split and merged.
  std::uint32_t material_rank = 0;  // Which of them this one is.
  std::uint64_t first_id = 0;  // The try's next id before the pass.
  std::size_t first_item = 0;  // The items of the waiting list in use before the pass.
};

// Finds the block of the range that holds particle `particle` (whole-material index): the last block offset whose
// group_begin is not above it, skipping empty blocks.
// Requires: group_begin[0] <= particle < group_begin[block_count].
// NOLINTBEGIN(bugprone-easily-swappable-parameters): an array, a block count and a particle index, as the callers name
// them.
FLUIDITY_CPU_AND_GPU inline std::uint32_t FindBlockOffsetOfParticle(
    const std::uint64_t* group_begin,
    std::uint32_t block_count,
    std::uint64_t particle
) noexcept {
  std::uint32_t low = 0;
  std::uint32_t high = block_count;
  while (low < high) {
    const std::uint32_t middle = low + ((high - low) / 2);
    if (group_begin[middle + 1] <= particle) {
      low = middle + 1;
    } else {
      high = middle;
    }
  }
  return low;
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// The size level of the cells of block `block_offset` of the range.
FLUIDITY_CPU_AND_GPU inline grid::SizeLevel
ToBlockSizeLevel(const CountRuleInputs& input, std::uint32_t block_offset) noexcept {
  return grid::ToSizeLevel(
      input.tables,
      grid::CellBlockIndex{.value = input.fields.cell_blocks.first_block + block_offset}
  );
}

// The particles of one active cell: whole-material indexes begin to end - 1, in grouped order.
struct CellRunBounds {
  std::uint64_t begin = 0;
  std::uint64_t end = 0;
};

// Finds the run of cell place `place` of block `block_offset`: a place ends where the next place of the block begins,
// and the last place at the end of the block's particles.
// NOLINTBEGIN(bugprone-easily-swappable-parameters): a block offset and a place in the block, as the callers name them.
FLUIDITY_CPU_AND_GPU inline CellRunBounds
FindCellRun(const CountRuleInputs& input, std::uint32_t block_offset, std::uint32_t place) noexcept {
  const ParticleFields& fields = input.fields;
  const std::uint64_t block_begin = fields.group_begin[block_offset];
  const std::uint64_t block_end = fields.group_begin[block_offset + 1];
  const std::uint32_t* block_cell_begin =
      fields.cell_begin + (static_cast<std::size_t>(block_offset) * grid::kCellPlacesPerBlock);
  const bool is_last_place = place + 1 >= static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  return {
      .begin = block_begin + block_cell_begin[place],
      .end = is_last_place ? block_end : block_begin + block_cell_begin[place + 1],
  };
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// Calls on_chunk(chunk_number, member_positions, member_count) for each chunk of `run` in chunk order: the classes in
// the order of their first member, each class in chunks of eight in run order, the remainder last. member_positions
// holds member_count run positions in run order. The chunks are the ones ComputeCellChunks numbers.
//
// Method: for each too small particle with no earlier too small particle of its class, one sweep over the rest of the
//   run lists the class's members and calls on_chunk for each eight of them and for the remainder. The visit keeps
//   eight positions and two counters whatever the length of the run, so a GPU thread has a frame of fixed size. The
//   cost is the number of classes times the run length, squared at worst, which is small for the particles a cell
//   holds.
// Requires: as ComputeCellChunks.
template <typename OnChunk>
FLUIDITY_CPU_AND_GPU void
ApplyToEachChunkOfRun(const CellRun& run, grid::SizeLevel cell_size_level, OnChunk&& on_chunk) {
  const int cell_value = static_cast<int>(cell_size_level);
  const auto is_same_class = [&run](std::uint32_t first_position, std::uint32_t second_position) {
    const bool is_same_plate_side =
        run.plate_side == nullptr || run.plate_side[first_position] == run.plate_side[second_position];
    return run.size_level[first_position] == run.size_level[second_position]
        && run.flags[first_position] == run.flags[second_position] && is_same_plate_side;
  };
  std::uint32_t chunk_number = 0;
  for (std::uint32_t leader = 0; leader < run.particle_count; ++leader) {
    if (static_cast<int>(ToSizeLevel(run.size_level[leader])) <= cell_value) {
      continue;
    }
    bool has_earlier_member = false;
    for (std::uint32_t earlier = 0; earlier < leader && !has_earlier_member; ++earlier) {
      has_earlier_member = is_same_class(earlier, leader);
    }
    if (has_earlier_member) {
      continue;
    }
    // A plain array, since GPU code cannot call std::array's member functions.
    // NOLINTNEXTLINE(modernize-avoid-c-arrays)
    std::uint32_t member_positions[kMaxChunkMembers];
    std::uint32_t member_count = 0;
    for (std::uint32_t position = leader; position < run.particle_count; ++position) {
      if (!is_same_class(leader, position)) {
        continue;
      }
      member_positions[member_count] = position;
      member_count += 1;
      if (member_count == kMaxChunkMembers) {
        on_chunk(chunk_number, member_positions, member_count);
        chunk_number += 1;
        member_count = 0;
      }
    }
    if (member_count != 0) {
      on_chunk(chunk_number, member_positions, member_count);
      chunk_number += 1;
    }
  }
}

// What happens to one chunk of too small particles.
enum class ChunkKind : std::uint8_t {
  kLone,  // One particle: stays, its count grows.
  kWaiting,  // Two to seven, not due: they wait.
  kSkipped,  // Due, but the `gap` of the merge is not above kMergeGapFloor: they count as waiting and are tried again.
  kMerged,  // Due, and merged.
};

// The decision on one chunk, with the merge of a chunk that merges.
struct ChunkDecision {
  ChunkKind kind = ChunkKind::kLone;
  MergedParticle merged{};  // Set for kMerged.
  // J. The merge's loss; for a class without kCarriesFittedChange it also holds the energy of the stored matrix, which
  // the merged particle keeps no use for. Set for kMerged.
  double kinetic_energy_lost = 0;
};

// Gives the merge_wait_passes a member of a chunk of `member_count` has after the pass: one more for a chunk of one to
// seven, the old count for a chunk of eight (it keeps it until it merges, or when the `gap` test turns the merge down).
FLUIDITY_CPU_AND_GPU constexpr std::uint8_t
ComputeNewMemberWaitPasses(std::uint32_t member_count, std::uint8_t wait_passes) noexcept {
  return member_count < kMaxChunkMembers ? ComputeIncreasedWaitPasses(wait_passes) : wait_passes;
}

// Builds the values of a particle as the formulas of split_and_merge_math.h read them: the fitted velocity change is
// zero for a particle without kCarriesFittedChange.
FLUIDITY_CPU_AND_GPU inline OneParticle ToOneParticle(const ParticleFields& fields, std::size_t particle) noexcept {
  const bool carries_fitted_change = (fields.flags[particle] & kCarriesFittedChange) != 0;
  return {
      .position = fields.position[particle],
      .velocity = fields.velocity.for_next_step[particle],
      .fitted_velocity_change = carries_fitted_change ? fields.fitted_velocity_change[particle] : Mat3{},
      .mass = fields.mass[particle],
      .rest_volume = fields.rest_volume[particle],
      .volume_ratio = fields.volume_ratio[particle],
  };
}

// Decides what happens to the chunk whose particles have the whole-material indexes member_indexes[0 ..
// member_count - 1] (ascending id): the same decision as the CPU's, from the same formulas. A chunk of one stays. A
// chunk of two to seven is due when its first member's count, after this pass's increase, has reached
// max_merge_wait_passes; a chunk of eight is due. A due chunk merges (ComputeMergedParticle with the width of the
// members' size level) when the `gap` of the merge is above kMergeGapFloor.
// Requires: 1 <= member_count <= 8; the members are of one class and too small for their cell.
FLUIDITY_CPU_AND_GPU inline ChunkDecision ComputeChunkDecision(
    const CountRuleInputs& input,
    const std::size_t* member_indexes,
    std::uint32_t member_count
) noexcept {
  ChunkDecision decision;
  if (member_count == 1) {
    decision.kind = ChunkKind::kLone;
    return decision;
  }
  const ParticleFields& fields = input.fields;
  const std::size_t first_member = member_indexes[0];
  const std::uint8_t first_wait_passes_after = ComputeIncreasedWaitPasses(fields.merge_wait_passes[first_member]);
  if (!ComputeIsMergeDue(member_count, first_wait_passes_after, input.max_merge_wait_passes)) {
    decision.kind = ChunkKind::kWaiting;
    return decision;
  }
  // A plain array, since GPU code cannot call std::array's member functions.
  // NOLINTNEXTLINE(modernize-avoid-c-arrays)
  OneParticle children[kMaxChunkMembers];
  for (std::uint32_t member = 0; member < member_count; ++member) {
    children[member] = ToOneParticle(fields, member_indexes[member]);
  }
  const double child_cell_width =
      grid::ComputeCellWidth(input.tables.frame, ToSizeLevel(fields.size_level[first_member]));
  decision.merged = ComputeMergedParticle(children, static_cast<int>(member_count), child_cell_width);
  if (decision.merged.gap <= kMergeGapFloor) {
    decision.kind = ChunkKind::kSkipped;
    return decision;
  }
  decision.kind = ChunkKind::kMerged;
  decision.kinetic_energy_lost = decision.merged.kinetic_energy_lost;
  if ((fields.flags[first_member] & kCarriesFittedChange) == 0) {
    // The merged particle keeps no fitted part, so the energy of its stored matrix is lost too: the fitted term of the
    // energy formula alone, (m / 2) spread(2h) |C|_F^2.
    const double merged_cell_width = child_cell_width * 2.0;
    const double stored_matrix_spread_energy = grid::ComputeCompleteWeightedSpread(merged_cell_width)
        * split_and_merge_internal::ComputeSumOfSquares(decision.merged.particle.fitted_velocity_change);
    decision.kinetic_energy_lost += 0.5 * decision.merged.particle.mass * stored_matrix_spread_energy;
  }
  return decision;
}

// Visits the chunks of the too small particles of one active cell, in chunk order, and calls on_decided(member_indexes,
// member_count, decision) for each: the whole-material indexes of the members, ascending, and ComputeChunkDecision's
// decision. A cell with no particle, or none too small, calls nothing. Requires: block_offset is below the range's
// block count and place below 64.
template <typename OnDecided>
FLUIDITY_CPU_AND_GPU void ApplyToEachDecidedChunkOfCell(
    const CountRuleInputs& input,
    std::uint32_t block_offset,
    std::uint32_t place,
    OnDecided&& on_decided
) {
  const CellRunBounds bounds = FindCellRun(input, block_offset, place);
  if (bounds.end <= bounds.begin) {
    return;
  }
  const ParticleFields& fields = input.fields;
  const CellRun run = {
      .size_level = fields.size_level + bounds.begin,
      .flags = fields.flags + bounds.begin,
      .plate_side = fields.plate_side == nullptr ? nullptr : fields.plate_side + bounds.begin,
      .particle_count = static_cast<std::uint32_t>(bounds.end - bounds.begin),
  };
  const auto visit_chunk = [&](std::uint32_t, const std::uint32_t* member_positions, std::uint32_t member_count) {
    // A plain array, since GPU code cannot call std::array's member functions.
    // NOLINTNEXTLINE(modernize-avoid-c-arrays)
    std::size_t member_indexes[kMaxChunkMembers];
    for (std::uint32_t member = 0; member < member_count; ++member) {
      member_indexes[member] = static_cast<std::size_t>(bounds.begin) + member_positions[member];
    }
    const ChunkDecision decision = ComputeChunkDecision(input, member_indexes, member_count);
    on_decided(member_indexes, member_count, decision);
  };
  ApplyToEachChunkOfRun(run, ToBlockSizeLevel(input, block_offset), visit_chunk);
}

// The counting step of one particle: item `particle_rank` of the range. Writes the number of descendants the particle
// makes (0 when it does not split, capped at kLargestNewParticleCountPerMaterial) to particle_counts[particle_rank]
// and returns the tally of the particle: whether its removal mark is set, whether its size level differs from its
// cell's, and its split with its generations. The cap changes no place that is used: a pass whose descendants
// (ComputeDescendantTotal) pass the cap is rejected before any count becomes a place.
// Requires: particle_rank is below fields.particle_count; particle_counts has an entry for it.
FLUIDITY_CPU_AND_GPU inline CountRuleStatus ComputeParticleCountAt(
    const CountRuleInputs& input,
    std::size_t particle_rank,
    std::uint32_t* particle_counts
) noexcept {
  const ParticleFields& fields = input.fields;
  const std::size_t particle = static_cast<std::size_t>(fields.group_begin[0]) + particle_rank;
  CountRuleStatus tally;
  tally.marked_particle_count = (input.removal_marks != nullptr && input.removal_marks[particle] != 0) ? 1 : 0;
  const std::uint32_t block_offset =
      FindBlockOffsetOfParticle(fields.group_begin, fields.cell_blocks.block_count, particle);
  const grid::SizeLevel cell_size_level = ToBlockSizeLevel(input, block_offset);
  const ParticleSizeLevel particle_size_level = fields.size_level[particle];
  particle_counts[particle_rank] = 0;
  if (ToSizeLevel(particle_size_level) == cell_size_level) {
    // A particle that matches its cell waits for no company.
    tally.changed_wait_passes_count = fields.merge_wait_passes[particle] != 0 ? 1 : 0;
    return tally;
  }
  tally.mismatched_particle_count = 1;
  const int generations = ComputeSplitGenerations(particle_size_level, cell_size_level, input.smallest_size_level);
  if (generations == 0) {
    return tally;
  }
  const std::uint64_t descendant_count = ComputeDescendantCount(generations);
  const std::uint64_t capped_count =
      descendant_count < kLargestNewParticleCountPerMaterial ? descendant_count : kLargestNewParticleCountPerMaterial;
  particle_counts[particle_rank] = static_cast<std::uint32_t>(capped_count);
  tally.split_parent_count = 1;
  tally.split_parent_count_by_generation[generations] = 1;
  return tally;
}

// The counting step of one cell place: item `cell_rank` of the range (block offset * 64 + place). Writes the number of
// chunks that merge to cell_counts[cell_rank] and returns the tally of the cell's too small particles: lone, waiting,
// skipped and merged ones, and those whose merge_wait_passes changes.
// Requires: cell_rank is below 64 times the range's block count; cell_counts has an entry for it.
FLUIDITY_CPU_AND_GPU inline CountRuleStatus
ComputeCellCountAt(const CountRuleInputs& input, std::size_t cell_rank, std::uint32_t* cell_counts) noexcept {
  const auto block_offset = static_cast<std::uint32_t>(cell_rank / grid::kCellPlacesPerBlock);
  const auto place = static_cast<std::uint32_t>(cell_rank % grid::kCellPlacesPerBlock);
  const ParticleFields& fields = input.fields;
  CountRuleStatus tally;
  std::uint32_t merge_count = 0;
  ApplyToEachDecidedChunkOfCell(
      input,
      block_offset,
      place,
      [&](const std::size_t* member_indexes, std::uint32_t member_count, const ChunkDecision& decision) {
        for (std::uint32_t member = 0; member < member_count; ++member) {
          const std::uint8_t old_wait_passes = fields.merge_wait_passes[member_indexes[member]];
          const std::uint8_t new_wait_passes = ComputeNewMemberWaitPasses(member_count, old_wait_passes);
          tally.changed_wait_passes_count += new_wait_passes != old_wait_passes ? 1 : 0;
        }
        switch (decision.kind) {
          case ChunkKind::kLone:
            tally.lone_particle_count += 1;
            break;
          case ChunkKind::kWaiting:
            tally.waiting_particle_count += member_count;
            break;
          case ChunkKind::kSkipped:
            tally.skipped_chunk_count += 1;
            tally.waiting_particle_count += member_count;
            break;
          case ChunkKind::kMerged:
            tally.merged_chunk_count += 1;
            tally.merged_member_count += member_count;
            merge_count += 1;
            break;
        }
      }
  );
  cell_counts[cell_rank] = merge_count;
  return tally;
}

// The number of descendants of the particles before particle rank `particle_rank` of the range; `particle_rank` equal
// to the range's particle count gives the total.
FLUIDITY_CPU_AND_GPU inline std::uint64_t ComputeDescendantsBefore(
    const CountRuleInputs& input,
    const CountRulePlaces& places,
    std::uint64_t particle_rank
) noexcept {
  return particle_rank < input.fields.particle_count ? places.particle_places[particle_rank] : places.descendant_total;
}

// The number of merged particles of the cell places before cell rank `cell_rank` of the range; the cell rank 64 times
// the block count gives the total.
FLUIDITY_CPU_AND_GPU inline std::uint64_t
ComputeMergesBefore(const CountRuleInputs& input, const CountRulePlaces& places, std::uint64_t cell_rank) noexcept {
  const std::uint64_t cell_count = std::uint64_t{input.fields.cell_blocks.block_count} * grid::kCellPlacesPerBlock;
  return cell_rank < cell_count ? places.cell_places[cell_rank] : places.merged_total;
}

// Gives the particles of the range, counted from its first, before the first particle of block `block_offset`; the
// block count gives the number of particles of the range.
FLUIDITY_CPU_AND_GPU inline std::uint64_t
ComputeBlockBeginRank(const CountRuleInputs& input, std::uint32_t block_offset) noexcept {
  return input.fields.group_begin[block_offset] - input.fields.group_begin[0];
}

// The number of new particles the material makes in block `block_offset` of the range: its descendants and its merged
// particles. The host turns these, for every block and material, into the id offsets of CountRulePlaces.
FLUIDITY_CPU_AND_GPU inline std::uint64_t ComputeNewParticlesOfBlock(
    const CountRuleInputs& input,
    const CountRulePlaces& places,
    std::uint32_t block_offset
) noexcept {
  const std::uint64_t descendants =
      ComputeDescendantsBefore(input, places, ComputeBlockBeginRank(input, block_offset + 1))
      - ComputeDescendantsBefore(input, places, ComputeBlockBeginRank(input, block_offset));
  const std::uint64_t merges =
      ComputeMergesBefore(input, places, std::uint64_t{block_offset + 1} * grid::kCellPlacesPerBlock)
      - ComputeMergesBefore(input, places, std::uint64_t{block_offset} * grid::kCellPlacesPerBlock);
  return descendants + merges;
}

// Copies `count` values from source[from..] to target[to..] when the material carries the array: both pointers are
// then non-null.
// NOLINTBEGIN(bugprone-easily-swappable-parameters): two start indexes and a count, as the callers name them.
template <typename Value>
FLUIDITY_CPU_AND_GPU inline void
CopyWhenCarried(const Value* source, std::size_t from, Value* target, std::size_t to, std::size_t count) noexcept {
  if (source == nullptr || target == nullptr) {
    return;
  }
  for (std::size_t offset = 0; offset < count; ++offset) {
    target[to + offset] = source[from + offset];
  }
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// Gives the energy change of the split of `particle` after `generations` generations: the energies of its descendants
// added in descendant order, minus the energy of the parent, in J. Writes nothing.
// NOLINTBEGIN(bugprone-easily-swappable-parameters): a particle index and a generation count, as the callers name them.
FLUIDITY_CPU_AND_GPU inline double
ComputeSplitEnergyChange(const CountRuleInputs& input, std::size_t particle, int generations) noexcept {
  const ParticleFields& fields = input.fields;
  const OneParticle parent_values = ToOneParticle(fields, particle);
  const double parent_cell_width = grid::ComputeCellWidth(input.tables.frame, ToSizeLevel(fields.size_level[particle]));
  double descendant_cell_width = parent_cell_width;
  for (int generation = 0; generation < generations; ++generation) {
    descendant_cell_width *= 0.5;
  }
  const std::uint64_t descendant_count = ComputeDescendantCount(generations);
  double descendant_energy_sum = 0;
  for (std::uint64_t descendant_index = 0; descendant_index < descendant_count; ++descendant_index) {
    const OneParticle descendant = ComputeDescendant(parent_values, parent_cell_width, generations, descendant_index);
    descendant_energy_sum += ComputeParticleEnergy(descendant, descendant_cell_width);
  }
  return descendant_energy_sum - ComputeParticleEnergy(parent_values, parent_cell_width);
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// Writes the descendants of `particle` to the waiting list items first_item.. with the ids first_id.., in descendant
// order: ComputeDescendant of the parent for the position, velocity, mass, rest volume and volume ratio; the parent's
// stored matrix, flags, fractions and the other arrays copied; the size level raised by `generations`;
// merge_wait_passes 0.
// NOLINTBEGIN(bugprone-easily-swappable-parameters): a particle, its generations, a first item and a first id, as the
// callers name them.
FLUIDITY_CPU_AND_GPU inline void WriteDescendantsToWaitingList(
    const CountRuleInputs& input,
    const CountRuleOutputs& outputs,
    std::size_t particle,
    int generations,
    std::size_t first_item,
    std::uint64_t first_id
) noexcept {
  const ParticleFields& fields = input.fields;
  const OneParticle parent_values = ToOneParticle(fields, particle);
  const ParticleSizeLevel parent_size_level = fields.size_level[particle];
  const double parent_cell_width = grid::ComputeCellWidth(input.tables.frame, ToSizeLevel(parent_size_level));
  const auto descendant_size_level =
      static_cast<ParticleSizeLevel>(static_cast<std::uint8_t>(parent_size_level) + generations);
  const std::uint64_t descendant_count = ComputeDescendantCount(generations);
  const std::size_t ingredient_count = fields.ingredient_count;
  for (std::uint64_t descendant_index = 0; descendant_index < descendant_count; ++descendant_index) {
    const OneParticle descendant = ComputeDescendant(parent_values, parent_cell_width, generations, descendant_index);
    const std::size_t item = first_item + static_cast<std::size_t>(descendant_index);
    outputs.waiting_id[item] = first_id + descendant_index;
    outputs.waiting_position[item] = descendant.position;
    outputs.waiting_velocity_for_next_step[item] = descendant.velocity;
    outputs.waiting_fitted_velocity_change[item] = fields.fitted_velocity_change[particle];
    outputs.waiting_mass[item] = descendant.mass;
    outputs.waiting_rest_volume[item] = descendant.rest_volume;
    outputs.waiting_volume_ratio[item] = descendant.volume_ratio;
    outputs.waiting_flags[item] = fields.flags[particle];
    outputs.waiting_size_level[item] = descendant_size_level;
    if (outputs.waiting_merge_wait_passes != nullptr) {
      outputs.waiting_merge_wait_passes[item] = 0;
    }
    CopyWhenCarried(
        fields.ingredient_fractions,
        particle * ingredient_count,
        outputs.waiting_ingredient_fractions,
        item * ingredient_count,
        ingredient_count
    );
    CopyWhenCarried(fields.springy_deformation, particle, outputs.waiting_springy_deformation, item, 1);
    CopyWhenCarried(fields.permanent_volume_change, particle, outputs.waiting_permanent_volume_change, item, 1);
    CopyWhenCarried(fields.plate_side, particle, outputs.waiting_plate_side, item, 1);
  }
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// Writes the merged particle of a chunk that merges to the waiting list item `item` with the id `id`: the values of
// decision.merged; the flags, plate side and the arrays a merge does not change are the first member's, which are the
// class's; the fractions are ComputeMergedFractions of the members' fractions weighted by their current volumes; the
// size level is one less; merge_wait_passes is 0.
FLUIDITY_CPU_AND_GPU inline void WriteMergedParticleToWaitingList(
    const CountRuleInputs& input,
    const CountRuleOutputs& outputs,
    const std::size_t* member_indexes,
    std::uint32_t member_count,
    const ChunkDecision& decision,
    std::size_t item,
    std::uint64_t id
) noexcept {
  const ParticleFields& fields = input.fields;
  const std::size_t first_member = member_indexes[0];
  const OneParticle& merged = decision.merged.particle;
  outputs.waiting_id[item] = id;
  outputs.waiting_position[item] = merged.position;
  outputs.waiting_velocity_for_next_step[item] = merged.velocity;
  outputs.waiting_fitted_velocity_change[item] = merged.fitted_velocity_change;
  outputs.waiting_mass[item] = merged.mass;
  outputs.waiting_rest_volume[item] = merged.rest_volume;
  outputs.waiting_volume_ratio[item] = merged.volume_ratio;
  outputs.waiting_flags[item] = fields.flags[first_member];
  outputs.waiting_size_level[item] = ComputeBiggerSizeLevel(fields.size_level[first_member]);
  if (outputs.waiting_merge_wait_passes != nullptr) {
    outputs.waiting_merge_wait_passes[item] = 0;
  }
  const std::size_t ingredient_count = fields.ingredient_count;
  if (fields.ingredient_fractions != nullptr && outputs.waiting_ingredient_fractions != nullptr) {
    // Plain arrays, since GPU code cannot call std::array's member functions.
    // NOLINTBEGIN(modernize-avoid-c-arrays)
    double member_fractions[kMaxChunkMembers * kMaxIngredientCount];
    double member_current_volumes[kMaxChunkMembers];
    double merged_fractions[kMaxIngredientCount];
    // NOLINTEND(modernize-avoid-c-arrays)
    for (std::uint32_t member = 0; member < member_count; ++member) {
      const std::size_t index = member_indexes[member];
      member_current_volumes[member] = fields.volume_ratio[index] * fields.rest_volume[index];
      for (std::size_t ingredient = 0; ingredient < ingredient_count; ++ingredient) {
        member_fractions[(member * ingredient_count) + ingredient] =
            fields.ingredient_fractions[(index * ingredient_count) + ingredient];
      }
    }
    ComputeMergedFractions(
        member_fractions,
        member_current_volumes,
        static_cast<int>(member_count),
        fields.ingredient_count,
        merged_fractions
    );
    for (std::size_t ingredient = 0; ingredient < ingredient_count; ++ingredient) {
      outputs.waiting_ingredient_fractions[(item * ingredient_count) + ingredient] = merged_fractions[ingredient];
    }
  }
  CopyWhenCarried(fields.springy_deformation, first_member, outputs.waiting_springy_deformation, item, 1);
  CopyWhenCarried(fields.permanent_volume_change, first_member, outputs.waiting_permanent_volume_change, item, 1);
  CopyWhenCarried(fields.plate_side, first_member, outputs.waiting_plate_side, item, 1);
}

// The writing step of one particle: item `particle_rank` of the range. A particle that matches its cell gets
// merge_wait_passes 0; a too large one keeps its count, gets removal mark kReplacedRemovalMark and writes its
// descendants to the waiting list; a too small one is left to the step of its cell. Writes only the entries of this
// particle and the waiting list items its place and its generations name.
//
// Where: the first descendant is item places.first_item + particle_places[particle_rank] + the merged particles of the
//   earlier blocks, and its id places.first_id + the ids given before the block + the descendants of the earlier
//   particles of the block.
// Requires: the counting steps ran for the whole range and the prefix sums are in `places`; no other step of this
//   launch writes the entries named above.
FLUIDITY_CPU_AND_GPU inline void ApplyParticleWriteAt(
    const CountRuleInputs& input,
    const CountRulePlaces& places,
    const CountRuleOutputs& outputs,
    std::size_t particle_rank
) noexcept {
  const ParticleFields& fields = input.fields;
  const std::size_t particle = static_cast<std::size_t>(fields.group_begin[0]) + particle_rank;
  const std::uint32_t block_offset =
      FindBlockOffsetOfParticle(fields.group_begin, fields.cell_blocks.block_count, particle);
  const grid::SizeLevel cell_size_level = ToBlockSizeLevel(input, block_offset);
  const ParticleSizeLevel particle_size_level = fields.size_level[particle];
  const int generations = ComputeSplitGenerations(particle_size_level, cell_size_level, input.smallest_size_level);
  const bool is_too_small = ToSizeLevel(particle_size_level) != cell_size_level && generations == 0;
  if (is_too_small) {
    return;
  }
  if (outputs.merge_wait_passes_to_write != nullptr) {
    const bool is_matching = ToSizeLevel(particle_size_level) == cell_size_level;
    outputs.merge_wait_passes_to_write[particle] = is_matching ? std::uint8_t{0} : fields.merge_wait_passes[particle];
  }
  if (generations == 0) {
    return;
  }
  const std::uint64_t descendants_before = ComputeDescendantsBefore(input, places, particle_rank);
  const std::uint64_t merges_before_block =
      ComputeMergesBefore(input, places, std::uint64_t{block_offset} * grid::kCellPlacesPerBlock);
  const std::uint64_t descendants_before_block =
      ComputeDescendantsBefore(input, places, ComputeBlockBeginRank(input, block_offset));
  const std::uint64_t block_id_offset =
      places.block_id_offsets[(std::size_t{block_offset} * places.id_stride) + places.material_rank];
  const std::size_t first_item = places.first_item + static_cast<std::size_t>(descendants_before + merges_before_block);
  const std::uint64_t first_id = places.first_id + block_id_offset + (descendants_before - descendants_before_block);
  WriteDescendantsToWaitingList(input, outputs, particle, generations, first_item, first_id);
  outputs.removal_marks[particle] = kReplacedRemovalMark;
}

// The writing step of one cell place: item `cell_rank` of the range. For each too small particle of the cell it writes
// its new merge_wait_passes; for each chunk that merges it writes the merged particle to the waiting list and marks
// the members kReplacedRemovalMark. Writes only the entries of this cell's particles and its own merged particles'
// items.
//
// Where: the k-th merged particle of the cell is item places.first_item + the descendants of the blocks up to this one
//   + the merged particles of the cell places before this one + k, and its id the same count from the ids given before
//   the block.
// Requires: as ApplyParticleWriteAt.
FLUIDITY_CPU_AND_GPU inline void ApplyCellWriteAt(
    const CountRuleInputs& input,
    const CountRulePlaces& places,
    const CountRuleOutputs& outputs,
    std::size_t cell_rank
) noexcept {
  const auto block_offset = static_cast<std::uint32_t>(cell_rank / grid::kCellPlacesPerBlock);
  const auto place = static_cast<std::uint32_t>(cell_rank % grid::kCellPlacesPerBlock);
  const ParticleFields& fields = input.fields;
  const std::uint64_t descendants_up_to_block =
      ComputeDescendantsBefore(input, places, ComputeBlockBeginRank(input, block_offset + 1));
  const std::uint64_t descendants_in_block =
      descendants_up_to_block - ComputeDescendantsBefore(input, places, ComputeBlockBeginRank(input, block_offset));
  const std::uint64_t merges_before_cell = ComputeMergesBefore(input, places, cell_rank);
  const std::uint64_t merges_in_block_before_cell =
      merges_before_cell - ComputeMergesBefore(input, places, std::uint64_t{block_offset} * grid::kCellPlacesPerBlock);
  const std::uint64_t block_id_offset =
      places.block_id_offsets[(std::size_t{block_offset} * places.id_stride) + places.material_rank];
  std::uint64_t merge_rank = 0;
  ApplyToEachDecidedChunkOfCell(
      input,
      block_offset,
      place,
      [&](const std::size_t* member_indexes, std::uint32_t member_count, const ChunkDecision& decision) {
        if (outputs.merge_wait_passes_to_write != nullptr) {
          for (std::uint32_t member = 0; member < member_count; ++member) {
            const std::size_t index = member_indexes[member];
            outputs.merge_wait_passes_to_write[index] =
                ComputeNewMemberWaitPasses(member_count, fields.merge_wait_passes[index]);
          }
        }
        if (decision.kind != ChunkKind::kMerged) {
          return;
        }
        const std::size_t item =
            places.first_item + static_cast<std::size_t>(descendants_up_to_block + merges_before_cell + merge_rank);
        const std::uint64_t id =
            places.first_id + block_id_offset + descendants_in_block + merges_in_block_before_cell + merge_rank;
        WriteMergedParticleToWaitingList(input, outputs, member_indexes, member_count, decision, item, id);
        for (std::uint32_t member = 0; member < member_count; ++member) {
          outputs.removal_marks[member_indexes[member]] = kReplacedRemovalMark;
        }
        merge_rank += 1;
      }
  );
}

// The energy step of one block: item `block_offset` of the range. Continues the block's two partials, which hold what
// the materials before this one made of them: adds, to the change, the energy change of each split in grouped order,
// then, for each merge in chunk order, subtracts its loss from the change and adds it to the lost. The CPU adds the
// same numbers in the same order, so the partials are its partials.
// Requires: the merge_wait_passes the steps read are those from before the pass; energy_change and energy_lost have an
//   entry for the block.
// NOLINTBEGIN(bugprone-easily-swappable-parameters): the two partial arrays of the block energies, in the order of the
// header.
FLUIDITY_CPU_AND_GPU inline void ApplyBlockEnergiesAt(
    const CountRuleInputs& input,
    std::uint32_t block_offset,
    double* energy_change,
    double* energy_lost
) noexcept {
  const ParticleFields& fields = input.fields;
  const grid::SizeLevel cell_size_level = ToBlockSizeLevel(input, block_offset);
  double block_change = energy_change[block_offset];
  double block_lost = energy_lost[block_offset];
  for (std::uint64_t particle = fields.group_begin[block_offset]; particle < fields.group_begin[block_offset + 1];
       ++particle) {
    const int generations =
        ComputeSplitGenerations(fields.size_level[particle], cell_size_level, input.smallest_size_level);
    if (generations != 0) {
      block_change += ComputeSplitEnergyChange(input, static_cast<std::size_t>(particle), generations);
    }
  }
  for (std::uint32_t place = 0; place < grid::kCellPlacesPerBlock; ++place) {
    ApplyToEachDecidedChunkOfCell(
        input,
        block_offset,
        place,
        [&](const std::size_t*, std::uint32_t, const ChunkDecision& decision) {
          if (decision.kind == ChunkKind::kMerged) {
            block_change -= decision.kinetic_energy_lost;
            block_lost += decision.kinetic_energy_lost;
          }
        }
    );
  }
  energy_change[block_offset] = block_change;
  energy_lost[block_offset] = block_lost;
}
// NOLINTEND(bugprone-easily-swappable-parameters)

}  // namespace fluidity::particles
