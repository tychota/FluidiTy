#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/stable_order.h"
#include "fluidity/base/tree_sum.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/weight_curve.h"
#include "fluidity/particles/adjust_particle_count.h"
#include "fluidity/particles/adjust_particle_count_steps.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/particles_error_message.h"
#include "fluidity/particles/particles_storage.h"
#include "fluidity/particles/particles_try.h"
#include "fluidity/particles/split_and_merge_math.h"

namespace fluidity::particles {
namespace {

// A count of descendants never grows past this, so adding the counts of many parents cannot wrap, and a total that
// passes it is far above any room.
constexpr std::uint64_t kDescendantTotalCeiling = std::uint64_t{1} << 60U;

// The cell places of one block.
constexpr std::size_t kPlacesPerBlock = static_cast<std::size_t>(grid::kCellPlacesPerBlock);

// One particle the pass splits.
struct SplitParent {
  std::size_t particle_index = 0;  // Whole-material index, as ParticleFields gives it.
  std::uint32_t block_offset = 0;  // The block's place in the range: block - first_block.
  int generations = 0;  // 1 or more.
};

// One chunk of two to eight too small particles that the pass merges.
struct MergeChunk {
  std::uint32_t block_offset = 0;  // The block's place in the range: block - first_block.
  std::uint32_t member_count = 0;  // 2 to 8.
  std::array<std::size_t, kMaxChunkMembers> member_indexes{};  // Whole-material indexes, ascending id.
  MergedParticle merged{};
  // J: what the merge loses. For a class without kCarriesFittedChange the merged particle keeps no fitted part, so
  // the fitted energy ComputeMergedParticle keeps counts as lost here (design 5.6 item 4).
  double kinetic_energy_lost = 0;
};

// What the pass found out about one material, before anything is written.
struct MaterialPlan {
  ParticleFields fields{};
  std::vector<SplitParent> split_parents;  // In grouped order.
  std::vector<MergeChunk> merge_chunks;  // In block order, then cell place, then chunk number.
  // The ingredient fractions of each merged particle, ingredient_count entries per chunk, in chunk order; empty when
  // the material carries no fractions.
  std::vector<double> merged_fractions;
  std::size_t mismatched_particle_count = 0;
  std::size_t skipped_too_spread_count = 0;
  std::size_t waiting_particle_count = 0;
  std::size_t lone_particle_count = 0;
  std::uint64_t descendant_total = 0;  // Descendants of all parents.
  std::uint64_t merged_member_total = 0;  // Particles the merges replace.
  // The new merge_wait_passes of every particle of the range, from fields.group_begin[0]; empty when no value changes.
  std::vector<std::uint8_t> new_merge_wait_passes;
  // The waiting list item, counted from the first item this pass writes, of the first particle of each split parent and
  // of each merged particle. The ids follow the same numbers. Inside a block the descendants of the parents come first,
  // then the merged particles.
  std::vector<std::uint64_t> first_item_of_split;
  std::vector<std::uint64_t> first_item_of_merge;
  // The id offset, from the try's next id, of the first particle of each split parent and of each merged particle. The
  // ids go block by block, and inside a block material by material, so they do not depend on how the blocks are cut
  // into ranges.
  std::vector<std::uint64_t> first_id_offset_of_split;
  std::vector<std::uint64_t> first_id_offset_of_merge;

  // Particles this pass puts in the waiting list.
  [[nodiscard]] std::uint64_t ComputeNewParticleTotal() const {
    return std::min(descendant_total + merge_chunks.size(), kDescendantTotalCeiling);
  }
};

ParticlesFailure ToFailure(ParticlesError error, std::size_t material_index, double magnitude) {
  return {.error = error, .material_index = static_cast<std::uint32_t>(material_index), .magnitude = magnitude};
}

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters): a material index and a byte count, as the callers name them.
ParticlesFailure ToBufferFailure(BufferError error, std::size_t material_index, std::uint64_t bytes_asked) {
  ParticlesFailure failure = ToParticlesFailure(error, bytes_asked);
  failure.material_index = static_cast<std::uint32_t>(material_index);
  return failure;
}

// The checks on the call itself: processors, whether the try grouped for this grid, and the range. Returns the tables
// of `grid`.
std::expected<grid::GridTables, ParticlesFailure> CheckCall(
    const ParticlesStorage& storage,
    const ParticlesTryState& state,
    const grid::StaggeredGrid& grid,
    grid::CellBlockRange cell_blocks
) {
  if (storage.run_on != RunOn::kCpu) {
    return std::unexpected(ParticlesFailure{.error = ParticlesError::kRunOnCallFailed});
  }
  if (grid.run_on() != RunOn::kCpu) {
    return std::unexpected(ParticlesFailure{.error = ParticlesError::kBadInput});
  }
  // The grouping must be that of this try, for this grid: then every particle is in the block of the cell its position
  // is in, and the block's size level is the size level of its active cell. A grouping of an earlier try, which a
  // stage may have moved particles after, or one of another grid version, is stale.
  const bool is_grouped_for_grid = state.has_grouped && state.grid_version.value == grid.version().value;
  if (!is_grouped_for_grid) {
    return std::unexpected(ParticlesFailure{.error = ParticlesError::kGroupingStale});
  }
  const bool is_adjusted_array_sized = state.is_block_adjusted.size() == state.block_count;
  if (!is_adjusted_array_sized) {
    // GroupParticlesByBlock sizes it with the block count, so no call produces this.
    return std::unexpected(ParticlesFailure{.error = ParticlesError::kInternalFault});
  }
  const std::uint32_t block_count = state.block_count;
  const bool is_inside_grouping =
      cell_blocks.first_block <= block_count && cell_blocks.block_count <= block_count - cell_blocks.first_block;
  const bool is_empty_without_reason = cell_blocks.block_count == 0 && block_count != 0;
  if (!is_inside_grouping || is_empty_without_reason) {
    return std::unexpected(
        ParticlesFailure{.error = ParticlesError::kBadInput, .magnitude = static_cast<double>(cell_blocks.block_count)}
    );
  }
  // A block is adjusted once between two groupings: a second count pass would grow merge_wait_passes twice.
  const auto first_adjusted = state.is_block_adjusted.begin() + cell_blocks.first_block;
  const std::ptrdiff_t adjusted_block_count =
      std::count(first_adjusted, first_adjusted + cell_blocks.block_count, std::uint8_t{1});
  if (adjusted_block_count != 0) {
    return std::unexpected(
        ParticlesFailure{
            .error = ParticlesError::kGroupingStale,
            .magnitude = static_cast<double>(adjusted_block_count),
        }
    );
  }
  const grid::GridTables tables = grid.tables(RunOn::kCpu);
  if (tables.block_count != block_count) {
    // The same grid version has one block count, so no call produces this.
    return std::unexpected(ParticlesFailure{.error = ParticlesError::kInternalFault});
  }
  return tables;
}

// The limits that bound what one pass may add to a material.
struct RoomLimits {
  std::size_t max_added_per_try = 0;  // The waiting list's size.
  std::size_t max_particle_count = 0;  // The particles of the material after the next grouping.
};

// Gives the excess over the room for the descendants and merged particles of one material, or 0 when they fit: the
// waiting list holds max_added_per_try particles, and the grouping that follows keeps the particles no split or merge
// replaces, the waiting ones and the new ones, which must stay within max_particle_count.
double ComputeRoomExcess(const MaterialPlan& plan, const MaterialTryState& material_state, const RoomLimits& limits) {
  const std::uint64_t waiting_after = material_state.waiting_count + plan.ComputeNewParticleTotal();
  if (waiting_after > limits.max_added_per_try) {
    return static_cast<double>(waiting_after - limits.max_added_per_try);
  }
  // The marks of earlier calls over other blocks are particles that a split or merge already replaced.
  const std::uint64_t replaced_total =
      material_state.removal_mark_count + plan.split_parents.size() + plan.merged_member_total;
  const std::uint64_t particles_after = material_state.particle_count - replaced_total + waiting_after;
  if (particles_after > limits.max_particle_count) {
    return static_cast<double>(particles_after - limits.max_particle_count);
  }
  return 0;
}

// Where the run of one active cell's too small particles is.
struct CellChunkContext {
  const ParticleFields& fields;
  const grid::GridFrame& frame;
  std::size_t first_particle = 0;  // fields.group_begin[0]: where new_merge_wait_passes starts.
  std::uint32_t block_offset = 0;
  std::size_t run_begin = 0;  // Whole-material index of the run's first particle.
};

// Appends the ingredient fractions of the merged particle of a chunk to `merged_fractions`: ComputeMergedFractions of
// the members' fractions weighted by their current volumes. Appends nothing when the material carries no fractions.
void AppendMergedFractions(
    const ParticleFields& fields,
    const std::array<std::size_t, kMaxChunkMembers>& member_indexes,
    std::uint32_t member_count,
    std::vector<double>& merged_fractions
) {
  if (fields.ingredient_fractions == nullptr) {
    return;
  }
  const std::size_t ingredient_count = fields.ingredient_count;
  constexpr std::size_t kFractionCount = static_cast<std::size_t>(kMaxChunkMembers) * kMaxIngredientCount;
  std::array<double, kFractionCount> fractions{};
  std::array<double, kMaxChunkMembers> current_volumes{};
  for (std::uint32_t member = 0; member < member_count; ++member) {
    const std::size_t index = member_indexes[member];
    current_volumes[member] = fields.volume_ratio[index] * fields.rest_volume[index];
    std::copy_n(
        fields.ingredient_fractions + (index * ingredient_count),
        ingredient_count,
        fractions.begin() + (member * ingredient_count)
    );
  }
  std::array<double, kMaxIngredientCount> merged{};
  ComputeMergedFractions(
      fractions.data(),
      current_volumes.data(),
      static_cast<int>(member_count),
      fields.ingredient_count,
      merged.data()
  );
  merged_fractions.insert(merged_fractions.end(), merged.begin(), merged.begin() + ingredient_count);
}

// The members of each chunk of a run: chunk c holds the run positions position[begin[c]] to position[begin[c + 1] - 1],
// in run order, which is ascending id.
struct ChunkMembers {
  std::vector<std::uint32_t> begin;  // chunk_count + 1 entries.
  std::vector<std::uint32_t> position;  // Run positions, grouped by chunk.
};

// Lists the members of every chunk from the chunk numbers ComputeCellChunks wrote: a counting sort by chunk number.
ChunkMembers BuildChunkMembers(std::span<const std::uint32_t> chunk_number, std::uint32_t chunk_count) {
  ChunkMembers members;
  members.begin.assign(chunk_count + 1, 0);
  for (const std::uint32_t number : chunk_number) {
    if (number != kNoChunk) {
      members.begin[number + 1] += 1;
    }
  }
  for (std::uint32_t chunk = 0; chunk < chunk_count; ++chunk) {
    members.begin[chunk + 1] += members.begin[chunk];
  }
  members.position.resize(members.begin[chunk_count]);
  std::vector<std::uint32_t> next_place(members.begin.begin(), members.begin.end() - 1);
  for (std::uint32_t position = 0; position < chunk_number.size(); ++position) {
    if (chunk_number[position] != kNoChunk) {
      members.position[next_place[chunk_number[position]]++] = position;
    }
  }
  return members;
}

// Merges the due chunk `member_indexes` (2 to 8 whole-material indexes, ascending id) when the `gap` of the merge is
// above kMergeGapFloor. Returns whether it merged; then the chunk and its fractions are appended to the plan. Otherwise
// the chunk is counted as skipped and its members as waiting. The fitted velocity change is read as zero for a class
// without kCarriesFittedChange (flags are one per class).
bool PlanMergeOfDueChunk(
    const CellChunkContext& context,
    const std::array<std::size_t, kMaxChunkMembers>& member_indexes,
    std::uint32_t member_count,
    MaterialPlan& plan
) {
  const ParticleFields& fields = context.fields;
  const std::size_t first_member = member_indexes[0];
  const bool carries_fitted_change = (fields.flags[first_member] & kCarriesFittedChange) != 0;
  std::array<OneParticle, kMaxChunkMembers> children{};
  for (std::uint32_t member = 0; member < member_count; ++member) {
    const std::size_t index = member_indexes[member];
    children[member] = {
        .position = fields.position[index],
        .velocity = fields.velocity.for_next_step[index],
        .fitted_velocity_change = carries_fitted_change ? fields.fitted_velocity_change[index] : Mat3{},
        .mass = fields.mass[index],
        .rest_volume = fields.rest_volume[index],
        .volume_ratio = fields.volume_ratio[index],
    };
  }
  const double child_cell_width = grid::ComputeCellWidth(context.frame, ToSizeLevel(fields.size_level[first_member]));
  const MergedParticle merged =
      ComputeMergedParticle(children.data(), static_cast<int>(member_count), child_cell_width);
  if (merged.gap <= kMergeGapFloor) {
    plan.skipped_too_spread_count += 1;
    plan.waiting_particle_count += member_count;
    return false;
  }
  double kinetic_energy_lost = merged.kinetic_energy_lost;
  if (!carries_fitted_change) {
    // The merged particle keeps no fitted part, so the energy of its stored matrix is lost too: the fitted term of
    // the energy formula alone, (m / 2) spread(2h) |C|_F^2 (ComputeParticleEnergy would also add the motion).
    const double merged_cell_width = child_cell_width * 2.0;
    const double stored_matrix_spread_energy = grid::ComputeCompleteWeightedSpread(merged_cell_width)
        * split_and_merge_internal::ComputeSumOfSquares(merged.particle.fitted_velocity_change);
    const double stored_matrix_energy = 0.5 * merged.particle.mass * stored_matrix_spread_energy;
    kinetic_energy_lost += stored_matrix_energy;
  }
  plan.merge_chunks.push_back({
      .block_offset = context.block_offset,
      .member_count = member_count,
      .member_indexes = member_indexes,
      .merged = merged,
      .kinetic_energy_lost = kinetic_energy_lost,
  });
  plan.merged_member_total += member_count;
  AppendMergedFractions(fields, member_indexes, member_count, plan.merged_fractions);
  return true;
}

// Plans the chunks of one run, in chunk order: finds which chunks merge, counts the waiting, the unmerged for their
// spread and the lone, and gives the members' new merge_wait_passes. A chunk of eight is due at once. A chunk of two to
// seven first adds a pass to every member's count and is due when its first member's count reaches
// kMaxMergeWaitPasses. A due chunk merges when the `gap` of the merge is above kMergeGapFloor; otherwise it is counted
// as skipped, its members count as waiting and keep the counts they have now (a chunk of eight keeps its old counts).
// One particle alone adds a pass to its count and stays. The members of a merge keep their count too, which no one
// reads: the grouping drops them.
void PlanChunksOfRun(
    const CellChunkContext& context,
    std::size_t run_end,
    grid::SizeLevel cell_size_level,
    std::vector<std::uint8_t>& merge_wait_passes_after,
    MaterialPlan& plan
) {
  const ParticleFields& fields = context.fields;
  const std::size_t run_begin = context.run_begin;
  const auto run_length = static_cast<std::uint32_t>(run_end - run_begin);
  const CellRun run = {
      .size_level = fields.size_level + run_begin,
      .flags = fields.flags + run_begin,
      .plate_side = fields.plate_side == nullptr ? nullptr : fields.plate_side + run_begin,
      .particle_count = run_length,
  };
  std::vector<std::uint32_t> chunk_number(run_length);
  const std::uint32_t chunk_count = ComputeCellChunks(run, cell_size_level, chunk_number.data());
  const ChunkMembers members = BuildChunkMembers(chunk_number, chunk_count);
  for (std::uint32_t chunk = 0; chunk < chunk_count; ++chunk) {
    const std::uint32_t member_count = members.begin[chunk + 1] - members.begin[chunk];
    std::array<std::size_t, kMaxChunkMembers> member_indexes{};
    for (std::uint32_t member = 0; member < member_count; ++member) {
      member_indexes[member] = run_begin + members.position[members.begin[chunk] + member];
    }
    // A chunk of eight keeps its counts until it is merged, which no one reads; the others grow by one pass.
    if (member_count < kMaxChunkMembers) {
      for (std::uint32_t member = 0; member < member_count; ++member) {
        const std::size_t index = member_indexes[member];
        merge_wait_passes_after[index - context.first_particle] =
            ComputeIncreasedWaitPasses(fields.merge_wait_passes[index]);
      }
    }
    if (member_count == 1) {
      plan.lone_particle_count += 1;
      continue;
    }
    const std::uint8_t first_wait_passes_after =
        ComputeIncreasedWaitPasses(fields.merge_wait_passes[member_indexes[0]]);
    if (ComputeIsMergeDue(member_count, first_wait_passes_after, kMaxMergeWaitPasses)) {
      PlanMergeOfDueChunk(context, member_indexes, member_count, plan);
    } else {
      plan.waiting_particle_count += member_count;
    }
  }
}

// A marked particle in the range was replaced after the grouping, by a split or merge of an earlier call or by
// RemoveParticles: the grouping no longer describes the cell's particles, so the call is stale. Returns the number of
// marked particles of the range.
std::size_t ComputeMarkedParticleCount(const MaterialStorage& arrays, const ParticleFields& fields) {
  const std::size_t first_index = fields.group_begin[0];
  const std::size_t end_index = fields.group_begin[fields.cell_blocks.block_count];
  std::size_t marked_count = 0;
  for (std::size_t index = first_index; index < end_index; ++index) {
    marked_count += arrays.removal_marks.data()[index] != 0 ? 1 : 0;
  }
  return marked_count;
}

// Finds the too large particles of one block, counts its mismatched ones, and sets the new merge_wait_passes of the
// particles that match their cell (0) and of the candidates (as they are for now). Returns the too small particles of
// the block.
// NOLINTBEGIN(bugprone-easily-swappable-parameters): a size level, the smallest one and a block place, as named.
std::size_t PlanBlockParticles(
    const ParticleFields& fields,
    grid::SizeLevel cell_size_level,
    int smallest_size_level,
    std::uint32_t block_offset,
    std::vector<std::uint8_t>& merge_wait_passes_after,
    MaterialPlan& plan
) {
  const std::size_t first_particle = fields.group_begin[0];
  std::size_t too_small_count = 0;
  for (std::size_t index = fields.group_begin[block_offset]; index < fields.group_begin[block_offset + 1]; ++index) {
    const ParticleSizeLevel particle_size_level = fields.size_level[index];
    if (ToSizeLevel(particle_size_level) == cell_size_level) {
      // A particle that matches its cell waits for no company.
      merge_wait_passes_after[index - first_particle] = 0;
      continue;
    }
    plan.mismatched_particle_count += 1;
    merge_wait_passes_after[index - first_particle] = fields.merge_wait_passes[index];
    const int generations = ComputeSplitGenerations(particle_size_level, cell_size_level, smallest_size_level);
    if (generations == 0) {
      too_small_count += 1;
      continue;
    }
    plan.split_parents.push_back({.particle_index = index, .block_offset = block_offset, .generations = generations});
    plan.descendant_total =
        std::min(plan.descendant_total + ComputeDescendantCount(generations), kDescendantTotalCeiling);
  }
  return too_small_count;
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// Plans the chunks of every cell of one block, in cell place order: a place of the block ends where the next place
// begins, and the last place at the end of the block's particles.
void PlanChunksOfBlock(
    const CellChunkContext& block_context,
    grid::SizeLevel cell_size_level,
    std::vector<std::uint8_t>& merge_wait_passes_after,
    MaterialPlan& plan
) {
  const ParticleFields& fields = block_context.fields;
  const std::uint32_t block_offset = block_context.block_offset;
  const std::size_t block_begin = fields.group_begin[block_offset];
  const std::size_t block_end = fields.group_begin[block_offset + 1];
  const std::uint32_t* block_cell_begin =
      fields.cell_begin + (static_cast<std::size_t>(block_offset) * kPlacesPerBlock);
  for (std::size_t place = 0; place < kPlacesPerBlock; ++place) {
    const std::size_t run_begin = block_begin + block_cell_begin[place];
    const std::size_t run_end = place + 1 < kPlacesPerBlock ? block_begin + block_cell_begin[place + 1] : block_end;
    if (run_end <= run_begin) {
      continue;
    }
    CellChunkContext context = block_context;
    context.run_begin = run_begin;
    PlanChunksOfRun(context, run_end, cell_size_level, merge_wait_passes_after, plan);
  }
}

// Makes the places of the new particles of a plan. A place is the waiting list item, counted from the first item this
// pass writes, of the first particle that a split parent or a merge makes, and also the offset of its id. It is an
// exclusive prefix sum of the number of particles each producer makes, in block order, and inside a block the parents
// in grouped order, then the merged particles in chunk order.
// NOLINTBEGIN(bugprone-easily-swappable-parameters): a material index and a block count, as the callers name them.
std::expected<void, ParticlesFailure>
PlanPlaces(MaterialPlan& plan, ParticlesStorage& storage, std::size_t material_index, std::uint32_t block_count) {
  const std::size_t producer_count = plan.split_parents.size() + plan.merge_chunks.size();
  if (producer_count == 0) {
    return {};
  }
  if (!storage.order_buffers.has_value()) {
    // BuildParticles always makes them, so a missing set is a fault in FluidiTy.
    return std::unexpected(ToFailure(ParticlesError::kInternalFault, material_index, 0));
  }
  std::expected<Buffer<std::uint32_t>, BufferError> counts = BuildBuffer<std::uint32_t>(RunOn::kCpu, producer_count);
  std::expected<Buffer<std::uint32_t>, BufferError> places =
      BuildBuffer<std::uint32_t>(RunOn::kCpu, producer_count + 1);
  if (!counts.has_value() || !places.has_value()) {
    const std::uint64_t bytes_asked = (2 * producer_count + 1) * sizeof(std::uint32_t);
    return std::unexpected(
        ToBufferFailure(counts.has_value() ? places.error() : counts.error(), material_index, bytes_asked)
    );
  }
  // The producer number of each parent and each merge, in id order: block by block, the parents then the merges.
  std::vector<std::size_t> split_producer(plan.split_parents.size());
  std::vector<std::size_t> merge_producer(plan.merge_chunks.size());
  std::size_t next_split = 0;
  std::size_t next_merge = 0;
  std::size_t producer = 0;
  for (std::uint32_t block_offset = 0; block_offset < block_count; ++block_offset) {
    while (next_split < plan.split_parents.size() && plan.split_parents[next_split].block_offset == block_offset) {
      // At most the room, which is below 2^32 here, or the sum below reports the size.
      counts->data()[producer] =
          static_cast<std::uint32_t>(ComputeDescendantCount(plan.split_parents[next_split].generations));
      split_producer[next_split] = producer;
      next_split += 1;
      producer += 1;
    }
    while (next_merge < plan.merge_chunks.size() && plan.merge_chunks[next_merge].block_offset == block_offset) {
      counts->data()[producer] = 1;
      merge_producer[next_merge] = producer;
      next_merge += 1;
      producer += 1;
    }
  }
  if (const std::expected<void, BufferError> summed =
          ComputeExclusivePrefixSum(*counts, producer_count, *places, *storage.order_buffers);
      !summed.has_value()) {
    return std::unexpected(ToBufferFailure(summed.error(), material_index, 0));
  }
  plan.first_item_of_split.resize(plan.split_parents.size());
  plan.first_item_of_merge.resize(plan.merge_chunks.size());
  for (std::size_t split = 0; split < plan.split_parents.size(); ++split) {
    plan.first_item_of_split[split] = places->data()[split_producer[split]];
  }
  for (std::size_t merge = 0; merge < plan.merge_chunks.size(); ++merge) {
    plan.first_item_of_merge[merge] = places->data()[merge_producer[merge]];
  }
  return {};
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// Gives every split parent and merged particle of every material its id offset. The ids go block by block in block
// order, and inside a block material by material in material order (each its descendants, then its merged particles),
// so the id of a particle does not depend on how the blocks are cut into ranges, nor on what the other materials do in
// blocks of other ranges. Within one material and block the offset follows the places of PlanPlaces.
// Requires: the room check passed for every plan, so the counts below stay far below 2^64.
void PlanIdOffsets(std::vector<MaterialPlan>& plans, std::uint32_t block_count) {
  const std::size_t material_count = plans.size();
  std::vector<std::vector<std::uint64_t>> new_particles_of_block(
      material_count,
      std::vector<std::uint64_t>(block_count, 0)
  );
  for (std::size_t material = 0; material < material_count; ++material) {
    for (const SplitParent& parent : plans[material].split_parents) {
      new_particles_of_block[material][parent.block_offset] += ComputeDescendantCount(parent.generations);
    }
    for (const MergeChunk& chunk : plans[material].merge_chunks) {
      new_particles_of_block[material][chunk.block_offset] += 1;
    }
  }
  // The new particles of the same material in earlier blocks (the first item of the block in its waiting list), and
  // the new particles of all materials in earlier blocks plus those of earlier materials in the same block.
  std::vector<std::vector<std::uint64_t>> item_before_block(material_count, std::vector<std::uint64_t>(block_count, 0));
  std::vector<std::vector<std::uint64_t>> id_before_block(material_count, std::vector<std::uint64_t>(block_count, 0));
  std::uint64_t ids_given = 0;
  for (std::uint32_t block_offset = 0; block_offset < block_count; ++block_offset) {
    for (std::size_t material = 0; material < material_count; ++material) {
      const std::uint64_t items_given = block_offset == 0
          ? 0
          : item_before_block[material][block_offset - 1] + new_particles_of_block[material][block_offset - 1];
      item_before_block[material][block_offset] = items_given;
      id_before_block[material][block_offset] = ids_given;
      ids_given += new_particles_of_block[material][block_offset];
    }
  }
  for (std::size_t material = 0; material < material_count; ++material) {
    MaterialPlan& plan = plans[material];
    plan.first_id_offset_of_split.resize(plan.split_parents.size());
    plan.first_id_offset_of_merge.resize(plan.merge_chunks.size());
    for (std::size_t parent = 0; parent < plan.split_parents.size(); ++parent) {
      const std::uint32_t block_offset = plan.split_parents[parent].block_offset;
      plan.first_id_offset_of_split[parent] = id_before_block[material][block_offset]
          + (plan.first_item_of_split[parent] - item_before_block[material][block_offset]);
    }
    for (std::size_t chunk = 0; chunk < plan.merge_chunks.size(); ++chunk) {
      const std::uint32_t block_offset = plan.merge_chunks[chunk].block_offset;
      plan.first_id_offset_of_merge[chunk] = id_before_block[material][block_offset]
          + (plan.first_item_of_merge[chunk] - item_before_block[material][block_offset]);
    }
  }
}

// Finds the particles of one material's range that are too large, forms the chunks of the too small ones, counts the
// mismatched ones, finds which merge_wait_passes change, checks the room and makes the places of the descendants and
// of the merged particles. Changes nothing in the try but the copy of committed values that a read does.
std::expected<MaterialPlan, ParticlesFailure> PlanMaterial(
    const ParticlesTry& particles_try,
    std::size_t material_index,
    const grid::GridTables& tables,
    grid::CellBlockRange cell_blocks
) {
  ParticlesStorage& storage = ToStorage(ParticlesTryAccess::Owner(particles_try));
  const MaterialTryState& material_state = ParticlesTryAccess::State(particles_try).materials[material_index];
  std::expected<ParticleFields, ParticlesFailure> fields =
      BuildFieldsToRead(particles_try, material_index, cell_blocks);
  if (!fields.has_value()) {
    return std::unexpected(fields.error());
  }
  if (fields->merge_wait_passes == nullptr || fields->size_level == nullptr || fields->flags == nullptr
      || fields->cell_begin == nullptr
      || storage.arrays[material_index].removal_marks.size() < material_state.particle_count) {
    // A material that may be split and merged carries these arrays, and the marks cover the try's particles.
    return std::unexpected(ToFailure(ParticlesError::kInternalFault, material_index, 0));
  }
  if (const std::size_t marked_count = ComputeMarkedParticleCount(storage.arrays[material_index], *fields);
      marked_count != 0) {
    return std::unexpected(
        ToFailure(ParticlesError::kGroupingStale, material_index, static_cast<double>(marked_count))
    );
  }
  MaterialPlan plan;
  plan.fields = *fields;
  const int smallest_size_level = static_cast<int>(tables.frame.size_level_count) - 1;
  std::vector<std::uint8_t> merge_wait_passes_after(fields->particle_count);
  for (std::uint32_t block_offset = 0; block_offset < cell_blocks.block_count; ++block_offset) {
    const grid::SizeLevel cell_size_level =
        grid::ToSizeLevel(tables, {.value = cell_blocks.first_block + block_offset});
    const std::size_t too_small_count =
        PlanBlockParticles(*fields, cell_size_level, smallest_size_level, block_offset, merge_wait_passes_after, plan);
    if (too_small_count != 0) {
      const CellChunkContext block_context = {
          .fields = *fields,
          .frame = tables.frame,
          .first_particle = fields->group_begin[0],
          .block_offset = block_offset,
          .run_begin = 0,
      };
      PlanChunksOfBlock(block_context, cell_size_level, merge_wait_passes_after, plan);
    }
  }
  const bool is_any_merge_wait_passes_changed = !std::equal(
      merge_wait_passes_after.begin(),
      merge_wait_passes_after.end(),
      fields->merge_wait_passes + fields->group_begin[0]
  );
  if (is_any_merge_wait_passes_changed) {
    plan.new_merge_wait_passes = std::move(merge_wait_passes_after);
  }

  const RoomLimits limits = {
      .max_added_per_try = storage.max_added_per_try,
      .max_particle_count = storage.materials[material_index].max_particle_count,
  };
  const double excess = ComputeRoomExcess(plan, material_state, limits);
  if (excess > 0) {
    return std::unexpected(ToFailure(ParticlesError::kTooManyParticles, material_index, excess));
  }
  if (const std::expected<void, ParticlesFailure> placed =
          PlanPlaces(plan, storage, material_index, cell_blocks.block_count);
      !placed.has_value()) {
    return std::unexpected(placed.error());
  }
  return plan;
}

// Copies the entries `count` from `source` at `from` to `target` at `to`, when the material carries the array: both
// pointers are then non-null.
template <typename Value>
void CopyValuesWhenCarried(const Value* source, std::size_t from, Value* target, std::size_t to, std::size_t count) {
  if (source == nullptr || target == nullptr) {
    return;
  }
  std::copy_n(source + from, count, target + to);
}

// Where the descendants of one parent go: the waiting list item of the first, and its id.
struct WaitingPlace {
  std::size_t first_item = 0;
  std::uint64_t first_id = 0;
};

// Writes the descendants of one parent to the waiting list, from the item `place.first_item`, with the ids from
// `place.first_id`, and returns the energy of the descendants minus that of the parent, in J.
//
// Each descendant is ComputeDescendant of the parent; every field the split does not change is copied. The parent's
// fitted velocity change is read as zero when its flag is off, and the stored matrix of the children is the parent's.
double WriteDescendants(
    const MaterialPlan& plan,
    const SplitParent& parent,
    const grid::GridFrame& frame,
    const MaterialParticlesSettings& settings,
    const WaitingPlace& place,
    WaitingList& waiting_list
) {
  const std::size_t first_item = place.first_item;
  const std::uint64_t first_id = place.first_id;
  const ParticleFields& fields = plan.fields;
  const std::size_t index = parent.particle_index;
  const bool carries_fitted_change = (fields.flags[index] & kCarriesFittedChange) != 0;
  const OneParticle parent_values = {
      .position = fields.position[index],
      .velocity = fields.velocity.for_next_step[index],
      .fitted_velocity_change = carries_fitted_change ? fields.fitted_velocity_change[index] : Mat3{},
      .mass = fields.mass[index],
      .rest_volume = fields.rest_volume[index],
      .volume_ratio = fields.volume_ratio[index],
  };
  const ParticleSizeLevel parent_size_level = fields.size_level[index];
  const double parent_cell_width = grid::ComputeCellWidth(frame, ToSizeLevel(parent_size_level));
  double descendant_cell_width = parent_cell_width;
  for (int generation = 0; generation < parent.generations; ++generation) {
    descendant_cell_width *= 0.5;
  }
  const auto descendant_size_level =
      static_cast<ParticleSizeLevel>(static_cast<std::uint8_t>(parent_size_level) + parent.generations);
  const std::uint64_t descendant_count = ComputeDescendantCount(parent.generations);
  const std::size_t ingredient_count = settings.ingredient_count;

  double descendant_energy_sum = 0;
  for (std::uint64_t descendant_index = 0; descendant_index < descendant_count; ++descendant_index) {
    const OneParticle descendant =
        ComputeDescendant(parent_values, parent_cell_width, parent.generations, descendant_index);
    descendant_energy_sum += ComputeParticleEnergy(descendant, descendant_cell_width);
    const std::size_t item = first_item + descendant_index;
    waiting_list.id.data()[item] = first_id + descendant_index;
    waiting_list.position.data()[item] = descendant.position;
    waiting_list.velocity_for_next_step.data()[item] = descendant.velocity;
    waiting_list.fitted_velocity_change.data()[item] = fields.fitted_velocity_change[index];
    waiting_list.mass.data()[item] = descendant.mass;
    waiting_list.rest_volume.data()[item] = descendant.rest_volume;
    waiting_list.volume_ratio.data()[item] = descendant.volume_ratio;
    waiting_list.flags.data()[item] = fields.flags[index];
    waiting_list.size_level.data()[item] = descendant_size_level;
    if (waiting_list.merge_wait_passes.size() != 0) {
      waiting_list.merge_wait_passes.data()[item] = 0;
    }
    if (waiting_list.ingredient_fractions.size() != 0) {
      CopyValuesWhenCarried(
          fields.ingredient_fractions,
          index * ingredient_count,
          waiting_list.ingredient_fractions.data(),
          item * ingredient_count,
          ingredient_count
      );
    }
    if (waiting_list.springy_deformation.size() != 0) {
      CopyValuesWhenCarried(fields.springy_deformation, index, waiting_list.springy_deformation.data(), item, 1);
    }
    if (waiting_list.permanent_volume_change.size() != 0) {
      CopyValuesWhenCarried(
          fields.permanent_volume_change,
          index,
          waiting_list.permanent_volume_change.data(),
          item,
          1
      );
    }
    if (waiting_list.plate_side.size() != 0) {
      CopyValuesWhenCarried(fields.plate_side, index, waiting_list.plate_side.data(), item, 1);
    }
  }
  return descendant_energy_sum - ComputeParticleEnergy(parent_values, parent_cell_width);
}

// Writes the merged particle of one chunk to the waiting list item `place.first_item`, with the id `place.first_id`.
// Position, velocity, fitted velocity change, mass, rest volume and volume ratio are those of ComputeMergedParticle;
// the fractions are the plan's; the flags, the plate side and the arrays a merge does not change are the first
// member's, which are the class's; the size level is one less and merge_wait_passes is 0.
void WriteMergedParticle(
    const MaterialPlan& plan,
    std::size_t chunk_index,
    const MaterialParticlesSettings& settings,
    const WaitingPlace& place,
    WaitingList& waiting_list
) {
  const MergeChunk& chunk = plan.merge_chunks[chunk_index];
  const ParticleFields& fields = plan.fields;
  const std::size_t first_member = chunk.member_indexes[0];
  const std::size_t item = place.first_item;
  const std::size_t ingredient_count = settings.ingredient_count;
  const OneParticle& merged = chunk.merged.particle;
  waiting_list.id.data()[item] = place.first_id;
  waiting_list.position.data()[item] = merged.position;
  waiting_list.velocity_for_next_step.data()[item] = merged.velocity;
  waiting_list.fitted_velocity_change.data()[item] = merged.fitted_velocity_change;
  waiting_list.mass.data()[item] = merged.mass;
  waiting_list.rest_volume.data()[item] = merged.rest_volume;
  waiting_list.volume_ratio.data()[item] = merged.volume_ratio;
  waiting_list.flags.data()[item] = fields.flags[first_member];
  waiting_list.size_level.data()[item] = ComputeBiggerSizeLevel(fields.size_level[first_member]);
  if (waiting_list.merge_wait_passes.size() != 0) {
    waiting_list.merge_wait_passes.data()[item] = 0;
  }
  if (waiting_list.ingredient_fractions.size() != 0) {
    CopyValuesWhenCarried(
        plan.merged_fractions.data(),
        chunk_index * ingredient_count,
        waiting_list.ingredient_fractions.data(),
        item * ingredient_count,
        ingredient_count
    );
  }
  if (waiting_list.springy_deformation.size() != 0) {
    CopyValuesWhenCarried(fields.springy_deformation, first_member, waiting_list.springy_deformation.data(), item, 1);
  }
  if (waiting_list.permanent_volume_change.size() != 0) {
    CopyValuesWhenCarried(
        fields.permanent_volume_change,
        first_member,
        waiting_list.permanent_volume_change.data(),
        item,
        1
    );
  }
  if (waiting_list.plate_side.size() != 0) {
    CopyValuesWhenCarried(fields.plate_side, first_member, waiting_list.plate_side.data(), item, 1);
  }
}

}  // namespace

std::expected<AdjustParticleCountResult, ParticlesFailure>
AdjustParticleCount(ParticlesTry& particles_try, const grid::StaggeredGrid& grid, grid::CellBlockRange cell_blocks) {
  // Steps: 1 the call  2 find the splits and merges of every material  3 the ids  4 the merge_wait_passes arrays  5
  // write  6 report
  ParticlesTryState& state = ParticlesTryAccess::State(particles_try);
  ParticlesStorage& storage = ToStorage(ParticlesTryAccess::Owner(particles_try));

  // Step 1.
  const std::expected<grid::GridTables, ParticlesFailure> tables = CheckCall(storage, state, grid, cell_blocks);
  if (!tables.has_value()) {
    return std::unexpected(tables.error());
  }

  // Step 2: every material is planned, room checked and places made, before anything is written, so a failure leaves
  // the try as it was.
  std::vector<MaterialPlan> plans(state.materials.size());
  std::uint64_t all_descendant_total = 0;
  for (std::size_t material = 0; material < state.materials.size(); ++material) {
    if (storage.materials[material].count_rule != CountRule::kMayBeSplitAndMerged) {
      continue;
    }
    std::expected<MaterialPlan, ParticlesFailure> planned = PlanMaterial(particles_try, material, *tables, cell_blocks);
    if (!planned.has_value()) {
      return std::unexpected(planned.error());
    }
    all_descendant_total = std::min(all_descendant_total + planned->ComputeNewParticleTotal(), kDescendantTotalCeiling);
    plans[material] = std::move(*planned);
  }

  // Step 3: the ids of all new particles (descendants and merged particles) must leave room for the next id.
  const std::uint64_t first_id = state.next_particle_id;
  if (all_descendant_total > std::numeric_limits<std::uint64_t>::max() - first_id) {
    return std::unexpected(ToFailure(ParticlesError::kIdsExhausted, 0, static_cast<double>(first_id)));
  }

  PlanIdOffsets(plans, cell_blocks.block_count);

  // Step 4: the arrays to change. A material that writes none keeps its merge_wait_passes as they are.
  std::vector<ArrayToChange<std::uint8_t>> merge_wait_passes_to_change(state.materials.size());
  for (std::size_t material = 0; material < state.materials.size(); ++material) {
    if (plans[material].new_merge_wait_passes.empty()) {
      continue;
    }
    std::expected<ArrayToChange<std::uint8_t>, ParticlesFailure> change =
        BuildMergeWaitPassesToChange(particles_try, material, cell_blocks);
    if (!change.has_value()) {
      return std::unexpected(change.error());
    }
    merge_wait_passes_to_change[material] = *change;
  }

  // Step 5: write. Nothing here fails. The ids come from the plan's id offsets (block by block, inside a block material
  // by material). Inside a material the places of the plan put the descendants of the parents of block b, then the
  // merged particles of block b, before those of block b + 1; a block's energy change adds the splits of each material
  // in grouped order, then its merges in chunk order.
  AdjustParticleCountResult result;
  std::vector<double> block_energy_changes(cell_blocks.block_count, 0.0);
  std::vector<double> block_energy_losts(cell_blocks.block_count, 0.0);
  for (std::size_t material = 0; material < state.materials.size(); ++material) {
    const MaterialPlan& plan = plans[material];
    MaterialTryState& material_state = state.materials[material];
    MaterialStorage& arrays = storage.arrays[material];
    result.mismatched_particle_count += plan.mismatched_particle_count;
    result.split_count += plan.split_parents.size();
    result.merged_group_count += plan.merge_chunks.size();
    result.skipped_too_spread_count += plan.skipped_too_spread_count;
    result.waiting_particle_count += plan.waiting_particle_count;
    result.lone_particle_count += plan.lone_particle_count;
    const std::size_t first_item = material_state.waiting_count;
    for (std::size_t parent = 0; parent < plan.split_parents.size(); ++parent) {
      const SplitParent& split_parent = plan.split_parents[parent];
      const std::uint64_t items_before = plan.first_item_of_split[parent];
      block_energy_changes[split_parent.block_offset] += WriteDescendants(
          plan,
          split_parent,
          tables->frame,
          storage.materials[material],
          {.first_item = first_item + items_before, .first_id = first_id + plan.first_id_offset_of_split[parent]},
          arrays.waiting_list
      );
      arrays.removal_marks.data()[split_parent.particle_index] = kReplacedRemovalMark;
    }
    for (std::size_t chunk_index = 0; chunk_index < plan.merge_chunks.size(); ++chunk_index) {
      const MergeChunk& chunk = plan.merge_chunks[chunk_index];
      const std::uint64_t items_before = plan.first_item_of_merge[chunk_index];
      WriteMergedParticle(
          plan,
          chunk_index,
          storage.materials[material],
          {.first_item = first_item + items_before, .first_id = first_id + plan.first_id_offset_of_merge[chunk_index]},
          arrays.waiting_list
      );
      for (std::uint32_t member = 0; member < chunk.member_count; ++member) {
        arrays.removal_marks.data()[chunk.member_indexes[member]] = kReplacedRemovalMark;
      }
      block_energy_changes[chunk.block_offset] -= chunk.kinetic_energy_lost;
      block_energy_losts[chunk.block_offset] += chunk.kinetic_energy_lost;
    }
    material_state.removal_mark_count += plan.split_parents.size() + plan.merged_member_total;
    material_state.waiting_count += plan.ComputeNewParticleTotal();

    const ArrayToChange<std::uint8_t>& change = merge_wait_passes_to_change[material];
    if (change.write != nullptr) {
      const std::size_t first_particle = plan.fields.group_begin[0];
      for (std::size_t offset = 0; offset < plan.new_merge_wait_passes.size(); ++offset) {
        change.write[first_particle + offset] = plan.new_merge_wait_passes[offset];
      }
    }
  }
  state.next_particle_id = first_id + all_descendant_total;
  std::fill_n(state.is_block_adjusted.begin() + cell_blocks.first_block, cell_blocks.block_count, std::uint8_t{1});

  // Step 6: the energy change and the energy lost, block partials then the tree sum in block order.
  result.kinetic_energy_change =
      math::TreeSumOf(block_energy_changes.size(), [&block_energy_changes](std::size_t block) {
        return block_energy_changes[block];
      });
  result.kinetic_energy_lost = math::TreeSumOf(block_energy_losts.size(), [&block_energy_losts](std::size_t block) {
    return block_energy_losts[block];
  });
  return result;
}

}  // namespace fluidity::particles
