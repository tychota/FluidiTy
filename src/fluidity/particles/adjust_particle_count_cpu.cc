#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/stable_order.h"
#include "fluidity/base/tree_sum.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/staggered_grid.h"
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

// One particle the pass splits.
struct SplitParent {
  std::size_t particle_index = 0;  // Whole-material index, as ParticleFields gives it.
  std::uint32_t block_offset = 0;  // The block's place in the range: block - first_block.
  int generations = 0;  // 1 or more.
};

// What the pass found out about one material, before anything is written.
struct MaterialPlan {
  ParticleFields fields{};
  std::vector<SplitParent> split_parents;  // In grouped order.
  std::size_t mismatched_particle_count = 0;
  std::uint64_t descendant_total = 0;  // Descendants of all parents.
  // The new merge_wait_passes of every particle of the range, from fields.group_begin[0]; empty when no value changes.
  std::vector<std::uint8_t> new_merge_wait_passes;
  // Entry p: the descendants that the parents before parent p make. Entry split_parents.size() is descendant_total.
  Buffer<std::uint32_t> first_descendant_of_parent;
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
  // A particle that waits or is marked has no place in the grouping the rule reads.
  for (std::size_t material = 0; material < state.materials.size(); ++material) {
    const std::size_t unfinished_count =
        state.materials[material].waiting_count + state.materials[material].removal_mark_count;
    if (unfinished_count != 0) {
      return std::unexpected(
          ToFailure(ParticlesError::kGroupingStale, material, static_cast<double>(unfinished_count))
      );
    }
  }
  // The grouping must be that of this try, for this grid: then every particle is in the block of the cell its position
  // is in, and the block's size level is the size level of its active cell. A grouping of an earlier try, which a
  // stage may have moved particles after, or one of another grid version, is stale.
  const bool is_grouped_for_grid = state.has_grouped && state.grid_version.value == grid.version().value;
  if (!is_grouped_for_grid) {
    return std::unexpected(ParticlesFailure{.error = ParticlesError::kGroupingStale});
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

// Gives the excess over the room for the descendants of one material, or 0 when they fit: the waiting list holds
// max_added_per_try particles, and the grouping that follows keeps the particles no split replaces, the waiting ones
// and the descendants, which must stay within max_particle_count.
double ComputeRoomExcess(const MaterialPlan& plan, const MaterialTryState& material_state, const RoomLimits& limits) {
  const std::uint64_t waiting_after = material_state.waiting_count + plan.descendant_total;
  if (waiting_after > limits.max_added_per_try) {
    return static_cast<double>(waiting_after - limits.max_added_per_try);
  }
  const std::uint64_t particles_after = material_state.particle_count - plan.split_parents.size() + waiting_after;
  if (particles_after > limits.max_particle_count) {
    return static_cast<double>(particles_after - limits.max_particle_count);
  }
  return 0;
}

// Finds the particles of one material's range that are too large, counts the mismatched ones, finds which
// merge_wait_passes change, checks the room and makes the places of the descendants. Changes nothing in the try but the
// copy of committed values that a read does.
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
  if (fields->merge_wait_passes == nullptr || fields->size_level == nullptr
      || storage.arrays[material_index].removal_marks.size() < material_state.particle_count) {
    // A material that may be split and merged carries both arrays, and the marks cover the try's particles.
    return std::unexpected(ToFailure(ParticlesError::kInternalFault, material_index, 0));
  }
  MaterialPlan plan;
  plan.fields = *fields;
  const int smallest_size_level = static_cast<int>(tables.frame.size_level_count) - 1;
  const std::size_t first_particle = fields->group_begin[0];
  std::vector<std::uint8_t> merge_wait_passes_after(fields->particle_count);
  bool is_any_merge_wait_passes_changed = false;
  for (std::uint32_t block_offset = 0; block_offset < cell_blocks.block_count; ++block_offset) {
    const grid::SizeLevel cell_size_level =
        grid::ToSizeLevel(tables, {.value = cell_blocks.first_block + block_offset});
    for (std::size_t index = fields->group_begin[block_offset]; index < fields->group_begin[block_offset + 1];
         ++index) {
      const ParticleSizeLevel particle_size_level = fields->size_level[index];
      if (ToSizeLevel(particle_size_level) == cell_size_level) {
        // A particle that matches its cell waits for no company.
        is_any_merge_wait_passes_changed = is_any_merge_wait_passes_changed || fields->merge_wait_passes[index] != 0;
        merge_wait_passes_after[index - first_particle] = 0;
        continue;
      }
      plan.mismatched_particle_count += 1;
      merge_wait_passes_after[index - first_particle] = fields->merge_wait_passes[index];
      const int generations = ComputeSplitGenerations(particle_size_level, cell_size_level, smallest_size_level);
      if (generations == 0) {
        continue;
      }
      plan.split_parents.push_back({.particle_index = index, .block_offset = block_offset, .generations = generations});
      plan.descendant_total =
          std::min(plan.descendant_total + ComputeDescendantCount(generations), kDescendantTotalCeiling);
    }
  }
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

  // The places: an exclusive prefix sum of the parents' descendant counts, in grouped order.
  if (plan.split_parents.empty()) {
    return plan;
  }
  if (!storage.order_buffers.has_value()) {
    // BuildParticles always makes them, so a missing set is a fault in FluidiTy.
    return std::unexpected(ToFailure(ParticlesError::kInternalFault, material_index, 0));
  }
  const std::size_t parent_count = plan.split_parents.size();
  std::expected<Buffer<std::uint32_t>, BufferError> counts = BuildBuffer<std::uint32_t>(RunOn::kCpu, parent_count);
  std::expected<Buffer<std::uint32_t>, BufferError> places = BuildBuffer<std::uint32_t>(RunOn::kCpu, parent_count + 1);
  if (!counts.has_value() || !places.has_value()) {
    const std::uint64_t bytes_asked = (2 * parent_count + 1) * sizeof(std::uint32_t);
    return std::unexpected(
        ToBufferFailure(counts.has_value() ? places.error() : counts.error(), material_index, bytes_asked)
    );
  }
  for (std::size_t parent = 0; parent < parent_count; ++parent) {
    // At most the room, which is below 2^32 here, or the sum below reports the size.
    counts->data()[parent] = static_cast<std::uint32_t>(ComputeDescendantCount(plan.split_parents[parent].generations));
  }
  if (const std::expected<void, BufferError> summed =
          ComputeExclusivePrefixSum(*counts, parent_count, *places, *storage.order_buffers);
      !summed.has_value()) {
    return std::unexpected(ToBufferFailure(summed.error(), material_index, 0));
  }
  plan.first_descendant_of_parent = std::move(*places);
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

}  // namespace

std::expected<AdjustParticleCountResult, ParticlesFailure>
AdjustParticleCount(ParticlesTry& particles_try, const grid::StaggeredGrid& grid, grid::CellBlockRange cell_blocks) {
  // Steps: 1 the call  2 find the splits of every material  3 the ids  4 the merge_wait_passes arrays  5 write  6
  // report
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
    all_descendant_total = std::min(all_descendant_total + planned->descendant_total, kDescendantTotalCeiling);
    plans[material] = std::move(*planned);
  }

  // Step 3: the ids of all descendants must leave room for the next id.
  const std::uint64_t first_id = state.next_particle_id;
  if (all_descendant_total > std::numeric_limits<std::uint64_t>::max() - first_id) {
    return std::unexpected(ToFailure(ParticlesError::kIdsExhausted, 0, static_cast<double>(first_id)));
  }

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

  // Step 5: write. Nothing here fails. Materials in order, so ids follow material order, and inside a material the
  // parents in grouped order, so the descendants of block b come before those of block b + 1.
  AdjustParticleCountResult result;
  std::vector<double> block_energy_changes(cell_blocks.block_count, 0.0);
  std::uint64_t next_id = first_id;
  for (std::size_t material = 0; material < state.materials.size(); ++material) {
    const MaterialPlan& plan = plans[material];
    MaterialTryState& material_state = state.materials[material];
    MaterialStorage& arrays = storage.arrays[material];
    result.mismatched_particle_count += plan.mismatched_particle_count;
    result.split_count += plan.split_parents.size();
    const std::size_t first_item = material_state.waiting_count;
    for (std::size_t parent = 0; parent < plan.split_parents.size(); ++parent) {
      const SplitParent& split_parent = plan.split_parents[parent];
      const std::uint64_t descendants_before = plan.first_descendant_of_parent.data()[parent];
      block_energy_changes[split_parent.block_offset] += WriteDescendants(
          plan,
          split_parent,
          tables->frame,
          storage.materials[material],
          {.first_item = first_item + descendants_before, .first_id = next_id + descendants_before},
          arrays.waiting_list
      );
      arrays.removal_marks.data()[split_parent.particle_index] = kReplacedRemovalMark;
    }
    material_state.removal_mark_count += plan.split_parents.size();
    material_state.waiting_count += plan.descendant_total;
    next_id += plan.descendant_total;

    const ArrayToChange<std::uint8_t>& change = merge_wait_passes_to_change[material];
    if (change.write != nullptr) {
      const std::size_t first_particle = plan.fields.group_begin[0];
      for (std::size_t offset = 0; offset < plan.new_merge_wait_passes.size(); ++offset) {
        change.write[first_particle + offset] = plan.new_merge_wait_passes[offset];
      }
    }
  }
  state.next_particle_id = next_id;

  // Step 6: the energy change, block partials then the tree sum in block order.
  result.kinetic_energy_change =
      math::TreeSumOf(block_energy_changes.size(), [&block_energy_changes](std::size_t block) {
        return block_energy_changes[block];
      });
  return result;
}

}  // namespace fluidity::particles
