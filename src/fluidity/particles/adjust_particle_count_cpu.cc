#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <optional>
#include <span>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/check_can_run_on.h"
#include "fluidity/base/memory_count.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/run_on_call.h"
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

#if defined(FLUIDITY_HAS_GPU)
#include "fluidity/particles/adjust_particle_count_gpu.h"
#endif

namespace fluidity::particles {
namespace {

// The cell places of one block.
constexpr std::size_t kPlacesPerBlock = static_cast<std::size_t>(grid::kCellPlacesPerBlock);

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
  if (grid.run_on() != storage.run_on) {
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
  const grid::GridTables tables = grid.tables(storage.run_on);
  if (tables.block_count != block_count) {
    // The same grid version has one block count, so no call produces this.
    return std::unexpected(ParticlesFailure{.error = ParticlesError::kInternalFault});
  }
  return tables;
}

// The launches of a pass, the same chain on either processor: the GPU runs each as one thread for each item, the CPU as
// a loop over the items. Every pointer is on the processor of the particles. The functions of the GPU half are
// declared in particles/adjust_particle_count_gpu.h; the CPU's are below.
struct CountRuleLaunches {
  RunOnCallStatus (*count_particles)(const CountRuleInputs&, std::uint32_t*, CountRuleStatus*);
  RunOnCallStatus (*count_cells)(const CountRuleInputs&, std::uint32_t*, CountRuleStatus*);
  RunOnCallStatus (*write_block_item_counts)(const CountRuleInputs&, const CountRulePlaces&, std::uint64_t*);
  RunOnCallStatus (*scan_block_item_counts)(std::uint64_t*, std::size_t);
  RunOnCallStatus (*add_block_energies)(const CountRuleInputs&, double*, double*);
  RunOnCallStatus (*write_particles)(const CountRuleInputs&, const CountRulePlaces&, const CountRuleOutputs&);
  RunOnCallStatus (*write_cells)(const CountRuleInputs&, const CountRulePlaces&, const CountRuleOutputs&);
  RunOnCallStatus (*wait)();
};

std::size_t ComputeCellPlaceCount(const CountRuleInputs& input) {
  return std::size_t{input.fields.cell_blocks.block_count} * kPlacesPerBlock;
}

RunOnCallStatus
CountParticlesOnCpu(const CountRuleInputs& input, std::uint32_t* particle_counts, CountRuleStatus* status) {
  for (std::size_t particle_rank = 0; particle_rank < input.fields.particle_count; ++particle_rank) {
    ApplyStatusSum(*status, ComputeParticleCountAt(input, particle_rank, particle_counts));
  }
  return RunOnCallStatus::kDone;
}

RunOnCallStatus CountCellsOnCpu(const CountRuleInputs& input, std::uint32_t* cell_counts, CountRuleStatus* status) {
  const std::size_t cell_count = ComputeCellPlaceCount(input);
  for (std::size_t cell_rank = 0; cell_rank < cell_count; ++cell_rank) {
    ApplyStatusSum(*status, ComputeCellCountAt(input, cell_rank, cell_counts));
  }
  return RunOnCallStatus::kDone;
}

RunOnCallStatus
WriteBlockItemCountsOnCpu(const CountRuleInputs& input, const CountRulePlaces& places, std::uint64_t* block_items) {
  for (std::size_t block = 0; block < input.fields.cell_blocks.block_count; ++block) {
    block_items[(block * places.id_stride) + places.material_rank] =
        ComputeNewParticlesOfBlock(input, places, static_cast<std::uint32_t>(block));
  }
  return RunOnCallStatus::kDone;
}

RunOnCallStatus ScanBlockItemCountsOnCpu(std::uint64_t* block_items, std::size_t entry_count) {
  std::uint64_t running_sum = 0;
  for (std::size_t entry = 0; entry < entry_count; ++entry) {
    const std::uint64_t items = block_items[entry];
    block_items[entry] = running_sum;
    running_sum += items;
  }
  return RunOnCallStatus::kDone;
}

RunOnCallStatus AddBlockEnergiesOnCpu(const CountRuleInputs& input, double* energy_change, double* energy_lost) {
  for (std::size_t block = 0; block < input.fields.cell_blocks.block_count; ++block) {
    ApplyBlockEnergiesAt(input, static_cast<std::uint32_t>(block), energy_change, energy_lost);
  }
  return RunOnCallStatus::kDone;
}

RunOnCallStatus
WriteParticlesOnCpu(const CountRuleInputs& input, const CountRulePlaces& places, const CountRuleOutputs& outputs) {
  for (std::size_t particle_rank = 0; particle_rank < input.fields.particle_count; ++particle_rank) {
    ApplyParticleWriteAt(input, places, outputs, particle_rank);
  }
  return RunOnCallStatus::kDone;
}

RunOnCallStatus
WriteCellsOnCpu(const CountRuleInputs& input, const CountRulePlaces& places, const CountRuleOutputs& outputs) {
  const std::size_t cell_count = ComputeCellPlaceCount(input);
  for (std::size_t cell_rank = 0; cell_rank < cell_count; ++cell_rank) {
    ApplyCellWriteAt(input, places, outputs, cell_rank);
  }
  return RunOnCallStatus::kDone;
}

RunOnCallStatus WaitOnCpu() {
  return RunOnCallStatus::kDone;
}

const CountRuleLaunches kCpuLaunches = {
    .count_particles = CountParticlesOnCpu,
    .count_cells = CountCellsOnCpu,
    .write_block_item_counts = WriteBlockItemCountsOnCpu,
    .scan_block_item_counts = ScanBlockItemCountsOnCpu,
    .add_block_energies = AddBlockEnergiesOnCpu,
    .write_particles = WriteParticlesOnCpu,
    .write_cells = WriteCellsOnCpu,
    .wait = WaitOnCpu,
};

#if defined(FLUIDITY_HAS_GPU)
const CountRuleLaunches kGpuLaunches = {
    .count_particles = CountParticlesOnGpu,
    .count_cells = CountCellsOnGpu,
    .write_block_item_counts = WriteBlockItemCountsOnGpu,
    .scan_block_item_counts = ScanBlockItemCountsOnGpu,
    .add_block_energies = AddBlockEnergiesOnGpu,
    .write_particles = WriteParticlesOnGpu,
    .write_cells = WriteCellsOnGpu,
    .wait = WaitForCountRuleOnGpu,
};
#endif

// One material of a pass: what the launches read, write and place.
struct MaterialPass {
  std::size_t material_index = 0;
  CountRuleInputs input{};
  CountRulePlaces places{};
  CountRuleOutputs outputs{};
};

// Turns the end of a launch into a failure of the pass.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters): a status and a material index, as the callers name them.
std::expected<void, ParticlesFailure> ToLaunchResult(RunOnCallStatus status, std::size_t material_index) {
  if (status != RunOnCallStatus::kDone) {
    return std::unexpected(ToBufferFailure(ToBufferError(status), material_index, 0));
  }
  return {};
}

// Builds what the launches of one material read and write, and checks the arrays the material must carry.
std::expected<MaterialPass, ParticlesFailure> BuildMaterialPass(
    const ParticlesTry& particles_try,
    std::size_t material_index,
    const grid::GridTables& tables,
    grid::CellBlockRange cell_blocks
) {
  ParticlesStorage& storage = ToStorage(ParticlesTryAccess::Owner(particles_try));
  const MaterialTryState& material_state = ParticlesTryAccess::State(particles_try).materials[material_index];
  MaterialStorage& arrays = storage.arrays[material_index];
  std::expected<ParticleFields, ParticlesFailure> fields =
      BuildFieldsToRead(particles_try, material_index, cell_blocks);
  if (!fields.has_value()) {
    return std::unexpected(fields.error());
  }
  const std::size_t cell_place_count = std::size_t{cell_blocks.block_count} * kPlacesPerBlock;
  if (fields->merge_wait_passes == nullptr || fields->size_level == nullptr || fields->flags == nullptr
      || fields->cell_begin == nullptr || arrays.removal_marks.size() < material_state.particle_count
      || arrays.count_rule_counts.size() < fields->particle_count
      || arrays.count_rule_cell_counts.size() < cell_place_count || !storage.order_buffers.has_value()) {
    // A material that may be split and merged carries these arrays, and the marks and counts cover the try's particles.
    return std::unexpected(ToFailure(ParticlesError::kInternalFault, material_index, 0));
  }
  MaterialPass pass;
  pass.material_index = material_index;
  pass.input = {
      .fields = *fields,
      .removal_marks = arrays.removal_marks.data(),
      .tables = tables,
      .smallest_size_level = static_cast<int>(tables.frame.size_level_count) - 1,
      .max_merge_wait_passes = kMaxMergeWaitPasses,
  };
  WaitingList& waiting_list = arrays.waiting_list;
  pass.outputs = {
      .waiting_id = waiting_list.id.data(),
      .waiting_position = waiting_list.position.data(),
      .waiting_velocity_for_next_step = waiting_list.velocity_for_next_step.data(),
      .waiting_fitted_velocity_change = waiting_list.fitted_velocity_change.data(),
      .waiting_mass = waiting_list.mass.data(),
      .waiting_rest_volume = waiting_list.rest_volume.data(),
      .waiting_volume_ratio = waiting_list.volume_ratio.data(),
      .waiting_flags = waiting_list.flags.data(),
      .waiting_size_level = waiting_list.size_level.data(),
      .waiting_merge_wait_passes = waiting_list.merge_wait_passes.data(),
      .waiting_ingredient_fractions = waiting_list.ingredient_fractions.data(),
      .waiting_springy_deformation = waiting_list.springy_deformation.data(),
      .waiting_permanent_volume_change = waiting_list.permanent_volume_change.data(),
      .waiting_plate_side = waiting_list.plate_side.data(),
      .removal_marks = arrays.removal_marks.data(),
      .merge_wait_passes_to_write = nullptr,
  };
  return pass;
}

// The room one material has for new particles, from the try's counts and the limits of the storage.
RoomOfMaterial
BuildRoomOfMaterial(const ParticlesStorage& storage, const MaterialTryState& material_state, std::size_t material) {
  return {
      .waiting_count = material_state.waiting_count,
      .removal_mark_count = material_state.removal_mark_count,
      .particle_count = material_state.particle_count,
      .max_added_per_try = storage.max_added_per_try,
      .max_particle_count = storage.materials[material].max_particle_count,
  };
}

// The count rule on either processor, as AdjustParticleCount's header says. Steps: 1 the arrays of every material and
// the zeroed records  2 count every material  3 read the tallies and check  4 the prefix sums  5 merge_wait_passes to
// write  6 the ids  7 the energies  8 write  9 report. Every check, the room and the ids included, is made for every
// material before anything is written, and every working array is the storage's, so nothing is allocated while the pass
// runs. The first step that changes the try is step 5.
// NOLINTBEGIN(readability-function-cognitive-complexity): one function per step would pass a dozen arrays each.
std::expected<AdjustParticleCountResult, ParticlesFailure> AdjustParticleCountWith(
    const CountRuleLaunches& launches,
    ParticlesTry& particles_try,
    const grid::GridTables& tables,
    grid::CellBlockRange cell_blocks
) {
  ParticlesTryState& state = ParticlesTryAccess::State(particles_try);
  ParticlesStorage& storage = ToStorage(ParticlesTryAccess::Owner(particles_try));
  const std::size_t block_count = cell_blocks.block_count;

  // Step 1: the arrays of every material, in material order. A material whose arrays do not build stops the list: the
  // checks of step 3 reach its failure after those of the materials before it.
  std::vector<MaterialPass> passes;
  std::optional<ParticlesFailure> build_failure;
  for (std::size_t material = 0; material < state.materials.size() && !build_failure.has_value(); ++material) {
    if (storage.materials[material].count_rule != CountRule::kMayBeSplitAndMerged) {
      continue;
    }
    std::expected<MaterialPass, ParticlesFailure> built =
        BuildMaterialPass(particles_try, material, tables, cell_blocks);
    if (!built.has_value()) {
      build_failure = built.error();
      continue;
    }
    passes.push_back(*built);
  }
  const std::size_t pass_count = passes.size();
  const bool is_record_room_short = storage.count_rule_statuses.size() < pass_count
      || storage.count_rule_block_items.size() < block_count * pass_count
      || storage.count_rule_energy_change.size() < block_count || storage.count_rule_energy_lost.size() < block_count;
  if (pass_count != 0 && is_record_room_short) {
    // The storage holds a record for each such material and each block it groups: no call produces less. With no such
    // material it holds none and the pass has nothing to count.
    return std::unexpected(ToFailure(ParticlesError::kInternalFault, 0, 0));
  }
  if (pass_count != 0) {
    // The status and energy records are zero before the launches add to them. Nothing of the try has changed yet.
    const std::vector<CountRuleStatus> no_statuses(pass_count);
    const std::vector<double> no_energies(block_count, 0.0);
    if (const std::expected<void, BufferError> cleared =
            WriteBuffer(std::span<const CountRuleStatus>(no_statuses), storage.count_rule_statuses, 0);
        !cleared.has_value()) {
      return std::unexpected(ToBufferFailure(cleared.error(), 0, no_statuses.size() * sizeof(CountRuleStatus)));
    }
    for (Buffer<double>* energies : {&storage.count_rule_energy_change, &storage.count_rule_energy_lost}) {
      if (const std::expected<void, BufferError> cleared =
              WriteBuffer(std::span<const double>(no_energies), *energies, 0);
          !cleared.has_value()) {
        return std::unexpected(ToBufferFailure(cleared.error(), 0, no_energies.size() * sizeof(double)));
      }
    }
  }

  // Step 2: the counting launches.
  CountRuleStatus* statuses = storage.count_rule_statuses.data();
  for (std::size_t pass_index = 0; pass_index < pass_count; ++pass_index) {
    const MaterialPass& pass = passes[pass_index];
    MaterialStorage& arrays = storage.arrays[pass.material_index];
    if (pass.input.fields.particle_count != 0) {
      if (const std::expected<void, ParticlesFailure> counted = ToLaunchResult(
              launches.count_particles(pass.input, arrays.count_rule_counts.data(), statuses + pass_index),
              pass.material_index
          );
          !counted.has_value()) {
        static_cast<void>(launches.wait());
        return std::unexpected(counted.error());
      }
    }
    if (const std::expected<void, ParticlesFailure> counted = ToLaunchResult(
            launches.count_cells(pass.input, arrays.count_rule_cell_counts.data(), statuses + pass_index),
            pass.material_index
        );
        !counted.has_value()) {
      static_cast<void>(launches.wait());
      return std::unexpected(counted.error());
    }
  }

  // Step 3: the read waits for the launches. The checks run in material order: for each material, the marks, then the
  // room; a material whose arrays did not build is reached after the materials before it.
  std::vector<CountRuleStatus> tallies(pass_count);
  if (const std::expected<void, ParticlesFailure> waited = ToLaunchResult(launches.wait(), 0); !waited.has_value()) {
    return std::unexpected(waited.error());
  }
  if (pass_count != 0) {
    if (const std::expected<void, BufferError> read =
            ReadBuffer(storage.count_rule_statuses, 0, std::span<CountRuleStatus>(tallies));
        !read.has_value()) {
      return std::unexpected(ToBufferFailure(read.error(), 0, pass_count * sizeof(CountRuleStatus)));
    }
  }
  std::vector<std::uint64_t> descendant_totals(pass_count);
  std::uint64_t all_new_particle_total = 0;
  for (std::size_t pass_index = 0; pass_index < pass_count; ++pass_index) {
    const std::size_t material = passes[pass_index].material_index;
    const CountRuleStatus& tally = tallies[pass_index];
    if (tally.marked_particle_count != 0) {
      // A marked particle in the range was replaced after the grouping, by a split or merge of an earlier call or by
      // RemoveParticles: the grouping no longer describes the cell's particles.
      return std::unexpected(
          ToFailure(ParticlesError::kGroupingStale, material, static_cast<double>(tally.marked_particle_count))
      );
    }
    descendant_totals[pass_index] = ComputeDescendantTotal(tally);
    const std::uint64_t new_particle_total =
        std::min(descendant_totals[pass_index] + tally.merged_chunk_count, kNewParticleTotalCeiling);
    const RoomCheck room_check = ComputeRoomExcess(
        new_particle_total,
        tally.split_parent_count + tally.merged_member_count,
        BuildRoomOfMaterial(storage, state.materials[material], material)
    );
    if (room_check.is_beyond_32_bit_counts) {
      // No settings produce this: BuildParticles bounds max_added_per_try below 2^32 - 1.
      return std::unexpected(ToFailure(ParticlesError::kInternalFault, material, 0));
    }
    if (room_check.excess > 0) {
      return std::unexpected(ToFailure(ParticlesError::kTooManyParticles, material, room_check.excess));
    }
    all_new_particle_total = std::min(all_new_particle_total + new_particle_total, kNewParticleTotalCeiling);
  }
  if (build_failure.has_value()) {
    return std::unexpected(*build_failure);
  }
  const std::uint64_t first_id = state.next_particle_id;
  if (all_new_particle_total > std::numeric_limits<std::uint64_t>::max() - first_id) {
    return std::unexpected(ToFailure(ParticlesError::kIdsExhausted, 0, static_cast<double>(first_id)));
  }

  // Step 4: the counts become places, in place. A sum of n entries from the start writes entries 0 to n, so the last
  // count is left out of the sum and its place, which is the sum of the others, is still written there; the thread that
  // owns the last count works its number out again. The total of each sum is in the tally. Every total is at most
  // kLargestNewParticleCountPerMaterial, which step 3 checked, so a sum never fails for its total.
  for (std::size_t pass_index = 0; pass_index < pass_count; ++pass_index) {
    MaterialPass& pass = passes[pass_index];
    if (!storage.order_buffers.has_value()) {
      // BuildParticles always makes them, and BuildMaterialPass checked it.
      return std::unexpected(ToFailure(ParticlesError::kInternalFault, pass.material_index, 0));
    }
    OrderBuffers& order_buffers = *storage.order_buffers;
    MaterialStorage& arrays = storage.arrays[pass.material_index];
    const std::size_t particle_count = pass.input.fields.particle_count;
    const std::size_t cell_place_count = block_count * kPlacesPerBlock;
    if (particle_count != 0) {
      if (const std::expected<void, BufferError> summed = ComputeExclusivePrefixSum(
              arrays.count_rule_counts,
              particle_count - 1,
              arrays.count_rule_counts,
              order_buffers
          );
          !summed.has_value()) {
        return std::unexpected(ToBufferFailure(summed.error(), pass.material_index, 0));
      }
    }
    if (cell_place_count != 0) {
      if (const std::expected<void, BufferError> summed = ComputeExclusivePrefixSum(
              arrays.count_rule_cell_counts,
              cell_place_count - 1,
              arrays.count_rule_cell_counts,
              order_buffers
          );
          !summed.has_value()) {
        return std::unexpected(ToBufferFailure(summed.error(), pass.material_index, 0));
      }
    }
    pass.places.particle_places = arrays.count_rule_counts.data();
    pass.places.cell_places = arrays.count_rule_cell_counts.data();
    pass.places.descendant_total = descendant_totals[pass_index];
    pass.places.merged_total = tallies[pass_index].merged_chunk_count;
    pass.places.block_id_offsets = storage.count_rule_block_items.data();
    pass.places.id_stride = static_cast<std::uint32_t>(pass_count);
    pass.places.material_rank = static_cast<std::uint32_t>(pass_index);
    pass.places.first_id = first_id;
    pass.places.first_item = state.materials[pass.material_index].waiting_count;
  }

  // Step 5: the arrays to change. A material that writes none keeps its merge_wait_passes as they are. From here a
  // failure may leave a copy of values and written marks in the try.
  for (std::size_t pass_index = 0; pass_index < pass_count; ++pass_index) {
    MaterialPass& pass = passes[pass_index];
    if (tallies[pass_index].changed_wait_passes_count == 0) {
      continue;
    }
    std::expected<ArrayToChange<std::uint8_t>, ParticlesFailure> change =
        BuildMergeWaitPassesToChange(particles_try, pass.material_index, cell_blocks);
    if (!change.has_value()) {
      return std::unexpected(change.error());
    }
    pass.outputs.merge_wait_passes_to_write = change->write;
  }

  // Step 6: the ids given before each material's particles of each block: one number of new particles for each block
  // and material, summed block by block and inside a block material by material.
  std::uint64_t* block_items = storage.count_rule_block_items.data();
  const std::size_t id_entry_count = block_count * pass_count;
  for (const MaterialPass& pass : passes) {
    if (const std::expected<void, ParticlesFailure> written =
            ToLaunchResult(launches.write_block_item_counts(pass.input, pass.places, block_items), pass.material_index);
        !written.has_value()) {
      static_cast<void>(launches.wait());
      return std::unexpected(written.error());
    }
  }
  if (id_entry_count != 0) {
    if (const std::expected<void, ParticlesFailure> scanned =
            ToLaunchResult(launches.scan_block_item_counts(block_items, id_entry_count), 0);
        !scanned.has_value()) {
      static_cast<void>(launches.wait());
      return std::unexpected(scanned.error());
    }
  }

  // Step 7: the energies, before any array is written: they read the merge_wait_passes of before the pass. The
  // materials run in order, since the partial of a block continues what the materials before made of it.
  for (const MaterialPass& pass : passes) {
    if (const std::expected<void, ParticlesFailure> added = ToLaunchResult(
            launches.add_block_energies(
                pass.input,
                storage.count_rule_energy_change.data(),
                storage.count_rule_energy_lost.data()
            ),
            pass.material_index
        );
        !added.has_value()) {
      static_cast<void>(launches.wait());
      return std::unexpected(added.error());
    }
  }

  // Step 8: write. The launches of one material write disjoint places, and so do those of different materials.
  for (const MaterialPass& pass : passes) {
    if (pass.input.fields.particle_count != 0) {
      if (const std::expected<void, ParticlesFailure> written =
              ToLaunchResult(launches.write_particles(pass.input, pass.places, pass.outputs), pass.material_index);
          !written.has_value()) {
        static_cast<void>(launches.wait());
        return std::unexpected(written.error());
      }
    }
    if (const std::expected<void, ParticlesFailure> written =
            ToLaunchResult(launches.write_cells(pass.input, pass.places, pass.outputs), pass.material_index);
        !written.has_value()) {
      static_cast<void>(launches.wait());
      return std::unexpected(written.error());
    }
  }
  if (const std::expected<void, ParticlesFailure> waited = ToLaunchResult(launches.wait(), 0); !waited.has_value()) {
    return std::unexpected(waited.error());
  }

  // Step 9: the try's record, the energies read from the processor and summed in block order here.
  std::vector<double> block_energy_changes(block_count, 0.0);
  std::vector<double> block_energy_losts(block_count, 0.0);
  if (pass_count != 0 && block_count != 0) {
    if (const std::expected<void, BufferError> read =
            ReadBuffer(storage.count_rule_energy_change, 0, std::span<double>(block_energy_changes));
        !read.has_value()) {
      return std::unexpected(ToBufferFailure(read.error(), 0, block_count * sizeof(double)));
    }
    if (const std::expected<void, BufferError> read =
            ReadBuffer(storage.count_rule_energy_lost, 0, std::span<double>(block_energy_losts));
        !read.has_value()) {
      return std::unexpected(ToBufferFailure(read.error(), 0, block_count * sizeof(double)));
    }
  }
  AdjustParticleCountResult result;
  for (std::size_t pass_index = 0; pass_index < pass_count; ++pass_index) {
    const CountRuleStatus& tally = tallies[pass_index];
    MaterialTryState& material_state = state.materials[passes[pass_index].material_index];
    result.mismatched_particle_count += tally.mismatched_particle_count;
    result.split_count += tally.split_parent_count;
    result.merged_group_count += tally.merged_chunk_count;
    result.skipped_too_spread_count += tally.skipped_chunk_count;
    result.waiting_particle_count += tally.waiting_particle_count;
    result.lone_particle_count += tally.lone_particle_count;
    material_state.removal_mark_count += tally.split_parent_count + tally.merged_member_count;
    material_state.waiting_count += descendant_totals[pass_index] + tally.merged_chunk_count;
  }
  state.next_particle_id = first_id + all_new_particle_total;
  std::fill_n(state.is_block_adjusted.begin() + cell_blocks.first_block, block_count, std::uint8_t{1});
  result.kinetic_energy_change =
      math::TreeSumOf(block_energy_changes.size(), [&block_energy_changes](std::size_t block) {
        return block_energy_changes[block];
      });
  result.kinetic_energy_lost = math::TreeSumOf(block_energy_losts.size(), [&block_energy_losts](std::size_t block) {
    return block_energy_losts[block];
  });
  return result;
}
// NOLINTEND(readability-function-cognitive-complexity)

#if defined(FLUIDITY_HAS_GPU)
// The stack the count rule's GPU functions need, from the compiled functions, and the threads that keep one.
std::expected<void, ParticlesFailure> ReserveGpuStack() {
  std::uint64_t bytes_per_thread = 0;
  std::uint64_t resident_threads = 0;
  if (ComputeLargestCountRuleStackOnGpu(&bytes_per_thread) != RunOnCallStatus::kDone
      || ComputeCountRuleResidentThreadsOnGpu(&resident_threads) != RunOnCallStatus::kDone) {
    return std::unexpected(ParticlesFailure{.error = ParticlesError::kRunOnCallFailed});
  }
  const RunOnCallStatus reserved = ReserveCountRuleStackOnGpu(bytes_per_thread);
  if (reserved == RunOnCallStatus::kOutOfMemory) {
    return std::unexpected(
        ParticlesFailure{
            .error = ParticlesError::kOutOfMemory,
            .magnitude = static_cast<double>(bytes_per_thread * resident_threads),
        }
    );
  }
  return ToLaunchResult(reserved, 0);
}
#endif

}  // namespace

std::expected<AdjustParticleCountResult, ParticlesFailure>
AdjustParticleCount(ParticlesTry& particles_try, const grid::StaggeredGrid& grid, grid::CellBlockRange cell_blocks) {
  const ParticlesTryState& state = ParticlesTryAccess::State(particles_try);
  const ParticlesStorage& storage = ToStorage(ParticlesTryAccess::Owner(particles_try));
  const std::expected<grid::GridTables, ParticlesFailure> tables = CheckCall(storage, state, grid, cell_blocks);
  if (!tables.has_value()) {
    return std::unexpected(tables.error());
  }
#if defined(FLUIDITY_HAS_GPU)
  if (storage.run_on == RunOn::kGpu) {
    return AdjustParticleCountWith(kGpuLaunches, particles_try, *tables, cell_blocks);
  }
#endif
  // Particles on the GPU cannot be built without GPU code, so a build without it never gets here with them.
  return AdjustParticleCountWith(kCpuLaunches, particles_try, *tables, cell_blocks);
}

std::expected<void, ParticlesFailure> ApplyCountRuleStack(const ParticlesSettings& settings) {
#if defined(FLUIDITY_HAS_GPU)
  const auto may_be_split_and_merged = [](const MaterialParticlesSettings& material) {
    return material.count_rule == CountRule::kMayBeSplitAndMerged;
  };
  if (settings.run_on != RunOn::kGpu || !std::ranges::any_of(settings.materials, may_be_split_and_merged)) {
    return {};
  }
  return ReserveGpuStack();
#else
  static_cast<void>(settings);
  return {};
#endif
}

std::expected<MemoryEstimateEntry, ParticlesFailure> BuildCountRuleStackEstimate(RunOn run_on) {
  MemoryEstimateEntry entry = {
      .name = "particles: GPU stack of the count rule",
      .counted_per = CountedPer::kGivenCount,
      .given_count = 0,
      .bytes_each = 0,
      .copies = 1,
      .kept_for = KeptFor::kWholeRun,
      .where = MemoryWhere::kDriverStack,
  };
  if (run_on == RunOn::kCpu) {
    return entry;
  }
  if (!CheckCanRunOn(run_on).has_value()) {
    return std::unexpected(ParticlesFailure{.error = ParticlesError::kRunOnCallFailed});
  }
#if defined(FLUIDITY_HAS_GPU)
  std::uint64_t bytes_per_thread = 0;
  std::uint64_t resident_threads = 0;
  if (ComputeLargestCountRuleStackOnGpu(&bytes_per_thread) != RunOnCallStatus::kDone
      || ComputeCountRuleResidentThreadsOnGpu(&resident_threads) != RunOnCallStatus::kDone) {
    return std::unexpected(ParticlesFailure{.error = ParticlesError::kRunOnCallFailed});
  }
  entry.given_count = resident_threads;
  entry.bytes_each = static_cast<std::uint32_t>(bytes_per_thread);
  return entry;
#else
  // Without GPU code CheckCanRunOn never accepts the GPU, so no caller reaches this.
  return std::unexpected(ParticlesFailure{.error = ParticlesError::kRunOnCallFailed});
#endif
}

}  // namespace fluidity::particles
