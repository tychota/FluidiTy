#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/stable_order.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/particles/group_particles_by_block.h"
#include "fluidity/particles/group_particles_by_block_steps.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particle_memory_estimate.h"
#include "fluidity/particles/particles.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/particles_error_message.h"
#include "fluidity/particles/particles_storage.h"
#include "fluidity/particles/particles_try.h"

#if defined(FLUIDITY_HAS_GPU)
#include "fluidity/base/run_on_call.h"
#include "fluidity/particles/group_particles_by_block_gpu.h"
#include "fluidity/particles/particle_checks_steps.h"
#endif

namespace fluidity::particles {
namespace {

// One array of a material as bytes, with the waiting list's copy of it, for the move of step 6. An element is what one
// particle has of the array: one value, or ingredient_count values for the ingredient fractions.
struct ArrayBytes {
  ParticlesArray array = ParticlesArray::kId;
  std::span<const std::byte> committed;  // Read only: grouping never writes a committed buffer.
  std::span<std::byte> for_try;
  std::span<const std::byte> waiting;
  std::size_t element_bytes = 0;
};

// The arrays the waiting list holds, 14 at most, as bytes. A fixed array, so that building it allocates nothing.
struct MovedArrays {
  static constexpr std::size_t kMaxCount = 14;
  std::array<ArrayBytes, kMaxCount> items{};
  std::size_t count = 0;
};

template <BufferValue Value>
std::span<std::byte> ToBytes(Buffer<Value>& buffer) {
  return std::as_writable_bytes(std::span<Value>(buffer.data(), buffer.size()));
}

template <BufferValue Value>
std::span<const std::byte> ToBytes(const Buffer<Value>& buffer) {
  return std::as_bytes(std::span<const Value>(buffer.data(), buffer.size()));
}

// Adds the array to the list when the material carries it.
template <BufferValue Value>
void AddArrayBytes(
    MovedArrays& list,
    ParticlesArray array,
    ArrayPair<Value>& pair,
    const Buffer<Value>& waiting,
    std::size_t values_per_particle
) {
  if (pair.for_try.size() == 0) {
    return;
  }
  list.items[list.count] = {
      .array = array,
      .committed = ToBytes(std::as_const(pair.committed)),
      .for_try = ToBytes(pair.for_try),
      .waiting = ToBytes(waiting),
      .element_bytes = sizeof(Value) * values_per_particle,
  };
  list.count += 1;
}

// The arrays the waiting list holds, as bytes. position_when_grouped is not among them: grouping sets it.
MovedArrays BuildMovedArrays(MaterialStorage& arrays, std::size_t ingredient_count) {
  MovedArrays list;
  const WaitingList& waiting = arrays.waiting_list;
  AddArrayBytes(list, ParticlesArray::kId, arrays.id, waiting.id, 1);
  AddArrayBytes(list, ParticlesArray::kPosition, arrays.position, waiting.position, 1);
  AddArrayBytes(
      list,
      ParticlesArray::kVelocityForNextStep,
      arrays.velocity_for_next_step,
      waiting.velocity_for_next_step,
      1
  );
  AddArrayBytes(
      list,
      ParticlesArray::kFittedVelocityChange,
      arrays.fitted_velocity_change,
      waiting.fitted_velocity_change,
      1
  );
  AddArrayBytes(list, ParticlesArray::kMass, arrays.mass, waiting.mass, 1);
  AddArrayBytes(list, ParticlesArray::kRestVolume, arrays.rest_volume, waiting.rest_volume, 1);
  AddArrayBytes(list, ParticlesArray::kVolumeRatio, arrays.volume_ratio, waiting.volume_ratio, 1);
  AddArrayBytes(list, ParticlesArray::kFlags, arrays.flags, waiting.flags, 1);
  AddArrayBytes(list, ParticlesArray::kSizeLevel, arrays.size_level, waiting.size_level, 1);
  AddArrayBytes(list, ParticlesArray::kMergeWaitPasses, arrays.merge_wait_passes, waiting.merge_wait_passes, 1);
  AddArrayBytes(
      list,
      ParticlesArray::kIngredientFractions,
      arrays.ingredient_fractions,
      waiting.ingredient_fractions,
      ingredient_count
  );
  AddArrayBytes(list, ParticlesArray::kSpringyDeformation, arrays.springy_deformation, waiting.springy_deformation, 1);
  AddArrayBytes(
      list,
      ParticlesArray::kPermanentVolumeChange,
      arrays.permanent_volume_change,
      waiting.permanent_volume_change,
      1
  );
  AddArrayBytes(list, ParticlesArray::kPlateSide, arrays.plate_side, waiting.plate_side, 1);
  return list;
}

// Moves one array into the new order. Item `order[j]` of the input becomes particle j of the try's buffer. An input
// item below `grouped_count` is a particle of the try's arrays, any other a waiting one.
//
// A buffer that holds the committed values is gathered into the try buffer. A buffer the try already changed is
// gathered in place: the elements of the input are in the very buffer being written, so each 8-byte part of every
// element is first gathered into `working` and then written back. Parts, not elements, because the working array has
// 8 bytes for each particle whatever the array.
void MoveArray(
    const ArrayBytes& array,
    bool is_changed,
    std::size_t grouped_count,
    std::span<const std::uint32_t> order,
    std::span<std::byte> working
) {
  const std::size_t element_bytes = array.element_bytes;
  const std::span<const std::byte> newest =
      is_changed ? std::span<const std::byte>(array.for_try) : std::span<const std::byte>(array.committed);
  const auto find_source = [&](std::uint32_t item) {
    return item < grouped_count
        ? newest.subspan(std::size_t{item} * element_bytes, element_bytes)
        : array.waiting.subspan((std::size_t{item} - grouped_count) * element_bytes, element_bytes);
  };
  if (!is_changed) {
    for (std::size_t place = 0; place < order.size(); ++place) {
      const std::span<const std::byte> source = find_source(order[place]);
      std::ranges::copy(source, array.for_try.begin() + static_cast<std::ptrdiff_t>(place * element_bytes));
    }
    return;
  }
  for (std::size_t part_offset = 0; part_offset < element_bytes; part_offset += kGatherPartBytes) {
    const std::size_t part_bytes = std::min(kGatherPartBytes, element_bytes - part_offset);
    for (std::size_t place = 0; place < order.size(); ++place) {
      const std::span<const std::byte> source = find_source(order[place]).subspan(part_offset, part_bytes);
      std::ranges::copy(source, working.begin() + static_cast<std::ptrdiff_t>(place * kGatherPartBytes));
    }
    for (std::size_t place = 0; place < order.size(); ++place) {
      const auto written = working.begin() + static_cast<std::ptrdiff_t>(place * kGatherPartBytes);
      std::copy(
          written,
          written + static_cast<std::ptrdiff_t>(part_bytes),
          array.for_try.begin() + static_cast<std::ptrdiff_t>((place * element_bytes) + part_offset)
      );
    }
  }
}

// What the sort found out about one material: how many particles it keeps.
struct MaterialOrder {
  std::size_t kept_count = 0;  // Particles after grouping: the input without the dropped ones.
};

ParticlesFailure ToFailure(const BufferError error, std::size_t material_index) {
  ParticlesFailure failure = ToParticlesFailure(error, 0);
  failure.material_index = static_cast<std::uint32_t>(material_index);
  return failure;
}

#if !defined(FLUIDITY_HAS_GPU)
// The failure of a GPU call that cannot run: the particles are on the GPU and this build has no GPU code, which no call
// produces, since such particles cannot be built.
ParticlesFailure ToNoGpuFailure(std::size_t material_index) {
  return {.error = ParticlesError::kRunOnCallFailed, .material_index = static_cast<std::uint32_t>(material_index)};
}
#endif

#if defined(FLUIDITY_HAS_GPU)
// Turns the end of a GPU call into the success or the failure of the grouping.
std::expected<void, ParticlesFailure> ToResult(RunOnCallStatus status, std::size_t material_index) {
  if (status != RunOnCallStatus::kDone) {
    return std::unexpected(ToFailure(ToBufferError(status), material_index));
  }
  return {};
}
#endif

// Step 5, first pass: sets the key of every item to its id. A loop on the CPU, one launch on the GPU.
std::expected<void, ParticlesFailure>
FillIdKeys(RunOn run_on, const GroupingInputs& input, std::size_t material_index) {
  if (run_on == RunOn::kCpu) {
    for (std::size_t item = 0; item < input.item_count; ++item) {
      ApplyIdKeyAt(input, item);
    }
    return {};
  }
#if defined(FLUIDITY_HAS_GPU)
  if (input.item_count == 0) {
    return {};
  }
  return ToResult(FillIdKeysOnGpu(input), material_index);
#else
  return std::unexpected(ToNoGpuFailure(material_index));
#endif
}

// Steps 3 and 4: sets the key of every item to its grouping key and finds the lowest id of a kept item in no active
// cell: that id, or 0 when there is none. A minimum of integers, so whatever order the items are visited in.
std::expected<std::uint64_t, ParticlesFailure>
FindGroupingKeys(const ParticlesStorage& storage, const GroupingInputs& input, std::size_t material_index) {
  if (storage.run_on == RunOn::kCpu) {
    std::uint64_t lowest_outside_id = 0;
    for (std::size_t item = 0; item < input.item_count; ++item) {
      const std::uint64_t outside_id = ApplyGroupingKeyAt(input, item);
      if (outside_id != 0) {
        lowest_outside_id = lowest_outside_id == 0 ? outside_id : std::min(lowest_outside_id, outside_id);
      }
    }
    return lowest_outside_id;
  }
#if defined(FLUIDITY_HAS_GPU)
  if (input.item_count == 0) {
    return std::uint64_t{0};
  }
  if (const std::expected<void, ParticlesFailure> found =
          ToResult(FindLowestOutsideIdOnGpu(input, storage.lowest_failing_id.data()), material_index);
      !found.has_value()) {
    return std::unexpected(found.error());
  }
  std::uint64_t lowest_outside_id = kNoFailingParticleId;
  if (const std::expected<void, BufferError> read =
          ReadBuffer(storage.lowest_failing_id, std::span<std::uint64_t>(&lowest_outside_id, 1));
      !read.has_value()) {
    return std::unexpected(ToFailure(read.error(), material_index));
  }
  return lowest_outside_id == kNoFailingParticleId ? std::uint64_t{0} : lowest_outside_id;
#else
  return std::unexpected(ToNoGpuFailure(material_index));
#endif
}

// Gives the number of kept items: the places of the sorted order, from the start, whose key is below
// kDroppedGroupingKey. Dropped items have the largest key, so they are last.
// NOLINTBEGIN(bugprone-easily-swappable-parameters): a material index and an item count, as the callers name them.
std::expected<std::size_t, ParticlesFailure>
FindKeptCount(ParticlesStorage& storage, std::size_t material_index, std::size_t item_count) {
  MaterialStorage& arrays = storage.arrays[material_index];
  if (storage.run_on == RunOn::kCpu) {
    return ComputeKeyCountBelow(
        arrays.grouping_keys.data(),
        arrays.second_order.data(),
        item_count,
        kDroppedGroupingKey
    );
  }
#if defined(FLUIDITY_HAS_GPU)
  if (item_count == 0) {
    return std::size_t{0};
  }
  // The one-entry buffer of the lowest failing id is free after the keys were found: the count goes there.
  if (const std::expected<void, ParticlesFailure> counted = ToResult(
          CountKeptOnGpu(
              arrays.grouping_keys.data(),
              arrays.second_order.data(),
              item_count,
              storage.lowest_failing_id.data()
          ),
          material_index
      );
      !counted.has_value()) {
    return std::unexpected(counted.error());
  }
  std::uint64_t kept_count = 0;
  if (const std::expected<void, BufferError> read =
          ReadBuffer(storage.lowest_failing_id, std::span<std::uint64_t>(&kept_count, 1));
      !read.has_value()) {
    return std::unexpected(ToFailure(read.error(), material_index));
  }
  return static_cast<std::size_t>(kept_count);
#else
  return std::unexpected(ToNoGpuFailure(material_index));
#endif
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// Finds the order of one material's particles, the try's arrays then the waiting list, and leaves it in the material's
// second_order and the keys in its grouping_keys. Writes only those working buffers. Reads the newest id and position.
//
// Steps of <proc-group-particles>: 2 make the input  5 order, first pass (by id)  3 drop and 4 find the cell, together,
// for the keys and the lowest id outside the grid  5 order, second pass (by key). The first pass comes before the keys
// because it needs only the ids.
std::expected<MaterialOrder, ParticlesFailure> FindOrderOfMaterial(
    ParticlesStorage& storage,
    std::size_t material_index,
    const MaterialTryState& material_state,
    const grid::GridTables& tables
) {
  MaterialStorage& arrays = storage.arrays[material_index];
  const std::size_t grouped_count = material_state.particle_count;
  const std::size_t item_count = grouped_count + material_state.waiting_count;
  const bool has_changed_id = (material_state.changed_arrays & ToArrayBit(ParticlesArray::kId)) != 0;
  const bool has_changed_position = (material_state.changed_arrays & ToArrayBit(ParticlesArray::kPosition)) != 0;
  if (!storage.order_buffers.has_value()) {
    // BuildParticles always makes them, so a missing set is a fault in FluidiTy.
    return std::unexpected(
        ParticlesFailure{
            .error = ParticlesError::kInternalFault,
            .material_index = static_cast<std::uint32_t>(material_index),
        }
    );
  }
  OrderBuffers& order_buffers = *storage.order_buffers;
  // Step 2: the input is the grouped particles, then the waiting ones, so item i is a grouped particle below
  // grouped_count and a waiting one from there on. The removal marks are read only when some are set.
  const GroupingInputs input = {
      .tables = tables,
      .grouped_count = grouped_count,
      .item_count = item_count,
      .grouped_id = has_changed_id ? arrays.id.for_try.data() : arrays.id.committed.data(),
      .grouped_position = has_changed_position ? arrays.position.for_try.data() : arrays.position.committed.data(),
      .removal_marks = material_state.removal_mark_count != 0 ? arrays.removal_marks.data() : nullptr,
      .waiting_id = arrays.waiting_list.id.data(),
      .waiting_position = arrays.waiting_list.position.data(),
      .keys = arrays.grouping_keys.data(),
  };

  // Step 5, first pass: ids are unique, so the first pass puts the items in id order and the second keeps it for equal
  // keys.
  if (const std::expected<void, ParticlesFailure> filled = FillIdKeys(storage.run_on, input, material_index);
      !filled.has_value()) {
    return std::unexpected(filled.error());
  }
  if (const std::expected<void, BufferError> sorted =
          BuildStableOrder(arrays.grouping_keys, item_count, nullptr, arrays.first_order, order_buffers);
      !sorted.has_value()) {
    return std::unexpected(ToFailure(sorted.error(), material_index));
  }

  // Steps 3 and 4: a removed or replaced particle gets the largest key and is not looked up, so one outside the grid is
  // no error. Of the kept particles outside the grid the lowest id is reported, whatever order the sort gives.
  // ComputeGroupingKey uses FindCellAt without `near`: the answer is the same with or without it, and `near` only saves
  // the search. No block is known for a waiting particle, and a grouped one may have left the block it was grouped in.
  const std::expected<std::uint64_t, ParticlesFailure> lowest_outside =
      FindGroupingKeys(storage, input, material_index);
  if (!lowest_outside.has_value()) {
    return std::unexpected(lowest_outside.error());
  }
  if (*lowest_outside != 0) {
    return std::unexpected(
        ParticlesFailure{
            .error = ParticlesError::kOutsideGrid,
            .material_index = static_cast<std::uint32_t>(material_index),
            .particle_id = *lowest_outside,
        }
    );
  }

  // Step 5, second pass: the second pass is stable, so equal keys stay in id order and the dropped items, with the
  // largest key, are last.
  if (const std::expected<void, BufferError> sorted =
          BuildStableOrder(arrays.grouping_keys, item_count, &arrays.first_order, arrays.second_order, order_buffers);
      !sorted.has_value()) {
    return std::unexpected(ToFailure(sorted.error(), material_index));
  }
  const std::expected<std::size_t, ParticlesFailure> kept_count = FindKeptCount(storage, material_index, item_count);
  if (!kept_count.has_value()) {
    return std::unexpected(kept_count.error());
  }
  return MaterialOrder{.kept_count = *kept_count};
}

// Writes group_begin and cell_begin of the try for the kept particles, whose keys in order are
// keys[order[0]] ... keys[order[kept_count - 1]], ascending.
//
// Method: one walk. The begin of a block is the index of its first particle, or of the next block's when it has none;
// the begin of a cell place, counted from its block's begin, is the index of its first particle or of the next
// place's. So each entry is written when the walk reaches the first particle after it, and the entries after the last
// particle are written at the end. The GPU finds the same numbers by a search for each entry
// (ApplyGroupBeginAt, ApplyCellBeginAt).
// Example: keys 0, 0, 1, 64 over 2 blocks: group_begin {0, 3, 4}; cell_begin of block 0 is 0, 2, 3, 3, ... and of
// block 1 it is 0, 1, 1, ...: place 64 starts at index 3, and the places after it start at 4 - 3 = 1.
void WriteTables(
    MaterialStorage& arrays,
    std::span<const std::uint32_t> order,
    std::span<const std::uint64_t> keys,
    std::uint32_t block_count
) {
  std::uint64_t* group_begin = arrays.group_begin.for_try.data();
  std::uint32_t* cell_begin = arrays.cell_begin.for_try.data();
  constexpr std::size_t kPlaces = grid::kCellPlacesPerBlock;
  std::size_t next_group = 0;
  std::size_t next_place = 0;
  for (std::size_t index = 0; index < order.size(); ++index) {
    const std::uint64_t key = keys[order[index]];
    const std::size_t block = key / kPlaces;
    assert(block < block_count);
    while (next_group <= block) {
      group_begin[next_group] = index;
      next_group += 1;
    }
    while (next_place <= key) {
      cell_begin[next_place] = static_cast<std::uint32_t>(index - group_begin[next_place / kPlaces]);
      next_place += 1;
    }
  }
  while (next_group <= block_count) {
    group_begin[next_group] = order.size();
    next_group += 1;
  }
  while (next_place < std::size_t{block_count} * kPlaces) {
    cell_begin[next_place] = static_cast<std::uint32_t>(order.size() - group_begin[next_place / kPlaces]);
    next_place += 1;
  }
}

// Step 6 and the data of step 7 on the CPU: moves every array into the new order, sets position_when_grouped, writes
// the two tables and clears the removal marks. Cannot fail: it touches CPU memory only.
// NOLINTBEGIN(bugprone-easily-swappable-parameters): a kept count and a block count, as the callers name them.
void MoveArraysOnCpu(
    MaterialStorage& arrays,
    const MovedArrays& moved_arrays,
    const MaterialTryState& material_state,
    std::size_t kept_count,
    std::uint32_t block_count
) {
  const std::size_t grouped_count = material_state.particle_count;
  const std::span<const std::uint32_t> order(arrays.second_order.data(), kept_count);
  const std::span<std::byte> working = ToBytes(arrays.regroup_working_array);
  for (const ArrayBytes& array : std::span<const ArrayBytes>(moved_arrays.items.data(), moved_arrays.count)) {
    const bool is_changed = (material_state.changed_arrays & ToArrayBit(array.array)) != 0;
    MoveArray(array, is_changed, grouped_count, order, working);
  }
  std::copy_n(arrays.position.for_try.data(), kept_count, arrays.position_when_grouped.for_try.data());
  WriteTables(
      arrays,
      order,
      std::span<const std::uint64_t>(arrays.grouping_keys.data(), arrays.grouping_keys.size()),
      block_count
  );
  if (material_state.removal_mark_count != 0) {
    std::fill_n(arrays.removal_marks.data(), grouped_count, std::uint8_t{0});
  }
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// The same on the GPU: the tables by a search for each entry, one gather for each array, a copy of the positions inside
// the GPU, and a launch that clears the removal marks. Waits for the GPU before it returns, so that its errors are
// reported here.
// NOLINTBEGIN(bugprone-easily-swappable-parameters): a kept count, a block count and a material index, as named.
std::expected<void, ParticlesFailure> MoveArraysOnGpu(
    // NOLINTNEXTLINE(misc-const-correctness): the GPU build writes the arrays; the CPU build only ignores them.
    MaterialStorage& arrays,
    const MovedArrays& moved_arrays,
    const MaterialTryState& material_state,
    std::size_t kept_count,
    std::uint32_t block_count,
    std::size_t material_index
) {
#if defined(FLUIDITY_HAS_GPU)
  const std::size_t grouped_count = material_state.particle_count;
  const GroupTablesCall tables_call = {
      .keys = arrays.grouping_keys.data(),
      .order = arrays.second_order.data(),
      .kept_count = kept_count,
      .block_count = block_count,
      .group_begin = arrays.group_begin.for_try.data(),
      .cell_begin = arrays.cell_begin.for_try.data(),
  };
  if (const std::expected<void, ParticlesFailure> written =
          ToResult(WriteGroupTablesOnGpu(tables_call), material_index);
      !written.has_value()) {
    return written;
  }
  if (kept_count != 0) {
    for (const ArrayBytes& array : std::span<const ArrayBytes>(moved_arrays.items.data(), moved_arrays.count)) {
      const bool is_changed = (material_state.changed_arrays & ToArrayBit(array.array)) != 0;
      const GatherCall call = {
          .newest = is_changed ? array.for_try.data() : array.committed.data(),
          .waiting = array.waiting.data(),
          .destination = array.for_try.data(),
          .working = ToBytes(arrays.regroup_working_array).data(),
          .order = arrays.second_order.data(),
          .grouped_count = grouped_count,
          .place_count = kept_count,
          .element_bytes = array.element_bytes,
      };
      if (const std::expected<void, ParticlesFailure> gathered =
              ToResult(is_changed ? GatherArrayInPlaceOnGpu(call) : GatherArrayOnGpu(call), material_index);
          !gathered.has_value()) {
        return gathered;
      }
    }
    if (const std::expected<void, BufferError> copied =
            CopyBuffer(arrays.position.for_try, 0, kept_count, arrays.position_when_grouped.for_try, 0);
        !copied.has_value()) {
      return std::unexpected(ToFailure(copied.error(), material_index));
    }
  }
  if (material_state.removal_mark_count != 0 && grouped_count != 0) {
    if (const std::expected<void, ParticlesFailure> cleared =
            ToResult(ClearBytesOnGpu(arrays.removal_marks.data(), grouped_count), material_index);
        !cleared.has_value()) {
      return cleared;
    }
  }
  return ToResult(WaitForGroupingOnGpu(), material_index);
#else
  static_cast<void>(arrays);
  static_cast<void>(moved_arrays);
  static_cast<void>(material_state);
  static_cast<void>(kept_count);
  static_cast<void>(block_count);
  return std::unexpected(ToNoGpuFailure(material_index));
#endif
}

// NOLINTEND(bugprone-easily-swappable-parameters)

// Moves every array of one material into the new order, writes position_when_grouped and the two tables, and updates
// the try's record of the material. On the CPU it cannot fail, since it touches CPU memory only after the order was
// found. On the GPU a failed call returns its failure and leaves this material's tables and arrays unspecified. The
// materials before it are already regrouped, their waiting lists consumed and their removal marks cleared, while the
// try still records the old grid version and block count: the caller must reject the try.
// Steps of <proc-group-particles>: 6 move  7 mark.
std::expected<void, ParticlesFailure> MoveMaterial(
    ParticlesStorage& storage,
    std::size_t material_index,
    const MaterialOrder& material_order,
    std::uint32_t block_count,
    MaterialTryState& material_state
) {
  MaterialStorage& arrays = storage.arrays[material_index];
  const std::size_t kept_count = material_order.kept_count;
  const MovedArrays moved_arrays = BuildMovedArrays(arrays, storage.materials[material_index].ingredient_count);
  // Step 6: move every array. Step 7: position_when_grouped is the position just moved. The tables come from the sorted
  // keys.
  if (storage.run_on == RunOn::kCpu) {
    MoveArraysOnCpu(arrays, moved_arrays, material_state, kept_count, block_count);
  } else if (
      const std::expected<void, ParticlesFailure> moved =
          MoveArraysOnGpu(arrays, moved_arrays, material_state, kept_count, block_count, material_index);
      !moved.has_value()
  ) {
    return moved;
  }
  std::uint32_t changed_arrays = material_state.changed_arrays;
  for (const ArrayBytes& array : std::span<const ArrayBytes>(moved_arrays.items.data(), moved_arrays.count)) {
    changed_arrays |= ToArrayBit(array.array);
  }
  changed_arrays |= ToArrayBit(ParticlesArray::kPositionWhenGrouped) | ToArrayBit(ParticlesArray::kGroupBegin)
      | ToArrayBit(ParticlesArray::kCellBegin);

  // The removal marks named particles of the old arrays, and none is left in the new ones.
  material_state.particle_count = kept_count;
  material_state.waiting_count = 0;
  material_state.removal_mark_count = 0;
  material_state.changed_arrays = changed_arrays;
  // The move wrote every array in full for every block of the new grouping, so none is partly written, whatever the
  // marks said before. This is also why CommitTry finds the arrays of a try that only grouped written everywhere.
  if (const std::expected<void, BufferError> marked = ApplyGroupingWrittenMarks(arrays, material_state, block_count);
      !marked.has_value()) {
    return std::unexpected(ToFailure(marked.error(), material_index));
  }
  return {};
}

// Finds, among the grouped particles of one material, the one with the lowest id that moved too far. Gives its failure,
// or ParticlesFailure{} when none did; the unexpected value is a GPU call that failed. Whatever order the particles are
// visited in, the answer is the minimum of integers. On the GPU it takes two passes, as CheckParticles does: the
// lowest id by an integer minimum, then the failure written by the thread that holds that id.
std::expected<ParticlesFailure, ParticlesFailure>
FindLowestMovedTooFar(const ParticlesStorage& storage, const MovedTooFarInputs& input, std::size_t material_index) {
  if (storage.run_on == RunOn::kCpu) {
    ParticlesFailure lowest_failure{};
    for (std::size_t particle = 0; particle < input.particle_count; ++particle) {
      const ParticlesFailure failure = ComputeMovedTooFarFailureAt(input, particle);
      const bool is_first_failure = lowest_failure.error == ParticlesError::kNone;
      if (failure.error != ParticlesError::kNone
          && (is_first_failure || failure.particle_id < lowest_failure.particle_id)) {
        lowest_failure = failure;
      }
    }
    return lowest_failure;
  }
#if defined(FLUIDITY_HAS_GPU)
  if (input.particle_count == 0) {
    return ParticlesFailure{};
  }
  if (const std::expected<void, ParticlesFailure> found =
          ToResult(FindLowestMovedTooFarIdOnGpu(input, storage.lowest_failing_id.data()), material_index);
      !found.has_value()) {
    return std::unexpected(found.error());
  }
  std::uint64_t lowest_moved_id = kNoFailingParticleId;
  if (const std::expected<void, BufferError> read =
          ReadBuffer(storage.lowest_failing_id, std::span<std::uint64_t>(&lowest_moved_id, 1));
      !read.has_value()) {
    return std::unexpected(ToFailure(read.error(), material_index));
  }
  if (lowest_moved_id == kNoFailingParticleId) {
    return ParticlesFailure{};
  }
  if (const std::expected<void, ParticlesFailure> written = ToResult(
          WriteMovedTooFarFailureOnGpu(input, storage.lowest_failing_id.data(), storage.run_on_failure.data()),
          material_index
      );
      !written.has_value()) {
    return std::unexpected(written.error());
  }
  ParticlesFailure failure;
  if (const std::expected<void, BufferError> read =
          ReadBuffer(storage.run_on_failure, std::span<ParticlesFailure>(&failure, 1));
      !read.has_value()) {
    return std::unexpected(ToFailure(read.error(), material_index));
  }
  return failure;
#else
  return std::unexpected(ToNoGpuFailure(material_index));
#endif
}

}  // namespace

std::expected<void, ParticlesFailure>
GroupParticlesByBlock(ParticlesTry& particles_try, const grid::StaggeredGrid& grid) {
  // Steps of <proc-group-particles>: 1 check the grid  2 to 5 find the order of every material  6 move every material
  // 7 mark: position_when_grouped, the waiting lists and the record of the grid version.
  ParticlesTryState& state = ParticlesTryAccess::State(particles_try);
  ParticlesStorage& storage = ToStorage(ParticlesTryAccess::Owner(particles_try));

  // Step 1: the processors, and a grid with more blocks than the tables have room for fails before anything is read.
  if (grid.run_on() != storage.run_on) {
    return std::unexpected(ParticlesFailure{.error = ParticlesError::kBadInput});
  }
  const std::uint32_t block_count = grid.counts().cell_blocks;
  if (block_count > storage.max_cell_blocks) {
    return std::unexpected(
        ParticlesFailure{.error = ParticlesError::kTooManyParticles, .magnitude = static_cast<double>(block_count)}
    );
  }
  // An array a stage changed for some cell blocks only has newest values in both of its buffers, and the move reads the
  // try buffer. The committed values of the unwritten blocks are copied into it first. No newest value changes.
  for (std::size_t index = 0; index < state.materials.size(); ++index) {
    const std::uint32_t changed_arrays = state.materials[index].changed_arrays;
    const FieldList every_field = {.bits = 0xFFFFU};
    if (const std::expected<void, BufferError> filled = CopyCommittedValuesOfUnwrittenBlocks(
            storage.arrays[index],
            changed_arrays,
            every_field,
            {.first_block = 0, .block_count = state.block_count}
        );
        !filled.has_value()) {
      return std::unexpected(ToFailure(filled.error(), index));
    }
  }
  const grid::GridTables tables = grid.tables(storage.run_on);

  // Steps 2 to 5: every material is checked before any array is moved, so a failure leaves the try as it was.
  // Ids are unique across all materials, so a kept particle outside the grid is reported by its id: the lowest over all
  // materials, whichever material holds it. Every material is therefore searched before the failure is returned. Any
  // other failure is returned at once.
  std::vector<MaterialOrder> material_orders;
  material_orders.reserve(state.materials.size());
  ParticlesFailure lowest_outside_failure{};
  for (std::size_t index = 0; index < state.materials.size(); ++index) {
    const std::expected<MaterialOrder, ParticlesFailure> found =
        FindOrderOfMaterial(storage, index, state.materials[index], tables);
    if (!found.has_value()) {
      const ParticlesFailure failure = found.error();
      if (failure.error != ParticlesError::kOutsideGrid) {
        return std::unexpected(failure);
      }
      const bool is_first_outside = lowest_outside_failure.error == ParticlesError::kNone;
      if (is_first_outside || failure.particle_id < lowest_outside_failure.particle_id) {
        lowest_outside_failure = failure;
      }
      continue;
    }
    material_orders.push_back(*found);
  }
  if (lowest_outside_failure.error != ParticlesError::kNone) {
    return std::unexpected(lowest_outside_failure);
  }

  // Steps 6 and 7, the first part: every material.
  for (std::size_t index = 0; index < state.materials.size(); ++index) {
    if (const std::expected<void, ParticlesFailure> moved =
            MoveMaterial(storage, index, material_orders[index], block_count, state.materials[index]);
        !moved.has_value()) {
      return std::unexpected(moved.error());
    }
  }

  // Step 7, the record: the grid the groups belong to, which a commit takes over.
  state.block_count = block_count;
  state.grid_version = grid.version();
  state.has_grouped = true;
  ++state.grouping_count;
  state.is_block_adjusted.assign(block_count, 0);
  // The groups are no longer those WriteParticleGroups copied.
  state.loaded_piece.reset();
  return {};
}

std::expected<void, ParticlesFailure>
CheckGrouping(const ParticlesTry& particles_try, const grid::StaggeredGrid& grid, const GroupingSettings& settings) {
  const ParticlesTryState& state = ParticlesTryAccess::State(particles_try);
  const ParticlesStorage& storage = ToStorage(ParticlesTryAccess::Owner(particles_try));

  // Stale first: a particle that waits or is marked, or a grid of another version, makes every position check moot.
  for (std::size_t index = 0; index < state.materials.size(); ++index) {
    const MaterialTryState& material_state = state.materials[index];
    const std::size_t unfinished_count = material_state.waiting_count + material_state.removal_mark_count;
    if (unfinished_count != 0) {
      return std::unexpected(
          ParticlesFailure{
              .error = ParticlesError::kGroupingStale,
              .material_index = static_cast<std::uint32_t>(index),
              .magnitude = static_cast<double>(unfinished_count),
          }
      );
    }
  }
  if (state.grid_version.value != grid.version().value) {
    return std::unexpected(ParticlesFailure{.error = ParticlesError::kGroupingStale});
  }

  // The move is measured on the newest position. A stage that wrote it for some blocks only keeps it in two buffers, so
  // the committed positions of the unwritten blocks are copied into the try buffer first. No newest value changes.
  ParticlesStorage& mutable_storage = ToStorage(ParticlesTryAccess::Owner(particles_try));
  for (std::size_t index = 0; index < state.materials.size(); ++index) {
    const FieldList position = ToFieldList({Field::kPosition});
    if (const std::expected<void, BufferError> filled = CopyCommittedValuesOfUnwrittenBlocks(
            mutable_storage.arrays[index],
            state.materials[index].changed_arrays,
            position,
            {.first_block = 0, .block_count = state.block_count}
        );
        !filled.has_value()) {
      return std::unexpected(ToFailure(filled.error(), index));
    }
  }

  // Moved too far: the lowest id over all materials. Ids are unique across materials, so each material gives its own
  // lowest id and the lowest of those is the answer, whichever material holds it.
  ParticlesFailure lowest_failure{};
  for (std::size_t index = 0; index < state.materials.size(); ++index) {
    const MaterialTryState& material_state = state.materials[index];
    const MaterialStorage& arrays = storage.arrays[index];
    const bool has_changed_id = (material_state.changed_arrays & ToArrayBit(ParticlesArray::kId)) != 0;
    const bool has_changed_position = (material_state.changed_arrays & ToArrayBit(ParticlesArray::kPosition)) != 0;
    const bool has_changed_grouped =
        (material_state.changed_arrays & ToArrayBit(ParticlesArray::kPositionWhenGrouped)) != 0;
    const MovedTooFarInputs input = {
        .id = has_changed_id ? arrays.id.for_try.data() : arrays.id.committed.data(),
        .position = has_changed_position ? arrays.position.for_try.data() : arrays.position.committed.data(),
        .position_when_grouped = has_changed_grouped ? arrays.position_when_grouped.for_try.data()
                                                     : arrays.position_when_grouped.committed.data(),
        .particle_count = material_state.particle_count,
        .max_move_since_grouped = settings.max_move_since_grouped,
    };
    const std::expected<ParticlesFailure, ParticlesFailure> found = FindLowestMovedTooFar(storage, input, index);
    if (!found.has_value()) {
      return std::unexpected(found.error());
    }
    const bool is_first_failure = lowest_failure.error == ParticlesError::kNone;
    if (found->error != ParticlesError::kNone
        && (is_first_failure || found->particle_id < lowest_failure.particle_id)) {
      lowest_failure = *found;
      lowest_failure.material_index = static_cast<std::uint32_t>(index);
    }
  }
  if (lowest_failure.error != ParticlesError::kNone) {
    return std::unexpected(lowest_failure);
  }
  return {};
}

}  // namespace fluidity::particles
