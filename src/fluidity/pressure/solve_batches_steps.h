// The per-block loops that fill the loaded piece of a solve batch from the whole grid's arrays, shared by the CPU and
// the GPU.
//
// Purpose: give the one place that says which values of the whole array a loaded block holds, so the CPU copy that
//   fills the copy buffer and the GPU function of a batched GPU run gather the same values in the same order.
//
// Idea: the loaded piece holds the range and its border blocks in the whole grid's order, and its piece map says, for
//   each loaded block, the block's index in the whole grid. A loaded block holds exactly the values of that whole
//   block, unchanged, so a gather is a copy of whole blocks through the map. An array with a variable item count per
//   block (an array with a begin offset per block) copies the items of each whole block and gives the loaded blocks
//   their own begin offsets, which count from 0 over the loaded blocks only. Nothing here writes back: a batch writes
//   back its range alone, which is one run of both arrays, so the write back is one slice copy that needs no loop.
//   Example: a piece map [1, 2, 4, 5, 6, 8] and 64 values per block: loaded block 2 is the 64 values that start at
//   value 4 * 64 of the whole array. With 1, 0, 3, 2, 0, 1 items in whole blocks 1, 2, 4, 5, 6, 8 the loaded begin
//   offsets are [0, 1, 1, 4, 6, 6, 7].
//   On the GPU, a whole array that stays on the run's processor is gathered by one thread for each loaded value
//   (CopyLoadedValueBytesAt): the same bytes at the same places as the loops above, so the loaded array is the same
//   whichever form gathers it. A value is copied as bytes, so one gather serves every streamed type.
//   The group partials of a batched sum are the second per-thread step: one thread for each partial adds the members
//   of one group inside one block, in the order of the member list (ComputeGroupPartialAt).
//
// Words:
//   loaded block         a block of the loaded piece, by its index in the piece
//   block in whole grid  the index in the whole grid of a loaded block: the piece map's entry
//   begin offset         for an array counted per item, the index of a block's first item; the block's items end where
//                        the next block's begin
//
// Owns:    CopyBlockValues, CopyLoadedValues, ApplyLoadedBeginOffsets, CopyLoadedItems, CopyLoadedValueBytesAt,
//          ComputeGroupPartialAt
// Uses:    FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h), ComputeGroupBlockPartial (pressure/block_sums_steps.h)
// Used by: solve_batches_cpu.cc, and the GPU functions of a batched GPU run (pressure/solve_batches_gpu.cu)
// Read:    docs/method-paper/fluidity-method.typ <sec-solve-in-batches>

#pragma once

#include <cassert>
#include <cstdint>

#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/pressure/block_sums_steps.h"

namespace fluidity::pressure {

// Copies the values of one whole block into one loaded block: loaded_values[loaded_block * values_per_block + i] =
// whole_values[block_in_whole_grid * values_per_block + i] for i below values_per_block. Indexes are in values, and
// the unit is the unit of the values.
// Requires: whole_values holds at least (block_in_whole_grid + 1) * values_per_block values and loaded_values at least
//   (loaded_block + 1) * values_per_block; the two arrays do not overlap.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: a whole block index, a loaded block index and a size, each named for what it counts.
template <typename Value>
FLUIDITY_CPU_AND_GPU inline void CopyBlockValues(
    const Value* whole_values,
    std::uint32_t block_in_whole_grid,
    std::uint32_t values_per_block,
    std::uint32_t loaded_block,
    Value* loaded_values
) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  assert(values_per_block == 0 || (whole_values != nullptr && loaded_values != nullptr));
  // 64 bits: a block index times the values of a block can pass 2^32 for a big grid.
  const std::uint64_t first_whole_value = static_cast<std::uint64_t>(block_in_whole_grid) * values_per_block;
  const std::uint64_t first_loaded_value = static_cast<std::uint64_t>(loaded_block) * values_per_block;
  for (std::uint32_t value_in_block = 0; value_in_block < values_per_block; ++value_in_block) {
    loaded_values[first_loaded_value + value_in_block] = whole_values[first_whole_value + value_in_block];
  }
}

// Gathers every loaded block, in piece order: CopyBlockValues for loaded block 0 up to loaded_block_count - 1, each
// from the whole block that block_in_whole_grid[loaded block] names.
// Requires: block_in_whole_grid holds loaded_block_count entries; the arrays are as CopyBlockValues asks.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: a count and a size, each named for what it counts.
template <typename Value>
FLUIDITY_CPU_AND_GPU inline void CopyLoadedValues(
    const Value* whole_values,
    const std::uint32_t* block_in_whole_grid,
    std::uint32_t loaded_block_count,
    std::uint32_t values_per_block,
    Value* loaded_values
) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  for (std::uint32_t loaded_block = 0; loaded_block < loaded_block_count; ++loaded_block) {
    CopyBlockValues(whole_values, block_in_whole_grid[loaded_block], values_per_block, loaded_block, loaded_values);
  }
}

// Writes the begin offsets of the loaded blocks, loaded_begin_of_block[0 .. loaded_block_count], and returns the item
// count of all loaded blocks. Loaded block b has as many items as the whole block block_in_whole_grid[b]
// (whole_begin_of_block[w + 1] - whole_begin_of_block[w]); the offsets are the running sum of those counts, from 0, in
// piece order, so loaded_begin_of_block[loaded_block_count] is the returned count.
// Requires: block_in_whole_grid holds loaded_block_count entries; whole_begin_of_block holds an entry for each of
//   them and the entry after, and does not decrease over the blocks named; loaded_begin_of_block holds
//   loaded_block_count + 1 entries.
// Returns: items, in 64 bits so that no sum wraps; the caller checks it against the room of its loaded array.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: three arrays of 32-bit entries, each named for what it holds.
FLUIDITY_CPU_AND_GPU inline std::uint64_t ApplyLoadedBeginOffsets(
    const std::uint32_t* whole_begin_of_block,
    const std::uint32_t* block_in_whole_grid,
    std::uint32_t loaded_block_count,
    std::uint32_t* loaded_begin_of_block
) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  std::uint64_t item_count = 0;
  loaded_begin_of_block[0] = 0;
  for (std::uint32_t loaded_block = 0; loaded_block < loaded_block_count; ++loaded_block) {
    const std::uint32_t block = block_in_whole_grid[loaded_block];
    assert(whole_begin_of_block[block] <= whole_begin_of_block[block + 1]);
    item_count += whole_begin_of_block[block + 1] - whole_begin_of_block[block];
    // Truncated to 32 bits like the array it fills; a count above 2^32 - 1 is the caller's failure to report.
    loaded_begin_of_block[loaded_block + 1] = static_cast<std::uint32_t>(item_count);
  }
  return item_count;
}

// Copies the items of every loaded block, in piece order: the items of whole block block_in_whole_grid[b], which are
// whole_items[whole_begin_of_block[w] .. whole_begin_of_block[w + 1]), go to
// loaded_items[loaded_begin_of_block[b] ..]. The begin offsets of the loaded blocks are those of
// ApplyLoadedBeginOffsets.
// Requires: the arrays are as ApplyLoadedBeginOffsets and the whole items hold every item of the blocks named;
//   loaded_items holds loaded_begin_of_block[loaded_block_count] items; the two item arrays do not overlap.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: three arrays of 32-bit entries and two item arrays, each named for what it holds.
template <typename Value>
FLUIDITY_CPU_AND_GPU inline void CopyLoadedItems(
    const Value* whole_items,
    const std::uint32_t* whole_begin_of_block,
    const std::uint32_t* block_in_whole_grid,
    std::uint32_t loaded_block_count,
    const std::uint32_t* loaded_begin_of_block,
    Value* loaded_items
) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  for (std::uint32_t loaded_block = 0; loaded_block < loaded_block_count; ++loaded_block) {
    const std::uint32_t block = block_in_whole_grid[loaded_block];
    const std::uint32_t first_whole_item = whole_begin_of_block[block];
    const std::uint32_t item_count_in_block = whole_begin_of_block[block + 1] - first_whole_item;
    const std::uint32_t first_loaded_item = loaded_begin_of_block[loaded_block];
    for (std::uint32_t item_in_block = 0; item_in_block < item_count_in_block; ++item_in_block) {
      loaded_items[first_loaded_item + item_in_block] = whole_items[first_whole_item + item_in_block];
    }
  }
}

// Copies one value of the loaded array: the value `loaded_value` of the loaded blocks in piece order, which is value
// loaded_value % values_per_block of loaded block loaded_value / values_per_block. It comes from the same value of
// the whole block that block_in_whole_grid names for that loaded block, and is copied as bytes_per_value bytes, so
// every streamed type shares the one step. For every loaded_value below loaded_block_count * values_per_block this
// writes the bytes that CopyLoadedValues writes, and each call writes only the bytes of its own value, so any number
// of threads may call it at once for different values.
// Example: a piece map [1, 2, 4], 64 values per block of 8 bytes: value 130 is value 2 of loaded block 2, and takes
// the 8 bytes of value 4 * 64 + 2 of the whole array.
// Requires: values_per_block above 0; block_in_whole_grid holds an entry for every loaded block; whole_bytes holds
//   every value of the blocks named and loaded_bytes the values of the loaded blocks; the two arrays do not overlap.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: two byte arrays, two sizes and an index, each named for what it holds.
FLUIDITY_CPU_AND_GPU inline void CopyLoadedValueBytesAt(
    const std::uint8_t* whole_bytes,
    const std::uint32_t* block_in_whole_grid,
    std::uint32_t values_per_block,
    std::uint32_t bytes_per_value,
    std::uint64_t loaded_value,
    std::uint8_t* loaded_bytes
) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  assert(values_per_block > 0);
  const std::uint64_t loaded_block = loaded_value / values_per_block;
  const std::uint64_t value_in_block = loaded_value % values_per_block;
  const std::uint64_t whole_value =
      (static_cast<std::uint64_t>(block_in_whole_grid[loaded_block]) * values_per_block) + value_in_block;
  const std::uint64_t first_whole_byte = whole_value * bytes_per_value;
  const std::uint64_t first_loaded_byte = loaded_value * bytes_per_value;
  for (std::uint32_t byte_in_value = 0; byte_in_value < bytes_per_value; ++byte_in_value) {
    loaded_bytes[first_loaded_byte + byte_in_value] = whole_bytes[first_whole_byte + byte_in_value];
  }
}

// The partial of one group inside one cell block: the sum of values[member_place[entry]] for the entries of partial
// `partial`, which are first_entry_of_partial[partial] up to, not including, first_entry_of_partial[partial + 1], in
// that order, with one running sum that starts at +0.0 (ComputeGroupBlockPartial). The unit is the unit of the
// values. The call only reads, so one thread for each partial may run at once, and the partial does not depend on
// the order of the threads. The tree sum over a group's partials in ascending block (design step 20) comes after.
// Example: first_entry_of_partial {0, 2, 2, 5}: partial 0 adds the members 0 and 1, partial 1 has no member and is
// +0.0, partial 2 adds the members 2, 3 and 4.
// Requires: first_entry_of_partial holds the entries partial and partial + 1, and does not decrease between them;
//   member_place holds every entry below the second one and values every place listed.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: two arrays of 32-bit entries and one index, each named for what it holds.
FLUIDITY_CPU_AND_GPU inline double ComputeGroupPartialAt(
    const double* values,
    const std::uint32_t* member_place,
    const std::uint32_t* first_entry_of_partial,
    std::uint32_t partial
) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  return ComputeGroupBlockPartial(
      values,
      member_place,
      first_entry_of_partial[partial],
      first_entry_of_partial[partial + 1]
  );
}

}  // namespace fluidity::pressure
