// The per-item steps of grouping: the key that says where a particle goes, the move of one array element, the search
// that finds where each block and cell place starts, and the check of how far a particle moved.
//
// Purpose: give the GPU thread of GroupParticlesByBlock and of CheckGrouping one function for each item of work. The
//   CPU loop uses the same functions for the keys, the kept count and the move check, so both processors sort by the
//   same number and find the same failing particle. The CPU writes the move of the arrays and the two tables with its
//   own code. A CPU test runs the steps over every thread of a launch and compares the bytes with that code.
//
// Idea: particles are kept block by block, and inside a block cell place by cell place. The cell place index of the
//   active cell that holds a particle counts blocks first (block * 64 + place in block), so sorting by it alone gives
//   that order. A particle that is removed or replaced gets the largest key, so it sorts last and is dropped. A
//   particle that lies in no active cell gets the key kNoIndex, which no cell place has; the caller reports it. Ties
//   between particles in one cell place are broken by the id, in the first of the two sort passes.
//   Example: a particle in the cell place 66 gets the key 66; the same particle with removal mark 1 gets
//   kDroppedGroupingKey whatever its position.
//   The input of a grouping is the try's particles, then the waiting ones, as items 0 to item_count - 1. After the
//   sort, `order[place]` is the item that goes to place `place`. Moving one array is a gather: place j takes the
//   element of item order[j]. An array that already holds the try's newest values is gathered in place through a
//   working array of 8 bytes per particle, one 8-byte part of each element at a time: the parts of all places are
//   first read into the working array and then written back, so no place is written before every place has read.
//   The start of a block, and of a cell place, is the number of kept particles whose key is below the first key of
//   the block, or of the place: a binary search over the sorted keys, with no walk over the particles.
//   Example: sorted keys 0, 0, 1, 64 give group_begin {0, 3, 4} for 2 blocks, and the cell place 2 starts at 3.
//   CheckGrouping gives one item to each particle: the largest excess of the move of its axes over the limit. The
//   failing particle is the one with the lowest id among those with an excess.
//   Example: limit 0.25 m, a particle that moved 0.3 m on x and 0.1 m on y has the excess 0.05 m.
//
// Words:
//   grouping key  the number a particle is sorted by when particles are grouped
//   item          one particle of the input of a grouping: a try particle or a waiting one
//   gather        place j of the result takes the value of the item order[j]
// Owns:    kDroppedGroupingKey, kOutsideGridGroupingKey, ComputeGroupingKey, GroupingInputs, FindIdOfItem,
//          ApplyIdKeyAt, ApplyGroupingKeyAt, ComputeKeyCountBelow, GroupTablesCall, ApplyGroupBeginAt,
//          ApplyCellBeginAt, kPlacesPerBlock, kGatherPartBytes, GatherCall, FindSourceOfPlace,
//          ApplyGatherElementAt, ApplyGatherPartAt, ApplyWritePartBackAt, MovedTooFarInputs,
//          ComputeMovedTooFarFailureAt
// Uses:    FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h), Vec3 (base/vec3.h), math::Abs (base/scalar_math.h), FindCellAt
//          (grid/find_cell_at.h), kNoIndex and kCellPlacesPerBlock (grid/grid_ids.h), GridTables
//          (grid/grid_tables.h), ParticlesFailure (particles/particles_error.h)
// Used by: GroupParticlesByBlock and CheckGrouping on the CPU, their GPU threads, and the tests of grouping
// Read:    docs/method-paper/fluidity-method.typ <proc-group-particles>

#pragma once

#include <cstddef>
#include <cstdint>

#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/find_cell_at.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/particles/particles_error.h"

namespace fluidity::particles {

// The key of a particle that grouping drops: the largest 64-bit number, so it sorts after every cell place.
inline constexpr std::uint64_t kDroppedGroupingKey = ~std::uint64_t{0};

// The key of a kept particle that lies in no active cell. It is the value FindCellAt gives for no cell, and no cell
// place has it: a grid holds fewer than 2^32 - 1 cell places.
inline constexpr std::uint64_t kOutsideGridGroupingKey = grid::kNoIndex;

// Gives the grouping key of one particle: kDroppedGroupingKey when its removal mark is not 0, otherwise the cell place
// index of the active cell that holds `position` (kOutsideGridGroupingKey when none does).
//
// Method: a removed or replaced particle is never looked up, so one that lies outside the grid is not an error. For
//   the others the key is grid::FindCellAt at the exact position, the form without `near`.
// Units: m, world, for `position`.
// Example: see the file header.
// Requires: the tables of a built grid on the processor that runs the call.
// Read: docs/method-paper/fluidity-method.typ <proc-group-particles>
FLUIDITY_CPU_AND_GPU inline std::uint64_t
ComputeGroupingKey(const grid::GridTables& tables, Vec3 position, std::uint8_t removal_mark) noexcept {
  if (removal_mark != 0) {
    return kDroppedGroupingKey;
  }
  return std::uint64_t{grid::FindCellAt(tables, position).value};
}

// What the key steps read and write: the items of one material and the keys they get. Every pointer is on the
// processor that runs the step.
struct GroupingInputs {
  grid::GridTables tables{};
  std::size_t grouped_count = 0;  // Items below this are the try's particles, the others are waiting ones.
  std::size_t item_count = 0;  // Try particles and waiting ones.
  const std::uint64_t* grouped_id = nullptr;  // The newest ids of the try's particles.
  const Vec3* grouped_position = nullptr;  // m, world. The newest positions of the try's particles.
  const std::uint8_t* removal_marks = nullptr;  // One byte per try particle, or null when none is marked.
  const std::uint64_t* waiting_id = nullptr;
  const Vec3* waiting_position = nullptr;  // m, world.
  std::uint64_t* keys = nullptr;  // One entry per item: written by the steps.
};

// Gives the id of an item.
// Requires: item is below input.item_count.
FLUIDITY_CPU_AND_GPU inline std::uint64_t FindIdOfItem(const GroupingInputs& input, std::size_t item) noexcept {
  return item < input.grouped_count ? input.grouped_id[item] : input.waiting_id[item - input.grouped_count];
}

// Sets the key of an item to its id, for the first sort pass, which puts the items in id order.
// Requires: item is below input.item_count; input.keys has an entry for it.
FLUIDITY_CPU_AND_GPU inline void ApplyIdKeyAt(const GroupingInputs& input, std::size_t item) noexcept {
  input.keys[item] = FindIdOfItem(input, item);
}

// Sets the key of an item to its grouping key and gives the id of the item when it is a kept particle in no active
// cell, otherwise 0 (ids start at 1).
//
// Method: only a try particle has a removal mark; a waiting one is never marked. The caller keeps the lowest id of
//   those returned, an integer minimum, so the answer does not depend on the order of the items.
// Requires: item is below input.item_count; input.keys has an entry for it; input.tables are on the running processor.
FLUIDITY_CPU_AND_GPU inline std::uint64_t ApplyGroupingKeyAt(const GroupingInputs& input, std::size_t item) noexcept {
  const bool is_grouped = item < input.grouped_count;
  const Vec3 position = is_grouped ? input.grouped_position[item] : input.waiting_position[item - input.grouped_count];
  const std::uint8_t removal_mark = (input.removal_marks != nullptr && is_grouped) ? input.removal_marks[item] : 0;
  const std::uint64_t key = ComputeGroupingKey(input.tables, position, removal_mark);
  input.keys[item] = key;
  return key == kOutsideGridGroupingKey ? FindIdOfItem(input, item) : 0;
}

// Counts the items among the first `count` of the sorted order whose key is below `bound`.
//
// Method: binary search for the first place whose key is not below `bound`. The keys in `order` ascend.
// Example: sorted keys 0, 0, 1, 64 and bound 1 give 2; bound 65 gives 4.
// Requires: keys[order[0]] .. keys[order[count - 1]] ascend.
// NOLINTBEGIN(bugprone-easily-swappable-parameters): a count of places and a bound on keys, as the callers name them.
FLUIDITY_CPU_AND_GPU inline std::size_t ComputeKeyCountBelow(
    const std::uint64_t* keys,
    const std::uint32_t* order,
    std::size_t count,
    std::uint64_t bound
) noexcept {
  std::size_t low = 0;
  std::size_t high = count;
  while (low < high) {
    const std::size_t middle = low + ((high - low) / 2);
    if (keys[order[middle]] < bound) {
      low = middle + 1;
    } else {
      high = middle;
    }
  }
  return low;
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// The cell places of one block, as a size.
inline constexpr std::size_t kPlacesPerBlock = grid::kCellPlacesPerBlock;

// What the table steps read and write for one material.
struct GroupTablesCall {
  const std::uint64_t* keys = nullptr;  // The grouping keys, indexed by item.
  const std::uint32_t* order = nullptr;  // The sorted order, kept_count entries.
  std::size_t kept_count = 0;  // Particles after grouping.
  std::uint32_t block_count = 0;  // Blocks of the grid.
  std::uint64_t* group_begin = nullptr;  // block_count + 1 entries.
  std::uint32_t* cell_begin = nullptr;  // 64 entries for each block.
};

// Sets group_begin[block]: the number of kept particles in the blocks before `block`. block == block_count gives the
// kept count.
// Requires: block is at most call.block_count; every kept key is below block_count * 64.
FLUIDITY_CPU_AND_GPU inline void ApplyGroupBeginAt(const GroupTablesCall& call, std::size_t block) noexcept {
  call.group_begin[block] = ComputeKeyCountBelow(call.keys, call.order, call.kept_count, block * kPlacesPerBlock);
}

// Sets cell_begin[cell_place]: the number of kept particles before the cell place inside its block. A cell place with
// no particle gets the begin of the next one, so an empty place at the end of a block gets the block's count.
// Requires: cell_place is below block_count * 64; every kept key is below block_count * 64.
FLUIDITY_CPU_AND_GPU inline void ApplyCellBeginAt(const GroupTablesCall& call, std::size_t cell_place) noexcept {
  const std::size_t block = cell_place / kPlacesPerBlock;
  const std::size_t before_place = ComputeKeyCountBelow(call.keys, call.order, call.kept_count, cell_place);
  const std::size_t before_block =
      ComputeKeyCountBelow(call.keys, call.order, call.kept_count, block * kPlacesPerBlock);
  call.cell_begin[cell_place] = static_cast<std::uint32_t>(before_place - before_block);
}

// The bytes of the working array that one place holds: 8 for every array.
inline constexpr std::size_t kGatherPartBytes = sizeof(std::uint64_t);

// What the gather steps read and write for one array of one material, as bytes.
struct GatherCall {
  const std::byte* newest = nullptr;  // The newest values: a committed buffer, or the try buffer.
  const std::byte* waiting = nullptr;  // The waiting list's values.
  std::byte* destination = nullptr;  // The try buffer: place_count elements.
  std::byte* working = nullptr;  // 8 bytes per place, for the in-place form; null otherwise.
  const std::uint32_t* order = nullptr;  // place_count entries.
  std::size_t grouped_count = 0;
  std::size_t place_count = 0;  // Particles after grouping.
  std::size_t element_bytes = 0;  // Bytes of one particle's value of the array.
  std::size_t part_offset = 0;  // The part of each element the in-place steps move: its first byte,
  std::size_t part_bytes = 0;  // and its length, at most kGatherPartBytes.
};

// Gives the first byte of the element that place `place` takes.
FLUIDITY_CPU_AND_GPU inline const std::byte* FindSourceOfPlace(const GatherCall& call, std::size_t place) noexcept {
  const std::size_t item = call.order[place];
  return item < call.grouped_count ? call.newest + (item * call.element_bytes)
                                   : call.waiting + ((item - call.grouped_count) * call.element_bytes);
}

// Copies the whole element of place `place` from its item to the destination. The form for an array whose newest values
// are in a buffer other than the destination.
// Requires: place is below call.place_count; destination does not overlap newest or waiting.
FLUIDITY_CPU_AND_GPU inline void ApplyGatherElementAt(const GatherCall& call, std::size_t place) noexcept {
  const std::byte* source = FindSourceOfPlace(call, place);
  std::byte* target = call.destination + (place * call.element_bytes);
  for (std::size_t byte = 0; byte < call.element_bytes; ++byte) {
    target[byte] = source[byte];
  }
}

// In place, first launch of a part: copies bytes part_offset .. part_offset + part_bytes - 1 of the element of place
// `place`'s item into the working array. Writes only the working array.
// Requires: place is below call.place_count; part_offset + part_bytes is at most element_bytes.
FLUIDITY_CPU_AND_GPU inline void ApplyGatherPartAt(const GatherCall& call, std::size_t place) noexcept {
  const std::byte* source = FindSourceOfPlace(call, place) + call.part_offset;
  std::byte* held = call.working + (place * kGatherPartBytes);
  for (std::size_t byte = 0; byte < call.part_bytes; ++byte) {
    held[byte] = source[byte];
  }
}

// In place, second launch of a part: copies the part of place `place` from the working array to the destination. Run
// only after every place has run ApplyGatherPartAt.
// Requires: as ApplyGatherPartAt.
FLUIDITY_CPU_AND_GPU inline void ApplyWritePartBackAt(const GatherCall& call, std::size_t place) noexcept {
  const std::byte* held = call.working + (place * kGatherPartBytes);
  std::byte* target = call.destination + (place * call.element_bytes) + call.part_offset;
  for (std::size_t byte = 0; byte < call.part_bytes; ++byte) {
    target[byte] = held[byte];
  }
}

// What the move check reads for one material: the newest values of its grouped particles. Every pointer is on the
// processor that runs the step.
struct MovedTooFarInputs {
  const std::uint64_t* id = nullptr;
  const Vec3* position = nullptr;  // m, world.
  const Vec3* position_when_grouped = nullptr;  // m, world.
  std::size_t particle_count = 0;
  double max_move_since_grouped = 0;  // m. A move of one axis above this is too far.
};

// Gives how far one axis of a move is above the limit, m: 0 when it is not above it. A NaN move is not above it.
FLUIDITY_CPU_AND_GPU inline double
ComputeAxisExcess(double position, double position_when_grouped, double limit) noexcept {
  const double excess = math::Abs(position - position_when_grouped) - limit;
  return excess > 0 ? excess : 0;
}

// Gives the failure of one particle that moved too far, or ParticlesFailure{} when it did not: kMovedTooFarSinceGrouped
// with its id and, as magnitude, the largest excess of its three axes. material_index stays 0 for the caller.
// Units: m, for the magnitude.
// Example: see the file header.
// Requires: particle is below input.particle_count; the pointers of `input` are on the running processor.
FLUIDITY_CPU_AND_GPU inline ParticlesFailure
ComputeMovedTooFarFailureAt(const MovedTooFarInputs& input, std::size_t particle) noexcept {
  const Vec3 position = input.position[particle];
  const Vec3 position_when_grouped = input.position_when_grouped[particle];
  const double limit = input.max_move_since_grouped;
  const double excess_x = ComputeAxisExcess(position.x, position_when_grouped.x, limit);
  const double excess_y = ComputeAxisExcess(position.y, position_when_grouped.y, limit);
  const double excess_z = ComputeAxisExcess(position.z, position_when_grouped.z, limit);
  double largest_excess = excess_x > excess_y ? excess_x : excess_y;
  largest_excess = largest_excess > excess_z ? largest_excess : excess_z;
  if (largest_excess <= 0) {
    return {};
  }
  return {
      .error = ParticlesError::kMovedTooFarSinceGrouped,
      .particle_id = input.id[particle],
      .magnitude = largest_excess,
  };
}

}  // namespace fluidity::particles
