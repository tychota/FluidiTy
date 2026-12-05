// The two per-block sums that every pressure total is built from, shared by the CPU and the GPU.
//
// Purpose: give the one place that adds the values of one cell block, or the members of one group inside one cell
//   block, in ascending order with one running sum, so the CPU and the GPU add the same numbers in the same order.
//
// Idea: a total of the pressure solve (a dot product, a norm, a blob's volume) is never one running sum over the
//   whole grid: that order would depend on how the grid is cut into blocks and into batches. Each block adds its own
//   values left to right into one partial, and a tree sum over the partials in block order (block_sums.h) gives the
//   total. These two functions are the first half, the part inside one block. They only read, so any number of
//   threads may call them for different blocks at once.
//   Example: block values {1e16, 1, -1e16, 1} give 1.0 here, one running sum; the tree sum of the two block partials
//   {1e16, -1e16} of the blocks {1e16, 1} and {-1e16, 1} gives 0.0.
//
// Owns:    ComputeBlockPartial, ComputeGroupBlockPartial
// Uses:    FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h)
// Used by: block_sums.h (CPU), and the GPU half of the block sums
// Read:    docs/method-paper/fluidity-method.typ <sec-fixed-order-sums>

#pragma once

#include <cassert>
#include <cstdint>

#include "fluidity/base/cpu_and_gpu.h"

namespace fluidity::pressure {

// Adds the values of one block, in ascending place, with one running sum that starts at +0.0, and returns the sum.
//
// The block's values are values[block * values_per_block + i] for i below values_per_block; the unit is the unit of
// the values. The sum is rounded after each addition, so the order is part of the result. A block of 0 values gives
// +0.0, and a block of the single value -0.0 gives +0.0.
// Requires: values points to at least (block + 1) * values_per_block doubles (it may be null when values_per_block is
//   0). Nothing is written.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: the block's size and its index are both counts of one kind of thing, and each name says which it is.
FLUIDITY_CPU_AND_GPU inline double
ComputeBlockPartial(const double* values, std::uint32_t values_per_block, std::uint32_t block) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  assert(values != nullptr || values_per_block == 0);
  // 64 bits: block * values_per_block can pass 2^32 for a big grid.
  const std::uint64_t first_place = static_cast<std::uint64_t>(block) * values_per_block;
  double block_partial = 0.0;
  for (std::uint32_t place_in_block = 0; place_in_block < values_per_block; ++place_in_block) {
    block_partial += values[first_place + place_in_block];
  }
  return block_partial;
}

// Adds the values of one group's members inside one block, in the order of member_place, with one running sum that
// starts at +0.0, and returns the sum.
//
// The members are entries [begin, end) of member_place; each entry is a place, and the value added is
// values[member_place[entry]], in the unit of the values. The caller lists a group's members of one block in
// ascending place, so the sum is in ascending place too. begin == end gives +0.0.
// Requires: begin <= end; member_place points to at least `end` places and values to every place listed (either may
//   be null when begin == end). Nothing is written.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: begin and end are two entry indexes of one list, always written in this order.
FLUIDITY_CPU_AND_GPU inline double ComputeGroupBlockPartial(
    const double* values,
    const std::uint32_t* member_place,
    std::uint32_t begin,
    std::uint32_t end
) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  assert(begin <= end);
  assert((values != nullptr && member_place != nullptr) || begin == end);
  double group_block_partial = 0.0;
  for (std::uint32_t entry = begin; entry < end; ++entry) {
    group_block_partial += values[member_place[entry]];
  }
  return group_block_partial;
}

}  // namespace fluidity::pressure
