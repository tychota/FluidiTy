// The block sums behind every pressure total: one partial per cell block, then one fixed tree over the partials.
//
// Purpose: give every dot product, norm and per-group total of the pressure solve one order of addition that does not
//   depend on the thread, the block, the device size or the batch cut.
//
// Idea: step 20 of the design. A total is one partial per cell block (the block's values in ascending place,
//   ComputeBlockPartial), then math::TreeSum over every partial in the grid's fixed block order. A group's total (a
//   blob's pressure sums, an air pocket's volume) is, per block, the group's members of that block in ascending
//   place (ComputeGroupBlockPartial), then math::TreeSum over the group's partials in ascending block. The partials
//   sit in a whole per-block array, written block by block, and the tree sum runs once after the last block.
//   Example: block 0 {1e16}, block 1 {-1e16, 1}: the partials are 1e16 and -1e16, the total is 0.0; one running sum
//   over the three values gives 1.0.
//
// Words:
//   block partial        the sum of one block's values, or of one group's members in one block
//   group partials list  the block partials of all groups in one array, a group's partials side by side in ascending
//                        block order; first_partial_of_group says where each group's partials start
// Owns:    ComputeBlockPartials, ComputeTotalOfBlocks, ComputeGroupTotals
// Uses:    CPU-only guard (base/cpu_only.h), Buffer (base/buffer.h), SumBuffers, ComputeTreeSum
//          (base/ordered_sums.h), math::TreeSum (base/tree_sum.h), PressureFailure (pressure/pressure_error.h),
//          ComputeBlockPartial (pressure/block_sums_steps.h)
// Used by: every pressure total: the solver's dot products and norms, the blob and air pocket sums, and the reports
// Read:    docs/method-paper/fluidity-method.typ <sec-fixed-order-sums>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstdint>
#include <expected>

#include "fluidity/base/buffer.h"
#include "fluidity/base/ordered_sums.h"
#include "fluidity/pressure/pressure_error.h"

namespace fluidity::pressure {

// Writes the partial of each block to block_partials[block], for block below block_count.
//
// Each partial is ComputeBlockPartial of that block: the block's values_per_block values in ascending place, one
// running sum, in the unit of the values. Entries of block_partials from block_count on are not touched.
// Requires: values and block_partials are CPU buffers, checked by assert in debug builds.
// Fails: kBadInput  values.size() is below block_count * values_per_block, block_partials.size() is below
//                   block_count, or values and block_partials are one buffer
//        On failure block_partials is unchanged.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: the block size and the block count are both counts of blocks' contents; the names say which is which.
std::expected<void, PressureFailure> ComputeBlockPartials(
    const Buffer<double>& values,
    std::uint32_t values_per_block,
    std::uint32_t block_count,
    Buffer<double>& block_partials
);
// NOLINTEND(bugprone-easily-swappable-parameters)

// Adds the first block_count entries of block_partials in the fixed tree of math::TreeSum, in block order, and
// returns the total, in the unit of the partials. block_count 0 gives 0.0. The partials are not changed.
//
// Example: block_partials {1e16, -1e16}, block_count 2: 0.0. A left-to-right sum of {1e16, 1, -1e16, 1} gives 1.0;
// the tree gives 0.0.
// Requires: block_partials and sum_buffers are on one processor, the CPU or the GPU (the partials of the GPU half are
//   written there and summed there, one layer of the tree for each GPU call), checked by assert in debug builds.
// Fails: kBadInput        block_count is above block_partials.size() or sum_buffers.max_count()
//        kRunOnCallFailed a processor call failed
//        On failure no total is returned.
std::expected<double, PressureFailure>
ComputeTotalOfBlocks(const Buffer<double>& block_partials, std::uint32_t block_count, SumBuffers& sum_buffers);

// Writes the total of each group to group_totals[group], for group below group_count.
//
// Group g owns the partials group_block_partials[first_partial_of_group[g]] up to, not including,
// group_block_partials[first_partial_of_group[g + 1]], in ascending block. Its total is math::TreeSum over them, in
// the unit of the partials. A group with no partial has total +0.0. Entries of group_totals from group_count on are
// not touched.
//
// Example: first_partial_of_group {0, 2, 2}, partials {1e16, -1e16}: group 0 totals 0.0, group 1 has no partial
// and totals 0.0.
// Requires: all three buffers are CPU buffers, checked by assert in debug builds.
// Fails: kBadInput  first_partial_of_group.size() is below group_count + 1, first_partial_of_group is not
//                   non-decreasing over its first group_count + 1 entries, its entry group_count is above
//                   group_block_partials.size(), group_totals.size() is below group_count, or
//                   group_block_partials and group_totals are one buffer
//        On failure group_totals is unchanged.
std::expected<void, PressureFailure> ComputeGroupTotals(
    const Buffer<double>& group_block_partials,
    const Buffer<std::uint32_t>& first_partial_of_group,
    std::uint32_t group_count,
    Buffer<double>& group_totals
);

}  // namespace fluidity::pressure
