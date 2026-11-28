// Test-only: the grouping of a set of particles, stated plainly, and a checker that compares it with arrays.
//
// Purpose: give the tests of grouping one reference that does not share its rule with the code it checks, and one
//   function that names the first way an array of grouped particles differs from it.
//
// Idea: a grouped material keeps its particles block by block, inside a block cell place by cell place, inside a cell
//   place by ascending id. The reference finds the cell of every kept particle with FindCellAt at the exact position
//   (the form without `near`), puts the (cell place, id) pairs in ascending order, and counts the particles of every
//   block and of every cell place. It uses no key made of several numbers, no radix passes and no stable order of
//   the input. FindFirstGroupingDifference then compares the arrays of a ParticleFields with it, one table at a time.
//   Example: on the grid of three blocks, the six particles of BuildSixOnThreeBlocks stand grouped as the ids
//   2, 4, 6 | 1 | 3, 5, so group_begin is {0,3,4,6}.
//
// Words:
//   grouped particles  the ids in grouped order, the begin of every group and the begin of every cell place
// Owns:    GroupedParticles, BuildGroupingReference, FindFirstGroupingDifference
// Uses:    CPU-only guard (base/cpu_only.h), Vec3, GridTables (grid/grid_tables.h), ParticleFields
//          (particles/particle_fields.h)
// Implementation uses: FindCellAt (grid/find_cell_at.h), ToCellBlockIndex, kCellPlacesPerBlock, kNoIndex
//          (grid/grid_ids.h)
// Used by: the tests of grouping in the particles module, never the library itself
// Read:    docs/method-paper/fluidity-method.typ <sec-particles>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/particles/particle_fields.h"

namespace fluidity::particles {

// Particles of one material in grouped order, over every block of a grid.
struct GroupedParticles {
  std::vector<std::uint64_t> id;  // The kept particles' ids: by block, then cell place, then ascending id.
  std::vector<std::uint64_t>
      group_begin;  // block_count + 1 entries: the first index of each block's group, then the count.
  // 64 entries per block, [block * 64 + place in block]: the first index of that cell place, counted from the start of
  // its block's group.
  std::vector<std::uint32_t> cell_begin;
};

// Builds the grouping of the particles that are not removed, over every block of `tables`.
//
// Method: each particle with removal_mark 0 gets the cell place FindCellAt gives at its exact position. The pairs
//   (cell place, id) are put in ascending order with std::stable_sort. Then the particles of every cell place are
//   counted, and the begin of every cell place and of every block follow by running sums.
// Requires: `position`, `id` and `removal_mark` have one entry per particle; ids are different; every particle with
//   removal_mark 0 lies in a cell of the grid. A removed particle may lie anywhere. A kept particle outside the grid is
//   left out of the result, so a checker run against it finds a different particle count.
// Aliasing: the result owns its arrays.
GroupedParticles BuildGroupingReference(
    const grid::GridTables& tables,
    std::span<const Vec3> position,
    std::span<const std::uint64_t> id,
    std::span<const std::uint8_t> removal_mark
);

// Compares the arrays of `actual` with `expected`, whose block count and particle count `actual` must have too.
//
// Method: looks at, in this order, the block count, the particle count, group_begin entry by entry, cell_begin entry
//   by entry and the ids by index, and reports the first difference found, so the message names the table that
//   differs first. A difference in an id names the block and the cell place of the index in `expected`.
// Returns: the empty string when every table is equal, otherwise one sentence that names the table, the entry, the
//   value found and the value expected.
// Requires: `actual` covers every block of the grid, cell_blocks.first_block 0, with ids and group_begin starting at
//   particle 0 of the material. A null array pointer is reported as a difference when the table is not empty.
std::string FindFirstGroupingDifference(const GroupedParticles& expected, const ParticleFields& actual);

}  // namespace fluidity::particles
