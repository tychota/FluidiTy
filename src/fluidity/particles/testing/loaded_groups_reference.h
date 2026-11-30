// Test-only: which particles a loaded try holds, stated plainly, and a checker that compares it with arrays.
//
// Purpose: give the tests of loaded groups (design 5.10) one reference that does not share its rule with the copy it
//   checks, and one function that names the first way a loaded try differs from it.
//
// Idea: a loaded try holds, for every block of a grid piece, the particles whose cell block is that block of the whole
//   grid, in the order of the committed snapshot. The reference finds the cell of every particle with FindCellAt at
//   its position_when_grouped (the position the committed grouping was made from) and keeps the particle in the
//   block of that cell. It reads no group_begin and no cell_begin of the whole try, so it shares no arithmetic with
//   the copy. A block that no particle lies in gives an empty list, and a particle in no active cell lies in no block
//   (a committed grouping holds no such particle).
//   The snapshot must describe the grouping the loaded try is copied from: the committed one, or, when the whole try
//   was regrouped in place before WriteParticleGroups, the grouped id and position_when_grouped of that try. Such a
//   grouping holds no removed particle (a grouping drops them, a loaded try never removes one, and ReadParticleGroups
//   carries no removal mark), so the reference has no removal rule.
//   BuildWrittenBackIdsReference gives the ids ReadParticleGroups changes in the whole try: the particles of the
//   blocks of the range, and no particle of a border block.
//   FindFirstLoadedDifference compares the block count, first_block, the particle count, the count of each block and
//   the ids of a ParticleFields with the reference, in that order. It does not compare any other array.
//   Example: on the grid of three blocks, the six particles of BuildSixOnThreeBlocks and the piece map {0, 1, 2} give
//   the lists {2, 4, 6}, {1} and {3, 5}; the range {1, 1} writes back the id 1 only.
//
// Words:
//   piece map  the whole-grid block index of every block of a piece, in the piece's block order
// Owns:    BuildLoadedIdsReference, BuildWrittenBackIdsReference, FindFirstLoadedDifference
// Uses:    CPU-only guard (base/cpu_only.h), GridTables (grid/grid_tables.h), CellBlockIndex, CellBlockRange
//          (grid/grid_ids.h), ParticlesSnapshot (particles/particles_snapshot.h), ParticleFields
//          (particles/particle_fields.h)
// Implementation uses: FindCellAt (grid/find_cell_at.h), ToCellBlockIndex, kNoIndex (grid/grid_ids.h)
// Used by: the tests of loaded groups in the particles module, never the library itself
// Read:    docs/method-paper/fluidity-method.typ <sec-particles>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles_snapshot.h"

namespace fluidity::particles {

// Gives, for each block of a piece in the order of `piece_map`, the ids of the particles of material `material_index`
// whose FindCellAt cell, at position_when_grouped on `whole`, lies in that whole-grid block, in snapshot order.
// A block that holds no particle gives an empty list. A particle that lies in no active cell is in no list.
// Requires: `whole` are the CPU tables of the grid the snapshot was grouped for; `whole_snapshot` carries id and
//   position_when_grouped for the material (a full snapshot does), with `material_index` below its material count;
//   every entry of `piece_map` is below whole.block_count (debug assertions). A repeated entry gives the same list
//   twice.
std::vector<std::vector<std::uint64_t>> BuildLoadedIdsReference(
    const grid::GridTables& whole,
    std::span<const grid::CellBlockIndex> piece_map,
    const ParticlesSnapshot& whole_snapshot,
    std::size_t material_index
);

// Gives the ids that ReadParticleGroups changes in the whole try: the particles of material `material_index` whose
// FindCellAt cell, at position_when_grouped on `whole`, lies in a block of `range_in_whole_grid`, in snapshot order.
// A particle of a border block is not in the result.
// Requires: as BuildLoadedIdsReference; `range_in_whole_grid` lies inside the blocks of `whole`.
std::vector<std::uint64_t> BuildWrittenBackIdsReference(
    const grid::GridTables& whole,
    grid::CellBlockRange range_in_whole_grid,
    const ParticlesSnapshot& whole_snapshot,
    std::size_t material_index
);

// Compares the groups of `loaded` with `expected`, one list per block of the piece.
//
// Method: looks at, in this order, the block count, first_block, the particle count, group_begin entry by entry
//   (the count of each block) and the ids by index, and reports the first difference found, so the message names the
//   first thing that differs. A difference in an id names the block of the index in `expected`.
// Returns: the empty string when every table is equal, otherwise one sentence that names the table, the entry, the
//   value found and the value expected.
// Requires: `loaded` covers every block of the piece, with ids and group_begin starting at particle 0 of the
//   material. A cell_blocks.first_block that is not 0 is reported as a difference. A null array pointer is reported as
//   a difference when the table is not empty.
std::string
FindFirstLoadedDifference(const std::vector<std::vector<std::uint64_t>>& expected, const ParticleFields& loaded);

}  // namespace fluidity::particles
