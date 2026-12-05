// Test-only: the reference for which corner places a range writes, and the check of a fill against it.
//
// Purpose: state, from the definition and not from any fill, which corner places a stage that writes a corner value
//   that is a function of position must write for one range, and find the first place where a fill differs.
//
// Idea: a corner value that is a function of position (distance to the surface, distance to a solid) is written at
//   every lattice place, 125 per block, of every block of the range and of its border blocks: the value is the
//   function at ComputeCornerPosition of the place. A corner of a range's cell may be kept in a border block that no
//   cell touches, at another size level than the range's, so a fill driven by the cells of the range, or by the blocks
//   of one size level, leaves a place unwritten. The reference never asks which cell a corner belongs to. BuildExpected
//   CornerValues gives the value of every place of a grid; FindFirstCornerDifference matches each place of a grid
//   piece with the whole grid's places by position (the same bits on each axis), because a corner place of a piece
//   border may be kept at another size level, in another block, than in the whole grid (grid/cell_corners.h).
//   Example: a whole grid of 2 size levels whose size-level-0 block has the range {0, 1}: the corner at {0, 0, 0} m is
//   place 125 of block 1, a border block, and place 0 of block 0; the reference holds the function at {0, 0, 0} m at
//   both, and a fill that writes block 0 alone differs at place 125.
//
// Words:
//   corner place   one lattice place of one block (grid::CornerPlaceIndex): block * 125 + (z * 5 + y) * 5 + x
//   piece          a grid piece (grid/grid_piece.h): the blocks of a range and of its border
// Owns:    CornerFunction, BuildExpectedCornerValues, FindFirstCornerDifference
// Uses:    CPU-only guard (base/cpu_only.h), Vec3, StaggeredGrid, GridPiece
// Implementation uses: ComputeCornerPosition (grid/cell_corners.h), GridTables, CornerPlaceIndex, kCornerPlacesPerBlock
//          (grid/grid_ids.h)
// Used by: the tests of the pressure module that fill corner values (BuildSolidFromFunction, the surface distances)
// Read:    docs/method-paper/fluidity-method.typ <sec-cell-blocks>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <functional>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_piece.h"
#include "fluidity/grid/staggered_grid.h"

namespace fluidity::pressure {

// A corner value as a function of position: the argument is a position in m, world; the result is in the unit of the
// quantity (m for a distance).
using CornerFunction = std::function<double(Vec3)>;

// Gives the value of every lattice place of every block of `grid`: the function at the place's position.
//
// Method: for each block in order, each of its 125 places in order of the corner place index, the value is
//   `function_of_position` at grid::ComputeCornerPosition of the place. Blocks are not skipped and no cell is read, so
//   a block that no cell touches holds values as well.
// Order: index block * 125 + (z * 5 + y) * 5 + x, the corner place index.
// Example: a grid of 2 blocks gives 250 values; for the function z - 0.23 and block 1 of two size levels, entry 125
//   is -0.23 for the point {0, 0, 0} m.
// Requires: `grid` is on the CPU (a GPU grid gives no values).
std::vector<double>
BuildExpectedCornerValues(const grid::StaggeredGrid& grid, const CornerFunction& function_of_position);

// Finds the first corner place of `piece`, in the order of its block and place index, whose value in `actual` is not
// the whole grid's value at the same position; empty when every place agrees. Both `expected` and `actual` are
// compared to the bit.
//
// Method: 1 for each place of `whole`, its position from ComputeCornerPosition goes in a map from the three bits of
//   the position to the place's expected value; two places of one position that hold different bits of expected are
//   reported as a difference of `expected`, before any place of the piece. 2 For each of the 125 places of each block
//   of the piece, range and border, the position is computed from the piece's tables, matched with the map, and the
//   actual value is compared with the expected one. A place whose position the whole grid has no place for is
//   reported.
// Message: names the place of the piece (corner place index, block of the piece, block of the whole grid, lattice
//   coordinate), its position in m, the expected value and the actual value, each with 17 digits.
// Example: a piece whose border block 1 was left at 0 where the function gives -0.23 at {0, 0, 0} m gives "corner
//   place 125 (block 1 of the piece ...) at {0, 0, 0} m: expected -0.23, actual 0".
// Requires: both grids are on the CPU. `expected` has the whole grid's 125 places per block, `actual` the piece's; a
//   different size is a difference. The piece was built from `whole`.
std::optional<std::string> FindFirstCornerDifference(
    std::span<const double> expected,
    std::span<const double> actual,
    const grid::GridPiece& piece,
    const grid::StaggeredGrid& whole
);

}  // namespace fluidity::pressure
