// Test-only: which source faces a filled face reads, stated per face from the grid tables alone.
//
// Purpose: give the tests of the fill stage the set of source faces that design 04 (5.4, step 1) says a filled face
//   uses, written without the face search (BuildFaceSearch, FindNextFace), so that a test can compare the search's
//   walk and the stage's fits against it.
//
// Idea: the rule is a filter over every face of the grid. A face is a source of the filled face for a plate side when
//   it has the filled face's axis, a size level within one of the filled face's own, is a source (is_source), lies
//   outside every solid (outside_solid), carries that plate side, and has its centre strictly inside the radius of the
//   filled face's centre on each axis. The radius is in widths of the filled face's cell. Nothing else decides, and
//   nothing is searched: the reference loops over all faces.
//   Exact test. A face centre is a whole or half number of cell widths from the origin at its own size level. The
//   reference recovers that number, scales every face to the half width of the smallest cells, and compares integers
//   with a radius that is a double times a power of two, so a face exactly one radius away is out, with no rounding
//   to decide it.
//   Example: on the uniform grid with 0.1 m cells, an X face at {0.6, 0.65, 0.65} m with radius 2 reads the X faces
//   whose centres are strictly less than 0.2 m away on each axis: 3 planes (0.5, 0.6, 0.7), 3 in y and 3 in z, so 27.
//   The planes 0.4 and 0.8 are exactly 0.2 m away and are out.
//
// Words:
//   filled face    the face piece whose velocity is fitted from the sources
//   source face    a face piece that passes the rule above for one filled face and one plate side
//   offset         the source's centre minus the filled face's centre, in widths of the filled face's cell
// Owns:    SourceFace, SnapshotFacts, BuildFillSourcesReference, FindFirstFillSourcesDifference,
//          FindNearestSourceReference
// Uses:    CPU-only guard (base/cpu_only.h), Vec3, PlateSide, FacePlaceIndex, GridTables (grid/grid_tables.h)
// Used by: the tests of the fill stage (transfer/)
// Read:    docs/superpowers/specs/modules/04-transfer-design.md 5.4

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"

namespace fluidity::transfer {

// One source face of a fill.
struct SourceFace {
  grid::FacePlaceIndex face;
  // No unit. The source's centre minus the filled face's centre, in widths of the filled face's cell, world axes. Each
  // coordinate is strictly inside the radius it was found for. Exact: an integer over a power of two.
  Vec3 offset_in_cell_widths;
};

// What the reference reads of a snapshot: three values for each face place of the grid, indexed by FacePlaceIndex
// (block * 240 + the place in the block). A test writes them; the vectors are as long as the grid has face places.
struct SnapshotFacts {
  std::vector<std::uint8_t> is_source;  // 1 when other faces may be filled from the face. A place with no piece: any.
  std::vector<std::uint8_t> outside_solid;  // 0 when the face centre is inside a solid.
  std::vector<contact::PlateSide> side;  // The face's plate side, {0, kNoPlate} when it has none.
};

// Lists the source faces of one filled face for one plate side and one radius.
//
// Method: for each face place of the grid that holds a face piece, in ascending FacePlaceIndex, keep the face when
//   its axis is that of `face`, its size level differs from that of `face` by at most 1, is_source is 1,
//   outside_solid is 1, its side equals `side`, and on each axis |source centre - filled centre| is below
//   radius_in_cell_widths times the width of the cell of `face`. The test is made in integers (file header), so it is
//   exact. The filled face itself is kept when it passes, since it is at offset 0.
// Order: ascending FacePlaceIndex, which is the order a face search must produce after sorting.
// Units: offsets in widths of the cell of `face`, world axes.
// Requires: `tables` are the CPU tables of a built grid; `facts` holds one value per face place of the grid.
//   radius_in_cell_widths is finite and a double whose product with a power of two is exact (any normal double).
// Fails: no status. An empty list is returned when `face` is not a face piece of the grid, or when a vector of
//   `facts` is not as long as the grid's face places.
std::vector<SourceFace> BuildFillSourcesReference(
    const grid::GridTables& tables,
    const SnapshotFacts& facts,
    grid::FacePlaceIndex face,
    contact::PlateSide side,
    double radius_in_cell_widths
);

// Compares two lists of source faces and says in words how the first difference reads.
//
// Method: both lists are taken in ascending FacePlaceIndex. Walks them together and reports the first place where
//   they differ: a face in `actual` that `expected` lacks ("extra face N"), a face in `expected` that `actual` lacks
//   ("missing face N"), a face in both with another offset ("offset of face N differs"), or a list out of order
//   ("face N after face M"). Each message names the face place, and gives the offset of that face.
// Returns: an empty string when the lists are equal, else one line.
std::string FindFirstFillSourcesDifference(std::span<const SourceFace> expected, std::span<const SourceFace> actual);

// Finds the source nearest to the filled face by the distance between centres.
//
// Method: the Euclidean length of the offset, in cell widths of the filled face. Offsets are integers over a power of
//   two with few bits, so each square and the sum of three are exact, and two sources at one distance compare equal.
//   A tie goes to the lower FacePlaceIndex. A source whose face is `filled_face` is skipped: a face never gives its own
//   fill.
// Returns: empty when no source is left.
std::optional<SourceFace>
FindNearestSourceReference(std::span<const SourceFace> sources, grid::FacePlaceIndex filled_face);

}  // namespace fluidity::transfer
