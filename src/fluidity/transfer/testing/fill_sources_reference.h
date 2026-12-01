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
//   reference recovers that number and scales every face to the half width of the smallest cells. It compares an
//   integer distance against the radius in half widths, both exact doubles, so a face exactly one radius away is
//   out, with no rounding to decide it.
//   Size levels. The window is a size level difference of -1 to +1. No scene grid has a face two size levels away
//   from another, so the tests exercise the window at -1 and +1 only; a face two size levels away is not tested.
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

// The largest radius, in widths of the filled face's cell, that the face search accepts (kMaxFaceSearchRadius).
inline constexpr double kMaxFillSourcesRadius = 4.0;

// The largest difference per coordinate, in cell widths of the filled face, between an expected and an actual offset
// that FindFirstFillSourcesDifference accepts. The stage subtracts absolute positions, so an offset carries about
// eps times the distance from the origin in widths; 1e-12 is far above that for the grids of the tests and far below
// any wrong face (an offset moves by at least 1/8).
inline constexpr double kFillSourceOffsetTolerance = 1e-12;

// What the caller knows about the filled face of a comparison.
enum class FillSourcesExpectation : std::uint8_t {
  kHasSources,
  kMayHaveNone,
};

// One source face of a fill.
struct SourceFace {
  grid::FacePlaceIndex face;
  // No unit. The source's centre minus the filled face's centre, in widths of the filled face's cell, world axes. Each
  // coordinate is strictly inside the radius it was found for. The reference builds it exactly (an integer over a
  // power of two); the stage builds it from differences of absolute positions, so the checker compares it within
  // kFillSourceOffsetTolerance.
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
//   radius_in_cell_widths times the width of the cell of `face`. The test is exact (file header). The filled face
//   itself is kept when it passes, since it is at offset 0.
// Order: ascending FacePlaceIndex, which is the order a face search must produce after sorting.
// Units: offsets in widths of the cell of `face`, world axes.
// Requires: `tables` are the CPU tables of a built grid; `facts` holds one value per face place of the grid;
//   0 < radius_in_cell_widths <= kMaxFillSourcesRadius (a normal double, so its product with a power of two is exact).
// Fails: bad input fails the running test with ADD_FAILURE naming the cause (as transfer_scenes.h does), and an empty
//   list is returned. Bad input is: `face` not a face piece of the grid, a vector of `facts` not as long as the
//   grid's face places, or a radius outside the range above (or NaN).
std::vector<SourceFace> BuildFillSourcesReference(
    const grid::GridTables& tables,
    const SnapshotFacts& facts,
    grid::FacePlaceIndex face,
    contact::PlateSide side,
    double radius_in_cell_widths
);

// Compares two lists of source faces and says in words how the first difference reads.
//
// Method: both lists must be in strictly ascending FacePlaceIndex; a list out of order is reported first ("the
//   expected list is out of order" or "the actual list is out of order"). Then walks them together and reports the
//   first place where they differ: a face in `actual` that `expected` lacks ("extra face N"), a face in `expected`
//   that `actual` lacks ("missing face N"), or a face in both whose offset differs by more than
//   kFillSourceOffsetTolerance on some coordinate ("offset differs"). The faces must be the same places exactly; only
//   offsets have a tolerance. The tests of the fill stage compare the stage with this checker. Each message names the
//   face place and prints its offset with every digit. Two empty lists: when `expectation` is kHasSources (the caller
//   knows the filled face has sources), two empty lists are a difference ("both lists are empty"), so a stage that
//   found nothing cannot pass against a reference that found nothing for the same bad input. Pass kMayHaveNone when
//   empty is the right answer.
// Returns: an empty string when the lists agree, else one line.
std::string FindFirstFillSourcesDifference(
    std::span<const SourceFace> expected,
    std::span<const SourceFace> actual,
    FillSourcesExpectation expectation
);

// Finds the source nearest to the filled face by the distance between centres.
//
// Method: the Euclidean length of the offset, in cell widths of the filled face. Offsets are integers over a power of
//   two with few bits, so each square and the sum of three are exact, and two sources at one distance compare equal.
//   A tie goes to the lower FacePlaceIndex. The filled face itself, when it is among the sources, is at offset 0 and
//   is the nearest: in 5.5 a solved face is a source of its own solved-sources value.
// Returns: empty when `sources` is empty.
std::optional<SourceFace> FindNearestSourceReference(std::span<const SourceFace> sources);

}  // namespace fluidity::transfer
