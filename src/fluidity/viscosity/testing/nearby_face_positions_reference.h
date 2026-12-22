// Test-only: which face pieces a fitted rate point may read, stated from the cell boxes of a grid alone.
//
// Purpose: define the candidates of grid::FindNearbyFaces for one axis at a cell centre without using the grid's own
//   search, so a test compares the search with a definition and not with itself.
//
// Idea: the reference reads the face pieces and the touching cells of grid::GeometricGrid, which come from the list of
//   active cells and share no table with the grid functions. A face piece is a candidate when it belongs to the cell or
//   to an active cell touching it (a side, an edge or a corner), its size level is the cell's minus 1, the same or
//   plus 1, and on each axis 4 (x_f - x_p) / h lies in -6 < . <= 6, with x_p the cell centre and h the cell width.
//   Every position is a whole number of half units of the last size level, so the test is made on whole numbers and
//   no rounding enters. The offsets are kept in eighths of the cell width, which makes them whole numbers for a face
//   piece two size levels away as well, and the window is -12 < . <= 12 eighths, the same as in quarters. The
//   candidates are sorted by their squared offset, then by face place index, the order in which a fit picks its
//   positions (design 06 section 3, fitted_change.h).
//   A NearbyFaceRule names the two choices a wrong implementation could make instead (a window closed at both ends,
//   a different size level reach), so a test shows that the grid's search follows the definition and not a variant.
//   Example: a cell of a grid of one size level, away from the grid's edge, has 27 candidates on each axis.
//
// Words:
//   offset in eighths    8 (x_f - x_p) / h on one axis, a whole number; x_f the face piece centre, x_p the cell centre
//   window               the offsets that count: -12 < offset <= 12 eighths (-6 < . <= 6 quarters) on each axis, so the
//                        low end is open and the high end is closed
// Owns:    WindowLowEnd, NearbyFaceRule, NearbyFacePositionReference, BuildNearbyFacePositionsReference,
//          FindNearbyFaceListDifference
// Uses:    CPU-only guard (base/cpu_only.h), Axis, GeometricGrid, GeometricFacePiece, CellId, FacePieceId,
// FacePlaceIndex,
//          GridTables, NearbyFaceList (grid/nearby_face_weights.h, read as a list of places only)
// Implementation uses: ToUnitBox (grid/testing/grid_support.h), FindFacePlace (grid/grid_tables.h)
// Used by: the tests of the viscosity module (the library fluidity_viscosity_test_support), never the library itself
// Read:    docs/method-paper/fluidity-method.typ <sec-nearby-faces>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/nearby_face_weights.h"
#include "fluidity/grid/testing/grid_support.h"

namespace fluidity::viscosity {

// Whether the low end of the window is part of it. The rule leaves it out.
enum class WindowLowEnd : std::uint8_t {
  kOpen,  // -12 < offset in eighths: the rule.
  kClosed,  // -12 <= offset in eighths: a window closed at both ends.
};

// The two choices of the rule that a wrong search could make differently. The default is the rule of the design.
struct NearbyFaceRule {
  // How many size levels a face piece's size level may differ from the cell's: 1 is the rule (minus 1, the same, plus
  // 1), 0 keeps the same size level only, 2 also lists two size levels away.
  int size_level_reach = 1;
  WindowLowEnd window_low_end = WindowLowEnd::kOpen;
};

// One candidate face piece with its offset from the cell centre.
struct NearbyFacePositionReference {
  grid::FacePieceId face_piece{};  // The id of the face piece, as GeometricFacePiece::id.
  grid::FacePlaceIndex face_place{};  // Its place in the grid's tables, the tie-break of the order.
  // Eighths of the cell width, from the cell centre to the face piece centre, indexed by axis (x, y, z).
  std::array<std::int64_t, 3> offset_in_eighths{};
  // The sum of the three squared offsets in eighths: 64 times the squared offset in cell widths, a whole number.
  std::int64_t squared_offset_in_eighths = 0;
  // Face piece size level minus the cell's, -reach..reach.
  int size_level_difference = 0;
};

// Lists the candidates of `axis` at the centre of `cell`, sorted by squared offset in eighths, then by face place
// index.
//
// Method: takes every face piece of the checker whose axis is `axis` and one of whose two cells is `cell` or an active
//   cell touching it (GeometricGrid::TouchingCells). It keeps the piece when its size level differs from the cell's by
//   at most rule.size_level_reach and, on each axis, its offset in eighths is in the window of the rule. The offset
//   is 4 (doubled piece centre - doubled cell centre) / cell width in units, all whole numbers: the piece centre is
//   its low corner on its axis and its low corner plus half its width across, in units of the last size level. Never
//   calls grid::FindNearbyFaces or reads its tables; the grid tables are asked only for each kept piece's place.
// Units: offsets in eighths of the cell width; the result's order is the one stated above.
// Example: a cell of one size level in a box of cells, on X, lists the 3 x 3 x 3 faces around it; its own two X sides
//   come first, at offsets (-4, 0, 0) and (4, 0, 0).
// Requires: `cell` is active in `checker`, and `tables` is the grid built from the same list; rule.size_level_reach is
//   0, 1 or 2. Otherwise the calling test fails and the result is empty (so does an inactive cell).
// Fails: a kept piece with no place in `tables` fails the calling test and is left out; so does a face piece whose
//   offset is no whole number of eighths, which no piece of a valid grid has within a reach of 2.
std::vector<NearbyFacePositionReference> BuildNearbyFacePositionsReference(
    const grid::GeometricGrid& checker,
    const grid::GridTables& tables,
    grid::CellId cell,
    Axis axis,
    NearbyFaceRule rule = {}
);

// Compares the faces of a grid's list with a reference as sets of face places and describes the differences.
//
// Method: both lists are sorted by place; the answer names the places that only the list has and those that only the
//   reference has, the second with their offsets in eighths.
// Example: a list that lacks one face of the reference gives "only in the reference: place 294 offset (12, 0, 0)";
//   a list with a face the reference lacks gives "only in the list: place 7".
// Requires: `list` is a successful result of grid::FindNearbyFaces for the cell the reference was built for.
// Returns: empty when the sets are equal.
std::optional<std::string> FindNearbyFaceListDifference(
    const grid::NearbyFaceList& list,
    const std::vector<NearbyFacePositionReference>& reference
);

}  // namespace fluidity::viscosity
