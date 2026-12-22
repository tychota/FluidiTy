// Test-only: which cells, edges and faces get a rate point, stated from the cell boxes and the liquid geometry alone.
//
// Purpose: define the set of rate points of the viscous operator (stretch points, edge shear points, fitted shear
//   points) without using the rate point builder or its rule, so a test compares the builder with a definition and not
//   with itself.
//
// Idea: the reference reads the cells and cell boxes of grid::GeometricGrid, which come from the list of active cells
//   and share no table with the grid functions, and the liquid geometry of the pressure module (cell volumes, cell
//   eighths, face piece open areas) at the places of the grid's tables. Per cell it takes the three axis pairs and, at
//   each pair, the four edges of the cell. The liquid of the cell at an edge is a quarter of the cell, two cell
//   eighths. An edge is shared by four cells of the cell's width when each of the four h-wide boxes around it is one
//   cell of that size; a box that no cell covers (the grid's edge) holds nothing and does not count against it. The
//   edge is read as an edge shear point when its four boxes are cells of one size and none of the cells at the edge is
//   crossed by a solid. An edge point is built once, by the cell with the lowest CellId among the cells of the edge's
//   size that touch the edge, whatever those cells hold: its quarter at the edge may be dry. Otherwise the quarter
//   joins the fitted shear point of its cell for the axis pair. A stretch point is one per axis for each cell that
//   holds liquid.
//   Exception to "from geometry alone": an edge with a derivative that has no usable face pair makes no rate point
//   (the rate point builder makes none there), and whether a derivative has a pair depends on solids, rule M and rule
//   (b), which are the edge-rule reference's (viscosity/testing/edge_rules_reference.h). The caller that has a scene
//   passes that reference's answer to BuildRatePointSetsReferenceWithoutEdges; BuildRatePointSetsReference drops no
//   edge and is from geometry alone. A shear point of zero weight is no rate point, edge point or fitted point alike:
//   the weight of an edge point is ComputeShearWeight of its four quarters (0 when a wet quarter has viscosity 0, or
//   when none is wet), that of a fitted point 4 x viscosity x the joined volume. A stretch point has no such rule: it
//   exists for every cell that holds liquid. A cell is crossed by a solid when its open volume share, or the open area
//   share of one of its face pieces, lies strictly between kSolidPlaneTolerance and 1 - kSolidPlaneTolerance.
//   ComputeIsCellCrossedBySolid is that test, one function: the reference and the tests of the rate point builder both
//   call it. A RatePointRule names the five wrong choices a rate point builder could make instead, so a test shows that
//   a check against the reference rejects each of them. Example: a 2 x 2 x 2 box of one size, full of liquid of
//   viscosity 1, has 24 stretch points, 54 edge shear points (the edges of the 3 x 3 x 3 lattice points) and no fitted
//   point.
//
// Words:
//   quarter        the liquid of one cell at one of its four edges of an axis pair: two cell eighths. Its index is
//                  bit 0 = on the high side of the first axis, bit 1 = on the high side of the second axis
//   crossed        a cell that a solid passes through: not full, not empty and not closed, by pressure's own volumes
//   edge owner     of an edge shear point, the cell with the lowest CellId among the cells of the edge's size that
//                  touch the edge, wet or not; its quarter at the edge is the point's quarter
// Owns:    RatePointGeometry, BuildRatePointGeometry, ComputeIsCellCrossedBySolid, RatePointReference, RatePointRule,
//          EdgeWithoutPairAnswer, BuildRatePointSetsReference, BuildRatePointSetsReferenceWithoutEdges,
//          FindRatePointSetDifference
// Uses:    CPU-only guard (base/cpu_only.h), Axis, GeometricGrid, GridTables, CellId (grid/grid_ids.h), CellGeometry,
//          FacePieceGeometry, CellEighthGeometry (pressure/geometry_types.h), RatePointKind, kSolidPlaneTolerance,
//          ComputeShearWeight (viscosity/deformation_rate.h)
// Implementation uses: ToUnitBox (grid/testing/grid_support.h), FindCellPlace, FindFacePlace, ComputeCellWidth
//          (grid/grid_tables.h)
// Used by: the tests of the viscosity module (the library fluidity_viscosity_test_support), never the library itself
// Read:    docs/method-paper/fluidity-method.typ <sec-viscosity-rate-points>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/viscosity_geometry.h"
#include "fluidity/viscosity/deformation_rate.h"

namespace fluidity::viscosity {

// What the reference finds about the cells around each edge and about crossed cells; held by RatePointGeometry, so
// the lists made under different rules from one geometry find each cell's edges once. Defined in the .cc file.
struct RatePointLookupCache;

// What the reference reads: a grid seen through its cells, the tables that give the places, and the liquid geometry at
// those places. Built by BuildRatePointGeometry, which also finds each cell's face pieces once.
struct RatePointGeometry {
  const grid::GeometricGrid* checker =
      nullptr;  // The cells, their boxes and the face pieces, from the cell list alone.
  const grid::GridTables* tables = nullptr;  // Asked only for the place of a cell and of a face piece.
  std::span<const pressure::CellGeometry> cells;  // By cell place.
  std::span<const pressure::FacePieceGeometry> face_pieces;  // By face place.
  std::span<const pressure::CellEighthGeometry> cell_eighths;  // By cell place.
  std::span<const double> cell_viscosity;  // Pa s, by cell place: the viscosity of the liquid in the cell, else 0.
  // Indexes into checker->FacePieces() of the pieces whose low or high cell is the cell, by CellId::value.
  std::unordered_map<std::uint64_t, std::vector<std::uint32_t>> face_pieces_of_cell;
  // The answers of the box and crossed-cell lookups, filled as BuildRatePointSetsReference asks. They depend on the
  // spans above only, never on the rule: build a new geometry after changing an array. Not safe to fill from two
  // threads; copies of the struct share it.
  std::shared_ptr<RatePointLookupCache> lookups;
};

// Keeps the arrays and finds each cell's face pieces.
//
// Requires: `checker` was made from the list of active cells of `tables`; every span is indexed by the places of
//   `tables` and holds at least as many entries as the tables have places (cells: 64 per block, face pieces: 240 per
//   block, eighths: 64 per block, viscosity: 64 per block). The checker and the tables outlive the result.
//   For ComputeIsCellCrossedBySolid alone (a caller that has no viscosity, such as a test of a rate point builder's
//   crossed cells), `cell_eighths` and `cell_viscosity` may be empty: that function reads only the checker, the tables,
//   `cells` and `face_pieces`. BuildRatePointSetsReference needs all of them.
RatePointGeometry BuildRatePointGeometry(
    const grid::GeometricGrid& checker,
    const grid::GridTables& tables,
    std::span<const pressure::CellGeometry> cells,
    std::span<const pressure::FacePieceGeometry> face_pieces,
    std::span<const pressure::CellEighthGeometry> cell_eighths,
    std::span<const double> cell_viscosity
);

// Says whether a solid crosses the cell: its open volume share, or the open area share of one of its face pieces, lies
// strictly between kSolidPlaneTolerance and 1 - kSolidPlaneTolerance.
//
// Method: the share of the volume is open_volume over the cell's volume (its width cubed); the share of a face piece
//   is its open_area over its area (the checker's, the area of a cell of the piece's size level). Every face piece of
//   the cell counts: its sides, up to four on each side, and its grid edge sides. Reads the geometry only, as the rate
//   point builder does, so viscosity and pressure see one set of solids.
// Example: a cell that a plane cuts in half has an open volume share 0.5: crossed. A cell that a plane lies on, within
//   1e-9 of a cell width, has every share within 1e-9 of 0 or of 1: not crossed. A fully solid cell (open volume 0) and
//   a closed face piece (open area 0) are such shares: not crossed.
// Requires: `cell` is an active cell of the grid of `geometry`; otherwise the calling test fails and the answer is
//   false.
bool ComputeIsCellCrossedBySolid(const RatePointGeometry& geometry, grid::CellId cell);

// One rate point of the reference.
struct RatePointReference {
  RatePointKind kind = RatePointKind::kStretch;
  Axis first_axis = Axis::kX;
  Axis second_axis =
      Axis::kX;  // Equal to first_axis for a stretch point; the later axis of the pair for a shear point.
  grid::CellId cell{};  // The cell it belongs to: the owner for an edge shear point.
  // Bit q: the cell's quarter q (see Words) is read by this point. 0 for a stretch point; one bit for an edge shear
  // point, the owner's quarter at the edge; the joined quarters for a fitted shear point.
  std::uint8_t quarters = 0;
};

// The five wrong choices that a rate point builder could make instead of the rule. The default is the rule.
struct RatePointRule {
  bool stretch_for_empty_cells = false;  // A stretch point for every cell, not for the cells that hold liquid.
  bool edge_across_size_change = false;  // An edge shear point whose four boxes around the edge are not one size.
  bool edge_beside_crossed_cell = false;  // An edge shear point with a cell crossed by a solid at the edge.
  bool edge_owned_by_lowest_wet_cell = false;  // The owner of an edge: the lowest CellId among cells with liquid there.
  bool point_of_zero_weight = false;  // A shear point whose weight is 0 (ComputeShearWeight, or the fitted weight).
};

// The edge-rule reference's answer for an edge shear point: whether its edge has a derivative with no usable face pair.
using EdgeWithoutPairAnswer = std::function<bool(const RatePointReference&)>;

// Lists the rate points of the grid, sorted by cell id, kind, first axis, second axis, quarters.
//
// Method: for each active cell. Stretch: one per axis when filled_volume > 0. Shear: for each axis pair (XY, XZ, YZ)
//   and each of its four quarters, wet or not, find the four h-wide boxes around the edge from the cell box. The edge
//   is an edge shear point when every box covered by a cell holds a cell of the cell's size and none of those cells is
//   crossed by a solid; it is listed once, by the cell with the lowest CellId among the cells of the box set (a box
//   with no cell is none), with that cell's quarter, and with the weight ComputeShearWeight of the four quarters (a
//   box with no cell: volume 0). A fitted point or an edge point of weight 0 is no rate point: an edge point is left
//   out when its weight is 0, and a quarter that is not an edge point and holds liquid joins its cell's fitted shear
//   point for the pair, one entry with the joined quarters, which is left out when its weight 4 x viscosity x joined
//   volume is 0. Never reads the builder of rate points or grid::FindCellsAroundEdge.
// Example: see the file header.
// Requires: `geometry` as BuildRatePointGeometry says.
// Fails: a cell of the list with no place in the tables fails the calling test and is left out.
std::vector<RatePointReference> BuildRatePointSetsReference(const RatePointGeometry& geometry, RatePointRule rule = {});

// BuildRatePointSetsReference with the edge points left out for which `is_edge_without_pair` answers true: the edges
// with a derivative that has no usable face pair make no rate point, and only the edge-rule reference knows them. The
// answer is asked after the weight test, for an edge point only, at most once for each, in the order of the cells; an
// edge left out does not join a fitted point. An empty answer leaves nothing out. Requires and fails as
// BuildRatePointSetsReference.
std::vector<RatePointReference> BuildRatePointSetsReferenceWithoutEdges(
    const RatePointGeometry& geometry,
    RatePointRule rule,
    const EdgeWithoutPairAnswer& is_edge_without_pair
);

// Compares the rate points of a builder with a reference as sets and describes the differences.
//
// Method: both lists are sorted by (cell id, kind, first axis, second axis, quarters); the answer names the entries
//   that only the list has and those that only the reference has, each with its kind, axes, cell id and quarters.
// Example: a list with an edge point where the reference has a fitted point gives "only in the list: kEdgeShear axes
//   0 1 cell ... quarters 1; only in the reference: kFittedShear axes 0 1 cell ... quarters 1".
// Returns: empty when the sets are equal.
std::optional<std::string> FindRatePointSetDifference(
    const std::vector<RatePointReference>& list,
    const std::vector<RatePointReference>& reference
);

}  // namespace fluidity::viscosity
