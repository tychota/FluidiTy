// Test-only: the reference for which cells get distances at curvature points, and the check of a cell list against it.
//
// Purpose: state, from the definition of a grid and not from the grid's tables or face pieces, which active cells the
//   surface stage must give the distances at their 18 curvature points, and find the first cell where a list differs.
//
// Idea: a cell is a box in whole units (the width of the smallest cells). Two cells touch when their boxes share a face
//   of positive area; a side of a box that no other box meets is a grid edge. Two rules choose the cells:
//   kLiquidBesideAir  every cell whose centre distance is below 0 (liquid) and that touches a cell whose centre
//                     distance is at least 0 (air), or the grid edge; and every air cell that touches a liquid cell
//                     (the grid edge gives an air cell nothing to touch). A big cell beside four small ones touches
//                     all four, and a small cell beside a big one touches it, so the size step is in the rule.
//   kNearSurface      every cell within two touching steps of a cell of the other sign of the centre distance, liquid
//                     or air, as for the one material whose surface_tension_max is above 0. The grid edge is no
//                     surface here.
//   The reference looks at every unit across every side of every box, so it needs no neighbour table, face piece or
//   cell lookup of the grid. Two wrong rules are kept to name a mistake: FindCurvatureCellsSameSizeLevelOnly sees only
//   neighbours of the cell's own width, and FindCurvatureCellsBySixCoordinateNeighbours sees one cell across each
//   side, the one at the side's low corner, as a lookup by coordinate would. FindFirstCurvatureCellDifference tells
//   when a list equals one of them.
//   Example: 5 x 5 x 5 cells of 1 m, liquid below z = 3 m: the liquid layers z = 0, 1 and 2 hold 75 cells; the 9
//   cells of layer 1 away from the sides touch only liquid, so 75 - 9 = 66 liquid cells get points; the 25 air cells of
//   layer 3 each touch the liquid below, so 66 + 25 = 91 cells get points; the air cells of layer 4 touch none.
//
// Words:
//   curvature cell   a cell that gets the distances at its curvature points (DistancesAtCurvaturePoints)
//   centre distance  the distance to the surface at a cell's centre, m, negative in the liquid
//   grid edge        a side of a cell's box that no other cell's box meets
//   closed face      a unit of a side that a solid closes, as a function of the unit's centre and axis given by the
//                    test (ClosedFaceFunction): a wall, not air, for a liquid cell, whether the unit lies on the grid
//                    edge or between two cells. Without the function no face is closed.
//   centre in solid  the centre of a cell lies inside a solid, as a function of the cell's centre given by the test
//                    (SolidCentreFunction). For the cell on the air side of a side (the cell across a liquid cell, or
//                    the air cell itself) it makes the side a wall, as a closed face does, whether or not the face is
//                    closed. Without the function no centre is.
// Owns:    CurvatureCellRule, ClosedFaceFunction, SolidCentreFunction, FindCurvatureCells,
// FindCurvatureCellsSameSizeLevelOnly,
//          FindCurvatureCellsBySixCoordinateNeighbours, FindFirstCurvatureCellDifference
// Uses:    CPU-only guard (base/cpu_only.h), Vec3, CellId, GridFrame, CornerFunction (corner_places_reference.h)
// Implementation uses: ToUnitBox (grid/testing/grid_support.h), ToSizeLevel, ToCellCoord (grid/grid_ids.h)
// Used by: the tests of the pressure module that build the surface distances (the curvature points)
// Read:    docs/method-paper/fluidity-method.typ <sec-liquid-surface>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/pressure/testing/corner_places_reference.h"

namespace fluidity::pressure {

// Which cells a rule picks.
enum class CurvatureCellRule : std::uint8_t {
  kLiquidBesideAir,  // Liquid cells that touch air or the grid edge, and air cells that touch liquid (every liquid).
  kNearSurface,  // Cells within two touching steps of a cell of the other sign (one material with tension).
};

// Says whether the unit face centred at `face_centre` (m, world), perpendicular to axis `axis` (0 x, 1 y, 2 z), is
// closed by a solid. An empty function means no face is closed. Called for the unit faces across a side of a cell, for
// kLiquidBesideAir only.
using ClosedFaceFunction = std::function<bool(Vec3 face_centre, int axis)>;

// Says whether the centre of a cell, `cell_centre` (m, world), lies inside a solid (the solid distance there is 0 or
// less). An empty function means no cell centre is in a solid. Called for the cell on the air side of a side, for
// kLiquidBesideAir only.
using SolidCentreFunction = std::function<bool(Vec3 cell_centre)>;

// Finds the curvature cells of `rule`, from the geometry of the boxes of `active_cells` alone.
//
// Method: each cell's box in whole units and its centre distance, which is `distance_to_surface` at the centre
//   origin + (c + 1/2) h_l on each axis, h_l the cell's width, biggest_cell_width / 2^l. For kLiquidBesideAir, for each
//   cell and each of its 6 sides, every unit just across the side (width x width of them) is looked up in a table of
//   the units of all boxes made here. For a cell with centre distance below 0 (liquid), no unit there is the grid edge,
//   a cell with centre distance at or above 0 is air, and either gives the cell points. For a cell with centre distance
//   at or above 0 (air), a cell with centre distance below 0 gives it points and the grid edge gives it none. A unit
//   across a side for which `is_face_closed` says true does not count, whatever lies across it, and neither does a
//   side whose air-side cell (the cell across a liquid cell, the air cell itself) has its centre inside a solid
//   (`is_centre_in_solid`). For
//   kNearSurface, the same table gives, for each cell, the cells across any part of its sides; a cell is at step 1
//   when one of them has the other sign, and the rule takes the cells at step 1 and those touching a cell at step 1.
// Order: ascending CellId::value.
// Units: m, world, for the position and the distance.
// Example: a cell of 2 m beside four cells of 1 m, three of them liquid and one air, is a curvature cell when it is
//   liquid, from kLiquidBesideAir, because it touches that one air cell by a quarter of its side; when it is air it is
//   one too, because it touches three liquid cells.
// Requires: `active_cells` is a valid list as GeometricGrid requires (siblings together, no repeated and no
//   overlapping cell, size step rule kept, every size level below frame.size_level_count) and its boxes lie within a
//   box of at most 2^26 units, the cells of the smallest size level; a side that cells cover in part is a grid edge
//   here. `distance_to_surface` is not empty.
std::vector<grid::CellId> FindCurvatureCells(
    CurvatureCellRule rule,
    const grid::GridFrame& frame,
    std::span<const grid::CellId> active_cells,
    const CornerFunction& distance_to_surface,
    const ClosedFaceFunction& is_face_closed = {},
    const SolidCentreFunction& is_centre_in_solid = {}
);

// A wrong rule, for a test to show that the reference differs from it: kLiquidBesideAir that sees only the
// neighbours whose width equals the cell's own, so it leaves out a cell whose only cell of the other kind lies across
// a size step.
// The grid edge counts as in the reference. Same arguments, order and requirements as FindCurvatureCells.
std::vector<grid::CellId> FindCurvatureCellsSameSizeLevelOnly(
    const grid::GridFrame& frame,
    std::span<const grid::CellId> active_cells,
    const CornerFunction& distance_to_surface,
    const ClosedFaceFunction& is_face_closed = {},
    const SolidCentreFunction& is_centre_in_solid = {}
);

// A wrong rule: kLiquidBesideAir that looks at the six neighbours by coordinate, one cell across each side, the one
// that holds the unit across the side's low corner (the cell at the coordinate one beyond, at the cell's own size
// level, or the bigger cell that covers it). It leaves out the other three cells across a split side, so a big cell
// whose cell of the other kind lies only across the other three is missed. An empty unit is the grid edge, as in the
// reference. Same arguments, order and requirements as FindCurvatureCells.
std::vector<grid::CellId> FindCurvatureCellsBySixCoordinateNeighbours(
    const grid::GridFrame& frame,
    std::span<const grid::CellId> active_cells,
    const CornerFunction& distance_to_surface,
    const ClosedFaceFunction& is_face_closed = {},
    const SolidCentreFunction& is_centre_in_solid = {}
);

// Finds the first cell, in ascending CellId::value, where `actual_cells` differs from the reference of `rule`; empty
// when the two lists hold the same cells, in any order.
//
// Message: names the cell (size level, coordinate in cells of its size level, centre in m) and whether the
//   reference has it and `actual_cells` has not, or the other way, with its centre distance, and says when
//   `actual_cells` repeats a cell. For kLiquidBesideAir, when `actual_cells` equals the list of "same size level only"
//   or of "six neighbours by coordinate", the message ends with that name, because those are the two mistakes a
//   stage is most likely to make.
// Example: on 5 x 5 x 5 cells of 1 m with the centre cell split, air in the two opposite corner cells of the split
//   cell and liquid elsewhere, the list of the coordinate rule lacks 3 cells of the reference; the message names the
//   one with the lowest id, gives its centre distance, -1 m, and ends with the name of that rule.
// Requires: as FindCurvatureCells.
std::optional<std::string> FindFirstCurvatureCellDifference(
    CurvatureCellRule rule,
    const grid::GridFrame& frame,
    std::span<const grid::CellId> active_cells,
    const CornerFunction& distance_to_surface,
    std::span<const grid::CellId> actual_cells,
    const ClosedFaceFunction& is_face_closed = {},
    const SolidCentreFunction& is_centre_in_solid = {}
);

}  // namespace fluidity::pressure
