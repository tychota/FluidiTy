#include "fluidity/pressure/testing/curvature_cells_reference.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <vector>

#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/testing/corner_places_reference.h"

namespace fluidity::pressure {
namespace {

constexpr std::int32_t kNoCell = -1;  // The owner of a unit that no box holds, and the answer for a grid edge.

// What a cell looks at across a side.
enum class SideLook : std::uint8_t {
  kEveryUnit,  // Every unit across the side: every cell that shares area with it.
  kOwnWidthOnly,  // Every unit across the side, but only the cells as wide as the cell itself.
  kLowCornerUnit,  // The unit across the side's low corner only.
};

// One side of a box: the plane on its low or high end along one axis.
struct BoxSide {
  std::size_t axis = 0;  // 0, 1 or 2 for x, y or z: the axis the side is perpendicular to.
  bool is_high_side = false;
};

// The boxes of the active cells in whole units, each cell's centre distance, and a table that gives the cell that
// holds each unit. The table is a flat array over the box that holds every cell.
struct CellBoxes {
  std::vector<grid::UnitBox> boxes;
  std::vector<double> center_distances;  // m, one per cell.
  std::array<std::int64_t, 3> low_unit{};  // The corner of the box that holds every cell, in units.
  std::array<std::int64_t, 3> unit_extent{};  // Its size in units, per axis.
  std::vector<std::int32_t> owners;  // Cell index of every unit of that box, or kNoCell.
  Vec3 origin{};  // m, world: the frame's origin, where unit 0 starts.
  double unit_width = 0;  // m: the width of a unit, the smallest cells'.
};

double ComputeCellWidth(const grid::GridFrame& frame, grid::CellId cell) {
  return std::ldexp(frame.biggest_cell_width, -static_cast<int>(grid::ToSizeLevel(cell)));
}

// The centre of a cell, in m, world: origin + (c + 1/2) h_l on each axis.
Vec3 ComputeCellCentre(const grid::GridFrame& frame, grid::CellId cell) {
  const grid::CellCoord coord = grid::ToCellCoord(cell);
  const double width = ComputeCellWidth(frame, cell);
  return {
      .x = frame.origin.x + ((static_cast<double>(coord.x) + 0.5) * width),
      .y = frame.origin.y + ((static_cast<double>(coord.y) + 0.5) * width),
      .z = frame.origin.z + ((static_cast<double>(coord.z) + 0.5) * width),
  };
}

std::size_t ToUnitIndex(const CellBoxes& cell_boxes, const std::array<std::int64_t, 3>& unit) {
  const std::int64_t offset_x = unit[0] - cell_boxes.low_unit[0];
  const std::int64_t offset_y = unit[1] - cell_boxes.low_unit[1];
  const std::int64_t offset_z = unit[2] - cell_boxes.low_unit[2];
  return static_cast<std::size_t>(
      (((offset_z * cell_boxes.unit_extent[1]) + offset_y) * cell_boxes.unit_extent[0]) + offset_x
  );
}

// The cell that holds one unit, or kNoCell outside every box.
std::int32_t FindCellOfUnit(const CellBoxes& cell_boxes, const std::array<std::int64_t, 3>& unit) {
  for (std::size_t axis = 0; axis < 3; ++axis) {
    const std::int64_t offset = unit[axis] - cell_boxes.low_unit[axis];
    if (offset < 0 || offset >= cell_boxes.unit_extent[axis]) {
      return kNoCell;
    }
  }
  return cell_boxes.owners[ToUnitIndex(cell_boxes, unit)];
}

CellBoxes BuildCellBoxes(
    const grid::GridFrame& frame,
    std::span<const grid::CellId> active_cells,
    const CornerFunction& distance_to_surface
) {
  CellBoxes cell_boxes;
  cell_boxes.origin = frame.origin;
  cell_boxes.unit_width = std::ldexp(frame.biggest_cell_width, -(static_cast<int>(frame.size_level_count) - 1));
  std::array<std::int64_t, 3> high_unit{};
  for (std::size_t cell = 0; cell < active_cells.size(); ++cell) {
    const grid::UnitBox box = grid::ToUnitBox(active_cells[cell], frame.size_level_count);
    cell_boxes.boxes.push_back(box);
    cell_boxes.center_distances.push_back(distance_to_surface(ComputeCellCentre(frame, active_cells[cell])));
    for (std::size_t axis = 0; axis < 3; ++axis) {
      cell_boxes.low_unit[axis] = cell == 0 ? box.low[axis] : std::min(cell_boxes.low_unit[axis], box.low[axis]);
      high_unit[axis] = cell == 0 ? box.low[axis] + box.width : std::max(high_unit[axis], box.low[axis] + box.width);
    }
  }
  std::int64_t unit_count = 1;
  for (std::size_t axis = 0; axis < 3; ++axis) {
    cell_boxes.unit_extent[axis] = active_cells.empty() ? 0 : high_unit[axis] - cell_boxes.low_unit[axis];
    unit_count *= cell_boxes.unit_extent[axis];
  }
  assert(unit_count <= 67'108'864);  // The table of owners stays at 2^26 units or fewer.
  cell_boxes.owners.assign(static_cast<std::size_t>(unit_count), kNoCell);
  for (std::size_t cell = 0; cell < cell_boxes.boxes.size(); ++cell) {
    const grid::UnitBox& box = cell_boxes.boxes[cell];
    for (std::int64_t dz = 0; dz < box.width; ++dz) {
      for (std::int64_t dy = 0; dy < box.width; ++dy) {
        for (std::int64_t dx = 0; dx < box.width; ++dx) {
          const std::array<std::int64_t, 3> unit = {box.low[0] + dx, box.low[1] + dy, box.low[2] + dz};
          cell_boxes.owners[ToUnitIndex(cell_boxes, unit)] = static_cast<std::int32_t>(cell);
        }
      }
    }
  }
  return cell_boxes;
}

// The centre (m, world) of `box`, a cell's box in whole units.
Vec3 ComputeBoxCentre(const CellBoxes& cell_boxes, const grid::UnitBox& box) {
  const double half_width = 0.5 * static_cast<double>(box.width);
  return {
      .x = cell_boxes.origin.x + ((static_cast<double>(box.low[0]) + half_width) * cell_boxes.unit_width),
      .y = cell_boxes.origin.y + ((static_cast<double>(box.low[1]) + half_width) * cell_boxes.unit_width),
      .z = cell_boxes.origin.z + ((static_cast<double>(box.low[2]) + half_width) * cell_boxes.unit_width),
  };
}

// The centre (m, world) of the unit face between the box and the unit across `side` that is `first` and `second`
// units from the box's low corner on the two other axes, in order of axis.
Vec3 ComputeUnitFaceCentre(
    const CellBoxes& cell_boxes,
    const grid::UnitBox& box,
    BoxSide side,
    std::int64_t first,
    std::int64_t second
) {
  const std::size_t axis = side.axis;
  const std::size_t first_other_axis = axis == 0 ? 1 : 0;
  const std::size_t second_other_axis = axis == 2 ? 1 : 2;
  std::array<double, 3> coordinate{};
  const std::int64_t plane_unit = side.is_high_side ? box.low[axis] + box.width : box.low[axis];
  coordinate[axis] = static_cast<double>(plane_unit) * cell_boxes.unit_width;
  coordinate[first_other_axis] = (static_cast<double>(box.low[first_other_axis] + first) + 0.5) * cell_boxes.unit_width;
  coordinate[second_other_axis] =
      (static_cast<double>(box.low[second_other_axis] + second) + 0.5) * cell_boxes.unit_width;
  return {
      .x = cell_boxes.origin.x + coordinate[0],
      .y = cell_boxes.origin.y + coordinate[1],
      .z = cell_boxes.origin.z + coordinate[2],
  };
}

// The unit across a side of a box: the box, the side and the unit's place on it, in units from the box's low corner on
// the two other axes.
struct UnitAcrossSide {
  const grid::UnitBox* box = nullptr;
  BoxSide side;
  std::int64_t first = 0;
  std::int64_t second = 0;
};

// The box of the cell on the air side of a side: the cell across a liquid cell (null at the grid edge), or the air cell
// `box` itself. `other` is the cell across (kNoCell at the edge).
const grid::UnitBox*
FindAirSideBox(const CellBoxes& cell_boxes, const grid::UnitBox& box, bool is_cell_liquid, std::int32_t other) {
  if (!is_cell_liquid) {
    return &box;
  }
  return other == kNoCell ? nullptr : &cell_boxes.boxes[static_cast<std::size_t>(other)];
}

// Says whether the unit across a side is a wall, not air or liquid: `is_face_closed` says a solid closes the unit face,
// or the cell on the air side, `air_side_box` (null: none), has its centre inside a solid (`is_centre_in_solid`).
bool ComputeIsWall(
    const CellBoxes& cell_boxes,
    const UnitAcrossSide& unit,
    const grid::UnitBox* air_side_box,
    const ClosedFaceFunction& is_face_closed,
    const SolidCentreFunction& is_centre_in_solid
) {
  const Vec3 face_centre = ComputeUnitFaceCentre(cell_boxes, *unit.box, unit.side, unit.first, unit.second);
  if (is_face_closed && is_face_closed(face_centre, static_cast<int>(unit.side.axis))) {
    return true;
  }
  return air_side_box != nullptr && is_centre_in_solid
      && is_centre_in_solid(ComputeBoxCentre(cell_boxes, *air_side_box));
}

// Says whether the cell at `cell_index` touches the other kind of cell across a side, under one way of looking: a
// liquid cell touches air or the grid edge, an air cell touches liquid and ignores the grid edge.
//
// The side is the low or high side of the box on `side.axis`. A unit across it has the coordinate one below the box's
// low plane, or the box's high plane, along the axis and runs over the box's width on the two other axes. For a liquid
// cell, no cell there is the grid edge and a cell with centre distance at or above 0 is air; a unit face that
// `is_face_closed` says a solid closes is a wall, and does not count. For an air cell, a cell with centre distance
// below 0 is liquid, and no cell there is skipped: a grid edge gives an air cell nothing to touch. For either kind, a
// unit face that `is_face_closed` says a solid closes is a wall, and so is a side whose air-side cell (the cell across
// a liquid cell, or the air cell itself) has its centre inside a solid (`is_centre_in_solid`); a wall does not count.
bool ComputeIsOtherKindAcrossSide(
    const CellBoxes& cell_boxes,
    std::size_t cell_index,
    BoxSide side,
    SideLook look,
    const ClosedFaceFunction& is_face_closed,
    const SolidCentreFunction& is_centre_in_solid
) {
  const grid::UnitBox& box = cell_boxes.boxes[cell_index];
  const bool is_cell_liquid = cell_boxes.center_distances[cell_index] < 0.0;
  const std::size_t axis = side.axis;
  const std::size_t first_other_axis = axis == 0 ? 1 : 0;
  const std::size_t second_other_axis = axis == 2 ? 1 : 2;
  const std::int64_t units_per_axis = look == SideLook::kLowCornerUnit ? 1 : box.width;
  for (std::int64_t second = 0; second < units_per_axis; ++second) {
    for (std::int64_t first = 0; first < units_per_axis; ++first) {
      std::array<std::int64_t, 3> unit{};
      unit[axis] = side.is_high_side ? box.low[axis] + box.width : box.low[axis] - 1;
      unit[first_other_axis] = box.low[first_other_axis] + first;
      unit[second_other_axis] = box.low[second_other_axis] + second;
      const std::int32_t other = FindCellOfUnit(cell_boxes, unit);
      bool is_other_kind = false;
      if (other == kNoCell) {
        is_other_kind = is_cell_liquid;
      } else {
        const auto other_index = static_cast<std::size_t>(other);
        const bool is_looked_at = look != SideLook::kOwnWidthOnly || cell_boxes.boxes[other_index].width == box.width;
        const bool is_other_liquid = cell_boxes.center_distances[other_index] < 0.0;
        is_other_kind = is_looked_at && is_other_liquid != is_cell_liquid;
      }
      if (!is_other_kind) {
        continue;
      }
      const grid::UnitBox* air_side_box = FindAirSideBox(cell_boxes, box, is_cell_liquid, other);
      const bool is_wall = ComputeIsWall(
          cell_boxes,
          {.box = &box, .side = side, .first = first, .second = second},
          air_side_box,
          is_face_closed,
          is_centre_in_solid
      );
      if (!is_wall) {
        return true;
      }
    }
  }
  return false;
}

std::vector<grid::CellId> FindCellsBesideTheSurface(
    const grid::GridFrame& frame,
    std::span<const grid::CellId> active_cells,
    const CornerFunction& distance_to_surface,
    SideLook look,
    const ClosedFaceFunction& is_face_closed,
    const SolidCentreFunction& is_centre_in_solid
) {
  const CellBoxes cell_boxes = BuildCellBoxes(frame, active_cells, distance_to_surface);
  std::vector<grid::CellId> found;
  for (std::size_t cell = 0; cell < active_cells.size(); ++cell) {
    bool is_touching = false;
    for (std::size_t axis = 0; axis < 3 && !is_touching; ++axis) {
      is_touching = ComputeIsOtherKindAcrossSide(
                        cell_boxes,
                        cell,
                        {.axis = axis, .is_high_side = false},
                        look,
                        is_face_closed,
                        is_centre_in_solid
                    )
          || ComputeIsOtherKindAcrossSide(
                        cell_boxes,
                        cell,
                        {.axis = axis, .is_high_side = true},
                        look,
                        is_face_closed,
                        is_centre_in_solid
          );
    }
    if (is_touching) {
      found.push_back(active_cells[cell]);
    }
  }
  std::ranges::sort(found, {}, &grid::CellId::value);
  return found;
}

// The cells across any part of any side of cell `cell`, and whether one of them has the other sign of the centre
// distance.
struct TouchingCells {
  std::vector<std::size_t> others;
  bool has_other_sign = false;
};

TouchingCells FindTouchingCells(const CellBoxes& cell_boxes, std::size_t cell) {
  TouchingCells touching;
  const grid::UnitBox& box = cell_boxes.boxes[cell];
  const bool is_cell_liquid = cell_boxes.center_distances[cell] < 0.0;
  for (std::size_t axis = 0; axis < 3; ++axis) {
    const std::size_t first_other_axis = axis == 0 ? 1 : 0;
    const std::size_t second_other_axis = axis == 2 ? 1 : 2;
    for (const bool is_high_side : {false, true}) {
      for (std::int64_t second = 0; second < box.width; ++second) {
        for (std::int64_t first = 0; first < box.width; ++first) {
          std::array<std::int64_t, 3> unit{};
          unit[axis] = is_high_side ? box.low[axis] + box.width : box.low[axis] - 1;
          unit[first_other_axis] = box.low[first_other_axis] + first;
          unit[second_other_axis] = box.low[second_other_axis] + second;
          const std::int32_t other = FindCellOfUnit(cell_boxes, unit);
          if (other == kNoCell) {
            continue;
          }
          touching.others.push_back(static_cast<std::size_t>(other));
          touching.has_other_sign = touching.has_other_sign
              || (cell_boxes.center_distances[static_cast<std::size_t>(other)] < 0.0) != is_cell_liquid;
        }
      }
    }
  }
  return touching;
}

// Finds the cells of kNearSurface: the cells within two touching steps of a cell of the other sign. A cell is at step 1
// when a cell across any part of any of its sides has the other sign of the centre distance (the grid edge is no cell
// and is no surface here); it is near the surface when it is at step 1 or touches a cell at step 1. A cell touching a
// cell of its own sign at step 1 is two steps from a cell of the other sign.
std::vector<grid::CellId> FindCellsWithinTwoStepsOfTheSurface(
    const grid::GridFrame& frame,
    std::span<const grid::CellId> active_cells,
    const CornerFunction& distance_to_surface
) {
  const CellBoxes cell_boxes = BuildCellBoxes(frame, active_cells, distance_to_surface);
  std::vector<TouchingCells> touching;
  touching.reserve(active_cells.size());
  for (std::size_t cell = 0; cell < active_cells.size(); ++cell) {
    touching.push_back(FindTouchingCells(cell_boxes, cell));
  }
  std::vector<grid::CellId> found;
  for (std::size_t cell = 0; cell < active_cells.size(); ++cell) {
    const bool is_touching_step_one = std::ranges::any_of(touching[cell].others, [&touching](std::size_t other) {
      return touching[other].has_other_sign;
    });
    if (touching[cell].has_other_sign || is_touching_step_one) {
      found.push_back(active_cells[cell]);
    }
  }
  std::ranges::sort(found, {}, &grid::CellId::value);
  return found;
}

std::vector<grid::CellId> ToSortedCopy(std::span<const grid::CellId> cells) {
  std::vector<grid::CellId> sorted(cells.size());
  std::ranges::copy(cells, sorted.begin());
  std::ranges::sort(sorted, {}, &grid::CellId::value);
  return sorted;
}

bool ComputeIsSameList(std::span<const grid::CellId> first, std::span<const grid::CellId> second) {
  return std::ranges::equal(first, second, {}, &grid::CellId::value, &grid::CellId::value);
}

// Names a cell for a message: its size level, its coordinate in cells of that size level and its centre in m.
std::string ToCellText(const grid::GridFrame& frame, grid::CellId cell) {
  const grid::CellCoord coord = grid::ToCellCoord(cell);
  const Vec3 centre = ComputeCellCentre(frame, cell);
  std::ostringstream text;
  text.precision(17);
  text << "cell size level " << static_cast<int>(grid::ToSizeLevel(cell)) << " {" << coord.x << "," << coord.y << ","
       << coord.z << "} at {" << centre.x << ", " << centre.y << ", " << centre.z << "} m";
  return text.str();
}

}  // namespace

std::vector<grid::CellId> FindCurvatureCells(
    CurvatureCellRule rule,
    const grid::GridFrame& frame,
    std::span<const grid::CellId> active_cells,
    const CornerFunction& distance_to_surface,
    const ClosedFaceFunction& is_face_closed,
    const SolidCentreFunction& is_centre_in_solid
) {
  if (rule == CurvatureCellRule::kLiquidBesideAir) {
    return FindCellsBesideTheSurface(
        frame,
        active_cells,
        distance_to_surface,
        SideLook::kEveryUnit,
        is_face_closed,
        is_centre_in_solid
    );
  }
  return FindCellsWithinTwoStepsOfTheSurface(frame, active_cells, distance_to_surface);
}

std::vector<grid::CellId> FindCurvatureCellsSameSizeLevelOnly(
    const grid::GridFrame& frame,
    std::span<const grid::CellId> active_cells,
    const CornerFunction& distance_to_surface,
    const ClosedFaceFunction& is_face_closed,
    const SolidCentreFunction& is_centre_in_solid
) {
  return FindCellsBesideTheSurface(
      frame,
      active_cells,
      distance_to_surface,
      SideLook::kOwnWidthOnly,
      is_face_closed,
      is_centre_in_solid
  );
}

std::vector<grid::CellId> FindCurvatureCellsBySixCoordinateNeighbours(
    const grid::GridFrame& frame,
    std::span<const grid::CellId> active_cells,
    const CornerFunction& distance_to_surface,
    const ClosedFaceFunction& is_face_closed,
    const SolidCentreFunction& is_centre_in_solid
) {
  return FindCellsBesideTheSurface(
      frame,
      active_cells,
      distance_to_surface,
      SideLook::kLowCornerUnit,
      is_face_closed,
      is_centre_in_solid
  );
}

std::optional<std::string> FindFirstCurvatureCellDifference(
    CurvatureCellRule rule,
    const grid::GridFrame& frame,
    std::span<const grid::CellId> active_cells,
    const CornerFunction& distance_to_surface,
    std::span<const grid::CellId> actual_cells,
    const ClosedFaceFunction& is_face_closed,
    const SolidCentreFunction& is_centre_in_solid
) {
  const std::vector<grid::CellId> expected =
      FindCurvatureCells(rule, frame, active_cells, distance_to_surface, is_face_closed, is_centre_in_solid);
  const std::vector<grid::CellId> actual = ToSortedCopy(actual_cells);

  // Walks both lists in ascending id and stops at the first cell that only one holds, or that `actual` repeats.
  std::optional<std::string> difference;
  std::size_t expected_index = 0;
  std::size_t actual_index = 0;
  while (!difference.has_value() && (expected_index < expected.size() || actual_index < actual.size())) {
    const bool is_expected_left = expected_index < expected.size();
    const bool is_actual_left = actual_index < actual.size();
    if (is_expected_left && is_actual_left && expected[expected_index].value == actual[actual_index].value) {
      const grid::CellId cell = actual[actual_index];
      ++expected_index;
      ++actual_index;
      if (actual_index < actual.size() && actual[actual_index].value == cell.value) {
        difference = ToCellText(frame, cell) + " is in the list twice";
      }
      continue;
    }
    const bool is_only_expected =
        is_expected_left && (!is_actual_left || expected[expected_index].value < actual[actual_index].value);
    const grid::CellId cell = is_only_expected ? expected[expected_index] : actual[actual_index];
    const double center_distance = distance_to_surface(ComputeCellCentre(frame, cell));
    std::ostringstream text;
    text.precision(17);
    text << ToCellText(frame, cell) << ", centre distance " << center_distance << " m: "
         << (is_only_expected ? "in the reference but not in the list" : "in the list but not in the reference");
    difference = text.str();
  }
  if (!difference.has_value()) {
    return std::nullopt;
  }
  if (rule == CurvatureCellRule::kLiquidBesideAir) {
    const std::vector<grid::CellId> same_size_level_only = FindCurvatureCellsSameSizeLevelOnly(
        frame,
        active_cells,
        distance_to_surface,
        is_face_closed,
        is_centre_in_solid
    );
    if (ComputeIsSameList(actual, same_size_level_only)) {
      *difference += "; the list is the one of the rule \"same size level only\"";
    }
    const std::vector<grid::CellId> by_coordinate = FindCurvatureCellsBySixCoordinateNeighbours(
        frame,
        active_cells,
        distance_to_surface,
        is_face_closed,
        is_centre_in_solid
    );
    if (ComputeIsSameList(actual, by_coordinate)) {
      *difference += "; the list is the one of the rule \"six neighbours by coordinate\"";
    }
  }
  return difference;
}

}  // namespace fluidity::pressure
