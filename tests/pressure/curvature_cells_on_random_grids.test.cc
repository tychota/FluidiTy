#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <set>
#include <string>
#include <vector>

#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/testing/corner_places_reference.h"
#include "fluidity/pressure/testing/curvature_cells_reference.h"

namespace fluidity::pressure {
namespace {

constexpr std::size_t kGridCount = 100;  // The first 100 of BuildShuffledRandomGrids().
constexpr double kPlaneHeightInWidths = 0.37;  // The plane z = 0.37 h, h the width of a cell of size level 0, 1 m.
constexpr double kBiggestCellWidth = 1.0;  // m, as the random grids' frame.
constexpr double kBoxWidth = 3.0;  // m: the random grids fill the box of 3 x 3 x 3 cells of size level 0.

// The frame of the random grids of grid/testing: origin 0, biggest cells 1 m wide, 4 size levels.
grid::GridFrame BuildRandomGridFrame() {
  return {
      .origin = {.x = 0.0, .y = 0.0, .z = 0.0},
      .biggest_cell_width = kBiggestCellWidth,
      .size_level_count = static_cast<std::uint8_t>(grid::kRandomGridSizeLevelCount),
  };
}

// The distance to the plane z = 0.37 h, in m: negative below it, so liquid below.
double ComputeDistanceToPlane(Vec3 position) {
  return position.z - (kPlaneHeightInWidths * kBiggestCellWidth);
}

// The distance to a plane that slopes in x and z, in m: z + 0.6 x - 1.3 m, negative below it. A slanted plane puts the
// air of a side that is split into cells at one far corner of the side, which a plane across z never does.
double ComputeDistanceToSlopedPlane(Vec3 position) {
  return position.z + (0.6 * position.x) - 1.3;
}

// A cell's box in m, from its id and the frame alone.
struct CellBox {
  Vec3 low_corner;
  Vec3 high_corner;
};

CellBox ToCellBox(grid::CellId cell) {
  const grid::CellCoord coord = grid::ToCellCoord(cell);
  const double width = kBiggestCellWidth / static_cast<double>(1U << static_cast<unsigned>(grid::ToSizeLevel(cell)));
  return {
      .low_corner = {.x = coord.x * width, .y = coord.y * width, .z = coord.z * width},
      .high_corner = {.x = (coord.x + 1) * width, .y = (coord.y + 1) * width, .z = (coord.z + 1) * width},
  };
}

std::set<std::uint64_t> ToValues(const std::vector<grid::CellId>& cells) {
  std::set<std::uint64_t> values;
  for (const grid::CellId cell : cells) {
    values.insert(cell.value);
  }
  return values;
}

// What the 100 grids showed, counted so the checks bite.
struct Counts {
  int grid_with_air_across_size_step_count = 0;  // Grids where "same size level only" leaves a cell out.
  int grid_with_far_corner_air_count = 0;  // Grids where "six neighbours by coordinate" leaves a cell out.
  std::size_t cell_count = 0;
  std::size_t curvature_cell_count = 0;
  std::size_t near_surface_cell_count = 0;
};

// One grid and one field: the cells of the grid and the distance to the surface at a position.
struct GridField {
  std::size_t grid_index = 0;
  const std::vector<grid::CellId>& cells;
  const CornerFunction& distance_to_surface;
};

// Checks that every cell of `wrong_list` is in the reference.
void CheckListIsPartOfTheReference(
    const GridField& field,
    const std::vector<grid::CellId>& wrong_list,
    const std::set<std::uint64_t>& reference_values
) {
  for (const grid::CellId cell : wrong_list) {
    EXPECT_TRUE(reference_values.contains(cell.value)) << "grid " << field.grid_index;
  }
}

// Checks that the checker finds a difference between the reference and `wrong_list` and names `rule_name`.
void CheckDifferenceNamesTheRule(
    const GridField& field,
    const std::vector<grid::CellId>& wrong_list,
    const std::string& rule_name
) {
  const auto difference = FindFirstCurvatureCellDifference(
      CurvatureCellRule::kLiquidBesideAir,
      BuildRandomGridFrame(),
      field.cells,
      field.distance_to_surface,
      wrong_list
  );
  ASSERT_TRUE(difference.has_value());
  EXPECT_NE(difference->find(rule_name), std::string::npos) << *difference;
}

// Checks the two wrong rules against the reference of one grid and one field: each list is part of the reference's, the
// checker agrees with the reference and names the list of each wrong rule that differs.
void CheckWrongRules(const GridField& field, Counts& counts) {
  const grid::GridFrame frame = BuildRandomGridFrame();
  const std::vector<grid::CellId> reference =
      FindCurvatureCells(CurvatureCellRule::kLiquidBesideAir, frame, field.cells, field.distance_to_surface);
  const std::set<std::uint64_t> reference_values = ToValues(reference);
  counts.cell_count += field.cells.size();
  counts.curvature_cell_count += reference.size();
  const std::vector<grid::CellId> same_size_level_only =
      FindCurvatureCellsSameSizeLevelOnly(frame, field.cells, field.distance_to_surface);
  const std::vector<grid::CellId> by_coordinate =
      FindCurvatureCellsBySixCoordinateNeighbours(frame, field.cells, field.distance_to_surface);
  CheckListIsPartOfTheReference(field, same_size_level_only, reference_values);
  CheckListIsPartOfTheReference(field, by_coordinate, reference_values);
  const auto no_difference = FindFirstCurvatureCellDifference(
      CurvatureCellRule::kLiquidBesideAir,
      frame,
      field.cells,
      field.distance_to_surface,
      reference
  );
  EXPECT_FALSE(no_difference.has_value()) << "grid " << field.grid_index;
  if (same_size_level_only.size() < reference.size()) {
    ++counts.grid_with_air_across_size_step_count;
    CheckDifferenceNamesTheRule(field, same_size_level_only, "same size level only");
  }
  if (by_coordinate.size() < reference.size()) {
    ++counts.grid_with_far_corner_air_count;
    CheckDifferenceNamesTheRule(field, by_coordinate, "six neighbours by coordinate");
  }
}

// Checks one air cell of the plane z = 0.37 h against facts found with no neighbour: it is in the list only when a
// liquid cell shares a side with it, and the centre of a liquid cell is below the plane, so its box starts below the
// plane and a cell that touches it starts below the plane plus half the widest cell. An air cell above a side that is
// not the box's bottom, and whose bottom is at or below the plane, has the cell across its bottom side below that
// bottom, so below the plane: it is liquid, and the air cell is in the list.
void CheckAirCellOfPlane(std::size_t grid_index, const CellBox& box, bool is_in_list) {
  const double plane_height = kPlaneHeightInWidths * kBiggestCellWidth;
  EXPECT_TRUE(!is_in_list || box.low_corner.z < plane_height + (0.5 * kBiggestCellWidth))
      << "grid " << grid_index << ": an air cell far above the plane is in the list";
  const bool has_liquid_below = box.low_corner.z > 0.0 && box.low_corner.z <= plane_height;
  EXPECT_TRUE(!has_liquid_below || is_in_list)
      << "grid " << grid_index << ": an air cell with liquid across its bottom side is not in the list";
}

// Checks one liquid cell of the plane z = 0.37 h: one at a box side or whose top reaches the plane is in the list.
void CheckLiquidCellOfPlane(std::size_t grid_index, const CellBox& box, bool is_in_list) {
  const double plane_height = kPlaneHeightInWidths * kBiggestCellWidth;
  // A side on the box of the grid is a grid edge: the grid fills [0, 3)^3 m.
  const bool is_at_box_side = box.low_corner.x == 0.0 || box.low_corner.y == 0.0 || box.low_corner.z == 0.0
      || box.high_corner.x == kBoxWidth || box.high_corner.y == kBoxWidth || box.high_corner.z == kBoxWidth;
  // A liquid cell whose top reaches the plane has only air above it: the cells across its top side have centres at
  // least at its top.
  const bool has_top_in_air = box.high_corner.z >= plane_height;
  EXPECT_TRUE(!(is_at_box_side || has_top_in_air) || is_in_list)
      << "grid " << grid_index << ": the liquid cell with low corner {" << box.low_corner.x << ", " << box.low_corner.y
      << ", " << box.low_corner.z << "} m is at a box side or reaches the plane, and is not in the list";
}

// Checks the plane z = 0.37 h on one grid against facts found with no neighbour at all, then the wrong rules.
void CheckPlaneOnOneGrid(std::size_t grid_index, Counts& counts) {
  const std::vector<grid::CellId>& cells = grid::BuildShuffledRandomGrids().at(grid_index);
  const grid::GridFrame frame = BuildRandomGridFrame();
  const std::vector<grid::CellId> reference =
      FindCurvatureCells(CurvatureCellRule::kLiquidBesideAir, frame, cells, ComputeDistanceToPlane);
  const std::set<std::uint64_t> reference_values = ToValues(reference);
  const double plane_height = kPlaneHeightInWidths * kBiggestCellWidth;
  for (const grid::CellId cell : cells) {
    const CellBox box = ToCellBox(cell);
    const double centre_z = 0.5 * (box.low_corner.z + box.high_corner.z);
    const bool is_in_list = reference_values.contains(cell.value);
    if (centre_z < plane_height) {
      CheckLiquidCellOfPlane(grid_index, box, is_in_list);
    } else {
      CheckAirCellOfPlane(grid_index, box, is_in_list);
    }
  }
  const CornerFunction plane_distance = ComputeDistanceToPlane;
  CheckWrongRules({.grid_index = grid_index, .cells = cells, .distance_to_surface = plane_distance}, counts);

  // One material with tension: the cells within two touching steps of a cell of the other sign. Facts found from the
  // centres alone: every cell of the beside-air list is in it, except a liquid cell that is in that list only because
  // it lies at a side of the grid, which is no surface here; and a cell is near the plane only if one of its steps
  // reaches across it. A step goes from the centre of a cell to the centre of a cell at most twice as wide, so two
  // steps from a cell of width w reach at most w / 2 + 2 w + 2 w = 4.5 w from its centre.
  const std::vector<grid::CellId> near_surface =
      FindCurvatureCells(CurvatureCellRule::kNearSurface, frame, cells, ComputeDistanceToPlane);
  const std::set<std::uint64_t> near_values = ToValues(near_surface);
  constexpr double kFarthestStepInWidths = 4.5;
  for (const grid::CellId cell : cells) {
    const CellBox box = ToCellBox(cell);
    const double width = box.high_corner.z - box.low_corner.z;
    const double centre_z = 0.5 * (box.low_corner.z + box.high_corner.z);
    const bool is_beside_the_surface =
        centre_z >= plane_height ? reference_values.contains(cell.value) : box.high_corner.z >= plane_height;
    EXPECT_TRUE(!is_beside_the_surface || near_values.contains(cell.value)) << "grid " << grid_index;
    EXPECT_TRUE(!near_values.contains(cell.value) || std::abs(centre_z - plane_height) < kFarthestStepInWidths * width)
        << "grid " << grid_index;
  }
  counts.near_surface_cell_count += near_values.size();
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each EXPECT_ macro expands to a branch.
void CheckCounts(const Counts& plane_counts, const Counts& sloped_counts) {
  EXPECT_GT(plane_counts.cell_count, 0U);
  EXPECT_GT(plane_counts.curvature_cell_count, 0U);
  EXPECT_GT(plane_counts.near_surface_cell_count, plane_counts.curvature_cell_count);
  EXPECT_GT(plane_counts.grid_with_air_across_size_step_count, 0);
  EXPECT_EQ(plane_counts.grid_with_far_corner_air_count, 0);
  EXPECT_GT(sloped_counts.grid_with_air_across_size_step_count, 0);
  EXPECT_GT(sloped_counts.grid_with_far_corner_air_count, 0);
}

TEST(CurvatureCellsOnRandomGrids, FirstHundredGrids_ReferenceFollowsTheDefinition) {
  // 100 random grids of 4 size levels in [0, 3)^3 m, liquid below the plane z = 0.37 m. For each: every liquid cell at
  // a box side or whose top reaches the plane is in the list, every air cell with liquid across its bottom side is, no
  // air cell far above the plane is, the lists of the two wrong rules are part of the reference's, the checker names
  // them, and the near-surface rule matches the centres. Counted: the grids where each wrong rule leaves a cell out. A
  // plane across z never leaves a cell out of the list of "six neighbours by coordinate": a liquid cell has air above
  // it, or a bigger air cell beside it that covers its whole side. So the same grids are run once more with a sloped
  // plane, where it does.
  Counts plane_counts;
  Counts sloped_counts;
  ASSERT_GE(grid::BuildShuffledRandomGrids().size(), kGridCount);
  const CornerFunction sloped_distance = ComputeDistanceToSlopedPlane;
  for (std::size_t grid_index = 0; grid_index < kGridCount; ++grid_index) {
    CheckPlaneOnOneGrid(grid_index, plane_counts);
    const GridField sloped_field = {
        .grid_index = grid_index,
        .cells = grid::BuildShuffledRandomGrids().at(grid_index),
        .distance_to_surface = sloped_distance,
    };
    CheckWrongRules(sloped_field, sloped_counts);
  }
  CheckCounts(plane_counts, sloped_counts);
}

}  // namespace
}  // namespace fluidity::pressure
