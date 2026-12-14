#include "fluidity/pressure/testing/curvature_cells_reference.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/pressure/testing/corner_places_reference.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

using grid::CellId;

constexpr double kLiquid = -1.0;  // m: a distance below 0, liquid.
constexpr double kAir = 1.0;  // m: a distance above 0, air.
constexpr int kBigCellsPerAxis = 5;  // The box of the fixtures: 5 x 5 x 5 cells of size level 0.

const grid::GridFrame kOneSizeLevelFrame = {
    .origin = {.x = 0.0, .y = 0.0, .z = 0.0},
    .biggest_cell_width = 1.0,
    .size_level_count = 1,
};
const grid::GridFrame kTwoSizeLevelFrame = {
    .origin = {.x = 0.0, .y = 0.0, .z = 0.0},
    .biggest_cell_width = 1.0,
    .size_level_count = 2,
};

CellId ToBigCell(int cell_x, int cell_y, int cell_z) {
  return grid::ToCellId(grid::SizeLevel{0}, {.x = cell_x, .y = cell_y, .z = cell_z});
}

// The 125 cells of size level 0 of the box, in the order z, y, x.
std::vector<CellId> BuildBigCellBox() {
  std::vector<CellId> cells;
  for (int cell_z = 0; cell_z < kBigCellsPerAxis; ++cell_z) {
    for (int cell_y = 0; cell_y < kBigCellsPerAxis; ++cell_y) {
      for (int cell_x = 0; cell_x < kBigCellsPerAxis; ++cell_x) {
        cells.push_back(ToBigCell(cell_x, cell_y, cell_z));
      }
    }
  }
  return cells;
}

// The box of 5 x 5 x 5 cells of 1 m with the centre cell {2,2,2} split into its 8 cells of 0.5 m: 124 + 8 = 132 cells.
// Every cell of size level 1 lies in the box [2, 3)^3 m; a cell of size level 0 touches them across its side.
std::vector<CellId> BuildSplitCentreCells() {
  std::vector<CellId> cells;
  for (const CellId big_cell : BuildBigCellBox()) {
    if (big_cell.value != ToBigCell(2, 2, 2).value) {
      cells.push_back(big_cell);
      continue;
    }
    for (int eighth = 0; eighth < 8; ++eighth) {
      cells.push_back(grid::ComputeSmallCell(big_cell, eighth));
    }
  }
  return cells;
}

// The cell of size level 1 in eighth x + 2 y + 4 z of the split cell {2,2,2}: a cell of 0.5 m at 2 m plus 0.5 m for
// each eighth coordinate that is 1.
CellId ToSmallCell(int eighth) {
  return grid::ComputeSmallCell(ToBigCell(2, 2, 2), eighth);
}

// True for a cell of size level 0 on the sides of the box: a coordinate 0 or 4. Such a cell has a side at the grid
// edge.
bool ComputeIsBigCellOnBoxSide(int cell_x, int cell_y, int cell_z) {
  const auto is_on_side = [](int coord) {
    return coord == 0 || coord == kBigCellsPerAxis - 1;
  };
  return is_on_side(cell_x) || is_on_side(cell_y) || is_on_side(cell_z);
}

// A distance function that is air (+1 m) inside any of the boxes and liquid (-1 m) elsewhere.
struct AirBox {
  Vec3 low_corner;
  Vec3 high_corner;
};

CornerFunction BuildAirInBoxes(std::vector<AirBox> air_boxes) {
  return [boxes = std::move(air_boxes)](Vec3 position) {
    for (const AirBox& box : boxes) {
      const bool is_inside = position.x >= box.low_corner.x && position.x < box.high_corner.x
          && position.y >= box.low_corner.y && position.y < box.high_corner.y && position.z >= box.low_corner.z
          && position.z < box.high_corner.z;
      if (is_inside) {
        return kAir;
      }
    }
    return kLiquid;
  };
}

// Sorts by id, the order of the reference.
std::vector<CellId> ToSorted(std::vector<CellId> cells) {
  std::ranges::sort(cells, {}, &CellId::value);
  return cells;
}

bool ComputeIsSame(const std::vector<CellId>& first, const std::vector<CellId>& second) {
  if (first.size() != second.size()) {
    return false;
  }
  for (std::size_t index = 0; index < first.size(); ++index) {
    if (first[index].value != second[index].value) {
      return false;
    }
  }
  return true;
}

// Lists the cells of `list` that are not in `other`, by id.
//
// clang-tidy: two lists of one type; the names say which is which, and a swap shows in the result at once.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
std::vector<CellId> ToCellsMissingFrom(const std::vector<CellId>& list, const std::vector<CellId>& other) {
  std::vector<CellId> missing;
  for (const CellId cell : list) {
    const bool is_found = std::ranges::any_of(other, [cell](CellId candidate) {
      return candidate.value == cell.value;
    });
    if (!is_found) {
      missing.push_back(cell);
    }
  }
  return missing;
}

// The distance to the plane z = `height`, in m: positive above it, negative below it.
CornerFunction BuildDistanceZMinus(double height) {
  return [height](Vec3 position) {
    return position.z - height;
  };
}

// The expected list of the fixture with air in two cells, the opposite corners of the split cell: every cell on the
// box sides, the 6 big cells across the sides of the split cell, its 6 liquid cells of 0.5 m that touch air and its 2
// air cells of 0.5 m, each of which touches liquid.
std::vector<CellId> BuildExpectedForTwoAirCorners() {
  std::vector<CellId> expected;
  for (int cell_z = 0; cell_z < kBigCellsPerAxis; ++cell_z) {
    for (int cell_y = 0; cell_y < kBigCellsPerAxis; ++cell_y) {
      for (int cell_x = 0; cell_x < kBigCellsPerAxis; ++cell_x) {
        if (ComputeIsBigCellOnBoxSide(cell_x, cell_y, cell_z)) {
          expected.push_back(ToBigCell(cell_x, cell_y, cell_z));
        }
      }
    }
  }
  for (const CellId across : {
           ToBigCell(1, 2, 2),
           ToBigCell(3, 2, 2),
           ToBigCell(2, 1, 2),
           ToBigCell(2, 3, 2),
           ToBigCell(2, 2, 1),
           ToBigCell(2, 2, 3),
       }) {
    expected.push_back(across);
  }
  for (int eighth = 0; eighth <= 7; ++eighth) {
    expected.push_back(ToSmallCell(eighth));
  }
  return ToSorted(expected);
}

// Air in the cell of 0.5 m at eighth 0 (low corner of the split cell, [2, 2.5)^3 m) and eighth 7 (high corner,
// [2.5, 3)^3 m). The cells of 0.5 m left are liquid; so is every cell of 1 m.
CornerFunction BuildTwoAirCorners() {
  return BuildAirInBoxes({
      {.low_corner = {.x = 2.0, .y = 2.0, .z = 2.0}, .high_corner = {.x = 2.5, .y = 2.5, .z = 2.5}},
      {.low_corner = {.x = 2.5, .y = 2.5, .z = 2.5}, .high_corner = {.x = 3.0, .y = 3.0, .z = 3.0}},
  });
}

TEST(FindCurvatureCells, OneSizeLevelPlane_TakesLiquidBesideAirOrAtTheBoxSidesAndAirBesideLiquid) {
  // 5 x 5 x 5 cells of 1 m, liquid below z = 3 m: layers z = 0, 1, 2 (centres 0.5, 1.5, 2.5 m). Layer 2 touches the air
  // above. Layer 0 is on the bottom side of the box. Layer 1 only has the cells on the four other sides of the box.
  // Layer 3 is air that touches the liquid below it, all 25 cells, also at the box sides; layer 4 touches only air.
  const std::vector<CellId> cells = BuildBigCellBox();
  const std::vector<CellId> found =
      FindCurvatureCells(CurvatureCellRule::kLiquidBesideAir, kOneSizeLevelFrame, cells, BuildDistanceZMinus(3.0));
  std::vector<CellId> expected;
  for (int cell_z = 0; cell_z < 3; ++cell_z) {
    for (int cell_y = 0; cell_y < kBigCellsPerAxis; ++cell_y) {
      for (int cell_x = 0; cell_x < kBigCellsPerAxis; ++cell_x) {
        const bool is_below_air = cell_z == 2;
        if (is_below_air || ComputeIsBigCellOnBoxSide(cell_x, cell_y, cell_z)) {
          expected.push_back(ToBigCell(cell_x, cell_y, cell_z));
        }
      }
    }
  }
  for (int cell_y = 0; cell_y < kBigCellsPerAxis; ++cell_y) {
    for (int cell_x = 0; cell_x < kBigCellsPerAxis; ++cell_x) {
      expected.push_back(ToBigCell(cell_x, cell_y, 3));
    }
  }
  EXPECT_EQ(expected.size(), 91U);  // 25 + (25 - 9) + 25 liquid cells, 25 air cells.
  EXPECT_TRUE(ComputeIsSame(found, ToSorted(expected)));
}

TEST(FindCurvatureCells, AllLiquid_TakesOnlyTheCellsOnTheGridEdge) {
  const std::vector<CellId> cells = BuildBigCellBox();
  const std::vector<CellId> found =
      FindCurvatureCells(CurvatureCellRule::kLiquidBesideAir, kOneSizeLevelFrame, cells, [](Vec3) {
        return kLiquid;
      });
  std::vector<CellId> expected;
  for (int cell_z = 0; cell_z < kBigCellsPerAxis; ++cell_z) {
    for (int cell_y = 0; cell_y < kBigCellsPerAxis; ++cell_y) {
      for (int cell_x = 0; cell_x < kBigCellsPerAxis; ++cell_x) {
        if (ComputeIsBigCellOnBoxSide(cell_x, cell_y, cell_z)) {
          expected.push_back(ToBigCell(cell_x, cell_y, cell_z));
        }
      }
    }
  }
  EXPECT_EQ(expected.size(), 98U);  // 125 - 3 x 3 x 3.
  EXPECT_TRUE(ComputeIsSame(found, ToSorted(expected)));
}

// The faces of the box of 5 x 5 x 5 cells of 1 m that a solid closes: the four sides and the floor, perpendicular to
// their axes (the top at z = 5 m is open), and, with `has_lid`, the plane z = 3 m inside the box.
ClosedFaceFunction BuildClosedBoxWalls(bool has_lid) {
  return [has_lid](Vec3 face_centre, int axis) {
    constexpr double kBoxSide = 5.0;  // m.
    constexpr double kLidHeight = 3.0;  // m.
    if (axis == 0) {
      return face_centre.x == 0.0 || face_centre.x == kBoxSide;
    }
    if (axis == 1) {
      return face_centre.y == 0.0 || face_centre.y == kBoxSide;
    }
    return face_centre.z == 0.0 || (has_lid && face_centre.z == kLidHeight);
  };
}

TEST(FindCurvatureCells, ClosedBoxWalls_AreNotAirForALiquidCell) {
  // Liquid below z = 3 m in a box whose sides and floor are closed by a solid and whose top is open: only the layer
  // under the open top touches air, and the 25 air cells above it touch liquid. The cells at a closed side or at the
  // floor touch a wall, which is not air, so they are no curvature cells by that side. Without the closed faces the
  // 91 cells of the box with open grid edges are taken.
  const std::vector<CellId> cells = BuildBigCellBox();
  const std::vector<CellId> found = FindCurvatureCells(
      CurvatureCellRule::kLiquidBesideAir,
      kOneSizeLevelFrame,
      cells,
      BuildDistanceZMinus(3.0),
      BuildClosedBoxWalls(false)
  );
  std::vector<CellId> expected;
  for (int cell_z = 2; cell_z < 4; ++cell_z) {
    for (int cell_y = 0; cell_y < kBigCellsPerAxis; ++cell_y) {
      for (int cell_x = 0; cell_x < kBigCellsPerAxis; ++cell_x) {
        expected.push_back(ToBigCell(cell_x, cell_y, cell_z));
      }
    }
  }
  EXPECT_EQ(expected.size(), 50U);
  EXPECT_TRUE(ComputeIsSame(found, ToSorted(expected)));
  EXPECT_EQ(
      FindCurvatureCells(CurvatureCellRule::kLiquidBesideAir, kOneSizeLevelFrame, cells, BuildDistanceZMinus(3.0))
          .size(),
      91U
  );
}

TEST(FindCurvatureCells, ClosedFaceInsideTheBox_IsNotAirForTheLiquidUnderIt) {
  // The same box with a lid, a closed plane at z = 3 m between the liquid and the air above it: no liquid cell touches
  // air, and no air cell above the lid touches liquid, since the lid is a wall between them: no cell is taken.
  const std::vector<CellId> cells = BuildBigCellBox();
  const std::vector<CellId> found = FindCurvatureCells(
      CurvatureCellRule::kLiquidBesideAir,
      kOneSizeLevelFrame,
      cells,
      BuildDistanceZMinus(3.0),
      BuildClosedBoxWalls(true)
  );
  EXPECT_TRUE(found.empty());
}

TEST(FindCurvatureCells, CellCentreInASolid_IsNotAirForTheLiquidBesideIt) {
  // Liquid below z = 3 m in the box of 1 m cells, with open grid edges and no closed face, and a solid above the height
  // z = 3.4 m: the centres of the layers z = 3 to 4 m and 4 to 5 m are inside it. The air cells of the first layer are
  // walls for the liquid under them, though the faces between are open, so no liquid cell of the layer z = 2 to 3 m
  // touches air through its top; and an air cell in the solid touches no liquid. Only the liquid cells at the grid
  // edges are taken: the sides of the box and its floor.
  const std::vector<CellId> cells = BuildBigCellBox();
  const auto is_centre_in_solid = [](Vec3 cell_centre) {
    return cell_centre.z > 3.4;
  };
  const std::vector<CellId> found = FindCurvatureCells(
      CurvatureCellRule::kLiquidBesideAir,
      kOneSizeLevelFrame,
      cells,
      BuildDistanceZMinus(3.0),
      {},
      is_centre_in_solid
  );
  std::vector<CellId> expected;  // The liquid cells at the grid edges: the sides of the box and its floor.
  for (int cell_z = 0; cell_z < 3; ++cell_z) {
    for (int cell_y = 0; cell_y < kBigCellsPerAxis; ++cell_y) {
      for (int cell_x = 0; cell_x < kBigCellsPerAxis; ++cell_x) {
        const bool is_at_edge = cell_x == 0 || cell_x == kBigCellsPerAxis - 1 || cell_y == 0
            || cell_y == kBigCellsPerAxis - 1 || cell_z == 0;
        if (is_at_edge) {
          expected.push_back(ToBigCell(cell_x, cell_y, cell_z));
        }
      }
    }
  }
  EXPECT_TRUE(ComputeIsSame(found, ToSorted(expected)));
  // Without the solid, the air above the liquid and the liquid under it are taken too.
  const std::vector<CellId> without_solid =
      FindCurvatureCells(CurvatureCellRule::kLiquidBesideAir, kOneSizeLevelFrame, cells, BuildDistanceZMinus(3.0));
  EXPECT_GT(without_solid.size(), found.size());
}

TEST(FindCurvatureCells, AllAir_TakesNoCell) {
  const std::vector<CellId> cells = BuildSplitCentreCells();
  EXPECT_TRUE(FindCurvatureCells(CurvatureCellRule::kLiquidBesideAir, kTwoSizeLevelFrame, cells, [](Vec3) {
                return kAir;
              }).empty());
  EXPECT_TRUE(FindCurvatureCells(CurvatureCellRule::kLiquidBesideAir, kTwoSizeLevelFrame, cells, [](Vec3) {
                return 0.0;
              }).empty());
}

TEST(FindCurvatureCells, BigLiquidBesideSmallAir_TakesBigAndSmallCells) {
  // Air in two cells of 0.5 m, the opposite corners of the split cell. The 6 cells of 1 m across the split cell's sides
  // each touch one of them over a quarter of the side; the 6 other cells of 0.5 m touch one of them by a face.
  const std::vector<CellId> cells = BuildSplitCentreCells();
  const std::vector<CellId> found =
      FindCurvatureCells(CurvatureCellRule::kLiquidBesideAir, kTwoSizeLevelFrame, cells, BuildTwoAirCorners());
  const std::vector<CellId> expected = BuildExpectedForTwoAirCorners();
  EXPECT_EQ(expected.size(), 112U);  // 98 on the box sides, 6 across, 8 inside (6 liquid, 2 air).
  EXPECT_TRUE(ComputeIsSame(found, expected));
}

TEST(FindCurvatureCellsSameSizeLevelOnly, BigLiquidBesideSmallAir_MissesTheSixBigCells) {
  const std::vector<CellId> cells = BuildSplitCentreCells();
  const std::vector<CellId> reference =
      FindCurvatureCells(CurvatureCellRule::kLiquidBesideAir, kTwoSizeLevelFrame, cells, BuildTwoAirCorners());
  const std::vector<CellId> wrong =
      FindCurvatureCellsSameSizeLevelOnly(kTwoSizeLevelFrame, cells, BuildTwoAirCorners());
  // The air lies in cells of 0.5 m, so a cell of 1 m sees none of it: the 6 cells across the sides are missed, and
  // the cells of 0.5 m, whose air is of their own width, are kept.
  const std::vector<CellId> missed = ToSorted(ToCellsMissingFrom(reference, wrong));
  EXPECT_TRUE(ComputeIsSame(
      missed,
      ToSorted(
          {ToBigCell(1, 2, 2),
           ToBigCell(3, 2, 2),
           ToBigCell(2, 1, 2),
           ToBigCell(2, 3, 2),
           ToBigCell(2, 2, 1),
           ToBigCell(2, 2, 3)}
      )
  ));
  EXPECT_TRUE(ToCellsMissingFrom(wrong, reference).empty());
}

TEST(FindCurvatureCellsSameSizeLevelOnly, SmallLiquidBesideBigAir_MissesTheFourSmallCells) {
  // Air in the cell of 1 m {3,2,2}, [3, 4) x [2, 3) x [2, 3) m. Across its low x side lie the 4 cells of 0.5 m with
  // x in [2.5, 3): eighths 1, 3, 5 and 7. Their only air is that cell.
  const std::vector<CellId> cells = BuildSplitCentreCells();
  const CornerFunction distance =
      BuildAirInBoxes({{.low_corner = {.x = 3.0, .y = 2.0, .z = 2.0}, .high_corner = {.x = 4.0, .y = 3.0, .z = 3.0}}});
  const std::vector<CellId> reference =
      FindCurvatureCells(CurvatureCellRule::kLiquidBesideAir, kTwoSizeLevelFrame, cells, distance);
  const std::vector<CellId> wrong = FindCurvatureCellsSameSizeLevelOnly(kTwoSizeLevelFrame, cells, distance);
  // The reference: 98 cells on the box sides, the 4 cells of 1 m beside the air cell in y and z, those 4 small
  // ones, and the air cell itself, which touches liquid.
  std::vector<CellId> expected;
  for (int cell_z = 0; cell_z < kBigCellsPerAxis; ++cell_z) {
    for (int cell_y = 0; cell_y < kBigCellsPerAxis; ++cell_y) {
      for (int cell_x = 0; cell_x < kBigCellsPerAxis; ++cell_x) {
        if (ComputeIsBigCellOnBoxSide(cell_x, cell_y, cell_z)) {
          expected.push_back(ToBigCell(cell_x, cell_y, cell_z));
        }
      }
    }
  }
  for (const CellId beside :
       {ToBigCell(3, 1, 2), ToBigCell(3, 3, 2), ToBigCell(3, 2, 1), ToBigCell(3, 2, 3), ToBigCell(3, 2, 2)}) {
    expected.push_back(beside);
  }
  for (const int eighth : {1, 3, 5, 7}) {
    expected.push_back(ToSmallCell(eighth));
  }
  EXPECT_TRUE(ComputeIsSame(reference, ToSorted(expected)));
  const std::vector<CellId> missed = ToSorted(ToCellsMissingFrom(reference, wrong));
  EXPECT_TRUE(ComputeIsSame(missed, ToSorted({ToSmallCell(1), ToSmallCell(3), ToSmallCell(5), ToSmallCell(7)})));
}

TEST(FindCurvatureCells, BigAirBesideSmallLiquid_TakesTheBigAirCellsAndTheSmallCells) {
  // Liquid in the 4 cells of 0.5 m with x in [2.5, 3) of the split cell, eighths 1, 3, 5 and 7; air elsewhere. Each of
  // the 8 small cells touches a cell of the other kind. The 5 big cells across the other sides of those four, {3,2,2},
  // {2,1,2}, {2,3,2}, {2,2,1} and {2,2,3}, are air that touches liquid only across a size step. {1,2,2} touches only
  // the small cells with x in [2, 2.5), which are air.
  const std::vector<CellId> cells = BuildSplitCentreCells();
  const CornerFunction distance = BuildAirInBoxes({
      {.low_corner = {.x = 0.0, .y = 0.0, .z = 0.0}, .high_corner = {.x = 2.5, .y = 5.0, .z = 5.0}},
      {.low_corner = {.x = 3.0, .y = 0.0, .z = 0.0}, .high_corner = {.x = 5.0, .y = 5.0, .z = 5.0}},
      {.low_corner = {.x = 2.5, .y = 0.0, .z = 0.0}, .high_corner = {.x = 3.0, .y = 2.0, .z = 5.0}},
      {.low_corner = {.x = 2.5, .y = 3.0, .z = 0.0}, .high_corner = {.x = 3.0, .y = 5.0, .z = 5.0}},
      {.low_corner = {.x = 2.5, .y = 2.0, .z = 0.0}, .high_corner = {.x = 3.0, .y = 3.0, .z = 2.0}},
      {.low_corner = {.x = 2.5, .y = 2.0, .z = 3.0}, .high_corner = {.x = 3.0, .y = 3.0, .z = 5.0}},
  });
  const std::vector<CellId> reference =
      FindCurvatureCells(CurvatureCellRule::kLiquidBesideAir, kTwoSizeLevelFrame, cells, distance);
  std::vector<CellId> expected = {
      ToBigCell(3, 2, 2),
      ToBigCell(2, 1, 2),
      ToBigCell(2, 3, 2),
      ToBigCell(2, 2, 1),
      ToBigCell(2, 2, 3),
  };
  for (int eighth = 0; eighth < 8; ++eighth) {
    expected.push_back(ToSmallCell(eighth));
  }
  EXPECT_TRUE(ComputeIsSame(reference, ToSorted(expected)));
  // A cell of 1 m that looks only at cells of its own width finds no liquid: the 5 big air cells are missed.
  const std::vector<CellId> same_size_level_only =
      FindCurvatureCellsSameSizeLevelOnly(kTwoSizeLevelFrame, cells, distance);
  EXPECT_EQ(ToCellsMissingFrom(reference, same_size_level_only).size(), 5U);
  EXPECT_TRUE(ToCellsMissingFrom(same_size_level_only, reference).empty());
}

TEST(FindCurvatureCellsBySixCoordinateNeighbours, BigLiquidBesideSmallAir_MissesWhereTheCornerCellIsLiquid) {
  const std::vector<CellId> cells = BuildSplitCentreCells();
  const std::vector<CellId> reference =
      FindCurvatureCells(CurvatureCellRule::kLiquidBesideAir, kTwoSizeLevelFrame, cells, BuildTwoAirCorners());
  const std::vector<CellId> wrong =
      FindCurvatureCellsBySixCoordinateNeighbours(kTwoSizeLevelFrame, cells, BuildTwoAirCorners());
  // The cell {1,2,2} looks across its high x side at the cell of 0.5 m holding the point (2, 2, 2) m, which is air, so
  // it is kept; so are {2,1,2} and {2,2,1}. The cell {3,2,2} looks across its low x side at the cell holding
  // (2.75, 2, 2) m, which is liquid, so it is missed, with {2,3,2} and {2,2,3}. The air lies at the far corner.
  const std::vector<CellId> missed = ToSorted(ToCellsMissingFrom(reference, wrong));
  EXPECT_TRUE(ComputeIsSame(missed, ToSorted({ToBigCell(3, 2, 2), ToBigCell(2, 3, 2), ToBigCell(2, 2, 3)})));
  EXPECT_TRUE(ToCellsMissingFrom(wrong, reference).empty());
}

TEST(FindCurvatureCellsBySixCoordinateNeighbours, SmallLiquidBesideBigAir_KeepsTheSmallCells) {
  // A cell of 0.5 m looks across its side at the cell of 1 m that covers the unit, so it finds that air: the wrong rule
  // agrees with the reference in this direction, and fails only for a big cell beside small ones.
  const std::vector<CellId> cells = BuildSplitCentreCells();
  const CornerFunction distance =
      BuildAirInBoxes({{.low_corner = {.x = 3.0, .y = 2.0, .z = 2.0}, .high_corner = {.x = 4.0, .y = 3.0, .z = 3.0}}});
  const std::vector<CellId> reference =
      FindCurvatureCells(CurvatureCellRule::kLiquidBesideAir, kTwoSizeLevelFrame, cells, distance);
  const std::vector<CellId> wrong = FindCurvatureCellsBySixCoordinateNeighbours(kTwoSizeLevelFrame, cells, distance);
  EXPECT_TRUE(ComputeIsSame(wrong, reference));
}

TEST(FindCurvatureCells, NearSurface_TakesTwoStepsOnBothSidesOfTheZero) {
  // Cells of 1 m, f = z - 2.5 m: the centres 0.5, 1.5, 2.5, 3.5 and 4.5 m give -2, -1, 0, 1 and 2 m, so layers z = 0
  // and 1 are liquid and layers 2, 3 and 4 air. Layers 1 and 2 touch the other sign (step 1); layers 0 and 3 touch a
  // layer that does (step 2); layer 4 is three steps from the liquid.
  const std::vector<CellId> cells = BuildBigCellBox();
  const std::vector<CellId> found =
      FindCurvatureCells(CurvatureCellRule::kNearSurface, kOneSizeLevelFrame, cells, BuildDistanceZMinus(2.5));
  std::vector<CellId> expected;
  for (int cell_z = 0; cell_z <= 3; ++cell_z) {
    for (int cell_y = 0; cell_y < kBigCellsPerAxis; ++cell_y) {
      for (int cell_x = 0; cell_x < kBigCellsPerAxis; ++cell_x) {
        expected.push_back(ToBigCell(cell_x, cell_y, cell_z));
      }
    }
  }
  EXPECT_EQ(expected.size(), 100U);
  EXPECT_TRUE(ComputeIsSame(found, ToSorted(expected)));
}

TEST(FindCurvatureCells, NearSurface_NoSurface_TakesNothing) {
  // All air (f = z - 0.4 m is above 0 at every centre) and all liquid (f = z - 100 m is below 0): no cell has a cell of
  // the other sign near, and the grid edge is no surface here, unlike for the liquid cells of kLiquidBesideAir.
  const std::vector<CellId> cells = BuildSplitCentreCells();
  EXPECT_TRUE(
      FindCurvatureCells(CurvatureCellRule::kNearSurface, kTwoSizeLevelFrame, cells, BuildDistanceZMinus(0.4)).empty()
  );
  EXPECT_TRUE(
      FindCurvatureCells(CurvatureCellRule::kNearSurface, kTwoSizeLevelFrame, cells, BuildDistanceZMinus(100.0)).empty()
  );
  EXPECT_FALSE(
      FindCurvatureCells(CurvatureCellRule::kLiquidBesideAir, kTwoSizeLevelFrame, cells, BuildDistanceZMinus(100.0))
          .empty()
  );
}

TEST(FindCurvatureCells, NearSurface_StepsGoAcrossASizeStep) {
  // The split fixture, f = z - 2.5 m: layers of 1 m at z = 0.5 and 1.5 m are liquid, the layer at 2.5 m is air, and the
  // centre cell of that layer is split into 8 cells of 0.5 m, the 4 at z = 2.25 m liquid (-0.25 m) and the 4 at 2.75 m
  // air. Step 1: the 24 cells of layer 1 not under the split one (the cell under it touches only the liquid small
  // cells), the 24 big cells of layer 2, and the 8 small cells. Step 2: the 24 cells of layer 0 under those, the cell
  // under the split one (it touches a step 1 cell of its layer), and the 25 cells of layer 3. Layer 4 and the cell of
  // layer 0 under the split one are three steps out: 24 + 25 + 24 + 25 + 8 = 106.
  const std::vector<CellId> cells = BuildSplitCentreCells();
  const std::vector<CellId> found =
      FindCurvatureCells(CurvatureCellRule::kNearSurface, kTwoSizeLevelFrame, cells, BuildDistanceZMinus(2.5));
  std::vector<CellId> expected;
  for (int cell_z = 0; cell_z <= 3; ++cell_z) {
    for (int cell_y = 0; cell_y < kBigCellsPerAxis; ++cell_y) {
      for (int cell_x = 0; cell_x < kBigCellsPerAxis; ++cell_x) {
        const bool is_split = cell_x == 2 && cell_y == 2 && cell_z == 2;
        const bool is_under_split_in_layer_0 = cell_x == 2 && cell_y == 2 && cell_z == 0;
        if (!is_split && !is_under_split_in_layer_0) {
          expected.push_back(ToBigCell(cell_x, cell_y, cell_z));
        }
      }
    }
  }
  for (int eighth = 0; eighth < 8; ++eighth) {
    expected.push_back(ToSmallCell(eighth));
  }
  EXPECT_EQ(expected.size(), 106U);
  EXPECT_TRUE(ComputeIsSame(found, ToSorted(expected)));
}

TEST(FindFirstCurvatureCellDifference, TheReferenceInAnyOrder_IsNoDifference) {
  const std::vector<CellId> cells = BuildSplitCentreCells();
  std::vector<CellId> list = BuildExpectedForTwoAirCorners();
  EXPECT_FALSE(FindFirstCurvatureCellDifference(
                   CurvatureCellRule::kLiquidBesideAir,
                   kTwoSizeLevelFrame,
                   cells,
                   BuildTwoAirCorners(),
                   list
  )
                   .has_value());
  std::ranges::reverse(list);
  EXPECT_FALSE(FindFirstCurvatureCellDifference(
                   CurvatureCellRule::kLiquidBesideAir,
                   kTwoSizeLevelFrame,
                   cells,
                   BuildTwoAirCorners(),
                   list
  )
                   .has_value());
}

TEST(FindFirstCurvatureCellDifference, ACellLeftOut_NamesTheCell) {
  const std::vector<CellId> cells = BuildSplitCentreCells();
  std::vector<CellId> list = BuildExpectedForTwoAirCorners();
  // Leave out the cell of 0.5 m of eighth 3, centre {2.75, 2.75, 2.25} m: the cell of coordinate {5, 5, 4}, size
  // level 1.
  std::erase_if(list, [](CellId cell) {
    return cell.value == ToSmallCell(3).value;
  });
  const auto difference = FindFirstCurvatureCellDifference(
      CurvatureCellRule::kLiquidBesideAir,
      kTwoSizeLevelFrame,
      cells,
      BuildTwoAirCorners(),
      list
  );
  ASSERT_TRUE(difference.has_value());
  EXPECT_NE(difference->find("size level 1 {5,5,4}"), std::string::npos) << *difference;
  EXPECT_NE(difference->find("in the reference but not in the list"), std::string::npos) << *difference;
  EXPECT_EQ(difference->find("same size level only"), std::string::npos) << *difference;
  EXPECT_EQ(difference->find("six neighbours by coordinate"), std::string::npos) << *difference;
}

TEST(FindFirstCurvatureCellDifference, ACellAddedOrRepeated_NamesIt) {
  const std::vector<CellId> cells = BuildSplitCentreCells();
  const std::vector<CellId> reference = BuildExpectedForTwoAirCorners();
  // The cell {1,1,1} touches the air cells only at a corner, not across a side: the reference does not hold it.
  std::vector<CellId> with_air_cell = reference;
  with_air_cell.push_back(ToBigCell(1, 1, 1));
  const auto added = FindFirstCurvatureCellDifference(
      CurvatureCellRule::kLiquidBesideAir,
      kTwoSizeLevelFrame,
      cells,
      BuildTwoAirCorners(),
      with_air_cell
  );
  ASSERT_TRUE(added.has_value());
  EXPECT_NE(added->find("size level 0 {1,1,1}"), std::string::npos) << *added;
  EXPECT_NE(added->find("in the list but not in the reference"), std::string::npos) << *added;

  std::vector<CellId> with_repeat = reference;
  with_repeat.push_back(reference.front());
  const auto repeated = FindFirstCurvatureCellDifference(
      CurvatureCellRule::kLiquidBesideAir,
      kTwoSizeLevelFrame,
      cells,
      BuildTwoAirCorners(),
      with_repeat
  );
  ASSERT_TRUE(repeated.has_value());
  EXPECT_NE(repeated->find("twice"), std::string::npos) << *repeated;
}

TEST(FindFirstCurvatureCellDifference, ListOfAWrongRule_NamesTheRule) {
  const std::vector<CellId> cells = BuildSplitCentreCells();
  const auto same_size_level_only = FindFirstCurvatureCellDifference(
      CurvatureCellRule::kLiquidBesideAir,
      kTwoSizeLevelFrame,
      cells,
      BuildTwoAirCorners(),
      FindCurvatureCellsSameSizeLevelOnly(kTwoSizeLevelFrame, cells, BuildTwoAirCorners())
  );
  ASSERT_TRUE(same_size_level_only.has_value());
  EXPECT_NE(same_size_level_only->find("same size level only"), std::string::npos) << *same_size_level_only;
  EXPECT_EQ(same_size_level_only->find("six neighbours by coordinate"), std::string::npos) << *same_size_level_only;

  const auto by_coordinate = FindFirstCurvatureCellDifference(
      CurvatureCellRule::kLiquidBesideAir,
      kTwoSizeLevelFrame,
      cells,
      BuildTwoAirCorners(),
      FindCurvatureCellsBySixCoordinateNeighbours(kTwoSizeLevelFrame, cells, BuildTwoAirCorners())
  );
  ASSERT_TRUE(by_coordinate.has_value());
  EXPECT_NE(by_coordinate->find("six neighbours by coordinate"), std::string::npos) << *by_coordinate;
  EXPECT_EQ(by_coordinate->find("same size level only"), std::string::npos) << *by_coordinate;
}

// The active cells of a CPU grid, in the order of its cell places.
std::vector<CellId> BuildActiveCells(const grid::GridTables& tables) {
  std::vector<CellId> cells;
  const auto place_count = tables.block_count * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  for (std::uint32_t place = 0; place < place_count; ++place) {
    if (tables.cell_states[place] == grid::CellState::kActive) {
      cells.push_back(grid::ToCellId(tables, grid::CellPlaceIndex{place}));
    }
  }
  return cells;
}

// A drop of radius 0.15 m whose centre lies on a step between cells of 0.05 m and cells of 0.025 m.
constexpr double kDropRadius = 0.15;  // m.
constexpr double kDropStepPosition = 0.15;  // m, world: the plane x = 0.15 m, the high x side of the split box.
constexpr double kBigCellWidth = 0.05;  // m, size level 0 of the drop grid.

// The distance to the surface of the drop, in m: negative inside it.
double ComputeDistanceToDrop(Vec3 position) {
  const double dx = position.x - kDropStepPosition;
  const double dy = position.y;
  const double dz = position.z;
  return std::sqrt((dx * dx) + (dy * dy) + (dz * dz)) - kDropRadius;
}

// The centre of a cell of the drop grid, in m: its size level 0 cells are 0.05 m wide, its size level 1 cells half
// that.
Vec3 ComputeCentreOfDropGridCell(const grid::GridFrame& frame, CellId cell) {
  const grid::CellCoord coord = grid::ToCellCoord(cell);
  const double width = grid::ToSizeLevel(cell) == grid::SizeLevel{0} ? kBigCellWidth : 0.5 * kBigCellWidth;
  return {
      .x = frame.origin.x + ((coord.x + 0.5) * width),
      .y = frame.origin.y + ((coord.y + 0.5) * width),
      .z = frame.origin.z + ((coord.z + 0.5) * width),
  };
}

// Counts the cells of `cells` whose centre is inside the drop (distance below 0), the liquid cells.
std::ptrdiff_t ComputeLiquidCellCountOfDropGrid(const grid::GridFrame& frame, const std::vector<CellId>& cells) {
  return std::ranges::count_if(cells, [&frame](CellId cell) {
    return ComputeDistanceToDrop(ComputeCentreOfDropGridCell(frame, cell)) < 0.0;
  });
}

// Checks that every cell of `cells` is close to the surface, on the liquid side or the air side: the centres of two
// cells that touch by a side are at most 0.05 m apart (two cells of 0.05 m), and the distance to the surface changes by
// at most the length it moves, so a cell beside the surface has |centre distance| of at most 0.05 m.
void CheckCellsAreNearTheSurface(const grid::GridFrame& frame, const std::vector<CellId>& cells) {
  for (const CellId cell : cells) {
    const double centre_distance = ComputeDistanceToDrop(ComputeCentreOfDropGridCell(frame, cell));
    EXPECT_LE(std::abs(centre_distance), kBigCellWidth + 1e-12);
  }
}

TEST(FindCurvatureCells, DropOnASizeStep_FindsTheCellsSameSizeLevelOnlyMisses) {
  // 8 x 8 x 8 cells of 0.05 m from {-0.05, -0.2, -0.2} m; the cells whose centre lies in [-0.05, 0.15) m on x and
  // [-0.15, 0.15) m on y and z are split into cells of 0.025 m: 4 x 6 x 6 = 144 split cells, 512 - 144 = 368 cells of
  // size level 0 and 8 x 144 = 1,152 of size level 1. The drop spans x in [0, 0.3] m and y and z in [-0.15, 0.15] m,
  // inside the box, so no liquid cell is at the grid edge.
  const contact::DomainBox split_box = {
      .low_corner = {.x = -0.05, .y = -0.15, .z = -0.15},
      .high_corner = {.x = 0.15, .y = 0.15, .z = 0.15},
  };
  const auto built =
      BuildTwoLevelGrid(RunOn::kCpu, {.x = -0.05, .y = -0.2, .z = -0.2}, 0.025, {.x = 8, .y = 8, .z = 8}, split_box);
  ASSERT_TRUE(built.has_value());
  const grid::GridTables tables = built->grid.tables(RunOn::kCpu);
  const std::vector<CellId> cells = BuildActiveCells(tables);
  ASSERT_EQ(cells.size(), 1520U);

  const std::vector<CellId> reference =
      FindCurvatureCells(CurvatureCellRule::kLiquidBesideAir, tables.frame, cells, ComputeDistanceToDrop);
  const std::vector<CellId> same_size_level_only =
      FindCurvatureCellsSameSizeLevelOnly(tables.frame, cells, ComputeDistanceToDrop);
  const std::vector<CellId> by_coordinate =
      FindCurvatureCellsBySixCoordinateNeighbours(tables.frame, cells, ComputeDistanceToDrop);

  // 208 liquid cells touch air and 244 air cells touch liquid, counted once by a separate pass over the units of the
  // boxes. 8 liquid and 8 air cells touch the other kind only across a size step. A wrong rule sees fewer neighbours,
  // so its list is a subset of the reference.
  EXPECT_EQ(reference.size(), 452U);
  EXPECT_EQ(ComputeLiquidCellCountOfDropGrid(tables.frame, reference), 208);
  EXPECT_EQ(same_size_level_only.size(), 436U);  // 200 liquid, 236 air.
  EXPECT_EQ(ComputeLiquidCellCountOfDropGrid(tables.frame, same_size_level_only), 200);
  EXPECT_TRUE(ToCellsMissingFrom(same_size_level_only, reference).empty());
  EXPECT_EQ(ToCellsMissingFrom(reference, same_size_level_only).size(), 16U);
  EXPECT_TRUE(ToCellsMissingFrom(by_coordinate, reference).empty());
  CheckCellsAreNearTheSurface(tables.frame, reference);
}

}  // namespace
}  // namespace fluidity::pressure
