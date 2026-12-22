#include "fluidity/viscosity/testing/rate_point_sets_reference.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/run_on.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/testing/pressure_scenes.h"
#include "fluidity/pressure/viscosity_geometry.h"
#include "fluidity/viscosity/deformation_rate.h"

namespace fluidity::viscosity {
namespace {

grid::CellId ToCell(int size_level, std::int32_t coord_x, std::int32_t coord_y, std::int32_t coord_z) {
  return grid::ToCellId(static_cast<grid::SizeLevel>(size_level), {.x = coord_x, .y = coord_y, .z = coord_z});
}

// A grid with the geometry of liquid in every cell, written by hand: every cell is full of liquid of viscosity 1, every
// face piece is fully open. A test then changes the cells it wants to.
struct HandScene {
  grid::TestGrid test_grid;
  grid::GridTables tables;
  std::vector<grid::CellId> cell_ids;
  grid::GeometricGrid checker;
  std::vector<pressure::CellGeometry> cells;
  std::vector<pressure::FacePieceGeometry> face_pieces;
  std::vector<pressure::CellEighthGeometry> cell_eighths;
  std::vector<double> cell_viscosity;

  HandScene(grid::TestGrid moved_grid, std::vector<grid::CellId> moved_cells)
      : test_grid(std::move(moved_grid)),
        tables(test_grid.grid.tables(RunOn::kCpu)),
        cell_ids(std::move(moved_cells)),
        checker(tables.frame, cell_ids) {
    const std::size_t cell_place_count = std::size_t{tables.block_count} * grid::kCellPlacesPerBlock;
    const std::size_t face_place_count = std::size_t{tables.block_count} * grid::kFacePlacesPerBlock;
    cells.resize(cell_place_count);
    cell_eighths.resize(cell_place_count);
    cell_viscosity.assign(cell_place_count, 0.0);
    face_pieces.resize(face_place_count);
    for (const grid::CellId cell : cell_ids) {
      const std::size_t place = grid::FindCellPlace(tables, cell).value;
      const double width = grid::ComputeCellWidth(tables.frame, grid::ToSizeLevel(cell));
      const double volume = width * width * width;
      cells[place] = {.filled_volume = volume, .open_volume = volume, .content = pressure::CellContent::kLiquid};
      for (double& eighth : cell_eighths[place].filled_volume_in_cell_eighth) {
        eighth = volume / 8;
      }
      cell_viscosity[place] = 1.0;
    }
    for (const grid::GeometricFacePiece& piece : checker.FacePieces()) {
      face_pieces[grid::FindFacePlace(tables, piece.id).value] = {.open_area = piece.area};
    }
  }

  // The cell holds no liquid: air in its place, nothing in its eighths.
  void Empty(grid::CellId cell) {
    const std::size_t place = grid::FindCellPlace(tables, cell).value;
    cells[place].filled_volume = 0;
    cells[place].content = pressure::CellContent::kAir;
    for (double& eighth : cell_eighths[place].filled_volume_in_cell_eighth) {
      eighth = 0;
    }
    cell_viscosity[place] = 0.0;
  }

  void SetViscosity(grid::CellId cell, double viscosity) {
    cell_viscosity[grid::FindCellPlace(tables, cell).value] = viscosity;
  }

  // A solid cuts the cell: its open volume is `open_share` of the cell's.
  void SetOpenVolumeShare(grid::CellId cell, double open_share) {
    const std::size_t place = grid::FindCellPlace(tables, cell).value;
    cells[place].open_volume = open_share * cells[place].filled_volume;
  }

  // A solid on a face plane: the open area of every face piece of the cell is 0 (the pieces on all six sides).
  void CloseFacePieces(grid::CellId cell) {
    for (const grid::GeometricFacePiece& piece : checker.FacePieces()) {
      const bool is_of_cell = (piece.cell_low.has_value() && piece.cell_low->value == cell.value)
          || (piece.cell_high.has_value() && piece.cell_high->value == cell.value);
      if (is_of_cell) {
        face_pieces[grid::FindFacePlace(tables, piece.id).value].open_area = 0.0;
      }
    }
  }

  [[nodiscard]] RatePointGeometry Geometry() const {
    return BuildRatePointGeometry(checker, tables, cells, face_pieces, cell_eighths, cell_viscosity);
  }
};

std::unique_ptr<HandScene> BuildBox(std::int32_t cell_count_per_axis) {
  std::expected<grid::TestGrid, grid::GridFailure> built = pressure::BuildBoxGrid(
      RunOn::kCpu,
      {},
      1.0,
      {.x = cell_count_per_axis, .y = cell_count_per_axis, .z = cell_count_per_axis}
  );
  if (!built.has_value()) {
    ADD_FAILURE() << "the box did not build";
    return nullptr;
  }
  std::vector<grid::CellId> cells;
  for (std::int32_t z = 0; z < cell_count_per_axis; ++z) {
    for (std::int32_t y = 0; y < cell_count_per_axis; ++y) {
      for (std::int32_t x = 0; x < cell_count_per_axis; ++x) {
        cells.push_back(ToCell(0, x, y, z));
      }
    }
  }
  return std::make_unique<HandScene>(std::move(*built), std::move(cells));
}

// Big cells 1 m wide, 3 x 3 x 3 of them; the middle one, [1, 2)^3, is split into 8 cells 0.5 m wide: 26 + 8 cells.
std::unique_ptr<HandScene> BuildTwoSizeLevelScene() {
  const contact::DomainBox split_box = {
      .low_corner = {.x = 1.0, .y = 1.0, .z = 1.0},
      .high_corner = {.x = 2.0, .y = 2.0, .z = 2.0},
  };
  std::expected<grid::TestGrid, grid::GridFailure> built =
      pressure::BuildTwoLevelGrid(RunOn::kCpu, {}, 0.5, {.x = 3, .y = 3, .z = 3}, split_box);
  if (!built.has_value()) {
    ADD_FAILURE() << "the grid of two size levels did not build";
    return nullptr;
  }
  std::vector<grid::CellId> cells;
  for (std::int32_t z = 0; z < 3; ++z) {
    for (std::int32_t y = 0; y < 3; ++y) {
      for (std::int32_t x = 0; x < 3; ++x) {
        const bool is_split = x == 1 && y == 1 && z == 1;
        if (!is_split) {
          cells.push_back(ToCell(0, x, y, z));
        }
      }
    }
  }
  for (std::int32_t z = 2; z < 4; ++z) {
    for (std::int32_t y = 2; y < 4; ++y) {
      for (std::int32_t x = 2; x < 4; ++x) {
        cells.push_back(ToCell(1, x, y, z));
      }
    }
  }
  return std::make_unique<HandScene>(std::move(*built), std::move(cells));
}

std::size_t ComputeKindCount(const std::vector<RatePointReference>& points, RatePointKind kind) {
  return static_cast<std::size_t>(std::ranges::count_if(points, [kind](const RatePointReference& point) {
    return point.kind == kind;
  }));
}

// The entries of one cell, one kind and one axis pair, in the list's order.
std::vector<RatePointReference> FindPoints(
    const std::vector<RatePointReference>& points,
    grid::CellId cell,
    RatePointKind kind,
    Axis first_axis,
    Axis second_axis
) {
  std::vector<RatePointReference> selected;
  for (const RatePointReference& point : points) {
    if (point.cell.value == cell.value && point.kind == kind && point.first_axis == first_axis
        && point.second_axis == second_axis) {
      selected.push_back(point);
    }
  }
  return selected;
}

// 2 x 2 x 2 cells full of liquid of viscosity 1: every cell has 3 stretch points; the 3 x 3 x 3 lattice points of the
// cell corners carry 3 directions x 9 lattice lines x 2 segments = 54 edges, each an edge shear point of its lowest
// cell; there is no fitted point.
TEST(BuildRatePointSetsReference, FullBoxOfOneSize_HasStretchPointsAndEveryEdgeOnce) {
  const std::unique_ptr<HandScene> scene = BuildBox(2);
  ASSERT_NE(scene, nullptr);
  const std::vector<RatePointReference> points = BuildRatePointSetsReference(scene->Geometry());
  EXPECT_EQ(ComputeKindCount(points, RatePointKind::kStretch), 24U);
  EXPECT_EQ(ComputeKindCount(points, RatePointKind::kEdgeShear), 54U);
  EXPECT_EQ(ComputeKindCount(points, RatePointKind::kFittedShear), 0U);
  // The edge along z at x = 1, y = 1 is shared by the four cells of the layer z = 0: its owner is the lowest, cell
  // {0, 0, 0}, whose quarter at the edge is high in x and in y: quarter 3, bit 3. It owns all 4 of its XY edges.
  const std::vector<RatePointReference> centre_edge =
      FindPoints(points, ToCell(0, 0, 0, 0), RatePointKind::kEdgeShear, Axis::kX, Axis::kY);
  ASSERT_EQ(centre_edge.size(), 4U);
  EXPECT_TRUE(std::ranges::any_of(centre_edge, [](const RatePointReference& point) {
    return point.quarters == 0b1000;
  }));
  // The cell {1, 1, 1} owns one XY edge: the one at its high x and high y corner, that no other cell touches.
  const std::vector<RatePointReference> last_cell_edge =
      FindPoints(points, ToCell(0, 1, 1, 1), RatePointKind::kEdgeShear, Axis::kX, Axis::kY);
  ASSERT_EQ(last_cell_edge.size(), 1U);
  EXPECT_EQ(last_cell_edge[0].quarters, 0b1000);
}

// Whether a point is an XY shear point: an edge along Z.
bool ComputeIsAlongZEdge(const RatePointReference& point) {
  return point.kind == RatePointKind::kEdgeShear && point.first_axis == Axis::kX && point.second_axis == Axis::kY;
}

// The edge-rule reference's answer for an edge with a derivative that has no face pair comes in as a
// function: the edge points it names are left out, asked once each, and no other point changes. Here it names the 18
// edges along Z of the 2 x 2 x 2 box (the XY axis pair).
TEST(BuildRatePointSetsReference, EdgesNamedByTheGivenAnswer_AreLeftOut) {
  const std::unique_ptr<HandScene> scene = BuildBox(2);
  ASSERT_NE(scene, nullptr);
  const std::vector<RatePointReference> all = BuildRatePointSetsReference(scene->Geometry());
  std::size_t asked_count = 0;
  const auto ask_is_along_z = [&asked_count](const RatePointReference& point) {
    ++asked_count;
    return ComputeIsAlongZEdge(point);
  };
  const RatePointRule rule;
  const std::vector<RatePointReference> kept =
      BuildRatePointSetsReferenceWithoutEdges(scene->Geometry(), rule, ask_is_along_z);
  EXPECT_EQ(asked_count, 54U);
  EXPECT_EQ(ComputeKindCount(kept, RatePointKind::kEdgeShear), 54U - 18U);
  EXPECT_EQ(ComputeKindCount(kept, RatePointKind::kStretch), ComputeKindCount(all, RatePointKind::kStretch));
  EXPECT_EQ(ComputeKindCount(kept, RatePointKind::kFittedShear), 0U);
  EXPECT_TRUE(std::ranges::none_of(kept, ComputeIsAlongZEdge));
}

TEST(BuildRatePointSetsReference, EmptyCell_HasNoStretchPointButStillOwnsItsEdges) {
  const std::unique_ptr<HandScene> scene = BuildBox(2);
  ASSERT_NE(scene, nullptr);
  scene->Empty(ToCell(0, 0, 0, 0));
  const std::vector<RatePointReference> points = BuildRatePointSetsReference(scene->Geometry());
  EXPECT_EQ(ComputeKindCount(points, RatePointKind::kStretch), 21U);
  EXPECT_TRUE(FindPoints(points, ToCell(0, 0, 0, 0), RatePointKind::kStretch, Axis::kX, Axis::kX).empty());
  // The edge along z at x = 1, y = 1 is still owned by the lowest cell that touches it, the empty {0, 0, 0}, whose
  // quarter at it is high in x and in y: quarter 3, bit 3; the next cell {1, 0, 0} owns none of the 4 of its XY edges
  // that the empty cell also touches.
  const std::vector<RatePointReference> centre_edge =
      FindPoints(points, ToCell(0, 0, 0, 0), RatePointKind::kEdgeShear, Axis::kX, Axis::kY);
  EXPECT_TRUE(std::ranges::any_of(centre_edge, [](const RatePointReference& point) {
    return point.quarters == 0b1000;
  }));
  const std::vector<RatePointReference> next_cell_edge =
      FindPoints(points, ToCell(0, 1, 0, 0), RatePointKind::kEdgeShear, Axis::kX, Axis::kY);
  EXPECT_FALSE(std::ranges::any_of(next_cell_edge, [](const RatePointReference& point) {
    return point.quarters == 0b0100;
  }));
  // The rule that gives the edge to the lowest cell that holds liquid at it makes {1, 0, 0} its owner, with quarter 2.
  const std::vector<RatePointReference> wrong_owner_points =
      BuildRatePointSetsReference(scene->Geometry(), {.edge_owned_by_lowest_wet_cell = true});
  const std::vector<RatePointReference> wrong_owner_edge =
      FindPoints(wrong_owner_points, ToCell(0, 1, 0, 0), RatePointKind::kEdgeShear, Axis::kX, Axis::kY);
  EXPECT_TRUE(std::ranges::any_of(wrong_owner_edge, [](const RatePointReference& point) {
    return point.quarters == 0b0100;
  }));
  // Every edge of the empty cell that other cells share is still read; an edge that only it touches is not.
  EXPECT_EQ(ComputeKindCount(points, RatePointKind::kEdgeShear), 54U - 3U);
  // The rule that makes a stretch point for every cell lists it.
  const std::vector<RatePointReference> wrong_points =
      BuildRatePointSetsReference(scene->Geometry(), {.stretch_for_empty_cells = true});
  EXPECT_EQ(ComputeKindCount(wrong_points, RatePointKind::kStretch), 24U);
}

// The solid crosses cell {1, 1, 1}: its open volume is half the cell's. The 12 edges of that cell give fitted points
// to every cell that touches them (the cell: 3 points of all 4 quarters; its 3 face neighbours: 2 points of 2
// quarters each; its 3 edge neighbours: 1 point of 1 quarter), and the other 54 - 12 = 42 edges stay edge points.
TEST(BuildRatePointSetsReference, CrossedCell_GivesFittedPointsAtItsEdges) {
  const std::unique_ptr<HandScene> scene = BuildBox(2);
  ASSERT_NE(scene, nullptr);
  scene->SetOpenVolumeShare(ToCell(0, 1, 1, 1), 0.5);
  EXPECT_TRUE(ComputeIsCellCrossedBySolid(scene->Geometry(), ToCell(0, 1, 1, 1)));
  EXPECT_FALSE(ComputeIsCellCrossedBySolid(scene->Geometry(), ToCell(0, 0, 0, 0)));
  const std::vector<RatePointReference> points = BuildRatePointSetsReference(scene->Geometry());
  EXPECT_EQ(ComputeKindCount(points, RatePointKind::kStretch), 24U);
  EXPECT_EQ(ComputeKindCount(points, RatePointKind::kEdgeShear), 42U);
  EXPECT_EQ(ComputeKindCount(points, RatePointKind::kFittedShear), 12U);
  const std::vector<RatePointReference> crossed_fit =
      FindPoints(points, ToCell(0, 1, 1, 1), RatePointKind::kFittedShear, Axis::kY, Axis::kZ);
  ASSERT_EQ(crossed_fit.size(), 1U);
  EXPECT_EQ(crossed_fit[0].quarters, 15);
  // Cell {0, 1, 1} touches the crossed cell across x = 1: its quarters high in x, at z = 1 and z = 2 (low and high in
  // z), bits 1 and 3, in the pairs XY and XZ; the pair YZ is at x in [0, 1), which the crossed cell does not touch.
  const std::vector<RatePointReference> face_neighbour_fit =
      FindPoints(points, ToCell(0, 0, 1, 1), RatePointKind::kFittedShear, Axis::kX, Axis::kZ);
  ASSERT_EQ(face_neighbour_fit.size(), 1U);
  EXPECT_EQ(face_neighbour_fit[0].quarters, 0b1010);
  EXPECT_TRUE(FindPoints(points, ToCell(0, 0, 1, 1), RatePointKind::kFittedShear, Axis::kY, Axis::kZ).empty());
  EXPECT_TRUE(FindPoints(points, ToCell(0, 0, 0, 0), RatePointKind::kFittedShear, Axis::kX, Axis::kY).empty());
  // The rule that keeps edge points beside a crossed cell lists every edge as an edge point.
  const std::vector<RatePointReference> wrong_points =
      BuildRatePointSetsReference(scene->Geometry(), {.edge_beside_crossed_cell = true});
  EXPECT_EQ(ComputeKindCount(wrong_points, RatePointKind::kEdgeShear), 54U);
  EXPECT_EQ(ComputeKindCount(wrong_points, RatePointKind::kFittedShear), 0U);
}

// A solid plane on a cell face plane (within the tolerance) crosses no cell; a share beyond the tolerance does.
TEST(ComputeIsCellCrossedBySolid, VolumeShare_IsTestedAgainstTheTolerance) {
  const std::unique_ptr<HandScene> scene = BuildBox(2);
  ASSERT_NE(scene, nullptr);
  const grid::CellId cell = ToCell(0, 0, 0, 0);
  scene->SetOpenVolumeShare(cell, 0.5 * kSolidPlaneTolerance);
  EXPECT_FALSE(ComputeIsCellCrossedBySolid(scene->Geometry(), cell));
  scene->SetOpenVolumeShare(cell, 2.0 * kSolidPlaneTolerance);
  EXPECT_TRUE(ComputeIsCellCrossedBySolid(scene->Geometry(), cell));
  scene->SetOpenVolumeShare(cell, 1.0 - (2.0 * kSolidPlaneTolerance));
  EXPECT_TRUE(ComputeIsCellCrossedBySolid(scene->Geometry(), cell));
  scene->SetOpenVolumeShare(cell, 1.0 - (0.5 * kSolidPlaneTolerance));
  EXPECT_FALSE(ComputeIsCellCrossedBySolid(scene->Geometry(), cell));
  scene->SetOpenVolumeShare(cell, 1.0);
  EXPECT_FALSE(ComputeIsCellCrossedBySolid(scene->Geometry(), cell));
}

// One open face piece area share of a half crosses the cell, though its volume is whole, and the cell across the face.
TEST(ComputeIsCellCrossedBySolid, HalfOpenFacePiece_CrossesBothCellsOfIt) {
  const std::unique_ptr<HandScene> scene = BuildBox(2);
  ASSERT_NE(scene, nullptr);
  const grid::CellId cell = ToCell(0, 0, 0, 0);
  // A face piece of the cell, the one on its high x side, is half open.
  for (const grid::GeometricFacePiece& piece : scene->checker.FacePieces()) {
    const bool is_high_x_side =
        piece.axis == Axis::kX && piece.cell_low.has_value() && piece.cell_low->value == cell.value;
    if (is_high_x_side) {
      scene->face_pieces[grid::FindFacePlace(scene->tables, piece.id).value].open_area = 0.5 * piece.area;
    }
  }
  EXPECT_TRUE(ComputeIsCellCrossedBySolid(scene->Geometry(), cell));
  // The neighbour across that face piece has it as a side too.
  EXPECT_TRUE(ComputeIsCellCrossedBySolid(scene->Geometry(), ToCell(0, 1, 0, 0)));
  EXPECT_FALSE(ComputeIsCellCrossedBySolid(scene->Geometry(), ToCell(0, 0, 1, 0)));
}

// A solid on the face plane between cell {0, 0, 0} and cell {1, 0, 0}: the open area of the pieces of that face is 0
// and every open volume share is 1. Neither cell is crossed, so all 54 edges stay edge points and none is fitted.
TEST(BuildRatePointSetsReference, SolidOnFacePlane_CrossesNoCellKeepsEdgePoints) {
  const std::unique_ptr<HandScene> scene = BuildBox(2);
  ASSERT_NE(scene, nullptr);
  const grid::CellId low_cell = ToCell(0, 0, 0, 0);
  for (const grid::GeometricFacePiece& piece : scene->checker.FacePieces()) {
    const bool is_high_x_side =
        piece.axis == Axis::kX && piece.cell_low.has_value() && piece.cell_low->value == low_cell.value;
    if (is_high_x_side) {
      scene->face_pieces[grid::FindFacePlace(scene->tables, piece.id).value].open_area = 0.0;
    }
  }
  EXPECT_FALSE(ComputeIsCellCrossedBySolid(scene->Geometry(), low_cell));
  EXPECT_FALSE(ComputeIsCellCrossedBySolid(scene->Geometry(), ToCell(0, 1, 0, 0)));
  const std::vector<RatePointReference> points = BuildRatePointSetsReference(scene->Geometry());
  EXPECT_EQ(ComputeKindCount(points, RatePointKind::kEdgeShear), 54U);
  EXPECT_EQ(ComputeKindCount(points, RatePointKind::kFittedShear), 0U);
}

// A cell that is all solid (open volume 0, every face piece closed) is not crossed, and nor is its neighbour.
TEST(BuildRatePointSetsReference, FullySolidCell_IsNotCrossed) {
  const std::unique_ptr<HandScene> scene = BuildBox(2);
  ASSERT_NE(scene, nullptr);
  const grid::CellId solid_cell = ToCell(0, 1, 1, 1);
  scene->SetOpenVolumeShare(solid_cell, 0.0);
  scene->CloseFacePieces(solid_cell);
  EXPECT_FALSE(ComputeIsCellCrossedBySolid(scene->Geometry(), solid_cell));
  EXPECT_FALSE(ComputeIsCellCrossedBySolid(scene->Geometry(), ToCell(0, 0, 1, 1)));
  const std::vector<RatePointReference> points = BuildRatePointSetsReference(scene->Geometry());
  EXPECT_EQ(ComputeKindCount(points, RatePointKind::kEdgeShear), 54U);
  EXPECT_EQ(ComputeKindCount(points, RatePointKind::kFittedShear), 0U);
}

// Cell {0, 0, 0} holds liquid of viscosity 0 beside liquid of viscosity 1. The 12 edges it touches have weight 0, so
// none of them is a rate point; its stretch points stay (the design gives one per cell that holds liquid).
TEST(BuildRatePointSetsReference, LiquidOfZeroViscosity_HasNoShearPointButKeepsItsStretchPoints) {
  const std::unique_ptr<HandScene> scene = BuildBox(2);
  ASSERT_NE(scene, nullptr);
  scene->SetViscosity(ToCell(0, 0, 0, 0), 0.0);
  const std::vector<RatePointReference> points = BuildRatePointSetsReference(scene->Geometry());
  EXPECT_EQ(ComputeKindCount(points, RatePointKind::kStretch), 24U);
  EXPECT_EQ(ComputeKindCount(points, RatePointKind::kEdgeShear), 54U - 12U);
  EXPECT_EQ(ComputeKindCount(points, RatePointKind::kFittedShear), 0U);
  const std::vector<RatePointReference> wrong_points =
      BuildRatePointSetsReference(scene->Geometry(), {.point_of_zero_weight = true});
  EXPECT_EQ(ComputeKindCount(wrong_points, RatePointKind::kEdgeShear), 54U);
}

// Cells of two size levels: the middle big cell is split. A big cell beside the small cells reads the edges on the
// split side as fitted points and the edges on its far side as edge points; a small cell reads its edge inside the
// split block as an edge point and the edges toward the big cells as fitted points.
TEST(BuildRatePointSetsReference, SizeChange_GivesFittedPointsAtTheChange) {
  const std::unique_ptr<HandScene> scene = BuildTwoSizeLevelScene();
  ASSERT_NE(scene, nullptr);
  const std::vector<RatePointReference> points = BuildRatePointSetsReference(scene->Geometry());
  // Big cell {0, 1, 1}: its high x edges (x = 1) meet the small cells at x in [1, 1.5): quarters 1 and 3 of the pairs
  // XY and XZ are fitted; every other edge of it is among big cells (a grid edge side holds nothing).
  const grid::CellId big_cell = ToCell(0, 0, 1, 1);
  const std::vector<RatePointReference> big_xz =
      FindPoints(points, big_cell, RatePointKind::kFittedShear, Axis::kX, Axis::kZ);
  ASSERT_EQ(big_xz.size(), 1U);
  EXPECT_EQ(big_xz[0].quarters, 0b1010);
  const std::vector<RatePointReference> big_xy =
      FindPoints(points, big_cell, RatePointKind::kFittedShear, Axis::kX, Axis::kY);
  ASSERT_EQ(big_xy.size(), 1U);
  EXPECT_EQ(big_xy[0].quarters, 0b1010);
  EXPECT_TRUE(FindPoints(points, big_cell, RatePointKind::kFittedShear, Axis::kY, Axis::kZ).empty());
  // Small cell {2, 2, 2} ([1, 1.5)^3): its quarter high in x and y is inside the split block (an edge point, owned
  // by it since it is the lowest of the 4), the other three quarters meet a big cell (fitted).
  const grid::CellId small_cell = ToCell(1, 2, 2, 2);
  const std::vector<RatePointReference> small_edge =
      FindPoints(points, small_cell, RatePointKind::kEdgeShear, Axis::kX, Axis::kY);
  ASSERT_EQ(small_edge.size(), 1U);
  EXPECT_EQ(small_edge[0].quarters, 0b1000);
  const std::vector<RatePointReference> small_fit =
      FindPoints(points, small_cell, RatePointKind::kFittedShear, Axis::kX, Axis::kY);
  ASSERT_EQ(small_fit.size(), 1U);
  EXPECT_EQ(small_fit[0].quarters, 0b0111);
  // The rule that keeps edge points across a size change lists the quarters of the small cell as edge points.
  const std::vector<RatePointReference> wrong_points =
      BuildRatePointSetsReference(scene->Geometry(), {.edge_across_size_change = true});
  EXPECT_GT(
      ComputeKindCount(wrong_points, RatePointKind::kEdgeShear),
      ComputeKindCount(points, RatePointKind::kEdgeShear)
  );
  EXPECT_EQ(ComputeKindCount(wrong_points, RatePointKind::kFittedShear), 0U);
}

// The reference is sorted by cell id, kind, first axis, second axis and quarters, whatever order the list of cells is
// in.
TEST(BuildRatePointSetsReference, Result_IsSortedByCellKindAxesAndQuarters) {
  const std::unique_ptr<HandScene> scene = BuildTwoSizeLevelScene();
  ASSERT_NE(scene, nullptr);
  const std::vector<RatePointReference> points = BuildRatePointSetsReference(scene->Geometry());
  ASSERT_GT(points.size(), 1U);
  for (std::size_t index = 1; index < points.size(); ++index) {
    const RatePointReference& before = points[index - 1];
    const RatePointReference& after = points[index];
    const auto key = [](const RatePointReference& point) {
      return std::make_tuple(
          point.cell.value,
          static_cast<int>(point.kind),
          static_cast<int>(point.first_axis),
          static_cast<int>(point.second_axis),
          static_cast<int>(point.quarters)
      );
    };
    EXPECT_LT(key(before), key(after)) << "entry " << index;
  }
}

TEST(FindRatePointSetDifference, EqualSets_GiveNoDifference_AndEachDifferenceIsNamed) {
  const std::unique_ptr<HandScene> scene = BuildBox(2);
  ASSERT_NE(scene, nullptr);
  const std::vector<RatePointReference> reference = BuildRatePointSetsReference(scene->Geometry());
  ASSERT_GT(reference.size(), 2U);
  EXPECT_FALSE(FindRatePointSetDifference(reference, reference).has_value());
  std::vector<RatePointReference> shuffled = reference;
  std::ranges::reverse(shuffled);
  EXPECT_FALSE(FindRatePointSetDifference(shuffled, reference).has_value());
  std::vector<RatePointReference> missing = reference;
  missing.pop_back();
  const std::optional<std::string> missing_difference = FindRatePointSetDifference(missing, reference);
  ASSERT_TRUE(missing_difference.has_value());
  EXPECT_TRUE(missing_difference->contains("only in the reference"));
  EXPECT_FALSE(missing_difference->contains("only in the list"));
  std::vector<RatePointReference> extra = reference;
  extra.push_back({.kind = RatePointKind::kFittedShear, .cell = ToCell(0, 0, 0, 0), .quarters = 1});
  const std::optional<std::string> extra_difference = FindRatePointSetDifference(extra, reference);
  ASSERT_TRUE(extra_difference.has_value());
  EXPECT_TRUE(extra_difference->contains("only in the list: kFittedShear"));
  EXPECT_FALSE(extra_difference->contains("only in the reference"));
}

}  // namespace
}  // namespace fluidity::viscosity
