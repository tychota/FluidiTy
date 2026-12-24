// Functional test of the fitted shear points of the channel across a size change: their weights, from the scene's
// numbers. The scene is ShearChannelSettings with SceneLayout::kSizeChange: cells of 1/n m below z 0.5 and 2/n m above,
// every cell of 1 Pa s (ratio 1), the change on a cell plane of both sizes.
//
// The edges between two cells beside the change meet cells of two sizes, so each such cell builds a fitted point for
// the axis pairs XZ and YZ, from the quarters of the cell on the change (the two on the side of the change). Those
// quarters hold half the cell's volume, so the weight 4 x viscosity x the joined volume is 2 x viscosity x w^3 for a
// cell of width w, whichever size the cell is. The other cells of the channel build edge points only, and no cell
// builds a fitted point for the pair XY: the cells around an XY edge lie in one layer.

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <iostream>
#include <memory>

#include "fluidity/base/axis.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/viscosity/deformation_rate.h"
#include "fluidity/viscosity/rate_points.h"
#include "fluidity/viscosity/testing/rate_point_fixture.h"
#include "fluidity/viscosity/testing/viscosity_scenes.h"

namespace fluidity::viscosity {
namespace {

// NOLINTBEGIN(readability-function-cognitive-complexity): a test expands one branch for each EXPECT_ macro.

constexpr double kChangeHeight = 0.5;  // m, where the size change lies.

// The weight of every fitted point of the channel n `cells_across` is 2 x 1 Pa s x w^3 of its own cell, to 1e-12
// relative, and the points are those of the cells beside the change: a cell whose centre is half its width from z 0.5,
// in the pairs XZ and YZ. Counted: the 4 x 4 small cells below the change and the 2 x 2 big cells above it, 2 pairs
// each.
TEST(SizeChange, FittedPointsBesideTheChange_WeightIsTwoViscosityTimesCellVolume) {
  for (const int cells_across : {16, 32}) {
    SCOPED_TRACE(cells_across);
    const std::unique_ptr<testing::RatePointFixture> fixture = testing::BuildRatePointFixture(
        testing::ShearChannelSettings{
            .layout = testing::SceneLayout::kSizeChange,
            .n = cells_across,
            .top_speed = 1.0,
        }
    );
    ASSERT_NE(fixture, nullptr);
    ASSERT_TRUE(BuildRatePoints(fixture->inputs(), fixture->buffers()).has_value());
    const grid::GridTables tables = fixture->staggered_grid().tables(RunOn::kCpu);
    const RatePointsSnapshot snapshot = ReadRatePoints(fixture->buffers());
    int fitted_count = 0;
    for (const DeformationRatePoint& point : snapshot.points) {
      if (point.kind != RatePointKind::kFittedShear) {
        continue;
      }
      ++fitted_count;
      const grid::CellPlaceIndex place = grid::FindCellPlace(tables, point.cell);
      const double cell_width =
          grid::ComputeCellWidth(tables.frame, grid::ToSizeLevel(tables, grid::ToCellBlockIndex(place)));
      const double expected_weight = 2.0 * 1.0 * cell_width * cell_width * cell_width;
      EXPECT_NEAR(point.point_weight, expected_weight, 1e-12 * expected_weight);
      EXPECT_NEAR(std::abs(grid::ComputeCellCenter(tables, place).z - kChangeHeight), 0.5 * cell_width, 1e-12);
      EXPECT_EQ(point.second_axis, Axis::kZ);
    }
    const int small_cells_beside_change = 4 * 4;
    const int big_cells_beside_change = 2 * 2;
    std::cout << "  n " << cells_across << ": " << fitted_count << " fitted points\n";
    EXPECT_EQ(fitted_count, 2 * (small_cells_beside_change + big_cells_beside_change));
  }
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::viscosity
