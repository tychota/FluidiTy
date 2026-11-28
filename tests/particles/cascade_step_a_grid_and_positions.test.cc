#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <tuple>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/find_cell_at.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/particles/testing/particles_support.h"

// The grid of step 0 of the cascade is the largest test grid: 144 blocks and about 5,000 active cells. Building it
// takes longer than the 50 ms of a unit test in a debug build, so its checks are one functional test that builds it
// once.

namespace fluidity::particles {
namespace {

constexpr grid::GridVersion kVersion{.value = 1};

struct FoundCell {
  bool is_found;
  int cell_size_level;
  grid::CellCoord cell_coord;
};

FoundCell FindCell(const grid::GridTables& tables, Vec3 position) {
  const grid::CellPlaceIndex place = grid::FindCellAt(tables, position);
  if (place.value == grid::kNoIndex) {
    return {.is_found = false, .cell_size_level = -1, .cell_coord = {}};
  }
  const grid::CellId cell = grid::ToCellId(tables, place);
  return {
      .is_found = true,
      .cell_size_level = static_cast<int>(grid::ToSizeLevel(cell)),
      .cell_coord = grid::ToCellCoord(cell),
  };
}

void CheckIsInCell(const grid::GridTables& tables, Vec3 position, int cell_size_level, grid::CellCoord cell_coord) {
  const FoundCell found = FindCell(tables, position);
  ASSERT_TRUE(found.is_found) << position.x << " " << position.y << " " << position.z;
  EXPECT_EQ(found.cell_size_level, cell_size_level) << position.x << " " << position.y << " " << position.z;
  EXPECT_EQ(found.cell_coord.x, cell_coord.x) << position.x << " " << position.y << " " << position.z;
  EXPECT_EQ(found.cell_coord.y, cell_coord.y) << position.x << " " << position.y << " " << position.z;
  EXPECT_EQ(found.cell_coord.z, cell_coord.z) << position.x << " " << position.y << " " << position.z;
}

// The key of a block in the fixed order: its low corner in widths of the smallest cell as z, y, x, then its size level.
std::tuple<std::int64_t, std::int64_t, std::int64_t, int>
ToBlockOrderKey(const grid::GridTables& tables, std::uint32_t block) {
  const grid::CellId id{.value = tables.block_ids[block].value};
  const int size_level = static_cast<int>(grid::ToSizeLevel(id));
  const grid::CellCoord coord = grid::ToCellCoord(id);
  std::int64_t scale = 4;
  for (int halving = size_level; halving < kTestSizeLevelCount - 1; ++halving) {
    scale *= 2;
  }
  return {coord.z * scale, coord.y * scale, coord.x * scale, size_level};
}

// The point one std::nextafter step below `point` on the axis (0 x, 1 y, 2 z); the other axes are unchanged.
Vec3 ComputeStepBelowOnAxis(Vec3 point, std::size_t axis) {
  constexpr double kLowest = -std::numeric_limits<double>::infinity();
  Vec3 stepped = point;
  if (axis == 0) {
    stepped.x = std::nextafter(point.x, kLowest);
  } else if (axis == 1) {
    stepped.y = std::nextafter(point.y, kLowest);
  } else {
    stepped.z = std::nextafter(point.z, kLowest);
  }
  return stepped;
}

// Checks the 10 positions of the cell with low corner `low_corner` and width `cell_width` that start at
// `positions[first]`: the corner; then for x, y and z in turn the low side's centre, the corner stepped below on that
// axis only, and the side centre stepped below on that axis only. Each is compared bit for bit.
void CheckGroupOfTen(const std::vector<Vec3>& positions, std::size_t first, Vec3 low_corner, double cell_width) {
  const double half_width = cell_width / 2;
  const std::array<Vec3, 3> side_centres = {
      Vec3{.x = low_corner.x, .y = low_corner.y + half_width, .z = low_corner.z + half_width},
      Vec3{.x = low_corner.x + half_width, .y = low_corner.y, .z = low_corner.z + half_width},
      Vec3{.x = low_corner.x + half_width, .y = low_corner.y + half_width, .z = low_corner.z},
  };
  const auto check_position = [&positions](std::size_t index, Vec3 expected) {
    EXPECT_EQ(positions[index].x, expected.x) << index;
    EXPECT_EQ(positions[index].y, expected.y) << index;
    EXPECT_EQ(positions[index].z, expected.z) << index;
  };
  check_position(first, low_corner);
  for (std::size_t axis = 0; axis < 3; ++axis) {
    const std::size_t at = first + (3 * axis) + 1;
    check_position(at, side_centres[axis]);
    check_position(at + 1, ComputeStepBelowOnAxis(low_corner, axis));
    check_position(at + 2, ComputeStepBelowOnAxis(side_centres[axis], axis));
  }
}

void CheckBlockCountsAndOrder(const grid::GridTables& tables) {
  EXPECT_EQ(tables.block_count, 144U);
  EXPECT_EQ(tables.block_count, kTestGridCellBlocks);
  std::array<std::uint32_t, 3> block_count_per_size_level{};
  for (std::uint32_t block = 0; block < tables.block_count; ++block) {
    ++block_count_per_size_level[static_cast<std::size_t>(grid::ToSizeLevel(tables, grid::CellBlockIndex{block}))];
  }
  EXPECT_EQ(block_count_per_size_level, (std::array<std::uint32_t, 3>{16, 64, 64}));
  for (std::uint32_t block = 1; block < tables.block_count; ++block) {
    EXPECT_LT(ToBlockOrderKey(tables, block - 1), ToBlockOrderKey(tables, block)) << "block " << block;
  }
}

// The side and step positions: the cells {16,12,12} and {8,12,12} of size level 2, 0.25 m wide, with low corners
// {4,3,3} and {2,3,3}. Below the x side of {8,12,12} is the size-level-1 cell {3,6,6}.
void CheckSidePositions(const grid::TestGrid& built, const grid::GridTables& tables) {
  const std::vector<Vec3> positions = BuildSideAndStepPositions(built);
  ASSERT_EQ(positions.size(), 20U);
  CheckGroupOfTen(positions, 0, {.x = 4, .y = 3, .z = 3}, 0.25);
  CheckGroupOfTen(positions, 10, {.x = 2, .y = 3, .z = 3}, 0.25);
  CheckIsInCell(tables, positions[0], 2, {.x = 16, .y = 12, .z = 12});
  CheckIsInCell(tables, positions[10], 2, {.x = 8, .y = 12, .z = 12});
  CheckIsInCell(tables, positions[13], 1, {.x = 3, .y = 6, .z = 6});
}

TEST(CascadeStepA, GridAndSidePositions) {
  const auto built = BuildCascadeGrid(0, kVersion, RunOn::kCpu);
  ASSERT_TRUE(built.has_value());
  const grid::GridTables tables = built->grid.tables(RunOn::kCpu);
  CheckBlockCountsAndOrder(tables);
  // 1024 - 216 big cells, 216 x 8 - 64 x 8 cells of size level 1, 64 x 64 cells of size level 2.
  EXPECT_EQ(built->grid.counts().active_cells_per_size_level[0], 808U);
  EXPECT_EQ(built->grid.counts().active_cells_per_size_level[1], 1216U);
  EXPECT_EQ(built->grid.counts().active_cells_per_size_level[2], 4096U);
  CheckIsInCell(tables, {.x = 0.5, .y = 3.5, .z = 3.5}, 0, {.x = 0, .y = 3, .z = 3});
  CheckIsInCell(tables, {.x = 1.25, .y = 3.25, .z = 3.25}, 1, {.x = 2, .y = 6, .z = 6});
  CheckIsInCell(tables, {.x = 2.125, .y = 3.125, .z = 3.125}, 2, {.x = 8, .y = 12, .z = 12});
  CheckIsInCell(tables, {.x = 6.25, .y = 3.25, .z = 3.25}, 1, {.x = 12, .y = 6, .z = 6});
  CheckSidePositions(*built, tables);
}

}  // namespace
}  // namespace fluidity::particles
