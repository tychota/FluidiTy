#include "fluidity/pressure/testing/corner_places_reference.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/cell_block_range.h"
#include "fluidity/grid/cell_corners.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_piece.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_piece_support.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

constexpr double kPlaneHeight = 0.23;  // m, world: the plane z = 0.23.
constexpr double kUnwritten = 1.0e30;  // Distance in m that no function of the tests gives: a place nobody wrote.
constexpr std::size_t kPlacesPerBlock = grid::kCornerPlacesPerBlock;

// The distance to the plane z = 0.23, in m: positive above it, negative below it.
double ComputeDistanceToPlane(Vec3 position) {
  return position.z - kPlaneHeight;
}

// 4 x 4 x 4 big cells of 0.2 m from the origin, whose centre cell {1,1,1}, with centre 0.3 m, is split in 8 cells of
// 0.1 m. Block 0 is the size-level-0 block of 63 big cells and block 1 the size-level-1 block of the 8 small cells,
// covering [0, 0.4]^3 m.
std::expected<grid::TestGrid, grid::GridFailure> BuildSplitCenterGrid() {
  const contact::DomainBox split_box = {
      .low_corner = {.x = 0.2, .y = 0.2, .z = 0.2},
      .high_corner = {.x = 0.4, .y = 0.4, .z = 0.4},
  };
  return BuildTwoLevelGrid(RunOn::kCpu, {.x = 0.0, .y = 0.0, .z = 0.0}, 0.1, {.x = 4, .y = 4, .z = 4}, split_box);
}

// A piece with the memory it lives in, declared first so that it is destroyed last. Never moved, so the piece keeps
// its buffers where they were built.
struct HeldPiece {
  HeldPiece() = default;
  HeldPiece(const HeldPiece&) = delete;
  HeldPiece& operator=(const HeldPiece&) = delete;
  HeldPiece(HeldPiece&&) = delete;
  HeldPiece& operator=(HeldPiece&&) = delete;
  ~HeldPiece() = default;

  std::optional<grid::PieceBuffersRoom> room;
  std::optional<grid::GridPiece> piece;
  grid::RangeWithBorder range_with_border{};
};

// The piece of `range` with its border, or one with no piece when a step failed (the calling test fails then).
std::unique_ptr<HeldPiece> BuildHeldPiece(const grid::StaggeredGrid& whole, grid::CellBlockRange range) {
  auto held = std::make_unique<HeldPiece>();
  const std::expected<grid::RangeWithBorder, grid::GridFailure> range_with_border =
      grid::BuildRangeWithBorder(whole, range);
  EXPECT_TRUE(range_with_border.has_value());
  if (!range_with_border.has_value()) {
    return held;
  }
  held->range_with_border = *range_with_border;
  std::optional<grid::PieceBuffersRoom> room = grid::BuildPieceBuffersRoom(whole.counts().cell_blocks);
  EXPECT_TRUE(room.has_value());
  if (!room.has_value()) {
    return held;
  }
  held->room.emplace(std::move(*room));
  std::expected<grid::GridPiece, grid::GridFailure> built =
      grid::BuildGridPiece(whole, range, held->range_with_border.border_blocks, held->room->buffers);
  EXPECT_TRUE(built.has_value());
  if (built.has_value()) {
    held->piece.emplace(std::move(*built));
  }
  return held;
}

// The right rule, as the design states it: every lattice place of every block of the piece, range and border.
std::vector<double> BuildFillOfEveryPlace(const grid::GridPiece& piece) {
  return BuildExpectedCornerValues(piece.grid(), ComputeDistanceToPlane);
}

// A wrong rule: the places the cells of the range name. A cell writes the places FindCornerPlaces gives it that are
// kept in a block of the range.
std::vector<double> BuildFillOfCellsOfRangeOnly(const grid::GridPiece& piece) {
  const grid::GridTables tables = piece.grid().tables(RunOn::kCpu);
  const grid::CellBlockRange range = piece.range();
  std::vector<double> actual(std::size_t{tables.block_count} * kPlacesPerBlock, kUnwritten);
  const std::uint32_t first_cell_place = range.first_block * grid::kCellPlacesPerBlock;
  const std::uint32_t end_cell_place = (range.first_block + range.block_count) * grid::kCellPlacesPerBlock;
  for (std::uint32_t cell_place = first_cell_place; cell_place < end_cell_place; ++cell_place) {
    if (tables.cell_states[cell_place] != grid::CellState::kActive) {
      continue;
    }
    const grid::CellCorners corners = grid::FindCornerPlaces(tables, grid::CellPlaceIndex{cell_place});
    for (const grid::CornerPlaceIndex corner : corners.corners) {
      const bool is_kept_in_range = grid::ToCellBlockIndex(corner).value >= range.first_block
          && grid::ToCellBlockIndex(corner).value < range.first_block + range.block_count;
      if (is_kept_in_range) {
        actual[corner.value] = ComputeDistanceToPlane(grid::ComputeCornerPosition(tables, corner));
      }
    }
  }
  return actual;
}

// A wrong rule: every lattice place of the blocks of the range's own size level, and no other block.
std::vector<double> BuildFillOfSameSizeLevelOnly(const grid::GridPiece& piece) {
  const grid::GridTables tables = piece.grid().tables(RunOn::kCpu);
  const grid::SizeLevel range_size_level = grid::ToSizeLevel(tables, {.value = piece.range().first_block});
  std::vector<double> actual(std::size_t{tables.block_count} * kPlacesPerBlock, kUnwritten);
  for (std::uint32_t block = 0; block < tables.block_count; ++block) {
    if (grid::ToSizeLevel(tables, {.value = block}) != range_size_level) {
      continue;
    }
    for (std::size_t place_in_block = 0; place_in_block < kPlacesPerBlock; ++place_in_block) {
      const std::size_t place = (std::size_t{block} * kPlacesPerBlock) + place_in_block;
      const grid::CornerPlaceIndex corner{static_cast<std::uint32_t>(place)};
      actual[place] = ComputeDistanceToPlane(grid::ComputeCornerPosition(tables, corner));
    }
  }
  return actual;
}

bool ComputeIsSameBits(double first, double second) {
  return std::bit_cast<std::uint64_t>(first) == std::bit_cast<std::uint64_t>(second);
}

TEST(BuildExpectedCornerValues, EveryPlaceOfEveryBlock_IsTheFunctionAtItsPosition) {
  const std::expected<grid::TestGrid, grid::GridFailure> built = BuildSplitCenterGrid();
  ASSERT_TRUE(built.has_value());
  const grid::StaggeredGrid& whole = built->grid;
  ASSERT_EQ(whole.counts().cell_blocks, 2U);
  const std::vector<double> expected = BuildExpectedCornerValues(whole, ComputeDistanceToPlane);
  ASSERT_EQ(expected.size(), 250U);
  // The corner {0, 0, 0} m is place 0 of block 0 and place 125 of block 1: -0.23 m at both, though no cell of block 1
  // touches it.
  EXPECT_TRUE(ComputeIsSameBits(expected[0], -kPlaneHeight));
  EXPECT_TRUE(ComputeIsSameBits(expected[125], -kPlaneHeight));
  // Lattice point (2, 2, 4) of block 1 is {0.2, 0.2, 0.4} m: 0.17 m above the plane, to the bit of the sum.
  const std::size_t place_of_point = 125 + (4 * 5 + 2) * 5 + 2;
  EXPECT_TRUE(ComputeIsSameBits(expected[place_of_point], 0.4 - kPlaneHeight));
}

// Whether the corners of the cell at `cell` include `corner`.
bool ComputeDoesCellHaveCorner(
    const grid::GridTables& tables,
    grid::CellPlaceIndex cell,
    grid::CornerPlaceIndex corner
) {
  const grid::CellCorners corners = grid::FindCornerPlaces(tables, cell);
  return std::ranges::any_of(corners.corners, [corner](grid::CornerPlaceIndex entry) {
    return entry.value == corner.value;
  });
}

// The active cells of cell block `block` that have `corner` among their corners.
int ComputeCountOfActiveCellsWithCorner(
    const grid::GridTables& tables,
    grid::CellBlockIndex block,
    grid::CornerPlaceIndex corner
) {
  int count = 0;
  for (std::uint32_t place_in_block = 0; place_in_block < grid::kCellPlacesPerBlock; ++place_in_block) {
    const grid::CellPlaceIndex cell{(block.value * grid::kCellPlacesPerBlock) + place_in_block};
    const bool is_active = tables.cell_states[cell.value] == grid::CellState::kActive;
    count += is_active && ComputeDoesCellHaveCorner(tables, cell, corner) ? 1 : 0;
  }
  return count;
}

TEST(BuildSplitCenterGrid, CornerOfBigCellKeptInBorderBlock_HoldsNoCellOfThatBlock) {
  const std::expected<grid::TestGrid, grid::GridFailure> built = BuildSplitCenterGrid();
  ASSERT_TRUE(built.has_value());
  const grid::GridTables tables = built->grid.tables(RunOn::kCpu);
  // Cell place 0 is the big cell {0,0,0} of block 0. Its corner at {0, 0, 0} m is kept in block 1, place 125.
  ASSERT_EQ(tables.cell_states[0], grid::CellState::kActive);
  EXPECT_TRUE(ComputeDoesCellHaveCorner(tables, grid::CellPlaceIndex{0}, grid::CornerPlaceIndex{125}));
  // No active cell of block 1 has that corner: the split cell is its 8 small cells at 0.2 to 0.4 m.
  EXPECT_EQ(ComputeCountOfActiveCellsWithCorner(tables, grid::CellBlockIndex{1}, grid::CornerPlaceIndex{125}), 0);
}

TEST(FindFirstCornerDifference, FillOfEveryPlaceOfRangeOfBigBlock_AgreesWithTheWholeGrid) {
  const std::expected<grid::TestGrid, grid::GridFailure> built = BuildSplitCenterGrid();
  ASSERT_TRUE(built.has_value());
  const grid::StaggeredGrid& whole = built->grid;
  const std::vector<double> expected = BuildExpectedCornerValues(whole, ComputeDistanceToPlane);
  const std::unique_ptr<HeldPiece> held = BuildHeldPiece(whole, {.first_block = 0, .block_count = 1});
  ASSERT_TRUE(held->piece.has_value());
  EXPECT_EQ(held->range_with_border.border_blocks.size(), 1U);
  const std::optional<std::string> difference =
      FindFirstCornerDifference(expected, BuildFillOfEveryPlace(*held->piece), *held->piece, whole);
  EXPECT_FALSE(difference.has_value()) << difference.value_or("");
}

TEST(FindFirstCornerDifference, FillOfEveryPlaceOfRangeOfSmallBlock_AgreesWithTheWholeGrid) {
  const std::expected<grid::TestGrid, grid::GridFailure> built = BuildSplitCenterGrid();
  ASSERT_TRUE(built.has_value());
  const grid::StaggeredGrid& whole = built->grid;
  const std::vector<double> expected = BuildExpectedCornerValues(whole, ComputeDistanceToPlane);
  const std::unique_ptr<HeldPiece> held = BuildHeldPiece(whole, {.first_block = 1, .block_count = 1});
  ASSERT_TRUE(held->piece.has_value());
  EXPECT_EQ(held->range_with_border.border_blocks.size(), 1U);
  const std::optional<std::string> difference =
      FindFirstCornerDifference(expected, BuildFillOfEveryPlace(*held->piece), *held->piece, whole);
  EXPECT_FALSE(difference.has_value()) << difference.value_or("");
}

TEST(FindFirstCornerDifference, FillOfEveryPlaceOfRangeOfTwoBlocks_AgreesWithTheWholeGrid) {
  const std::expected<grid::TestGrid, grid::GridFailure> built = BuildSplitCenterGrid();
  ASSERT_TRUE(built.has_value());
  const grid::StaggeredGrid& whole = built->grid;
  const std::vector<double> expected = BuildExpectedCornerValues(whole, ComputeDistanceToPlane);
  const std::unique_ptr<HeldPiece> held = BuildHeldPiece(whole, {.first_block = 0, .block_count = 2});
  ASSERT_TRUE(held->piece.has_value());
  EXPECT_TRUE(held->range_with_border.border_blocks.empty());
  const std::optional<std::string> difference =
      FindFirstCornerDifference(expected, BuildFillOfEveryPlace(*held->piece), *held->piece, whole);
  EXPECT_FALSE(difference.has_value()) << difference.value_or("");
}

TEST(FindFirstCornerDifference, CellsOfRangeOnly_MissesTheCornerKeptInTheBorderBlock) {
  const std::expected<grid::TestGrid, grid::GridFailure> built = BuildSplitCenterGrid();
  ASSERT_TRUE(built.has_value());
  const grid::StaggeredGrid& whole = built->grid;
  const std::vector<double> expected = BuildExpectedCornerValues(whole, ComputeDistanceToPlane);
  const std::unique_ptr<HeldPiece> held = BuildHeldPiece(whole, {.first_block = 0, .block_count = 1});
  ASSERT_TRUE(held->piece.has_value());
  const std::vector<double> actual = BuildFillOfCellsOfRangeOnly(*held->piece);
  // The corner {0, 0, 0} m of the big cell {0,0,0} is kept in block 1, the border block: this rule never writes it.
  EXPECT_TRUE(ComputeIsSameBits(actual[125], kUnwritten));
  const std::optional<std::string> difference = FindFirstCornerDifference(expected, actual, *held->piece, whole);
  ASSERT_TRUE(difference.has_value());
  // The first place that differs is place 0 of the range: its point is the one that the cell keeps in block 1.
  EXPECT_NE(difference->find("corner place 0 (block 0 of the piece"), std::string::npos) << *difference;
  EXPECT_NE(difference->find("expected -0.23"), std::string::npos) << *difference;
}

TEST(FindFirstCornerDifference, CellsOfRangeOnlyOfSmallBlock_DiffersFromTheWholeGrid) {
  const std::expected<grid::TestGrid, grid::GridFailure> built = BuildSplitCenterGrid();
  ASSERT_TRUE(built.has_value());
  const grid::StaggeredGrid& whole = built->grid;
  const std::vector<double> expected = BuildExpectedCornerValues(whole, ComputeDistanceToPlane);
  const std::unique_ptr<HeldPiece> held = BuildHeldPiece(whole, {.first_block = 1, .block_count = 1});
  ASSERT_TRUE(held->piece.has_value());
  const std::optional<std::string> difference =
      FindFirstCornerDifference(expected, BuildFillOfCellsOfRangeOnly(*held->piece), *held->piece, whole);
  EXPECT_TRUE(difference.has_value());
}

TEST(FindFirstCornerDifference, SameSizeLevelOnlyOfBigBlock_MissesTheBorderBlockOfAnotherSizeLevel) {
  const std::expected<grid::TestGrid, grid::GridFailure> built = BuildSplitCenterGrid();
  ASSERT_TRUE(built.has_value());
  const grid::StaggeredGrid& whole = built->grid;
  const std::vector<double> expected = BuildExpectedCornerValues(whole, ComputeDistanceToPlane);
  const std::unique_ptr<HeldPiece> held = BuildHeldPiece(whole, {.first_block = 0, .block_count = 1});
  ASSERT_TRUE(held->piece.has_value());
  const std::optional<std::string> difference =
      FindFirstCornerDifference(expected, BuildFillOfSameSizeLevelOnly(*held->piece), *held->piece, whole);
  ASSERT_TRUE(difference.has_value());
  EXPECT_NE(difference->find("corner place 125 (block 1 of the piece, block 1 of the whole grid"), std::string::npos)
      << *difference;
}

TEST(FindFirstCornerDifference, SameSizeLevelOnlyOfSmallBlock_MissesTheBorderBlockOfAnotherSizeLevel) {
  const std::expected<grid::TestGrid, grid::GridFailure> built = BuildSplitCenterGrid();
  ASSERT_TRUE(built.has_value());
  const grid::StaggeredGrid& whole = built->grid;
  const std::vector<double> expected = BuildExpectedCornerValues(whole, ComputeDistanceToPlane);
  const std::unique_ptr<HeldPiece> held = BuildHeldPiece(whole, {.first_block = 1, .block_count = 1});
  ASSERT_TRUE(held->piece.has_value());
  const std::optional<std::string> difference =
      FindFirstCornerDifference(expected, BuildFillOfSameSizeLevelOnly(*held->piece), *held->piece, whole);
  ASSERT_TRUE(difference.has_value());
  EXPECT_NE(difference->find("corner place 0 (block 0 of the piece, block 0 of the whole grid"), std::string::npos)
      << *difference;
}

TEST(FindFirstCornerDifference, OneWrongBitInTheBorder_IsNamedByPositionAndValues) {
  const std::expected<grid::TestGrid, grid::GridFailure> built = BuildSplitCenterGrid();
  ASSERT_TRUE(built.has_value());
  const grid::StaggeredGrid& whole = built->grid;
  const std::vector<double> expected = BuildExpectedCornerValues(whole, ComputeDistanceToPlane);
  const std::unique_ptr<HeldPiece> held = BuildHeldPiece(whole, {.first_block = 0, .block_count = 1});
  ASSERT_TRUE(held->piece.has_value());
  std::vector<double> actual = BuildFillOfEveryPlace(*held->piece);
  actual[125] = 0.0;
  const std::optional<std::string> difference = FindFirstCornerDifference(expected, actual, *held->piece, whole);
  ASSERT_TRUE(difference.has_value());
  EXPECT_NE(difference->find("lattice (0, 0, 0)"), std::string::npos) << *difference;
  EXPECT_NE(difference->find("at {0, 0, 0} m"), std::string::npos) << *difference;
  EXPECT_NE(difference->find("expected -0.23"), std::string::npos) << *difference;
  EXPECT_NE(difference->find("actual 0"), std::string::npos) << *difference;
}

// The values of `values` without the last one. Requires: at least one value.
std::vector<double> BuildWithoutLastValue(const std::vector<double>& values) {
  std::vector<double> shorter;
  shorter.reserve(values.size() - 1);
  for (std::size_t index = 0; index + 1 < values.size(); ++index) {
    shorter.push_back(values[index]);
  }
  return shorter;
}

TEST(FindFirstCornerDifference, ValuesOfTheWrongSize_AreADifference) {
  const std::expected<grid::TestGrid, grid::GridFailure> built = BuildSplitCenterGrid();
  ASSERT_TRUE(built.has_value());
  const grid::StaggeredGrid& whole = built->grid;
  const std::vector<double> expected = BuildExpectedCornerValues(whole, ComputeDistanceToPlane);
  const std::unique_ptr<HeldPiece> held = BuildHeldPiece(whole, {.first_block = 0, .block_count = 1});
  ASSERT_TRUE(held->piece.has_value());
  const std::vector<double> actual = BuildFillOfEveryPlace(*held->piece);
  const std::vector<double> short_expected = BuildWithoutLastValue(expected);
  const std::vector<double> short_actual = BuildWithoutLastValue(actual);
  EXPECT_TRUE(FindFirstCornerDifference(short_expected, actual, *held->piece, whole).has_value());
  EXPECT_TRUE(FindFirstCornerDifference(expected, short_actual, *held->piece, whole).has_value());
}

TEST(FindFirstCornerDifference, ExpectedThatIsNotAFunctionOfPosition_IsReportedFirst) {
  const std::expected<grid::TestGrid, grid::GridFailure> built = BuildSplitCenterGrid();
  ASSERT_TRUE(built.has_value());
  const grid::StaggeredGrid& whole = built->grid;
  std::vector<double> expected = BuildExpectedCornerValues(whole, ComputeDistanceToPlane);
  expected[125] = 7.0;  // Place 0 of block 0 holds -0.23 at the same point.
  const std::unique_ptr<HeldPiece> held = BuildHeldPiece(whole, {.first_block = 0, .block_count = 2});
  ASSERT_TRUE(held->piece.has_value());
  const std::optional<std::string> difference =
      FindFirstCornerDifference(expected, BuildFillOfEveryPlace(*held->piece), *held->piece, whole);
  ASSERT_TRUE(difference.has_value());
  EXPECT_NE(difference->find("expected is not a function of position"), std::string::npos) << *difference;
}

}  // namespace
}  // namespace fluidity::pressure
