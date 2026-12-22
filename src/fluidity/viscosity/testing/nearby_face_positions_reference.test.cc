#include "fluidity/viscosity/testing/nearby_face_positions_reference.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/run_on.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/nearby_face_weights.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/grid/weight_curve.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::viscosity {
namespace {

// Big cells 1 m wide, 3 x 3 x 3 of them from the origin; the middle one, [1, 2)^3, is split into 8 cells 0.5 m wide.
// That is 26 big cells and 8 small ones, 34 cells.
struct TwoSizeLevelFixture {
  grid::TestGrid test_grid;
  grid::GridTables tables;
  std::vector<grid::CellId> cells;
};

std::optional<TwoSizeLevelFixture> BuildTwoSizeLevelFixture() {
  const contact::DomainBox split_box = {
      .low_corner = {.x = 1.0, .y = 1.0, .z = 1.0},
      .high_corner = {.x = 2.0, .y = 2.0, .z = 2.0},
  };
  std::expected<grid::TestGrid, grid::GridFailure> built =
      pressure::BuildTwoLevelGrid(RunOn::kCpu, {}, 0.5, {.x = 3, .y = 3, .z = 3}, split_box);
  if (!built.has_value()) {
    ADD_FAILURE() << "the grid of two size levels did not build";
    return std::nullopt;
  }
  const grid::GridTables tables = built->grid.tables(RunOn::kCpu);
  std::vector<grid::CellId> cells;
  const std::uint32_t cell_place_count = tables.block_count * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  for (std::uint32_t place = 0; place < cell_place_count; ++place) {
    if (tables.cell_states[place] == grid::CellState::kActive) {
      cells.push_back(grid::ToCellId(tables, grid::CellPlaceIndex{place}));
    }
  }
  if (cells.size() != 34U) {
    ADD_FAILURE() << "the grid of two size levels has " << cells.size() << " cells, not 34";
    return std::nullopt;
  }
  return TwoSizeLevelFixture{.test_grid = std::move(*built), .tables = tables, .cells = std::move(cells)};
}

constexpr std::array<Axis, 3> kAxes = {Axis::kX, Axis::kY, Axis::kZ};

using Offsets = std::array<std::int64_t, 3>;

grid::CellId ToCell(int size_level, std::int32_t coord_x, std::int32_t coord_y, std::int32_t coord_z) {
  return grid::ToCellId(static_cast<grid::SizeLevel>(size_level), {.x = coord_x, .y = coord_y, .z = coord_z});
}

// The offsets of a reference in the order of the list, sorted instead, so that a test states them in any order.
std::vector<Offsets> ToSortedOffsets(const std::vector<NearbyFacePositionReference>& reference) {
  std::vector<Offsets> offsets;
  offsets.reserve(reference.size());
  for (const NearbyFacePositionReference& candidate : reference) {
    offsets.push_back(candidate.offset_in_eighths);
  }
  std::ranges::sort(offsets);
  return offsets;
}

std::ptrdiff_t
ComputeFaceCountAtXOffset(const std::vector<NearbyFacePositionReference>& reference, std::int64_t x_offset) {
  return std::ranges::count_if(reference, [x_offset](const NearbyFacePositionReference& candidate) {
    return candidate.offset_in_eighths[0] == x_offset;
  });
}

std::ptrdiff_t ComputeFaceCountWithSizeLevelDifference(
    const std::vector<NearbyFacePositionReference>& reference,
    int size_level_difference
) {
  return std::ranges::count_if(reference, [size_level_difference](const NearbyFacePositionReference& candidate) {
    return candidate.size_level_difference == size_level_difference;
  });
}

// The small cell [1, 1.5)^3 on X: its two own X sides are nearest, 4 eighths of the cell width on either side.
TEST(BuildNearbyFacePositionsReference, SmallCellOnX_OwnSidesComeFirstInPlaceOrder) {
  const std::optional<TwoSizeLevelFixture> fixture = BuildTwoSizeLevelFixture();
  ASSERT_TRUE(fixture.has_value());
  const grid::GeometricGrid checker(fixture->tables.frame, fixture->cells);
  const std::vector<NearbyFacePositionReference> reference =
      BuildNearbyFacePositionsReference(checker, fixture->tables, ToCell(1, 2, 2, 2), Axis::kX);
  ASSERT_GE(reference.size(), 2U);
  EXPECT_EQ(reference[0].offset_in_eighths, (Offsets{-4, 0, 0}));
  EXPECT_EQ(reference[1].offset_in_eighths, (Offsets{4, 0, 0}));
  EXPECT_EQ(reference[0].squared_offset_in_eighths, 16);
  EXPECT_EQ(reference[1].squared_offset_in_eighths, 16);
  EXPECT_LT(reference[0].face_place.value, reference[1].face_place.value);
  EXPECT_EQ(reference[0].size_level_difference, 0);
}

// The small cell [1, 1.5)^3 sits at the corner of the split box, with big cells below it and the small cells above.
// On X its faces are the 4 pieces of each of the planes x = 1, 1.5 and 2, at offsets 0 or 8 eighths across (a big
// cell below has its faces at -12 across, which the open low end leaves out). The 4 pieces at x = 2 are at +12, the
// closed high end of the window.
TEST(BuildNearbyFacePositionsReference, SmallCellAtSplitBoxCornerOnX_ListsTwelveFacesFourAtPlusTwelve) {
  const std::optional<TwoSizeLevelFixture> fixture = BuildTwoSizeLevelFixture();
  ASSERT_TRUE(fixture.has_value());
  const grid::GeometricGrid checker(fixture->tables.frame, fixture->cells);
  const std::vector<NearbyFacePositionReference> reference =
      BuildNearbyFacePositionsReference(checker, fixture->tables, ToCell(1, 2, 2, 2), Axis::kX);
  const std::vector<Offsets> expected = {
      {-4, 0, 0},
      {-4, 0, 8},
      {-4, 8, 0},
      {-4, 8, 8},
      {4, 0, 0},
      {4, 0, 8},
      {4, 8, 0},
      {4, 8, 8},
      {12, 0, 0},
      {12, 0, 8},
      {12, 8, 0},
      {12, 8, 8},
  };
  EXPECT_EQ(ToSortedOffsets(reference), expected);
  EXPECT_EQ(ComputeFaceCountAtXOffset(reference, 12), 4);
  EXPECT_EQ(ComputeFaceCountWithSizeLevelDifference(reference, 0), 12);
}

// The small cell [1.5, 2)^3 is at the far corner of the split box: its +X side touches the big cell [2, 3) x [1, 2)^2.
// Of its 11 faces, 3 are a size level bigger: faces of big cells at x = 2 (offset 4), whose centres are 12 eighths
// from the cell's in Y or Z or both, and -4 in the other axis when only one is 12.
TEST(BuildNearbyFacePositionsReference, SmallCellAtFarCornerOnX_ListsElevenFacesThreeBigger) {
  const std::optional<TwoSizeLevelFixture> fixture = BuildTwoSizeLevelFixture();
  ASSERT_TRUE(fixture.has_value());
  const grid::GeometricGrid checker(fixture->tables.frame, fixture->cells);
  const std::vector<NearbyFacePositionReference> reference =
      BuildNearbyFacePositionsReference(checker, fixture->tables, ToCell(1, 3, 3, 3), Axis::kX);
  EXPECT_EQ(reference.size(), 11U);
  EXPECT_EQ(ComputeFaceCountWithSizeLevelDifference(reference, 0), 8);
  EXPECT_EQ(ComputeFaceCountWithSizeLevelDifference(reference, -1), 3);
  std::vector<Offsets> bigger_offsets;
  for (const NearbyFacePositionReference& candidate : reference) {
    if (candidate.size_level_difference == -1) {
      bigger_offsets.push_back(candidate.offset_in_eighths);
    }
  }
  std::ranges::sort(bigger_offsets);
  const std::vector<Offsets> expected = {{4, -4, 12}, {4, 12, -4}, {4, 12, 12}};
  EXPECT_EQ(bigger_offsets, expected);
}

// The big cell [0, 1) x [1, 2)^2 is at the grid's edge on X, and the small cells are on its +X side. Of its 33 faces:
// 9 at x = 0 (offset -4), with no cell on their low side; 8 smaller ones at x = 1 and x = 1.5 (offsets 4 and 8, 4
// each); the 8 of the big cells beside the split box at x = 2 (offset 12); and 8 more at x = 1 (offset 4). No smaller
// piece is at x = 2, since the small cells there do not touch it.
TEST(BuildNearbyFacePositionsReference, BigCellAtGridEdgeOnX_ListsThirtyThreeFaces) {
  const std::optional<TwoSizeLevelFixture> fixture = BuildTwoSizeLevelFixture();
  ASSERT_TRUE(fixture.has_value());
  const grid::GeometricGrid checker(fixture->tables.frame, fixture->cells);
  const std::vector<NearbyFacePositionReference> reference =
      BuildNearbyFacePositionsReference(checker, fixture->tables, ToCell(0, 0, 1, 1), Axis::kX);
  EXPECT_EQ(reference.size(), 33U);
  EXPECT_EQ(ComputeFaceCountWithSizeLevelDifference(reference, 1), 8);
  EXPECT_EQ(ComputeFaceCountWithSizeLevelDifference(reference, 0), 25);
  EXPECT_EQ(ComputeFaceCountAtXOffset(reference, -4), 9);
  EXPECT_EQ(ComputeFaceCountAtXOffset(reference, 4), 12);
  EXPECT_EQ(ComputeFaceCountAtXOffset(reference, 8), 4);
  EXPECT_EQ(ComputeFaceCountAtXOffset(reference, 12), 8);
}

// The cells that the sorted-window test checks on every axis: both size levels, corners, a grid edge and the middle.
std::vector<grid::CellId> BuildHandPickedCells() {
  return {
      ToCell(1, 2, 2, 2),
      ToCell(1, 3, 3, 3),
      ToCell(1, 3, 2, 2),
      ToCell(0, 0, 1, 1),
      ToCell(0, 0, 0, 0),
      ToCell(0, 2, 2, 2),
      ToCell(0, 1, 0, 1),
  };
}

// NOLINTBEGIN(readability-function-cognitive-complexity)
// clang-tidy: each EXPECT_ macro expands to a branch, and this test checks every candidate in nested loops.
TEST(BuildNearbyFacePositionsReference, HandPickedCellsOnEveryAxis_AreSortedInsideTheWindow) {
  const std::optional<TwoSizeLevelFixture> fixture = BuildTwoSizeLevelFixture();
  ASSERT_TRUE(fixture.has_value());
  const grid::GeometricGrid checker(fixture->tables.frame, fixture->cells);
  for (const grid::CellId cell : BuildHandPickedCells()) {
    for (const Axis axis : kAxes) {
      const std::vector<NearbyFacePositionReference> reference =
          BuildNearbyFacePositionsReference(checker, fixture->tables, cell, axis);
      EXPECT_FALSE(reference.empty());
      EXPECT_LE(reference.size(), static_cast<std::size_t>(grid::kMaxNearbyFaces));
      for (std::size_t entry = 0; entry < reference.size(); ++entry) {
        const NearbyFacePositionReference& candidate = reference[entry];
        for (const std::int64_t offset : candidate.offset_in_eighths) {
          EXPECT_GT(offset, -12);
          EXPECT_LE(offset, 12);
        }
        EXPECT_LE(std::abs(candidate.size_level_difference), 1);
        if (entry > 0) {
          const NearbyFacePositionReference& previous = reference[entry - 1];
          const bool is_in_order = previous.squared_offset_in_eighths < candidate.squared_offset_in_eighths
              || (previous.squared_offset_in_eighths == candidate.squared_offset_in_eighths
                  && previous.face_place.value < candidate.face_place.value);
          EXPECT_TRUE(is_in_order);
        }
      }
    }
  }
}

// NOLINTEND(readability-function-cognitive-complexity)

// A face piece at -12 eighths on an axis is left out by the rule and kept by a window closed at both ends. The small
// cell [1.5, 2) x [1, 1.5)^2 has its low X side at x = 1.5, and the low X side of the split box, x = 1, lies 1.5 widths
// below its centre.
TEST(BuildNearbyFacePositionsReference, WindowClosedAtLowEnd_ListsFacesAtMinusTwelveEighths) {
  const std::optional<TwoSizeLevelFixture> fixture = BuildTwoSizeLevelFixture();
  ASSERT_TRUE(fixture.has_value());
  const grid::GeometricGrid checker(fixture->tables.frame, fixture->cells);
  const grid::CellId cell = ToCell(1, 3, 2, 2);
  const std::vector<NearbyFacePositionReference> rule_list =
      BuildNearbyFacePositionsReference(checker, fixture->tables, cell, Axis::kX);
  const std::vector<NearbyFacePositionReference> closed_list = BuildNearbyFacePositionsReference(
      checker,
      fixture->tables,
      cell,
      Axis::kX,
      {.size_level_reach = 1, .window_low_end = WindowLowEnd::kClosed}
  );
  ASSERT_GT(closed_list.size(), rule_list.size());
  for (const NearbyFacePositionReference& candidate : closed_list) {
    const bool is_in_rule_list = std::ranges::any_of(rule_list, [&candidate](const NearbyFacePositionReference& kept) {
      return kept.face_place.value == candidate.face_place.value;
    });
    if (!is_in_rule_list) {
      const bool is_at_minus_twelve = std::ranges::any_of(candidate.offset_in_eighths, [](std::int64_t offset) {
        return offset == -12;
      });
      EXPECT_TRUE(is_at_minus_twelve);
    }
  }
}

// The big cell [0, 1) x [1, 2)^2 lists, on X, the small faces of its +X side, a size level above its own.
TEST(BuildNearbyFacePositionsReference, BigCellOnX_ListsEightSmallerFaces) {
  const std::optional<TwoSizeLevelFixture> fixture = BuildTwoSizeLevelFixture();
  ASSERT_TRUE(fixture.has_value());
  const grid::GeometricGrid checker(fixture->tables.frame, fixture->cells);
  const std::vector<NearbyFacePositionReference> reference =
      BuildNearbyFacePositionsReference(checker, fixture->tables, ToCell(0, 0, 1, 1), Axis::kX);
  EXPECT_EQ(ComputeFaceCountWithSizeLevelDifference(reference, 1), 8);
}

TEST(BuildNearbyFacePositionsReference, BigCellOnXWithSameSizeLevelOnly_DropsTheSmallerFaces) {
  const std::optional<TwoSizeLevelFixture> fixture = BuildTwoSizeLevelFixture();
  ASSERT_TRUE(fixture.has_value());
  const grid::GeometricGrid checker(fixture->tables.frame, fixture->cells);
  const grid::CellId cell = ToCell(0, 0, 1, 1);
  const std::vector<NearbyFacePositionReference> rule_list =
      BuildNearbyFacePositionsReference(checker, fixture->tables, cell, Axis::kX);
  const std::vector<NearbyFacePositionReference> same_size_list = BuildNearbyFacePositionsReference(
      checker,
      fixture->tables,
      cell,
      Axis::kX,
      {.size_level_reach = 0, .window_low_end = WindowLowEnd::kOpen}
  );
  EXPECT_EQ(rule_list.size() - same_size_list.size(), 8U);
  for (const NearbyFacePositionReference& candidate : same_size_list) {
    EXPECT_EQ(candidate.size_level_difference, 0);
  }
}

// A grid of two size levels has no face piece two size levels from a cell, so reach 2 lists what the rule does.
TEST(BuildNearbyFacePositionsReference, TwoSizeLevelsOnly_ReachTwoEqualsTheRule) {
  const std::optional<TwoSizeLevelFixture> fixture = BuildTwoSizeLevelFixture();
  ASSERT_TRUE(fixture.has_value());
  const grid::GeometricGrid checker(fixture->tables.frame, fixture->cells);
  for (const grid::CellId cell : BuildHandPickedCells()) {
    const std::vector<NearbyFacePositionReference> rule_list =
        BuildNearbyFacePositionsReference(checker, fixture->tables, cell, Axis::kY);
    const std::vector<NearbyFacePositionReference> wide_list = BuildNearbyFacePositionsReference(
        checker,
        fixture->tables,
        cell,
        Axis::kY,
        {.size_level_reach = 2, .window_low_end = WindowLowEnd::kOpen}
    );
    EXPECT_EQ(rule_list.size(), wide_list.size());
  }
}

// The reference of the small cell [1, 1.5)^3 on X and a list of exactly its faces.
struct ReferenceAndExactList {
  std::vector<NearbyFacePositionReference> reference;
  grid::NearbyFaceList list{};
};

std::optional<ReferenceAndExactList> BuildReferenceAndExactList() {
  const std::optional<TwoSizeLevelFixture> fixture = BuildTwoSizeLevelFixture();
  if (!fixture.has_value()) {
    return std::nullopt;
  }
  const grid::GeometricGrid checker(fixture->tables.frame, fixture->cells);
  ReferenceAndExactList built;
  built.reference = BuildNearbyFacePositionsReference(checker, fixture->tables, ToCell(1, 2, 2, 2), Axis::kX);
  for (std::size_t entry = 0; entry < built.reference.size(); ++entry) {
    built.list.faces[entry] = built.reference[entry].face_place;
  }
  built.list.count = static_cast<int>(built.reference.size());
  return built;
}

TEST(FindNearbyFaceListDifference, ListWithOneFaceLess_NamesTheReferenceFace) {
  std::optional<ReferenceAndExactList> built = BuildReferenceAndExactList();
  ASSERT_TRUE(built.has_value());
  EXPECT_FALSE(FindNearbyFaceListDifference(built->list, built->reference).has_value());
  built->list.count -= 1;
  const std::optional<std::string> difference = FindNearbyFaceListDifference(built->list, built->reference);
  ASSERT_TRUE(difference.has_value());
  EXPECT_NE(difference->find("only in the reference"), std::string::npos);
  EXPECT_EQ(difference->find("only in the list"), std::string::npos);
}

TEST(FindNearbyFaceListDifference, ListWithOneFaceMore_NamesTheListFace) {
  std::optional<ReferenceAndExactList> built = BuildReferenceAndExactList();
  ASSERT_TRUE(built.has_value());
  std::uint32_t largest_place = 0;
  for (const NearbyFacePositionReference& candidate : built->reference) {
    largest_place = std::max(largest_place, candidate.face_place.value);
  }
  built->list.faces[built->list.count] = grid::FacePlaceIndex{largest_place + 1};
  built->list.count += 1;
  const std::optional<std::string> difference = FindNearbyFaceListDifference(built->list, built->reference);
  ASSERT_TRUE(difference.has_value());
  EXPECT_NE(difference->find("only in the list: place " + std::to_string(largest_place + 1)), std::string::npos);
  EXPECT_EQ(difference->find("only in the reference"), std::string::npos);
}

}  // namespace
}  // namespace fluidity::viscosity
