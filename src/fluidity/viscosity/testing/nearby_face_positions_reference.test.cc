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
  return TwoSizeLevelFixture{.test_grid = std::move(*built), .tables = tables, .cells = std::move(cells)};
}

constexpr std::array<Axis, 3> kAxes = {Axis::kX, Axis::kY, Axis::kZ};

grid::CellId ToCell(int size_level, std::int32_t coord_x, std::int32_t coord_y, std::int32_t coord_z) {
  return grid::ToCellId(static_cast<grid::SizeLevel>(size_level), {.x = coord_x, .y = coord_y, .z = coord_z});
}

TEST(BuildNearbyFacePositionsReference, TwoSizeLevelGridHas34Cells) {
  const std::optional<TwoSizeLevelFixture> fixture = BuildTwoSizeLevelFixture();
  ASSERT_TRUE(fixture.has_value());
  EXPECT_EQ(fixture->cells.size(), 34U);
}

// The small cell [1, 1.5)^3 on X: its two own X sides are nearest, 4 eighths of the cell width on either side.
TEST(BuildNearbyFacePositionsReference, SmallCellOnX_OwnSidesCome_FirstInPlaceOrder) {
  const std::optional<TwoSizeLevelFixture> fixture = BuildTwoSizeLevelFixture();
  ASSERT_TRUE(fixture.has_value());
  const grid::GeometricGrid checker(fixture->tables.frame, fixture->cells);
  const std::vector<NearbyFacePositionReference> reference =
      BuildNearbyFacePositionsReference(checker, fixture->tables, ToCell(1, 2, 2, 2), Axis::kX);
  ASSERT_GE(reference.size(), 2U);
  EXPECT_EQ(reference[0].offset_in_eighths, (std::array<std::int64_t, 3>{-4, 0, 0}));
  EXPECT_EQ(reference[1].offset_in_eighths, (std::array<std::int64_t, 3>{4, 0, 0}));
  EXPECT_EQ(reference[0].squared_offset_in_eighths, 16);
  EXPECT_EQ(reference[1].squared_offset_in_eighths, 16);
  EXPECT_LT(reference[0].face_place.value, reference[1].face_place.value);
  EXPECT_EQ(reference[0].size_level_difference, 0);
}

// NOLINTBEGIN(readability-function-cognitive-complexity)
// clang-tidy: each EXPECT_ macro expands to a branch, and this test checks every candidate in nested loops.
TEST(BuildNearbyFacePositionsReference, EveryCellOnEveryAxis_IsSortedInsideTheWindow) {
  const std::optional<TwoSizeLevelFixture> fixture = BuildTwoSizeLevelFixture();
  ASSERT_TRUE(fixture.has_value());
  const grid::GeometricGrid checker(fixture->tables.frame, fixture->cells);
  for (const grid::CellId cell : fixture->cells) {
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
// cell [1.5, 2) x [1, 1.5)^2 has its low X plane at x = 1, 1.5 widths below its centre, in the piece lists of its
// neighbours.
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
      {.size_level_reach = 1, .is_low_end_closed = true}
  );
  ASSERT_GT(closed_list.size(), rule_list.size());
  for (const NearbyFacePositionReference& candidate : closed_list) {
    const bool is_in_rule_list = std::ranges::any_of(rule_list, [&candidate](const NearbyFacePositionReference& kept) {
      return kept.face_place.value == candidate.face_place.value;
    });
    if (!is_in_rule_list) {
      const bool is_at_minus_six = std::ranges::any_of(candidate.offset_in_eighths, [](std::int64_t offset) {
        return offset == -12;
      });
      EXPECT_TRUE(is_at_minus_six);
    }
  }
}

// The big cell [0, 1) x [1, 2)^2 lists, on X, the small faces of its +X side, a size level above its own.
TEST(BuildNearbyFacePositionsReference, BigCellOnX_ListsSmallerFaces_SameSizeOnlyDropsThem) {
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
      {.size_level_reach = 0, .is_low_end_closed = false}
  );
  const auto count_smaller = std::ranges::count_if(rule_list, [](const NearbyFacePositionReference& candidate) {
    return candidate.size_level_difference == 1;
  });
  EXPECT_GE(count_smaller, 4);
  EXPECT_EQ(rule_list.size() - same_size_list.size(), static_cast<std::size_t>(count_smaller));
  for (const NearbyFacePositionReference& candidate : same_size_list) {
    EXPECT_EQ(candidate.size_level_difference, 0);
  }
}

// A grid of two size levels has no face piece two size levels from a cell, so reach 2 lists what the rule does.
TEST(BuildNearbyFacePositionsReference, TwoSizeLevelsOnly_ReachTwoEqualsTheRule) {
  const std::optional<TwoSizeLevelFixture> fixture = BuildTwoSizeLevelFixture();
  ASSERT_TRUE(fixture.has_value());
  const grid::GeometricGrid checker(fixture->tables.frame, fixture->cells);
  for (const grid::CellId cell : fixture->cells) {
    const std::vector<NearbyFacePositionReference> rule_list =
        BuildNearbyFacePositionsReference(checker, fixture->tables, cell, Axis::kY);
    const std::vector<NearbyFacePositionReference> wide_list = BuildNearbyFacePositionsReference(
        checker,
        fixture->tables,
        cell,
        Axis::kY,
        {.size_level_reach = 2, .is_low_end_closed = false}
    );
    EXPECT_EQ(rule_list.size(), wide_list.size());
  }
}

TEST(FindNearbyFaceListDifference, ListWithOneFaceLess_NamesTheReferenceFace) {
  const std::optional<TwoSizeLevelFixture> fixture = BuildTwoSizeLevelFixture();
  ASSERT_TRUE(fixture.has_value());
  const grid::GeometricGrid checker(fixture->tables.frame, fixture->cells);
  const std::vector<NearbyFacePositionReference> reference =
      BuildNearbyFacePositionsReference(checker, fixture->tables, ToCell(1, 2, 2, 2), Axis::kX);
  grid::NearbyFaceList list{};
  for (std::size_t entry = 0; entry < reference.size(); ++entry) {
    list.faces[entry] = reference[entry].face_place;
  }
  list.count = static_cast<int>(reference.size());
  EXPECT_FALSE(FindNearbyFaceListDifference(list, reference).has_value());
  list.count -= 1;
  const std::optional<std::string> difference = FindNearbyFaceListDifference(list, reference);
  ASSERT_TRUE(difference.has_value());
  EXPECT_NE(difference->find("only in the reference"), std::string::npos);
}

}  // namespace
}  // namespace fluidity::viscosity
