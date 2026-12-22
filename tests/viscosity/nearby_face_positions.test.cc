#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/nearby_face_weights.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/grid/weight_curve.h"
#include "fluidity/viscosity/testing/nearby_face_positions_reference.h"

namespace fluidity::viscosity {
namespace {

// The grids of BuildShuffledRandomGrids that the checks read. A check reads either every cell of a grid, or this many
// cells at evenly spread places of the grid's list, which is in no particular order.
constexpr std::size_t kCheckedGridCount = 100;
constexpr std::size_t kEveryCell = std::numeric_limits<std::size_t>::max();
constexpr std::size_t kSpreadCellsPerGrid = 40;

constexpr std::array<Axis, 3> kAxes = {Axis::kX, Axis::kY, Axis::kZ};

// What one cell and axis give: the grid's list and the reference of one rule.
struct CellAxisLists {
  grid::NearbyFaceList list{};
  std::vector<NearbyFacePositionReference> reference;
};

Vec3 ToCellCentre(const grid::GridTables& tables, grid::CellId cell) {
  const double cell_width = grid::ComputeCellWidth(tables.frame, grid::ToSizeLevel(cell));
  const grid::CellCoord cell_coord = grid::ToCellCoord(cell);
  return {
      .x = tables.frame.origin.x + ((cell_coord.x + 0.5) * cell_width),
      .y = tables.frame.origin.y + ((cell_coord.y + 0.5) * cell_width),
      .z = tables.frame.origin.z + ((cell_coord.z + 0.5) * cell_width),
  };
}

// The number of cells of a grid with `cell_count` cells that a check reads, when it asks for `cells_per_grid`.
std::size_t ComputeCheckedCellCount(std::size_t cell_count, std::size_t cells_per_grid) {
  return std::min(cell_count, cells_per_grid);
}

// Calls `check(grid_number, cell, axis, list, tables, checker)` for each checked cell and axis of the first
// kCheckedGridCount grids: every cell with kEveryCell, else that many cells spread evenly over the grid's list.
template <typename Check>
void CheckEachCellAndAxis(std::size_t cells_per_grid, Check check) {
  const grid::RandomGridsWithCheckers& built = grid::FindRandomGridsWithCheckers();
  ASSERT_GE(built.grids.size(), kCheckedGridCount);
  for (std::size_t grid_number = 0; grid_number < kCheckedGridCount; ++grid_number) {
    const grid::GridTables tables = built.grids[grid_number].grid.tables(RunOn::kCpu);
    const std::vector<grid::CellId>& cells = built.cell_lists[grid_number];
    const std::size_t checked_count = ComputeCheckedCellCount(cells.size(), cells_per_grid);
    for (std::size_t checked = 0; checked < checked_count; ++checked) {
      const grid::CellId cell = cells[(checked * cells.size()) / checked_count];
      for (const Axis axis : kAxes) {
        grid::GridError error = grid::GridError::kInternalFault;
        const grid::NearbyFaceList list = grid::FindNearbyFaces(
            tables,
            ToCellCentre(tables, cell),
            axis,
            grid::CellBlockIndex{grid::kNoIndex},
            &error
        );
        ASSERT_EQ(error, grid::GridError::kNone) << "grid " << grid_number;
        check(grid_number, cell, axis, list, tables, built.checkers[grid_number]);
      }
    }
  }
}

TEST(NearbyFacePositions, GridSearchOnRandomGrids_IsTheReference) {
  std::size_t compared_count = 0;
  std::size_t largest_count = 0;
  CheckEachCellAndAxis(
      kEveryCell,
      [&](std::size_t grid_number,
          grid::CellId cell,
          Axis axis,
          const grid::NearbyFaceList& list,
          const grid::GridTables& tables,
          const grid::GeometricGrid& checker) {
        const std::vector<NearbyFacePositionReference> reference =
            BuildNearbyFacePositionsReference(checker, tables, cell, axis);
        const auto difference = FindNearbyFaceListDifference(list, reference);
        EXPECT_FALSE(difference.has_value()) << "grid " << grid_number << " cell " << cell.value << " axis "
                                             << static_cast<int>(axis) << ": " << difference.value_or("");
        ++compared_count;
        largest_count = std::max(largest_count, reference.size());
      }
  );
  const grid::RandomGridsWithCheckers& built = grid::FindRandomGridsWithCheckers();
  std::size_t cell_count = 0;
  for (std::size_t grid_number = 0; grid_number < kCheckedGridCount; ++grid_number) {
    cell_count += built.cell_lists[grid_number].size();
  }
  EXPECT_EQ(compared_count, cell_count * 3);
  EXPECT_GT(largest_count, 27U);
  EXPECT_LE(largest_count, static_cast<std::size_t>(grid::kMaxNearbyFaces));
}

// How the lists of a variant of the rule differ from the grid's lists over the spread cells and every axis.
struct VariantCounts {
  std::size_t differing_count = 0;  // Cells and axes where the variant's set differs from the grid's list.
  std::size_t extra_count = 0;  // Faces the variant lists that the grid's list lacks.
  std::size_t missing_count = 0;  // Faces the grid's list has that the variant lacks.
  std::size_t extra_at_minus_twelve_count = 0;  // Extra faces with an offset of exactly -12 eighths on some axis.
  std::size_t extra_two_size_levels_count = 0;  // Extra faces two size levels from the cell.
  // Cells and axes where FindNearbyFaceListDifference does not report the difference, or names the wrong direction:
  // "only in the reference" exactly for extra faces, "only in the list" exactly for missing ones.
  std::size_t misreported_count = 0;
};

VariantCounts ComputeVariantCounts(NearbyFaceRule variant) {
  VariantCounts counts;
  CheckEachCellAndAxis(
      kSpreadCellsPerGrid,
      [&](std::size_t /*grid_number*/,
          grid::CellId cell,
          Axis axis,
          const grid::NearbyFaceList& list,
          const grid::GridTables& tables,
          const grid::GeometricGrid& checker) {
        const std::vector<NearbyFacePositionReference> reference =
            BuildNearbyFacePositionsReference(checker, tables, cell, axis, variant);
        std::vector<std::uint32_t> listed_places(static_cast<std::size_t>(list.count));
        for (int entry = 0; entry < list.count; ++entry) {
          listed_places[static_cast<std::size_t>(entry)] = list.faces[entry].value;
        }
        std::ranges::sort(listed_places);
        std::size_t extra_here = 0;
        for (const NearbyFacePositionReference& candidate : reference) {
          if (std::ranges::binary_search(listed_places, candidate.face_place.value)) {
            continue;
          }
          ++extra_here;
          counts.extra_at_minus_twelve_count += std::ranges::any_of(
                                                    candidate.offset_in_eighths,
                                                    [](std::int64_t offset) {
                                                      return offset == -12;
                                                    }
                                                )
              ? 1
              : 0;
          counts.extra_two_size_levels_count += std::abs(candidate.size_level_difference) == 2 ? 1 : 0;
        }
        const std::size_t missing_here = listed_places.size() + extra_here - reference.size();
        counts.extra_count += extra_here;
        counts.missing_count += missing_here;
        counts.differing_count += (extra_here + missing_here) > 0 ? 1 : 0;
        const std::optional<std::string> difference = FindNearbyFaceListDifference(list, reference);
        const bool is_reported = difference.has_value() == ((extra_here + missing_here) > 0);
        const bool names_extra = difference.has_value() && difference->contains("only in the reference");
        const bool names_missing = difference.has_value() && difference->contains("only in the list");
        counts.misreported_count +=
            (is_reported && names_extra == (extra_here > 0) && names_missing == (missing_here > 0)) ? 0 : 1;
      }
  );
  return counts;
}

TEST(NearbyFacePositions, ClosedWindowAtBothEnds_ListsFacesTheGridLeavesOut) {
  const VariantCounts counts = ComputeVariantCounts({.size_level_reach = 1, .window_low_end = WindowLowEnd::kClosed});
  EXPECT_GT(counts.differing_count, 0U);
  EXPECT_GT(counts.extra_count, 0U);
  EXPECT_EQ(counts.missing_count, 0U);
  EXPECT_EQ(counts.extra_at_minus_twelve_count, counts.extra_count);
  EXPECT_EQ(counts.misreported_count, 0U);
}

TEST(NearbyFacePositions, SameSizeLevelOnly_LacksFacesTheGridLists) {
  const VariantCounts counts = ComputeVariantCounts({.size_level_reach = 0, .window_low_end = WindowLowEnd::kOpen});
  EXPECT_GT(counts.differing_count, 0U);
  EXPECT_GT(counts.missing_count, 0U);
  EXPECT_EQ(counts.extra_count, 0U);
  EXPECT_EQ(counts.misreported_count, 0U);
}

TEST(NearbyFacePositions, TwoSizeLevels_ListsFacesTheGridLeavesOut) {
  const VariantCounts counts = ComputeVariantCounts({.size_level_reach = 2, .window_low_end = WindowLowEnd::kOpen});
  EXPECT_GT(counts.differing_count, 0U);
  EXPECT_GT(counts.extra_count, 0U);
  EXPECT_EQ(counts.missing_count, 0U);
  EXPECT_EQ(counts.extra_two_size_levels_count, counts.extra_count);
  EXPECT_EQ(counts.misreported_count, 0U);
}

}  // namespace
}  // namespace fluidity::viscosity
