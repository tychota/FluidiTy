#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/grid/border_block_steps.h"
#include "fluidity/grid/cell_block_range.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/testing/batch_cut_reference.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

constexpr std::size_t kGridCount = 100;  // The first 100 of BuildShuffledRandomGrids().

// The border of each block alone at kTouchingCells, by the grid's own border search (grid::FindBorderBlocks), found
// once per grid. The border of a set is the union of the borders of its blocks, less the set: the search marks the
// blocks read, with their bigger blocks, from each place of the set one by one, and every place belongs to one block,
// so one call per block gives every set (grid/cell_block_range.h, FindBorderBlocks, Method).
using BorderOfBlock = std::vector<std::vector<std::uint32_t>>;

std::optional<BorderOfBlock> FindBordersOfSingleBlocks(const grid::StaggeredGrid& staggered_grid) {
  BorderOfBlock borders;
  const std::uint32_t block_count = staggered_grid.all_blocks().block_count;
  for (std::uint32_t block = 0; block < block_count; ++block) {
    const std::vector<grid::CellBlockIndex> one_block = {{.value = block}};
    const auto border = grid::FindBorderBlocks(staggered_grid, one_block, grid::BorderWidth::kTouchingCells);
    if (!border.has_value()) {
      return std::nullopt;
    }
    std::vector<std::uint32_t> numbers;
    for (const grid::CellBlockIndex border_block : *border) {
      numbers.push_back(border_block.value);
    }
    borders.push_back(numbers);
  }
  return borders;
}

// The blocks a range loads with `width_count` stacked borders: the range, then the border around it, then the border
// around both.
std::uint32_t
ComputeLoadedBlockCount(const BorderOfBlock& borders, grid::CellBlockRange range, std::uint32_t width_count) {
  std::set<std::uint32_t> loaded;
  for (std::uint32_t block = 0; block < range.block_count; ++block) {
    loaded.insert(range.first_block + block);
  }
  for (std::uint32_t width = 0; width < width_count; ++width) {
    const std::set<std::uint32_t> in_set = loaded;
    for (const std::uint32_t block : in_set) {
      for (const std::uint32_t border_block : borders.at(block)) {
        loaded.insert(border_block);
      }
    }
  }
  return static_cast<std::uint32_t>(loaded.size());
}

// Says whether every range of n blocks per range loads at most limits.max_loaded_blocks blocks.
bool ComputeDoesCutFit(
    const grid::StaggeredGrid& staggered_grid,
    const BorderOfBlock& borders,
    std::uint32_t blocks_per_range,
    CutLimits limits
) {
  const auto ranges = grid::BuildRanges(staggered_grid, blocks_per_range);
  if (!ranges.has_value()) {
    return false;
  }
  return std::ranges::all_of(*ranges, [&](const grid::CellBlockRange& range) {
    return ComputeLoadedBlockCount(borders, range, limits.width_count) <= limits.max_loaded_blocks;
  });
}

// The largest n the grid's own pieces give, from grid::BuildRanges and the borders of grid::FindBorderBlocks, by a
// linear scan from the block count down as the reference does; none when not even one block per range fits.
std::optional<std::uint32_t> FindLargestBlocksPerRangeInProduction(
    const grid::StaggeredGrid& staggered_grid,
    const BorderOfBlock& borders,
    CutLimits limits
) {
  for (std::uint32_t blocks_per_range = staggered_grid.all_blocks().block_count; blocks_per_range >= 1;
       --blocks_per_range) {
    if (ComputeDoesCutFit(staggered_grid, borders, blocks_per_range, limits)) {
      return blocks_per_range;
    }
  }
  return std::nullopt;
}

// Finds the same n by bisection over n, as the design of the solve batches states it.
std::optional<std::uint32_t> FindLargestBlocksPerRangeByBisectionInProduction(
    const grid::StaggeredGrid& staggered_grid,
    const BorderOfBlock& borders,
    CutLimits limits
) {
  if (!ComputeDoesCutFit(staggered_grid, borders, 1, limits)) {
    return std::nullopt;
  }
  std::uint32_t fits = 1;
  std::uint32_t too_big = staggered_grid.all_blocks().block_count + 1;
  while (too_big - fits > 1) {
    const std::uint32_t middle = fits + ((too_big - fits) / 2);
    if (ComputeDoesCutFit(staggered_grid, borders, middle, limits)) {
      fits = middle;
    } else {
      too_big = middle;
    }
  }
  return fits;
}

// The cut the grid's own pieces give: grid::BuildRanges at the largest n above. Empty when there is none.
std::vector<grid::CellBlockRange>
FindProductionCut(const grid::StaggeredGrid& staggered_grid, const BorderOfBlock& borders, CutLimits limits) {
  const std::optional<std::uint32_t> largest = FindLargestBlocksPerRangeInProduction(staggered_grid, borders, limits);
  if (!largest.has_value()) {
    return {};
  }
  const auto ranges = grid::BuildRanges(staggered_grid, *largest);
  return ranges.has_value() ? *ranges : std::vector<grid::CellBlockRange>{};
}

// What the grids showed, counted so the checks bite.
struct Counts {
  int grid_where_touching_cells_only_differs_count = 0;
  int grid_where_same_size_level_differs_count = 0;
  int grid_where_one_layer_differs_count = 0;
  int grid_with_cut_count = 0;
  int grid_failing_count = 0;
  int bisection_differs_count = 0;  // Grids where bisection, in the reference and in production, finds a smaller n.
  int bisection_above_linear_scan_count = 0;  // Must stay 0: the n bisection finds always fits.
};

// Checks the reference cut of one grid: ranges in order, each block once, each with its stacked border within the
// limit.
void CheckReferenceCut(
    const grid::StaggeredGrid& staggered_grid,
    const BatchCutGrid& cut_grid,
    const std::vector<grid::CellBlockRange>& reference,
    CutLimits limits
) {
  std::uint32_t next_block = 0;
  for (const grid::CellBlockRange& range : reference) {
    EXPECT_EQ(range.first_block, next_block);
    next_block += range.block_count;
    EXPECT_LE(
        FindLoadedBlocks(cut_grid, BatchBorderRule::kReadBlocks, range, limits.width_count).size(),
        limits.max_loaded_blocks
    );
  }
  if (!reference.empty()) {
    EXPECT_EQ(next_block, staggered_grid.all_blocks().block_count);
  }
}

// Checks that the cut of a wrong rule, when it differs from the reference, is named `rule_name` by the checker. Returns
// whether it differs.
bool CheckWrongRuleIsNamed(
    const grid::StaggeredGrid& staggered_grid,
    const BatchCutGrid& cut_grid,
    BatchBorderRule wrong_rule,
    const std::string& rule_name,
    const std::vector<grid::CellBlockRange>& reference,
    CutLimits limits
) {
  const std::vector<grid::CellBlockRange> wrong_cut =
      FindBatchCut(staggered_grid, cut_grid, wrong_rule, limits.max_loaded_blocks, limits.width_count);
  if (ComputeIsSameCut(wrong_cut, reference)) {
    return false;
  }
  const auto named =
      FindFirstBatchCutDifference(staggered_grid, cut_grid, limits.max_loaded_blocks, limits.width_count, wrong_cut);
  EXPECT_TRUE(named.has_value());
  EXPECT_NE(named.value_or("").find(rule_name), std::string::npos) << named.value_or("");
  return true;
}

// Compares the largest n by bisection with the one by linear scan, in the reference and in production, for one grid at
// one number of widths.
void CheckBisectionAgainstLinearScan(
    const grid::StaggeredGrid& staggered_grid,
    const BatchCutGrid& cut_grid,
    const BorderOfBlock& borders,
    CutLimits limits,
    Counts& counts
) {
  const std::optional<std::uint32_t> reference_by_scan = FindLargestBlocksPerRange(
      staggered_grid,
      cut_grid,
      BatchBorderRule::kReadBlocks,
      limits.max_loaded_blocks,
      limits.width_count
  );
  const std::optional<std::uint32_t> reference_by_bisection = FindLargestBlocksPerRangeByBisection(
      staggered_grid,
      cut_grid,
      BatchBorderRule::kReadBlocks,
      limits.max_loaded_blocks,
      limits.width_count
  );
  const std::optional<std::uint32_t> production_by_scan =
      FindLargestBlocksPerRangeInProduction(staggered_grid, borders, limits);
  const std::optional<std::uint32_t> production_by_bisection =
      FindLargestBlocksPerRangeByBisectionInProduction(staggered_grid, borders, limits);
  const bool is_reference_different = reference_by_bisection != reference_by_scan;
  const bool is_production_different = production_by_bisection != production_by_scan;
  EXPECT_EQ(is_reference_different, is_production_different);
  EXPECT_LE(reference_by_bisection.value_or(0), reference_by_scan.value_or(0));
  EXPECT_LE(production_by_bisection.value_or(0), production_by_scan.value_or(0));
  counts.bisection_above_linear_scan_count +=
      (reference_by_bisection.value_or(0) > reference_by_scan.value_or(0) ? 1 : 0)
      + (production_by_bisection.value_or(0) > production_by_scan.value_or(0) ? 1 : 0);
  counts.bisection_differs_count += is_reference_different ? 1 : 0;
}

// Checks one grid at one number of widths: the reference cut, the names of the two wrong rules, and, when `borders` is
// given, the production cut against the reference.
void CheckGrid(
    std::size_t grid_index,
    const grid::StaggeredGrid& staggered_grid,
    const BatchCutGrid& cut_grid,
    const BorderOfBlock* borders,
    std::uint32_t width_count,
    Counts& counts
) {
  SCOPED_TRACE(testing::Message() << "random grid " << grid_index << ", " << width_count << " widths");
  const CutLimits limits = {
      .max_loaded_blocks = 3 * CountBlocksInLargestLayer(staggered_grid),
      .width_count = width_count,
  };
  const std::vector<grid::CellBlockRange> reference = FindBatchCut(
      staggered_grid,
      cut_grid,
      BatchBorderRule::kReadBlocks,
      limits.max_loaded_blocks,
      limits.width_count
  );
  CheckReferenceCut(staggered_grid, cut_grid, reference, limits);
  counts.grid_with_cut_count += reference.empty() ? 0 : 1;
  if (borders != nullptr) {
    const std::vector<grid::CellBlockRange> actual = FindProductionCut(staggered_grid, *borders, limits);
    const std::optional<std::string> difference =
        FindFirstBatchCutDifference(staggered_grid, cut_grid, limits.max_loaded_blocks, limits.width_count, actual);
    EXPECT_FALSE(difference.has_value()) << difference.value_or("");
    counts.grid_failing_count += difference.has_value() ? 1 : 0;
    CheckBisectionAgainstLinearScan(staggered_grid, cut_grid, *borders, limits, counts);
  }
  const bool is_touching_cells_only_named = CheckWrongRuleIsNamed(
      staggered_grid,
      cut_grid,
      BatchBorderRule::kTouchingCellsOnly,
      "touching cells only",
      reference,
      limits
  );
  counts.grid_where_touching_cells_only_differs_count += is_touching_cells_only_named ? 1 : 0;
  const bool is_same_size_level_named = CheckWrongRuleIsNamed(
      staggered_grid,
      cut_grid,
      BatchBorderRule::kSameSizeLevelOnly,
      "same size level only",
      reference,
      limits
  );
  counts.grid_where_same_size_level_differs_count += is_same_size_level_named ? 1 : 0;
  const bool is_one_layer_named = CheckWrongRuleIsNamed(
      staggered_grid,
      cut_grid,
      BatchBorderRule::kOneLayerForTwoWidths,
      "one layer for two widths",
      reference,
      limits
  );
  counts.grid_where_one_layer_differs_count += is_one_layer_named ? 1 : 0;
}

// Runs CheckGrid over the first kGridCount grids at one and at two widths; with `with_production` the production cut is
// compared too.
void CheckEveryGrid(bool with_production, Counts& one_width_counts, Counts& two_width_counts) {
  const grid::RandomGridsWithCheckers& built = grid::FindRandomGridsWithCheckers();
  ASSERT_GE(built.grids.size(), kGridCount);
  for (std::size_t grid_index = 0; grid_index < kGridCount; ++grid_index) {
    const grid::StaggeredGrid& staggered_grid = built.grids.at(grid_index).grid;
    const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
    const BatchCutGrid cut_grid = BuildBatchCutGrid(built.checkers.at(grid_index), tables);
    std::optional<BorderOfBlock> borders;
    if (with_production) {
      borders = FindBordersOfSingleBlocks(staggered_grid);
      ASSERT_TRUE(borders.has_value());
    }
    const BorderOfBlock* borders_or_none = with_production ? &*borders : nullptr;
    CheckGrid(grid_index, staggered_grid, cut_grid, borders_or_none, 1, one_width_counts);
    CheckGrid(grid_index, staggered_grid, cut_grid, borders_or_none, 2, two_width_counts);
  }
}

TEST(BatchCutOnRandomGrids, FirstHundredGrids_ReferenceCutFits_WrongRulesAreNamed) {
  // 100 random grids, max loaded 3 * CountBlocksInLargestLayer, widths {kTouchingCells} and two of them: the reference
  // cut has ranges in order, each block once, each range with its stacked border within the limit; a cut of each wrong
  // rule that differs is named by the checker. Counted: the grids where each wrong rule differs.
  Counts one_width_counts;
  Counts two_width_counts;
  CheckEveryGrid(false, one_width_counts, two_width_counts);
  EXPECT_GT(one_width_counts.grid_with_cut_count, 0);
  EXPECT_GT(two_width_counts.grid_with_cut_count, 0);
  EXPECT_GT(one_width_counts.grid_where_touching_cells_only_differs_count, 0);
  EXPECT_GT(two_width_counts.grid_where_touching_cells_only_differs_count, 0);
  EXPECT_GT(one_width_counts.grid_where_same_size_level_differs_count, 0);
  EXPECT_EQ(one_width_counts.grid_where_one_layer_differs_count, 0);
  EXPECT_GT(two_width_counts.grid_where_one_layer_differs_count, 0);
}

// The counts of the run that compares production with the reference, made once: the tables of 100 grids are costly to
// build, and the two tests below read different counts of the same run.
const std::pair<Counts, Counts>& FindCountsWithProduction() {
  static const std::pair<Counts, Counts> counts = [] {
    Counts one_width_counts;
    Counts two_width_counts;
    CheckEveryGrid(true, one_width_counts, two_width_counts);
    return std::make_pair(one_width_counts, two_width_counts);
  }();
  return counts;
}

TEST(BatchCutOnRandomGrids, FirstHundredGrids_ProductionCutEqualsTheReference) {
  const auto& [one_width_counts, two_width_counts] = FindCountsWithProduction();
  EXPECT_EQ(one_width_counts.grid_failing_count + two_width_counts.grid_failing_count, 0);
}

TEST(BatchCutOnRandomGrids, FirstHundredGrids_BisectionFallsShortOfTheLinearScan) {
  // Records why the cut takes the largest n by a linear scan and not by bisection. "Every range of n blocks fits" does
  // not hold for all n up to the largest: grid::BuildRanges aligns the ranges at multiples of n, so a range of a
  // smaller n can hold more loaded blocks than every range of a larger n. Bisection then lands on an n that does not
  // fit, and settles below the largest. Over 100 random grids at one and two widths, the reference and production
  // differ in the same cases (15 of 200 measured); its n is never above the linear scan's.
  const auto& [one_width_counts, two_width_counts] = FindCountsWithProduction();
  EXPECT_EQ(one_width_counts.bisection_above_linear_scan_count + two_width_counts.bisection_above_linear_scan_count, 0);
  const int differs_count = one_width_counts.bisection_differs_count + two_width_counts.bisection_differs_count;
  EXPECT_GT(differs_count, 0);
  RecordProperty("bisection_differs_case_count", differs_count);
}

// One of the cases above as numbers: random grid 16 at one width has 67 blocks, and a batch may load 51. Every range of
// 7 blocks fits (at most 49 loaded, in {28, 7}), 6 does not, since the range {24, 6} loads 52 blocks, and 5 does
// not, since {25, 5} loads 52. Bisection over n in [1, 68) tries 34, 17, 9 and 5, takes 5 for too big and stops at 4;
// the linear scan from 67 finds 7. The ranges of 6 start at multiples of 6 and those of 5 at multiples of 5, so the
// range at blocks 24 and 25 cuts through a place that the ranges of 7 (21 to 27, 28 to 34) cut elsewhere.
TEST(BatchCutOnRandomGrids, RandomGridSixteenAtOneWidth_SevenFitsAndSixAndFiveDoNot) {
  const grid::RandomGridsWithCheckers& built = grid::FindRandomGridsWithCheckers();
  ASSERT_GT(built.grids.size(), 16U);
  const grid::StaggeredGrid& staggered_grid = built.grids.at(16).grid;
  const std::optional<BorderOfBlock> borders = FindBordersOfSingleBlocks(staggered_grid);
  ASSERT_TRUE(borders.has_value());
  const CutLimits limits = {.max_loaded_blocks = 3 * CountBlocksInLargestLayer(staggered_grid), .width_count = 1};
  EXPECT_EQ(staggered_grid.all_blocks().block_count, 67U);
  EXPECT_EQ(limits.max_loaded_blocks, 51U);
  EXPECT_TRUE(ComputeDoesCutFit(staggered_grid, *borders, 7, limits));
  EXPECT_FALSE(ComputeDoesCutFit(staggered_grid, *borders, 6, limits));
  EXPECT_FALSE(ComputeDoesCutFit(staggered_grid, *borders, 5, limits));
  EXPECT_EQ(ComputeLoadedBlockCount(*borders, {.first_block = 24, .block_count = 6}, 1), 52U);
  EXPECT_EQ(ComputeLoadedBlockCount(*borders, {.first_block = 25, .block_count = 5}, 1), 52U);
  EXPECT_EQ(FindLargestBlocksPerRangeInProduction(staggered_grid, *borders, limits), std::optional<std::uint32_t>(7));
  EXPECT_EQ(
      FindLargestBlocksPerRangeByBisectionInProduction(staggered_grid, *borders, limits),
      std::optional<std::uint32_t>(4)
  );
}

}  // namespace
}  // namespace fluidity::pressure
