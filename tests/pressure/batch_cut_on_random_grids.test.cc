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

#include "fluidity/base/buffer.h"
#include "fluidity/base/memory_count.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/grid/border_block_steps.h"
#include "fluidity/grid/cell_block_range.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/solve_batches.h"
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

// The cut that ApplySolveBatches gives one grid: built into a CPU run memory of exactly the estimate, with
// `width_count` stacked widths of kTouchingCells and the loaded piece of max_loaded_blocks blocks.
struct AppliedCut {
  bool is_applied = false;
  PressureFailure failure;
  std::vector<grid::CellBlockRange> ranges;
  std::uint32_t blocks_per_range = 0;
};

// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: a count of blocks and a count of widths; the names say which.
AppliedCut
ApplyCut(const grid::StaggeredGrid& staggered_grid, std::uint32_t max_loaded_blocks, std::uint32_t width_count) {
  AppliedCut cut;
  const std::uint32_t max_cell_blocks = std::max(staggered_grid.counts().cell_blocks, max_loaded_blocks);
  const std::vector<MemoryEstimateEntry> estimate =
      BuildSolveBatchesMemoryEstimate(RunOn::kCpu, max_cell_blocks, max_loaded_blocks);
  const MemoryCounts no_counts{};
  const std::size_t bytes = ComputeRunMemoryBytes(estimate, no_counts, MemoryWhere::kRunOn)
      + ComputeRunMemoryBytes(estimate, no_counts, MemoryWhere::kCpu);
  std::expected<RunMemory, BufferError> run_memory = BuildRunMemory(RunOn::kCpu, bytes);
  EXPECT_TRUE(run_memory.has_value());
  if (!run_memory.has_value()) {
    return cut;
  }
  const std::vector<grid::BorderWidth> widths(width_count, grid::BorderWidth::kTouchingCells);
  std::expected<SolveBatches, PressureFailure> batches =
      BuildSolveBatches(RunOn::kCpu, max_cell_blocks, max_loaded_blocks, widths, *run_memory, *run_memory);
  EXPECT_TRUE(batches.has_value());
  if (!batches.has_value()) {
    return cut;
  }
  const std::expected<void, PressureFailure> applied = ApplySolveBatches(staggered_grid, *batches);
  if (!applied.has_value()) {
    cut.failure = applied.error();
    EXPECT_EQ(batches->batch_count(), 0U);
    return cut;
  }
  cut.is_applied = true;
  cut.blocks_per_range = batches->blocks_per_range();
  for (std::uint32_t batch = 0; batch < batches->batch_count(); ++batch) {
    cut.ranges.push_back(batches->range(batch));
  }
  return cut;
}
// NOLINTEND(bugprone-easily-swappable-parameters)

void CheckReferenceCut(
    const grid::StaggeredGrid& staggered_grid,
    const BatchCutGrid& cut_grid,
    const std::vector<grid::CellBlockRange>& reference,
    CutLimits limits
);

// What the grids showed, counted so the checks bite.
struct Counts {
  int grid_where_touching_cells_only_differs_count = 0;
  int grid_where_same_size_level_differs_count = 0;
  int grid_where_one_layer_differs_count = 0;
  int grid_with_cut_count = 0;
  int grid_failing_count = 0;
  int bisection_differs_count = 0;  // Grids where bisection, in the reference and in production, finds a smaller n.
  int bisection_above_linear_scan_count = 0;  // Must stay 0: the n bisection finds always fits.
  int apply_failing_count = 0;  // Grids where ApplySolveBatches differs from the reference cut. Must stay 0.
  int apply_not_largest_count = 0;  // Grids where one block more per range also fits. Must stay 0.
  int apply_one_layer_differs_count = 0;  // Two-width grids where the cut of one width differs from the cut of two.
  int apply_one_layer_not_named_count = 0;  // Of those, where the checker does not name it. Must stay 0.
};

// Checks, at two widths, that the cut of one width applied once, empty when not even that fits, is named "one layer for
// two widths" by the checker when it differs from the cut of two widths, and counts it.
void CheckOneLayerForTwoWidthsIsNamed(
    const grid::StaggeredGrid& staggered_grid,
    const BatchCutGrid& cut_grid,
    std::uint32_t max_loaded_blocks,
    const AppliedCut& two_width_cut,
    Counts& counts
) {
  const AppliedCut one_layer_cut = ApplyCut(staggered_grid, max_loaded_blocks, 1);
  if (ComputeIsSameCut(one_layer_cut.ranges, two_width_cut.ranges)) {
    return;
  }
  ++counts.apply_one_layer_differs_count;
  const std::optional<std::string> named =
      FindFirstBatchCutDifference(staggered_grid, cut_grid, max_loaded_blocks, 2, one_layer_cut.ranges);
  const bool is_named = named.has_value() && named->contains("one layer for two widths");
  EXPECT_TRUE(is_named) << named.value_or("");
  counts.apply_one_layer_not_named_count += is_named ? 0 : 1;
}

// Checks that one block more per range does not fit: some range of grid::BuildRanges at n + 1 loads too many blocks.
void CheckNextLargerCutDoesNotFit(
    const grid::StaggeredGrid& staggered_grid,
    const BatchCutGrid& cut_grid,
    const AppliedCut& cut,
    CutLimits limits,
    Counts& counts
) {
  if (cut.blocks_per_range >= staggered_grid.all_blocks().block_count) {
    return;
  }
  const auto larger_ranges = grid::BuildRanges(staggered_grid, cut.blocks_per_range + 1);
  ASSERT_TRUE(larger_ranges.has_value());
  const bool is_one_range_too_big = std::ranges::any_of(*larger_ranges, [&](const grid::CellBlockRange& range) {
    return FindLoadedBlocks(cut_grid, BatchBorderRule::kReadBlocks, range, limits.width_count).size()
        > limits.max_loaded_blocks;
  });
  EXPECT_TRUE(is_one_range_too_big);
  counts.apply_not_largest_count += is_one_range_too_big ? 0 : 1;
}

// Checks that, where the reference has no cut, ApplySolveBatches fails with kRunOnCallFailed, the blocks needed above
// the limit.
void CheckNoCutIsRunOnCallFailed(const AppliedCut& cut, CutLimits limits) {
  EXPECT_FALSE(cut.is_applied);
  EXPECT_EQ(cut.failure.error, PressureError::kRunOnCallFailed);
  EXPECT_EQ(cut.failure.limit, static_cast<double>(limits.max_loaded_blocks));
  EXPECT_GT(cut.failure.magnitude, cut.failure.limit);
}

// Checks the cut of ApplySolveBatches for one grid at one number of widths: it equals the reference cut (a failure when
// the reference has none), its ranges are in order, cover each block once and fit with their stacked border, and one
// block more per range does not fit. At two widths, also the rejected one-layer cut.
void CheckApplySolveBatches(
    const grid::StaggeredGrid& staggered_grid,
    const BatchCutGrid& cut_grid,
    const std::vector<grid::CellBlockRange>& reference,
    CutLimits limits,
    Counts& counts
) {
  const AppliedCut cut = ApplyCut(staggered_grid, limits.max_loaded_blocks, limits.width_count);
  if (limits.width_count == 2) {
    CheckOneLayerForTwoWidthsIsNamed(staggered_grid, cut_grid, limits.max_loaded_blocks, cut, counts);
  }
  if (reference.empty()) {
    CheckNoCutIsRunOnCallFailed(cut, limits);
    return;
  }
  ASSERT_TRUE(cut.is_applied);
  const std::optional<std::string> difference =
      FindFirstBatchCutDifference(staggered_grid, cut_grid, limits.max_loaded_blocks, limits.width_count, cut.ranges);
  EXPECT_FALSE(difference.has_value()) << difference.value_or("");
  counts.apply_failing_count += difference.has_value() ? 1 : 0;
  CheckReferenceCut(staggered_grid, cut_grid, cut.ranges, limits);
  CheckNextLargerCutDoesNotFit(staggered_grid, cut_grid, cut, limits, counts);
}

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
    CheckApplySolveBatches(staggered_grid, cut_grid, reference, limits, counts);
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

TEST(ApplySolveBatches, RangesCoverEveryBlockOnceAndFit) {
  // 100 random grids, max loaded 3 * CountBlocksInLargestLayer, one and two widths: the cut of ApplySolveBatches equals
  // the reference cut (a failure of kRunOnCallFailed where the reference has none), its ranges are in order, cover each
  // block once, and each with its stacked border holds at most max_loaded_blocks.
  const auto& [one_width_counts, two_width_counts] = FindCountsWithProduction();
  EXPECT_EQ(one_width_counts.apply_failing_count + two_width_counts.apply_failing_count, 0);
  EXPECT_GT(one_width_counts.grid_with_cut_count, 0);
  EXPECT_GT(two_width_counts.grid_with_cut_count, 0);
}

TEST(ApplySolveBatches, LargestRangeIsChosen) {
  // One block more per range would not fit: some range of grid::BuildRanges at n + 1 loads more than max_loaded_blocks.
  const auto& [one_width_counts, two_width_counts] = FindCountsWithProduction();
  EXPECT_EQ(one_width_counts.apply_not_largest_count + two_width_counts.apply_not_largest_count, 0);
}

TEST(ApplySolveBatches, OneLayerForTwoWidths_DiffersFromTheCutAndIsNamed) {
  // On these 100 grids the cut of one layer differs from the cut of two widths only where no two-width cut exists, so
  // the counts below only show that the checker names it; the fixed column of EightBlockColumnInFiveLoaded carries the
  // reject.
  const auto& [one_width_counts, two_width_counts] = FindCountsWithProduction();
  EXPECT_GT(two_width_counts.apply_one_layer_differs_count, 0);
  EXPECT_EQ(two_width_counts.apply_one_layer_not_named_count, 0);
  EXPECT_EQ(one_width_counts.apply_one_layer_differs_count, 0);
}

// The active cells of a column of 4 x 4 x `cell_layer_count` size-level-0 cells, in no order the grid depends on.
std::vector<grid::CellId> BuildColumnCells(std::int32_t cell_layer_count) {
  std::vector<grid::CellId> cells;
  for (std::int32_t layer_z = 0; layer_z < cell_layer_count; ++layer_z) {
    for (std::int32_t cell_y = 0; cell_y < 4; ++cell_y) {
      for (std::int32_t cell_x = 0; cell_x < 4; ++cell_x) {
        cells.push_back(grid::ToCellId(grid::SizeLevel{0}, {.x = cell_x, .y = cell_y, .z = layer_z}));
      }
    }
  }
  return cells;
}

// The fixed column that carries the reject of one layer for two widths: 8 blocks, one in each layer, as
// solve_batches.test.cc builds it, with a loaded piece of 5 blocks. At two widths a range of one block loads 5, so the
// cut is 8 ranges of one block; one layer applied once lets a range of 4 blocks load 5, so it cuts {0, 4} and {4, 4}.
//
// On the 100 random grids above, the cut of one layer differs from the cut of two widths only where no two-width cut
// exists, so those grids do not show a one-layer cut that is wrong and still a cut; this column does.
TEST(ApplySolveBatches, EightBlockColumnInFiveLoaded_OneLayerForTwoWidthsIsNamed) {
  constexpr std::uint32_t kLoadedBlocks = 5;
  constexpr std::int32_t kColumnHeightInCells = 4 * 8;
  const std::expected<grid::TestGrid, grid::GridFailure> column =
      BuildTallBoxGrid(RunOn::kCpu, 0.1, {.x = 4, .y = 4, .z = kColumnHeightInCells});
  ASSERT_TRUE(column.has_value());
  const grid::StaggeredGrid& staggered_grid = column->grid;
  ASSERT_EQ(staggered_grid.all_blocks().block_count, 8U);
  const grid::GridFrame frame = {
      .origin = {.x = 0.0, .y = 0.0, .z = 0.0},
      .biggest_cell_width = 0.1,
      .size_level_count = 1,
  };
  const grid::GeometricGrid geometry(frame, BuildColumnCells(kColumnHeightInCells));
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  const BatchCutGrid cut_grid = BuildBatchCutGrid(geometry, tables);
  const std::vector<grid::CellBlockRange> reference =
      FindBatchCut(staggered_grid, cut_grid, BatchBorderRule::kReadBlocks, kLoadedBlocks, 2);
  ASSERT_EQ(reference.size(), 8U);
  const AppliedCut two_width_cut = ApplyCut(staggered_grid, kLoadedBlocks, 2);
  ASSERT_TRUE(two_width_cut.is_applied);
  EXPECT_TRUE(ComputeIsSameCut(two_width_cut.ranges, reference));
  const AppliedCut one_layer_cut = ApplyCut(staggered_grid, kLoadedBlocks, 1);
  ASSERT_TRUE(one_layer_cut.is_applied);
  EXPECT_EQ(one_layer_cut.ranges.size(), 2U);
  EXPECT_FALSE(ComputeIsSameCut(one_layer_cut.ranges, reference));
  const std::optional<std::string> named =
      FindFirstBatchCutDifference(staggered_grid, cut_grid, kLoadedBlocks, 2, one_layer_cut.ranges);
  ASSERT_TRUE(named.has_value());
  EXPECT_TRUE(named->contains("one layer for two widths")) << *named;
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
