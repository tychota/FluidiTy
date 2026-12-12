#include "fluidity/pressure/testing/batch_cut_reference.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <sstream>
#include <string>
#include <vector>

#include "fluidity/grid/border_block_steps.h"
#include "fluidity/grid/cell_block_range.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"

namespace fluidity::pressure {
namespace {

// Finds the block holding a cell from the ids alone; grid::kNoIndex when no block has that id.
std::uint32_t FindBlockOfId(const std::map<std::uint64_t, std::uint32_t>& block_of_id, grid::CellBlockId id) {
  const auto found = block_of_id.find(id.value);
  return found == block_of_id.end() ? grid::kNoIndex : found->second;
}

std::vector<std::uint32_t> ToSortedList(const std::set<std::uint32_t>& blocks) {
  std::vector<std::uint32_t> list;
  list.reserve(blocks.size());
  for (const std::uint32_t block : blocks) {
    list.push_back(block);
  }
  return list;
}

std::vector<grid::CellBlockIndex> ToIndexes(const std::set<std::uint32_t>& blocks) {
  std::vector<grid::CellBlockIndex> indexes;
  indexes.reserve(blocks.size());
  for (const std::uint32_t block : blocks) {
    indexes.push_back({.value = block});
  }
  return indexes;
}

// Says whether every range of the cut of n blocks per range loads at most limits.max_loaded_blocks blocks.
bool ComputeDoesCutFit(
    const grid::StaggeredGrid& grid,
    const BatchCutGrid& cut_grid,
    BatchBorderRule rule,
    CutLimits limits,
    std::uint32_t blocks_per_range
) {
  const auto ranges = grid::BuildRanges(grid, blocks_per_range);
  if (!ranges.has_value()) {
    return false;
  }
  return std::ranges::all_of(*ranges, [&](const grid::CellBlockRange& range) {
    return FindLoadedBlocks(cut_grid, rule, range, limits.width_count).size() <= limits.max_loaded_blocks;
  });
}

std::string ToRangeText(const grid::CellBlockRange& range) {
  std::ostringstream text;
  text << "{first " << range.first_block << ", count " << range.block_count << "}";
  return text.str();
}

}  // namespace

bool ComputeIsSameCut(std::span<const grid::CellBlockRange> first, std::span<const grid::CellBlockRange> second) {
  return std::ranges::equal(first, second, [](const grid::CellBlockRange& a, const grid::CellBlockRange& b) {
    return a.first_block == b.first_block && a.block_count == b.block_count;
  });
}

BatchCutGrid BuildBatchCutGrid(const grid::GeometricGrid& geometry, const grid::GridTables& tables) {
  const std::span<const grid::CellBlockId> block_ids(tables.block_ids, tables.block_count);
  std::map<std::uint64_t, std::uint32_t> block_of_id;
  for (std::size_t block = 0; block < block_ids.size(); ++block) {
    block_of_id.emplace(block_ids[block].value, static_cast<std::uint32_t>(block));
  }
  const auto find_block_of_cell = [&block_of_id](grid::CellId cell) {
    const std::uint32_t block = FindBlockOfId(block_of_id, grid::ToCellBlockId(cell));
    EXPECT_NE(block, grid::kNoIndex) << "no block for the cell " << cell.value;
    return block;
  };
  std::vector<std::set<std::uint32_t>> touching(block_ids.size());
  std::vector<std::set<std::uint32_t>> same_size_level(block_ids.size());
  for (const grid::CellId cell : geometry.ActiveCells()) {
    const std::uint32_t own_block = find_block_of_cell(cell);
    if (own_block == grid::kNoIndex) {
      continue;
    }
    for (const grid::CellId other : geometry.TouchingCells(cell)) {
      const std::uint32_t other_block = find_block_of_cell(other);
      if (other_block == grid::kNoIndex) {
        continue;
      }
      touching.at(own_block).insert(other_block);
      if (grid::ToSizeLevel(other) == grid::ToSizeLevel(cell)) {
        same_size_level.at(own_block).insert(other_block);
      }
    }
  }
  BatchCutGrid cut_grid;
  cut_grid.read_blocks = grid::BuildGeometricReadBlocks(geometry, tables);
  for (std::size_t block = 0; block < block_ids.size(); ++block) {
    cut_grid.touching_blocks.push_back(ToSortedList(touching.at(block)));
    cut_grid.same_size_level_touching_blocks.push_back(ToSortedList(same_size_level.at(block)));
  }
  return cut_grid;
}

std::vector<grid::CellBlockIndex>
FindBatchBorder(const BatchCutGrid& cut_grid, BatchBorderRule rule, std::span<const grid::CellBlockIndex> blocks) {
  if (rule == BatchBorderRule::kReadBlocks || rule == BatchBorderRule::kOneLayerForTwoWidths) {
    return grid::FindBorderGeometrically(cut_grid.read_blocks, blocks, grid::BorderWidth::kTouchingCells);
  }
  // The wrong rules: the blocks of the touching cells, with every bigger block of the set and of each block read.
  const std::vector<std::vector<std::uint32_t>>& read_blocks =
      rule == BatchBorderRule::kSameSizeLevelOnly ? cut_grid.same_size_level_touching_blocks : cut_grid.touching_blocks;
  std::set<std::uint32_t> in_set;
  for (const grid::CellBlockIndex block : blocks) {
    in_set.insert(block.value);
  }
  std::set<std::uint32_t> read_with_bigger = in_set;
  for (const std::uint32_t block : in_set) {
    for (const std::uint32_t read_block : read_blocks.at(block)) {
      read_with_bigger.insert(read_block);
    }
  }
  std::vector<std::uint32_t> waiting;
  waiting.reserve(read_with_bigger.size());
  for (const std::uint32_t block : read_with_bigger) {
    waiting.push_back(block);
  }
  while (!waiting.empty()) {
    const std::uint32_t bigger = cut_grid.read_blocks.bigger_block.at(waiting.back());
    waiting.pop_back();
    if (bigger != grid::kNoIndex && read_with_bigger.insert(bigger).second) {
      waiting.push_back(bigger);
    }
  }
  std::set<std::uint32_t> border;
  for (const std::uint32_t block : read_with_bigger) {
    if (!in_set.contains(block)) {
      border.insert(block);
    }
  }
  return ToIndexes(border);
}

std::vector<grid::CellBlockIndex> FindLoadedBlocks(
    const BatchCutGrid& cut_grid,
    BatchBorderRule rule,
    grid::CellBlockRange range,
    std::uint32_t width_count
) {
  std::vector<grid::CellBlockIndex> loaded;
  loaded.reserve(range.block_count);
  for (std::uint32_t block = 0; block < range.block_count; ++block) {
    loaded.push_back({.value = range.first_block + block});
  }
  const std::uint32_t applied_widths =
      rule == BatchBorderRule::kOneLayerForTwoWidths ? std::min(width_count, 1U) : width_count;
  for (std::uint32_t width = 0; width < applied_widths; ++width) {
    const std::vector<grid::CellBlockIndex> border = FindBatchBorder(cut_grid, rule, loaded);
    loaded.reserve(loaded.size() + border.size());
    for (const grid::CellBlockIndex border_block : border) {
      loaded.push_back(border_block);
    }
    std::ranges::sort(loaded, {}, &grid::CellBlockIndex::value);
  }
  return loaded;
}

std::optional<std::uint32_t> FindLargestBlocksPerRange(
    const grid::StaggeredGrid& grid,
    const BatchCutGrid& cut_grid,
    BatchBorderRule rule,
    std::uint32_t max_loaded_blocks,
    std::uint32_t width_count
) {
  const std::uint32_t block_count = grid.all_blocks().block_count;
  for (std::uint32_t blocks_per_range = block_count; blocks_per_range >= 1; --blocks_per_range) {
    if (ComputeDoesCutFit(
            grid,
            cut_grid,
            rule,
            {.max_loaded_blocks = max_loaded_blocks, .width_count = width_count},
            blocks_per_range
        )) {
      return blocks_per_range;
    }
  }
  return std::nullopt;
}

std::optional<std::uint32_t> FindLargestBlocksPerRangeByBisection(
    const grid::StaggeredGrid& grid,
    const BatchCutGrid& cut_grid,
    BatchBorderRule rule,
    std::uint32_t max_loaded_blocks,
    std::uint32_t width_count
) {
  const CutLimits limits = {.max_loaded_blocks = max_loaded_blocks, .width_count = width_count};
  if (!ComputeDoesCutFit(grid, cut_grid, rule, limits, 1)) {
    return std::nullopt;
  }
  std::uint32_t fits = 1;
  std::uint32_t too_big = grid.all_blocks().block_count + 1;
  while (too_big - fits > 1) {
    const std::uint32_t middle = fits + ((too_big - fits) / 2);
    if (ComputeDoesCutFit(grid, cut_grid, rule, limits, middle)) {
      fits = middle;
    } else {
      too_big = middle;
    }
  }
  return fits;
}

std::vector<grid::CellBlockRange> FindBatchCut(
    const grid::StaggeredGrid& grid,
    const BatchCutGrid& cut_grid,
    BatchBorderRule rule,
    std::uint32_t max_loaded_blocks,
    std::uint32_t width_count
) {
  const std::optional<std::uint32_t> largest =
      FindLargestBlocksPerRange(grid, cut_grid, rule, max_loaded_blocks, width_count);
  if (!largest.has_value()) {
    return {};
  }
  const auto ranges = grid::BuildRanges(grid, *largest);
  return ranges.has_value() ? *ranges : std::vector<grid::CellBlockRange>{};
}

std::optional<std::string> FindFirstBatchCutDifference(
    const grid::StaggeredGrid& grid,
    const BatchCutGrid& cut_grid,
    std::uint32_t max_loaded_blocks,
    std::uint32_t width_count,
    std::span<const grid::CellBlockRange> actual_ranges
) {
  const std::vector<grid::CellBlockRange> reference =
      FindBatchCut(grid, cut_grid, BatchBorderRule::kReadBlocks, max_loaded_blocks, width_count);
  if (ComputeIsSameCut(reference, actual_ranges)) {
    return std::nullopt;
  }
  std::ostringstream text;
  if (reference.size() != actual_ranges.size()) {
    text << "the reference cut has " << reference.size() << " ranges, the actual cut " << actual_ranges.size();
  } else {
    for (std::size_t range = 0; range < reference.size(); ++range) {
      if (!ComputeIsSameCut(std::span(&reference[range], 1), actual_ranges.subspan(range, 1))) {
        text << "range " << range << ": the reference is " << ToRangeText(reference[range]) << ", the actual is "
             << ToRangeText(actual_ranges[range]);
        break;
      }
    }
  }
  const std::vector<grid::CellBlockRange> touching_cells_only =
      FindBatchCut(grid, cut_grid, BatchBorderRule::kTouchingCellsOnly, max_loaded_blocks, width_count);
  const std::vector<grid::CellBlockRange> same_size_level =
      FindBatchCut(grid, cut_grid, BatchBorderRule::kSameSizeLevelOnly, max_loaded_blocks, width_count);
  const std::vector<grid::CellBlockRange> one_layer =
      FindBatchCut(grid, cut_grid, BatchBorderRule::kOneLayerForTwoWidths, max_loaded_blocks, width_count);
  if (ComputeIsSameCut(touching_cells_only, actual_ranges)) {
    text << "; the actual cut is that of touching cells only";
  } else if (ComputeIsSameCut(same_size_level, actual_ranges)) {
    text << "; the actual cut is that of same size level only";
  } else if (ComputeIsSameCut(one_layer, actual_ranges)) {
    text << "; the actual cut is that of one layer for two widths";
  }
  return text.str();
}

}  // namespace fluidity::pressure
