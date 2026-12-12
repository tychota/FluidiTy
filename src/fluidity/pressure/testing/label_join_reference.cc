#include "fluidity/pressure/testing/label_join_reference.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/grid/grid_ids.h"
#include "fluidity/pressure/testing/batch_cut_reference.h"

namespace fluidity::pressure {
namespace {

constexpr std::uint32_t kPlacesPerBlock = static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);

bool ComputeIsMember(const LabelGraph& graph, std::uint32_t place) {
  return place < graph.cell_place_count && place < graph.is_member.size() && graph.is_member[place] != 0;
}

// Finds the root of a place in the union-find, halving the path on the way.
std::uint32_t FindRoot(std::vector<std::uint32_t>& set_root, std::uint32_t place) {
  while (set_root[place] != place) {
    set_root[place] = set_root[set_root[place]];
    place = set_root[place];
  }
  return place;
}

bool ComputeIsInRange(grid::CellBlockRange range, std::uint32_t block) {
  return block >= range.first_block && block - range.first_block < range.block_count;
}

// Finds the index of the range that holds a block; the range count when none does.
std::size_t FindRangeOfBlock(std::span<const grid::CellBlockRange> ranges, std::uint32_t block) {
  for (std::size_t index = 0; index < ranges.size(); ++index) {
    if (ComputeIsInRange(ranges[index], block)) {
      return index;
    }
  }
  return ranges.size();
}

// Says whether every join pairs a label with itself, which joins nothing; true for no join.
bool ComputeIsEveryJoinASelfPair(std::span<const BatchLabelJoin> joins) {
  return std::ranges::all_of(joins, [](const BatchLabelJoin& join) {
    return join.first == join.second;
  });
}

// Marks, for each range, the blocks its batch loads at `width_count` widths: one byte per block of the grid.
std::vector<std::vector<std::uint8_t>>
FindLoadedMarks(const BatchCutGrid& cut_grid, std::span<const grid::CellBlockRange> ranges, std::uint32_t width_count) {
  std::vector<std::vector<std::uint8_t>> loaded_marks;
  loaded_marks.reserve(ranges.size());
  for (const grid::CellBlockRange& range : ranges) {
    std::vector<std::uint8_t> marks(cut_grid.read_blocks.bigger_block.size(), 0);
    for (const grid::CellBlockIndex loaded :
         FindLoadedBlocks(cut_grid, BatchBorderRule::kReadBlocks, range, width_count)) {
      marks.at(loaded.value) = 1;
    }
    loaded_marks.push_back(std::move(marks));
  }
  return loaded_marks;
}

// Finds the first bad input of the graph, as text; empty when the graph can be checked.
// A bad edge is a fault of the fixture, not of a list of joins: an edge between two members must join cells of one
// block, or cells of blocks of which one end's batch loads the other block, since the rule of the joins needs every
// edge between two ranges to be seen by the batch of at least one end. An edge with a non-member end is not checked.
std::optional<std::string> FindFirstBadInput(
    const LabelGraph& graph,
    const BatchCutGrid& cut_grid,
    std::span<const grid::CellBlockRange> ranges,
    std::uint32_t width_count
) {
  std::ostringstream text;
  const std::size_t expected_place_count = cut_grid.read_blocks.bigger_block.size() * grid::kCellPlacesPerBlock;
  if (graph.cell_place_count != expected_place_count) {
    text << "bad input to the reference: the graph has " << graph.cell_place_count << " cell places, the grid has "
         << expected_place_count;
    return text.str();
  }
  if (graph.is_member.size() != graph.cell_place_count) {
    text << "bad input to the reference: the member list has " << graph.is_member.size() << " entries, the graph has "
         << graph.cell_place_count << " cell places";
    return text.str();
  }
  const std::vector<std::vector<std::uint8_t>> loaded_marks = FindLoadedMarks(cut_grid, ranges, width_count);
  for (const LabelEdge& edge : graph.edges) {
    if (edge.place >= graph.cell_place_count || edge.neighbour_place >= graph.cell_place_count) {
      text << "bad input to the reference: edge (" << edge.place << ", " << edge.neighbour_place
           << ") has a place past the " << graph.cell_place_count << " cell places";
      return text.str();
    }
    if (!ComputeIsMember(graph, edge.place) || !ComputeIsMember(graph, edge.neighbour_place)) {
      continue;  // The labelling ignores an edge whose end is not a member.
    }
    const std::uint32_t block = edge.place / kPlacesPerBlock;
    const std::uint32_t neighbour_block = edge.neighbour_place / kPlacesPerBlock;
    if (block == neighbour_block) {
      continue;
    }
    const std::size_t range_index = FindRangeOfBlock(ranges, block);
    const std::size_t neighbour_range_index = FindRangeOfBlock(ranges, neighbour_block);
    if (range_index >= ranges.size() || neighbour_range_index >= ranges.size()) {
      continue;  // A block in no range is named by the check of the labels.
    }
    const bool is_seen_by_first_end = loaded_marks[range_index][neighbour_block] != 0;
    const bool is_seen_by_second_end = loaded_marks[neighbour_range_index][block] != 0;
    if (!is_seen_by_first_end && !is_seen_by_second_end) {
      text << "bad input to the reference: edge (" << edge.place << ", " << edge.neighbour_place
           << ") is seen by no batch: block " << neighbour_block << " is not loaded by the batch of block " << block
           << ", and block " << block << " is not loaded by the batch of block " << neighbour_block;
      return text.str();
    }
  }
  return std::nullopt;
}

}  // namespace

std::vector<std::uint32_t> FindWholeGridLabels(const LabelGraph& graph) {
  std::vector<std::uint32_t> set_root(graph.cell_place_count);
  for (std::uint32_t place = 0; place < graph.cell_place_count; ++place) {
    set_root[place] = place;
  }
  for (const LabelEdge& edge : graph.edges) {
    if (!ComputeIsMember(graph, edge.place) || !ComputeIsMember(graph, edge.neighbour_place)) {
      continue;
    }
    const std::uint32_t root = FindRoot(set_root, edge.place);
    const std::uint32_t neighbour_root = FindRoot(set_root, edge.neighbour_place);
    // The smaller root stays the root, so a root is the smallest place of its set.
    set_root[std::max(root, neighbour_root)] = std::min(root, neighbour_root);
  }
  std::vector<std::uint32_t> labels(graph.cell_place_count, kNoLabel);
  for (std::uint32_t place = 0; place < graph.cell_place_count; ++place) {
    if (ComputeIsMember(graph, place)) {
      labels[place] = FindRoot(set_root, place);
    }
  }
  return labels;
}

BatchLabels FindBatchLabels(
    const LabelGraph& graph,
    const BatchCutGrid& cut_grid,
    grid::CellBlockRange range,
    std::uint32_t width_count
) {
  BatchLabels batch;
  batch.range = range;
  batch.loaded_blocks = FindLoadedBlocks(cut_grid, BatchBorderRule::kReadBlocks, range, width_count);
  std::vector<std::uint8_t> is_loaded_block(cut_grid.read_blocks.bigger_block.size(), 0);
  for (const grid::CellBlockIndex block : batch.loaded_blocks) {
    is_loaded_block.at(block.value) = 1;
  }
  const auto is_loaded_member = [&](std::uint32_t place) {
    return ComputeIsMember(graph, place) && is_loaded_block.at(place / kPlacesPerBlock) != 0;
  };
  batch.label_of_place.assign(graph.cell_place_count, kNoLabel);
  for (std::uint32_t place = 0; place < graph.cell_place_count; ++place) {
    if (is_loaded_member(place)) {
      batch.label_of_place[place] = place;
    }
  }
  bool has_changed = true;
  while (has_changed) {
    has_changed = false;
    for (const LabelEdge& edge : graph.edges) {
      if (!is_loaded_member(edge.place) || !is_loaded_member(edge.neighbour_place)) {
        continue;
      }
      const std::uint32_t smaller_label =
          std::min(batch.label_of_place[edge.place], batch.label_of_place[edge.neighbour_place]);
      for (const std::uint32_t end_place : {edge.place, edge.neighbour_place}) {
        if (batch.label_of_place[end_place] != smaller_label) {
          batch.label_of_place[end_place] = smaller_label;
          has_changed = true;
        }
      }
    }
  }
  return batch;
}

std::vector<BatchLabelJoin> FindBatchJoins(
    const LabelGraph& graph,
    const BatchCutGrid& cut_grid,
    std::span<const grid::CellBlockRange> ranges,
    std::uint32_t width_count,
    JoinSource source
) {
  std::vector<BatchLabels> batches;
  batches.reserve(ranges.size());
  for (const grid::CellBlockRange& range : ranges) {
    batches.push_back(FindBatchLabels(graph, cut_grid, range, width_count));
  }
  std::vector<BatchLabelJoin> joins;
  for (const BatchLabels& batch : batches) {
    for (std::uint32_t place = 0; place < graph.cell_place_count; ++place) {
      const std::uint32_t label = batch.label_of_place[place];
      if (label == kNoLabel) {
        continue;
      }
      const std::uint32_t block = place / kPlacesPerBlock;
      const bool is_range_cell = ComputeIsInRange(batch.range, block);
      if (source == JoinSource::kRangeCellsOnly) {
        if (is_range_cell) {
          joins.push_back({.first = label, .second = label});
        }
        continue;
      }
      if (is_range_cell) {
        continue;
      }
      const std::size_t owner = FindRangeOfBlock(ranges, block);
      if (owner < batches.size()) {
        joins.push_back({.first = label, .second = batches[owner].label_of_place[place]});
      }
    }
  }
  return joins;
}

std::vector<std::uint32_t> ComputeFinalLabels(std::span<const BatchLabelJoin> joins, std::uint32_t label_count) {
  std::vector<std::uint32_t> final_label(label_count);
  for (std::uint32_t label = 0; label < label_count; ++label) {
    final_label[label] = label;
  }
  bool has_changed = true;
  while (has_changed) {
    has_changed = false;
    for (const BatchLabelJoin& join : joins) {
      if (join.first >= label_count || join.second >= label_count) {
        continue;
      }
      const std::uint32_t smaller_label = std::min(final_label[join.first], final_label[join.second]);
      for (const std::uint32_t label : {join.first, join.second}) {
        if (final_label[label] != smaller_label) {
          final_label[label] = smaller_label;
          has_changed = true;
        }
      }
    }
  }
  return final_label;
}

std::optional<std::string> FindFirstLabelJoinDifference(
    const LabelGraph& graph,
    const BatchCutGrid& cut_grid,
    std::span<const grid::CellBlockRange> ranges,
    std::uint32_t width_count,
    std::span<const BatchLabelJoin> actual_joins
) {
  std::optional<std::string> bad_input = FindFirstBadInput(graph, cut_grid, ranges, width_count);
  if (bad_input.has_value()) {
    return bad_input;
  }
  std::ostringstream text;
  for (const BatchLabelJoin& join : actual_joins) {
    if (join.first >= graph.cell_place_count || join.second >= graph.cell_place_count) {
      text << "a join (" << join.first << ", " << join.second << ") has a label past the " << graph.cell_place_count
           << " cell places";
      return text.str();
    }
  }
  const std::vector<std::uint32_t> whole_labels = FindWholeGridLabels(graph);
  const std::vector<std::uint32_t> final_label = ComputeFinalLabels(actual_joins, graph.cell_place_count);
  std::vector<BatchLabels> batches;
  batches.reserve(ranges.size());
  for (const grid::CellBlockRange& range : ranges) {
    batches.push_back(FindBatchLabels(graph, cut_grid, range, width_count));
  }
  bool has_difference = false;
  for (std::uint32_t place = 0; place < graph.cell_place_count && !has_difference; ++place) {
    if (whole_labels[place] == kNoLabel) {
      continue;
    }
    const std::size_t owner = FindRangeOfBlock(ranges, place / kPlacesPerBlock);
    if (owner >= batches.size()) {
      text << "place " << place << " is in no range";
      return text.str();
    }
    const std::uint32_t batch_label = batches[owner].label_of_place[place];
    const std::uint32_t joined_label = final_label[batch_label];
    if (joined_label == whole_labels[place]) {
      continue;
    }
    has_difference = true;
    const std::uint32_t whole_label = whole_labels[place];
    text << "place " << place << ": the whole-grid label is " << whole_label << ", the joined label is "
         << joined_label;
    if (joined_label > whole_label) {
      // The smallest place of the set is in its own batch, which labels it with its own place.
      const std::size_t smallest_owner = FindRangeOfBlock(ranges, whole_label / kPlacesPerBlock);
      text << "; set " << whole_label << " split across batches: label " << whole_label << " (batch " << smallest_owner
           << ") and label " << batch_label << " (batch " << owner << ") are not joined";
    } else {
      text << "; sets merged: label " << batch_label << " (batch " << owner << ") of the set " << whole_label
           << " is joined with the label " << joined_label << " of another set";
    }
  }
  if (!has_difference) {
    return std::nullopt;
  }
  const std::vector<BatchLabelJoin> reference_joins =
      FindBatchJoins(graph, cut_grid, ranges, width_count, JoinSource::kBorderCells);
  text << "; " << actual_joins.size() << " joins, the reference has " << reference_joins.size();
  if (ComputeIsEveryJoinASelfPair(actual_joins)) {
    text << "; joins from range cells only";
  }
  return text.str();
}

}  // namespace fluidity::pressure
