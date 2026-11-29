#include "fluidity/particles/testing/grouping_reference.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/vec3.h"
#include "fluidity/grid/find_cell_at.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/particles/particle_fields.h"

namespace fluidity::particles {
namespace {

constexpr std::size_t kPlacesPerBlock = grid::kCellPlacesPerBlock;

std::string ToText(std::uint64_t value) {
  return std::to_string(value);
}

// The sentence for a table entry that differs.
std::string BuildEntryText(const std::string& table, std::size_t index, std::uint64_t found, std::uint64_t expected) {
  return table + "[" + ToText(index) + "] is " + ToText(found) + ", expected " + ToText(expected);
}

// The block that holds grouped index `index` and the cell place inside it, from the expected tables.
std::string BuildLocationText(const GroupedParticles& expected, std::size_t index) {
  const auto next_group = std::ranges::upper_bound(expected.group_begin, index);
  const std::size_t block = static_cast<std::size_t>(next_group - expected.group_begin.begin()) - 1;
  const std::uint64_t offset_in_group = index - expected.group_begin[block];
  const auto first_place = expected.cell_begin.begin() + static_cast<std::ptrdiff_t>(block * kPlacesPerBlock);
  const auto next_place = std::upper_bound(first_place, first_place + kPlacesPerBlock, offset_in_group);
  const std::size_t place = static_cast<std::size_t>(next_place - first_place) - 1;
  return "block " + ToText(block) + ", cell place " + ToText(place);
}

}  // namespace

GroupedParticles BuildGroupingReference(
    const grid::GridTables& tables,
    std::span<const Vec3> position,
    std::span<const std::uint64_t> id,
    std::span<const std::uint8_t> removal_mark
) {
  assert(position.size() == id.size());
  assert(position.size() == removal_mark.size());
  const std::size_t block_count = tables.block_count;
  std::uint64_t lowest_outside_grid_id = 0;

  // The kept particles that lie in a cell, each as (cell place, id).
  std::vector<std::pair<std::uint32_t, std::uint64_t>> place_and_id;
  for (std::size_t particle = 0; particle < position.size(); ++particle) {
    if (removal_mark[particle] != 0) {
      continue;
    }
    const grid::CellPlaceIndex cell_place = grid::FindCellAt(tables, position[particle]);
    if (cell_place.value == grid::kNoIndex) {
      if (lowest_outside_grid_id == 0 || id[particle] < lowest_outside_grid_id) {
        lowest_outside_grid_id = id[particle];
      }
      continue;
    }
    place_and_id.emplace_back(cell_place.value, id[particle]);
  }
  std::ranges::stable_sort(place_and_id);

  // Particles in each cell place, then the begin of each cell place inside its block and of each block.
  std::vector<std::uint32_t> particles_in_place(block_count * kPlacesPerBlock, 0);
  for (const auto& [cell_place, particle_id] : place_and_id) {
    ++particles_in_place[cell_place];
  }
  GroupedParticles grouped;
  grouped.lowest_outside_grid_id = lowest_outside_grid_id;
  grouped.group_begin.assign(block_count + 1, 0);
  grouped.cell_begin.assign(block_count * kPlacesPerBlock, 0);
  for (std::size_t block = 0; block < block_count; ++block) {
    std::uint32_t particles_before_place = 0;
    for (std::size_t place = 0; place < kPlacesPerBlock; ++place) {
      grouped.cell_begin[(block * kPlacesPerBlock) + place] = particles_before_place;
      particles_before_place += particles_in_place[(block * kPlacesPerBlock) + place];
    }
    grouped.group_begin[block + 1] = grouped.group_begin[block] + particles_before_place;
  }
  for (const auto& [cell_place, particle_id] : place_and_id) {
    grouped.id.push_back(particle_id);
  }
  return grouped;
}

std::string FindFirstGroupingDifference(const GroupedParticles& expected, const ParticleFields& actual) {
  const std::size_t expected_block_count = expected.group_begin.empty() ? 0 : expected.group_begin.size() - 1;
  if (actual.cell_blocks.block_count != expected_block_count) {
    return "block count is " + ToText(actual.cell_blocks.block_count) + ", expected " + ToText(expected_block_count);
  }
  if (actual.cell_blocks.first_block != 0) {
    return "first_block is " + ToText(actual.cell_blocks.first_block) + ", expected 0";
  }
  if (actual.particle_count != expected.id.size()) {
    return "particle count is " + ToText(actual.particle_count) + ", expected " + ToText(expected.id.size());
  }
  if (actual.group_begin == nullptr && !expected.group_begin.empty()) {
    return "group_begin is null";
  }
  for (std::size_t entry = 0; entry < expected.group_begin.size(); ++entry) {
    if (actual.group_begin[entry] != expected.group_begin[entry]) {
      return BuildEntryText("group_begin", entry, actual.group_begin[entry], expected.group_begin[entry])
          + " (the begin of block " + ToText(entry) + ")";
    }
  }
  if (actual.cell_begin == nullptr && !expected.cell_begin.empty()) {
    return "cell_begin is null";
  }
  for (std::size_t entry = 0; entry < expected.cell_begin.size(); ++entry) {
    if (actual.cell_begin[entry] != expected.cell_begin[entry]) {
      return BuildEntryText("cell_begin", entry, actual.cell_begin[entry], expected.cell_begin[entry]) + " (block "
          + ToText(entry / kPlacesPerBlock) + ", cell place " + ToText(entry % kPlacesPerBlock) + ")";
    }
  }
  if (actual.id == nullptr && !expected.id.empty()) {
    return "id is null";
  }
  for (std::size_t index = 0; index < expected.id.size(); ++index) {
    if (actual.id[index] != expected.id[index]) {
      return BuildEntryText("id", index, actual.id[index], expected.id[index]) + " ("
          + BuildLocationText(expected, index) + ")";
    }
  }
  return {};
}

}  // namespace fluidity::particles
