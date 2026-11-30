#include "fluidity/particles/testing/loaded_groups_reference.h"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "fluidity/grid/find_cell_at.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles_snapshot.h"

namespace fluidity::particles {
namespace {

std::string ToText(std::uint64_t value) {
  return std::to_string(value);
}

// The whole-grid block that holds the cell of `position_when_grouped`, or kNoIndex for a position in no active cell
// (a committed grouping holds none).
std::uint32_t
FindBlockOfParticle(const grid::GridTables& whole, const ParticlesSnapshot::Material& material, std::size_t particle) {
  const grid::CellPlaceIndex cell_place = grid::FindCellAt(whole, material.position_when_grouped[particle]);
  if (cell_place.value == grid::kNoIndex) {
    return grid::kNoIndex;
  }
  return grid::ToCellBlockIndex(cell_place).value;
}

}  // namespace

std::vector<std::vector<std::uint64_t>> BuildLoadedIdsReference(
    const grid::GridTables& whole,
    std::span<const grid::CellBlockIndex> piece_map,
    const ParticlesSnapshot& whole_snapshot,
    std::size_t material_index
) {
  assert(material_index < whole_snapshot.materials.size());
  const ParticlesSnapshot::Material& material = whole_snapshot.materials[material_index];
  assert(material.position_when_grouped.size() == material.particle_count);
  std::vector<std::uint32_t> block_of_particle(material.particle_count);
  for (std::size_t particle = 0; particle < material.particle_count; ++particle) {
    block_of_particle[particle] = FindBlockOfParticle(whole, material, particle);
  }
  std::vector<std::vector<std::uint64_t>> ids_of_piece_block(piece_map.size());
  for (std::size_t piece_block = 0; piece_block < piece_map.size(); ++piece_block) {
    assert(piece_map[piece_block].value < whole.block_count);
    for (std::size_t particle = 0; particle < material.particle_count; ++particle) {
      if (block_of_particle[particle] == piece_map[piece_block].value) {
        ids_of_piece_block[piece_block].push_back(material.id[particle]);
      }
    }
  }
  return ids_of_piece_block;
}

std::vector<std::uint64_t> BuildWrittenBackIdsReference(
    const grid::GridTables& whole,
    grid::CellBlockRange range_in_whole_grid,
    const ParticlesSnapshot& whole_snapshot,
    std::size_t material_index
) {
  assert(material_index < whole_snapshot.materials.size());
  assert(std::uint64_t{range_in_whole_grid.first_block} + range_in_whole_grid.block_count <= whole.block_count);
  const ParticlesSnapshot::Material& material = whole_snapshot.materials[material_index];
  assert(material.position_when_grouped.size() == material.particle_count);
  std::vector<std::uint64_t> written_back_ids;
  for (std::size_t particle = 0; particle < material.particle_count; ++particle) {
    const std::uint32_t block = FindBlockOfParticle(whole, material, particle);
    const bool is_in_range = block != grid::kNoIndex && block >= range_in_whole_grid.first_block
        && block - range_in_whole_grid.first_block < range_in_whole_grid.block_count;
    if (is_in_range) {
      written_back_ids.push_back(material.id[particle]);
    }
  }
  return written_back_ids;
}

std::string
FindFirstLoadedDifference(const std::vector<std::vector<std::uint64_t>>& expected, const ParticleFields& loaded) {
  const std::size_t expected_block_count = expected.size();
  std::size_t expected_particle_count = 0;
  for (const std::vector<std::uint64_t>& ids_of_block : expected) {
    expected_particle_count += ids_of_block.size();
  }
  if (loaded.cell_blocks.block_count != expected_block_count) {
    return "block count is " + ToText(loaded.cell_blocks.block_count) + ", expected " + ToText(expected_block_count);
  }
  if (loaded.cell_blocks.first_block != 0) {
    return "first_block is " + ToText(loaded.cell_blocks.first_block) + ", expected 0";
  }
  if (loaded.particle_count != expected_particle_count) {
    return "particle count is " + ToText(loaded.particle_count) + ", expected " + ToText(expected_particle_count);
  }
  if (loaded.group_begin == nullptr) {
    return "group_begin is null";
  }
  std::uint64_t expected_begin = 0;
  for (std::size_t block = 0; block <= expected_block_count; ++block) {
    if (loaded.group_begin[block] != expected_begin) {
      const std::string meaning = block < expected_block_count ? "the begin of block " + ToText(block)
                                                               : std::string("the end of the last block");
      return "group_begin[" + ToText(block) + "] is " + ToText(loaded.group_begin[block]) + ", expected "
          + ToText(expected_begin) + " (" + meaning + ")";
    }
    if (block < expected_block_count) {
      expected_begin += expected[block].size();
    }
  }
  if (loaded.id == nullptr && expected_particle_count > 0) {
    return "id is null";
  }
  std::size_t index = 0;
  for (std::size_t block = 0; block < expected_block_count; ++block) {
    for (const std::uint64_t expected_id : expected[block]) {
      if (loaded.id[index] != expected_id) {
        return "id[" + ToText(index) + "] is " + ToText(loaded.id[index]) + ", expected " + ToText(expected_id)
            + " (block " + ToText(block) + ")";
      }
      ++index;
    }
  }
  return {};
}

}  // namespace fluidity::particles
