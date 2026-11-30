#include "fluidity/particles/testing/loaded_groups_reference.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/grid/cell_block_range.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_piece.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/testing/grid_piece_support.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles_snapshot.h"
#include "fluidity/particles/testing/particles_support.h"

namespace fluidity::particles {
namespace {

using Lists = std::vector<std::vector<std::uint64_t>>;

constexpr grid::GridVersion kVersion{.value = 1};

// Arrays of loaded groups that a ParticleFields points at.
struct ArraysOfLoadedGroups {
  std::vector<std::uint64_t> id;
  std::vector<std::uint64_t> group_begin;

  [[nodiscard]] ParticleFields ToFields() const {
    ParticleFields fields;
    fields.cell_blocks = {.first_block = 0, .block_count = static_cast<std::uint32_t>(group_begin.size() - 1)};
    fields.particle_count = id.size();
    fields.id = id.data();
    fields.group_begin = group_begin.data();
    return fields;
  }
};

ArraysOfLoadedGroups ToArrays(const Lists& lists) {
  ArraysOfLoadedGroups arrays;
  arrays.group_begin.push_back(0);
  for (const std::vector<std::uint64_t>& ids_of_block : lists) {
    arrays.id.insert(arrays.id.end(), ids_of_block.begin(), ids_of_block.end());
    arrays.group_begin.push_back(arrays.id.size());
  }
  return arrays;
}

// A full snapshot of one material holding the six on three blocks in committed order (ids 2, 4, 6, 1, 3, 5), whose
// position_when_grouped is the position of each particle.
ParticlesSnapshot BuildSixSnapshot() {
  const std::vector<TestParticle> six = BuildSixOnThreeBlocks();
  const SixOnThreeBlocksGrouping hand = BuildSixOnThreeBlocksGrouping();
  ParticlesSnapshot snapshot;
  snapshot.is_full = true;
  ParticlesSnapshot::Material& material = snapshot.materials.emplace_back();
  material.particle_count = six.size();
  for (const std::uint64_t id : hand.grouped_ids) {
    material.id.push_back(id);
    material.position_when_grouped.push_back(six[id - 1].position);
  }
  return snapshot;
}

std::vector<grid::CellBlockIndex> BuildWholeMap() {
  return {{.value = 0}, {.value = 1}, {.value = 2}};
}

TEST(BuildLoadedIdsReference, SixOnThreeBlocksWithRangeOnePlusBorder_GivesTheHandLists) {
  const auto built = BuildThreeBlockGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built.has_value());
  const auto piece = grid::BuildRangeWithBorder(built->grid, {.first_block = 1, .block_count = 1});
  ASSERT_TRUE(piece.has_value());
  ASSERT_EQ(piece->border_blocks.size(), 2U);
  EXPECT_EQ(piece->border_blocks[0].value, 0U);
  EXPECT_EQ(piece->border_blocks[1].value, 2U);
  std::optional<grid::PieceBuffersRoom> room = grid::BuildPieceBuffersRoom(3);
  ASSERT_TRUE(room.has_value());
  const std::expected<grid::GridPiece, grid::GridFailure> grid_piece =
      grid::BuildGridPiece(built->grid, piece->range, piece->border_blocks, room->buffers);
  ASSERT_TRUE(grid_piece.has_value());
  const Lists lists = BuildLoadedIdsReference(
      built->grid.tables(RunOn::kCpu),
      grid_piece->block_in_whole_grid(),
      BuildSixSnapshot(),
      0
  );
  EXPECT_EQ(lists, (Lists{{2, 4, 6}, {1}, {3, 5}}));
}

TEST(BuildLoadedIdsReference, ABlockOutOfOrderOrWithNoParticle_KeepsThePieceOrder) {
  const auto built = BuildThreeBlockGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built.has_value());
  const std::vector<grid::CellBlockIndex> map{{.value = 2}, {.value = 0}};
  ParticlesSnapshot snapshot = BuildSixSnapshot();
  EXPECT_EQ(BuildLoadedIdsReference(built->grid.tables(RunOn::kCpu), map, snapshot, 0), (Lists{{3, 5}, {2, 4, 6}}));
  // Without the particles of block 1 its list is empty.
  ParticlesSnapshot::Material& material = snapshot.materials[0];
  material.id = {2, 4, 6, 3, 5};
  material.position_when_grouped.erase(material.position_when_grouped.begin() + 3);
  material.particle_count = 5;
  EXPECT_EQ(
      BuildLoadedIdsReference(built->grid.tables(RunOn::kCpu), BuildWholeMap(), snapshot, 0),
      (Lists{{2, 4, 6}, {}, {3, 5}})
  );
}

TEST(BuildWrittenBackIdsReference, RangeOne_GivesIdOneOnly) {
  const auto built = BuildThreeBlockGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built.has_value());
  const grid::GridTables tables = built->grid.tables(RunOn::kCpu);
  const ParticlesSnapshot snapshot = BuildSixSnapshot();
  EXPECT_EQ(
      BuildWrittenBackIdsReference(tables, {.first_block = 1, .block_count = 1}, snapshot, 0),
      (std::vector<std::uint64_t>{1})
  );
  EXPECT_EQ(
      BuildWrittenBackIdsReference(tables, {.first_block = 1, .block_count = 2}, snapshot, 0),
      (std::vector<std::uint64_t>{1, 3, 5})
  );
  EXPECT_EQ(
      BuildWrittenBackIdsReference(tables, {.first_block = 0, .block_count = 3}, snapshot, 0),
      (std::vector<std::uint64_t>{2, 4, 6, 1, 3, 5})
  );
}

TEST(FindFirstLoadedDifference, ReferenceOwnOutput_GivesNoDifference) {
  const Lists expected{{2, 4, 6}, {1}, {3, 5}};
  EXPECT_EQ(FindFirstLoadedDifference(expected, ToArrays(expected).ToFields()), "");
  const Lists with_empty{{2, 4, 6}, {}, {3, 5}};
  EXPECT_EQ(FindFirstLoadedDifference(with_empty, ToArrays(with_empty).ToFields()), "");
}

TEST(FindFirstLoadedDifference, NoBlockWithNullGroupBegin_NamesTheNullArray) {
  ParticleFields fields;
  fields.cell_blocks = {.first_block = 0, .block_count = 0};
  fields.particle_count = 0;
  EXPECT_EQ(FindFirstLoadedDifference(Lists{}, fields), "group_begin is null");
}

TEST(FindFirstLoadedDifference, NoBlockWithGroupBegin_GivesNoDifference) {
  const Lists expected{};
  EXPECT_EQ(FindFirstLoadedDifference(expected, ToArrays(expected).ToFields()), "");
}

TEST(FindFirstLoadedDifference, ABorderBlockLeftOut_NamesTheBlockCount) {
  const Lists expected{{2, 4, 6}, {1}, {3, 5}};
  const Lists left_out{{2, 4, 6}, {1}};
  EXPECT_EQ(FindFirstLoadedDifference(expected, ToArrays(left_out).ToFields()), "block count is 2, expected 3");
}

TEST(FindFirstLoadedDifference, AParticleTwice_NamesTheIdWithItsBlock) {
  const Lists expected{{2, 4, 6}, {1}, {3, 5}};
  const Lists twice{{2, 4, 6}, {1}, {3, 3}};
  EXPECT_EQ(FindFirstLoadedDifference(expected, ToArrays(twice).ToFields()), "id[5] is 3, expected 5 (block 2)");
}

TEST(FindFirstLoadedDifference, AParticleTwiceInAnotherBlock_NamesTheParticleCount) {
  const Lists expected{{2, 4, 6}, {1}, {3, 5}};
  const Lists twice{{2, 4, 6}, {1, 1}, {3, 5}};
  EXPECT_EQ(FindFirstLoadedDifference(expected, ToArrays(twice).ToFields()), "particle count is 7, expected 6");
}

TEST(FindFirstLoadedDifference, TwoBlocksSwapped_NamesTheGroupBegin) {
  const Lists expected{{2, 4, 6}, {1}, {3, 5}};
  const Lists swapped{{1}, {2, 4, 6}, {3, 5}};
  EXPECT_EQ(
      FindFirstLoadedDifference(expected, ToArrays(swapped).ToFields()),
      "group_begin[1] is 1, expected 3 (the begin of block 1)"
  );
}

TEST(FindFirstLoadedDifference, TwoBlocksSwappedWithEqualCounts_NamesTheFirstId) {
  const Lists expected{{2, 4}, {1, 7}, {3}};
  const Lists swapped{{1, 7}, {2, 4}, {3}};
  EXPECT_EQ(FindFirstLoadedDifference(expected, ToArrays(swapped).ToFields()), "id[0] is 1, expected 2 (block 0)");
}

TEST(FindFirstLoadedDifference, AFirstBlockThatIsNotZero_NamesFirstBlock) {
  const Lists expected{{2}};
  const ArraysOfLoadedGroups arrays = ToArrays(expected);
  ParticleFields fields = arrays.ToFields();
  fields.cell_blocks.first_block = 1;
  EXPECT_EQ(FindFirstLoadedDifference(expected, fields), "first_block is 1, expected 0");
}

}  // namespace
}  // namespace fluidity::particles
