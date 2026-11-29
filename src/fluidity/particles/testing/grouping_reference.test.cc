#include "fluidity/particles/testing/grouping_reference.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/find_cell_at.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/testing/particles_support.h"

namespace fluidity::particles {
namespace {

constexpr grid::GridVersion kVersion{.value = 1};
constexpr std::size_t kPlacesPerBlock = grid::kCellPlacesPerBlock;

// Arrays of grouped particles that a ParticleFields points at, built by hand or from a GroupedParticles.
struct ArraysOfGroupedParticles {
  std::vector<std::uint64_t> id;
  std::vector<std::uint64_t> group_begin;
  std::vector<std::uint32_t> cell_begin;

  [[nodiscard]] ParticleFields ToFields() const {
    ParticleFields fields;
    fields.cell_blocks = {.first_block = 0, .block_count = static_cast<std::uint32_t>(group_begin.size() - 1)};
    fields.particle_count = id.size();
    fields.id = id.data();
    fields.group_begin = group_begin.data();
    fields.cell_begin = cell_begin.data();
    return fields;
  }
};

ArraysOfGroupedParticles ToArrays(const GroupedParticles& grouped) {
  return {.id = grouped.id, .group_begin = grouped.group_begin, .cell_begin = grouped.cell_begin};
}

std::vector<std::uint64_t> BuildIds(std::size_t count) {
  std::vector<std::uint64_t> id;
  id.reserve(count);
  for (std::size_t particle = 0; particle < count; ++particle) {
    id.push_back(particle + 1);
  }
  return id;
}

std::vector<Vec3> ToPositions(const std::vector<TestParticle>& particles) {
  std::vector<Vec3> position;
  position.reserve(particles.size());
  for (const TestParticle& particle : particles) {
    position.push_back(particle.position);
  }
  return position;
}

// The grouping of the six on three blocks, written by hand from the cells, as plain arrays.
ArraysOfGroupedParticles BuildHandSixArrays() {
  const SixOnThreeBlocksGrouping hand = BuildSixOnThreeBlocksGrouping();
  return {
      .id = {hand.grouped_ids.begin(), hand.grouped_ids.end()},
      .group_begin = {hand.group_begin.begin(), hand.group_begin.end()},
      .cell_begin = {hand.cell_begin.begin(), hand.cell_begin.end()},
  };
}

GroupedParticles BuildReferenceOfSix(const grid::GridTables& tables, const std::vector<std::uint8_t>& removal_mark) {
  const std::vector<Vec3> position = ToPositions(BuildSixOnThreeBlocks());
  const std::vector<std::uint64_t> id = BuildIds(position.size());
  return BuildGroupingReference(tables, position, id, removal_mark);
}

TEST(BuildGroupingReference, SixOnThreeBlocks_GivesTheHandComputedTables) {
  const auto built = BuildThreeBlockGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built.has_value());
  const GroupedParticles grouped =
      BuildReferenceOfSix(built->grid.tables(RunOn::kCpu), std::vector<std::uint8_t>(6, 0));
  const ArraysOfGroupedParticles hand = BuildHandSixArrays();
  EXPECT_EQ(grouped.id, hand.id);
  EXPECT_EQ(grouped.id, (std::vector<std::uint64_t>{2, 4, 6, 1, 3, 5}));
  EXPECT_EQ(grouped.group_begin, hand.group_begin);
  EXPECT_EQ(grouped.cell_begin, hand.cell_begin);
}

TEST(BuildGroupingReference, ARemovedParticle_IsDropped) {
  const auto built = BuildThreeBlockGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built.has_value());
  // Particle with id 4 removed, id 1 replaced by a split: both marks are non-zero.
  const GroupedParticles grouped = BuildReferenceOfSix(built->grid.tables(RunOn::kCpu), {255, 0, 0, 2, 0, 0});
  EXPECT_EQ(grouped.id, (std::vector<std::uint64_t>{2, 6, 3, 5}));
  EXPECT_EQ(grouped.group_begin, (std::vector<std::uint64_t>{0, 2, 2, 4}));
  EXPECT_EQ(grouped.cell_begin[1], 1U);
}

TEST(BuildGroupingReference, ARemovedParticleOutsideTheGrid_IsDropped) {
  const auto built = BuildThreeBlockGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built.has_value());
  const std::vector<Vec3> position{{.x = -3, .y = 0.5, .z = 0.5}, {.x = 0.5, .y = 0.5, .z = 0.5}};
  const std::vector<std::uint64_t> id{1, 2};
  const std::vector<std::uint8_t> removal_mark{1, 0};
  const GroupedParticles grouped = BuildGroupingReference(built->grid.tables(RunOn::kCpu), position, id, removal_mark);
  EXPECT_EQ(grouped.id, (std::vector<std::uint64_t>{2}));
}

TEST(BuildGroupingReference, KeptParticlesOutsideTheGrid_GiveLowestOutsideId) {
  const auto built = BuildThreeBlockGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built.has_value());
  const std::vector<Vec3> position{
      {.x = -3, .y = 0.5, .z = 0.5},
      {.x = 0.5, .y = 0.5, .z = 0.5},
      {.x = -4, .y = 0.5, .z = 0.5},
      {.x = -5, .y = 0.5, .z = 0.5},
      {.x = 1.5, .y = 0.5, .z = 0.5},
  };
  const std::vector<std::uint64_t> id{5, 1, 3, 2, 4};
  const std::vector<std::uint8_t> removal_mark{0, 0, 0, 1, 0};
  const GroupedParticles grouped = BuildGroupingReference(built->grid.tables(RunOn::kCpu), position, id, removal_mark);
  EXPECT_EQ(grouped.lowest_outside_grid_id, 3U);
  EXPECT_EQ(grouped.id, (std::vector<std::uint64_t>{1, 4}));
}

// Two particles on the side x = 4 m: id 1 on it, which belongs to the size-level-1 cell {8,1,1} (block 2, place 20);
// id 2 one step below it, in the big cell {3,0,0} (block 0, place 3).
struct SideCase {
  std::vector<Vec3> position;
  std::vector<std::uint64_t> id;
};

SideCase BuildSideCase() {
  return {
      .position = {{.x = 4.0, .y = 0.5, .z = 0.5}, {.x = std::nextafter(4.0, 0.0), .y = 0.5, .z = 0.5}},
      .id = {1, 2},
  };
}

TEST(BuildGroupingReference, SideParticleThenStepBelow_LieInTheCellAboveThenBelow) {
  const auto built = BuildThreeBlockGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built.has_value());
  const SideCase side = BuildSideCase();
  const GroupedParticles grouped =
      BuildGroupingReference(built->grid.tables(RunOn::kCpu), side.position, side.id, std::vector<std::uint8_t>(2, 0));
  EXPECT_EQ(grouped.id, (std::vector<std::uint64_t>{2, 1}));
  EXPECT_EQ(grouped.group_begin, (std::vector<std::uint64_t>{0, 1, 1, 2}));
  // Block 0: place 3 holds id 2, so entries 0..3 are 0 and entries 4.. are 1. Block 1 is empty. Block 2: place 20 holds
  // id 1, so entries 0..20 are 0 and entries 21.. are 1.
  EXPECT_EQ(grouped.cell_begin[3], 0U);
  EXPECT_EQ(grouped.cell_begin[4], 1U);
  EXPECT_EQ(grouped.cell_begin[kPlacesPerBlock + 63], 0U);
  EXPECT_EQ(grouped.cell_begin[(2 * kPlacesPerBlock) + 20], 0U);
  EXPECT_EQ(grouped.cell_begin[(2 * kPlacesPerBlock) + 21], 1U);
}

// The ids of the run of the cell place that FindCellAt gives for `position`, read from the tables of `grouped`.
std::vector<std::uint64_t>
FindRunOfCellPlaceAt(const grid::GridTables& tables, const GroupedParticles& grouped, Vec3 position) {
  const grid::CellPlaceIndex cell_place = grid::FindCellAt(tables, position);
  EXPECT_NE(cell_place.value, grid::kNoIndex);
  const std::size_t block = grid::ToCellBlockIndex(cell_place).value;
  const std::size_t place = cell_place.value % kPlacesPerBlock;
  const std::size_t table_entry = (block * kPlacesPerBlock) + place;
  const std::size_t run_begin = grouped.group_begin[block] + grouped.cell_begin[table_entry];
  const std::size_t run_end = place + 1 < kPlacesPerBlock
      ? grouped.group_begin[block] + grouped.cell_begin[table_entry + 1]
      : grouped.group_begin[block + 1];
  return {
      grouped.id.begin() + static_cast<std::ptrdiff_t>(run_begin),
      grouped.id.begin() + static_cast<std::ptrdiff_t>(run_end),
  };
}

TEST(BuildGroupingReference, TwentyPositionsOnSides_ArePermutationWithAscendingIdsPerCellPlace) {
  const auto built = BuildThreeBlockGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built.has_value());
  const grid::GridTables tables = built->grid.tables(RunOn::kCpu);
  const std::vector<Vec3> position = BuildSideAndStepPositions(*built);
  ASSERT_EQ(position.size(), 20U);
  const std::vector<std::uint64_t> id = BuildIds(position.size());
  const GroupedParticles grouped =
      BuildGroupingReference(tables, position, id, std::vector<std::uint8_t>(position.size(), 0));
  std::vector<std::uint64_t> sorted_ids = grouped.id;
  std::ranges::sort(sorted_ids);
  EXPECT_EQ(sorted_ids, id);
  // Every particle lies in the run of the cell place FindCellAt gives it, and ids ascend inside the run.
  for (std::size_t particle = 0; particle < position.size(); ++particle) {
    const std::vector<std::uint64_t> run_ids = FindRunOfCellPlaceAt(tables, grouped, position[particle]);
    EXPECT_TRUE(std::ranges::find(run_ids, id[particle]) != run_ids.end()) << particle;
    EXPECT_TRUE(std::ranges::is_sorted(run_ids)) << particle;
  }
}

TEST(FindFirstGroupingDifference, ReferenceOwnOutput_GivesNoDifference) {
  const auto built = BuildThreeBlockGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built.has_value());
  const GroupedParticles grouped =
      BuildReferenceOfSix(built->grid.tables(RunOn::kCpu), std::vector<std::uint8_t>(6, 0));
  EXPECT_EQ(FindFirstGroupingDifference(grouped, ToArrays(grouped).ToFields()), "");
  const std::vector<Vec3> position = BuildSideAndStepPositions(*built);
  const GroupedParticles sides = BuildGroupingReference(
      built->grid.tables(RunOn::kCpu),
      position,
      BuildIds(position.size()),
      std::vector<std::uint8_t>(position.size(), 0)
  );
  EXPECT_EQ(FindFirstGroupingDifference(sides, ToArrays(sides).ToFields()), "");
}

TEST(FindFirstGroupingDifference, AParticleOnACellSidePutInTheLowerCell_NamesTheGroupBegin) {
  const auto built = BuildThreeBlockGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built.has_value());
  const SideCase side = BuildSideCase();
  const GroupedParticles expected =
      BuildGroupingReference(built->grid.tables(RunOn::kCpu), side.position, side.id, std::vector<std::uint8_t>(2, 0));
  // Both particles in the big cell {3,0,0}: block 0, place 3.
  ArraysOfGroupedParticles wrong{
      .id = {1, 2},
      .group_begin = {0, 2, 2, 2},
      .cell_begin = std::vector<std::uint32_t>(3 * kPlacesPerBlock, 0),
  };
  for (std::size_t place = 4; place < kPlacesPerBlock; ++place) {
    wrong.cell_begin[place] = 2;
  }
  EXPECT_EQ(
      FindFirstGroupingDifference(expected, wrong.ToFields()),
      "group_begin[1] is 2, expected 1 (the begin of block 1)"
  );
}

TEST(FindFirstGroupingDifference, OneParticleMissing_NamesTheParticleCount) {
  const auto built = BuildThreeBlockGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built.has_value());
  const GroupedParticles expected =
      BuildReferenceOfSix(built->grid.tables(RunOn::kCpu), std::vector<std::uint8_t>(6, 0));
  ArraysOfGroupedParticles wrong = BuildHandSixArrays();
  wrong.id = {2, 4, 6, 1, 5};
  wrong.group_begin = {0, 3, 4, 5};
  EXPECT_EQ(FindFirstGroupingDifference(expected, wrong.ToFields()), "particle count is 5, expected 6");
}

TEST(FindFirstGroupingDifference, ARangeNotStartingAtBlockZero_NamesFirstBlock) {
  const auto built = BuildThreeBlockGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built.has_value());
  const GroupedParticles expected =
      BuildReferenceOfSix(built->grid.tables(RunOn::kCpu), std::vector<std::uint8_t>(6, 0));
  const ArraysOfGroupedParticles arrays = BuildHandSixArrays();
  ParticleFields fields = arrays.ToFields();
  fields.cell_blocks.first_block = 1;
  EXPECT_EQ(FindFirstGroupingDifference(expected, fields), "first_block is 1, expected 0");
}

TEST(FindFirstGroupingDifference, TwoIdsSwappedInsideACellPlace_NamesTheIdWithItsCellPlace) {
  const auto built = BuildThreeBlockGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built.has_value());
  const GroupedParticles expected =
      BuildReferenceOfSix(built->grid.tables(RunOn::kCpu), std::vector<std::uint8_t>(6, 0));
  ArraysOfGroupedParticles wrong = BuildHandSixArrays();
  std::swap(wrong.id[0], wrong.id[1]);  // The place 0 of block 0 holds the ids 2 and 4.
  EXPECT_EQ(FindFirstGroupingDifference(expected, wrong.ToFields()), "id[0] is 4, expected 2 (block 0, cell place 0)");
}

TEST(FindFirstGroupingDifference, ARemovedParticleKept_NamesTheParticleCount) {
  const auto built = BuildThreeBlockGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built.has_value());
  // The particle with id 4 is removed, but the arrays still hold it.
  const GroupedParticles expected = BuildReferenceOfSix(built->grid.tables(RunOn::kCpu), {0, 0, 0, 1, 0, 0});
  const ArraysOfGroupedParticles kept_it = BuildHandSixArrays();
  EXPECT_EQ(FindFirstGroupingDifference(expected, kept_it.ToFields()), "particle count is 6, expected 5");
}

TEST(FindFirstGroupingDifference, ACellBeginEntryOffByOne_NamesTheEntryWithItsCellPlace) {
  const auto built = BuildThreeBlockGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built.has_value());
  const GroupedParticles expected =
      BuildReferenceOfSix(built->grid.tables(RunOn::kCpu), std::vector<std::uint8_t>(6, 0));
  ArraysOfGroupedParticles wrong = BuildHandSixArrays();
  wrong.cell_begin[1] = 1;  // Block 0, place 1: the cell {1,0,0} starts at 2, after the ids 2 and 4.
  EXPECT_EQ(
      FindFirstGroupingDifference(expected, wrong.ToFields()),
      "cell_begin[1] is 1, expected 2 (block 0, cell place 1)"
  );
}

}  // namespace
}  // namespace fluidity::particles
