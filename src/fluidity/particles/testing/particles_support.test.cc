#include "fluidity/particles/testing/particles_support.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <set>
#include <tuple>
#include <vector>

#include "fluidity/base/mat3.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/find_cell_at.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/particles/add_particles.h"
#include "fluidity/particles/group_particles_by_block.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/particles_try.h"

namespace fluidity::particles {
namespace {

constexpr grid::GridVersion kVersion{.value = 1};

// The cell of a position, as found by FindCellAt: its size level, its coordinate and its block index.
struct FoundCell {
  bool is_found;
  int cell_size_level;
  grid::CellCoord cell_coord;
  std::uint32_t block;
  std::uint32_t place_in_block;
};

FoundCell FindCell(const grid::GridTables& tables, Vec3 position) {
  const grid::CellPlaceIndex place = grid::FindCellAt(tables, position);
  if (place.value == grid::kNoIndex) {
    return {.is_found = false, .cell_size_level = -1, .cell_coord = {}, .block = 0, .place_in_block = 0};
  }
  const grid::CellId cell = grid::ToCellId(tables, place);
  return {
      .is_found = true,
      .cell_size_level = static_cast<int>(grid::ToSizeLevel(cell)),
      .cell_coord = grid::ToCellCoord(cell),
      .block = grid::ToCellBlockIndex(place).value,
      .place_in_block = place.value % static_cast<std::uint32_t>(grid::kCellPlacesPerBlock),
  };
}

void CheckIsInCell(const grid::GridTables& tables, Vec3 position, int cell_size_level, grid::CellCoord cell_coord) {
  const FoundCell found = FindCell(tables, position);
  ASSERT_TRUE(found.is_found) << position.x << " " << position.y << " " << position.z;
  EXPECT_EQ(found.cell_size_level, cell_size_level) << position.x << " " << position.y << " " << position.z;
  EXPECT_EQ(found.cell_coord.x, cell_coord.x) << position.x << " " << position.y << " " << position.z;
  EXPECT_EQ(found.cell_coord.y, cell_coord.y) << position.x << " " << position.y << " " << position.z;
  EXPECT_EQ(found.cell_coord.z, cell_coord.z) << position.x << " " << position.y << " " << position.z;
}

// The key of a block in the fixed order: its low corner in widths of the smallest cell as z, y, x, then its size level.
std::tuple<std::int64_t, std::int64_t, std::int64_t, int>
ToBlockOrderKey(const grid::GridTables& tables, std::uint32_t block) {
  const grid::CellId id{.value = tables.block_ids[block].value};
  const int size_level = static_cast<int>(grid::ToSizeLevel(id));
  const grid::CellCoord coord = grid::ToCellCoord(id);
  std::int64_t scale = 4;
  for (int halving = size_level; halving < kTestSizeLevelCount - 1; ++halving) {
    scale *= 2;
  }
  return {coord.z * scale, coord.y * scale, coord.x * scale, size_level};
}

void CheckBlocksInFixedOrder(const grid::GridTables& tables) {
  for (std::uint32_t block = 1; block < tables.block_count; ++block) {
    EXPECT_LT(ToBlockOrderKey(tables, block - 1), ToBlockOrderKey(tables, block)) << "block " << block;
  }
}

std::array<std::uint32_t, 3> ComputeBlockCountsPerSizeLevel(const grid::GridTables& tables) {
  std::array<std::uint32_t, 3> counts{};
  for (std::uint32_t block = 0; block < tables.block_count; ++block) {
    ++counts[static_cast<std::size_t>(grid::ToSizeLevel(tables, grid::CellBlockIndex{block}))];
  }
  return counts;
}

// ---------------------------------------------------------------------------------------------------------------------
// The generator
// ---------------------------------------------------------------------------------------------------------------------

TEST(ComputeNext, StateZero_GivesTheReferenceNumbers) {
  SplitMix64 generator{.state = 0};
  EXPECT_EQ(ComputeNext(generator), 0xe220a8397b1dcdafULL);
  EXPECT_EQ(ComputeNext(generator), 0x6e789e6aa1b965f4ULL);
  EXPECT_EQ(ComputeNext(generator), 0x06c45d188009454fULL);
}

TEST(ComputeNext, TestSeed_GivesTheFirstThreeNumbers) {
  SplitMix64 generator{.state = kTestSeed};
  EXPECT_EQ(ComputeNext(generator), 0x7a7ca455bed14c42ULL);
  EXPECT_EQ(ComputeNext(generator), 0xd798f67ef99e9233ULL);
  EXPECT_EQ(ComputeNext(generator), 0x46bb6c4d2e084531ULL);
}

TEST(ComputeNextUnitDouble, TestSeed_GivesTheFirstThreeValues) {
  SplitMix64 generator{.state = kTestSeed};
  EXPECT_EQ(ComputeNextUnitDouble(generator), 0.4784643849696454);
  EXPECT_EQ(ComputeNextUnitDouble(generator), 0.8421777782438034);
  EXPECT_EQ(ComputeNextUnitDouble(generator), 0.27629734882614887);
}

TEST(BuildTestFrame, Values_AreTheStatedFrame) {
  const grid::GridFrame frame = BuildTestFrame();
  EXPECT_EQ(frame.origin.x, 0.0);
  EXPECT_EQ(frame.origin.y, 0.0);
  EXPECT_EQ(frame.origin.z, 0.0);
  EXPECT_EQ(frame.biggest_cell_width, 1.0);
  EXPECT_EQ(frame.size_level_count, 3);
  EXPECT_EQ(kTestGridCellBlocks, 144U);
}

// ---------------------------------------------------------------------------------------------------------------------
// The grids
// ---------------------------------------------------------------------------------------------------------------------

TEST(BuildBigCellsGrid, Built_Has16BlocksOfSizeLevel0) {
  const auto built = BuildBigCellsGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built.has_value());
  const grid::GridTables tables = built->grid.tables(RunOn::kCpu);
  EXPECT_EQ(tables.block_count, 16U);
  EXPECT_EQ(ComputeBlockCountsPerSizeLevel(tables), (std::array<std::uint32_t, 3>{16, 0, 0}));
  EXPECT_EQ(built->grid.counts().active_cells, 1024U);
  EXPECT_EQ(built->grid.max_cell_blocks(), kTestGridCellBlocks);
  CheckBlocksInFixedOrder(tables);
}

TEST(BuildCentreSplitGrid, Built_Has24BlocksAndTheSplitCells) {
  const auto built = BuildCentreSplitGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built.has_value());
  const grid::GridTables tables = built->grid.tables(RunOn::kCpu);
  EXPECT_EQ(tables.block_count, 24U);
  EXPECT_EQ(ComputeBlockCountsPerSizeLevel(tables), (std::array<std::uint32_t, 3>{16, 8, 0}));
  EXPECT_EQ(built->grid.counts().active_cells, 960U + 512U);
  CheckBlocksInFixedOrder(tables);
  CheckIsInCell(tables, {.x = 2.25, .y = 2.25, .z = 2.25}, 1, {.x = 4, .y = 4, .z = 4});
  CheckIsInCell(tables, {.x = 1.5, .y = 3.5, .z = 3.5}, 0, {.x = 1, .y = 3, .z = 3});
  CheckIsInCell(tables, {.x = 5.75, .y = 5.75, .z = 5.75}, 1, {.x = 11, .y = 11, .z = 11});
  CheckIsInCell(tables, {.x = 6.5, .y = 5.5, .z = 5.5}, 0, {.x = 6, .y = 5, .z = 5});
}

TEST(BuildFarSplitGrid, Built_Has24BlocksAndTheSplitCells) {
  const auto built = BuildFarSplitGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built.has_value());
  const grid::GridTables tables = built->grid.tables(RunOn::kCpu);
  EXPECT_EQ(tables.block_count, 24U);
  EXPECT_EQ(ComputeBlockCountsPerSizeLevel(tables), (std::array<std::uint32_t, 3>{16, 8, 0}));
  EXPECT_EQ(built->grid.counts().active_cells, 960U + 512U);
  CheckBlocksInFixedOrder(tables);
  CheckIsInCell(tables, {.x = 10.25, .y = 2.25, .z = 2.25}, 1, {.x = 20, .y = 4, .z = 4});
  CheckIsInCell(tables, {.x = 13.75, .y = 5.75, .z = 5.75}, 1, {.x = 27, .y = 11, .z = 11});
  CheckIsInCell(tables, {.x = 9.5, .y = 3.5, .z = 3.5}, 0, {.x = 9, .y = 3, .z = 3});
  CheckIsInCell(tables, {.x = 3.5, .y = 3.5, .z = 3.5}, 0, {.x = 3, .y = 3, .z = 3});
}

TEST(BuildCascadeGrid, StepB_Has80BlocksOf16And64) {
  const auto built = BuildCascadeGrid(1, kVersion, RunOn::kCpu);
  ASSERT_TRUE(built.has_value());
  const grid::GridTables tables = built->grid.tables(RunOn::kCpu);
  EXPECT_EQ(tables.block_count, 80U);
  EXPECT_EQ(ComputeBlockCountsPerSizeLevel(tables), (std::array<std::uint32_t, 3>{16, 64, 0}));
  EXPECT_EQ(built->grid.counts().active_cells, 808U + (216U * 8U));
  CheckBlocksInFixedOrder(tables);
  CheckIsInCell(tables, {.x = 2.125, .y = 3.125, .z = 3.125}, 1, {.x = 4, .y = 6, .z = 6});
}

TEST(BuildCascadeGrid, StepC_Has16BlocksOfSizeLevel0) {
  const auto built = BuildCascadeGrid(2, kVersion, RunOn::kCpu);
  ASSERT_TRUE(built.has_value());
  const grid::GridTables tables = built->grid.tables(RunOn::kCpu);
  EXPECT_EQ(tables.block_count, 16U);
  EXPECT_EQ(built->grid.counts().active_cells, 1024U);
  CheckBlocksInFixedOrder(tables);
}

TEST(BuildCascadeGrid, StepOutsideZeroToTwo_IsBadInput) {
  const auto below = BuildCascadeGrid(-1, kVersion, RunOn::kCpu);
  const auto above = BuildCascadeGrid(3, kVersion, RunOn::kCpu);
  ASSERT_FALSE(below.has_value());
  ASSERT_FALSE(above.has_value());
  EXPECT_EQ(below.error().error, grid::GridError::kBadInput);
  EXPECT_EQ(above.error().error, grid::GridError::kBadInput);
}

TEST(BuildThreeBlockGrid, Built_HasTheThreeBlocksInOrder) {
  const auto built = BuildThreeBlockGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built.has_value());
  const grid::GridTables tables = built->grid.tables(RunOn::kCpu);
  ASSERT_EQ(tables.block_count, 3U);
  EXPECT_EQ(built->grid.counts().active_cells, 127U + 8U);
  EXPECT_EQ(
      tables.block_ids[0].value,
      grid::ToCellBlockId(grid::ToCellId(grid::SizeLevel{0}, {.x = 0, .y = 0, .z = 0})).value
  );
  EXPECT_EQ(
      tables.block_ids[1].value,
      grid::ToCellBlockId(grid::ToCellId(grid::SizeLevel{0}, {.x = 4, .y = 0, .z = 0})).value
  );
  EXPECT_EQ(
      tables.block_ids[2].value,
      grid::ToCellBlockId(grid::ToCellId(grid::SizeLevel{1}, {.x = 8, .y = 0, .z = 0})).value
  );
}

// ---------------------------------------------------------------------------------------------------------------------
// The materials
// ---------------------------------------------------------------------------------------------------------------------

// The layout of a material as one comparable value: id, ingredient count, count rule, springy deformation, permanent
// volume change, plate side.
std::tuple<std::uint64_t, std::uint32_t, CountRule, bool, bool, bool> ToMaterialLayout(
    const MaterialParticlesSettings& material
) {
  return {
      material.material_id,
      material.ingredient_count,
      material.count_rule,
      material.extra_fields.has_springy_deformation,
      material.extra_fields.has_permanent_volume_change,
      material.extra_fields.has_plate_side,
  };
}

TEST(BuildSixMaterials, Built_HaveIdsOneToSixAndEachIsLimited) {
  const std::array<MaterialParticlesSettings, 6> materials = BuildSixMaterials();
  std::set<std::uint64_t> ids;
  std::set<std::size_t> limits;
  for (const MaterialParticlesSettings& material : materials) {
    ids.insert(material.material_id);
    limits.insert(material.max_particle_count);
  }
  EXPECT_EQ(ids, (std::set<std::uint64_t>{1, 2, 3, 4, 5, 6}));
  EXPECT_EQ(limits, (std::set<std::size_t>{kTestMaxParticleCount}));
}

TEST(BuildSixMaterials, Built_HaveTheLayoutsOfTheTable) {
  const std::array<MaterialParticlesSettings, 6> materials = BuildSixMaterials();
  constexpr CountRule kMay = CountRule::kMayBeSplitAndMerged;
  constexpr CountRule kKeeps = CountRule::kKeepsItsCount;
  // A liquid asks for nothing extra.
  EXPECT_EQ(ToMaterialLayout(materials[0]), std::make_tuple(1U, 1U, kMay, false, false, false));
  EXPECT_EQ(ToMaterialLayout(materials[1]), std::make_tuple(2U, 3U, kMay, false, false, false));
  // Snow keeps its count and carries both springy arrays.
  EXPECT_EQ(ToMaterialLayout(materials[2]), std::make_tuple(3U, 1U, kKeeps, true, true, false));
  EXPECT_EQ(ToMaterialLayout(materials[3]), std::make_tuple(4U, 1U, kKeeps, true, false, true));
  EXPECT_EQ(ToMaterialLayout(materials[4]), std::make_tuple(5U, 1U, kMay, false, false, false));
  EXPECT_EQ(ToMaterialLayout(materials[5]), std::make_tuple(6U, 1U, kMay, false, false, true));
}

// ---------------------------------------------------------------------------------------------------------------------
// The named sets
// ---------------------------------------------------------------------------------------------------------------------

// The values of one particle other than the position and the fitted velocity change, as one comparable value: size
// level, mass, rest volume, volume ratio, velocity, flags.
std::tuple<int, double, double, double, double, double, double, int> ToParticleValues(const TestParticle& particle) {
  return {
      static_cast<int>(particle.size_level),
      particle.mass,
      particle.rest_volume,
      particle.volume_ratio,
      particle.velocity.x,
      particle.velocity.y,
      particle.velocity.z,
      static_cast<int>(particle.flags),
  };
}

std::array<double, 9> ToEntries(const Mat3& matrix) {
  return {matrix.xx, matrix.xy, matrix.xz, matrix.yx, matrix.yy, matrix.yz, matrix.zx, matrix.zy, matrix.zz};
}

TEST(BuildSplitParent, OnTheCentreSplitGrid_LiesInTheSizeLevel1CellAroundP) {
  const auto built = BuildCentreSplitGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built.has_value());
  const std::vector<TestParticle> parent = BuildSplitParent();
  ASSERT_EQ(parent.size(), 1U);
  CheckIsInCell(built->grid.tables(RunOn::kCpu), parent[0].position, 1, {.x = 7, .y = 7, .z = 7});
}

TEST(BuildSplitParent, Built_HasTheStatedValues) {
  const std::vector<TestParticle> parent = BuildSplitParent();
  ASSERT_EQ(parent.size(), 1U);
  EXPECT_EQ(ToParticleValues(parent[0]), std::make_tuple(0, 8.0, 2.0, 0.5, 1.0, 2.0, 3.0, 1));
  EXPECT_EQ(ToEntries(parent[0].fitted_velocity_change), (std::array<double, 9>{1, 2, 3, 4, 5, 6, 7, 8, 9}));
}

TEST(BuildEightClose, OnTheCentreSplitGrid_EachLiesInItsOwnSizeLevel1Cell) {
  const auto built = BuildCentreSplitGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built.has_value());
  const grid::GridTables tables = built->grid.tables(RunOn::kCpu);
  const std::vector<TestParticle> close = BuildEightClose();
  ASSERT_EQ(close.size(), 8U);
  for (std::size_t particle = 0; particle < 8; ++particle) {
    const int x_bit = static_cast<int>(particle % 2);
    const int y_bit = static_cast<int>((particle / 2) % 2);
    const int z_bit = static_cast<int>(particle / 4);
    CheckIsInCell(tables, close[particle].position, 1, {.x = 6 + x_bit, .y = 6 + y_bit, .z = 6 + z_bit});
  }
}

TEST(BuildEightClose, Built_HaveTheStatedValuesAndOffsets) {
  const std::vector<TestParticle> close = BuildEightClose();
  ASSERT_EQ(close.size(), 8U);
  for (const TestParticle& particle : close) {
    EXPECT_EQ(ToParticleValues(particle), std::make_tuple(1, 1.0, 0.125, 1.0, 0.0, 0.0, 0.0, 0));
  }
  EXPECT_EQ(close[0].position.x, 3.375);
  EXPECT_EQ(close[7].position.z, 3.625);
}

TEST(BuildEightClose, OnTheBigCellsGrid_AllLieInOneBigCell) {
  const auto built = BuildBigCellsGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built.has_value());
  for (const TestParticle& particle : BuildEightClose()) {
    CheckIsInCell(built->grid.tables(RunOn::kCpu), particle.position, 0, {.x = 3, .y = 3, .z = 3});
  }
}

TEST(BuildFarSplitGrid, PointQ_LiesInTheSizeLevel1CellAroundIt) {
  const auto built = BuildFarSplitGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built.has_value());
  CheckIsInCell(built->grid.tables(RunOn::kCpu), kPointQ, 1, {.x = 23, .y = 7, .z = 7});
}

// What FindCell gives for one of the six, as one comparable value: size level, x, y, z, block, place in block.
std::tuple<int, int, int, int, std::uint32_t, std::uint32_t> ToFoundValues(const FoundCell& found) {
  return {
      found.cell_size_level,
      found.cell_coord.x,
      found.cell_coord.y,
      found.cell_coord.z,
      found.block,
      found.place_in_block,
  };
}

TEST(BuildSixOnThreeBlocks, OnTheThreeBlockGrid_LieInTheStatedCells) {
  const auto built = BuildThreeBlockGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built.has_value());
  const grid::GridTables tables = built->grid.tables(RunOn::kCpu);
  const std::vector<TestParticle> six = BuildSixOnThreeBlocks();
  ASSERT_EQ(six.size(), kSixOnThreeBlocksCount);
  // Position by position, in the order they are added: size level, cell {x,y,z}, block and place in the block.
  using Values = std::tuple<int, int, int, int, std::uint32_t, std::uint32_t>;
  const std::array<Values, 6> expected{
      {
          {0, 5, 0, 0, 1U, 1U},
          {0, 0, 0, 0, 0U, 0U},
          {1, 8, 0, 0, 2U, 0U},
          {0, 0, 0, 0, 0U, 0U},
          {1, 9, 0, 0, 2U, 1U},
          {0, 1, 0, 0, 0U, 1U},
      },
  };
  for (std::size_t particle = 0; particle < six.size(); ++particle) {
    const FoundCell found = FindCell(tables, six[particle].position);
    ASSERT_TRUE(found.is_found) << particle;
    EXPECT_EQ(ToFoundValues(found), expected[particle]) << particle;
  }
}

TEST(BuildSixOnThreeBlocks, Built_EachHasTheSizeLevelOfItsCell) {
  const std::vector<TestParticle> six = BuildSixOnThreeBlocks();
  std::array<int, 6> size_levels{};
  for (std::size_t particle = 0; particle < six.size(); ++particle) {
    size_levels[particle] = static_cast<int>(six[particle].size_level);
  }
  EXPECT_EQ(size_levels, (std::array<int, 6>{0, 0, 1, 0, 1, 0}));
}

// One of the six as grouping sees it: where it lies, and its id.
struct GroupingKey {
  std::uint32_t block;
  std::uint32_t place_in_block;
  std::uint64_t id;
};

// The keys of the six, found with FindCell, sorted by block, then place, then id (the id is the position + 1).
std::vector<GroupingKey> BuildSortedGroupingKeys(const grid::GridTables& tables, const std::vector<TestParticle>& six) {
  std::vector<GroupingKey> keys;
  for (std::size_t particle = 0; particle < six.size(); ++particle) {
    const FoundCell found = FindCell(tables, six[particle].position);
    keys.push_back({.block = found.block, .place_in_block = found.place_in_block, .id = particle + 1});
  }
  std::ranges::sort(keys, [](const GroupingKey& first, const GroupingKey& second) {
    return std::tie(first.block, first.place_in_block, first.id)
        < std::tie(second.block, second.place_in_block, second.id);
  });
  return keys;
}

TEST(BuildSixOnThreeBlocksGrouping, FromTheCellsFound_IsTheGroupedOrderAndGroupBegin) {
  const auto built = BuildThreeBlockGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built.has_value());
  const std::vector<GroupingKey> keys =
      BuildSortedGroupingKeys(built->grid.tables(RunOn::kCpu), BuildSixOnThreeBlocks());
  std::array<std::uint64_t, 6> grouped_ids{};
  for (std::size_t index = 0; index < keys.size(); ++index) {
    grouped_ids[index] = keys[index].id;
  }
  std::array<std::uint64_t, 4> group_begin{};
  for (std::uint32_t block = 0; block <= 3; ++block) {
    group_begin[block] = static_cast<std::uint64_t>(std::ranges::count_if(keys, [block](const GroupingKey& key) {
      return key.block < block;
    }));
  }
  EXPECT_EQ(grouped_ids, (std::array<std::uint64_t, 6>{2, 4, 6, 1, 3, 5}));
  EXPECT_EQ(group_begin, (std::array<std::uint64_t, 4>{0, 3, 4, 6}));
  const SixOnThreeBlocksGrouping grouping = BuildSixOnThreeBlocksGrouping();
  EXPECT_EQ(grouping.grouped_ids, grouped_ids);
  EXPECT_EQ(grouping.group_begin, group_begin);
}

TEST(BuildSixOnThreeBlocksGrouping, FromTheCellsFound_IsTheBeginIndexOfEveryCellPlace) {
  const auto built = BuildThreeBlockGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built.has_value());
  const std::vector<GroupingKey> keys =
      BuildSortedGroupingKeys(built->grid.tables(RunOn::kCpu), BuildSixOnThreeBlocks());
  std::array<std::uint32_t, 192> cell_begin{};
  for (std::uint32_t block = 0; block < 3; ++block) {
    for (std::uint32_t place = 0; place < 64; ++place) {
      cell_begin[(block * 64U) + place] =
          static_cast<std::uint32_t>(std::ranges::count_if(keys, [block, place](const GroupingKey& key) {
            return key.block == block && key.place_in_block < place;
          }));
    }
  }
  EXPECT_EQ(BuildSixOnThreeBlocksGrouping().cell_begin, cell_begin);
}

// Whether a value lies in [low, high).
bool ComputeIsInRange(double value, double low, double high) {
  return value >= low && value < high;
}

bool ComputeIsCloudParticleInRange(const TestParticle& particle) {
  return ComputeIsInRange(particle.position.x, 1.0, 7.0) && ComputeIsInRange(particle.position.y, 1.0, 7.0)
      && ComputeIsInRange(particle.position.z, 1.0, 7.0) && ComputeIsInRange(particle.velocity.x, -1.0, 1.0)
      && ComputeIsInRange(particle.velocity.y, -1.0, 1.0) && ComputeIsInRange(particle.velocity.z, -1.0, 1.0);
}

TEST(BuildCloud, OnTheCentreSplitGrid_Has200ParticlesInTheStatedRanges) {
  const auto built = BuildCentreSplitGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built.has_value());
  const std::vector<TestParticle> cloud = BuildCloud(built->grid.tables(RunOn::kCpu));
  ASSERT_EQ(cloud.size(), 200U);
  EXPECT_EQ(cloud[0].position.x, 3.8707863098178725);
  EXPECT_EQ(cloud[0].position.y, 6.053066669462821);
  EXPECT_EQ(cloud[0].position.z, 2.657784092956893);
  EXPECT_EQ(cloud[0].velocity.x, 0.01277712809075493);
  EXPECT_TRUE(std::ranges::all_of(cloud, ComputeIsCloudParticleInRange));
  EXPECT_TRUE(std::ranges::all_of(cloud, [](const TestParticle& particle) {
    return particle.mass == 0.001 && particle.rest_volume == 0.001;
  }));
}

TEST(BuildCloud, OnTheCentreSplitGrid_EachHasTheSizeLevelOfItsCell) {
  const auto built = BuildCentreSplitGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built.has_value());
  const grid::GridTables tables = built->grid.tables(RunOn::kCpu);
  const std::vector<TestParticle> cloud = BuildCloud(tables);
  const auto count_of_wrong_size_level = std::ranges::count_if(cloud, [&tables](const TestParticle& particle) {
    const FoundCell found = FindCell(tables, particle.position);
    return !found.is_found || static_cast<int>(particle.size_level) != found.cell_size_level;
  });
  EXPECT_EQ(count_of_wrong_size_level, 0);
  // The size-level-1 cells fill (4 / 6)^3 = 30 % of the box, so about 59 of 200 particles lie in them.
  const auto size_level_1_count = std::ranges::count_if(cloud, [](const TestParticle& particle) {
    return static_cast<int>(particle.size_level) == 1;
  });
  EXPECT_GT(size_level_1_count, 30);
  EXPECT_LT(size_level_1_count, 90);
}

// ---------------------------------------------------------------------------------------------------------------------
// The positions at sides and size steps
// ---------------------------------------------------------------------------------------------------------------------

bool ComputeIsSameCell(const FoundCell& first, const FoundCell& second) {
  return first.cell_size_level == second.cell_size_level && first.cell_coord.x == second.cell_coord.x
      && first.cell_coord.y == second.cell_coord.y && first.cell_coord.z == second.cell_coord.z;
}

// Of the 10 positions of one cell, whether position `index` is one that lies in the cell: the corner (0) and the three
// side centres (1, 4, 7); the other six are stepped below.
bool ComputeIsInOwnCell(std::size_t index) {
  return index == 0 || index % 3 == 1;
}

// The point one std::nextafter step below `point` on the axis (0 x, 1 y, 2 z); the other axes are unchanged.
Vec3 ComputeStepBelowOnAxis(Vec3 point, std::size_t axis) {
  constexpr double kLowest = -std::numeric_limits<double>::infinity();
  Vec3 stepped = point;
  if (axis == 0) {
    stepped.x = std::nextafter(point.x, kLowest);
  } else if (axis == 1) {
    stepped.y = std::nextafter(point.y, kLowest);
  } else {
    stepped.z = std::nextafter(point.z, kLowest);
  }
  return stepped;
}

// The 10 positions the text of BuildSideAndStepPositions promises for a cell with low corner `low_corner` and width
// `cell_width`: the corner; then for x, y and z in turn the centre of the low side on that axis, the corner stepped
// below on that axis only, and the side centre stepped below on that axis only.
std::array<Vec3, 10> BuildExpectedGroup(Vec3 low_corner, double cell_width) {
  const double half_width = cell_width / 2;
  const std::array<Vec3, 3> side_centres = {
      Vec3{.x = low_corner.x, .y = low_corner.y + half_width, .z = low_corner.z + half_width},
      Vec3{.x = low_corner.x + half_width, .y = low_corner.y, .z = low_corner.z + half_width},
      Vec3{.x = low_corner.x + half_width, .y = low_corner.y + half_width, .z = low_corner.z},
  };
  std::array<Vec3, 10> group{};
  group[0] = low_corner;
  for (std::size_t axis = 0; axis < 3; ++axis) {
    const auto first = (3 * axis) + 1;
    group[first] = side_centres[axis];
    group[first + 1] = ComputeStepBelowOnAxis(low_corner, axis);
    group[first + 2] = ComputeStepBelowOnAxis(side_centres[axis], axis);
  }
  return group;
}

// Counts the positions of the groups of 10 that are not what the text says. The cell of a group is the cell that holds
// its first position; the position must equal, bit for bit, the corner, side centre or one-step-below value computed
// from that cell's low corner and width, and it must lie in the cell of its group for the corner and the side
// centres and in another cell for the six stepped ones.
int ComputeWrongPositionCount(const grid::GridTables& tables, const std::vector<Vec3>& positions) {
  int wrong_count = 0;
  for (std::size_t group = 0; group < positions.size() / 10; ++group) {
    const FoundCell own = FindCell(tables, positions[group * 10]);
    if (!own.is_found) {
      wrong_count += 10;
      continue;
    }
    const double cell_width = grid::ComputeCellWidth(tables.frame, static_cast<grid::SizeLevel>(own.cell_size_level));
    const Vec3 low_corner = {
        .x = tables.frame.origin.x + (static_cast<double>(own.cell_coord.x) * cell_width),
        .y = tables.frame.origin.y + (static_cast<double>(own.cell_coord.y) * cell_width),
        .z = tables.frame.origin.z + (static_cast<double>(own.cell_coord.z) * cell_width),
    };
    const std::array<Vec3, 10> expected = BuildExpectedGroup(low_corner, cell_width);
    for (std::size_t index = 0; index < 10; ++index) {
      const Vec3 position = positions[(group * 10) + index];
      const FoundCell found = FindCell(tables, position);
      const bool is_expected_value =
          position.x == expected[index].x && position.y == expected[index].y && position.z == expected[index].z;
      const bool is_right_cell = found.is_found && ComputeIsSameCell(found, own) == ComputeIsInOwnCell(index);
      wrong_count += (is_expected_value && is_right_cell) ? 0 : 1;
    }
  }
  return wrong_count;
}

TEST(BuildSideAndStepPositions, CentreSplitGrid_HasThreeChosenCellsOfTenPositions) {
  const auto built = BuildCentreSplitGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built.has_value());
  const grid::GridTables tables = built->grid.tables(RunOn::kCpu);
  const std::vector<Vec3> positions = BuildSideAndStepPositions(*built);
  ASSERT_EQ(positions.size(), 30U);
  EXPECT_EQ(ComputeWrongPositionCount(tables, positions), 0);
  // The cell {8,6,6} of size level 1: low corner {4,3,3}; the step below its x side centre lies in {7,6,6}.
  EXPECT_EQ(positions[0].x, 4.0);
  EXPECT_EQ(positions[0].y, 3.0);
  EXPECT_EQ(positions[0].z, 3.0);
  EXPECT_EQ(positions[1].y, 3.25);
  EXPECT_EQ(positions[3].x, std::nextafter(4.0, 0.0));
  EXPECT_EQ(positions[3].y, 3.25);
  CheckIsInCell(tables, positions[3], 1, {.x = 7, .y = 6, .z = 6});
}

TEST(BuildSideAndStepPositions, CentreSplitGrid_StepsBesideASizeChangeLieInTheBigCell) {
  const auto built = BuildCentreSplitGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built.has_value());
  const grid::GridTables tables = built->grid.tables(RunOn::kCpu);
  const std::vector<Vec3> positions = BuildSideAndStepPositions(*built);
  ASSERT_EQ(positions.size(), 30U);
  // The cell {4,6,6} of size level 1, beside a size change: its low corner is {2,3,3}, and the step below its x side
  // centre is in the big cell {1,3,3}.
  EXPECT_EQ(positions[10].x, 2.0);
  CheckIsInCell(tables, positions[13], 0, {.x = 1, .y = 3, .z = 3});
  // The corner stepped below on y lies on the low x side, so it is in the size-level-1 cell {4,5,6}.
  CheckIsInCell(tables, positions[15], 1, {.x = 4, .y = 5, .z = 6});
}

TEST(BuildSideAndStepPositions, FarSplitGrid_HasThreeChosenCellsOfTenPositions) {
  const auto built = BuildFarSplitGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built.has_value());
  const grid::GridTables tables = built->grid.tables(RunOn::kCpu);
  const std::vector<Vec3> positions = BuildSideAndStepPositions(*built);
  ASSERT_EQ(positions.size(), 30U);
  EXPECT_EQ(ComputeWrongPositionCount(tables, positions), 0);
  // The cells {24,6,6} and {20,6,6}: low corners {12,3,3} and {10,3,3}; the step below the x side of {20,6,6} is in
  // the big cell {9,3,3}.
  EXPECT_EQ(positions[0].x, 12.0);
  EXPECT_EQ(positions[10].x, 10.0);
  CheckIsInCell(tables, positions[13], 0, {.x = 9, .y = 3, .z = 3});
}

TEST(BuildSideAndStepPositions, ThreeBlockGrid_HasTwoChosenCellsOfTenPositions) {
  const auto built = BuildThreeBlockGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built.has_value());
  const grid::GridTables tables = built->grid.tables(RunOn::kCpu);
  const std::vector<Vec3> positions = BuildSideAndStepPositions(*built);
  ASSERT_EQ(positions.size(), 20U);
  EXPECT_EQ(ComputeWrongPositionCount(tables, positions), 0);
  // The big cell {4,1,1}: low corner {4,1,1}, below its x side is {3,1,1}, a block side. The size-level-1 cell {8,1,1}:
  // low corner {4,0.5,0.5}, below its x side is the big cell {3,0,0}, a size change.
  CheckIsInCell(tables, positions[3], 0, {.x = 3, .y = 1, .z = 1});
  EXPECT_EQ(positions[10].y, 0.5);
  CheckIsInCell(tables, positions[13], 0, {.x = 3, .y = 0, .z = 0});
}

TEST(BuildSideAndStepPositions, BigCellsGrid_HasOnlyTheBigChosenCell) {
  const auto built = BuildBigCellsGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built.has_value());
  EXPECT_EQ(BuildSideAndStepPositions(*built).size(), 10U);
}

TEST(BuildNewParticlesArrays, SixOnThreeBlocks_CopiesEveryValueInOrder) {
  const std::vector<TestParticle> six = BuildSixOnThreeBlocks();
  const NewParticlesArrays arrays = BuildNewParticlesArrays(six);
  const NewParticles new_particles = arrays.ToNewParticles();
  ASSERT_EQ(new_particles.position.size(), 6U);
  ASSERT_EQ(new_particles.size_level.size(), 6U);
  EXPECT_EQ(new_particles.position[2].x, 4.25);
  EXPECT_EQ(new_particles.mass[2], 0.125);
  EXPECT_EQ(new_particles.rest_volume[0], 1.0);
  EXPECT_EQ(new_particles.volume_ratio[5], 1.0);
  EXPECT_EQ(static_cast<int>(new_particles.size_level[4]), 1);
  EXPECT_EQ(new_particles.fitted_velocity_change.size(), 6U);
  EXPECT_TRUE(new_particles.ingredient_fractions.empty());
}

TEST(BuildTestParticles, OneLiquid_StartsWithNoParticleOnTheCpu) {
  const std::array<MaterialParticlesSettings, 1> materials = {{{.material_id = 1, .max_particle_count = 10}}};
  const std::expected<TestParticles, ParticlesFailure> built = BuildTestParticles(materials, 4, 3);
  ASSERT_TRUE(built.has_value());
  EXPECT_EQ(built->particles.material_count(), 1U);
  EXPECT_EQ(built->particles.particle_count(0), 0U);
  EXPECT_EQ(built->particles.run_on(), RunOn::kCpu);
  EXPECT_EQ(built->run_memory->unused_bytes(), 0U);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ToFieldWords, OneLiquidParticle_GivesItsValuesToTheBit) {
  const auto big_cells = BuildBigCellsGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(big_cells.has_value());
  const std::array<MaterialParticlesSettings, 1> materials = {BuildSixMaterials()[0]};
  std::expected<TestParticles, ParticlesFailure> built = BuildTestParticles(materials, 4, kTestGridCellBlocks);
  ASSERT_TRUE(built.has_value());
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(built->particles);
  ASSERT_TRUE(particles_try.has_value());
  const NewParticlesArrays arrays = BuildNewParticlesArrays(BuildSplitParent());
  ASSERT_TRUE(AddParticles(*particles_try, 0, arrays.ToNewParticles(), AddReason::kFromSource).has_value());
  ASSERT_TRUE(GroupParticlesByBlock(*particles_try, big_cells->grid).has_value());
  const std::expected<ParticleFields, ParticlesFailure> fields =
      BuildFieldsToRead(*particles_try, 0, big_cells->grid.all_blocks());
  ASSERT_TRUE(fields.has_value());
  const std::vector<std::uint64_t> words = ToFieldWords(*fields);
  // id, three positions, three positions when grouped, three velocities, nine matrix entries, mass, rest volume, volume
  // ratio, flags and size level, and merge_wait_passes, which a liquid carries.
  ASSERT_EQ(words.size(), 25U);
  EXPECT_EQ(words[0], 1U);
  EXPECT_EQ(words[1], std::bit_cast<std::uint64_t>(3.5));
  EXPECT_EQ(words[10], std::bit_cast<std::uint64_t>(1.0));
  EXPECT_EQ(words[18], std::bit_cast<std::uint64_t>(9.0));
  EXPECT_EQ(words[19], std::bit_cast<std::uint64_t>(8.0));
  EXPECT_EQ(words[20], std::bit_cast<std::uint64_t>(2.0));
  EXPECT_EQ(ToFieldWords(*fields), words);
}

}  // namespace
}  // namespace fluidity::particles
