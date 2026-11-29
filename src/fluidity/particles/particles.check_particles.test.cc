#include "fluidity/particles/particles.h"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/particles/add_particles.h"
#include "fluidity/particles/group_particles_by_block.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/particles_storage.h"
#include "fluidity/particles/particles_try.h"
#include "fluidity/particles/testing/particles_support.h"

namespace fluidity::particles {
namespace {

constexpr grid::GridVersion kVersion{.value = 1};
constexpr std::size_t kLiquid = 0;
constexpr std::size_t kMixture = 1;
constexpr std::size_t kIngredientCount = 3;

// The six on three blocks stand grouped as the ids 2, 4, 6 | 1 | 3, 5 of the material, counted from its first id 1:
// block 0 holds the indexes 0 to 2 (cell place 0: 0 and 1, cell place 1: 2), block 1 the index 3, block 2 the indexes 4
// and 5.
constexpr std::array<std::uint64_t, 6> kGroupedRelativeIds = {2, 4, 6, 1, 3, 5};

// Committed particles of two materials, a liquid (position 0) and a mixture of three ingredients (position 1), each
// holding the six on three blocks, grouped. The ids of the material added first are 1 to 6, those of the other 7 to 12.
struct CheckedParticles {
  TestParticles test_particles;
  grid::TestGrid test_grid;
  std::array<std::uint64_t, 2> first_id;  // Of each material, by position.
};

std::array<MaterialParticlesSettings, 2> BuildLiquidAndMixture() {
  const std::array<MaterialParticlesSettings, 6> six = BuildSixMaterials();
  std::array<MaterialParticlesSettings, 2> materials = {six[0], six[1]};
  for (MaterialParticlesSettings& material : materials) {
    material.max_particle_count = 100;
  }
  return materials;
}

// Adds the six to the material of the try; the mixture gets the fractions {0.5, 0.25, 0.25}.
void ApplySix(ParticlesTry& particles_try, std::size_t material_index, std::uint64_t* first_id) {
  const std::vector<TestParticle> six = BuildSixOnThreeBlocks();
  const NewParticlesArrays arrays = BuildNewParticlesArrays(six);
  NewParticles new_particles = arrays.ToNewParticles();
  const std::vector<double> fractions = [material_index] {
    std::vector<double> values;
    for (std::size_t particle = 0; particle < kSixOnThreeBlocksCount; ++particle) {
      values.insert(values.end(), {0.5, 0.25, 0.25});
    }
    return material_index == kMixture ? values : std::vector<double>();
  }();
  new_particles.ingredient_fractions = fractions;
  const std::expected<AddParticlesResult, ParticlesFailure> added =
      AddParticles(particles_try, material_index, new_particles, AddReason::kFromSource);
  ASSERT_TRUE(added.has_value());
  *first_id = added->first_id;
}

CheckedParticles BuildCheckedParticles(std::size_t first_material) {
  const std::array<MaterialParticlesSettings, 2> materials = BuildLiquidAndMixture();
  std::expected<TestParticles, ParticlesFailure> built = BuildTestParticles(materials, 10, kTestGridCellBlocks);
  EXPECT_TRUE(built.has_value());
  std::expected<grid::TestGrid, grid::GridFailure> test_grid = BuildThreeBlockGrid(kVersion, RunOn::kCpu);
  EXPECT_TRUE(test_grid.has_value());
  std::array<std::uint64_t, 2> first_id = {0, 0};
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(built->particles);
  EXPECT_TRUE(particles_try.has_value());
  ApplySix(*particles_try, first_material, &first_id[first_material]);
  ApplySix(*particles_try, 1 - first_material, &first_id[1 - first_material]);
  EXPECT_TRUE(GroupParticlesByBlock(*particles_try, test_grid->grid).has_value());
  EXPECT_TRUE(CommitTry(built->particles, std::move(*particles_try), 0.5).has_value());
  return {.test_particles = std::move(*built), .test_grid = std::move(*test_grid), .first_id = first_id};
}

// The id of the particle at a grouped index of a material.
std::uint64_t ToId(const CheckedParticles& checked, std::size_t material_index, std::size_t grouped_index) {
  return checked.first_id[material_index] - 1 + kGroupedRelativeIds[grouped_index];
}

// The committed arrays of a material, which a test changes to make a bad value.
MaterialStorage& ToArrays(CheckedParticles& checked, std::size_t material_index) {
  return ToStorage(checked.test_particles.particles).arrays[material_index];
}

std::expected<void, ParticlesFailure> CheckAll(const CheckedParticles& checked) {
  return CheckParticles(checked.test_particles.particles, checked.test_grid.grid.all_blocks());
}

TEST(CheckParticles, GoodParticles_Pass) {
  const CheckedParticles checked = BuildCheckedParticles(kLiquid);
  EXPECT_TRUE(CheckAll(checked).has_value());
}

TEST(CheckParticles, ParticlesWithoutAGrouping_PassOnTheEmptyRange) {
  const std::array<MaterialParticlesSettings, 2> materials = BuildLiquidAndMixture();
  const std::expected<TestParticles, ParticlesFailure> built = BuildTestParticles(materials, 10, kTestGridCellBlocks);
  ASSERT_TRUE(built.has_value());
  EXPECT_TRUE(CheckParticles(built->particles, {.first_block = 0, .block_count = 0}).has_value());
}

TEST(CheckParticles, NaNPosition_IsBadInput) {
  CheckedParticles checked = BuildCheckedParticles(kLiquid);
  ToArrays(checked, kLiquid).position.committed.data()[4].y = std::nan("");
  const std::expected<void, ParticlesFailure> result = CheckAll(checked);
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().error, ParticlesError::kBadInput);
  EXPECT_EQ(result.error().material_index, kLiquid);
  EXPECT_EQ(result.error().particle_id, ToId(checked, kLiquid, 4));
  EXPECT_TRUE(std::isnan(result.error().magnitude));
}

TEST(CheckParticles, MassNotAbove0_IsBadInputWithTheMass) {
  CheckedParticles checked = BuildCheckedParticles(kLiquid);
  ToArrays(checked, kLiquid).mass.committed.data()[3] = 0;
  const std::expected<void, ParticlesFailure> result = CheckAll(checked);
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().particle_id, ToId(checked, kLiquid, 3));
  EXPECT_EQ(result.error().magnitude, 0.0);
}

TEST(CheckParticles, FractionsOff_IsBadInput) {
  CheckedParticles checked = BuildCheckedParticles(kLiquid);
  double* fractions = ToArrays(checked, kMixture).ingredient_fractions.committed.data();
  fractions[(2 * kIngredientCount) + 2] = 0.3;  // The third particle: 0.5 + 0.25 + 0.3.
  const std::expected<void, ParticlesFailure> result = CheckAll(checked);
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().error, ParticlesError::kBadInput);
  EXPECT_EQ(result.error().material_index, kMixture);
  EXPECT_EQ(result.error().particle_id, ToId(checked, kMixture, 2));
  EXPECT_EQ(result.error().magnitude, 0.5 + 0.25 + 0.3);
}

TEST(CheckParticles, FractionsWithinTheToleranceOrNegative_PassOrFail) {
  CheckedParticles checked = BuildCheckedParticles(kLiquid);
  double* fractions = ToArrays(checked, kMixture).ingredient_fractions.committed.data();
  fractions[2] = 0.25 + (0.5 * kFractionSumTolerance);
  EXPECT_TRUE(CheckAll(checked).has_value());
  fractions[2] = 0.25 + (2 * kFractionSumTolerance);
  EXPECT_FALSE(CheckAll(checked).has_value());
  fractions[1] = -0.25;
  fractions[2] = 0.75;  // The sum is 1 again, but one fraction is below 0.
  const std::expected<void, ParticlesFailure> result = CheckAll(checked);
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().magnitude, -0.25);
}

TEST(CheckParticles, IdsNotAscendingInACell_IsBadInput) {
  CheckedParticles checked = BuildCheckedParticles(kLiquid);
  std::uint64_t* ids = ToArrays(checked, kLiquid).id.committed.data();
  const std::uint64_t first_id = ids[0];
  const std::uint64_t second_id = ids[1];
  ids[0] = second_id;  // Cell place 0 of block 0 now holds the ids 4, 2 (of the six).
  ids[1] = first_id;
  const std::expected<void, ParticlesFailure> result = CheckAll(checked);
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().error, ParticlesError::kBadInput);
  EXPECT_EQ(result.error().particle_id, first_id);
  EXPECT_EQ(result.error().magnitude, static_cast<double>(second_id));
}

TEST(CheckParticles, IdBelowTheIdBeforeItInAnotherCell_IsNoFailure) {
  const CheckedParticles checked = BuildCheckedParticles(kLiquid);
  // The grouped ids 2, 4 | 6 | 1 | 3 | 5 of the six: 6 starts cell place 1 and 1 starts block 1, below the ids before.
  EXPECT_TRUE(CheckAll(checked).has_value());
  EXPECT_GT(ToId(checked, kLiquid, 2), ToId(checked, kLiquid, 3));
}

TEST(CheckParticles, TwoBad_NamesLowestId) {
  CheckedParticles checked = BuildCheckedParticles(kLiquid);
  MaterialStorage& arrays = ToArrays(checked, kLiquid);
  arrays.mass.committed.data()[2] = std::nan("");  // The id 6, in block 0.
  arrays.mass.committed.data()[4] = -1;  // The id 3, in block 2: a later block, a lower id.
  const std::expected<void, ParticlesFailure> result = CheckAll(checked);
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().particle_id, ToId(checked, kLiquid, 4));
  EXPECT_EQ(result.error().magnitude, -1.0);
}

TEST(CheckParticles, BadInTwoMaterials_NamesTheLowestIdOfAllMaterials) {
  // The mixture's ids are 1 to 6 and the liquid's 7 to 12, and the liquid has the lower material index. So the higher
  // index holds the lower failing id.
  CheckedParticles checked = BuildCheckedParticles(kMixture);
  static_assert(kLiquid < kMixture);
  ToArrays(checked, kLiquid).mass.committed.data()[0] = -1;
  ToArrays(checked, kMixture).mass.committed.data()[3] = -2;
  const std::expected<void, ParticlesFailure> result = CheckAll(checked);
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().material_index, kMixture);
  EXPECT_EQ(result.error().particle_id, ToId(checked, kMixture, 3));
  EXPECT_EQ(result.error().magnitude, -2.0);
}

TEST(CheckParticles, BadParticleOutsideTheRange_IsNotSeen) {
  CheckedParticles checked = BuildCheckedParticles(kLiquid);
  ToArrays(checked, kLiquid).mass.committed.data()[5] = -1;  // Block 2.
  const grid::StaggeredGrid& grid = checked.test_grid.grid;
  const grid::CellBlockRange first_two = {.first_block = 0, .block_count = 2};
  EXPECT_TRUE(CheckParticles(checked.test_particles.particles, first_two).has_value());
  EXPECT_FALSE(CheckParticles(checked.test_particles.particles, {.first_block = 2, .block_count = 1}).has_value());
  EXPECT_FALSE(CheckParticles(checked.test_particles.particles, grid.all_blocks()).has_value());
}

TEST(CheckParticles, RangePastTheBlocksOrEmpty_IsBadInput) {
  const CheckedParticles checked = BuildCheckedParticles(kLiquid);
  const std::array<grid::CellBlockRange, 2> bad_ranges = {
      grid::CellBlockRange{.first_block = 2, .block_count = 2},
      grid::CellBlockRange{.first_block = 1, .block_count = 0},
  };
  for (const grid::CellBlockRange range : bad_ranges) {
    const std::expected<void, ParticlesFailure> result = CheckParticles(checked.test_particles.particles, range);
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().error, ParticlesError::kBadInput);
  }
}

}  // namespace
}  // namespace fluidity::particles
