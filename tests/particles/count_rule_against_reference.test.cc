#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/mat3.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/particles/add_particles.h"
#include "fluidity/particles/adjust_particle_count.h"
#include "fluidity/particles/group_particles_by_block.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/particles_storage.h"
#include "fluidity/particles/particles_try.h"
#include "fluidity/particles/split_and_merge_math.h"
#include "fluidity/particles/testing/count_rule_reference.h"
#include "fluidity/particles/testing/particles_support.h"
#include "fluidity/particles/testing/split_and_merge_cases.h"

// Cascade grid A has 144 blocks, so building it takes longer than the 50 ms of a unit test in a debug build: the cases
// of the count rule on the cascade grids are functional tests for that reason.

namespace fluidity::particles {
namespace {

constexpr grid::GridVersion kVersion{.value = 1};
constexpr std::size_t kLiquidCount = 200;
constexpr std::size_t kSnowCount = 50;
// A particle of size level 0 in the smallest cells splits into 64, and 200 of them into 12,800 at most.
constexpr std::size_t kRoom = 16384;
constexpr double kSplitOffset = 0.4330127018922193;  // sqrt(3) / 4 of 1 m.
constexpr double kInnerSplitOffset = 0.21650635094610965;  // The same of 0.5 m.

using Grid = std::expected<grid::TestGrid, grid::GridFailure>;

// The cloud of one material: positions in [1, 7)^3 m, velocities in [-1, 1) m/s, fitted velocity changes with every
// entry in [-2, 2) 1/s and size levels 0 to 2, all drawn.
std::vector<TestParticle> BuildDrawnParticles(SplitMix64& generator, std::size_t count, bool is_snow) {
  std::vector<TestParticle> particles;
  particles.reserve(count);
  for (std::size_t index = 0; index < count; ++index) {
    TestParticle particle;
    particle.position = {
        .x = 1 + (6 * ComputeNextUnitDouble(generator)),
        .y = 1 + (6 * ComputeNextUnitDouble(generator)),
        .z = 1 + (6 * ComputeNextUnitDouble(generator)),
    };
    particle.velocity = {
        .x = (2 * ComputeNextUnitDouble(generator)) - 1,
        .y = (2 * ComputeNextUnitDouble(generator)) - 1,
        .z = (2 * ComputeNextUnitDouble(generator)) - 1,
    };
    const auto draw_change_entry = [&generator] {
      return (4 * ComputeNextUnitDouble(generator)) - 2;
    };
    particle.fitted_velocity_change = {
        .xx = draw_change_entry(),
        .xy = draw_change_entry(),
        .xz = draw_change_entry(),
        .yx = draw_change_entry(),
        .yy = draw_change_entry(),
        .yz = draw_change_entry(),
        .zx = draw_change_entry(),
        .zy = draw_change_entry(),
        .zz = draw_change_entry(),
    };
    const auto size_level = static_cast<std::uint8_t>(ComputeNextUnitDouble(generator) * kTestSizeLevelCount);
    particle.size_level = ParticleSizeLevel{size_level};
    particle.mass = is_snow ? 0.01 : 0.001;
    particle.rest_volume = particle.mass;
    particles.push_back(particle);
  }
  return particles;
}

// Adds the liquid (ids 1 to 200) and then the snow (ids 201 to 250), groups them on `grid` and commits.
// NOLINTBEGIN(bugprone-easily-swappable-parameters): the liquid and the snow, as the callers name them.
std::expected<TestParticles, ParticlesFailure> BuildCommittedCloud(
    const grid::StaggeredGrid& grid,
    const std::vector<TestParticle>& liquid,
    const std::vector<TestParticle>& snow
) {
  std::array<MaterialParticlesSettings, 2> materials = {BuildSixMaterials()[0], BuildSixMaterials()[2]};
  for (MaterialParticlesSettings& material : materials) {
    material.max_particle_count = kRoom;
  }
  std::expected<TestParticles, ParticlesFailure> built = BuildTestParticles(materials, kRoom, kTestGridCellBlocks);
  if (!built.has_value()) {
    return built;
  }
  std::expected<ParticlesTry, ParticlesFailure> first = BuildTry(built->particles);
  if (!first.has_value()) {
    return std::unexpected(first.error());
  }
  const NewParticlesArrays liquid_arrays = BuildNewParticlesArrays(liquid);
  if (const auto added = AddParticles(*first, 0, liquid_arrays.ToNewParticles(), AddReason::kFromSource);
      !added.has_value()) {
    return std::unexpected(added.error());
  }
  const NewParticlesArrays snow_arrays = BuildNewParticlesArrays(snow);
  const std::vector<Mat3> springy_deformation(
      snow.size(),
      Mat3{.xx = 1, .xy = 0, .xz = 0, .yx = 0, .yy = 1, .yz = 0, .zx = 0, .zy = 0, .zz = 1}
  );
  const std::vector<double> permanent_volume_change(snow.size(), 0.0);
  NewParticles snow_particles = snow_arrays.ToNewParticles();
  snow_particles.springy_deformation = springy_deformation;
  snow_particles.permanent_volume_change = permanent_volume_change;
  if (const auto added = AddParticles(*first, 1, snow_particles, AddReason::kFromSource); !added.has_value()) {
    return std::unexpected(added.error());
  }
  if (const auto grouped = GroupParticlesByBlock(*first, grid); !grouped.has_value()) {
    return std::unexpected(grouped.error());
  }
  if (const auto committed = CommitTry(built->particles, std::move(*first), 0.5); !committed.has_value()) {
    return std::unexpected(committed.error());
  }
  return built;
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// What a pass did to the liquid, read from the try: the ids of the replaced particles in grouped order, and, for each,
// the generations that its descendants in the waiting list show. Reads the waiting list in order: the descendants of
// the parents follow each other, 8^k of the parent k generations smaller.
CountRuleExpectation
ReadActualSplits(const ParticlesStorage& storage, const ParticleFields& fields, std::size_t first_id) {
  CountRuleExpectation actual;
  const WaitingList& waiting = storage.arrays[0].waiting_list;
  std::size_t waiting_place = 0;
  for (std::size_t index = 0; index < fields.particle_count; ++index) {
    if (storage.arrays[0].removal_marks.data()[index] != 255) {
      continue;
    }
    actual.split_ids.push_back(fields.id[index]);
    const int generations =
        static_cast<int>(waiting.size_level.data()[waiting_place]) - static_cast<int>(fields.size_level[index]);
    actual.generations.push_back(generations);
    const std::size_t descendant_count = std::size_t{1} << static_cast<unsigned>(3 * generations);
    for (std::size_t descendant = 0; descendant < descendant_count; ++descendant) {
      // The ids are consecutive from the first new id, in the order of the waiting list.
      EXPECT_EQ(waiting.id.data()[waiting_place + descendant], first_id + waiting_place + descendant);
    }
    waiting_place += descendant_count;
  }
  return actual;
}

// The kinetic energy of the particles of `fields`, J, by the formula of 5.5 at the width of each particle's size level.
double ComputeEnergySum(const ParticleFields& fields, const grid::GridFrame& frame) {
  double energy = 0;
  for (std::size_t index = 0; index < fields.particle_count; ++index) {
    const OneParticle particle = {
        .position = fields.position[index],
        .velocity = fields.velocity.for_next_step[index],
        .fitted_velocity_change = fields.fitted_velocity_change[index],
        .mass = fields.mass[index],
        .rest_volume = fields.rest_volume[index],
        .volume_ratio = fields.volume_ratio[index],
    };
    energy += ComputeReferenceEnergy(particle, grid::ComputeCellWidth(frame, ToSizeLevel(fields.size_level[index])));
  }
  return energy;
}

// The descendants that the splits of `splits` make: 8^generations for each.
std::size_t ReadDescendantCount(const CountRuleExpectation& splits) {
  std::size_t count = 0;
  for (const int generations : splits.generations) {
    count += std::size_t{1} << static_cast<unsigned>(3 * generations);
  }
  return count;
}

// Runs the pass over a drawn cloud on `built_grid` and compares which liquid particles split, and into how many
// generations, with the per-particle reference.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
void CheckWhoIsSplit(const Grid& built_grid, std::uint64_t seed_offset) {
  ASSERT_TRUE(built_grid.has_value());
  const grid::StaggeredGrid& grid = built_grid->grid;
  SplitMix64 generator{.state = kTestSeed + seed_offset};
  const std::vector<TestParticle> liquid = BuildDrawnParticles(generator, kLiquidCount, false);
  const std::vector<TestParticle> snow = BuildDrawnParticles(generator, kSnowCount, true);
  std::expected<TestParticles, ParticlesFailure> cloud = BuildCommittedCloud(grid, liquid, snow);
  ASSERT_TRUE(cloud.has_value());
  Particles& particles = cloud->particles;

  std::vector<CountRuleParticle> reference_particles;
  reference_particles.reserve(liquid.size());
  for (std::size_t index = 0; index < liquid.size(); ++index) {
    reference_particles.push_back({
        .id = index + 1,
        .position = liquid[index].position,
        .size_level = liquid[index].size_level,
        .flags = kCarriesFittedChange,
    });
  }
  const CountRuleExpectation expected =
      BuildCountRuleReference(grid.tables(RunOn::kCpu), reference_particles, CountRule::kMayBeSplitAndMerged);
  ASSERT_FALSE(expected.split_ids.empty());

  // The try groups for the grid first, as the pass requires.
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(particles);
  ASSERT_TRUE(particles_try.has_value());
  ASSERT_TRUE(GroupParticlesByBlock(*particles_try, grid).has_value());
  const std::uint64_t first_new_id = ParticlesTryAccess::State(*particles_try).next_particle_id;
  const std::expected<ParticleFields, ParticlesFailure> liquid_fields =
      BuildFieldsToRead(*particles_try, 0, grid.all_blocks());
  const std::expected<ParticleFields, ParticlesFailure> snow_fields =
      BuildFieldsToRead(*particles_try, 1, grid.all_blocks());
  ASSERT_TRUE(liquid_fields.has_value());
  ASSERT_TRUE(snow_fields.has_value());
  // Snow, as grouped: every value of every particle is kept to the bit.
  const std::vector<std::uint64_t> snow_words = ToFieldWords(*snow_fields);
  ASSERT_FALSE(snow_words.empty());

  const std::expected<ParticleAmounts, ParticlesFailure> amounts_before = ComputeAmounts(*liquid_fields);
  ASSERT_TRUE(amounts_before.has_value());
  const grid::GridFrame frame = grid.tables(RunOn::kCpu).frame;
  const double energy_before = ComputeEnergySum(*liquid_fields, frame);

  const std::expected<AdjustParticleCountResult, ParticlesFailure> adjusted =
      AdjustParticleCount(*particles_try, grid, grid.all_blocks());
  ASSERT_TRUE(adjusted.has_value());

  CountRuleExpectation actual = ReadActualSplits(ToStorage(particles), *liquid_fields, first_new_id);
  // The merge half is not made yet: the chunks and their fates are the reference's own.
  actual.chunks = expected.chunks;
  actual.fates = expected.fates;
  EXPECT_EQ(FindFirstCountRuleDifference(expected, actual), std::string{});

  std::size_t too_small_count = 0;
  for (const std::vector<std::uint64_t>& chunk : expected.chunks) {
    too_small_count += chunk.size();
  }
  EXPECT_EQ(adjusted->split_count, expected.split_ids.size());
  EXPECT_EQ(adjusted->mismatched_particle_count, expected.split_ids.size() + too_small_count);
  EXPECT_EQ(adjusted->merged_group_count, 0U);

  // The splits keep the amounts and the energy of the liquid: the children that wait are placed by a second grouping,
  // and the too small particles stay as they are.
  EXPECT_NEAR(adjusted->kinetic_energy_change, 0.0, 1e-13 * energy_before);
  ASSERT_TRUE(GroupParticlesByBlock(*particles_try, grid).has_value());
  const std::expected<ParticleFields, ParticlesFailure> liquid_after =
      BuildFieldsToRead(*particles_try, 0, grid.all_blocks());
  ASSERT_TRUE(liquid_after.has_value());
  const std::expected<ParticleAmounts, ParticlesFailure> amounts_after = ComputeAmounts(*liquid_after);
  ASSERT_TRUE(amounts_after.has_value());
  EXPECT_NEAR(amounts_after->mass, amounts_before->mass, 1e-13 * amounts_before->mass);
  EXPECT_NEAR(amounts_after->rest_volume, amounts_before->rest_volume, 1e-13 * amounts_before->rest_volume);
  EXPECT_NEAR(amounts_after->current_volume, amounts_before->current_volume, 1e-13 * amounts_before->current_volume);
  EXPECT_NEAR(amounts_after->momentum.x, amounts_before->momentum.x, 1e-13 * amounts_before->mass);
  EXPECT_NEAR(amounts_after->momentum.y, amounts_before->momentum.y, 1e-13 * amounts_before->mass);
  EXPECT_NEAR(amounts_after->momentum.z, amounts_before->momentum.z, 1e-13 * amounts_before->mass);
  EXPECT_NEAR(ComputeEnergySum(*liquid_after, frame), energy_before, 1e-12 * energy_before);
  EXPECT_EQ(liquid_after->particle_count, liquid.size() - expected.split_ids.size() + ReadDescendantCount(actual));

  // No snow particle is marked or waits, and its arrays are as they were.
  EXPECT_EQ(ParticlesTryAccess::State(*particles_try).materials[1].removal_mark_count, 0U);
  EXPECT_EQ(ParticlesTryAccess::State(*particles_try).materials[1].waiting_count, 0U);
  const std::expected<ParticleFields, ParticlesFailure> snow_after =
      BuildFieldsToRead(*particles_try, 1, grid.all_blocks());
  ASSERT_TRUE(snow_after.has_value());
  ASSERT_EQ(snow_after->particle_count, kSnowCount);
  EXPECT_EQ(ToFieldWords(*snow_after), snow_words);
}

TEST(AdjustParticleCount, WhoIsSplit_MatchesPerParticleReference) {
  // The cascade grids A (3 size levels in use) and B and the centre-split grid (2 in use), the frame having 3.
  CheckWhoIsSplit(BuildCascadeGrid(0, kVersion, RunOn::kCpu), 0);
  CheckWhoIsSplit(BuildCascadeGrid(1, kVersion, RunOn::kCpu), 1);
  CheckWhoIsSplit(BuildCentreSplitGrid(kVersion, RunOn::kCpu), 2);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(AdjustParticleCount, TooLargeInSurfaceCell_SplitToSmallestInOnePass) {
  const Grid built_grid = BuildCascadeGrid(0, kVersion, RunOn::kCpu);
  ASSERT_TRUE(built_grid.has_value());
  const grid::StaggeredGrid& grid = built_grid->grid;
  std::array<MaterialParticlesSettings, 1> materials = {BuildSixMaterials()[0]};
  materials[0].max_particle_count = kRoom;
  std::expected<TestParticles, ParticlesFailure> built = BuildTestParticles(materials, kRoom, kTestGridCellBlocks);
  ASSERT_TRUE(built.has_value());
  Particles& particles = built->particles;
  std::expected<ParticlesTry, ParticlesFailure> first = BuildTry(particles);
  ASSERT_TRUE(first.has_value());
  const NewParticlesArrays parent = BuildNewParticlesArrays(BuildSplitParent());
  ASSERT_TRUE(AddParticles(*first, 0, parent.ToNewParticles(), AddReason::kFromSource).has_value());
  ASSERT_TRUE(GroupParticlesByBlock(*first, grid).has_value());
  ASSERT_TRUE(CommitTry(particles, std::move(*first), 0.5).has_value());

  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(particles);
  ASSERT_TRUE(particles_try.has_value());
  ASSERT_TRUE(GroupParticlesByBlock(*particles_try, grid).has_value());
  const std::expected<AdjustParticleCountResult, ParticlesFailure> adjusted =
      AdjustParticleCount(*particles_try, grid, grid.all_blocks());
  ASSERT_TRUE(adjusted.has_value());
  EXPECT_EQ(adjusted->split_count, 1U);
  EXPECT_EQ(adjusted->mismatched_particle_count, 1U);
  EXPECT_EQ(particles_try->waiting_count(), 64U);
  // Energy of the parent: (8 / 2) (14 + 285 / 4) = 341 J, kept up to rounding.
  EXPECT_NEAR(adjusted->kinetic_energy_change, 0.0, 1e-13 * 341.0);

  ASSERT_TRUE(GroupParticlesByBlock(*particles_try, grid).has_value());
  const std::expected<ParticleFields, ParticlesFailure> fields =
      BuildFieldsToRead(*particles_try, 0, grid.all_blocks());
  ASSERT_TRUE(fields.has_value());
  ASSERT_EQ(fields->particle_count, 64U);
  Vec3 momentum{};
  double mass_sum = 0;
  std::vector<std::uint64_t> ids(fields->id, fields->id + fields->particle_count);
  std::ranges::sort(ids);
  for (std::size_t index = 0; index < 64; ++index) {
    EXPECT_EQ(ids[index], 2 + index);
  }
  for (std::size_t index = 0; index < 64; ++index) {
    EXPECT_EQ(fields->size_level[index], ParticleSizeLevel{2});
    EXPECT_EQ(fields->mass[index], 0.125);
    EXPECT_EQ(fields->rest_volume[index], 2.0 / 64.0);
    EXPECT_EQ(fields->merge_wait_passes[index], 0U);
    // The id gives the descendant: the first generation's child index is the high octal digit of id - 2.
    const std::uint64_t descendant = fields->id[index] - 2;
    const std::uint64_t first = descendant / 8;
    const std::uint64_t second = descendant % 8;
    const double move_x = ((first & 1U) != 0 ? kSplitOffset : -kSplitOffset)
        + ((second & 1U) != 0 ? kInnerSplitOffset : -kInnerSplitOffset);
    const double move_y = ((first & 2U) != 0 ? kSplitOffset : -kSplitOffset)
        + ((second & 2U) != 0 ? kInnerSplitOffset : -kInnerSplitOffset);
    const double move_z = ((first & 4U) != 0 ? kSplitOffset : -kSplitOffset)
        + ((second & 4U) != 0 ? kInnerSplitOffset : -kInnerSplitOffset);
    EXPECT_NEAR(fields->position[index].x, 3.5 + move_x, 1e-14);
    EXPECT_NEAR(fields->position[index].y, 3.5 + move_y, 1e-14);
    EXPECT_NEAR(fields->position[index].z, 3.5 + move_z, 1e-14);
    EXPECT_NEAR(fields->velocity.for_next_step[index].x, 1 + move_x + (2 * move_y) + (3 * move_z), 1e-13);
    EXPECT_NEAR(fields->velocity.for_next_step[index].y, 2 + (4 * move_x) + (5 * move_y) + (6 * move_z), 1e-13);
    EXPECT_NEAR(fields->velocity.for_next_step[index].z, 3 + (7 * move_x) + (8 * move_y) + (9 * move_z), 1e-13);
    mass_sum += fields->mass[index];
    momentum = momentum + (fields->velocity.for_next_step[index] * fields->mass[index]);
  }
  EXPECT_NEAR(mass_sum, 8.0, 8e-15);
  EXPECT_NEAR(momentum.x, 8.0, 8e-15);
  EXPECT_NEAR(momentum.y, 16.0, 16e-15);
  EXPECT_NEAR(momentum.z, 24.0, 24e-15);

  // A second pass finds every descendant at the size level of its cell.
  const std::expected<AdjustParticleCountResult, ParticlesFailure> second_pass =
      AdjustParticleCount(*particles_try, grid, grid.all_blocks());
  ASSERT_TRUE(second_pass.has_value());
  EXPECT_EQ(second_pass->mismatched_particle_count, 0U);
  EXPECT_EQ(second_pass->split_count, 0U);
}

}  // namespace
}  // namespace fluidity::particles
