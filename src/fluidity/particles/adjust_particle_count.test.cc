#include "fluidity/particles/adjust_particle_count.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/mat3.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/particles/add_particles.h"
#include "fluidity/particles/group_particles_by_block.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/particles_storage.h"
#include "fluidity/particles/particles_try.h"
#include "fluidity/particles/testing/particles_support.h"

namespace fluidity::particles {
namespace {

constexpr grid::GridVersion kFirstVersion{.value = 1};
constexpr grid::GridVersion kSecondVersion{.value = 2};
constexpr std::size_t kMaxAddedPerTry = 80;
constexpr double kSplitOffset = 0.4330127018922193;  // sqrt(3) / 4 of the cell width 1 m of size level 0.
constexpr std::uint8_t kReplacedMark = 255;
constexpr std::uint8_t kAllFlagsButFittedChange = 0xFE;  // Every bit of the flags byte but kCarriesFittedChange.

// Particles of one material, committed on a grid.
struct CommittedScene {
  TestParticles test_particles;
};

// Adds `particles` to material 0, groups them on `grid` and commits, so that a new try holds them grouped.
CommittedScene BuildCommittedScene(
    const MaterialParticlesSettings& material,
    std::span<const TestParticle> particles,
    const grid::StaggeredGrid& grid,
    std::size_t max_added_per_try
) {
  const std::array<MaterialParticlesSettings, 1> materials = {material};
  std::expected<TestParticles, ParticlesFailure> built =
      BuildTestParticles(materials, max_added_per_try, kTestGridCellBlocks);
  EXPECT_TRUE(built.has_value());
  std::expected<ParticlesTry, ParticlesFailure> first = BuildTry(built->particles);
  EXPECT_TRUE(first.has_value());
  const NewParticlesArrays arrays = BuildNewParticlesArrays(particles);
  EXPECT_TRUE(AddParticles(*first, 0, arrays.ToNewParticles(), AddReason::kFromSource).has_value());
  EXPECT_TRUE(GroupParticlesByBlock(*first, grid).has_value());
  EXPECT_TRUE(CommitTry(built->particles, std::move(*first), 0.5).has_value());
  return {.test_particles = std::move(*built)};
}

// Particles of the grid's cell size: BuildSplitParent has size level 0.
TestParticle BuildParticleAt(Vec3 position, int size_level, double mass) {
  return {
      .position = position,
      .size_level = ParticleSizeLevel{static_cast<std::uint8_t>(size_level)},
      .mass = mass,
      .rest_volume = mass / 4,
      .volume_ratio = 1,
      .velocity = {.x = 0, .y = 0, .z = 0},
      .fitted_velocity_change = Mat3{},
      .flags = kCarriesFittedChange,
  };
}

// The energy of the split parent: (m / 2) (|v|^2 + (H^2 / 4) |C|^2), H = 1 m, |C|^2 = 285.
constexpr double kSplitParentEnergy = 4.0 * (14.0 + (0.25 * 285.0));

std::vector<std::uint64_t> CopyIds(const ParticleFields& fields) {
  return {fields.id, fields.id + fields.particle_count};
}

std::size_t ComputeMarkCount(ParticlesTry& particles_try) {
  return ParticlesTryAccess::State(particles_try).materials[0].removal_mark_count;
}

// Starts a try on the committed particles and groups it for `grid`, as AdjustParticleCount requires.
std::expected<ParticlesTry, ParticlesFailure> BuildGroupedTry(Particles& particles, const grid::StaggeredGrid& grid) {
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(particles);
  if (!particles_try.has_value()) {
    return particles_try;
  }
  if (const auto grouped = GroupParticlesByBlock(*particles_try, grid); !grouped.has_value()) {
    return std::unexpected(grouped.error());
  }
  return particles_try;
}

// What a try holds that a pass must leave alone when it fails: the arrays the try changed and the next id.
struct TrySnapshot {
  std::uint32_t changed_arrays = 0;
  std::uint64_t next_particle_id = 0;
};

TrySnapshot TakeSnapshot(ParticlesTry& particles_try) {
  const ParticlesTryState& state = ParticlesTryAccess::State(particles_try);
  return {.changed_arrays = state.materials[0].changed_arrays, .next_particle_id = state.next_particle_id};
}

// The try holds what it held at `before`: nothing waits, nothing is marked, no array changed since and no id was given.
void CheckTryIsAsItWas(ParticlesTry& particles_try, const TrySnapshot& before) {
  EXPECT_EQ(particles_try.waiting_count(), 0U);
  EXPECT_EQ(ComputeMarkCount(particles_try), 0U);
  const TrySnapshot now = TakeSnapshot(particles_try);
  EXPECT_EQ(now.changed_arrays, before.changed_arrays);
  EXPECT_EQ(now.next_particle_id, before.next_particle_id);
}

TEST(AdjustParticleCount, TryGroupedForOtherGrid_IsStale) {
  const auto big_cells = BuildBigCellsGrid(kFirstVersion, RunOn::kCpu);
  const auto centre_split = BuildCentreSplitGrid(kSecondVersion, RunOn::kCpu);
  ASSERT_TRUE(big_cells.has_value());
  ASSERT_TRUE(centre_split.has_value());
  CommittedScene scene =
      BuildCommittedScene(BuildSixMaterials()[0], BuildSplitParent(), big_cells->grid, kMaxAddedPerTry);
  // The try grouped, but for the grid of version 1 and the pass is for the grid of version 2.
  std::expected<ParticlesTry, ParticlesFailure> particles_try =
      BuildGroupedTry(scene.test_particles.particles, big_cells->grid);
  ASSERT_TRUE(particles_try.has_value());
  const TrySnapshot before = TakeSnapshot(*particles_try);
  const std::expected<AdjustParticleCountResult, ParticlesFailure> adjusted =
      AdjustParticleCount(*particles_try, centre_split->grid, centre_split->grid.all_blocks());
  ASSERT_FALSE(adjusted.has_value());
  EXPECT_EQ(adjusted.error().error, ParticlesError::kGroupingStale);
  CheckTryIsAsItWas(*particles_try, before);
}

TEST(AdjustParticleCount, TryNotGroupedInThisTry_IsStale) {
  const auto centre_split = BuildCentreSplitGrid(kFirstVersion, RunOn::kCpu);
  ASSERT_TRUE(centre_split.has_value());
  // The committed grouping is for this very grid, but an earlier try made it.
  CommittedScene scene =
      BuildCommittedScene(BuildSixMaterials()[0], BuildSplitParent(), centre_split->grid, kMaxAddedPerTry);
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(scene.test_particles.particles);
  ASSERT_TRUE(particles_try.has_value());
  const TrySnapshot before = TakeSnapshot(*particles_try);
  const std::expected<AdjustParticleCountResult, ParticlesFailure> adjusted =
      AdjustParticleCount(*particles_try, centre_split->grid, centre_split->grid.all_blocks());
  ASSERT_FALSE(adjusted.has_value());
  EXPECT_EQ(adjusted.error().error, ParticlesError::kGroupingStale);
  EXPECT_EQ(adjusted.error().magnitude, 0.0);
  CheckTryIsAsItWas(*particles_try, before);

  // Once this try groups, the pass runs.
  ASSERT_TRUE(GroupParticlesByBlock(*particles_try, centre_split->grid).has_value());
  const std::expected<AdjustParticleCountResult, ParticlesFailure> grouped_pass =
      AdjustParticleCount(*particles_try, centre_split->grid, centre_split->grid.all_blocks());
  ASSERT_TRUE(grouped_pass.has_value());
  EXPECT_EQ(grouped_pass->split_count, 1U);
}

// A particle that a stage moved into smaller cells after the grouping of an earlier try is split only after this try
// groups: the pass reads the size level of the block, which is exact for the positions of the grouping of this try.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(AdjustParticleCount, MovedIntoSmallerCells_IsStaleUntilGroupedThenSplit) {
  const auto centre_split = BuildCentreSplitGrid(kFirstVersion, RunOn::kCpu);
  ASSERT_TRUE(centre_split.has_value());
  // Committed in a big cell, where its size level 0 matches.
  const std::vector<TestParticle> particles = {BuildParticleAt({.x = 0.5, .y = 0.5, .z = 0.5}, 0, 8.0)};
  CommittedScene scene = BuildCommittedScene(BuildSixMaterials()[0], particles, centre_split->grid, kMaxAddedPerTry);
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(scene.test_particles.particles);
  ASSERT_TRUE(particles_try.has_value());
  // The particle moves to the middle of the region of smaller cells, where the cells have size level 1.
  const std::expected<ParticleFieldsToChange, ParticlesFailure> to_change =
      BuildFieldsToChange(*particles_try, 0, centre_split->grid.all_blocks(), ToFieldList({Field::kPosition}));
  ASSERT_TRUE(to_change.has_value());
  to_change->position.write[0] = {.x = 3.5, .y = 3.5, .z = 3.5};
  const TrySnapshot before = TakeSnapshot(*particles_try);

  const std::expected<AdjustParticleCountResult, ParticlesFailure> stale =
      AdjustParticleCount(*particles_try, centre_split->grid, centre_split->grid.all_blocks());
  ASSERT_FALSE(stale.has_value());
  EXPECT_EQ(stale.error().error, ParticlesError::kGroupingStale);
  CheckTryIsAsItWas(*particles_try, before);

  ASSERT_TRUE(GroupParticlesByBlock(*particles_try, centre_split->grid).has_value());
  const std::expected<AdjustParticleCountResult, ParticlesFailure> adjusted =
      AdjustParticleCount(*particles_try, centre_split->grid, centre_split->grid.all_blocks());
  ASSERT_TRUE(adjusted.has_value());
  EXPECT_EQ(adjusted->mismatched_particle_count, 1U);
  EXPECT_EQ(adjusted->split_count, 1U);
  EXPECT_EQ(particles_try->waiting_count(), 8U);
  EXPECT_EQ(ComputeMarkCount(*particles_try), 1U);
}

TEST(AdjustParticleCount, EmptyRange_IsBadInput) {
  const auto centre_split = BuildCentreSplitGrid(kFirstVersion, RunOn::kCpu);
  ASSERT_TRUE(centre_split.has_value());
  CommittedScene scene =
      BuildCommittedScene(BuildSixMaterials()[0], BuildSplitParent(), centre_split->grid, kMaxAddedPerTry);
  std::expected<ParticlesTry, ParticlesFailure> particles_try =
      BuildGroupedTry(scene.test_particles.particles, centre_split->grid);
  ASSERT_TRUE(particles_try.has_value());
  const TrySnapshot before = TakeSnapshot(*particles_try);
  const std::expected<AdjustParticleCountResult, ParticlesFailure> empty =
      AdjustParticleCount(*particles_try, centre_split->grid, {.first_block = 0, .block_count = 0});
  ASSERT_FALSE(empty.has_value());
  EXPECT_EQ(empty.error().error, ParticlesError::kBadInput);
  // A range that ends past the last block is bad as well, and so is one that starts there.
  const std::uint32_t block_count = centre_split->grid.counts().cell_blocks;
  const std::expected<AdjustParticleCountResult, ParticlesFailure> too_long =
      AdjustParticleCount(*particles_try, centre_split->grid, {.first_block = 1, .block_count = block_count});
  ASSERT_FALSE(too_long.has_value());
  EXPECT_EQ(too_long.error().error, ParticlesError::kBadInput);
  CheckTryIsAsItWas(*particles_try, before);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(AdjustParticleCount, Snow_IsLeftAlone) {
  const auto centre_split = BuildCentreSplitGrid(kFirstVersion, RunOn::kCpu);
  ASSERT_TRUE(centre_split.has_value());
  // Snow particles of size level 0 at P, where the cells have size level 1: a liquid particle there would be too large.
  const std::array<MaterialParticlesSettings, 1> materials = {BuildSixMaterials()[2]};
  std::expected<TestParticles, ParticlesFailure> built =
      BuildTestParticles(materials, kMaxAddedPerTry, kTestGridCellBlocks);
  ASSERT_TRUE(built.has_value());
  std::expected<ParticlesTry, ParticlesFailure> first = BuildTry(built->particles);
  ASSERT_TRUE(first.has_value());
  const std::vector<TestParticle> snow = BuildSplitParent();
  const NewParticlesArrays arrays = BuildNewParticlesArrays(snow);
  const std::vector<Mat3> springy_deformation(
      1,
      Mat3{.xx = 1, .xy = 0, .xz = 0, .yx = 0, .yy = 1, .yz = 0, .zx = 0, .zy = 0, .zz = 1}
  );
  const std::vector<double> permanent_volume_change(1, 0.0);
  NewParticles new_particles = arrays.ToNewParticles();
  new_particles.springy_deformation = springy_deformation;
  new_particles.permanent_volume_change = permanent_volume_change;
  ASSERT_TRUE(AddParticles(*first, 0, new_particles, AddReason::kFromSource).has_value());
  ASSERT_TRUE(GroupParticlesByBlock(*first, centre_split->grid).has_value());
  ASSERT_TRUE(CommitTry(built->particles, std::move(*first), 0.5).has_value());

  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildGroupedTry(built->particles, centre_split->grid);
  ASSERT_TRUE(particles_try.has_value());
  const TrySnapshot try_before = TakeSnapshot(*particles_try);
  const std::expected<ParticleFields, ParticlesFailure> before =
      BuildFieldsToRead(*particles_try, 0, centre_split->grid.all_blocks());
  ASSERT_TRUE(before.has_value());
  ASSERT_EQ(before->particle_count, 1U);
  const std::vector<std::uint64_t> words_before = ToFieldWords(*before);

  const std::expected<AdjustParticleCountResult, ParticlesFailure> adjusted =
      AdjustParticleCount(*particles_try, centre_split->grid, centre_split->grid.all_blocks());
  ASSERT_TRUE(adjusted.has_value());
  EXPECT_EQ(adjusted->split_count, 0U);
  EXPECT_EQ(adjusted->merged_group_count, 0U);
  EXPECT_EQ(adjusted->mismatched_particle_count, 0U);
  EXPECT_EQ(adjusted->kinetic_energy_change, 0.0);
  EXPECT_EQ(particles_try->waiting_count(), 0U);
  CheckTryIsAsItWas(*particles_try, try_before);
  const std::expected<ParticleFields, ParticlesFailure> after =
      BuildFieldsToRead(*particles_try, 0, centre_split->grid.all_blocks());
  ASSERT_TRUE(after.has_value());
  ASSERT_EQ(after->particle_count, 1U);
  EXPECT_EQ(after->merge_wait_passes, nullptr);
  // Every array of the particle is as it was, to the bit.
  EXPECT_EQ(ToFieldWords(*after), words_before);
}

// Checks the eight children of the split parent (id 1, which the pass replaced) after a grouping that placed them: the
// ids 2 to 9 with the size level 1, mass 1 kg, rest volume 0.25 m3, volume ratio 0.5, the position and the velocity
// that the formula of the split gives for the child of that id.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
void CheckEightChildrenOfSplitParent(const ParticleFields& fields) {
  ASSERT_EQ(fields.particle_count, 8U);
  std::vector<std::uint64_t> ids = CopyIds(fields);
  std::ranges::sort(ids);
  EXPECT_EQ(ids, (std::vector<std::uint64_t>{2, 3, 4, 5, 6, 7, 8, 9}));
  for (std::size_t index = 0; index < 8; ++index) {
    const std::uint64_t child_index = fields.id[index] - 2;
    const double move_x = (child_index & 1U) != 0 ? kSplitOffset : -kSplitOffset;
    const double move_y = (child_index & 2U) != 0 ? kSplitOffset : -kSplitOffset;
    const double move_z = (child_index & 4U) != 0 ? kSplitOffset : -kSplitOffset;
    EXPECT_NEAR(fields.position[index].x, 3.5 + move_x, 1e-15);
    EXPECT_NEAR(fields.position[index].y, 3.5 + move_y, 1e-15);
    EXPECT_NEAR(fields.position[index].z, 3.5 + move_z, 1e-15);
    EXPECT_NEAR(fields.velocity.for_next_step[index].x, 1 + (1 * move_x) + (2 * move_y) + (3 * move_z), 1e-14);
    EXPECT_NEAR(fields.velocity.for_next_step[index].y, 2 + (4 * move_x) + (5 * move_y) + (6 * move_z), 1e-14);
    EXPECT_NEAR(fields.velocity.for_next_step[index].z, 3 + (7 * move_x) + (8 * move_y) + (9 * move_z), 1e-14);
    EXPECT_EQ(fields.size_level[index], ParticleSizeLevel{1});
    EXPECT_EQ(fields.mass[index], 1.0);
    EXPECT_EQ(fields.rest_volume[index], 0.25);
    EXPECT_EQ(fields.volume_ratio[index], 0.5);
    EXPECT_EQ(fields.flags[index], kCarriesFittedChange);
    EXPECT_EQ(fields.merge_wait_passes[index], 0U);
    EXPECT_EQ(fields.fitted_velocity_change[index].yz, 6.0);
  }
}

// The amounts of the split parent (mass 8 kg, rest volume 2 m3, current volume 1 m3, momentum 8 times {1, 2, 3}) are
// the amounts of its children.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
void CheckAmountsOfSplitParent(const ParticleFields& fields) {
  const std::expected<ParticleAmounts, ParticlesFailure> amounts = ComputeAmounts(fields);
  ASSERT_TRUE(amounts.has_value());
  EXPECT_NEAR(amounts->mass, 8.0, 8e-13);
  EXPECT_NEAR(amounts->rest_volume, 2.0, 2e-13);
  EXPECT_NEAR(amounts->current_volume, 1.0, 1e-13);
  EXPECT_NEAR(amounts->momentum.x, 8.0, 8e-13);
  EXPECT_NEAR(amounts->momentum.y, 16.0, 16e-13);
  EXPECT_NEAR(amounts->momentum.z, 24.0, 24e-13);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(AdjustParticleCount, ParticleInSmallerCells_IsSplitOnce) {
  const auto big_cells = BuildBigCellsGrid(kFirstVersion, RunOn::kCpu);
  const auto centre_split = BuildCentreSplitGrid(kSecondVersion, RunOn::kCpu);
  ASSERT_TRUE(big_cells.has_value());
  ASSERT_TRUE(centre_split.has_value());
  CommittedScene scene =
      BuildCommittedScene(BuildSixMaterials()[0], BuildSplitParent(), big_cells->grid, kMaxAddedPerTry);
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(scene.test_particles.particles);
  ASSERT_TRUE(particles_try.has_value());
  // The resize split the region: the particle is regrouped for the new grid, where its cell is of size level 1.
  ASSERT_TRUE(GroupParticlesByBlock(*particles_try, centre_split->grid).has_value());

  const std::expected<AdjustParticleCountResult, ParticlesFailure> adjusted =
      AdjustParticleCount(*particles_try, centre_split->grid, centre_split->grid.all_blocks());
  ASSERT_TRUE(adjusted.has_value());
  EXPECT_EQ(adjusted->split_count, 1U);
  EXPECT_EQ(adjusted->mismatched_particle_count, 1U);
  EXPECT_EQ(adjusted->merged_group_count, 0U);
  EXPECT_EQ(adjusted->skipped_too_spread_count, 0U);
  EXPECT_EQ(adjusted->waiting_particle_count, 0U);
  EXPECT_EQ(adjusted->lone_particle_count, 0U);
  EXPECT_EQ(adjusted->kinetic_energy_lost, 0.0);
  EXPECT_NEAR(adjusted->kinetic_energy_change, 0.0, 1e-13 * kSplitParentEnergy);
  // The parent is replaced, its eight children wait, and ids 2 to 9 are given.
  EXPECT_EQ(particles_try->waiting_count(), 8U);
  EXPECT_EQ(ComputeMarkCount(*particles_try), 1U);
  EXPECT_EQ(ToStorage(scene.test_particles.particles).arrays[0].removal_marks.data()[0], kReplacedMark);
  EXPECT_EQ(ParticlesTryAccess::State(*particles_try).next_particle_id, 10U);

  ASSERT_TRUE(GroupParticlesByBlock(*particles_try, centre_split->grid).has_value());
  const std::expected<ParticleFields, ParticlesFailure> fields =
      BuildFieldsToRead(*particles_try, 0, centre_split->grid.all_blocks());
  ASSERT_TRUE(fields.has_value());
  CheckEightChildrenOfSplitParent(*fields);
  CheckAmountsOfSplitParent(*fields);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(AdjustParticleCount, DriftedIntoSmallerCells_IsSplitWithoutResize) {
  const auto centre_split = BuildCentreSplitGrid(kFirstVersion, RunOn::kCpu);
  ASSERT_TRUE(centre_split.has_value());
  CommittedScene scene =
      BuildCommittedScene(BuildSixMaterials()[0], BuildSplitParent(), centre_split->grid, kMaxAddedPerTry);
  std::expected<ParticlesTry, ParticlesFailure> particles_try =
      BuildGroupedTry(scene.test_particles.particles, centre_split->grid);
  ASSERT_TRUE(particles_try.has_value());

  const std::expected<AdjustParticleCountResult, ParticlesFailure> first_pass =
      AdjustParticleCount(*particles_try, centre_split->grid, centre_split->grid.all_blocks());
  ASSERT_TRUE(first_pass.has_value());
  EXPECT_EQ(first_pass->mismatched_particle_count, 1U);
  EXPECT_EQ(first_pass->split_count, 1U);
  EXPECT_NEAR(first_pass->kinetic_energy_change, 0.0, 1e-13 * kSplitParentEnergy);
  // Until the try groups again the children wait, so a second pass is stale.
  const std::expected<AdjustParticleCountResult, ParticlesFailure> too_early =
      AdjustParticleCount(*particles_try, centre_split->grid, centre_split->grid.all_blocks());
  ASSERT_FALSE(too_early.has_value());
  EXPECT_EQ(too_early.error().error, ParticlesError::kGroupingStale);
  EXPECT_EQ(particles_try->waiting_count(), 8U);

  ASSERT_TRUE(GroupParticlesByBlock(*particles_try, centre_split->grid).has_value());
  const std::expected<ParticleFields, ParticlesFailure> fields =
      BuildFieldsToRead(*particles_try, 0, centre_split->grid.all_blocks());
  ASSERT_TRUE(fields.has_value());
  CheckEightChildrenOfSplitParent(*fields);
  CheckAmountsOfSplitParent(*fields);

  const std::expected<AdjustParticleCountResult, ParticlesFailure> second_pass =
      AdjustParticleCount(*particles_try, centre_split->grid, centre_split->grid.all_blocks());
  ASSERT_TRUE(second_pass.has_value());
  EXPECT_EQ(second_pass->mismatched_particle_count, 0U);
  EXPECT_EQ(second_pass->split_count, 0U);
  EXPECT_EQ(second_pass->kinetic_energy_change, 0.0);
  EXPECT_EQ(particles_try->waiting_count(), 0U);
  ASSERT_TRUE(CommitTry(scene.test_particles.particles, std::move(*particles_try), 1.0).has_value());
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(AdjustParticleCount, ParticleWithoutFittedChange_SplitsWithItsMatrixReadAsZero) {
  const auto centre_split = BuildCentreSplitGrid(kFirstVersion, RunOn::kCpu);
  ASSERT_TRUE(centre_split.has_value());
  CommittedScene scene =
      BuildCommittedScene(BuildSixMaterials()[0], BuildSplitParent(), centre_split->grid, kMaxAddedPerTry);
  std::expected<ParticlesTry, ParticlesFailure> particles_try =
      BuildGroupedTry(scene.test_particles.particles, centre_split->grid);
  ASSERT_TRUE(particles_try.has_value());
  // The particle stops carrying a fitted change: its stored matrix is still there but is ignored.
  const std::expected<ParticleFieldsToChange, ParticlesFailure> to_change =
      BuildFieldsToChange(*particles_try, 0, centre_split->grid.all_blocks(), ToFieldList({Field::kFlags}));
  ASSERT_TRUE(to_change.has_value());
  to_change->flags.write[0] = static_cast<std::uint8_t>(to_change->flags.read[0] & kAllFlagsButFittedChange);

  const std::expected<AdjustParticleCountResult, ParticlesFailure> adjusted =
      AdjustParticleCount(*particles_try, centre_split->grid, centre_split->grid.all_blocks());
  ASSERT_TRUE(adjusted.has_value());
  EXPECT_EQ(adjusted->split_count, 1U);
  // Only the motion of the centre is left: m / 2 |v|^2 = 4 * 14.
  EXPECT_NEAR(adjusted->kinetic_energy_change, 0.0, 1e-13 * 56.0);
  ASSERT_TRUE(GroupParticlesByBlock(*particles_try, centre_split->grid).has_value());
  const std::expected<ParticleFields, ParticlesFailure> fields =
      BuildFieldsToRead(*particles_try, 0, centre_split->grid.all_blocks());
  ASSERT_TRUE(fields.has_value());
  ASSERT_EQ(fields->particle_count, 8U);
  for (std::size_t index = 0; index < 8; ++index) {
    EXPECT_EQ(fields->velocity.for_next_step[index].x, 1.0);
    EXPECT_EQ(fields->velocity.for_next_step[index].y, 2.0);
    EXPECT_EQ(fields->velocity.for_next_step[index].z, 3.0);
    EXPECT_EQ(fields->flags[index], 0U);
    EXPECT_EQ(fields->fitted_velocity_change[index].xy, 2.0);
  }
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(AdjustParticleCount, ParticleThatMatchesItsCell_GetsMergeWaitPassesZero) {
  const auto centre_split = BuildCentreSplitGrid(kFirstVersion, RunOn::kCpu);
  ASSERT_TRUE(centre_split.has_value());
  // Three particles: one that matches its cell of size level 1 (merge_wait_passes 5), one of size level 2 in that cell,
  // too small (merge_wait_passes 7, kept), and one of size level 0 in a big cell, which matches (merge_wait_passes 3).
  const std::vector<TestParticle> particles = {
      BuildParticleAt({.x = 3.6, .y = 3.6, .z = 3.6}, 1, 1.0),
      BuildParticleAt({.x = 3.3, .y = 3.3, .z = 3.3}, 2, 0.125),
      BuildParticleAt({.x = 0.5, .y = 0.5, .z = 0.5}, 0, 8.0),
  };
  CommittedScene scene = BuildCommittedScene(BuildSixMaterials()[0], particles, centre_split->grid, kMaxAddedPerTry);
  Particles& committed = scene.test_particles.particles;
  // Grouped by cell place: the big cell's particle (id 3), then id 2 (cell place 42 of its block) and id 1 (place 63).
  // So the merge_wait_passes 3, 7 and 5 are those of the ids 3, 2 and 1.
  ASSERT_TRUE(ApplyMergeWaitPassesForTest(committed, 0, std::array<std::uint8_t, 3>{3, 7, 5}).has_value());
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildGroupedTry(committed, centre_split->grid);
  ASSERT_TRUE(particles_try.has_value());
  const std::expected<AdjustParticleCountResult, ParticlesFailure> adjusted =
      AdjustParticleCount(*particles_try, centre_split->grid, centre_split->grid.all_blocks());
  ASSERT_TRUE(adjusted.has_value());
  EXPECT_EQ(adjusted->split_count, 0U);
  EXPECT_EQ(adjusted->mismatched_particle_count, 1U);
  EXPECT_EQ(particles_try->waiting_count(), 0U);
  const std::expected<ParticleFields, ParticlesFailure> fields =
      BuildFieldsToRead(*particles_try, 0, centre_split->grid.all_blocks());
  ASSERT_TRUE(fields.has_value());
  ASSERT_EQ(fields->particle_count, 3U);
  for (std::size_t index = 0; index < 3; ++index) {
    const bool is_too_small = fields->size_level[index] == ParticleSizeLevel{2};
    EXPECT_EQ(fields->merge_wait_passes[index], is_too_small ? 7U : 0U) << "id " << fields->id[index];
  }
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(AdjustParticleCount, WaitingRoomTooSmall_IsTooManyParticles) {
  const auto centre_split = BuildCentreSplitGrid(kFirstVersion, RunOn::kCpu);
  ASSERT_TRUE(centre_split.has_value());
  // One split needs room for 8; the room is 7. A second particle matches its cell and holds merge_wait_passes that the
  // pass would reset, so the failed pass is seen to leave it.
  std::vector<TestParticle> particles = BuildSplitParent();
  particles.push_back(BuildParticleAt({.x = 0.5, .y = 0.5, .z = 0.5}, 0, 8.0));
  CommittedScene scene = BuildCommittedScene(BuildSixMaterials()[0], particles, centre_split->grid, 7);
  Particles& committed = scene.test_particles.particles;
  ASSERT_TRUE(ApplyMergeWaitPassesForTest(committed, 0, std::array<std::uint8_t, 2>{4, 4}).has_value());
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildGroupedTry(committed, centre_split->grid);
  ASSERT_TRUE(particles_try.has_value());
  const TrySnapshot before = TakeSnapshot(*particles_try);

  const std::expected<AdjustParticleCountResult, ParticlesFailure> adjusted =
      AdjustParticleCount(*particles_try, centre_split->grid, centre_split->grid.all_blocks());
  ASSERT_FALSE(adjusted.has_value());
  EXPECT_EQ(adjusted.error().error, ParticlesError::kTooManyParticles);
  EXPECT_EQ(adjusted.error().material_index, 0U);
  EXPECT_EQ(adjusted.error().magnitude, 1.0);
  CheckTryIsAsItWas(*particles_try, before);
  const std::expected<ParticleFields, ParticlesFailure> fields =
      BuildFieldsToRead(*particles_try, 0, centre_split->grid.all_blocks());
  ASSERT_TRUE(fields.has_value());
  ASSERT_EQ(fields->particle_count, 2U);
  EXPECT_EQ(fields->merge_wait_passes[0], 4U);
  EXPECT_EQ(fields->merge_wait_passes[1], 4U);
  EXPECT_EQ(ToStorage(committed).arrays[0].removal_marks.data()[0], 0U);
  EXPECT_EQ(ToStorage(committed).arrays[0].removal_marks.data()[1], 0U);
}

TEST(AdjustParticleCount, ParticleLimitTooSmall_IsTooManyParticles) {
  const auto centre_split = BuildCentreSplitGrid(kFirstVersion, RunOn::kCpu);
  ASSERT_TRUE(centre_split.has_value());
  MaterialParticlesSettings small_material = BuildSixMaterials()[0];
  small_material.max_particle_count = 7;
  CommittedScene scene = BuildCommittedScene(small_material, BuildSplitParent(), centre_split->grid, kMaxAddedPerTry);
  std::expected<ParticlesTry, ParticlesFailure> particles_try =
      BuildGroupedTry(scene.test_particles.particles, centre_split->grid);
  ASSERT_TRUE(particles_try.has_value());
  const TrySnapshot before = TakeSnapshot(*particles_try);
  // One particle is replaced by eight, so the material would hold 8 after the grouping, one above its limit of 7.
  const std::expected<AdjustParticleCountResult, ParticlesFailure> adjusted =
      AdjustParticleCount(*particles_try, centre_split->grid, centre_split->grid.all_blocks());
  ASSERT_FALSE(adjusted.has_value());
  EXPECT_EQ(adjusted.error().error, ParticlesError::kTooManyParticles);
  EXPECT_EQ(adjusted.error().magnitude, 1.0);
  CheckTryIsAsItWas(*particles_try, before);
}

// The limit is met exactly: one particle of a material limited to 8 becomes 8, and the next grouping accepts them.
TEST(AdjustParticleCount, ParticleLimitJustMet_IsAccepted) {
  const auto centre_split = BuildCentreSplitGrid(kFirstVersion, RunOn::kCpu);
  ASSERT_TRUE(centre_split.has_value());
  MaterialParticlesSettings exact_material = BuildSixMaterials()[0];
  exact_material.max_particle_count = 8;
  CommittedScene scene = BuildCommittedScene(exact_material, BuildSplitParent(), centre_split->grid, kMaxAddedPerTry);
  std::expected<ParticlesTry, ParticlesFailure> particles_try =
      BuildGroupedTry(scene.test_particles.particles, centre_split->grid);
  ASSERT_TRUE(particles_try.has_value());
  const std::expected<AdjustParticleCountResult, ParticlesFailure> adjusted =
      AdjustParticleCount(*particles_try, centre_split->grid, centre_split->grid.all_blocks());
  ASSERT_TRUE(adjusted.has_value());
  EXPECT_EQ(adjusted->split_count, 1U);
  EXPECT_EQ(particles_try->waiting_count(), 8U);
  ASSERT_TRUE(GroupParticlesByBlock(*particles_try, centre_split->grid).has_value());
  EXPECT_EQ(particles_try->particle_count(0), 8U);
  EXPECT_EQ(particles_try->waiting_count(), 0U);
}

// In a frame of 4 size levels, a size level 0 particle in a cell of size level 2 is split once: that cell is not of
// the smallest size level, so one generation is made and the children (size level 1) are not the cell's size level.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(AdjustParticleCount, TooLargeAboveTheSmallestSizeLevel_SplitsOneGeneration) {
  // One big cell, its first small cell split again: seven cells of size level 1 and eight of size level 2, in the
  // frame of 4 size levels, so the smallest size level is 3 and no cell has it.
  const grid::CellId big_cell = grid::ToCellId(grid::SizeLevel{0}, {.x = 0, .y = 0, .z = 0});
  const grid::CellId split_small_cell = grid::ComputeSmallCell(big_cell, 0);
  std::vector<grid::CellId> cells;
  for (int cell_eighth = 1; cell_eighth < 8; ++cell_eighth) {
    cells.push_back(grid::ComputeSmallCell(big_cell, cell_eighth));
  }
  for (int cell_eighth = 0; cell_eighth < 8; ++cell_eighth) {
    cells.push_back(grid::ComputeSmallCell(split_small_cell, cell_eighth));
  }
  grid::GridFrame frame = BuildTestFrame();
  frame.size_level_count = 4;
  const grid::GridInputs inputs{.frame = frame, .active_cells = cells, .version = kFirstVersion};
  const auto deep_frame_grid =
      grid::BuildTestGrid(inputs, {.max_cell_blocks = kTestGridCellBlocks, .run_on = RunOn::kCpu});
  ASSERT_TRUE(deep_frame_grid.has_value());
  // At {0.1, 0.1, 0.1} the cell has size level 2.
  const std::vector<TestParticle> particles = {BuildParticleAt({.x = 0.1, .y = 0.1, .z = 0.1}, 0, 8.0)};
  CommittedScene scene = BuildCommittedScene(BuildSixMaterials()[0], particles, deep_frame_grid->grid, kMaxAddedPerTry);
  std::expected<ParticlesTry, ParticlesFailure> particles_try =
      BuildGroupedTry(scene.test_particles.particles, deep_frame_grid->grid);
  ASSERT_TRUE(particles_try.has_value());

  const std::expected<AdjustParticleCountResult, ParticlesFailure> adjusted =
      AdjustParticleCount(*particles_try, deep_frame_grid->grid, deep_frame_grid->grid.all_blocks());
  ASSERT_TRUE(adjusted.has_value());
  EXPECT_EQ(adjusted->split_count, 1U);
  EXPECT_EQ(adjusted->mismatched_particle_count, 1U);
  EXPECT_EQ(particles_try->waiting_count(), 8U);
  const WaitingList& waiting = ToStorage(scene.test_particles.particles).arrays[0].waiting_list;
  for (std::size_t item = 0; item < 8; ++item) {
    EXPECT_EQ(waiting.size_level.data()[item], ParticleSizeLevel{1});
  }
}

}  // namespace
}  // namespace fluidity::particles
