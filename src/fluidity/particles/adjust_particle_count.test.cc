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

#include "fluidity/base/buffer.h"
#include "fluidity/base/mat3.h"
#include "fluidity/base/memory_count.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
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
#include "fluidity/particles/split_and_merge_math.h"
#include "fluidity/particles/testing/particles_support.h"

namespace fluidity::particles {
namespace {

constexpr grid::GridVersion kFirstVersion{.value = 1};
constexpr grid::GridVersion kSecondVersion{.value = 2};
constexpr grid::GridVersion kThirdVersion{.value = 3};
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

// What a try holds that a pass must leave alone when it fails: the arrays the try changed, the next id and the words
// of the newest values of material 0 over the try's blocks (empty when the try cannot be read).
struct TrySnapshot {
  std::uint32_t changed_arrays = 0;
  std::uint64_t next_particle_id = 0;
  std::vector<std::uint64_t> field_words;
};

TrySnapshot TakeSnapshot(ParticlesTry& particles_try) {
  const ParticlesTryState& state = ParticlesTryAccess::State(particles_try);
  TrySnapshot snapshot = {
      .changed_arrays = state.materials[0].changed_arrays,
      .next_particle_id = state.next_particle_id,
      .field_words = {},
  };
  const std::expected<ParticleFields, ParticlesFailure> fields =
      BuildFieldsToRead(particles_try, 0, {.first_block = 0, .block_count = state.block_count});
  if (fields.has_value()) {
    snapshot.field_words = ToFieldWords(*fields);
  }
  return snapshot;
}

// The try holds what it held at `before`: nothing waits, nothing is marked, no array changed since, no id was given and
// the newest values of material 0 are the same to the bit.
void CheckTryIsAsItWas(ParticlesTry& particles_try, const TrySnapshot& before) {
  EXPECT_EQ(particles_try.waiting_count(), 0U);
  EXPECT_EQ(ComputeMarkCount(particles_try), 0U);
  const TrySnapshot now = TakeSnapshot(particles_try);
  EXPECT_EQ(now.changed_arrays, before.changed_arrays);
  EXPECT_EQ(now.next_particle_id, before.next_particle_id);
  EXPECT_EQ(now.field_words, before.field_words);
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
  // too small and alone (merge_wait_passes 7, one more after the pass), and one of size level 0 in a big cell, which
  // matches (merge_wait_passes 3).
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
  EXPECT_EQ(adjusted->lone_particle_count, 1U);
  EXPECT_EQ(particles_try->waiting_count(), 0U);
  const std::expected<ParticleFields, ParticlesFailure> fields =
      BuildFieldsToRead(*particles_try, 0, centre_split->grid.all_blocks());
  ASSERT_TRUE(fields.has_value());
  ASSERT_EQ(fields->particle_count, 3U);
  for (std::size_t index = 0; index < 3; ++index) {
    const bool is_too_small = fields->size_level[index] == ParticleSizeLevel{2};
    EXPECT_EQ(fields->merge_wait_passes[index], is_too_small ? 8U : 0U) << "id " << fields->id[index];
  }
}

// The block that holds the particle at `particle_index` in grouped order, which is whole-material order.
std::uint32_t FindBlockOfParticle(const ParticleFields& fields, std::size_t particle_index) {
  std::uint32_t block = 0;
  while (block < fields.cell_blocks.block_count && fields.group_begin[block + 1] <= particle_index) {
    block += 1;
  }
  return block;
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(AdjustParticleCount, WaitingRoomTooSmall_IsTooManyParticles) {
  const auto centre_split = BuildCentreSplitGrid(kFirstVersion, RunOn::kCpu);
  ASSERT_TRUE(centre_split.has_value());
  // One split needs room for 8; the room is 7. A second particle, in another block, matches its cell and holds
  // merge_wait_passes that the pass would reset, so the failed pass is seen to leave it.
  std::vector<TestParticle> particles = BuildSplitParent();
  particles.push_back(BuildParticleAt({.x = 10.5, .y = 0.5, .z = 0.5}, 0, 8.0));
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

  // The failed call marked no block as adjusted. In grouped order the particle that matches its cell comes first. A
  // call over its block alone is not stale and succeeds; one over the block of the split fails with the same status as
  // before, not as stale.
  const std::uint32_t matching_block = FindBlockOfParticle(*fields, 0);
  const std::uint32_t split_block = FindBlockOfParticle(*fields, 1);
  ASSERT_LT(matching_block, split_block);
  const std::expected<AdjustParticleCountResult, ParticlesFailure> matching_only =
      AdjustParticleCount(*particles_try, centre_split->grid, {.first_block = matching_block, .block_count = 1});
  ASSERT_TRUE(matching_only.has_value());
  EXPECT_EQ(matching_only->split_count, 0U);
  const std::expected<AdjustParticleCountResult, ParticlesFailure> split_only =
      AdjustParticleCount(*particles_try, centre_split->grid, {.first_block = split_block, .block_count = 1});
  ASSERT_FALSE(split_only.has_value());
  EXPECT_EQ(split_only.error().error, ParticlesError::kTooManyParticles);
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

// One committed pass of the count rule over all blocks of `grid`.
std::expected<AdjustParticleCountResult, ParticlesFailure>
ApplyCommittedPass(Particles& particles, const grid::StaggeredGrid& grid, double time) {
  const std::array<grid::CellBlockRange, 1> all_blocks = {grid.all_blocks()};
  return ApplyCommittedCountPass(particles, grid, all_blocks, time);
}

// The committed particles of material 0 over all blocks of `grid`.
std::expected<ParticleFields, ParticlesFailure>
ReadCommitted(const Particles& particles, const grid::StaggeredGrid& grid) {
  return BuildFieldsToRead(particles, 0, grid.all_blocks());
}

// Relative tolerance of an amount that a split or merge keeps: a few roundings of numbers of the size of the case.
constexpr double kAmountTolerance = 1e-13;

// The first n particles of the eight close, with velocity (i, 2i, -i) for particle i, so that the momentum is not zero.
std::vector<TestParticle> BuildMovingClose(std::size_t count) {
  std::vector<TestParticle> particles = BuildEightClose();
  particles.resize(count);
  for (std::size_t index = 0; index < count; ++index) {
    const auto speed = static_cast<double>(index);
    particles[index].velocity = {.x = speed, .y = 2 * speed, .z = -speed};
    particles[index].flags = kCarriesFittedChange;
  }
  return particles;
}

// Checks that the merged particle of the first `count` of the eight close, as BuildMovingClose gives them, is alone in
// `fields`: one particle of size level 0 at their mean position, with their mass, rest volume and momentum.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
void CheckOneMergedParticle(const ParticleFields& fields, std::size_t count) {
  ASSERT_EQ(fields.particle_count, 1U);
  const std::vector<TestParticle> children = BuildMovingClose(count);
  Vec3 position_sum{};
  Vec3 momentum{};
  double mass = 0;
  for (const TestParticle& child : children) {
    position_sum = position_sum + child.position;
    momentum = momentum + (child.velocity * child.mass);
    mass += child.mass;
  }
  const auto scale = static_cast<double>(count);
  EXPECT_EQ(fields.size_level[0], ParticleSizeLevel{0});
  EXPECT_EQ(fields.merge_wait_passes[0], 0U);
  EXPECT_EQ(fields.flags[0], kCarriesFittedChange);
  EXPECT_NEAR(fields.position[0].x, position_sum.x / scale, 1e-14);
  EXPECT_NEAR(fields.position[0].y, position_sum.y / scale, 1e-14);
  EXPECT_NEAR(fields.position[0].z, position_sum.z / scale, 1e-14);
  EXPECT_NEAR(fields.mass[0], mass, kAmountTolerance * mass);
  EXPECT_NEAR(fields.rest_volume[0], 0.125 * scale, kAmountTolerance * 0.125 * scale);
  EXPECT_NEAR(fields.volume_ratio[0], 1.0, kAmountTolerance);
  const std::expected<ParticleAmounts, ParticlesFailure> amounts = ComputeAmounts(fields);
  ASSERT_TRUE(amounts.has_value());
  EXPECT_NEAR(amounts->momentum.x, momentum.x, kAmountTolerance * 28);
  EXPECT_NEAR(amounts->momentum.y, momentum.y, kAmountTolerance * 56);
  EXPECT_NEAR(amounts->momentum.z, momentum.z, kAmountTolerance * 28);
}

// Eight particles of size level 1 that stood in eight cells of size level 1 are in one cell of size level 0 after the
// cells merged: one chunk of eight, merged at once.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(AdjustParticleCount, EightInBiggerCell_AreMerged) {
  const auto centre_split = BuildCentreSplitGrid(kFirstVersion, RunOn::kCpu);
  const auto big_cells = BuildBigCellsGrid(kSecondVersion, RunOn::kCpu);
  ASSERT_TRUE(centre_split.has_value());
  ASSERT_TRUE(big_cells.has_value());
  CommittedScene scene =
      BuildCommittedScene(BuildSixMaterials()[0], BuildMovingClose(8), centre_split->grid, kMaxAddedPerTry);
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(scene.test_particles.particles);
  ASSERT_TRUE(particles_try.has_value());
  // The resize merged the eight cells: the try groups for the new grid, where the eight are too small.
  ASSERT_TRUE(GroupParticlesByBlock(*particles_try, big_cells->grid).has_value());
  const std::expected<AdjustParticleCountResult, ParticlesFailure> adjusted =
      AdjustParticleCount(*particles_try, big_cells->grid, big_cells->grid.all_blocks());
  ASSERT_TRUE(adjusted.has_value());
  EXPECT_EQ(adjusted->mismatched_particle_count, 8U);
  EXPECT_EQ(adjusted->split_count, 0U);
  EXPECT_EQ(adjusted->merged_group_count, 1U);
  EXPECT_EQ(adjusted->skipped_too_spread_count, 0U);
  EXPECT_EQ(adjusted->waiting_particle_count, 0U);
  EXPECT_EQ(adjusted->lone_particle_count, 0U);
  EXPECT_GE(adjusted->kinetic_energy_lost, 0.0);
  EXPECT_EQ(particles_try->waiting_count(), 1U);
  EXPECT_EQ(ComputeMarkCount(*particles_try), 8U);
  EXPECT_EQ(ParticlesTryAccess::State(*particles_try).next_particle_id, 10U);
  ASSERT_TRUE(GroupParticlesByBlock(*particles_try, big_cells->grid).has_value());
  const std::expected<ParticleFields, ParticlesFailure> fields =
      BuildFieldsToRead(*particles_try, 0, big_cells->grid.all_blocks());
  ASSERT_TRUE(fields.has_value());
  CheckOneMergedParticle(*fields, 8);
  EXPECT_EQ(fields->id[0], 9U);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(AdjustParticleCount, EightSmallInLargeCell_MergeInOnePass) {
  const auto big_cells = BuildBigCellsGrid(kFirstVersion, RunOn::kCpu);
  ASSERT_TRUE(big_cells.has_value());
  CommittedScene scene =
      BuildCommittedScene(BuildSixMaterials()[0], BuildMovingClose(8), big_cells->grid, kMaxAddedPerTry);
  Particles& particles = scene.test_particles.particles;
  const std::expected<AdjustParticleCountResult, ParticlesFailure> adjusted =
      ApplyCommittedPass(particles, big_cells->grid, 1.0);
  ASSERT_TRUE(adjusted.has_value());
  EXPECT_EQ(adjusted->merged_group_count, 1U);
  EXPECT_EQ(adjusted->waiting_particle_count, 0U);
  const std::expected<ParticleFields, ParticlesFailure> fields = ReadCommitted(particles, big_cells->grid);
  ASSERT_TRUE(fields.has_value());
  CheckOneMergedParticle(*fields, 8);
  EXPECT_NEAR(fields->position[0].x, kPointP.x, 1e-14);
  EXPECT_NEAR(fields->mass[0], 8.0, 8e-13);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(AdjustParticleCount, ThreeSmallInLargeCell_MergeAfterSixteenPasses) {
  const auto big_cells = BuildBigCellsGrid(kFirstVersion, RunOn::kCpu);
  ASSERT_TRUE(big_cells.has_value());
  CommittedScene scene =
      BuildCommittedScene(BuildSixMaterials()[0], BuildMovingClose(3), big_cells->grid, kMaxAddedPerTry);
  Particles& particles = scene.test_particles.particles;
  // Passes 1 to 15: the three wait, each count is the pass number. A group that appears at pass 1 merges at pass 16.
  for (int pass = 1; pass <= 15; ++pass) {
    const std::expected<AdjustParticleCountResult, ParticlesFailure> adjusted =
        ApplyCommittedPass(particles, big_cells->grid, pass);
    ASSERT_TRUE(adjusted.has_value()) << "pass " << pass;
    EXPECT_EQ(adjusted->waiting_particle_count, 3U) << "pass " << pass;
    EXPECT_EQ(adjusted->merged_group_count, 0U) << "pass " << pass;
    EXPECT_EQ(adjusted->mismatched_particle_count, 3U) << "pass " << pass;
    const std::expected<ParticleFields, ParticlesFailure> fields = ReadCommitted(particles, big_cells->grid);
    ASSERT_TRUE(fields.has_value());
    ASSERT_EQ(fields->particle_count, 3U);
    for (std::size_t index = 0; index < 3; ++index) {
      EXPECT_EQ(fields->merge_wait_passes[index], pass) << "pass " << pass;
      EXPECT_EQ(fields->size_level[index], ParticleSizeLevel{1});
    }
  }
  const std::expected<AdjustParticleCountResult, ParticlesFailure> sixteenth =
      ApplyCommittedPass(particles, big_cells->grid, 16.0);
  ASSERT_TRUE(sixteenth.has_value());
  EXPECT_EQ(sixteenth->merged_group_count, 1U);
  EXPECT_EQ(sixteenth->waiting_particle_count, 0U);
  const std::expected<ParticleFields, ParticlesFailure> fields = ReadCommitted(particles, big_cells->grid);
  ASSERT_TRUE(fields.has_value());
  CheckOneMergedParticle(*fields, 3);
}

// The words of the 24 values of a liquid particle before merge_wait_passes, which is word 24 (ToFieldWords).
constexpr std::size_t kWordsBeforeMergeWaitPasses = 24;
constexpr std::size_t kMergeWaitPassesWord = 24;

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(AdjustParticleCount, LoneSmallParticle_StaysAndIsCounted) {
  const auto big_cells = BuildBigCellsGrid(kFirstVersion, RunOn::kCpu);
  ASSERT_TRUE(big_cells.has_value());
  const std::vector<TestParticle> lone = {BuildParticleAt(kPointP, 1, 1.0)};
  CommittedScene scene = BuildCommittedScene(BuildSixMaterials()[0], lone, big_cells->grid, kMaxAddedPerTry);
  Particles& particles = scene.test_particles.particles;
  std::vector<std::uint64_t> words_before;
  {
    const std::expected<ParticleFields, ParticlesFailure> fields = ReadCommitted(particles, big_cells->grid);
    ASSERT_TRUE(fields.has_value());
    words_before = ToFieldWords(*fields);
  }
  ASSERT_EQ(words_before.size(), kMergeWaitPassesWord + 1);
  for (int pass = 1; pass <= 260; ++pass) {
    const std::expected<AdjustParticleCountResult, ParticlesFailure> adjusted =
        ApplyCommittedPass(particles, big_cells->grid, pass);
    ASSERT_TRUE(adjusted.has_value()) << "pass " << pass;
    ASSERT_EQ(adjusted->lone_particle_count, 1U) << "pass " << pass;
    ASSERT_EQ(adjusted->merged_group_count, 0U);
    ASSERT_EQ(adjusted->waiting_particle_count, 0U);
    if (pass != 20 && pass != 260) {
      continue;
    }
    const std::expected<ParticleFields, ParticlesFailure> fields = ReadCommitted(particles, big_cells->grid);
    ASSERT_TRUE(fields.has_value());
    const std::vector<std::uint64_t> words = ToFieldWords(*fields);
    ASSERT_EQ(words.size(), words_before.size());
    // Everything but merge_wait_passes is as it was, to the bit.
    EXPECT_TRUE(std::equal(words.begin(), words.begin() + kWordsBeforeMergeWaitPasses, words_before.begin()));
    EXPECT_EQ(words[kMergeWaitPassesWord], pass == 20 ? 20U : 255U);
  }
}

// Eight 1 kg particles at +-h/4 on every axis of a cell of width 2h (h = 0.5 m), velocity (+-1, 0, 0) by the side of x,
// C = 0. By hand: M = 8, every weight 1/8, r_x = +-0.125; the fitted change is C*_xx = sum m v r_x / (M spread(2h)) =
// 8 * 0.125 / (8 * 0.25) = 0.5 per s and all else 0; the energy before is 8 * 0.5 * 1 = 4 J, after (8 / 2) * 0.25 *
// 0.5^2 = 0.25 J, so 3.75 J are lost; the `gap` is 3/4 - S_xx = 0.75 - 0.125^2 / 0.5^2 = 0.6875.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(AdjustParticleCount, MergeEnergy_MatchesAnalytic) {
  const auto big_cells = BuildBigCellsGrid(kFirstVersion, RunOn::kCpu);
  ASSERT_TRUE(big_cells.has_value());
  std::vector<TestParticle> particles = BuildEightClose();
  for (TestParticle& particle : particles) {
    particle.velocity = {.x = particle.position.x > kPointP.x ? 1.0 : -1.0, .y = 0, .z = 0};
    particle.fitted_velocity_change = Mat3{};
    particle.flags = kCarriesFittedChange;
  }
  CommittedScene scene = BuildCommittedScene(BuildSixMaterials()[0], particles, big_cells->grid, kMaxAddedPerTry);
  Particles& particles_committed = scene.test_particles.particles;
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildGroupedTry(particles_committed, big_cells->grid);
  ASSERT_TRUE(particles_try.has_value());
  const std::expected<AdjustParticleCountResult, ParticlesFailure> adjusted =
      AdjustParticleCount(*particles_try, big_cells->grid, big_cells->grid.all_blocks());
  ASSERT_TRUE(adjusted.has_value());
  EXPECT_NEAR(adjusted->kinetic_energy_lost, 3.75, 3.75e-12);
  EXPECT_NEAR(adjusted->kinetic_energy_change, -3.75, 3.75e-12);
  ASSERT_TRUE(GroupParticlesByBlock(*particles_try, big_cells->grid).has_value());
  const std::expected<ParticleFields, ParticlesFailure> fields =
      BuildFieldsToRead(*particles_try, 0, big_cells->grid.all_blocks());
  ASSERT_TRUE(fields.has_value());
  ASSERT_EQ(fields->particle_count, 1U);
  const Mat3 fitted = fields->fitted_velocity_change[0];
  EXPECT_NEAR(fitted.xx, 0.5, 5e-13);
  for (const double entry : {fitted.xy, fitted.xz, fitted.yx, fitted.yy, fitted.yz, fitted.zx, fitted.zy, fitted.zz}) {
    EXPECT_NEAR(entry, 0.0, 1e-13);
  }
  EXPECT_NEAR(fields->velocity.for_next_step[0].x, 0.0, 1e-15);
  // The energy of the children and of the merged particle by the formulas of the particles' own widths.
  const double merged_energy = 0.5 * fields->mass[0] * (0.25 * 1.0 * 1.0 * (fitted.xx * fitted.xx));
  EXPECT_NEAR(merged_energy, 0.25, 2.5e-13);
  // The `gap`, from the same children: the largest line sum of the spread matrix is 0.125^2 / 0.5^2 = 0.0625.
  std::array<OneParticle, 8> children{};
  for (std::size_t index = 0; index < 8; ++index) {
    children[index] = {
        .position = particles[index].position,
        .velocity = particles[index].velocity,
        .fitted_velocity_change = Mat3{},
        .mass = 1,
        .rest_volume = 0.125,
        .volume_ratio = 1,
    };
  }
  EXPECT_NEAR(ComputeMergedParticle(children.data(), 8, 0.5).gap, 0.6875, 1e-12);
}

// A pass that split a particle and a pass that merged its children keep the mass and the momentum: the parent of mass 8
// goes to eight children, the children move to the eight close positions, and the merge gives one particle again.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(AdjustParticleCount, SplitThenMerge_MassAndMomentumExact) {
  const auto big_cells = BuildBigCellsGrid(kFirstVersion, RunOn::kCpu);
  const auto centre_split = BuildCentreSplitGrid(kSecondVersion, RunOn::kCpu);
  const auto big_cells_again = BuildBigCellsGrid(kThirdVersion, RunOn::kCpu);
  ASSERT_TRUE(big_cells.has_value());
  ASSERT_TRUE(centre_split.has_value());
  ASSERT_TRUE(big_cells_again.has_value());
  CommittedScene scene =
      BuildCommittedScene(BuildSixMaterials()[0], BuildSplitParent(), big_cells->grid, kMaxAddedPerTry);
  Particles& particles = scene.test_particles.particles;
  const Vec3 parent_velocity = {.x = 1, .y = 2, .z = 3};
  // Split: regroup for the centre-split grid, then one pass.
  const std::expected<AdjustParticleCountResult, ParticlesFailure> split =
      ApplyCommittedPass(particles, centre_split->grid, 1.0);
  ASSERT_TRUE(split.has_value());
  ASSERT_EQ(split->split_count, 1U);

  // The children move to the eight close positions, child i (by id, 2 to 9) to the position of eight close i.
  {
    std::expected<ParticlesTry, ParticlesFailure> moving = BuildTry(particles);
    ASSERT_TRUE(moving.has_value());
    const std::expected<ParticleFieldsToChange, ParticlesFailure> to_change =
        BuildFieldsToChange(*moving, 0, centre_split->grid.all_blocks(), ToFieldList({Field::kPosition}));
    ASSERT_TRUE(to_change.has_value());
    ASSERT_EQ(to_change->particle_count, 8U);
    const std::expected<ParticleFields, ParticlesFailure> ids =
        BuildFieldsToRead(*moving, 0, centre_split->grid.all_blocks());
    ASSERT_TRUE(ids.has_value());
    const std::vector<TestParticle> close = BuildEightClose();
    for (std::size_t index = 0; index < 8; ++index) {
      to_change->position.write[index] = close[ids->id[index] - 2].position;
    }
    ASSERT_TRUE(CommitTry(particles, std::move(*moving), 1.5).has_value());
  }
  // The children, as they are now, in ascending id: the test's own sum of their momenta.
  Vec3 children_momentum{};
  {
    const std::expected<ParticleFields, ParticlesFailure> children = ReadCommitted(particles, centre_split->grid);
    ASSERT_TRUE(children.has_value());
    std::vector<std::size_t> by_id(8);
    for (std::size_t index = 0; index < 8; ++index) {
      by_id[children->id[index] - 2] = index;
    }
    for (const std::size_t index : by_id) {
      children_momentum = children_momentum + (children->velocity.for_next_step[index] * children->mass[index]);
    }
  }
  // Merge: regroup for the big cells, then one pass.
  const std::expected<AdjustParticleCountResult, ParticlesFailure> merge =
      ApplyCommittedPass(particles, big_cells_again->grid, 2.0);
  ASSERT_TRUE(merge.has_value());
  EXPECT_EQ(merge->merged_group_count, 1U);
  const std::expected<ParticleFields, ParticlesFailure> merged = ReadCommitted(particles, big_cells_again->grid);
  ASSERT_TRUE(merged.has_value());
  ASSERT_EQ(merged->particle_count, 1U);
  EXPECT_EQ(merged->mass[0], 8.0);
  EXPECT_EQ(merged->rest_volume[0], 2.0);
  EXPECT_EQ(merged->volume_ratio[0], 0.5);
  const Vec3 merged_momentum = merged->velocity.for_next_step[0] * merged->mass[0];
  // Every child has v = (1, 2, 3) and C = 0, so the merged momentum equals the children's sum and 8 v exactly.
  EXPECT_EQ(merged_momentum.x, children_momentum.x);
  EXPECT_EQ(merged_momentum.y, children_momentum.y);
  EXPECT_EQ(merged_momentum.z, children_momentum.z);
  EXPECT_EQ(merged_momentum.x, 8 * parent_velocity.x);
  EXPECT_EQ(merged_momentum.y, 8 * parent_velocity.y);
  EXPECT_EQ(merged_momentum.z, 8 * parent_velocity.z);
}

// Two particles of size level 1 nearly a cell width apart in one cell of size level 0: their spread does not fit the
// merged particle (`gap` below the floor), so they are never merged. At pass 16 the chunk is due and not merged, and at
// pass 17 again.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(AdjustParticleCount, TwoFarApart_AreNotMerged) {
  const auto big_cells = BuildBigCellsGrid(kFirstVersion, RunOn::kCpu);
  ASSERT_TRUE(big_cells.has_value());
  // 0.99 m apart on x is 1.98 h for h = 0.5 m: S_xx = (0.495 / 0.5)^2 = 0.98, so the `gap` is 0.75 - 0.98 < 0.
  const std::vector<TestParticle> particles = {
      BuildParticleAt({.x = 3.005, .y = 3.5, .z = 3.5}, 1, 1.0),
      BuildParticleAt({.x = 3.995, .y = 3.5, .z = 3.5}, 1, 1.0),
  };
  CommittedScene scene = BuildCommittedScene(BuildSixMaterials()[0], particles, big_cells->grid, kMaxAddedPerTry);
  Particles& committed = scene.test_particles.particles;
  std::vector<std::uint64_t> words_before;
  {
    const std::expected<ParticleFields, ParticlesFailure> fields = ReadCommitted(committed, big_cells->grid);
    ASSERT_TRUE(fields.has_value());
    words_before = ToFieldWords(*fields);
  }
  for (int pass = 1; pass <= 17; ++pass) {
    const std::expected<AdjustParticleCountResult, ParticlesFailure> adjusted =
        ApplyCommittedPass(committed, big_cells->grid, pass);
    ASSERT_TRUE(adjusted.has_value()) << "pass " << pass;
    EXPECT_EQ(adjusted->merged_group_count, 0U) << "pass " << pass;
    EXPECT_EQ(adjusted->skipped_too_spread_count, pass >= 16 ? 1U : 0U) << "pass " << pass;
    EXPECT_EQ(adjusted->waiting_particle_count, 2U) << "pass " << pass;
    EXPECT_EQ(adjusted->kinetic_energy_lost, 0.0);
  }
  const std::expected<ParticleFields, ParticlesFailure> fields = ReadCommitted(committed, big_cells->grid);
  ASSERT_TRUE(fields.has_value());
  const std::vector<std::uint64_t> words = ToFieldWords(*fields);
  ASSERT_EQ(words.size(), 2 * (kMergeWaitPassesWord + 1));
  // Both particles keep every value; their counts went up to 16 and then past it with each retry, never reset.
  for (std::size_t particle = 0; particle < 2; ++particle) {
    const std::size_t first_word = particle * (kMergeWaitPassesWord + 1);
    EXPECT_TRUE(
        std::equal(
            words.begin() + static_cast<std::ptrdiff_t>(first_word),
            words.begin() + static_cast<std::ptrdiff_t>(first_word + kWordsBeforeMergeWaitPasses),
            words_before.begin() + static_cast<std::ptrdiff_t>(first_word)
        )
    );
    EXPECT_EQ(words[first_word + kMergeWaitPassesWord], 17U);
  }
}

// Eight particles of size level 1 in one cell of size level 0, four on each side of a plate: two classes of four, so
// no chunk of eight and no merge at pass 1.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(AdjustParticleCount, DifferentSides_FormTwoClasses) {
  const auto big_cells = BuildBigCellsGrid(kFirstVersion, RunOn::kCpu);
  ASSERT_TRUE(big_cells.has_value());
  const std::array<MaterialParticlesSettings, 1> materials = {BuildSixMaterials()[5]};
  std::expected<TestParticles, ParticlesFailure> built =
      BuildTestParticles(materials, kMaxAddedPerTry, kTestGridCellBlocks);
  ASSERT_TRUE(built.has_value());
  std::expected<ParticlesTry, ParticlesFailure> first = BuildTry(built->particles);
  ASSERT_TRUE(first.has_value());
  const NewParticlesArrays arrays = BuildNewParticlesArrays(BuildEightClose());
  // Particle i is on the first side when i is even, on the second when it is odd.
  std::vector<contact::PlateSide> sides;
  sides.reserve(8);
  for (std::uint32_t index = 0; index < 8; ++index) {
    sides.push_back(
        {.plate_id = 3, .side = index % 2 == 0 ? contact::SolidSide::kAlongNormal : contact::SolidSide::kAgainstNormal}
    );
  }
  NewParticles new_particles = arrays.ToNewParticles();
  new_particles.plate_side = sides;
  ASSERT_TRUE(AddParticles(*first, 0, new_particles, AddReason::kFromSource).has_value());
  ASSERT_TRUE(GroupParticlesByBlock(*first, big_cells->grid).has_value());
  ASSERT_TRUE(CommitTry(built->particles, std::move(*first), 0.5).has_value());

  const std::expected<AdjustParticleCountResult, ParticlesFailure> adjusted =
      ApplyCommittedPass(built->particles, big_cells->grid, 1.0);
  ASSERT_TRUE(adjusted.has_value());
  EXPECT_EQ(adjusted->merged_group_count, 0U);
  EXPECT_EQ(adjusted->waiting_particle_count, 8U);
  EXPECT_EQ(adjusted->mismatched_particle_count, 8U);
  EXPECT_EQ(adjusted->lone_particle_count, 0U);
  const std::expected<ParticleFields, ParticlesFailure> fields = ReadCommitted(built->particles, big_cells->grid);
  ASSERT_TRUE(fields.has_value());
  ASSERT_EQ(fields->particle_count, 8U);
  for (std::size_t index = 0; index < 8; ++index) {
    EXPECT_EQ(fields->merge_wait_passes[index], 1U);
  }
}

// The energy of a class without kCarriesFittedChange: the merged particle keeps no fitted part, so the 0.25 J of its
// stored matrix are lost too and the merge loses all of the 4 J of the children (design 5.6 item 4).
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(AdjustParticleCount, MergeEnergyWithoutFittedChange_CountsTheFittedPartAsLost) {
  const auto big_cells = BuildBigCellsGrid(kFirstVersion, RunOn::kCpu);
  ASSERT_TRUE(big_cells.has_value());
  std::vector<TestParticle> particles = BuildEightClose();
  for (TestParticle& particle : particles) {
    particle.velocity = {.x = particle.position.x > kPointP.x ? 1.0 : -1.0, .y = 0, .z = 0};
    particle.fitted_velocity_change = Mat3{};
  }
  CommittedScene scene = BuildCommittedScene(BuildSixMaterials()[0], particles, big_cells->grid, kMaxAddedPerTry);
  std::expected<ParticlesTry, ParticlesFailure> particles_try =
      BuildGroupedTry(scene.test_particles.particles, big_cells->grid);
  ASSERT_TRUE(particles_try.has_value());
  // AddParticles sets kCarriesFittedChange for the particles that bring a matrix, so the flag is cleared here.
  const std::expected<ParticleFieldsToChange, ParticlesFailure> to_change =
      BuildFieldsToChange(*particles_try, 0, big_cells->grid.all_blocks(), ToFieldList({Field::kFlags}));
  ASSERT_TRUE(to_change.has_value());
  ASSERT_EQ(to_change->particle_count, 8U);
  for (std::size_t index = 0; index < 8; ++index) {
    to_change->flags.write[index] = static_cast<std::uint8_t>(to_change->flags.read[index] & kAllFlagsButFittedChange);
  }
  const std::expected<AdjustParticleCountResult, ParticlesFailure> adjusted =
      AdjustParticleCount(*particles_try, big_cells->grid, big_cells->grid.all_blocks());
  ASSERT_TRUE(adjusted.has_value());
  EXPECT_NEAR(adjusted->kinetic_energy_lost, 4.0, 4e-12);
  EXPECT_NEAR(adjusted->kinetic_energy_change, -4.0, 4e-12);
  ASSERT_TRUE(GroupParticlesByBlock(*particles_try, big_cells->grid).has_value());
  const std::expected<ParticleFields, ParticlesFailure> fields =
      BuildFieldsToRead(*particles_try, 0, big_cells->grid.all_blocks());
  ASSERT_TRUE(fields.has_value());
  ASSERT_EQ(fields->particle_count, 1U);
  EXPECT_EQ(fields->flags[0], 0U);
  // The matrix the formula gives is stored all the same.
  EXPECT_NEAR(fields->fitted_velocity_change[0].xx, 0.5, 5e-13);
}

// Eight particles of size level 1 at P +- 0.45 m on every axis, in one cell of size level 0: S_xx = 0.45^2 / 0.5^2 =
// 0.81 is above 3/4, so the `gap` is negative and the chunk of eight is not merged. It is counted as skipped and
// waiting, and its members keep their counts (the paper: a chunk of eight has none).
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(AdjustParticleCount, EightTooSpread_StayUnmergedWithTheirCounts) {
  const auto big_cells = BuildBigCellsGrid(kFirstVersion, RunOn::kCpu);
  ASSERT_TRUE(big_cells.has_value());
  std::vector<TestParticle> particles = BuildEightClose();
  for (TestParticle& particle : particles) {
    particle.position = particle.position - kPointP;
    particle.position = kPointP + (particle.position * (0.45 / 0.125));
  }
  CommittedScene scene = BuildCommittedScene(BuildSixMaterials()[0], particles, big_cells->grid, kMaxAddedPerTry);
  Particles& committed = scene.test_particles.particles;
  for (int pass = 1; pass <= 3; ++pass) {
    const std::expected<AdjustParticleCountResult, ParticlesFailure> adjusted =
        ApplyCommittedPass(committed, big_cells->grid, pass);
    ASSERT_TRUE(adjusted.has_value()) << "pass " << pass;
    EXPECT_EQ(adjusted->merged_group_count, 0U) << "pass " << pass;
    EXPECT_EQ(adjusted->skipped_too_spread_count, 1U) << "pass " << pass;
    EXPECT_EQ(adjusted->waiting_particle_count, 8U) << "pass " << pass;
    EXPECT_EQ(adjusted->kinetic_energy_lost, 0.0) << "pass " << pass;
    const std::expected<ParticleFields, ParticlesFailure> fields = ReadCommitted(committed, big_cells->grid);
    ASSERT_TRUE(fields.has_value());
    ASSERT_EQ(fields->particle_count, 8U);
    for (std::size_t index = 0; index < 8; ++index) {
      EXPECT_EQ(fields->merge_wait_passes[index], 0U) << "pass " << pass;
    }
  }
}

// The block of the grouped try that holds the particles of material 0, which must be the only one.
std::uint32_t FindOccupiedBlock(const ParticlesTry& particles_try, const grid::StaggeredGrid& grid) {
  const std::expected<ParticleFields, ParticlesFailure> fields = BuildFieldsToRead(particles_try, 0, grid.all_blocks());
  EXPECT_TRUE(fields.has_value());
  if (!fields.has_value()) {
    return 0;
  }
  std::uint32_t occupied_block = 0;
  std::uint32_t occupied_block_count = 0;
  for (std::uint32_t block = 0; block < fields->cell_blocks.block_count; ++block) {
    if (fields->group_begin[block + 1] > fields->group_begin[block]) {
      occupied_block = block;
      occupied_block_count += 1;
    }
  }
  EXPECT_EQ(occupied_block_count, 1U);
  return occupied_block;
}

// The merge_wait_passes of the three particles of material 0 in grouped order.
std::vector<std::uint8_t> CopyMergeWaitPasses(const ParticlesTry& particles_try, const grid::StaggeredGrid& grid) {
  const std::expected<ParticleFields, ParticlesFailure> fields = BuildFieldsToRead(particles_try, 0, grid.all_blocks());
  EXPECT_TRUE(fields.has_value());
  if (!fields.has_value()) {
    return {};
  }
  return {fields->merge_wait_passes, fields->merge_wait_passes + fields->particle_count};
}

// A block is adjusted once between two groupings. Three too small particles only wait in their block, so a second call
// over it would raise their counts a second time: it is stale, with the try as it was. Another range of blocks, or the
// same one after a new grouping, is allowed.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(AdjustParticleCount, SecondCallOverAdjustedBlock_IsStale) {
  const auto big_cells = BuildBigCellsGrid(kFirstVersion, RunOn::kCpu);
  ASSERT_TRUE(big_cells.has_value());
  // The three particles stand 8 m to the right of the eight close, so that their block is not the first one.
  std::vector<TestParticle> particles = BuildMovingClose(3);
  for (TestParticle& particle : particles) {
    particle.position.x += 8.0;
  }
  CommittedScene scene = BuildCommittedScene(BuildSixMaterials()[0], particles, big_cells->grid, kMaxAddedPerTry);
  std::expected<ParticlesTry, ParticlesFailure> particles_try =
      BuildGroupedTry(scene.test_particles.particles, big_cells->grid);
  ASSERT_TRUE(particles_try.has_value());
  const std::uint32_t occupied_block = FindOccupiedBlock(*particles_try, big_cells->grid);
  ASSERT_LT(occupied_block, big_cells->grid.all_blocks().block_count - 1);
  ASSERT_GT(occupied_block, 0U);
  const grid::CellBlockRange occupied_range = {.first_block = occupied_block, .block_count = 1};

  const std::expected<AdjustParticleCountResult, ParticlesFailure> first =
      AdjustParticleCount(*particles_try, big_cells->grid, occupied_range);
  ASSERT_TRUE(first.has_value());
  EXPECT_EQ(first->waiting_particle_count, 3U);
  EXPECT_EQ(first->merged_group_count, 0U);
  const TrySnapshot before = TakeSnapshot(*particles_try);
  const std::vector<std::uint8_t> counts_before = CopyMergeWaitPasses(*particles_try, big_cells->grid);
  EXPECT_EQ(counts_before, (std::vector<std::uint8_t>{1, 1, 1}));

  // The same range again, and ranges that hold it among others: one that starts at it and one that starts before it.
  const std::array<grid::CellBlockRange, 3> stale_ranges = {
      occupied_range,
      grid::CellBlockRange{.first_block = occupied_block, .block_count = 2},
      grid::CellBlockRange{.first_block = occupied_block - 1, .block_count = 2},
  };
  for (const grid::CellBlockRange stale_range : stale_ranges) {
    const std::expected<AdjustParticleCountResult, ParticlesFailure> second =
        AdjustParticleCount(*particles_try, big_cells->grid, stale_range);
    ASSERT_FALSE(second.has_value());
    EXPECT_EQ(second.error().error, ParticlesError::kGroupingStale);
    EXPECT_EQ(second.error().magnitude, 1.0);
    CheckTryIsAsItWas(*particles_try, before);
    EXPECT_EQ(CopyMergeWaitPasses(*particles_try, big_cells->grid), counts_before);
  }

  // Another block is allowed, and a new grouping allows the first block again.
  const grid::CellBlockRange next_range = {.first_block = occupied_block + 1, .block_count = 1};
  EXPECT_TRUE(AdjustParticleCount(*particles_try, big_cells->grid, next_range).has_value());
  ASSERT_TRUE(GroupParticlesByBlock(*particles_try, big_cells->grid).has_value());
  const std::expected<AdjustParticleCountResult, ParticlesFailure> regrouped =
      AdjustParticleCount(*particles_try, big_cells->grid, occupied_range);
  ASSERT_TRUE(regrouped.has_value());
  EXPECT_EQ(CopyMergeWaitPasses(*particles_try, big_cells->grid), (std::vector<std::uint8_t>{2, 2, 2}));
}

// A second call over a block whose eight particles merged is stale as well, and consecutive disjoint ranges of one
// grouping are allowed, in block order.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(AdjustParticleCount, SecondCallOverMergedBlock_IsStaleOtherRangesAllowed) {
  const auto big_cells = BuildBigCellsGrid(kFirstVersion, RunOn::kCpu);
  ASSERT_TRUE(big_cells.has_value());
  CommittedScene scene =
      BuildCommittedScene(BuildSixMaterials()[0], BuildMovingClose(8), big_cells->grid, kMaxAddedPerTry);
  std::expected<ParticlesTry, ParticlesFailure> particles_try =
      BuildGroupedTry(scene.test_particles.particles, big_cells->grid);
  ASSERT_TRUE(particles_try.has_value());
  const std::uint32_t occupied_block = FindOccupiedBlock(*particles_try, big_cells->grid);
  const std::uint32_t block_count = big_cells->grid.all_blocks().block_count;
  ASSERT_LT(occupied_block, block_count - 1);
  // Ranges in block order that end with the occupied block, and then run to the end of the grid.
  const grid::CellBlockRange first_range = {.first_block = 0, .block_count = occupied_block + 1};
  const grid::CellBlockRange second_range = {
      .first_block = occupied_block + 1,
      .block_count = block_count - occupied_block - 1,
  };
  const std::expected<AdjustParticleCountResult, ParticlesFailure> first =
      AdjustParticleCount(*particles_try, big_cells->grid, first_range);
  ASSERT_TRUE(first.has_value());
  EXPECT_EQ(first->merged_group_count, 1U);
  const TrySnapshot before = TakeSnapshot(*particles_try);
  const std::expected<AdjustParticleCountResult, ParticlesFailure> again =
      AdjustParticleCount(*particles_try, big_cells->grid, first_range);
  ASSERT_FALSE(again.has_value());
  EXPECT_EQ(again.error().error, ParticlesError::kGroupingStale);
  EXPECT_EQ(particles_try->waiting_count(), 1U);
  EXPECT_EQ(ComputeMarkCount(*particles_try), 8U);
  EXPECT_EQ(TakeSnapshot(*particles_try).next_particle_id, before.next_particle_id);
  const std::expected<AdjustParticleCountResult, ParticlesFailure> second =
      AdjustParticleCount(*particles_try, big_cells->grid, second_range);
  ASSERT_TRUE(second.has_value());
  EXPECT_EQ(second->merged_group_count, 0U);
  EXPECT_EQ(second->mismatched_particle_count, 0U);
}

// The try keeps one adjusted byte per block of its grouping. Grouping always sizes it so, so an array of another size
// is made by hand: the call stops with kInternalFault and leaves the try as it was.
TEST(AdjustParticleCount, AdjustedArrayOfOtherSize_IsInternalFault) {
  const auto centre_split = BuildCentreSplitGrid(kFirstVersion, RunOn::kCpu);
  ASSERT_TRUE(centre_split.has_value());
  CommittedScene scene =
      BuildCommittedScene(BuildSixMaterials()[0], BuildSplitParent(), centre_split->grid, kMaxAddedPerTry);
  std::expected<ParticlesTry, ParticlesFailure> particles_try =
      BuildGroupedTry(scene.test_particles.particles, centre_split->grid);
  ASSERT_TRUE(particles_try.has_value());
  const TrySnapshot before = TakeSnapshot(*particles_try);
  ParticlesTryAccess::State(*particles_try).is_block_adjusted.push_back(0);
  const std::expected<AdjustParticleCountResult, ParticlesFailure> adjusted =
      AdjustParticleCount(*particles_try, centre_split->grid, centre_split->grid.all_blocks());
  ASSERT_FALSE(adjusted.has_value());
  EXPECT_EQ(adjusted.error().error, ParticlesError::kInternalFault);
  CheckTryIsAsItWas(*particles_try, before);
}

// The working records are the storage's: a storage that holds no record for the range is a state no call produces. The
// pass says kInternalFault before it changes anything.
TEST(AdjustParticleCount, StorageWithoutEnergyRecords_IsInternalFault) {
  const auto centre_split = BuildCentreSplitGrid(kFirstVersion, RunOn::kCpu);
  ASSERT_TRUE(centre_split.has_value());
  CommittedScene scene =
      BuildCommittedScene(BuildSixMaterials()[0], BuildSplitParent(), centre_split->grid, kMaxAddedPerTry);
  std::expected<ParticlesTry, ParticlesFailure> particles_try =
      BuildGroupedTry(scene.test_particles.particles, centre_split->grid);
  ASSERT_TRUE(particles_try.has_value());
  const TrySnapshot before = TakeSnapshot(*particles_try);
  ToStorage(scene.test_particles.particles).count_rule_energy_lost = Buffer<double>{};
  const std::expected<AdjustParticleCountResult, ParticlesFailure> adjusted =
      AdjustParticleCount(*particles_try, centre_split->grid, centre_split->grid.all_blocks());
  ASSERT_FALSE(adjusted.has_value());
  EXPECT_EQ(adjusted.error().error, ParticlesError::kInternalFault);
  CheckTryIsAsItWas(*particles_try, before);
}

// Gives the committed particle at `particle_index` of material 0, in grouped order, the count `passes` of
// merge_wait_passes, in place of the passes that a lone particle would have waited.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters): a particle index and a pass count, as the callers name them.
void WriteMergeWaitPasses(Particles& particles, std::size_t particle_index, std::uint8_t passes) {
  const std::array<std::uint8_t, 1> value = {passes};
  EXPECT_TRUE(WriteBuffer(
                  std::span<const std::uint8_t>(value),
                  ToStorage(particles).arrays[0].merge_wait_passes.committed,
                  particle_index
  )
                  .has_value());
}

// Two level-1 particles in one level-0 cell, ids 1 and 2, of which the one at `rested_index` (0 is id 1) has a count of
// 15 passes and the other 0: a lone particle that waited 15 passes, and a second one that joined its class. One pass
// follows. The chunk of the two is due when its first member, the lowest id, reaches 16.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
void CheckTwoInOneCellAfterOnePass(std::size_t rested_index, bool is_merged_at_once) {
  const auto big_cells = BuildBigCellsGrid(kFirstVersion, RunOn::kCpu);
  ASSERT_TRUE(big_cells.has_value());
  CommittedScene scene =
      BuildCommittedScene(BuildSixMaterials()[0], BuildMovingClose(2), big_cells->grid, kMaxAddedPerTry);
  Particles& particles = scene.test_particles.particles;
  WriteMergeWaitPasses(particles, rested_index, 15);
  const std::expected<AdjustParticleCountResult, ParticlesFailure> adjusted =
      ApplyCommittedPass(particles, big_cells->grid, 1.0);
  ASSERT_TRUE(adjusted.has_value());
  const std::expected<ParticleFields, ParticlesFailure> fields = ReadCommitted(particles, big_cells->grid);
  ASSERT_TRUE(fields.has_value());
  if (is_merged_at_once) {
    EXPECT_EQ(adjusted->merged_group_count, 1U);
    EXPECT_EQ(adjusted->waiting_particle_count, 0U);
    CheckOneMergedParticle(*fields, 2);
    return;
  }
  EXPECT_EQ(adjusted->merged_group_count, 0U);
  EXPECT_EQ(adjusted->waiting_particle_count, 2U);
  ASSERT_EQ(fields->particle_count, 2U);
  EXPECT_EQ(fields->id[0], 1U);
  EXPECT_EQ(fields->id[1], 2U);
  EXPECT_EQ(fields->merge_wait_passes[rested_index], 16U);
  EXPECT_EQ(fields->merge_wait_passes[1 - rested_index], 1U);
}

// Ruling 9 b: the old count of a lone particle lets the chunk it joins merge at once only when that particle is the
// first member of the chunk, the one of the lowest id. Joined by a particle of higher id it is first, and its count
// reaches 16 in the pass; joined by one of lower id it is second, and the chunk waits for the count of its first.
TEST(AdjustParticleCount, LoneParticleJoined_MergesAtOnceOnlyAsFirst) {
  CheckTwoInOneCellAfterOnePass(0, true);
  CheckTwoInOneCellAfterOnePass(1, false);
}

constexpr std::uint32_t kTwoBlockParentCount = 2;  // Split parents of one material, one in each of two blocks.

// The two blocks that hold the split parents: the first one and the second one in block order.
struct TwoBlocks {
  std::uint32_t first = 0;
  std::uint32_t second = 0;
};

// Two materials of liquid, with a parent of size level 0 in each of two blocks of the centre-split grid; the parent of
// the second material stands 0.1 m from that of the first. Ids: material 0 has 1 and 2, material 1 has 3 and 4.
CommittedScene BuildTwoMaterialParents(const grid::StaggeredGrid& grid) {
  const MaterialParticlesSettings first_material = BuildSixMaterials()[0];
  MaterialParticlesSettings second_material = first_material;
  second_material.material_id = first_material.material_id + 1;
  const std::array<MaterialParticlesSettings, 2> materials = {first_material, second_material};
  std::expected<TestParticles, ParticlesFailure> built =
      BuildTestParticles(materials, kMaxAddedPerTry, kTestGridCellBlocks);
  EXPECT_TRUE(built.has_value());
  std::expected<ParticlesTry, ParticlesFailure> first = BuildTry(built->particles);
  EXPECT_TRUE(first.has_value());
  for (std::size_t material_index = 0; material_index < materials.size(); ++material_index) {
    const double shift = 0.1 * static_cast<double>(material_index);
    const std::array<TestParticle, kTwoBlockParentCount> parents = {
        BuildParticleAt({.x = 2.75 + shift, .y = 2.75, .z = 2.75}, 0, 8.0),
        BuildParticleAt({.x = 5.75 + shift, .y = 5.75, .z = 5.75}, 0, 8.0),
    };
    const NewParticlesArrays arrays = BuildNewParticlesArrays(parents);
    EXPECT_TRUE(AddParticles(*first, material_index, arrays.ToNewParticles(), AddReason::kFromSource).has_value());
  }
  EXPECT_TRUE(GroupParticlesByBlock(*first, grid).has_value());
  EXPECT_TRUE(CommitTry(built->particles, std::move(*first), 0.5).has_value());
  return {.test_particles = std::move(*built)};
}

// The ids of the particles that wait in material `material_index`, in the order of the waiting list.
std::vector<std::uint64_t> CopyWaitingIds(const ParticlesTry& particles_try, std::size_t material_index) {
  const std::size_t waiting_count = ParticlesTryAccess::State(particles_try).materials[material_index].waiting_count;
  const WaitingList& waiting = ToStorage(ParticlesTryAccess::Owner(particles_try)).arrays[material_index].waiting_list;
  return {waiting.id.data(), waiting.id.data() + waiting_count};
}

// The first and the second block of the grid that hold a particle of material 0.
TwoBlocks FindBlocksOfParents(const ParticlesTry& particles_try, const grid::StaggeredGrid& grid) {
  TwoBlocks blocks;
  const std::expected<ParticleFields, ParticlesFailure> fields = BuildFieldsToRead(particles_try, 0, grid.all_blocks());
  EXPECT_TRUE(fields.has_value());
  if (!fields.has_value()) {
    return blocks;
  }
  std::uint32_t occupied_block_count = 0;
  for (std::uint32_t block = 0; block < fields->cell_blocks.block_count; ++block) {
    if (fields->group_begin[block + 1] == fields->group_begin[block]) {
      continue;
    }
    if (occupied_block_count == 0) {
      blocks.first = block;
    } else {
      blocks.second = block;
    }
    occupied_block_count += 1;
  }
  EXPECT_EQ(occupied_block_count, kTwoBlockParentCount);
  return blocks;
}

// The ids of the eight children of each parent, as consecutive ids from `first_id`.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters): a first id and a count, as the callers name them.
std::vector<std::uint64_t> BuildConsecutiveIds(std::uint64_t first_id, std::size_t count) {
  std::vector<std::uint64_t> ids(count);
  for (std::size_t offset = 0; offset < count; ++offset) {
    ids[offset] = first_id + offset;
  }
  return ids;
}

// Ruling 18: the new ids are consecutive from the try's next id (5) block by block and, inside a block, material by
// material. Two parents of each of two materials give 32 children: material 0 gets ids 5 to 12 in the first block and
// 21 to 28 in the second, material 1 gets 13 to 20 and 29 to 36. One call over all blocks and two calls over the two
// blocks give the same ids.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(AdjustParticleCount, TwoMaterials_IdsGoBlockByBlock) {
  const auto centre_split = BuildCentreSplitGrid(kFirstVersion, RunOn::kCpu);
  ASSERT_TRUE(centre_split.has_value());
  const grid::StaggeredGrid& grid = centre_split->grid;
  std::vector<std::uint64_t> expected_first;
  std::vector<std::uint64_t> expected_second;
  for (const std::uint64_t first_id : {std::uint64_t{5}, std::uint64_t{21}}) {
    const std::vector<std::uint64_t> first_ids = BuildConsecutiveIds(first_id, 8);
    const std::vector<std::uint64_t> second_ids = BuildConsecutiveIds(first_id + 8, 8);
    expected_first.insert(expected_first.end(), first_ids.begin(), first_ids.end());
    expected_second.insert(expected_second.end(), second_ids.begin(), second_ids.end());
  }
  for (const bool is_cut : {false, true}) {
    SCOPED_TRACE(is_cut ? "two calls" : "one call");
    CommittedScene scene = BuildTwoMaterialParents(grid);
    Particles& particles = scene.test_particles.particles;
    std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildGroupedTry(particles, grid);
    ASSERT_TRUE(particles_try.has_value());
    const TwoBlocks blocks = FindBlocksOfParents(*particles_try, grid);
    ASSERT_LT(blocks.first, blocks.second);
    const grid::CellBlockRange all_blocks = grid.all_blocks();
    std::vector<grid::CellBlockRange> ranges = {all_blocks};
    if (is_cut) {
      ranges = {
          {.first_block = 0, .block_count = blocks.second},
          {.first_block = blocks.second, .block_count = all_blocks.block_count - blocks.second},
      };
    }
    for (const grid::CellBlockRange& range : ranges) {
      const std::expected<AdjustParticleCountResult, ParticlesFailure> adjusted =
          AdjustParticleCount(*particles_try, grid, range);
      ASSERT_TRUE(adjusted.has_value());
    }
    EXPECT_EQ(ParticlesTryAccess::State(*particles_try).next_particle_id, 37U);
    EXPECT_EQ(CopyWaitingIds(*particles_try, 0), expected_first);
    EXPECT_EQ(CopyWaitingIds(*particles_try, 1), expected_second);
  }
}

// On the CPU the count rule keeps no stack and its estimate entry counts nothing; it is a driver-stack entry, which a
// plan counts once for the largest of its modules, not in the sum of its entries.
TEST(BuildCountRuleStackEstimate, OnCpu_CountsNothing) {
  const std::expected<MemoryEstimateEntry, ParticlesFailure> entry = BuildCountRuleStackEstimate(RunOn::kCpu);
  ASSERT_TRUE(entry.has_value());
  EXPECT_EQ(entry->name, "particles: GPU stack of the count rule");
  EXPECT_EQ(entry->where, MemoryWhere::kDriverStack);
  EXPECT_EQ(entry->given_count * entry->bytes_each, 0U);
}

}  // namespace
}  // namespace fluidity::particles
