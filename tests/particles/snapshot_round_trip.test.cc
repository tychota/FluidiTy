#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/particles/add_particles.h"
#include "fluidity/particles/group_particles_by_block.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/particles_snapshot.h"
#include "fluidity/particles/particles_storage.h"
#include "fluidity/particles/particles_try.h"
#include "fluidity/particles/testing/grouping_reference.h"
#include "fluidity/particles/testing/particles_support.h"
#include "fluidity/particles/testing/snapshot_support.h"

// A snapshot is read from committed particles and the particles are rebuilt from it. The six materials, 50 particles
// each, come back with the same bytes. The cloud of 200 particles, moved in three steps without a regrouping, comes
// back in the same order, and one more step on the original and on the rebuilt particles ends in the same bytes.

namespace fluidity::particles {
namespace {

constexpr grid::GridVersion kVersion{.value = 1};
constexpr std::size_t kParticlesEach = 50;
constexpr std::size_t kMaxAddedPerTry = 256;
constexpr std::uint8_t kWaitedPasses = 7;
constexpr double kStepDuration = 0.01;  // s.
constexpr double kMaxMoveSinceGrouped = 0.5;  // m.
constexpr std::size_t kStepsBeforeSnapshot = 3;

// Gives merge_wait_passes 7 to every particle of three materials that may be split and merged: the liquid, the mixture
// and the gas markers.
void ApplyWaitedPasses(Particles& particles) {
  const std::vector<std::uint8_t> passes(kParticlesEach, kWaitedPasses);
  for (const std::size_t material_index : {std::size_t{0}, std::size_t{1}, std::size_t{4}}) {
    ASSERT_TRUE(ApplyMergeWaitPassesForTest(particles, material_index, passes).has_value());
  }
}

// Compares the order, group_begin and cell_begin of every material of two particles on the same grid.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
void CheckSameGrouping(const Particles& expected, const Particles& actual, const grid::StaggeredGrid& grid) {
  ASSERT_EQ(expected.material_count(), actual.material_count());
  const std::size_t block_count = grid.all_blocks().block_count;
  for (std::size_t material_index = 0; material_index < expected.material_count(); ++material_index) {
    const std::expected<ParticleFields, ParticlesFailure> from_expected =
        BuildFieldsToRead(expected, material_index, grid.all_blocks());
    const std::expected<ParticleFields, ParticlesFailure> from_actual =
        BuildFieldsToRead(actual, material_index, grid.all_blocks());
    ASSERT_TRUE(from_expected.has_value());
    ASSERT_TRUE(from_actual.has_value());
    ASSERT_EQ(from_actual->particle_count, from_expected->particle_count) << "material " << material_index;
    for (std::size_t index = 0; index < from_expected->particle_count; ++index) {
      ASSERT_EQ(from_actual->id[index], from_expected->id[index]) << "material " << material_index;
    }
    for (std::size_t block = 0; block <= block_count; ++block) {
      ASSERT_EQ(from_actual->group_begin[block], from_expected->group_begin[block]) << "material " << material_index;
    }
    for (std::size_t place = 0; place < block_count * grid::kCellPlacesPerBlock; ++place) {
      ASSERT_EQ(from_actual->cell_begin[place], from_expected->cell_begin[place]) << "material " << material_index;
    }
  }
}

void CheckSameBits(double actual, double expected, const std::string& label, std::size_t material_index) {
  EXPECT_EQ(std::bit_cast<std::uint64_t>(actual), std::bit_cast<std::uint64_t>(expected))
      << label << " of material " << material_index;
}

// The same bits in every amount of every material of two particles: all six numbers.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
void CheckSameAmounts(const Particles& expected, const Particles& actual, const grid::StaggeredGrid& grid) {
  for (std::size_t material_index = 0; material_index < expected.material_count(); ++material_index) {
    const std::expected<ParticleFields, ParticlesFailure> from_expected =
        BuildFieldsToRead(expected, material_index, grid.all_blocks());
    const std::expected<ParticleFields, ParticlesFailure> from_actual =
        BuildFieldsToRead(actual, material_index, grid.all_blocks());
    ASSERT_TRUE(from_expected.has_value());
    ASSERT_TRUE(from_actual.has_value());
    const std::expected<ParticleAmounts, ParticlesFailure> amounts_expected = ComputeAmounts(*from_expected);
    const std::expected<ParticleAmounts, ParticlesFailure> amounts_actual = ComputeAmounts(*from_actual);
    ASSERT_TRUE(amounts_expected.has_value());
    ASSERT_TRUE(amounts_actual.has_value());
    CheckSameBits(amounts_actual->mass, amounts_expected->mass, "mass", material_index);
    CheckSameBits(amounts_actual->rest_volume, amounts_expected->rest_volume, "rest_volume", material_index);
    CheckSameBits(amounts_actual->current_volume, amounts_expected->current_volume, "current_volume", material_index);
    CheckSameBits(amounts_actual->momentum.x, amounts_expected->momentum.x, "momentum.x", material_index);
    CheckSameBits(amounts_actual->momentum.y, amounts_expected->momentum.y, "momentum.y", material_index);
    CheckSameBits(amounts_actual->momentum.z, amounts_expected->momentum.z, "momentum.z", material_index);
  }
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(BuildParticlesFromSnapshot, RoundTrip_SameBytes) {
  const auto grid = BuildCentreSplitGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(grid.has_value());
  const std::array<MaterialParticlesSettings, 6> materials = BuildSixMaterials();
  std::expected<TestParticles, ParticlesFailure> original =
      BuildTestParticles(materials, kMaxAddedPerTry, kTestGridCellBlocks);
  ASSERT_TRUE(original.has_value());
  ASSERT_TRUE(ApplyAddOfEveryMaterial(original->particles, grid->grid, kParticlesEach).has_value());
  ApplyWaitedPasses(original->particles);

  const std::expected<ParticlesSnapshot, ParticlesFailure> snapshot =
      ReadSnapshot(original->particles, SnapshotFields{});
  ASSERT_TRUE(snapshot.has_value());
  ASSERT_EQ(snapshot->materials.size(), 6U);
  // The values the round trip must keep are there to be lost: the passes are 7 and every array of every kind has size.
  EXPECT_EQ(snapshot->materials[0].merge_wait_passes.front(), kWaitedPasses);
  EXPECT_EQ(snapshot->materials[2].merge_wait_passes.size(), 0U);
  EXPECT_EQ(snapshot->materials[2].springy_deformation.size(), kParticlesEach);
  EXPECT_EQ(snapshot->materials[3].plate_side.size(), kParticlesEach);
  EXPECT_EQ(snapshot->materials[1].ingredient_fractions.size(), 3 * kParticlesEach);

  const RestoredParticles restored =
      BuildRestoredParticles(materials, kMaxAddedPerTry, kTestGridCellBlocks, RunOn::kCpu, *snapshot, grid->grid);
  ASSERT_TRUE(restored.particles.has_value());
  const std::expected<ParticlesSnapshot, ParticlesFailure> again = ReadSnapshot(*restored.particles, SnapshotFields{});
  ASSERT_TRUE(again.has_value());
  EXPECT_EQ(FindFirstSnapshotDifference(*snapshot, *again), "");
  EXPECT_EQ(restored.particles->grouping_version(), 1U);
  EXPECT_EQ(restored.particles->grid_version().value, kVersion.value);
  CheckSameGrouping(original->particles, *restored.particles, grid->grid);
  CheckSameAmounts(original->particles, *restored.particles, grid->grid);
  EXPECT_TRUE(CheckParticles(*restored.particles, grid->grid.all_blocks()).has_value());
}

// The committed ids of material 0, in grouped order.
std::vector<std::uint64_t> ReadCommittedIds(const Particles& particles, const grid::StaggeredGrid& grid) {
  const std::expected<ParticleFields, ParticlesFailure> fields = BuildFieldsToRead(particles, 0, grid.all_blocks());
  EXPECT_TRUE(fields.has_value());
  if (!fields.has_value()) {
    return {};
  }
  const std::span<const std::uint64_t> ids(fields->id, fields->particle_count);
  return {ids.begin(), ids.end()};
}

// The ids the cells of the current positions would give, in the order of a grouping at those positions.
std::vector<std::uint64_t> BuildIdsGroupedAtPositions(const Particles& particles, const grid::StaggeredGrid& grid) {
  const std::expected<ParticleFields, ParticlesFailure> fields = BuildFieldsToRead(particles, 0, grid.all_blocks());
  EXPECT_TRUE(fields.has_value());
  if (!fields.has_value()) {
    return {};
  }
  const std::vector<std::uint8_t> removal_marks(fields->particle_count, 0);
  const GroupedParticles grouped = BuildGroupingReference(
      grid.tables(RunOn::kCpu),
      std::span<const Vec3>(fields->position, fields->particle_count),
      std::span<const std::uint64_t>(fields->id, fields->particle_count),
      removal_marks
  );
  return grouped.id;
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(BuildParticlesFromSnapshot, UngroupedMove_RestoresOrder) {
  const auto grid = BuildCentreSplitGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(grid.has_value());
  const std::vector<TestParticle> cloud = BuildCloud(grid->grid.tables(RunOn::kCpu));
  const std::array<MaterialParticlesSettings, 1> materials = {
      MaterialParticlesSettings{.material_id = 1, .max_particle_count = kTestMaxParticleCount},
  };
  std::expected<TestParticles, ParticlesFailure> original =
      BuildTestParticles(materials, kMaxAddedPerTry, kTestGridCellBlocks);
  ASSERT_TRUE(original.has_value());
  {
    std::expected<ParticlesTry, ParticlesFailure> first = BuildTry(original->particles);
    ASSERT_TRUE(first.has_value());
    const NewParticlesArrays arrays = BuildNewParticlesArrays(cloud);
    ASSERT_TRUE(AddParticles(*first, 0, arrays.ToNewParticles(), AddReason::kFromSource).has_value());
    ASSERT_TRUE(GroupParticlesByBlock(*first, grid->grid).has_value());
    ASSERT_TRUE(CommitTry(original->particles, std::move(*first), 0.0).has_value());
  }
  const GroupingSettings grouping_settings{.max_move_since_grouped = kMaxMoveSinceGrouped};
  for (std::size_t step = 0; step < kStepsBeforeSnapshot; ++step) {
    ASSERT_TRUE(RunTestStep(original->particles, grid->grid, grouping_settings, kStepDuration).has_value());
  }
  // The particles moved without a regrouping, and a grouping at the new positions would give another order.
  ASSERT_EQ(original->particles.grouping_version(), 1U);
  const std::vector<std::uint64_t> committed_ids = ReadCommittedIds(original->particles, grid->grid);
  ASSERT_EQ(committed_ids.size(), kCloudParticleCount);
  ASSERT_NE(BuildIdsGroupedAtPositions(original->particles, grid->grid), committed_ids);

  const std::expected<ParticlesSnapshot, ParticlesFailure> snapshot =
      ReadSnapshot(original->particles, SnapshotFields{});
  ASSERT_TRUE(snapshot.has_value());
  RestoredParticles restored =
      BuildRestoredParticles(materials, kMaxAddedPerTry, kTestGridCellBlocks, RunOn::kCpu, *snapshot, grid->grid);
  ASSERT_TRUE(restored.particles.has_value());
  EXPECT_EQ(ReadCommittedIds(*restored.particles, grid->grid), committed_ids);
  CheckSameGrouping(original->particles, *restored.particles, grid->grid);

  ASSERT_TRUE(RunTestStep(original->particles, grid->grid, grouping_settings, kStepDuration).has_value());
  ASSERT_TRUE(RunTestStep(*restored.particles, grid->grid, grouping_settings, kStepDuration).has_value());
  const std::expected<ParticlesSnapshot, ParticlesFailure> original_after =
      ReadSnapshot(original->particles, SnapshotFields{});
  const std::expected<ParticlesSnapshot, ParticlesFailure> restored_after =
      ReadSnapshot(*restored.particles, SnapshotFields{});
  ASSERT_TRUE(original_after.has_value());
  ASSERT_TRUE(restored_after.has_value());
  EXPECT_EQ(FindFirstSnapshotDifference(*original_after, *restored_after), "");
  EXPECT_EQ(restored.particles->grouping_version(), 1U);
}

}  // namespace
}  // namespace fluidity::particles
