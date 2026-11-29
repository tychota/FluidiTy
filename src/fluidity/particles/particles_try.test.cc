#include "fluidity/particles/particles_try.h"

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/particles/add_particles.h"
#include "fluidity/particles/group_particles_by_block.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/particles_storage.h"
#include "fluidity/particles/testing/particles_support.h"

namespace fluidity::particles {
namespace {

constexpr grid::GridVersion kVersion{.value = 1};
constexpr std::size_t kMaxParticleCount = 100;
constexpr std::size_t kMaxAddedPerTry = 10;

std::array<MaterialParticlesSettings, 1> BuildOneLiquid() {
  return {{{.material_id = 1, .max_particle_count = kMaxParticleCount}}};
}

TestParticles BuildLiquidParticles() {
  const std::array<MaterialParticlesSettings, 1> materials = BuildOneLiquid();
  std::expected<TestParticles, ParticlesFailure> built =
      BuildTestParticles(materials, kMaxAddedPerTry, kTestGridCellBlocks);
  EXPECT_TRUE(built.has_value());
  return std::move(*built);
}

// Adds the first `count` of the six on three blocks to material 0 of the try.
void ApplyAddOfFirst(ParticlesTry& particles_try, std::size_t count) {
  const std::vector<TestParticle> six = BuildSixOnThreeBlocks();
  const NewParticlesArrays arrays = BuildNewParticlesArrays(std::span<const TestParticle>(six).first(count));
  const std::expected<AddParticlesResult, ParticlesFailure> added =
      AddParticles(particles_try, 0, arrays.ToNewParticles(), AddReason::kFromSource);
  ASSERT_TRUE(added.has_value());
}

TEST(BuildTry, WhileAnotherTryLives_IsTryInProgress) {
  TestParticles test_particles = BuildLiquidParticles();
  std::expected<ParticlesTry, ParticlesFailure> first = BuildTry(test_particles.particles);
  ASSERT_TRUE(first.has_value());
  const std::expected<ParticlesTry, ParticlesFailure> second = BuildTry(test_particles.particles);
  ASSERT_FALSE(second.has_value());
  EXPECT_EQ(second.error().error, ParticlesError::kTryInProgress);
  EXPECT_EQ(first->particle_count(0), 0U);
}

TEST(BuildTry, DroppedWithoutCommit_ActsAsRejectTry) {
  TestParticles test_particles = BuildLiquidParticles();
  {
    std::expected<ParticlesTry, ParticlesFailure> dropped = BuildTry(test_particles.particles);
    ASSERT_TRUE(dropped.has_value());
    ApplyAddOfFirst(*dropped, 2);
    EXPECT_EQ(dropped->waiting_count(), 2U);
  }
  std::expected<ParticlesTry, ParticlesFailure> next = BuildTry(test_particles.particles);
  ASSERT_TRUE(next.has_value());
  EXPECT_EQ(next->waiting_count(), 0U);
  EXPECT_EQ(test_particles.particles.next_particle_id(), 1U);
}

TEST(RejectTry, ThenBuildTry_Succeeds) {
  TestParticles test_particles = BuildLiquidParticles();
  std::expected<ParticlesTry, ParticlesFailure> rejected = BuildTry(test_particles.particles);
  ASSERT_TRUE(rejected.has_value());
  ApplyAddOfFirst(*rejected, 3);
  RejectTry(test_particles.particles, std::move(*rejected));
  EXPECT_EQ(test_particles.particles.state_version(), 0U);
  EXPECT_EQ(test_particles.particles.next_particle_id(), 1U);
  EXPECT_EQ(test_particles.particles.particle_count(0), 0U);
  const std::expected<ParticlesTry, ParticlesFailure> next = BuildTry(test_particles.particles);
  ASSERT_TRUE(next.has_value());
  EXPECT_EQ(next->waiting_count(), 0U);
}

TEST(CommitTry, NothingChanged_BumpsStateVersion) {
  TestParticles test_particles = BuildLiquidParticles();
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(test_particles.particles);
  ASSERT_TRUE(particles_try.has_value());
  const std::expected<void, ParticlesFailure> committed =
      CommitTry(test_particles.particles, std::move(*particles_try), 0.25);
  ASSERT_TRUE(committed.has_value());
  EXPECT_EQ(test_particles.particles.time(), 0.25);
  EXPECT_EQ(test_particles.particles.state_version(), 1U);
  EXPECT_EQ(test_particles.particles.grouping_version(), 0U);
  EXPECT_EQ(test_particles.particles.next_particle_id(), 1U);
  EXPECT_EQ(test_particles.particles.particle_count(0), 0U);
  // The commit used the try up: a new one can start.
  EXPECT_TRUE(BuildTry(test_particles.particles).has_value());
}

TEST(CommitTry, WaitingParticles_IsGroupingStale) {
  TestParticles test_particles = BuildLiquidParticles();
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(test_particles.particles);
  ASSERT_TRUE(particles_try.has_value());
  ApplyAddOfFirst(*particles_try, 2);
  const std::expected<void, ParticlesFailure> committed =
      CommitTry(test_particles.particles, std::move(*particles_try), 0.25);
  ASSERT_FALSE(committed.has_value());
  EXPECT_EQ(committed.error().error, ParticlesError::kGroupingStale);
  EXPECT_EQ(committed.error().material_index, 0U);
  EXPECT_EQ(committed.error().magnitude, 2.0);
  // The committed values, the ids and the versions are as before, and the try is gone.
  EXPECT_EQ(test_particles.particles.time(), 0.0);
  EXPECT_EQ(test_particles.particles.state_version(), 0U);
  EXPECT_EQ(test_particles.particles.grouping_version(), 0U);
  EXPECT_EQ(test_particles.particles.next_particle_id(), 1U);
  EXPECT_EQ(test_particles.particles.particle_count(0), 0U);
  EXPECT_TRUE(BuildTry(test_particles.particles).has_value());
}

TEST(CommitTry, AddedThenGrouped_CommitsGroupedParticles) {
  TestParticles test_particles = BuildLiquidParticles();
  const auto built = BuildThreeBlockGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built.has_value());
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(test_particles.particles);
  ASSERT_TRUE(particles_try.has_value());
  ApplyAddOfFirst(*particles_try, 6);
  ASSERT_TRUE(GroupParticlesByBlock(*particles_try, built->grid).has_value());
  EXPECT_EQ(particles_try->waiting_count(), 0U);
  EXPECT_EQ(particles_try->particle_count(0), 6U);
  // Before the commit the particles still hold nothing committed.
  EXPECT_EQ(test_particles.particles.particle_count(0), 0U);
  ASSERT_TRUE(CommitTry(test_particles.particles, std::move(*particles_try), 0.5).has_value());
  EXPECT_EQ(test_particles.particles.particle_count(0), 6U);
  EXPECT_EQ(test_particles.particles.next_particle_id(), 7U);
  EXPECT_EQ(test_particles.particles.state_version(), 1U);
  EXPECT_EQ(test_particles.particles.grouping_version(), 1U);
  EXPECT_EQ(test_particles.particles.grid_version().value, kVersion.value);
  const std::expected<ParticleFields, ParticlesFailure> fields =
      BuildFieldsToRead(test_particles.particles, 0, built->grid.all_blocks());
  ASSERT_TRUE(fields.has_value());
  EXPECT_EQ(fields->particle_count, 6U);
  const std::vector<std::uint64_t> ids(fields->id, fields->id + 6);
  EXPECT_EQ(ids, (std::vector<std::uint64_t>{2, 4, 6, 1, 3, 5}));
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(CommitTry, MarkedParticle_IsGroupingStale) {
  TestParticles test_particles = BuildLiquidParticles();
  const auto built = BuildThreeBlockGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built.has_value());
  {
    std::expected<ParticlesTry, ParticlesFailure> first = BuildTry(test_particles.particles);
    ASSERT_TRUE(first.has_value());
    ApplyAddOfFirst(*first, 6);
    ASSERT_TRUE(GroupParticlesByBlock(*first, built->grid).has_value());
    ASSERT_TRUE(CommitTry(test_particles.particles, std::move(*first), 0.5).has_value());
  }
  std::expected<ParticlesTry, ParticlesFailure> second = BuildTry(test_particles.particles);
  ASSERT_TRUE(second.has_value());
  ASSERT_TRUE(ApplyRemovalMarkForTest(*second, 0, 1, 1).has_value());
  const std::expected<void, ParticlesFailure> committed = CommitTry(test_particles.particles, std::move(*second), 0.75);
  ASSERT_FALSE(committed.has_value());
  EXPECT_EQ(committed.error().error, ParticlesError::kGroupingStale);
  EXPECT_EQ(test_particles.particles.state_version(), 1U);
  EXPECT_EQ(test_particles.particles.time(), 0.5);
  // The mark went with the try: the buffer holds no mark, and a later try finds none.
  const Buffer<std::uint8_t>& removal_marks = ToStorage(test_particles.particles).arrays[0].removal_marks;
  for (std::size_t index = 0; index < removal_marks.size(); ++index) {
    EXPECT_EQ(removal_marks.data()[index], 0U) << index;
  }
  std::expected<ParticlesTry, ParticlesFailure> third = BuildTry(test_particles.particles);
  ASSERT_TRUE(third.has_value());
  EXPECT_TRUE(CommitTry(test_particles.particles, std::move(*third), 1.0).has_value());
}

TEST(CommitTry, MovedFromTry_IsInternalFault) {
  TestParticles test_particles = BuildLiquidParticles();
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(test_particles.particles);
  ASSERT_TRUE(particles_try.has_value());
  const ParticlesTry holder = std::move(*particles_try);
  // The try the holder took over is still alive; the moved-from one holds nothing to commit.
  const std::expected<void, ParticlesFailure> committed =
      CommitTry(test_particles.particles, std::move(*particles_try), 0.25);
  ASSERT_FALSE(committed.has_value());
  EXPECT_EQ(committed.error().error, ParticlesError::kInternalFault);
  EXPECT_EQ(test_particles.particles.time(), 0.0);
  EXPECT_EQ(test_particles.particles.state_version(), 0U);
  const std::expected<ParticlesTry, ParticlesFailure> second = BuildTry(test_particles.particles);
  ASSERT_FALSE(second.has_value());
  EXPECT_EQ(second.error().error, ParticlesError::kTryInProgress);
}

TEST(BuildFieldsToRead, OfATryBeforeGrouping_ReadsTheCommittedBlocks) {
  TestParticles test_particles = BuildLiquidParticles();
  const auto built = BuildThreeBlockGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built.has_value());
  std::expected<ParticlesTry, ParticlesFailure> first = BuildTry(test_particles.particles);
  ASSERT_TRUE(first.has_value());
  ApplyAddOfFirst(*first, 6);
  ASSERT_TRUE(GroupParticlesByBlock(*first, built->grid).has_value());
  ASSERT_TRUE(CommitTry(test_particles.particles, std::move(*first), 0.5).has_value());

  std::expected<ParticlesTry, ParticlesFailure> second = BuildTry(test_particles.particles);
  ASSERT_TRUE(second.has_value());
  const std::expected<ParticleFields, ParticlesFailure> fields =
      BuildFieldsToRead(*second, 0, {.first_block = 1, .block_count = 2});
  ASSERT_TRUE(fields.has_value());
  EXPECT_EQ(fields->particle_count, 3U);
  EXPECT_EQ(fields->velocity.for_this_step, nullptr);
  const std::expected<ParticleFields, ParticlesFailure> committed =
      BuildFieldsToRead(test_particles.particles, 0, {.first_block = 1, .block_count = 2});
  ASSERT_TRUE(committed.has_value());
  EXPECT_EQ(fields->position, committed->position);
}

TEST(BuildFieldsToRead, OfATryAfterGrouping_ReadsTheTryBuffers) {
  TestParticles test_particles = BuildLiquidParticles();
  const auto built = BuildThreeBlockGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built.has_value());
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(test_particles.particles);
  ASSERT_TRUE(particles_try.has_value());
  ApplyAddOfFirst(*particles_try, 6);
  ASSERT_TRUE(GroupParticlesByBlock(*particles_try, built->grid).has_value());
  const std::expected<ParticleFields, ParticlesFailure> fields =
      BuildFieldsToRead(*particles_try, 0, built->grid.all_blocks());
  ASSERT_TRUE(fields.has_value());
  EXPECT_EQ(fields->particle_count, 6U);
  EXPECT_EQ(fields->group_begin[3], 6U);
  const std::expected<ParticleFields, ParticlesFailure> committed =
      BuildFieldsToRead(test_particles.particles, 0, {.first_block = 0, .block_count = 0});
  ASSERT_TRUE(committed.has_value());
  EXPECT_NE(fields->position, committed->position);
}

TEST(BuildFieldsToRead, OfATryWithABadRange_IsBadInput) {
  TestParticles test_particles = BuildLiquidParticles();
  const auto built = BuildThreeBlockGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built.has_value());
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(test_particles.particles);
  ASSERT_TRUE(particles_try.has_value());
  ASSERT_TRUE(GroupParticlesByBlock(*particles_try, built->grid).has_value());
  EXPECT_EQ(
      BuildFieldsToRead(*particles_try, 0, {.first_block = 2, .block_count = 2}).error().error,
      ParticlesError::kBadInput
  );
  EXPECT_EQ(
      BuildFieldsToRead(*particles_try, 0, {.first_block = 1, .block_count = 0}).error().error,
      ParticlesError::kBadInput
  );
  EXPECT_EQ(
      BuildFieldsToRead(*particles_try, 1, {.first_block = 0, .block_count = 3}).error().error,
      ParticlesError::kBadInput
  );
  EXPECT_TRUE(BuildFieldsToRead(*particles_try, 0, {.first_block = 0, .block_count = 3}).has_value());
}

}  // namespace
}  // namespace fluidity::particles
