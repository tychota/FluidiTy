#include "fluidity/particles/particles_try.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/mat3.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/particles/add_particles.h"
#include "fluidity/particles/adjust_particle_count.h"
#include "fluidity/particles/group_particles_by_block.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/particles_snapshot.h"
#include "fluidity/particles/particles_storage.h"
#include "fluidity/particles/remove_particles.h"
#include "fluidity/particles/testing/newest_values_model.h"
#include "fluidity/particles/testing/particles_support.h"
#include "fluidity/particles/testing/snapshot_support.h"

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

TEST(ParticlesTry, MaterialCount_IsTheMaterialsOfTheParticles) {
  const std::array<MaterialParticlesSettings, 6> six_materials = BuildSixMaterials();
  std::expected<TestParticles, ParticlesFailure> six =
      BuildTestParticles(six_materials, kMaxAddedPerTry, kTestGridCellBlocks);
  ASSERT_TRUE(six.has_value());
  std::expected<ParticlesTry, ParticlesFailure> six_try = BuildTry(six->particles);
  ASSERT_TRUE(six_try.has_value());
  EXPECT_EQ(six_try->material_count(), 6U);
  // Three particles in material 2 only: the count is of materials, not of materials that hold particles.
  const std::vector<TestParticle> three = BuildSixOnThreeBlocks();
  const NewParticlesArrays arrays = BuildNewParticlesArrays(std::span<const TestParticle>(three).first(3));
  // Material 2 is the snow, which carries a springy deformation and a permanent volume change.
  const std::vector<Mat3> springy_deformation(
      3,
      Mat3{.xx = 1, .xy = 0, .xz = 0, .yx = 0, .yy = 1, .yz = 0, .zx = 0, .zy = 0, .zz = 1}
  );
  const std::vector<double> permanent_volume_change(3, 0.0);
  NewParticles snow_particles = arrays.ToNewParticles();
  snow_particles.springy_deformation = springy_deformation;
  snow_particles.permanent_volume_change = permanent_volume_change;
  ASSERT_TRUE(AddParticles(*six_try, 2, snow_particles, AddReason::kFromSource).has_value());
  EXPECT_EQ(six_try->material_count(), 6U);

  const std::span<const MaterialParticlesSettings> first_two = std::span(six_materials).first(2);
  std::expected<TestParticles, ParticlesFailure> two =
      BuildTestParticles(first_two, kMaxAddedPerTry, kTestGridCellBlocks);
  ASSERT_TRUE(two.has_value());
  std::expected<ParticlesTry, ParticlesFailure> two_try = BuildTry(two->particles);
  ASSERT_TRUE(two_try.has_value());
  EXPECT_EQ(two_try->material_count(), 2U);
}

TEST(ParticlesTry, MaterialCountAfterCommit_IsUnchanged) {
  const std::array<MaterialParticlesSettings, 6> six_materials = BuildSixMaterials();
  std::expected<TestParticles, ParticlesFailure> six =
      BuildTestParticles(six_materials, kMaxAddedPerTry, kTestGridCellBlocks);
  ASSERT_TRUE(six.has_value());
  std::expected<ParticlesTry, ParticlesFailure> first_try = BuildTry(six->particles);
  ASSERT_TRUE(first_try.has_value());
  ASSERT_TRUE(CommitTry(six->particles, std::move(*first_try), 0.5).has_value());
  std::expected<ParticlesTry, ParticlesFailure> second_try = BuildTry(six->particles);
  ASSERT_TRUE(second_try.has_value());
  EXPECT_EQ(second_try->material_count(), 6U);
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
TEST(CommitTry, RemovedNotGrouped_IsGroupingStale) {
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
  const std::array<std::size_t, 1> removed_index = {1};
  ASSERT_TRUE(RemoveParticles(*second, 0, removed_index, RemoveReason::kLeftDomain).has_value());
  const std::expected<void, ParticlesFailure> committed = CommitTry(test_particles.particles, std::move(*second), 0.75);
  ASSERT_FALSE(committed.has_value());
  EXPECT_EQ(committed.error().error, ParticlesError::kGroupingStale);
  EXPECT_EQ(committed.error().magnitude, 1.0);
  // The committed values are as before: the six, their ids, time and versions.
  EXPECT_EQ(test_particles.particles.state_version(), 1U);
  EXPECT_EQ(test_particles.particles.time(), 0.5);
  EXPECT_EQ(test_particles.particles.particle_count(0), 6U);
  const std::expected<ParticleFields, ParticlesFailure> fields =
      BuildFieldsToRead(test_particles.particles, 0, built->grid.all_blocks());
  ASSERT_TRUE(fields.has_value());
  ASSERT_EQ(fields->particle_count, 6U);
  EXPECT_EQ(std::vector<std::uint64_t>(fields->id, fields->id + 6), (std::vector<std::uint64_t>{2, 4, 6, 1, 3, 5}));
  // The mark went with the try: the buffer holds no mark, and a later try finds none.
  const Buffer<std::uint8_t>& removal_marks = ToStorage(test_particles.particles).arrays[0].removal_marks;
  for (std::size_t index = 0; index < removal_marks.size(); ++index) {
    EXPECT_EQ(removal_marks.data()[index], 0U) << index;
  }
  std::expected<ParticlesTry, ParticlesFailure> third = BuildTry(test_particles.particles);
  ASSERT_TRUE(third.has_value());
  EXPECT_TRUE(CommitTry(test_particles.particles, std::move(*third), 1.0).has_value());
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(RejectTry, AfterRemove_KeepsTheParticle) {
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
  const std::array<std::size_t, 2> removed_indexes = {1, 4};
  ASSERT_TRUE(RemoveParticles(*second, 0, removed_indexes, RemoveReason::kThroughOutlet).has_value());
  RejectTry(test_particles.particles, std::move(*second));
  // The particles are the six as before, and the marks went with the try.
  EXPECT_EQ(test_particles.particles.particle_count(0), 6U);
  EXPECT_EQ(test_particles.particles.state_version(), 1U);
  const Buffer<std::uint8_t>& removal_marks = ToStorage(test_particles.particles).arrays[0].removal_marks;
  for (std::size_t index = 0; index < removal_marks.size(); ++index) {
    EXPECT_EQ(removal_marks.data()[index], 0U) << index;
  }
  // A new try finds the particle at its index, can remove it again, and still commits what it groups.
  std::expected<ParticlesTry, ParticlesFailure> third = BuildTry(test_particles.particles);
  ASSERT_TRUE(third.has_value());
  EXPECT_EQ(third->particle_count(0), 6U);
  const std::array<std::size_t, 1> again = {1};
  ASSERT_TRUE(RemoveParticles(*third, 0, again, RemoveReason::kLeftDomain).has_value());
  ASSERT_TRUE(GroupParticlesByBlock(*third, built->grid).has_value());
  EXPECT_TRUE(CommitTry(test_particles.particles, std::move(*third), 1.0).has_value());
  EXPECT_EQ(test_particles.particles.particle_count(0), 5U);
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

// The six on three blocks, committed at time 0.5 with the speed along x equal to the id. Grouped order: ids 2, 4, 6 in
// block 0, id 1 in block 1, ids 3, 5 in block 2, so the particles are 0..2 | 3 | 4..5.
struct GroupedSix {
  TestParticles test_particles;
  grid::TestGrid test_grid;
};

GroupedSix BuildGroupedSix() {
  TestParticles test_particles = BuildLiquidParticles();
  auto built = BuildThreeBlockGrid(kVersion, RunOn::kCpu);
  EXPECT_TRUE(built.has_value());
  const std::vector<TestParticle> six = BuildSixOnThreeBlocks();
  NewParticlesArrays arrays = BuildNewParticlesArrays(six);
  for (std::size_t particle = 0; particle < six.size(); ++particle) {
    arrays.velocity[particle] = {.x = static_cast<double>(particle + 1), .y = 0, .z = 0};
  }
  std::expected<ParticlesTry, ParticlesFailure> first = BuildTry(test_particles.particles);
  EXPECT_TRUE(first.has_value());
  EXPECT_TRUE(AddParticles(*first, 0, arrays.ToNewParticles(), AddReason::kFromSource).has_value());
  EXPECT_TRUE(GroupParticlesByBlock(*first, built->grid).has_value());
  EXPECT_TRUE(CommitTry(test_particles.particles, std::move(*first), 0.5).has_value());
  return {.test_particles = std::move(test_particles), .test_grid = std::move(*built)};
}

// The speed along x of each particle of the grouped six: its id.
constexpr std::array<double, 6> kGroupedSpeeds = {2, 4, 6, 1, 3, 5};

// The two ends of a run of particles: the blocks 0 | 1 | 2 hold the particles [0, 3) | [3, 4) | [4, 6).
constexpr std::array<std::size_t, 4> kBlockFirstParticle = {0, 3, 4, 6};

std::vector<double> CopySpeeds(std::span<const Vec3> velocities) {
  std::vector<double> speeds;
  for (const Vec3& velocity : velocities) {
    speeds.push_back(velocity.x);
  }
  return speeds;
}

// The newest speeds of the six read by a block at a time, which no mixture of buffers can confuse.
std::vector<double> ReadSpeedsByBlock(const ParticlesTry& particles_try) {
  std::vector<double> speeds;
  for (std::uint32_t block = 0; block < 3; ++block) {
    const std::expected<ParticleFields, ParticlesFailure> fields =
        BuildFieldsToRead(particles_try, 0, {.first_block = block, .block_count = 1});
    EXPECT_TRUE(fields.has_value());
    if (fields.has_value()) {
      const std::size_t block_particle_count = kBlockFirstParticle[block + 1] - kBlockFirstParticle[block];
      const std::vector<double> block_speeds = CopySpeeds(
          std::span<const Vec3>(fields->velocity.for_next_step + kBlockFirstParticle[block], block_particle_count)
      );
      speeds.insert(speeds.end(), block_speeds.begin(), block_speeds.end());
    }
  }
  return speeds;
}

// The addresses of both buffers of every array of the material, committed then try buffer, in a fixed order.
std::vector<const void*> BuildBufferAddresses(const MaterialStorage& arrays) {
  std::vector<const void*> addresses;
  const auto add = [&addresses]<BufferValue Value>(const ArrayPair<Value>& pair) {
    addresses.push_back(pair.committed.data());
    addresses.push_back(pair.for_try.data());
  };
  add(arrays.id);
  add(arrays.position);
  add(arrays.position_when_grouped);
  add(arrays.velocity_for_next_step);
  add(arrays.fitted_velocity_change);
  add(arrays.mass);
  add(arrays.rest_volume);
  add(arrays.volume_ratio);
  add(arrays.flags);
  add(arrays.size_level);
  add(arrays.merge_wait_passes);
  add(arrays.ingredient_fractions);
  add(arrays.springy_deformation);
  add(arrays.permanent_volume_change);
  add(arrays.plate_side);
  add(arrays.group_begin);
  add(arrays.cell_begin);
  return addresses;
}

constexpr std::size_t kVelocityAddressIndex = 6;  // The velocity_for_next_step pair is the fourth of the list.

// The speeds the committed velocities of the material show now.
std::vector<double> ReadCommittedSpeeds(const Particles& particles, const grid::StaggeredGrid& grid) {
  const std::expected<ParticleFields, ParticlesFailure> fields = BuildFieldsToRead(particles, 0, grid.all_blocks());
  EXPECT_TRUE(fields.has_value());
  return fields.has_value() ? CopySpeeds(std::span<const Vec3>(fields->velocity.for_next_step, fields->particle_count))
                            : std::vector<double>();
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(CommitTry, ChangedArraysOnly_NoCopy) {
  GroupedSix grouped = BuildGroupedSix();
  Particles& particles = grouped.test_particles.particles;
  const std::vector<const void*> before = BuildBufferAddresses(ToStorage(particles).arrays[0]);
  const std::uint64_t version_before = particles.state_version();
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(particles);
  ASSERT_TRUE(particles_try.has_value());
  const std::expected<ParticleFieldsToChange, ParticlesFailure> fields = BuildFieldsToChange(
      *particles_try,
      0,
      grouped.test_grid.grid.all_blocks(),
      ToFieldList({Field::kVelocityForNextStep})
  );
  ASSERT_TRUE(fields.has_value());
  EXPECT_EQ(fields->velocity.for_next_step.read, before[kVelocityAddressIndex]);
  EXPECT_EQ(fields->velocity.for_next_step.write, before[kVelocityAddressIndex + 1]);
  for (std::size_t particle = 0; particle < 6; ++particle) {
    fields->velocity.for_next_step.write[particle] = {
        .x = fields->velocity.for_next_step.read[particle].x + 100,
        .y = 0,
        .z = 0,
    };
  }
  ASSERT_TRUE(CommitTry(particles, std::move(*particles_try), 1.0).has_value());

  // Only the velocity swapped its buffers: no other array was copied, moved or given another buffer.
  std::vector<const void*> expected = before;
  std::swap(expected[kVelocityAddressIndex], expected[kVelocityAddressIndex + 1]);
  EXPECT_EQ(BuildBufferAddresses(ToStorage(particles).arrays[0]), expected);
  EXPECT_EQ(particles.state_version(), version_before + 1);
  EXPECT_EQ(particles.grouping_version(), 1U);
  EXPECT_EQ(particles.time(), 1.0);
  EXPECT_EQ(
      ReadCommittedSpeeds(particles, grouped.test_grid.grid),
      (std::vector<double>{102, 104, 106, 101, 103, 105})
  );
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(CommitTry, ArrayWrittenForSomeBlocks_IsPartlyWritten) {
  GroupedSix grouped = BuildGroupedSix();
  Particles& particles = grouped.test_particles.particles;
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(particles);
  ASSERT_TRUE(particles_try.has_value());
  const std::expected<ParticleFieldsToChange, ParticlesFailure> fields =
      BuildFieldsToChange(*particles_try, 0, {.first_block = 0, .block_count = 2}, ToFieldList({Field::kPosition}));
  ASSERT_TRUE(fields.has_value());
  EXPECT_EQ(fields->particle_count, 4U);
  for (std::size_t particle = 0; particle < 4; ++particle) {
    fields->position.write[particle] = fields->position.read[particle] + Vec3{.x = 1, .y = 0, .z = 0};
  }
  const std::expected<void, ParticlesFailure> committed = CommitTry(particles, std::move(*particles_try), 1.0);
  ASSERT_FALSE(committed.has_value());
  EXPECT_EQ(committed.error().error, ParticlesError::kArrayPartlyWritten);
  EXPECT_EQ(committed.error().material_index, 0U);
  EXPECT_EQ(committed.error().magnitude, 2.0);
  // The try is gone, and the committed values and versions are as before.
  EXPECT_EQ(particles.state_version(), 1U);
  EXPECT_EQ(particles.time(), 0.5);
  const std::expected<ParticleFields, ParticlesFailure> read =
      BuildFieldsToRead(particles, 0, grouped.test_grid.grid.all_blocks());
  ASSERT_TRUE(read.has_value());
  const std::vector<TestParticle> six = BuildSixOnThreeBlocks();
  EXPECT_EQ(read->position[0].x, six[read->id[0] - 1].position.x);
  EXPECT_TRUE(BuildTry(particles).has_value());
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(CommitTry, ChangeAfterGrouping_CommitsEveryArray) {
  GroupedSix grouped = BuildGroupedSix();
  Particles& particles = grouped.test_particles.particles;
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(particles);
  ASSERT_TRUE(particles_try.has_value());
  // A grouping writes every array for every block, so the change of one range of the velocity that follows it leaves
  // every array written everywhere.
  ASSERT_TRUE(GroupParticlesByBlock(*particles_try, grouped.test_grid.grid).has_value());
  const std::expected<ParticleFieldsToChange, ParticlesFailure> fields = BuildFieldsToChange(
      *particles_try,
      0,
      {.first_block = 1, .block_count = 1},
      ToFieldList({Field::kVelocityForNextStep})
  );
  ASSERT_TRUE(fields.has_value());
  EXPECT_EQ(fields->velocity.for_next_step.read, fields->velocity.for_next_step.write);
  fields->velocity.for_next_step.write[3] = {.x = 50, .y = 0, .z = 0};
  ASSERT_TRUE(CommitTry(particles, std::move(*particles_try), 1.0).has_value());
  EXPECT_EQ(ReadCommittedSpeeds(particles, grouped.test_grid.grid), (std::vector<double>{2, 4, 6, 50, 3, 5}));
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(CommitTry, PartlyWrittenAndWaiting_IsGroupingStaleFirst) {
  GroupedSix grouped = BuildGroupedSix();
  Particles& particles = grouped.test_particles.particles;
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(particles);
  ASSERT_TRUE(particles_try.has_value());
  ASSERT_TRUE(
      BuildFieldsToChange(*particles_try, 0, {.first_block = 0, .block_count = 1}, ToFieldList({Field::kPosition}))
          .has_value()
  );
  ApplyAddOfFirst(*particles_try, 1);
  const std::expected<void, ParticlesFailure> committed = CommitTry(particles, std::move(*particles_try), 1.0);
  ASSERT_FALSE(committed.has_value());
  EXPECT_EQ(committed.error().error, ParticlesError::kGroupingStale);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(CommitTry, AfterRejectOrCommit_ANewTryFindsNoWrittenMark) {
  GroupedSix grouped = BuildGroupedSix();
  Particles& particles = grouped.test_particles.particles;
  const MaterialStorage& arrays = ToStorage(particles).arrays[0];
  const auto count_marks = [&arrays] {
    std::size_t marks = 0;
    for (std::size_t block = 0; block < arrays.written_marks.size(); ++block) {
      marks += arrays.written_marks.data()[block].bits;
    }
    return marks;
  };
  EXPECT_EQ(count_marks(), 0U);
  {
    std::expected<ParticlesTry, ParticlesFailure> rejected = BuildTry(particles);
    ASSERT_TRUE(rejected.has_value());
    ASSERT_TRUE(BuildFieldsToChange(
                    *rejected,
                    0,
                    grouped.test_grid.grid.all_blocks(),
                    ToFieldList({Field::kVelocityForNextStep})
    )
                    .has_value());
    EXPECT_NE(count_marks(), 0U);
    RejectTry(particles, std::move(*rejected));
  }
  EXPECT_EQ(count_marks(), 0U);
  std::expected<ParticlesTry, ParticlesFailure> committed = BuildTry(particles);
  ASSERT_TRUE(committed.has_value());
  const std::expected<ParticleFieldsToChange, ParticlesFailure> fields = BuildFieldsToChange(
      *committed,
      0,
      grouped.test_grid.grid.all_blocks(),
      ToFieldList({Field::kVelocityForNextStep})
  );
  ASSERT_TRUE(fields.has_value());
  // No mark is left from the rejected try: the first change reads the committed buffer.
  EXPECT_EQ(
      fields->velocity.for_next_step.read,
      ToStorage(particles).arrays[0].velocity_for_next_step.committed.data()
  );
  ASSERT_TRUE(CommitTry(particles, std::move(*committed), 1.0).has_value());
  EXPECT_EQ(count_marks(), 0U);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(BuildFieldsToChange, FirstChange_ReadsCommittedAndWritesTheOtherBuffer) {
  GroupedSix grouped = BuildGroupedSix();
  Particles& particles = grouped.test_particles.particles;
  const MaterialStorage& arrays = ToStorage(particles).arrays[0];
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(particles);
  ASSERT_TRUE(particles_try.has_value());
  const std::expected<ParticleFieldsToChange, ParticlesFailure> fields = BuildFieldsToChange(
      *particles_try,
      0,
      {.first_block = 0, .block_count = 2},
      ToFieldList({Field::kPosition, Field::kVelocityForNextStep})
  );
  ASSERT_TRUE(fields.has_value());
  EXPECT_EQ(fields->cell_blocks.block_count, 2U);
  EXPECT_EQ(fields->run_on, RunOn::kCpu);
  EXPECT_EQ(fields->particle_count, 4U);
  EXPECT_EQ(fields->position.read, arrays.position.committed.data());
  EXPECT_EQ(fields->position.write, arrays.position.for_try.data());
  EXPECT_EQ(fields->velocity.for_next_step.read, arrays.velocity_for_next_step.committed.data());
  EXPECT_EQ(fields->velocity.for_next_step.write, arrays.velocity_for_next_step.for_try.data());
  // An array that was not named has no pointer.
  EXPECT_EQ(fields->flags.read, nullptr);
  EXPECT_EQ(fields->flags.write, nullptr);
  EXPECT_EQ(fields->velocity.for_this_step.write, nullptr);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(BuildFieldsToChange, SecondRangeOfSameArray_ReadsCommittedValues) {
  GroupedSix grouped = BuildGroupedSix();
  Particles& particles = grouped.test_particles.particles;
  const MaterialStorage& arrays = ToStorage(particles).arrays[0];
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(particles);
  ASSERT_TRUE(particles_try.has_value());
  const FieldList velocity = ToFieldList({Field::kVelocityForNextStep});
  // The model of the velocities along x: the committed speeds, nothing written.
  NewestValuesModel<double> model{
      .committed = std::vector<double>(kGroupedSpeeds.begin(), kGroupedSpeeds.end()),
      .in_try = std::vector<double>(6, 0.0),
      .is_written = std::vector<std::uint8_t>(6, 0),
  };

  // Blocks [0, 2) hold the particles 0..3: write 100 + particle.
  const std::expected<ParticleFieldsToChange, ParticlesFailure> first =
      BuildFieldsToChange(*particles_try, 0, {.first_block = 0, .block_count = 2}, velocity);
  ASSERT_TRUE(first.has_value());
  std::vector<double> first_values;
  for (std::size_t particle = 0; particle < 4; ++particle) {
    first_values.push_back(100.0 + static_cast<double>(particle));
    first->velocity.for_next_step.write[particle] = {.x = first_values.back(), .y = 0, .z = 0};
  }
  ApplyWrite(model, 0, std::span<const double>(first_values));

  // Blocks [1, 3) hold the particles 3..5. Block 1 was written; block 2 was not: its particles read the committed
  // values, which this call copies into the try buffer. The committed buffer is untouched.
  const std::expected<ParticleFieldsToChange, ParticlesFailure> second =
      BuildFieldsToChange(*particles_try, 0, {.first_block = 1, .block_count = 2}, velocity);
  ASSERT_TRUE(second.has_value());
  EXPECT_EQ(second->velocity.for_next_step.read, arrays.velocity_for_next_step.for_try.data());
  EXPECT_EQ(second->velocity.for_next_step.write, arrays.velocity_for_next_step.for_try.data());
  for (std::size_t particle = 3; particle < 6; ++particle) {
    EXPECT_EQ(second->velocity.for_next_step.read[particle].x, ComputeNewest(model, particle)) << particle;
  }
  EXPECT_EQ(second->velocity.for_next_step.read[3].x, 103.0);
  EXPECT_EQ(second->velocity.for_next_step.read[4].x, 3.0);
  EXPECT_EQ(second->velocity.for_next_step.read[5].x, 5.0);
  EXPECT_EQ(CopySpeeds(std::span<const Vec3>(arrays.velocity_for_next_step.committed.data(), 6)), model.committed);
  // The blocks 0 and 1 keep what the first call wrote, which the second did not copy over.
  EXPECT_EQ(
      CopySpeeds(std::span<const Vec3>(second->velocity.for_next_step.read, 3)),
      (std::vector<double>{100, 101, 102})
  );
  // Every block is now written, so a read of each block shows the model's newest values.
  const std::vector<double> newest_by_block = ReadSpeedsByBlock(*particles_try);
  for (std::size_t particle = 0; particle < 6; ++particle) {
    EXPECT_EQ(newest_by_block[particle], ComputeNewest(model, particle)) << particle;
  }
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(BuildFieldsToChange, SecondChange_ReadEqualsWrite) {
  GroupedSix grouped = BuildGroupedSix();
  Particles& particles = grouped.test_particles.particles;
  const MaterialStorage& arrays = ToStorage(particles).arrays[0];
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(particles);
  ASSERT_TRUE(particles_try.has_value());
  const FieldList velocity = ToFieldList({Field::kVelocityForNextStep});
  const grid::CellBlockRange blocks = grouped.test_grid.grid.all_blocks();
  const std::expected<ParticleFieldsToChange, ParticlesFailure> first =
      BuildFieldsToChange(*particles_try, 0, blocks, velocity);
  ASSERT_TRUE(first.has_value());
  EXPECT_NE(first->velocity.for_next_step.read, first->velocity.for_next_step.write);
  for (std::size_t particle = 0; particle < 6; ++particle) {
    first->velocity.for_next_step
        .write[particle] = {.x = first->velocity.for_next_step.read[particle].x + 10, .y = 0, .z = 0};
  }
  const std::expected<ParticleFieldsToChange, ParticlesFailure> second =
      BuildFieldsToChange(*particles_try, 0, blocks, velocity);
  ASSERT_TRUE(second.has_value());
  // The second change of the same range reads and writes the try buffer, so a stage that reads each particle before it
  // writes it gets the same bytes in place.
  EXPECT_EQ(second->velocity.for_next_step.read, second->velocity.for_next_step.write);
  EXPECT_EQ(second->velocity.for_next_step.write, arrays.velocity_for_next_step.for_try.data());
  for (std::size_t particle = 0; particle < 6; ++particle) {
    const Vec3 velocity_read = second->velocity.for_next_step.read[particle];
    second->velocity.for_next_step.write[particle] = {.x = velocity_read.x + 10, .y = 0, .z = 0};
  }
  ASSERT_TRUE(CommitTry(particles, std::move(*particles_try), 1.0).has_value());
  EXPECT_EQ(ReadCommittedSpeeds(particles, grouped.test_grid.grid), (std::vector<double>{22, 24, 26, 21, 23, 25}));
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(BuildFieldsToChange, MassOrUncarriedArray_IsWrongFields) {
  GroupedSix grouped = BuildGroupedSix();
  Particles& particles = grouped.test_particles.particles;
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(particles);
  ASSERT_TRUE(particles_try.has_value());
  const grid::CellBlockRange blocks = grouped.test_grid.grid.all_blocks();
  // Each of these fails, with the value of the first offending field as magnitude.
  const std::array<std::pair<FieldList, double>, 6> wrong = {
      {
          {ToFieldList({Field::kMass}), 512},
          {ToFieldList({Field::kMergeWaitPasses}), 1024},
          {ToFieldList({Field::kSpringyDeformation}), 64},  // A liquid carries none.
          {ToFieldList({Field::kPlateSide}), 256},
          {ToFieldList({Field::kPermanentVolumeChange, Field::kFlags}), 128},
          {FieldList{.bits = 2048}, 2048},  // No Field has this bit.
      },
  };
  for (const auto& [fields, offending_value] : wrong) {
    const std::expected<ParticleFieldsToChange, ParticlesFailure> built =
        BuildFieldsToChange(*particles_try, 0, blocks, fields);
    ASSERT_FALSE(built.has_value()) << fields.bits;
    EXPECT_EQ(built.error().error, ParticlesError::kWrongFields) << fields.bits;
    EXPECT_EQ(built.error().material_index, 0U) << fields.bits;
    EXPECT_EQ(built.error().magnitude, offending_value) << fields.bits;
  }
  // A list that names a good array and a bad one marks nothing: no array is partly written.
  EXPECT_FALSE(
      BuildFieldsToChange(*particles_try, 0, blocks, ToFieldList({Field::kPosition, Field::kMass})).has_value()
  );
  EXPECT_TRUE(CommitTry(particles, std::move(*particles_try), 1.0).has_value());
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(BuildFieldsToChange, ThisStepVelocity_ReadIsNullUntilWritten) {
  GroupedSix grouped = BuildGroupedSix();
  Particles& particles = grouped.test_particles.particles;
  const MaterialStorage& arrays = ToStorage(particles).arrays[0];
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(particles);
  ASSERT_TRUE(particles_try.has_value());
  const FieldList this_step = ToFieldList({Field::kVelocityForThisStep});
  const std::expected<ParticleFields, ParticlesFailure> before =
      BuildFieldsToRead(*particles_try, 0, grouped.test_grid.grid.all_blocks());
  ASSERT_TRUE(before.has_value());
  EXPECT_EQ(before->velocity.for_this_step, nullptr);

  const std::expected<ParticleFieldsToChange, ParticlesFailure> first =
      BuildFieldsToChange(*particles_try, 0, {.first_block = 0, .block_count = 1}, this_step);
  ASSERT_TRUE(first.has_value());
  EXPECT_EQ(first->velocity.for_this_step.read, nullptr);
  EXPECT_EQ(first->velocity.for_this_step.write, arrays.velocity_for_this_step.data());
  const std::expected<ParticleFieldsToChange, ParticlesFailure> again =
      BuildFieldsToChange(*particles_try, 0, {.first_block = 0, .block_count = 1}, this_step);
  ASSERT_TRUE(again.has_value());
  EXPECT_EQ(again->velocity.for_this_step.read, arrays.velocity_for_this_step.data());
  EXPECT_EQ(again->velocity.for_this_step.write, arrays.velocity_for_this_step.data());
  // Blocks 0 and 1: block 1 was not written, and there are no committed values to copy, so the read is null.
  const std::expected<ParticleFieldsToChange, ParticlesFailure> wider =
      BuildFieldsToChange(*particles_try, 0, {.first_block = 0, .block_count = 2}, this_step);
  ASSERT_TRUE(wider.has_value());
  EXPECT_EQ(wider->velocity.for_this_step.read, nullptr);
  // A read of the try agrees: the pointer shows only for a range that was written in every block.
  const auto read_of = [&particles_try](std::uint32_t first_block, std::uint32_t block_count) {
    return BuildFieldsToRead(*particles_try, 0, {.first_block = first_block, .block_count = block_count});
  };
  ASSERT_TRUE(read_of(0, 2).has_value());
  EXPECT_EQ(read_of(0, 2)->velocity.for_this_step, arrays.velocity_for_this_step.data());
  EXPECT_EQ(read_of(0, 3)->velocity.for_this_step, nullptr);
  EXPECT_EQ(read_of(2, 1)->velocity.for_this_step, nullptr);
  // It is never committed, so a try that wrote it for some blocks only still commits, and the next try finds none.
  ASSERT_TRUE(CommitTry(particles, std::move(*particles_try), 1.0).has_value());
  std::expected<ParticlesTry, ParticlesFailure> next = BuildTry(particles);
  ASSERT_TRUE(next.has_value());
  EXPECT_EQ(BuildFieldsToRead(*next, 0, grouped.test_grid.grid.all_blocks())->velocity.for_this_step, nullptr);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(BuildFieldsToChange, GroupingAfterWritingThisStepVelocity_DropsItsValues) {
  GroupedSix grouped = BuildGroupedSix();
  Particles& particles = grouped.test_particles.particles;
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(particles);
  ASSERT_TRUE(particles_try.has_value());
  const FieldList this_step = ToFieldList({Field::kVelocityForThisStep});
  const grid::CellBlockRange all_blocks = grouped.test_grid.grid.all_blocks();
  ASSERT_TRUE(BuildFieldsToChange(*particles_try, 0, all_blocks, this_step).has_value());
  const std::expected<ParticleFields, ParticlesFailure> written = BuildFieldsToRead(*particles_try, 0, all_blocks);
  ASSERT_TRUE(written.has_value());
  EXPECT_NE(written->velocity.for_this_step, nullptr);
  // The values were made for the order the grouping replaces, so no block counts as written for it afterwards.
  ASSERT_TRUE(GroupParticlesByBlock(*particles_try, grouped.test_grid.grid).has_value());
  EXPECT_EQ(BuildFieldsToRead(*particles_try, 0, all_blocks)->velocity.for_this_step, nullptr);
  const std::expected<ParticleFieldsToChange, ParticlesFailure> again =
      BuildFieldsToChange(*particles_try, 0, all_blocks, this_step);
  ASSERT_TRUE(again.has_value());
  EXPECT_EQ(again->velocity.for_this_step.read, nullptr);
  EXPECT_TRUE(CommitTry(particles, std::move(*particles_try), 1.0).has_value());
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(BuildFieldsToChange, SecondRange_CopiesOnlyTheUnwrittenBlocksOfTheRange) {
  GroupedSix grouped = BuildGroupedSix();
  Particles& particles = grouped.test_particles.particles;
  MaterialStorage& arrays = ToStorage(particles).arrays[0];
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(particles);
  ASSERT_TRUE(particles_try.has_value());
  const FieldList position = ToFieldList({Field::kPosition});
  ASSERT_TRUE(BuildFieldsToChange(*particles_try, 0, {.first_block = 0, .block_count = 1}, position).has_value());
  // Block 1 holds particle 3 and block 2 the particles 4 and 5. The try buffer of the whole array holds a value that
  // no committed position has, so a copy that went past the range would show.
  const Vec3 sentinel{.x = -77, .y = -77, .z = -77};
  for (std::size_t particle = 3; particle < 6; ++particle) {
    arrays.position.for_try.data()[particle] = sentinel;
  }
  // Blocks [0, 2) are written for block 0 only, so the copy covers block 1 and no more.
  const std::expected<ParticleFieldsToChange, ParticlesFailure> second =
      BuildFieldsToChange(*particles_try, 0, {.first_block = 0, .block_count = 2}, position);
  ASSERT_TRUE(second.has_value());
  const Vec3 copied = arrays.position.for_try.data()[3];
  const Vec3 committed = arrays.position.committed.data()[3];
  EXPECT_EQ(copied.x, committed.x);
  EXPECT_EQ(copied.y, committed.y);
  EXPECT_EQ(copied.z, committed.z);
  for (std::size_t particle = 4; particle < 6; ++particle) {
    const Vec3 kept = arrays.position.for_try.data()[particle];
    EXPECT_EQ(kept.x, sentinel.x) << particle;
    EXPECT_EQ(kept.y, sentinel.y) << particle;
    EXPECT_EQ(kept.z, sentinel.z) << particle;
  }
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(CommitTry, ChangedArrayNotWrittenForAnEmptyBlock_IsPartlyWritten) {
  TestParticles test_particles = BuildLiquidParticles();
  Particles& particles = test_particles.particles;
  const auto built = BuildThreeBlockGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built.has_value());
  {
    // The first two of the six are in blocks 1 and 0, so block 2 holds no particle.
    std::expected<ParticlesTry, ParticlesFailure> first = BuildTry(particles);
    ASSERT_TRUE(first.has_value());
    ApplyAddOfFirst(*first, 2);
    ASSERT_TRUE(GroupParticlesByBlock(*first, built->grid).has_value());
    ASSERT_TRUE(CommitTry(particles, std::move(*first), 0.5).has_value());
  }
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(particles);
  ASSERT_TRUE(particles_try.has_value());
  const std::expected<ParticleFieldsToChange, ParticlesFailure> fields =
      BuildFieldsToChange(*particles_try, 0, {.first_block = 0, .block_count = 2}, ToFieldList({Field::kPosition}));
  ASSERT_TRUE(fields.has_value());
  ASSERT_EQ(fields->particle_count, 2U);
  for (std::size_t particle = 0; particle < 2; ++particle) {
    fields->position.write[particle] = fields->position.read[particle];
  }
  // Every particle was written, but a block counts as written only when a range that holds it was.
  const std::expected<void, ParticlesFailure> committed = CommitTry(particles, std::move(*particles_try), 1.0);
  ASSERT_FALSE(committed.has_value());
  EXPECT_EQ(committed.error().error, ParticlesError::kArrayPartlyWritten);
  EXPECT_EQ(committed.error().magnitude, 2.0);
}

TEST(BuildFieldsToChange, EmptyRange_IsBadInput) {
  GroupedSix grouped = BuildGroupedSix();
  Particles& particles = grouped.test_particles.particles;
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(particles);
  ASSERT_TRUE(particles_try.has_value());
  const FieldList position = ToFieldList({Field::kPosition});
  EXPECT_EQ(
      BuildFieldsToChange(*particles_try, 0, {.first_block = 1, .block_count = 0}, position).error().error,
      ParticlesError::kBadInput
  );
  EXPECT_EQ(
      BuildFieldsToChange(*particles_try, 0, {.first_block = 2, .block_count = 2}, position).error().error,
      ParticlesError::kBadInput
  );
  EXPECT_EQ(
      BuildFieldsToChange(*particles_try, 1, {.first_block = 0, .block_count = 3}, position).error().error,
      ParticlesError::kBadInput
  );
  // A failed call marks nothing.
  EXPECT_TRUE(CommitTry(particles, std::move(*particles_try), 1.0).has_value());
}

TEST(BuildFieldsToChange, EmptyRangeOfAGroupingWithNoBlock_GivesNoParticles) {
  TestParticles test_particles = BuildLiquidParticles();
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(test_particles.particles);
  ASSERT_TRUE(particles_try.has_value());
  const std::expected<ParticleFieldsToChange, ParticlesFailure> fields =
      BuildFieldsToChange(*particles_try, 0, {.first_block = 0, .block_count = 0}, ToFieldList({Field::kPosition}));
  ASSERT_TRUE(fields.has_value());
  EXPECT_EQ(fields->particle_count, 0U);
  EXPECT_TRUE(CommitTry(test_particles.particles, std::move(*particles_try), 1.0).has_value());
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(BuildFieldsToRead, ArrayWrittenForSomeBlocksOfTheRange_ShowsTheNewestValueOfEachBlock) {
  GroupedSix grouped = BuildGroupedSix();
  Particles& particles = grouped.test_particles.particles;
  const MaterialStorage& arrays = ToStorage(particles).arrays[0];
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(particles);
  ASSERT_TRUE(particles_try.has_value());
  const std::vector<Vec3> committed_positions(arrays.position.committed.data(), arrays.position.committed.data() + 6);
  const std::expected<ParticleFieldsToChange, ParticlesFailure> fields =
      BuildFieldsToChange(*particles_try, 0, {.first_block = 0, .block_count = 2}, ToFieldList({Field::kPosition}));
  ASSERT_TRUE(fields.has_value());
  for (std::size_t particle = 0; particle < 4; ++particle) {
    fields->position.write[particle] = committed_positions[particle] + Vec3{.x = 1, .y = 0, .z = 0};
  }
  const auto read_of = [&particles_try](std::uint32_t first_block, std::uint32_t block_count) {
    return BuildFieldsToRead(*particles_try, 0, {.first_block = first_block, .block_count = block_count});
  };
  // Written blocks show the try buffer and unwritten ones the committed buffer.
  EXPECT_EQ(read_of(0, 2)->position, arrays.position.for_try.data());
  EXPECT_EQ(read_of(2, 1)->position, arrays.position.committed.data());
  // A range of blocks 1 and 2 holds a written block and an unwritten one. The unwritten block's committed values are
  // copied into the try buffer first, so the try buffer shows the newest value of each block. Blocks 1 and 2 hold the
  // particles 3 to 5.
  const std::expected<ParticleFields, ParticlesFailure> mixed = read_of(1, 2);
  ASSERT_TRUE(mixed.has_value());
  EXPECT_EQ(mixed->position, arrays.position.for_try.data());
  EXPECT_EQ(mixed->position[3].x, committed_positions[3].x + 1);
  EXPECT_EQ(mixed->position[4].x, committed_positions[4].x);
  EXPECT_EQ(mixed->position[5].x, committed_positions[5].x);
  // The read changed no committed value and set no mark: the commit still finds block 2 unwritten.
  EXPECT_EQ(arrays.position.committed.data()[5].x, committed_positions[5].x);
  const std::expected<ParticleFields, ParticlesFailure> wide = read_of(0, 3);
  ASSERT_TRUE(wide.has_value());
  EXPECT_EQ(wide->position[0].x, committed_positions[0].x + 1);
  EXPECT_EQ(wide->position[3].x, committed_positions[3].x + 1);
  EXPECT_EQ(wide->position[5].x, committed_positions[5].x);
  // An array the try did not change is not affected.
  EXPECT_EQ(read_of(2, 1)->velocity.for_next_step, arrays.velocity_for_next_step.committed.data());
  const std::expected<void, ParticlesFailure> committed = CommitTry(particles, std::move(*particles_try), 1.0);
  ASSERT_FALSE(committed.has_value());
  EXPECT_EQ(committed.error().error, ParticlesError::kArrayPartlyWritten);
  EXPECT_EQ(committed.error().magnitude, 2.0);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(CommitTry, MixedReadThenLastBlockWritten_Commits) {
  GroupedSix grouped = BuildGroupedSix();
  Particles& particles = grouped.test_particles.particles;
  const MaterialStorage& arrays = ToStorage(particles).arrays[0];
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(particles);
  ASSERT_TRUE(particles_try.has_value());
  const std::vector<Vec3> committed_positions(arrays.position.committed.data(), arrays.position.committed.data() + 6);
  const FieldList position = ToFieldList({Field::kPosition});
  const std::expected<ParticleFieldsToChange, ParticlesFailure> first_blocks =
      BuildFieldsToChange(*particles_try, 0, {.first_block = 0, .block_count = 2}, position);
  ASSERT_TRUE(first_blocks.has_value());
  for (std::size_t particle = 0; particle < 4; ++particle) {
    first_blocks->position.write[particle] = committed_positions[particle] + Vec3{.x = 1, .y = 0, .z = 0};
  }
  // A read of blocks 1 and 2 copies the committed values of block 2 into the try buffer and marks nothing.
  const std::expected<ParticleFields, ParticlesFailure> mixed =
      BuildFieldsToRead(*particles_try, 0, {.first_block = 1, .block_count = 2});
  ASSERT_TRUE(mixed.has_value());
  EXPECT_EQ(mixed->position[4].x, committed_positions[4].x);
  // Block 2 is still unwritten, so its change reads the committed buffer and writes the try buffer.
  const std::expected<ParticleFieldsToChange, ParticlesFailure> last_block =
      BuildFieldsToChange(*particles_try, 0, {.first_block = 2, .block_count = 1}, position);
  ASSERT_TRUE(last_block.has_value());
  EXPECT_EQ(last_block->position.read, arrays.position.committed.data());
  EXPECT_EQ(last_block->position.write, arrays.position.for_try.data());
  for (std::size_t particle = 4; particle < 6; ++particle) {
    last_block->position.write[particle] = last_block->position.read[particle] + Vec3{.x = 2, .y = 0, .z = 0};
  }
  ASSERT_TRUE(CommitTry(particles, std::move(*particles_try), 1.0).has_value());
  const std::expected<ParticleFields, ParticlesFailure> read =
      BuildFieldsToRead(particles, 0, grouped.test_grid.grid.all_blocks());
  ASSERT_TRUE(read.has_value());
  for (std::size_t particle = 0; particle < 6; ++particle) {
    const double added_x = particle < 4 ? 1 : 2;
    EXPECT_EQ(read->position[particle].x, committed_positions[particle].x + added_x) << particle;
    EXPECT_EQ(read->position[particle].y, committed_positions[particle].y) << particle;
  }
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(CommitTry, ReadOfOneArrayThenChangeOfAnother_CommitsOnlyTheChangedOne) {
  GroupedSix grouped = BuildGroupedSix();
  Particles& particles = grouped.test_particles.particles;
  const MaterialStorage& arrays = ToStorage(particles).arrays[0];
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(particles);
  ASSERT_TRUE(particles_try.has_value());
  const std::vector<Vec3> committed_positions(arrays.position.committed.data(), arrays.position.committed.data() + 6);
  const void* const committed_position_buffer = arrays.position.committed.data();
  const std::expected<ParticleFields, ParticlesFailure> position_read =
      BuildFieldsToRead(*particles_try, 0, grouped.test_grid.grid.all_blocks());
  ASSERT_TRUE(position_read.has_value());
  EXPECT_EQ(position_read->position, arrays.position.committed.data());
  const std::expected<ParticleFieldsToChange, ParticlesFailure> fields = BuildFieldsToChange(
      *particles_try,
      0,
      grouped.test_grid.grid.all_blocks(),
      ToFieldList({Field::kVelocityForNextStep})
  );
  ASSERT_TRUE(fields.has_value());
  for (std::size_t particle = 0; particle < 6; ++particle) {
    fields->velocity.for_next_step.write[particle] = {
        .x = fields->velocity.for_next_step.read[particle].x + 10,
        .y = 0,
        .z = 0,
    };
  }
  ASSERT_TRUE(CommitTry(particles, std::move(*particles_try), 1.0).has_value());
  // The position was read and not changed, so it keeps its buffer and its values.
  EXPECT_EQ(arrays.position.committed.data(), committed_position_buffer);
  for (std::size_t particle = 0; particle < 6; ++particle) {
    EXPECT_EQ(arrays.position.committed.data()[particle].x, committed_positions[particle].x) << particle;
  }
  EXPECT_EQ(ReadCommittedSpeeds(particles, grouped.test_grid.grid), (std::vector<double>{12, 14, 16, 11, 13, 15}));
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(BuildFieldsToRead, WrittenMarksOfNoSize_IsInternalFault) {
  GroupedSix grouped = BuildGroupedSix();
  Particles& particles = grouped.test_particles.particles;
  MaterialStorage& arrays = ToStorage(particles).arrays[0];
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(particles);
  ASSERT_TRUE(particles_try.has_value());
  ASSERT_TRUE(
      BuildFieldsToChange(*particles_try, 0, {.first_block = 0, .block_count = 1}, ToFieldList({Field::kPosition}))
          .has_value()
  );
  // The marks have one entry for each block, so a buffer of no size is made by hand. The fill reads them and fails.
  arrays.written_marks = Buffer<FieldList>();
  const std::expected<ParticleFields, ParticlesFailure> read =
      BuildFieldsToRead(*particles_try, 0, {.first_block = 0, .block_count = 3});
  ASSERT_FALSE(read.has_value());
  EXPECT_EQ(read.error().error, ParticlesError::kInternalFault);
  EXPECT_EQ(read.error().material_index, 0U);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(BuildMergeWaitPassesToChange, LikeAnyArray_SetsItsMark) {
  GroupedSix grouped = BuildGroupedSix();
  Particles& particles = grouped.test_particles.particles;
  const MaterialStorage& arrays = ToStorage(particles).arrays[0];
  {
    std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(particles);
    ASSERT_TRUE(particles_try.has_value());
    const std::expected<ArrayToChange<std::uint8_t>, ParticlesFailure> passes =
        BuildMergeWaitPassesToChange(*particles_try, 0, {.first_block = 0, .block_count = 1});
    ASSERT_TRUE(passes.has_value());
    EXPECT_EQ(passes->read, arrays.merge_wait_passes.committed.data());
    EXPECT_EQ(passes->write, arrays.merge_wait_passes.for_try.data());
    for (std::size_t particle = 0; particle < 3; ++particle) {
      passes->write[particle] = 7;
    }
    // Only block 0 was written.
    const std::expected<void, ParticlesFailure> committed = CommitTry(particles, std::move(*particles_try), 1.0);
    ASSERT_FALSE(committed.has_value());
    EXPECT_EQ(committed.error().error, ParticlesError::kArrayPartlyWritten);
    EXPECT_EQ(committed.error().magnitude, 1.0);
  }
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(particles);
  ASSERT_TRUE(particles_try.has_value());
  const std::expected<ArrayToChange<std::uint8_t>, ParticlesFailure> passes =
      BuildMergeWaitPassesToChange(*particles_try, 0, grouped.test_grid.grid.all_blocks());
  ASSERT_TRUE(passes.has_value());
  for (std::size_t particle = 0; particle < 6; ++particle) {
    passes->write[particle] = static_cast<std::uint8_t>(10 + particle);
  }
  ASSERT_TRUE(CommitTry(particles, std::move(*particles_try), 2.0).has_value());
  const std::expected<ParticleFields, ParticlesFailure> read =
      BuildFieldsToRead(particles, 0, grouped.test_grid.grid.all_blocks());
  ASSERT_TRUE(read.has_value());
  EXPECT_EQ(read->merge_wait_passes[5], 15U);
}

TEST(BuildMergeWaitPassesToChange, MaterialThatKeepsItsCount_IsWrongFields) {
  const MaterialParticlesSettings keeps_its_count = {
      .material_id = 1,
      .count_rule = CountRule::kKeepsItsCount,
      .max_particle_count = kMaxParticleCount,
  };
  const std::array<MaterialParticlesSettings, 1> materials = {keeps_its_count};
  std::expected<TestParticles, ParticlesFailure> built =
      BuildTestParticles(materials, kMaxAddedPerTry, kTestGridCellBlocks);
  ASSERT_TRUE(built.has_value());
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(built->particles);
  ASSERT_TRUE(particles_try.has_value());
  const std::expected<ArrayToChange<std::uint8_t>, ParticlesFailure> passes =
      BuildMergeWaitPassesToChange(*particles_try, 0, {.first_block = 0, .block_count = 0});
  ASSERT_FALSE(passes.has_value());
  EXPECT_EQ(passes.error().error, ParticlesError::kWrongFields);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(CheckParticles, OnTry_SeesNewestValues) {
  GroupedSix grouped = BuildGroupedSix();
  const grid::CellBlockRange all_blocks = grouped.test_grid.grid.all_blocks();
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(grouped.test_particles.particles);
  ASSERT_TRUE(particles_try.has_value());
  // A stage writes block 2 only (the particles 4 and 5, the ids 3 and 5) and puts a NaN in the velocity of the last.
  const std::expected<ParticleFieldsToChange, ParticlesFailure> to_change = BuildFieldsToChange(
      *particles_try,
      0,
      {.first_block = 2, .block_count = 1},
      ToFieldList({Field::kVelocityForNextStep})
  );
  ASSERT_TRUE(to_change.has_value());
  const ArrayToChange<Vec3>& velocity = to_change->velocity.for_next_step;
  for (const std::size_t particle : {std::size_t{4}, std::size_t{5}}) {
    velocity.write[particle] = velocity.read[particle];
  }
  velocity.write[5].y = std::nan("");

  EXPECT_TRUE(CheckParticles(grouped.test_particles.particles, all_blocks).has_value());
  EXPECT_TRUE(CheckParticles(*particles_try, {.first_block = 0, .block_count = 2}).has_value());
  const std::expected<void, ParticlesFailure> on_try = CheckParticles(*particles_try, all_blocks);
  ASSERT_FALSE(on_try.has_value());
  EXPECT_EQ(on_try.error().error, ParticlesError::kBadInput);
  EXPECT_EQ(on_try.error().material_index, 0U);
  EXPECT_EQ(on_try.error().particle_id, 5U);
  EXPECT_TRUE(std::isnan(on_try.error().magnitude));
  EXPECT_TRUE(CheckParticles(grouped.test_particles.particles, all_blocks).has_value());
}

TEST(CheckParticles, OnTryWithABadRange_IsBadInput) {
  GroupedSix grouped = BuildGroupedSix();
  const std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(grouped.test_particles.particles);
  ASSERT_TRUE(particles_try.has_value());
  const std::expected<void, ParticlesFailure> result =
      CheckParticles(*particles_try, {.first_block = 1, .block_count = 3});
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().error, ParticlesError::kBadInput);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(RunTestStep, TwoSteps_FallWithGravityWhetherOrNotTheyRegroup) {
  // 0.01 m: every step moves a particle more than that along z, so the second step regroups. 1 m: it never does.
  for (const double limit : {1.0, 0.01}) {
    GroupedSix grouped = BuildGroupedSix();
    Particles& particles = grouped.test_particles.particles;
    const std::vector<TestParticle> six = BuildSixOnThreeBlocks();
    const double step_duration = 0.0625;
    for (int step = 0; step < 2; ++step) {
      const std::expected<void, ParticlesFailure> ran =
          RunTestStep(particles, grouped.test_grid.grid, {.max_move_since_grouped = limit}, step_duration);
      ASSERT_TRUE(ran.has_value()) << limit << " " << step;
    }
    EXPECT_EQ(particles.time(), 0.5 + (2 * step_duration)) << limit;
    EXPECT_EQ(particles.state_version(), 3U) << limit;
    // The grouping of BuildGroupedSix is version 1; only the small limit makes the second step regroup.
    const std::uint64_t expected_grouping_version = limit < 0.1 ? 2U : 1U;
    EXPECT_EQ(particles.grouping_version(), expected_grouping_version) << limit;
    const std::expected<ParticleFields, ParticlesFailure> fields =
        BuildFieldsToRead(particles, 0, grouped.test_grid.grid.all_blocks());
    ASSERT_TRUE(fields.has_value());
    ASSERT_EQ(fields->particle_count, 6U);
    const double speed_after_one = kTestGravity * step_duration;
    const double speed_after_two = 2 * speed_after_one;
    for (std::size_t particle = 0; particle < 6; ++particle) {
      const std::uint64_t id = fields->id[particle];
      const Vec3 start = six[id - 1].position;
      EXPECT_EQ(fields->velocity.for_next_step[particle].z, speed_after_two) << limit << " " << id;
      EXPECT_EQ(fields->velocity.for_next_step[particle].x, static_cast<double>(id)) << limit << " " << id;
      EXPECT_NEAR(
          fields->position[particle].z,
          start.z + (speed_after_one * step_duration) + (speed_after_two * step_duration),
          1e-15
      ) << limit
        << " " << id;
      EXPECT_NEAR(fields->position[particle].x, start.x + (2 * static_cast<double>(id) * step_duration), 1e-15)
          << limit << " " << id;
    }
  }
}

// A try that added, removed, split, merged, grouped and changed every field of a material is rejected: the committed
// particles, the next id and the versions are as before BuildTry, and the next try starts from them.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(RejectTry, AfterEveryKindOfChange_ChangesNothing) {
  const auto centre_split = BuildCentreSplitGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(centre_split.has_value());
  const grid::StaggeredGrid& grid = centre_split->grid;
  const std::array<MaterialParticlesSettings, 1> materials = {BuildSixMaterials()[0]};
  std::expected<TestParticles, ParticlesFailure> built =
      BuildTestParticles(materials, kMaxAddedPerTry, kTestGridCellBlocks);
  ASSERT_TRUE(built.has_value());
  Particles& particles = built->particles;
  // Committed: the split parent (too large in its cell, id 1), eight particles of size level 2 around {3.25,...} in one
  // cell of size level 1 (ids 2 to 9, which merge), and one more (id 10) that the try removes.
  std::vector<TestParticle> committed = BuildSplitParent();
  for (unsigned index = 0; index < 8U; ++index) {
    committed.push_back({
        .position =
            {
                .x = 3.25 + ((index & 1U) != 0 ? 0.0625 : -0.0625),
                .y = 3.25 + ((index & 2U) != 0 ? 0.0625 : -0.0625),
                .z = 3.25 + ((index & 4U) != 0 ? 0.0625 : -0.0625),
            },
        .size_level = ParticleSizeLevel{2},
        .mass = 0.125,
        .rest_volume = 0.015625,
        .volume_ratio = 1,
        .velocity = {.x = 0.5, .y = 0, .z = 0},
        .flags = kCarriesFittedChange,
    });
  }
  committed.push_back({
      .position = {.x = 0.5, .y = 0.5, .z = 0.5},
      .size_level = ParticleSizeLevel{0},
      .mass = 2,
      .rest_volume = 1,
      .volume_ratio = 1,
      .flags = kCarriesFittedChange,
  });
  {
    std::expected<ParticlesTry, ParticlesFailure> first = BuildTry(particles);
    ASSERT_TRUE(first.has_value());
    const NewParticlesArrays arrays = BuildNewParticlesArrays(committed);
    ASSERT_TRUE(AddParticles(*first, 0, arrays.ToNewParticles(), AddReason::kFromSource).has_value());
    ASSERT_TRUE(GroupParticlesByBlock(*first, grid).has_value());
    ASSERT_TRUE(CommitTry(particles, std::move(*first), 0.5).has_value());
  }
  const std::expected<ParticlesSnapshot, ParticlesFailure> before = ReadSnapshot(particles, SnapshotFields{});
  ASSERT_TRUE(before.has_value());

  {
    std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(particles);
    ASSERT_TRUE(particles_try.has_value());
    // Add one particle and remove the one of id 10; the grouping brings in the first and drops the second.
    const NewParticlesArrays added = BuildNewParticlesArrays(std::span<const TestParticle>(committed).last(1));
    ASSERT_TRUE(AddParticles(*particles_try, 0, added.ToNewParticles(), AddReason::kFromSource).has_value());
    const std::expected<ParticleFields, ParticlesFailure> grouped_fields =
        BuildFieldsToRead(*particles_try, 0, grid.all_blocks());
    ASSERT_TRUE(grouped_fields.has_value());
    // The particle of id 10 is where the committed grouping put it.
    const std::uint64_t* const removed_id =
        std::find(grouped_fields->id, grouped_fields->id + grouped_fields->particle_count, std::uint64_t{10});
    const std::array<std::size_t, 1> removed = {static_cast<std::size_t>(removed_id - grouped_fields->id)};
    ASSERT_TRUE(RemoveParticles(*particles_try, 0, removed, RemoveReason::kLeftDomain).has_value());
    ASSERT_TRUE(GroupParticlesByBlock(*particles_try, grid).has_value());
    // The count rule splits the parent and merges the eight.
    const std::expected<AdjustParticleCountResult, ParticlesFailure> adjusted =
        AdjustParticleCount(*particles_try, grid, grid.all_blocks());
    ASSERT_TRUE(adjusted.has_value());
    EXPECT_EQ(adjusted->split_count, 1U);
    EXPECT_EQ(adjusted->merged_group_count, 1U);
    ASSERT_TRUE(GroupParticlesByBlock(*particles_try, grid).has_value());
    // Every array a stage may change.
    const std::expected<ParticleFieldsToChange, ParticlesFailure> to_change = BuildFieldsToChange(
        *particles_try,
        0,
        grid.all_blocks(),
        ToFieldList({
            Field::kPosition,
            Field::kVelocityForNextStep,
            Field::kVelocityForThisStep,
            Field::kFittedVelocityChange,
            Field::kVolumeRatio,
            Field::kFlags,
        })
    );
    ASSERT_TRUE(to_change.has_value());
    for (std::size_t index = 0; index < to_change->particle_count; ++index) {
      to_change->position.write[index] = {.x = 1, .y = 2, .z = 3};
      to_change->velocity.for_next_step.write[index] = {.x = 4, .y = 5, .z = 6};
      to_change->velocity.for_this_step.write[index] = {.x = 7, .y = 8, .z = 9};
      to_change->fitted_velocity_change.write[index] = Mat3{};
      to_change->volume_ratio.write[index] = 0.25;
      to_change->flags.write[index] = kHasOwnMotion;
    }
    EXPECT_GT(particles_try->particle_count(0), 0U);
    RejectTry(particles, std::move(*particles_try));
  }
  const std::expected<ParticlesSnapshot, ParticlesFailure> after = ReadSnapshot(particles, SnapshotFields{});
  ASSERT_TRUE(after.has_value());
  EXPECT_EQ(FindFirstSnapshotDifference(*before, *after), std::string{});
  EXPECT_EQ(after->next_particle_id, before->next_particle_id);
  EXPECT_EQ(after->state_version, before->state_version);
  // The next try starts from the committed ids.
  std::expected<ParticlesTry, ParticlesFailure> next = BuildTry(particles);
  ASSERT_TRUE(next.has_value());
  EXPECT_EQ(ParticlesTryAccess::State(*next).next_particle_id, before->next_particle_id);
}

}  // namespace
}  // namespace fluidity::particles
