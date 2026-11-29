#include "fluidity/particles/remove_particles.h"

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
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_ids.h"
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

constexpr grid::GridVersion kVersion{.value = 1};
constexpr std::size_t kMaxAddedPerTry = 10;
constexpr std::size_t kSixCount = 6;

// The six on three blocks, with values that name their id: particle i has id i + 1, mass id kg, rest volume id / 4 m3,
// volume ratio 0.5 and velocity {id, -id, 2 id} m/s. Small integers and quarters, so every sum below is exact.
NewParticlesArrays BuildArraysOfSix() {
  const std::vector<TestParticle> six = BuildSixOnThreeBlocks();
  NewParticlesArrays arrays = BuildNewParticlesArrays(six);
  for (std::size_t particle = 0; particle < kSixCount; ++particle) {
    const auto id = static_cast<double>(particle + 1);
    arrays.mass[particle] = id;
    arrays.rest_volume[particle] = id / 4;
    arrays.volume_ratio[particle] = 0.5;
    arrays.velocity[particle] = {.x = id, .y = -id, .z = 2 * id};
  }
  return arrays;
}

// Particles of one material, and the grid they are grouped on.
struct GroupedSix {
  TestParticles test_particles;
  grid::TestGrid grid;
};

// Adds `arrays` (the six), groups them and commits, so that the grouped order is the ids 2, 4, 6, 1, 3, 5 and a new try
// has them at the indexes 0 to 5.
GroupedSix BuildGroupedSix(const MaterialParticlesSettings& material, const NewParticlesArrays& arrays) {
  const std::array<MaterialParticlesSettings, 1> materials = {material};
  std::expected<TestParticles, ParticlesFailure> built =
      BuildTestParticles(materials, kMaxAddedPerTry, kTestGridCellBlocks);
  EXPECT_TRUE(built.has_value());
  auto grid = BuildThreeBlockGrid(kVersion, RunOn::kCpu);
  EXPECT_TRUE(grid.has_value());
  std::expected<ParticlesTry, ParticlesFailure> first = BuildTry(built->particles);
  EXPECT_TRUE(first.has_value());
  EXPECT_TRUE(AddParticles(*first, 0, arrays.ToNewParticles(), AddReason::kFromSource).has_value());
  EXPECT_TRUE(GroupParticlesByBlock(*first, grid->grid).has_value());
  EXPECT_TRUE(CommitTry(built->particles, std::move(*first), 0.5).has_value());
  return {.test_particles = std::move(*built), .grid = std::move(*grid)};
}

GroupedSix BuildGroupedLiquidSix() {
  return BuildGroupedSix(BuildSixMaterials()[0], BuildArraysOfSix());
}

// The removal marks of the first six particles of material 0.
std::vector<std::uint8_t> CopyMarks(const Particles& particles) {
  const Buffer<std::uint8_t>& marks = ToStorage(particles).arrays[0].removal_marks;
  return {marks.data(), marks.data() + kSixCount};
}

std::size_t ComputeMarkCount(ParticlesTry& particles_try) {
  return ParticlesTryAccess::State(particles_try).materials[0].removal_mark_count;
}

// The try holds no mark and still holds the six, as a try that removed nothing does.
void CheckNothingMarked(const Particles& particles, ParticlesTry& particles_try) {
  EXPECT_EQ(CopyMarks(particles), (std::vector<std::uint8_t>(kSixCount, 0)));
  EXPECT_EQ(ComputeMarkCount(particles_try), 0U);
  EXPECT_EQ(particles_try.particle_count(0), kSixCount);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(RemoveParticles, MarkerNotNeeded_ReturnsAmounts) {
  GroupedSix grouped = BuildGroupedSix(BuildSixMaterials()[4], BuildArraysOfSix());
  Particles& particles = grouped.test_particles.particles;
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(particles);
  ASSERT_TRUE(particles_try.has_value());
  // Grouped order is the ids 2, 4, 6, 1, 3, 5, so the indexes 0, 3 and 4 are the particles 2, 1 and 3.
  const std::array<std::size_t, 3> indexes = {0, 3, 4};
  const std::expected<RemoveParticlesResult, ParticlesFailure> removed =
      RemoveParticles(*particles_try, 0, indexes, RemoveReason::kMarkerNotNeeded);
  ASSERT_TRUE(removed.has_value());
  // Masses 2 + 1 + 3 kg; rest volumes (2 + 1 + 3) / 4 m3; current volumes 0.5 times those; momentum id * velocity,
  // which is id squared times {1, -1, 2}: 4 + 1 + 9 = 14.
  EXPECT_EQ(removed->removed.mass, 6.0);
  EXPECT_EQ(removed->removed.rest_volume, 1.5);
  EXPECT_EQ(removed->removed.current_volume, 0.75);
  EXPECT_EQ(removed->removed.momentum.x, 14.0);
  EXPECT_EQ(removed->removed.momentum.y, -14.0);
  EXPECT_EQ(removed->removed.momentum.z, 28.0);
  // The mark is 1 plus kMarkerNotNeeded, and only the three listed particles carry it.
  EXPECT_EQ(CopyMarks(particles), (std::vector<std::uint8_t>{4, 0, 0, 4, 4, 0}));
  EXPECT_EQ(ComputeMarkCount(*particles_try), 3U);
  // The marked particles stay readable until the next grouping.
  const std::expected<ParticleFields, ParticlesFailure> before =
      BuildFieldsToRead(*particles_try, 0, grouped.grid.grid.all_blocks());
  ASSERT_TRUE(before.has_value());
  EXPECT_EQ(before->particle_count, kSixCount);
  EXPECT_EQ(before->id[0], 2U);
  EXPECT_EQ(before->mass[0], 2.0);
  // The grouping drops them: the ids 4, 6 | 5 are left, and the marks are gone.
  ASSERT_TRUE(GroupParticlesByBlock(*particles_try, grouped.grid.grid).has_value());
  const std::expected<ParticleFields, ParticlesFailure> after =
      BuildFieldsToRead(*particles_try, 0, grouped.grid.grid.all_blocks());
  ASSERT_TRUE(after.has_value());
  ASSERT_EQ(after->particle_count, 3U);
  EXPECT_EQ(std::vector<std::uint64_t>(after->id, after->id + 3), (std::vector<std::uint64_t>{4, 6, 5}));
  EXPECT_EQ(ComputeMarkCount(*particles_try), 0U);
  EXPECT_EQ(CopyMarks(particles), (std::vector<std::uint8_t>(kSixCount, 0)));
}

TEST(RemoveParticles, EachReason_SetsOnePlusItsNumber) {
  GroupedSix grouped = BuildGroupedLiquidSix();
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(grouped.test_particles.particles);
  ASSERT_TRUE(particles_try.has_value());
  const std::array<std::size_t, 1> first = {0};
  const std::array<std::size_t, 1> second = {1};
  const std::array<std::size_t, 1> third = {2};
  const std::array<std::size_t, 1> fourth = {3};
  ASSERT_TRUE(RemoveParticles(*particles_try, 0, first, RemoveReason::kLeftDomain).has_value());
  ASSERT_TRUE(RemoveParticles(*particles_try, 0, second, RemoveReason::kThroughOutlet).has_value());
  ASSERT_TRUE(RemoveParticles(*particles_try, 0, third, RemoveReason::kIntoGridOnlyRegion).has_value());
  ASSERT_TRUE(RemoveParticles(*particles_try, 0, fourth, RemoveReason::kMarkerNotNeeded).has_value());
  EXPECT_EQ(CopyMarks(grouped.test_particles.particles), (std::vector<std::uint8_t>{1, 2, 3, 4, 0, 0}));
  EXPECT_EQ(ComputeMarkCount(*particles_try), 4U);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(RemoveParticles, IndexOutOfRange_IsBadInput) {
  GroupedSix grouped = BuildGroupedLiquidSix();
  Particles& particles = grouped.test_particles.particles;
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(particles);
  ASSERT_TRUE(particles_try.has_value());
  // The six are the indexes 0 to 5, so 6 names no particle. Index 1 before it is a particle and is not marked either.
  const std::array<std::size_t, 3> indexes = {1, 2, 6};
  const std::expected<RemoveParticlesResult, ParticlesFailure> removed =
      RemoveParticles(*particles_try, 0, indexes, RemoveReason::kLeftDomain);
  ASSERT_FALSE(removed.has_value());
  EXPECT_EQ(removed.error().error, ParticlesError::kBadInput);
  EXPECT_EQ(removed.error().magnitude, 6.0);
  EXPECT_EQ(removed.error().material_index, 0U);
  EXPECT_EQ(removed.error().particle_id, 0U);
  CheckNothingMarked(particles, *particles_try);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(RemoveParticles, NotAscending_IsBadInput) {
  GroupedSix grouped = BuildGroupedLiquidSix();
  Particles& particles = grouped.test_particles.particles;
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(particles);
  ASSERT_TRUE(particles_try.has_value());
  // 1 comes after 3, so it is the entry that is not above its predecessor.
  const std::array<std::size_t, 3> descending = {0, 3, 1};
  const std::expected<RemoveParticlesResult, ParticlesFailure> descended =
      RemoveParticles(*particles_try, 0, descending, RemoveReason::kLeftDomain);
  ASSERT_FALSE(descended.has_value());
  EXPECT_EQ(descended.error().error, ParticlesError::kBadInput);
  EXPECT_EQ(descended.error().magnitude, 1.0);
  CheckNothingMarked(particles, *particles_try);
  // A particle listed twice is not above its predecessor either.
  const std::array<std::size_t, 2> repeated = {2, 2};
  const std::expected<RemoveParticlesResult, ParticlesFailure> twice =
      RemoveParticles(*particles_try, 0, repeated, RemoveReason::kLeftDomain);
  ASSERT_FALSE(twice.has_value());
  EXPECT_EQ(twice.error().error, ParticlesError::kBadInput);
  EXPECT_EQ(twice.error().magnitude, 2.0);
  CheckNothingMarked(particles, *particles_try);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(RemoveParticles, AlreadyRemoved_IsBadInput) {
  GroupedSix grouped = BuildGroupedLiquidSix();
  Particles& particles = grouped.test_particles.particles;
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(particles);
  ASSERT_TRUE(particles_try.has_value());
  const std::array<std::size_t, 1> first = {2};
  ASSERT_TRUE(RemoveParticles(*particles_try, 0, first, RemoveReason::kLeftDomain).has_value());
  // The index 2 has its mark, so the second call fails whole: 1 and 4 are not marked by it.
  const std::array<std::size_t, 3> again = {1, 2, 4};
  const std::expected<RemoveParticlesResult, ParticlesFailure> removed =
      RemoveParticles(*particles_try, 0, again, RemoveReason::kThroughOutlet);
  ASSERT_FALSE(removed.has_value());
  EXPECT_EQ(removed.error().error, ParticlesError::kBadInput);
  EXPECT_EQ(removed.error().magnitude, 2.0);
  EXPECT_EQ(CopyMarks(particles), (std::vector<std::uint8_t>{0, 0, 1, 0, 0, 0}));
  EXPECT_EQ(ComputeMarkCount(*particles_try), 1U);
  // A particle that a split or a merge replaced (mark 255) is not removable either.
  ASSERT_TRUE(ApplyRemovalMarkForTest(*particles_try, 0, 5, 255).has_value());
  const std::array<std::size_t, 1> replaced = {5};
  const std::expected<RemoveParticlesResult, ParticlesFailure> removed_replaced =
      RemoveParticles(*particles_try, 0, replaced, RemoveReason::kLeftDomain);
  ASSERT_FALSE(removed_replaced.has_value());
  EXPECT_EQ(removed_replaced.error().error, ParticlesError::kBadInput);
  EXPECT_EQ(removed_replaced.error().magnitude, 5.0);
  EXPECT_EQ(CopyMarks(particles)[5], 255U);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(RemoveParticles, MaterialIndexOrReasonOutOfRange_IsBadInput) {
  GroupedSix grouped = BuildGroupedLiquidSix();
  Particles& particles = grouped.test_particles.particles;
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(particles);
  ASSERT_TRUE(particles_try.has_value());
  const std::array<std::size_t, 1> indexes = {0};
  const std::expected<RemoveParticlesResult, ParticlesFailure> no_material =
      RemoveParticles(*particles_try, 1, indexes, RemoveReason::kLeftDomain);
  ASSERT_FALSE(no_material.has_value());
  EXPECT_EQ(no_material.error().error, ParticlesError::kBadInput);
  EXPECT_EQ(no_material.error().magnitude, 1.0);
  // The reasons are 0 to 3, so 4 would write the mark 5, and 254 and 255 would collide with the mark of a split.
  const std::expected<RemoveParticlesResult, ParticlesFailure> no_reason =
      RemoveParticles(*particles_try, 0, indexes, static_cast<RemoveReason>(4));
  ASSERT_FALSE(no_reason.has_value());
  EXPECT_EQ(no_reason.error().error, ParticlesError::kBadInput);
  EXPECT_EQ(no_reason.error().magnitude, 4.0);
  CheckNothingMarked(particles, *particles_try);
}

TEST(RemoveParticles, EmptyList_ChangesNothing) {
  GroupedSix grouped = BuildGroupedLiquidSix();
  Particles& particles = grouped.test_particles.particles;
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(particles);
  ASSERT_TRUE(particles_try.has_value());
  const std::expected<RemoveParticlesResult, ParticlesFailure> removed =
      RemoveParticles(*particles_try, 0, std::span<const std::size_t>(), RemoveReason::kLeftDomain);
  ASSERT_TRUE(removed.has_value());
  EXPECT_EQ(removed->removed.mass, 0.0);
  EXPECT_EQ(removed->removed.rest_volume, 0.0);
  EXPECT_EQ(removed->removed.current_volume, 0.0);
  EXPECT_EQ(removed->removed.momentum.x, 0.0);
  CheckNothingMarked(particles, *particles_try);
}

TEST(RemoveParticles, MomentumOfMixedMagnitudes_IsSummedInIndexOrder) {
  NewParticlesArrays arrays = BuildArraysOfSix();
  // The ids 2, 1 and 3 stand at the indexes 0, 3 and 4. Each has mass 1 kg, so its momentum along x is its speed:
  // 1e16, then 1, then -1e16. In index order 1e16 + 1 rounds to 1e16 (a double near 1e16 is 2 apart) and the sum is 0;
  // in the other order the 1 would survive, so this pins the order.
  for (std::size_t particle = 0; particle < 3; ++particle) {
    arrays.mass[particle] = 1;
  }
  arrays.velocity[1].x = 1e16;
  arrays.velocity[0].x = 1;
  arrays.velocity[2].x = -1e16;
  GroupedSix grouped = BuildGroupedSix(BuildSixMaterials()[0], arrays);
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(grouped.test_particles.particles);
  ASSERT_TRUE(particles_try.has_value());
  const std::array<std::size_t, 3> indexes = {0, 3, 4};
  const std::expected<RemoveParticlesResult, ParticlesFailure> removed =
      RemoveParticles(*particles_try, 0, indexes, RemoveReason::kLeftDomain);
  ASSERT_TRUE(removed.has_value());
  EXPECT_EQ(removed->removed.momentum.x, 0.0);
}

TEST(RemoveParticles, AfterAStageChangedTheVelocity_SumsTheNewestMomentum) {
  GroupedSix grouped = BuildGroupedLiquidSix();
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(grouped.test_particles.particles);
  ASSERT_TRUE(particles_try.has_value());
  const std::expected<ParticleFieldsToChange, ParticlesFailure> to_change = BuildFieldsToChange(
      *particles_try,
      0,
      grouped.grid.grid.all_blocks(),
      ToFieldList({Field::kVelocityForNextStep})
  );
  ASSERT_TRUE(to_change.has_value());
  for (std::size_t particle = 0; particle < kSixCount; ++particle) {
    to_change->velocity.for_next_step.write[particle] = {.x = 100, .y = 0, .z = 0};
  }
  // The indexes 1 and 2 are the ids 4 and 6, so the mass is 10 kg and the momentum is 10 times the new velocity.
  const std::array<std::size_t, 2> indexes = {1, 2};
  const std::expected<RemoveParticlesResult, ParticlesFailure> removed =
      RemoveParticles(*particles_try, 0, indexes, RemoveReason::kLeftDomain);
  ASSERT_TRUE(removed.has_value());
  EXPECT_EQ(removed->removed.mass, 10.0);
  EXPECT_EQ(removed->removed.momentum.x, 1000.0);
  EXPECT_EQ(removed->removed.momentum.y, 0.0);
}

TEST(RemoveParticles, RemovalMarksTooFew_IsInternalFault) {
  GroupedSix grouped = BuildGroupedLiquidSix();
  Particles& particles = grouped.test_particles.particles;
  // The limits keep one mark for every particle, so a buffer without them is made by hand.
  ToStorage(particles).arrays[0].removal_marks = Buffer<std::uint8_t>{};
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(particles);
  ASSERT_TRUE(particles_try.has_value());
  const std::array<std::size_t, 1> indexes = {0};
  const std::expected<RemoveParticlesResult, ParticlesFailure> removed =
      RemoveParticles(*particles_try, 0, indexes, RemoveReason::kLeftDomain);
  ASSERT_FALSE(removed.has_value());
  EXPECT_EQ(removed.error().error, ParticlesError::kInternalFault);
  EXPECT_EQ(removed.error().material_index, 0U);
  EXPECT_EQ(ComputeMarkCount(*particles_try), 0U);
}

}  // namespace
}  // namespace fluidity::particles
