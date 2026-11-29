#include "fluidity/particles/add_particles.h"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/mat3.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/testing/grid_support.h"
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
constexpr std::size_t kMaxParticleCount = 100;
constexpr std::size_t kMaxAddedPerTry = 4;
constexpr double kNotANumber = std::numeric_limits<double>::quiet_NaN();

// A liquid, a mixture of three liquids and snow, as the support's six materials give them, at a small limit.
std::array<MaterialParticlesSettings, 3> BuildThreeMaterials() {
  const std::array<MaterialParticlesSettings, 6> six = BuildSixMaterials();
  std::array<MaterialParticlesSettings, 3> three = {six[0], six[1], six[2]};
  for (MaterialParticlesSettings& material : three) {
    material.max_particle_count = kMaxParticleCount;
  }
  return three;
}

TestParticles BuildParticlesOfThree(std::size_t max_added_per_try = kMaxAddedPerTry) {
  const std::array<MaterialParticlesSettings, 3> materials = BuildThreeMaterials();
  std::expected<TestParticles, ParticlesFailure> built =
      BuildTestParticles(materials, max_added_per_try, kTestGridCellBlocks);
  EXPECT_TRUE(built.has_value());
  return std::move(*built);
}

std::vector<TestParticle> TakeFirst(std::size_t count) {
  std::vector<TestParticle> six = BuildSixOnThreeBlocks();
  six.resize(count);
  return six;
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(AddParticles, GivesConsecutiveIds_AndNoOwnMotion) {
  TestParticles test_particles = BuildParticlesOfThree(kMaxAddedPerTry * 2);
  ApplyNextParticleIdForTest(test_particles.particles, 11);
  const auto built = BuildThreeBlockGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built.has_value());
  const std::vector<TestParticle> five = TakeFirst(5);
  NewParticlesArrays arrays = BuildNewParticlesArrays(five);
  // Velocities {1,0,0}, {2,0,0}, ... {5,0,0} m/s, so that the momentum by hand is a sum of mass times speed.
  for (std::size_t particle = 0; particle < 5; ++particle) {
    arrays.velocity[particle] = {.x = static_cast<double>(particle + 1), .y = 0, .z = 0};
  }
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(test_particles.particles);
  ASSERT_TRUE(particles_try.has_value());
  const std::expected<AddParticlesResult, ParticlesFailure> added =
      AddParticles(*particles_try, 0, arrays.ToNewParticles(), AddReason::kFromSource);
  ASSERT_TRUE(added.has_value());
  EXPECT_EQ(added->first_id, 11U);
  // Masses 1, 1, 1/8, 1, 1/8 kg: the two particles in the 8 small cells weigh one eighth of a big one.
  EXPECT_EQ(added->added.mass, 3.25);
  EXPECT_EQ(added->added.rest_volume, 3.25);
  EXPECT_EQ(added->added.current_volume, 3.25);
  EXPECT_EQ(added->added.momentum.x, 1.0 + 2.0 + (3.0 / 8.0) + 4.0 + (5.0 / 8.0));
  EXPECT_EQ(added->added.momentum.y, 0.0);
  EXPECT_EQ(particles_try->waiting_count(), 5U);

  ASSERT_TRUE(GroupParticlesByBlock(*particles_try, built->grid).has_value());
  const std::expected<ParticleFields, ParticlesFailure> fields =
      BuildFieldsToRead(*particles_try, 0, built->grid.all_blocks());
  ASSERT_TRUE(fields.has_value());
  ASSERT_EQ(fields->particle_count, 5U);
  // Grouped as the six are: block 0 (ids 12, 14), block 1 (11), block 2 (13, 15).
  const std::vector<std::uint64_t> ids(fields->id, fields->id + 5);
  EXPECT_EQ(ids, (std::vector<std::uint64_t>{12, 14, 11, 13, 15}));
  for (std::size_t index = 0; index < 5; ++index) {
    EXPECT_EQ(fields->velocity.for_next_step[index].x, static_cast<double>(fields->id[index] - 10)) << index;
    EXPECT_EQ(fields->flags[index] & kHasOwnMotion, 0) << index;
    EXPECT_EQ(fields->flags[index] & kCarriesFittedChange, kCarriesFittedChange) << index;
  }
}

TEST(AddParticles, SecondCall_GivesIdsAfterTheFirst) {
  TestParticles test_particles = BuildParticlesOfThree();
  const std::vector<TestParticle> two = TakeFirst(2);
  const NewParticlesArrays arrays = BuildNewParticlesArrays(two);
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(test_particles.particles);
  ASSERT_TRUE(particles_try.has_value());
  const auto first = AddParticles(*particles_try, 0, arrays.ToNewParticles(), AddReason::kFromSource);
  const auto second = AddParticles(*particles_try, 0, arrays.ToNewParticles(), AddReason::kRefillRegion);
  ASSERT_TRUE(first.has_value());
  ASSERT_TRUE(second.has_value());
  EXPECT_EQ(first->first_id, 1U);
  EXPECT_EQ(second->first_id, 3U);
  EXPECT_EQ(particles_try->waiting_count(), 4U);
  // The ids are not committed with the waiting particles: a dropped try gives them again.
  RejectTry(test_particles.particles, std::move(*particles_try));
  EXPECT_EQ(test_particles.particles.next_particle_id(), 1U);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(AddParticles, NonFiniteOrNonPositiveValue_IsBadInput) {
  TestParticles test_particles = BuildParticlesOfThree();
  const std::vector<TestParticle> two = TakeFirst(2);
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(test_particles.particles);
  ASSERT_TRUE(particles_try.has_value());
  // NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
  const auto check_fails = [&](const NewParticlesArrays& arrays, double magnitude) {
    const std::expected<AddParticlesResult, ParticlesFailure> added =
        AddParticles(*particles_try, 0, arrays.ToNewParticles(), AddReason::kFromSource);
    ASSERT_FALSE(added.has_value());
    EXPECT_EQ(added.error().error, ParticlesError::kBadInput);
    EXPECT_EQ(added.error().particle_id, 0U);
    if (std::isnan(magnitude)) {
      EXPECT_TRUE(std::isnan(added.error().magnitude));
    } else {
      EXPECT_EQ(added.error().magnitude, magnitude);
    }
  };
  NewParticlesArrays arrays = BuildNewParticlesArrays(two);
  arrays.position[1].y = kNotANumber;
  check_fails(arrays, kNotANumber);
  arrays = BuildNewParticlesArrays(two);
  arrays.velocity[0].z = std::numeric_limits<double>::infinity();
  check_fails(arrays, std::numeric_limits<double>::infinity());
  arrays = BuildNewParticlesArrays(two);
  arrays.mass[1] = 0;
  check_fails(arrays, 0.0);
  arrays = BuildNewParticlesArrays(two);
  arrays.rest_volume[0] = -0.5;
  check_fails(arrays, -0.5);
  arrays = BuildNewParticlesArrays(two);
  arrays.volume_ratio[1] = kNotANumber;
  check_fails(arrays, kNotANumber);
  arrays = BuildNewParticlesArrays(two);
  arrays.fitted_velocity_change[0].yz = kNotANumber;
  check_fails(arrays, kNotANumber);
  arrays = BuildNewParticlesArrays(two);
  arrays.size_level[0] = static_cast<ParticleSizeLevel>(grid::kMaxSizeLevels);
  check_fails(arrays, static_cast<double>(grid::kMaxSizeLevels));
  // Nothing was added by any of them.
  EXPECT_EQ(particles_try->waiting_count(), 0U);
}

TEST(AddParticles, FractionsNotSummingToOne_IsBadInput) {
  TestParticles test_particles = BuildParticlesOfThree();
  const std::vector<TestParticle> two = TakeFirst(2);
  const NewParticlesArrays arrays = BuildNewParticlesArrays(two);
  std::vector<double> fractions = {0.5, 0.25, 0.25, 0.5, 0.25, 0.3};
  NewParticles new_particles = arrays.ToNewParticles();
  new_particles.ingredient_fractions = fractions;
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(test_particles.particles);
  ASSERT_TRUE(particles_try.has_value());
  const std::expected<AddParticlesResult, ParticlesFailure> added =
      AddParticles(*particles_try, 1, new_particles, AddReason::kFromSource);
  ASSERT_FALSE(added.has_value());
  EXPECT_EQ(added.error().error, ParticlesError::kBadInput);
  EXPECT_EQ(added.error().material_index, 1U);
  EXPECT_EQ(added.error().magnitude, 0.5 + 0.25 + 0.3);
  fractions[5] = 0.25;
  EXPECT_TRUE(AddParticles(*particles_try, 1, new_particles, AddReason::kFromSource).has_value());
}

TEST(AddParticles, NegativeFractionSummingToOne_IsBadInput) {
  TestParticles test_particles = BuildParticlesOfThree();
  const std::vector<TestParticle> two = TakeFirst(2);
  const NewParticlesArrays arrays = BuildNewParticlesArrays(two);
  // The first particle's fractions sum to 1, but two of them are below 0.
  std::vector<double> fractions = {1.5, -0.25, -0.25, 0.5, 0.25, 0.25};
  NewParticles new_particles = arrays.ToNewParticles();
  new_particles.ingredient_fractions = fractions;
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(test_particles.particles);
  ASSERT_TRUE(particles_try.has_value());
  const std::expected<AddParticlesResult, ParticlesFailure> added =
      AddParticles(*particles_try, 1, new_particles, AddReason::kFromSource);
  ASSERT_FALSE(added.has_value());
  EXPECT_EQ(added.error().error, ParticlesError::kBadInput);
  EXPECT_EQ(added.error().material_index, 1U);
  EXPECT_EQ(added.error().magnitude, -0.25);
  EXPECT_EQ(particles_try->waiting_count(), 0U);
}

TEST(AddParticles, WaitingListTooSmallForTheWrite_IsInternalFault) {
  TestParticles test_particles = BuildParticlesOfThree();
  // The room check keeps every write inside the waiting list, so this state is made by hand: a list with no room.
  ToStorage(test_particles.particles).arrays[0].waiting_list.id = Buffer<std::uint64_t>{};
  const std::vector<TestParticle> two = TakeFirst(2);
  const NewParticlesArrays arrays = BuildNewParticlesArrays(two);
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(test_particles.particles);
  ASSERT_TRUE(particles_try.has_value());
  const std::expected<AddParticlesResult, ParticlesFailure> added =
      AddParticles(*particles_try, 0, arrays.ToNewParticles(), AddReason::kFromSource);
  ASSERT_FALSE(added.has_value());
  EXPECT_EQ(added.error().error, ParticlesError::kInternalFault);
  EXPECT_EQ(added.error().material_index, 0U);
  // No id was given and nothing waits.
  EXPECT_EQ(particles_try->waiting_count(), 0U);
}

TEST(AddParticles, CarriedArrayMissingOrExtraGiven_IsWrongFields) {
  TestParticles test_particles = BuildParticlesOfThree();
  const std::vector<TestParticle> two = TakeFirst(2);
  const NewParticlesArrays arrays = BuildNewParticlesArrays(two);
  const std::vector<double> fractions = {0.5, 0.25, 0.25, 0.5, 0.25, 0.25};
  const std::array<Mat3, 2> springy = {Mat3{}, Mat3{}};
  const std::array<double, 2> volume_change = {0.0, 0.0};
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(test_particles.particles);
  ASSERT_TRUE(particles_try.has_value());

  // The mixture carries fractions, which are missing here.
  const auto missing = AddParticles(*particles_try, 1, arrays.ToNewParticles(), AddReason::kFromSource);
  ASSERT_FALSE(missing.has_value());
  EXPECT_EQ(missing.error().error, ParticlesError::kWrongFields);
  EXPECT_EQ(missing.error().material_index, 1U);

  // The liquid carries none beyond the common arrays, and fractions are given.
  NewParticles with_fractions = arrays.ToNewParticles();
  with_fractions.ingredient_fractions = fractions;
  const auto extra = AddParticles(*particles_try, 0, with_fractions, AddReason::kFromSource);
  ASSERT_FALSE(extra.has_value());
  EXPECT_EQ(extra.error().error, ParticlesError::kWrongFields);
  EXPECT_EQ(extra.error().material_index, 0U);

  // Snow carries springy_deformation and permanent_volume_change: one given is not enough.
  NewParticles snow_half = arrays.ToNewParticles();
  snow_half.springy_deformation = springy;
  const auto half = AddParticles(*particles_try, 2, snow_half, AddReason::kFromSource);
  ASSERT_FALSE(half.has_value());
  EXPECT_EQ(half.error().error, ParticlesError::kWrongFields);
  snow_half.permanent_volume_change = volume_change;
  EXPECT_TRUE(AddParticles(*particles_try, 2, snow_half, AddReason::kFromSource).has_value());
}

TEST(AddParticles, WrongLength_IsBadInput) {
  TestParticles test_particles = BuildParticlesOfThree();
  const std::vector<TestParticle> two = TakeFirst(2);
  NewParticlesArrays arrays = BuildNewParticlesArrays(two);
  arrays.mass.pop_back();
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(test_particles.particles);
  ASSERT_TRUE(particles_try.has_value());
  const auto added = AddParticles(*particles_try, 0, arrays.ToNewParticles(), AddReason::kFromSource);
  ASSERT_FALSE(added.has_value());
  EXPECT_EQ(added.error().error, ParticlesError::kBadInput);
  EXPECT_EQ(added.error().magnitude, 1.0);
}

TEST(AddParticles, MaterialIndexOutOfRange_IsBadInput) {
  TestParticles test_particles = BuildParticlesOfThree();
  const std::vector<TestParticle> two = TakeFirst(2);
  const NewParticlesArrays arrays = BuildNewParticlesArrays(two);
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(test_particles.particles);
  ASSERT_TRUE(particles_try.has_value());
  const auto added = AddParticles(*particles_try, 3, arrays.ToNewParticles(), AddReason::kFromSource);
  ASSERT_FALSE(added.has_value());
  EXPECT_EQ(added.error().error, ParticlesError::kBadInput);
  EXPECT_EQ(added.error().magnitude, 3.0);
}

TEST(AddParticles, MoreThanWaitingRoom_IsTooManyParticles) {
  TestParticles test_particles = BuildParticlesOfThree();
  const std::vector<TestParticle> five = TakeFirst(5);
  const NewParticlesArrays arrays = BuildNewParticlesArrays(five);
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(test_particles.particles);
  ASSERT_TRUE(particles_try.has_value());
  // Room 4, add 5: the excess is 1, and nothing was given.
  const auto added = AddParticles(*particles_try, 0, arrays.ToNewParticles(), AddReason::kFromSource);
  ASSERT_FALSE(added.has_value());
  EXPECT_EQ(added.error().error, ParticlesError::kTooManyParticles);
  EXPECT_EQ(added.error().magnitude, 1.0);
  EXPECT_EQ(particles_try->waiting_count(), 0U);
  const std::vector<TestParticle> three = TakeFirst(3);
  const NewParticlesArrays three_arrays = BuildNewParticlesArrays(three);
  const auto first = AddParticles(*particles_try, 0, three_arrays.ToNewParticles(), AddReason::kFromSource);
  ASSERT_TRUE(first.has_value());
  EXPECT_EQ(first->first_id, 1U);
  // The room is for the waiting list of the try, so 3 waiting and 2 more is 1 over.
  const std::vector<TestParticle> two = TakeFirst(2);
  const NewParticlesArrays two_arrays = BuildNewParticlesArrays(two);
  const auto second = AddParticles(*particles_try, 0, two_arrays.ToNewParticles(), AddReason::kFromSource);
  ASSERT_FALSE(second.has_value());
  EXPECT_EQ(second.error().error, ParticlesError::kTooManyParticles);
  EXPECT_EQ(second.error().magnitude, 1.0);
}

TEST(AddParticles, MoreThanMaterialLimit_IsTooManyParticles) {
  std::array<MaterialParticlesSettings, 1> materials = {{{.material_id = 1, .max_particle_count = 3}}};
  std::expected<TestParticles, ParticlesFailure> built =
      BuildTestParticles(materials, kMaxAddedPerTry, kTestGridCellBlocks);
  ASSERT_TRUE(built.has_value());
  const std::vector<TestParticle> four = TakeFirst(4);
  const NewParticlesArrays arrays = BuildNewParticlesArrays(four);
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(built->particles);
  ASSERT_TRUE(particles_try.has_value());
  const auto added = AddParticles(*particles_try, 0, arrays.ToNewParticles(), AddReason::kFromSource);
  ASSERT_FALSE(added.has_value());
  EXPECT_EQ(added.error().error, ParticlesError::kTooManyParticles);
  EXPECT_EQ(added.error().magnitude, 1.0);
}

TEST(AddParticles, IdsWouldOverflow_IsIdsExhausted) {
  TestParticles test_particles = BuildParticlesOfThree();
  constexpr std::uint64_t kLargest = std::numeric_limits<std::uint64_t>::max();
  ApplyNextParticleIdForTest(test_particles.particles, kLargest - 2);
  const std::vector<TestParticle> three = TakeFirst(3);
  const NewParticlesArrays arrays = BuildNewParticlesArrays(three);
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(test_particles.particles);
  ASSERT_TRUE(particles_try.has_value());
  // Three particles from kLargest - 2 take the ids up to kLargest, and the next id would pass it.
  const auto too_many = AddParticles(*particles_try, 0, arrays.ToNewParticles(), AddReason::kFromSource);
  ASSERT_FALSE(too_many.has_value());
  EXPECT_EQ(too_many.error().error, ParticlesError::kIdsExhausted);
  EXPECT_EQ(particles_try->waiting_count(), 0U);
  const std::vector<TestParticle> two = TakeFirst(2);
  const NewParticlesArrays two_arrays = BuildNewParticlesArrays(two);
  const auto fits = AddParticles(*particles_try, 0, two_arrays.ToNewParticles(), AddReason::kFromSource);
  ASSERT_TRUE(fits.has_value());
  EXPECT_EQ(fits->first_id, kLargest - 2);
}

TEST(AddParticles, OnCpu_NoCopyCounted) {
  TestParticles test_particles = BuildParticlesOfThree();
  const std::vector<TestParticle> three = TakeFirst(3);
  const NewParticlesArrays arrays = BuildNewParticlesArrays(three);
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(test_particles.particles);
  ASSERT_TRUE(particles_try.has_value());
  const auto added = AddParticles(*particles_try, 0, arrays.ToNewParticles(), AddReason::kFromSource);
  ASSERT_TRUE(added.has_value());
  EXPECT_EQ(added->copy_count, 0U);
  EXPECT_EQ(added->bytes_copied, 0U);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(AddParticles, NewParticles_WaitZeroPasses) {
  TestParticles test_particles = BuildParticlesOfThree();
  // Fill the waiting list's flags and merge_wait_passes with 255, so a value that is not written shows.
  WaitingList& waiting_list = ToStorage(test_particles.particles).arrays[0].waiting_list;
  const std::vector<std::uint8_t> stale_values(kMaxAddedPerTry, 255);
  ASSERT_TRUE(WriteBuffer(std::span<const std::uint8_t>(stale_values), waiting_list.merge_wait_passes).has_value());
  ASSERT_TRUE(WriteBuffer(std::span<const std::uint8_t>(stale_values), waiting_list.flags).has_value());
  const std::vector<TestParticle> three = TakeFirst(3);
  const NewParticlesArrays arrays = BuildNewParticlesArrays(three);
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(test_particles.particles);
  ASSERT_TRUE(particles_try.has_value());
  ASSERT_TRUE(AddParticles(*particles_try, 0, arrays.ToNewParticles(), AddReason::kFromSource).has_value());
  for (std::size_t index = 0; index < 3; ++index) {
    EXPECT_EQ(waiting_list.merge_wait_passes.data()[index], 0U) << index;
    EXPECT_EQ(waiting_list.flags.data()[index], kCarriesFittedChange) << index;
  }
  // The fourth entry was not written: it keeps its old value.
  EXPECT_EQ(waiting_list.merge_wait_passes.data()[3], 255U);
}

TEST(AddParticles, WithoutFittedChangeAndRatio_GivesZeroAndOne) {
  TestParticles test_particles = BuildParticlesOfThree();
  const std::vector<TestParticle> two = TakeFirst(2);
  const NewParticlesArrays arrays = BuildNewParticlesArrays(two);
  NewParticles new_particles = arrays.ToNewParticles();
  new_particles.fitted_velocity_change = {};
  new_particles.volume_ratio = {};
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(test_particles.particles);
  ASSERT_TRUE(particles_try.has_value());
  const auto added = AddParticles(*particles_try, 0, new_particles, AddReason::kFromSource);
  ASSERT_TRUE(added.has_value());
  EXPECT_EQ(added->added.current_volume, added->added.rest_volume);
  const WaitingList& waiting_list = ToStorage(test_particles.particles).arrays[0].waiting_list;
  EXPECT_EQ(waiting_list.volume_ratio.data()[0], 1.0);
  EXPECT_EQ(waiting_list.volume_ratio.data()[1], 1.0);
  EXPECT_EQ(waiting_list.flags.data()[0] & kCarriesFittedChange, 0);
  EXPECT_EQ(waiting_list.fitted_velocity_change.data()[1].xx, 0.0);
}

}  // namespace
}  // namespace fluidity::particles
