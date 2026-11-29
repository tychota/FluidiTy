#include "fluidity/particles/particle_checks_steps.h"

#include <gtest/gtest.h>

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "fluidity/base/mat3.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/testing/thread_replay.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles_error.h"

namespace fluidity::particles {
namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kInfinity = std::numeric_limits<double>::infinity();
constexpr std::size_t kBlockCount = 2;
constexpr std::size_t kCellPlaceCount = kBlockCount * grid::kCellPlacesPerBlock;

// Five liquid particles on two blocks, written by hand. Block 0 holds the ids 2, 4 in its cell place 0 and 6 in place
// 1; block 1 holds the ids 1, 3 in its cell place 0. Every value is good: mass 2 kg, rest volume 0.5 m3, volume
// ratio 1.
struct HandParticles {
  std::vector<std::uint64_t> id = {2, 4, 6, 1, 3};
  std::vector<Vec3> position = std::vector<Vec3>(5, {.x = 1, .y = 2, .z = 3});
  std::vector<Vec3> velocity = std::vector<Vec3>(5, {.x = 1, .y = 0, .z = -1});
  std::vector<Mat3> fitted_velocity_change = std::vector<Mat3>(5, Mat3{});
  std::vector<double> mass = std::vector<double>(5, 2.0);
  std::vector<double> rest_volume = std::vector<double>(5, 0.5);
  std::vector<double> volume_ratio = std::vector<double>(5, 1.0);
  std::vector<std::uint8_t> flags = std::vector<std::uint8_t>(5, 0);
  std::vector<ParticleSizeLevel> size_level = std::vector<ParticleSizeLevel>(5, ParticleSizeLevel{0});
  std::vector<std::uint64_t> group_begin = {0, 3, 5};
  std::vector<std::uint32_t> cell_begin = BuildCellBegin();

  static std::vector<std::uint32_t> BuildCellBegin() {
    std::vector<std::uint32_t> cell_begin(kCellPlaceCount, 3);
    cell_begin[0] = 0;  // Block 0, place 0: indexes 0 and 1.
    cell_begin[1] = 2;  // Block 0, place 1: index 2, then the places after it are empty at 3.
    cell_begin[grid::kCellPlacesPerBlock] = 0;  // Block 1, place 0: indexes 3 and 4, the others empty at 2.
    for (std::size_t place = 1; place < grid::kCellPlacesPerBlock; ++place) {
      cell_begin[grid::kCellPlacesPerBlock + place] = 2;
    }
    return cell_begin;
  }

  [[nodiscard]] ParticleFields ToFields() const {
    ParticleFields fields;
    fields.cell_blocks = {.first_block = 0, .block_count = static_cast<std::uint32_t>(kBlockCount)};
    fields.particle_count = id.size();
    fields.id = id.data();
    fields.position = position.data();
    fields.position_when_grouped = position.data();
    fields.velocity.for_next_step = velocity.data();
    fields.fitted_velocity_change = fitted_velocity_change.data();
    fields.mass = mass.data();
    fields.rest_volume = rest_volume.data();
    fields.volume_ratio = volume_ratio.data();
    fields.flags = flags.data();
    fields.size_level = size_level.data();
    fields.group_begin = group_begin.data();
    fields.cell_begin = cell_begin.data();
    return fields;
  }
};

bool ComputeIsSameFailure(const ParticlesFailure& first, const ParticlesFailure& second) {
  return first.error == second.error && first.material_index == second.material_index
      && first.particle_id == second.particle_id
      && std::bit_cast<std::uint64_t>(first.magnitude) == std::bit_cast<std::uint64_t>(second.magnitude);
}

TEST(ComputeValueFailureAt, GoodParticle_IsNoFailure) {
  const HandParticles particles;
  const ParticleFields fields = particles.ToFields();
  for (std::size_t index = 0; index < 5; ++index) {
    EXPECT_EQ(ComputeValueFailureAt(fields, index).error, ParticlesError::kNone);
  }
}

TEST(ComputeValueFailureAt, VectorNotFinite_NamesTheFirstEntryThatIsNot) {
  HandParticles particles;
  particles.velocity[1] = {.x = 1, .y = kInfinity, .z = kNaN};
  const ParticlesFailure failure = ComputeValueFailureAt(particles.ToFields(), 1);
  EXPECT_EQ(failure.error, ParticlesError::kBadInput);
  EXPECT_EQ(failure.particle_id, 4U);
  EXPECT_EQ(failure.magnitude, kInfinity);
}

TEST(ComputeValueFailureAt, FittedChangeNotFinite_IsIgnoredUnlessTheFlagIsSet) {
  HandParticles particles;
  particles.fitted_velocity_change[0].zz = kNaN;
  EXPECT_EQ(ComputeValueFailureAt(particles.ToFields(), 0).error, ParticlesError::kNone);
  particles.flags[0] = kCarriesFittedChange;
  const ParticlesFailure failure = ComputeValueFailureAt(particles.ToFields(), 0);
  EXPECT_EQ(failure.error, ParticlesError::kBadInput);
  EXPECT_EQ(failure.particle_id, 2U);
  EXPECT_TRUE(std::isnan(failure.magnitude));
}

TEST(ComputeValueFailureAt, MassZeroOrNegative_NamesTheMass) {
  HandParticles particles;
  particles.mass[2] = 0;
  EXPECT_EQ(ComputeValueFailureAt(particles.ToFields(), 2).magnitude, 0.0);
  particles.mass[2] = -3;
  EXPECT_EQ(ComputeValueFailureAt(particles.ToFields(), 2).magnitude, -3.0);
}

TEST(ComputeValueFailureAt, SizeLevelAtTheLimit_NamesTheSizeLevel) {
  HandParticles particles;
  particles.size_level[3] = ParticleSizeLevel{grid::kMaxSizeLevels};
  const ParticlesFailure failure = ComputeValueFailureAt(particles.ToFields(), 3);
  EXPECT_EQ(failure.error, ParticlesError::kBadInput);
  EXPECT_EQ(failure.magnitude, static_cast<double>(grid::kMaxSizeLevels));
}

// Expects the failure of particle 0 (id 2) to be kBadInput with the given magnitude, a NaN when `magnitude` is one.
void CheckBadInputOfParticleZero(const ParticleFields& fields, double magnitude) {
  const ParticlesFailure failure = ComputeValueFailureAt(fields, 0);
  EXPECT_EQ(failure.error, ParticlesError::kBadInput);
  EXPECT_EQ(failure.particle_id, 2U);
  if (std::isnan(magnitude)) {
    EXPECT_TRUE(std::isnan(failure.magnitude));
  } else {
    EXPECT_EQ(failure.magnitude, magnitude);
  }
}

// The next six tests give each value rule that no other test reaches one bad value on an otherwise good particle 0.
TEST(ComputeValueFailureAt, RestVolumeNotAboveZero_NamesTheRestVolume) {
  HandParticles particles;
  particles.rest_volume[0] = -1;
  CheckBadInputOfParticleZero(particles.ToFields(), -1.0);
}

TEST(ComputeValueFailureAt, VolumeRatioZero_NamesTheVolumeRatio) {
  HandParticles particles;
  particles.volume_ratio[0] = 0;
  CheckBadInputOfParticleZero(particles.ToFields(), 0.0);
}

TEST(ComputeValueFailureAt, PositionWhenGroupedNotFinite_NamesTheEntry) {
  const HandParticles particles;
  std::vector<Vec3> position_when_grouped = particles.position;
  position_when_grouped[0].z = kNaN;
  ParticleFields fields = particles.ToFields();
  fields.position_when_grouped = position_when_grouped.data();
  CheckBadInputOfParticleZero(fields, kNaN);
}

TEST(ComputeValueFailureAt, VelocityForThisStepNotFinite_NamesTheEntry) {
  const HandParticles particles;
  std::vector<Vec3> velocity_for_this_step = particles.velocity;
  velocity_for_this_step[0].y = kInfinity;
  ParticleFields fields = particles.ToFields();
  fields.velocity.for_this_step = velocity_for_this_step.data();
  CheckBadInputOfParticleZero(fields, kInfinity);
}

TEST(ComputeValueFailureAt, SpringyDeformationNotFinite_NamesTheEntry) {
  const HandParticles particles;
  std::vector<Mat3> springy_deformation(5, Mat3{});
  springy_deformation[0].yz = kNaN;
  ParticleFields fields = particles.ToFields();
  fields.springy_deformation = springy_deformation.data();
  CheckBadInputOfParticleZero(fields, kNaN);
}

TEST(ComputeValueFailureAt, PermanentVolumeChangeNotFinite_NamesTheValue) {
  const HandParticles particles;
  std::vector<double> permanent_volume_change(5, 0.0);
  permanent_volume_change[0] = kNaN;
  ParticleFields fields = particles.ToFields();
  fields.permanent_volume_change = permanent_volume_change.data();
  CheckBadInputOfParticleZero(fields, kNaN);
}

TEST(ComputeValueFailureAt, TwoRulesBroken_ReportsTheFirstInTheFixedOrder) {
  HandParticles particles;
  particles.rest_volume[0] = -1;
  particles.position[0] = {.x = kNaN, .y = 0, .z = 0};
  const ParticlesFailure failure = ComputeValueFailureAt(particles.ToFields(), 0);
  EXPECT_TRUE(std::isnan(failure.magnitude));
}

TEST(ComputeCellPlaceFailureAt, IdsNotAscending_NamesTheLaterIdWithTheEarlierAsMagnitude) {
  HandParticles particles;
  particles.id = {4, 4, 6, 1, 3};
  const ParticlesFailure failure = ComputeCellPlaceFailureAt(particles.ToFields(), 0);
  EXPECT_EQ(failure.error, ParticlesError::kBadInput);
  EXPECT_EQ(failure.particle_id, 4U);
  EXPECT_EQ(failure.magnitude, 4.0);
}

TEST(ComputeCellPlaceFailureAt, TwoFailuresInOnePlace_ReportsTheLowestIdNotTheFirstFound) {
  HandParticles particles;
  particles.id = {4, 2, 6, 1, 3};  // The id 2 is below the id 4 before it: an id failure, found second.
  particles.mass[0] = kNaN;  // The id 4 fails a value rule, found first.
  const ParticlesFailure failure = ComputeCellPlaceFailureAt(particles.ToFields(), 0);
  EXPECT_EQ(failure.particle_id, 2U);
  EXPECT_EQ(failure.magnitude, 4.0);
}

TEST(ComputeCellPlaceFailureAt, BothRulesBrokenByOneParticle_ReportsTheValueRule) {
  HandParticles particles;
  particles.id = {4, 2, 6, 1, 3};
  particles.mass[1] = kNaN;
  const ParticlesFailure failure = ComputeCellPlaceFailureAt(particles.ToFields(), 0);
  EXPECT_EQ(failure.particle_id, 2U);
  EXPECT_TRUE(std::isnan(failure.magnitude));
}

TEST(ComputeCellPlaceFailureAt, IdBelowTheLastOfTheCellPlaceBefore_IsNotAFailure) {
  HandParticles particles;
  // The id 1 starts cell place 1 of block 0 after the id 4; the id rule does not cross cell places.
  particles.id = {2, 4, 1, 3, 5};
  const ParticleFields fields = particles.ToFields();
  for (std::size_t cell_place = 0; cell_place < kCellPlaceCount; ++cell_place) {
    EXPECT_EQ(ComputeCellPlaceFailureAt(fields, cell_place).error, ParticlesError::kNone) << cell_place;
  }
}

// The lowest id that fails in any cell place of the results, or kNoFailingParticleId.
std::uint64_t FindLowestId(const std::vector<ParticlesFailure>& failures) {
  std::uint64_t lowest_id = kNoFailingParticleId;
  for (const ParticlesFailure& failure : failures) {
    if (failure.error != ParticlesError::kNone && failure.particle_id < lowest_id) {
      lowest_id = failure.particle_id;
    }
  }
  return lowest_id;
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ComputeCellPlaceFailureAt, EveryThreadInAnyOrder_GivesTheFailuresOfALoop) {
  HandParticles particles;
  particles.mass[1] = kNaN;  // Id 4, block 0 place 0.
  particles.mass[4] = -1;  // Id 3, block 1 place 0.
  const ParticleFields fields = particles.ToFields();
  std::vector<ParticlesFailure> expected(kCellPlaceCount);
  for (std::size_t cell_place = 0; cell_place < kCellPlaceCount; ++cell_place) {
    expected[cell_place] = ComputeCellPlaceFailureAt(fields, cell_place);
  }
  ASSERT_EQ(FindLowestId(expected), 3U);
  for (const grid::LaunchOrder order : grid::kLaunchOrders) {
    for (const std::size_t thread_count : {std::size_t{0}, std::size_t{3}}) {
      std::vector<ParticlesFailure> replayed(kCellPlaceCount);
      grid::ApplyEveryThreadOfLaunch(
          kCellPlaceCount,
          {.order = order, .thread_count = thread_count},
          [&](std::size_t cell_place) {
            replayed[cell_place] = ComputeCellPlaceFailureAt(fields, cell_place);
            return true;
          }
      );
      EXPECT_EQ(FindLowestId(replayed), 3U);
      for (std::size_t cell_place = 0; cell_place < kCellPlaceCount; ++cell_place) {
        EXPECT_TRUE(ComputeIsSameFailure(replayed[cell_place], expected[cell_place])) << cell_place;
      }
    }
  }
}

TEST(ComputeBlockAmountsAt, TwoParticles_SumsInGroupedOrder) {
  HandParticles particles;
  particles.mass = {2, 3, 4, 1, 1};
  particles.volume_ratio = {1, 0.5, 1, 1, 1};
  particles.velocity = {{.x = 1, .y = 0, .z = 0}, {.x = 0, .y = 1, .z = 0}, {.x = 0, .y = 0, .z = 1}, {}, {}};
  const ParticleAmounts amounts = ComputeBlockAmountsAt(particles.ToFields(), 0);
  EXPECT_EQ(amounts.mass, 9.0);
  EXPECT_EQ(amounts.rest_volume, 1.5);
  EXPECT_EQ(amounts.current_volume, 0.5 + 0.25 + 0.5);
  EXPECT_EQ(amounts.momentum.x, 2.0);
  EXPECT_EQ(amounts.momentum.y, 3.0);
  EXPECT_EQ(amounts.momentum.z, 4.0);
}

TEST(ComputeBlockAmountsAt, FourParticlesInOneBlock_IsOneRunningSum) {
  HandParticles particles;
  particles.id = {1, 2, 3, 4};
  particles.mass = {1e16, 1, -1e16, 1};
  particles.group_begin = {0, 4, 4};
  // The running sum is 1e16, 1e16, 0, 1. A tree over the particles gives (1e16 + 1) + (-1e16 + 1) = 0.
  EXPECT_EQ(ComputeBlockAmountsAt(particles.ToFields(), 0).mass, 1.0);
}

TEST(ComputeBlockAmountsAt, EmptyBlock_IsZero) {
  HandParticles particles;
  particles.group_begin = {0, 0, 5};
  const ParticleAmounts amounts = ComputeBlockAmountsAt(particles.ToFields(), 0);
  EXPECT_EQ(amounts.mass, 0.0);
  EXPECT_EQ(amounts.momentum.z, 0.0);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ComputeBlockAmountsAt, EveryThreadInAnyOrder_GivesTheAmountsOfALoop) {
  HandParticles particles;
  particles.mass = {1e16, 1, -1e16, 1, 0.1};
  const ParticleFields fields = particles.ToFields();
  std::vector<ParticleAmounts> expected(kBlockCount);
  for (std::size_t block = 0; block < kBlockCount; ++block) {
    expected[block] = ComputeBlockAmountsAt(fields, block);
  }
  for (const grid::LaunchOrder order : grid::kLaunchOrders) {
    for (const std::size_t thread_count : {std::size_t{0}, std::size_t{1}}) {
      std::vector<ParticleAmounts> replayed(kBlockCount);
      grid::ApplyEveryThreadOfLaunch(
          kBlockCount,
          {.order = order, .thread_count = thread_count},
          [&](std::size_t block) {
            replayed[block] = ComputeBlockAmountsAt(fields, block);
            return true;
          }
      );
      for (std::size_t block = 0; block < kBlockCount; ++block) {
        EXPECT_EQ(
            std::bit_cast<std::uint64_t>(replayed[block].mass),
            std::bit_cast<std::uint64_t>(expected[block].mass)
        );
        EXPECT_EQ(
            std::bit_cast<std::uint64_t>(replayed[block].momentum.x),
            std::bit_cast<std::uint64_t>(expected[block].momentum.x)
        );
      }
    }
  }
}

}  // namespace
}  // namespace fluidity::particles
