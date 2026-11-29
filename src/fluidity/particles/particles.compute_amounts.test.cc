#include "fluidity/particles/particles.h"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <vector>

#include "fluidity/base/vec3.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles_error.h"

namespace fluidity::particles {
namespace {

// Particles written by hand and grouped by block, with the arrays ComputeAmounts reads.
struct HandAmountsParticles {
  std::vector<double> mass;
  std::vector<double> rest_volume;
  std::vector<double> volume_ratio;
  std::vector<Vec3> velocity;
  std::vector<std::uint64_t> group_begin;  // One entry for each block, then the count.

  [[nodiscard]] ParticleFields ToFields() const {
    ParticleFields fields;
    fields.cell_blocks = {.first_block = 0, .block_count = static_cast<std::uint32_t>(group_begin.size() - 1)};
    fields.particle_count = mass.size();
    fields.mass = mass.data();
    fields.rest_volume = rest_volume.data();
    fields.volume_ratio = volume_ratio.data();
    fields.velocity.for_next_step = velocity.data();
    fields.group_begin = group_begin.data();
    return fields;
  }
};

// Three particles on two blocks, every number exact in a double: masses 1.5, 2.5 and 4 kg, rest volumes 0.5, 0.25 and
// 1 m3, volume ratios 1, 2 and 0.5, velocities {1, 2, 3}, {-1, 0, 2} and {0, 4, 0} m/s. Block 0 holds the first two.
HandAmountsParticles BuildThreeOnTwoBlocks() {
  return {
      .mass = {1.5, 2.5, 4},
      .rest_volume = {0.5, 0.25, 1},
      .volume_ratio = {1, 2, 0.5},
      .velocity = {{.x = 1, .y = 2, .z = 3}, {.x = -1, .y = 0, .z = 2}, {.x = 0, .y = 4, .z = 0}},
      .group_begin = {0, 2, 3},
  };
}

TEST(ComputeAmounts, ThreeParticlesTwoBlocks_SumsByHand) {
  const HandAmountsParticles particles = BuildThreeOnTwoBlocks();
  const std::expected<ParticleAmounts, ParticlesFailure> amounts = ComputeAmounts(particles.ToFields());
  ASSERT_TRUE(amounts.has_value());
  EXPECT_EQ(amounts->mass, 8.0);
  EXPECT_EQ(amounts->rest_volume, 1.75);
  EXPECT_EQ(amounts->current_volume, 1.5);  // 0.5 + 0.5 + 0.5.
  EXPECT_EQ(amounts->momentum.x, -1.0);  // 1.5 - 2.5 + 0.
  EXPECT_EQ(amounts->momentum.y, 19.0);  // 3 + 0 + 16.
  EXPECT_EQ(amounts->momentum.z, 9.5);  // 4.5 + 5 + 0.
}

TEST(ComputeAmountsPerBlock, ThreeParticlesTwoBlocks_GivesOnePartialForEachBlock) {
  const HandAmountsParticles particles = BuildThreeOnTwoBlocks();
  std::array<ParticleAmounts, 2> per_block;
  ASSERT_TRUE(ComputeAmountsPerBlock(particles.ToFields(), per_block).has_value());
  EXPECT_EQ(per_block[0].mass, 4.0);
  EXPECT_EQ(per_block[0].rest_volume, 0.75);
  EXPECT_EQ(per_block[0].current_volume, 1.0);
  EXPECT_EQ(per_block[0].momentum.x, -1.0);
  EXPECT_EQ(per_block[0].momentum.y, 3.0);
  EXPECT_EQ(per_block[0].momentum.z, 9.5);
  EXPECT_EQ(per_block[1].mass, 4.0);
  EXPECT_EQ(per_block[1].momentum.y, 16.0);
  EXPECT_EQ(per_block[1].momentum.z, 0.0);
}

TEST(ComputeAmounts, PerBlockThenTree_NotOneRunningSum) {
  const HandAmountsParticles particles = {
      .mass = {1e16, 1, -1e16, 1},
      .rest_volume = {1e16, 1, -1e16, 1},
      .volume_ratio = {1, 1, 1, 1},
      .velocity = std::vector<Vec3>(4, {.x = 0, .y = 0, .z = 0}),
      .group_begin = {0, 1, 2, 3, 4},  // One particle for each of four blocks.
  };
  double running_sum = 0;
  for (const double mass : particles.mass) {
    running_sum += mass;
  }
  EXPECT_EQ(running_sum, 1.0);  // What one sum over the particles would give.
  const std::expected<ParticleAmounts, ParticlesFailure> amounts = ComputeAmounts(particles.ToFields());
  ASSERT_TRUE(amounts.has_value());
  EXPECT_EQ(amounts->mass, 0.0);  // (1e16 + 1) + (-1e16 + 1): two pair sums, then 1e16 + -1e16.
  EXPECT_EQ(amounts->rest_volume, 0.0);
}

TEST(ComputeAmounts, OneBlockOfFourParticles_IsOneRunningSum) {
  const HandAmountsParticles particles = {
      .mass = {1e16, 1, -1e16, 1},
      .rest_volume = {1e16, 1, -1e16, 1},
      .volume_ratio = {1, 1, 1, 1},
      .velocity = std::vector<Vec3>(4, {.x = 0, .y = 0, .z = 0}),
      .group_begin = {0, 4},  // All four particles in one block.
  };
  const std::expected<ParticleAmounts, ParticlesFailure> amounts = ComputeAmounts(particles.ToFields());
  ASSERT_TRUE(amounts.has_value());
  // The running sum is 1e16, 1e16, 0, 1. A tree over the particles gives (1e16 + 1) + (-1e16 + 1) = 0.
  EXPECT_EQ(amounts->mass, 1.0);
  EXPECT_EQ(amounts->rest_volume, 1.0);
}

TEST(ComputeAmounts, RangeWithNoBlock_IsZero) {
  const std::vector<std::uint64_t> group_begin = {0};
  ParticleFields fields;
  fields.group_begin = group_begin.data();
  const std::expected<ParticleAmounts, ParticlesFailure> amounts = ComputeAmounts(fields);
  ASSERT_TRUE(amounts.has_value());
  EXPECT_EQ(amounts->mass, 0.0);
  EXPECT_EQ(amounts->momentum.z, 0.0);
}

TEST(ComputeAmounts, NaNMass_IsNaNNotAFailure) {
  HandAmountsParticles particles = BuildThreeOnTwoBlocks();
  particles.mass[1] = std::nan("");
  const std::expected<ParticleAmounts, ParticlesFailure> amounts = ComputeAmounts(particles.ToFields());
  ASSERT_TRUE(amounts.has_value());
  EXPECT_TRUE(std::isnan(amounts->mass));
  EXPECT_EQ(amounts->rest_volume, 1.75);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ComputeAmountsPerBlock, WrongSpanSize_IsBadInput) {
  const HandAmountsParticles particles = BuildThreeOnTwoBlocks();
  const ParticleAmounts marker = {.mass = 7};
  for (const std::size_t size : {std::size_t{1}, std::size_t{3}}) {
    std::vector<ParticleAmounts> per_block(size, marker);
    const std::expected<void, ParticlesFailure> result = ComputeAmountsPerBlock(particles.ToFields(), per_block);
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().error, ParticlesError::kBadInput);
    EXPECT_EQ(result.error().magnitude, static_cast<double>(size));
    for (const ParticleAmounts& amounts : per_block) {
      EXPECT_EQ(amounts.mass, 7.0);
    }
  }
}

}  // namespace
}  // namespace fluidity::particles
