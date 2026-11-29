#include "fluidity/particles/adjust_particle_count_steps.h"

#include <gtest/gtest.h>

#include <array>
#include <cstdint>

#include "fluidity/base/mat3.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/split_and_merge_math.h"
#include "fluidity/particles/testing/particles_support.h"

namespace fluidity::particles {
namespace {

constexpr double kCellWidth = 1.0;

// Mass 8, rest volume 2, volume ratio 0.5, at {3.5, 3.5, 3.5} with velocity {1, 2, 3} and the counting matrix.
OneParticle BuildParent() {
  return {
      .position = {.x = 3.5, .y = 3.5, .z = 3.5},
      .velocity = {.x = 1, .y = 2, .z = 3},
      .fitted_velocity_change = {.xx = 1, .xy = 2, .xz = 3, .yx = 4, .yy = 5, .yz = 6, .zx = 7, .zy = 8, .zz = 9},
      .mass = 8,
      .rest_volume = 2,
      .volume_ratio = 0.5,
  };
}

// Every value of a particle, in the order position, velocity, fitted velocity change, mass, rest volume, volume ratio.
std::array<double, 18> ToArray(const OneParticle& particle) {
  const Mat3& change = particle.fitted_velocity_change;
  return {
      particle.position.x,
      particle.position.y,
      particle.position.z,
      particle.velocity.x,
      particle.velocity.y,
      particle.velocity.z,
      change.xx,
      change.xy,
      change.xz,
      change.yx,
      change.yy,
      change.yz,
      change.zx,
      change.zy,
      change.zz,
      particle.mass,
      particle.rest_volume,
      particle.volume_ratio,
  };
}

void CheckSameParticle(const OneParticle& actual, const OneParticle& expected) {
  EXPECT_EQ(ToArray(actual), ToArray(expected));
}

TEST(ComputeSplitGenerations, ParticleBelowCellSizeLevel_ByCellPosition) {
  constexpr int kSmallest = 2;
  // In the smallest cells: as many generations as the cell is smaller.
  EXPECT_EQ(ComputeSplitGenerations(ParticleSizeLevel{0}, grid::SizeLevel{2}, kSmallest), 2);
  EXPECT_EQ(ComputeSplitGenerations(ParticleSizeLevel{1}, grid::SizeLevel{2}, kSmallest), 1);
  // In any other cell: one generation, however far the particle is too large.
  EXPECT_EQ(ComputeSplitGenerations(ParticleSizeLevel{0}, grid::SizeLevel{1}, kSmallest), 1);
  EXPECT_EQ(ComputeSplitGenerations(ParticleSizeLevel{0}, grid::SizeLevel{1}, 3), 1);
  EXPECT_EQ(ComputeSplitGenerations(ParticleSizeLevel{0}, grid::SizeLevel{3}, 3), 3);
  EXPECT_EQ(ComputeSplitGenerations(ParticleSizeLevel{0}, grid::SizeLevel{2}, 3), 1);
}

TEST(ComputeSplitGenerations, ParticleAtOrAboveCellSizeLevel_IsZero) {
  EXPECT_EQ(ComputeSplitGenerations(ParticleSizeLevel{2}, grid::SizeLevel{2}, 2), 0);
  EXPECT_EQ(ComputeSplitGenerations(ParticleSizeLevel{1}, grid::SizeLevel{1}, 2), 0);
  EXPECT_EQ(ComputeSplitGenerations(ParticleSizeLevel{2}, grid::SizeLevel{0}, 2), 0);
}

TEST(ComputeDescendantCount, Generations_IsEightToThePower) {
  EXPECT_EQ(ComputeDescendantCount(0), 1U);
  EXPECT_EQ(ComputeDescendantCount(1), 8U);
  EXPECT_EQ(ComputeDescendantCount(2), 64U);
  EXPECT_EQ(ComputeDescendantCount(15), std::uint64_t{1} << 45U);
}

TEST(ComputeDescendant, OneGeneration_EqualsTheSplitChild) {
  const OneParticle parent = BuildParent();
  for (int child_index = 0; child_index < 8; ++child_index) {
    CheckSameParticle(
        ComputeDescendant(parent, kCellWidth, 1, static_cast<std::uint64_t>(child_index)),
        ComputeSplitChild(parent, ComputeSplitOffset(kCellWidth), child_index)
    );
  }
}

TEST(ComputeDescendant, TwoGenerations_EqualsSplitOfSplit) {
  const OneParticle parent = BuildParent();
  for (std::uint64_t descendant_index = 0; descendant_index < 64; ++descendant_index) {
    // The first generation's child index is the most significant octal digit.
    const auto first_child = static_cast<int>(descendant_index / 8);
    const auto second_child = static_cast<int>(descendant_index % 8);
    const OneParticle child = ComputeSplitChild(parent, ComputeSplitOffset(kCellWidth), first_child);
    const OneParticle grandchild = ComputeSplitChild(child, ComputeSplitOffset(kCellWidth * 0.5), second_child);
    CheckSameParticle(ComputeDescendant(parent, kCellWidth, 2, descendant_index), grandchild);
  }
}

TEST(ComputeDescendant, TwoGenerations_FirstDigitIsTheBiggerStep) {
  // Descendant 7 * 8 + 0 is the low corner of the high corner child: x is above the parent and below its child.
  const OneParticle parent = BuildParent();
  const OneParticle descendant = ComputeDescendant(parent, kCellWidth, 2, 7 * 8 + 0);
  const double offset = ComputeSplitOffset(kCellWidth);
  const double inner_offset = ComputeSplitOffset(kCellWidth * 0.5);
  EXPECT_EQ(descendant.position.x, (parent.position.x + offset) - inner_offset);
  EXPECT_EQ(descendant.position.y, (parent.position.y + offset) - inner_offset);
  EXPECT_EQ(descendant.mass, 8.0 / 64.0);
  EXPECT_EQ(descendant.rest_volume, 2.0 / 64.0);
  EXPECT_EQ(descendant.volume_ratio, 0.5);
}

TEST(ComputeParticleEnergy, MotionPlusFittedPart_IsHalfMassTimesBoth) {
  // m = 2, |v|^2 = 1 + 4 + 4 = 9, width 2 gives spread 1, and the identity has 3 ones in the sum of squares.
  const OneParticle particle = {
      .position = {.x = 0, .y = 0, .z = 0},
      .velocity = {.x = 1, .y = 2, .z = 2},
      .fitted_velocity_change = {.xx = 1, .xy = 0, .xz = 0, .yx = 0, .yy = 1, .yz = 0, .zx = 0, .zy = 0, .zz = 1},
      .mass = 2,
      .rest_volume = 1,
      .volume_ratio = 1,
  };
  EXPECT_EQ(ComputeParticleEnergy(particle, 2.0), 0.5 * 2.0 * (9.0 + 1.0 * 3.0));
}

// The energy, momentum and mass that descendants of generations 1 to 3 keep, for drawn values: the spread of the
// descendants supplies what their own width lacks, so it is true of every parent and not of chosen ones.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ComputeDescendant, DrawnParents_KeepTheirAmounts) {
  SplitMix64 generator{.state = kTestSeed};
  const auto draw = [&generator](double scale) {
    return ((2.0 * ComputeNextUnitDouble(generator)) - 1.0) * scale;
  };
  for (int parent_count = 0; parent_count < 12; ++parent_count) {
    const int generations = 1 + (parent_count % 3);
    const double cell_width = 0.3 + ComputeNextUnitDouble(generator);
    const OneParticle parent = {
        .position = {.x = draw(5), .y = draw(5), .z = draw(5)},
        .velocity = {.x = draw(2), .y = draw(2), .z = draw(2)},
        .fitted_velocity_change =
            {
                .xx = draw(3),
                .xy = draw(3),
                .xz = draw(3),
                .yx = draw(3),
                .yy = draw(3),
                .yz = draw(3),
                .zx = draw(3),
                .zy = draw(3),
                .zz = draw(3),
            },
        .mass = 1.0 + ComputeNextUnitDouble(generator),
        .rest_volume = 0.1 + ComputeNextUnitDouble(generator),
        .volume_ratio = 0.5 + ComputeNextUnitDouble(generator),
    };
    double descendant_width = cell_width;
    for (int generation = 0; generation < generations; ++generation) {
      descendant_width *= 0.5;
    }
    double mass = 0;
    double rest_volume = 0;
    Vec3 momentum{};
    Vec3 first_moment{};
    double energy = 0;
    for (std::uint64_t index = 0; index < ComputeDescendantCount(generations); ++index) {
      const OneParticle descendant = ComputeDescendant(parent, cell_width, generations, index);
      mass += descendant.mass;
      rest_volume += descendant.rest_volume;
      momentum = momentum + descendant.velocity * descendant.mass;
      first_moment = first_moment + descendant.position * descendant.mass;
      energy += ComputeParticleEnergy(descendant, descendant_width);
    }
    const double parent_energy = ComputeParticleEnergy(parent, cell_width);
    EXPECT_NEAR(mass, parent.mass, 1e-13 * parent.mass);
    EXPECT_NEAR(rest_volume, parent.rest_volume, 1e-13 * parent.rest_volume);
    EXPECT_NEAR(momentum.x, parent.mass * parent.velocity.x, 1e-13 * parent.mass * 2);
    EXPECT_NEAR(momentum.y, parent.mass * parent.velocity.y, 1e-13 * parent.mass * 2);
    EXPECT_NEAR(momentum.z, parent.mass * parent.velocity.z, 1e-13 * parent.mass * 2);
    EXPECT_NEAR(first_moment.x, parent.mass * parent.position.x, 1e-13 * parent.mass * 5);
    EXPECT_NEAR(energy, parent_energy, 1e-13 * parent_energy);
  }
}

}  // namespace
}  // namespace fluidity::particles
