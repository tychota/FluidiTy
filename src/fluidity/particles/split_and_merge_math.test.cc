#include "fluidity/particles/split_and_merge_math.h"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <vector>

#include "fluidity/base/mat3.h"
#include "fluidity/base/vec3.h"
#include "fluidity/particles/testing/split_and_merge_cases.h"

namespace fluidity::particles {
namespace {

// The matrix with the entries of the three lines {xx, xy, xz}, {yx, yy, yz}, {zx, zy, zz} typed in order.
constexpr Mat3 kCountingChange = {.xx = 1, .xy = 2, .xz = 3, .yx = 4, .yy = 5, .yz = 6, .zx = 7, .zy = 8, .zz = 9};

// Rotation about z at 1 rad/s: v = C r gives (-r.y, r.x, 0).
constexpr Mat3 kRotationAboutZ = {.xx = 0, .xy = -1, .xz = 0, .yx = 1, .yy = 0, .yz = 0, .zx = 0, .zy = 0, .zz = 0};

std::vector<OneParticle> BuildEightChildren(const OneParticle& parent, double split_offset) {
  std::vector<OneParticle> children;
  children.reserve(8);
  for (int child_index = 0; child_index < 8; ++child_index) {
    children.push_back(ComputeSplitChild(parent, split_offset, child_index));
  }
  return children;
}

// Mass 8, rest volume 2, volume ratio 0.5, at the origin with velocity {1, 2, 3}, a cell width of 1.
OneParticle BuildParent(Mat3 fitted_velocity_change) {
  return {
      .position = {.x = 0, .y = 0, .z = 0},
      .velocity = {.x = 1, .y = 2, .z = 3},
      .fitted_velocity_change = fitted_velocity_change,
      .mass = 8,
      .rest_volume = 2,
      .volume_ratio = 0.5,
  };
}

void CheckNearRelative(double actual, double expected, double relative_tolerance) {
  EXPECT_NEAR(actual, expected, relative_tolerance * std::abs(expected)) << expected;
}

TEST(ComputeSplitOffset, UnitCell_IsRootThreeOverFour) {
  // sqrt(1/4 - 1/16) = sqrt(3/16) = sqrt(3) / 4.
  const double expected = 0.4330127018922193;
  const double ulp = std::nextafter(expected, 1.0) - expected;
  EXPECT_LE(std::abs(ComputeSplitOffset(1.0) - expected), ulp);
}

// The mass, rest volume and volume ratio of a particle.
std::array<double, 3> ToArray(const OneParticle& particle) {
  return {particle.mass, particle.rest_volume, particle.volume_ratio};
}

// The three entries of a vector.
std::array<double, 3> ToArray(Vec3 vector) {
  return {vector.x, vector.y, vector.z};
}

TEST(ComputeSplitChild, EightChildren_KeepAmounts) {
  OneParticle parent = BuildParent(kCountingChange);
  parent.rest_volume = 2;
  const std::vector<OneParticle> children = BuildEightChildren(parent, ComputeSplitOffset(1.0));
  double mass_sum = 0;
  double rest_volume_sum = 0;
  double current_volume_sum = 0;
  for (const OneParticle& child : children) {
    // 8 / 8 = 1 kg and 2 / 8 = 0.25 m3 each, exact in binary; the volume ratio 0.5 is copied.
    EXPECT_EQ(ToArray(child), (std::array<double, 3>{1.0, 0.25, 0.5}));
    mass_sum += child.mass;
    rest_volume_sum += child.rest_volume;
    current_volume_sum += child.rest_volume * child.volume_ratio;
  }
  EXPECT_EQ(mass_sum, 8.0);
  EXPECT_EQ(rest_volume_sum, 2.0);
  EXPECT_EQ(current_volume_sum, 1.0);  // 2 * 0.5.
}

TEST(ComputeSplitChild, EightChildren_PlacedAtSignedOffsets) {
  const OneParticle parent = BuildParent(kCountingChange);
  const double offset = 0.5;
  // Child 5 is bit 0 and bit 2 set: x high, y low, z high.
  const OneParticle child = ComputeSplitChild(parent, offset, 5);
  EXPECT_EQ(child.position.x, 0.5);
  EXPECT_EQ(child.position.y, -0.5);
  EXPECT_EQ(child.position.z, 0.5);
  // v + C d with d = {0.5, -0.5, 0.5}: x 1 + (0.5 - 1 + 1.5) = 2, y 2 + (2 - 2.5 + 3) = 4.5, z 3 + (3.5 - 4 + 4.5) = 7.
  EXPECT_EQ(child.velocity.x, 2.0);
  EXPECT_EQ(child.velocity.y, 4.5);
  EXPECT_EQ(child.velocity.z, 7.0);
}

TEST(ComputeSplitChild, EightChildren_KeepMomentum) {
  const OneParticle parent = BuildParent(kCountingChange);
  const std::vector<OneParticle> children = BuildEightChildren(parent, ComputeSplitOffset(1.0));
  // The offsets sum to zero, so sum m_k v_k = 8 * {1, 2, 3}.
  Vec3 momentum{};
  for (const OneParticle& child : children) {
    momentum = momentum + child.velocity * child.mass;
  }
  CheckNearRelative(momentum.x, 8.0, 1e-14);
  CheckNearRelative(momentum.y, 16.0, 1e-14);
  CheckNearRelative(momentum.z, 24.0, 1e-14);
}

TEST(ComputeSplitChild, EightChildren_KeepAngularMomentumAndEnergy) {
  // Rigid rotation about z. L = m width^2 / 4 * (C.yx - C.xy) = 8 * 0.25 * (1 + 1) = 4 about z; v at the origin
  // adds nothing. Energy = 4 * (14 + 0.25 * 2) = 58.
  const OneParticle rotating_parent = BuildParent(kRotationAboutZ);
  const std::vector<OneParticle> rotating_children = BuildEightChildren(rotating_parent, ComputeSplitOffset(1.0));
  const Vec3 parent_momentum = ComputeReferenceAngularMomentum({rotating_parent}, 1.0);
  EXPECT_NEAR(parent_momentum.z, 4.0, 1e-15);
  const Vec3 rotating_children_momentum = ComputeReferenceAngularMomentum(rotating_children, 0.5);
  EXPECT_NEAR(rotating_children_momentum.x, 0.0, 1e-13);
  EXPECT_NEAR(rotating_children_momentum.y, 0.0, 1e-13);
  CheckNearRelative(rotating_children_momentum.z, 4.0, 1e-13);
  CheckNearRelative(ComputeReferenceEnergy(rotating_parent, 1.0), 58.0, 1e-15);
  CheckNearRelative(ComputeReferenceEnergySum(rotating_children, 0.5), 58.0, 1e-13);

  // General change C = {1,2,3},{4,5,6},{7,8,9}: L = 8 * 0.25 * {8 - 6, 3 - 7, 4 - 2} = {4, -8, 4}.
  // Energy = 4 * (14 + 0.25 * 285) = 341.
  const OneParticle general_parent = BuildParent(kCountingChange);
  const std::vector<OneParticle> general_children = BuildEightChildren(general_parent, ComputeSplitOffset(1.0));
  const Vec3 general_children_momentum = ComputeReferenceAngularMomentum(general_children, 0.5);
  CheckNearRelative(general_children_momentum.x, 4.0, 1e-13);
  CheckNearRelative(general_children_momentum.y, -8.0, 1e-13);
  CheckNearRelative(general_children_momentum.z, 4.0, 1e-13);
  CheckNearRelative(ComputeReferenceEnergy(general_parent, 1.0), 341.0, 1e-15);
  CheckNearRelative(ComputeReferenceEnergySum(general_children, 0.5), 341.0, 1e-13);
}

TEST(ComputeSplitChild, QuarterWidthOffset_WouldLoseEnergy) {
  // The offset H/4 = 0.25 instead of sqrt(3)/4: the sum of |v_k|^2 is 112 + 8 * 2 * 0.0625 = 113, not 115, so the
  // energy is 0.5 * 113 + 0.5 = 57, strictly below the parent's 58.
  const OneParticle parent = BuildParent(kRotationAboutZ);
  const std::vector<OneParticle> children = BuildEightChildren(parent, 0.25);
  const double children_energy = ComputeReferenceEnergySum(children, 0.5);
  EXPECT_LT(children_energy, ComputeReferenceEnergy(parent, 1.0));
  EXPECT_NEAR(children_energy, 57.0, 1e-12);
}

OneParticle BuildOneKilogramAt(double position_x, double velocity_x, Mat3 fitted_velocity_change) {
  return {
      .position = {.x = position_x, .y = 0, .z = 0},
      .velocity = {.x = velocity_x, .y = 0, .z = 0},
      .fitted_velocity_change = fitted_velocity_change,
      .mass = 1,
      .rest_volume = 1,
      .volume_ratio = 1,
  };
}

TEST(ComputeMergedParticle, TwoEqual_MeanAndSum) {
  // h = 1: spread(h) = 1/4, spread(2h) = 1. w = 1/2 each, so r = -0.25 and +0.25 and S.xx = 2 * 0.5 * 0.0625 = 0.0625.
  // gap = 3/4 - 0.0625 = 0.6875. C*.xx = ((-1)(-0.25) + (1)(0.25)) / (2 * 1) = 0.25. Energy before 2 * 0.5 = 1,
  // after 1 * (1 * 0.25^2) = 0.0625, lost 0.9375.
  const std::array<OneParticle, 2> particles = {
      BuildOneKilogramAt(-0.25, -1, Mat3{}),
      BuildOneKilogramAt(0.25, 1, Mat3{}),
  };
  const MergedParticle merged = ComputeMergedParticle(particles.data(), 2, 1.0);
  EXPECT_NEAR(merged.particle.mass, 2.0, 1e-14);
  EXPECT_NEAR(merged.particle.rest_volume, 2.0, 1e-14);
  EXPECT_NEAR(merged.particle.volume_ratio, 1.0, 1e-14);
  EXPECT_NEAR(merged.particle.position.x, 0.0, 1e-14);
  EXPECT_NEAR(merged.particle.velocity.x, 0.0, 1e-14);
  EXPECT_NEAR(merged.particle.fitted_velocity_change.xx, 0.25, 1e-14);
  EXPECT_NEAR(merged.particle.fitted_velocity_change.xy, 0.0, 1e-14);
  EXPECT_NEAR(merged.particle.fitted_velocity_change.yx, 0.0, 1e-14);
  EXPECT_NEAR(merged.particle.fitted_velocity_change.zz, 0.0, 1e-14);
  EXPECT_NEAR(merged.gap, 0.6875, 1e-14);
  EXPECT_NEAR(merged.kinetic_energy_lost, 0.9375, 1e-14);
}

OneParticle BuildOneKilogramAtPosition(Vec3 position) {
  return {
      .position = position,
      .velocity = {.x = 0, .y = 0, .z = 0},
      .fitted_velocity_change = Mat3{},
      .mass = 1,
      .rest_volume = 1,
      .volume_ratio = 1,
  };
}

TEST(ComputeMergedParticle, Gap_UsesTheLargestRowSumWithAbsoluteOffDiagonalEntries) {
  // h = 1, two 1 kg particles (w = 1/2) at +-(0, 0.25, 0.25): r r^T has 0.0625 in yy, zz, yz and zy, so
  // S.yy = S.zz = S.yz = 2 * 0.5 * 0.0625 = 0.0625. The row sum of x is 0, the row sums of y and z are
  // 0.0625 + 0.0625 = 0.125.
  // gap = 3/4 - 0.125 = 0.625. A gap from the diagonal alone would be 0.6875 and one from the row sum of x alone 0.75.
  const std::array<OneParticle, 2> same_sign = {
      BuildOneKilogramAtPosition({.x = 0, .y = -0.25, .z = -0.25}),
      BuildOneKilogramAtPosition({.x = 0, .y = 0.25, .z = 0.25}),
  };
  EXPECT_NEAR(ComputeMergedParticle(same_sign.data(), 2, 1.0).gap, 0.625, 1e-14);
  // At +-(0, 0.25, -0.25) S.yz = -0.0625: the entry enters as 0.0625, so the gap is 0.625 again. Without the
  // absolute value the row would sum to 0.0625 - 0.0625 = 0 and the gap would be 0.75.
  const std::array<OneParticle, 2> opposite_sign = {
      BuildOneKilogramAtPosition({.x = 0, .y = -0.25, .z = 0.25}),
      BuildOneKilogramAtPosition({.x = 0, .y = 0.25, .z = -0.25}),
  };
  EXPECT_NEAR(ComputeMergedParticle(opposite_sign.data(), 2, 1.0).gap, 0.625, 1e-14);
  // One row sum is the largest, with no tie. Two 1 kg particles at h = 1 at +-(0.25, 0.125, 0.125) give
  // S.xx = 0.0625, S.yy = S.zz = S.yz = 0.015625, S.xy = S.xz = 0.03125. The row sum of x is 0.0625 + 0.03125 +
  // 0.03125 = 0.125 and the others are 0.0625, so the gap is 0.625. The cases for y and z are the same by symmetry.
  // For y, S.yy = 0.0625, S.xy = S.yz = 0.03125, S.xz = 0.015625: the row sum of y is 0.125, those of x and z are
  // 0.0625. A slip `yy + |xy| + |xz|` gives 0.640625 and `zz` for `yy` gives 0.671875, so both fail.
  const std::vector<Vec3> single_largest_offsets = {
      {.x = 0.25, .y = 0.125, .z = 0.125},
      {.x = 0.125, .y = 0.25, .z = 0.125},
      {.x = 0.125, .y = 0.125, .z = 0.25},
      // Flipped sign: S.xz = -0.015625 and S.yz = -0.03125 enter as absolute values, so the row sum of y is 0.125.
      {.x = 0.125, .y = 0.25, .z = -0.125},
  };
  for (const Vec3& offset : single_largest_offsets) {
    const std::array<OneParticle, 2> pair = {
        BuildOneKilogramAtPosition({.x = -offset.x, .y = -offset.y, .z = -offset.z}),
        BuildOneKilogramAtPosition(offset),
    };
    EXPECT_NEAR(ComputeMergedParticle(pair.data(), 2, 1.0).gap, 0.625, 1e-14);
  }
}

TEST(ComputeMergedParticle, MergeEnergy_TwoFasterParticles) {
  // Velocity -2 and +2: C*.xx = ((-2)(-0.25) + (2)(0.25)) / 2 = 0.5. Energy before 2 * (0.5 * 1 * 4) = 4, after
  // 1 * (1 * 0.5^2) = 0.25, so 3.75 J is lost.
  const std::array<OneParticle, 2> particles = {
      BuildOneKilogramAt(-0.25, -2, Mat3{}),
      BuildOneKilogramAt(0.25, 2, Mat3{}),
  };
  const MergedParticle merged = ComputeMergedParticle(particles.data(), 2, 1.0);
  EXPECT_NEAR(merged.particle.fitted_velocity_change.xx, 0.5, 1e-14);
  EXPECT_NEAR(ComputeReferenceEnergySum({particles[0], particles[1]}, 1.0), 4.0, 1e-14);
  EXPECT_NEAR(ComputeReferenceEnergy(merged.particle, 2.0), 0.25, 1e-14);
  EXPECT_NEAR(merged.kinetic_energy_lost, 3.75, 1e-14);
}

TEST(ComputeMergedParticle, ScaledCell_DividesByTheMergedSpread) {
  // h = 2: spread(h) = 1, spread(2h) = 4. r = -0.5 and +0.5, so S.xx = 0.25 / 4 = 0.0625 and the gap is 0.6875 again.
  // C*.xx = ((-1)(-0.5) + (1)(0.5)) / (2 * 4) = 0.125. A missing division by spread(2h) would give 0.5 or 1.
  const std::array<OneParticle, 2> particles = {
      BuildOneKilogramAt(-0.5, -1, Mat3{}),
      BuildOneKilogramAt(0.5, 1, Mat3{}),
  };
  const MergedParticle merged = ComputeMergedParticle(particles.data(), 2, 2.0);
  EXPECT_NEAR(merged.particle.fitted_velocity_change.xx, 0.125, 1e-14);
  EXPECT_NEAR(merged.gap, 0.6875, 1e-14);
  // Energy before 2 * 0.5 * 1 = 1, after 1 * (4 * 0.125^2) = 0.0625.
  EXPECT_NEAR(merged.kinetic_energy_lost, 0.9375, 1e-14);
}

TEST(ComputeMergedParticle, MergedChangeWithoutSpreadRatio_IsRejected) {
  // Both particles are at rest with C.xx = 4, h = 1. C* = 0 + spread(h) / spread(2h) * (4) = 0.25 * 4 = 1. Without
  // the ratio C* would stay 4. Energy before 2 * (0.5 * 0.25 * 16) = 4, after 1 * (1 * 1^2) = 1: lost 3.
  const Mat3 stretch = {.xx = 4, .xy = 0, .xz = 0, .yx = 0, .yy = 0, .yz = 0, .zx = 0, .zy = 0, .zz = 0};
  const std::array<OneParticle, 2> particles = {
      BuildOneKilogramAt(-0.25, 0, stretch),
      BuildOneKilogramAt(0.25, 0, stretch),
  };
  const MergedParticle merged = ComputeMergedParticle(particles.data(), 2, 1.0);
  EXPECT_NEAR(merged.particle.fitted_velocity_change.xx, 1.0, 1e-14);
  EXPECT_NEAR(merged.kinetic_energy_lost, 3.0, 1e-14);
}

TEST(ComputeMergedParticle, SplitThenMerge_GivesParentBack) {
  OneParticle parent = BuildParent(kCountingChange);
  parent.position = {.x = 0.5, .y = -0.25, .z = 1.0};
  const double parent_width = 1.0;
  const std::vector<OneParticle> children = BuildEightChildren(parent, ComputeSplitOffset(parent_width));
  const MergedParticle merged = ComputeMergedParticle(children.data(), 8, 0.5);
  // The offsets are +-sqrt(3)/4 on every axis: S.aa = 0.1875 / 0.25 = 0.75, S.ab = 0, so the gap is 0.75 - 0.75 = 0.
  // C* = sum w (C r) r^T / spread(H) + spread(H/2) / spread(H) * C = 0.1875 C / 0.25 + 0.25 C = C.
  EXPECT_NEAR(merged.gap, 0.0, 1e-14);
  EXPECT_NEAR(merged.kinetic_energy_lost, 0.0, 1e-13 * 341.0);
  CheckNearRelative(merged.particle.position.x, 0.5, 1e-13);
  CheckNearRelative(merged.particle.position.y, -0.25, 1e-13);
  CheckNearRelative(merged.particle.position.z, 1.0, 1e-13);
  CheckNearRelative(merged.particle.velocity.x, 1.0, 1e-13);
  CheckNearRelative(merged.particle.velocity.y, 2.0, 1e-13);
  CheckNearRelative(merged.particle.velocity.z, 3.0, 1e-13);
  CheckNearRelative(merged.particle.fitted_velocity_change.xx, 1.0, 1e-13);
  CheckNearRelative(merged.particle.fitted_velocity_change.xy, 2.0, 1e-13);
  CheckNearRelative(merged.particle.fitted_velocity_change.xz, 3.0, 1e-13);
  CheckNearRelative(merged.particle.fitted_velocity_change.yx, 4.0, 1e-13);
  CheckNearRelative(merged.particle.fitted_velocity_change.yy, 5.0, 1e-13);
  CheckNearRelative(merged.particle.fitted_velocity_change.yz, 6.0, 1e-13);
  CheckNearRelative(merged.particle.fitted_velocity_change.zx, 7.0, 1e-13);
  CheckNearRelative(merged.particle.fitted_velocity_change.zy, 8.0, 1e-13);
  CheckNearRelative(merged.particle.fitted_velocity_change.zz, 9.0, 1e-13);
  EXPECT_NEAR(merged.particle.mass, 8.0, 1e-13);
  EXPECT_NEAR(merged.particle.rest_volume, 2.0, 1e-13);
  EXPECT_NEAR(merged.particle.volume_ratio, 0.5, 1e-13);
}

TEST(ComputeMergedParticle, KeepsEachIngredientVolume) {
  // Particles (rest volume, volume ratio): (1, 1), (2, 0.5), (0.5, 4), so current volumes 1, 1, 2 (sum 4).
  // Fractions per particle: {0.5, 0.5, 0}, {0, 0.5, 0.5}, {0.25, 0.25, 0.5}.
  // Ingredient volumes: 0.5 + 0 + 0.5 = 1, 0.5 + 0.5 + 0.5 = 1.5, 0 + 0.5 + 1 = 1.5. Merged fractions 1/4, 3/8, 3/8.
  const std::array<double, 9> fractions = {0.5, 0.5, 0, 0, 0.5, 0.5, 0.25, 0.25, 0.5};
  const std::array<double, 3> current_volumes = {1, 1, 2};
  std::array<double, 3> merged{};
  ComputeMergedFractions(fractions.data(), current_volumes.data(), 3, 3, merged.data());
  EXPECT_NEAR(merged[0], 0.25, 1e-14);
  EXPECT_NEAR(merged[1], 0.375, 1e-14);
  EXPECT_NEAR(merged[2], 0.375, 1e-14);
  // Each ingredient volume is kept: merged fraction * the merged current volume (4).
  EXPECT_NEAR(merged[0] * 4.0, 1.0, 1e-14);
  EXPECT_NEAR(merged[1] * 4.0, 1.5, 1e-14);
  EXPECT_NEAR(merged[2] * 4.0, 1.5, 1e-14);
}

TEST(ComputeMergedParticle, ThreeParticles_CurrentVolumeRatio) {
  // Same three particles: rest volume 3.5, current volume 4, so the merged volume ratio is 4 / 3.5.
  std::array<OneParticle, 3> particles = {
      BuildOneKilogramAt(-0.25, 0, Mat3{}),
      BuildOneKilogramAt(0.0, 0, Mat3{}),
      BuildOneKilogramAt(0.25, 0, Mat3{}),
  };
  particles[0].rest_volume = 1;
  particles[0].volume_ratio = 1;
  particles[1].rest_volume = 2;
  particles[1].volume_ratio = 0.5;
  particles[2].rest_volume = 0.5;
  particles[2].volume_ratio = 4;
  const MergedParticle merged = ComputeMergedParticle(particles.data(), 3, 1.0);
  EXPECT_NEAR(merged.particle.rest_volume, 3.5, 1e-14);
  EXPECT_NEAR(merged.particle.volume_ratio, 4.0 / 3.5, 1e-14);
}

// Five particles with values typed by hand, binary exact positions (multiples of 1/16) and a small cell width of 1.
std::array<OneParticle, 5> BuildFiveParticles(double shift_x) {
  std::array<OneParticle, 5> particles{};
  particles[0] = {
      .position = {.x = shift_x + 0.0, .y = 0.0, .z = 0.0},
      .velocity = {.x = 1.0, .y = -0.5, .z = 2.0},
      .fitted_velocity_change = kCountingChange,
      .mass = 1.0,
      .rest_volume = 1.0,
      .volume_ratio = 1.0,
  };
  particles[1] = {
      .position = {.x = shift_x + 0.25, .y = -0.0625, .z = 0.125},
      .velocity = {.x = -1.5, .y = 0.25, .z = 0.5},
      .fitted_velocity_change = kRotationAboutZ,
      .mass = 2.0,
      .rest_volume = 2.0,
      .volume_ratio = 0.5,
  };
  particles[2] = {
      .position = {.x = shift_x + -0.125, .y = 0.1875, .z = -0.0625},
      .velocity = {.x = 0.0, .y = 1.0, .z = -1.0},
      .fitted_velocity_change = Mat3{},
      .mass = 0.5,
      .rest_volume = 0.5,
      .volume_ratio = 2.0,
  };
  particles[3] = {
      .position = {.x = shift_x + 0.0625, .y = 0.25, .z = 0.25},
      .velocity = {.x = 2.0, .y = 0.0, .z = 0.75},
      .fitted_velocity_change = kCountingChange * 0.5,
      .mass = 1.5,
      .rest_volume = 1.0,
      .volume_ratio = 1.0,
  };
  particles[4] = {
      .position = {.x = shift_x + -0.1875, .y = -0.25, .z = 0.1875},
      .velocity = {.x = -0.5, .y = -1.0, .z = 1.5},
      .fitted_velocity_change = kRotationAboutZ * 2.0,
      .mass = 1.0,
      .rest_volume = 1.0,
      .volume_ratio = 1.0,
  };
  return particles;
}

TEST(ComputeMergedParticle, KeepsAngularMomentum) {
  const std::array<OneParticle, 5> particles = BuildFiveParticles(0.0);
  const MergedParticle merged = ComputeMergedParticle(particles.data(), 5, 1.0);
  const Vec3 before =
      ComputeReferenceAngularMomentum(std::vector<OneParticle>(particles.begin(), particles.end()), 1.0);
  const Vec3 after = ComputeReferenceAngularMomentum({merged.particle}, 2.0);
  CheckNearRelative(after.x, before.x, 1e-13);
  CheckNearRelative(after.y, before.y, 1e-13);
  CheckNearRelative(after.z, before.z, 1e-13);
  // Momentum: sum m v = 1 * {1, -0.5, 2} + 2 * {-1.5, 0.25, 0.5} + 0.5 * {0, 1, -1} + 1.5 * {2, 0, 0.75}
  //   + 1 * {-0.5, -1, 1.5} = {1 - 3 + 0 + 3 - 0.5, -0.5 + 0.5 + 0.5 + 0 - 1, 2 + 1 - 0.5 + 1.125 + 1.5}
  //   = {0.5, -0.5, 5.125}; the mass is 6.
  EXPECT_NEAR(merged.particle.mass, 6.0, 1e-14);
  EXPECT_NEAR(merged.particle.velocity.x * 6.0, 0.5, 1e-13);
  EXPECT_NEAR(merged.particle.velocity.y * 6.0, -0.5, 1e-13);
  EXPECT_NEAR(merged.particle.velocity.z * 6.0, 5.125, 1e-13);
}

TEST(ComputeMergedParticle, FarFromOrigin_SameAsNearOrigin) {
  const std::array<OneParticle, 5> near_particles = BuildFiveParticles(0.0);
  const std::array<OneParticle, 5> far_particles = BuildFiveParticles(1e6);
  const MergedParticle near_merged = ComputeMergedParticle(near_particles.data(), 5, 1.0);
  const MergedParticle far_merged = ComputeMergedParticle(far_particles.data(), 5, 1.0);
  const auto expect_close = [](double far_value, double near_value) {
    EXPECT_NEAR(far_value, near_value, 1e-9 * (std::abs(near_value) + 1e-3));
  };
  expect_close(far_merged.particle.velocity.x, near_merged.particle.velocity.x);
  expect_close(far_merged.particle.velocity.y, near_merged.particle.velocity.y);
  expect_close(far_merged.particle.velocity.z, near_merged.particle.velocity.z);
  expect_close(far_merged.particle.fitted_velocity_change.xx, near_merged.particle.fitted_velocity_change.xx);
  expect_close(far_merged.particle.fitted_velocity_change.xy, near_merged.particle.fitted_velocity_change.xy);
  expect_close(far_merged.particle.fitted_velocity_change.xz, near_merged.particle.fitted_velocity_change.xz);
  expect_close(far_merged.particle.fitted_velocity_change.yx, near_merged.particle.fitted_velocity_change.yx);
  expect_close(far_merged.particle.fitted_velocity_change.yy, near_merged.particle.fitted_velocity_change.yy);
  expect_close(far_merged.particle.fitted_velocity_change.yz, near_merged.particle.fitted_velocity_change.yz);
  expect_close(far_merged.particle.fitted_velocity_change.zx, near_merged.particle.fitted_velocity_change.zx);
  expect_close(far_merged.particle.fitted_velocity_change.zy, near_merged.particle.fitted_velocity_change.zy);
  expect_close(far_merged.particle.fitted_velocity_change.zz, near_merged.particle.fitted_velocity_change.zz);
  expect_close(far_merged.gap, near_merged.gap);
  expect_close(far_merged.kinetic_energy_lost, near_merged.kinetic_energy_lost);
  // The offsets from the first particle are bit for bit the same near and far, so the merged position differs by
  // the shift alone. Sums taken about the origin instead would be off by one unit in the last place of 1e6.
  EXPECT_EQ(far_merged.particle.position.x, 1e6 + near_merged.particle.position.x);
}

RefillCell BuildRefillCell(Mat3 fitted_velocity_change, Vec3 velocity, double volume_ratio) {
  return {
      .cell_center = {.x = 0, .y = 0, .z = 0},
      .cell_width = 1.0,
      .current_volume = 1.0,
      .density = 1000.0,
      .volume_ratio = volume_ratio,
      .velocity = velocity,
      .fitted_velocity_change = fitted_velocity_change,
  };
}

TEST(ComputeRefillParticle, NineParticles_KeepCellAmounts) {
  // Volume ratio 0.5: each of 9 has mass 1000 / 9, rest volume 1 / (9 * 0.5) = 2 / 9; sums 1000 and 2. Momentum
  // 1000 * {.x = 1, .y = -2, .z = 0.5} because the nine offsets sum to zero.
  const RefillCell cell = BuildRefillCell(kCountingChange, {.x = 1, .y = -2, .z = 0.5}, 0.5);
  double mass_sum = 0;
  double rest_volume_sum = 0;
  Vec3 momentum{};
  for (int index = 0; index < 9; ++index) {
    const OneParticle particle = ComputeRefillParticle(cell, 9, index);
    mass_sum += particle.mass;
    rest_volume_sum += particle.rest_volume;
    momentum = momentum + particle.velocity * particle.mass;
    EXPECT_EQ(particle.volume_ratio, 0.5) << index;  // Copied from the cell.
  }
  CheckNearRelative(mass_sum, 1000.0, 1e-14);
  CheckNearRelative(rest_volume_sum, 2.0, 1e-14);
  CheckNearRelative(momentum.x, 1000.0, 1e-14);
  CheckNearRelative(momentum.y, -2000.0, 1e-14);
  CheckNearRelative(momentum.z, 500.0, 1e-14);
}

// Checks the position, the amounts and the velocity of one particle seeded with a count of 8 in a cell of width 1,
// density 1000 and current volume 1, with C = identity and cell velocity 0, so the velocity is the offset.
void CheckSeededOfEight(const OneParticle& particle, Vec3 expected_offset, int index) {
  EXPECT_EQ(ToArray(particle.position), ToArray(expected_offset)) << index;
  EXPECT_EQ(ToArray(particle.velocity), ToArray(expected_offset)) << index;
  // Rest volume 1 / (8 * 1) = 0.125 = (1/2)^3, mass 1000 / 8 = 125 and volume ratio 1, exact.
  EXPECT_EQ(ToArray(particle), (std::array<double, 3>{125.0, 0.125, 1.0})) << index;
}

TEST(ComputeRefillParticle, EightParticles_AtCellEighthCentres) {
  // Eighths in order 0, 7, 1, 6, 2, 5, 3, 4 with x = bit 0, y = bit 1, z = bit 2 (set bit is the high side):
  // 0 {-,-,-}, 7 {+,+,+}, 1 {+,-,-}, 6 {-,+,+}, 2 {-,+,-}, 5 {+,-,+}, 3 {+,+,-}, 4 {-,-,+}.
  const RefillCell cell = BuildRefillCell(kIdentity, {.x = 0, .y = 0, .z = 0}, 1.0);
  CheckSeededOfEight(ComputeRefillParticle(cell, 8, 0), {.x = -0.25, .y = -0.25, .z = -0.25}, 0);
  CheckSeededOfEight(ComputeRefillParticle(cell, 8, 1), {.x = 0.25, .y = 0.25, .z = 0.25}, 1);
  CheckSeededOfEight(ComputeRefillParticle(cell, 8, 2), {.x = 0.25, .y = -0.25, .z = -0.25}, 2);
  CheckSeededOfEight(ComputeRefillParticle(cell, 8, 3), {.x = -0.25, .y = 0.25, .z = 0.25}, 3);
  CheckSeededOfEight(ComputeRefillParticle(cell, 8, 4), {.x = -0.25, .y = 0.25, .z = -0.25}, 4);
  CheckSeededOfEight(ComputeRefillParticle(cell, 8, 5), {.x = 0.25, .y = -0.25, .z = 0.25}, 5);
  CheckSeededOfEight(ComputeRefillParticle(cell, 8, 6), {.x = 0.25, .y = 0.25, .z = -0.25}, 6);
  CheckSeededOfEight(ComputeRefillParticle(cell, 8, 7), {.x = -0.25, .y = -0.25, .z = 0.25}, 7);
}

// Checks that a particle seeded from the cell of BuildRefillCell(kCountingChange, ..., 0.5) carries the cell's fitted
// velocity change {1,2,3},{4,5,6},{7,8,9} and volume ratio 0.5 unchanged.
void CheckCarriesCountingChangeAndHalfRatio(const OneParticle& particle) {
  const Mat3 change = particle.fitted_velocity_change;
  EXPECT_EQ(ToArray(Vec3{.x = change.xx, .y = change.xy, .z = change.xz}), (std::array<double, 3>{1, 2, 3}));
  EXPECT_EQ(ToArray(Vec3{.x = change.yx, .y = change.yy, .z = change.yz}), (std::array<double, 3>{4, 5, 6}));
  EXPECT_EQ(ToArray(Vec3{.x = change.zx, .y = change.zy, .z = change.zz}), (std::array<double, 3>{7, 8, 9}));
  EXPECT_EQ(particle.volume_ratio, 0.5);
}

TEST(ComputeRefillParticle, ThreeParticles_CarryVelocityChangeAndVolumeRatio) {
  // C = {1,2,3},{4,5,6},{7,8,9}, cell velocity {1, -2, 0.5}, volume ratio 0.5, h = 1.
  // Particle 1 is eighth 0, offset d = {-0.25, -0.25, -0.25}. C d = -0.25 * {6, 15, 24} = {-1.5, -3.75, -6}, so
  // v = {1 - 1.5, -2 - 3.75, 0.5 - 6} = {-0.5, -5.75, -5.5}. The transpose would give -0.25 * {12, 15, 18}, so
  // {-2, -5.75, -4}. Particle 2 is eighth 7, offset +0.25 on each axis: v = {1 + 1.5, -2 + 3.75, 0.5 + 6}
  // = {2.5, 1.75, 6.5}. All values are binary exact.
  const RefillCell cell = BuildRefillCell(kCountingChange, {.x = 1, .y = -2, .z = 0.5}, 0.5);
  const OneParticle low = ComputeRefillParticle(cell, 3, 1);
  EXPECT_EQ(ToArray(low.velocity), (std::array<double, 3>{-0.5, -5.75, -5.5}));
  const OneParticle high = ComputeRefillParticle(cell, 3, 2);
  EXPECT_EQ(ToArray(high.velocity), (std::array<double, 3>{2.5, 1.75, 6.5}));
  CheckCarriesCountingChangeAndHalfRatio(low);
  CheckCarriesCountingChangeAndHalfRatio(high);
}

TEST(ComputeRefillParticle, ThreeParticles_CentreThenOppositeEighths) {
  RefillCell cell = BuildRefillCell(Mat3{}, {.x = 0, .y = 0, .z = 0}, 1.0);
  cell.cell_center = {.x = 2, .y = 4, .z = -8};
  // Odd count: particle 0 at the centre, then eighth 0 and eighth 7.
  const OneParticle centre = ComputeRefillParticle(cell, 3, 0);
  EXPECT_EQ(centre.position.x, 2.0);
  EXPECT_EQ(centre.position.y, 4.0);
  EXPECT_EQ(centre.position.z, -8.0);
  const OneParticle low = ComputeRefillParticle(cell, 3, 1);
  EXPECT_EQ(low.position.x, 1.75);
  EXPECT_EQ(low.position.y, 3.75);
  EXPECT_EQ(low.position.z, -8.25);
  const OneParticle high = ComputeRefillParticle(cell, 3, 2);
  EXPECT_EQ(high.position.x, 2.25);
  EXPECT_EQ(high.position.y, 4.25);
  EXPECT_EQ(high.position.z, -7.75);
  // One third of 1000 kg each is not exact; one particle holds everything.
  const OneParticle alone = ComputeRefillParticle(cell, 1, 0);
  EXPECT_EQ(alone.mass, 1000.0);
  EXPECT_EQ(alone.rest_volume, 1.0);
  EXPECT_EQ(alone.position.x, 2.0);
}

}  // namespace
}  // namespace fluidity::particles
