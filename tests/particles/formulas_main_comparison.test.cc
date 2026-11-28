// Compares the split, merge and refill formulas of split_and_merge_math.h with the values the old tests expect.
//
// Purpose: show that this code's ComputeSplitChild, ComputeMergedParticle, ComputeMergedFractions and
//   ComputeRefillParticle agree with the old code on the inputs of the old tests, within 1e-12 relative.
// Idea: each case of testing/particles_main_comparison_cases.h is turned into Z-up axes; the children of a split and
// the
//   particles of a refill are matched by position; every value is compared within 1e-12 of the larger of the two, or of
//   the largest entry of its vector or matrix when one of them is 0 (a Z-up entry the turn leaves at 0 can come out as
//   rounding of order 1e-16).
// Used by: ctest, label cpu, tier functional

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <span>
#include <string>
#include <vector>

#include "fluidity/base/mat3.h"
#include "fluidity/base/vec3.h"
#include "fluidity/particles/split_and_merge_math.h"
#include "fluidity/particles/testing/particles_main_comparison_cases.h"

namespace fluidity::particles {
namespace {

constexpr double kRelativeTolerance = 1e-12;

// Fails the calling test unless `actual` is within 1e-12 of the larger of |actual|, |expected| and `scale`.
void CheckAgrees(double actual, double expected, double scale) {
  const double bound = kRelativeTolerance * std::max({std::abs(actual), std::abs(expected), scale});
  EXPECT_LE(std::abs(actual - expected), bound) << "actual " << actual << " expected " << expected;
}

double ComputeLargestEntry(Vec3 vector) {
  return std::max({std::abs(vector.x), std::abs(vector.y), std::abs(vector.z)});
}

double ComputeLargestEntry(Mat3 matrix) {
  return std::max({
      std::abs(matrix.xx),
      std::abs(matrix.xy),
      std::abs(matrix.xz),
      std::abs(matrix.yx),
      std::abs(matrix.yy),
      std::abs(matrix.yz),
      std::abs(matrix.zx),
      std::abs(matrix.zy),
      std::abs(matrix.zz),
  });
}

void CheckVec3Agrees(Vec3 actual, Vec3 expected) {
  const double scale = ComputeLargestEntry(expected);
  CheckAgrees(actual.x, expected.x, scale);
  CheckAgrees(actual.y, expected.y, scale);
  CheckAgrees(actual.z, expected.z, scale);
}

void CheckMat3Agrees(Mat3 actual, Mat3 expected) {
  const double scale = ComputeLargestEntry(expected);
  CheckAgrees(actual.xx, expected.xx, scale);
  CheckAgrees(actual.xy, expected.xy, scale);
  CheckAgrees(actual.xz, expected.xz, scale);
  CheckAgrees(actual.yx, expected.yx, scale);
  CheckAgrees(actual.yy, expected.yy, scale);
  CheckAgrees(actual.yz, expected.yz, scale);
  CheckAgrees(actual.zx, expected.zx, scale);
  CheckAgrees(actual.zy, expected.zy, scale);
  CheckAgrees(actual.zz, expected.zz, scale);
}

void CheckParticleAgrees(const OneParticle& actual, const OneParticle& expected) {
  CheckVec3Agrees(actual.position, expected.position);
  CheckVec3Agrees(actual.velocity, expected.velocity);
  CheckMat3Agrees(actual.fitted_velocity_change, expected.fitted_velocity_change);
  CheckAgrees(actual.mass, expected.mass, 0);
  CheckAgrees(actual.rest_volume, expected.rest_volume, 0);
  CheckAgrees(actual.volume_ratio, expected.volume_ratio, 0);
}

// The index of the particle of `actual_particles` whose position is within 1e-9 m of `position`, or -1 when none is.
int FindAtPosition(const std::vector<OneParticle>& actual_particles, Vec3 position) {
  for (std::size_t index = 0; index < actual_particles.size(); ++index) {
    if (ComputeLargestEntry(actual_particles[index].position - position) <= 1e-9) {
      return static_cast<int>(index);
    }
  }
  return -1;
}

// Fails the calling test unless every expected particle has exactly one actual particle at its position that agrees
// with it, and no actual particle is left over.
void CheckSameParticlesByPosition(const std::vector<OneParticle>& actual, const std::vector<OneParticle>& expected) {
  ASSERT_EQ(actual.size(), expected.size());
  std::vector<bool> is_matched(actual.size(), false);
  for (const OneParticle& expected_particle : expected) {
    const int index = FindAtPosition(actual, expected_particle.position);
    ASSERT_GE(index, 0) << "no particle at " << expected_particle.position.x << ", " << expected_particle.position.y
                        << ", " << expected_particle.position.z;
    EXPECT_FALSE(is_matched[static_cast<std::size_t>(index)]) << "position matched twice";
    is_matched[static_cast<std::size_t>(index)] = true;
    CheckParticleAgrees(actual[static_cast<std::size_t>(index)], expected_particle);
  }
}

// The old particles in Z-up axes, in the given order.
std::vector<OneParticle> BuildZUpParticles(std::span<const MainParticle> old_particles) {
  std::vector<OneParticle> particles;
  particles.reserve(old_particles.size());
  for (const MainParticle& old_particle : old_particles) {
    particles.push_back(ToZUp(old_particle));
  }
  return particles;
}

// The old children in this code's order: ascending old id, which is the order the caller of a merge sorts by.
std::vector<OneParticle> BuildSortedChildren(std::vector<MainParticle> old_children) {
  std::ranges::sort(old_children, {}, &MainParticle::id);
  return BuildZUpParticles(old_children);
}

// The cell of an old refill case, in Z-up axes.
RefillCell BuildRefillCell(const MainRefillCase& refill_case) {
  const Vec3 old_center = {
      .x = refill_case.cell_lower_corner.x + refill_case.cell_width / 2.0,
      .y = refill_case.cell_lower_corner.y + refill_case.cell_width / 2.0,
      .z = refill_case.cell_lower_corner.z + refill_case.cell_width / 2.0,
  };
  return {
      .cell_center = ToZUp(old_center),
      .cell_width = refill_case.cell_width,
      .current_volume = refill_case.core_current_volume,
      .density = refill_case.density,
      .volume_ratio = refill_case.volume_ratio,
      .velocity = ToZUp(refill_case.cell_velocity),
      .fitted_velocity_change = ToZUp(refill_case.fitted_velocity_change),
  };
}

// Fails the calling test unless the particles of an odd count agree with the old ones where the old test asserts: the
// centre particle by position; the pair of an odd count goes to opposite eighths in the number order of the axes, and
// the old pair, turned to Z-up, lies on two other opposite eighths, so the pair is checked by the old rule (the cell
// velocity plus the fitted velocity change times the offset from the centre, a quarter width from the centre on each
// axis) and by the old amounts.
void CheckOddRefill(
    const RefillCell& cell,
    const std::vector<OneParticle>& actual,
    const std::vector<OneParticle>& expected
) {
  CheckParticleAgrees(actual[0], expected[0]);
  for (std::size_t index = 1; index < actual.size(); ++index) {
    const Vec3 offset = actual[index].position - cell.cell_center;
    EXPECT_EQ(ComputeLargestEntry(offset), 0.25 * cell.cell_width);
    CheckVec3Agrees(actual[index].velocity, cell.velocity + cell.fitted_velocity_change * offset);
    CheckAgrees(actual[index].mass, expected[1].mass, 0);
    CheckAgrees(actual[index].rest_volume, expected[1].rest_volume, 0);
    CheckAgrees(actual[index].volume_ratio, expected[1].volume_ratio, 0);
    CheckMat3Agrees(actual[index].fitted_velocity_change, expected[1].fitted_velocity_change);
  }
  // The old test checks the first position and the sum of the next two.
  CheckAgrees(actual[0].position.x, expected[0].position.x, 1);
  CheckAgrees(actual[1].position.x + actual[2].position.x, 2 * expected[0].position.x, 2);
}

// Fails the calling test unless the sums of mass, rest volume, current volume and momentum of the particles are the
// owned inventory of the case: the old test's round trip gives it back.
void CheckInventory(const MainRefillCase& refill_case, const std::vector<OneParticle>& particles) {
  double mass_sum = 0;
  double rest_volume_sum = 0;
  double current_volume_sum = 0;
  Vec3 momentum_sum{};
  for (const OneParticle& particle : particles) {
    mass_sum += particle.mass;
    rest_volume_sum += particle.rest_volume;
    current_volume_sum += particle.rest_volume * particle.volume_ratio;
    momentum_sum = momentum_sum + particle.velocity * particle.mass;
  }
  CheckAgrees(mass_sum, refill_case.core_mass, 0);
  CheckAgrees(rest_volume_sum, refill_case.core_rest_volume, 0);
  CheckAgrees(current_volume_sum, refill_case.core_current_volume, 0);
  CheckVec3Agrees(momentum_sum, ToZUp(refill_case.core_momentum));
}

TEST(FormulasMainComparison, TurnToZUpMatchesTheRotationMatrix) {
  // R = lines {1, 0, 0}, {0, 0, -1}, {0, 1, 0}: v' = R v and C' = R C R^T.
  constexpr Mat3 kRotation = {.xx = 1, .xy = 0, .xz = 0, .yx = 0, .yy = 0, .yz = -1, .zx = 0, .zy = 1, .zz = 0};
  constexpr Mat3 kChange = {.xx = 1, .xy = 2, .xz = 3, .yx = 4, .yy = 5, .yz = 6, .zx = 7, .zy = 8, .zz = 9};
  constexpr Vec3 kVector = {.x = 1, .y = 2, .z = 3};
  const Vec3 rotated_vector = kRotation * kVector;
  const Vec3 turned_vector = ToZUp(kVector);
  EXPECT_EQ(turned_vector.x, rotated_vector.x);
  EXPECT_EQ(turned_vector.y, rotated_vector.y);
  EXPECT_EQ(turned_vector.z, rotated_vector.z);
  const Mat3 rotated_change = kRotation * kChange * math::Transpose(kRotation);
  const Mat3 turned_change = ToZUp(kChange);
  EXPECT_EQ(turned_change.xx, rotated_change.xx);
  EXPECT_EQ(turned_change.xy, rotated_change.xy);
  EXPECT_EQ(turned_change.xz, rotated_change.xz);
  EXPECT_EQ(turned_change.yx, rotated_change.yx);
  EXPECT_EQ(turned_change.yy, rotated_change.yy);
  EXPECT_EQ(turned_change.yz, rotated_change.yz);
  EXPECT_EQ(turned_change.zx, rotated_change.zx);
  EXPECT_EQ(turned_change.zy, rotated_change.zy);
  EXPECT_EQ(turned_change.zz, rotated_change.zz);
}

TEST(FormulasMainComparison, SplitGivesTheOldChildrenByPosition) {
  const std::vector<MainSplitCase> cases = BuildMainSplitCases();
  ASSERT_EQ(cases.size(), 1U);
  for (const MainSplitCase& split_case : cases) {
    SCOPED_TRACE("main line " + std::to_string(split_case.source_line));
    const double split_offset = ComputeSplitOffset(split_case.parent_cell_width);
    CheckAgrees(split_offset, split_case.old_child_offset, 0);
    const OneParticle parent = ToZUp(split_case.parent);
    std::vector<OneParticle> actual;
    actual.reserve(8);
    for (int child_index = 0; child_index < 8; ++child_index) {
      actual.push_back(ComputeSplitChild(parent, split_offset, child_index));
    }
    const std::array<MainParticle, 8> old_children = ComputeMainSplitChildren(split_case);
    CheckSameParticlesByPosition(actual, BuildZUpParticles(old_children));
  }
}

// Fails the calling test unless this code's merge of the case agrees with the old merged particle and its gap is in
// the old bound; returns without a check of the particle when the old code did not merge.
void CheckMergeCase(const MainMergeCase& merge_case) {
  const std::vector<OneParticle> children = BuildSortedChildren(merge_case.children);
  const MergedParticle merged =
      ComputeMergedParticle(children.data(), static_cast<int>(children.size()), merge_case.small_cell_width);
  if (merge_case.old_result == MainMergeResult::kRejected) {
    EXPECT_LE(merged.gap, kMergeGapFloor);
    return;
  }
  CheckParticleAgrees(merged.particle, ToZUp(merge_case.old_merged));
  EXPECT_GT(merged.gap, kMergeGapFloor);
  EXPECT_LE(merged.gap, merge_case.old_gap_upper_bound * (1 + kRelativeTolerance));
  CheckAgrees(
      merged.particle.rest_volume * merged.particle.volume_ratio,
      merge_case.old_merged.rest_volume * merge_case.old_merged.volume_ratio,
      0
  );
}

TEST(FormulasMainComparison, MergeGivesTheOldParticleOrRejectsAsTheOldCodeDoes) {
  const std::vector<MainMergeCase> cases = BuildMainMergeCases();
  ASSERT_EQ(cases.size(), 3U);
  for (const MainMergeCase& merge_case : cases) {
    SCOPED_TRACE("main line " + std::to_string(merge_case.source_line));
    CheckMergeCase(merge_case);
  }
  const auto is_rejected = [](const MainMergeCase& merge_case) {
    return merge_case.old_result == MainMergeResult::kRejected;
  };
  EXPECT_EQ(std::ranges::count_if(cases, is_rejected), 2);
}

TEST(FormulasMainComparison, MergeWithMassWeightsGivesTheOldCentreVelocityAndCrossMoments) {
  const std::vector<MainWeightedMergeCase> cases = BuildMainWeightedMergeCases();
  ASSERT_EQ(cases.size(), 1U);
  for (const MainWeightedMergeCase& merge_case : cases) {
    SCOPED_TRACE("main line " + std::to_string(merge_case.source_line));
    const std::vector<OneParticle> children = BuildSortedChildren(merge_case.children);
    const MergedParticle merged =
        ComputeMergedParticle(children.data(), static_cast<int>(children.size()), merge_case.small_cell_width);
    const OneParticle& particle = merged.particle;
    // Old axes (x, y, z) are this code's (x, z, -y): old x is x, old y is z. The old entry yx is this code's zx.
    CheckAgrees(particle.mass, merge_case.old_mass, 0);
    CheckAgrees(particle.position.x, merge_case.old_position_x, 0.25);
    CheckAgrees(particle.velocity.x, merge_case.old_velocity_x, 1);
    CheckAgrees(particle.velocity.z, merge_case.old_velocity_y, 1);
    CheckAgrees(particle.fitted_velocity_change.xx, merge_case.old_fitted_change_xx, 0.375);
    CheckAgrees(particle.fitted_velocity_change.zx, merge_case.old_fitted_change_yx, 0.375);
    CheckAgrees(particle.rest_volume * particle.volume_ratio, merge_case.old_current_volume, 0);
    EXPECT_GT(merged.gap, kMergeGapFloor);
  }
}

TEST(FormulasMainComparison, MergedFractionsGiveTheOldIngredientVolumes) {
  const std::vector<MainFractionsCase> cases = BuildMainFractionsCases();
  ASSERT_EQ(cases.size(), 1U);
  for (const MainFractionsCase& fractions_case : cases) {
    SCOPED_TRACE("main line " + std::to_string(fractions_case.source_line));
    std::array<double, 2> merged{};
    ComputeMergedFractions(
        fractions_case.child_fractions.front().data(),
        fractions_case.child_current_volumes.data(),
        2,
        2,
        merged.data()
    );
    const double current_volume_sum = fractions_case.child_current_volumes[0] + fractions_case.child_current_volumes[1];
    for (std::size_t ingredient = 0; ingredient < 2; ++ingredient) {
      CheckAgrees(merged[ingredient] * current_volume_sum, fractions_case.old_ingredient_volumes[ingredient], 0);
    }
  }
}

TEST(FormulasMainComparison, RefillGivesTheOldParticlesAndKeepsTheOldInventory) {
  const std::vector<MainRefillCase> cases = BuildMainRefillCases();
  ASSERT_EQ(cases.size(), 2U);
  for (const MainRefillCase& refill_case : cases) {
    SCOPED_TRACE("main line " + std::to_string(refill_case.source_line));
    const RefillCell cell = BuildRefillCell(refill_case);
    std::vector<OneParticle> actual;
    actual.reserve(static_cast<std::size_t>(refill_case.particle_count));
    for (int index = 0; index < refill_case.particle_count; ++index) {
      actual.push_back(ComputeRefillParticle(cell, refill_case.particle_count, index));
    }
    const std::vector<OneParticle> expected = BuildZUpParticles(ComputeMainRefillParticles(refill_case));
    if (refill_case.particle_count % 2 == 0) {
      CheckSameParticlesByPosition(actual, expected);
    } else {
      CheckOddRefill(cell, actual, expected);
    }
    CheckInventory(refill_case, actual);
  }
}

}  // namespace
}  // namespace fluidity::particles
