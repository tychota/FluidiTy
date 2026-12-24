#include "fluidity/viscosity/deformation_rate.h"

#include <gtest/gtest.h>

#include <array>
#include <cmath>

#include "fluidity/base/axis.h"

namespace fluidity::viscosity {
namespace {

static_assert(kMaxFacesPerRatePoint == 8);
static_assert(kMaxRatePointsPerCell == 15);
static_assert(kSolidPlaneTolerance == 1.0e-9);
static_assert(sizeof(DeformationRatePoint) == 40);
static_assert(alignof(DeformationRatePoint) == 8);
static_assert(sizeof(FaceCoefficient) == 16);
static_assert(sizeof(RatePointKind) == 1);
static_assert(static_cast<int>(RatePointKind::kStretch) == 0);
static_assert(static_cast<int>(RatePointKind::kEdgeShear) == 1);
static_assert(static_cast<int>(RatePointKind::kFittedShear) == 2);

TEST(DeformationRatePoint, Default_IsAnEmptyStretchPoint) {
  const DeformationRatePoint point;
  EXPECT_EQ(point.kind, RatePointKind::kStretch);
  EXPECT_EQ(point.first_axis, Axis::kX);
  EXPECT_EQ(point.second_axis, Axis::kX);
  EXPECT_EQ(point.first_coefficient, 0);
  EXPECT_EQ(point.coefficient_count, 0);
  EXPECT_EQ(point.point_weight, 0.0);
  EXPECT_EQ(point.rate_from_solids, 0.0);
}

TEST(ComputeStretchWeight, TwoTimesViscosityTimesVolume) {
  // 2 x 2 Pa s x 1e-6 m3 = 4e-6 kg m2/s.
  EXPECT_NEAR(ComputeStretchWeight(2, 1e-6), 4e-6, 1e-15 * 4e-6);
}

TEST(ComputeStretchWeight, NoVolumeOrNoViscosity_IsZero) {
  EXPECT_EQ(ComputeStretchWeight(2, 0), 0.0);
  EXPECT_EQ(ComputeStretchWeight(0, 1e-6), 0.0);
}

TEST(ComputeShearWeight, EqualQuarters_IsFourTimesViscosityTimesVolume) {
  const std::array<double, 4> volume = {2e-6, 2e-6, 2e-6, 2e-6};
  const std::array<double, 4> viscosity = {3, 3, 3, 3};
  // 4 x 3 Pa s x 8e-6 m3.
  EXPECT_NEAR(ComputeShearWeight(volume.data(), viscosity.data()), 4 * 3 * 8e-6, 1e-15 * 4 * 3 * 8e-6);
}

TEST(ComputeShearWeight, TwoViscosityHalves_AreAHarmonicMean) {
  const std::array<double, 4> volume = {1e-6, 1e-6, 1e-6, 1e-6};
  const std::array<double, 4> viscosity = {1, 1, 1000, 1000};
  // The volume-weighted harmonic mean is 4 / (2 + 2/1000) = 1.998001998 Pa s; the weight is 4 x it x 4e-6 m3.
  // The arithmetic mean, 500.5 Pa s, would give 8.008e-3.
  EXPECT_NEAR(ComputeShearWeight(volume.data(), viscosity.data()), 3.196803197e-5, 1e-9 * 3.196803197e-5);
}

TEST(ComputeShearWeight, UnequalVolumes_WeightTheHarmonicMeanByVolume) {
  const std::array<double, 4> volume = {1e-6, 3e-6, 0, 0};
  const std::array<double, 4> viscosity = {1, 10, 5, 5};
  // Harmonic mean 4 / (1 + 0.3) = 4 / 1.3 Pa s over 4e-6 m3; the empty quarters do not count.
  // The volume-weighted arithmetic mean, 7.75 Pa s, would give 1.24e-4.
  EXPECT_NEAR(ComputeShearWeight(volume.data(), viscosity.data()), 4.923076923e-5, 1e-9 * 4.923076923e-5);
  EXPECT_GT(std::abs(ComputeShearWeight(volume.data(), viscosity.data()) - 4 * 7.75 * 4e-6), 1e-5);
}

TEST(ComputeShearWeight, WetQuarterWithoutViscosity_IsZero) {
  const std::array<double, 4> volume = {1e-6, 1e-6, 1e-6, 1e-6};
  const std::array<double, 4> viscosity = {1, 1, 1, 0};
  EXPECT_EQ(ComputeShearWeight(volume.data(), viscosity.data()), 0.0);
}

TEST(ComputeShearWeight, EmptyQuarterWithoutViscosity_IsIgnored) {
  const std::array<double, 4> volume = {1e-6, 1e-6, 1e-6, 0};
  const std::array<double, 4> viscosity = {2, 2, 2, 0};
  EXPECT_NEAR(ComputeShearWeight(volume.data(), viscosity.data()), 4 * 2 * 3e-6, 1e-15 * 4 * 2 * 3e-6);
}

TEST(ComputeShearWeight, NoVolume_IsZero) {
  const std::array<double, 4> volume = {0, 0, 0, 0};
  const std::array<double, 4> viscosity = {1, 2, 3, 4};
  EXPECT_EQ(ComputeShearWeight(volume.data(), viscosity.data()), 0.0);
}

TEST(ComputeMixtureViscosity, OneIngredient_IsItsViscosity) {
  const std::array<double, 1> volume = {3e-6};
  const std::array<double, 1> viscosity = {0.25};
  EXPECT_DOUBLE_EQ(ComputeMixtureViscosity(volume.data(), viscosity.data(), 1), 0.25);
}

TEST(ComputeMixtureViscosity, TwoIngredients_AreAVolumeWeightedMean) {
  const std::array<double, 2> volume = {1e-6, 3e-6};
  const std::array<double, 2> viscosity = {1, 5};
  // (1 x 1 + 3 x 5) / 4 = 4 Pa s.
  EXPECT_NEAR(ComputeMixtureViscosity(volume.data(), viscosity.data(), 2), 4.0, 1e-15 * 4.0);
}

TEST(ComputeMixtureViscosity, NoIngredients_IsZero) {
  const std::array<double, 1> volume = {0};
  const std::array<double, 1> viscosity = {7};
  EXPECT_EQ(ComputeMixtureViscosity(volume.data(), viscosity.data(), 0), 0.0);
  EXPECT_EQ(ComputeMixtureViscosity(volume.data(), viscosity.data(), 1), 0.0);
}

TEST(ComputeViscousEffectPerStep, MatchesDefinition) {
  // 1e-3 Pa s x 0.01 s / (1000 kg/m3 x (0.01 m)^2) = 1e-4.
  EXPECT_NEAR(ComputeViscousEffectPerStep(1e-3, 0.01, 1000, 0.01), 1e-4, 1e-15 * 1e-4);
  // The design's second case, a syrup: 10 Pa s x 0.01 s / (1400 kg/m3 x (0.01 m)^2) = 1 / 1.4 = 0.714285714...
  EXPECT_NEAR(ComputeViscousEffectPerStep(10, 0.01, 1400, 0.01), 1.0 / 1.4, 1e-15 * (1.0 / 1.4));
  // 2e-3 Pa s x 0.02 s / (1000 kg/m3 x (0.01 m)^2) = 4e-4; the step duration and the cell width differ.
  EXPECT_NEAR(ComputeViscousEffectPerStep(2e-3, 0.02, 1000, 0.01), 4e-4, 1e-15 * 4e-4);
}

}  // namespace
}  // namespace fluidity::viscosity
