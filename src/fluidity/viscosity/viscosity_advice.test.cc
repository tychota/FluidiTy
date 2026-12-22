#include "fluidity/viscosity/viscosity_advice.h"

#include <gtest/gtest.h>

#include <cmath>
#include <numbers>
#include <optional>

namespace fluidity::viscosity {
namespace {

constexpr double kRelativeTolerance = 1e-12;

TEST(ViscosityAdvice, Constants_AsDecided) {
  EXPECT_EQ(kNegligibleViscosityRatio, 0.1);
  EXPECT_EQ(kSmallestVisibleWavelengthInCells, 4.0);
  EXPECT_EQ(kNegligibleViscousChange, 0.01);
}

TEST(ComputeViscosityToSmoothingRatio, WaterAtOneCentimetre_Is0p008) {
  const std::optional<double> ratio = ComputeViscosityToSmoothingRatio(1e-4, 0.95);
  ASSERT_TRUE(ratio.has_value());
  EXPECT_NEAR(*ratio, 0.008, kRelativeTolerance * 0.008);
}

TEST(ComputeViscosityToSmoothingRatio, KeepsAllOwnMotion_IsEmpty) {
  EXPECT_FALSE(ComputeViscosityToSmoothingRatio(1e-4, 1.0).has_value());
}

TEST(ComputeFourCellFeatureChange, Water_Is0p2187) {
  const double change = ComputeFourCellFeatureChange(1e-3, 1000.0, 10.0, 0.01);
  const double expected = -std::expm1(-std::numbers::pi * std::numbers::pi * 0.1 / 4.0);
  EXPECT_NEAR(expected, 0.2186563, 1e-7);
  EXPECT_NEAR(change, expected, kRelativeTolerance * expected);
}

TEST(ComputeFourCellFeatureChange, ThresholdAtDOf4p073eMinus3) {
  const double threshold_diffusion_number = 4.0 * std::log(1.0 / 0.99) / (std::numbers::pi * std::numbers::pi);
  EXPECT_NEAR(threshold_diffusion_number, 4.0732477e-3, 1e-10);
  const double viscosity = 1000.0 * 0.01 * 0.01 * threshold_diffusion_number / 1.0;
  const double change = ComputeFourCellFeatureChange(viscosity, 1000.0, 1.0, 0.01);
  EXPECT_NEAR(change, kNegligibleViscousChange, kRelativeTolerance * kNegligibleViscousChange);
}

TEST(ComputeFourCellFeatureChange, SmallD_KeepsEveryDigit) {
  // D = 1e-10, exponent = pi^2 D / 4. A subtraction 1 - exp(-exponent) would keep only
  // about seven digits here (relative error near 1.5e-7).
  const double exponent = std::numbers::pi * std::numbers::pi * 1e-10 / 4.0;
  EXPECT_NEAR(exponent, 2.4674011e-10, 1e-17);
  const double expected = exponent - exponent * exponent / 2.0;
  const double change = ComputeFourCellFeatureChange(1e-11, 1000.0, 1.0, 0.01);
  EXPECT_NEAR(change, expected, kRelativeTolerance * expected);
}

TEST(ComputeReynoldsNumber, WaterInOneMetreBox_Is4p43e6) {
  const double reynolds_number = ComputeReynoldsNumber(1e-3, 1000.0, 1.0, 9.81);
  const double expected = std::sqrt(19.62) / 1e-6;
  EXPECT_NEAR(expected, 4.4294469e6, 1.0);
  EXPECT_NEAR(reynolds_number, expected, kRelativeTolerance * expected);
}

TEST(ComputeReynoldsNumber, TwoMetreBox_GrowsAsLToTheThreeHalves) {
  const double reynolds_number = ComputeReynoldsNumber(1e-3, 1000.0, 2.0, 9.81);
  const double expected = std::sqrt(2.0 * 9.81 * 2.0) * 2.0 / 1e-6;
  EXPECT_NEAR(expected, 12528367.81, 0.01);
  EXPECT_NEAR(reynolds_number, expected, kRelativeTolerance * expected);
}

}  // namespace
}  // namespace fluidity::viscosity
