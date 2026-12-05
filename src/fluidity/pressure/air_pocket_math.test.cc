#include "fluidity/pressure/air_pocket_math.h"

#include <gtest/gtest.h>

#include <cmath>
#include <numbers>

namespace fluidity::pressure {
namespace {

constexpr double kHeatRatio = 1.4;  // no unit
constexpr double kAtmospherePressure = 101325;  // Pa

TEST(ComputeAirPocketPressure, HalfVolume_IsTwoToTheHeatRatio) {
  const double pressure = ComputeAirPocketPressure(1e-3, kAtmospherePressure, 5e-4, kHeatRatio);
  const double expected_pressure = kAtmospherePressure * std::pow(2.0, kHeatRatio);
  EXPECT_NEAR(pressure, expected_pressure, 1e-12 * expected_pressure);
}

TEST(ComputeAirPocketPressure, RestVolume_IsRestPressure) {
  EXPECT_DOUBLE_EQ(ComputeAirPocketPressure(1e-3, kAtmospherePressure, 1e-3, kHeatRatio), kAtmospherePressure);
}

TEST(ComputeGasAmount, MergeOfTwoPockets_Adds) {
  const double first_amount = ComputeGasAmount(1e-3, 101325, kHeatRatio);
  const double second_amount = ComputeGasAmount(2e-3, 120000, kHeatRatio);
  const double expected_first_amount = 1e-3 * std::pow(101325.0, 1 / kHeatRatio);
  EXPECT_NEAR(first_amount, expected_first_amount, 1e-12 * expected_first_amount);
  // The merged pocket holds the summed amount: at the volume 3e-3 its pressure is (amount / V)^heat_ratio.
  const double merged_amount = first_amount + second_amount;
  const double merged_pressure = std::pow(merged_amount / 3e-3, kHeatRatio);
  const double expected_merged_amount = expected_first_amount + 2e-3 * std::pow(120000.0, 1 / kHeatRatio);
  EXPECT_NEAR(merged_amount, expected_merged_amount, 1e-12 * expected_merged_amount);
  EXPECT_NEAR(ComputeGasAmount(3e-3, merged_pressure, kHeatRatio), merged_amount, 1e-12 * merged_amount);
}

TEST(ComputeEquivalentRadius, SphereVolume_IsItsRadius) {
  const double volume = 4 * std::numbers::pi * 0.02 * 0.02 * 0.02 / 3;
  EXPECT_NEAR(volume, 3.35103e-5, 1e-10);
  EXPECT_NEAR(ComputeEquivalentRadius(volume), 0.02, 1e-13 * 0.02);
}

TEST(ComputeAirPocketStepLimit, MatchesFormula) {
  const double step_limit = ComputeAirPocketStepLimit(0.02, 1000, 101325, 1.4);
  EXPECT_NEAR(step_limit, 4.8474914e-4, 1e-7 * 4.8474914e-4);
}

}  // namespace
}  // namespace fluidity::pressure
