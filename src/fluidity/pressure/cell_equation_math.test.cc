#include "fluidity/pressure/cell_equation_math.h"

#include <gtest/gtest.h>

#include <limits>

namespace fluidity::pressure {
namespace {

TEST(ComputeFaceDensity, SameDensity_IsThatDensity) {
  EXPECT_DOUBLE_EQ(ComputeFaceDensity(1000, 0.05, 1000, 0.025), 1000);
  EXPECT_DOUBLE_EQ(ComputeFaceDensity(1.25, 0.5, 1.25, 0.5), 1.25);
}

TEST(ComputeFaceDensity, SeriesOfTwo_IsDistanceWeighted) {
  // (1000 kg/m3 * 0.05 m + 800 kg/m3 * 0.025 m) / 0.075 m = 70 / 0.075 = 2800/3 kg/m3.
  // The tolerance is relative, not an absolute 1e-15: the result is 2 ulp below 2800/3, about 4.5e-13 away.
  EXPECT_NEAR(ComputeFaceDensity(1000, 0.05, 800, 0.025), 2800.0 / 3.0, 1e-15 * 2800.0 / 3.0);
  // Swapping the two cells swaps the weights: the heavier cell now has the shorter part.
  EXPECT_NEAR(ComputeFaceDensity(800, 0.025, 1000, 0.05), 2800.0 / 3.0, 1e-15 * 2800.0 / 3.0);
}

TEST(ComputeConnectionCoefficients, MatchDefinition) {
  // open_area 0.25 m2, face_density 1 kg/m3, pressure_distance 0.75 m, step_duration 1 s.
  const ConnectionCoefficients coefficients = ComputeConnectionCoefficients(0.25, 1, 0.75, 1);
  EXPECT_NEAR(coefficients.velocity_per_pressure, 4.0 / 3.0, 1e-15);
  EXPECT_NEAR(coefficients.flow_per_pressure, 1.0 / 3.0, 1e-15);
}

TEST(ComputeConnectionCoefficients, StepDurationScalesBoth) {
  const ConnectionCoefficients coefficients = ComputeConnectionCoefficients(0.25, 1, 0.75, 0.5);
  EXPECT_NEAR(coefficients.velocity_per_pressure, 2.0 / 3.0, 1e-15);
  EXPECT_NEAR(coefficients.flow_per_pressure, 1.0 / 6.0, 1e-15);
}

TEST(ComputeSqueezeAllowance, InfiniteStiffness_IsZero) {
  EXPECT_EQ(ComputeSqueezeAllowance(0.125, std::numeric_limits<double>::infinity(), 0.5), 0.0);
}

TEST(ComputeSqueezeAllowance, FiniteStiffness_IsVolumeOverStiffnessTimesStep) {
  // 0.5 m3 / (4 Pa * 0.25 s) = 0.5 m3/(Pa s).
  EXPECT_DOUBLE_EQ(ComputeSqueezeAllowance(0.5, 4, 0.25), 0.5);
}

TEST(ComputeVelocityAfterPressure, PushesFromHighToLow) {
  // The low cell holds 1.75 Pa and the high cell 1.375 Pa, so the velocity along low-to-high grows.
  // 0 + (4/3)(1.75 - 1.375 + 0) = 0.5 m/s.
  EXPECT_NEAR(ComputeVelocityAfterPressure(0, 4.0 / 3.0, 1.75, 1.375, 0), 0.5, 1e-15);
  // The mirror case pushes the other way.
  EXPECT_NEAR(ComputeVelocityAfterPressure(0, 4.0 / 3.0, 1.375, 1.75, 0), -0.5, 1e-15);
}

TEST(ComputeVelocityAfterPressure, JumpAddsToTheLowCellPressure) {
  // Equal pressures: a jump of 0.375 Pa acts as extra pressure on the low side. (4/3)(0.375) = 0.5 m/s. A jump
  // with the wrong sign would give -0.5 m/s.
  EXPECT_NEAR(ComputeVelocityAfterPressure(0, 4.0 / 3.0, 1, 1, 0.375), 0.5, 1e-15);
  // Both terms together: u 0.25 + (4/3)(1.75 - 1.375 + 0.375) = 0.25 + 1 = 1.25 m/s.
  EXPECT_NEAR(ComputeVelocityAfterPressure(0.25, 4.0 / 3.0, 1.75, 1.375, 0.375), 1.25, 1e-15);
}

TEST(ComputeVolumeErrorOfCell, CarriedPressureCancels) {
  // pressure equal to carried_pressure: the squeeze term vanishes. 0.5 + 0.25 = 0.75 m3/s.
  EXPECT_DOUBLE_EQ(ComputeVolumeErrorOfCell(0.5, 0.25, 3, 7, 7), 0.75);
}

TEST(ComputeVolumeErrorOfCell, SqueezeOpposesAPressureAboveTheCarriedOne) {
  // 1 + 0.5 - 2 (3 - 1) = -2.5 m3/s.
  EXPECT_DOUBLE_EQ(ComputeVolumeErrorOfCell(1, 0.5, 2, 3, 1), -2.5);
}

TEST(ComputeMaterialFaceCoefficients, MatchDefinition) {
  // blocked_area 0.0025 m2, face_mass 0.0375 kg, step_duration 0.01 s.
  // velocity_per_pressure = 0.01 * 0.0025 / 0.0375 = 2.5e-5 / 0.0375 = 6.6666667e-4 (m/s)/Pa.
  // flow_per_pressure = 0.01 * 0.0025^2 / 0.0375 = 6.25e-8 / 0.0375 = 1.6666667e-6 m3/(Pa s).
  const ConnectionCoefficients coefficients = ComputeMaterialFaceCoefficients(0.0025, 0.0375, 0.01);
  constexpr double kExpectedVelocityPerPressure = 2.0 / 3000.0;
  constexpr double kExpectedFlowPerPressure = 5.0 / 3000000.0;
  EXPECT_NEAR(coefficients.velocity_per_pressure, kExpectedVelocityPerPressure, 1e-15 * kExpectedVelocityPerPressure);
  EXPECT_NEAR(coefficients.flow_per_pressure, kExpectedFlowPerPressure, 1e-15 * kExpectedFlowPerPressure);
  // The printed values are these numbers to 8 digits.
  EXPECT_NEAR(coefficients.velocity_per_pressure, 6.6666667e-4, 1e-7 * 6.6666667e-4);
  EXPECT_NEAR(coefficients.flow_per_pressure, 1.6666667e-6, 1e-7 * 1.6666667e-6);
}

TEST(ComputeMaterialFaceCoefficients, FlowCarriesTheAreaTwice) {
  // Rejects flow_per_pressure = dt A / m, which equals the velocity coefficient: the ratio of the two is the area.
  const ConnectionCoefficients coefficients = ComputeMaterialFaceCoefficients(0.0025, 0.0375, 0.01);
  EXPECT_NEAR(coefficients.flow_per_pressure / coefficients.velocity_per_pressure, 0.0025, 1e-15 * 0.0025);
}

TEST(ComputeGasSqueezeAllowance, MatchesDefinition) {
  // gas_volume 3.75e-4 m3, background_pressure 101325 Pa, heat_ratio 1.4, step_duration 1e-3 s:
  // 3.75e-4 / (1.4 * 101325 * 1e-3) = 3.75e-4 / 141.855 = 1 / 378280 = 2.6435445e-6 m3/(Pa s).
  const double allowance = ComputeGasSqueezeAllowance(3.75e-4, 101325, 1.4, 1e-3);
  constexpr double kExpectedAllowance = 3.75e-4 / (1.4 * 101325 * 1e-3);
  EXPECT_NEAR(allowance, kExpectedAllowance, 1e-15 * kExpectedAllowance);
  // The value to 8 digits, so within 2e-8 relative (the design row's 2.6436e-6 rounds the last digit the wrong way).
  EXPECT_NEAR(allowance, 2.6435445e-6, 2e-8 * 2.6435445e-6);
}

TEST(ComputeMaterialVelocityAfterPressure, PushesFromHighToLow) {
  // velocity_before_pressure 0, velocity_per_pressure 2e-4 (m/s)/Pa, pressure_low 10000 / 3 Pa (printed as 3333.33),
  // pressure_high 0 Pa (an unsolved end): 2e-4 * 10000 / 3 = 2 / 3 = 0.666667 m/s. With 3333.33 itself the product is
  // 0.666666 m/s. The mirror case pushes the other way.
  constexpr double kPressureLow = 10000.0 / 3.0;
  constexpr double kExpectedVelocity = 2.0 / 3.0;
  EXPECT_NEAR(ComputeMaterialVelocityAfterPressure(0, 2e-4, kPressureLow, 0), kExpectedVelocity, 1e-15);
  EXPECT_NEAR(ComputeMaterialVelocityAfterPressure(0, 2e-4, kPressureLow, 0), 0.666667, 1e-6 * 0.666667);
  EXPECT_NEAR(ComputeMaterialVelocityAfterPressure(0, 2e-4, 0, kPressureLow), -kExpectedVelocity, 1e-15);
  // The velocity before the pressure adds: 0.25 + 2e-4 * (3000 - 1000) = 0.25 + 0.4 = 0.65 m/s.
  EXPECT_NEAR(ComputeMaterialVelocityAfterPressure(0.25, 2e-4, 3000, 1000), 0.65, 1e-15);
}

}  // namespace
}  // namespace fluidity::pressure
