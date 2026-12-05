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

}  // namespace
}  // namespace fluidity::pressure
