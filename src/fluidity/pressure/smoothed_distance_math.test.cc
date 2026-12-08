#include "fluidity/pressure/smoothed_distance_math.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>

#include "fluidity/base/vec3.h"

namespace fluidity::pressure {
namespace {

TEST(ComputeFlatLiquidCentreOffset, AtItsThreeAnchors_IsOneQuarterAndZero) {
  EXPECT_NEAR(ComputeFlatLiquidCentreOffset(-1.0), 1.0, 1e-15);
  EXPECT_NEAR(ComputeFlatLiquidCentreOffset(0.0), 315.0 / 1280.0, 1e-15);
  EXPECT_NEAR(ComputeFlatLiquidCentreOffset(1.0), 0.0, 1e-15);
}

TEST(ComputeFlatLiquidCentreOffset, AgainstTheCentroidIntegral_AgreesAtFiveDepths) {
  // The centroid of the liquid below the height D = -b h, weighted by (1 - t^2)^4 along the normal (the weight of the
  // ball integrated over a disc), in units of h: integral of t (1 - t^2)^4 over [-1, b'] with b' = min(1, b) over the
  // integral of (1 - t^2)^4. Midpoint rule, 20,000 cells.
  for (const double depth : {-0.5, -0.1, 0.0, 0.3, 0.6}) {
    constexpr int kCellCount = 20000;
    const double high = std::min(1.0, depth);
    double moment_sum = 0.0;
    double weight_sum = 0.0;
    for (int cell = 0; cell < kCellCount; ++cell) {
      const double position = -1.0 + ((cell + 0.5) * (high + 1.0) / kCellCount);
      const double weight = std::pow(1.0 - (position * position), 4.0);
      moment_sum += position * weight;
      weight_sum += weight;
    }
    EXPECT_NEAR(ComputeFlatLiquidCentreOffset(depth), std::abs(moment_sum / weight_sum), 1e-7) << depth;
  }
}

TEST(ComputeScaledDepthOfFlatLiquid, OfTheProfile_GivesBackTheDepth) {
  for (const double depth : {-0.7, -0.3, 0.0, 0.25, 0.8}) {
    EXPECT_NEAR(ComputeScaledDepthOfFlatLiquid(ComputeFlatLiquidCentreOffset(depth)), depth, 1e-12) << depth;
  }
}

TEST(ComputeScaledDepthOfFlatLiquid, OutsideTheRange_IsTheEnds) {
  EXPECT_EQ(ComputeScaledDepthOfFlatLiquid(1.0), -1.0);
  EXPECT_EQ(ComputeScaledDepthOfFlatLiquid(2.0), -1.0);
  EXPECT_EQ(ComputeScaledDepthOfFlatLiquid(0.0), 1.0);
  EXPECT_EQ(ComputeScaledDepthOfFlatLiquid(-0.5), 1.0);
}

TEST(ComputeSmoothingWeight, ReadsOneMinusSquareCubed) {
  EXPECT_EQ(ComputeSmoothingWeight(0.0, 4.0), 1.0);
  EXPECT_EQ(ComputeSmoothingWeight(2.0, 4.0), 0.125);
  EXPECT_EQ(ComputeSmoothingWeight(4.0, 4.0), 0.0);
  EXPECT_EQ(ComputeSmoothingWeight(9.0, 4.0), 0.0);
}

TEST(ComputeSmoothedDistanceFromSums, NoLiquid_IsTheRadius) {
  EXPECT_EQ(ComputeSmoothedDistanceFromSums({.x = 1, .y = 2, .z = 3}, 0.0, {.x = 0, .y = 0, .z = 0}, 0.2), 0.2);
}

TEST(ComputeSmoothedDistanceFromSums, CentreAtTheProfilesValue_GivesThatHeight) {
  // A weighted centre 0.3 h below the point is the profile at some depth b with G(b) = 0.3; the distance is -b h.
  constexpr double kRadius = 0.2;
  const double depth = ComputeScaledDepthOfFlatLiquid(0.3);
  const Vec3 point = {.x = 1.0, .y = 2.0, .z = 3.0};
  const Vec3 position_sum = {.x = 2.0 * 1.0, .y = 2.0 * 2.0, .z = 2.0 * (3.0 - (0.3 * kRadius))};
  EXPECT_NEAR(ComputeSmoothedDistanceFromSums(point, 2.0, position_sum, kRadius), -depth * kRadius, 1e-15);
}

}  // namespace
}  // namespace fluidity::pressure
