#include "fluidity/pressure/smoothed_distance_math.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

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

TEST(ComputeFoldedCoordinate, InsideIsKeptBitForBit_PastAPlaneIsReflected) {
  const AxisMirrorPlanes both = {.has_low = true, .has_high = true, .low = 0.0, .high = 1.0};
  EXPECT_EQ(ComputeFoldedCoordinate(0.3, both), 0.3);
  EXPECT_EQ(ComputeFoldedCoordinate(-0.25, both), 0.25);
  EXPECT_EQ(ComputeFoldedCoordinate(1.25, both), 0.75);
  EXPECT_EQ(ComputeFoldedCoordinate(2.25, both), 0.25);
  EXPECT_EQ(ComputeFoldedCoordinate(-1.25, both), 0.75);
  const AxisMirrorPlanes low_only = {.has_low = true, .has_high = false, .low = 2.0, .high = 0.0};
  EXPECT_EQ(ComputeFoldedCoordinate(1.5, low_only), 2.5);
  EXPECT_EQ(ComputeFoldedCoordinate(100.0, low_only), 100.0);
  const AxisMirrorPlanes none = {};
  EXPECT_EQ(ComputeFoldedCoordinate(-7.0, none), -7.0);
}

// The images an axis gives, in the order of the calls, kept in a fixed array so that the callback cannot throw.
struct ImageList {
  std::array<double, 64> values{};
  std::size_t count = 0;
};

ImageList BuildImageList(double coordinate, const AxisMirrorPlanes& planes, double radius) {
  ImageList list;
  ApplyAxisMirrorImages(coordinate, planes, radius, [&list](double image) noexcept {
    if (list.count < list.values.size()) {
      list.values[list.count] = image;
      ++list.count;
    }
  });
  return list;
}

bool ComputeListHolds(const ImageList& list, double image) {
  return std::ranges::find(list.values.begin(), list.values.begin() + static_cast<std::ptrdiff_t>(list.count), image)
      != list.values.begin() + static_cast<std::ptrdiff_t>(list.count);
}

TEST(ApplyAxisMirrorImages, NoPlane_GivesTheCoordinateOnly) {
  const AxisMirrorPlanes no_planes = {};
  const ImageList list = BuildImageList(0.25, no_planes, 4.0);
  ASSERT_EQ(list.count, std::size_t{1});
  EXPECT_EQ(list.values[0], 0.25);
}

TEST(ApplyAxisMirrorImages, OnePlane_GivesTheCoordinateThenItsReflection) {
  const ImageList low = BuildImageList(0.25, {.has_low = true, .has_high = false, .low = 0.0, .high = 0.0}, 4.0);
  ASSERT_EQ(low.count, std::size_t{2});
  EXPECT_EQ(low.values[0], 0.25);
  EXPECT_EQ(low.values[1], -0.25);
  const ImageList high = BuildImageList(0.25, {.has_low = false, .has_high = true, .low = 0.0, .high = 1.0}, 4.0);
  ASSERT_EQ(high.count, std::size_t{2});
  EXPECT_EQ(high.values[0], 0.25);
  EXPECT_EQ(high.values[1], 1.75);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ApplyAxisMirrorImages, BothPlanes_GiveEveryImageInAscendingPeriods) {
  // Width 1, period 2: the images are 0.25 + 2 k and -0.25 + 2 k, the coordinate before its reflection for each k.
  const ImageList list = BuildImageList(0.25, {.has_low = true, .has_high = true, .low = 0.0, .high = 1.0}, 0.5);
  ASSERT_GE(list.count, std::size_t{6});
  EXPECT_EQ(list.count % 2, std::size_t{0});
  for (std::size_t pair = 0; pair + 1 < list.count; pair += 2) {
    EXPECT_EQ(list.values[pair + 1], list.values[pair] - 0.5);
  }
  EXPECT_TRUE(ComputeListHolds(list, 0.25));
  EXPECT_TRUE(ComputeListHolds(list, -0.25));
  EXPECT_TRUE(ComputeListHolds(list, 2.25));
  EXPECT_TRUE(ComputeListHolds(list, 1.75));
}

TEST(ComputeIsInsideMirrorBox, PlanesAreIncluded_AnAxisWithoutPlanesIsFree) {
  MirrorBox box;
  box.x = {.has_low = true, .has_high = true, .low = 0.0, .high = 1.0};
  EXPECT_TRUE(ComputeIsInsideMirrorBox({.x = 0.0, .y = 100.0, .z = -100.0}, box));
  EXPECT_TRUE(ComputeIsInsideMirrorBox({.x = 1.0, .y = 0.0, .z = 0.0}, box));
  EXPECT_FALSE(ComputeIsInsideMirrorBox({.x = 1.0001, .y = 0.0, .z = 0.0}, box));
  EXPECT_TRUE(ComputeHasMirrorPlane(box));
  EXPECT_FALSE(ComputeHasMirrorPlane(MirrorBox{}));
}

}  // namespace
}  // namespace fluidity::pressure
