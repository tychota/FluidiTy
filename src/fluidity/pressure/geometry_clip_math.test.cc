#include "fluidity/pressure/geometry_clip_math.h"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <vector>

namespace fluidity::pressure {
namespace {

constexpr double kPieceSide = 0.1;  // m
constexpr double kPieceArea = kPieceSide * kPieceSide;  // m2

struct Point2 {
  double x;
  double y;
};

// Cuts the polygon with the half plane `normal . point + offset > 0` (Sutherland-Hodgman) and gives what is kept.
std::vector<Point2> ComputeKeptPositivePart(const std::vector<Point2>& polygon, Point2 normal, double offset) {
  std::vector<Point2> kept;
  for (std::size_t index = 0; index < polygon.size(); ++index) {
    const Point2 current = polygon[index];
    const Point2 next = polygon[(index + 1) % polygon.size()];
    const double current_value = normal.x * current.x + normal.y * current.y + offset;
    const double next_value = normal.x * next.x + normal.y * next.y + offset;
    if (current_value > 0.0) {
      kept.push_back(current);
    }
    if ((current_value > 0.0) != (next_value > 0.0)) {
      const double fraction = current_value / (current_value - next_value);
      kept.push_back(
          {.x = current.x + fraction * (next.x - current.x), .y = current.y + fraction * (next.y - current.y)}
      );
    }
  }
  return kept;
}

double ComputePolygonArea(const std::vector<Point2>& polygon) {
  double twice_area = 0.0;
  for (std::size_t index = 0; index < polygon.size(); ++index) {
    const Point2 current = polygon[index];
    const Point2 next = polygon[(index + 1) % polygon.size()];
    twice_area += current.x * next.y - next.x * current.y;
  }
  return 0.5 * std::abs(twice_area);
}

TEST(ComputeFaceAreas, NoSolidLiquidPlaneAcross_SplitsAreaExactly) {
  // Corners 0 and 1 are at height 0, corners 2 and 3 at 0.1 m: the liquid surface is the plane z = 0.037.
  const std::array<double, 4> distance_to_surface = {-0.037, -0.037, 0.063, 0.063};
  const std::array<double, 4> distance_to_solid = {1.0, 1.0, 1.0, 1.0};
  const FaceAreas areas = ComputeFaceAreas(distance_to_surface.data(), distance_to_solid.data(), kPieceArea);
  EXPECT_NEAR(areas.air_open_area, kPieceSide * 0.063, 1e-12);
  EXPECT_NEAR(areas.open_area, 0.01, 1e-12);
}

TEST(ComputeFaceAreas, AllSolidDistancesZero_IsClosed) {
  const std::array<double, 4> distance_to_surface = {-1.0, -1.0, 1.0, 1.0};
  const std::array<double, 4> distance_to_solid = {0.0, 0.0, 0.0, 0.0};
  const FaceAreas areas = ComputeFaceAreas(distance_to_surface.data(), distance_to_solid.data(), kPieceArea);
  EXPECT_EQ(areas.open_area, 0.0);
  EXPECT_EQ(areas.air_open_area, 0.0);
  std::array<double, 4> corner_area{};
  ComputeBlockedCornerAreas(distance_to_solid.data(), kPieceArea, corner_area.data());
  EXPECT_NEAR(corner_area[0] + corner_area[1] + corner_area[2] + corner_area[3], kPieceArea, 1e-15);
}

TEST(ComputeFaceAreas, SlantedSolid_MatchesPolygonClip) {
  // Solid distance (x + y - 0.13) / sqrt(2) over the square; corners 0..3 are (0,0), (h,0), (0,h), (h,h).
  const double scale = 1.0 / std::numbers::sqrt2;
  const std::array<double, 4> distance_to_solid = {
      (0.0 + 0.0 - 0.13) * scale,
      (kPieceSide + 0.0 - 0.13) * scale,
      (0.0 + kPieceSide - 0.13) * scale,
      (kPieceSide + kPieceSide - 0.13) * scale,
  };
  const std::array<double, 4> distance_to_surface = {-1.0, -1.0, -1.0, -1.0};
  const FaceAreas areas = ComputeFaceAreas(distance_to_surface.data(), distance_to_solid.data(), kPieceArea);
  const std::vector<Point2> square = {
      {.x = 0.0, .y = 0.0},
      {.x = kPieceSide, .y = 0.0},
      {.x = kPieceSide, .y = kPieceSide},
      {.x = 0.0, .y = kPieceSide},
  };
  const double expected_open_area =
      ComputePolygonArea(ComputeKeptPositivePart(square, {.x = scale, .y = scale}, -0.13 * scale));
  EXPECT_GT(expected_open_area, 0.0);
  EXPECT_NEAR(areas.open_area, expected_open_area, 1e-15);
  EXPECT_EQ(areas.air_open_area, 0.0);
}

TEST(ComputeBlockedCornerAreas, OneBlockedCorner_SharesToItsNeighbours) {
  // Only corner 3 is blocked; corner 3 is shared by both triangles, so the others get a part too.
  const std::array<double, 4> distance_to_solid = {1.0, 1.0, 1.0, -1.0};
  std::array<double, 4> corner_area{};
  ComputeBlockedCornerAreas(distance_to_solid.data(), kPieceArea, corner_area.data());
  const double sum = corner_area[0] + corner_area[1] + corner_area[2] + corner_area[3];
  const FaceAreas areas = ComputeFaceAreas(distance_to_solid.data(), distance_to_solid.data(), kPieceArea);
  EXPECT_NEAR(sum, kPieceArea - areas.open_area, 1e-15);
  EXPECT_GT(corner_area[3], corner_area[1]);
  EXPECT_GT(corner_area[1], 0.0);
  EXPECT_NEAR(corner_area[1], corner_area[2], 1e-18);
}

TEST(ComputeLiquidShare, NearZero_IsRaisedAndFlagged) {
  const LiquidShare liquid_share = ComputeLiquidShare(-1e-9, 0.1);
  EXPECT_EQ(liquid_share.share, kMinLiquidShare);
  EXPECT_TRUE(liquid_share.was_raised);
}

TEST(ComputeLiquidShare, ThroughTheSurface_IsTheCrossingFraction) {
  const LiquidShare liquid_share = ComputeLiquidShare(-0.03, 0.07);
  EXPECT_NEAR(liquid_share.share, 0.3, 1e-15);
  EXPECT_FALSE(liquid_share.was_raised);
}

TEST(ComputeLiquidShare, OtherSideAlsoNegative_IsCappedAtOne) {
  const LiquidShare liquid_share = ComputeLiquidShare(-0.3, -0.1);
  EXPECT_EQ(liquid_share.share, 1.0);
  EXPECT_FALSE(liquid_share.was_raised);
  const LiquidShare farther_in = ComputeLiquidShare(-0.1, -0.3);
  EXPECT_EQ(farther_in.share, 1.0);
  EXPECT_FALSE(farther_in.was_raised);
}

}  // namespace
}  // namespace fluidity::pressure
