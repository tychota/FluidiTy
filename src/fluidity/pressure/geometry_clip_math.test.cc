#include "fluidity/pressure/geometry_clip_math.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <span>
#include <string>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/vec3.h"
#include "fluidity/pressure/pressure_error.h"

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

TEST(ComputeBlockedCornerAreas, OneBlockedCorner_GivesTheIntegralOfEachWeight) {
  // Blocked where w3 >= 1/2 in each triangle, a quarter of it; the mean weights there are 1/6, 1/6, 2/3 (triangle
  // {0,1,3}) and the same for {0,2,3}, so the corners get area/24, area/48, area/48 and area/6.
  const std::array<double, 4> distance_to_solid = {1.0, 1.0, 1.0, -1.0};
  std::array<double, 4> corner_area{};
  ComputeBlockedCornerAreas(distance_to_solid.data(), kPieceArea, corner_area.data());
  EXPECT_NEAR(corner_area[0], kPieceArea / 24.0, 1e-18);
  EXPECT_NEAR(corner_area[1], kPieceArea / 48.0, 1e-18);
  EXPECT_NEAR(corner_area[2], kPieceArea / 48.0, 1e-18);
  EXPECT_NEAR(corner_area[3], kPieceArea / 6.0, 1e-18);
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

TEST(ComputeShareCentreDistances, BothSmoothedOnTheirSides_AreTaken) {
  const ShareCentreDistances centres = ComputeShareCentreDistances(-0.067, -0.01, 0.329, 0.02);
  EXPECT_NEAR(centres.liquid, -0.077, 1e-15);
  EXPECT_NEAR(centres.other, 0.349, 1e-15);
}

TEST(ComputeShareCentreDistances, OneSmoothedAcrossZero_TakesBothPresent) {
  // Smoothed liquid +0.060, smoothed air +0.972: the liquid one crossed, so neither smoothed value is used.
  const ShareCentreDistances liquid_crossed = ComputeShareCentreDistances(-0.067, 0.127, 0.329, 0.643);
  EXPECT_EQ(liquid_crossed.liquid, -0.067);
  EXPECT_EQ(liquid_crossed.other, 0.329);
  // The air one crossed: smoothed liquid -0.1, smoothed air -0.01.
  const ShareCentreDistances air_crossed = ComputeShareCentreDistances(-0.067, -0.033, 0.329, -0.339);
  EXPECT_EQ(air_crossed.liquid, -0.067);
  EXPECT_EQ(air_crossed.other, 0.329);
}

TEST(ComputeShareCentreDistances, ACellWithNoShift_TakesBothPresent) {
  const ShareCentreDistances centres = ComputeShareCentreDistances(-0.067, -0.01, 0.329, 0.0);
  EXPECT_EQ(centres.liquid, -0.067);
  EXPECT_EQ(centres.other, 0.329);
}

TEST(ComputeUnraisedLiquidShare, NearZero_IsNotRaised) {
  // 0.001 / (0.001 + 0.1) = 0.0099: ComputeLiquidShare raises it to 0.05, the unraised share keeps it.
  const double unraised = ComputeUnraisedLiquidShare(-0.001, 0.1);
  EXPECT_NEAR(unraised, 0.001 / 0.101, 1e-15);
  EXPECT_LT(unraised, kMinLiquidShare);
  const LiquidShare raised = ComputeLiquidShare(-0.001, 0.1);
  EXPECT_EQ(raised.share, kMinLiquidShare);
  EXPECT_TRUE(raised.was_raised);
}

TEST(ComputeUnraisedLiquidShare, ThroughTheSurface_IsTheCrossingFraction) {
  EXPECT_NEAR(ComputeUnraisedLiquidShare(-0.03, 0.07), 0.3, 1e-15);
  EXPECT_NEAR(ComputeUnraisedLiquidShare(-0.0125, 0.0375), 0.25, 1e-15);
}

TEST(ComputeUnraisedLiquidShare, OtherCentreNotFartherOut_OrNotFinite_IsOne) {
  EXPECT_EQ(ComputeUnraisedLiquidShare(-0.3, -0.1), 1.0);
  EXPECT_EQ(ComputeUnraisedLiquidShare(-0.1, -0.3), 1.0);
  EXPECT_EQ(ComputeUnraisedLiquidShare(-0.1, std::numeric_limits<double>::quiet_NaN()), 1.0);
}

TEST(ComputeUnraisedLiquidShare, LiquidCentreAtOrAboveTheSurface_IsZero) {
  EXPECT_EQ(ComputeUnraisedLiquidShare(0.0, 0.1), 0.0);
  EXPECT_EQ(ComputeUnraisedLiquidShare(0.02, 0.1), 0.0);
}

constexpr double kCellWidth = 0.1;  // m

// Fills the 8 corner values of a field of the point (x, y, z) m, corner bit 0 = x, 1 = y, 2 = z.
template <typename Field>
std::array<double, 8> ComputeCornerValues(Field field) {
  std::array<double, 8> values{};
  const std::array<double, 2> coordinate = {0.0, kCellWidth};
  for (int corner = 0; corner < 8; ++corner) {
    values[corner] = field(coordinate[corner % 2], coordinate[(corner / 2) % 2], coordinate[corner / 4]);
  }
  return values;
}

TEST(ToTetrahedronCorner, EveryTetrahedron_ShareTheBodyDiagonal) {
  const std::array<std::array<int, 4>, 6> expected = {
      std::array<int, 4>{0, 1, 3, 7},
      std::array<int, 4>{0, 1, 5, 7},
      std::array<int, 4>{0, 2, 3, 7},
      std::array<int, 4>{0, 2, 6, 7},
      std::array<int, 4>{0, 4, 5, 7},
      std::array<int, 4>{0, 4, 6, 7},
  };
  for (int tetrahedron = 0; tetrahedron < 6; ++tetrahedron) {
    for (int vertex = 0; vertex < 4; ++vertex) {
      EXPECT_EQ(ToTetrahedronCorner(tetrahedron, vertex), expected[tetrahedron][vertex]);
    }
  }
}

TEST(ComputeCellVolumes, FlatSurfaceNoSolid_IsExactLayer) {
  const auto distance_to_surface = ComputeCornerValues([](double, double, double z) {
    return z - 0.037;
  });
  const auto distance_to_solid = ComputeCornerValues([](double, double, double) {
    return 1.0;
  });
  const CellVolumes volumes = ComputeCellVolumes(distance_to_surface.data(), distance_to_solid.data(), kCellWidth);
  EXPECT_NEAR(volumes.filled_volume, 0.1 * 0.1 * 0.037, 1e-12);
  EXPECT_NEAR(volumes.air_volume, 0.1 * 0.1 * 0.063, 1e-12);
  EXPECT_NEAR(volumes.open_volume, 1e-3, 1e-12);
}

TEST(ComputeCellVolumes, FlatSurfaceAndSlantedSolid_MatchPrism) {
  const double scale = 1.0 / std::numbers::sqrt2;
  const auto distance_to_surface = ComputeCornerValues([](double, double, double z) {
    return z - 0.037;
  });
  const auto distance_to_solid = ComputeCornerValues([scale](double x, double, double z) {
    return (x + z - 0.12) * scale;
  });
  const CellVolumes volumes = ComputeCellVolumes(distance_to_surface.data(), distance_to_solid.data(), kCellWidth);
  // The (x, z) section is a square; the prism is that section times the 0.1 m of y.
  const std::vector<Point2> square = {
      {.x = 0.0, .y = 0.0},
      {.x = kCellWidth, .y = 0.0},
      {.x = kCellWidth, .y = kCellWidth},
      {.x = 0.0, .y = kCellWidth},
  };
  const std::vector<Point2> open_section = ComputeKeptPositivePart(square, {.x = scale, .y = scale}, -0.12 * scale);
  const std::vector<Point2> filled_section = ComputeKeptPositivePart(open_section, {.x = 0.0, .y = -1.0}, 0.037);
  const std::vector<Point2> air_section = ComputeKeptPositivePart(open_section, {.x = 0.0, .y = 1.0}, -0.037);
  EXPECT_GT(ComputePolygonArea(filled_section), 0.0);
  EXPECT_NEAR(volumes.filled_volume, ComputePolygonArea(filled_section) * kCellWidth, 1e-12);
  EXPECT_NEAR(volumes.air_volume, ComputePolygonArea(air_section) * kCellWidth, 1e-12);
  EXPECT_NEAR(volumes.open_volume, ComputePolygonArea(open_section) * kCellWidth, 1e-12);
}

TEST(ComputeCellVolumes, AllSurfaceDistancesZero_HoldsNoLiquid) {
  const std::array<double, 8> distance_to_surface = {};
  const std::array<double, 8> distance_to_solid = {1, 1, 1, 1, 1, 1, 1, 1};
  const CellVolumes volumes = ComputeCellVolumes(distance_to_surface.data(), distance_to_solid.data(), kCellWidth);
  EXPECT_EQ(volumes.filled_volume, 0.0);
  EXPECT_EQ(volumes.air_volume, 0.0);
  EXPECT_NEAR(volumes.open_volume, 1e-3, 1e-15);
}

TEST(ComputeCellVolumes, SolidDistancesAllZero_IsBlockedWhole) {
  const std::array<double, 8> distance_to_surface = {-1, -1, -1, -1, -1, -1, -1, -1};
  const std::array<double, 8> distance_to_solid = {};
  const CellVolumes volumes = ComputeCellVolumes(distance_to_surface.data(), distance_to_solid.data(), kCellWidth);
  EXPECT_EQ(volumes.filled_volume, 0.0);
  EXPECT_EQ(volumes.open_volume, 0.0);
}

TEST(ComputeCellVolumes, WholeCellLiquidAndOpen_IsTheCellVolume) {
  const std::array<double, 8> distance_to_surface = {-1, -1, -1, -1, -1, -1, -1, -1};
  const std::array<double, 8> distance_to_solid = {1, 1, 1, 1, 1, 1, 1, 1};
  const CellVolumes volumes = ComputeCellVolumes(distance_to_surface.data(), distance_to_solid.data(), kCellWidth);
  EXPECT_NEAR(volumes.filled_volume, 1e-3, 1e-15);
  EXPECT_EQ(volumes.air_volume, 0.0);
}

TEST(ComputeCellVolumes, OneWetCornerOnly_IsNotItsShareOfTheCell) {
  // Corner 0 only is wet (distance -0.01 m, the others +0.09 m or more): the liquid is a small corner of the cell,
  // not 1/8 of it.
  const std::array<double, 8> distance_to_surface = {-0.01, 0.09, 0.09, 0.19, 0.09, 0.19, 0.19, 0.29};
  const std::array<double, 8> distance_to_solid = {1, 1, 1, 1, 1, 1, 1, 1};
  const CellVolumes volumes = ComputeCellVolumes(distance_to_surface.data(), distance_to_solid.data(), kCellWidth);
  // The plane x + y + z = 0.01 cuts a tetrahedron of edge 0.01 m: 0.01^3 / 6.
  EXPECT_NEAR(volumes.filled_volume, 1e-6 / 6.0, 1e-15);
}

TEST(CheckCellSplitBySolid, TwoWetCornersSeparatedBySolid_IsSplit) {
  // Corners 0 and 7 are wet and open; the other six are solid.
  const std::array<double, 8> distance_to_surface = {-1, -1, -1, -1, -1, -1, -1, -1};
  const std::array<double, 8> distance_to_solid = {1, -1, -1, -1, -1, -1, -1, 1};
  EXPECT_EQ(
      CheckCellSplitBySolid(distance_to_surface.data(), distance_to_solid.data()),
      PressureError::kCellSplitBySolid
  );
}

TEST(CheckCellSplitBySolid, OneConnectedOpenPart_IsNone) {
  const std::array<double, 8> distance_to_surface = {-1, -1, -1, -1, 1, 1, 1, 1};
  const std::array<double, 8> distance_to_solid = {1, 1, 1, 1, 1, 1, 1, 1};
  EXPECT_EQ(CheckCellSplitBySolid(distance_to_surface.data(), distance_to_solid.data()), PressureError::kNone);
}

TEST(CheckCellSplitBySolid, TwoWetCornersJoinedThroughAnOpenAirCorner_IsNone) {
  // Corners 0 and 3 are wet; corner 1 is open air between them; the others are solid.
  const std::array<double, 8> distance_to_surface = {-1, 1, 1, -1, 1, 1, 1, 1};
  const std::array<double, 8> distance_to_solid = {1, 1, -1, 1, -1, -1, -1, -1};
  EXPECT_EQ(CheckCellSplitBySolid(distance_to_surface.data(), distance_to_solid.data()), PressureError::kNone);
}

TEST(CheckCellSplitBySolid, WetCornerOnTheSurface_IsNotWetAndIsNone) {
  // The surface lies on the top face (0 m at corners 4 to 7, -0.1 m at corners 0 to 3). Corners 0 and 7 are open and
  // the other six are solid. Corner 7 is on the surface, so it holds no liquid and only one open part is wet.
  const std::array<double, 8> distance_to_surface = {-0.1, -0.1, -0.1, -0.1, 0, 0, 0, 0};
  const std::array<double, 8> distance_to_solid = {1, -1, -1, -1, -1, -1, -1, 1};
  EXPECT_EQ(CheckCellSplitBySolid(distance_to_surface.data(), distance_to_solid.data()), PressureError::kNone);
}

TEST(CheckCellSplitBySolid, SolidCornersOnly_IsNone) {
  const std::array<double, 8> distance_to_surface = {-1, -1, -1, -1, -1, -1, -1, -1};
  const std::array<double, 8> distance_to_solid = {-1, -1, -1, -1, -1, -1, -1, -1};
  EXPECT_EQ(CheckCellSplitBySolid(distance_to_surface.data(), distance_to_solid.data()), PressureError::kNone);
}

// The distances of a cell of width kCellWidth at height z above its low corner: corner bit 2 is the high z.
std::array<double, 8> BuildHeightDistances(double offset_below_height) {
  std::array<double, 8> distance{};
  for (int corner = 0; corner < 8; ++corner) {
    const double corner_height = clip_detail::ComputeCornerBit(corner, 2) * kCellWidth;
    distance[static_cast<std::size_t>(corner)] = corner_height - offset_below_height;
  }
  return distance;
}

TEST(ComputeCellEighthVolumes, FlatSurfaceAtThreeQuarters_IsExact) {
  // The surface is z = 0.075 m: the four low eighths are full (0.05^3 m3), the four high ones hold 0.025 m of height.
  const std::array<double, 8> distance_to_surface = BuildHeightDistances(0.075);
  const std::array<double, 8> distance_to_solid = {1, 1, 1, 1, 1, 1, 1, 1};
  std::array<double, 8> eighth_volume{};
  ComputeCellEighthVolumes(distance_to_surface.data(), distance_to_solid.data(), kCellWidth, eighth_volume.data());
  for (int eighth = 0; eighth < 8; ++eighth) {
    const double expected_volume = clip_detail::ComputeCornerBit(eighth, 2) == 0 ? 1.25e-4 : 6.25e-5;
    EXPECT_NEAR(eighth_volume[static_cast<std::size_t>(eighth)], expected_volume, 1e-12);
  }
}

TEST(ComputeCellEighthVolumes, FlatSurfaceAcrossXThenY_FillsTheLowEighthsOfThatAxis) {
  // The surface is x = 0.075 m, then y = 0.075 m, liquid on the low side: the eighths with the low bit of the cut axis
  // are full (0.05^3 m3) and the ones with the high bit hold 0.025 m of width, which pins bits 0 and 1.
  const std::array<double, 8> distance_to_solid = {1, 1, 1, 1, 1, 1, 1, 1};
  for (int cut_axis = 0; cut_axis < 2; ++cut_axis) {
    std::array<double, 8> distance_to_surface{};
    for (int corner = 0; corner < 8; ++corner) {
      distance_to_surface[static_cast<std::size_t>(corner)] =
          clip_detail::ComputeCornerBit(corner, cut_axis) * kCellWidth - 0.075;
    }
    std::array<double, 8> eighth_volume{};
    ComputeCellEighthVolumes(distance_to_surface.data(), distance_to_solid.data(), kCellWidth, eighth_volume.data());
    for (int eighth = 0; eighth < 8; ++eighth) {
      const double expected_volume = clip_detail::ComputeCornerBit(eighth, cut_axis) == 0 ? 1.25e-4 : 6.25e-5;
      EXPECT_NEAR(eighth_volume[static_cast<std::size_t>(eighth)], expected_volume, 1e-12);
    }
  }
}

TEST(ComputeLiquidCoveredSolid, FlatFloorUnderLiquid_CentreAndAreaExact) {
  // The floor is z = 0.02 m and the surface z = 0.07 m: liquid lies on the whole floor of the cell.
  const std::array<double, 8> distance_to_surface = BuildHeightDistances(0.07);
  const std::array<double, 8> distance_to_solid = BuildHeightDistances(0.02);
  const CoveredPart covered =
      ComputeLiquidCoveredSolid(distance_to_surface.data(), distance_to_solid.data(), kCellWidth);
  EXPECT_NEAR(covered.area, 0.01, 1e-12);
  EXPECT_NEAR(covered.centre_offset.x, 0.05, 1e-12);
  EXPECT_NEAR(covered.centre_offset.y, 0.05, 1e-12);
  EXPECT_NEAR(covered.centre_offset.z, 0.02, 1e-12);
}

TEST(ComputeLiquidCoveredSolid, SurfaceBelowTheFloor_HasNoCoveredPart) {
  const std::array<double, 8> distance_to_surface = BuildHeightDistances(0.01);
  const std::array<double, 8> distance_to_solid = BuildHeightDistances(0.02);
  const CoveredPart covered =
      ComputeLiquidCoveredSolid(distance_to_surface.data(), distance_to_solid.data(), kCellWidth);
  EXPECT_EQ(covered.area, 0.0);
}

TEST(ComputeLiquidCoveredSolid, SurfaceAcrossTheFloor_CoversOnlyTheWetHalf) {
  // Floor z = 0.02 m. The surface is the plane x = 0.04 m, liquid on the low x side: a 0.04 by 0.1 m part.
  std::array<double, 8> distance_to_surface{};
  for (int corner = 0; corner < 8; ++corner) {
    distance_to_surface[static_cast<std::size_t>(corner)] =
        clip_detail::ComputeCornerBit(corner, 0) * kCellWidth - 0.04;
  }
  const std::array<double, 8> distance_to_solid = BuildHeightDistances(0.02);
  const CoveredPart covered =
      ComputeLiquidCoveredSolid(distance_to_surface.data(), distance_to_solid.data(), kCellWidth);
  EXPECT_NEAR(covered.area, 0.004, 1e-12);
  EXPECT_NEAR(covered.centre_offset.x, 0.02, 1e-12);
  EXPECT_NEAR(covered.centre_offset.y, 0.05, 1e-12);
  EXPECT_NEAR(covered.centre_offset.z, 0.02, 1e-12);
}

TEST(ComputeLiquidCoveredOpenCentre, EmptyPart_IsPieceCentre) {
  // An X piece (in-plane axes y and z) with all of it solid: the centre is the piece's centre, 0.05 m on y and z.
  const std::array<double, 4> distance_to_surface = {-1, -1, -1, -1};
  const std::array<double, 4> distance_to_solid = {-1, -1, -1, -1};
  const Vec3 centre = ComputeLiquidCoveredOpenCentre(
      distance_to_surface.data(),
      distance_to_solid.data(),
      kCellWidth * kCellWidth,
      Axis::kX
  );
  EXPECT_NEAR(centre.x, 0.0, 1e-12);
  EXPECT_NEAR(centre.y, 0.05, 1e-12);
  EXPECT_NEAR(centre.z, 0.05, 1e-12);
}

TEST(ComputeLiquidCoveredOpenCentre, WholePieceWetOpen_IsPieceCentre) {
  const std::array<double, 4> distance_to_surface = {-1, -1, -1, -1};
  const std::array<double, 4> distance_to_solid = {1, 1, 1, 1};
  const Vec3 centre = ComputeLiquidCoveredOpenCentre(
      distance_to_surface.data(),
      distance_to_solid.data(),
      kCellWidth * kCellWidth,
      Axis::kY
  );
  EXPECT_NEAR(centre.x, 0.05, 1e-12);
  EXPECT_NEAR(centre.y, 0.0, 1e-12);
  EXPECT_NEAR(centre.z, 0.05, 1e-12);
}

TEST(ComputeLiquidCoveredOpenCentre, LiquidOnTheLowHalf_IsCentreOfThatHalf) {
  // A Z piece (in-plane axes x and y), liquid where x < 0.04 m: the part is 0.04 by 0.1 m, centred at x = 0.02 m.
  const std::array<double, 4> distance_to_surface = {-0.04, 0.06, -0.04, 0.06};
  const std::array<double, 4> distance_to_solid = {1, 1, 1, 1};
  const Vec3 centre = ComputeLiquidCoveredOpenCentre(
      distance_to_surface.data(),
      distance_to_solid.data(),
      kCellWidth * kCellWidth,
      Axis::kZ
  );
  EXPECT_NEAR(centre.x, 0.02, 1e-12);
  EXPECT_NEAR(centre.y, 0.05, 1e-12);
  EXPECT_NEAR(centre.z, 0.0, 1e-12);
}

// ---- Pieces whose corners lie on planes that bound open space ----

// clang-tidy: a test expands one branch for each EXPECT_ macro, and these tests loop over cases.
// NOLINTBEGIN(readability-function-cognitive-complexity)

// Gives bit `index` of `value`, 0 or 1.
int ToBit(int value, int index) {
  return clip_detail::ComputeCornerBit(value, index);
}

// A plane that bounds a cell or a face piece: perpendicular to `axis` (0 to 2 in a cell, 0 to 1 in a face piece, the
// lower in-plane axis first), on its low side (`side` 0) or its high side (`side` 1).
struct BoundaryPlane {
  int axis;
  int side;
};

// Gives the distance, m, at corner `corner` of a cell or face piece of side kCellWidth to the nearest of `planes`: 0 on
// a plane and kCellWidth on the opposite side. `sign` is 1 for a solid distance and -1 for a surface distance, so a
// surface distance is 0 on its planes and negative elsewhere.
double ComputeCornerDistanceToPlanes(int corner, std::span<const BoundaryPlane> planes, double sign) {
  double nearest = std::numeric_limits<double>::infinity();
  for (const BoundaryPlane& plane : planes) {
    const int corner_side = ToBit(corner, plane.axis);
    const double distance = corner_side == plane.side ? 0.0 : kCellWidth;
    nearest = std::min(nearest, distance);
  }
  return sign * nearest;
}

std::array<double, 8> ComputeCellCornerDistances(std::span<const BoundaryPlane> planes, double sign) {
  std::array<double, 8> distance{};
  for (int corner = 0; corner < 8; ++corner) {
    distance[static_cast<std::size_t>(corner)] = ComputeCornerDistanceToPlanes(corner, planes, sign);
  }
  return distance;
}

std::array<double, 4> ComputePieceCornerDistances(std::span<const BoundaryPlane> planes, double sign) {
  std::array<double, 4> distance{};
  for (int corner = 0; corner < 4; ++corner) {
    distance[static_cast<std::size_t>(corner)] = ComputeCornerDistanceToPlanes(corner, planes, sign);
  }
  return distance;
}

// The cell's volume, m3.
constexpr double kWholeCellVolume = kCellWidth * kCellWidth * kCellWidth;

// A solid on the planes bounds open space: the cell between a low and a high plane, or two planes of one side, keeps
// its whole volume. All 12 pairs of a plane of one axis with a plane of another.
TEST(ComputeCellVolumes, SolidPlanesOnTwoFacesOfTheCell_KeepWholeVolume) {
  const std::array<double, 8> distance_to_surface = {-1, -1, -1, -1, -1, -1, -1, -1};
  for (int first_axis = 0; first_axis < 3; ++first_axis) {
    for (int second_axis = first_axis + 1; second_axis < 3; ++second_axis) {
      for (int first_side = 0; first_side < 2; ++first_side) {
        for (int second_side = 0; second_side < 2; ++second_side) {
          const std::array<BoundaryPlane, 2> planes = {
              BoundaryPlane{.axis = first_axis, .side = first_side},
              BoundaryPlane{.axis = second_axis, .side = second_side},
          };
          const std::array<double, 8> distance_to_solid = ComputeCellCornerDistances(planes, 1.0);
          const CellVolumes volumes =
              ComputeCellVolumes(distance_to_surface.data(), distance_to_solid.data(), kCellWidth);
          EXPECT_NEAR(volumes.open_volume, kWholeCellVolume, 1e-15)
              << "axes " << first_axis << " " << second_axis << " sides " << first_side << " " << second_side;
          EXPECT_NEAR(volumes.filled_volume, kWholeCellVolume, 1e-15);
          EXPECT_EQ(volumes.air_volume, 0.0);
        }
      }
    }
  }
}

// The 8 corners of three planes, one of each axis, low or high: the cell keeps its whole volume.
TEST(ComputeCellVolumes, SolidPlanesOnThreeFacesOfTheCell_KeepWholeVolume) {
  const std::array<double, 8> distance_to_surface = {-1, -1, -1, -1, -1, -1, -1, -1};
  for (int sides = 0; sides < 8; ++sides) {
    const std::array<BoundaryPlane, 3> planes = {
        BoundaryPlane{.axis = 0, .side = ToBit(sides, 0)},
        BoundaryPlane{.axis = 1, .side = ToBit(sides, 1)},
        BoundaryPlane{.axis = 2, .side = ToBit(sides, 2)},
    };
    const std::array<double, 8> distance_to_solid = ComputeCellCornerDistances(planes, 1.0);
    const CellVolumes volumes = ComputeCellVolumes(distance_to_surface.data(), distance_to_solid.data(), kCellWidth);
    EXPECT_NEAR(volumes.open_volume, kWholeCellVolume, 1e-15) << "sides " << sides;
    EXPECT_NEAR(volumes.filled_volume, kWholeCellVolume, 1e-15) << "sides " << sides;
  }
}

// The liquid twin: a liquid box whose planes lie on two faces of the cell, or on three, holds the whole cell.
TEST(ComputeCellVolumes, LiquidBoxPlanesOnFacesOfTheCell_HoldWholeLiquid) {
  const std::array<double, 8> distance_to_solid = {1, 1, 1, 1, 1, 1, 1, 1};
  for (int first_axis = 0; first_axis < 3; ++first_axis) {
    for (int second_axis = first_axis + 1; second_axis < 3; ++second_axis) {
      for (int sides = 0; sides < 4; ++sides) {
        const std::array<BoundaryPlane, 2> planes = {
            BoundaryPlane{.axis = first_axis, .side = ToBit(sides, 0)},
            BoundaryPlane{.axis = second_axis, .side = ToBit(sides, 1)},
        };
        const std::array<double, 8> distance_to_surface = ComputeCellCornerDistances(planes, -1.0);
        const CellVolumes volumes =
            ComputeCellVolumes(distance_to_surface.data(), distance_to_solid.data(), kCellWidth);
        EXPECT_NEAR(volumes.filled_volume, kWholeCellVolume, 1e-15)
            << "axes " << first_axis << " " << second_axis << " sides " << sides;
        EXPECT_EQ(volumes.air_volume, 0.0);
      }
    }
  }
  for (int sides = 0; sides < 8; ++sides) {
    const std::array<BoundaryPlane, 3> planes = {
        BoundaryPlane{.axis = 0, .side = ToBit(sides, 0)},
        BoundaryPlane{.axis = 1, .side = ToBit(sides, 1)},
        BoundaryPlane{.axis = 2, .side = ToBit(sides, 2)},
    };
    const std::array<double, 8> distance_to_surface = ComputeCellCornerDistances(planes, -1.0);
    const CellVolumes volumes = ComputeCellVolumes(distance_to_surface.data(), distance_to_solid.data(), kCellWidth);
    EXPECT_NEAR(volumes.filled_volume, kWholeCellVolume, 1e-15) << "sides " << sides;
    EXPECT_EQ(volumes.air_volume, 0.0) << "sides " << sides;
  }
}

TEST(ComputeCellEighthVolumes, PlanesOnFacesOfTheCell_FillEveryEighth) {
  const std::array<BoundaryPlane, 2> solid_planes = {
      BoundaryPlane{.axis = 0, .side = 0},
      BoundaryPlane{.axis = 1, .side = 1},
  };
  const std::array<BoundaryPlane, 2> liquid_planes = {
      BoundaryPlane{.axis = 1, .side = 0},
      BoundaryPlane{.axis = 2, .side = 1},
  };
  const std::array<double, 8> distance_to_solid = ComputeCellCornerDistances(solid_planes, 1.0);
  const std::array<double, 8> distance_to_surface = ComputeCellCornerDistances(liquid_planes, -1.0);
  std::array<double, 8> eighth_volume{};
  ComputeCellEighthVolumes(distance_to_surface.data(), distance_to_solid.data(), kCellWidth, eighth_volume.data());
  for (const double volume : eighth_volume) {
    EXPECT_NEAR(volume, kWholeCellVolume / 8.0, 1e-15);
  }
}

// A face piece with two adjacent edges on solid planes keeps its whole area: the 4 pairs of an edge along u with an
// edge along v.
TEST(ComputeFaceAreas, SolidPlanesOnTwoAdjacentEdges_KeepWholeArea) {
  const std::array<double, 4> distance_to_surface = {-1, -1, -1, -1};
  for (int sides = 0; sides < 4; ++sides) {
    const std::array<BoundaryPlane, 2> planes = {
        BoundaryPlane{.axis = 0, .side = ToBit(sides, 0)},
        BoundaryPlane{.axis = 1, .side = ToBit(sides, 1)},
    };
    const std::array<double, 4> distance_to_solid = ComputePieceCornerDistances(planes, 1.0);
    const FaceAreas areas = ComputeFaceAreas(distance_to_surface.data(), distance_to_solid.data(), kPieceArea);
    EXPECT_NEAR(areas.open_area, kPieceArea, 1e-15) << "sides " << sides;
    EXPECT_EQ(areas.air_open_area, 0.0);
    std::array<double, 4> corner_area{};
    ComputeBlockedCornerAreas(distance_to_solid.data(), kPieceArea, corner_area.data());
    for (const double blocked_area : corner_area) {
      EXPECT_EQ(blocked_area, 0.0) << "sides " << sides;
    }
  }
}

// Two opposite edges on solid planes put all four corners on a plane: the piece lies in a plane, so it is blocked.
TEST(ComputeFaceAreas, SolidPlanesOnTwoOppositeEdges_AreAllCornersOnPlanes_IsBlocked) {
  const std::array<double, 4> distance_to_surface = {-1, -1, -1, -1};
  const std::array<BoundaryPlane, 2> planes = {
      BoundaryPlane{.axis = 0, .side = 0},
      BoundaryPlane{.axis = 0, .side = 1},
  };
  const std::array<double, 4> distance_to_solid = ComputePieceCornerDistances(planes, 1.0);
  const FaceAreas areas = ComputeFaceAreas(distance_to_surface.data(), distance_to_solid.data(), kPieceArea);
  EXPECT_EQ(areas.open_area, 0.0);
  std::array<double, 4> corner_area{};
  ComputeBlockedCornerAreas(distance_to_solid.data(), kPieceArea, corner_area.data());
  EXPECT_NEAR(corner_area[0] + corner_area[1] + corner_area[2] + corner_area[3], kPieceArea, 1e-15);
}

// The liquid twin of a face piece: a liquid box with two adjacent edges on its planes holds the whole piece, so no part
// of the open area is air, and the liquid-covered centre is the piece's centre.
TEST(ComputeFaceAreas, LiquidPlanesOnTwoAdjacentEdges_HoldWholeLiquid) {
  const std::array<double, 4> distance_to_solid = {1, 1, 1, 1};
  for (int sides = 0; sides < 4; ++sides) {
    const std::array<BoundaryPlane, 2> planes = {
        BoundaryPlane{.axis = 0, .side = ToBit(sides, 0)},
        BoundaryPlane{.axis = 1, .side = ToBit(sides, 1)},
    };
    const std::array<double, 4> distance_to_surface = ComputePieceCornerDistances(planes, -1.0);
    const FaceAreas areas = ComputeFaceAreas(distance_to_surface.data(), distance_to_solid.data(), kPieceArea);
    EXPECT_NEAR(areas.open_area, kPieceArea, 1e-15) << "sides " << sides;
    EXPECT_EQ(areas.air_open_area, 0.0) << "sides " << sides;
    const Vec3 centre =
        ComputeLiquidCoveredOpenCentre(distance_to_surface.data(), distance_to_solid.data(), kPieceArea, Axis::kZ);
    EXPECT_NEAR(centre.x, 0.05, 1e-12) << "sides " << sides;
    EXPECT_NEAR(centre.y, 0.05, 1e-12) << "sides " << sides;
  }
}

TEST(ComputeLiquidCoveredOpenCentre, SolidPlanesOnTwoAdjacentEdges_IsPieceCentre) {
  const std::array<double, 4> distance_to_surface = {-1, -1, -1, -1};
  const std::array<BoundaryPlane, 2> planes = {
      BoundaryPlane{.axis = 0, .side = 0},
      BoundaryPlane{.axis = 1, .side = 1},
  };
  const std::array<double, 4> distance_to_solid = ComputePieceCornerDistances(planes, 1.0);
  const Vec3 centre =
      ComputeLiquidCoveredOpenCentre(distance_to_surface.data(), distance_to_solid.data(), kPieceArea, Axis::kZ);
  EXPECT_NEAR(centre.x, 0.05, 1e-12);
  EXPECT_NEAR(centre.y, 0.05, 1e-12);
}

// The air twin of a cell: an air box whose planes lie on two faces of the cell, or on three, holds the whole open cell
// as air, and no liquid.
TEST(ComputeCellVolumes, AirBoxPlanesOnFacesOfTheCell_HoldWholeAir) {
  const std::array<double, 8> distance_to_solid = {1, 1, 1, 1, 1, 1, 1, 1};
  for (int first_axis = 0; first_axis < 3; ++first_axis) {
    for (int second_axis = first_axis + 1; second_axis < 3; ++second_axis) {
      for (int sides = 0; sides < 4; ++sides) {
        const std::array<BoundaryPlane, 2> planes = {
            BoundaryPlane{.axis = first_axis, .side = ToBit(sides, 0)},
            BoundaryPlane{.axis = second_axis, .side = ToBit(sides, 1)},
        };
        const std::array<double, 8> distance_to_surface = ComputeCellCornerDistances(planes, 1.0);
        const CellVolumes volumes =
            ComputeCellVolumes(distance_to_surface.data(), distance_to_solid.data(), kCellWidth);
        EXPECT_NEAR(volumes.air_volume, kWholeCellVolume, 1e-15)
            << "axes " << first_axis << " " << second_axis << " sides " << sides;
        EXPECT_EQ(volumes.filled_volume, 0.0);
        EXPECT_NEAR(volumes.open_volume, kWholeCellVolume, 1e-15);
      }
    }
  }
  for (int sides = 0; sides < 8; ++sides) {
    const std::array<BoundaryPlane, 3> planes = {
        BoundaryPlane{.axis = 0, .side = ToBit(sides, 0)},
        BoundaryPlane{.axis = 1, .side = ToBit(sides, 1)},
        BoundaryPlane{.axis = 2, .side = ToBit(sides, 2)},
    };
    const std::array<double, 8> distance_to_surface = ComputeCellCornerDistances(planes, 1.0);
    const CellVolumes volumes = ComputeCellVolumes(distance_to_surface.data(), distance_to_solid.data(), kCellWidth);
    EXPECT_NEAR(volumes.air_volume, kWholeCellVolume, 1e-15) << "sides " << sides;
    EXPECT_EQ(volumes.filled_volume, 0.0) << "sides " << sides;
  }
}

// Surface distances of 0 at seven corners and above 0 at one: no corner is wet, so the cell is air whole, whichever
// tetrahedra have all four surface distances 0.
TEST(ComputeCellVolumes, SevenCornersOnTheSurface_OneAirCornerGivesAirWhole) {
  const std::array<double, 8> distance_to_solid = {1, 1, 1, 1, 1, 1, 1, 1};
  for (int air_corner = 0; air_corner < 8; ++air_corner) {
    std::array<double, 8> distance_to_surface = {};
    distance_to_surface[static_cast<std::size_t>(air_corner)] = kCellWidth;
    const CellVolumes volumes = ComputeCellVolumes(distance_to_surface.data(), distance_to_solid.data(), kCellWidth);
    EXPECT_NEAR(volumes.air_volume, kWholeCellVolume, 1e-15) << "air corner " << air_corner;
    EXPECT_EQ(volumes.filled_volume, 0.0) << "air corner " << air_corner;
  }
}

// The air twin of a face piece: an air box with two adjacent edges on its planes gives the whole piece as air open
// area. A piece whose four surface distances are all 0 (it lies in the surface) has no air open area.
TEST(ComputeFaceAreas, AirPlanesOnTwoAdjacentEdges_HoldWholeAir) {
  const std::array<double, 4> distance_to_solid = {1, 1, 1, 1};
  for (int sides = 0; sides < 4; ++sides) {
    const std::array<BoundaryPlane, 2> planes = {
        BoundaryPlane{.axis = 0, .side = ToBit(sides, 0)},
        BoundaryPlane{.axis = 1, .side = ToBit(sides, 1)},
    };
    const std::array<double, 4> distance_to_surface = ComputePieceCornerDistances(planes, 1.0);
    const FaceAreas areas = ComputeFaceAreas(distance_to_surface.data(), distance_to_solid.data(), kPieceArea);
    EXPECT_NEAR(areas.open_area, kPieceArea, 1e-15) << "sides " << sides;
    EXPECT_NEAR(areas.air_open_area, kPieceArea, 1e-15) << "sides " << sides;
  }
  const std::array<double, 4> distance_to_surface = {};
  const FaceAreas areas = ComputeFaceAreas(distance_to_surface.data(), distance_to_solid.data(), kPieceArea);
  EXPECT_NEAR(areas.open_area, kPieceArea, 1e-15);
  EXPECT_EQ(areas.air_open_area, 0.0);
}

// The solid surface of a cell whose faces on solid planes are covered whole: its area and its centre, the mean of the
// centres of the faces on `planes`. The centre of a face on a plane is 0 or kCellWidth along the plane's axis and half
// of kCellWidth along the other two.
struct CoveredFaces {
  double area;  // m2
  Vec3 centre;  // m from the cell's low corner
};

CoveredFaces ComputeExpectedCoveredFaces(std::span<const BoundaryPlane> planes) {
  std::array<double, 3> centre_sum = {0.0, 0.0, 0.0};
  for (const BoundaryPlane& plane : planes) {
    for (int axis = 0; axis < 3; ++axis) {
      centre_sum[static_cast<std::size_t>(axis)] += axis == plane.axis ? plane.side * kCellWidth : 0.5 * kCellWidth;
    }
  }
  const auto plane_count = static_cast<double>(planes.size());
  return {
      .area = plane_count * kCellWidth * kCellWidth,
      .centre = {
          .x = centre_sum[0] / plane_count,
          .y = centre_sum[1] / plane_count,
          .z = centre_sum[2] / plane_count,
      },
  };
}

void CheckCoveredFaces(std::span<const BoundaryPlane> planes, const std::string& label) {
  const std::array<double, 8> distance_to_surface = {-1, -1, -1, -1, -1, -1, -1, -1};
  const std::array<double, 8> distance_to_solid = ComputeCellCornerDistances(planes, 1.0);
  const CoveredPart covered =
      ComputeLiquidCoveredSolid(distance_to_surface.data(), distance_to_solid.data(), kCellWidth);
  const CoveredFaces expected = ComputeExpectedCoveredFaces(planes);
  EXPECT_NEAR(covered.area, expected.area, 1e-15) << label;
  EXPECT_NEAR(covered.centre_offset.x, expected.centre.x, 1e-15) << label;
  EXPECT_NEAR(covered.centre_offset.y, expected.centre.y, 1e-15) << label;
  EXPECT_NEAR(covered.centre_offset.z, expected.centre.z, 1e-15) << label;
}

// Solid planes on two faces of the cell (the 12 pairs of two axes) or three (the 8 corners): the faces on the planes
// are the covered solid surface, whole, wherever the 0-7 diagonal falls. The interior triangles that join corners on
// the planes are not surface.
TEST(ComputeLiquidCoveredSolid, SolidPlanesOnFacesOfTheCell_CoverWholeFaces) {
  for (int first_axis = 0; first_axis < 3; ++first_axis) {
    for (int second_axis = first_axis + 1; second_axis < 3; ++second_axis) {
      for (int sides = 0; sides < 4; ++sides) {
        const std::array<BoundaryPlane, 2> planes = {
            BoundaryPlane{.axis = first_axis, .side = ToBit(sides, 0)},
            BoundaryPlane{.axis = second_axis, .side = ToBit(sides, 1)},
        };
        CheckCoveredFaces(
            planes,
            "axes " + std::to_string(first_axis) + " " + std::to_string(second_axis) + " sides " + std::to_string(sides)
        );
      }
    }
  }
  for (int sides = 0; sides < 8; ++sides) {
    const std::array<BoundaryPlane, 3> planes = {
        BoundaryPlane{.axis = 0, .side = ToBit(sides, 0)},
        BoundaryPlane{.axis = 1, .side = ToBit(sides, 1)},
        BoundaryPlane{.axis = 2, .side = ToBit(sides, 2)},
    };
    CheckCoveredFaces(planes, "sides " + std::to_string(sides));
  }
}

// A cell whose eight solid distances are all 0 has no open corner: it counts no face, so it covers nothing.
TEST(ComputeLiquidCoveredSolid, AllSolidDistancesZero_CoversNothing) {
  const std::array<double, 8> distance_to_surface = {-1, -1, -1, -1, -1, -1, -1, -1};
  const std::array<double, 8> distance_to_solid = {};
  const CoveredPart covered =
      ComputeLiquidCoveredSolid(distance_to_surface.data(), distance_to_solid.data(), kCellWidth);
  EXPECT_EQ(covered.area, 0.0);
}

// A floor on the grid plane z = 0 and the liquid surface across it at x = 0.04 m: the face on the floor is clipped by
// the surface, so only its wet 0.04 by 0.1 m part is covered.
TEST(ComputeLiquidCoveredSolid, FloorOnGridPlaneUnderSurfaceAcrossIt_CoversOnlyTheWetPart) {
  std::array<double, 8> distance_to_surface{};
  for (int corner = 0; corner < 8; ++corner) {
    distance_to_surface[static_cast<std::size_t>(corner)] = ToBit(corner, 0) * kCellWidth - 0.04;
  }
  const std::array<BoundaryPlane, 1> floor = {BoundaryPlane{.axis = 2, .side = 0}};
  const std::array<double, 8> distance_to_solid = ComputeCellCornerDistances(floor, 1.0);
  const CoveredPart covered =
      ComputeLiquidCoveredSolid(distance_to_surface.data(), distance_to_solid.data(), kCellWidth);
  EXPECT_NEAR(covered.area, 0.004, 1e-15);
  EXPECT_NEAR(covered.centre_offset.x, 0.02, 1e-15);
  EXPECT_NEAR(covered.centre_offset.y, 0.05, 1e-15);
  EXPECT_NEAR(covered.centre_offset.z, 0.0, 1e-15);
}

// A solid plane through the cell's diagonal on grid corners keeps its surface, whichever side is open and whichever way
// it runs: the planes x = y and x + y = 1, and the ramps z = x and z + x = 1, each with either side open, cover the
// same area sqrt(2) * kCellWidth^2 m2 (0.01414 m2) with the centre at the cell's centre. `signed_sum_of_plane` holds,
// for each plane, the signed sum of corner bits whose zero is the plane: x - y, x + y - 1, z - x and z + x - 1.
TEST(ComputeLiquidCoveredSolid, DiagonalPlanesOnGridCorners_CoverTheSameAreaOnEitherSide) {
  const std::array<double, 8> distance_to_surface = {-1, -1, -1, -1, -1, -1, -1, -1};
  const double expected_area = std::numbers::sqrt2 * kCellWidth * kCellWidth;
  for (int plane = 0; plane < 4; ++plane) {
    for (const double open_side : {1.0, -1.0}) {
      std::array<double, 8> distance_to_solid{};
      for (int corner = 0; corner < 8; ++corner) {
        const int x_bit = ToBit(corner, 0);
        const int y_bit = ToBit(corner, 1);
        const int z_bit = ToBit(corner, 2);
        const std::array<int, 4> signed_sum_of_plane = {
            x_bit - y_bit,
            x_bit + y_bit - 1,
            z_bit - x_bit,
            z_bit + x_bit - 1,
        };
        const int signed_sum = signed_sum_of_plane[static_cast<std::size_t>(plane)];
        distance_to_solid[static_cast<std::size_t>(corner)] = open_side * signed_sum * kCellWidth;
      }
      const CoveredPart covered =
          ComputeLiquidCoveredSolid(distance_to_surface.data(), distance_to_solid.data(), kCellWidth);
      EXPECT_NEAR(covered.area, expected_area, 1e-15) << "plane " << plane << " open side " << open_side;
      EXPECT_NEAR(covered.centre_offset.x, 0.05, 1e-15) << "plane " << plane << " open side " << open_side;
      EXPECT_NEAR(covered.centre_offset.y, 0.05, 1e-15) << "plane " << plane << " open side " << open_side;
      EXPECT_NEAR(covered.centre_offset.z, 0.05, 1e-15) << "plane " << plane << " open side " << open_side;
    }
  }
}

// A floor on the grid plane z = 0 under liquid whose surface also lies on grid planes. The whole floor face is wet
// (0.01 m2) when the cell has a corner below the surface: whether the surface distances of the floor's corners are
// (0, 0, 0, -1 cell width) as at the foot of a liquid column's vertical edge, or all 0 as under a liquid box whose low
// face is the floor. With no corner below the surface the face is dry. The expected area is the exact 0.01 m2, not
// the mirror image of another cell.
TEST(ComputeLiquidCoveredSolid, FloorOnGridPlaneUnderSurfaceOnGridPlanes_CoversTheWholeFace) {
  const std::array<BoundaryPlane, 1> floor = {BoundaryPlane{.axis = 2, .side = 0}};
  const std::array<double, 8> distance_to_solid = ComputeCellCornerDistances(floor, 1.0);
  for (int low_corner_of_face = 0; low_corner_of_face < 4; ++low_corner_of_face) {
    // Floor corners 0 except corner `low_corner_of_face`, which is below the surface; the top corners are as below.
    std::array<double, 8> distance_to_surface = {};
    for (int corner = 0; corner < 8; ++corner) {
      distance_to_surface[static_cast<std::size_t>(corner)] = corner % 4 == low_corner_of_face ? -kCellWidth : 0.0;
    }
    const CoveredPart covered =
        ComputeLiquidCoveredSolid(distance_to_surface.data(), distance_to_solid.data(), kCellWidth);
    EXPECT_NEAR(covered.area, 0.01, 1e-15) << "corner " << low_corner_of_face;
    EXPECT_NEAR(covered.centre_offset.x, 0.05, 1e-15) << "corner " << low_corner_of_face;
    EXPECT_NEAR(covered.centre_offset.y, 0.05, 1e-15) << "corner " << low_corner_of_face;
  }
  const std::array<double, 8> floor_on_surface_liquid_above =
      {0, 0, 0, 0, -kCellWidth, -kCellWidth, -kCellWidth, -kCellWidth};
  const CoveredPart under_liquid_box =
      ComputeLiquidCoveredSolid(floor_on_surface_liquid_above.data(), distance_to_solid.data(), kCellWidth);
  EXPECT_NEAR(under_liquid_box.area, 0.01, 1e-15);
  const std::array<double, 8> floor_on_surface_air_above = {0, 0, 0, 0, kCellWidth, kCellWidth, kCellWidth, kCellWidth};
  const CoveredPart under_air =
      ComputeLiquidCoveredSolid(floor_on_surface_air_above.data(), distance_to_solid.data(), kCellWidth);
  EXPECT_EQ(under_air.area, 0.0);
  const std::array<double, 8> every_corner_on_surface = {};
  const CoveredPart on_surface =
      ComputeLiquidCoveredSolid(every_corner_on_surface.data(), distance_to_solid.data(), kCellWidth);
  EXPECT_EQ(on_surface.area, 0.0);
}

// ---- Mirror invariance ----

constexpr int kMirrorCellCount = 6;  // Cells on each axis of the mirror scene.

using IntegerPosition = std::array<int, 3>;  // A corner position, in cell widths from the scene's low corner.

struct IntegerBox {
  IntegerPosition low;
  IntegerPosition high;
};

// Gives the distance, in cell widths, from `position` to the surface of `box`: negative inside, 0 on a face, positive
// outside.
double ComputeBoxDistance(const IntegerPosition& position, const IntegerBox& box) {
  double outside_square = 0.0;
  double inside_depth = -std::numeric_limits<double>::infinity();
  for (std::size_t axis = 0; axis < 3; ++axis) {
    const double excess = std::max(box.low[axis] - position[axis], position[axis] - box.high[axis]);
    outside_square += excess > 0.0 ? excess * excess : 0.0;
    inside_depth = std::max(inside_depth, excess);
  }
  return outside_square > 0.0 ? std::sqrt(outside_square) : inside_depth;
}

// The scene on integer corner positions: the solid is the shell of the domain box and the shell of a solid box (no
// thickness, so its distance is 0 on the shell), and the liquid fills a box that touches the domain's low x, low y and
// high y sides, less an air box inside it that touches its high x and low z sides. All the planes are grid planes.
double ComputeMirrorSceneDistanceToSolid(const IntegerPosition& position) {
  const IntegerBox domain = {
      .low = {0, 0, 0},
      .high = {kMirrorCellCount, kMirrorCellCount, kMirrorCellCount},
  };
  const IntegerBox solid_box = {.low = {1, 2, 1}, .high = {3, 5, 4}};
  return kCellWidth
      * std::min(std::abs(ComputeBoxDistance(position, domain)), std::abs(ComputeBoxDistance(position, solid_box)));
}

double ComputeMirrorSceneDistanceToSurface(const IntegerPosition& position) {
  const IntegerBox liquid_box = {.low = {0, 0, 1}, .high = {4, kMirrorCellCount, 4}};
  const IntegerBox air_box = {.low = {2, 1, 1}, .high = {4, 3, 3}};
  // The liquid is the liquid box without the air box: concave, with edges and corners of air on grid planes.
  return kCellWidth * std::max(ComputeBoxDistance(position, liquid_box), -ComputeBoxDistance(position, air_box));
}

// Gives `position` mirrored along the axes whose bit is set in `mirrored_axes`. A corner position p goes to
// kMirrorCellCount - p; a cell index c goes to kMirrorCellCount - 1 - c, which is `cell_shift` 1.
IntegerPosition ApplyMirror(int mirrored_axes, const IntegerPosition& position, int cell_shift) {
  IntegerPosition mirrored = position;
  for (int axis = 0; axis < 3; ++axis) {
    const auto axis_index = static_cast<std::size_t>(axis);
    if (ToBit(mirrored_axes, axis) != 0) {
      mirrored[axis_index] = kMirrorCellCount - cell_shift - position[axis_index];
    }
  }
  return mirrored;
}

// The corner distances of a cell or face piece, read from the scene through the mirror.
template <std::size_t kCornerCount>
struct PieceDistances {
  std::array<double, kCornerCount> distance_to_surface{};
  std::array<double, kCornerCount> distance_to_solid{};
};

// Gives the distances at the corners of the piece whose low corner is `low_corner` and whose corners are the offsets of
// `corner_offset(corner)` away, read at the position mirrored along `mirrored_axes` (0 for the scene itself).
template <std::size_t kCornerCount, typename OffsetOfCorner>
PieceDistances<kCornerCount>
ReadPieceDistances(int mirrored_axes, const IntegerPosition& low_corner, OffsetOfCorner corner_offset) {
  PieceDistances<kCornerCount> distances;
  for (std::size_t corner = 0; corner < kCornerCount; ++corner) {
    const IntegerPosition offset = corner_offset(static_cast<int>(corner));
    const IntegerPosition position = {
        low_corner[0] + offset[0],
        low_corner[1] + offset[1],
        low_corner[2] + offset[2],
    };
    const IntegerPosition seen = ApplyMirror(mirrored_axes, position, 0);
    distances.distance_to_surface[corner] = ComputeMirrorSceneDistanceToSurface(seen);
    distances.distance_to_solid[corner] = ComputeMirrorSceneDistanceToSolid(seen);
  }
  return distances;
}

IntegerPosition ToCellCornerOffset(int corner) {
  return {ToBit(corner, 0), ToBit(corner, 1), ToBit(corner, 2)};
}

// The scene and its mirror image along some axes: the mirrored scene's cell at the mirrored place has the same
// filled_volume, air_volume and open_volume, bit for bit, for each of the 7 mirrors that flip one axis or more. The
// cell at the mirrored place is read through the mirror: its corner at offset o sees the scene at the mirror of its
// position.
TEST(ComputeCellVolumes, SceneMirroredInEachAxis_GivesTheSameVolumesToTheBit) {
  for (int mirrored_axes = 1; mirrored_axes < 8; ++mirrored_axes) {
    for (int cell = 0; cell < kMirrorCellCount * kMirrorCellCount * kMirrorCellCount; ++cell) {
      const IntegerPosition cell_index = {
          cell % kMirrorCellCount,
          (cell / kMirrorCellCount) % kMirrorCellCount,
          cell / (kMirrorCellCount * kMirrorCellCount),
      };
      const IntegerPosition mirror_cell_index = ApplyMirror(mirrored_axes, cell_index, 1);
      const auto plain = ReadPieceDistances<8>(0, mirror_cell_index, ToCellCornerOffset);
      const auto mirror = ReadPieceDistances<8>(mirrored_axes, cell_index, ToCellCornerOffset);
      const CellVolumes plain_volumes =
          ComputeCellVolumes(plain.distance_to_surface.data(), plain.distance_to_solid.data(), kCellWidth);
      const CellVolumes mirror_volumes =
          ComputeCellVolumes(mirror.distance_to_surface.data(), mirror.distance_to_solid.data(), kCellWidth);
      EXPECT_EQ(plain_volumes.filled_volume, mirror_volumes.filled_volume)
          << "mirror " << mirrored_axes << " cell " << cell;
      EXPECT_EQ(plain_volumes.air_volume, mirror_volumes.air_volume) << "mirror " << mirrored_axes << " cell " << cell;
      EXPECT_EQ(plain_volumes.open_volume, mirror_volumes.open_volume)
          << "mirror " << mirrored_axes << " cell " << cell;
    }
  }
}

// The same for a face piece: the piece at the mirrored place has the same open_area and air_open_area, bit for bit.
// A piece normal to `axis` lies on plane `plane_index` along `axis` and is the cell `first_cell` by `second_cell`
// along the other two axes, the lower axis first.
TEST(ComputeFaceAreas, SceneMirroredInEachAxis_GivesTheSameAreasToTheBit) {
  for (int mirrored_axes = 1; mirrored_axes < 8; ++mirrored_axes) {
    for (int axis = 0; axis < 3; ++axis) {
      const auto axis_index = static_cast<std::size_t>(axis);
      const std::size_t first_in_plane = axis == 0 ? 1 : 0;
      const std::size_t second_in_plane = axis == 2 ? 1 : 2;
      for (int piece = 0; piece < (kMirrorCellCount + 1) * kMirrorCellCount * kMirrorCellCount; ++piece) {
        IntegerPosition low_corner = {0, 0, 0};
        low_corner[axis_index] = piece % (kMirrorCellCount + 1);
        low_corner[first_in_plane] = (piece / (kMirrorCellCount + 1)) % kMirrorCellCount;
        low_corner[second_in_plane] = piece / ((kMirrorCellCount + 1) * kMirrorCellCount);
        // The piece at the mirrored place: its plane is mirrored as a corner position, its two cells as cell indices.
        IntegerPosition mirror_low_corner = ApplyMirror(mirrored_axes, low_corner, 1);
        if (ToBit(mirrored_axes, axis) != 0) {
          mirror_low_corner[axis_index] = kMirrorCellCount - low_corner[axis_index];
        }
        const auto corner_offset = [first_in_plane, second_in_plane](int corner) {
          IntegerPosition offset = {0, 0, 0};
          offset[first_in_plane] = ToBit(corner, 0);
          offset[second_in_plane] = ToBit(corner, 1);
          return offset;
        };
        const auto plain = ReadPieceDistances<4>(0, mirror_low_corner, corner_offset);
        const auto mirror = ReadPieceDistances<4>(mirrored_axes, low_corner, corner_offset);
        const FaceAreas plain_areas =
            ComputeFaceAreas(plain.distance_to_surface.data(), plain.distance_to_solid.data(), kPieceArea);
        const FaceAreas mirror_areas =
            ComputeFaceAreas(mirror.distance_to_surface.data(), mirror.distance_to_solid.data(), kPieceArea);
        EXPECT_EQ(plain_areas.open_area, mirror_areas.open_area)
            << "mirror " << mirrored_axes << " axis " << axis << " piece " << piece;
        EXPECT_EQ(plain_areas.air_open_area, mirror_areas.air_open_area)
            << "mirror " << mirrored_axes << " axis " << axis << " piece " << piece;
      }
    }
  }
}

// The same for the solid surface that liquid touches: the cell at the mirrored place covers the same area, bit for bit,
// and its centre is the mirror image of the other's, along the mirrored axes (within 1e-15 m, the rounding of
// kCellWidth minus a coordinate).
TEST(ComputeLiquidCoveredSolid, SceneMirroredInEachAxis_GivesTheSameAreaWithMirroredCentre) {
  int covered_cell_count = 0;
  for (int mirrored_axes = 1; mirrored_axes < 8; ++mirrored_axes) {
    for (int cell = 0; cell < kMirrorCellCount * kMirrorCellCount * kMirrorCellCount; ++cell) {
      const IntegerPosition cell_index = {
          cell % kMirrorCellCount,
          (cell / kMirrorCellCount) % kMirrorCellCount,
          cell / (kMirrorCellCount * kMirrorCellCount),
      };
      const IntegerPosition mirror_cell_index = ApplyMirror(mirrored_axes, cell_index, 1);
      const auto plain = ReadPieceDistances<8>(0, mirror_cell_index, ToCellCornerOffset);
      const auto mirror = ReadPieceDistances<8>(mirrored_axes, cell_index, ToCellCornerOffset);
      const CoveredPart plain_covered =
          ComputeLiquidCoveredSolid(plain.distance_to_surface.data(), plain.distance_to_solid.data(), kCellWidth);
      const CoveredPart mirror_covered =
          ComputeLiquidCoveredSolid(mirror.distance_to_surface.data(), mirror.distance_to_solid.data(), kCellWidth);
      covered_cell_count += plain_covered.area > 0.0 ? 1 : 0;
      EXPECT_EQ(plain_covered.area, mirror_covered.area) << "mirror " << mirrored_axes << " cell " << cell;
      const std::array<double, 3> plain_centre = {
          plain_covered.centre_offset.x,
          plain_covered.centre_offset.y,
          plain_covered.centre_offset.z,
      };
      const std::array<double, 3> mirror_centre = {
          mirror_covered.centre_offset.x,
          mirror_covered.centre_offset.y,
          mirror_covered.centre_offset.z,
      };
      for (int axis = 0; axis < 3; ++axis) {
        const auto axis_index = static_cast<std::size_t>(axis);
        const double mirrored_coordinate =
            ToBit(mirrored_axes, axis) != 0 ? kCellWidth - plain_centre[axis_index] : plain_centre[axis_index];
        EXPECT_NEAR(mirror_centre[axis_index], mirrored_coordinate, 1e-15)
            << "mirror " << mirrored_axes << " cell " << cell << " axis " << axis;
      }
    }
  }
  EXPECT_GT(covered_cell_count, 0);
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::pressure
