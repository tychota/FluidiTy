#include "fluidity/pressure/geometry_clip_math.h"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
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

}  // namespace
}  // namespace fluidity::pressure
