#include "fluidity/pressure/surface_tension.h"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>

#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/pressure/pressure_error.h"

namespace fluidity::pressure {
namespace {

constexpr double kCellWidth = 0.035;  // m
using Distances = std::array<double, kCurvaturePointCount>;

// The distance field |p - centre| - radius of a sphere, in m.
struct SphereField {
  Vec3 centre;  // m
  double radius;  // m

  [[nodiscard]] double ComputeDistance(Vec3 point) const {
    const double dx = point.x - centre.x;
    const double dy = point.y - centre.y;
    const double dz = point.z - centre.z;
    return std::sqrt(dx * dx + dy * dy + dz * dz) - radius;
  }
};

// Fills `distances` with the sphere's distance at the 18 curvature points of the cell centred at `cell_centre` (m).
template <typename Field>
void ComputeSphereDistancesAround(const Field& field, Vec3 cell_centre, double width, Distances& distances) {
  for (int point = 0; point < kCurvaturePointCount; ++point) {
    const grid::CellCoord offset = ToCurvaturePointOffset(point);
    distances[point] = field.ComputeDistance({
        .x = cell_centre.x + offset.x * width,
        .y = cell_centre.y + offset.y * width,
        .z = cell_centre.z + offset.z * width,
    });
  }
}

// The field (|p|^2 - R^2) / (2 R), in m: the zero of the field is the sphere of radius R about the origin and the
// gradient has length 1 on it, but away from it the gradient length is |p| / R, so the field is not a distance.
struct QuadraticSphereField {
  double radius;  // m

  [[nodiscard]] double ComputeDistance(Vec3 point) const {
    const double squared_norm = point.x * point.x + point.y * point.y + point.z * point.z;
    return (squared_norm - radius * radius) / (2 * radius);
  }
};

template <typename Field>
double ComputeSphereCurvature(const Field& field, double radius) {
  // A surface cell at (0.3 R, 0.5 R, sqrt(0.66) R) is off every axis, so no symmetry hides an error.
  const Vec3 cell_centre{.x = 0.3 * radius, .y = 0.5 * radius, .z = std::sqrt(1 - 0.09 - 0.25) * radius};
  Distances distances{};
  ComputeSphereDistancesAround(field, cell_centre, kCellWidth, distances);
  double curvature = 0;
  EXPECT_EQ(
      ComputeSurfaceCurvature(field.ComputeDistance(cell_centre), distances.data(), kCellWidth, &curvature),
      PressureError::kNone
  );
  return curvature;
}

double ComputeSphereCurvature(double radius_in_widths) {
  const double radius = radius_in_widths * kCellWidth;
  return ComputeSphereCurvature(SphereField{.centre = {.x = 0, .y = 0, .z = 0}, .radius = radius}, radius);
}

TEST(ComputeSurfaceTensionStepLimit, WaterAt35Millimetres_Is0p2165) {
  EXPECT_NEAR(ComputeSurfaceTensionStepLimit(0, 1000, 0.035, 0.0728), 0.216487, 1e-4);
}

TEST(ComputeSurfaceTensionStepLimit, WaterAtOneMillimetre_Is1p0455e3) {
  EXPECT_NEAR(ComputeSurfaceTensionStepLimit(0, 1000, 0.001, 0.0728), 1.0455e-3, 1e-7);
}

TEST(ComputeSurfaceCurvature, SphereDistances_AreTwoOverRadius) {
  EXPECT_NEAR(ComputeSphereCurvature(8) * 8 * kCellWidth, 2.0, 2.0 * 0.02);
  EXPECT_NEAR(ComputeSphereCurvature(16) * 16 * kCellWidth, 2.0, 2.0 * 0.005);
}

TEST(ComputeSurfaceCurvature, NonDistanceSphereField_IsTwoOverRadius) {
  // Centred differences are exact on this quadratic, so the curvature is 2 / R to rounding. Without the n (H n) term
  // it is 3 / R.
  const double radius = 8 * kCellWidth;
  const double curvature = ComputeSphereCurvature(QuadraticSphereField{.radius = radius}, radius);
  EXPECT_NEAR(curvature * radius, 2.0, 2.0 * 1e-9);
}

TEST(ComputeSurfaceCurvature, PlaneDistances_AreZero) {
  // Distance = 0.3 x + 0.4 y + 0.5 z + 0.01 is linear, so every second difference is 0.
  Distances distances{};
  for (int point = 0; point < kCurvaturePointCount; ++point) {
    const grid::CellCoord offset = ToCurvaturePointOffset(point);
    distances[point] = 0.01 + kCellWidth * (0.3 * offset.x + 0.4 * offset.y + 0.5 * offset.z);
  }
  double curvature = 7;
  EXPECT_EQ(ComputeSurfaceCurvature(0.01, distances.data(), kCellWidth, &curvature), PressureError::kNone);
  EXPECT_LT(std::abs(curvature), 1e-12 / kCellWidth);
}

TEST(ComputeSurfaceCurvature, FlatField_IsSurfaceDirectionUnclear) {
  Distances distances{};
  distances.fill(0.02);
  double curvature = 7;
  EXPECT_EQ(
      ComputeSurfaceCurvature(0.02, distances.data(), kCellWidth, &curvature),
      PressureError::kSurfaceDirectionUnclear
  );
  EXPECT_EQ(curvature, 7);
}

TEST(ComputeSurfaceCurvature, NotFiniteDistance_IsNotFinite) {
  Distances distances{};
  distances.fill(0.02);
  distances[2] = std::nan("");
  double curvature = 7;
  EXPECT_EQ(ComputeSurfaceCurvature(0.02, distances.data(), kCellWidth, &curvature), PressureError::kNotFinite);
  EXPECT_EQ(curvature, 7);
}

TEST(ToCurvaturePointOffset, EighteenPointsByZThenYThenX) {
  // The outer pair of braces is std::array's own storage, so it takes no trailing comma.
  // NOLINTBEGIN(readability-trailing-comma)
  const std::array<std::array<int, 3>, kCurvaturePointCount> expected = {{
      {0, -1, -1},
      {-1, 0, -1},
      {0, 0, -1},
      {1, 0, -1},
      {0, 1, -1},
      {-1, -1, 0},
      {0, -1, 0},
      {1, -1, 0},
      {-1, 0, 0},
      {1, 0, 0},
      {-1, 1, 0},
      {0, 1, 0},
      {1, 1, 0},
      {0, -1, 1},
      {-1, 0, 1},
      {0, 0, 1},
      {1, 0, 1},
      {0, 1, 1},
  }};
  // NOLINTEND(readability-trailing-comma)
  for (int point = 0; point < kCurvaturePointCount; ++point) {
    const grid::CellCoord offset = ToCurvaturePointOffset(point);
    EXPECT_EQ(offset.x, expected[point][0]) << point;
    EXPECT_EQ(offset.y, expected[point][1]) << point;
    EXPECT_EQ(offset.z, expected[point][2]) << point;
  }
}

TEST(DistancesAtCurvaturePoints, Layout_IsCellThenCentreThenEighteenPointsIn160Bytes) {
  static_assert(sizeof(DistancesAtCurvaturePoints) == 160);
  EXPECT_EQ(sizeof(DistancesAtCurvaturePoints), 160U);
  EXPECT_EQ(offsetof(DistancesAtCurvaturePoints, cell_index), 0U);
  EXPECT_EQ(offsetof(DistancesAtCurvaturePoints, centre_distance), 8U);
  EXPECT_EQ(offsetof(DistancesAtCurvaturePoints, distance), 16U);
  EXPECT_EQ(kCurvatureValueCount, 19);
}

}  // namespace
}  // namespace fluidity::pressure
