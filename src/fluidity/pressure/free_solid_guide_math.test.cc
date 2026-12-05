#include "fluidity/pressure/free_solid_guide_math.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>

#include "fluidity/base/mat3.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_error.h"

namespace fluidity::pressure {
namespace {

constexpr double kQuietNan = std::numeric_limits<double>::quiet_NaN();
constexpr double kInfinity = std::numeric_limits<double>::infinity();

using Matrix3x3 = std::array<std::array<double, 3>, 3>;

// The box: 0.1 m, 0.5 kg. Its principal inertia 8.3333e-4, 1.0e-3, 1.2e-3 kg m2 is turned by 30 degrees about z:
// R diag(...) R^T with cos 30 = sqrt(3)/2 and sin 30 = 1/2.
FreeSolidInertia BuildTurnedBox() {
  const double cosine = std::numbers::sqrt3 / 2.0;
  const double sine = 0.5;
  const Mat3 turn = {.xx = cosine, .xy = -sine, .xz = 0, .yx = sine, .yy = cosine, .yz = 0, .zx = 0, .zy = 0, .zz = 1};
  const Mat3 principal = {
      .xx = 8.3333e-4,
      .xy = 0,
      .xz = 0,
      .yx = 0,
      .yy = 1.0e-3,
      .yz = 0,
      .zx = 0,
      .zy = 0,
      .zz = 1.2e-3,
  };
  return {.mass = 0.5, .inertia_at_start = turn * principal * math::Transpose(turn)};
}

// A solid that is diagonal in no axis: inertia (3 1 2; 1 4 1; 2 1 5) x 1e-3 kg m2, mass 2 kg.
FreeSolidInertia BuildDenseSolid() {
  const Mat3 inertia = {
      .xx = 3e-3,
      .xy = 1e-3,
      .xz = 2e-3,
      .yx = 1e-3,
      .yy = 4e-3,
      .yz = 1e-3,
      .zx = 2e-3,
      .zy = 1e-3,
      .zz = 5e-3,
  };
  return {.mass = 2, .inertia_at_start = inertia};
}

// The inverse of a 3 x 3 matrix as its adjugate over its determinant: an inverse that shares no step with the
// Cholesky factor.
Matrix3x3 ComputeAdjugateInverse(const Mat3& matrix) {
  const double determinant = math::Determinant(matrix);
  const double xx = (matrix.yy * matrix.zz - matrix.yz * matrix.zy) / determinant;
  const double xy = (matrix.xz * matrix.zy - matrix.xy * matrix.zz) / determinant;
  const double xz = (matrix.xy * matrix.yz - matrix.xz * matrix.yy) / determinant;
  const double yx = (matrix.yz * matrix.zx - matrix.yx * matrix.zz) / determinant;
  const double yy = (matrix.xx * matrix.zz - matrix.xz * matrix.zx) / determinant;
  const double yz = (matrix.xz * matrix.yx - matrix.xx * matrix.yz) / determinant;
  const double zx = (matrix.yx * matrix.zy - matrix.yy * matrix.zx) / determinant;
  const double zy = (matrix.xy * matrix.zx - matrix.xx * matrix.zy) / determinant;
  const double zz = (matrix.xx * matrix.yy - matrix.xy * matrix.yx) / determinant;
  const std::array<double, 3> first_row = {xx, xy, xz};
  const std::array<double, 3> second_row = {yx, yy, yz};
  const std::array<double, 3> third_row = {zx, zy, zz};
  return {first_row, second_row, third_row};
}

double ComputeLargestMagnitude(const Matrix3x3& matrix) {
  double largest = 0;
  for (const auto& matrix_row : matrix) {
    for (const double entry : matrix_row) {
      largest = std::max(largest, std::abs(entry));
    }
  }
  return largest;
}

GuidedInverseMass BuildMarker() {
  GuidedInverseMass marker{};
  for (auto& matrix_row : marker.values) {
    std::ranges::fill(matrix_row, 7.0);
  }
  return marker;
}

// The angular block against the adjugate inverse, within 1e-14 of the block's largest entry (a Cholesky inverse
// against an adjugate).
void CheckAngularBlock(const FreeSolidInertia& solid, const GuidedInverseMass& inverse_mass) {
  const Matrix3x3 expected = ComputeAdjugateInverse(solid.inertia_at_start);
  const double tolerance = 1e-14 * ComputeLargestMagnitude(expected);
  for (int axis = 0; axis < 3; ++axis) {
    for (int other = 0; other < 3; ++other) {
      EXPECT_NEAR(inverse_mass.values[3 + axis][3 + other], expected[axis][other], tolerance)
          << "entry " << axis << ", " << other;
    }
  }
}

// The linear block is I / mass.
void CheckLinearBlock(const FreeSolidInertia& solid, const GuidedInverseMass& inverse_mass) {
  for (int axis = 0; axis < 3; ++axis) {
    for (int other = 0; other < 3; ++other) {
      const double expected = axis == other ? 1 / solid.mass : 0;
      EXPECT_NEAR(inverse_mass.values[axis][other], expected, 1e-14 / solid.mass);
    }
  }
}

// The mixed blocks are exactly zero.
void CheckMixedBlocks(const GuidedInverseMass& inverse_mass) {
  for (int linear = 0; linear < 3; ++linear) {
    for (int angular = 3; angular < 6; ++angular) {
      EXPECT_EQ(inverse_mass.values[linear][angular], 0.0);
      EXPECT_EQ(inverse_mass.values[angular][linear], 0.0);
    }
  }
}

TEST(ComputeGuidedInverseMass, SixAxisColumns_IsInverseMass) {
  const FreeSolidInertia solid = BuildTurnedBox();
  GuidedInverseMass inverse_mass{};
  ASSERT_EQ(ComputeGuidedInverseMass(solid, inverse_mass), PressureError::kNone);
  CheckAngularBlock(solid, inverse_mass);
  CheckLinearBlock(solid, inverse_mass);
  CheckMixedBlocks(inverse_mass);
  // The turned inertia has a real xy coupling, so a diagonal inverse would fail the test above and this one.
  const double angular_largest = ComputeLargestMagnitude(ComputeAdjugateInverse(solid.inertia_at_start));
  EXPECT_GT(std::abs(inverse_mass.values[3][4]), 1e-3 * angular_largest);
}

TEST(ComputeGuidedInverseMass, DenseInertia_IsInverseMass) {
  const FreeSolidInertia solid = BuildDenseSolid();
  GuidedInverseMass inverse_mass{};
  ASSERT_EQ(ComputeGuidedInverseMass(solid, inverse_mass), PressureError::kNone);
  CheckAngularBlock(solid, inverse_mass);
  CheckLinearBlock(solid, inverse_mass);
  CheckMixedBlocks(inverse_mass);
}

TEST(ComputeGuidedInverseMass, Symmetric_ToTheBit) {
  for (const FreeSolidInertia& solid : {BuildTurnedBox(), BuildDenseSolid()}) {
    GuidedInverseMass inverse_mass{};
    ASSERT_EQ(ComputeGuidedInverseMass(solid, inverse_mass), PressureError::kNone);
    for (int first = 0; first < 6; ++first) {
      for (int second = 0; second < first; ++second) {
        EXPECT_EQ(inverse_mass.values[first][second], inverse_mass.values[second][first])
            << "entry " << first << ", " << second;
      }
    }
  }
}

TEST(ComputeGuidedInverseMass, UpperTriangleOfInertia_IsNotRead) {
  // The factor reads the lower triangle: any finite upper triangle gives the same G, so G cannot depend on which
  // triangle the caller filled last.
  FreeSolidInertia solid = BuildTurnedBox();
  GuidedInverseMass first{};
  ASSERT_EQ(ComputeGuidedInverseMass(solid, first), PressureError::kNone);
  solid.inertia_at_start.xy = 123.0;
  GuidedInverseMass second{};
  ASSERT_EQ(ComputeGuidedInverseMass(solid, second), PressureError::kNone);
  for (int matrix_row = 0; matrix_row < 6; ++matrix_row) {
    for (int column = 0; column < 6; ++column) {
      EXPECT_EQ(first.values[matrix_row][column], second.values[matrix_row][column]);
    }
  }
}

TEST(ComputeGuidedInverseMass, MassZero_IsBadInput) {
  // 1e-309 is subnormal and > 0, but 1 / 1e-309 overflows to infinity.
  for (const double mass : {0.0, -0.5, kQuietNan, kInfinity, 1e-309}) {
    FreeSolidInertia solid = BuildTurnedBox();
    solid.mass = mass;
    GuidedInverseMass inverse_mass = BuildMarker();
    EXPECT_EQ(ComputeGuidedInverseMass(solid, inverse_mass), PressureError::kBadInput) << "mass " << mass;
    EXPECT_EQ(inverse_mass.values[0][0], 7.0);
    EXPECT_EQ(inverse_mass.values[5][5], 7.0);
  }
}

TEST(ComputeGuidedInverseMass, ValueNotFinite_IsBadInput) {
  // Every entry of the inertia, the upper triangle included.
  for (int entry = 0; entry < 9; ++entry) {
    for (const double bad : {kQuietNan, kInfinity}) {
      FreeSolidInertia solid = BuildTurnedBox();
      std::array<double, 9> entries = {
          solid.inertia_at_start.xx,
          solid.inertia_at_start.xy,
          solid.inertia_at_start.xz,
          solid.inertia_at_start.yx,
          solid.inertia_at_start.yy,
          solid.inertia_at_start.yz,
          solid.inertia_at_start.zx,
          solid.inertia_at_start.zy,
          solid.inertia_at_start.zz,
      };
      entries[entry] = bad;
      solid.inertia_at_start = {
          .xx = entries[0],
          .xy = entries[1],
          .xz = entries[2],
          .yx = entries[3],
          .yy = entries[4],
          .yz = entries[5],
          .zx = entries[6],
          .zy = entries[7],
          .zz = entries[8],
      };
      GuidedInverseMass inverse_mass = BuildMarker();
      EXPECT_EQ(ComputeGuidedInverseMass(solid, inverse_mass), PressureError::kBadInput) << "entry " << entry;
      EXPECT_EQ(inverse_mass.values[3][3], 7.0);
    }
  }
}

TEST(ComputeGuidedInverseMass, PivotNotPositive_IsBadInput) {
  // The three pivots fail in turn. First: xx = 0. Second: yy - yx^2 / xx = 1 - 4 = -3. Third: zz - zx^2 / xx - zy'^2
  // = 1 - 4 - 0 = -3, with zy' = 0. The zero matrix fails the first.
  const Mat3 zero = {};
  const Mat3 first_pivot = {.xx = 0, .xy = 0, .xz = 0, .yx = 0, .yy = 1, .yz = 0, .zx = 0, .zy = 0, .zz = 1};
  const Mat3 second_pivot = {.xx = 1, .xy = 2, .xz = 0, .yx = 2, .yy = 1, .yz = 0, .zx = 0, .zy = 0, .zz = 1};
  const Mat3 third_pivot = {.xx = 1, .xy = 0, .xz = 2, .yx = 0, .yy = 1, .yz = 0, .zx = 2, .zy = 0, .zz = 1};
  for (const Mat3& inertia : {zero, first_pivot, second_pivot, third_pivot}) {
    const FreeSolidInertia solid = {.mass = 1, .inertia_at_start = inertia};
    GuidedInverseMass inverse_mass = BuildMarker();
    EXPECT_EQ(ComputeGuidedInverseMass(solid, inverse_mass), PressureError::kBadInput);
    EXPECT_EQ(inverse_mass.values[3][3], 7.0);
  }
}

}  // namespace
}  // namespace fluidity::pressure
