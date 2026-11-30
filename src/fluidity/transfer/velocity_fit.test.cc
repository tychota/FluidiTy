#include "fluidity/transfer/velocity_fit.h"

#include <gtest/gtest.h>

#include "fluidity/base/mat3.h"
#include "fluidity/base/vec3.h"

namespace fluidity::transfer {
namespace {

// Every value below is a small integer, so each product and sum is exact in doubles.

TEST(ApplySpreadInverse, InverseFourIdentity_ScalesByFour) {
  const Mat3 inverse_weighted_spread = {
      .xx = 4,
      .xy = 0,
      .xz = 0,
      .yx = 0,
      .yy = 4,
      .yz = 0,
      .zx = 0,
      .zy = 0,
      .zz = 4,
  };
  const Vec3 change = ApplySpreadInverse(inverse_weighted_spread, {.x = 1, .y = -2, .z = 3});
  EXPECT_EQ(change.x, 4.0);
  EXPECT_EQ(change.y, -8.0);
  EXPECT_EQ(change.z, 12.0);
}

TEST(ApplySpreadInverse, DiagonalInverse_HandProduct) {
  const Mat3 inverse_weighted_spread = {
      .xx = 1,
      .xy = 0,
      .xz = 0,
      .yx = 0,
      .yy = 2,
      .yz = 0,
      .zx = 0,
      .zy = 0,
      .zz = 4,
  };
  const Vec3 change = ApplySpreadInverse(inverse_weighted_spread, {.x = 1, .y = 1, .z = 1});
  EXPECT_EQ(change.x, 1.0);
  EXPECT_EQ(change.y, 2.0);
  EXPECT_EQ(change.z, 4.0);
}

TEST(ApplySpreadInverse, OffDiagonalInverse_UsesEachMatrixRowTimesTheSum) {
  // Matrix lines {1, 2, 0}, {0, 1, 3}, {0, 0, 1} times {1, 1, 1} give {3, 4, 1}; the transpose would give {1, 3, 4}.
  const Mat3 inverse_weighted_spread = {
      .xx = 1,
      .xy = 2,
      .xz = 0,
      .yx = 0,
      .yy = 1,
      .yz = 3,
      .zx = 0,
      .zy = 0,
      .zz = 1,
  };
  const Vec3 change = ApplySpreadInverse(inverse_weighted_spread, {.x = 1, .y = 1, .z = 1});
  EXPECT_EQ(change.x, 3.0);
  EXPECT_EQ(change.y, 4.0);
  EXPECT_EQ(change.z, 1.0);
}

}  // namespace
}  // namespace fluidity::transfer
