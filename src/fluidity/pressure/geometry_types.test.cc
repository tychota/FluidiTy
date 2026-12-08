#include "fluidity/pressure/geometry_types.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <type_traits>

namespace fluidity::pressure {
namespace {

TEST(ComputeOpenFraction, HalfOpen_IsHalf) {
  const FacePieceGeometry piece = {.open_area = 0.005};
  EXPECT_DOUBLE_EQ(ComputeOpenFraction(piece, 0.01), 0.5);
}

TEST(ComputeOpenFraction, NoArea_IsZero) {
  const FacePieceGeometry piece = {.open_area = 0.005};
  EXPECT_EQ(ComputeOpenFraction(piece, 0.0), 0.0);
}

TEST(ComputeOpenFraction, MoreOpenThanArea_IsHeldAtOne) {
  const FacePieceGeometry piece = {.open_area = 0.0100000001};
  EXPECT_EQ(ComputeOpenFraction(piece, 0.01), 1.0);
}

TEST(GeometryTypes, ElementTypes_AreCopiedByBytes) {
  EXPECT_TRUE(std::is_trivially_copyable_v<CellGeometry>);
  EXPECT_TRUE(std::is_trivially_copyable_v<FacePieceGeometry>);
  EXPECT_TRUE(std::is_trivially_copyable_v<GeometrySnapshotOnProcessor>);
}

TEST(CellGeometry, CurvatureFlag_SitsInThePaddingAfterTheContent) {
  // Five doubles (40 bytes), the content (1 byte at 40), the flag (1 byte at 41), 6 bytes of padding, then the smoothed
  // centre shift (8 bytes at 48): 56 bytes.
  EXPECT_EQ(sizeof(CellGeometry), std::size_t{56});
  EXPECT_EQ(offsetof(CellGeometry, content), std::size_t{40});
  EXPECT_EQ(offsetof(CellGeometry, has_surface_curvature), std::size_t{41});
  EXPECT_EQ(offsetof(CellGeometry, smoothed_centre_shift), std::size_t{48});
  EXPECT_FALSE(CellGeometry{}.has_surface_curvature);
  EXPECT_EQ(CellGeometry{}.smoothed_centre_shift, 0.0);
}

}  // namespace
}  // namespace fluidity::pressure
