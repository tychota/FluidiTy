#include "fluidity/pressure/geometry_types.h"

#include <gtest/gtest.h>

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

}  // namespace
}  // namespace fluidity::pressure
