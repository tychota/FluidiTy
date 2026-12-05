#include "fluidity/pressure/viscosity_geometry.h"

#include <gtest/gtest.h>

#include <type_traits>

namespace fluidity::pressure {
namespace {

TEST(CellEighthGeometry, Size_Is96Bytes) {
  static_assert(sizeof(CellEighthGeometry) == 96);
  EXPECT_EQ(sizeof(CellEighthGeometry), 96U);
}

TEST(FacePieceCentre, Size_Is24Bytes) {
  static_assert(sizeof(FacePieceCentre) == 24);
  EXPECT_EQ(sizeof(FacePieceCentre), 24U);
}

TEST(CellEighthGeometry, IsCopiedByBytes) {
  EXPECT_TRUE(std::is_trivially_copyable_v<CellEighthGeometry>);
  EXPECT_TRUE(std::is_trivially_copyable_v<FacePieceCentre>);
}

}  // namespace
}  // namespace fluidity::pressure
