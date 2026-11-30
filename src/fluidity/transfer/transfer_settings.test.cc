#include "fluidity/transfer/transfer_settings.h"

#include <gtest/gtest.h>

namespace fluidity::transfer {
namespace {

TEST(ComputeFillRadiusInCells, EveryTry_GivesTwoThreeFour) {
  EXPECT_EQ(kFillRadiusTries, 3);
  EXPECT_EQ(ComputeFillRadiusInCells(0), 2.0);
  EXPECT_EQ(ComputeFillRadiusInCells(1), 3.0);
  EXPECT_EQ(ComputeFillRadiusInCells(2), 4.0);
}

TEST(ComputeFillRadiusInCells, UsedAtCompileTime_GivesTheSameRadii) {
  static_assert(ComputeFillRadiusInCells(0) == 2.0);
  static_assert(ComputeFillRadiusInCells(2) == 4.0);
  SUCCEED();
}

}  // namespace
}  // namespace fluidity::transfer
