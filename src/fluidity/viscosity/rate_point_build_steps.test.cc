#include "fluidity/viscosity/rate_point_build_steps.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <vector>

#include "fluidity/grid/grid_ids.h"
#include "fluidity/viscosity/deformation_rate.h"

namespace fluidity::viscosity {
namespace {

constexpr auto kPlacesPerBlock = static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);

TEST(FindPointOfCoefficient, PointsWithNoCoefficient_GivesTheLastPointThatStartsAtOrBelow) {
  // Points 0 and 1 start at coefficient 0 (point 0 holds none), point 2 and 3 at 3 (point 2 holds none), point 4 at 5.
  std::vector<DeformationRatePoint> points(5);
  const std::int32_t firsts[] = {0, 0, 3, 3, 5};  // NOLINT(modernize-avoid-c-arrays)
  for (std::size_t index = 0; index < points.size(); ++index) {
    points[index].first_coefficient = firsts[index];
  }
  const auto count = static_cast<std::uint32_t>(points.size());
  EXPECT_EQ(FindPointOfCoefficient(points.data(), count, 0), 1U);
  EXPECT_EQ(FindPointOfCoefficient(points.data(), count, 2), 1U);
  EXPECT_EQ(FindPointOfCoefficient(points.data(), count, 3), 3U);
  EXPECT_EQ(FindPointOfCoefficient(points.data(), count, 4), 3U);
  EXPECT_EQ(FindPointOfCoefficient(points.data(), count, 5), 4U);
  EXPECT_EQ(FindPointOfCoefficient(points.data(), count, 99), 4U);
}

TEST(ApplyFirstPointOfBlockAt, RangeOfTwoBlocksInsideFourBlocks_ZeroBeforeScanInsideTotalAfter) {
  // Blocks 1 and 2 are the range; the scan of its 128 cells gives block 1 its first point at 0 (entry 0), block 2 at 10
  // (entry 64) and the total 25 (entry 128).
  std::vector<std::uint32_t> first_point_of_cell((std::size_t{kPlacesPerBlock} * 2) + 1, 0);
  first_point_of_cell[kPlacesPerBlock] = 10;
  first_point_of_cell[std::size_t{2} * kPlacesPerBlock] = 25;
  std::vector<std::uint32_t> first_point_of_block(5, 99);
  RatePointBuildCall call;
  call.inputs.first_place = kPlacesPerBlock;
  call.inputs.end_place = 3 * kPlacesPerBlock;
  call.first_point_of_cell = first_point_of_cell.data();
  call.first_point_of_block = first_point_of_block.data();
  for (std::uint32_t block = 0; block < 5; ++block) {
    ApplyFirstPointOfBlockAt(call, block);
  }
  // Block 0 is before the range: 0. Block 1: 0. Block 2: 10. Block 3 (the end of the range) and block 4 (past it): the
  // total. A block past the range must not read past the scan, which has 129 entries.
  const std::vector<std::uint32_t> expected = {0, 0, 10, 25, 25};
  EXPECT_EQ(first_point_of_block, expected);
}

TEST(ComputeFailureKeys, EachPassHasItsOwnNumber_AndItsCellPlaceOfTheGrid) {
  RatePointBuildCall call;
  call.inputs.first_place = 128;
  call.inputs.end_place = 256;
  const std::uint64_t pass_unit = std::uint64_t{1} << 56U;
  EXPECT_EQ(ComputeCellViscosityFailureKey(call, 3), pass_unit + 131);
  EXPECT_EQ(ComputeCellPointsFailureKey(call, 3, kCellPointsRoomDetail), (std::uint64_t{2} * pass_unit) + 262);
  EXPECT_EQ(ComputeCellPointsFailureKey(call, 3, kCellPointsStretchDetail), (std::uint64_t{2} * pass_unit) + 263);
  EXPECT_EQ(ComputeEdgeShearFailureKey(call, 3), (std::uint64_t{3} * pass_unit) + 131);
  EXPECT_EQ(ComputeFittedShearFailureKey(call, 3), (std::uint64_t{4} * pass_unit) + 131);
  EXPECT_EQ(ComputeCoefficientScaleFailureKey(7), (std::uint64_t{5} * pass_unit) + 7);
}

}  // namespace
}  // namespace fluidity::viscosity
