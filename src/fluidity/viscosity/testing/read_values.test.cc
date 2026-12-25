#include "fluidity/viscosity/testing/read_values.h"

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/testing/base_support.h"
#include "fluidity/viscosity/deformation_rate.h"
#include "fluidity/viscosity/testing/rate_point_fixture.h"
#include "fluidity/viscosity/testing/viscosity_scenes.h"
#include "fluidity/viscosity/viscosity_buffers.h"

namespace fluidity::viscosity::testing {
namespace {

TEST(ReadValues, ShorterThanTheBuffer_HoldsTheFirstValues) {
  const std::array<double, 5> values = {1.0, 2.0, 3.0, 4.0, 5.0};
  const Buffer<double> buffer = BuildBufferHolding(RunOn::kCpu, values);
  const std::vector<double> first_three = ReadValues(buffer, 3);
  EXPECT_EQ(first_three, (std::vector<double>{1.0, 2.0, 3.0}));
  EXPECT_EQ(ReadValues(buffer, 5), std::vector<double>(values.begin(), values.end()));
}

TEST(ReadValues, CountOfZero_GivesAnEmptyVector) {
  const std::array<double, 2> values = {1.0, 2.0};
  const Buffer<double> buffer = BuildBufferHolding(RunOn::kCpu, values);
  EXPECT_TRUE(ReadValues(buffer, 0).empty());
}

TEST(ToWord, PositiveAndNegativeZero_Differ) {
  EXPECT_NE(ToWord(0.0), ToWord(-0.0));
  EXPECT_EQ(ToWord(1.0), std::uint64_t{0x3FF0000000000000});
}

// NOLINTBEGIN(readability-function-cognitive-complexity): a test expands one branch for each EXPECT_ macro.

// The rate points of a built scene fill the first part of buffers that have room for more: the read of the filled
// count, as the GPU tests make it, holds the points the build wrote, and not the zeros of an unfilled vector.
TEST(ReadValues, RatePointsOfABuiltScene_HoldTheCountOfTheBuild) {
  const std::unique_ptr<RatePointFixture> fixture = BuildRatePointFixture(ClosedBoxSettings{.n = 4});
  ASSERT_NE(fixture, nullptr);
  ASSERT_TRUE(ApplyRatePointsAndWorkArrays(*fixture).has_value());
  const ViscosityBuffers& buffers = fixture->buffers();
  const ViscosityArrays& arrays = buffers.arrays();
  const auto point_count = static_cast<std::size_t>(buffers.rate_point_count());
  const auto coefficient_count = static_cast<std::size_t>(buffers.rate_coefficient_count());
  ASSERT_GT(point_count, 0U);
  ASSERT_LT(point_count, arrays.points.size());
  ASSERT_LT(coefficient_count, arrays.coefficients.size());
  const std::vector<DeformationRatePoint> points = ReadValues(arrays.points, point_count);
  const std::vector<FaceCoefficient> coefficients = ReadValues(arrays.coefficients, coefficient_count);
  ASSERT_EQ(points.size(), point_count);
  ASSERT_EQ(coefficients.size(), coefficient_count);
  for (std::size_t index = 0; index < point_count; ++index) {
    EXPECT_EQ(ToWord(points[index].point_weight), ToWord(arrays.points.data()[index].point_weight)) << index;
    EXPECT_GT(points[index].coefficient_count, 0) << index;
  }
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::viscosity::testing
