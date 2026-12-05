#include "fluidity/pressure/block_sums.h"

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/ordered_sums.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/testing/base_support.h"
#include "fluidity/pressure/block_sums_steps.h"
#include "fluidity/pressure/pressure_error.h"

namespace fluidity::pressure {
namespace {

constexpr double kBig = 1e16;  // Doubles near 1e16 are 2 apart, so adding 1 to it changes nothing.

std::expected<SumBuffers, BufferError> BuildCpuSumBuffers(std::size_t max_count) {
  return BuildSumBuffers(RunOn::kCpu, max_count);
}

TEST(ComputeBlockPartial, FourValues_AreOneRunningSumInAscendingPlace) {
  // Block 1 of two blocks of four. A tree over the same four values gives 0.0; the running sum gives 1.0.
  const std::array<double, 8> values = {7, 7, 7, 7, kBig, 1, -kBig, 1};
  EXPECT_EQ(ComputeBlockPartial(values.data(), 4, 1), 1.0);
  EXPECT_EQ(ComputeBlockPartial(values.data(), 4, 0), 28.0);
  EXPECT_EQ(ComputeBlockPartial(values.data(), 0, 0), 0.0);
}

TEST(ComputeGroupBlockPartial, MembersOfOneBlock_AreAddedInTheOrderOfTheList) {
  // Places 0..3 hold {1e16, 1, -1e16, 1}; the entries [1, 4) name places 0, 1, 2, so the sum is 1e16 + 1 - 1e16.
  const std::array<double, 4> values = {kBig, 1, -kBig, 1};
  const std::array<std::uint32_t, 5> member_place = {3, 0, 1, 2, 3};
  EXPECT_EQ(ComputeGroupBlockPartial(values.data(), member_place.data(), 1, 4), 0.0);
  EXPECT_EQ(ComputeGroupBlockPartial(values.data(), member_place.data(), 0, 5), 1.0);
  EXPECT_EQ(ComputeGroupBlockPartial(values.data(), member_place.data(), 2, 2), 0.0);
}

TEST(ComputeTotalOfBlocks, TwoBlockPartials_AreAddedByTheTree) {
  // Block 0 {1e16, 0}, block 1 {-1e16, 1}: the partials are 1e16 and -1e16 (-1e16 + 1 rounds back to -1e16), the
  // tree gives 0. One running sum over all four values gives 1.
  const Buffer<double> values = BuildBufferHolding(RunOn::kCpu, std::array{kBig, 0.0, -kBig, 1.0});
  Buffer<double> block_partials = BuildBufferHolding(RunOn::kCpu, std::array{9.0, 9.0, 9.0});
  ASSERT_TRUE(ComputeBlockPartials(values, 2, 2, block_partials).has_value());
  EXPECT_EQ(ReadAll(block_partials), (std::vector<double>{kBig, -kBig, 9.0}));
  std::expected<SumBuffers, BufferError> sum_buffers_built = BuildCpuSumBuffers(3);
  ASSERT_TRUE(sum_buffers_built.has_value());
  SumBuffers& sum_buffers = *sum_buffers_built;
  const std::expected<double, PressureFailure> total = ComputeTotalOfBlocks(block_partials, 2, sum_buffers);
  ASSERT_TRUE(total.has_value());
  EXPECT_EQ(*total, 0.0);
  const std::expected<double, PressureFailure> no_block = ComputeTotalOfBlocks(block_partials, 0, sum_buffers);
  ASSERT_TRUE(no_block.has_value());
  EXPECT_EQ(*no_block, 0.0);
}

TEST(ComputeTotalOfBlocks, FourPartials_AreAddedAsPairsNotLeftToRight) {
  // Pairs: (1e16 + 1) + (-1e16 + 1) = 1e16 + -1e16 = 0; left to right gives 1.
  const Buffer<double> partials = BuildBufferHolding(RunOn::kCpu, std::array{kBig, 1.0, -kBig, 1.0});
  std::expected<SumBuffers, BufferError> sum_buffers_built = BuildCpuSumBuffers(4);
  ASSERT_TRUE(sum_buffers_built.has_value());
  SumBuffers& sum_buffers = *sum_buffers_built;
  const std::expected<double, PressureFailure> total = ComputeTotalOfBlocks(partials, 4, sum_buffers);
  ASSERT_TRUE(total.has_value());
  EXPECT_EQ(*total, 0.0);
}

TEST(ComputeTotalOfBlocks, TooManyBlocks_IsBadInput) {
  const Buffer<double> partials = BuildBufferHolding(RunOn::kCpu, std::array{1.0, 2.0});
  std::expected<SumBuffers, BufferError> small_sum_buffers_built = BuildCpuSumBuffers(1);
  ASSERT_TRUE(small_sum_buffers_built.has_value());
  SumBuffers& small_sum_buffers = *small_sum_buffers_built;
  const std::expected<double, PressureFailure> over_buffers = ComputeTotalOfBlocks(partials, 2, small_sum_buffers);
  ASSERT_FALSE(over_buffers.has_value());
  EXPECT_EQ(over_buffers.error().error, PressureError::kBadInput);
  std::expected<SumBuffers, BufferError> sum_buffers_built = BuildCpuSumBuffers(8);
  ASSERT_TRUE(sum_buffers_built.has_value());
  SumBuffers& sum_buffers = *sum_buffers_built;
  const std::expected<double, PressureFailure> over_partials = ComputeTotalOfBlocks(partials, 3, sum_buffers);
  ASSERT_FALSE(over_partials.has_value());
  EXPECT_EQ(over_partials.error().error, PressureError::kBadInput);
}

TEST(ComputeBlockPartials, SmallBuffers_AreBadInputWithOutputUnchanged) {
  const Buffer<double> values = BuildBufferHolding(RunOn::kCpu, std::array{1.0, 2.0, 3.0});
  Buffer<double> block_partials = BuildBufferHolding(RunOn::kCpu, std::array{9.0, 9.0});
  const std::expected<void, PressureFailure> too_few_values = ComputeBlockPartials(values, 2, 2, block_partials);
  ASSERT_FALSE(too_few_values.has_value());
  EXPECT_EQ(too_few_values.error().error, PressureError::kBadInput);
  const std::expected<void, PressureFailure> too_few_partials = ComputeBlockPartials(values, 1, 3, block_partials);
  ASSERT_FALSE(too_few_partials.has_value());
  EXPECT_EQ(too_few_partials.error().error, PressureError::kBadInput);
  EXPECT_EQ(ReadAll(block_partials), (std::vector<double>{9.0, 9.0}));
  const std::expected<void, PressureFailure> one_buffer = ComputeBlockPartials(block_partials, 1, 2, block_partials);
  ASSERT_FALSE(one_buffer.has_value());
  EXPECT_EQ(one_buffer.error().error, PressureError::kBadInput);
  EXPECT_EQ(ReadAll(block_partials), (std::vector<double>{9.0, 9.0}));
}

TEST(ComputeGroupTotals, GroupAcrossTwoBlocks_IsTreeOfItsPartials) {
  // Group 0 has members at places 0..3 holding {1e16, 1, -1e16, 1}: places 0, 1 in block 0 and places 2, 3 in block
  // 1. Its partials are 1e16 and -1e16, so its total is 0. One thread over its members would add the four values in
  // one running sum and give 1. Group 1 has one partial, 2.5. Group 2 has three partials {3, 5, 7}: (3 + 5) + (7 +
  // 0) = 15. Group 3 has four partials {1e16, 1, -1e16, 1}: the tree gives (1e16 + 1) + (-1e16 + 1) = 0, a
  // running sum gives 1.
  const std::array<double, 4> values = {kBig, 1, -kBig, 1};
  const std::array<std::uint32_t, 4> member_place = {0, 1, 2, 3};
  const std::vector<double> partials = {
      ComputeGroupBlockPartial(values.data(), member_place.data(), 0, 2),
      ComputeGroupBlockPartial(values.data(), member_place.data(), 2, 4),
      2.5,
      3,
      5,
      7,
      kBig,
      1,
      -kBig,
      1,
  };
  EXPECT_EQ(partials[0], kBig);
  EXPECT_EQ(partials[1], -kBig);
  const Buffer<double> group_block_partials = BuildBufferHolding(RunOn::kCpu, partials);
  const Buffer<std::uint32_t> first_partial_of_group =
      BuildBufferHolding(RunOn::kCpu, std::array<std::uint32_t, 5>{0, 2, 3, 6, 10});
  Buffer<double> group_totals = BuildBufferHolding(RunOn::kCpu, std::array{9.0, 9.0, 9.0, 9.0, 9.0});
  ASSERT_TRUE(ComputeGroupTotals(group_block_partials, first_partial_of_group, 4, group_totals).has_value());
  EXPECT_EQ(ReadAll(group_totals), (std::vector<double>{0.0, 2.5, 15.0, 0.0, 9.0}));
}

TEST(ComputeGroupTotals, EmptyGroup_IsZero) {
  // Group 0 and group 2 have no partial; group 1 has {1e16, -1e16}.
  const Buffer<double> group_block_partials = BuildBufferHolding(RunOn::kCpu, std::array{kBig, -kBig});
  const Buffer<std::uint32_t> first_partial_of_group =
      BuildBufferHolding(RunOn::kCpu, std::array<std::uint32_t, 4>{0, 0, 2, 2});
  Buffer<double> group_totals = BuildBufferHolding(RunOn::kCpu, std::array{9.0, 9.0, 9.0});
  ASSERT_TRUE(ComputeGroupTotals(group_block_partials, first_partial_of_group, 3, group_totals).has_value());
  EXPECT_EQ(ReadAll(group_totals), (std::vector<double>{0.0, 0.0, 0.0}));
  ASSERT_TRUE(ComputeGroupTotals(group_block_partials, first_partial_of_group, 0, group_totals).has_value());
}

TEST(ComputeGroupTotals, BadStarts_AreBadInputWithTotalsUnchanged) {
  const Buffer<double> group_block_partials = BuildBufferHolding(RunOn::kCpu, std::array{1.0, 2.0});
  Buffer<double> group_totals = BuildBufferHolding(RunOn::kCpu, std::array{9.0, 9.0});
  const auto expect_bad_input = [&](std::array<std::uint32_t, 3> starts, std::uint32_t group_count) {
    const Buffer<std::uint32_t> first_partial_of_group = BuildBufferHolding(RunOn::kCpu, starts);
    const std::expected<void, PressureFailure> result =
        ComputeGroupTotals(group_block_partials, first_partial_of_group, group_count, group_totals);
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().error, PressureError::kBadInput);
  };
  expect_bad_input({0, 2, 1}, 2);  // Descending.
  expect_bad_input({0, 1, 3}, 2);  // The end is past the partials.
  expect_bad_input({0, 1, 2}, 3);  // Too few starts for 3 groups.
  EXPECT_EQ(ReadAll(group_totals), (std::vector<double>{9.0, 9.0}));
}

TEST(ComputeGroupTotals, OneBufferForPartialsAndTotals_IsBadInputWithTotalsUnchanged) {
  // In place, group 0 would write entry 0 before group 1 reads it.
  Buffer<double> one_buffer = BuildBufferHolding(RunOn::kCpu, std::array{4.0, 5.0});
  const Buffer<std::uint32_t> first_partial_of_group =
      BuildBufferHolding(RunOn::kCpu, std::array<std::uint32_t, 3>{0, 0, 2});
  const std::expected<void, PressureFailure> result =
      ComputeGroupTotals(one_buffer, first_partial_of_group, 2, one_buffer);
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().error, PressureError::kBadInput);
  EXPECT_EQ(ReadAll(one_buffer), (std::vector<double>{4.0, 5.0}));
}

}  // namespace
}  // namespace fluidity::pressure
