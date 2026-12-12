// Unit tests of LabelJoinList: the joins go to the final labels when the array is full and at the end, and the labels
// are those of one call with every join.

#include "fluidity/pressure/label_join_list.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/solve_batches.h"

namespace fluidity::pressure {
namespace {

constexpr std::size_t kLabelCount = 40;

Buffer<std::uint32_t> BuildResetLabels() {
  std::expected<Buffer<std::uint32_t>, BufferError> built = BuildBuffer<std::uint32_t>(RunOn::kCpu, kLabelCount);
  EXPECT_TRUE(built.has_value());
  Buffer<std::uint32_t> labels = std::move(*built);
  EXPECT_TRUE(ResetFinalLabels(labels).has_value());
  return labels;
}

Buffer<LabelJoin> BuildWaitingJoins(std::size_t join_count) {
  std::expected<Buffer<LabelJoin>, BufferError> built = BuildBuffer<LabelJoin>(RunOn::kCpu, join_count);
  EXPECT_TRUE(built.has_value());
  return std::move(*built);
}

std::vector<std::uint32_t> ReadLabels(const Buffer<std::uint32_t>& labels) {
  std::vector<std::uint32_t> values;
  values.reserve(labels.size());
  for (std::size_t index = 0; index < labels.size(); ++index) {
    values.push_back(labels.data()[index]);
  }
  return values;
}

// NOLINTBEGIN(readability-function-cognitive-complexity)
// 30 joins in a chain that start at the high end, so a join that goes back to an earlier group is needed.
std::vector<LabelJoin> BuildChainFromTheHighEnd() {
  std::vector<LabelJoin> joins;
  for (std::uint32_t label = 30; label > 0; --label) {
    joins.push_back({.first = label, .second = label - 1});
  }
  return joins;
}

TEST(LabelJoinList, FullArrayAtEveryJoin_GivesTheLabelsOfOneCall) {
  const std::vector<LabelJoin> joins = BuildChainFromTheHighEnd();
  Buffer<std::uint32_t> expected = BuildResetLabels();
  ASSERT_TRUE(JoinLabelsAcrossBatches(joins, expected).has_value());
  for (const std::size_t room : {std::size_t{1}, std::size_t{4}, std::size_t{7}, joins.size(), joins.size() + 5}) {
    SCOPED_TRACE(room);
    Buffer<std::uint32_t> labels = BuildResetLabels();
    Buffer<LabelJoin> waiting = BuildWaitingJoins(room);
    LabelJoinList list(waiting, labels);
    for (const LabelJoin& join : joins) {
      ASSERT_TRUE(list.Add(join.first, join.second).has_value());
    }
    ASSERT_TRUE(list.Flush().has_value());
    EXPECT_EQ(ReadLabels(labels), ReadLabels(expected));
  }
  EXPECT_EQ(expected.data()[30], 0U);
}

// NOLINTEND(readability-function-cognitive-complexity)

TEST(LabelJoinList, FlushWithNothingWaiting_ChangesNothing) {
  Buffer<std::uint32_t> labels = BuildResetLabels();
  Buffer<LabelJoin> waiting = BuildWaitingJoins(3);
  LabelJoinList list(waiting, labels);
  ASSERT_TRUE(list.Flush().has_value());
  for (std::size_t label = 0; label < kLabelCount; ++label) {
    EXPECT_EQ(labels.data()[label], label);
  }
}

TEST(LabelJoinList, NoRoomForAJoin_IsBadInput) {
  Buffer<std::uint32_t> labels = BuildResetLabels();
  Buffer<LabelJoin> waiting = BuildWaitingJoins(0);
  LabelJoinList list(waiting, labels);
  const std::expected<void, PressureFailure> added = list.Add(3, 2);
  ASSERT_FALSE(added.has_value());
  EXPECT_EQ(added.error().error, PressureError::kBadInput);
}

TEST(LabelJoinList, LabelPastTheLabels_IsBadInputWhenSent) {
  Buffer<std::uint32_t> labels = BuildResetLabels();
  Buffer<LabelJoin> waiting = BuildWaitingJoins(2);
  LabelJoinList list(waiting, labels);
  ASSERT_TRUE(list.Add(kLabelCount, 2).has_value());
  const std::expected<void, PressureFailure> sent = list.Flush();
  ASSERT_FALSE(sent.has_value());
  EXPECT_EQ(sent.error().error, PressureError::kBadInput);
}

}  // namespace
}  // namespace fluidity::pressure
