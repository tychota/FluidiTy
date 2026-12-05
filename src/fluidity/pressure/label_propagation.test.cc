#include "fluidity/pressure/label_propagation.h"

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace fluidity::pressure {
namespace {

// Twelve items in four sets, written so that the smallest index of a set sits in the middle of a chain or at its end:
//   {1, 4, 7, 10} joined as 10 - 7 - 4 - 1, {0, 11} joined as 11 - 0, {2} alone, {3, 5, 6, 8, 9} joined as
//   9 - 8 - 6 - 5 - 3.
constexpr std::size_t kItemCount = 12;
constexpr std::array<std::pair<std::uint32_t, std::uint32_t>, 8> kJoinedPairs = {
    std::pair<std::uint32_t, std::uint32_t>{10, 7},
    std::pair<std::uint32_t, std::uint32_t>{7, 4},
    std::pair<std::uint32_t, std::uint32_t>{4, 1},
    std::pair<std::uint32_t, std::uint32_t>{11, 0},
    std::pair<std::uint32_t, std::uint32_t>{9, 8},
    std::pair<std::uint32_t, std::uint32_t>{8, 6},
    std::pair<std::uint32_t, std::uint32_t>{6, 5},
    std::pair<std::uint32_t, std::uint32_t>{5, 3},
};
constexpr std::array<std::uint32_t, kItemCount> kSmallestIndexOfSet = {0, 1, 2, 3, 1, 3, 3, 1, 3, 3, 1, 0};

// The items joined to `item`, as a list.
std::vector<std::uint32_t> FindJoinedItems(std::uint32_t item) {
  std::vector<std::uint32_t> joined_items;
  for (const auto& [first_item, second_item] : kJoinedPairs) {
    if (first_item == item) {
      joined_items.push_back(second_item);
    }
    if (second_item == item) {
      joined_items.push_back(first_item);
    }
  }
  return joined_items;
}

// The next number of a fixed sequence (a linear congruential step, the same on every machine).
std::uint64_t ToNextNumber(std::uint64_t number) {
  return (number * 6364136223846793005ULL) + 1442695040888963407ULL;
}

// A visiting order of the twelve items that depends only on `seed`: a Fisher-Yates shuffle of 0..11.
std::vector<std::uint32_t> BuildShuffledSchedule(std::uint64_t seed) {
  std::vector<std::uint32_t> schedule(kItemCount);
  for (std::size_t item = 0; item < kItemCount; ++item) {
    schedule[item] = static_cast<std::uint32_t>(item);
  }
  std::uint64_t number = seed;
  for (std::size_t last = kItemCount - 1; last > 0; --last) {
    number = ToNextNumber(number);
    const std::size_t other = static_cast<std::size_t>(number >> 33U) % (last + 1);
    std::swap(schedule[last], schedule[other]);
  }
  return schedule;
}

// Runs the two steps over the items in the order of `schedule`, pass after pass, until a whole pass changes nothing,
// and returns the labels. Checks that no label ever rises. The passes are bounded, so a wrong step fails instead of
// looping.
std::vector<std::uint32_t> ComputeLabelsByPasses(const std::vector<std::uint32_t>& schedule) {
  std::vector<std::uint32_t> labels(kItemCount);
  for (std::size_t item = 0; item < kItemCount; ++item) {
    labels[item] = static_cast<std::uint32_t>(item);
  }
  for (int pass = 0; pass < 100; ++pass) {
    bool is_changed = false;
    for (const std::uint32_t item : schedule) {
      const std::vector<std::uint32_t> joined_items = FindJoinedItems(item);
      const std::uint32_t label_before = labels[item];
      is_changed =
          ApplySmallestLabel(labels.data(), item, joined_items.data(), static_cast<std::uint32_t>(joined_items.size()))
          || is_changed;
      is_changed = ApplyPointerJump(labels.data(), item) || is_changed;
      EXPECT_LE(labels[item], label_before);
    }
    if (!is_changed) {
      return labels;
    }
  }
  ADD_FAILURE() << "the labels were still changing after 100 passes";
  return labels;
}

TEST(ApplySmallestLabel, LowerJoinedLabel_IsTakenWithChangeReported) {
  std::array<std::uint32_t, 3> labels = {0, 5, 2};
  const std::array<std::uint32_t, 2> joined_items = {0, 2};

  const bool is_changed = ApplySmallestLabel(labels.data(), 1, joined_items.data(), 2);

  EXPECT_TRUE(is_changed);
  EXPECT_EQ(labels, (std::array<std::uint32_t, 3>{0, 0, 2}));
}

TEST(ApplySmallestLabel, NoLowerJoinedLabel_ChangesNothing) {
  std::array<std::uint32_t, 3> labels = {0, 5, 2};
  const std::array<std::uint32_t, 1> joined_items = {1};

  EXPECT_FALSE(ApplySmallestLabel(labels.data(), 0, joined_items.data(), 1));
  EXPECT_FALSE(ApplySmallestLabel(labels.data(), 1, nullptr, 0));
  EXPECT_EQ(labels, (std::array<std::uint32_t, 3>{0, 5, 2}));
}

TEST(ApplyPointerJump, LabelNamingAnItemWithAnotherLabel_JumpsToIt) {
  std::array<std::uint32_t, 4> labels = {0, 0, 1, 2};

  EXPECT_TRUE(ApplyPointerJump(labels.data(), 3));
  EXPECT_EQ(labels[3], 1U);
  EXPECT_TRUE(ApplyPointerJump(labels.data(), 3));
  EXPECT_EQ(labels[3], 0U);
  EXPECT_FALSE(ApplyPointerJump(labels.data(), 3));
  EXPECT_EQ(labels, (std::array<std::uint32_t, 4>{0, 0, 1, 0}));
}

TEST(ApplySmallestLabel, AnySchedule_GivesSmallestIndexOfEachSet) {
  std::vector<std::vector<std::uint32_t>> schedules;
  std::vector<std::uint32_t> ascending(kItemCount);
  std::vector<std::uint32_t> descending(kItemCount);
  for (std::size_t position = 0; position < kItemCount; ++position) {
    ascending[position] = static_cast<std::uint32_t>(position);
    descending[position] = static_cast<std::uint32_t>(kItemCount - 1 - position);
  }
  schedules.push_back(ascending);
  schedules.push_back(descending);
  for (std::uint64_t seed = 1; seed <= 20; ++seed) {
    schedules.push_back(BuildShuffledSchedule(seed));
  }

  for (const std::vector<std::uint32_t>& schedule : schedules) {
    const std::vector<std::uint32_t> labels = ComputeLabelsByPasses(schedule);

    // The smallest index of each set, never the order in which the items were visited.
    ASSERT_EQ(labels.size(), kItemCount);
    for (std::size_t item = 0; item < kItemCount; ++item) {
      EXPECT_EQ(labels[item], kSmallestIndexOfSet[item]) << "item " << item;
    }
  }
}

}  // namespace
}  // namespace fluidity::pressure
