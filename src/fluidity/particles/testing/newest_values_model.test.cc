#include "fluidity/particles/testing/newest_values_model.h"

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace fluidity::particles {
namespace {

NewestValuesModel<int> BuildSixCommitted() {
  return {
      .committed = {10, 11, 12, 13, 14, 15},
      .in_try = std::vector<int>(6, 0),
      .is_written = std::vector<std::uint8_t>(6, 0),
  };
}

std::vector<int> ComputeAllNewest(const NewestValuesModel<int>& model) {
  std::vector<int> newest;
  newest.reserve(model.committed.size());
  for (std::size_t particle = 0; particle < model.committed.size(); ++particle) {
    newest.push_back(ComputeNewest(model, particle));
  }
  return newest;
}

TEST(NewestValuesModel, WrittenForParticles0To2ThenTwoTo4_ShowsTheLastWrite) {
  NewestValuesModel<int> model = BuildSixCommitted();
  const std::array<int, 3> first_write{100, 101, 102};
  const std::array<int, 3> second_write{202, 203, 204};
  ApplyWrite<int>(model, 0, first_write);
  ApplyWrite<int>(model, 2, second_write);
  EXPECT_EQ(ComputeAllNewest(model), (std::vector<int>{100, 101, 202, 203, 204, 15}));
}

TEST(NewestValuesModel, NothingWritten_ShowsTheCommittedValues) {
  const NewestValuesModel<int> model = BuildSixCommitted();
  EXPECT_EQ(ComputeAllNewest(model), (std::vector<int>{10, 11, 12, 13, 14, 15}));
  EXPECT_TRUE(ComputeCanCommit(model));
}

TEST(NewestValuesModel, SomeParticleHasNoFlag_CannotCommitUntilItIsWritten) {
  NewestValuesModel<int> model = BuildSixCommitted();
  const std::array<int, 5> first_five{100, 101, 102, 103, 104};
  ApplyWrite<int>(model, 0, first_five);
  EXPECT_FALSE(ComputeCanCommit(model));
  const std::array<int, 1> last{105};
  ApplyWrite<int>(model, 5, last);
  EXPECT_TRUE(ComputeCanCommit(model));
}

TEST(NewestValuesModel, Committed_HasTheNewestValues) {
  NewestValuesModel<int> model = BuildSixCommitted();
  const std::array<int, 6> all{100, 101, 102, 103, 104, 105};
  ApplyWrite<int>(model, 0, all);
  const std::vector<int> newest = ComputeAllNewest(model);
  ApplyCommit(model);
  EXPECT_EQ(model.committed, newest);
  EXPECT_EQ(model.is_written, std::vector<std::uint8_t>(6, 0));
  EXPECT_EQ(ComputeAllNewest(model), newest);
}

}  // namespace
}  // namespace fluidity::particles
