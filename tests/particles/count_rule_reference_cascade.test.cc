#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/testing/count_rule_reference.h"
#include "fluidity/particles/testing/particles_support.h"

// Cascade grid A has 144 blocks, so building it takes longer than the 50 ms of a unit test in a debug build. This
// case of the count rule reference is a functional test for that reason.

namespace fluidity::particles {
namespace {

constexpr grid::GridVersion kVersion{.value = 1};

TEST(BuildCountRuleReference, SplitParticleOnCascadeGridA_SplitsOnceInTwoGenerations) {
  const auto built = BuildCascadeGrid(0, kVersion, RunOn::kCpu);
  ASSERT_TRUE(built.has_value());
  const TestParticle split_particle = BuildSplitParent()[0];
  const CountRuleParticle particle{
      .id = 7,
      .position = split_particle.position,
      .size_level = split_particle.size_level,
      .flags = split_particle.flags,
  };
  const std::vector<CountRuleParticle> particles{particle};
  const CountRuleExpectation expected =
      BuildCountRuleReference(built->grid.tables(RunOn::kCpu), particles, CountRule::kMayBeSplitAndMerged);
  EXPECT_EQ(expected.split_ids, (std::vector<std::uint64_t>{7}));
  EXPECT_EQ(expected.generations, (std::vector<int>{2}));
}

}  // namespace
}  // namespace fluidity::particles
