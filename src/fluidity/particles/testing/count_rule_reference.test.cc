#include "fluidity/particles/testing/count_rule_reference.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/testing/particles_support.h"

namespace fluidity::particles {
namespace {

constexpr grid::GridVersion kVersion{.value = 1};

CountRuleParticle BuildCountRuleParticle(
    std::uint64_t id,
    Vec3 position,
    int size_level,
    std::uint8_t flags = 0,
    std::uint8_t merge_wait_passes = 0
) {
  return {
      .id = id,
      .position = position,
      .size_level = static_cast<ParticleSizeLevel>(size_level),
      .flags = flags,
      .merge_wait_passes = merge_wait_passes,
  };
}

// Particles of size level 1 inside the big cell {3,3,3} (the box 3..4 m), ids first_id, first_id + 1, ..., in one
// class: x steps by 0.05 m from 3.1 m, y and z at 3.5 m.
struct SmallRunSettings {
  std::size_t count = 0;
  std::uint64_t first_id = 1;
  std::uint8_t merge_wait_passes = 0;
};

std::vector<CountRuleParticle> BuildSmallInBigCell(const SmallRunSettings& settings) {
  std::vector<CountRuleParticle> particles;
  particles.reserve(settings.count);
  for (std::size_t particle = 0; particle < settings.count; ++particle) {
    const Vec3 position{.x = 3.1 + (0.05 * static_cast<double>(particle)), .y = 3.5, .z = 3.5};
    particles.push_back(
        BuildCountRuleParticle(settings.first_id + particle, position, 1, 0, settings.merge_wait_passes)
    );
  }
  return particles;
}

CountRuleParticle ToReferenceParticle(std::uint64_t id, const TestParticle& particle) {
  return BuildCountRuleParticle(id, particle.position, static_cast<int>(particle.size_level), particle.flags);
}

std::vector<CountRuleParticle> BuildEightCloseParticles() {
  const std::vector<TestParticle> close = BuildEightClose();
  std::vector<CountRuleParticle> particles;
  particles.reserve(close.size());
  for (std::size_t particle = 0; particle < close.size(); ++particle) {
    particles.push_back(ToReferenceParticle(particle + 1, close[particle]));
  }
  return particles;
}

using Ids = std::vector<std::uint64_t>;
using Chunks = std::vector<Ids>;
using Fates = std::vector<ChunkFate>;

CountRuleExpectation BuildOnBigCells(const std::vector<CountRuleParticle>& particles, CountRule count_rule) {
  const auto built = BuildBigCellsGrid(kVersion, RunOn::kCpu);
  if (!built.has_value()) {
    ADD_FAILURE() << "the big-cells grid did not build";
    return {};
  }
  return BuildCountRuleReference(built->grid.tables(RunOn::kCpu), particles, count_rule);
}

TEST(BuildCountRuleReference, SplitParentOnTheCentreSplitGrid_SplitsOnceInOneGeneration) {
  const auto built = BuildCentreSplitGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built.has_value());
  const std::vector<CountRuleParticle> particles{ToReferenceParticle(7, BuildSplitParent()[0])};
  const CountRuleExpectation expected =
      BuildCountRuleReference(built->grid.tables(RunOn::kCpu), particles, CountRule::kMayBeSplitAndMerged);
  EXPECT_EQ(expected.split_ids, (Ids{7}));
  EXPECT_EQ(expected.generations, (std::vector<int>{1}));
  EXPECT_TRUE(expected.chunks.empty());
  EXPECT_TRUE(expected.fates.empty());
}

TEST(BuildCountRuleReference, EightCloseOnBigCells_FormOneChunkOfEightThatMergesNow) {
  const std::vector<CountRuleParticle> particles = BuildEightCloseParticles();
  const CountRuleExpectation expected = BuildOnBigCells(particles, CountRule::kMayBeSplitAndMerged);
  EXPECT_TRUE(expected.split_ids.empty());
  EXPECT_EQ(expected.chunks, (Chunks{{1, 2, 3, 4, 5, 6, 7, 8}}));
  EXPECT_EQ(expected.fates, (Fates{ChunkFate::kMergesNow}));
}

TEST(BuildCountRuleReference, EightCloseOnCentreSplitGrid_NeedNoChange) {
  const auto built = BuildCentreSplitGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built.has_value());
  const std::vector<CountRuleParticle> particles = BuildEightCloseParticles();
  const CountRuleExpectation expected =
      BuildCountRuleReference(built->grid.tables(RunOn::kCpu), particles, CountRule::kMayBeSplitAndMerged);
  EXPECT_TRUE(expected.split_ids.empty());
  EXPECT_TRUE(expected.chunks.empty());
}

TEST(BuildCountRuleReference, ElevenOfOneClass_GiveAChunkOfEightAndAChunkOfThree) {
  const CountRuleExpectation expected = BuildOnBigCells(
      BuildSmallInBigCell({.count = 11, .first_id = 1, .merge_wait_passes = 0}),
      CountRule::kMayBeSplitAndMerged
  );
  EXPECT_EQ(expected.chunks, (Chunks{{1, 2, 3, 4, 5, 6, 7, 8}, {9, 10, 11}}));
  EXPECT_EQ(expected.fates, (Fates{ChunkFate::kMergesNow, ChunkFate::kWaits}));
}

TEST(BuildCountRuleReference, ThreeWaitedFourteenPasses_Wait) {
  const CountRuleExpectation expected = BuildOnBigCells(
      BuildSmallInBigCell({.count = 3, .first_id = 1, .merge_wait_passes = 14}),
      CountRule::kMayBeSplitAndMerged
  );
  EXPECT_EQ(expected.chunks, (Chunks{{1, 2, 3}}));
  EXPECT_EQ(expected.fates, (Fates{ChunkFate::kWaits}));
}

TEST(BuildCountRuleReference, ThreeWaitedFifteenPasses_MergeNow) {
  const CountRuleExpectation expected = BuildOnBigCells(
      BuildSmallInBigCell({.count = 3, .first_id = 1, .merge_wait_passes = 15}),
      CountRule::kMayBeSplitAndMerged
  );
  EXPECT_EQ(expected.fates, (Fates{ChunkFate::kMergesNow}));
}

TEST(BuildCountRuleReference, ChunkFateFollowsTheFirstMember) {
  std::vector<CountRuleParticle> particles = BuildSmallInBigCell({.count = 3, .first_id = 1, .merge_wait_passes = 0});
  particles[0].merge_wait_passes = 15;
  EXPECT_EQ(BuildOnBigCells(particles, CountRule::kMayBeSplitAndMerged).fates, (Fates{ChunkFate::kMergesNow}));
  particles[0].merge_wait_passes = 0;
  particles[1].merge_wait_passes = 15;
  EXPECT_EQ(BuildOnBigCells(particles, CountRule::kMayBeSplitAndMerged).fates, (Fates{ChunkFate::kWaits}));
}

TEST(BuildCountRuleReference, OneAlone_IsLone) {
  const CountRuleExpectation expected = BuildOnBigCells(
      BuildSmallInBigCell({.count = 1, .first_id = 1, .merge_wait_passes = 15}),
      CountRule::kMayBeSplitAndMerged
  );
  EXPECT_EQ(expected.chunks, (Chunks{{1}}));
  EXPECT_EQ(expected.fates, (Fates{ChunkFate::kLone}));
}

TEST(BuildCountRuleReference, TwoClassesOfFour_FormNoChunkOfEight) {
  std::vector<CountRuleParticle> particles = BuildSmallInBigCell({.count = 8, .first_id = 1, .merge_wait_passes = 0});
  for (std::size_t particle = 1; particle < particles.size(); particle += 2) {
    particles[particle].flags = kCarriesFittedChange;
  }
  const CountRuleExpectation expected = BuildOnBigCells(particles, CountRule::kMayBeSplitAndMerged);
  EXPECT_EQ(expected.chunks, (Chunks{{1, 3, 5, 7}, {2, 4, 6, 8}}));
  EXPECT_EQ(expected.fates, (Fates{ChunkFate::kWaits, ChunkFate::kWaits}));
}

TEST(BuildCountRuleReference, TwoCells_NeverShareAChunk) {
  std::vector<CountRuleParticle> particles = BuildSmallInBigCell({.count = 4, .first_id = 1, .merge_wait_passes = 0});
  for (std::uint64_t id = 5; id <= 8; ++id) {
    particles.push_back(
        BuildCountRuleParticle(id, {.x = 4.1 + (0.05 * static_cast<double>(id)), .y = 3.5, .z = 3.5}, 1)
    );
  }
  const CountRuleExpectation expected = BuildOnBigCells(particles, CountRule::kMayBeSplitAndMerged);
  EXPECT_EQ(expected.chunks, (Chunks{{1, 2, 3, 4}, {5, 6, 7, 8}}));
}

TEST(BuildCountRuleReference, InputInAnyOrder_GivesAscendingIdsInEachChunk) {
  std::vector<CountRuleParticle> particles = BuildSmallInBigCell({.count = 9, .first_id = 1, .merge_wait_passes = 0});
  const std::vector<CountRuleParticle> reversed(particles.rbegin(), particles.rend());
  const CountRuleExpectation expected = BuildOnBigCells(reversed, CountRule::kMayBeSplitAndMerged);
  EXPECT_EQ(expected.chunks, (Chunks{{1, 2, 3, 4, 5, 6, 7, 8}, {9}}));
  EXPECT_EQ(expected.fates, (Fates{ChunkFate::kMergesNow, ChunkFate::kLone}));
}

// Eleven particles of size level 1 in the big cell {6,3,3} (the box 6..7 m), outside the split region 2..5 m of the
// centre-split grid.
std::vector<CountRuleParticle> BuildElevenOutsideTheSplitRegion() {
  std::vector<CountRuleParticle> particles;
  for (std::uint64_t id = 1; id <= 11; ++id) {
    particles.push_back(
        BuildCountRuleParticle(id, {.x = 6.05 + (0.05 * static_cast<double>(id)), .y = 3.5, .z = 3.5}, 1)
    );
  }
  return particles;
}

TEST(BuildCountRuleReference, Snow_IsInNeitherList) {
  const auto built = BuildCentreSplitGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built.has_value());
  std::vector<CountRuleParticle> particles = BuildElevenOutsideTheSplitRegion();
  particles.push_back(ToReferenceParticle(20, BuildSplitParent()[0]));
  const grid::GridTables& tables = built->grid.tables(RunOn::kCpu);

  const CountRuleExpectation splittable = BuildCountRuleReference(tables, particles, CountRule::kMayBeSplitAndMerged);
  EXPECT_EQ(splittable.split_ids, (Ids{20}));
  EXPECT_EQ(splittable.chunks, (Chunks{{1, 2, 3, 4, 5, 6, 7, 8}, {9, 10, 11}}));

  const CountRuleExpectation snow = BuildCountRuleReference(tables, particles, CountRule::kKeepsItsCount);
  EXPECT_TRUE(snow.split_ids.empty());
  EXPECT_TRUE(snow.generations.empty());
  EXPECT_TRUE(snow.chunks.empty());
  EXPECT_TRUE(snow.fates.empty());
}

CountRuleExpectation BuildElevenExpectation() {
  return BuildOnBigCells(
      BuildSmallInBigCell({.count = 11, .first_id = 1, .merge_wait_passes = 0}),
      CountRule::kMayBeSplitAndMerged
  );
}

TEST(FindFirstCountRuleDifference, EqualAnswers_GiveTheEmptyString) {
  EXPECT_EQ(FindFirstCountRuleDifference(BuildElevenExpectation(), BuildElevenExpectation()), "");
}

TEST(FindFirstCountRuleDifference, AChunkAcrossTwoCells_NamesTheChunk) {
  CountRuleExpectation expected;
  expected.chunks = {{1, 2, 3, 4}, {5, 6, 7, 8}};
  expected.fates = {ChunkFate::kWaits, ChunkFate::kWaits};
  CountRuleExpectation actual;
  actual.chunks = {{1, 2, 3, 4, 5, 6, 7, 8}};
  actual.fates = {ChunkFate::kMergesNow};
  EXPECT_EQ(FindFirstCountRuleDifference(expected, actual), "chunk 0 is {1,2,3,4,5,6,7,8}, expected {1,2,3,4}");
}

TEST(FindFirstCountRuleDifference, AWrongMember_NamesTheChunk) {
  CountRuleExpectation expected;
  expected.chunks = {{1, 2, 3, 4}, {5, 6, 7, 8}};
  expected.fates = {ChunkFate::kWaits, ChunkFate::kWaits};
  CountRuleExpectation actual = expected;
  actual.chunks[1] = {5, 6, 7, 9};
  EXPECT_EQ(FindFirstCountRuleDifference(expected, actual), "chunk 1 is {5,6,7,9}, expected {5,6,7,8}");
}

TEST(FindFirstCountRuleDifference, ASplitIdInAnotherPlace_NamesTheEntry) {
  CountRuleExpectation expected;
  expected.split_ids = {7, 9};
  expected.generations = {1, 1};
  CountRuleExpectation actual = expected;
  actual.split_ids = {9, 7};
  EXPECT_EQ(FindFirstCountRuleDifference(expected, actual), "split id 0 is 9, expected 7 (cell place, then id)");
}

TEST(FindFirstCountRuleDifference, MoreFatesThanChunks_IsReportedWithoutReadingPastTheEnd) {
  CountRuleExpectation expected;
  expected.chunks = {{1, 2}};
  expected.fates = {ChunkFate::kWaits};
  CountRuleExpectation actual = expected;
  actual.fates = {ChunkFate::kWaits, ChunkFate::kWaits};
  EXPECT_EQ(FindFirstCountRuleDifference(expected, actual), "the actual answer has 2 fates for 1 chunk");
  actual = expected;
  actual.generations = {1};
  EXPECT_EQ(FindFirstCountRuleDifference(expected, actual), "the actual answer has 1 generation entry for 0 split ids");
}

TEST(FindFirstCountRuleDifference, AMissingSplit_NamesTheParticle) {
  CountRuleExpectation with_split;
  with_split.split_ids = {7};
  with_split.generations = {1};
  const CountRuleExpectation no_split;
  EXPECT_EQ(FindFirstCountRuleDifference(with_split, no_split), "the split of particle 7 is missing");
  EXPECT_EQ(FindFirstCountRuleDifference(no_split, with_split), "particle 7 is split, but it is not too large");
}

TEST(FindFirstCountRuleDifference, AChunkOfNine_NamesTheChunk) {
  CountRuleExpectation actual = BuildElevenExpectation();
  actual.chunks = {{1, 2, 3, 4, 5, 6, 7, 8, 9}, {10, 11}};
  const std::string message = FindFirstCountRuleDifference(BuildElevenExpectation(), actual);
  EXPECT_NE(message.find("chunk 0 is {1,2,3,4,5,6,7,8,9}, expected {1,2,3,4,5,6,7,8}"), std::string::npos) << message;
}

TEST(FindFirstCountRuleDifference, AChunkOfThreeThatMergesAt14Passes_NamesTheFate) {
  const CountRuleExpectation expected = BuildOnBigCells(
      BuildSmallInBigCell({.count = 3, .first_id = 1, .merge_wait_passes = 14}),
      CountRule::kMayBeSplitAndMerged
  );
  CountRuleExpectation actual = expected;
  actual.fates = {ChunkFate::kMergesNow};
  EXPECT_EQ(FindFirstCountRuleDifference(expected, actual), "chunk 0 {1,2,3} has fate 'merges now', expected 'waits'");
}

TEST(FindFirstCountRuleDifference, AWrongGenerationCount_NamesTheParticle) {
  CountRuleExpectation expected;
  expected.split_ids = {7};
  expected.generations = {2};
  CountRuleExpectation actual = expected;
  actual.generations = {1};
  EXPECT_EQ(FindFirstCountRuleDifference(expected, actual), "particle 7 is split in 1 generation, expected 2");
}

TEST(FindFirstCountRuleDifference, ASmallerSetOfChunks_IsADifference) {
  CountRuleExpectation actual = BuildElevenExpectation();
  actual.chunks.pop_back();
  actual.fates.pop_back();
  EXPECT_EQ(
      FindFirstCountRuleDifference(BuildElevenExpectation(), actual),
      "the actual answer has 1 chunk, expected 2"
  );
}

}  // namespace
}  // namespace fluidity::particles
