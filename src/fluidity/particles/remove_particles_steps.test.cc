#include "fluidity/particles/remove_particles_steps.h"

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "fluidity/base/run_on_call.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/testing/thread_replay.h"

namespace fluidity::particles {
namespace {

constexpr std::size_t kParticleCount = 1000;
constexpr std::size_t kListedCount = 600;
constexpr std::size_t kRunCount = 3;
constexpr std::uint8_t kMark = 3;

// A material of 1000 particles that all weigh 1 kg, have rest volume 0.5 m3, volume ratio 0.25 and velocity {1, 2, 3}
// m/s, so the amounts of a run are its entry count times these, and exact. 600 of them are listed: the list entry k is
// the particle k + k / 3 (0, 1, 2, 4, 5, 6, 8, ...), which ascends and stays below 800. The runs hold 256, 256 and 88
// entries.
struct Material {
  std::vector<double> mass = std::vector<double>(kParticleCount, 1.0);
  std::vector<double> rest_volume = std::vector<double>(kParticleCount, 0.5);
  std::vector<double> volume_ratio = std::vector<double>(kParticleCount, 0.25);
  std::vector<Vec3> velocity = std::vector<Vec3>(kParticleCount, Vec3{.x = 1, .y = 2, .z = 3});
  std::vector<std::uint8_t> removal_marks = std::vector<std::uint8_t>(kParticleCount, 0);
  std::vector<std::uint64_t> listed_indexes = BuildListedIndexes();

  static std::vector<std::uint64_t> BuildListedIndexes() {
    std::vector<std::uint64_t> indexes(kListedCount);
    for (std::size_t entry = 0; entry < kListedCount; ++entry) {
      indexes[entry] = entry + (entry / 3);
    }
    return indexes;
  }

  RemoveParticlesCall BuildCall() {
    return {
        .index_count = listed_indexes.size(),
        .particle_indexes = listed_indexes.data(),
        .removal_marks = removal_marks.data(),
        .mass = mass.data(),
        .rest_volume = rest_volume.data(),
        .volume_ratio = volume_ratio.data(),
        .velocity_for_next_step = velocity.data(),
        .removal_mark = kMark,
    };
  }
};

// Every launch the replay checks: both orders, the thread count of the GPU and two smaller ones that give each thread
// several items.
std::vector<grid::ReplayLaunch> BuildReplayLaunches() {
  std::vector<grid::ReplayLaunch> launches;
  for (const grid::LaunchOrder order : grid::kLaunchOrders) {
    for (const std::size_t thread_count : {std::size_t{0}, std::size_t{1}, std::size_t{7}}) {
      launches.push_back({.order = order, .thread_count = thread_count});
    }
  }
  return launches;
}

TEST(ComputeRemovalThreadBlockCount, AnyCount_RoundsUpToWholeRuns) {
  EXPECT_EQ(ComputeRemovalThreadBlockCount(0), 0U);
  EXPECT_EQ(ComputeRemovalThreadBlockCount(1), 1U);
  EXPECT_EQ(ComputeRemovalThreadBlockCount(kEntriesPerThreadBlock), 1U);
  EXPECT_EQ(ComputeRemovalThreadBlockCount(kEntriesPerThreadBlock + 1), 2U);
  EXPECT_EQ(ComputeRemovalThreadBlockCount(kListedCount), kRunCount);
  EXPECT_EQ(kEntriesPerThreadBlock, kThreadBlockSize);
}

TEST(ComputeRemovalSum, TwoParticles_AddsTheirAmountsInListOrder) {
  Material material;
  material.mass[0] = 2;
  material.mass[1] = 3;
  const RemoveParticlesCall call = material.BuildCall();
  const RemovalSum sum = ComputeRemovalSum(call, 0, 2);
  // The list entries 0 and 1 are the particles 0 and 1.
  EXPECT_EQ(sum.removed.mass, 5.0);
  EXPECT_EQ(sum.removed.rest_volume, 1.0);
  EXPECT_EQ(sum.removed.current_volume, 0.25 * 0.5 * 2);
  EXPECT_EQ(sum.removed.momentum.x, 5.0);
  EXPECT_EQ(sum.removed.momentum.y, 10.0);
  EXPECT_EQ(sum.removed.momentum.z, 15.0);
  EXPECT_EQ(sum.first_marked_position, kNoMarkedPosition);
}

TEST(ComputeRemovalSum, MarkedParticles_ReportTheFirstPositionAmongThoseAdded) {
  Material material;
  material.removal_marks[5] = 255;  // The list entry 4 is the particle 5.
  material.removal_marks[8] = 1;  // The list entry 6 is the particle 8.
  const RemoveParticlesCall call = material.BuildCall();
  EXPECT_EQ(ComputeRemovalSum(call, 0, 4).first_marked_position, kNoMarkedPosition);
  EXPECT_EQ(ComputeRemovalSum(call, 0, 5).first_marked_position, 4U);
  EXPECT_EQ(ComputeRemovalSum(call, 5, 10).first_marked_position, 6U);
  EXPECT_EQ(ComputeRemovalSum(call, 0, 10).first_marked_position, 4U);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ComputeRemovalThreadBlockSum, EveryThreadInEveryOrder_GivesTheSameSums) {
  Material material;
  // The list entries 300 and 520 are in runs 1 and 2 (entries 256 to 511 and 512 to 599); run 0 has none.
  material.removal_marks[material.listed_indexes[520]] = 2;
  material.removal_marks[material.listed_indexes[300]] = 1;
  const RemoveParticlesCall call = material.BuildCall();
  const std::array<double, kRunCount> entry_counts = {256, 256, 88};
  const std::array<std::uint64_t, kRunCount> first_marked = {kNoMarkedPosition, 300, 520};
  for (const grid::ReplayLaunch launch : BuildReplayLaunches()) {
    std::vector<RemovalSum> run_sums(kRunCount);
    grid::ApplyEveryThreadOfLaunch(kRunCount, launch, [&](std::size_t run) {
      run_sums[run] = ComputeRemovalThreadBlockSum(call, run);
      return true;
    });
    for (std::size_t run = 0; run < kRunCount; ++run) {
      EXPECT_EQ(run_sums[run].removed.mass, entry_counts[run]) << run;
      EXPECT_EQ(run_sums[run].removed.rest_volume, entry_counts[run] * 0.5) << run;
      EXPECT_EQ(run_sums[run].removed.current_volume, entry_counts[run] * 0.125) << run;
      EXPECT_EQ(run_sums[run].removed.momentum.x, entry_counts[run] * 1) << run;
      EXPECT_EQ(run_sums[run].removed.momentum.y, entry_counts[run] * 2) << run;
      EXPECT_EQ(run_sums[run].removed.momentum.z, entry_counts[run] * 3) << run;
      EXPECT_EQ(run_sums[run].first_marked_position, first_marked[run]) << run;
    }
  }
}

TEST(ApplyRemovalMarkAt, EveryThreadInEveryOrder_MarksTheListedParticlesOnly) {
  for (const grid::ReplayLaunch launch : BuildReplayLaunches()) {
    Material material;
    const RemoveParticlesCall call = material.BuildCall();
    grid::ApplyEveryThreadOfLaunch(kListedCount, launch, [&](std::size_t position) {
      ApplyRemovalMarkAt(call, position);
      return true;
    });
    std::size_t marked_count = 0;
    for (std::size_t particle = 0; particle < kParticleCount; ++particle) {
      // The particle k + k / 3 is listed when it is a number that is not 3 j + 3 for any j: 3, 7, 11, ... are skipped.
      const bool is_listed = particle < 800 && particle % 4 != 3;
      EXPECT_EQ(material.removal_marks[particle], is_listed ? kMark : 0) << particle;
      marked_count += material.removal_marks[particle] != 0 ? 1 : 0;
    }
    EXPECT_EQ(marked_count, kListedCount);
  }
}

}  // namespace
}  // namespace fluidity::particles
