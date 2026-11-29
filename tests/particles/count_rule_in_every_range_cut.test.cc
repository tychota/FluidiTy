#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/mat3.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/cell_block_range.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/particles/add_particles.h"
#include "fluidity/particles/adjust_particle_count.h"
#include "fluidity/particles/group_particles_by_block.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/particles_snapshot.h"
#include "fluidity/particles/particles_try.h"
#include "fluidity/particles/testing/particles_support.h"
#include "fluidity/particles/testing/snapshot_support.h"

// Cascade grid A has 144 blocks, so building it takes longer than the 50 ms of a unit test in a debug build: the cases
// of the count rule on the cascade grids are functional tests for that reason.
//
// The count rule gives the same answer for every cut of the blocks into ranges: the chunks are fixed by the grouping,
// the ids go block by block and inside a block material by material (so they hold for several split-and-merge
// materials too), and a call over a range only adds its blocks' places to the ones before it. The arrays, ids and
// counts are compared by bytes. The energies are compared with design 6.6's float tolerance,
// |a - b| <= floor + 1e-13 max(|a|, |b|), with the floor of a case the largest energy of the case times 1e-13: each
// call tree-sums its own blocks and the caller adds the calls, so the bits of a sum may differ across cuts when more
// than two blocks of a pass have a non-zero partial.

namespace fluidity::particles {
namespace {

constexpr grid::GridVersion kVersion{.value = 1};
constexpr grid::GridVersion kSecondVersion{.value = 2};
constexpr grid::GridVersion kThirdVersion{.value = 3};
constexpr std::size_t kRoom = 128;  // One surface split makes 64 descendants, and a merge makes one more.
constexpr int kPassCount = 17;
constexpr double kAmountTolerance = 1e-13;

using Grid = std::expected<grid::TestGrid, grid::GridFailure>;

// The relative part of design 6.6's float tolerance for an energy that two cuts sum in another order.
constexpr double kEnergyRelativeTolerance = 1e-13;

// Design 6.6: |a - b| <= floor + 1e-13 max(|a|, |b|). The floor of a case is `largest_energy`, the largest absolute
// energy any pass of the case reports, times 1e-13.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
bool ComputeIsEnergyNear(double left, double right, double largest_energy) {
  const double energy_floor = kEnergyRelativeTolerance * largest_energy;
  return std::abs(left - right)
      <= energy_floor + (kEnergyRelativeTolerance * std::max(std::abs(left), std::abs(right)));
}

// The largest absolute energy, lost or changed, that any pass of `results` reports.
double FindLargestEnergy(const std::vector<AdjustParticleCountResult>& results) {
  double largest_energy = 0.0;
  for (const AdjustParticleCountResult& result : results) {
    largest_energy =
        std::max({largest_energy, std::abs(result.kinetic_energy_lost), std::abs(result.kinetic_energy_change)});
  }
  return largest_energy;
}

// Says whether two results are equal in every count and, within the tolerance of the sums, in both energies.
bool ComputeIsSameResult(
    const AdjustParticleCountResult& left,
    const AdjustParticleCountResult& right,
    double largest_energy
) {
  return left.split_count == right.split_count && left.merged_group_count == right.merged_group_count
      && left.skipped_too_spread_count == right.skipped_too_spread_count
      && left.mismatched_particle_count == right.mismatched_particle_count
      && left.waiting_particle_count == right.waiting_particle_count
      && left.lone_particle_count == right.lone_particle_count
      && ComputeIsEnergyNear(left.kinetic_energy_lost, right.kinetic_energy_lost, largest_energy)
      && ComputeIsEnergyNear(left.kinetic_energy_change, right.kinetic_energy_change, largest_energy);
}

// The particles of the eight close and the three waiting moved along x by `shift` metres.
std::vector<TestParticle> BuildShifted(std::vector<TestParticle> particles, double shift) {
  for (TestParticle& particle : particles) {
    particle.position.x += shift;
  }
  return particles;
}

// A liquid on the CPU with room for the cases below, with `particles` added, grouped on `grid` and committed. With
// `material_count` 2 a second split-and-merge material (the gas markers) holds the same particles.
std::expected<TestParticles, ParticlesFailure> BuildCommittedLiquid(
    const grid::StaggeredGrid& grid,
    const std::vector<TestParticle>& particles,
    std::size_t material_count = 1
) {
  const std::array<MaterialParticlesSettings, 6> six_materials = BuildSixMaterials();
  std::vector<MaterialParticlesSettings> materials = {six_materials[0]};
  if (material_count == 2) {
    materials.push_back(six_materials[4]);
  }
  for (MaterialParticlesSettings& material : materials) {
    material.max_particle_count = 1024;
  }
  std::expected<TestParticles, ParticlesFailure> built = BuildTestParticles(materials, kRoom, kTestGridCellBlocks);
  if (!built.has_value()) {
    return built;
  }
  std::expected<ParticlesTry, ParticlesFailure> first = BuildTry(built->particles);
  if (!first.has_value()) {
    return std::unexpected(first.error());
  }
  const NewParticlesArrays arrays = BuildNewParticlesArrays(particles);
  for (std::size_t material = 0; material < material_count; ++material) {
    if (const auto added = AddParticles(*first, material, arrays.ToNewParticles(), AddReason::kFromSource);
        !added.has_value()) {
      return std::unexpected(added.error());
    }
  }
  if (const auto grouped = GroupParticlesByBlock(*first, grid); !grouped.has_value()) {
    return std::unexpected(grouped.error());
  }
  if (const auto committed = CommitTry(built->particles, std::move(*first), 0.5); !committed.has_value()) {
    return std::unexpected(committed.error());
  }
  return built;
}

// The surface-split parent (id 1, at P, in a cell of the smallest size level of grid A), the three waiting (ids 2 to 4,
// the first three of the eight close at x = 13.5, in a cell of size level 0) and the eight close (ids 5 to 12, at x =
// 9.5, in another cell of size level 0), added in this order.
std::vector<TestParticle> BuildCascadeCase() {
  std::vector<TestParticle> particles = BuildSplitParent();
  std::vector<TestParticle> waiting = BuildShifted(BuildEightClose(), 10.0);
  waiting.resize(3);
  particles.insert(particles.end(), waiting.begin(), waiting.end());
  const std::vector<TestParticle> close = BuildShifted(BuildEightClose(), 6.0);
  particles.insert(particles.end(), close.begin(), close.end());
  return particles;
}

// The ranges of at most `max_blocks_per_range` blocks of `grid`.
std::vector<grid::CellBlockRange> BuildCut(const grid::StaggeredGrid& grid, std::uint32_t max_blocks_per_range) {
  std::expected<std::vector<grid::CellBlockRange>, grid::GridFailure> ranges =
      grid::BuildRanges(grid, max_blocks_per_range);
  EXPECT_TRUE(ranges.has_value());
  return ranges.has_value() ? std::move(*ranges) : std::vector<grid::CellBlockRange>{};
}

// What one run of passes gave: the result of each pass, and the committed snapshot after it.
struct PassHistory {
  std::vector<AdjustParticleCountResult> results;
  std::vector<ParticlesSnapshot> snapshots;
  std::vector<std::uint64_t> final_words;  // Every value of every particle after the last pass.
  std::vector<std::uint64_t> final_group_begin;
  std::vector<std::uint32_t> final_cell_begin;
};

// A run of passes: how many blocks a range holds at most, how many passes, and how many split-and-merge materials.
struct PassRun {
  std::uint32_t max_blocks_per_range = 0;
  int pass_count = 0;
  std::size_t material_count = 1;
};

// Runs the passes of `run` on the cascade case on grid A, each with one call per range of at most
// `run.max_blocks_per_range` blocks.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
PassHistory BuildPassHistory(const grid::StaggeredGrid& grid, const PassRun& run) {
  PassHistory record;
  const int pass_count = run.pass_count;
  std::expected<TestParticles, ParticlesFailure> built =
      BuildCommittedLiquid(grid, BuildCascadeCase(), run.material_count);
  EXPECT_TRUE(built.has_value());
  if (!built.has_value()) {
    return record;
  }
  Particles& particles = built->particles;
  const std::vector<grid::CellBlockRange> ranges = BuildCut(grid, run.max_blocks_per_range);
  for (int pass = 1; pass <= pass_count; ++pass) {
    const std::expected<AdjustParticleCountResult, ParticlesFailure> result =
        ApplyCommittedCountPass(particles, grid, ranges, pass);
    EXPECT_TRUE(result.has_value()) << "pass " << pass;
    if (!result.has_value()) {
      return record;
    }
    record.results.push_back(*result);
    std::expected<ParticlesSnapshot, ParticlesFailure> snapshot = ReadSnapshot(particles, SnapshotFields{});
    EXPECT_TRUE(snapshot.has_value());
    if (!snapshot.has_value()) {
      return record;
    }
    record.snapshots.push_back(std::move(*snapshot));
  }
  for (std::size_t material = 0; material < run.material_count; ++material) {
    const std::expected<ParticleFields, ParticlesFailure> fields =
        BuildFieldsToRead(particles, material, grid.all_blocks());
    EXPECT_TRUE(fields.has_value());
    if (!fields.has_value()) {
      continue;
    }
    const std::vector<std::uint64_t> words = ToFieldWords(*fields);
    record.final_words.insert(record.final_words.end(), words.begin(), words.end());
    record.final_group_begin.insert(
        record.final_group_begin.end(),
        fields->group_begin,
        fields->group_begin + fields->cell_blocks.block_count + 1
    );
    const std::size_t cell_place_count =
        static_cast<std::size_t>(fields->cell_blocks.block_count) * grid::kCellPlacesPerBlock;
    record.final_cell_begin
        .insert(record.final_cell_begin.end(), fields->cell_begin, fields->cell_begin + cell_place_count);
  }
  return record;
}

// Checks that `actual` has the passes of `expected` to the bit.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
void CheckSameHistory(const PassHistory& expected, const PassHistory& actual, std::uint32_t max_blocks_per_range) {
  ASSERT_EQ(actual.results.size(), expected.results.size());
  ASSERT_EQ(actual.snapshots.size(), expected.snapshots.size());
  const double largest_energy = FindLargestEnergy(expected.results);
  for (std::size_t pass = 0; pass < expected.results.size(); ++pass) {
    EXPECT_TRUE(ComputeIsSameResult(actual.results[pass], expected.results[pass], largest_energy))
        << "pass " << (pass + 1) << ", " << max_blocks_per_range << " blocks a range";
    EXPECT_EQ(FindFirstSnapshotDifference(expected.snapshots[pass], actual.snapshots[pass]), std::string{})
        << "pass " << (pass + 1) << ", " << max_blocks_per_range << " blocks a range";
  }
  EXPECT_EQ(actual.final_words, expected.final_words);
  EXPECT_EQ(actual.final_group_begin, expected.final_group_begin);
  EXPECT_EQ(actual.final_cell_begin, expected.final_cell_begin);
}

// The first pass splits the parent (64 descendants), merges the eight close and leaves the three waiting; passes 2 to
// 15 change nothing but the waiting count; pass 16 merges the three; pass 17 finds nothing to do. Every count is that
// of one material times `material_count`.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
void CheckCascadeCaseResults(const PassHistory& record, std::size_t material_count) {
  ASSERT_EQ(record.results.size(), static_cast<std::size_t>(kPassCount));
  const AdjustParticleCountResult& first = record.results[0];
  EXPECT_EQ(first.split_count, material_count);
  EXPECT_EQ(first.merged_group_count, material_count);
  EXPECT_EQ(first.waiting_particle_count, 3 * material_count);
  EXPECT_EQ(first.mismatched_particle_count, 12 * material_count);
  for (std::size_t pass = 1; pass < 15; ++pass) {
    EXPECT_EQ(record.results[pass].waiting_particle_count, 3 * material_count) << "pass " << (pass + 1);
    EXPECT_EQ(record.results[pass].merged_group_count, 0U) << "pass " << (pass + 1);
    EXPECT_EQ(record.results[pass].split_count, 0U) << "pass " << (pass + 1);
  }
  EXPECT_EQ(record.results[15].merged_group_count, material_count);
  EXPECT_EQ(record.results[15].waiting_particle_count, 0U);
  EXPECT_EQ(record.results[16].mismatched_particle_count, 0U);
  EXPECT_EQ(record.results[16].merged_group_count, 0U);
}

// One pass, one and two split-and-merge materials: the whole grid in one range, then in ranges of 1 block and of 3.
// With two materials the ids of the liquid and of the gas markers alternate block by block, whatever the cut.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(AdjustParticleCount, AnyRangeCut_SameBytes) {
  const Grid built_grid = BuildCascadeGrid(0, kVersion, RunOn::kCpu);
  ASSERT_TRUE(built_grid.has_value());
  const grid::StaggeredGrid& grid = built_grid->grid;
  const std::uint32_t block_count = grid.counts().cell_blocks;
  for (const std::size_t material_count : {std::size_t{1}, std::size_t{2}}) {
    const PassHistory whole = BuildPassHistory(
        grid,
        {.max_blocks_per_range = block_count, .pass_count = 1, .material_count = material_count}
    );
    ASSERT_EQ(whole.results.size(), 1U);
    EXPECT_EQ(whole.results[0].split_count, material_count);
    EXPECT_EQ(whole.results[0].merged_group_count, material_count);
    EXPECT_EQ(whole.results[0].waiting_particle_count, 3 * material_count);
    // The parent's 64 descendants, the merged particle and the three waiting, which stay: 68 particles of a material.
    EXPECT_EQ(whole.final_words.size(), material_count * 68U * 25U);
    CheckSameHistory(
        whole,
        BuildPassHistory(grid, {.max_blocks_per_range = 1, .pass_count = 1, .material_count = material_count}),
        1
    );
    CheckSameHistory(
        whole,
        BuildPassHistory(grid, {.max_blocks_per_range = 3, .pass_count = 1, .material_count = material_count}),
        3
    );
  }
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(AdjustParticleCount, AnyBatchCut_SameBytes) {
  const Grid built_grid = BuildCascadeGrid(0, kVersion, RunOn::kCpu);
  ASSERT_TRUE(built_grid.has_value());
  const grid::StaggeredGrid& grid = built_grid->grid;
  const std::uint32_t block_count = grid.counts().cell_blocks;
  for (const std::size_t material_count : {std::size_t{1}, std::size_t{2}}) {
    const PassHistory whole = BuildPassHistory(
        grid,
        {.max_blocks_per_range = block_count, .pass_count = kPassCount, .material_count = material_count}
    );
    CheckCascadeCaseResults(whole, material_count);
    CheckSameHistory(
        whole,
        BuildPassHistory(grid, {.max_blocks_per_range = 1, .pass_count = kPassCount, .material_count = material_count}),
        1
    );
    CheckSameHistory(
        whole,
        BuildPassHistory(grid, {.max_blocks_per_range = 3, .pass_count = kPassCount, .material_count = material_count}),
        3
    );
  }
}

// The amounts of the committed liquid over all blocks of `grid`.
ParticleAmounts ReadAmounts(const Particles& particles, const grid::StaggeredGrid& grid) {
  const std::expected<ParticleFields, ParticlesFailure> fields = BuildFieldsToRead(particles, 0, grid.all_blocks());
  EXPECT_TRUE(fields.has_value());
  if (!fields.has_value()) {
    return {};
  }
  const std::expected<ParticleAmounts, ParticlesFailure> amounts = ComputeAmounts(*fields);
  EXPECT_TRUE(amounts.has_value());
  return amounts.has_value() ? *amounts : ParticleAmounts{};
}

// Checks that two amounts are equal up to rounding, relative to the mass of the case.
void CheckSameAmounts(const ParticleAmounts& actual, const ParticleAmounts& expected, double mass_scale) {
  EXPECT_NEAR(actual.mass, expected.mass, kAmountTolerance * mass_scale);
  EXPECT_NEAR(actual.rest_volume, expected.rest_volume, kAmountTolerance * mass_scale);
  EXPECT_NEAR(actual.current_volume, expected.current_volume, kAmountTolerance * mass_scale);
  EXPECT_NEAR(actual.momentum.x, expected.momentum.x, kAmountTolerance * mass_scale * 3);
  EXPECT_NEAR(actual.momentum.y, expected.momentum.y, kAmountTolerance * mass_scale * 3);
  EXPECT_NEAR(actual.momentum.z, expected.momentum.z, kAmountTolerance * mass_scale * 3);
}

// 64 particles of size level 2 at the centres of the size-level-2 cells of the big cell {3,3,3}: mass and rest volume
// 1/64, velocity {1,2,3}, fitted velocity change zero.
std::vector<TestParticle> BuildLevelTwoCloud() {
  std::vector<TestParticle> particles;
  for (int cell_z = 0; cell_z < 4; ++cell_z) {
    for (int cell_y = 0; cell_y < 4; ++cell_y) {
      for (int cell_x = 0; cell_x < 4; ++cell_x) {
        particles.push_back({
            .position =
                {
                    .x = 3.0 + (0.25 * cell_x) + 0.125,
                    .y = 3.0 + (0.25 * cell_y) + 0.125,
                    .z = 3.0 + (0.25 * cell_z) + 0.125,
                },
            .size_level = ParticleSizeLevel{2},
            .mass = 1.0 / 64.0,
            .rest_volume = 1.0 / 64.0,
            .volume_ratio = 1,
            .velocity = {.x = 1, .y = 2, .z = 3},
            .fitted_velocity_change = Mat3{},
            .flags = kCarriesFittedChange,
        });
      }
    }
  }
  return particles;
}

// The count rule keeps the amounts across the three size levels: the cells of a region merge from A to B to C and
// split again, one size level per pass, and the particles merge and split with them.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(AdjustParticleCount, ThreeLevelCascade_KeepsAmounts) {
  const Grid grid_a = BuildCascadeGrid(0, kVersion, RunOn::kCpu);
  const Grid grid_b = BuildCascadeGrid(1, kSecondVersion, RunOn::kCpu);
  const Grid grid_c = BuildCascadeGrid(2, kThirdVersion, RunOn::kCpu);
  ASSERT_TRUE(grid_a.has_value());
  ASSERT_TRUE(grid_b.has_value());
  ASSERT_TRUE(grid_c.has_value());
  std::expected<TestParticles, ParticlesFailure> built = BuildCommittedLiquid(grid_a->grid, BuildLevelTwoCloud());
  ASSERT_TRUE(built.has_value());
  Particles& particles = built->particles;
  const ParticleAmounts amounts = ReadAmounts(particles, grid_a->grid);
  EXPECT_NEAR(amounts.mass, 1.0, 1e-15);

  struct Step {
    const grid::StaggeredGrid* grid;
    std::size_t split_count;
    std::size_t merged_group_count;
    std::size_t particle_count;
  };
  // A to B, B to C, then C to B, B to A.
  const std::array<Step, 4> steps = {
      Step{.grid = &grid_b->grid, .split_count = 0, .merged_group_count = 8, .particle_count = 8},
      Step{.grid = &grid_c->grid, .split_count = 0, .merged_group_count = 1, .particle_count = 1},
      Step{.grid = &grid_b->grid, .split_count = 1, .merged_group_count = 0, .particle_count = 8},
      Step{.grid = &grid_a->grid, .split_count = 8, .merged_group_count = 0, .particle_count = 64},
  };
  double time = 1.0;
  for (const Step& step : steps) {
    const std::array<grid::CellBlockRange, 1> all_blocks = {step.grid->all_blocks()};
    const std::expected<AdjustParticleCountResult, ParticlesFailure> result =
        ApplyCommittedCountPass(particles, *step.grid, all_blocks, time);
    ASSERT_TRUE(result.has_value()) << "step " << time;
    EXPECT_EQ(result->split_count, step.split_count) << "step " << time;
    EXPECT_EQ(result->merged_group_count, step.merged_group_count) << "step " << time;
    EXPECT_EQ(result->skipped_too_spread_count, 0U) << "step " << time;
    EXPECT_EQ(result->waiting_particle_count, 0U) << "step " << time;
    EXPECT_NEAR(result->kinetic_energy_lost, 0.0, 1e-15) << "step " << time;
    EXPECT_NEAR(result->kinetic_energy_change, 0.0, 1e-15) << "step " << time;
    const std::expected<ParticleFields, ParticlesFailure> fields =
        BuildFieldsToRead(particles, 0, step.grid->all_blocks());
    ASSERT_TRUE(fields.has_value());
    EXPECT_EQ(fields->particle_count, step.particle_count) << "step " << time;
    CheckSameAmounts(ReadAmounts(particles, *step.grid), amounts, 1.0);
    if (step.particle_count == 1) {
      // The merged particle: one particle of size level 0 at the centre of the big cell, with the mass of the 64.
      EXPECT_EQ(fields->size_level[0], ParticleSizeLevel{0});
      EXPECT_NEAR(fields->position[0].x, 3.5, 1e-14);
      EXPECT_NEAR(fields->position[0].y, 3.5, 1e-14);
      EXPECT_NEAR(fields->position[0].z, 3.5, 1e-14);
      EXPECT_NEAR(fields->mass[0], 1.0, 1e-15);
    }
    if (step.particle_count == 64) {
      for (std::size_t index = 0; index < 64; ++index) {
        EXPECT_EQ(fields->size_level[index], ParticleSizeLevel{2});
      }
    }
    time += 1.0;
  }
}

}  // namespace
}  // namespace fluidity::particles
