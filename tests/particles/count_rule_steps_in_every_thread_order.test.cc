#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <numeric>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/mat3.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/tree_sum.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/cell_block_range.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/grid/testing/thread_replay.h"
#include "fluidity/particles/add_particles.h"
#include "fluidity/particles/adjust_particle_count.h"
#include "fluidity/particles/adjust_particle_count_steps.h"
#include "fluidity/particles/group_particles_by_block.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/particles_snapshot.h"
#include "fluidity/particles/particles_storage.h"
#include "fluidity/particles/particles_try.h"
#include "fluidity/particles/testing/particles_support.h"
#include "fluidity/particles/testing/snapshot_support.h"

// The GPU half of the count rule runs the per-item steps of particles/adjust_particle_count_steps.h as launches. This
// test runs the same steps on the CPU for every thread of every launch, in launch order and in reverse and with one
// thread for several items, in the order the GPU half runs the launches (count, sum, ids, energies, write), and
// compares each pass of the 17-pass case of the count rule, and a cell whose particles span two thread blocks, with the
// passes of AdjustParticleCount: the result of every pass and the committed snapshot after it, byte for byte. A step
// that read what another thread of its launch writes, or a place that depended on the order of the threads, would
// show. The sums stand in for ComputeExclusivePrefixSum: plain exclusive sums of integers, which give the same places.
// Energies are compared with design 6.6's float tolerance, |a - b| <= floor + 1e-13 max(|a|, |b|).

namespace fluidity::particles {
namespace {

constexpr grid::GridVersion kVersion{.value = 1};
constexpr std::size_t kRoom = 512;  // One surface split makes 64 descendants; the crowd below makes a few more.
constexpr int kPassCount = 17;
constexpr double kEnergyRelativeTolerance = 1e-13;
constexpr std::size_t kSeveralItemsPerThread = 7;
constexpr std::size_t kCrowdMatchingCount = 250;

using Grid = std::expected<grid::TestGrid, grid::GridFailure>;

// How a pass runs: the count rule of the library, or the steps replayed thread by thread.
struct PassMode {
  bool is_replay = false;
  grid::ReplayLaunch launch{};
};

// One launch of the steps, replayed over `item_count` items.
template <typename Step>
void ApplyReplayedLaunch(std::size_t item_count, const PassMode& mode, Step step) {
  grid::ApplyEveryThreadOfLaunch(item_count, mode.launch, [&step](std::size_t item) {
    step(item);
    return true;
  });
}

// What the replay keeps for one material between the launches.
struct ReplayMaterial {
  std::size_t material_index = 0;
  CountRuleInputs input{};
  CountRuleOutputs outputs{};
  CountRulePlaces places{};
  CountRuleStatus tally{};
  std::vector<std::uint32_t> particle_counts;
  std::vector<std::uint32_t> cell_counts;
  std::vector<std::uint32_t> particle_places;
  std::vector<std::uint32_t> cell_places;
};

// Turns the counts of one array into exclusive sums.
std::vector<std::uint32_t> BuildExclusiveSums(const std::vector<std::uint32_t>& counts) {
  std::vector<std::uint32_t> sums(counts.size());
  std::exclusive_scan(counts.begin(), counts.end(), sums.begin(), std::uint32_t{0});
  return sums;
}

// The count rule of one range for every split-and-merge material of `particles_try`, made of the steps of the GPU half
// in the order of its launches, each launch replayed on the CPU. It writes what AdjustParticleCount writes: the waiting
// list, the removal marks, the merge_wait_passes, the try's counts and next id and the adjusted bytes; it checks
// nothing, since the cases below are all valid.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): one function per launch would pass a dozen arrays each.
std::expected<AdjustParticleCountResult, ParticlesFailure> ApplyReplayedCountPass(
    ParticlesTry& particles_try,
    const grid::StaggeredGrid& grid,
    grid::CellBlockRange range,
    const PassMode& mode
) {
  ParticlesTryState& state = ParticlesTryAccess::State(particles_try);
  ParticlesStorage& storage = ToStorage(ParticlesTryAccess::Owner(particles_try));
  const grid::GridTables tables = grid.tables(RunOn::kCpu);
  const std::size_t block_count = range.block_count;
  const std::size_t cell_place_count = block_count * grid::kCellPlacesPerBlock;

  std::vector<ReplayMaterial> materials;
  for (std::size_t material = 0; material < state.materials.size(); ++material) {
    if (storage.materials[material].count_rule != CountRule::kMayBeSplitAndMerged) {
      continue;
    }
    const std::expected<ParticleFields, ParticlesFailure> fields = BuildFieldsToRead(particles_try, material, range);
    if (!fields.has_value()) {
      return std::unexpected(fields.error());
    }
    MaterialStorage& arrays = storage.arrays[material];
    ReplayMaterial replayed;
    replayed.material_index = material;
    replayed.input = {
        .fields = *fields,
        .removal_marks = arrays.removal_marks.data(),
        .tables = tables,
        .smallest_size_level = static_cast<int>(tables.frame.size_level_count) - 1,
        .max_merge_wait_passes = kMaxMergeWaitPasses,
    };
    WaitingList& waiting = arrays.waiting_list;
    replayed.outputs = {
        .waiting_id = waiting.id.data(),
        .waiting_position = waiting.position.data(),
        .waiting_velocity_for_next_step = waiting.velocity_for_next_step.data(),
        .waiting_fitted_velocity_change = waiting.fitted_velocity_change.data(),
        .waiting_mass = waiting.mass.data(),
        .waiting_rest_volume = waiting.rest_volume.data(),
        .waiting_volume_ratio = waiting.volume_ratio.data(),
        .waiting_flags = waiting.flags.data(),
        .waiting_size_level = waiting.size_level.data(),
        .waiting_merge_wait_passes = waiting.merge_wait_passes.data(),
        .waiting_ingredient_fractions = waiting.ingredient_fractions.data(),
        .waiting_springy_deformation = waiting.springy_deformation.data(),
        .waiting_permanent_volume_change = waiting.permanent_volume_change.data(),
        .waiting_plate_side = waiting.plate_side.data(),
        .removal_marks = arrays.removal_marks.data(),
        .merge_wait_passes_to_write = nullptr,
    };
    replayed.particle_counts.assign(fields->particle_count, 0);
    replayed.cell_counts.assign(cell_place_count, 0);
    materials.push_back(std::move(replayed));
  }

  // Counting launches.
  for (ReplayMaterial& replayed : materials) {
    ApplyReplayedLaunch(replayed.input.fields.particle_count, mode, [&replayed](std::size_t particle_rank) {
      ApplyStatusSum(
          replayed.tally,
          ComputeParticleCountAt(replayed.input, particle_rank, replayed.particle_counts.data())
      );
    });
    ApplyReplayedLaunch(cell_place_count, mode, [&replayed](std::size_t cell_rank) {
      ApplyStatusSum(replayed.tally, ComputeCellCountAt(replayed.input, cell_rank, replayed.cell_counts.data()));
    });
  }

  // The sums, the arrays to change and the ids.
  const std::uint64_t first_id = state.next_particle_id;
  std::uint64_t all_new_particle_total = 0;
  for (std::size_t pass_index = 0; pass_index < materials.size(); ++pass_index) {
    ReplayMaterial& replayed = materials[pass_index];
    replayed.particle_places = BuildExclusiveSums(replayed.particle_counts);
    replayed.cell_places = BuildExclusiveSums(replayed.cell_counts);
    replayed.places = {
        .particle_places = replayed.particle_places.data(),
        .cell_places = replayed.cell_places.data(),
        .descendant_total = replayed.tally.descendant_count,
        .merged_total = replayed.tally.merged_chunk_count,
        .block_id_offsets = nullptr,
        .id_stride = static_cast<std::uint32_t>(materials.size()),
        .material_rank = static_cast<std::uint32_t>(pass_index),
        .first_id = first_id,
        .first_item = state.materials[replayed.material_index].waiting_count,
    };
    all_new_particle_total += replayed.tally.descendant_count + replayed.tally.merged_chunk_count;
    if (replayed.tally.changed_wait_passes_count != 0) {
      const std::expected<ArrayToChange<std::uint8_t>, ParticlesFailure> change =
          BuildMergeWaitPassesToChange(particles_try, replayed.material_index, range);
      if (!change.has_value()) {
        return std::unexpected(change.error());
      }
      replayed.outputs.merge_wait_passes_to_write = change->write;
    }
  }
  std::vector<std::uint64_t> block_items(block_count * materials.size(), 0);
  for (ReplayMaterial& replayed : materials) {
    replayed.places.block_id_offsets = block_items.data();
    ApplyReplayedLaunch(block_count, mode, [&replayed, &block_items](std::size_t block) {
      block_items[(block * replayed.places.id_stride) + replayed.places.material_rank] =
          ComputeNewParticlesOfBlock(replayed.input, replayed.places, static_cast<std::uint32_t>(block));
    });
  }
  std::exclusive_scan(block_items.begin(), block_items.end(), block_items.begin(), std::uint64_t{0});

  // The energies, before the writes.
  std::vector<double> block_energy_changes(block_count, 0.0);
  std::vector<double> block_energy_losts(block_count, 0.0);
  for (const ReplayMaterial& replayed : materials) {
    // The partial of a block continues what the materials before this one made of it, so the blocks of one material
    // are replayed in any order but the materials in order.
    ApplyReplayedLaunch(block_count, mode, [&replayed, &block_energy_changes, &block_energy_losts](std::size_t block) {
      ApplyBlockEnergiesAt(
          replayed.input,
          static_cast<std::uint32_t>(block),
          block_energy_changes.data(),
          block_energy_losts.data()
      );
    });
  }

  // The writes, and the try's record.
  AdjustParticleCountResult result;
  for (const ReplayMaterial& replayed : materials) {
    ApplyReplayedLaunch(replayed.input.fields.particle_count, mode, [&replayed](std::size_t particle_rank) {
      ApplyParticleWriteAt(replayed.input, replayed.places, replayed.outputs, particle_rank);
    });
    ApplyReplayedLaunch(cell_place_count, mode, [&replayed](std::size_t cell_rank) {
      ApplyCellWriteAt(replayed.input, replayed.places, replayed.outputs, cell_rank);
    });
    MaterialTryState& material_state = state.materials[replayed.material_index];
    result.mismatched_particle_count += replayed.tally.mismatched_particle_count;
    result.split_count += replayed.tally.split_parent_count;
    result.merged_group_count += replayed.tally.merged_chunk_count;
    result.skipped_too_spread_count += replayed.tally.skipped_chunk_count;
    result.waiting_particle_count += replayed.tally.waiting_particle_count;
    result.lone_particle_count += replayed.tally.lone_particle_count;
    material_state.removal_mark_count += replayed.tally.split_parent_count + replayed.tally.merged_member_count;
    material_state.waiting_count += replayed.tally.descendant_count + replayed.tally.merged_chunk_count;
  }
  state.next_particle_id = first_id + all_new_particle_total;
  std::fill_n(state.is_block_adjusted.begin() + range.first_block, range.block_count, std::uint8_t{1});
  result.kinetic_energy_change = math::TreeSumOf(block_count, [&block_energy_changes](std::size_t block) {
    return block_energy_changes[block];
  });
  result.kinetic_energy_lost = math::TreeSumOf(block_count, [&block_energy_losts](std::size_t block) {
    return block_energy_losts[block];
  });
  return result;
}

// The particles of `particles` moved along x by `shift` metres.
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
    std::size_t material_count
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

// The surface-split parent (id 1, in a cell of the smallest size level of grid A), the three waiting (ids 2 to 4, in a
// cell of size level 0) and the eight close (ids 5 to 12, in another cell of size level 0).
std::vector<TestParticle> BuildCascadeCase() {
  std::vector<TestParticle> particles = BuildSplitParent();
  std::vector<TestParticle> waiting = BuildShifted(BuildEightClose(), 10.0);
  waiting.resize(3);
  particles.insert(particles.end(), waiting.begin(), waiting.end());
  const std::vector<TestParticle> close = BuildShifted(BuildEightClose(), 6.0);
  particles.insert(particles.end(), close.begin(), close.end());
  return particles;
}

// 250 particles of size level 0 in the big cell {0,0,0}, then 20 of size level 1 in the big cell {1,0,0} of the same
// block: grouped, the 20 are the particles 250 to 269 of the block, so the cell's run starts in the first thread block
// of 256 threads and ends in the second. Eight close particles twice (two chunks of eight, which merge) and four more
// (a chunk of four, which waits).
std::vector<TestParticle> BuildCrowdCase() {
  std::vector<TestParticle> particles;
  particles.reserve(kCrowdMatchingCount + 20);
  for (std::size_t index = 0; index < kCrowdMatchingCount; ++index) {
    particles.push_back({
        .position = {.x = 0.1 + (0.003 * static_cast<double>(index)), .y = 0.5, .z = 0.5},
        .size_level = ParticleSizeLevel{0},
        .mass = 1.0,
        .rest_volume = 1.0,
        .volume_ratio = 1,
        .velocity = {.x = 0.0, .y = 0.0, .z = 0.0},
        .fitted_velocity_change = Mat3{},
        .flags = kCarriesFittedChange,
    });
  }
  // The eight close of BuildEightClose stand at kPointP; this moves them to the centre of the big cell {1,0,0}.
  const std::vector<TestParticle> close = BuildEightClose();
  for (const std::size_t count : {std::size_t{8}, std::size_t{8}, std::size_t{4}}) {
    for (std::size_t index = 0; index < count; ++index) {
      TestParticle particle = close[index];
      particle.position = {
          .x = particle.position.x - kPointP.x + 1.5,
          .y = particle.position.y - kPointP.y + 0.5,
          .z = particle.position.z - kPointP.z + 0.5,
      };
      particle.velocity = {.x = 0.25 * static_cast<double>(index), .y = -0.5, .z = 0.125};
      particle.flags = kCarriesFittedChange;
      particles.push_back(particle);
    }
  }
  return particles;
}

// What a run of passes gave: the result of each pass, and the committed snapshot after it.
struct PassHistory {
  std::vector<AdjustParticleCountResult> results;
  std::vector<ParticlesSnapshot> snapshots;
};

// A run of passes: how many split-and-merge materials hold the particles and how many blocks a range holds at most.
struct PassRun {
  std::size_t material_count = 1;
  std::uint32_t max_blocks_per_range = 0;
  int pass_count = 0;
};

// Runs `run.pass_count` committed passes of the count rule on `grid`, as ApplyCommittedCountPass does, with the count
// rule of `mode`: BuildTry, GroupParticlesByBlock, the pass over each range, GroupParticlesByBlock, CommitTry.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
PassHistory BuildPassHistory(
    const grid::StaggeredGrid& grid,
    const std::vector<TestParticle>& particles,
    const PassRun& run,
    const PassMode& mode
) {
  PassHistory record;
  std::expected<TestParticles, ParticlesFailure> built = BuildCommittedLiquid(grid, particles, run.material_count);
  EXPECT_TRUE(built.has_value());
  if (!built.has_value()) {
    return record;
  }
  std::expected<std::vector<grid::CellBlockRange>, grid::GridFailure> ranges =
      grid::BuildRanges(grid, run.max_blocks_per_range);
  EXPECT_TRUE(ranges.has_value());
  if (!ranges.has_value()) {
    return record;
  }
  for (int pass = 1; pass <= run.pass_count; ++pass) {
    std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(built->particles);
    EXPECT_TRUE(particles_try.has_value());
    if (!particles_try.has_value()) {
      return record;
    }
    EXPECT_TRUE(GroupParticlesByBlock(*particles_try, grid).has_value());
    AdjustParticleCountResult total;
    for (const grid::CellBlockRange range : *ranges) {
      const std::expected<AdjustParticleCountResult, ParticlesFailure> call = mode.is_replay
          ? ApplyReplayedCountPass(*particles_try, grid, range, mode)
          : AdjustParticleCount(*particles_try, grid, range);
      EXPECT_TRUE(call.has_value()) << "pass " << pass;
      if (!call.has_value()) {
        return record;
      }
      ApplyCountPassResults(total, *call);
    }
    EXPECT_TRUE(GroupParticlesByBlock(*particles_try, grid).has_value());
    EXPECT_TRUE(CommitTry(built->particles, std::move(*particles_try), 0.5 + pass).has_value());
    record.results.push_back(total);
    std::expected<ParticlesSnapshot, ParticlesFailure> snapshot = ReadSnapshot(built->particles, SnapshotFields{});
    EXPECT_TRUE(snapshot.has_value());
    if (!snapshot.has_value()) {
      return record;
    }
    record.snapshots.push_back(std::move(*snapshot));
  }
  return record;
}

// Design 6.6: |a - b| <= floor + 1e-13 max(|a|, |b|), with the floor `largest_energy` times 1e-13.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
bool ComputeIsEnergyNear(double left, double right, double largest_energy) {
  const double energy_floor = kEnergyRelativeTolerance * largest_energy;
  return std::abs(left - right)
      <= energy_floor + (kEnergyRelativeTolerance * std::max(std::abs(left), std::abs(right)));
}

double FindLargestEnergy(const std::vector<AdjustParticleCountResult>& results) {
  double largest_energy = 0.0;
  for (const AdjustParticleCountResult& result : results) {
    largest_energy =
        std::max({largest_energy, std::abs(result.kinetic_energy_lost), std::abs(result.kinetic_energy_change)});
  }
  return largest_energy;
}

// Checks that `actual` has the passes of `expected`: every count and every snapshot to the bit, the energies within the
// tolerance.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
void CheckSameHistory(const PassHistory& expected, const PassHistory& actual, const std::string& label) {
  ASSERT_EQ(actual.results.size(), expected.results.size()) << label;
  ASSERT_EQ(actual.snapshots.size(), expected.snapshots.size()) << label;
  const double largest_energy = FindLargestEnergy(expected.results);
  for (std::size_t pass = 0; pass < expected.results.size(); ++pass) {
    const AdjustParticleCountResult& want = expected.results[pass];
    const AdjustParticleCountResult& got = actual.results[pass];
    const std::string where = label + ", pass " + std::to_string(pass + 1);
    EXPECT_EQ(got.split_count, want.split_count) << where;
    EXPECT_EQ(got.merged_group_count, want.merged_group_count) << where;
    EXPECT_EQ(got.skipped_too_spread_count, want.skipped_too_spread_count) << where;
    EXPECT_EQ(got.mismatched_particle_count, want.mismatched_particle_count) << where;
    EXPECT_EQ(got.waiting_particle_count, want.waiting_particle_count) << where;
    EXPECT_EQ(got.lone_particle_count, want.lone_particle_count) << where;
    EXPECT_TRUE(ComputeIsEnergyNear(got.kinetic_energy_lost, want.kinetic_energy_lost, largest_energy)) << where;
    EXPECT_TRUE(ComputeIsEnergyNear(got.kinetic_energy_change, want.kinetic_energy_change, largest_energy)) << where;
    EXPECT_EQ(FindFirstSnapshotDifference(expected.snapshots[pass], actual.snapshots[pass]), std::string{}) << where;
  }
}

// The launches replayed forward, in reverse, and with seven items for each thread, in both orders.
std::vector<PassMode> BuildReplayModes() {
  std::vector<PassMode> modes;
  for (const grid::LaunchOrder order : grid::kLaunchOrders) {
    modes.push_back({.is_replay = true, .launch = {.order = order, .thread_count = 0}});
    modes.push_back({.is_replay = true, .launch = {.order = order, .thread_count = kSeveralItemsPerThread}});
  }
  return modes;
}

std::string BuildModeText(const PassMode& mode) {
  const std::string order = mode.launch.order == grid::LaunchOrder::kForward ? "forward" : "reverse";
  return order + ", " + (mode.launch.thread_count == 0 ? "one item per thread" : "seven items per thread");
}

// The 17 passes of the cascade case: the surface parent splits into 64 and the eight close merge in pass 1, the three
// merge in pass 16. One and two split-and-merge materials (the ids alternate block by block with two), the grid in one
// range and in ranges of 3 blocks.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(AdjustParticleCount, StepsInEveryThreadOrder_GiveTheSeventeenPassesBytes) {
  const Grid built_grid = BuildCascadeGrid(0, kVersion, RunOn::kCpu);
  ASSERT_TRUE(built_grid.has_value());
  const grid::StaggeredGrid& grid = built_grid->grid;
  const std::uint32_t block_count = grid.counts().cell_blocks;
  const std::vector<TestParticle> particles = BuildCascadeCase();
  for (const std::size_t material_count : {std::size_t{1}, std::size_t{2}}) {
    for (const std::uint32_t max_blocks : {block_count, std::uint32_t{3}}) {
      const PassRun run = {
          .material_count = material_count,
          .max_blocks_per_range = max_blocks,
          .pass_count = kPassCount,
      };
      const PassHistory expected = BuildPassHistory(grid, particles, run, {});
      ASSERT_EQ(expected.results.size(), static_cast<std::size_t>(kPassCount));
      EXPECT_EQ(expected.results[0].split_count, material_count);
      EXPECT_EQ(expected.results[15].merged_group_count, material_count);
      for (const PassMode& mode : BuildReplayModes()) {
        CheckSameHistory(
            expected,
            BuildPassHistory(grid, particles, run, mode),
            BuildModeText(mode) + ", " + std::to_string(material_count) + " materials, " + std::to_string(max_blocks)
                + " blocks a range"
        );
      }
    }
  }
}

// A cell whose run of 20 particles crosses the first thread block's last item (particle 256): two chunks of eight merge
// and a chunk of four waits, whichever thread makes which item.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(AdjustParticleCount, CellAcrossTwoThreadBlocks_StepsGiveTheChunksOfTheCpu) {
  const Grid built_grid = BuildBigCellsGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built_grid.has_value());
  const grid::StaggeredGrid& grid = built_grid->grid;
  const std::vector<TestParticle> particles = BuildCrowdCase();
  const PassRun run = {.material_count = 1, .max_blocks_per_range = grid.counts().cell_blocks, .pass_count = 2};
  const PassHistory expected = BuildPassHistory(grid, particles, run, {});
  ASSERT_EQ(expected.results.size(), 2U);
  EXPECT_EQ(expected.results[0].merged_group_count, 2U);
  EXPECT_EQ(expected.results[0].waiting_particle_count, 4U);
  EXPECT_EQ(expected.results[0].mismatched_particle_count, 20U);
  for (const PassMode& mode : BuildReplayModes()) {
    CheckSameHistory(expected, BuildPassHistory(grid, particles, run, mode), BuildModeText(mode));
  }
}

}  // namespace
}  // namespace fluidity::particles
