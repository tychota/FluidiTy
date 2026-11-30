#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <numeric>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/base/tree_sum.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/cell_block_range.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/thread_replay.h"
#include "fluidity/particles/adjust_particle_count.h"
#include "fluidity/particles/adjust_particle_count_steps.h"
#include "fluidity/particles/group_particles_by_block.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/particles_snapshot.h"
#include "fluidity/particles/particles_storage.h"
#include "fluidity/particles/particles_try.h"
#include "fluidity/particles/testing/count_rule_cases.h"
#include "fluidity/particles/testing/particles_support.h"
#include "fluidity/particles/testing/snapshot_support.h"

// The count rule runs the per-item steps of particles/adjust_particle_count_steps.h as launches: on the GPU one thread
// for each item, on the CPU a loop over the items. This test runs the same steps on the CPU for every thread of every
// launch, in launch order and in reverse and with one thread for several items, in the order the launches run (count,
// sum, ids, energies, write), and compares each pass of every case of particles/testing/count_rule_cases.h with the
// passes of AdjustParticleCount: the result of every pass and the committed snapshot after it, byte for byte, the two
// energies included. The cases hold the 17-pass cascade, a cell whose particles span two thread blocks, a drawn cloud
// with snow, flags off, a chunk the `gap` turns down, a mixture, two plate sides, a particle limit just met and the
// three-level cascade, so every branch of the steps runs. A step that read what another thread of its launch writes,
// or a place that depended on the order of the threads, would show. The sums stand in for ComputeExclusivePrefixSum:
// plain exclusive sums of integers, which give the same places.

namespace fluidity::particles {
namespace {

constexpr std::size_t kSeveralItemsPerThread = 7;
constexpr std::uint32_t kSmallRangeBlocks = 3;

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
        .descendant_total = ComputeDescendantTotal(replayed.tally),
        .merged_total = replayed.tally.merged_chunk_count,
        .block_id_offsets = nullptr,
        .id_stride = static_cast<std::uint32_t>(materials.size()),
        .material_rank = static_cast<std::uint32_t>(pass_index),
        .first_id = first_id,
        .first_item = state.materials[replayed.material_index].waiting_count,
    };
    all_new_particle_total += ComputeDescendantTotal(replayed.tally) + replayed.tally.merged_chunk_count;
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
    material_state.waiting_count += ComputeDescendantTotal(replayed.tally) + replayed.tally.merged_chunk_count;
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

// A try of the case's materials on the CPU, with the case's first commit done on step 0's grid.
std::expected<TestParticles, ParticlesFailure>
BuildCommittedCase(const grid::StaggeredGrid& first_grid, const CountCase& count_case) {
  std::vector<MaterialParticlesSettings> materials;
  materials.reserve(count_case.materials.size());
  for (const CountCaseMaterial& material : count_case.materials) {
    materials.push_back(material.settings);
  }
  std::expected<TestParticles, ParticlesFailure> built =
      BuildTestParticles(materials, count_case.max_added_per_try, kTestGridCellBlocks);
  if (!built.has_value()) {
    return built;
  }
  if (const std::expected<void, ParticlesFailure> committed =
          ApplyFirstCommit(built->particles, first_grid, count_case);
      !committed.has_value()) {
    return std::unexpected(committed.error());
  }
  return built;
}

// What a run of passes gave: the result of each pass, and the committed snapshot after it.
struct PassHistory {
  std::vector<AdjustParticleCountResult> results;
  std::vector<ParticlesSnapshot> snapshots;
};

// Runs the passes of `count_case` with the count rule of `mode`, the grid cut into ranges of at most `max_blocks`
// blocks (0: one range), as ApplyCommittedCountPass does: BuildTry, GroupParticlesByBlock, the pass over each range,
// GroupParticlesByBlock, CommitTry.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
PassHistory BuildPassHistory(const CountCase& count_case, std::uint32_t max_blocks, const PassMode& mode) {
  PassHistory record;
  std::expected<CaseGrids, grid::GridFailure> case_grids = BuildCaseGrids(count_case, RunOn::kCpu);
  EXPECT_TRUE(case_grids.has_value());
  if (!case_grids.has_value()) {
    return record;
  }
  std::expected<TestParticles, ParticlesFailure> built = BuildCommittedCase(case_grids->grids[0].grid, count_case);
  EXPECT_TRUE(built.has_value());
  if (!built.has_value()) {
    return record;
  }
  for (int pass = 1; pass <= ComputePassCount(count_case); ++pass) {
    const grid::StaggeredGrid& grid = FindGridOfPass(*case_grids, count_case, pass);
    const std::uint32_t blocks_per_range = max_blocks == 0 ? grid.counts().cell_blocks : max_blocks;
    std::expected<std::vector<grid::CellBlockRange>, grid::GridFailure> ranges =
        grid::BuildRanges(grid, blocks_per_range);
    EXPECT_TRUE(ranges.has_value());
    std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(built->particles);
    EXPECT_TRUE(particles_try.has_value());
    if (!ranges.has_value() || !particles_try.has_value()) {
      return record;
    }
    EXPECT_TRUE(GroupParticlesByBlock(*particles_try, grid).has_value());
    AdjustParticleCountResult total;
    for (const grid::CellBlockRange range : *ranges) {
      const std::expected<AdjustParticleCountResult, ParticlesFailure> call = mode.is_replay
          ? ApplyReplayedCountPass(*particles_try, grid, range, mode)
          : AdjustParticleCount(*particles_try, grid, range);
      EXPECT_TRUE(call.has_value()) << count_case.name << ", pass " << pass;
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

// Checks that `actual` has the passes of `expected`: every count, both energies and every snapshot to the bit. The two
// runs are on one processor with the same ranges, so even the energies are the same bits.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
void CheckSameHistory(const PassHistory& expected, const PassHistory& actual, const std::string& label) {
  ASSERT_EQ(actual.results.size(), expected.results.size()) << label;
  ASSERT_EQ(actual.snapshots.size(), expected.snapshots.size()) << label;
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
    EXPECT_EQ(
        std::bit_cast<std::uint64_t>(got.kinetic_energy_lost),
        std::bit_cast<std::uint64_t>(want.kinetic_energy_lost)
    ) << where;
    EXPECT_EQ(
        std::bit_cast<std::uint64_t>(got.kinetic_energy_change),
        std::bit_cast<std::uint64_t>(want.kinetic_energy_change)
    ) << where;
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

// After pass 1 of the case "flags off and on": the 64 descendants of the parent (mass 8 / 64) of the liquid, whose
// kCarriesFittedChange flag is cleared, all have the parent's velocity {1, 2, 3}, since its matrix is read as zero;
// those of the gas markers, whose flag is on, differ from it.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
void CheckFlagsOffBranchRan(const ParticlesSnapshot& after_pass_one) {
  constexpr double kDescendantMass = 8.0 / 64.0;
  const std::array<std::size_t, 2> materials = {0, 1};
  for (const std::size_t material_index : materials) {
    const ParticlesSnapshot::Material& material = after_pass_one.materials[material_index];
    std::size_t descendant_count = 0;
    std::size_t descendants_with_the_parent_velocity = 0;
    for (std::size_t index = 0; index < material.particle_count; ++index) {
      if (material.mass[index] != kDescendantMass) {
        continue;
      }
      ++descendant_count;
      const Vec3 velocity = material.velocity_for_next_step[index];
      descendants_with_the_parent_velocity += velocity.x == 1.0 && velocity.y == 2.0 && velocity.z == 3.0 ? 1 : 0;
    }
    EXPECT_EQ(descendant_count, 64U) << material_index;
    if (material_index == 0) {
      EXPECT_EQ(descendants_with_the_parent_velocity, 64U);
      for (const std::uint8_t flags : material.flags) {
        EXPECT_EQ(flags & kCarriesFittedChange, 0);
      }
    } else {
      EXPECT_LT(descendants_with_the_parent_velocity, 64U);
    }
  }
}

// After pass 1 of the case "two plate sides": the cell of the close particles gave two merged particles of mass 8, one
// of side A with the velocity of its class, zero, and one of side B with {0.5, 0, -0.25}; the descendants of the parent
// keep side A.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
void CheckPlateSidesBranchRan(const ParticlesSnapshot& after_pass_one) {
  const ParticlesSnapshot::Material& material = after_pass_one.materials[0];
  std::size_t merged_of_side_a = 0;
  std::size_t merged_of_side_b = 0;
  for (std::size_t index = 0; index < material.particle_count; ++index) {
    if (material.mass[index] != 8.0) {
      continue;
    }
    const Vec3 velocity = material.velocity_for_next_step[index];
    if (material.plate_side[index].side == contact::SolidSide::kAlongNormal) {
      ++merged_of_side_a;
      EXPECT_NEAR(velocity.x, 0.0, 1e-12);
      EXPECT_NEAR(velocity.y, 0.0, 1e-12);
      EXPECT_NEAR(velocity.z, 0.0, 1e-12);
    } else {
      ++merged_of_side_b;
      EXPECT_NEAR(velocity.x, 0.5, 1e-12);
      EXPECT_NEAR(velocity.y, 0.0, 1e-12);
      EXPECT_NEAR(velocity.z, -0.25, 1e-12);
    }
  }
  EXPECT_EQ(merged_of_side_a, 1U);
  EXPECT_EQ(merged_of_side_b, 1U);
}

// Says what the CPU's passes of a case must show, so that the case does run the branch it was made for: the numbers
// are worked by hand from the particles of the case.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
void CheckTheCaseRunsItsBranch(const CountCase& count_case, const PassHistory& expected) {
  const std::vector<AdjustParticleCountResult>& results = expected.results;
  ASSERT_EQ(results.size(), static_cast<std::size_t>(ComputePassCount(count_case))) << count_case.name;
  const std::size_t material_count = count_case.materials.size();
  if (count_case.name.starts_with("cascade")) {
    // The surface parent splits into 64 and the eight close merge in pass 1; the three merge in pass 16.
    EXPECT_EQ(results[0].split_count, material_count);
    EXPECT_EQ(results[0].merged_group_count, material_count);
    EXPECT_EQ(results[15].merged_group_count, material_count);
  } else if (count_case.name == "crowd") {
    EXPECT_EQ(results[0].merged_group_count, 2U);
    EXPECT_EQ(results[0].waiting_particle_count, 4U);
    EXPECT_EQ(results[0].mismatched_particle_count, 20U);
  } else if (count_case.name == "flags off and on") {
    // One parent and one chunk of eight in each of the two materials, with and without the flag.
    EXPECT_EQ(results[0].split_count, 2U);
    EXPECT_EQ(results[0].merged_group_count, 2U);
    EXPECT_GT(results[0].kinetic_energy_lost, 0.0);
    CheckFlagsOffBranchRan(expected.snapshots[0]);
  } else if (count_case.name == "chunk too spread to merge") {
    for (const AdjustParticleCountResult& result : results) {
      EXPECT_EQ(result.skipped_too_spread_count, 1U);
    }
    EXPECT_EQ(results[0].merged_group_count, 1U);
    EXPECT_EQ(results[1].merged_group_count, 0U);
  } else if (count_case.name == "mixture of three liquids") {
    EXPECT_EQ(results[0].split_count, 1U);
    EXPECT_EQ(results[0].merged_group_count, 1U);
    EXPECT_EQ(results[15].merged_group_count, 1U);
  } else if (count_case.name == "two plate sides") {
    // The cell of the close particles holds two classes of eight; the three waiting ones are a third class.
    EXPECT_EQ(results[0].split_count, 1U);
    EXPECT_EQ(results[0].merged_group_count, 2U);
    EXPECT_EQ(results[0].waiting_particle_count, 3U);
    EXPECT_EQ(results[15].merged_group_count, 1U);
    CheckPlateSidesBranchRan(expected.snapshots[0]);
  } else if (count_case.name == "particle limit just met") {
    EXPECT_EQ(results[0].split_count, 1U);
    EXPECT_EQ(results[0].merged_group_count, 1U);
    // 12 particles, 9 replaced, 65 new: the 68 of the limit, which fits exactly.
    EXPECT_EQ(expected.snapshots[0].materials[0].particle_count, 68U);
  } else if (count_case.name == "three levels") {
    const std::array<std::size_t, 4> merged = {8, 1, 0, 0};
    const std::array<std::size_t, 4> split = {0, 0, 1, 8};
    for (std::size_t pass = 0; pass < results.size(); ++pass) {
      EXPECT_EQ(results[pass].merged_group_count, merged[pass]) << pass;
      EXPECT_EQ(results[pass].split_count, split[pass]) << pass;
    }
  }
}

// Every case, the grid in one range and in ranges of 3 blocks, replayed in every order.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(AdjustParticleCount, StepsInEveryThreadOrder_GiveTheBytesOfTheCpu) {
  for (const CountCase& count_case : BuildCountCases()) {
    for (const std::uint32_t max_blocks : {std::uint32_t{0}, kSmallRangeBlocks}) {
      const PassHistory expected = BuildPassHistory(count_case, max_blocks, {});
      CheckTheCaseRunsItsBranch(count_case, expected);
      for (const PassMode& mode : BuildReplayModes()) {
        CheckSameHistory(
            expected,
            BuildPassHistory(count_case, max_blocks, mode),
            count_case.name + ", " + BuildModeText(mode) + ", " + std::to_string(max_blocks) + " blocks a range"
        );
      }
    }
  }
}

}  // namespace
}  // namespace fluidity::particles
