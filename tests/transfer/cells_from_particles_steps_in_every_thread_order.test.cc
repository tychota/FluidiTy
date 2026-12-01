// Functional test: the per-item steps of ComputeCellsFromParticles, run as the GPU runs them, give what the CPU stage
// gives.
//
// The GPU half of ComputeCellsFromParticles is a thin loop over two functions (transfer/cells_from_particles_steps.h):
// the check of one particle and the sums of one cell place, each writing only its own entries, and the first failure is
// the smallest failure key. This test replays that loop on the CPU, thread by thread, in launch order and in reverse,
// with the GPU's own number of threads and with fewer threads that each take several items. Between the passes it stops
// at the first failure, as the GPU half does. It compares what the replay writes and the failure it finds with what
// ComputeCellsFromParticles gives on the CPU for the same scene: every field of the cells of the range as field words,
// and the failure as field words. It runs every scene of the stage on the whole grid and on each half of its blocks, so
// a particle that fails outside the range of a half is not reported by either.
//
// After a failed pass the replay also runs the write launch that reads the failure (ApplyCheckFailureIfKeyMatches and
// ApplyCellFailureIfKeyMatches) and takes the failure from the one thread that holds the smallest key. The replay
// builds its own call, and the indexing is the shared ApplyCellSumsAt that the CPU stage also runs, so a GPU half that
// drops or wrongly indexes its own copy of a list does not show here; only the GPU test checks that copy.
//
// Which wrong GPU half each test rejects: a thread that writes an entry of another cell gives other field words in one
// of the orders; a cell that adds to the output instead of writing it, or a cell with no particle that is left
// unwritten, keeps the 1e300 that every output place holds before the replay; a failure that is the first to finish
// instead of the smallest key gives another failure in the reverse order; a pass 1 that reads a particle outside the
// range gives a failure where the CPU gives none for a half range; a write launch that matches the wrong key gives no
// failure, another one, or two writers.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <string>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/thread_replay.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles_try.h"
#include "fluidity/transfer/cells_from_particles.h"
#include "fluidity/transfer/cells_from_particles_steps.h"
#include "fluidity/transfer/material_set.h"
#include "fluidity/transfer/particles_to_grid_steps.h"
#include "fluidity/transfer/testing/transfer_scenes.h"
#include "fluidity/transfer/transfer_error.h"
#include "fluidity/transfer/transfer_status_record.h"

namespace fluidity::transfer {
namespace {

// The CPU memory the replay's call points at: the arrays of the counted particles and the offsets.
struct ReplayLists {
  std::vector<particles::ParticleFields> fields;
  std::vector<std::uint32_t> counted_material_index;
  std::vector<std::uint64_t> material_offset;
  std::uint64_t range_particle_count = 0;
};

// Reads the arrays of the counted materials of `scene` and numbers their particles of `blocks`, as the stage does in
// step 1.
std::optional<ReplayLists> BuildReplayLists(const CellsFromParticlesScene& scene, grid::CellBlockRange blocks) {
  const std::size_t material_count = scene.scene.scene_particles.particles_try.material_count();
  ReplayLists lists;
  lists.fields.resize(material_count);
  lists.material_offset.resize(material_count);
  for (std::size_t material = 0; material < material_count; ++material) {
    lists.material_offset[material] = lists.range_particle_count;
    if (scene.scene.material_is_counted[material] == 0) {
      continue;
    }
    const auto fields = particles::BuildFieldsToRead(
        scene.scene.scene_particles.particles_try,
        material,
        scene.scene.test_grid->grid.all_blocks()
    );
    if (!fields.has_value()) {
      return std::nullopt;
    }
    lists.fields[material] = *fields;
    lists.counted_material_index.push_back(static_cast<std::uint32_t>(material));
    const RangeParticles range = FindRangeParticles(*fields, blocks);
    lists.range_particle_count += range.end - range.begin;
  }
  return lists;
}

// The call of the steps on the CPU for the whole of `scene`'s arrays, over the blocks `blocks`.
CellsFromParticlesCall
BuildReplayCall(CellsFromParticlesScene& scene, ReplayLists& lists, grid::CellBlockRange blocks) {
  CellsFromParticles& output = scene.scene.scene_arrays.cells_from_particles;
  return {
      .tables = scene.scene.test_grid->grid.tables(RunOn::kCpu),
      .blocks = blocks,
      .fields = lists.fields.data(),
      .counted_count = static_cast<std::uint32_t>(lists.counted_material_index.size()),
      .counted_material_index = lists.counted_material_index.data(),
      .material_offset = lists.material_offset.data(),
      .first_ingredient_of_material = scene.first_ingredient_of_material.data(),
      .ingredient_count = scene.ingredient_count,
      .range_particle_count = lists.range_particle_count,
      .outputs = {
          .mass = output.mass.data(),
          .rest_volume = output.rest_volume.data(),
          .current_volume = output.current_volume.data(),
          .ingredient_volume = output.ingredient_volume.data(),
      },
  };
}

// Reads the failure of the pass `pass` with the smallest key `first.key` as the GPU half does: one launch over the
// items of the pass, in which the thread that holds the key writes its failure to a buffer of one entry. A key of an id
// that does not fit is kInternalFault with no launch. Exactly one thread must write; a key that no thread holds leaves
// kInternalFault, as the GPU half does.
TransferFailure ReadFailureInReplay(
    const CellsFromParticlesCall& call,
    grid::ReplayLaunch launch,
    std::uint32_t pass,
    const FirstFailure& first
) {
  if (first.key == kInternalFaultFailureKey) {
    return ToReportedFailure(first);
  }
  TransferFailure failure_in_buffer = {.error = TransferError::kInternalFault};
  std::size_t writer_count = 0;
  const std::size_t place_count = std::size_t{call.blocks.block_count} * grid::kCellPlacesPerBlock;
  const std::size_t item_count = pass == kPassCellSums ? place_count : call.range_particle_count;
  grid::ApplyEveryThreadOfLaunch(item_count, launch, [&](std::size_t item) {
    const TransferFailure failure = pass == kPassCellSums ? ApplyCellFailureIfKeyMatches(call, item, first.key)
                                                          : ApplyCheckFailureIfKeyMatches(call, item, first.key);
    if (failure.error != TransferError::kNone) {
      failure_in_buffer = failure;
      ++writer_count;
    }
    return true;
  });
  EXPECT_EQ(writer_count, 1U) << "pass " << pass;
  return failure_in_buffer;
}

// Runs the two passes of the GPU half over every thread of `launch`, each pass after the one before it, and stops after
// a pass that failed. Each thread offers a failure to the first failure by its key, as the GPU functions do. Returns
// the failure, or nothing when both passes passed.
std::optional<TransferFailure> ApplyPassesInReplay(const CellsFromParticlesCall& call, grid::ReplayLaunch launch) {
  FirstFailure first_check_failure;
  grid::ApplyEveryThreadOfLaunch(call.range_particle_count, launch, [&](std::size_t counted_index) {
    const TransferFailure failure = CheckRangeParticleAt(call, counted_index);
    if (failure.error != TransferError::kNone) {
      ApplyFailureOffer(first_check_failure, kPassCheckInput, failure.particle_id, failure);
    }
    return true;
  });
  if (first_check_failure.key != kNoFailureKey) {
    return ReadFailureInReplay(call, launch, kPassCheckInput, first_check_failure);
  }
  FirstFailure first_cell_failure;
  const std::size_t place_count = std::size_t{call.blocks.block_count} * grid::kCellPlacesPerBlock;
  grid::ApplyEveryThreadOfLaunch(place_count, launch, [&](std::size_t cell_in_range) {
    const TransferFailure failure = ApplyCellSumsAt(call, cell_in_range);
    if (failure.error != TransferError::kNone) {
      ApplyFailureOffer(first_cell_failure, kPassCellSums, failure.particle_id, failure);
    }
    return true;
  });
  if (first_cell_failure.key != kNoFailureKey) {
    return ReadFailureInReplay(call, launch, kPassCellSums, first_cell_failure);
  }
  return std::nullopt;
}

// The blocks each test runs a scene over: the whole grid, then its first and its second half.
std::vector<grid::CellBlockRange> BuildRanges(const grid::StaggeredGrid& staggered_grid) {
  const std::uint32_t block_count = staggered_grid.all_blocks().block_count;
  const std::uint32_t half = block_count / 2;
  return {
      {.first_block = 0, .block_count = block_count},
      {.first_block = 0, .block_count = half},
      {.first_block = half, .block_count = block_count - half},
  };
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(CellsFromParticlesSteps, EveryThreadBlockAndThread_SameFieldsAsCpu) {
  const std::vector<ParticlesToGridCase> cases = BuildCellsFromParticlesCases();
  ASSERT_GE(cases.size(), 7U);
  std::size_t failing_scene_count = 0;
  for (const ParticlesToGridCase& scene_case : cases) {
    auto reference_scene = BuildCellsFromParticlesScene(RunOn::kCpu, scene_case);
    ASSERT_TRUE(reference_scene.has_value()) << scene_case.name;
    for (const grid::CellBlockRange range : BuildRanges(reference_scene->scene.test_grid->grid)) {
      // What the CPU stage gives, on a scene of its own.
      auto cpu_scene = BuildCellsFromParticlesScene(RunOn::kCpu, scene_case);
      ASSERT_TRUE(cpu_scene.has_value()) << scene_case.name;
      WriteLargeValuesToCells(*cpu_scene);
      const auto cpu_result = ApplyCellsFromParticlesToScene(*cpu_scene, range);
      if (!cpu_result.has_value()) {
        ++failing_scene_count;
      }
      const std::string label =
          scene_case.name + " blocks " + std::to_string(range.first_block) + "+" + std::to_string(range.block_count);

      for (const grid::LaunchOrder order : grid::kLaunchOrders) {
        for (const std::size_t thread_count : {std::size_t{0}, std::size_t{5}}) {
          // A fresh scene for each replay, filled with 1e300, so a cell that no thread wrote keeps 1e300 and differs.
          auto replay_scene = BuildCellsFromParticlesScene(RunOn::kCpu, scene_case);
          ASSERT_TRUE(replay_scene.has_value()) << label;
          WriteLargeValuesToCells(*replay_scene);
          auto lists = BuildReplayLists(*replay_scene, range);
          ASSERT_TRUE(lists.has_value()) << label;
          const CellsFromParticlesCall call = BuildReplayCall(*replay_scene, *lists, range);
          const std::optional<TransferFailure> failure =
              ApplyPassesInReplay(call, {.order = order, .thread_count = thread_count});

          const std::string replay_label =
              label + (order == grid::LaunchOrder::kForward ? " forward " : " reverse ") + std::to_string(thread_count);
          if (!cpu_result.has_value()) {
            ASSERT_TRUE(failure.has_value()) << replay_label;
            EXPECT_EQ(ToFieldWords(*failure), ToFieldWords(cpu_result.error())) << replay_label;
            continue;
          }
          ASSERT_FALSE(failure.has_value()) << replay_label;
          // The key, the version and the try of the output are the stage's to set when the passes succeed, not the
          // steps'. They are set here as the stage sets them, so the field words compare the cells.
          CellsFromParticles& replay_output = replay_scene->scene.scene_arrays.cells_from_particles;
          const CellsFromParticles& cpu_output = cpu_scene->scene.scene_arrays.cells_from_particles;
          replay_output.material_set = cpu_output.material_set;
          replay_output.grid_version = cpu_output.grid_version;
          replay_output.step_try = cpu_output.step_try;
          const std::vector<std::uint64_t> expected_words =
              ToFieldWords(cpu_scene->scene.grid_on_cpu(), range, cpu_output);
          const std::vector<std::uint64_t> replay_words =
              ToFieldWords(replay_scene->scene.grid_on_cpu(), range, replay_output);
          EXPECT_GT(expected_words.size(), 1U) << replay_label;
          EXPECT_EQ(replay_words, expected_words) << replay_label;
        }
      }
    }
  }
  // The failing scene fails on the whole grid and on the halves that hold a bad particle.
  EXPECT_GE(failing_scene_count, 1U);
}

TEST(CellsFromParticlesSteps, FailureKeys_OrderByPassThenId) {
  EXPECT_EQ(kPassCheckInput, 1U);
  EXPECT_EQ(kPassCellSums, 2U);
  EXPECT_LT(ToTransferFailureKey(kPassCheckInput, 900), ToTransferFailureKey(kPassCellSums, 5));
  EXPECT_LT(ToTransferFailureKey(kPassCellSums, 5), ToTransferFailureKey(kPassCellSums, 6));
  EXPECT_LT(ToTransferFailureKey(kPassCellSums, kFailureKeyPlaceLimit - 1), kInternalFaultFailureKey);
}

TEST(CellsFromParticlesSteps, IdAtOrAbove2To56_IsInternalFault) {
  EXPECT_EQ(ToTransferFailureKey(kPassCellSums, kFailureKeyPlaceLimit), kInternalFaultFailureKey);
  FirstFailure first;
  const TransferFailure fault = {.error = TransferError::kInternalFault, .particle_id = kFailureKeyPlaceLimit};
  ApplyFailureOffer(first, kPassCellSums, fault.particle_id, fault);
  ASSERT_EQ(first.key, kInternalFaultFailureKey);
  EXPECT_EQ(ToReportedFailure(first).error, TransferError::kInternalFault);
}

}  // namespace
}  // namespace fluidity::transfer
