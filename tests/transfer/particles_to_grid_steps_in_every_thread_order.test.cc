// Functional test: the per-item steps of ParticlesToGrid, run as the GPU runs them, give what the CPU stage gives.
//
// The GPU half of ParticlesToGrid is a thin loop over three functions (transfer/particles_to_grid_steps.h): the check
// of one particle, the sums of one particle and the sums of one face place, each writing only its own entries, and the
// first failure is the smallest failure key. This test replays that loop on the CPU, thread by thread, in launch order
// and in reverse, with the GPU's own number of threads and with fewer threads that each take several items. Between the
// passes it stops at the first failure, as the GPU half does. It compares what the replay writes and the failure it
// finds with what ParticlesToGrid gives on the CPU for the same scene: every field of the faces of the range as field
// words, the counts, and the failure as field words. It runs every scene of the stage on the whole grid and on each
// half of its blocks, so a particle that fails outside the range of a half is not reported by either.
//
// After a failed pass the replay also runs the write launch that reads the failure (ApplyParticleFailureIfKeyMatches
// and ApplyFaceFailureIfKeyMatches), and takes the failure from the one thread that holds the smallest key. The scene
// of the internal force is replayed with its list of force matrices, and its force sums must not depend on the order
// of the threads. The replay builds its own call, and the indexing is the shared ApplyParticleSumsAt that the CPU stage
// also runs, so a GPU half that drops or wrongly indexes its own copy of the list does not show here; only the GPU test
// checks that copy.
//
// Which wrong GPU half each test rejects: a thread that writes an entry of another item, or a pass that depends on the
// order of the threads, gives other field words in one of the orders; a failure that is the first to finish instead of
// the smallest key gives another failure in the reverse order; a pass 2 that reports a border particle gives a failure
// where the CPU gives none for a half range; a key that does not put an earlier pass first gives the failure of pass 2
// where pass 1 failed; a write launch that matches the wrong key or the wrong pass gives no failure, another one, or
// two writers.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <string>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/nearby_face_weights.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/thread_replay.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles_try.h"
#include "fluidity/transfer/face_value_types.h"
#include "fluidity/transfer/grid_from_particles.h"
#include "fluidity/transfer/particles_to_grid.h"
#include "fluidity/transfer/particles_to_grid_steps.h"
#include "fluidity/transfer/testing/transfer_scenes.h"
#include "fluidity/transfer/transfer_arrays.h"
#include "fluidity/transfer/transfer_buffers.h"
#include "fluidity/transfer/transfer_error.h"
#include "fluidity/transfer/transfer_status_record.h"

namespace fluidity::transfer {
namespace {

// The CPU memory the replay's call points at: the arrays of the counted particles, the offsets and the sums.
struct ReplayLists {
  std::vector<particles::ParticleFields> fields;
  std::vector<std::uint32_t> counted_material_index;
  std::vector<std::uint64_t> material_offset;
  std::vector<grid::NearbyFaceSums> particle_sums;
  std::uint64_t particle_count = 0;
};

// Reads the arrays of the counted materials of `scene` and numbers their particles, as the stage does in step 1.
std::optional<ReplayLists> BuildReplayLists(const ParticlesToGridScene& scene) {
  const std::size_t material_count = scene.scene_particles.particles_try.material_count();
  ReplayLists lists;
  lists.fields.resize(material_count);
  lists.material_offset.resize(material_count);
  for (std::size_t material = 0; material < material_count; ++material) {
    lists.material_offset[material] = lists.particle_count;
    if (scene.material_is_counted[material] == 0) {
      continue;
    }
    const auto fields =
        particles::BuildFieldsToRead(scene.scene_particles.particles_try, material, scene.test_grid->grid.all_blocks());
    if (!fields.has_value()) {
      return std::nullopt;
    }
    lists.fields[material] = *fields;
    lists.counted_material_index.push_back(static_cast<std::uint32_t>(material));
    lists.particle_count += fields->particle_count;
  }
  lists.particle_sums.resize(lists.particle_count * kNearbyFaceSumsPerParticle);
  return lists;
}

// The call of the steps on the CPU for the whole of `scene`'s arrays, over the blocks `blocks`.
ParticlesToGridCall BuildReplayCall(ParticlesToGridScene& scene, ReplayLists& lists, grid::CellBlockRange blocks) {
  GridFromParticles& output = scene.scene_arrays.grid_from_particles;
  return {
      .tables = scene.test_grid->grid.tables(RunOn::kCpu),
      .blocks = blocks,
      .face_sums =
          {
              .fields = lists.fields.data(),
              .counted_count = static_cast<std::uint32_t>(lists.counted_material_index.size()),
              .counted_material_index = lists.counted_material_index.data(),
              .particle_sums = lists.particle_sums.data(),
              .material_offset = lists.material_offset.data(),
              .solids = ToSolidsAtFacesOnProcessor(scene.scene_arrays.solids_at_start),
              .internal_force_per_area =
                  scene.internal_force_per_area.empty() ? nullptr : scene.internal_force_per_area.data(),
              .min_weight_sum_at_face = scene.settings.min_weight_sum_at_face,
          },
      .particle_sums_to_write = lists.particle_sums.data(),
      .counted_particle_count = lists.particle_count,
      .outputs = {
          .mass = output.mass.data(),
          .momentum = output.momentum.data(),
          .force = output.force.data(),
          .weight_sum = output.weight_sum.data(),
          .velocity = output.velocity.data(),
          .value_kind = output.value_kind.data(),
          .sides_reaching = output.sides_reaching.data(),
      },
  };
}

// The outcome of a replay: the failure or the counts.
struct ReplayResult {
  std::optional<TransferFailure> failure;
  ParticlesToGridResult result = {.face_count_from_particles = 0, .face_count_too_few_particles = 0};
};

// Reads the failure of the pass `pass` with the smallest key `first.key` as the GPU half does: one launch over the
// items of the pass, in which the thread that holds the key writes its failure to a buffer of one entry. A key of an id
// or a face that does not fit is kInternalFault with no launch. Exactly one thread must write; a key that no thread
// holds leaves kInternalFault, as the GPU half does.
TransferFailure ReadFailureInReplay(
    const ParticlesToGridCall& call,
    grid::ReplayLaunch launch,
    std::uint32_t pass,
    const FirstFailure& first
) {
  if (first.key == kInternalFaultFailureKey) {
    return ToReportedFailure(first);
  }
  TransferFailure failure_in_buffer = {.error = TransferError::kInternalFault};
  std::size_t writer_count = 0;
  const std::size_t place_count = std::size_t{call.blocks.block_count} * grid::kFacePlacesPerBlock;
  const std::size_t item_count = pass == kPassFaceSums ? place_count : call.counted_particle_count;
  grid::ApplyEveryThreadOfLaunch(item_count, launch, [&](std::size_t item) {
    const TransferFailure failure = pass == kPassFaceSums
        ? ApplyFaceFailureIfKeyMatches(call, item, first.key)
        : ApplyParticleFailureIfKeyMatches(call, pass, item, first.key);
    if (failure.error != TransferError::kNone) {
      failure_in_buffer = failure;
      ++writer_count;
    }
    return true;
  });
  EXPECT_EQ(writer_count, 1U) << "pass " << pass;
  return failure_in_buffer;
}

// Runs the three passes of the GPU half over every thread of `launch`, each pass after the one before it, and stops
// after a pass that failed. Each thread offers a failure to the first failure by its key, and a successful face to the
// counts, as the GPU functions do.
ReplayResult ApplyPassesInReplay(const ParticlesToGridCall& call, grid::ReplayLaunch launch) {
  FirstFailure first_check_failure;
  grid::ApplyEveryThreadOfLaunch(call.counted_particle_count, launch, [&](std::size_t counted_index) {
    const TransferFailure failure = CheckParticleAt(call, counted_index);
    if (failure.error != TransferError::kNone) {
      ApplyFailureOffer(first_check_failure, kPassCheckInput, failure.particle_id, failure);
    }
    return true;
  });
  if (first_check_failure.key != kNoFailureKey) {
    return {.failure = ReadFailureInReplay(call, launch, kPassCheckInput, first_check_failure)};
  }
  FirstFailure first_sums_failure;
  grid::ApplyEveryThreadOfLaunch(call.counted_particle_count, launch, [&](std::size_t counted_index) {
    const TransferFailure failure = ApplyParticleSumsAt(call, counted_index);
    if (failure.error != TransferError::kNone) {
      ApplyFailureOffer(first_sums_failure, kPassParticleSums, failure.particle_id, failure);
    }
    return true;
  });
  if (first_sums_failure.key != kNoFailureKey) {
    return {.failure = ReadFailureInReplay(call, launch, kPassParticleSums, first_sums_failure)};
  }
  ReplayResult outcome;
  FirstFailure first_face_failure;
  const std::size_t place_count = std::size_t{call.blocks.block_count} * grid::kFacePlacesPerBlock;
  grid::ApplyEveryThreadOfLaunch(place_count, launch, [&](std::size_t place_in_range) {
    FaceValueKind kind = FaceValueKind::kNoValue;
    const TransferFailure failure = ApplyFaceSumsAt(call, place_in_range, &kind);
    if (failure.error != TransferError::kNone) {
      ApplyFailureOffer(first_face_failure, kPassFaceSums, failure.face.value, failure);
      return true;
    }
    outcome.result.face_count_from_particles += kind == FaceValueKind::kFromParticles ? 1 : 0;
    outcome.result.face_count_too_few_particles += kind == FaceValueKind::kTooFewParticles ? 1 : 0;
    return true;
  });
  if (first_face_failure.key != kNoFailureKey) {
    return {.failure = ReadFailureInReplay(call, launch, kPassFaceSums, first_face_failure)};
  }
  return outcome;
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
TEST(ParticlesToGridSteps, EveryThreadBlockAndThread_SameFieldsAsCpu) {
  const std::vector<ParticlesToGridCase> cases = BuildParticlesToGridCases();
  ASSERT_GE(cases.size(), 9U);
  std::size_t failing_case_count = 0;
  for (const ParticlesToGridCase& scene_case : cases) {
    auto reference_scene = BuildParticlesToGridScene(RunOn::kCpu, scene_case);
    ASSERT_TRUE(reference_scene.has_value()) << scene_case.name;
    for (const grid::CellBlockRange range : BuildRanges(reference_scene->test_grid->grid)) {
      // What the CPU stage gives, on a scene of its own.
      auto cpu_scene = BuildParticlesToGridScene(RunOn::kCpu, scene_case);
      ASSERT_TRUE(cpu_scene.has_value()) << scene_case.name;
      const auto cpu_result = ApplyParticlesToGridToScene(*cpu_scene, range);
      if (!cpu_result.has_value()) {
        ++failing_case_count;
      }
      const std::string label =
          scene_case.name + " blocks " + std::to_string(range.first_block) + "+" + std::to_string(range.block_count);

      for (const grid::LaunchOrder order : grid::kLaunchOrders) {
        for (const std::size_t thread_count : {std::size_t{0}, std::size_t{5}}) {
          // A fresh scene for each replay, so a face that no thread wrote cannot keep an older value.
          auto replay_scene = BuildParticlesToGridScene(RunOn::kCpu, scene_case);
          ASSERT_TRUE(replay_scene.has_value()) << label;
          auto lists = BuildReplayLists(*replay_scene);
          ASSERT_TRUE(lists.has_value()) << label;
          const ParticlesToGridCall call = BuildReplayCall(*replay_scene, *lists, range);
          const ReplayResult outcome = ApplyPassesInReplay(call, {.order = order, .thread_count = thread_count});

          const std::string replay_label =
              label + (order == grid::LaunchOrder::kForward ? " forward " : " reverse ") + std::to_string(thread_count);
          if (!cpu_result.has_value()) {
            ASSERT_TRUE(outcome.failure.has_value()) << replay_label;
            EXPECT_EQ(ToFieldWords(*outcome.failure), ToFieldWords(cpu_result.error())) << replay_label;
            continue;
          }
          ASSERT_FALSE(outcome.failure.has_value()) << replay_label;
          EXPECT_EQ(ToFieldWords(outcome.result), ToFieldWords(*cpu_result)) << replay_label;
          // The key, the version and the try of the output are the stage's to set when the passes succeed, not the
          // steps'. They are set here as the stage sets them, so the field words compare the faces.
          GridFromParticles& replay_output = replay_scene->scene_arrays.grid_from_particles;
          replay_output.material_set = cpu_scene->scene_arrays.grid_from_particles.material_set;
          replay_output.grid_version = cpu_scene->scene_arrays.grid_from_particles.grid_version;
          replay_output.step_try = cpu_scene->scene_arrays.grid_from_particles.step_try;
          const std::vector<std::uint64_t> expected_words =
              ToFieldWords(cpu_scene->grid_on_cpu(), range, cpu_scene->scene_arrays.grid_from_particles);
          const std::vector<std::uint64_t> replay_words =
              ToFieldWords(replay_scene->grid_on_cpu(), range, replay_scene->scene_arrays.grid_from_particles);
          EXPECT_GT(expected_words.size(), 1U) << replay_label;
          EXPECT_EQ(replay_words, expected_words) << replay_label;
        }
      }
    }
  }
  // The failing scenes fail on the whole grid, and one of them may succeed on a half that holds neither bad particle.
  EXPECT_GE(failing_case_count, 3U);
}

// Guards the replay above against a scene whose forces are all 0, which a dropped force list would also give.
TEST(ParticlesToGridSteps, InternalForceScene_GivesFacesWithForce) {
  const std::vector<ParticlesToGridCase> cases = BuildParticlesToGridCases();
  const auto found = std::ranges::find_if(cases, [](const ParticlesToGridCase& scene_case) {
    return scene_case.has_internal_force;
  });
  ASSERT_NE(found, cases.end());
  auto scene = BuildParticlesToGridScene(RunOn::kCpu, *found);
  ASSERT_TRUE(scene.has_value());
  ASSERT_EQ(scene->internal_force_per_area.size(), found->kinds.size());
  const auto result = ApplyParticlesToGridToScene(*scene, scene->grid_on_cpu().all_blocks());
  ASSERT_TRUE(result.has_value());
  const GridFromParticles& output = scene->scene_arrays.grid_from_particles;
  std::vector<double> force(std::size_t{output.force.block_count()} * grid::kFacePlacesPerBlock);
  ASSERT_TRUE(grid::ReadValues(output.force, force).has_value());
  const auto is_nonzero = [](double value) {
    return value != 0.0;
  };
  EXPECT_GT(std::ranges::count_if(force, is_nonzero), 100);
}

TEST(ParticlesToGridSteps, FailureKeys_OrderByPassThenId) {
  EXPECT_LT(ToTransferFailureKey(kPassCheckInput, 900), ToTransferFailureKey(kPassParticleSums, 5));
  EXPECT_LT(ToTransferFailureKey(kPassParticleSums, 900), ToTransferFailureKey(kPassFaceSums, 5));
  EXPECT_LT(ToTransferFailureKey(kPassParticleSums, 5), ToTransferFailureKey(kPassParticleSums, 6));
  EXPECT_EQ(ToTransferFailureKey(kPassFaceSums, 17), (std::uint64_t{3} << 56U) + 17U);
  EXPECT_LT(ToTransferFailureKey(kPassFaceSums, kFailureKeyPlaceLimit - 1), kInternalFaultFailureKey);
  EXPECT_LT(kInternalFaultFailureKey, kNoFailureKey);
}

TEST(ParticlesToGridSteps, IdOrFaceAtOrAbove2To56_IsInternalFault) {
  EXPECT_EQ(ToTransferFailureKey(kPassCheckInput, kFailureKeyPlaceLimit), kInternalFaultFailureKey);
  EXPECT_EQ(ToTransferFailureKey(kPassFaceSums, ~std::uint64_t{0}), kInternalFaultFailureKey);
  FirstFailure first;
  const TransferFailure bad_input = {.error = TransferError::kBadInput, .particle_id = kFailureKeyPlaceLimit};
  ApplyFailureOffer(first, kPassCheckInput, bad_input.particle_id, bad_input);
  ASSERT_EQ(first.key, kInternalFaultFailureKey);
  EXPECT_EQ(ToReportedFailure(first).error, TransferError::kInternalFault);
}

TEST(ParticlesToGridSteps, OffersInAnyOrder_KeepTheSmallestKey) {
  const std::vector<std::uint64_t> ids = {40, 7, 19, 7000, 3};
  for (const bool is_reversed : {false, true}) {
    FirstFailure first;
    for (std::size_t index = 0; index < ids.size(); ++index) {
      const std::uint64_t id = ids[is_reversed ? ids.size() - 1 - index : index];
      ApplyFailureOffer(first, kPassParticleSums, id, {.error = TransferError::kNoFaceOnSameSide, .particle_id = id});
    }
    EXPECT_EQ(first.failure.particle_id, 3U);
    EXPECT_EQ(first.key, ToTransferFailureKey(kPassParticleSums, 3));
  }
}

}  // namespace
}  // namespace fluidity::transfer
