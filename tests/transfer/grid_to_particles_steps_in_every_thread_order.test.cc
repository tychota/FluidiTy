// Functional test: the per-item steps of GridToParticles, run as the GPU runs them, give what the CPU stage gives.
//
// The GPU half of GridToParticles is a thin loop over per-particle functions (transfer/grid_to_particles_steps.h): the
// check of one particle's values (pass 1) and the record of one particle with its reason (pass 2), each writing only
// its own particle's record, the reasons counted by integer sums, and the first failure the smallest failure key. This
// test replays that loop on the CPU, thread by thread, in launch order and in reverse, with the GPU's own number of
// threads and with fewer threads that each take several particles. Pass 2 starts after pass 1 has covered every thread,
// as the GPU's default stream orders them. It compares the records of every material, the reason counts and the failure
// the replay finds with what GridToParticles gives on the CPU for the same scene, for every scene of the unit tests and
// of the functional tests of the stage (transfer/testing/grid_to_particles_cases.h), including the two scenes that end
// in a failure and the scene with three materials of which two are counted. Every record buffer starts as the byte 0xA5
// in each replay, so a thread that writes another particle's record, or an uncounted material's, gives other words.
//
// After a failed pass the replay also runs the write launch that reads the failure (ApplyFailureOfItemIfKeyMatches) and
// takes the failure from the one thread that holds the smallest key. The replay builds its own call, and the indexing
// is the shared ApplyGridAtParticleAt that the CPU stage also runs, so a GPU half that drops or wrongly indexes its own
// copy of a pointer does not show here; only the GPU test checks that.
//
// Which wrong GPU half each test rejects: a thread that writes a record of another item, or a count kept by the first
// thread that finishes, gives other words in one of the orders; a failure that is the first to finish instead of the
// smallest key gives another failure in the reverse order (the scene with two failing particles); a key that orders by
// grouped position instead of by id gives the failure of the other particle; a pass 2 that starts before pass 1 has
// finished, or a pass 1 that is skipped, writes records of a call whose values are not checked (the non-finite scene);
// a write launch that matches the wrong key gives no failure, another one, or two writers.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/testing/thread_replay.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/particles_try.h"
#include "fluidity/transfer/grid_at_particle.h"
#include "fluidity/transfer/grid_to_particles.h"
#include "fluidity/transfer/grid_to_particles_steps.h"
#include "fluidity/transfer/particles_to_grid_steps.h"
#include "fluidity/transfer/testing/grid_to_particles_cases.h"
#include "fluidity/transfer/testing/transfer_scenes.h"
#include "fluidity/transfer/transfer_arrays.h"
#include "fluidity/transfer/transfer_error.h"
#include "fluidity/transfer/transfer_status_record.h"

namespace fluidity::transfer {
namespace {

// The ranges of the counted materials of `scene` over `blocks`, and the call of the steps on the CPU. `materials` holds
// the ranges the call points at, so it must outlive the call.
GridToParticlesCall
BuildReplayCall(StageScene& scene, grid::CellBlockRange blocks, std::vector<CountedMaterialParticles>& materials) {
  materials.clear();
  std::uint64_t item_count = 0;
  for (std::size_t material = 0; material < scene.material_is_counted.size(); ++material) {
    if (scene.material_is_counted[material] == 0) {
      continue;
    }
    const std::expected<particles::ParticleFields, particles::ParticlesFailure> fields =
        particles::BuildFieldsToRead(scene.scene_particles->particles_try, material, blocks);
    EXPECT_TRUE(fields.has_value());
    if (!fields.has_value()) {
      continue;
    }
    const CountedMaterialParticles counted = BuildCountedMaterialParticles(
        *fields,
        scene.grid_at_particles[material].data(),
        fields->group_begin[0],
        fields->group_begin[fields->cell_blocks.block_count],
        item_count
    );
    materials.push_back(counted);
    item_count += counted.particle_count;
  }
  return {
      .tables = scene.test_grid->grid.tables(RunOn::kCpu),
      .before_forces = ToGridSnapshotOnProcessor(scene.scene_arrays->before_forces),
      .after_pressure = ToGridSnapshotOnProcessor(scene.after_pressure()),
      .cell_was_solved = scene.has_solved_cells && scene.is_solved_cells_read ? scene.cell_was_solved.data() : nullptr,
      .sides_reaching = scene.grid_from_particles().sides_reaching.data(),
      .materials = materials.data(),
      .material_count = static_cast<std::uint32_t>(materials.size()),
      .item_count = item_count,
  };
}

// Reads the failure with the smallest key `first_key` of `pass` as the GPU half does: one launch over the items, in
// which the thread that holds the key writes its failure to a buffer of one entry. Exactly one thread must write; a key
// that no thread holds leaves kInternalFault, as the GPU half does.
TransferFailure ReadFailureInReplay(
    const GridToParticlesCall& call,
    grid::ReplayLaunch launch,
    std::uint32_t pass,
    std::uint64_t first_key
) {
  TransferFailure failure_in_buffer = {.error = TransferError::kInternalFault};
  std::size_t writer_count = 0;
  grid::ApplyEveryThreadOfLaunch(call.item_count, launch, [&](std::size_t item) {
    const TransferFailure failure = ApplyFailureOfItemIfKeyMatches(call, pass, item, first_key);
    if (failure.error != TransferError::kNone) {
      failure_in_buffer = failure;
      ++writer_count;
    }
    return true;
  });
  EXPECT_EQ(writer_count, 1U);
  return failure_in_buffer;
}

// What a replay found: the failure, or the reason counts.
struct ReplayResult {
  std::optional<TransferFailure> failure;
  GridToParticlesResult result{};
};

// Runs pass 1 over every thread of `launch`, then pass 2, as the GPU half does.
ReplayResult ApplyStepsInReplay(const GridToParticlesCall& call, grid::ReplayLaunch launch) {
  std::uint64_t first_check_key = kNoFailureKey;
  grid::ApplyEveryThreadOfLaunch(call.item_count, launch, [&](std::size_t item) {
    const TransferFailure failure = CheckValuesAt(call, item);
    if (failure.error != TransferError::kNone) {
      first_check_key = std::min(first_check_key, ToTransferFailureKey(kPassCheckInput, failure.particle_id));
    }
    return true;
  });
  if (first_check_key != kNoFailureKey) {
    return {.failure = ReadFailureInReplay(call, launch, kPassCheckInput, first_check_key), .result = {}};
  }
  ReplayResult outcome;
  std::uint64_t first_key = kNoFailureKey;
  grid::ApplyEveryThreadOfLaunch(call.item_count, launch, [&](std::size_t item) {
    GridOnlyReason reason = GridOnlyReason::kNone;
    const TransferFailure failure = ApplyGridAtParticleAt(call, item, &reason);
    if (failure.error != TransferError::kNone) {
      first_key = std::min(first_key, ToTransferFailureKey(kPassGridAtParticle, failure.particle_id));
      return true;
    }
    ++outcome.result.particle_count_by_reason[static_cast<std::size_t>(reason)];
    return true;
  });
  if (first_key != kNoFailureKey) {
    return {.failure = ReadFailureInReplay(call, launch, kPassGridAtParticle, first_key), .result = {}};
  }
  return outcome;
}

// The words of the records of every material of `scene`: the first of each material's particles, in buffer order.
std::vector<std::uint64_t> ReadRecordWords(const StageScene& scene) {
  const auto records = ReadGridAtParticles(scene);
  EXPECT_TRUE(records.has_value());
  std::vector<std::uint64_t> words;
  if (!records.has_value()) {
    return words;
  }
  for (const std::vector<GridAtParticle>& material_records : *records) {
    for (const GridAtParticle& record : material_records) {
      const std::vector<std::uint64_t> record_words = ToFieldWords(record);
      words.insert(words.end(), record_words.begin(), record_words.end());
    }
  }
  return words;
}

// What the CPU stage gave on a scene, for the replay to equal: the failure, or the counts and the records.
struct StageResult {
  std::optional<TransferFailure> failure;
  std::vector<std::uint64_t> words;
};

StageResult ReadStageOutcome(StageScene& scene) {
  const std::expected<GridToParticlesResult, TransferFailure> result =
      ApplyGridToParticlesToStageScene(scene, scene.test_grid->grid.all_blocks());
  if (!result.has_value()) {
    return {.failure = result.error(), .words = {}};
  }
  std::vector<std::uint64_t> words = ToFieldWords(*result);
  const std::vector<std::uint64_t> record_words = ReadRecordWords(scene);
  words.insert(words.end(), record_words.begin(), record_words.end());
  return {.failure = std::nullopt, .words = words};
}

// Replays `scene` in `launch` and checks the outcome against `expected`: the same failure, or the same words.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
void CheckReplayEqualsCpu(
    const std::string& label,
    StageScene& scene,
    const StageResult& expected,
    grid::ReplayLaunch launch
) {
  ASSERT_TRUE(ApplyPatternToGridAtParticles(scene).has_value()) << label;
  std::vector<CountedMaterialParticles> materials;
  const GridToParticlesCall call = BuildReplayCall(scene, scene.test_grid->grid.all_blocks(), materials);
  const ReplayResult outcome = ApplyStepsInReplay(call, launch);
  if (expected.failure.has_value()) {
    ASSERT_TRUE(outcome.failure.has_value()) << label;
    EXPECT_EQ(ToFieldWords(*outcome.failure), ToFieldWords(*expected.failure)) << label;
    return;
  }
  ASSERT_FALSE(outcome.failure.has_value()) << label;
  std::vector<std::uint64_t> words = ToFieldWords(outcome.result);
  const std::vector<std::uint64_t> record_words = ReadRecordWords(scene);
  words.insert(words.end(), record_words.begin(), record_words.end());
  EXPECT_GT(expected.words.size(), kGridOnlyReasonCount) << label;
  EXPECT_EQ(words, expected.words) << label;
}

// Replays a scene over every order and thread count, against the CPU stage on a scene of its own.
void CheckSceneInEveryThreadOrder(const StageCase& stage_case, std::size_t& failing_scene_count) {
  auto cpu_scene = BuildStageSceneOnCpu(stage_case);
  ASSERT_TRUE(cpu_scene.has_value()) << stage_case.name;
  const StageResult expected = ReadStageOutcome(*cpu_scene);
  failing_scene_count += expected.failure.has_value() ? 1 : 0;

  auto replay_scene = BuildStageSceneOnCpu(stage_case);
  ASSERT_TRUE(replay_scene.has_value()) << stage_case.name;
  for (const grid::LaunchOrder order : grid::kLaunchOrders) {
    for (const std::size_t thread_count : {std::size_t{0}, std::size_t{5}}) {
      const std::string label = stage_case.name + (order == grid::LaunchOrder::kForward ? " forward " : " reverse ")
          + std::to_string(thread_count);
      CheckReplayEqualsCpu(label, *replay_scene, expected, {.order = order, .thread_count = thread_count});
    }
  }
}

TEST(GridToParticlesSteps, EveryThreadBlockAndThread_SameFieldsAsCpu) {
  const std::vector<StageCase> cases = BuildStageCases();
  ASSERT_EQ(cases.size(), 28U);
  std::size_t failing_scene_count = 0;
  for (const StageCase& stage_case : cases) {
    CheckSceneInEveryThreadOrder(stage_case, failing_scene_count);
  }
  // Two scenes end in a failure of the stage, and the replay must give their failure.
  EXPECT_EQ(failing_scene_count, 2U);
}

// Finds the case with `name`.
const StageCase* FindCase(const std::vector<StageCase>& cases, const std::string& name) {
  const auto found = std::ranges::find_if(cases, [&name](const StageCase& stage_case) {
    return stage_case.name == name;
  });
  return found == cases.end() ? nullptr : &*found;
}

// Three particles of one scene (ids 150, 5 and 33) have a velocity that is not finite: pass 1 reports the lowest id, 5,
// in every order of the threads, and exactly one thread writes it. A key that orders by grouped position, or a failure
// that is the first to finish, gives another particle in one of the orders.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(GridToParticlesSteps, NonFiniteVelocityLowestId_ReportedInEveryThreadOrder) {
  const std::vector<StageCase> cases = BuildStageCases();
  const StageCase* const found = FindCase(cases, "SameSnapshotsParticleVelocityComesBack");
  ASSERT_NE(found, nullptr);
  auto scene = BuildStageSceneOnCpu(*found);
  ASSERT_TRUE(scene.has_value());
  const Vec3 infinite = {.x = std::numeric_limits<double>::infinity(), .y = 0.0, .z = 0.0};
  for (const std::uint64_t particle_id : {std::uint64_t{150}, std::uint64_t{5}, std::uint64_t{33}}) {
    ASSERT_TRUE(
        ApplyVelocityToParticle(*scene->scene_particles, scene->test_grid->grid, particle_id, infinite).has_value()
    );
  }
  const std::expected<GridToParticlesResult, TransferFailure> result =
      ApplyGridToParticlesToStageScene(*scene, scene->test_grid->grid.all_blocks());
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().error, TransferError::kBadInput);
  EXPECT_EQ(result.error().particle_id, 5U);

  for (const grid::LaunchOrder order : grid::kLaunchOrders) {
    for (const std::size_t thread_count : {std::size_t{0}, std::size_t{5}}) {
      std::vector<CountedMaterialParticles> materials;
      const GridToParticlesCall call = BuildReplayCall(*scene, scene->test_grid->grid.all_blocks(), materials);
      const ReplayResult outcome = ApplyStepsInReplay(call, {.order = order, .thread_count = thread_count});
      ASSERT_TRUE(outcome.failure.has_value());
      EXPECT_EQ(ToFieldWords(*outcome.failure), ToFieldWords(result.error()));
    }
  }
}

TEST(GridToParticlesSteps, FailureKeys_OrderByPassThenId) {
  EXPECT_EQ(ToTransferFailureKey(kPassGridAtParticle, 5), (std::uint64_t{2} << 56U) + 5U);
  // A failure of pass 1 beats every failure of pass 2, whatever the ids.
  EXPECT_LT(ToTransferFailureKey(kPassCheckInput, 900), ToTransferFailureKey(kPassGridAtParticle, 1));
  EXPECT_LT(ToTransferFailureKey(kPassGridAtParticle, 4), ToTransferFailureKey(kPassGridAtParticle, 5));
  EXPECT_EQ(ToTransferFailureKey(kPassGridAtParticle, std::uint64_t{1} << 56U), kInternalFaultFailureKey);
}

// Each item is one particle of one counted material: item i is found in the range of the first material whose range
// ends after it, and an uncounted material has no range at all.
TEST(GridToParticlesSteps, FindItemParticle_NumbersCountedMaterialsInOrder) {
  std::array<CountedMaterialParticles, 3> materials = {};
  materials[0] = {.first_particle = 4, .particle_count = 3, .first_item = 0};
  materials[1] = {.first_particle = 0, .particle_count = 0, .first_item = 3};
  materials[2] = {.first_particle = 10, .particle_count = 2, .first_item = 3};
  const GridToParticlesCall call = {.materials = materials.data(), .material_count = 3, .item_count = 5};
  EXPECT_EQ(FindItemParticle(call, 0).particle, 4U);
  EXPECT_EQ(FindItemParticle(call, 2).particle, 6U);
  EXPECT_EQ(FindItemParticle(call, 3).particle, 10U);
  EXPECT_EQ(FindItemParticle(call, 3).material, &materials[2]);
  EXPECT_EQ(FindItemParticle(call, 4).particle, 11U);
}

}  // namespace
}  // namespace fluidity::transfer
