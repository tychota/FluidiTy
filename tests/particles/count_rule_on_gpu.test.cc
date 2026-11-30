// Needs a CUDA GPU: label gpu. Built in the CUDA container, run only on a machine with a GPU.

#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/memory_count.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/run_on_call.h"
#include "fluidity/base/testing/base_support.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/cell_block_range.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/particles/adjust_particle_count.h"
#include "fluidity/particles/adjust_particle_count_gpu.h"
#include "fluidity/particles/adjust_particle_count_steps.h"
#include "fluidity/particles/group_particles_by_block.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particle_memory_estimate.h"
#include "fluidity/particles/particles.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/particles_snapshot.h"
#include "fluidity/particles/particles_try.h"
#include "fluidity/particles/testing/count_rule_cases.h"
#include "fluidity/particles/testing/count_rule_runner_gpu.h"
#include "fluidity/particles/testing/particles_support.h"
#include "fluidity/particles/testing/snapshot_support.h"

// The count rule runs on the GPU and on the CPU on the same particles, and the two give the same result numbers and
// the same committed snapshot after every pass, byte for byte, the two energies included: every case of
// particles/testing/count_rule_cases.h (the 17-pass cascade with one and two split-and-merge materials, a cell of 20
// particles that starts in one thread block of the particle launch and ends in the next, a drawn cloud of liquid and
// snow, flags off, a chunk the `gap` turns down, a mixture, two plate sides, a particle limit just met and the
// three-level cascade), in one range and in ranges of 3 blocks. The failures of a pass are the same on both. The GPU
// runs the cascade twice and gives the same bytes both times. A digest of what each test checked goes to the result
// file. Then the cut of a long run into chunks by one GPU thread against ComputeCellChunks, and the stack of the count
// rule's GPU functions.

namespace fluidity::particles {
namespace {

constexpr std::size_t kLongRunLength = 600;
constexpr std::uint32_t kSmallRangeBlocks = 3;

// The run memory comes first so it outlives the particles.
struct SizedParticles {
  RunMemory run_memory;
  Particles particles;
};

std::expected<SizedParticles, ParticlesFailure>
BuildMaterialsOn(RunOn run_on, std::span<const MaterialParticlesSettings> materials, std::size_t max_added_per_try) {
  const ParticlesSettings settings = {
      .materials = materials,
      .max_added_per_try = max_added_per_try,
      .max_cell_blocks = kTestGridCellBlocks,
      .run_on = run_on,
  };
  const std::vector<MemoryEstimateEntry> estimate = BuildParticlesMemoryEstimate(settings);
  const MemoryCounts no_counts;
  const std::size_t bytes = ComputeRunMemoryBytes(estimate, no_counts, MemoryWhere::kRunOn);
  std::expected<RunMemory, BufferError> run_memory = BuildRunMemory(run_on, bytes);
  if (!run_memory.has_value()) {
    return std::unexpected(ParticlesFailure{.error = ParticlesError::kOutOfMemory});
  }
  std::expected<Particles, ParticlesFailure> particles = BuildParticles(settings, *run_memory);
  if (!particles.has_value()) {
    return std::unexpected(particles.error());
  }
  return SizedParticles{.run_memory = std::move(*run_memory), .particles = std::move(*particles)};
}

std::vector<MaterialParticlesSettings> ToSettings(const CountCase& count_case) {
  std::vector<MaterialParticlesSettings> settings;
  settings.reserve(count_case.materials.size());
  for (const CountCaseMaterial& material : count_case.materials) {
    settings.push_back(material.settings);
  }
  return settings;
}

// What a run of passes gave: the result of each pass, and the committed snapshot after it.
struct PassHistory {
  std::vector<AdjustParticleCountResult> results;
  std::vector<ParticlesSnapshot> snapshots;
};

// Runs the passes of `count_case` on the processor `run_on`, the grid cut into ranges of at most `max_blocks`
// blocks (0: one range), as ApplyCommittedCountPass does.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
PassHistory BuildPassHistory(RunOn run_on, const CountCase& count_case, std::uint32_t max_blocks) {
  PassHistory record;
  std::expected<CaseGrids, grid::GridFailure> case_grids = BuildCaseGrids(count_case, run_on);
  EXPECT_TRUE(case_grids.has_value());
  if (!case_grids.has_value()) {
    return record;
  }
  const std::vector<MaterialParticlesSettings> settings = ToSettings(count_case);
  std::expected<SizedParticles, ParticlesFailure> built =
      BuildMaterialsOn(run_on, settings, count_case.max_added_per_try);
  EXPECT_TRUE(built.has_value());
  if (!built.has_value()) {
    return record;
  }
  EXPECT_TRUE(ApplyFirstCommit(built->particles, case_grids->grids[0].grid, count_case).has_value());
  for (int pass = 1; pass <= ComputePassCount(count_case); ++pass) {
    const grid::StaggeredGrid& grid = FindGridOfPass(*case_grids, count_case, pass);
    const std::uint32_t blocks_per_range = max_blocks == 0 ? grid.counts().cell_blocks : max_blocks;
    std::expected<std::vector<grid::CellBlockRange>, grid::GridFailure> ranges =
        grid::BuildRanges(grid, blocks_per_range);
    EXPECT_TRUE(ranges.has_value());
    if (!ranges.has_value()) {
      return record;
    }
    const std::expected<AdjustParticleCountResult, ParticlesFailure> total =
        ApplyCommittedCountPass(built->particles, grid, *ranges, 0.5 + pass);
    EXPECT_TRUE(total.has_value()) << count_case.name << ", pass " << pass;
    if (!total.has_value()) {
      return record;
    }
    record.results.push_back(*total);
    std::expected<ParticlesSnapshot, ParticlesFailure> snapshot = ReadSnapshot(built->particles, SnapshotFields{});
    EXPECT_TRUE(snapshot.has_value());
    if (!snapshot.has_value()) {
      return record;
    }
    record.snapshots.push_back(std::move(*snapshot));
  }
  return record;
}

// Checks that `actual` has the passes of `expected`: the counts, both energies and the snapshots to the bit. The same
// floating-point operations run in the same order on both processors (one shared function adds each block, the build
// forbids contraction), so even the energies are the same bits.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
void CheckSameHistory(const PassHistory& expected, const PassHistory& actual, const std::string& label) {
  ASSERT_EQ(actual.results.size(), expected.results.size()) << label;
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

// Writes the digest of the counts and energies of every pass, and of the last snapshot's ids, masses, positions, size
// levels and merge_wait_passes of material 0: a wrong place, id, value or energy changes at least one.
void WriteHistoryDigest(const std::string& name, const PassHistory& history) {
  std::vector<std::uint64_t> counts;
  std::vector<double> energies;
  for (const AdjustParticleCountResult& result : history.results) {
    counts.insert(
        counts.end(),
        {
            result.split_count,
            result.merged_group_count,
            result.skipped_too_spread_count,
            result.mismatched_particle_count,
            result.waiting_particle_count,
            result.lone_particle_count,
        }
    );
    energies.push_back(result.kinetic_energy_lost);
    energies.push_back(result.kinetic_energy_change);
  }
  WriteResultDigest(name + " counts", std::span<const std::uint64_t>(counts));
  WriteResultDigest(name + " energies", std::span<const double>(energies));
  if (history.snapshots.empty()) {
    return;
  }
  const ParticlesSnapshot::Material& material = history.snapshots.back().materials[0];
  std::vector<double> flat_positions;
  for (const Vec3& position : material.position) {
    flat_positions.insert(flat_positions.end(), {position.x, position.y, position.z});
  }
  std::vector<std::uint8_t> size_levels;
  size_levels.reserve(material.size_level.size());
  for (const ParticleSizeLevel size_level : material.size_level) {
    size_levels.push_back(static_cast<std::uint8_t>(size_level));
  }
  WriteResultDigest(name + " ids", std::span<const std::uint64_t>(material.id));
  WriteResultDigest(name + " mass", std::span<const double>(material.mass));
  WriteResultDigest(name + " position", std::span<const double>(flat_positions));
  WriteResultDigest(name + " size_level", std::span<const std::uint8_t>(size_levels));
  WriteResultDigest(name + " merge_wait_passes", std::span<const std::uint8_t>(material.merge_wait_passes));
}

// Every case of count_rule_cases.h, in one range and in ranges of 3 blocks.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(AdjustParticleCount, OnGpu_SameBytesAsCpu) {
  for (const CountCase& count_case : BuildCountCases()) {
    for (const std::uint32_t max_blocks : {std::uint32_t{0}, kSmallRangeBlocks}) {
      const std::string label = count_case.name + ", " + std::to_string(max_blocks) + " blocks a range";
      const PassHistory on_cpu = BuildPassHistory(RunOn::kCpu, count_case, max_blocks);
      const PassHistory on_gpu = BuildPassHistory(RunOn::kGpu, count_case, max_blocks);
      CheckSameHistory(on_cpu, on_gpu, label);
      WriteHistoryDigest("AdjustParticleCount OnGpu " + label, on_gpu);
    }
  }
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(AdjustParticleCount, TwiceOnSameInput_SameBytes) {
  const CountCase count_case = BuildCascadeCountCase(2);
  const PassHistory first = BuildPassHistory(RunOn::kGpu, count_case, 0);
  const PassHistory second = BuildPassHistory(RunOn::kGpu, count_case, 0);
  ASSERT_EQ(first.results.size(), second.results.size());
  for (std::size_t pass = 0; pass < first.results.size(); ++pass) {
    // Two runs on one processor give the same bytes, the energies included.
    EXPECT_EQ(first.results[pass].kinetic_energy_lost, second.results[pass].kinetic_energy_lost) << pass;
    EXPECT_EQ(first.results[pass].kinetic_energy_change, second.results[pass].kinetic_energy_change) << pass;
    EXPECT_EQ(FindFirstSnapshotDifference(first.snapshots[pass], second.snapshots[pass]), std::string{}) << pass;
  }
  WriteHistoryDigest("AdjustParticleCount twice on one input", first);
}

// One failure of a pass over the cascade case, on `run_on`, as the failure the pass reports.
struct FailureCase {
  std::size_t max_added_per_try = 512;
  std::size_t max_particle_count = 1024;
  bool is_second_call = false;
  bool is_grid_on_other_processor = false;
};

// NOLINTBEGIN(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
std::expected<AdjustParticleCountResult, ParticlesFailure>
ApplyFailureCase(RunOn run_on, const FailureCase& failure_case) {
  CountCase count_case = BuildCascadeCountCase(1);
  count_case.max_added_per_try = failure_case.max_added_per_try;
  count_case.materials[0].settings.max_particle_count = failure_case.max_particle_count;
  std::expected<CaseGrids, grid::GridFailure> case_grids = BuildCaseGrids(count_case, run_on);
  std::expected<CaseGrids, grid::GridFailure> other_grids =
      BuildCaseGrids(count_case, run_on == RunOn::kCpu ? RunOn::kGpu : RunOn::kCpu);
  EXPECT_TRUE(case_grids.has_value());
  EXPECT_TRUE(other_grids.has_value());
  const std::vector<MaterialParticlesSettings> settings = ToSettings(count_case);
  std::expected<SizedParticles, ParticlesFailure> built =
      BuildMaterialsOn(run_on, settings, count_case.max_added_per_try);
  EXPECT_TRUE(built.has_value());
  if (!case_grids.has_value() || !other_grids.has_value() || !built.has_value()) {
    return std::unexpected(ParticlesFailure{.error = ParticlesError::kInternalFault});
  }
  const grid::StaggeredGrid& built_grid = case_grids->grids[0].grid;
  EXPECT_TRUE(ApplyFirstCommit(built->particles, built_grid, count_case).has_value());
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(built->particles);
  EXPECT_TRUE(particles_try.has_value());
  if (!particles_try.has_value()) {
    return std::unexpected(ParticlesFailure{.error = ParticlesError::kInternalFault});
  }
  EXPECT_TRUE(GroupParticlesByBlock(*particles_try, built_grid).has_value());
  const grid::StaggeredGrid& call_grid =
      failure_case.is_grid_on_other_processor ? other_grids->grids[0].grid : built_grid;
  const grid::CellBlockRange all_blocks = built_grid.all_blocks();
  if (failure_case.is_second_call) {
    EXPECT_TRUE(AdjustParticleCount(*particles_try, call_grid, all_blocks).has_value());
  }
  return AdjustParticleCount(*particles_try, call_grid, all_blocks);
}
// NOLINTEND(readability-function-cognitive-complexity)

// The failures of a pass are the CPU's: a room too small for the 65 new particles (a waiting list of 16), a limit of 67
// particles where the pass leaves 68, a second call over the adjusted blocks, and a grid on the other processor. A
// digest of each failure goes to the result file.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(AdjustParticleCount, FailuresOnGpu_AreTheFailuresOnCpu) {
  const std::array<FailureCase, 4> failure_cases = {
      FailureCase{.max_added_per_try = 16},
      FailureCase{.max_particle_count = 67},
      FailureCase{.is_second_call = true},
      FailureCase{.is_grid_on_other_processor = true},
  };
  std::vector<double> failures;
  for (const FailureCase& failure_case : failure_cases) {
    const std::expected<AdjustParticleCountResult, ParticlesFailure> on_cpu =
        ApplyFailureCase(RunOn::kCpu, failure_case);
    const std::expected<AdjustParticleCountResult, ParticlesFailure> on_gpu =
        ApplyFailureCase(RunOn::kGpu, failure_case);
    ASSERT_FALSE(on_cpu.has_value());
    ASSERT_FALSE(on_gpu.has_value());
    EXPECT_EQ(on_gpu.error().error, on_cpu.error().error);
    EXPECT_EQ(on_gpu.error().material_index, on_cpu.error().material_index);
    EXPECT_EQ(on_gpu.error().magnitude, on_cpu.error().magnitude);
    failures.insert(
        failures.end(),
        {
            static_cast<double>(on_gpu.error().error),
            static_cast<double>(on_gpu.error().material_index),
            on_gpu.error().magnitude,
        }
    );
  }
  WriteResultDigest("AdjustParticleCount failures on the GPU", std::span<const double>(failures));
}

// A run of `length` particles of one cell: two values of flags, ids ascending, every sixth particle the size of the
// cell. Of 600, 100 too small ones carry the flag and 400 do not, so the run has two classes, 13 + 50 = 63 chunks.
struct LongRun {
  std::vector<ParticleSizeLevel> size_level;
  std::vector<std::uint8_t> flags;
  std::vector<contact::PlateSide> plate_side;
};

LongRun BuildLongRun(std::size_t length) {
  LongRun run;
  for (std::size_t position = 0; position < length; ++position) {
    run.size_level.push_back(ParticleSizeLevel{position % 6 == 0 ? std::uint8_t{1} : std::uint8_t{2}});
    run.flags.push_back(position % 3 == 0 ? kCarriesFittedChange : std::uint8_t{0});
    run.plate_side.push_back(contact::PlateSide{});
  }
  return run;
}

// One GPU thread cuts a run of 600 particles into the chunks the CPU does, whatever the thread blocks.
TEST(AdjustParticleCount, ChunksOfLongRunOnGpu_AreTheChunksOnCpu) {
  const LongRun run = BuildLongRun(kLongRunLength);
  constexpr auto kCellSizeLevel = grid::SizeLevel{1};
  std::vector<std::uint32_t> on_cpu(kLongRunLength);
  const CellRun cell_run = {
      .size_level = run.size_level.data(),
      .flags = run.flags.data(),
      .plate_side = run.plate_side.data(),
      .particle_count = static_cast<std::uint32_t>(kLongRunLength),
  };
  const std::uint32_t cpu_chunk_count = ComputeCellChunks(cell_run, kCellSizeLevel, on_cpu.data());
  std::vector<std::uint32_t> on_gpu(kLongRunLength);
  std::uint32_t gpu_chunk_count = 0;
  ASSERT_EQ(
      ComputeChunkNumbersOnGpu(run.size_level, run.flags, run.plate_side, kCellSizeLevel, on_gpu, &gpu_chunk_count),
      RunOnCallStatus::kDone
  );
  EXPECT_EQ(gpu_chunk_count, cpu_chunk_count);
  EXPECT_EQ(on_gpu, on_cpu);
  EXPECT_EQ(cpu_chunk_count, 63U);
  WriteResultDigest("AdjustParticleCount chunks of a long run", std::span<const std::uint32_t>(on_gpu));
}

// The stack the count rule's GPU functions keep is the number the header states, and the estimate entry holds it.
TEST(AdjustParticleCount, StackOnGpu_IsTheStatedNumber) {
  std::uint64_t bytes_per_thread = 0;
  ASSERT_EQ(ComputeLargestCountRuleStackOnGpu(&bytes_per_thread), RunOnCallStatus::kDone);
  EXPECT_LE(bytes_per_thread, kCountRuleStackBytes);
  EXPECT_GT(bytes_per_thread, std::uint64_t{1024});
  const std::expected<MemoryEstimateEntry, ParticlesFailure> entry = BuildCountRuleStackEstimate(RunOn::kGpu);
  ASSERT_TRUE(entry.has_value());
  EXPECT_EQ(entry->where, MemoryWhere::kDriverStack);
  EXPECT_EQ(entry->bytes_each, bytes_per_thread);
  EXPECT_GT(entry->given_count, 0U);
  const std::array<std::uint64_t, 2> digest_values = {bytes_per_thread, entry->given_count};
  WriteResultDigest("AdjustParticleCount stack on the GPU", std::span<const std::uint64_t>(digest_values));
}

}  // namespace
}  // namespace fluidity::particles
