// Needs a CUDA GPU: label gpu. Built in the CUDA container, run only on a machine with a GPU.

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

#include "fluidity/base/buffer.h"
#include "fluidity/base/mat3.h"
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
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/particles/add_particles.h"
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
#include "fluidity/particles/testing/count_rule_runner_gpu.h"
#include "fluidity/particles/testing/particles_support.h"
#include "fluidity/particles/testing/snapshot_support.h"

// The count rule runs on the GPU and on the CPU on the same particles, and the two give the same result numbers and
// the same committed snapshot after every pass, byte for byte: the 17 passes of the cascade case with one and two
// split-and-merge materials in one range and in ranges of 3 blocks, a cell of 20 particles that starts in one thread
// block of the particle launch and ends in the next, and a drawn cloud of liquid and snow. The energies are compared
// with design 6.6's float tolerance. The failures of a pass are the same on both. The GPU runs the cascade twice and
// gives the same bytes both times; a digest of what it gave goes to the result file. Then the cut of a long run into
// chunks by one GPU thread against ComputeCellChunks, and the stack of the count rule's GPU functions.

namespace fluidity::particles {
namespace {

constexpr grid::GridVersion kVersion{.value = 1};
constexpr std::size_t kRoom = 512;
constexpr std::size_t kLongRunLength = 600;
constexpr double kEnergyRelativeTolerance = 1e-13;

using Grid = std::expected<grid::TestGrid, grid::GridFailure>;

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

std::vector<TestParticle> BuildShifted(std::vector<TestParticle> particles, double shift) {
  for (TestParticle& particle : particles) {
    particle.position.x += shift;
  }
  return particles;
}

// The surface-split parent, the three waiting and the eight close, as the cascade case of the CPU tests.
std::vector<TestParticle> BuildCascadeCase() {
  std::vector<TestParticle> particles = BuildSplitParent();
  std::vector<TestParticle> waiting = BuildShifted(BuildEightClose(), 10.0);
  waiting.resize(3);
  particles.insert(particles.end(), waiting.begin(), waiting.end());
  const std::vector<TestParticle> close = BuildShifted(BuildEightClose(), 6.0);
  particles.insert(particles.end(), close.begin(), close.end());
  return particles;
}

// 250 particles of size level 0 in the big cell {0,0,0}, then 20 of size level 1 in the big cell {1,0,0}: the cell's
// run is the particles 250 to 269 of the block, across the limit of the first thread block of 256 threads.
std::vector<TestParticle> BuildCrowdCase() {
  std::vector<TestParticle> particles;
  particles.reserve(270);
  for (std::size_t index = 0; index < 250; ++index) {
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

// 200 liquid particles of drawn positions, velocities, fitted velocity changes and size levels 0 to 2, and 50 snow
// particles drawn the same way, which the rule must leave alone.
std::vector<TestParticle> BuildDrawnParticles(SplitMix64& generator, std::size_t count, bool is_snow) {
  std::vector<TestParticle> particles;
  for (std::size_t index = 0; index < count; ++index) {
    TestParticle particle;
    particle.position = {
        .x = 1 + (6 * ComputeNextUnitDouble(generator)),
        .y = 1 + (6 * ComputeNextUnitDouble(generator)),
        .z = 1 + (6 * ComputeNextUnitDouble(generator)),
    };
    particle.velocity = {
        .x = (2 * ComputeNextUnitDouble(generator)) - 1,
        .y = (2 * ComputeNextUnitDouble(generator)) - 1,
        .z = (2 * ComputeNextUnitDouble(generator)) - 1,
    };
    const auto draw_change_entry = [&generator] {
      return (4 * ComputeNextUnitDouble(generator)) - 2;
    };
    particle.fitted_velocity_change = {
        .xx = draw_change_entry(),
        .xy = draw_change_entry(),
        .xz = draw_change_entry(),
        .yx = draw_change_entry(),
        .yy = draw_change_entry(),
        .yz = draw_change_entry(),
        .zx = draw_change_entry(),
        .zy = draw_change_entry(),
        .zz = draw_change_entry(),
    };
    particle.size_level =
        ParticleSizeLevel{static_cast<std::uint8_t>(ComputeNextUnitDouble(generator) * kTestSizeLevelCount)};
    particle.mass = is_snow ? 0.01 : 0.001;
    particle.rest_volume = particle.mass;
    particles.push_back(particle);
  }
  return particles;
}

// One case: the particles of each material, in material order, and the materials.
struct CountCase {
  std::string name;
  std::vector<MaterialParticlesSettings> materials;
  std::vector<std::vector<TestParticle>> particles_of_material;
  std::size_t max_added_per_try = kRoom;
};

CountCase BuildCascadeCountCase(std::size_t material_count) {
  CountCase count_case;
  count_case.name = "cascade, " + std::to_string(material_count) + " materials";
  const std::array<MaterialParticlesSettings, 6> six_materials = BuildSixMaterials();
  count_case.materials = {six_materials[0]};
  if (material_count == 2) {
    count_case.materials.push_back(six_materials[4]);
  }
  for (std::size_t material = 0; material < material_count; ++material) {
    count_case.particles_of_material.push_back(BuildCascadeCase());
  }
  for (MaterialParticlesSettings& material : count_case.materials) {
    material.max_particle_count = 1024;
  }
  return count_case;
}

CountCase BuildCrowdCountCase() {
  CountCase count_case;
  count_case.name = "crowd";
  count_case.materials = {BuildSixMaterials()[0]};
  count_case.materials[0].max_particle_count = 1024;
  count_case.particles_of_material.push_back(BuildCrowdCase());
  return count_case;
}

CountCase BuildCloudCountCase() {
  CountCase count_case;
  count_case.name = "drawn cloud with snow";
  count_case.max_added_per_try = 16384;
  const std::array<MaterialParticlesSettings, 6> six_materials = BuildSixMaterials();
  count_case.materials = {six_materials[0], six_materials[2]};
  for (MaterialParticlesSettings& material : count_case.materials) {
    material.max_particle_count = 16384;
  }
  SplitMix64 generator{.state = kTestSeed};
  count_case.particles_of_material.push_back(BuildDrawnParticles(generator, 200, false));
  count_case.particles_of_material.push_back(BuildDrawnParticles(generator, 50, true));
  return count_case;
}

// What a run of passes gave: the result of each pass, and the committed snapshot after it.
struct PassHistory {
  std::vector<AdjustParticleCountResult> results;
  std::vector<ParticlesSnapshot> snapshots;
};

struct PassRun {
  std::uint32_t max_blocks_per_range = 0;  // 0: the grid in one range.
  int pass_count = 0;
};

// Adds the particles of every material to a try, groups them on `grid` and commits.
std::expected<void, ParticlesFailure>
ApplyFirstCommit(Particles& particles, const grid::StaggeredGrid& grid, const CountCase& count_case) {
  std::expected<ParticlesTry, ParticlesFailure> first = BuildTry(particles);
  if (!first.has_value()) {
    return std::unexpected(first.error());
  }
  for (std::size_t material = 0; material < count_case.materials.size(); ++material) {
    const NewParticlesArrays arrays = BuildNewParticlesArrays(count_case.particles_of_material[material]);
    NewParticles new_particles = arrays.ToNewParticles();
    const std::vector<Mat3> springy_deformation(
        count_case.particles_of_material[material].size(),
        Mat3{.xx = 1, .xy = 0, .xz = 0, .yx = 0, .yy = 1, .yz = 0, .zx = 0, .zy = 0, .zz = 1}
    );
    const std::vector<double> permanent_volume_change(count_case.particles_of_material[material].size(), 0.0);
    if (count_case.materials[material].extra_fields.has_springy_deformation) {
      new_particles.springy_deformation = springy_deformation;
      new_particles.permanent_volume_change = permanent_volume_change;
    }
    if (const auto added = AddParticles(*first, material, new_particles, AddReason::kFromSource); !added.has_value()) {
      return std::unexpected(added.error());
    }
  }
  if (const auto grouped = GroupParticlesByBlock(*first, grid); !grouped.has_value()) {
    return std::unexpected(grouped.error());
  }
  return CommitTry(particles, std::move(*first), 0.5);
}

// Runs the passes of `run` of the count rule on the processor `run_on`, as ApplyCommittedCountPass does.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
PassHistory BuildPassHistory(RunOn run_on, const CountCase& count_case, const PassRun& run) {
  PassHistory record;
  const Grid built_grid =
      count_case.name == "crowd" ? BuildBigCellsGrid(kVersion, run_on) : BuildCascadeGrid(0, kVersion, run_on);
  EXPECT_TRUE(built_grid.has_value());
  if (!built_grid.has_value()) {
    return record;
  }
  const grid::StaggeredGrid& grid = built_grid->grid;
  std::expected<SizedParticles, ParticlesFailure> built =
      BuildMaterialsOn(run_on, count_case.materials, count_case.max_added_per_try);
  EXPECT_TRUE(built.has_value());
  if (!built.has_value()) {
    return record;
  }
  EXPECT_TRUE(ApplyFirstCommit(built->particles, grid, count_case).has_value());
  const std::uint32_t max_blocks = run.max_blocks_per_range == 0 ? grid.counts().cell_blocks : run.max_blocks_per_range;
  std::expected<std::vector<grid::CellBlockRange>, grid::GridFailure> ranges = grid::BuildRanges(grid, max_blocks);
  EXPECT_TRUE(ranges.has_value());
  if (!ranges.has_value()) {
    return record;
  }
  for (int pass = 1; pass <= run.pass_count; ++pass) {
    const std::expected<AdjustParticleCountResult, ParticlesFailure> total =
        ApplyCommittedCountPass(built->particles, grid, *ranges, 0.5 + pass);
    EXPECT_TRUE(total.has_value()) << "pass " << pass;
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

// Checks that `actual` has the passes of `expected`: the counts and the snapshots to the bit, the energies within the
// tolerance of design 6.6.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
void CheckSameHistory(const PassHistory& expected, const PassHistory& actual, const std::string& label) {
  ASSERT_EQ(actual.results.size(), expected.results.size()) << label;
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

// Writes the digest of the last snapshot's ids, masses, positions, size levels and merge_wait_passes of material 0, and
// of the counts of every pass: a wrong place, id or value changes at least one.
void WriteHistoryDigest(const std::string& name, const PassHistory& history) {
  std::vector<std::uint64_t> counts;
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
  }
  WriteResultDigest(name + " counts", std::span<const std::uint64_t>(counts));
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

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(AdjustParticleCount, OnGpu_SameBytesAsCpu) {
  struct Run {
    CountCase count_case;
    PassRun pass_run;
  };
  std::vector<Run> runs;
  for (const std::size_t material_count : {std::size_t{1}, std::size_t{2}}) {
    runs.push_back(
        {.count_case = BuildCascadeCountCase(material_count), .pass_run = {.max_blocks_per_range = 0, .pass_count = 17}}
    );
    runs.push_back(
        {.count_case = BuildCascadeCountCase(material_count), .pass_run = {.max_blocks_per_range = 3, .pass_count = 17}}
    );
  }
  runs.push_back({.count_case = BuildCrowdCountCase(), .pass_run = {.max_blocks_per_range = 0, .pass_count = 2}});
  runs.push_back({.count_case = BuildCloudCountCase(), .pass_run = {.max_blocks_per_range = 0, .pass_count = 3}});
  for (const Run& run : runs) {
    const std::string label =
        run.count_case.name + ", " + std::to_string(run.pass_run.max_blocks_per_range) + " blocks a range";
    const PassHistory on_cpu = BuildPassHistory(RunOn::kCpu, run.count_case, run.pass_run);
    const PassHistory on_gpu = BuildPassHistory(RunOn::kGpu, run.count_case, run.pass_run);
    CheckSameHistory(on_cpu, on_gpu, label);
    WriteHistoryDigest("AdjustParticleCount OnGpu " + label, on_gpu);
  }
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(AdjustParticleCount, TwiceOnSameInput_SameBytes) {
  const CountCase count_case = BuildCascadeCountCase(2);
  const PassRun run = {.max_blocks_per_range = 0, .pass_count = 17};
  const PassHistory first = BuildPassHistory(RunOn::kGpu, count_case, run);
  const PassHistory second = BuildPassHistory(RunOn::kGpu, count_case, run);
  ASSERT_EQ(first.results.size(), second.results.size());
  for (std::size_t pass = 0; pass < first.results.size(); ++pass) {
    // Two runs on one processor give the same bytes, the energies included.
    EXPECT_EQ(first.results[pass].kinetic_energy_lost, second.results[pass].kinetic_energy_lost) << pass;
    EXPECT_EQ(first.results[pass].kinetic_energy_change, second.results[pass].kinetic_energy_change) << pass;
    EXPECT_EQ(FindFirstSnapshotDifference(first.snapshots[pass], second.snapshots[pass]), std::string{}) << pass;
  }
}

// One failure of a pass over the cascade case, on `run_on`, as the failure the pass reports.
struct FailureCase {
  std::size_t max_added_per_try = kRoom;
  bool is_second_call = false;
  bool is_grid_on_other_processor = false;
};

// NOLINTBEGIN(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
std::expected<AdjustParticleCountResult, ParticlesFailure>
ApplyFailureCase(RunOn run_on, const FailureCase& failure_case) {
  CountCase count_case = BuildCascadeCountCase(1);
  count_case.max_added_per_try = failure_case.max_added_per_try;
  const Grid built_grid = BuildCascadeGrid(0, kVersion, run_on);
  const Grid other_grid = BuildCascadeGrid(0, kVersion, run_on == RunOn::kCpu ? RunOn::kGpu : RunOn::kCpu);
  EXPECT_TRUE(built_grid.has_value());
  EXPECT_TRUE(other_grid.has_value());
  std::expected<SizedParticles, ParticlesFailure> built =
      BuildMaterialsOn(run_on, count_case.materials, count_case.max_added_per_try);
  EXPECT_TRUE(built.has_value());
  if (!built_grid.has_value() || !other_grid.has_value() || !built.has_value()) {
    return std::unexpected(ParticlesFailure{.error = ParticlesError::kInternalFault});
  }
  // A room of 16 holds the 12 particles of the first commit and is smaller than the 64 descendants of the pass.
  EXPECT_TRUE(ApplyFirstCommit(built->particles, built_grid->grid, count_case).has_value());
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(built->particles);
  EXPECT_TRUE(particles_try.has_value());
  if (!particles_try.has_value()) {
    return std::unexpected(ParticlesFailure{.error = ParticlesError::kInternalFault});
  }
  EXPECT_TRUE(GroupParticlesByBlock(*particles_try, built_grid->grid).has_value());
  const grid::StaggeredGrid& call_grid = failure_case.is_grid_on_other_processor ? other_grid->grid : built_grid->grid;
  const grid::CellBlockRange all_blocks = built_grid->grid.all_blocks();
  if (failure_case.is_second_call) {
    EXPECT_TRUE(AdjustParticleCount(*particles_try, call_grid, all_blocks).has_value());
  }
  return AdjustParticleCount(*particles_try, call_grid, all_blocks);
}
// NOLINTEND(readability-function-cognitive-complexity)

// The failures of a pass are the CPU's: a room too small for the 64 descendants, a second call over the adjusted
// blocks, and a grid on the other processor.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(AdjustParticleCount, FailuresOnGpu_AreTheFailuresOnCpu) {
  const std::array<FailureCase, 3> failure_cases = {
      FailureCase{.max_added_per_try = 16},
      FailureCase{.is_second_call = true},
      FailureCase{.is_grid_on_other_processor = true},
  };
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
  }
}

// A run of `length` particles of one cell: three classes by flags and plate side, ids ascending, every sixth particle
// the size of the cell.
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
  EXPECT_GT(cpu_chunk_count, 60U);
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
}

}  // namespace
}  // namespace fluidity::particles
