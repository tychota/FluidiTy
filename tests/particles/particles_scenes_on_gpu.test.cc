// Needs a CUDA GPU: label gpu. Built in the CUDA container, run only on a machine with a GPU.

#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/mat3.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/testing/base_support.h"
#include "fluidity/base/vec3.h"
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

// The scenes of particles_scenes.test.cc run on the GPU and on the CPU from the same committed state, which is built
// on the CPU, written to a snapshot and built again on each processor. The steps that change positions and velocities
// are host loops over the arrays of a try, so on the GPU a scene runs its grouping, its checks and its count passes:
//   1. The cloud of 200 particles: the grouping again, then CheckParticles and ComputeAmounts, which give the same bits
//      as on the CPU, and the same committed snapshot.
//   2. The three-level cascade, one pass on each grid with a snapshot round trip between the passes: the same counts
//   and
//      the same snapshot after every pass.
//   3. The six materials, 50 particles each, 20 count passes: the same snapshot after every pass, snow and the springy
//      solid keep their 50 particles, and a try rejected in pass 10 leaves the committed snapshot unchanged.
// The snapshots are compared by their bytes, as the other GPU tests of the count rule do: the same operations run in
// the same order on both processors. A digest of what each test checked goes to the result file.

namespace fluidity::particles {
namespace {

using Grid = std::expected<grid::TestGrid, grid::GridFailure>;

constexpr grid::GridVersion kVersion{.value = 1};
constexpr grid::GridVersion kSecondVersion{.value = 2};
constexpr grid::GridVersion kThirdVersion{.value = 3};
constexpr double kStartTime = 0.25;  // s.
constexpr double kDyadicMass = 1.0 / 1024.0;  // kg, 2^-10.
constexpr double kDyadicRestVolume = 1.0 / 1024.0;  // m3, 2^-10.
constexpr std::size_t kCascadeRoom = 128;
constexpr std::size_t kParticlesEach = 50;
constexpr std::size_t kSixMaterialsRoom = 1024;
constexpr std::size_t kPassCount = 20;
constexpr std::size_t kRejectedTryPass = 10;
constexpr std::size_t kSnowIndex = 2;
constexpr std::size_t kSpringySolidIndex = 3;

// The committed state a scene starts from, built on the CPU: its snapshot and the materials it was built for.
struct StartState {
  ParticlesSnapshot snapshot;
  std::vector<MaterialParticlesSettings> materials;
  std::size_t room = 0;
};

// Builds the particles of `start` on `run_on`, grouped as the snapshot says, on `cpu_grid`.
RestoredParticles BuildFromStart(const StartState& start, RunOn run_on, const grid::StaggeredGrid& cpu_grid) {
  return BuildRestoredParticles(start.materials, start.room, kTestGridCellBlocks, run_on, start.snapshot, cpu_grid);
}

// Says whether two amounts have the same bits.
bool ComputeAreSameBits(const ParticleAmounts& left, const ParticleAmounts& right) {
  return std::bit_cast<std::uint64_t>(left.mass) == std::bit_cast<std::uint64_t>(right.mass)
      && std::bit_cast<std::uint64_t>(left.rest_volume) == std::bit_cast<std::uint64_t>(right.rest_volume)
      && std::bit_cast<std::uint64_t>(left.current_volume) == std::bit_cast<std::uint64_t>(right.current_volume)
      && std::bit_cast<std::uint64_t>(left.momentum.x) == std::bit_cast<std::uint64_t>(right.momentum.x)
      && std::bit_cast<std::uint64_t>(left.momentum.y) == std::bit_cast<std::uint64_t>(right.momentum.y)
      && std::bit_cast<std::uint64_t>(left.momentum.z) == std::bit_cast<std::uint64_t>(right.momentum.z);
}

// The amounts of material 0, committed, over every block of `grid`.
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

// The numbers of one amount, for a digest.
std::vector<double> ToNumbers(const ParticleAmounts& amounts) {
  return {
      amounts.mass,
      amounts.rest_volume,
      amounts.current_volume,
      amounts.momentum.x,
      amounts.momentum.y,
      amounts.momentum.z,
  };
}

// What one run of a scene gave on one processor: the committed snapshot and the amounts of material 0 after each call.
struct SceneRun {
  std::vector<ParticlesSnapshot> snapshots;
  std::vector<ParticleAmounts> amounts;
};

// Checks that `on_gpu` holds the snapshots and the amounts of `on_cpu`, to the bit.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
void CheckSameRun(const SceneRun& on_cpu, const SceneRun& on_gpu) {
  ASSERT_EQ(on_gpu.snapshots.size(), on_cpu.snapshots.size());
  ASSERT_EQ(on_gpu.amounts.size(), on_cpu.amounts.size());
  for (std::size_t call = 0; call < on_cpu.snapshots.size(); ++call) {
    EXPECT_EQ(FindFirstSnapshotDifference(on_cpu.snapshots[call], on_gpu.snapshots[call]), std::string{})
        << "call " << call;
    EXPECT_TRUE(ComputeAreSameBits(on_gpu.amounts[call], on_cpu.amounts[call])) << "call " << call;
  }
}

// Writes the digest of the amounts after every call and of the last snapshot's ids, masses and positions of material 0.
void WriteRunDigest(const std::string& name, const SceneRun& run) {
  std::vector<double> numbers;
  for (const ParticleAmounts& amounts : run.amounts) {
    const std::vector<double> next = ToNumbers(amounts);
    numbers.insert(numbers.end(), next.begin(), next.end());
  }
  WriteResultDigest(name + " amounts", std::span<const double>(numbers));
  if (run.snapshots.empty()) {
    return;
  }
  const ParticlesSnapshot::Material& material = run.snapshots.back().materials[0];
  WriteResultDigest(name + " ids", std::span<const std::uint64_t>(material.id));
  WriteResultDigest(name + " mass", std::span<const double>(material.mass));
  WriteResultDigest(name + " position", std::span<const Vec3>(material.position));
}

// Scene 1: the cloud.

StartState BuildCloudStart(const grid::StaggeredGrid& cpu_grid) {
  const std::array<MaterialParticlesSettings, 1> materials = {
      MaterialParticlesSettings{.material_id = 1, .max_particle_count = kTestMaxParticleCount},
  };
  std::expected<TestParticles, ParticlesFailure> built =
      BuildTestParticles(materials, kCloudParticleCount, kTestGridCellBlocks);
  EXPECT_TRUE(built.has_value());
  // Power-of-two mass and rest volume: a regroup changes the per-block partial sums, and with dyadic values every order
  // of the sum is exact, so the totals keep their bits.
  std::vector<TestParticle> cloud = BuildCloud(cpu_grid.tables(RunOn::kCpu));
  for (TestParticle& particle : cloud) {
    particle.mass = kDyadicMass;
    particle.rest_volume = kDyadicRestVolume;
  }
  const NewParticlesArrays arrays = BuildNewParticlesArrays(cloud);
  std::expected<ParticlesTry, ParticlesFailure> first = BuildTry(built->particles);
  EXPECT_TRUE(first.has_value());
  EXPECT_TRUE(AddParticles(*first, 0, arrays.ToNewParticles(), AddReason::kFromSource).has_value());
  EXPECT_TRUE(GroupParticlesByBlock(*first, cpu_grid).has_value());
  EXPECT_TRUE(CommitTry(built->particles, std::move(*first), kStartTime).has_value());
  std::expected<ParticlesSnapshot, ParticlesFailure> snapshot = ReadSnapshot(built->particles, SnapshotFields{});
  EXPECT_TRUE(snapshot.has_value());
  return StartState{
      .snapshot = std::move(*snapshot),
      .materials = {materials.begin(), materials.end()},
      .room = kCloudParticleCount,
  };
}

// Checks the committed particles of `particles` and adds their amounts and snapshot to `run`.
void ApplyCheckAndRecord(SceneRun& run, const Particles& particles, const grid::StaggeredGrid& grid) {
  EXPECT_TRUE(CheckParticles(particles, grid.all_blocks()).has_value());
  run.amounts.push_back(ReadAmounts(particles, grid));
  std::expected<ParticlesSnapshot, ParticlesFailure> snapshot = ReadSnapshot(particles, SnapshotFields{});
  EXPECT_TRUE(snapshot.has_value());
  if (snapshot.has_value()) {
    run.snapshots.push_back(std::move(*snapshot));
  }
}

// Runs the grouping again on `run_on`, checks the particles and reads the amounts and the snapshot.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
SceneRun BuildCloudRunOn(RunOn run_on, const StartState& start, const grid::StaggeredGrid& cpu_grid) {
  SceneRun run;
  Grid grid = BuildCentreSplitGrid(kVersion, run_on);
  RestoredParticles restored = BuildFromStart(start, run_on, cpu_grid);
  EXPECT_TRUE(grid.has_value());
  EXPECT_TRUE(restored.particles.has_value());
  if (!grid.has_value() || !restored.particles.has_value()) {
    return run;
  }
  Particles& particles = *restored.particles;
  ApplyCheckAndRecord(run, particles, grid->grid);
  {
    std::expected<ParticlesTry, ParticlesFailure> regroup = BuildTry(particles);
    EXPECT_TRUE(regroup.has_value());
    EXPECT_TRUE(GroupParticlesByBlock(*regroup, grid->grid).has_value());
    EXPECT_TRUE(CommitTry(particles, std::move(*regroup), kStartTime + 0.002).has_value());
  }
  ApplyCheckAndRecord(run, particles, grid->grid);
  return run;
}

TEST(ParticlesScenes, CloudOnGpu_SameBytesAsCpu) {
  const Grid cpu_grid = BuildCentreSplitGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(cpu_grid.has_value());
  const StartState start = BuildCloudStart(cpu_grid->grid);
  const SceneRun on_cpu = BuildCloudRunOn(RunOn::kCpu, start, cpu_grid->grid);
  const SceneRun on_gpu = BuildCloudRunOn(RunOn::kGpu, start, cpu_grid->grid);
  CheckSameRun(on_cpu, on_gpu);
  ASSERT_EQ(on_gpu.amounts.size(), 2U);
  EXPECT_EQ(std::bit_cast<std::uint64_t>(on_gpu.amounts[1].mass), std::bit_cast<std::uint64_t>(on_gpu.amounts[0].mass));
  WriteRunDigest("Scenes cloud on the GPU", on_gpu);
}

// Scene 2: the cascade.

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

StartState BuildCascadeStart(const grid::StaggeredGrid& cpu_grid_a) {
  MaterialParticlesSettings liquid = BuildSixMaterials()[0];
  liquid.max_particle_count = 1024;
  const std::array<MaterialParticlesSettings, 1> materials = {liquid};
  std::expected<TestParticles, ParticlesFailure> built =
      BuildTestParticles(materials, kCascadeRoom, kTestGridCellBlocks);
  EXPECT_TRUE(built.has_value());
  std::expected<ParticlesTry, ParticlesFailure> first = BuildTry(built->particles);
  EXPECT_TRUE(first.has_value());
  const NewParticlesArrays arrays = BuildNewParticlesArrays(BuildLevelTwoCloud());
  EXPECT_TRUE(AddParticles(*first, 0, arrays.ToNewParticles(), AddReason::kFromSource).has_value());
  EXPECT_TRUE(GroupParticlesByBlock(*first, cpu_grid_a).has_value());
  EXPECT_TRUE(CommitTry(built->particles, std::move(*first), 1.0).has_value());
  std::expected<ParticlesSnapshot, ParticlesFailure> snapshot = ReadSnapshot(built->particles, SnapshotFields{});
  EXPECT_TRUE(snapshot.has_value());
  return StartState{
      .snapshot = std::move(*snapshot),
      .materials = {materials.begin(), materials.end()},
      .room = kCascadeRoom,
  };
}

// The grids of the cascade on one processor, steps A, B and C.
struct CascadeGrids {
  Grid grid_a;
  Grid grid_b;
  Grid grid_c;
};

CascadeGrids BuildCascadeGridsOn(RunOn run_on) {
  return CascadeGrids{
      .grid_a = BuildCascadeGrid(0, kVersion, run_on),
      .grid_b = BuildCascadeGrid(1, kSecondVersion, run_on),
      .grid_c = BuildCascadeGrid(2, kThirdVersion, run_on),
  };
}

// Runs the four passes A to B, B to C, C to B and B to A on `run_on`, with the particles written to a snapshot and
// built again on the processor between the passes. The counts of each pass are checked against the passes of the CPU
// test. NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
SceneRun BuildCascadeRunOn(RunOn run_on, const StartState& start, const CascadeGrids& cpu_grids) {
  SceneRun run;
  const CascadeGrids grids = BuildCascadeGridsOn(run_on);
  EXPECT_TRUE(grids.grid_a.has_value());
  EXPECT_TRUE(grids.grid_b.has_value());
  EXPECT_TRUE(grids.grid_c.has_value());
  if (!grids.grid_a.has_value() || !grids.grid_b.has_value() || !grids.grid_c.has_value()) {
    return run;
  }
  struct Pass {
    const grid::StaggeredGrid* grid;
    const grid::StaggeredGrid* cpu_grid;
    std::size_t split_count;
    std::size_t merged_group_count;
    std::size_t particle_count;
  };
  const std::array<Pass, 4> passes = {
      Pass{
          .grid = &grids.grid_b->grid,
          .cpu_grid = &cpu_grids.grid_b->grid,
          .split_count = 0,
          .merged_group_count = 8,
          .particle_count = 8,
      },
      Pass{
          .grid = &grids.grid_c->grid,
          .cpu_grid = &cpu_grids.grid_c->grid,
          .split_count = 0,
          .merged_group_count = 1,
          .particle_count = 1,
      },
      Pass{
          .grid = &grids.grid_b->grid,
          .cpu_grid = &cpu_grids.grid_b->grid,
          .split_count = 1,
          .merged_group_count = 0,
          .particle_count = 8,
      },
      Pass{
          .grid = &grids.grid_a->grid,
          .cpu_grid = &cpu_grids.grid_a->grid,
          .split_count = 8,
          .merged_group_count = 0,
          .particle_count = 64,
      },
  };
  std::unique_ptr<RestoredParticles> restored =
      std::make_unique<RestoredParticles>(BuildFromStart(start, run_on, cpu_grids.grid_a->grid));
  EXPECT_TRUE(restored->particles.has_value());
  double time = 1.0;
  for (std::size_t pass_index = 0; pass_index < passes.size(); ++pass_index) {
    if (!restored->particles.has_value()) {
      return run;
    }
    const Pass& pass = passes[pass_index];
    Particles& particles = *restored->particles;
    time += 1.0;
    const std::array<grid::CellBlockRange, 1> all_blocks = {pass.grid->all_blocks()};
    const std::expected<AdjustParticleCountResult, ParticlesFailure> result =
        ApplyCommittedCountPass(particles, *pass.grid, all_blocks, time);
    EXPECT_TRUE(result.has_value()) << "pass " << pass_index;
    if (!result.has_value()) {
      return run;
    }
    EXPECT_EQ(result->split_count, pass.split_count) << "pass " << pass_index;
    EXPECT_EQ(result->merged_group_count, pass.merged_group_count) << "pass " << pass_index;
    EXPECT_EQ(particles.particle_count(0), pass.particle_count) << "pass " << pass_index;
    EXPECT_TRUE(CheckParticles(particles, pass.grid->all_blocks()).has_value());
    run.amounts.push_back(ReadAmounts(particles, *pass.grid));
    std::expected<ParticlesSnapshot, ParticlesFailure> snapshot = ReadSnapshot(particles, SnapshotFields{});
    EXPECT_TRUE(snapshot.has_value());
    if (!snapshot.has_value()) {
      return run;
    }
    RestoredParticles next =
        BuildRestoredParticles(start.materials, start.room, kTestGridCellBlocks, run_on, *snapshot, *pass.cpu_grid);
    run.snapshots.push_back(std::move(*snapshot));
    restored.reset();
    restored = std::make_unique<RestoredParticles>(std::move(next));
  }
  return run;
}

TEST(ParticlesScenes, CascadeOnGpu_SameBytesAsCpu) {
  CascadeGrids cpu_grids = BuildCascadeGridsOn(RunOn::kCpu);
  ASSERT_TRUE(cpu_grids.grid_a.has_value());
  ASSERT_TRUE(cpu_grids.grid_b.has_value());
  ASSERT_TRUE(cpu_grids.grid_c.has_value());
  const StartState start = BuildCascadeStart(cpu_grids.grid_a->grid);
  const SceneRun on_cpu = BuildCascadeRunOn(RunOn::kCpu, start, cpu_grids);
  const SceneRun on_gpu = BuildCascadeRunOn(RunOn::kGpu, start, cpu_grids);
  CheckSameRun(on_cpu, on_gpu);
  ASSERT_EQ(on_gpu.snapshots.size(), 4U);
  WriteRunDigest("Scenes cascade on the GPU", on_gpu);
}

// Scene 3: the six materials.

StartState BuildSixMaterialsStart(const grid::StaggeredGrid& cpu_grid) {
  const std::array<MaterialParticlesSettings, 6> materials = BuildSixMaterials();
  std::expected<TestParticles, ParticlesFailure> built =
      BuildTestParticles(materials, kSixMaterialsRoom, kTestGridCellBlocks);
  EXPECT_TRUE(built.has_value());
  EXPECT_TRUE(ApplyAddOfEveryMaterial(built->particles, cpu_grid, kParticlesEach).has_value());
  std::expected<ParticlesSnapshot, ParticlesFailure> snapshot = ReadSnapshot(built->particles, SnapshotFields{});
  EXPECT_TRUE(snapshot.has_value());
  return StartState{
      .snapshot = std::move(*snapshot),
      .materials = {materials.begin(), materials.end()},
      .room = kSixMaterialsRoom,
  };
}

// Runs kPassCount count passes on `run_on`, and in pass kRejectedTryPass first a try that is rejected after its
// count call, whose committed snapshot must stay as it was.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
SceneRun BuildSixMaterialsRunOn(RunOn run_on, const StartState& start, const grid::StaggeredGrid& cpu_grid) {
  SceneRun run;
  Grid grid = BuildCentreSplitGrid(kVersion, run_on);
  RestoredParticles restored = BuildFromStart(start, run_on, cpu_grid);
  EXPECT_TRUE(grid.has_value());
  EXPECT_TRUE(restored.particles.has_value());
  if (!grid.has_value() || !restored.particles.has_value()) {
    return run;
  }
  Particles& particles = *restored.particles;
  const std::array<grid::CellBlockRange, 1> all_blocks = {grid->grid.all_blocks()};
  for (std::size_t pass = 1; pass <= kPassCount; ++pass) {
    if (pass == kRejectedTryPass) {
      const std::expected<ParticlesSnapshot, ParticlesFailure> before = ReadSnapshot(particles, SnapshotFields{});
      EXPECT_TRUE(before.has_value());
      {
        std::expected<ParticlesTry, ParticlesFailure> rejected_try = BuildTry(particles);
        EXPECT_TRUE(rejected_try.has_value());
        EXPECT_TRUE(GroupParticlesByBlock(*rejected_try, grid->grid).has_value());
        EXPECT_TRUE(AdjustParticleCount(*rejected_try, grid->grid, grid->grid.all_blocks()).has_value());
        RejectTry(particles, std::move(*rejected_try));
      }
      const std::expected<ParticlesSnapshot, ParticlesFailure> after = ReadSnapshot(particles, SnapshotFields{});
      EXPECT_TRUE(after.has_value());
      if (before.has_value() && after.has_value()) {
        EXPECT_EQ(FindFirstSnapshotDifference(*before, *after), std::string{});
      }
    }
    const std::expected<AdjustParticleCountResult, ParticlesFailure> result =
        ApplyCommittedCountPass(particles, grid->grid, all_blocks, kStartTime + static_cast<double>(pass));
    EXPECT_TRUE(result.has_value()) << "pass " << pass;
    EXPECT_TRUE(CheckParticles(particles, grid->grid.all_blocks()).has_value()) << "pass " << pass;
    EXPECT_EQ(particles.particle_count(kSnowIndex), kParticlesEach) << "pass " << pass;
    EXPECT_EQ(particles.particle_count(kSpringySolidIndex), kParticlesEach) << "pass " << pass;
    run.amounts.push_back(ReadAmounts(particles, grid->grid));
    std::expected<ParticlesSnapshot, ParticlesFailure> snapshot = ReadSnapshot(particles, SnapshotFields{});
    EXPECT_TRUE(snapshot.has_value());
    if (snapshot.has_value()) {
      run.snapshots.push_back(std::move(*snapshot));
    }
  }
  return run;
}

TEST(ParticlesScenes, SixMaterialsOnGpu_SameBytesAsCpu) {
  const Grid cpu_grid = BuildCentreSplitGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(cpu_grid.has_value());
  const StartState start = BuildSixMaterialsStart(cpu_grid->grid);
  const SceneRun on_cpu = BuildSixMaterialsRunOn(RunOn::kCpu, start, cpu_grid->grid);
  const SceneRun on_gpu = BuildSixMaterialsRunOn(RunOn::kGpu, start, cpu_grid->grid);
  CheckSameRun(on_cpu, on_gpu);
  ASSERT_EQ(on_gpu.snapshots.size(), kPassCount);
  WriteRunDigest("Scenes six materials on the GPU", on_gpu);
}

}  // namespace
}  // namespace fluidity::particles
