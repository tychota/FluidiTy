// Needs a CUDA GPU: label gpu. Built in the CUDA container, run only on a machine with a GPU.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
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
#include "fluidity/base/testing/base_support.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/find_cell_at.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/particles/add_particles.h"
#include "fluidity/particles/group_particles_by_block.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particle_memory_estimate.h"
#include "fluidity/particles/particles.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/particles_storage.h"
#include "fluidity/particles/particles_try.h"
#include "fluidity/particles/testing/particles_support.h"

// Grouping runs on the GPU and on the CPU on the same particles, and the two give the same arrays, byte for byte: the
// cloud and the positions on and just below cell sides on the 5 grids of the support library, then the cloud twice, a
// second grouping in one try, and 1,000,000 particles. The arrays are compared by value: the structs of three and nine
// doubles are flattened to doubles, never compared as memory.

namespace fluidity::particles {
namespace {

constexpr grid::GridVersion kVersion{.value = 1};
constexpr std::size_t kMaxAddedPerTry = 512;
constexpr std::size_t kMillion = 1'000'000;

// The arrays of material 0 after a grouping, as values.
struct GroupedValues {
  std::vector<std::uint64_t> id;
  std::vector<double> position;
  std::vector<double> position_when_grouped;
  std::vector<double> velocity_for_next_step;
  std::vector<double> fitted_velocity_change;
  std::vector<double> mass;
  std::vector<double> rest_volume;
  std::vector<double> volume_ratio;
  std::vector<std::uint8_t> flags;
  std::vector<std::uint8_t> size_level;
  std::vector<std::uint8_t> merge_wait_passes;
  std::vector<std::uint64_t> group_begin;
  std::vector<std::uint32_t> cell_begin;
};

// The run memory comes first so it outlives the particles.
struct SizedParticles {
  RunMemory run_memory;
  Particles particles;
};

// NOLINTBEGIN(bugprone-easily-swappable-parameters): a particle limit and an added limit, as the callers name them.
std::expected<SizedParticles, ParticlesFailure>
BuildLiquidOn(RunOn run_on, std::size_t max_particle_count, std::size_t max_added_per_try) {
  const MaterialParticlesSettings liquid = {.material_id = 1, .max_particle_count = max_particle_count};
  const std::array<MaterialParticlesSettings, 1> materials = {liquid};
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
// NOLINTEND(bugprone-easily-swappable-parameters)

std::vector<double> BuildFlatVectors(const std::vector<Vec3>& values) {
  std::vector<double> flat;
  for (const Vec3& value : values) {
    flat.insert(flat.end(), {value.x, value.y, value.z});
  }
  return flat;
}

std::vector<double> BuildFlatMatrices(const std::vector<Mat3>& values) {
  std::vector<double> flat;
  for (const Mat3& value : values) {
    flat.insert(flat.end(), {value.xx, value.xy, value.xz, value.yx, value.yy, value.yz, value.zx, value.zy, value.zz});
  }
  return flat;
}

template <typename Value>
std::vector<Value> ReadValues(const Buffer<Value>& buffer, std::size_t count) {
  std::vector<Value> values(count);
  if (count != 0) {
    EXPECT_TRUE(ReadBuffer(buffer, 0, std::span<Value>(values)).has_value());
  }
  return values;
}

std::vector<std::uint8_t> ReadSizeLevels(const Buffer<ParticleSizeLevel>& buffer, std::size_t count) {
  std::vector<std::uint8_t> size_levels;
  for (const ParticleSizeLevel size_level : ReadValues(buffer, count)) {
    size_levels.push_back(static_cast<std::uint8_t>(size_level));
  }
  return size_levels;
}

// Reads the try's buffers of material 0 after a grouping: `count` particles in `block_count` blocks.
GroupedValues ReadGroupedValues(const Particles& particles, std::size_t count, std::size_t block_count) {
  const MaterialStorage& arrays = ToStorage(particles).arrays[0];
  return {
      .id = ReadValues(arrays.id.for_try, count),
      .position = BuildFlatVectors(ReadValues(arrays.position.for_try, count)),
      .position_when_grouped = BuildFlatVectors(ReadValues(arrays.position_when_grouped.for_try, count)),
      .velocity_for_next_step = BuildFlatVectors(ReadValues(arrays.velocity_for_next_step.for_try, count)),
      .fitted_velocity_change = BuildFlatMatrices(ReadValues(arrays.fitted_velocity_change.for_try, count)),
      .mass = ReadValues(arrays.mass.for_try, count),
      .rest_volume = ReadValues(arrays.rest_volume.for_try, count),
      .volume_ratio = ReadValues(arrays.volume_ratio.for_try, count),
      .flags = ReadValues(arrays.flags.for_try, count),
      .size_level = ReadSizeLevels(arrays.size_level.for_try, count),
      .merge_wait_passes = ReadValues(arrays.merge_wait_passes.for_try, count),
      .group_begin = ReadValues(arrays.group_begin.for_try, block_count + 1),
      .cell_begin = ReadValues(arrays.cell_begin.for_try, block_count * grid::kCellPlacesPerBlock),
  };
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
void CheckSameValues(const GroupedValues& expected, const GroupedValues& found, const std::string& label) {
  EXPECT_EQ(expected.id, found.id) << label;
  EXPECT_EQ(expected.position, found.position) << label;
  EXPECT_EQ(expected.position_when_grouped, found.position_when_grouped) << label;
  EXPECT_EQ(expected.velocity_for_next_step, found.velocity_for_next_step) << label;
  EXPECT_EQ(expected.fitted_velocity_change, found.fitted_velocity_change) << label;
  EXPECT_EQ(expected.mass, found.mass) << label;
  EXPECT_EQ(expected.rest_volume, found.rest_volume) << label;
  EXPECT_EQ(expected.volume_ratio, found.volume_ratio) << label;
  EXPECT_EQ(expected.flags, found.flags) << label;
  EXPECT_EQ(expected.size_level, found.size_level) << label;
  EXPECT_EQ(expected.merge_wait_passes, found.merge_wait_passes) << label;
  EXPECT_EQ(expected.group_begin, found.group_begin) << label;
  EXPECT_EQ(expected.cell_begin, found.cell_begin) << label;
}

// Writes the digest of the ids and the two tables, the numbers a wrong order shows in.
void WriteGroupingDigest(const std::string& name, const GroupedValues& values) {
  WriteResultDigest(name + " ids", std::span<const std::uint64_t>(values.id));
  WriteResultDigest(name + " group_begin", std::span<const std::uint64_t>(values.group_begin));
  WriteResultDigest(name + " cell_begin", std::span<const std::uint32_t>(values.cell_begin));
}

// What one grouping gave: the arrays, or the failure.
struct GroupingResult {
  std::expected<void, ParticlesFailure> result;
  GroupedValues values;
};

// Adds `particles` to a try on `run_on` and groups them on `test_grid`, which lives on the same processor.
GroupingResult BuildGroupingOfNewParticles(
    RunOn run_on,
    const grid::TestGrid& test_grid,
    std::span<const TestParticle> particles,
    std::size_t max_particle_count
) {
  std::expected<SizedParticles, ParticlesFailure> built =
      BuildLiquidOn(run_on, max_particle_count, std::max(particles.size(), kMaxAddedPerTry));
  EXPECT_TRUE(built.has_value());
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(built->particles);
  EXPECT_TRUE(particles_try.has_value());
  const NewParticlesArrays arrays = BuildNewParticlesArrays(particles);
  EXPECT_TRUE(AddParticles(*particles_try, 0, arrays.ToNewParticles(), AddReason::kFromSource).has_value());
  GroupingResult outcome{.result = GroupParticlesByBlock(*particles_try, test_grid.grid), .values = {}};
  if (outcome.result.has_value()) {
    outcome.values =
        ReadGroupedValues(built->particles, particles_try->particle_count(0), test_grid.grid.counts().cell_blocks);
  }
  return outcome;
}

struct NamedGrid {
  std::string name;
  grid::TestGrid cpu;
  grid::TestGrid gpu;
};

std::vector<NamedGrid> BuildFixtureGrids() {
  std::vector<NamedGrid> grids;
  const auto add = [&grids](
                       const char* name,
                       std::expected<grid::TestGrid, grid::GridFailure> on_cpu,
                       std::expected<grid::TestGrid, grid::GridFailure> on_gpu
                   ) {
    EXPECT_TRUE(on_cpu.has_value()) << name;
    EXPECT_TRUE(on_gpu.has_value()) << name;
    if (on_cpu.has_value() && on_gpu.has_value()) {
      grids.push_back({.name = name, .cpu = std::move(*on_cpu), .gpu = std::move(*on_gpu)});
    }
  };
  add("big cells", BuildBigCellsGrid(kVersion, RunOn::kCpu), BuildBigCellsGrid(kVersion, RunOn::kGpu));
  add("centre split", BuildCentreSplitGrid(kVersion, RunOn::kCpu), BuildCentreSplitGrid(kVersion, RunOn::kGpu));
  add("far split", BuildFarSplitGrid(kVersion, RunOn::kCpu), BuildFarSplitGrid(kVersion, RunOn::kGpu));
  add("cascade step 0", BuildCascadeGrid(0, kVersion, RunOn::kCpu), BuildCascadeGrid(0, kVersion, RunOn::kGpu));
  add("three blocks", BuildThreeBlockGrid(kVersion, RunOn::kCpu), BuildThreeBlockGrid(kVersion, RunOn::kGpu));
  return grids;
}

// The cloud and the positions on and just below cell sides of `named`.
std::vector<TestParticle> BuildParticlesOnGrid(const NamedGrid& named, const std::vector<TestParticle>& cloud) {
  std::vector<TestParticle> particles = cloud;
  for (const Vec3 position : BuildSideAndStepPositions(named.cpu)) {
    particles.push_back({.position = position, .mass = 0.001, .rest_volume = 0.001});
  }
  return particles;
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(GroupParticlesByBlock, OnGpu_SameBytesAsCpu) {
  const std::vector<NamedGrid> grids = BuildFixtureGrids();
  ASSERT_EQ(grids.size(), 5U);
  const std::vector<TestParticle> cloud = BuildCloud(grids[1].cpu.grid.tables(RunOn::kCpu));
  std::size_t grouped_grid_count = 0;
  for (const NamedGrid& named : grids) {
    const std::vector<TestParticle> particles = BuildParticlesOnGrid(named, cloud);
    for (const bool is_cloud_only : {true, false}) {
      const std::span<const TestParticle> used = is_cloud_only
          ? std::span<const TestParticle>(particles).first(cloud.size())
          : std::span<const TestParticle>(particles);
      const std::string label = named.name + (is_cloud_only ? ", the cloud" : ", the cloud and the side positions");
      const GroupingResult on_cpu = BuildGroupingOfNewParticles(RunOn::kCpu, named.cpu, used, kTestMaxParticleCount);
      const GroupingResult on_gpu = BuildGroupingOfNewParticles(RunOn::kGpu, named.gpu, used, kTestMaxParticleCount);
      ASSERT_EQ(on_cpu.result.has_value(), on_gpu.result.has_value()) << label;
      if (!on_cpu.result.has_value()) {
        EXPECT_EQ(on_gpu.result.error().error, on_cpu.result.error().error) << label;
        EXPECT_EQ(on_gpu.result.error().particle_id, on_cpu.result.error().particle_id) << label;
        continue;
      }
      grouped_grid_count += 1;
      CheckSameValues(on_cpu.values, on_gpu.values, label);
      WriteGroupingDigest("GroupParticlesByBlock on the GPU, " + label, on_gpu.values);
    }
  }
  EXPECT_GE(grouped_grid_count, 4U);
}

TEST(GroupParticlesByBlock, OnGpu_TwiceOnSameInput_SameBytes) {
  const auto built = BuildCentreSplitGrid(kVersion, RunOn::kGpu);
  ASSERT_TRUE(built.has_value());
  const auto on_cpu_grid = BuildCentreSplitGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(on_cpu_grid.has_value());
  const std::vector<TestParticle> cloud = BuildCloud(on_cpu_grid->grid.tables(RunOn::kCpu));
  const GroupingResult first = BuildGroupingOfNewParticles(RunOn::kGpu, *built, cloud, kTestMaxParticleCount);
  const GroupingResult second = BuildGroupingOfNewParticles(RunOn::kGpu, *built, cloud, kTestMaxParticleCount);
  ASSERT_TRUE(first.result.has_value());
  ASSERT_TRUE(second.result.has_value());
  CheckSameValues(first.values, second.values, "two groupings of the cloud");
  WriteGroupingDigest("GroupParticlesByBlock on the GPU, the cloud twice", second.values);
}

// The 1,000,000 liquid particles: uniform in the box of the centre-split grid, ids 1 to 1,000,000, speed along x equal
// to the id, mass and rest volume 0.001.
std::vector<TestParticle> BuildMillionParticles() {
  SplitMix64 generator{.state = kTestSeed};
  std::vector<TestParticle> particles;
  particles.reserve(kMillion);
  for (std::size_t index = 0; index < kMillion; ++index) {
    const double x = 16 * ComputeNextUnitDouble(generator);
    const double y = 8 * ComputeNextUnitDouble(generator);
    const double z = 8 * ComputeNextUnitDouble(generator);
    particles.push_back({
        .position = {.x = x, .y = y, .z = z},
        .mass = 0.001,
        .rest_volume = 0.001,
        .velocity = {.x = static_cast<double>(index + 1), .y = 0, .z = 0},
    });
  }
  return particles;
}

// The grouped particles are a permutation of the input that follows the stated order: keys never decrease along the
// arrays, ids ascend inside a cell place, group_begin ends at the count and every array followed its particle.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
void CheckGroupedOrder(const grid::TestGrid& cpu_grid, const GroupedValues& values) {
  const grid::GridTables tables = cpu_grid.grid.tables(RunOn::kCpu);
  ASSERT_EQ(values.id.size(), kMillion);
  ASSERT_EQ(values.group_begin.back(), kMillion);
  std::uint32_t previous_cell_place = 0;
  std::uint64_t previous_id = 0;
  for (std::size_t index = 0; index < kMillion; ++index) {
    const Vec3 position = {
        .x = values.position[(3 * index) + 0],
        .y = values.position[(3 * index) + 1],
        .z = values.position[(3 * index) + 2],
    };
    const std::uint32_t cell_place = grid::FindCellAt(tables, position).value;
    ASSERT_NE(cell_place, grid::kNoIndex) << index;
    ASSERT_GE(cell_place, previous_cell_place) << index;
    if (cell_place == previous_cell_place && index != 0) {
      ASSERT_GT(values.id[index], previous_id) << index;
    }
    ASSERT_EQ(values.velocity_for_next_step[3 * index], static_cast<double>(values.id[index])) << index;
    ASSERT_EQ(values.position_when_grouped[3 * index], values.position[3 * index]) << index;
    previous_cell_place = cell_place;
    previous_id = values.id[index];
  }
}

TEST(GroupParticlesByBlock, OnGpu_MillionParticles_TwiceSameBytes) {
  const auto gpu_grid = BuildCentreSplitGrid(kVersion, RunOn::kGpu);
  ASSERT_TRUE(gpu_grid.has_value());
  const auto cpu_grid = BuildCentreSplitGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(cpu_grid.has_value());
  const std::vector<TestParticle> particles = BuildMillionParticles();
  const GroupingResult first = BuildGroupingOfNewParticles(RunOn::kGpu, *gpu_grid, particles, kMillion);
  ASSERT_TRUE(first.result.has_value());
  CheckGroupedOrder(*cpu_grid, first.values);
  const GroupingResult second = BuildGroupingOfNewParticles(RunOn::kGpu, *gpu_grid, particles, kMillion);
  ASSERT_TRUE(second.result.has_value());
  CheckSameValues(first.values, second.values, "two groupings of 1,000,000 particles");
  WriteGroupingDigest("GroupParticlesByBlock on the GPU, 1,000,000 particles", second.values);
}

// The committed particles of material 0, in the order given (a reversed cloud), and their values.
struct CommittedCloud {
  std::vector<TestParticle> particles;
  std::vector<std::uint64_t> id;
};

CommittedCloud BuildReversedCloud(const grid::GridTables& tables) {
  std::vector<TestParticle> cloud = BuildCloud(tables);
  CommittedCloud committed;
  for (std::size_t index = cloud.size(); index > 0; --index) {
    committed.particles.push_back(cloud[index - 1]);
    committed.id.push_back(index);
  }
  return committed;
}

template <typename Value>
void WriteCommitted(const std::vector<Value>& values, Buffer<Value>& buffer) {
  if (buffer.size() != 0) {
    EXPECT_TRUE(WriteBuffer(std::span<const Value>(values), buffer, 0).has_value());
  }
}

// Writes the committed arrays of a liquid on either processor, with the speed along x equal to the id.
void ApplyCommittedCloud(Particles& particles, const CommittedCloud& committed) {
  const std::size_t count = committed.particles.size();
  ASSERT_TRUE(ApplyCommittedIdForTest(particles, 0, committed.id).has_value());
  MaterialStorage& arrays = ToStorage(particles).arrays[0];
  std::vector<Vec3> position(count);
  std::vector<Vec3> velocity(count);
  std::vector<Mat3> fitted_velocity_change(count);
  std::vector<double> mass(count);
  std::vector<double> rest_volume(count);
  const std::vector<double> volume_ratio(count, 1.0);
  const std::vector<std::uint8_t> flags(count, 0);
  const std::vector<std::uint8_t> merge_wait_passes(count, 0);
  std::vector<ParticleSizeLevel> size_level(count);
  for (std::size_t index = 0; index < count; ++index) {
    position[index] = committed.particles[index].position;
    velocity[index] = {.x = static_cast<double>(committed.id[index]), .y = 0, .z = 0};
    fitted_velocity_change[index] = committed.particles[index].fitted_velocity_change;
    mass[index] = committed.particles[index].mass;
    rest_volume[index] = committed.particles[index].rest_volume;
    size_level[index] = committed.particles[index].size_level;
  }
  WriteCommitted(position, arrays.position.committed);
  WriteCommitted(velocity, arrays.velocity_for_next_step.committed);
  WriteCommitted(fitted_velocity_change, arrays.fitted_velocity_change.committed);
  WriteCommitted(mass, arrays.mass.committed);
  WriteCommitted(rest_volume, arrays.rest_volume.committed);
  WriteCommitted(volume_ratio, arrays.volume_ratio.committed);
  WriteCommitted(flags, arrays.flags.committed);
  WriteCommitted(size_level, arrays.size_level.committed);
  WriteCommitted(merge_wait_passes, arrays.merge_wait_passes.committed);
}

// Groups twice in one try, on two different grids: the first grouping copies the committed values into the try's
// buffers in the order of the first grid, the second regroups those buffers in place in the order of the second grid,
// which is a different order, so no place keeps its particle.
struct TwiceGrouped {
  GroupedValues first;
  GroupedValues second;
  std::vector<double> committed_mass_after;
  std::vector<std::uint64_t> committed_id_after;
};

TwiceGrouped BuildTwiceGroupedInOneTry(
    RunOn run_on,
    const grid::TestGrid& first_grid,
    const grid::TestGrid& second_grid,
    const CommittedCloud& committed
) {
  std::expected<SizedParticles, ParticlesFailure> built = BuildLiquidOn(run_on, kTestMaxParticleCount, kMaxAddedPerTry);
  EXPECT_TRUE(built.has_value());
  ApplyCommittedCloud(built->particles, committed);
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(built->particles);
  EXPECT_TRUE(particles_try.has_value());
  const std::size_t count = committed.id.size();
  TwiceGrouped twice;
  EXPECT_TRUE(GroupParticlesByBlock(*particles_try, first_grid.grid).has_value());
  twice.first = ReadGroupedValues(built->particles, count, first_grid.grid.counts().cell_blocks);
  EXPECT_TRUE(GroupParticlesByBlock(*particles_try, second_grid.grid).has_value());
  twice.second = ReadGroupedValues(built->particles, count, second_grid.grid.counts().cell_blocks);
  const MaterialStorage& arrays = ToStorage(built->particles).arrays[0];
  twice.committed_mass_after = ReadValues(arrays.mass.committed, count);
  twice.committed_id_after = ReadValues(arrays.id.committed, count);
  return twice;
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(GroupParticlesByBlock, OnGpu_TwiceInOneTry_KeepsCommittedValues) {
  const auto cpu_centre_split = BuildCentreSplitGrid(kVersion, RunOn::kCpu);
  const auto gpu_centre_split = BuildCentreSplitGrid(kVersion, RunOn::kGpu);
  const auto cpu_big_cells = BuildBigCellsGrid(kVersion, RunOn::kCpu);
  const auto gpu_big_cells = BuildBigCellsGrid(kVersion, RunOn::kGpu);
  ASSERT_TRUE(cpu_centre_split.has_value());
  ASSERT_TRUE(gpu_centre_split.has_value());
  ASSERT_TRUE(cpu_big_cells.has_value());
  ASSERT_TRUE(gpu_big_cells.has_value());
  const CommittedCloud committed = BuildReversedCloud(cpu_centre_split->grid.tables(RunOn::kCpu));
  const TwiceGrouped on_gpu = BuildTwiceGroupedInOneTry(RunOn::kGpu, *gpu_centre_split, *gpu_big_cells, committed);
  const TwiceGrouped on_cpu = BuildTwiceGroupedInOneTry(RunOn::kCpu, *cpu_centre_split, *cpu_big_cells, committed);
  CheckSameValues(on_cpu.first, on_gpu.first, "the first grouping, CPU and GPU");
  CheckSameValues(on_cpu.second, on_gpu.second, "the second grouping, CPU and GPU");
  // The second grouping moved the particles: the ids stand in another order, so a regroup that did nothing fails here.
  EXPECT_NE(on_gpu.first.id, on_gpu.second.id);
  // No committed buffer was written: the committed ids and masses are those written before the try.
  EXPECT_EQ(on_gpu.committed_id_after, committed.id);
  std::vector<double> committed_mass;
  committed_mass.reserve(committed.particles.size());
  for (const TestParticle& particle : committed.particles) {
    committed_mass.push_back(particle.mass);
  }
  EXPECT_EQ(on_gpu.committed_mass_after, committed_mass);
  WriteGroupingDigest("GroupParticlesByBlock on the GPU, twice in one try", on_gpu.second);
}

}  // namespace
}  // namespace fluidity::particles
