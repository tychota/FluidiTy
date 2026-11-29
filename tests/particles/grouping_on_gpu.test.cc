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
#include "fluidity/particles/remove_particles.h"
#include "fluidity/particles/testing/particles_support.h"

// Grouping runs on the GPU and on the CPU on the same particles, and the two give the same arrays, byte for byte: the
// cloud and the positions on and just below cell sides on the 5 grids of the support library, then the cloud twice, a
// second grouping in one try, and 1,000,000 particles. Then the cases only the GPU code reaches: removal marks, kept
// particles outside the grid in two materials, an array written for some blocks only, a material with some arrays
// changed and some not, grids on the wrong processor, and the check of how far particles moved. The arrays are
// compared by value: the structs of three and nine doubles are flattened to doubles, never compared as memory.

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

// NOLINTBEGIN(bugprone-easily-swappable-parameters): a particle limit and an added limit, as the callers name them.
std::expected<SizedParticles, ParticlesFailure>
BuildLiquidOn(RunOn run_on, std::size_t max_particle_count, std::size_t max_added_per_try) {
  const std::array<MaterialParticlesSettings, 1> materials = {
      MaterialParticlesSettings{.material_id = 1, .max_particle_count = max_particle_count},
  };
  return BuildMaterialsOn(run_on, materials, max_added_per_try);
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

// Writes the digest of every array and of the two tables: a wrong order or a value that did not follow its particle
// changes at least one of them.
void WriteGroupingDigest(const std::string& name, const GroupedValues& values) {
  WriteResultDigest(name + " ids", std::span<const std::uint64_t>(values.id));
  WriteResultDigest(name + " position", std::span<const double>(values.position));
  WriteResultDigest(name + " position_when_grouped", std::span<const double>(values.position_when_grouped));
  WriteResultDigest(name + " velocity_for_next_step", std::span<const double>(values.velocity_for_next_step));
  WriteResultDigest(name + " fitted_velocity_change", std::span<const double>(values.fitted_velocity_change));
  WriteResultDigest(name + " mass", std::span<const double>(values.mass));
  WriteResultDigest(name + " rest_volume", std::span<const double>(values.rest_volume));
  WriteResultDigest(name + " volume_ratio", std::span<const double>(values.volume_ratio));
  WriteResultDigest(name + " flags", std::span<const std::uint8_t>(values.flags));
  WriteResultDigest(name + " size_level", std::span<const std::uint8_t>(values.size_level));
  WriteResultDigest(name + " merge_wait_passes", std::span<const std::uint8_t>(values.merge_wait_passes));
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
  if (!built.has_value()) {
    ADD_FAILURE() << "could not build the particles";
    return {};
  }
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(built->particles);
  if (!particles_try.has_value()) {
    ADD_FAILURE() << "could not build the try";
    return {};
  }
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
        EXPECT_EQ(on_gpu.result.error().material_index, on_cpu.result.error().material_index) << label;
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
// arrays, ids ascend inside a cell place, group_begin ends at the count and every array followed its particle. The two
// tables are checked against the cell place of every particle: group_begin[block] is the number of particles in the
// blocks before it, and cell_begin[place] the number before the place inside its block. All the particles enter as
// waiting ones, so the whole input goes through the sort.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
void CheckGroupedOrder(const grid::TestGrid& cpu_grid, const GroupedValues& values) {
  const grid::GridTables tables = cpu_grid.grid.tables(RunOn::kCpu);
  ASSERT_EQ(values.id.size(), kMillion);
  ASSERT_EQ(values.group_begin.back(), kMillion);
  const std::size_t block_count = values.group_begin.size() - 1;
  std::vector<std::size_t> particles_in_cell_place(block_count * grid::kCellPlacesPerBlock, 0);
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
    particles_in_cell_place[cell_place] += 1;
    previous_cell_place = cell_place;
    previous_id = values.id[index];
  }
  std::size_t particles_before_block = 0;
  for (std::size_t block = 0; block < block_count; ++block) {
    ASSERT_EQ(values.group_begin[block], particles_before_block) << block;
    std::size_t particles_before_place = 0;
    for (std::size_t place = 0; place < grid::kCellPlacesPerBlock; ++place) {
      const std::size_t cell_place = (block * grid::kCellPlacesPerBlock) + place;
      ASSERT_EQ(values.cell_begin[cell_place], particles_before_place) << cell_place;
      particles_before_place += particles_in_cell_place[cell_place];
    }
    particles_before_block += particles_before_place;
  }
  ASSERT_EQ(particles_before_block, kMillion);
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
  if (!built.has_value()) {
    ADD_FAILURE() << "could not build the particles";
    return {};
  }
  ApplyCommittedCloud(built->particles, committed);
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(built->particles);
  if (!particles_try.has_value()) {
    ADD_FAILURE() << "could not build the try";
    return {};
  }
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

// Where no grid has a cell: far outside the box of every fixture grid.
constexpr Vec3 kOutsideEveryGrid{.x = -1000, .y = -1000, .z = -1000};

// Adds `particles` to material `material_index` of the try, with the speed along x equal to the id.
void ApplyAddedParticlesWithIdAsSpeed(
    ParticlesTry& particles_try,
    std::size_t material_index,
    std::span<const TestParticle> particles,
    std::uint64_t first_id
) {
  NewParticlesArrays arrays = BuildNewParticlesArrays(particles);
  for (std::size_t particle = 0; particle < particles.size(); ++particle) {
    arrays.velocity[particle] = {.x = static_cast<double>(first_id + particle), .y = 0, .z = 0};
  }
  const std::expected<AddParticlesResult, ParticlesFailure> added =
      AddParticles(particles_try, material_index, arrays.ToNewParticles(), AddReason::kFromSource);
  ASSERT_TRUE(added.has_value());
  ASSERT_EQ(added->first_id, first_id);
}

// Commits the six particles of the three-block grid as material 0, grouped as 2, 4, 6 | 1 | 3, 5, with the speed along
// x equal to the id.
void ApplyCommittedSixOnThreeBlocks(SizedParticles& sized, const grid::TestGrid& test_grid) {
  std::expected<ParticlesTry, ParticlesFailure> first = BuildTry(sized.particles);
  ASSERT_TRUE(first.has_value());
  const std::vector<TestParticle> six = BuildSixOnThreeBlocks();
  ApplyAddedParticlesWithIdAsSpeed(*first, 0, six, 1);
  ASSERT_TRUE(GroupParticlesByBlock(*first, test_grid.grid).has_value());
  ASSERT_TRUE(CommitTry(sized.particles, std::move(*first), 0.5).has_value());
}

std::vector<double> BuildSpeedsAlongX(const GroupedValues& values) {
  std::vector<double> speeds;
  speeds.reserve(values.id.size());
  for (std::size_t index = 0; index < values.id.size(); ++index) {
    speeds.push_back(values.velocity_for_next_step[3 * index]);
  }
  return speeds;
}

// Removal marks: the grouped six with three removed, one of them put outside the grid, and then one more
// removed after the regrouping.
struct RemovalMarksResult {
  GroupedValues first;
  GroupedValues second;
  std::vector<std::uint8_t> marks_after_first;
};

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
RemovalMarksResult BuildRemovalMarksResult(RunOn run_on, const grid::TestGrid& test_grid) {
  std::expected<SizedParticles, ParticlesFailure> built = BuildLiquidOn(run_on, kTestMaxParticleCount, kMaxAddedPerTry);
  if (!built.has_value()) {
    ADD_FAILURE() << "could not build the particles";
    return {};
  }
  ApplyCommittedSixOnThreeBlocks(*built, test_grid);
  MaterialStorage& arrays = ToStorage(built->particles).arrays[0];
  const std::size_t block_count = test_grid.grid.counts().cell_blocks;
  // The grouped order is the ids 2, 4, 6, 1, 3, 5. Index 1 (id 4) is removed and lies outside the grid: only a marked
  // particle may.
  EXPECT_TRUE(WriteBuffer(std::span<const Vec3>(&kOutsideEveryGrid, 1), arrays.position.committed, 1).has_value());
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(built->particles);
  if (!particles_try.has_value()) {
    ADD_FAILURE() << "could not build the try";
    return {};
  }
  const std::array<std::size_t, 3> removed = {1, 2, 3};
  EXPECT_TRUE(RemoveParticles(*particles_try, 0, removed, RemoveReason::kLeftDomain).has_value());
  RemovalMarksResult outcome;
  EXPECT_TRUE(GroupParticlesByBlock(*particles_try, test_grid.grid).has_value());
  outcome.first = ReadGroupedValues(built->particles, particles_try->particle_count(0), block_count);
  outcome.marks_after_first = ReadValues(arrays.removal_marks, kSixOnThreeBlocksCount);
  // The regrouped particles stand 2, 3, 5. A mark left behind by the first removal would drop more than id 2.
  const std::array<std::size_t, 1> removed_again = {0};
  EXPECT_TRUE(RemoveParticles(*particles_try, 0, removed_again, RemoveReason::kLeftDomain).has_value());
  EXPECT_TRUE(GroupParticlesByBlock(*particles_try, test_grid.grid).has_value());
  outcome.second = ReadGroupedValues(built->particles, particles_try->particle_count(0), block_count);
  return outcome;
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(GroupParticlesByBlock, OnGpu_RemovalMarks_AreDropped_SameAsCpu) {
  const auto cpu_grid = BuildThreeBlockGrid(kVersion, RunOn::kCpu);
  const auto gpu_grid = BuildThreeBlockGrid(kVersion, RunOn::kGpu);
  ASSERT_TRUE(cpu_grid.has_value());
  ASSERT_TRUE(gpu_grid.has_value());
  const RemovalMarksResult on_cpu = BuildRemovalMarksResult(RunOn::kCpu, *cpu_grid);
  const RemovalMarksResult on_gpu = BuildRemovalMarksResult(RunOn::kGpu, *gpu_grid);
  EXPECT_EQ(on_gpu.first.id, (std::vector<std::uint64_t>{2, 3, 5}));
  EXPECT_EQ(on_gpu.second.id, (std::vector<std::uint64_t>{3, 5}));
  CheckSameValues(on_cpu.first, on_gpu.first, "after the first removal");
  CheckSameValues(on_cpu.second, on_gpu.second, "after the second removal");
  WriteGroupingDigest("GroupParticlesByBlock on the GPU, removal marks, first", on_gpu.first);
  WriteGroupingDigest("GroupParticlesByBlock on the GPU, removal marks, second", on_gpu.second);
}

// The grouping clears the marks of the old arrays, on either processor: none is left for a later removal to meet.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(GroupParticlesByBlock, OnGpu_RemovalMarks_AreClearAfterGrouping) {
  const auto cpu_grid = BuildThreeBlockGrid(kVersion, RunOn::kCpu);
  const auto gpu_grid = BuildThreeBlockGrid(kVersion, RunOn::kGpu);
  ASSERT_TRUE(cpu_grid.has_value());
  ASSERT_TRUE(gpu_grid.has_value());
  const std::vector<std::uint8_t> all_clear(kSixOnThreeBlocksCount, 0);
  const RemovalMarksResult on_cpu = BuildRemovalMarksResult(RunOn::kCpu, *cpu_grid);
  const RemovalMarksResult on_gpu = BuildRemovalMarksResult(RunOn::kGpu, *gpu_grid);
  EXPECT_EQ(on_cpu.marks_after_first, all_clear);
  EXPECT_EQ(on_gpu.marks_after_first, all_clear);
  WriteResultDigest(
      "GroupParticlesByBlock on the GPU, removal marks after the first grouping",
      std::span<const std::uint8_t>(on_gpu.marks_after_first)
  );
}

// Kept particles outside the grid in two materials: ids 2 and 4 of the material added first, and the same
// two places of the one added second. The lowest id over both is id 2, whichever material holds it.
struct OutsideInTwoMaterialsResult {
  std::expected<void, ParticlesFailure> result;
  std::size_t waiting_count = 0;
};

OutsideInTwoMaterialsResult BuildOutsideInTwoMaterials(
    RunOn run_on,
    const grid::TestGrid& test_grid,
    const std::array<std::size_t, 2>& material_order
) {
  const std::array<MaterialParticlesSettings, 2> materials = {
      MaterialParticlesSettings{.material_id = 1, .max_particle_count = kTestMaxParticleCount},
      MaterialParticlesSettings{.material_id = 2, .max_particle_count = kTestMaxParticleCount},
  };
  std::expected<SizedParticles, ParticlesFailure> built = BuildMaterialsOn(run_on, materials, kMaxAddedPerTry);
  if (!built.has_value()) {
    ADD_FAILURE() << "could not build the particles";
    return {};
  }
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(built->particles);
  if (!particles_try.has_value()) {
    ADD_FAILURE() << "could not build the try";
    return {};
  }
  for (std::size_t step = 0; step < material_order.size(); ++step) {
    std::vector<TestParticle> six = BuildSixOnThreeBlocks();
    six[1].position = kOutsideEveryGrid;
    six[3].position = kOutsideEveryGrid;
    ApplyAddedParticlesWithIdAsSpeed(*particles_try, material_order[step], six, (step * 6) + 1);
  }
  std::expected<void, ParticlesFailure> grouped = GroupParticlesByBlock(*particles_try, test_grid.grid);
  return {.result = std::move(grouped), .waiting_count = particles_try->waiting_count()};
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(GroupParticlesByBlock, OnGpu_OutsideInTwoMaterials_NamesTheLowestIdOfAllMaterials) {
  const auto cpu_grid = BuildThreeBlockGrid(kVersion, RunOn::kCpu);
  const auto gpu_grid = BuildThreeBlockGrid(kVersion, RunOn::kGpu);
  ASSERT_TRUE(cpu_grid.has_value());
  ASSERT_TRUE(gpu_grid.has_value());
  constexpr std::array<std::array<std::size_t, 2>, 2> kMaterialOrders = {{{1, 0}, {0, 1}}};
  for (const std::array<std::size_t, 2>& material_order : kMaterialOrders) {
    const OutsideInTwoMaterialsResult on_cpu = BuildOutsideInTwoMaterials(RunOn::kCpu, *cpu_grid, material_order);
    const OutsideInTwoMaterialsResult on_gpu = BuildOutsideInTwoMaterials(RunOn::kGpu, *gpu_grid, material_order);
    ASSERT_FALSE(on_cpu.result.has_value());
    ASSERT_FALSE(on_gpu.result.has_value());
    // Id 2 is the second particle added to the material added first.
    EXPECT_EQ(on_gpu.result.error().error, ParticlesError::kOutsideGrid);
    EXPECT_EQ(on_gpu.result.error().particle_id, 2U);
    EXPECT_EQ(on_gpu.result.error().material_index, material_order[0]);
    EXPECT_EQ(on_gpu.result.error().error, on_cpu.result.error().error);
    EXPECT_EQ(on_gpu.result.error().particle_id, on_cpu.result.error().particle_id);
    EXPECT_EQ(on_gpu.result.error().material_index, on_cpu.result.error().material_index);
    // The failure leaves the try as it was: all twelve still wait.
    EXPECT_EQ(on_gpu.waiting_count, 12U);
    EXPECT_EQ(on_cpu.waiting_count, 12U);
    const std::array<std::uint64_t, 2> digest = {
        on_gpu.result.error().particle_id,
        on_gpu.result.error().material_index,
    };
    WriteResultDigest(
        "GroupParticlesByBlock on the GPU, outside in two materials, first " + std::to_string(material_order[0]),
        std::span<const std::uint64_t>(digest)
    );
  }
}

// An array written for some blocks only: block 0 of the committed six holds three particles, and a stage
// writes their velocities. The grouping must carry those and the committed speeds of the other blocks.
struct PartlyWrittenResult {
  GroupedValues values;
  bool does_commit = false;
};

PartlyWrittenResult BuildPartlyWrittenResult(RunOn run_on, const grid::TestGrid& test_grid) {
  std::expected<SizedParticles, ParticlesFailure> built = BuildLiquidOn(run_on, kTestMaxParticleCount, kMaxAddedPerTry);
  if (!built.has_value()) {
    ADD_FAILURE() << "could not build the particles";
    return {};
  }
  ApplyCommittedSixOnThreeBlocks(*built, test_grid);
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(built->particles);
  if (!particles_try.has_value()) {
    ADD_FAILURE() << "could not build the try";
    return {};
  }
  const std::expected<ParticleFieldsToChange, ParticlesFailure> fields = BuildFieldsToChange(
      *particles_try,
      0,
      {.first_block = 0, .block_count = 1},
      ToFieldList({Field::kVelocityForNextStep})
  );
  EXPECT_TRUE(fields.has_value());
  const std::array<Vec3, 3> block_zero_velocities = {
      Vec3{.x = 100, .y = 0, .z = 0},
      Vec3{.x = 101, .y = 0, .z = 0},
      Vec3{.x = 102, .y = 0, .z = 0},
  };
  MaterialStorage& arrays = ToStorage(built->particles).arrays[0];
  EXPECT_TRUE(
      WriteBuffer(std::span<const Vec3>(block_zero_velocities), arrays.velocity_for_next_step.for_try, 0).has_value()
  );
  EXPECT_TRUE(GroupParticlesByBlock(*particles_try, test_grid.grid).has_value());
  PartlyWrittenResult outcome;
  outcome.values = ReadGroupedValues(built->particles, kSixOnThreeBlocksCount, test_grid.grid.counts().cell_blocks);
  outcome.does_commit = CommitTry(built->particles, std::move(*particles_try), 1.0).has_value();
  return outcome;
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(GroupParticlesByBlock, OnGpu_ArrayWrittenForSomeBlocks_GroupsTheNewestValueOfEachBlock) {
  const auto cpu_grid = BuildThreeBlockGrid(kVersion, RunOn::kCpu);
  const auto gpu_grid = BuildThreeBlockGrid(kVersion, RunOn::kGpu);
  ASSERT_TRUE(cpu_grid.has_value());
  ASSERT_TRUE(gpu_grid.has_value());
  const PartlyWrittenResult on_cpu = BuildPartlyWrittenResult(RunOn::kCpu, *cpu_grid);
  const PartlyWrittenResult on_gpu = BuildPartlyWrittenResult(RunOn::kGpu, *gpu_grid);
  EXPECT_EQ(on_gpu.values.id, (std::vector<std::uint64_t>{2, 4, 6, 1, 3, 5}));
  EXPECT_EQ(BuildSpeedsAlongX(on_gpu.values), (std::vector<double>{100, 101, 102, 1, 3, 5}));
  CheckSameValues(on_cpu.values, on_gpu.values, "block 0 written");
  // The grouping wrote every block of every array, so the commit finds nothing partly written.
  EXPECT_TRUE(on_cpu.does_commit);
  EXPECT_TRUE(on_gpu.does_commit);
  WriteGroupingDigest("GroupParticlesByBlock on the GPU, array written for some blocks", on_gpu.values);
}

// A material with some arrays changed and some not: a stage changes position and velocity, so those are regrouped in
// place, while every other array is gathered from the committed buffer. Each particle takes the position of the one
// three places on in the grouped order, so every particle changes cell.
GroupedValues BuildMixedArraysGrouping(RunOn run_on, const grid::TestGrid& test_grid) {
  std::expected<SizedParticles, ParticlesFailure> built = BuildLiquidOn(run_on, kTestMaxParticleCount, kMaxAddedPerTry);
  if (!built.has_value()) {
    ADD_FAILURE() << "could not build the particles";
    return {};
  }
  ApplyCommittedSixOnThreeBlocks(*built, test_grid);
  MaterialStorage& arrays = ToStorage(built->particles).arrays[0];
  const std::vector<Vec3> old_positions = ReadValues(arrays.position.committed, kSixOnThreeBlocksCount);
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(built->particles);
  if (!particles_try.has_value()) {
    ADD_FAILURE() << "could not build the try";
    return {};
  }
  const std::expected<ParticleFieldsToChange, ParticlesFailure> fields = BuildFieldsToChange(
      *particles_try,
      0,
      test_grid.grid.all_blocks(),
      ToFieldList({Field::kPosition, Field::kVelocityForNextStep})
  );
  EXPECT_TRUE(fields.has_value());
  std::vector<Vec3> new_positions;
  std::vector<Vec3> new_velocities;
  for (std::size_t index = 0; index < kSixOnThreeBlocksCount; ++index) {
    new_positions.push_back(old_positions[(index + 3) % kSixOnThreeBlocksCount]);
    new_velocities.push_back({.x = 200.0 + static_cast<double>(index), .y = 0, .z = 0});
  }
  EXPECT_TRUE(WriteBuffer(std::span<const Vec3>(new_positions), arrays.position.for_try, 0).has_value());
  EXPECT_TRUE(WriteBuffer(std::span<const Vec3>(new_velocities), arrays.velocity_for_next_step.for_try, 0).has_value());
  EXPECT_TRUE(GroupParticlesByBlock(*particles_try, test_grid.grid).has_value());
  return ReadGroupedValues(built->particles, kSixOnThreeBlocksCount, test_grid.grid.counts().cell_blocks);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(GroupParticlesByBlock, OnGpu_SomeArraysChangedSomeNot_SameAsCpu) {
  const auto cpu_grid = BuildThreeBlockGrid(kVersion, RunOn::kCpu);
  const auto gpu_grid = BuildThreeBlockGrid(kVersion, RunOn::kGpu);
  ASSERT_TRUE(cpu_grid.has_value());
  ASSERT_TRUE(gpu_grid.has_value());
  const GroupedValues on_cpu = BuildMixedArraysGrouping(RunOn::kCpu, *cpu_grid);
  const GroupedValues on_gpu = BuildMixedArraysGrouping(RunOn::kGpu, *gpu_grid);
  // The committed order was 2, 4, 6, 1, 3, 5 with the speeds 200 to 205 handed to those places, so the particle with
  // the id 1 (place 3) now has the position of place 0 and the speed 203.
  EXPECT_EQ(on_gpu.id, (std::vector<std::uint64_t>{1, 3, 5, 2, 4, 6}));
  EXPECT_EQ(BuildSpeedsAlongX(on_gpu), (std::vector<double>{203, 204, 205, 200, 201, 202}));
  CheckSameValues(on_cpu, on_gpu, "position and velocity changed");
  WriteGroupingDigest("GroupParticlesByBlock on the GPU, some arrays changed", on_gpu);
}

// A grid on the other processor than the particles is a bad input, in both directions.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(GroupParticlesByBlock, OnGpu_GridOnTheOtherProcessor_IsBadInput) {
  const auto cpu_grid = BuildThreeBlockGrid(kVersion, RunOn::kCpu);
  const auto gpu_grid = BuildThreeBlockGrid(kVersion, RunOn::kGpu);
  ASSERT_TRUE(cpu_grid.has_value());
  ASSERT_TRUE(gpu_grid.has_value());
  const std::vector<TestParticle> six = BuildSixOnThreeBlocks();
  for (const RunOn particles_run_on : {RunOn::kGpu, RunOn::kCpu}) {
    std::expected<SizedParticles, ParticlesFailure> built =
        BuildLiquidOn(particles_run_on, kTestMaxParticleCount, kMaxAddedPerTry);
    ASSERT_TRUE(built.has_value());
    std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(built->particles);
    ASSERT_TRUE(particles_try.has_value());
    ApplyAddedParticlesWithIdAsSpeed(*particles_try, 0, six, 1);
    const grid::TestGrid& other_grid = particles_run_on == RunOn::kGpu ? *cpu_grid : *gpu_grid;
    const std::expected<void, ParticlesFailure> grouped = GroupParticlesByBlock(*particles_try, other_grid.grid);
    ASSERT_FALSE(grouped.has_value());
    EXPECT_EQ(grouped.error().error, ParticlesError::kBadInput);
    EXPECT_EQ(particles_try->waiting_count(), 6U);
    const std::array<std::uint64_t, 2> digest = {
        static_cast<std::uint64_t>(grouped.error().error),
        static_cast<std::uint64_t>(particles_try->waiting_count()),
    };
    WriteResultDigest(
        "GroupParticlesByBlock on the GPU, grid on the other processor, particles on the "
            + std::string(particles_run_on == RunOn::kGpu ? "GPU" : "CPU"),
        std::span<const std::uint64_t>(digest)
    );
  }
}

// One move of one particle, for the check of how far particles moved.
struct MovedParticle {
  std::size_t material_index = 0;
  std::uint64_t id = 0;
  Vec3 move{};  // m, added to the position the grouping stored.
};

struct MoveCase {
  std::string name;
  std::vector<MovedParticle> moves;
  double max_move_since_grouped = 0;  // m.
  std::uint64_t lowest_failing_id = 0;  // 0 when the check passes.
  std::uint32_t failing_material_index = 0;
};

// Two liquids with six particles each, grouped; material 1 holds the ids 1 to 6 and material 0 the ids 7 to 12. The
// positions of the moved particles are changed in the try buffer, and the check runs.
std::expected<void, ParticlesFailure>
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
CheckMovesOn(RunOn run_on, const grid::TestGrid& test_grid, const MoveCase& move_case) {
  const std::array<MaterialParticlesSettings, 2> materials = {
      MaterialParticlesSettings{.material_id = 1, .max_particle_count = kTestMaxParticleCount},
      MaterialParticlesSettings{.material_id = 2, .max_particle_count = kTestMaxParticleCount},
  };
  std::expected<SizedParticles, ParticlesFailure> built = BuildMaterialsOn(run_on, materials, kMaxAddedPerTry);
  if (!built.has_value()) {
    ADD_FAILURE() << "could not build the particles";
    return std::unexpected(built.error());
  }
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(built->particles);
  if (!particles_try.has_value()) {
    ADD_FAILURE() << "could not build the try";
    return std::unexpected(particles_try.error());
  }
  const std::vector<TestParticle> six = BuildSixOnThreeBlocks();
  ApplyAddedParticlesWithIdAsSpeed(*particles_try, 1, six, 1);
  ApplyAddedParticlesWithIdAsSpeed(*particles_try, 0, six, 7);
  EXPECT_TRUE(GroupParticlesByBlock(*particles_try, test_grid.grid).has_value());
  for (const MovedParticle& moved : move_case.moves) {
    MaterialStorage& arrays = ToStorage(built->particles).arrays[moved.material_index];
    const std::vector<std::uint64_t> ids = ReadValues(arrays.id.for_try, kSixOnThreeBlocksCount);
    std::vector<Vec3> positions = ReadValues(arrays.position.for_try, kSixOnThreeBlocksCount);
    const auto found = std::ranges::find(ids, moved.id);
    EXPECT_NE(found, ids.end());
    if (found == ids.end()) {
      continue;
    }
    Vec3& position = positions[static_cast<std::size_t>(found - ids.begin())];
    position = {.x = position.x + moved.move.x, .y = position.y + moved.move.y, .z = position.z + moved.move.z};
    EXPECT_TRUE(WriteBuffer(std::span<const Vec3>(positions), arrays.position.for_try, 0).has_value());
  }
  return CheckGrouping(*particles_try, test_grid.grid, {.max_move_since_grouped = move_case.max_move_since_grouped});
}

std::vector<MoveCase> BuildMoveCases() {
  return {
      {
          .name = "the lowest id is in the higher material",
          .moves =
              {
                  {
                      .material_index = 1,
                      .id = 3,
                      .move = {.x = 0, .y = 0.25, .z = 0},
                  },
                  {
                      .material_index = 0,
                      .id = 8,
                      .move = {.x = 0.5, .y = 0, .z = 0},
                  },
              },
          .max_move_since_grouped = 0.125,
          .lowest_failing_id = 3,
          .failing_material_index = 1,
      },
      {
          .name = "two moves in the lower material",
          .moves =
              {
                  {
                      .material_index = 0,
                      .id = 9,
                      .move = {.x = 0.5, .y = 0, .z = 0},
                  },
                  {
                      .material_index = 0,
                      .id = 11,
                      .move = {.x = 0, .y = 0, .z = 0.5},
                  },
              },
          .max_move_since_grouped = 0.125,
          .lowest_failing_id = 9,
          .failing_material_index = 0,
      },
      {
          .name = "a move below the limit",
          .moves =
              {
                  {
                      .material_index = 1,
                      .id = 3,
                      .move = {.x = 0, .y = 0.0625, .z = 0},
                  },
              },
          .max_move_since_grouped = 0.125,
          .lowest_failing_id = 0,
          .failing_material_index = 0,
      },
      {
          .name = "the limit is zero",
          .moves =
              {
                  {
                      .material_index = 0,
                      .id = 12,
                      .move = {.x = 0, .y = 0, .z = 0.125},
                  },
              },
          .max_move_since_grouped = 0,
          .lowest_failing_id = 12,
          .failing_material_index = 0,
      },
  };
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(CheckGrouping, OnGpu_MovedTooFar_SameAsCpu) {
  const auto cpu_grid = BuildThreeBlockGrid(kVersion, RunOn::kCpu);
  const auto gpu_grid = BuildThreeBlockGrid(kVersion, RunOn::kGpu);
  ASSERT_TRUE(cpu_grid.has_value());
  ASSERT_TRUE(gpu_grid.has_value());
  for (const MoveCase& move_case : BuildMoveCases()) {
    const std::expected<void, ParticlesFailure> on_cpu = CheckMovesOn(RunOn::kCpu, *cpu_grid, move_case);
    const std::expected<void, ParticlesFailure> on_gpu = CheckMovesOn(RunOn::kGpu, *gpu_grid, move_case);
    ASSERT_EQ(on_cpu.has_value(), move_case.lowest_failing_id == 0) << move_case.name;
    ASSERT_EQ(on_gpu.has_value(), on_cpu.has_value()) << move_case.name;
    if (on_cpu.has_value()) {
      const std::array<std::uint64_t, 1> passed = {0};
      WriteResultDigest("CheckGrouping on the GPU, " + move_case.name, std::span<const std::uint64_t>(passed));
      continue;
    }
    EXPECT_EQ(on_gpu.error().error, ParticlesError::kMovedTooFarSinceGrouped) << move_case.name;
    EXPECT_EQ(on_gpu.error().particle_id, move_case.lowest_failing_id) << move_case.name;
    EXPECT_EQ(on_gpu.error().material_index, move_case.failing_material_index) << move_case.name;
    EXPECT_EQ(on_gpu.error().error, on_cpu.error().error) << move_case.name;
    EXPECT_EQ(on_gpu.error().particle_id, on_cpu.error().particle_id) << move_case.name;
    EXPECT_EQ(on_gpu.error().material_index, on_cpu.error().material_index) << move_case.name;
    EXPECT_EQ(on_gpu.error().magnitude, on_cpu.error().magnitude) << move_case.name;
    const std::array<double, 3> digest = {
        static_cast<double>(on_gpu.error().particle_id),
        static_cast<double>(on_gpu.error().material_index),
        on_gpu.error().magnitude,
    };
    WriteResultDigest("CheckGrouping on the GPU, " + move_case.name, std::span<const double>(digest));
  }
}

}  // namespace
}  // namespace fluidity::particles
