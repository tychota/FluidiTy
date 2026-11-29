// Needs a CUDA GPU: label gpu. Built in the CUDA container, run only on a machine with a GPU.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/memory_count.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/testing/base_support.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/staggered_grid.h"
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

// The cloud of 200 particles on the centre-split grid, grouped on the CPU, is copied array by array into particles
// built for the GPU. ComputeAmounts and ComputeAmountsPerBlock on the GPU give the same bits as on the CPU, and
// CheckParticles on the GPU names the same particle with the same value, the one with the lowest id.

namespace fluidity::particles {
namespace {

constexpr grid::GridVersion kVersion{.value = 1};
constexpr std::size_t kMaxAddedPerTry = 512;
constexpr std::size_t kMaxParticleCount = 1024;

struct CloudOnBothProcessors {
  grid::TestGrid test_grid;
  TestParticles cpu;
  RunMemory gpu_memory;  // Declared before the particles that live in it, so it is destroyed after them.
  Particles gpu;
};

// Copies the first `count` values of a CPU buffer to the start of a GPU buffer.
template <BufferValue Value>
void CopyToGpu(const Buffer<Value>& cpu_buffer, Buffer<Value>& gpu_buffer, std::size_t count) {
  std::vector<Value> values(count);
  ASSERT_TRUE(ReadBuffer(cpu_buffer, std::span<Value>(values)).has_value());
  ASSERT_TRUE(WriteBuffer(std::span<const Value>(values), gpu_buffer).has_value());
}

// Builds the grouped cloud on the CPU and the same committed values on the GPU: every array that a read of the
// committed particles points at, the particle count and the committed grouping.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
void BuildCloudOnBothProcessors(std::expected<CloudOnBothProcessors, ParticlesFailure>& result) {
  auto built = BuildCentreSplitGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built.has_value());
  const std::vector<TestParticle> cloud = BuildCloud(built->grid.tables(RunOn::kCpu));
  const MaterialParticlesSettings liquid = {.material_id = 1, .max_particle_count = kMaxParticleCount};
  const std::array<MaterialParticlesSettings, 1> materials = {liquid};
  std::expected<TestParticles, ParticlesFailure> cpu =
      BuildTestParticles(materials, kMaxAddedPerTry, kTestGridCellBlocks);
  ASSERT_TRUE(cpu.has_value());
  {
    std::expected<ParticlesTry, ParticlesFailure> first = BuildTry(cpu->particles);
    ASSERT_TRUE(first.has_value());
    const NewParticlesArrays arrays = BuildNewParticlesArrays(cloud);
    ASSERT_TRUE(AddParticles(*first, 0, arrays.ToNewParticles(), AddReason::kFromSource).has_value());
    ASSERT_TRUE(GroupParticlesByBlock(*first, built->grid).has_value());
    ASSERT_TRUE(CommitTry(cpu->particles, std::move(*first), 0.5).has_value());
  }
  const ParticlesSettings settings = {
      .materials = materials,
      .max_added_per_try = kMaxAddedPerTry,
      .max_cell_blocks = kTestGridCellBlocks,
      .run_on = RunOn::kGpu,
  };
  const std::vector<MemoryEstimateEntry> estimate = BuildParticlesMemoryEstimate(settings);
  const MemoryCounts no_counts;
  const std::size_t bytes = ComputeRunMemoryBytes(estimate, no_counts, MemoryWhere::kRunOn);
  std::expected<RunMemory, BufferError> gpu_memory = BuildRunMemory(RunOn::kGpu, bytes);
  ASSERT_TRUE(gpu_memory.has_value());
  std::expected<Particles, ParticlesFailure> gpu = BuildParticles(settings, *gpu_memory);
  ASSERT_TRUE(gpu.has_value());

  const std::size_t block_count = built->grid.all_blocks().block_count;
  const std::size_t particle_count = cloud.size();
  const MaterialStorage& from = ToStorage(cpu->particles).arrays[0];
  MaterialStorage& to = ToStorage(*gpu).arrays[0];
  const std::span<const std::uint64_t> ids(from.id.committed.data(), particle_count);
  ASSERT_TRUE(ApplyCommittedIdForTest(*gpu, 0, ids).has_value());
  CopyToGpu(from.position.committed, to.position.committed, particle_count);
  CopyToGpu(from.position_when_grouped.committed, to.position_when_grouped.committed, particle_count);
  CopyToGpu(from.velocity_for_next_step.committed, to.velocity_for_next_step.committed, particle_count);
  CopyToGpu(from.fitted_velocity_change.committed, to.fitted_velocity_change.committed, particle_count);
  CopyToGpu(from.mass.committed, to.mass.committed, particle_count);
  CopyToGpu(from.rest_volume.committed, to.rest_volume.committed, particle_count);
  CopyToGpu(from.volume_ratio.committed, to.volume_ratio.committed, particle_count);
  CopyToGpu(from.flags.committed, to.flags.committed, particle_count);
  CopyToGpu(from.size_level.committed, to.size_level.committed, particle_count);
  CopyToGpu(from.group_begin.committed, to.group_begin.committed, block_count + 1);
  CopyToGpu(from.cell_begin.committed, to.cell_begin.committed, block_count * grid::kCellPlacesPerBlock);
  ApplyCommittedStateForTest(
      *gpu,
      {
          .time = cpu->particles.time(),
          .state_version = cpu->particles.state_version(),
          .grouping_version = cpu->particles.grouping_version(),
          .grid_version = cpu->particles.grid_version(),
          .grouped_block_count = static_cast<std::uint32_t>(block_count),
      }
  );
  result.emplace(
      CloudOnBothProcessors{
          .test_grid = std::move(*built),
          .cpu = std::move(*cpu),
          .gpu_memory = std::move(*gpu_memory),
          .gpu = std::move(*gpu),
      }
  );
}

std::array<std::uint64_t, 6> ToAmountBits(const ParticleAmounts& amounts) {
  return {
      std::bit_cast<std::uint64_t>(amounts.mass),
      std::bit_cast<std::uint64_t>(amounts.rest_volume),
      std::bit_cast<std::uint64_t>(amounts.current_volume),
      std::bit_cast<std::uint64_t>(amounts.momentum.x),
      std::bit_cast<std::uint64_t>(amounts.momentum.y),
      std::bit_cast<std::uint64_t>(amounts.momentum.z),
  };
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ComputeAmounts, OnGpu_SameBitsAsOnCpu) {
  std::expected<CloudOnBothProcessors, ParticlesFailure> cloud = std::unexpected(ParticlesFailure{});
  BuildCloudOnBothProcessors(cloud);
  ASSERT_TRUE(cloud.has_value());
  const grid::CellBlockRange all_blocks = cloud->test_grid.grid.all_blocks();
  const std::expected<ParticleFields, ParticlesFailure> cpu_fields =
      BuildFieldsToRead(cloud->cpu.particles, 0, all_blocks);
  const std::expected<ParticleFields, ParticlesFailure> gpu_fields = BuildFieldsToRead(cloud->gpu, 0, all_blocks);
  ASSERT_TRUE(cpu_fields.has_value());
  ASSERT_TRUE(gpu_fields.has_value());
  ASSERT_EQ(gpu_fields->run_on, RunOn::kGpu);
  ASSERT_EQ(gpu_fields->particle_count, cpu_fields->particle_count);

  const std::expected<ParticleAmounts, ParticlesFailure> on_cpu = ComputeAmounts(*cpu_fields);
  const std::expected<ParticleAmounts, ParticlesFailure> on_gpu = ComputeAmounts(*gpu_fields);
  ASSERT_TRUE(on_cpu.has_value());
  ASSERT_TRUE(on_gpu.has_value());
  EXPECT_EQ(ToAmountBits(*on_gpu), ToAmountBits(*on_cpu));

  std::vector<ParticleAmounts> per_block_on_cpu(all_blocks.block_count);
  std::vector<ParticleAmounts> per_block_on_gpu(all_blocks.block_count);
  ASSERT_TRUE(ComputeAmountsPerBlock(*cpu_fields, per_block_on_cpu).has_value());
  ASSERT_TRUE(ComputeAmountsPerBlock(*gpu_fields, per_block_on_gpu).has_value());
  std::vector<std::uint64_t> digest_values;
  for (std::size_t block = 0; block < per_block_on_cpu.size(); ++block) {
    EXPECT_EQ(ToAmountBits(per_block_on_gpu[block]), ToAmountBits(per_block_on_cpu[block])) << "block " << block;
    const std::array<std::uint64_t, 6> bits = ToAmountBits(per_block_on_gpu[block]);
    digest_values.insert(digest_values.end(), bits.begin(), bits.end());
  }
  const std::array<std::uint64_t, 6> total_bits = ToAmountBits(*on_gpu);
  digest_values.insert(digest_values.end(), total_bits.begin(), total_bits.end());
  WriteResultDigest(
      "ComputeAmounts on the GPU, the cloud, every block and the total",
      std::span<const std::uint64_t>(digest_values)
  );

  // A range of three blocks from the second block gives the partials of those blocks on the GPU as on the CPU.
  const grid::CellBlockRange three_blocks = {.first_block = 1, .block_count = 3};
  const std::expected<ParticleFields, ParticlesFailure> cpu_range =
      BuildFieldsToRead(cloud->cpu.particles, 0, three_blocks);
  const std::expected<ParticleFields, ParticlesFailure> gpu_range = BuildFieldsToRead(cloud->gpu, 0, three_blocks);
  ASSERT_TRUE(cpu_range.has_value());
  ASSERT_TRUE(gpu_range.has_value());
  std::array<ParticleAmounts, 3> range_on_cpu;
  std::array<ParticleAmounts, 3> range_on_gpu;
  ASSERT_TRUE(ComputeAmountsPerBlock(*cpu_range, range_on_cpu).has_value());
  ASSERT_TRUE(ComputeAmountsPerBlock(*gpu_range, range_on_gpu).has_value());
  for (std::size_t block = 0; block < 3; ++block) {
    EXPECT_EQ(ToAmountBits(range_on_gpu[block]), ToAmountBits(range_on_cpu[block])) << "block " << block;
    EXPECT_EQ(ToAmountBits(range_on_gpu[block]), ToAmountBits(per_block_on_cpu[block + 1])) << "block " << block;
  }
}

// Writes one value into the committed mass of the cloud, on the CPU and on the GPU.
void ApplyMassOfBoth(CloudOnBothProcessors& cloud, std::size_t particle_index, double mass) {
  ToStorage(cloud.cpu.particles).arrays[0].mass.committed.data()[particle_index] = mass;
  const std::span<const double> value(&mass, 1);
  ASSERT_TRUE(WriteBuffer(value, ToStorage(cloud.gpu).arrays[0].mass.committed, particle_index).has_value());
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(CheckParticles, OnGpu_NamesTheSameLowestIdAsOnCpu) {
  std::expected<CloudOnBothProcessors, ParticlesFailure> cloud = std::unexpected(ParticlesFailure{});
  BuildCloudOnBothProcessors(cloud);
  ASSERT_TRUE(cloud.has_value());
  const grid::CellBlockRange all_blocks = cloud->test_grid.grid.all_blocks();
  EXPECT_TRUE(CheckParticles(cloud->cpu.particles, all_blocks).has_value());
  EXPECT_TRUE(CheckParticles(cloud->gpu, all_blocks).has_value());

  // Two bad masses, far apart in the grouped order; the lower id may stand in either place.
  constexpr std::size_t kFirstBad = 7;
  constexpr std::size_t kSecondBad = 150;
  ApplyMassOfBoth(*cloud, kFirstBad, std::nan(""));
  ApplyMassOfBoth(*cloud, kSecondBad, -1.0);
  const std::uint64_t* ids = ToStorage(cloud->cpu.particles).arrays[0].id.committed.data();
  const std::uint64_t lowest_bad_id = std::min(ids[kFirstBad], ids[kSecondBad]);

  const std::expected<void, ParticlesFailure> on_cpu = CheckParticles(cloud->cpu.particles, all_blocks);
  ASSERT_FALSE(on_cpu.has_value());
  EXPECT_EQ(on_cpu.error().particle_id, lowest_bad_id);
  std::vector<std::uint64_t> digest_values;
  for (int run = 0; run < 2; ++run) {
    const std::expected<void, ParticlesFailure> on_gpu = CheckParticles(cloud->gpu, all_blocks);
    ASSERT_FALSE(on_gpu.has_value());
    EXPECT_EQ(on_gpu.error().error, on_cpu.error().error);
    EXPECT_EQ(on_gpu.error().material_index, on_cpu.error().material_index);
    EXPECT_EQ(on_gpu.error().particle_id, on_cpu.error().particle_id);
    EXPECT_EQ(
        std::bit_cast<std::uint64_t>(on_gpu.error().magnitude),
        std::bit_cast<std::uint64_t>(on_cpu.error().magnitude)
    );
    if (run == 0) {
      digest_values = {
          static_cast<std::uint64_t>(on_gpu.error().error),
          on_gpu.error().particle_id,
          std::bit_cast<std::uint64_t>(on_gpu.error().magnitude),
      };
    }
  }
  WriteResultDigest("CheckParticles on the GPU, two bad masses", std::span<const std::uint64_t>(digest_values));

  // A range without the bad particles passes on the GPU: block 0 holds the first of them only if the cloud puts it
  // there.
  const std::expected<void, ParticlesFailure> beyond =
      CheckParticles(cloud->gpu, {.first_block = all_blocks.block_count - 1, .block_count = 1});
  const std::expected<void, ParticlesFailure> beyond_on_cpu =
      CheckParticles(cloud->cpu.particles, {.first_block = all_blocks.block_count - 1, .block_count = 1});
  EXPECT_EQ(beyond.has_value(), beyond_on_cpu.has_value());
}

}  // namespace
}  // namespace fluidity::particles
