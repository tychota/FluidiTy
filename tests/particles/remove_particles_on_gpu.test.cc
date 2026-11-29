// Needs a CUDA GPU: label gpu. Built in the CUDA container, run only on a machine with a GPU.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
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
#include "fluidity/base/vec3.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particle_memory_estimate.h"
#include "fluidity/particles/particles.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/particles_storage.h"
#include "fluidity/particles/particles_try.h"
#include "fluidity/particles/remove_particles.h"
#include "fluidity/particles/testing/particles_support.h"

// The same 3,000 committed particles are put on the GPU and on the CPU, and about 900 of them are removed in one call
// on each. The listed particles fill four runs of 256 entries, so the GPU adds four run sums where the CPU adds one
// running sum.

namespace fluidity::particles {
namespace {

constexpr std::size_t kParticleCount = 3000;
constexpr std::size_t kMaxAddedPerTry = 10;
constexpr std::uint32_t kMaxCellBlocks = 64;
constexpr double kRemovedShare = 0.3;
constexpr std::size_t kMoreThanTwoRuns = 512;
constexpr double kRelativeTolerance = 1e-13;

std::array<MaterialParticlesSettings, 1> BuildLiquid() {
  return {{{.material_id = 1, .max_particle_count = kTestMaxParticleCount}}};
}

// The run memory comes first so it outlives the particles.
struct GpuParticles {
  RunMemory run_memory;
  Particles particles;
};

std::expected<GpuParticles, ParticlesFailure> BuildGpuParticles() {
  const std::array<MaterialParticlesSettings, 1> materials = BuildLiquid();
  const ParticlesSettings settings = {
      .materials = materials,
      .max_added_per_try = kMaxAddedPerTry,
      .max_cell_blocks = kMaxCellBlocks,
      .run_on = RunOn::kGpu,
  };
  const std::vector<MemoryEstimateEntry> estimate = BuildParticlesMemoryEstimate(settings);
  const MemoryCounts no_counts;
  const std::size_t bytes = ComputeRunMemoryBytes(estimate, no_counts, MemoryWhere::kRunOn);
  std::expected<RunMemory, BufferError> run_memory = BuildRunMemory(RunOn::kGpu, bytes);
  if (!run_memory.has_value()) {
    return std::unexpected(ParticlesFailure{.error = ParticlesError::kOutOfMemory});
  }
  std::expected<Particles, ParticlesFailure> particles = BuildParticles(settings, *run_memory);
  if (!particles.has_value()) {
    return std::unexpected(particles.error());
  }
  return GpuParticles{.run_memory = std::move(*run_memory), .particles = std::move(*particles)};
}

// The values of the committed particles, drawn from the seeded generator: mass 0.5 to 1.5 kg, rest volume 0.001 to
// 0.002 m3, volume ratio 0.9 to 1.1, velocity along each axis -1 to 1 m/s.
struct CommittedValues {
  std::vector<double> mass;
  std::vector<double> rest_volume;
  std::vector<double> volume_ratio;
  std::vector<Vec3> velocity;
};

CommittedValues BuildCommittedValues() {
  SplitMix64 generator{.state = kTestSeed};
  CommittedValues values;
  for (std::size_t particle = 0; particle < kParticleCount; ++particle) {
    values.mass.push_back(0.5 + ComputeNextUnitDouble(generator));
    values.rest_volume.push_back(0.001 * (1 + ComputeNextUnitDouble(generator)));
    values.volume_ratio.push_back(0.9 + (0.2 * ComputeNextUnitDouble(generator)));
    const double along_x = (2 * ComputeNextUnitDouble(generator)) - 1;
    const double along_y = (2 * ComputeNextUnitDouble(generator)) - 1;
    const double along_z = (2 * ComputeNextUnitDouble(generator)) - 1;
    values.velocity.push_back({.x = along_x, .y = along_y, .z = along_z});
  }
  return values;
}

// The ascending indexes of the particles drawn into the removal list, about 30 in 100.
std::vector<std::size_t> BuildRemovedIndexes() {
  SplitMix64 generator{.state = kTestSeed + 1};
  std::vector<std::size_t> indexes;
  for (std::size_t particle = 0; particle < kParticleCount; ++particle) {
    if (ComputeNextUnitDouble(generator) < kRemovedShare) {
      indexes.push_back(particle);
    }
  }
  return indexes;
}

// Writes the values into the committed arrays of material 0, wherever they live, and sets the committed count, so that
// a try finds `kParticleCount` particles at the indexes 0 to kParticleCount - 1 without a grouping.
void ApplyCommittedValues(Particles& particles, const CommittedValues& values) {
  MaterialStorage& arrays = ToStorage(particles).arrays[0];
  EXPECT_TRUE(WriteBuffer(std::span<const double>(values.mass), arrays.mass.committed, 0).has_value());
  EXPECT_TRUE(WriteBuffer(std::span<const double>(values.rest_volume), arrays.rest_volume.committed, 0).has_value());
  EXPECT_TRUE(WriteBuffer(std::span<const double>(values.volume_ratio), arrays.volume_ratio.committed, 0).has_value());
  EXPECT_TRUE(
      WriteBuffer(std::span<const Vec3>(values.velocity), arrays.velocity_for_next_step.committed, 0).has_value()
  );
  ToStorage(particles).particle_counts[0] = kParticleCount;
}

// The removal marks of the first kParticleCount particles of material 0.
std::vector<std::uint8_t> ReadMarks(const Particles& particles) {
  std::vector<std::uint8_t> marks(kParticleCount);
  const std::expected<void, BufferError> read =
      ReadBuffer(ToStorage(particles).arrays[0].removal_marks, 0, std::span<std::uint8_t>(marks));
  EXPECT_TRUE(read.has_value());
  return marks;
}

// The two sums agree within the tolerance of the design: the larger of the two times 1e-13, plus 1e-13 times the
// largest amount of the case.
void CheckSameWithinTolerance(double on_gpu, double on_cpu, double largest_amount) {
  const double allowed = kRelativeTolerance * (largest_amount + std::max(std::abs(on_gpu), std::abs(on_cpu)));
  EXPECT_LE(std::abs(on_gpu - on_cpu), allowed);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(RemoveParticles, OnGpu_SameMarksAndAmountsAsCpu) {
  std::expected<GpuParticles, ParticlesFailure> gpu_particles = BuildGpuParticles();
  ASSERT_TRUE(gpu_particles.has_value());
  const std::array<MaterialParticlesSettings, 1> materials = BuildLiquid();
  std::expected<TestParticles, ParticlesFailure> cpu_particles =
      BuildTestParticles(materials, kMaxAddedPerTry, kMaxCellBlocks);
  ASSERT_TRUE(cpu_particles.has_value());
  const CommittedValues values = BuildCommittedValues();
  ApplyCommittedValues(gpu_particles->particles, values);
  ApplyCommittedValues(cpu_particles->particles, values);
  const std::vector<std::size_t> indexes = BuildRemovedIndexes();
  ASSERT_GT(indexes.size(), kMoreThanTwoRuns);

  std::expected<ParticlesTry, ParticlesFailure> gpu_try = BuildTry(gpu_particles->particles);
  std::expected<ParticlesTry, ParticlesFailure> cpu_try = BuildTry(cpu_particles->particles);
  ASSERT_TRUE(gpu_try.has_value());
  ASSERT_TRUE(cpu_try.has_value());
  const std::expected<RemoveParticlesResult, ParticlesFailure> on_gpu =
      RemoveParticles(*gpu_try, 0, indexes, RemoveReason::kThroughOutlet);
  const std::expected<RemoveParticlesResult, ParticlesFailure> on_cpu =
      RemoveParticles(*cpu_try, 0, indexes, RemoveReason::kThroughOutlet);
  ASSERT_TRUE(on_gpu.has_value());
  ASSERT_TRUE(on_cpu.has_value());

  // The marks are the same bytes: 2 (1 plus kThroughOutlet) for the listed particles and 0 for the others.
  const std::vector<std::uint8_t> gpu_marks = ReadMarks(gpu_particles->particles);
  const std::vector<std::uint8_t> cpu_marks = ReadMarks(cpu_particles->particles);
  EXPECT_EQ(gpu_marks, cpu_marks);
  EXPECT_EQ(static_cast<std::size_t>(std::count(gpu_marks.begin(), gpu_marks.end(), std::uint8_t{2})), indexes.size());
  EXPECT_EQ(ParticlesTryAccess::State(*gpu_try).materials[0].removal_mark_count, indexes.size());

  // The amounts differ only by the order of the additions.
  const ParticleAmounts& gpu_amounts = on_gpu->removed;
  const ParticleAmounts& cpu_amounts = on_cpu->removed;
  const std::array<double, 6> cpu_values = {
      std::abs(cpu_amounts.mass),
      std::abs(cpu_amounts.rest_volume),
      std::abs(cpu_amounts.current_volume),
      std::abs(cpu_amounts.momentum.x),
      std::abs(cpu_amounts.momentum.y),
      std::abs(cpu_amounts.momentum.z),
  };
  const double largest_amount = *std::ranges::max_element(cpu_values);
  CheckSameWithinTolerance(gpu_amounts.mass, cpu_amounts.mass, largest_amount);
  CheckSameWithinTolerance(gpu_amounts.rest_volume, cpu_amounts.rest_volume, largest_amount);
  CheckSameWithinTolerance(gpu_amounts.current_volume, cpu_amounts.current_volume, largest_amount);
  CheckSameWithinTolerance(gpu_amounts.momentum.x, cpu_amounts.momentum.x, largest_amount);
  CheckSameWithinTolerance(gpu_amounts.momentum.y, cpu_amounts.momentum.y, largest_amount);
  CheckSameWithinTolerance(gpu_amounts.momentum.z, cpu_amounts.momentum.z, largest_amount);

  WriteResultDigest("RemoveParticles on the GPU, marks", std::span<const std::uint8_t>(gpu_marks));
  const std::array<double, 6> amounts = {
      gpu_amounts.mass,
      gpu_amounts.rest_volume,
      gpu_amounts.current_volume,
      gpu_amounts.momentum.x,
      gpu_amounts.momentum.y,
      gpu_amounts.momentum.z,
  };
  WriteResultDigest("RemoveParticles on the GPU, amounts", std::span<const double>(amounts));
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(RemoveParticles, OnGpu_AlreadyRemoved_IsBadInput) {
  std::expected<GpuParticles, ParticlesFailure> gpu_particles = BuildGpuParticles();
  ASSERT_TRUE(gpu_particles.has_value());
  ApplyCommittedValues(gpu_particles->particles, BuildCommittedValues());
  std::expected<ParticlesTry, ParticlesFailure> gpu_try = BuildTry(gpu_particles->particles);
  ASSERT_TRUE(gpu_try.has_value());
  const std::array<std::size_t, 2> first = {10, 700};
  ASSERT_TRUE(RemoveParticles(*gpu_try, 0, first, RemoveReason::kLeftDomain).has_value());
  const std::vector<std::uint8_t> marks_before = ReadMarks(gpu_particles->particles);
  // The index 700 has its mark, so the call fails whole and does not mark 5 or 2000.
  const std::array<std::size_t, 3> again = {5, 700, 2000};
  const std::expected<RemoveParticlesResult, ParticlesFailure> removed =
      RemoveParticles(*gpu_try, 0, again, RemoveReason::kThroughOutlet);
  ASSERT_FALSE(removed.has_value());
  EXPECT_EQ(removed.error().error, ParticlesError::kBadInput);
  EXPECT_EQ(removed.error().magnitude, 700.0);
  EXPECT_EQ(ReadMarks(gpu_particles->particles), marks_before);
  EXPECT_EQ(ParticlesTryAccess::State(*gpu_try).materials[0].removal_mark_count, 2U);
  // The same bad lists as on the CPU fail before any GPU call.
  const std::array<std::size_t, 2> outside = {5, kParticleCount};
  const std::expected<RemoveParticlesResult, ParticlesFailure> out_of_range =
      RemoveParticles(*gpu_try, 0, outside, RemoveReason::kLeftDomain);
  ASSERT_FALSE(out_of_range.has_value());
  EXPECT_EQ(out_of_range.error().error, ParticlesError::kBadInput);
  EXPECT_EQ(ReadMarks(gpu_particles->particles), marks_before);
  WriteResultDigest("RemoveParticles on the GPU, marks after bad input", std::span<const std::uint8_t>(marks_before));
}

TEST(RemoveParticles, OnGpu_RejectedTry_LeavesNoMark) {
  std::expected<GpuParticles, ParticlesFailure> gpu_particles = BuildGpuParticles();
  ASSERT_TRUE(gpu_particles.has_value());
  ApplyCommittedValues(gpu_particles->particles, BuildCommittedValues());
  {
    std::expected<ParticlesTry, ParticlesFailure> gpu_try = BuildTry(gpu_particles->particles);
    ASSERT_TRUE(gpu_try.has_value());
    const std::vector<std::size_t> indexes = BuildRemovedIndexes();
    ASSERT_TRUE(RemoveParticles(*gpu_try, 0, indexes, RemoveReason::kLeftDomain).has_value());
    RejectTry(gpu_particles->particles, std::move(*gpu_try));
  }
  EXPECT_EQ(ReadMarks(gpu_particles->particles), std::vector<std::uint8_t>(kParticleCount, 0));
  EXPECT_EQ(gpu_particles->particles.particle_count(0), kParticleCount);
}

}  // namespace
}  // namespace fluidity::particles
