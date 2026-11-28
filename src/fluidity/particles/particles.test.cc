#include "fluidity/particles/particles.h"

#include <gtest/gtest.h>

#include <array>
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
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particle_memory_estimate.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/particles_storage.h"
#include "fluidity/particles/testing/particles_support.h"

namespace fluidity::particles {
namespace {

constexpr std::size_t kLimit = 1000;  // Particles of each material.
constexpr std::size_t kWaiting = 100;
constexpr std::uint32_t kBlocks = 64;

MaterialParticlesSettings BuildLiquid() {
  return {.material_id = 1, .max_particle_count = kLimit};
}

// The six materials of the support library at the limit of these tests.
std::array<MaterialParticlesSettings, 6> BuildSixAtTestLimit() {
  std::array<MaterialParticlesSettings, 6> materials = BuildSixMaterials();
  for (MaterialParticlesSettings& material : materials) {
    material.max_particle_count = kLimit;
  }
  return materials;
}

ParticlesSettings BuildSettings(std::span<const MaterialParticlesSettings> materials, std::uint32_t max_cell_blocks) {
  return {
      .materials = materials,
      .max_added_per_try = kWaiting,
      .max_cell_blocks = max_cell_blocks,
      .run_on = RunOn::kCpu,
  };
}

// The bytes of a CPU run memory that holds exactly the pieces of `settings`.
std::size_t ComputeBytesOf(const ParticlesSettings& settings) {
  const std::vector<MemoryEstimateEntry> estimate = BuildParticlesMemoryEstimate(settings);
  const MemoryCounts no_counts;
  const std::uint64_t run_on_bytes = ComputeRunMemoryBytes(estimate, no_counts, MemoryWhere::kRunOn);
  const std::uint64_t cpu_bytes = ComputeRunMemoryBytes(estimate, no_counts, MemoryWhere::kCpu);
  return run_on_bytes + cpu_bytes;
}

RunMemory BuildMemoryOf(const ParticlesSettings& settings) {
  std::expected<RunMemory, BufferError> run_memory = BuildRunMemory(RunOn::kCpu, ComputeBytesOf(settings));
  EXPECT_TRUE(run_memory.has_value());
  return std::move(*run_memory);
}

// The bytes of the entries that are not the order buffers or the sum buffers, which depend on the largest limit only.
std::uint64_t ComputeBytesWithoutSharedBuffers(const std::vector<MemoryEstimateEntry>& estimate) {
  std::uint64_t bytes = 0;
  for (const MemoryEstimateEntry& entry : estimate) {
    if (entry.name != "particles: order buffers" && entry.name != "particles: sum buffers") {
      bytes += entry.given_count * entry.bytes_each * entry.copies;
    }
  }
  return bytes;
}

TEST(BuildParticles, LiquidOnly_AllocatesNoExtraArrays) {
  const std::array materials = {BuildLiquid()};
  const ParticlesSettings settings = BuildSettings(materials, kBlocks);
  RunMemory run_memory = BuildMemoryOf(settings);
  std::expected<Particles, ParticlesFailure> particles = BuildParticles(settings, run_memory);
  ASSERT_TRUE(particles.has_value());
  const MaterialStorage& arrays = ToStorage(*particles).arrays[0];
  EXPECT_EQ(arrays.ingredient_fractions.committed.size(), 0U);
  EXPECT_EQ(arrays.springy_deformation.committed.size(), 0U);
  EXPECT_EQ(arrays.permanent_volume_change.committed.size(), 0U);
  EXPECT_EQ(arrays.plate_side.committed.size(), 0U);
  EXPECT_EQ(arrays.waiting_list.plate_side.size(), 0U);
  EXPECT_EQ(arrays.position.committed.size(), kLimit);
  EXPECT_EQ(arrays.position.for_try.size(), kLimit);
  EXPECT_EQ(arrays.waiting_list.position.size(), kWaiting);
  EXPECT_EQ(arrays.group_begin.committed.size(), kBlocks + 1U);
  EXPECT_EQ(arrays.cell_begin.committed.size(), kBlocks * 64U);
}

TEST(BuildParticles, MergeWaitPassesOnlyForSplitAndMergedMaterials) {
  const std::array<MaterialParticlesSettings, 6> materials = BuildSixAtTestLimit();
  const ParticlesSettings settings = BuildSettings(materials, kBlocks);
  RunMemory run_memory = BuildMemoryOf(settings);
  std::expected<Particles, ParticlesFailure> particles = BuildParticles(settings, run_memory);
  ASSERT_TRUE(particles.has_value());
  // Liquid, mixture, snow, springy solid, gas markers, liquid with a plate side.
  const std::array<std::size_t, 6> expected = {kLimit, kLimit, 0, 0, kLimit, kLimit};
  for (std::size_t index = 0; index < materials.size(); ++index) {
    const MaterialStorage& arrays = ToStorage(*particles).arrays[index];
    EXPECT_EQ(arrays.merge_wait_passes.committed.size(), expected[index]) << index;
    EXPECT_EQ(arrays.merge_wait_passes.for_try.size(), expected[index]) << index;
  }
  EXPECT_EQ(ToStorage(*particles).arrays[1].ingredient_fractions.committed.size(), kLimit * 3U);
}

TEST(BuildParticles, ZeroMaterialIdOrRepeatedId_IsBadInput) {
  std::array<MaterialParticlesSettings, 2> materials = {BuildLiquid(), BuildLiquid()};
  materials[1].material_id = 2;
  RunMemory run_memory = BuildMemoryOf(BuildSettings(materials, kBlocks));

  materials[1].material_id = 0;
  std::expected<Particles, ParticlesFailure> zero = BuildParticles(BuildSettings(materials, kBlocks), run_memory);
  ASSERT_FALSE(zero.has_value());
  EXPECT_EQ(zero.error().error, ParticlesError::kBadInput);
  EXPECT_EQ(zero.error().material_index, 1U);

  materials[1].material_id = 1;
  std::expected<Particles, ParticlesFailure> repeated = BuildParticles(BuildSettings(materials, kBlocks), run_memory);
  ASSERT_FALSE(repeated.has_value());
  EXPECT_EQ(repeated.error().error, ParticlesError::kBadInput);
  EXPECT_EQ(repeated.error().material_index, 1U);
  EXPECT_EQ(run_memory.handed_out_bytes(), 0U);
}

TEST(BuildParticles, TooManyIngredients_IsBadInput) {
  std::array materials = {BuildLiquid()};
  RunMemory run_memory = BuildMemoryOf(BuildSettings(materials, kBlocks));
  materials[0].ingredient_count = 9;
  const std::expected<Particles, ParticlesFailure> nine = BuildParticles(BuildSettings(materials, kBlocks), run_memory);
  ASSERT_FALSE(nine.has_value());
  EXPECT_EQ(nine.error().error, ParticlesError::kBadInput);
  EXPECT_EQ(nine.error().magnitude, 9.0);
  materials[0].ingredient_count = 0;
  const std::expected<Particles, ParticlesFailure> none = BuildParticles(BuildSettings(materials, kBlocks), run_memory);
  ASSERT_FALSE(none.has_value());
  EXPECT_EQ(none.error().error, ParticlesError::kBadInput);
  materials[0].ingredient_count = kMaxIngredientCount;
  const ParticlesSettings eight = BuildSettings(materials, kBlocks);
  RunMemory eight_memory = BuildMemoryOf(eight);
  EXPECT_TRUE(BuildParticles(eight, eight_memory).has_value());
}

TEST(BuildParticles, ZeroMaxCellBlocks_IsBadInput) {
  const std::array materials = {BuildLiquid()};
  RunMemory run_memory = BuildMemoryOf(BuildSettings(materials, kBlocks));
  const std::expected<Particles, ParticlesFailure> particles = BuildParticles(BuildSettings(materials, 0), run_memory);
  ASSERT_FALSE(particles.has_value());
  EXPECT_EQ(particles.error().error, ParticlesError::kBadInput);
}

void CheckFreshNumbers(const Particles& particles) {
  EXPECT_EQ(particles.material_count(), 6U);
  EXPECT_EQ(particles.run_on(), RunOn::kCpu);
  EXPECT_EQ(particles.time(), 0.0);
  EXPECT_EQ(particles.next_particle_id(), 1U);
}

void CheckFreshVersions(const Particles& particles) {
  EXPECT_EQ(particles.state_version(), 0U);
  EXPECT_EQ(particles.grouping_version(), 0U);
  EXPECT_EQ(particles.grid_version().value, 0U);
}

void CheckFreshMaterial(const Particles& particles, std::size_t index, std::uint64_t material_id) {
  EXPECT_EQ(particles.particle_count(index), 0U) << index;
  EXPECT_EQ(particles.material(index).material_id, material_id) << index;
  EXPECT_EQ(particles.material(index).max_particle_count, kLimit) << index;
}

TEST(BuildParticles, Fresh_HasNoParticles) {
  const std::array<MaterialParticlesSettings, 6> materials = BuildSixAtTestLimit();
  const ParticlesSettings settings = BuildSettings(materials, kBlocks);
  RunMemory run_memory = BuildMemoryOf(settings);
  const std::expected<Particles, ParticlesFailure> particles = BuildParticles(settings, run_memory);
  ASSERT_TRUE(particles.has_value());
  CheckFreshNumbers(*particles);
  CheckFreshVersions(*particles);
  for (std::size_t index = 0; index < materials.size(); ++index) {
    CheckFreshMaterial(*particles, index, materials[index].material_id);
  }
}

TEST(BuildParticles, IntoRunMemory_HandsOutExactlyTheEstimate) {
  const std::array<MaterialParticlesSettings, 6> materials = BuildSixAtTestLimit();
  const ParticlesSettings settings = BuildSettings(materials, kBlocks);
  RunMemory run_memory = BuildMemoryOf(settings);
  const std::expected<Particles, ParticlesFailure> particles = BuildParticles(settings, run_memory);
  ASSERT_TRUE(particles.has_value());
  EXPECT_EQ(run_memory.handed_out_bytes(), run_memory.reserved_bytes());
  EXPECT_EQ(run_memory.unused_bytes(), 0U);
  // One piece for each copy of each entry that holds bytes.
  const std::vector<MemoryEstimateEntry> estimate = BuildParticlesMemoryEstimate(settings);
  std::size_t piece_count = 0;
  for (const MemoryEstimateEntry& entry : estimate) {
    if (entry.given_count * entry.bytes_each > 0) {
      piece_count += entry.copies;
    }
  }
  EXPECT_EQ(run_memory.live_piece_count(), piece_count);
}

TEST(BuildParticles, RunMemoryOnePieceShort_IsOutOfMemory) {
  const std::array materials = {BuildLiquid()};
  const ParticlesSettings settings = BuildSettings(materials, kBlocks);
  std::expected<RunMemory, BufferError> run_memory = BuildRunMemory(RunOn::kCpu, ComputeBytesOf(settings) - 256);
  ASSERT_TRUE(run_memory.has_value());
  const std::expected<Particles, ParticlesFailure> particles = BuildParticles(settings, *run_memory);
  ASSERT_FALSE(particles.has_value());
  EXPECT_EQ(particles.error().error, ParticlesError::kOutOfMemory);
  // The last piece is the GPU failure record, 24 bytes.
  EXPECT_EQ(particles.error().magnitude, 24.0);
}

TEST(BuildParticles, EntriesDisagreeWithWalk_IsInternalFault) {
  const std::array materials = {BuildLiquid()};
  const ParticlesSettings settings = BuildSettings(materials, kBlocks);
  RunMemory run_memory = BuildMemoryOf(settings);
  std::vector<MemoryEstimateEntry> estimate = BuildParticlesMemoryEstimate(settings);

  std::vector<MemoryEstimateEntry> one_short = estimate;
  one_short.pop_back();
  const std::expected<Particles, ParticlesFailure> short_result =
      BuildParticlesFromEntries(settings, one_short, run_memory);
  ASSERT_FALSE(short_result.has_value());
  EXPECT_EQ(short_result.error().error, ParticlesError::kInternalFault);

  std::vector<MemoryEstimateEntry> one_more = estimate;
  one_more.push_back(estimate.back());
  const std::expected<Particles, ParticlesFailure> more_result =
      BuildParticlesFromEntries(settings, one_more, run_memory);
  ASSERT_FALSE(more_result.has_value());
  EXPECT_EQ(more_result.error().error, ParticlesError::kInternalFault);

  estimate[0].copies = 1;
  const std::expected<Particles, ParticlesFailure> copies_result =
      BuildParticlesFromEntries(settings, estimate, run_memory);
  ASSERT_FALSE(copies_result.has_value());
  EXPECT_EQ(copies_result.error().error, ParticlesError::kInternalFault);
  // Nothing was taken before the disagreement was found.
  EXPECT_EQ(run_memory.handed_out_bytes(), 0U);
}

TEST(BuildParticlesMemoryEstimate, EveryMaterialKind_MatchesAllocation) {
  const std::array<MaterialParticlesSettings, 6> materials = BuildSixAtTestLimit();
  // Bytes per particle: liquid, mixture of 3, snow, springy solid, gas markers, liquid with a plate side.
  const std::array<std::uint64_t, 6> bytes_per_particle = {407, 407 + 48, 565, 565, 407, 407 + 16};
  for (std::size_t index = 0; index < materials.size(); ++index) {
    const std::array one = {materials[index]};
    const ParticlesSettings settings = BuildSettings(one, kBlocks);
    RunMemory run_memory = BuildMemoryOf(settings);
    const std::expected<Particles, ParticlesFailure> particles = BuildParticles(settings, run_memory);
    ASSERT_TRUE(particles.has_value()) << index;
    const std::vector<MemoryEstimateEntry> estimate = BuildParticlesMemoryEstimate(settings);
    EXPECT_EQ(ComputeMemoryBytes(estimate, {}), ComputeAllocatedBytes(*particles)) << index;

    // Raising only the particle limit adds bytes_per_particle for each particle, the entries of the waiting list and
    // the blocks not counted.
    std::array bigger = {materials[index]};
    bigger[0].max_particle_count = kLimit + 1000;
    const std::uint64_t added =
        ComputeBytesWithoutSharedBuffers(BuildParticlesMemoryEstimate(BuildSettings(bigger, kBlocks)))
        - ComputeBytesWithoutSharedBuffers(estimate);
    EXPECT_EQ(added, bytes_per_particle[index] * 1000) << index;
  }
}

// Fills the committed positions of material 0 with a pattern and gives it three particles.
void ApplyThreeParticles(Particles& particles) {
  const std::array<std::uint64_t, 3> ids = {5, 6, 7};
  ASSERT_TRUE(ApplyCommittedIdForTest(particles, 0, ids).has_value());
  const std::array<std::uint8_t, 3> passes = {1, 2, 3};
  ASSERT_TRUE(ApplyMergeWaitPassesForTest(particles, 0, passes).has_value());
  const Vec3 first = {.x = 1, .y = 2, .z = 3};
  const Vec3 second = {.x = 4, .y = 5, .z = 6};
  const Vec3 third = {.x = 7, .y = 8, .z = 9};
  const std::array<Vec3, 3> positions = {first, second, third};
  ASSERT_TRUE(
      WriteBuffer(std::span<const Vec3>(positions), ToStorage(particles).arrays[0].position.committed, 0).has_value()
  );
  ApplyNextParticleIdForTest(particles, 8);
  ApplyCommittedStateForTest(
      particles,
      {.time = 2.5, .state_version = 4, .grouping_version = 3, .grid_version = {.value = 9}, .grouped_block_count = 2}
  );
  const std::array<std::uint64_t, 3> group_begin = {0, 2, 3};
  ASSERT_TRUE(
      WriteBuffer(std::span<const std::uint64_t>(group_begin), ToStorage(particles).arrays[0].group_begin.committed, 0)
          .has_value()
  );
}

// Reads the first `count` values of a buffer on the CPU, failing the test when the read fails.
template <BufferValue Value>
std::vector<Value> ReadFirst(const Buffer<Value>& buffer, std::size_t count) {
  std::vector<Value> values(count);
  const std::expected<void, BufferError> read = ReadBuffer(buffer, 0, std::span<Value>(values));
  EXPECT_TRUE(read.has_value());
  return values;
}

void CheckThreeParticlesNumbersAreKept(const Particles& particles) {
  EXPECT_EQ(particles.particle_count(0), 3U);
  EXPECT_EQ(particles.time(), 2.5);
  EXPECT_EQ(particles.state_version(), 4U);
  EXPECT_EQ(particles.grouping_version(), 3U);
  EXPECT_EQ(particles.grid_version().value, 9U);
  EXPECT_EQ(particles.next_particle_id(), 8U);
}

void CheckThreeParticlesAreKept(const Particles& particles) {
  CheckThreeParticlesNumbersAreKept(particles);
  const MaterialStorage& arrays = ToStorage(particles).arrays[0];
  EXPECT_EQ(ReadFirst(arrays.id.committed, 3), (std::vector<std::uint64_t>{5, 6, 7}));
  EXPECT_EQ(ReadFirst(arrays.merge_wait_passes.committed, 3), (std::vector<std::uint8_t>{1, 2, 3}));
  EXPECT_EQ(ReadFirst(arrays.group_begin.committed, 3), (std::vector<std::uint64_t>{0, 2, 3}));
  const std::vector<Vec3> positions = ReadFirst(arrays.position.committed, 3);
  EXPECT_EQ(positions[0].x + positions[1].y + positions[2].z, 15.0);
}

TEST(ApplyParticleLimits, RaisedLimit_KeepsCountsAndVersions) {
  const std::array materials = {BuildLiquid()};
  const ParticlesSettings settings = BuildSettings(materials, kBlocks);
  std::array bigger = {materials[0]};
  bigger[0].max_particle_count = 2000;
  // The blocks outlive the particles that hold pieces of them.
  RunMemory new_memory = BuildMemoryOf(BuildSettings(bigger, kBlocks));
  RunMemory old_memory = BuildMemoryOf(settings);
  std::expected<Particles, ParticlesFailure> particles = BuildParticles(settings, old_memory);
  ASSERT_TRUE(particles.has_value());
  ApplyThreeParticles(*particles);

  const std::array<std::size_t, 1> limits = {2000};
  const auto applied = ApplyParticleLimits(*particles, limits, kBlocks, new_memory);
  ASSERT_TRUE(applied.has_value()) << static_cast<int>(applied.error().error) << " " << applied.error().magnitude;
  EXPECT_EQ(particles->material(0).max_particle_count, 2000U);
  EXPECT_EQ(ToStorage(*particles).arrays[0].position.committed.size(), 2000U);
  CheckThreeParticlesAreKept(*particles);
}

TEST(ApplyParticleLimits, RaisedBlockLimit_ReallocatesBlockTables) {
  const std::array materials = {BuildLiquid()};
  const ParticlesSettings settings = BuildSettings(materials, 64);
  RunMemory new_memory = BuildMemoryOf(BuildSettings(materials, 128));
  RunMemory old_memory = BuildMemoryOf(settings);
  std::expected<Particles, ParticlesFailure> particles = BuildParticles(settings, old_memory);
  ASSERT_TRUE(particles.has_value());
  ApplyThreeParticles(*particles);

  const std::array<std::size_t, 1> limits = {kLimit};
  ASSERT_TRUE(ApplyParticleLimits(*particles, limits, 128, new_memory).has_value());
  const MaterialStorage& arrays = ToStorage(*particles).arrays[0];
  EXPECT_EQ(arrays.group_begin.committed.size(), 129U);
  EXPECT_EQ(arrays.cell_begin.committed.size(), 128U * 64U);
  EXPECT_EQ(arrays.written_marks.size(), 128U);
  EXPECT_EQ(arrays.loaded_block_origin.size(), 128U);
  EXPECT_EQ(ToStorage(*particles).max_cell_blocks, 128U);
  CheckThreeParticlesAreKept(*particles);
}

TEST(ApplyParticleLimits, BelowCurrentCount_IsBadInput) {
  const std::array materials = {BuildLiquid()};
  const ParticlesSettings settings = BuildSettings(materials, kBlocks);
  RunMemory old_memory = BuildMemoryOf(settings);
  std::expected<Particles, ParticlesFailure> particles = BuildParticles(settings, old_memory);
  ASSERT_TRUE(particles.has_value());
  ApplyThreeParticles(*particles);
  RunMemory new_memory = BuildMemoryOf(settings);
  const std::array<std::size_t, 1> limits = {2};
  const std::expected<void, ParticlesFailure> applied = ApplyParticleLimits(*particles, limits, kBlocks, new_memory);
  ASSERT_FALSE(applied.has_value());
  EXPECT_EQ(applied.error().error, ParticlesError::kBadInput);
  EXPECT_EQ(applied.error().material_index, 0U);
  EXPECT_EQ(applied.error().magnitude, 3.0);
  EXPECT_EQ(particles->material(0).max_particle_count, kLimit);
  EXPECT_EQ(new_memory.handed_out_bytes(), 0U);
  CheckThreeParticlesAreKept(*particles);
}

TEST(ApplyParticleLimits, LowerBlockLimit_IsBadInput) {
  const std::array materials = {BuildLiquid()};
  const ParticlesSettings settings = BuildSettings(materials, kBlocks);
  RunMemory old_memory = BuildMemoryOf(settings);
  std::expected<Particles, ParticlesFailure> particles = BuildParticles(settings, old_memory);
  ASSERT_TRUE(particles.has_value());
  RunMemory new_memory = BuildMemoryOf(settings);
  const std::array<std::size_t, 1> limits = {kLimit};
  const std::expected<void, ParticlesFailure> applied =
      ApplyParticleLimits(*particles, limits, kBlocks - 1, new_memory);
  ASSERT_FALSE(applied.has_value());
  EXPECT_EQ(applied.error().error, ParticlesError::kBadInput);
  EXPECT_EQ(ToStorage(*particles).max_cell_blocks, kBlocks);
  const std::array<std::size_t, 2> too_many = {kLimit, kLimit};
  EXPECT_FALSE(ApplyParticleLimits(*particles, too_many, kBlocks, new_memory).has_value());
}

TEST(ApplyParticleLimits, IntoNewRunMemory_HandsOutExactlyTheNewEstimate) {
  const std::array<MaterialParticlesSettings, 6> materials = BuildSixAtTestLimit();
  const ParticlesSettings settings = BuildSettings(materials, kBlocks);
  std::array<MaterialParticlesSettings, 6> bigger = materials;
  std::array<std::size_t, 6> limits = {};
  for (std::size_t index = 0; index < bigger.size(); ++index) {
    bigger[index].max_particle_count = kLimit + (100 * (index + 1));
    limits[index] = bigger[index].max_particle_count;
  }
  const ParticlesSettings new_settings = BuildSettings(bigger, kBlocks + 10);
  RunMemory new_memory = BuildMemoryOf(new_settings);
  RunMemory old_memory = BuildMemoryOf(settings);
  std::expected<Particles, ParticlesFailure> particles = BuildParticles(settings, old_memory);
  ASSERT_TRUE(particles.has_value());
  ASSERT_TRUE(ApplyParticleLimits(*particles, limits, kBlocks + 10, new_memory).has_value());
  EXPECT_EQ(new_memory.unused_bytes(), 0U);
  EXPECT_EQ(ComputeAllocatedBytes(*particles), ComputeMemoryBytes(BuildParticlesMemoryEstimate(new_settings), {}));
}

TEST(ApplyParticleLimits, RunMemoryTooSmall_LeavesTheParticlesUsable) {
  const std::array materials = {BuildLiquid()};
  const ParticlesSettings settings = BuildSettings(materials, kBlocks);
  RunMemory old_memory = BuildMemoryOf(settings);
  std::expected<Particles, ParticlesFailure> particles = BuildParticles(settings, old_memory);
  ASSERT_TRUE(particles.has_value());
  ApplyThreeParticles(*particles);

  std::array bigger = {materials[0]};
  bigger[0].max_particle_count = 2000;
  std::expected<RunMemory, BufferError> small_memory =
      BuildRunMemory(RunOn::kCpu, ComputeBytesOf(BuildSettings(bigger, kBlocks)) - 256);
  ASSERT_TRUE(small_memory.has_value());
  const std::array<std::size_t, 1> limits = {2000};
  const std::expected<void, ParticlesFailure> applied = ApplyParticleLimits(*particles, limits, kBlocks, *small_memory);
  ASSERT_FALSE(applied.has_value());
  EXPECT_EQ(applied.error().error, ParticlesError::kOutOfMemory);
  EXPECT_EQ(particles->material(0).max_particle_count, kLimit);
  EXPECT_EQ(ToStorage(*particles).arrays[0].position.committed.size(), kLimit);
  CheckThreeParticlesAreKept(*particles);
}

TEST(ApplyParticleLimits, InsideATry_IsTryInProgress) {
  const std::array materials = {BuildLiquid()};
  const ParticlesSettings settings = BuildSettings(materials, kBlocks);
  RunMemory old_memory = BuildMemoryOf(settings);
  std::expected<Particles, ParticlesFailure> particles = BuildParticles(settings, old_memory);
  ASSERT_TRUE(particles.has_value());
  ToStorage(*particles).try_in_progress = true;
  RunMemory new_memory = BuildMemoryOf(settings);
  const std::array<std::size_t, 1> limits = {kLimit};
  const std::expected<void, ParticlesFailure> applied = ApplyParticleLimits(*particles, limits, kBlocks, new_memory);
  ASSERT_FALSE(applied.has_value());
  EXPECT_EQ(applied.error().error, ParticlesError::kTryInProgress);
}

TEST(BuildFieldsToRead, Fresh_GivesAViewOfNoParticles) {
  const std::array materials = {BuildLiquid()};
  const ParticlesSettings settings = BuildSettings(materials, kBlocks);
  RunMemory run_memory = BuildMemoryOf(settings);
  const std::expected<Particles, ParticlesFailure> particles = BuildParticles(settings, run_memory);
  ASSERT_TRUE(particles.has_value());
  const std::expected<ParticleFields, ParticlesFailure> fields =
      BuildFieldsToRead(*particles, 0, {.first_block = 0, .block_count = 0});
  ASSERT_TRUE(fields.has_value());
  EXPECT_EQ(fields->particle_count, 0U);
  EXPECT_NE(fields->id, nullptr);
  EXPECT_EQ(fields->springy_deformation, nullptr);
  EXPECT_EQ(fields->velocity.for_this_step, nullptr);
  EXPECT_FALSE(BuildFieldsToRead(*particles, 0, {.first_block = 0, .block_count = 1}).has_value());
  EXPECT_FALSE(BuildFieldsToRead(*particles, 1, {.first_block = 0, .block_count = 0}).has_value());
}

TEST(BuildFieldsToRead, TwoBlocks_GiveTheirParticlesAndTablePointers) {
  const std::array materials = {BuildLiquid()};
  const ParticlesSettings settings = BuildSettings(materials, kBlocks);
  RunMemory run_memory = BuildMemoryOf(settings);
  std::expected<Particles, ParticlesFailure> particles = BuildParticles(settings, run_memory);
  ASSERT_TRUE(particles.has_value());
  ApplyThreeParticles(*particles);
  const std::expected<ParticleFields, ParticlesFailure> fields =
      BuildFieldsToRead(*particles, 0, {.first_block = 1, .block_count = 1});
  ASSERT_TRUE(fields.has_value());
  EXPECT_EQ(fields->particle_count, 1U);
  const MaterialStorage& arrays = ToStorage(*particles).arrays[0];
  EXPECT_EQ(fields->id, arrays.id.committed.data());
  EXPECT_EQ(fields->group_begin, arrays.group_begin.committed.data() + 1);
  EXPECT_EQ(fields->cell_begin, arrays.cell_begin.committed.data() + 64);
  EXPECT_NE(fields->merge_wait_passes, nullptr);
  const std::expected<ParticleFields, ParticlesFailure> all =
      BuildFieldsToRead(*particles, 0, {.first_block = 0, .block_count = 2});
  ASSERT_TRUE(all.has_value());
  EXPECT_EQ(all->particle_count, 3U);
}

TEST(BuildFieldsToRead, RangeOutsideGrid_IsBadInput) {
  const std::array materials = {BuildLiquid()};
  const ParticlesSettings settings = BuildSettings(materials, kBlocks);
  RunMemory run_memory = BuildMemoryOf(settings);
  std::expected<Particles, ParticlesFailure> particles = BuildParticles(settings, run_memory);
  ASSERT_TRUE(particles.has_value());
  ApplyThreeParticles(*particles);
  for (const grid::CellBlockRange range : {
           grid::CellBlockRange{.first_block = 1, .block_count = 2},
           grid::CellBlockRange{.first_block = 3, .block_count = 1},
           grid::CellBlockRange{.first_block = 0, .block_count = 3},
       }) {
    const std::expected<ParticleFields, ParticlesFailure> fields = BuildFieldsToRead(*particles, 0, range);
    ASSERT_FALSE(fields.has_value());
    EXPECT_EQ(fields.error().error, ParticlesError::kBadInput);
  }
}

TEST(BuildFieldsToRead, EmptyRange_IsBadInput) {
  const std::array materials = {BuildLiquid()};
  const ParticlesSettings settings = BuildSettings(materials, kBlocks);
  RunMemory run_memory = BuildMemoryOf(settings);
  std::expected<Particles, ParticlesFailure> particles = BuildParticles(settings, run_memory);
  ASSERT_TRUE(particles.has_value());
  ApplyThreeParticles(*particles);
  const std::expected<ParticleFields, ParticlesFailure> fields =
      BuildFieldsToRead(*particles, 0, {.first_block = 1, .block_count = 0});
  ASSERT_FALSE(fields.has_value());
  EXPECT_EQ(fields.error().error, ParticlesError::kBadInput);
}

}  // namespace
}  // namespace fluidity::particles
