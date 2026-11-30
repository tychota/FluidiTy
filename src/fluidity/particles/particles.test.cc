#include "fluidity/particles/particles.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/mat3.h"
#include "fluidity/base/memory_count.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/particles/add_particles.h"
#include "fluidity/particles/group_particles_by_block.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particle_memory_estimate.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/particles_storage.h"
#include "fluidity/particles/particles_try.h"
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

TEST(BuildParticles, ZeroMaxParticleCount_IsBadInput) {
  std::array<MaterialParticlesSettings, 2> materials = {BuildLiquid(), BuildLiquid()};
  materials[1].material_id = 2;
  RunMemory run_memory = BuildMemoryOf(BuildSettings(materials, kBlocks));
  materials[1].max_particle_count = 0;
  const std::expected<Particles, ParticlesFailure> particles =
      BuildParticles(BuildSettings(materials, kBlocks), run_memory);
  ASSERT_FALSE(particles.has_value());
  EXPECT_EQ(particles.error().error, ParticlesError::kBadInput);
  EXPECT_EQ(particles.error().material_index, 1U);
  EXPECT_EQ(particles.error().magnitude, 0.0);
  EXPECT_EQ(run_memory.handed_out_bytes(), 0U);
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

  std::vector<MemoryEstimateEntry> one_copy = estimate;
  one_copy[0].copies = 1;
  const std::expected<Particles, ParticlesFailure> copies_result =
      BuildParticlesFromEntries(settings, one_copy, run_memory);
  ASSERT_FALSE(copies_result.has_value());
  EXPECT_EQ(copies_result.error().error, ParticlesError::kInternalFault);

  std::vector<MemoryEstimateEntry> other_bytes = estimate;
  other_bytes[1].bytes_each += 1;
  const std::expected<Particles, ParticlesFailure> bytes_result =
      BuildParticlesFromEntries(settings, other_bytes, run_memory);
  ASSERT_FALSE(bytes_result.has_value());
  EXPECT_EQ(bytes_result.error().error, ParticlesError::kInternalFault);

  std::vector<MemoryEstimateEntry> other_name = estimate;
  other_name[2].name = "particles: something else";
  const std::expected<Particles, ParticlesFailure> name_result =
      BuildParticlesFromEntries(settings, other_name, run_memory);
  ASSERT_FALSE(name_result.has_value());
  EXPECT_EQ(name_result.error().error, ParticlesError::kInternalFault);
  // Nothing was taken before the disagreement was found.
  EXPECT_EQ(run_memory.handed_out_bytes(), 0U);
}

TEST(BuildParticlesMemoryEstimate, EveryMaterialKind_MatchesAllocation) {
  const std::array<MaterialParticlesSettings, 6> materials = BuildSixAtTestLimit();
  // Bytes per particle: liquid, mixture of 3, snow, springy solid, gas markers, liquid with a plate side.
  const std::array<std::uint64_t, 6> bytes_per_particle = {411, 411 + 48, 565, 565, 411, 411 + 16};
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

// One entry as design 5.11 item 8 gives it.
struct ExpectedEntry {
  std::string_view name;
  std::uint64_t given_count = 0;
  std::uint32_t bytes_each = 0;
  std::uint32_t copies = 1;
  KeptFor kept_for = KeptFor::kWholeRun;
};

// Committed and try copy: copies 2, kept for the whole run.
ExpectedEntry BuildTwoCopies(std::string_view name, std::uint64_t given_count, std::uint32_t bytes_each) {
  return {.name = name, .given_count = given_count, .bytes_each = bytes_each, .copies = 2};
}

// One copy, only a try uses it.
ExpectedEntry BuildOneStep(std::string_view name, std::uint64_t given_count, std::uint32_t bytes_each) {
  return {.name = name, .given_count = given_count, .bytes_each = bytes_each, .kept_for = KeptFor::kOneStepTry};
}

// One copy, kept for the whole run.
ExpectedEntry BuildOneCopy(std::string_view name, std::uint64_t given_count, std::uint32_t bytes_each) {
  return {.name = name, .given_count = given_count, .bytes_each = bytes_each};
}

constexpr std::uint64_t kLiquidLimit = 1000;  // Particles.
constexpr std::uint64_t kSnowLimit = 500;
constexpr std::uint64_t kCellPlaces = std::uint64_t{64} * kBlocks;  // 4096.

// The arrays one material holds in the waiting list: 100 entries each (kWaiting).
void ApplyWaitingListEntries(std::vector<ExpectedEntry>& entries, bool is_snow) {
  entries.push_back(BuildOneCopy("particles: waiting list: id", kWaiting, 8));
  entries.push_back(BuildOneCopy("particles: waiting list: position", kWaiting, 24));
  entries.push_back(BuildOneCopy("particles: waiting list: velocity for next step", kWaiting, 24));
  entries.push_back(BuildOneCopy("particles: waiting list: fitted velocity change", kWaiting, 72));
  entries.push_back(BuildOneCopy("particles: waiting list: mass", kWaiting, 8));
  entries.push_back(BuildOneCopy("particles: waiting list: rest volume", kWaiting, 8));
  entries.push_back(BuildOneCopy("particles: waiting list: volume ratio", kWaiting, 8));
  entries.push_back(BuildOneCopy("particles: waiting list: flags", kWaiting, 1));
  entries.push_back(BuildOneCopy("particles: waiting list: size level", kWaiting, 1));
  if (is_snow) {
    entries.push_back(BuildOneCopy("particles: waiting list: springy deformation", kWaiting, 72));
    entries.push_back(BuildOneCopy("particles: waiting list: permanent volume change", kWaiting, 8));
  } else {
    entries.push_back(BuildOneCopy("particles: waiting list: merge wait passes", kWaiting, 1));
  }
}

// The entries of a material with `count` particles, as design 5.11 item 8 lists them, in the order BuildParticles takes
// them. The waiting list and the arrays only a try uses are listed too.
void ApplyMaterialEntries(std::vector<ExpectedEntry>& entries, std::uint64_t count, bool is_snow) {
  entries.push_back(BuildTwoCopies("particles: id", count, 8));
  entries.push_back(BuildTwoCopies("particles: position", count, 24));
  entries.push_back(BuildTwoCopies("particles: position when grouped", count, 24));
  entries.push_back(BuildTwoCopies("particles: velocity for next step", count, 24));
  entries.push_back(BuildTwoCopies("particles: fitted velocity change", count, 72));
  entries.push_back(BuildTwoCopies("particles: mass", count, 8));
  entries.push_back(BuildTwoCopies("particles: rest volume", count, 8));
  entries.push_back(BuildTwoCopies("particles: volume ratio", count, 8));
  entries.push_back(BuildTwoCopies("particles: flags", count, 1));
  entries.push_back(BuildTwoCopies("particles: size level", count, 1));
  if (is_snow) {
    entries.push_back(BuildTwoCopies("particles: springy deformation", count, 72));
    entries.push_back(BuildTwoCopies("particles: permanent volume change", count, 8));
  } else {
    entries.push_back(BuildTwoCopies("particles: merge wait passes", count, 1));
  }
  entries.push_back(BuildTwoCopies("particles: group begin", kBlocks + 1U, 8));
  entries.push_back(BuildTwoCopies("particles: cell begin", kCellPlaces, 4));
  entries.push_back(BuildOneStep("particles: velocity for this step", count, 24));
  entries.push_back(BuildOneStep("particles: removal marks", count, 1));
  entries.push_back(BuildOneStep("particles: written marks", kBlocks, 2));
  entries.push_back(BuildOneCopy("particles: grouping keys", count + kWaiting, 8));
  entries.push_back(BuildOneCopy("particles: first order", count + kWaiting, 4));
  entries.push_back(BuildOneCopy("particles: second order", count + kWaiting, 4));
  entries.push_back(BuildOneCopy("particles: regroup working array", count, 8));
  ApplyWaitingListEntries(entries, is_snow);
  if (!is_snow) {
    // Two entries of one copy, as the paper's table lists them: 4 bytes for each particle, then 4 for each of the 4096
    // cell places.
    entries.push_back(BuildOneCopy("particles: count rule counts", count, 4));
    entries.push_back(BuildOneCopy("particles: count rule counts", kCellPlaces, 4));
  }
}

void CheckEntryKind(const MemoryEstimateEntry& entry, const ExpectedEntry& expected, std::size_t position) {
  EXPECT_EQ(entry.name, expected.name) << position;
  EXPECT_EQ(entry.counted_per, CountedPer::kGivenCount) << position;
  EXPECT_EQ(entry.kept_for, expected.kept_for) << expected.name;
  EXPECT_EQ(entry.where, MemoryWhere::kRunOn) << expected.name;
}

void CheckEntry(const MemoryEstimateEntry& entry, const ExpectedEntry& expected, std::size_t position) {
  CheckEntryKind(entry, expected, position);
  EXPECT_EQ(entry.given_count, expected.given_count) << expected.name;
  EXPECT_EQ(entry.bytes_each, expected.bytes_each) << expected.name;
  EXPECT_EQ(entry.copies, expected.copies) << expected.name;
}

// The bytes of an entry that holds `bytes` in one piece, however the entry splits them into items.
void CheckOnceEntry(const MemoryEstimateEntry& entry, std::string_view name, std::uint64_t bytes) {
  EXPECT_EQ(entry.name, name);
  EXPECT_EQ(entry.given_count * entry.bytes_each, bytes) << name;
  EXPECT_EQ(entry.copies, 1U) << name;
  EXPECT_EQ(entry.kept_for, KeptFor::kWholeRun) << name;
  EXPECT_EQ(entry.where, MemoryWhere::kRunOn) << name;
}

std::array<MaterialParticlesSettings, 2> BuildLiquidAndSnow() {
  const MaterialParticlesSettings liquid{.material_id = 1, .max_particle_count = kLiquidLimit};
  const MaterialParticlesSettings snow{
      .material_id = 2,
      .extra_fields = {.has_springy_deformation = true, .has_permanent_volume_change = true},
      .count_rule = CountRule::kKeepsItsCount,
      .max_particle_count = kSnowLimit,
  };
  return {liquid, snow};
}

// Design 5.11 item 8, worked by hand for one liquid of 1000 particles and one snow of 500, with 100 waiting and 64
// blocks (4096 cell places). The numbers do not come from the code.
//
// Liquid: committed and try arrays 8 + 24 + 24 + 24 + 72 + 8 + 8 + 8 + 1 + 1 + 1 (merge wait passes) = 179 bytes, two
//   copies. group_begin: 65 items of 8; cell_begin: 4096 items of 4. Try only: velocity for this step 24 and removal
//   marks 1 for each particle; written marks 2 for each block. One copy: grouping keys 8
//   and two orders of 4 for 1000 + 100 items, regroup working array 8 for 1000. Waiting list, 100 items, every array
//   except position when grouped and velocity for this step: 8 + 24 + 24 + 72 + 8 + 8 + 8 + 1 + 1 + 1 = 155 bytes.
// Snow: no merge wait passes, springy deformation 72 and permanent volume change 8 in their place and in the waiting
//   list: committed 178 + 72 + 8 = 258, waiting 154 + 72 + 8 = 234 bytes.
// Once: order buffers: on the CPU 4 bytes for each item and 8192 fixed, on the GPU 6 and 4096 (stable_order.h). Their
//   items: the larger of 1000 + 100 (the most particles one material groups at once) and 64 x 64 + 1 = 4097 (the cell
//   places a prefix sum writes): 4097. CPU 4 x 4097 + 8192 = 24580 bytes; GPU 6 x 4097 + 4096 = 28678 bytes. Sum
//   buffers: the larger of 1000 and 64 blocks: 1000 items; the CPU needs none, the GPU 14 x 1000 + 128 = 14128 bytes.
//   Lowest failing id 1 x 8; GPU failure 1 x 24.
// Count rule (the liquid may be split and merged, snow keeps its count): counts 4 bytes for each of the 1000 particles
//   and 4 for each of the 4096 cell places; once, a status record of 25 numbers of 8 bytes (200 bytes) for the one
//   such material, 64 blocks of 8 bytes of new particles for each block and such material, and two energy partials of
//   64 x 8 bytes each.
TEST(BuildParticlesMemoryEstimate, LiquidWithSnow_MatchTheDesignEntries) {
  const std::array<MaterialParticlesSettings, 2> materials = BuildLiquidAndSnow();
  for (const RunOn run_on : {RunOn::kCpu, RunOn::kGpu}) {
    ParticlesSettings settings = BuildSettings(materials, kBlocks);
    settings.run_on = run_on;
    std::vector<ExpectedEntry> expected;
    ApplyMaterialEntries(expected, kLiquidLimit, false);
    ApplyMaterialEntries(expected, kSnowLimit, true);
    const std::vector<MemoryEstimateEntry> estimate = BuildParticlesMemoryEstimate(settings);
    // Liquid 32 entries, snow 32, the 4 records of the count rule (the liquid may be split and merged), and 4 that
    // exist once.
    const bool is_gpu = run_on == RunOn::kGpu;
    ASSERT_EQ(expected.size(), 64U);
    ASSERT_EQ(estimate.size(), expected.size() + 8U) << static_cast<int>(run_on);
    for (std::size_t position = 0; position < expected.size(); ++position) {
      CheckEntry(estimate[position], expected[position], position);
    }
    const std::size_t records = expected.size();
    CheckOnceEntry(estimate[records], "particles: count rule statuses", 200);
    CheckOnceEntry(estimate[records + 1], "particles: count rule new particles of block", std::uint64_t{kBlocks} * 8U);
    CheckOnceEntry(estimate[records + 2], "particles: count rule energy change of block", std::uint64_t{kBlocks} * 8U);
    CheckOnceEntry(estimate[records + 3], "particles: count rule energy lost of block", std::uint64_t{kBlocks} * 8U);
    const std::size_t once = records + 4;
    CheckOnceEntry(estimate[once], "particles: order buffers", is_gpu ? 28678 : 24580);
    CheckOnceEntry(estimate[once + 1], "particles: sum buffers", is_gpu ? 14128 : 0);
    CheckOnceEntry(estimate[once + 2], "particles: lowest failing id", 8);
    CheckOnceEntry(estimate[once + 3], "particles: GPU failure", 24);
  }
}

// The items the order buffers and the sum buffers are sized for, worked by hand: order = the larger of
// (largest limit + waiting) and (64 x blocks + 1); sum = the larger of the largest limit and blocks. One liquid of 1000
// particles, 100 waiting: 4 blocks give 1100 and 1000 (257 and 4 are smaller); 64 blocks give 4097 and 1000; 2000
// blocks give 128001 and 2000.
TEST(BuildParticlesMemoryEstimate, SharedBuffers_AreSizedForTheLargestUse) {
  struct Case {
    std::uint32_t blocks;
    std::uint64_t order_items;
    std::uint64_t sum_items;
  };
  const std::array materials = {BuildLiquid()};
  const std::array cases = {
      Case{.blocks = 4, .order_items = 1100, .sum_items = 1000},
      Case{.blocks = 64, .order_items = 4097, .sum_items = 1000},
      Case{.blocks = 2000, .order_items = 128001, .sum_items = 2000},
  };
  for (const Case& test_case : cases) {
    const std::vector<ParticlesArrayPlan> plan = BuildParticlesArrayPlan(BuildSettings(materials, test_case.blocks));
    std::uint64_t order_items = 0;
    std::uint64_t sum_items = 0;
    for (const ParticlesArrayPlan& step : plan) {
      if (step.array == ParticlesArray::kOrderBuffers) {
        order_items = step.item_count;
      }
      if (step.array == ParticlesArray::kSumBuffers) {
        sum_items = step.item_count;
      }
    }
    EXPECT_EQ(order_items, test_case.order_items) << test_case.blocks;
    EXPECT_EQ(sum_items, test_case.sum_items) << test_case.blocks;
  }
}

// The limits that change the bytes of one material.
struct OneMaterialLimits {
  std::size_t max_particle_count = 0;
  std::size_t max_added_per_try = 0;
  std::uint32_t max_cell_blocks = 0;
  RunOn run_on = RunOn::kCpu;
};

// The bytes the entries of the estimate add up to for `material` at `limits`, but for the order buffers and the sum
// buffers.
std::uint64_t ComputeBytesOfOne(MaterialParticlesSettings material, const OneMaterialLimits& limits) {
  material.max_particle_count = limits.max_particle_count;
  const std::array materials = {material};
  ParticlesSettings settings = BuildSettings(materials, limits.max_cell_blocks);
  settings.max_added_per_try = limits.max_added_per_try;
  settings.run_on = limits.run_on;
  return ComputeBytesWithoutSharedBuffers(BuildParticlesMemoryEstimate(settings));
}

// Bytes added by each unit of a limit, worked by hand from the bytes of the entries above.
//   Per particle: liquid 2 x 179 + 25 + 24 = 407 (the 24 are keys 8, two orders 8, regroup array 8) and 4 for the count
//   rule counts: 411; snow 2 x 258 + 25 + 24 = 565.
//   Per waiting particle: the waiting list 155 (snow 234) and, because grouping takes the waiting ones too, keys and
//   two orders 16: liquid 171, snow 250.
//   Per block: 2 x 8 (group_begin) + 2 x 256 (cell_begin) + 2 = 530; the liquid adds 4 x 64 = 256 for the count
//   rule counts of its cell places, 8 for its new particles of the block and 2 x 8 for the energy partials: 530 + 280.
TEST(BuildParticlesMemoryEstimate, EachLimit_AddsTheBytesOfTheDesign) {
  struct Case {
    MaterialParticlesSettings material{};
    RunOn run_on = RunOn::kCpu;
    std::uint64_t bytes_per_particle = 0;
    std::uint64_t bytes_per_waiting = 0;
    std::uint64_t bytes_per_block = 0;
  };
  const MaterialParticlesSettings liquid = BuildLiquid();
  const MaterialParticlesSettings snow = BuildLiquidAndSnow()[1];
  const std::array cases = {
      Case{
          .material = liquid,
          .run_on = RunOn::kCpu,
          .bytes_per_particle = 411,
          .bytes_per_waiting = 171,
          .bytes_per_block = 530 + 280,
      },
      Case{
          .material = liquid,
          .run_on = RunOn::kGpu,
          .bytes_per_particle = 411,
          .bytes_per_waiting = 171,
          .bytes_per_block = 530 + 280,
      },
      Case{
          .material = snow,
          .run_on = RunOn::kCpu,
          .bytes_per_particle = 565,
          .bytes_per_waiting = 250,
          .bytes_per_block = 530,
      },
      Case{
          .material = snow,
          .run_on = RunOn::kGpu,
          .bytes_per_particle = 565,
          .bytes_per_waiting = 250,
          .bytes_per_block = 530,
      },
  };
  for (const Case& test_case : cases) {
    const OneMaterialLimits base_limits{
        .max_particle_count = test_case.material.max_particle_count,
        .max_added_per_try = kWaiting,
        .max_cell_blocks = kBlocks,
        .run_on = test_case.run_on,
    };
    const std::uint64_t base = ComputeBytesOfOne(test_case.material, base_limits);
    OneMaterialLimits more_particles = base_limits;
    more_particles.max_particle_count += 1000;
    OneMaterialLimits more_waiting = base_limits;
    more_waiting.max_added_per_try += 50;
    OneMaterialLimits more_blocks = base_limits;
    more_blocks.max_cell_blocks += 10;
    const auto run = static_cast<int>(test_case.run_on);
    EXPECT_EQ(ComputeBytesOfOne(test_case.material, more_particles) - base, 1000 * test_case.bytes_per_particle) << run;
    EXPECT_EQ(ComputeBytesOfOne(test_case.material, more_waiting) - base, 50 * test_case.bytes_per_waiting) << run;
    EXPECT_EQ(ComputeBytesOfOne(test_case.material, more_blocks) - base, 10 * test_case.bytes_per_block) << run;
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

// A value of the pattern of one array: different for every array and index, and for every material too, except in the
// arrays of one-byte values and enums, whose value is 1 + (salt + index) % 100 and so repeats across the materials (the
// salt of an array is 100 x (material + 1) + its position). A copy that skips an array, shifts it or stops short is
// seen. `salt` names the array of the material.
template <BufferValue Value>
Value ComputePatternValue(std::uint32_t salt, std::size_t index) {
  const double number = (1000.0 * salt) + static_cast<double>(index) + 1.0;
  if constexpr (std::is_same_v<Value, Vec3>) {
    return {.x = number, .y = number + 0.25, .z = number + 0.5};
  } else if constexpr (std::is_same_v<Value, Mat3>) {
    return {
        .xx = number,
        .xy = number + 0.1,
        .xz = number + 0.2,
        .yx = number + 0.3,
        .yy = number + 0.4,
        .yz = number + 0.5,
        .zx = number + 0.6,
        .zy = number + 0.7,
        .zz = number + 0.8,
    };
  } else if constexpr (std::is_same_v<Value, double>) {
    return number + 0.125;
  } else if constexpr (std::is_same_v<Value, contact::PlateSide>) {
    return {
        .plate_id = static_cast<std::uint32_t>(number),
        .side = index % 2 == 0 ? contact::SolidSide::kAlongNormal : contact::SolidSide::kAgainstNormal,
    };
  } else if constexpr (std::is_enum_v<Value> || sizeof(Value) == 1) {
    return static_cast<Value>(1 + ((salt + index) % 100));
  } else {
    return static_cast<Value>(number);
  }
}

// One array of the pattern: its salt and the number of values it holds.
struct PatternFill {
  std::uint32_t salt = 0;
  std::size_t value_count = 0;
};

template <BufferValue Value>
std::vector<Value> BuildPattern(const PatternFill& fill) {
  std::vector<Value> values(fill.value_count);
  for (std::size_t index = 0; index < fill.value_count; ++index) {
    values[index] = ComputePatternValue<Value>(fill.salt, index);
  }
  return values;
}

constexpr std::size_t kPatternParticleCount = 3;
constexpr std::uint32_t kPatternBlockCount = 2;
constexpr std::size_t kPatternCellPlaceCount = std::size_t{64} * kPatternBlockCount;

// The material a pattern is written for.
struct PatternMaterial {
  std::size_t index = 0;
  std::size_t ingredient_count = 1;
};

// Calls visit(array_pair, PatternFill) for every committed array pair of a material but group_begin, in a fixed order,
// so that a write pass and a check pass give each array the same salt. An array the material does not carry is visited
// too: it has no buffer, and the visitor skips it.
template <typename Arrays, typename Visit>
void ApplyVisitToCommittedPairs(Arrays& arrays, const PatternMaterial& material, Visit&& visit) {
  auto salt = static_cast<std::uint32_t>(100 * (material.index + 1));
  const auto next_fill = [&salt](std::size_t value_count) {
    return PatternFill{.salt = salt++, .value_count = value_count};
  };
  const std::size_t count = kPatternParticleCount;
  visit(arrays.id, next_fill(count));
  visit(arrays.position, next_fill(count));
  visit(arrays.position_when_grouped, next_fill(count));
  visit(arrays.velocity_for_next_step, next_fill(count));
  visit(arrays.fitted_velocity_change, next_fill(count));
  visit(arrays.mass, next_fill(count));
  visit(arrays.rest_volume, next_fill(count));
  visit(arrays.volume_ratio, next_fill(count));
  visit(arrays.flags, next_fill(count));
  visit(arrays.size_level, next_fill(count));
  visit(arrays.merge_wait_passes, next_fill(count));
  visit(arrays.ingredient_fractions, next_fill(count * material.ingredient_count));
  visit(arrays.springy_deformation, next_fill(count));
  visit(arrays.permanent_volume_change, next_fill(count));
  visit(arrays.plate_side, next_fill(count));
  visit(arrays.cell_begin, next_fill(kPatternCellPlaceCount));
}

// The group_begin of material `index`: the first block holds 1 or 2 particles, the second the rest.
std::array<std::uint64_t, 3> BuildPatternGroupBegin(std::size_t material_index) {
  return {0, 1 + (material_index % 2), kPatternParticleCount};
}

template <BufferValue Value>
void WritePairPattern(ArrayPair<Value>& pair, const PatternFill& fill) {
  if (pair.committed.size() == 0) {
    return;
  }
  const std::vector<Value> pattern = BuildPattern<Value>(fill);
  EXPECT_TRUE(WriteBuffer(std::span<const Value>(pattern), pair.committed, 0).has_value()) << fill.salt;
}

template <BufferValue Value>
void CheckPairPattern(const ArrayPair<Value>& pair, const PatternFill& fill) {
  if (pair.committed.size() == 0) {
    // Not carried: no buffer in either of the pair.
    EXPECT_EQ(pair.for_try.size(), 0U) << fill.salt;
    return;
  }
  const std::vector<Value> pattern = BuildPattern<Value>(fill);
  const std::vector<Value> read = ReadFirst(pair.committed, fill.value_count);
  if constexpr (std::is_same_v<Value, contact::PlateSide>) {
    // A plate side has 3 padding bytes after `side`; the write copies them from an unspecified source, so compare the
    // fields.
    EXPECT_TRUE(std::equal(read.begin(), read.end(), pattern.begin(), pattern.end())) << fill.salt;
  } else {
    EXPECT_EQ(std::memcmp(read.data(), pattern.data(), pattern.size() * sizeof(Value)), 0) << fill.salt;
  }
}

void WritePatterns(Particles& particles) {
  for (std::size_t index = 0; index < particles.material_count(); ++index) {
    const std::array<std::uint64_t, kPatternParticleCount> ids = {5, 6, 7};
    ASSERT_TRUE(ApplyCommittedIdForTest(particles, index, ids).has_value());
    MaterialStorage& arrays = ToStorage(particles).arrays[index];
    const PatternMaterial material{.index = index, .ingredient_count = particles.material(index).ingredient_count};
    ApplyVisitToCommittedPairs(arrays, material, [](auto& pair, const PatternFill& fill) {
      WritePairPattern(pair, fill);
    });
    const std::array<std::uint64_t, 3> group_begin = BuildPatternGroupBegin(index);
    ASSERT_TRUE(WriteBuffer(std::span<const std::uint64_t>(group_begin), arrays.group_begin.committed, 0).has_value());
  }
  ApplyCommittedStateForTest(particles, {.time = 1.5, .state_version = 2, .grouped_block_count = kPatternBlockCount});
}

void CheckPatternsAreKept(const Particles& particles) {
  for (std::size_t index = 0; index < particles.material_count(); ++index) {
    const MaterialStorage& arrays = ToStorage(particles).arrays[index];
    const PatternMaterial material{.index = index, .ingredient_count = particles.material(index).ingredient_count};
    ApplyVisitToCommittedPairs(arrays, material, [](const auto& pair, const PatternFill& fill) {
      CheckPairPattern(pair, fill);
    });
    const std::array<std::uint64_t, 3> group_begin = BuildPatternGroupBegin(index);
    EXPECT_EQ(
        ReadFirst(arrays.group_begin.committed, 3),
        std::vector<std::uint64_t>(group_begin.begin(), group_begin.end())
    ) << index;
  }
}

// The ranges of the grouped blocks of one material give the particles of the pattern.
void CheckPatternRanges(const Particles& particles, std::size_t index) {
  const std::expected<ParticleFields, ParticlesFailure> all =
      BuildFieldsToRead(particles, index, {.first_block = 0, .block_count = kPatternBlockCount});
  ASSERT_TRUE(all.has_value()) << index;
  EXPECT_EQ(all->particle_count, kPatternParticleCount) << index;
  const std::expected<ParticleFields, ParticlesFailure> second =
      BuildFieldsToRead(particles, index, {.first_block = 1, .block_count = 1});
  ASSERT_TRUE(second.has_value()) << index;
  EXPECT_EQ(second->particle_count, kPatternParticleCount - BuildPatternGroupBegin(index)[1]) << index;
  EXPECT_FALSE(BuildFieldsToRead(particles, index, {.first_block = 0, .block_count = 3}).has_value()) << index;
}

// The arrays a material carries are not null, the others are.
void CheckPatternPointers(const Particles& particles, std::size_t index, const MaterialParticlesSettings& material) {
  const std::expected<ParticleFields, ParticlesFailure> all =
      BuildFieldsToRead(particles, index, {.first_block = 0, .block_count = kPatternBlockCount});
  ASSERT_TRUE(all.has_value()) << index;
  EXPECT_EQ(all->ingredient_fractions != nullptr, material.ingredient_count > 1) << index;
  EXPECT_EQ(all->springy_deformation != nullptr, material.extra_fields.has_springy_deformation) << index;
  EXPECT_EQ(all->permanent_volume_change != nullptr, material.extra_fields.has_permanent_volume_change) << index;
  EXPECT_EQ(all->plate_side != nullptr, material.extra_fields.has_plate_side) << index;
  EXPECT_EQ(all->merge_wait_passes != nullptr, material.count_rule == CountRule::kMayBeSplitAndMerged) << index;
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ApplyParticleLimits, RaisedLimit_KeepsEveryValue) {
  const std::array<MaterialParticlesSettings, 6> materials = BuildSixAtTestLimit();
  const ParticlesSettings settings = BuildSettings(materials, kBlocks);
  std::array<MaterialParticlesSettings, 6> bigger = materials;
  std::array<std::size_t, 6> limits = {};
  for (std::size_t index = 0; index < bigger.size(); ++index) {
    limits[index] = 2000;
    bigger[index].max_particle_count = limits[index];
  }
  // The blocks outlive the particles that hold pieces of them.
  RunMemory new_memory = BuildMemoryOf(BuildSettings(bigger, kBlocks));
  RunMemory old_memory = BuildMemoryOf(settings);
  std::expected<Particles, ParticlesFailure> particles = BuildParticles(settings, old_memory);
  ASSERT_TRUE(particles.has_value());
  WritePatterns(*particles);
  CheckPatternsAreKept(*particles);

  const auto applied = ApplyParticleLimits(*particles, limits, kBlocks, new_memory);
  ASSERT_TRUE(applied.has_value()) << static_cast<int>(applied.error().error) << " " << applied.error().magnitude;
  // Every array of every material holds its pattern, and its buffers have the room of the new limit.
  CheckPatternsAreKept(*particles);
  for (std::size_t index = 0; index < materials.size(); ++index) {
    EXPECT_EQ(particles->material(index).max_particle_count, 2000U) << index;
    EXPECT_EQ(ToStorage(*particles).arrays[index].position.committed.size(), 2000U) << index;
    EXPECT_EQ(ToStorage(*particles).arrays[index].position.for_try.size(), 2000U) << index;
    CheckPatternRanges(*particles, index);
  }
  EXPECT_EQ(particles->time(), 1.5);
  EXPECT_EQ(particles->state_version(), 2U);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ApplyParticleLimits, RaisedBlockLimit_ReallocatesBlockTables) {
  const std::array<MaterialParticlesSettings, 6> materials = BuildSixAtTestLimit();
  const ParticlesSettings settings = BuildSettings(materials, 64);
  RunMemory new_memory = BuildMemoryOf(BuildSettings(materials, 128));
  RunMemory old_memory = BuildMemoryOf(settings);
  std::expected<Particles, ParticlesFailure> particles = BuildParticles(settings, old_memory);
  ASSERT_TRUE(particles.has_value());
  WritePatterns(*particles);

  const std::uint64_t next_particle_id_before = particles->next_particle_id();
  const std::uint64_t grouping_version_before = particles->grouping_version();
  const std::uint64_t grid_version_before = particles->grid_version().value;
  const std::array<std::size_t, 6> limits = {kLimit, kLimit, kLimit, kLimit, kLimit, kLimit};
  ASSERT_TRUE(ApplyParticleLimits(*particles, limits, 128, new_memory).has_value());
  EXPECT_EQ(particles->next_particle_id(), next_particle_id_before);
  EXPECT_EQ(particles->grouping_version(), grouping_version_before);
  EXPECT_EQ(particles->grid_version().value, grid_version_before);
  EXPECT_EQ(particles->time(), 1.5);
  EXPECT_EQ(particles->state_version(), 2U);
  for (std::size_t index = 0; index < materials.size(); ++index) {
    const MaterialStorage& arrays = ToStorage(*particles).arrays[index];
    EXPECT_EQ(arrays.group_begin.committed.size(), 129U) << index;
    EXPECT_EQ(arrays.group_begin.for_try.size(), 129U) << index;
    EXPECT_EQ(arrays.cell_begin.committed.size(), 128U * 64U) << index;
    EXPECT_EQ(arrays.cell_begin.for_try.size(), 128U * 64U) << index;
    EXPECT_EQ(arrays.written_marks.size(), 128U) << index;
  }
  EXPECT_EQ(ToStorage(*particles).max_cell_blocks, 128U);
  // The limits, the counts and the versions are kept, and so is every value of every array.
  EXPECT_EQ(particles->material(0).max_particle_count, kLimit);
  EXPECT_EQ(particles->particle_count(0), kPatternParticleCount);
  CheckPatternsAreKept(*particles);
  for (std::size_t index = 0; index < materials.size(); ++index) {
    CheckPatternRanges(*particles, index);
  }
}

// The grid of step B of the cascade has 80 blocks, more than the 64 the particles were built for, so it groups only
// after the block limit is raised to 128.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ApplyParticleLimits, RaisedBlockLimit_LetsAGridOfMoreBlocksGroup) {
  const std::array materials = {BuildLiquid()};
  const ParticlesSettings settings = BuildSettings(materials, 64);
  RunMemory new_memory = BuildMemoryOf(BuildSettings(materials, 128));
  RunMemory old_memory = BuildMemoryOf(settings);
  std::expected<Particles, ParticlesFailure> particles = BuildParticles(settings, old_memory);
  ASSERT_TRUE(particles.has_value());
  const auto built = BuildCascadeGrid(1, {.value = 1}, RunOn::kCpu);
  ASSERT_TRUE(built.has_value());
  ASSERT_EQ(built->grid.all_blocks().block_count, 80U);
  const std::vector<TestParticle> six = BuildSixOnThreeBlocks();
  const NewParticlesArrays arrays = BuildNewParticlesArrays(six);

  {
    std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(*particles);
    ASSERT_TRUE(particles_try.has_value());
    const std::expected<void, ParticlesFailure> grouped = GroupParticlesByBlock(*particles_try, built->grid);
    ASSERT_FALSE(grouped.has_value());
    EXPECT_EQ(grouped.error().error, ParticlesError::kTooManyParticles);
    EXPECT_EQ(grouped.error().magnitude, 80.0);
  }
  const std::array<std::size_t, 1> limits = {kLimit};
  ASSERT_TRUE(ApplyParticleLimits(*particles, limits, 128, new_memory).has_value());
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(*particles);
  ASSERT_TRUE(particles_try.has_value());
  ASSERT_TRUE(AddParticles(*particles_try, 0, arrays.ToNewParticles(), AddReason::kFromSource).has_value());
  ASSERT_TRUE(GroupParticlesByBlock(*particles_try, built->grid).has_value());
  ASSERT_TRUE(CommitTry(*particles, std::move(*particles_try), 0.5).has_value());
  EXPECT_EQ(ToStorage(*particles).grouped_block_count, 80U);
  const std::expected<ParticleFields, ParticlesFailure> fields =
      BuildFieldsToRead(*particles, 0, built->grid.all_blocks());
  ASSERT_TRUE(fields.has_value());
  EXPECT_EQ(fields->particle_count, 6U);
  EXPECT_EQ(fields->group_begin[80], 6U);
}

TEST(ApplyParticleLimits, EveryArrayOfEveryMaterial_IsCopiedWithTheGroupedBlocks) {
  const std::array<MaterialParticlesSettings, 6> materials = BuildSixAtTestLimit();
  const ParticlesSettings settings = BuildSettings(materials, kBlocks);
  std::array<MaterialParticlesSettings, 6> bigger = materials;
  std::array<std::size_t, 6> limits = {};
  for (std::size_t index = 0; index < bigger.size(); ++index) {
    limits[index] = kLimit + 100 * (index + 1);
    bigger[index].max_particle_count = limits[index];
  }
  const ParticlesSettings new_settings = BuildSettings(bigger, 2 * kBlocks);
  RunMemory new_memory = BuildMemoryOf(new_settings);
  RunMemory old_memory = BuildMemoryOf(settings);
  std::expected<Particles, ParticlesFailure> particles = BuildParticles(settings, old_memory);
  ASSERT_TRUE(particles.has_value());
  WritePatterns(*particles);
  CheckPatternsAreKept(*particles);

  ASSERT_TRUE(ApplyParticleLimits(*particles, limits, 2 * kBlocks, new_memory).has_value());
  CheckPatternsAreKept(*particles);
  EXPECT_EQ(ToStorage(*particles).grouped_block_count, kPatternBlockCount);
  EXPECT_EQ(particles->time(), 1.5);
  EXPECT_EQ(particles->state_version(), 2U);
  for (std::size_t index = 0; index < materials.size(); ++index) {
    CheckPatternRanges(*particles, index);
    CheckPatternPointers(*particles, index, materials[index]);
  }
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

TEST(ApplyParticleLimits, ZeroMaxParticleCount_IsBadInput) {
  const std::array materials = {BuildLiquid()};
  const ParticlesSettings settings = BuildSettings(materials, kBlocks);
  RunMemory old_memory = BuildMemoryOf(settings);
  std::expected<Particles, ParticlesFailure> particles = BuildParticles(settings, old_memory);
  ASSERT_TRUE(particles.has_value());
  RunMemory new_memory = BuildMemoryOf(settings);
  const std::array<std::size_t, 1> limits = {0};
  const std::expected<void, ParticlesFailure> applied = ApplyParticleLimits(*particles, limits, kBlocks, new_memory);
  ASSERT_FALSE(applied.has_value());
  EXPECT_EQ(applied.error().error, ParticlesError::kBadInput);
  EXPECT_EQ(applied.error().material_index, 0U);
  EXPECT_EQ(applied.error().magnitude, 0.0);
  EXPECT_EQ(particles->material(0).max_particle_count, kLimit);
  EXPECT_EQ(new_memory.handed_out_bytes(), 0U);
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
  EXPECT_EQ(new_memory.handed_out_bytes(), 0U);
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
           grid::CellBlockRange{.first_block = 1, .block_count = UINT32_MAX},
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

TEST(BuildFieldsToRead, GroupingBeyondTheBlockLimit_IsInternalFault) {
  const std::array materials = {BuildLiquid()};
  const ParticlesSettings settings = BuildSettings(materials, kBlocks);
  RunMemory run_memory = BuildMemoryOf(settings);
  std::expected<Particles, ParticlesFailure> particles = BuildParticles(settings, run_memory);
  ASSERT_TRUE(particles.has_value());
  // No input gives a grouping of more blocks than the limit: group_begin has kBlocks + 1 entries, so the entry that
  // bounds the last of these blocks is past its end.
  ApplyCommittedStateForTest(*particles, {.grouped_block_count = kBlocks + 1});
  const std::expected<ParticleFields, ParticlesFailure> fields =
      BuildFieldsToRead(*particles, 0, {.first_block = 0, .block_count = kBlocks + 1});
  ASSERT_FALSE(fields.has_value());
  EXPECT_EQ(fields.error().error, ParticlesError::kInternalFault);
}

}  // namespace
}  // namespace fluidity::particles
