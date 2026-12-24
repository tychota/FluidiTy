#include "fluidity/viscosity/viscosity_buffers.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <type_traits>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/memory_count.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/viscosity/deformation_rate.h"
#include "fluidity/viscosity/viscosity_error.h"
#include "fluidity/viscosity/viscosity_memory_estimate.h"

namespace fluidity::viscosity {
namespace {

static_assert(!std::is_copy_constructible_v<ViscosityBuffers>, "the buffers are move-only");
static_assert(std::is_nothrow_move_constructible_v<ViscosityBuffers>, "the buffers move");

// 10 cell blocks: 640 cells, 2,400 faces.
ViscosityBufferSettings BuildTenBlockSettings() {
  return {
      .run_on = RunOn::kCpu,
      .max_face_count = 2400,
      .max_cell_count = 640,
      .max_rate_point_count = 100,
      .max_coefficient_count = 300,
      .max_loaded_blocks = 0,
      .max_sealed_gas_blobs = 2,
      .max_material_faces = 3,
      .max_free_solids = 2,
      .max_solids = 4,
      .max_ingredients = 2,
  };
}

// A CPU block of `byte_count` bytes. A failure to build it fails the test and gives an unusable block, so the caller
// stops with ASSERT_TRUE(block.has_value()).
std::expected<RunMemory, BufferError> BuildCpuBlock(std::uint64_t byte_count) {
  return BuildRunMemory(RunOn::kCpu, static_cast<std::size_t>(byte_count));
}

template <BufferValue Value>
std::uint64_t ComputeBufferByteCount(const Buffer<Value>& buffer) {
  return std::uint64_t{buffer.size()} * sizeof(Value);
}

template <BufferValue Value, int kPlacesPerBlock>
std::uint64_t ComputeBufferByteCount(const grid::GridValues<Value, kPlacesPerBlock>& values) {
  return ComputeBufferByteCount(values.buffer());
}

template <typename Array>
std::uint64_t ComputeBufferByteCount(const std::vector<Array>& arrays) {
  std::uint64_t byte_count = 0;
  for (const Array& array : arrays) {
    byte_count += ComputeBufferByteCount(array);
  }
  return byte_count;
}

// The bytes of every array of `arrays`, not rounded, grouped as the entries of the estimate group them, in the
// estimate's order. The sum and order buffers are the bytes they hold.
std::vector<std::uint64_t> BuildArrayBytes(const ViscosityArrays& arrays) {
  const std::uint64_t cell_vector_bytes = ComputeBufferByteCount(arrays.pressure_candidate)
      + ComputeBufferByteCount(arrays.imbalance) + ComputeBufferByteCount(arrays.pressure_diagonal);
  const std::uint64_t face_vector_bytes = ComputeBufferByteCount(arrays.velocity_diagonal)
      + ComputeBufferByteCount(arrays.base_momentum) + ComputeBufferByteCount(arrays.momentum)
      + ComputeBufferByteCount(arrays.candidate_velocity) + ComputeBufferByteCount(arrays.error)
      + ComputeBufferByteCount(arrays.scaled_error) + ComputeBufferByteCount(arrays.direction)
      + ComputeBufferByteCount(arrays.operator_output);
  const std::uint64_t material_face_joint_bytes = ComputeBufferByteCount(arrays.material_face_momentum)
      + ComputeBufferByteCount(arrays.material_face_velocity)
      + ComputeBufferByteCount(arrays.blocking_material_velocity)
      + ComputeBufferByteCount(arrays.blocking_material_push);
  const std::uint64_t free_solid_joint_bytes = ComputeBufferByteCount(arrays.free_solid_momentum)
      + ComputeBufferByteCount(arrays.free_solid_motion) + ComputeBufferByteCount(arrays.free_solid_push);
  const std::uint64_t free_solid_block_bytes =
      ComputeBufferByteCount(arrays.free_solid_blocks) + ComputeBufferByteCount(arrays.free_solid_factors);
  std::vector<std::uint64_t> bytes = {
      ComputeBufferByteCount(arrays.cell_viscosity),
      cell_vector_bytes,
      ComputeBufferByteCount(arrays.kept_directions),
      ComputeBufferByteCount(arrays.kept_responses),
      ComputeBufferByteCount(arrays.points),
      ComputeBufferByteCount(arrays.coefficients),
      ComputeBufferByteCount(arrays.point_uses),
      ComputeBufferByteCount(arrays.first_use_of_face),
      ComputeBufferByteCount(arrays.grouping_destination),
      ComputeBufferByteCount(arrays.grouping_item_order),
      ComputeBufferByteCount(arrays.point_rate),
      ComputeBufferByteCount(arrays.first_point_of_block),
      ComputeBufferByteCount(arrays.power_partials),
      ComputeBufferByteCount(arrays.face_inertia),
      face_vector_bytes,
      ComputeBufferByteCount(arrays.sealed_gas_blob_vectors),
      ComputeBufferByteCount(arrays.material_face_vectors),
      ComputeBufferByteCount(arrays.material_face_words),
      ComputeBufferByteCount(arrays.material_face_velocity_before_pressure),
      ComputeBufferByteCount(arrays.material_face_blocking_index),
      ComputeBufferByteCount(arrays.free_solid_vectors),
      free_solid_block_bytes,
      ComputeBufferByteCount(arrays.free_solid_motion_before_pressure),
      ComputeBufferByteCount(arrays.free_solid_entries),
      material_face_joint_bytes,
      free_solid_joint_bytes,
      ComputeBufferByteCount(arrays.solid_index_of_point),
      ComputeBufferByteCount(arrays.solid_point_coefficients),
      ComputeBufferByteCount(arrays.solid_push_partials),
      ComputeBufferByteCount(arrays.push_on_solids),
      ComputeBufferByteCount(arrays.push_on_solids_cpu),
      ComputeBufferByteCount(arrays.push_numbers_cpu),
      ComputeBufferByteCount(arrays.blocking_face_marks_cpu),
  };
  if (arrays.status_record.size() > 0) {
    bytes.push_back(ComputeBufferByteCount(arrays.status_record));
  }
  bytes.push_back(arrays.sum_buffers.has_value() ? arrays.sum_buffers->byte_count() : 0);
  bytes.push_back(arrays.order_buffers.has_value() ? arrays.order_buffers->byte_count() : 0);
  return bytes;
}

// The unrounded bytes of every entry: item count x bytes each x copies.
std::vector<std::uint64_t> BuildEntryBytes(const std::vector<MemoryEstimateEntry>& estimate) {
  std::vector<std::uint64_t> bytes;
  bytes.reserve(estimate.size());
  for (const MemoryEstimateEntry& entry : estimate) {
    bytes.push_back(entry.given_count * entry.bytes_each * entry.copies);
  }
  return bytes;
}

// The blob vectors are kSealedGasBlobVectors arrays of max_sealed_gas_blobs values each, so that pressure's blob forms
// take each as a whole Buffer.
TEST(BuildViscosityBuffers, SealedGasBlobVectors_AreOneArrayForEachVector) {
  const ViscosityBufferSettings settings = BuildTenBlockSettings();
  std::expected<RunMemory, BufferError> block = BuildCpuBlock(ComputeViscosityBufferBytes(settings));
  ASSERT_TRUE(block.has_value());
  std::expected<ViscosityBuffers, ViscosityFailure> built = BuildViscosityBuffers(settings, *block, *block);
  ASSERT_TRUE(built.has_value());
  const std::vector<Buffer<double>>& vectors = built->arrays().sealed_gas_blob_vectors;
  ASSERT_EQ(vectors.size(), static_cast<std::size_t>(kSealedGasBlobVectors));
  for (const Buffer<double>& vector : vectors) {
    EXPECT_EQ(vector.size(), settings.max_sealed_gas_blobs);
  }
}

TEST(BuildViscosityBuffers, MaxLoadedBlocksAboveZero_IsSolveInBatchesNotSupported) {
  ViscosityBufferSettings settings = BuildTenBlockSettings();
  settings.max_loaded_blocks = 1;
  std::expected<RunMemory, BufferError> block = BuildCpuBlock(ComputeViscosityBufferBytes(settings));
  ASSERT_TRUE(block.has_value());
  const std::expected<ViscosityBuffers, ViscosityFailure> built = BuildViscosityBuffers(settings, *block, *block);
  ASSERT_FALSE(built.has_value());
  EXPECT_EQ(built.error().error, ViscosityError::kSolveInBatchesNotSupported);
  EXPECT_EQ(block->handed_out_bytes(), 0U);
  EXPECT_EQ(block->live_piece_count(), 0U);

  // Any count above 0 is the batched layout, and it is found before the counts and before a block that is too small.
  settings.max_loaded_blocks = 10;
  settings.max_cell_count = 65;
  std::expected<RunMemory, BufferError> empty_block = BuildCpuBlock(0);
  ASSERT_TRUE(empty_block.has_value());
  const std::expected<ViscosityBuffers, ViscosityFailure> rejected =
      BuildViscosityBuffers(settings, *empty_block, *empty_block);
  ASSERT_FALSE(rejected.has_value());
  EXPECT_EQ(rejected.error().error, ViscosityError::kSolveInBatchesNotSupported);
  EXPECT_EQ(empty_block->handed_out_bytes(), 0U);

  // One piece, 0 loaded blocks, builds.
  settings = BuildTenBlockSettings();
  EXPECT_TRUE(BuildViscosityBuffers(settings, *block, *block).has_value());
}

TEST(BuildViscosityBuffers, IntoRunMemory_HandsOutExactlyTheEstimate) {
  const ViscosityBufferSettings settings = BuildTenBlockSettings();
  const std::vector<MemoryEstimateEntry> estimate = BuildViscosityMemoryEstimate(settings);

  // One block for both: every byte of it is handed out.
  const std::uint64_t bytes = ComputeViscosityBufferBytes(settings);
  std::expected<RunMemory, BufferError> block = BuildCpuBlock(bytes);
  ASSERT_TRUE(block.has_value());
  std::expected<ViscosityBuffers, ViscosityFailure> built = BuildViscosityBuffers(settings, *block, *block);
  ASSERT_TRUE(built.has_value());
  EXPECT_EQ(block->handed_out_bytes(), bytes);
  EXPECT_EQ(block->unused_bytes(), 0U);
  EXPECT_EQ(built->run_on(), RunOn::kCpu);
  EXPECT_EQ(built->rate_point_step_try(), 0U);

  // Each array has the bytes of its entry, in the entry's order.
  EXPECT_EQ(BuildArrayBytes(built->arrays()), BuildEntryBytes(estimate));
  EXPECT_EQ(built->arrays().status_record.size(), 0U);
  EXPECT_EQ(built->arrays().power_partials.size(), 10U);
  EXPECT_EQ(built->arrays().kept_directions.size(), 32U);
  EXPECT_EQ(built->arrays().kept_responses.size(), 32U);
  EXPECT_EQ(built->arrays().face_inertia.buffer().size(), 2400U);
  EXPECT_EQ(built->arrays().cell_viscosity.buffer().size(), 640U);
  EXPECT_EQ(built->arrays().push_on_solids_cpu.size(), 4U);
  EXPECT_EQ(built->arrays().push_numbers_cpu.size(), 24U);
  EXPECT_EQ(built->arrays().blocking_face_marks_cpu.size(), 3U);

  // Two blocks: the CPU copy and the CPU numbers of the push on solids and the blocking face marks come from the
  // second one, every other piece from the first.
  const MemoryCounts no_counts = {};
  const std::uint64_t run_on_bytes = ComputeRunMemoryBytes(estimate, no_counts, MemoryWhere::kRunOn);
  const std::uint64_t cpu_bytes = ComputeRunMemoryBytes(estimate, no_counts, MemoryWhere::kCpu);
  EXPECT_EQ(cpu_bytes, 768U);
  EXPECT_EQ(run_on_bytes + cpu_bytes, bytes);
  std::expected<RunMemory, BufferError> run_block = BuildCpuBlock(run_on_bytes);
  std::expected<RunMemory, BufferError> cpu_block = BuildCpuBlock(cpu_bytes);
  ASSERT_TRUE(run_block.has_value());
  ASSERT_TRUE(cpu_block.has_value());
  const std::expected<ViscosityBuffers, ViscosityFailure> two_blocks =
      BuildViscosityBuffers(settings, *run_block, *cpu_block);
  ASSERT_TRUE(two_blocks.has_value());
  EXPECT_EQ(run_block->unused_bytes(), 0U);
  EXPECT_EQ(cpu_block->unused_bytes(), 0U);
  EXPECT_EQ(cpu_block->live_piece_count(), 3U);
}

TEST(BuildViscosityBuffers, RunMemoryOneByteShort_IsOutOfMemory) {
  const ViscosityBufferSettings settings = BuildTenBlockSettings();
  const std::uint64_t bytes = ComputeViscosityBufferBytes(settings);
  std::expected<RunMemory, BufferError> block = BuildCpuBlock(bytes - 1);
  ASSERT_TRUE(block.has_value());
  const std::expected<ViscosityBuffers, ViscosityFailure> built = BuildViscosityBuffers(settings, *block, *block);
  ASSERT_FALSE(built.has_value());
  EXPECT_EQ(built.error().error, ViscosityError::kOutOfMemory);
  // The last piece does not fit: the order buffers, 4 * 2,400 + 8,192 bytes asked. Earlier pieces stay counted.
  EXPECT_EQ(built.error().magnitude, 17792.0);
  EXPECT_EQ(block->handed_out_bytes(), bytes - 17920U);

  // A block that holds no piece fails at the first: 640 cell viscosities of 8 bytes.
  std::expected<RunMemory, BufferError> empty_block = BuildCpuBlock(0);
  ASSERT_TRUE(empty_block.has_value());
  const std::expected<ViscosityBuffers, ViscosityFailure> first_failed =
      BuildViscosityBuffers(settings, *empty_block, *empty_block);
  ASSERT_FALSE(first_failed.has_value());
  EXPECT_EQ(first_failed.error().error, ViscosityError::kOutOfMemory);
  EXPECT_EQ(first_failed.error().magnitude, 5120.0);
  EXPECT_EQ(empty_block->handed_out_bytes(), 0U);

  // A second block one byte short of the CPU copy: the copy is the piece that fails, 24 doubles.
  const std::vector<MemoryEstimateEntry> estimate = BuildViscosityMemoryEstimate(settings);
  const MemoryCounts no_counts = {};
  const std::uint64_t run_on_bytes = ComputeRunMemoryBytes(estimate, no_counts, MemoryWhere::kRunOn);
  std::expected<RunMemory, BufferError> run_block = BuildCpuBlock(run_on_bytes);
  std::expected<RunMemory, BufferError> short_cpu_block = BuildCpuBlock(255);
  ASSERT_TRUE(run_block.has_value());
  ASSERT_TRUE(short_cpu_block.has_value());
  const std::expected<ViscosityBuffers, ViscosityFailure> copy_failed =
      BuildViscosityBuffers(settings, *run_block, *short_cpu_block);
  ASSERT_FALSE(copy_failed.has_value());
  EXPECT_EQ(copy_failed.error().error, ViscosityError::kOutOfMemory);
  EXPECT_EQ(copy_failed.error().magnitude, 192.0);
}

// The ten-block settings with 1,500 rate points and 12,000 coefficients (8 for each point): more coefficients than the
// 2,400 faces, so the order buffers are sized by the coefficients.
ViscosityBufferSettings BuildManyCoefficientSettings() {
  ViscosityBufferSettings settings = BuildTenBlockSettings();
  settings.max_rate_point_count = 1500;
  settings.max_coefficient_count = std::int64_t{8} * 1500;
  return settings;
}

TEST(BuildViscosityBuffers, MoreCoefficientsThanFaces_SizesTheOrderBuffersByCoefficients) {
  const ViscosityBufferSettings settings = BuildManyCoefficientSettings();
  const std::vector<MemoryEstimateEntry> estimate = BuildViscosityMemoryEstimate(settings);
  const std::uint64_t bytes = ComputeViscosityBufferBytes(settings);
  std::expected<RunMemory, BufferError> block = BuildCpuBlock(bytes);
  ASSERT_TRUE(block.has_value());
  std::expected<ViscosityBuffers, ViscosityFailure> built = BuildViscosityBuffers(settings, *block, *block);
  ASSERT_TRUE(built.has_value());
  EXPECT_EQ(block->unused_bytes(), 0U);
  EXPECT_EQ(BuildArrayBytes(built->arrays()), BuildEntryBytes(estimate));
  // The order buffers are the last array.
  EXPECT_EQ(BuildArrayBytes(built->arrays()).back(), 4U * 12000U + 8192U);

  // One byte short: the order buffers, the last piece, are asked for 4 x 12,000 + 8,192 bytes, not 4 x 2,400 + 8,192.
  std::expected<RunMemory, BufferError> short_block = BuildCpuBlock(bytes - 1);
  ASSERT_TRUE(short_block.has_value());
  const std::expected<ViscosityBuffers, ViscosityFailure> short_built =
      BuildViscosityBuffers(settings, *short_block, *short_block);
  ASSERT_FALSE(short_built.has_value());
  EXPECT_EQ(short_built.error().error, ViscosityError::kOutOfMemory);
  EXPECT_EQ(short_built.error().magnitude, 56192.0);
}

// Builds the ten-block settings in a block that holds exactly the first `missing_index` entries of the estimate and
// nothing more. The build must fail kOutOfMemory asking for the piece of entry `missing_index`, after taking every byte
// of the block. An entry of 0 bytes takes no piece, so it cannot be the one that fails and is not checked.
void CheckBuildFailsAtEntry(std::size_t missing_index) {
  const ViscosityBufferSettings settings = BuildTenBlockSettings();
  const std::vector<MemoryEstimateEntry> estimate = BuildViscosityMemoryEstimate(settings);
  const MemoryEstimateEntry& missing = estimate[missing_index];
  const std::uint64_t piece_bytes = missing.given_count * missing.bytes_each;
  if (piece_bytes == 0) {
    return;
  }
  const MemoryCounts no_counts = {};
  const std::span<const MemoryEstimateEntry> before =
      std::span<const MemoryEstimateEntry>(estimate).first(missing_index);
  const std::uint64_t block_bytes = ComputeRunMemoryBytes(before, no_counts, MemoryWhere::kRunOn)
      + ComputeRunMemoryBytes(before, no_counts, MemoryWhere::kCpu);
  std::expected<RunMemory, BufferError> block = BuildCpuBlock(block_bytes);
  ASSERT_TRUE(block.has_value());
  const std::expected<ViscosityBuffers, ViscosityFailure> built = BuildViscosityBuffers(settings, *block, *block);
  ASSERT_FALSE(built.has_value()) << missing.name;
  EXPECT_EQ(built.error().error, ViscosityError::kOutOfMemory) << missing.name;
  EXPECT_EQ(built.error().magnitude, static_cast<double>(piece_bytes)) << missing.name;
  EXPECT_EQ(block->handed_out_bytes(), block_bytes) << missing.name;
}

// The pieces come in the estimate's order: for every entry, a block that holds the entries before it and nothing more
// fails at that entry.
TEST(BuildViscosityBuffers, PiecesComeInTheOrderOfTheEstimate) {
  const std::size_t entry_count = BuildViscosityMemoryEstimate(BuildTenBlockSettings()).size();
  for (std::size_t missing_index = 0; missing_index < entry_count; ++missing_index) {
    CheckBuildFailsAtEntry(missing_index);
  }
}

// A change to the estimate that the build must see as a disagreement.
using EstimateChange = void (*)(std::vector<MemoryEstimateEntry>& estimate);

void ApplyNoChange(std::vector<MemoryEstimateEntry>& /*estimate*/) {
}

// One more item in the first entry: 5,128 bytes, which round to 5,376 where the array took 5,120.
void ApplyOneItemMore(std::vector<MemoryEstimateEntry>& estimate) {
  estimate.front().given_count += 1;
}

void ApplyDroppedEntry(std::vector<MemoryEstimateEntry>& estimate) {
  estimate.erase(estimate.begin() + 4);
}

// The error of building the ten-block settings against their estimate changed by `change`, in a block that holds the
// unchanged estimate; kNone when it builds.
ViscosityError BuildFromChangedEstimate(EstimateChange change) {
  const ViscosityBufferSettings settings = BuildTenBlockSettings();
  std::vector<MemoryEstimateEntry> estimate = BuildViscosityMemoryEstimate(settings);
  change(estimate);
  std::expected<RunMemory, BufferError> block = BuildCpuBlock(ComputeViscosityBufferBytes(settings));
  EXPECT_TRUE(block.has_value());
  if (!block.has_value()) {
    return ViscosityError::kNone;
  }
  const std::expected<ViscosityBuffers, ViscosityFailure> built =
      BuildViscosityBuffersFromEstimate(settings, *block, *block, estimate);
  return built.has_value() ? ViscosityError::kNone : built.error().error;
}

TEST(BuildViscosityBuffers, PrivateForm_EstimateMismatch_IsInternalFault) {
  // The unchanged estimate builds.
  EXPECT_EQ(BuildFromChangedEstimate(ApplyNoChange), ViscosityError::kNone);

  // An entry that states more than the array holds, and an entry left out, are not what the builder took.
  const std::vector<EstimateChange> changes = {ApplyOneItemMore, ApplyDroppedEntry};
  for (const EstimateChange change : changes) {
    EXPECT_EQ(BuildFromChangedEstimate(change), ViscosityError::kInternalFault);
  }
}

// The ten-block settings with one count changed to a value the buffers are not built for.
std::vector<ViscosityBufferSettings> BuildBadSettings() {
  constexpr std::int64_t kRatePointsPerCell = kMaxRatePointsPerCell;
  constexpr std::int64_t kFacesPerPoint = kMaxFacesPerRatePoint;
  std::vector<ViscosityBufferSettings> bad_settings(13, BuildTenBlockSettings());
  bad_settings[0].max_cell_count = 0;
  bad_settings[1].max_cell_count = 65;
  bad_settings[2].max_face_count = 2399;
  bad_settings[3].max_rate_point_count = (kRatePointsPerCell * 640) + 1;
  bad_settings[4].max_coefficient_count = (kFacesPerPoint * 100) + 1;
  bad_settings[5].max_rate_point_count = -1;
  bad_settings[6].max_coefficient_count = -1;
  bad_settings[7].max_cell_count = -64;
  // One cell block above what a grid holds.
  constexpr std::int64_t kTooManyBlocks = std::int64_t{grid::kMaxCellBlocksLimit} + 1;
  bad_settings[8].max_cell_count = 64 * kTooManyBlocks;
  bad_settings[8].max_face_count = 240 * kTooManyBlocks;
  // 160 million cells (2.5 million blocks) allow 15 rate points a cell, so only the 32-bit index limit stops 2^31 rate
  // points, and 2^31 coefficients at the largest rate point count that an index holds.
  constexpr std::int64_t kBlocksOfLargeGrid = 2500000;
  constexpr std::int64_t kIndexLimit = 2147483648;
  for (std::size_t index = 9; index <= 10; ++index) {
    bad_settings[index].max_cell_count = 64 * kBlocksOfLargeGrid;
    bad_settings[index].max_face_count = 240 * kBlocksOfLargeGrid;
  }
  bad_settings[9].max_rate_point_count = kIndexLimit;
  bad_settings[10].max_rate_point_count = kIndexLimit - 1;
  bad_settings[10].max_coefficient_count = kIndexLimit;
  // More solids or ingredients than an int holds: the build reads both counts as ints.
  bad_settings[11].max_solids = 2147483648U;
  bad_settings[12].max_ingredients = 2147483648U;
  return bad_settings;
}

TEST(BuildViscosityBuffers, InconsistentCounts_IsBadInput) {
  for (const ViscosityBufferSettings& settings : BuildBadSettings()) {
    std::expected<RunMemory, BufferError> block = BuildCpuBlock(1U << 24U);
    ASSERT_TRUE(block.has_value());
    const std::expected<ViscosityBuffers, ViscosityFailure> built = BuildViscosityBuffers(settings, *block, *block);
    ASSERT_FALSE(built.has_value());
    EXPECT_EQ(built.error().error, ViscosityError::kBadInput);
    EXPECT_EQ(block->handed_out_bytes(), 0U);
  }
}

TEST(BuildViscosityBuffers, LargestCountsTheLimitsAllow_Build) {
  ViscosityBufferSettings largest = BuildTenBlockSettings();
  largest.max_rate_point_count = std::int64_t{kMaxRatePointsPerCell} * 640;
  largest.max_coefficient_count = std::int64_t{kMaxFacesPerRatePoint} * largest.max_rate_point_count;
  std::expected<RunMemory, BufferError> block = BuildCpuBlock(ComputeViscosityBufferBytes(largest));
  ASSERT_TRUE(block.has_value());
  EXPECT_TRUE(BuildViscosityBuffers(largest, *block, *block).has_value());
}

TEST(BuildViscosityBuffers, NoSolidsOrGas_BuildsEmptyArrays) {
  ViscosityBufferSettings settings = BuildTenBlockSettings();
  settings.max_sealed_gas_blobs = 0;
  settings.max_material_faces = 0;
  settings.max_free_solids = 0;
  settings.max_solids = 0;
  std::expected<RunMemory, BufferError> block = BuildCpuBlock(ComputeViscosityBufferBytes(settings));
  ASSERT_TRUE(block.has_value());
  std::expected<ViscosityBuffers, ViscosityFailure> built = BuildViscosityBuffers(settings, *block, *block);
  ASSERT_TRUE(built.has_value());
  EXPECT_EQ(block->unused_bytes(), 0U);
  ASSERT_EQ(built->arrays().sealed_gas_blob_vectors.size(), static_cast<std::size_t>(kSealedGasBlobVectors));
  EXPECT_TRUE(std::ranges::all_of(built->arrays().sealed_gas_blob_vectors, [](const Buffer<double>& vector) {
    return vector.size() == 0;
  }));
  EXPECT_EQ(built->arrays().push_on_solids.size(), 0U);
  EXPECT_EQ(built->arrays().push_on_solids_cpu.size(), 0U);
  EXPECT_EQ(built->arrays().push_numbers_cpu.size(), 0U);
  EXPECT_EQ(built->arrays().blocking_face_marks_cpu.size(), 0U);
  EXPECT_EQ(built->arrays().solid_push_partials.size(), 0U);

  built->set_rate_point_step_try(7);
  EXPECT_EQ(built->rate_point_step_try(), 7U);
  built->set_rate_point_step_try(0);
  EXPECT_EQ(built->rate_point_step_try(), 0U);

  // The counts of the written rate points are 0 until a writer sets them.
  EXPECT_EQ(built->rate_point_count(), 0);
  EXPECT_EQ(built->rate_coefficient_count(), 0);
  built->set_rate_point_counts(12, 31);
  EXPECT_EQ(built->rate_point_count(), 12);
  EXPECT_EQ(built->rate_coefficient_count(), 31);
}

}  // namespace
}  // namespace fluidity::viscosity
