#include "fluidity/transfer/transfer_buffers.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/check_can_run_on.h"
#include "fluidity/base/memory_count.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/transfer/cells_from_particles.h"
#include "fluidity/transfer/grid_at_particle.h"
#include "fluidity/transfer/grid_from_particles.h"
#include "fluidity/transfer/grid_snapshot.h"
#include "fluidity/transfer/solids_at_faces.h"
#include "fluidity/transfer/transfer_arrays.h"
#include "fluidity/transfer/transfer_error.h"
#include "fluidity/transfer/transfer_memory_estimate.h"
#include "fluidity/transfer/transfer_status_record.h"

namespace fluidity::transfer {
namespace {

constexpr std::size_t kSmallBlockBytes = 65536;  // Room for the buffers of the small tests.

TEST(BuildTransferBuffers, OnCpu_HasTheAskedCounts) {
  std::expected<RunMemory, BufferError> run_memory = BuildRunMemory(RunOn::kCpu, kSmallBlockBytes);
  ASSERT_TRUE(run_memory.has_value());
  const std::expected<TransferBuffers, TransferFailure> transfer_buffers =
      BuildTransferBuffers(RunOn::kCpu, 100, 3, *run_memory);
  ASSERT_TRUE(transfer_buffers.has_value());
  EXPECT_EQ(transfer_buffers->run_on(), RunOn::kCpu);
  EXPECT_EQ(transfer_buffers->max_particle_count(), 100U);
  EXPECT_EQ(transfer_buffers->material_count(), 3U);
  EXPECT_EQ(transfer_buffers->nearby_face_sums().size(), 300U);
  EXPECT_EQ(transfer_buffers->particle_offset_by_material().size(), 3U);
  EXPECT_EQ(transfer_buffers->status_record().size(), 1U);

  // Three pieces: 100 x 168 = 16,800 bytes rounds to 16,896; 3 x 8 = 24 rounds to 256; 72 rounds to 256.
  EXPECT_EQ(run_memory->handed_out_bytes(), 16896U + 256U + 256U);
}

// Gives each reason count its number from 1 and the two face counts 100 and 200.
void ApplyTestCounts(TransferStatusRecord& record) {
  std::uint64_t next_count = 1;
  for (std::uint64_t& count : record.particle_count_by_reason) {
    count = next_count;
    ++next_count;
  }
  record.face_count_from_particles = 100;
  record.face_count_too_few_particles = 200;
}

std::uint64_t ComputeReasonCountSum(const TransferStatusRecord& record) {
  std::uint64_t reason_count_sum = 0;
  for (const std::uint64_t count : record.particle_count_by_reason) {
    reason_count_sum += count;
  }
  return reason_count_sum;
}

// The record is read by index on both processors; its last count is the one a wrong array length would miss.
TEST(BuildTransferBuffers, StatusRecord_HoldsEveryReasonCount) {
  std::expected<RunMemory, BufferError> run_memory = BuildRunMemory(RunOn::kCpu, kSmallBlockBytes);
  ASSERT_TRUE(run_memory.has_value());
  std::expected<TransferBuffers, TransferFailure> transfer_buffers =
      BuildTransferBuffers(RunOn::kCpu, 10, 1, *run_memory);
  ASSERT_TRUE(transfer_buffers.has_value());
  TransferStatusRecord* record = transfer_buffers->status_record().data();
  ApplyTestCounts(*record);
  EXPECT_EQ(sizeof(record->particle_count_by_reason) / sizeof(std::uint64_t), std::size_t{kGridOnlyReasonCount});
  EXPECT_EQ(ComputeReasonCountSum(*record), 21U);
  EXPECT_EQ(record->failure_key, kNoFailureKey);
  EXPECT_EQ(record->face_count_from_particles, 100U);
  EXPECT_EQ(record->face_count_too_few_particles, 200U);
}

// The block is zeroed, so the builder has to store "no failure" itself: a minimum against 0 would never record a key.
TEST(BuildTransferBuffers, FreshStatusRecord_HoldsNoFailureAndZeroCounts) {
  std::expected<RunMemory, BufferError> run_memory = BuildRunMemory(RunOn::kCpu, kSmallBlockBytes);
  ASSERT_TRUE(run_memory.has_value());
  const std::expected<TransferBuffers, TransferFailure> transfer_buffers =
      BuildTransferBuffers(RunOn::kCpu, 10, 1, *run_memory);
  ASSERT_TRUE(transfer_buffers.has_value());
  ASSERT_EQ(transfer_buffers->status_record().size(), 1U);
  const TransferStatusRecord& record = transfer_buffers->status_record().data()[0];
  EXPECT_EQ(record.failure_key, std::numeric_limits<std::uint64_t>::max());
  EXPECT_EQ(ComputeReasonCountSum(record), 0U);
  EXPECT_EQ(record.face_count_from_particles, 0U);
  EXPECT_EQ(record.face_count_too_few_particles, 0U);
  EXPECT_EQ(std::min(record.failure_key, std::uint64_t{7}), 7U);  // A minimum can now keep a first failure.
}

TEST(BuildTransferBuffers, ZeroMaterials_IsBadInput) {
  std::expected<RunMemory, BufferError> run_memory = BuildRunMemory(RunOn::kCpu, kSmallBlockBytes);
  ASSERT_TRUE(run_memory.has_value());
  const std::expected<TransferBuffers, TransferFailure> transfer_buffers =
      BuildTransferBuffers(RunOn::kCpu, 100, 0, *run_memory);
  ASSERT_FALSE(transfer_buffers.has_value());
  EXPECT_EQ(transfer_buffers.error().error, TransferError::kBadInput);
  EXPECT_EQ(run_memory->handed_out_bytes(), 0U);
}

TEST(BuildTransferBuffers, ZeroParticles_IsBadInput) {
  std::expected<RunMemory, BufferError> run_memory = BuildRunMemory(RunOn::kCpu, kSmallBlockBytes);
  ASSERT_TRUE(run_memory.has_value());
  const std::expected<TransferBuffers, TransferFailure> transfer_buffers =
      BuildTransferBuffers(RunOn::kCpu, 0, 3, *run_memory);
  ASSERT_FALSE(transfer_buffers.has_value());
  EXPECT_EQ(transfer_buffers.error().error, TransferError::kBadInput);
  EXPECT_EQ(run_memory->handed_out_bytes(), 0U);
}

TEST(BuildTransferBuffers, ParticleCountWhoseBytesWrap_IsOutOfMemory) {
  std::expected<RunMemory, BufferError> run_memory = BuildRunMemory(RunOn::kCpu, kSmallBlockBytes);
  ASSERT_TRUE(run_memory.has_value());
  const std::size_t too_many_particles = std::numeric_limits<std::size_t>::max() / 100;
  const std::expected<TransferBuffers, TransferFailure> transfer_buffers =
      BuildTransferBuffers(RunOn::kCpu, too_many_particles, 3, *run_memory);
  ASSERT_FALSE(transfer_buffers.has_value());
  EXPECT_EQ(transfer_buffers.error().error, TransferError::kOutOfMemory);
  EXPECT_EQ(transfer_buffers.error().magnitude, static_cast<double>(std::numeric_limits<std::uint64_t>::max()));
  EXPECT_EQ(run_memory->handed_out_bytes(), 0U);
}

// 100 particles and 3 materials need pieces of 16,896, 256 and 256 bytes. A block one piece short takes the first two
// and fails on the status record, whose unrounded 72 bytes are the magnitude.
TEST(BuildTransferBuffers, BlockOnePieceShort_IsOutOfMemoryWithTheFailingPiecesBytes) {
  std::expected<RunMemory, BufferError> run_memory = BuildRunMemory(RunOn::kCpu, 16896U + 256U);
  ASSERT_TRUE(run_memory.has_value());
  const std::expected<TransferBuffers, TransferFailure> transfer_buffers =
      BuildTransferBuffers(RunOn::kCpu, 100, 3, *run_memory);
  ASSERT_FALSE(transfer_buffers.has_value());
  EXPECT_EQ(transfer_buffers.error().error, TransferError::kOutOfMemory);
  EXPECT_EQ(transfer_buffers.error().magnitude, 72.0);
  EXPECT_EQ(run_memory->handed_out_bytes(), 16896U + 256U);
}

TEST(BuildTransferBuffers, GpuWithoutAGpu_IsRunOnCallFailed) {
  std::expected<RunMemory, BufferError> run_memory = BuildRunMemory(RunOn::kCpu, kSmallBlockBytes);
  ASSERT_TRUE(run_memory.has_value());
  if (CheckCanRunOn(RunOn::kGpu).has_value()) {
    GTEST_SKIP() << "this machine has a GPU";
  }
  const std::expected<TransferBuffers, TransferFailure> transfer_buffers =
      BuildTransferBuffers(RunOn::kGpu, 100, 3, *run_memory);
  ASSERT_FALSE(transfer_buffers.has_value());
  EXPECT_EQ(transfer_buffers.error().error, TransferError::kRunOnCallFailed);
  EXPECT_EQ(run_memory->handed_out_bytes(), 0U);
}

// An odd block count: an 8-byte face array is 1,918,080 B, which is not a multiple of 256, so it rounds up and a merged
// entry would round differently.
constexpr std::uint32_t kBlocks = 999;
constexpr std::uint32_t kIngredients = 3;
constexpr std::size_t kMaterials = 2;
constexpr std::size_t kParticles = 1000;
constexpr std::size_t kSets = 2;
constexpr std::size_t kSetsWithoutSolve = 1;

// The estimate of the transfer arrays plus the three arrays of one SolidsAtFaces. The step's SolidsAtFaces are counted
// by solids::BuildSolidsMemoryEstimate (design 08, GPU layout); they are added here only so the block holds them.
std::vector<MemoryEstimateEntry> BuildEstimateWithSolidsAtFaces() {
  std::vector<MemoryEstimateEntry> estimate =
      BuildTransferMemoryEstimate(kIngredients, kMaterials, kSets, kSetsWithoutSolve);
  const std::vector<MemoryEstimateEntry> solids_at_faces_entries = {
      {
          .name = "test: solids at faces: outside solid",
          .counted_per = CountedPer::kFacePlace,
          .bytes_each = sizeof(std::uint8_t),
      },
      {
          .name = "test: solids at faces: side",
          .counted_per = CountedPer::kFacePlace,
          .bytes_each = sizeof(contact::PlateSide),
      },
      {
          .name = "test: solids at faces: solid velocity",
          .counted_per = CountedPer::kFacePlace,
          .bytes_each = sizeof(contact::SolidVelocitySample),
      },
  };
  estimate.insert(estimate.end(), solids_at_faces_entries.begin(), solids_at_faces_entries.end());
  return estimate;
}

// The arrays of one set, kept alive until the end of the test.
struct SetArrays {
  GridFromParticles grid_from_particles;
  GridSnapshot before_forces;
  GridSnapshot after_pressure;
  CellsFromParticles cells_from_particles;
};

// Builds the four arrays of one set, as the step does, from `run_memory`.
std::expected<SetArrays, TransferFailure> BuildSetArrays(bool set_has_solve, RunMemory& run_memory) {
  SetArrays arrays;
  auto grid_from_particles = BuildGridFromParticles(RunOn::kCpu, kBlocks, run_memory);
  if (!grid_from_particles.has_value()) {
    return std::unexpected(grid_from_particles.error());
  }
  arrays.grid_from_particles = std::move(*grid_from_particles);
  auto before_forces =
      BuildGridSnapshot(RunOn::kCpu, kBlocks, GridTime::kBeforeForces, FilledFromSolved::kNotKept, run_memory);
  if (!before_forces.has_value()) {
    return std::unexpected(before_forces.error());
  }
  arrays.before_forces = std::move(*before_forces);
  const FilledFromSolved kept = set_has_solve ? FilledFromSolved::kKept : FilledFromSolved::kNotKept;
  auto after_pressure = BuildGridSnapshot(RunOn::kCpu, kBlocks, GridTime::kAfterPressure, kept, run_memory);
  if (!after_pressure.has_value()) {
    return std::unexpected(after_pressure.error());
  }
  arrays.after_pressure = std::move(*after_pressure);
  auto cells_from_particles = BuildCellsFromParticles(RunOn::kCpu, kBlocks, kIngredients, run_memory);
  if (!cells_from_particles.has_value()) {
    return std::unexpected(cells_from_particles.error());
  }
  arrays.cells_from_particles = std::move(*cells_from_particles);
  return arrays;
}

// Every array of the transfer module for two sets, kept alive until the end of the test.
struct EveryArray {
  TransferBuffers transfer_buffers;
  SolidsAtFaces solids_at_faces;
  std::vector<SetArrays> sets;
};

// Builds every array of the module from `run_memory`: the working buffers, one SolidsAtFaces and the arrays of each
// set.
std::expected<EveryArray, TransferFailure> BuildEveryArray(RunMemory& run_memory) {
  auto transfer_buffers = BuildTransferBuffers(RunOn::kCpu, kParticles, kMaterials, run_memory);
  if (!transfer_buffers.has_value()) {
    return std::unexpected(transfer_buffers.error());
  }
  auto solids_at_faces = BuildSolidsAtFaces(RunOn::kCpu, kBlocks, run_memory);
  if (!solids_at_faces.has_value()) {
    return std::unexpected(solids_at_faces.error());
  }
  EveryArray every_array{
      .transfer_buffers = std::move(*transfer_buffers),
      .solids_at_faces = std::move(*solids_at_faces),
      .sets = {},
  };
  for (std::size_t set = 0; set < kSets; ++set) {
    auto arrays = BuildSetArrays(set >= kSetsWithoutSolve, run_memory);
    if (!arrays.has_value()) {
      return std::unexpected(arrays.error());
    }
    every_array.sets.push_back(std::move(*arrays));
  }
  return every_array;
}

// Design 7: the estimate counts what the builders hand out, array by array. The block is reserved from the estimate
// plus the shared SolidsAtFaces, so every piece fits and none is left. Zero-fills about 131 MB once.
TEST(BuildTransferBuffers, IntoRunMemory_HandsOutExactlyTheEstimate) {
  const MemoryCounts counts = {
      .cell_blocks = kBlocks,
      .cell_places = std::uint64_t{64} * kBlocks,
      .face_places = std::uint64_t{240} * kBlocks,
      .corner_places = std::uint64_t{125} * kBlocks,
      .particles = kParticles,
  };
  const std::uint64_t estimate_bytes =
      ComputeRunMemoryBytes(BuildEstimateWithSolidsAtFaces(), counts, MemoryWhere::kRunOn);
  std::expected<RunMemory, BufferError> run_memory = BuildRunMemory(RunOn::kCpu, estimate_bytes);
  ASSERT_TRUE(run_memory.has_value());
  ASSERT_EQ(run_memory->reserved_bytes(), estimate_bytes);
  {
    const std::expected<EveryArray, TransferFailure> every_array = BuildEveryArray(*run_memory);
    ASSERT_TRUE(every_array.has_value());
    EXPECT_EQ(run_memory->handed_out_bytes(), run_memory->reserved_bytes());
  }
}

}  // namespace
}  // namespace fluidity::transfer
