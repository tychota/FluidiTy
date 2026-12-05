#include "fluidity/pressure/pressure_memory_estimate.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

#include "fluidity/base/memory_count.h"
#include "fluidity/base/ordered_sums.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/stable_order.h"
#include "fluidity/pressure/pressure_buffers.h"

namespace fluidity::pressure {
namespace {

// 10 cell blocks: 640 cells, 2,400 face pieces, 1,250 corners.
BufferSizes BuildTenBlockSizes(bool has_viscous_ingredient) {
  return {
      .max_cells = 640,
      .max_face_pieces = 2400,
      .max_corners = 1250,
      .max_air_pockets = 8,
      .max_free_solids = 3,
      .max_boundary_materials = 2,
      .has_viscous_ingredient = has_viscous_ingredient,
  };
}

MemoryCounts BuildTenBlockCounts() {
  return {.cell_blocks = 10, .cell_places = 640, .face_places = 2400, .corner_places = 1250, .particles = 0};
}

// The entry named `name`, or an empty entry (zero bytes) that fails the test when there is none.
MemoryEstimateEntry FindEntry(const std::vector<MemoryEstimateEntry>& estimate, std::string_view name) {
  for (const MemoryEstimateEntry& entry : estimate) {
    if (entry.name == name) {
      return entry;
    }
  }
  ADD_FAILURE() << "no entry named " << name;
  return {};
}

// How many entries are named `name`.
std::size_t FindEntryCount(const std::vector<MemoryEstimateEntry>& estimate, std::string_view name) {
  std::size_t count = 0;
  for (const MemoryEstimateEntry& entry : estimate) {
    count += entry.name == name ? 1 : 0;
  }
  return count;
}

// The unrounded bytes of the entry named `name` at ten blocks.
std::uint64_t ComputeEntryBytes(const std::vector<MemoryEstimateEntry>& estimate, std::string_view name) {
  const std::vector<MemoryEstimateEntry> chosen = {FindEntry(estimate, name)};
  return ComputeMemoryBytes(chosen, BuildTenBlockCounts());
}

// Checks, for one flag and one processor at ten blocks, that ComputeBufferBytes is the rounded sum of the estimate.
void CheckBytesEqualSum(bool viscous, RunOn run_on) {
  const MemoryCounts counts = BuildTenBlockCounts();
  const BufferSizes sizes = BuildTenBlockSizes(viscous);
  const std::vector<MemoryEstimateEntry> estimate = BuildPressureMemoryEstimate(sizes, run_on);
  const std::uint64_t run_on_bytes = ComputeRunMemoryBytes(estimate, counts, MemoryWhere::kRunOn);
  EXPECT_EQ(ComputeRunMemoryBytes(estimate, counts, MemoryWhere::kCpu), 0U);
  EXPECT_EQ(ComputeBufferBytes(sizes, run_on), run_on_bytes);

  // Every piece rounds up to 256 bytes, so the sum cannot sit below the unrounded bytes.
  EXPECT_GE(run_on_bytes, ComputeMemoryBytes(estimate, counts));
}

// Checks that every entry is kept in the run's memory for one try of a step.
void CheckEntriesAreOneStepTry(const std::vector<MemoryEstimateEntry>& estimate) {
  for (const MemoryEstimateEntry& entry : estimate) {
    EXPECT_EQ(entry.where, MemoryWhere::kRunOn) << entry.name;
    EXPECT_EQ(entry.kept_for, KeptFor::kOneStepTry) << entry.name;
  }
}

TEST(ComputeBufferBytes, EqualsSumOfMemoryEstimate) {
  for (const bool viscous : {false, true}) {
    CheckBytesEqualSum(viscous, RunOn::kCpu);
    CheckBytesEqualSum(viscous, RunOn::kGpu);
    CheckEntriesAreOneStepTry(BuildPressureMemoryEstimate(BuildTenBlockSizes(viscous), RunOn::kCpu));
  }
}

// Checks that `entry` is one entry of `given_count` bytes, bytes_each 1, as base writes its working buffers.
void CheckOneByteEntry(const MemoryEstimateEntry& entry, std::uint64_t given_count) {
  EXPECT_EQ(entry.counted_per, CountedPer::kGivenCount) << entry.name;
  EXPECT_EQ(entry.bytes_each, 1U) << entry.name;
  EXPECT_EQ(entry.copies, 1U) << entry.name;
  EXPECT_EQ(entry.given_count, given_count) << entry.name;
}

// Checks the two working-buffer entries of `run_on` against the sizes base reports at ten blocks and 2,400 face
// pieces.
void CheckWorkingBufferEntries(RunOn run_on) {
  const std::vector<MemoryEstimateEntry> estimate = BuildPressureMemoryEstimate(BuildTenBlockSizes(false), run_on);
  const SumBuffersSize sum_size = ComputeSumBuffersSize(run_on);
  const OrderBuffersSize order_size = ComputeOrderBuffersSize(run_on);
  CheckOneByteEntry(
      FindEntry(estimate, "pressure: sum buffers"),
      (std::uint64_t{sum_size.bytes_per_item} * 10) + sum_size.fixed_bytes
  );
  CheckOneByteEntry(
      FindEntry(estimate, "pressure: order buffers"),
      (std::uint64_t{order_size.bytes_per_item} * 2400) + order_size.fixed_bytes
  );
}

TEST(BuildPressureMemoryEstimate, WorkingBufferEntries_MatchBaseSizes) {
  CheckWorkingBufferEntries(RunOn::kCpu);
  CheckWorkingBufferEntries(RunOn::kGpu);

  // The hand counts: the GPU sum buffers 14 * 10 + 128, the CPU order buffers 4 * 2,400 + 8,192.
  const std::vector<MemoryEstimateEntry> on_gpu = BuildPressureMemoryEstimate(BuildTenBlockSizes(false), RunOn::kGpu);
  const std::vector<MemoryEstimateEntry> on_cpu = BuildPressureMemoryEstimate(BuildTenBlockSizes(false), RunOn::kCpu);
  EXPECT_EQ(FindEntry(on_gpu, "pressure: sum buffers").given_count, 268U);
  EXPECT_EQ(FindEntry(on_cpu, "pressure: sum buffers").given_count, 0U);
  EXPECT_EQ(FindEntry(on_cpu, "pressure: order buffers").given_count, (4U * 2400U) + 8192U);
  EXPECT_EQ(FindEntry(on_gpu, "pressure: order buffers").given_count, (6U * 2400U) + 4096U);
}

TEST(BuildPressureMemoryEstimate, StoredSizes_AreSizeofNotPackedSizes) {
  const std::vector<MemoryEstimateEntry> estimate = BuildPressureMemoryEstimate(BuildTenBlockSizes(true), RunOn::kCpu);
  // Hand counts at 640 cells, 2,400 face pieces, 1,250 corners; the structs hold padding, so none is the sum of its
  // fields (a cell's content is one byte after five doubles, 48 bytes stored).
  EXPECT_EQ(ComputeEntryBytes(estimate, "pressure: cell geometry"), 640U * 48U);
  EXPECT_EQ(ComputeEntryBytes(estimate, "pressure: face piece geometry"), 2400U * 48U);
  EXPECT_EQ(ComputeEntryBytes(estimate, "pressure: cell equations"), 640U * 56U);
  EXPECT_EQ(ComputeEntryBytes(estimate, "pressure: blobs"), 640U * 32U);
  EXPECT_EQ(ComputeEntryBytes(estimate, "pressure: material boundaries"), 2400U * 32U);
  EXPECT_EQ(ComputeEntryBytes(estimate, "pressure: connections"), 2400U * 80U);
  EXPECT_EQ(ComputeEntryBytes(estimate, "pressure: distances at curvature points"), 640U * 152U);
  EXPECT_EQ(ComputeEntryBytes(estimate, "pressure: free solids: guided inverse mass"), 3U * 288U);
  EXPECT_EQ(ComputeEntryBytes(estimate, "pressure: free solids: force sums"), 3U * 48U);
  EXPECT_EQ(ComputeEntryBytes(estimate, "pressure: progress record"), 64U);
}

TEST(BuildPressureMemoryEstimate, CornerAndCentreEntries_FollowCopiesAndCounts) {
  const std::vector<MemoryEstimateEntry> estimate = BuildPressureMemoryEstimate(BuildTenBlockSizes(false), RunOn::kCpu);
  EXPECT_EQ(ComputeEntryBytes(estimate, "pressure: corner distance to liquid"), 1250U * 8U);
  EXPECT_EQ(ComputeEntryBytes(estimate, "pressure: corner distance to solid"), 1250U * 8U);
  EXPECT_EQ(FindEntry(estimate, "pressure: one-material corner distance").copies, 2U);
  EXPECT_EQ(ComputeEntryBytes(estimate, "pressure: one-material corner distance"), 2U * 1250U * 8U);
  EXPECT_EQ(ComputeEntryBytes(estimate, "pressure: one-material centre distance"), 2U * 640U * 8U);
  EXPECT_EQ(FindEntry(estimate, "pressure: solve vectors").copies, 7U);
  EXPECT_EQ(FindEntry(estimate, "pressure: ladder weights").copies, 2U);
  EXPECT_EQ(
      ComputeEntryBytes(estimate, "pressure: air pocket keys")
          + ComputeEntryBytes(estimate, "pressure: air pocket order"),
      640U * 16U
  );

  // No material touches another: the one-material arrays have no copy.
  BufferSizes none = BuildTenBlockSizes(false);
  none.max_boundary_materials = 0;
  const std::vector<MemoryEstimateEntry> without = BuildPressureMemoryEstimate(none, RunOn::kCpu);
  EXPECT_EQ(ComputeEntryBytes(without, "pressure: one-material corner distance"), 0U);
  EXPECT_EQ(ComputeEntryBytes(without, "pressure: one-material centre distance"), 0U);
}

TEST(BuildPressureMemoryEstimate, DirectSolveFactors_DefaultTo32PerCell) {
  const std::vector<MemoryEstimateEntry> estimate = BuildPressureMemoryEstimate(BuildTenBlockSizes(false), RunOn::kCpu);
  EXPECT_EQ(ComputeEntryBytes(estimate, "pressure: direct-solve factors"), 32U * 640U * 8U);
  BufferSizes given = BuildTenBlockSizes(false);
  given.max_direct_solve_values = 1000;
  const std::vector<MemoryEstimateEntry> with_given = BuildPressureMemoryEstimate(given, RunOn::kCpu);
  EXPECT_EQ(ComputeEntryBytes(with_given, "pressure: direct-solve factors"), 1000U * 8U);
}

TEST(BuildPressureMemoryEstimate, ViscousFlag_AddsEighthsAndCentres) {
  const MemoryCounts counts = BuildTenBlockCounts();
  const std::vector<MemoryEstimateEntry> off = BuildPressureMemoryEstimate(BuildTenBlockSizes(false), RunOn::kCpu);
  const std::vector<MemoryEstimateEntry> on = BuildPressureMemoryEstimate(BuildTenBlockSizes(true), RunOn::kCpu);
  EXPECT_EQ(on.size(), off.size() + 2U);
  EXPECT_EQ(ComputeMemoryBytes(on, counts) - ComputeMemoryBytes(off, counts), (640U * 96U) + (2400U * 24U));
  EXPECT_EQ(ComputeEntryBytes(on, "pressure: cell eighths"), 640U * 96U);
  EXPECT_EQ(ComputeEntryBytes(on, "pressure: face piece centres"), 2400U * 24U);
  EXPECT_EQ(FindEntryCount(off, "pressure: cell eighths"), 0U);
  EXPECT_EQ(FindEntryCount(off, "pressure: face piece centres"), 0U);
  EXPECT_EQ(FindEntryCount(on, "pressure: cell eighths"), 1U);
}

TEST(BuildPressureMemoryEstimate, OnGpuEntries_CountedWithoutAGpu) {
  // The estimate reads constants only, so it holds the GPU's working buffers on a machine with no GPU.
  const std::vector<MemoryEstimateEntry> on_gpu = BuildPressureMemoryEstimate(BuildTenBlockSizes(false), RunOn::kGpu);
  const std::vector<MemoryEstimateEntry> on_cpu = BuildPressureMemoryEstimate(BuildTenBlockSizes(false), RunOn::kCpu);
  ASSERT_EQ(on_gpu.size(), on_cpu.size());
  EXPECT_GT(FindEntry(on_gpu, "pressure: sum buffers").given_count, 0U);
  EXPECT_EQ(FindEntry(on_cpu, "pressure: sum buffers").given_count, 0U);
  EXPECT_NE(
      FindEntry(on_gpu, "pressure: order buffers").given_count,
      FindEntry(on_cpu, "pressure: order buffers").given_count
  );
  EXPECT_GT(ComputeBufferBytes(BuildTenBlockSizes(false), RunOn::kGpu), 0U);
}

TEST(BuildPressureMemoryEstimate, LaterLimits_CountTheOnePieceEntriesOnly) {
  const BufferSizes plain = BuildTenBlockSizes(false);
  BufferSizes later = plain;
  later.max_loaded_blocks = 4;
  later.max_blocking_material_faces = 100;
  later.max_sealed_gas_blobs = 5;
  EXPECT_EQ(
      BuildPressureMemoryEstimate(later, RunOn::kCpu).size(),
      BuildPressureMemoryEstimate(plain, RunOn::kCpu).size()
  );
  EXPECT_EQ(ComputeBufferBytes(later, RunOn::kCpu), ComputeBufferBytes(plain, RunOn::kCpu));
}

}  // namespace
}  // namespace fluidity::pressure
