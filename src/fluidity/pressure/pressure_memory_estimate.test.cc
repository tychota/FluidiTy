#include "fluidity/pressure/pressure_memory_estimate.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <expected>
#include <string_view>
#include <vector>

#include "fluidity/base/memory_count.h"
#include "fluidity/base/ordered_sums.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/stable_order.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_ladder_steps.h"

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
      .max_free_solid_pushes = 20,
      .max_boundary_materials = 2,
      .has_viscous_ingredient = has_viscous_ingredient,
      .size_level_count = grid::kMaxSizeLevels,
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
  // Hand counts at 640 cells, 2,400 face pieces, 1,250 corners. The cell geometry (a one-byte content after five
  // doubles, then the smoothed centre shift: 56 bytes stored), face piece geometry, blobs, material boundaries,
  // connections and distances at curvature points hold padding, so their stored size is above the sum of their fields.
  // The cell equations (56 = 4 + 4 + 6 x 8) and the guided inverse mass (288 = 36 x 8) hold none.
  EXPECT_EQ(ComputeEntryBytes(estimate, "pressure: cell geometry"), 640U * 56U);
  EXPECT_EQ(ComputeEntryBytes(estimate, "pressure: face piece geometry"), 2400U * 48U);
  EXPECT_EQ(ComputeEntryBytes(estimate, "pressure: cell equations"), 640U * 56U);
  EXPECT_EQ(ComputeEntryBytes(estimate, "pressure: blobs"), 640U * 32U);
  EXPECT_EQ(ComputeEntryBytes(estimate, "pressure: material boundaries"), 2400U * 32U);
  EXPECT_EQ(ComputeEntryBytes(estimate, "pressure: connections"), 2400U * 80U);
  EXPECT_EQ(ComputeEntryBytes(estimate, "pressure: distances at curvature points"), 640U * 160U);
  EXPECT_EQ(ComputeEntryBytes(estimate, "pressure: cell liquid moments"), 640U * 32U);
  EXPECT_EQ(ComputeEntryBytes(estimate, "pressure: free solids: guided inverse mass"), 3U * 288U);
  EXPECT_EQ(ComputeEntryBytes(estimate, "pressure: free solids: push sums"), 3U * 48U);
  EXPECT_EQ(ComputeEntryBytes(estimate, "pressure: progress record"), 64U);
}

TEST(BuildPressureMemoryEstimate, CornerAndCentreEntries_FollowCopiesAndCounts) {
  const std::vector<MemoryEstimateEntry> estimate = BuildPressureMemoryEstimate(BuildTenBlockSizes(false), RunOn::kCpu);
  EXPECT_EQ(ComputeEntryBytes(estimate, "pressure: corner distance to liquid"), 1250U * 8U);
  EXPECT_EQ(ComputeEntryBytes(estimate, "pressure: corner distance to solid"), 1250U * 8U);
  EXPECT_EQ(FindEntry(estimate, "pressure: one-material corner distance").copies, 2U);
  EXPECT_EQ(ComputeEntryBytes(estimate, "pressure: one-material corner distance"), 2U * 1250U * 8U);
  EXPECT_EQ(ComputeEntryBytes(estimate, "pressure: one-material centre distance"), 2U * 640U * 8U);
  EXPECT_EQ(FindEntry(estimate, "pressure: one-material distances at curvature points").copies, 2U);
  EXPECT_EQ(ComputeEntryBytes(estimate, "pressure: one-material distances at curvature points"), 2U * 640U * 160U);
  EXPECT_EQ(FindEntry(estimate, "pressure: one-material cell liquid moments").copies, 2U);
  EXPECT_EQ(ComputeEntryBytes(estimate, "pressure: one-material cell liquid moments"), 2U * 640U * 32U);
  EXPECT_EQ(FindEntry(estimate, "pressure: solve vectors").copies, 7U);
  EXPECT_EQ(FindEntry(estimate, "pressure: ladder own weights").copies, 1U);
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
  EXPECT_EQ(ComputeEntryBytes(without, "pressure: one-material distances at curvature points"), 0U);
  EXPECT_EQ(ComputeEntryBytes(without, "pressure: one-material cell liquid moments"), 0U);
}

TEST(BuildPressureMemoryEstimate, DirectSolveFactors_DefaultTo32PerCell) {
  const std::vector<MemoryEstimateEntry> estimate = BuildPressureMemoryEstimate(BuildTenBlockSizes(false), RunOn::kCpu);
  EXPECT_EQ(ComputeEntryBytes(estimate, "pressure: direct-solve factors"), 32U * 640U * 8U);
  BufferSizes given = BuildTenBlockSizes(false);
  given.max_direct_solve_values = 1000;
  const std::vector<MemoryEstimateEntry> with_given = BuildPressureMemoryEstimate(given, RunOn::kCpu);
  EXPECT_EQ(ComputeEntryBytes(with_given, "pressure: direct-solve factors"), 1000U * 8U);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(BuildPressureMemoryEstimate, LadderRungs_FollowTheSizeLevelCount) {
  // 10 cell blocks: 640 cells, 2,400 face pieces. The rung cells are the larger of 2 * max_cells and the bound of
  // max(size_level_count - 1, 1) merging rungs of max_cells plus the halving rungs, 25 * 10 cells; the connections
  // the larger of 2 * max_face_pieces and (merging rungs + 1) * max_face_pieces plus 3 per halving cell.
  const auto count_items = [](std::uint32_t size_level_count, const char* name, std::uint32_t bytes_each) {
    BufferSizes sizes = BuildTenBlockSizes(false);
    sizes.size_level_count = size_level_count;
    const std::vector<MemoryEstimateEntry> estimate = BuildPressureMemoryEstimate(sizes, RunOn::kCpu);
    return ComputeEntryBytes(estimate, name) / bytes_each;
  };
  EXPECT_EQ(count_items(4, "pressure: ladder own weights", 8U), (3U * 640U) + 250U);
  EXPECT_EQ(count_items(4, "pressure: ladder member lists", 4U), (4U * 640U) + 250U);
  EXPECT_EQ(count_items(4, "pressure: ladder connection weights", 8U), (4U * 2400U) + 750U);
  // One or two size levels: the bound of 640 + 250 cells is under what the first layout reserved, so 2 * max_cells
  // holds. The member lists and the corrections hold max_cells more than the cells; the connections keep their bound,
  // which is above 2 * max_face_pieces.
  for (const std::uint32_t size_level_count : {1U, 2U}) {
    EXPECT_EQ(count_items(size_level_count, "pressure: ladder own weights", 8U), 2U * 640U);
    EXPECT_EQ(count_items(size_level_count, "pressure: ladder member lists", 4U), 3U * 640U);
    EXPECT_EQ(count_items(size_level_count, "pressure: ladder corrections", 8U), 3U * 640U);
    EXPECT_EQ(count_items(size_level_count, "pressure: ladder errors", 8U), 3U * 640U);
    EXPECT_EQ(count_items(size_level_count, "pressure: ladder connection weights", 8U), (2U * 2400U) + 750U);
  }
  // Three size levels: 2 * 640 + 250 = 1,530 is above 2 * 640.
  EXPECT_EQ(count_items(3, "pressure: ladder own weights", 8U), (2U * 640U) + 250U);
  EXPECT_EQ(count_items(16, "pressure: ladder own weights", 8U), (15U * 640U) + 250U);
}

TEST(BuildPressureMemoryEstimate, SizeLevelCountOutsideOneToTheMost_HasNoEntries) {
  BufferSizes none = BuildTenBlockSizes(false);
  none.size_level_count = 0;
  EXPECT_TRUE(BuildPressureMemoryEstimate(none, RunOn::kCpu).empty());
  EXPECT_EQ(ComputeBufferBytes(none, RunOn::kCpu), 0U);
  BufferSizes too_many = BuildTenBlockSizes(false);
  too_many.size_level_count = static_cast<std::uint32_t>(grid::kMaxSizeLevels) + 1U;
  EXPECT_TRUE(BuildPressureMemoryEstimate(too_many, RunOn::kCpu).empty());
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

// One expected entry of the ordered list: its name and its unrounded bytes at ten blocks.
struct ExpectedEntry {
  std::string_view name;
  std::uint64_t bytes;
};

// The expected entry named `name` of `bytes` unrounded bytes.
ExpectedEntry BuildExpectedEntry(std::string_view name, std::uint32_t bytes) {
  return {.name = name, .bytes = bytes};
}

// Checks the whole ordered list of `estimate` against `expected`, name by name and byte by byte.
void CheckOrderedEntries(const std::vector<MemoryEstimateEntry>& estimate, const std::vector<ExpectedEntry>& expected) {
  ASSERT_EQ(estimate.size(), expected.size());
  for (std::size_t index = 0; index < expected.size(); ++index) {
    EXPECT_EQ(estimate[index].name, expected[index].name) << "entry " << index;
    const std::vector<MemoryEstimateEntry> chosen = {estimate[index]};
    EXPECT_EQ(ComputeMemoryBytes(chosen, BuildTenBlockCounts()), expected[index].bytes) << expected[index].name;
  }
}

TEST(BuildPressureMemoryEstimate, EntryList_IsTheHandCountedListInOrder) {
  // Hand counts at 640 cells (10 blocks), 2,400 face pieces, 1,250 corners, 2 boundary materials, 3 free solids, on
  // the CPU (sum buffers 0 bytes, order buffers 4 * 2,400 + 8,192).
  const std::vector<ExpectedEntry> first_entries = {
      BuildExpectedEntry("pressure: corner distance to liquid", 1250U * 8U),
      BuildExpectedEntry("pressure: corner distance to solid", 1250U * 8U),
      BuildExpectedEntry("pressure: one-material corner distance", 2U * 1250U * 8U),
      BuildExpectedEntry("pressure: one-material centre distance", 2U * 640U * 8U),
      BuildExpectedEntry("pressure: one-material distances at curvature points", 2U * 640U * 160U),
      BuildExpectedEntry("pressure: one-material cell liquid moments", 2U * 640U * 32U),
      BuildExpectedEntry("pressure: cell geometry", 640U * 56U),
      BuildExpectedEntry("pressure: centre distance", 640U * 8U),
      BuildExpectedEntry("pressure: distances at curvature points", 640U * 160U),
      BuildExpectedEntry("pressure: cell liquid moments", 640U * 32U),
      BuildExpectedEntry("pressure: curvature cell destinations", 640U * 4U),
      BuildExpectedEntry("pressure: curvature cell order", 640U * 4U),
      BuildExpectedEntry("pressure: curvature group starts", 3U * 4U),
      BuildExpectedEntry("pressure: face piece geometry", 2400U * 48U),
  };
  const std::vector<ExpectedEntry> viscous_entries = {
      BuildExpectedEntry("pressure: cell eighths", 640U * 96U),
      BuildExpectedEntry("pressure: face piece centres", 2400U * 24U),
  };
  const std::vector<ExpectedEntry> later_entries = {
      BuildExpectedEntry("pressure: material boundaries", 2400U * 32U),
      BuildExpectedEntry("pressure: crossed piece destinations", 2400U * 4U),
      BuildExpectedEntry("pressure: crossed piece order", 2400U * 4U),
      BuildExpectedEntry("pressure: crossed group starts", 3U * 4U),
      BuildExpectedEntry("pressure: cell equations", 640U * 56U),
      BuildExpectedEntry("pressure: equation of cell", 640U * 4U),
      BuildExpectedEntry("pressure: first equation of block", 10U * 4U),
      BuildExpectedEntry("pressure: connections", 2400U * 80U),
      BuildExpectedEntry("pressure: connection offsets", 641U * 4U),
      BuildExpectedEntry("pressure: connection pairs", 2U * 2400U * 8U),
      BuildExpectedEntry("pressure: connection flags", 2400U * 4U),
      BuildExpectedEntry("pressure: equation blob destinations", 640U * 4U),
      BuildExpectedEntry("pressure: equation blob order", 640U * 4U),
      // 16 size levels: (15 * 640) + (25 * 10) cells, 640 more for the members, 16 * 2400 + 75 * 10 connections.
      BuildExpectedEntry("pressure: ladder own weights", 9850U * 8U),
      BuildExpectedEntry("pressure: ladder connection weights", 39150U * 8U),
      BuildExpectedEntry("pressure: ladder connection ends", 39150U * 8U),
      BuildExpectedEntry("pressure: ladder member lists", 10490U * 4U),
      BuildExpectedEntry("pressure: ladder coarse cell of cell", 10490U * 4U),
      BuildExpectedEntry("pressure: ladder blob ends", 640U * 16U),
      BuildExpectedEntry("pressure: ladder terminal cells", 640U * 4U),
      BuildExpectedEntry("pressure: ladder corrections", 10490U * 8U),
      BuildExpectedEntry("pressure: ladder errors", 10490U * 8U),
      BuildExpectedEntry("pressure: direct-solve factors", 32U * 640U * 8U),
      BuildExpectedEntry("pressure: solve vectors", 7U * 640U * 8U),
      BuildExpectedEntry("pressure: blob labels", 640U * 4U),
      BuildExpectedEntry("pressure: blobs", 640U * 32U),
      BuildExpectedEntry("pressure: block partials", 640U * 8U),
      BuildExpectedEntry("pressure: first partial of group", 641U * 4U),
      BuildExpectedEntry("pressure: group totals", 640U * 8U),
      BuildExpectedEntry("pressure: air pocket keys", 640U * 8U),
      BuildExpectedEntry("pressure: air pocket order", 640U * 8U),
      BuildExpectedEntry("pressure: air pocket fields", 8U * 72U),
      BuildExpectedEntry("pressure: air pocket old fields", 8U * 72U),
      BuildExpectedEntry("pressure: free solids: guided inverse mass", 3U * 288U),
      BuildExpectedEntry("pressure: free solids: push sums", 3U * 48U),
      BuildExpectedEntry("pressure: progress record", 64U),
      BuildExpectedEntry("pressure: sum buffers", 0U),
      BuildExpectedEntry("pressure: order buffers", (4U * 2400U) + 8192U),
  };
  std::vector<ExpectedEntry> without_viscous = first_entries;
  for (const ExpectedEntry& entry : later_entries) {
    without_viscous.push_back(entry);
  }
  std::vector<ExpectedEntry> with_viscous = first_entries;
  for (const ExpectedEntry& entry : viscous_entries) {
    with_viscous.push_back(entry);
  }
  for (const ExpectedEntry& entry : later_entries) {
    with_viscous.push_back(entry);
  }
  CheckOrderedEntries(BuildPressureMemoryEstimate(BuildTenBlockSizes(false), RunOn::kCpu), without_viscous);
  CheckOrderedEntries(BuildPressureMemoryEstimate(BuildTenBlockSizes(true), RunOn::kCpu), with_viscous);
}

TEST(BuildPressureMemoryEstimate, OnGpuEntries_CountedWithoutAGpu) {
  // The estimate reads constants only, so it holds the GPU's working buffers on a machine with no GPU.
  const std::vector<MemoryEstimateEntry> on_gpu = BuildPressureMemoryEstimate(BuildTenBlockSizes(false), RunOn::kGpu);
  const std::vector<MemoryEstimateEntry> on_cpu = BuildPressureMemoryEstimate(BuildTenBlockSizes(false), RunOn::kCpu);
  // The GPU half of the ladder has five entries, the solve two and the free solids nine that a CPU run does not.
  ASSERT_EQ(on_gpu.size(), on_cpu.size() + 16U);
  EXPECT_GT(FindEntry(on_gpu, "pressure: sum buffers").given_count, 0U);
  EXPECT_EQ(FindEntry(on_cpu, "pressure: sum buffers").given_count, 0U);
  EXPECT_NE(
      FindEntry(on_gpu, "pressure: order buffers").given_count,
      FindEntry(on_cpu, "pressure: order buffers").given_count
  );
  EXPECT_GT(ComputeBufferBytes(BuildTenBlockSizes(false), RunOn::kGpu), 0U);
}

// Checks that the entry `name` is in the estimate of the GPU once and in that of the CPU not at all.
void CheckEntryIsOnlyOnGpu(
    const std::vector<MemoryEstimateEntry>& on_gpu,
    const std::vector<MemoryEstimateEntry>& on_cpu,
    std::string_view name
) {
  EXPECT_EQ(FindEntryCount(on_gpu, name), 1U) << name;
  EXPECT_EQ(FindEntryCount(on_cpu, name), 0U) << name;
}

TEST(BuildPressureMemoryEstimate, LadderGpuEntries_AreInTheGpuEstimateOnly) {
  // At ten blocks and 16 size levels: 39,150 connection items, 9,850 cell items, 2,400 face pieces.
  const std::vector<MemoryEstimateEntry> on_gpu = BuildPressureMemoryEstimate(BuildTenBlockSizes(false), RunOn::kGpu);
  const std::vector<MemoryEstimateEntry> on_cpu = BuildPressureMemoryEstimate(BuildTenBlockSizes(false), RunOn::kCpu);
  EXPECT_EQ(ComputeEntryBytes(on_gpu, "pressure: ladder high end lists"), 39150U * 4U);
  EXPECT_EQ(ComputeEntryBytes(on_gpu, "pressure: ladder high end starts"), (9850U + kMaxLadderRungs) * 4U);
  EXPECT_EQ(ComputeEntryBytes(on_gpu, "pressure: ladder scan"), 2401U * 4U);
  EXPECT_EQ(ComputeEntryBytes(on_gpu, "pressure: ladder rung table"), kMaxLadderRungs * 28U);
  EXPECT_EQ(ComputeEntryBytes(on_gpu, "pressure: ladder launch state"), 64U);
  CheckEntryIsOnlyOnGpu(on_gpu, on_cpu, "pressure: ladder high end lists");
  CheckEntryIsOnlyOnGpu(on_gpu, on_cpu, "pressure: ladder high end starts");
  CheckEntryIsOnlyOnGpu(on_gpu, on_cpu, "pressure: ladder scan");
  CheckEntryIsOnlyOnGpu(on_gpu, on_cpu, "pressure: ladder rung table");
  CheckEntryIsOnlyOnGpu(on_gpu, on_cpu, "pressure: ladder launch state");
  EXPECT_EQ(ComputeEntryBytes(on_gpu, "pressure: solve scalars"), 64U);
  EXPECT_EQ(ComputeEntryBytes(on_gpu, "pressure: solve launch state"), 56U);
  CheckEntryIsOnlyOnGpu(on_gpu, on_cpu, "pressure: solve scalars");
  CheckEntryIsOnlyOnGpu(on_gpu, on_cpu, "pressure: solve launch state");
}

TEST(BuildPressureMemoryEstimate, FreeSolidEntries_FollowTheSolidAndPushLimits) {
  // At ten blocks, 3 free solids and 20 pushes: a push is 56 bytes, a push sum 48, the record 64.
  const std::vector<MemoryEstimateEntry> on_gpu = BuildPressureMemoryEstimate(BuildTenBlockSizes(false), RunOn::kGpu);
  EXPECT_EQ(ComputeEntryBytes(on_gpu, "pressure: free solids: pushes"), 20U * 56U);
  EXPECT_EQ(ComputeEntryBytes(on_gpu, "pressure: free solids: push starts"), 641U * 4U);
  EXPECT_EQ(ComputeEntryBytes(on_gpu, "pressure: free solids: push order"), 20U * 4U);
  EXPECT_EQ(ComputeEntryBytes(on_gpu, "pressure: free solids: group first push"), 21U * 4U);
  EXPECT_EQ(ComputeEntryBytes(on_gpu, "pressure: free solids: first group"), 4U * 4U);
  EXPECT_EQ(ComputeEntryBytes(on_gpu, "pressure: free solids: group partials"), 6U * 20U * 8U);
  EXPECT_EQ(ComputeEntryBytes(on_gpu, "pressure: free solids: velocity changes"), 3U * 48U);
  EXPECT_EQ(ComputeEntryBytes(on_gpu, "pressure: free solids: motion before pressure"), 6U * 3U * 8U);
  EXPECT_EQ(ComputeEntryBytes(on_gpu, "pressure: free solids: term record"), 64U);
}

TEST(BuildPressureMemoryEstimate, FreeSolidEntries_AreInTheGpuEstimateOnly) {
  const std::vector<MemoryEstimateEntry> on_gpu = BuildPressureMemoryEstimate(BuildTenBlockSizes(false), RunOn::kGpu);
  const std::vector<MemoryEstimateEntry> on_cpu = BuildPressureMemoryEstimate(BuildTenBlockSizes(false), RunOn::kCpu);
  for (const std::string_view name : {
           "pressure: free solids: pushes",
           "pressure: free solids: push starts",
           "pressure: free solids: push order",
           "pressure: free solids: group first push",
           "pressure: free solids: first group",
           "pressure: free solids: group partials",
           "pressure: free solids: velocity changes",
           "pressure: free solids: motion before pressure",
           "pressure: free solids: term record",
       }) {
    CheckEntryIsOnlyOnGpu(on_gpu, on_cpu, name);
  }
}

TEST(BuildPressureMemoryEstimate, LargerPushLimit_GrowsThePushArraysAndNothingElseOfTheSolids) {
  BufferSizes more_pushes = BuildTenBlockSizes(false);
  more_pushes.max_free_solid_pushes = 30;
  const std::vector<MemoryEstimateEntry> on_gpu = BuildPressureMemoryEstimate(more_pushes, RunOn::kGpu);
  EXPECT_EQ(ComputeEntryBytes(on_gpu, "pressure: free solids: pushes"), 30U * 56U);
  EXPECT_EQ(ComputeEntryBytes(on_gpu, "pressure: free solids: group partials"), 6U * 30U * 8U);
  EXPECT_EQ(ComputeEntryBytes(on_gpu, "pressure: free solids: velocity changes"), 3U * 48U);
  EXPECT_EQ(ComputeEntryBytes(on_gpu, "pressure: free solids: motion before pressure"), 6U * 3U * 8U);
}

TEST(BuildPressureMemoryEstimate, MaterialVelocityScratch_HoldsOneDoublePerFaceOnTheGpuOnly) {
  BufferSizes sizes = BuildTenBlockSizes(false);
  sizes.max_blocking_material_faces = 100;
  const std::vector<MemoryEstimateEntry> on_gpu = BuildPressureMemoryEstimate(sizes, RunOn::kGpu);
  const std::vector<MemoryEstimateEntry> on_cpu = BuildPressureMemoryEstimate(sizes, RunOn::kCpu);
  EXPECT_EQ(ComputeEntryBytes(on_gpu, "pressure: blocking material velocity scratch"), 100U * 8U);
  CheckEntryIsOnlyOnGpu(on_gpu, on_cpu, "pressure: blocking material velocity scratch");
  sizes.max_blocking_material_faces = 0;
  EXPECT_EQ(
      FindEntryCount(BuildPressureMemoryEstimate(sizes, RunOn::kGpu), "pressure: blocking material velocity scratch"),
      0U
  );
}

TEST(BuildPressureMemoryEstimate, LoadedBlockLimit_IsNotReadYet) {
  const BufferSizes plain = BuildTenBlockSizes(false);
  BufferSizes later = plain;
  later.max_loaded_blocks = 4;
  EXPECT_EQ(
      BuildPressureMemoryEstimate(later, RunOn::kCpu).size(),
      BuildPressureMemoryEstimate(plain, RunOn::kCpu).size()
  );
  EXPECT_EQ(ComputeBufferBytes(later, RunOn::kCpu), ComputeBufferBytes(plain, RunOn::kCpu));
}

TEST(ComputeBufferBytes, CouplingEntries) {
  // 10 blocks (2,400 face places), 100 blocking-material faces and 4 sealed gas blobs. Hand counts, unrounded, as
  // design 05's memory table names the parts: each face holds sizeof(BlockingMaterialFace) 40 + 16 (g and velocity per
  // pressure) + 2 x 12 (per-equation material lists: equation index 4 and flow 8 for each end) + 16 (ladder pairs: two
  // ends of 4 and a weight of 8) = 96 bytes. Each blob holds sizeof(SealedGasBlob) 56 + 24 (D, r, blob sum) = 80
  // bytes. The blob of each connection is 4 bytes per face place.
  BufferSizes sizes = BuildTenBlockSizes(false);
  sizes.max_blocking_material_faces = 100;
  sizes.max_sealed_gas_blobs = 4;
  const std::vector<MemoryEstimateEntry> estimate = BuildPressureMemoryEstimate(sizes, RunOn::kCpu);
  EXPECT_EQ(ComputeEntryBytes(estimate, "pressure: blocking material faces"), 100U * 40U);
  EXPECT_EQ(ComputeEntryBytes(estimate, "pressure: blocking material face coefficients"), 100U * 16U);
  EXPECT_EQ(ComputeEntryBytes(estimate, "pressure: blocking material list end equations"), 2U * 100U * 4U);
  EXPECT_EQ(ComputeEntryBytes(estimate, "pressure: blocking material list end flows"), 2U * 100U * 8U);
  EXPECT_EQ(ComputeEntryBytes(estimate, "pressure: blocking material ladder pair ends"), 2U * 100U * 4U);
  EXPECT_EQ(ComputeEntryBytes(estimate, "pressure: blocking material ladder pair weights"), 100U * 8U);
  EXPECT_EQ(ComputeEntryBytes(estimate, "pressure: sealed gas blobs"), 4U * 56U);
  EXPECT_EQ(ComputeEntryBytes(estimate, "pressure: sealed gas divisors"), 4U * 8U);
  EXPECT_EQ(ComputeEntryBytes(estimate, "pressure: sealed gas right sides"), 4U * 8U);
  EXPECT_EQ(ComputeEntryBytes(estimate, "pressure: sealed gas blob sums"), 4U * 8U);
  EXPECT_EQ(ComputeEntryBytes(estimate, "pressure: blob of connection"), 2400U * 4U);

  // Together the new entries add 100 * 96 + 4 * 80 + 2,400 * 4 = 9,600 + 320 + 9,600 bytes unrounded.
  const std::vector<MemoryEstimateEntry> plain_estimate =
      BuildPressureMemoryEstimate(BuildTenBlockSizes(false), RunOn::kCpu);
  const MemoryCounts counts = BuildTenBlockCounts();
  EXPECT_EQ(
      ComputeMemoryBytes(estimate, counts) - ComputeMemoryBytes(plain_estimate, counts),
      (100U * 96U) + (4U * 80U) + (2400U * 4U)
  );
  EXPECT_GT(ComputeBufferBytes(sizes, RunOn::kCpu), ComputeBufferBytes(BuildTenBlockSizes(false), RunOn::kCpu));
}

// The bytes of the ten-block estimate before the coupling entries existed, pinned as literals, so that a change in the
// shared lines fails here. They were 2,119,936 and 2,336,256 when the entries were added, and grew by 76,800 bytes at
// each processor when the curvature records took their centre value (160 bytes, 8 more for each of 3 x 640 record
// places) and the cell liquid moments (32 bytes for each of 3 x 640 cell places) came in, and by 5,120 bytes more when
// the cell geometry took its smoothed centre shift (8 bytes for each of 640 cell places), and on the GPU by 256 bytes
// more when the copy of the free solids' motion before pressure came in (6 x 3 doubles, rounded up).
constexpr std::uint64_t kBaseCpuBufferBytes = 2201856;
constexpr std::uint64_t kBaseGpuBufferBytes = 2418432;

// Checks that sizes with both coupling limits 0 give the base estimate: the same entries, none of the coupling
// entries, and the bytes the estimate had before they existed.
void CheckZeroCouplingIsTheBaseEstimate(RunOn run_on, std::uint64_t base_bytes) {
  BufferSizes zero = BuildTenBlockSizes(false);
  zero.max_blocking_material_faces = 0;
  zero.max_sealed_gas_blobs = 0;
  const std::vector<MemoryEstimateEntry> zero_estimate = BuildPressureMemoryEstimate(zero, run_on);
  EXPECT_EQ(FindEntryCount(zero_estimate, "pressure: blocking material faces"), 0U);
  EXPECT_EQ(FindEntryCount(zero_estimate, "pressure: sealed gas blobs"), 0U);
  EXPECT_EQ(FindEntryCount(zero_estimate, "pressure: blob of connection"), 0U);
  EXPECT_EQ(ComputeBufferBytes(zero, run_on), base_bytes);
}

TEST(ComputeBufferBytes, CouplingSizesZero_SameBytes) {
  CheckZeroCouplingIsTheBaseEstimate(RunOn::kCpu, kBaseCpuBufferBytes);
  CheckZeroCouplingIsTheBaseEstimate(RunOn::kGpu, kBaseGpuBufferBytes);
}

TEST(BuildPressureMemoryEstimate, OrderBuffers_CountTheLargerOfTwoLimits) {
  BufferSizes sizes = BuildTenBlockSizes(false);
  sizes.max_blocking_material_faces = 5000;
  const std::vector<MemoryEstimateEntry> on_cpu = BuildPressureMemoryEstimate(sizes, RunOn::kCpu);
  EXPECT_EQ(FindEntry(on_cpu, "pressure: order buffers").given_count, (4U * 5000U) + 8192U);
  sizes.max_blocking_material_faces = 100;
  const std::vector<MemoryEstimateEntry> few = BuildPressureMemoryEstimate(sizes, RunOn::kCpu);
  EXPECT_EQ(FindEntry(few, "pressure: order buffers").given_count, (4U * 2400U) + 8192U);
}

// The scan of the GPU ladder holds one word for each blocking-material face (the flags of the material-only pairs) and
// one more, so it is sized by the larger of the face places and the faces, as the order buffers are.
TEST(BuildPressureMemoryEstimate, LadderScanOnGpu_HoldsTheLargerOfFacePlacesAndMaterialFacesPlusOne) {
  BufferSizes sizes = BuildTenBlockSizes(false);
  sizes.max_blocking_material_faces = 5000;
  const std::vector<MemoryEstimateEntry> many_faces = BuildPressureMemoryEstimate(sizes, RunOn::kGpu);
  EXPECT_EQ(FindEntry(many_faces, "pressure: ladder scan").given_count, 5001U);
  sizes.max_blocking_material_faces = 100;
  const std::vector<MemoryEstimateEntry> few_faces = BuildPressureMemoryEstimate(sizes, RunOn::kGpu);
  EXPECT_EQ(FindEntry(few_faces, "pressure: ladder scan").given_count, 2401U);
}

TEST(BuildPressureStackEstimate, OnCpu_CountsNothing) {
  const std::expected<MemoryEstimateEntry, PressureFailure> entry = BuildPressureStackEstimate(RunOn::kCpu);
  ASSERT_TRUE(entry.has_value());
  EXPECT_EQ(entry->name, "pressure: GPU stack of the pressure functions");
  EXPECT_EQ(entry->counted_per, CountedPer::kGivenCount);
  EXPECT_EQ(entry->where, MemoryWhere::kDriverStack);
  EXPECT_EQ(entry->kept_for, KeptFor::kWholeRun);
  EXPECT_EQ(entry->given_count, 0U);
  EXPECT_EQ(entry->bytes_each, 0U);
  EXPECT_EQ(ComputeMemoryBytes(std::vector<MemoryEstimateEntry>{*entry}, BuildTenBlockCounts()), 0U);
}

}  // namespace
}  // namespace fluidity::pressure
