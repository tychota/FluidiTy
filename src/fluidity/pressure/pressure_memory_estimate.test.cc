#include "fluidity/pressure/pressure_memory_estimate.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <string_view>
#include <vector>

#include "fluidity/base/memory_count.h"
#include "fluidity/base/ordered_sums.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/stable_order.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/pressure/air_pockets_gpu.h"
#include "fluidity/pressure/carried_pressure_gpu.h"
#include "fluidity/pressure/distance_to_surface_gpu.h"
#include "fluidity/pressure/liquid_surface_gpu.h"
#include "fluidity/pressure/material_boundary_gpu.h"
#include "fluidity/pressure/open_sea_relaxation_gpu.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_equations_gpu.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_ladder_gpu.h"
#include "fluidity/pressure/pressure_ladder_steps.h"
#include "fluidity/pressure/pressure_solve_gpu.h"
#include "fluidity/pressure/pressure_stack_gpu.h"
#include "fluidity/pressure/solve_batches.h"
#include "fluidity/pressure/solve_batches_gpu.h"
#include "fluidity/pressure/solve_pieces_gpu.h"
#include "fluidity/pressure/volume_correction_gpu.h"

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

TEST(BuildPressureMemoryEstimate, LoadedBlockLimit_GivesTheBatchedLayout) {
  const BufferSizes plain = BuildTenBlockSizes(false);
  BufferSizes batched = plain;
  batched.max_loaded_blocks = 4;
  const std::vector<MemoryEstimateEntry> one_piece = BuildPressureMemoryEstimate(plain, RunOn::kCpu);
  const std::vector<MemoryEstimateEntry> in_pieces = BuildPressureMemoryEstimate(batched, RunOn::kCpu);
  EXPECT_GT(in_pieces.size(), one_piece.size());
  EXPECT_NE(ComputeBufferBytes(batched, RunOn::kCpu), ComputeBufferBytes(plain, RunOn::kCpu));

  // The streamed entries are in CPU memory at the limits, the pass-1 entries stay in the run's memory.
  EXPECT_EQ(FindEntry(in_pieces, "pressure: cell equations").where, MemoryWhere::kCpu);
  EXPECT_EQ(FindEntry(in_pieces, "pressure: cell geometry").where, MemoryWhere::kRunOn);
  const MemoryCounts counts = BuildTenBlockCounts();
  EXPECT_EQ(
      ComputeBufferBytes(batched, RunOn::kCpu),
      ComputeRunMemoryBytes(in_pieces, counts, MemoryWhere::kRunOn)
          + ComputeRunMemoryBytes(in_pieces, counts, MemoryWhere::kCpu)
  );
}

// 64 cell blocks: 4,096 cells, 15,360 face pieces, 8,000 corners, a loaded piece of 16.
BufferSizes BuildBatchedSizes() {
  BufferSizes sizes = BuildTenBlockSizes(true);
  sizes.max_cells = 4096;
  sizes.max_face_pieces = 15360;
  sizes.max_corners = 8000;
  sizes.max_blocking_material_faces = 100;
  sizes.max_sealed_gas_blobs = 4;
  sizes.max_loaded_blocks = 16;
  return sizes;
}

MemoryCounts BuildSixtyFourBlockCounts() {
  return {.cell_blocks = 64, .cell_places = 4096, .face_places = 15360, .corner_places = 8000, .particles = 0};
}

// The bytes of `entries` in the memory `where` names at 64 blocks, rounded as a run memory rounds them.
std::uint64_t ComputeBytesIn(std::span<const MemoryEstimateEntry> entries, MemoryWhere where) {
  return ComputeRunMemoryBytes(entries, BuildSixtyFourBlockCounts(), where);
}

// Checks that `twin` is the loaded piece's entry of `limit_entry`: the same buffer at the places of 16 blocks, in the
// run's memory.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
void CheckIsLoadedTwin(const MemoryEstimateEntry& limit_entry, const MemoryEstimateEntry& twin) {
  std::uint64_t places_in_block = 64;
  if (limit_entry.counted_per == CountedPer::kFacePlace) {
    places_in_block = 240;
  } else if (limit_entry.counted_per == CountedPer::kCornerPlace) {
    places_in_block = 125;
  }
  EXPECT_EQ(twin.name, limit_entry.name);
  EXPECT_EQ(twin.where, MemoryWhere::kRunOn) << twin.name;
  EXPECT_EQ(twin.counted_per, CountedPer::kGivenCount) << twin.name;
  std::uint64_t expected_count = 16U * places_in_block;
  if (limit_entry.name == "pressure: connection offsets") {
    expected_count = (std::uint64_t{16} * 64) + 1;
  } else if (limit_entry.name == "pressure: connection pairs") {
    expected_count = std::uint64_t{2} * 16 * 240;
  }
  EXPECT_EQ(twin.given_count, expected_count) << twin.name;
  EXPECT_EQ(twin.bytes_each, limit_entry.bytes_each) << twin.name;
  EXPECT_EQ(twin.copies, limit_entry.copies) << twin.name;
  EXPECT_EQ(twin.kept_for, KeptFor::kOneStepTry) << twin.name;
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ComputeBufferBytes, BatchedLayout_EntriesSplitByWhere) {
  const BufferSizes batched = BuildBatchedSizes();
  BufferSizes one_piece = batched;
  one_piece.max_loaded_blocks = 0;
  const std::vector<MemoryEstimateEntry> whole = BuildPressureMemoryEstimate(one_piece, RunOn::kCpu);
  const std::vector<MemoryEstimateEntry> split = BuildPressureMemoryEstimate(batched, RunOn::kCpu);
  ASSERT_GT(split.size(), whole.size());

  // The two entries of the batched labels follow the one-piece entries, in CPU memory: the final labels, one 32-bit
  // label for each cell place of the limits, and the joins of one loaded batch, one 8-byte join (two 32-bit labels) for
  // each of the 16 * 64 cell places of the loaded piece. The twins of the streamed entries come after them.
  constexpr std::size_t kLabelEntryCount = 2;
  ASSERT_GE(split.size(), whole.size() + kLabelEntryCount);
  const MemoryEstimateEntry& final_labels = split[whole.size()];
  EXPECT_EQ(final_labels.name, "pressure: final labels");
  EXPECT_EQ(final_labels.where, MemoryWhere::kCpu);
  EXPECT_EQ(final_labels.counted_per, CountedPer::kCellPlace);
  EXPECT_EQ(final_labels.bytes_each, 4U);
  EXPECT_EQ(final_labels.copies, 1U);
  EXPECT_EQ(final_labels.kept_for, KeptFor::kOneStepTry);
  const MemoryEstimateEntry& label_joins = split[whole.size() + 1];
  EXPECT_EQ(label_joins.name, "pressure: label joins");
  EXPECT_EQ(label_joins.where, MemoryWhere::kCpu);
  EXPECT_EQ(label_joins.counted_per, CountedPer::kGivenCount);
  EXPECT_EQ(label_joins.given_count, 16U * 64U);
  EXPECT_EQ(label_joins.bytes_each, 8U);
  EXPECT_EQ(label_joins.copies, 1U);
  EXPECT_EQ(label_joins.kept_for, KeptFor::kOneStepTry);
  EXPECT_EQ(ComputeBytesIn(std::vector<MemoryEstimateEntry>{final_labels}, MemoryWhere::kCpu), 4U * 4096U);
  EXPECT_EQ(ComputeBytesIn(std::vector<MemoryEstimateEntry>{label_joins}, MemoryWhere::kCpu), 8U * 16U * 64U);
  EXPECT_EQ(FindEntryCount(whole, "pressure: final labels"), 0U);
  EXPECT_EQ(FindEntryCount(whole, "pressure: label joins"), 0U);

  // The first entries are the one-piece entries in the one-piece order. Those in CPU memory have the one-piece bytes
  // exactly; the others stay in the run's memory, with the same bytes unless they are the direct-solve factors (4
  // doubles per cell place) or the order buffers (the largest of 16 * 240, 4,096 and 100 items).
  std::vector<MemoryEstimateEntry> twins;
  std::uint64_t kept_bytes = 0;
  std::uint64_t cpu_bytes = 0;
  for (std::size_t index = 0; index < whole.size(); ++index) {
    const std::vector<MemoryEstimateEntry> limit_entry = {split[index]};
    const std::vector<MemoryEstimateEntry> one_piece_entry = {whole[index]};
    ASSERT_EQ(split[index].name, whole[index].name);
    if (split[index].where == MemoryWhere::kCpu) {
      EXPECT_EQ(ComputeBytesIn(limit_entry, MemoryWhere::kCpu), ComputeBytesIn(one_piece_entry, MemoryWhere::kRunOn))
          << split[index].name;
      cpu_bytes += ComputeBytesIn(limit_entry, MemoryWhere::kCpu);
      twins.push_back(split[whole.size() + kLabelEntryCount + twins.size()]);
      CheckIsLoadedTwin(split[index], twins.back());
    } else {
      EXPECT_EQ(split[index].where, MemoryWhere::kRunOn) << split[index].name;
      kept_bytes += ComputeBytesIn(limit_entry, MemoryWhere::kRunOn);
      const bool differs =
          split[index].name == "pressure: direct-solve factors" || split[index].name == "pressure: order buffers";
      if (!differs) {
        EXPECT_EQ(
            ComputeBytesIn(limit_entry, MemoryWhere::kRunOn),
            ComputeBytesIn(one_piece_entry, MemoryWhere::kRunOn)
        ) << split[index].name;
      }
    }
  }
  ASSERT_GT(twins.size(), 0U);
  EXPECT_EQ(FindEntry(split, "pressure: direct-solve factors").given_count, 4U * 4096U);
  EXPECT_EQ(FindEntry(whole, "pressure: direct-solve factors").given_count, 32U * 4096U);
  EXPECT_EQ(FindEntry(split, "pressure: order buffers").given_count, (4U * 4096U) + 8192U);

  // Which entries are streamed: every one counted per place that is not a pass-1 array or kept whole state, and the
  // connection offsets and pairs, whose twins are counted by the one-piece formulas at the loaded piece's blocks.
  for (const std::string_view name : {
           "pressure: cell equations",
           "pressure: equation of cell",
           "pressure: connections",
           "pressure: solve vectors",
           "pressure: air pocket keys",
           "pressure: blob of connection",
           "pressure: material boundaries",
           "pressure: cell liquid moments",
           "pressure: blob labels",
           "pressure: connection offsets",
           "pressure: connection pairs",
       }) {
    EXPECT_EQ(FindEntry(split, name).where, MemoryWhere::kCpu) << name;
  }
  for (const std::string_view name : {
           "pressure: corner distance to liquid",
           "pressure: cell geometry",
           "pressure: face piece geometry",
           "pressure: cell eighths",
           "pressure: face piece centres",
           "pressure: distances at curvature points",
           "pressure: ladder own weights",
           "pressure: ladder blob ends",
           "pressure: direct-solve factors",
           "pressure: blobs",
           "pressure: block partials",
           "pressure: group totals",
           "pressure: first equation of block",
           "pressure: air pocket fields",
           "pressure: blocking material faces",
           "pressure: sealed gas blobs",
           "pressure: progress record",
           "pressure: sum buffers",
           "pressure: order buffers",
       }) {
    EXPECT_EQ(FindEntry(split, name).where, MemoryWhere::kRunOn) << name;
  }

  // The rest after the twins are the solve batches' entries, relabelled for the buffers' lifetime; the bytes agree.
  const std::size_t batches_first = whole.size() + kLabelEntryCount + twins.size();
  const std::vector<MemoryEstimateEntry> batches_estimate = BuildSolveBatchesMemoryEstimate(RunOn::kCpu, 64, 16);
  ASSERT_EQ(split.size() - batches_first, batches_estimate.size());
  for (std::size_t index = 0; index < batches_estimate.size(); ++index) {
    const MemoryEstimateEntry& entry = split[batches_first + index];
    EXPECT_EQ(entry.name, batches_estimate[index].name);
    EXPECT_EQ(entry.where, batches_estimate[index].where) << entry.name;
    EXPECT_EQ(entry.given_count, batches_estimate[index].given_count) << entry.name;
    EXPECT_EQ(entry.kept_for, KeptFor::kOneStepTry) << entry.name;
  }
  const std::span<const MemoryEstimateEntry> split_span(split);
  const std::uint64_t loaded_bytes =
      ComputeBytesIn(split_span.subspan(whole.size() + kLabelEntryCount, twins.size()), MemoryWhere::kRunOn);
  EXPECT_EQ(
      ComputeBytesIn(split, MemoryWhere::kRunOn),
      kept_bytes + loaded_bytes + ComputeBytesIn(batches_estimate, MemoryWhere::kRunOn)
  );
  EXPECT_EQ(
      ComputeBytesIn(split, MemoryWhere::kCpu),
      cpu_bytes + ComputeBytesIn(split_span.subspan(whole.size(), kLabelEntryCount), MemoryWhere::kCpu)
          + ComputeBytesIn(batches_estimate, MemoryWhere::kCpu)
  );
  EXPECT_EQ(
      ComputeBufferBytes(batched, RunOn::kCpu),
      ComputeBytesIn(split, MemoryWhere::kRunOn) + ComputeBytesIn(split, MemoryWhere::kCpu)
  );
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

// The stack the GPU functions of every pressure file may use, as ptxas sized it in the CUDA container for sm_86, sm_89
// and sm_120 (task-82-ptxas.txt: the largest frame of the functions of each file, and the cumulative stack the compiler
// prints, which is the same number). The stack reserved for every resident thread is the largest of them, so no launch
// of any pressure GPU function needs the driver to grow it.
struct MeasuredFileFrame {
  std::string_view file;
  std::uint64_t constant_bytes;
  std::uint64_t measured_bytes;
};

TEST(PressureStack, EntryIsAtLeastTheFrameOfEveryGpuFile) {
  const std::vector<MeasuredFileFrame> frames = {
      {.file = "carried_pressure_gpu", .constant_bytes = kCarriedPressureStackBytes, .measured_bytes = 200},
      {.file = "volume_correction_gpu", .constant_bytes = kVolumeCorrectionStackBytes, .measured_bytes = 512},
      {.file = "pressure_ladder_gpu", .constant_bytes = kLadderStackBytes, .measured_bytes = 1024},
      {.file = "open_sea_relaxation_gpu", .constant_bytes = kOpenSeaRelaxationStackBytes, .measured_bytes = 40},
      {.file = "distance_to_surface_gpu", .constant_bytes = kDistanceToSurfaceStackBytes, .measured_bytes = 2224},
      {.file = "liquid_surface_gpu", .constant_bytes = kLiquidSurfaceStackBytes, .measured_bytes = 2960},
      {.file = "material_boundary_gpu", .constant_bytes = kMaterialBoundaryStackBytes, .measured_bytes = 256},
      {.file = "pressure_equations_gpu", .constant_bytes = kEquationStackBytes, .measured_bytes = 624},
      {.file = "air_pockets_gpu", .constant_bytes = kAirPocketStackBytes, .measured_bytes = 512},
      {.file = "solve_pieces_gpu", .constant_bytes = kSolveStackBytes, .measured_bytes = 512},
      {.file = "pressure_solve_gpu", .constant_bytes = kPressureSolveStackBytes, .measured_bytes = 512},
      {.file = "solve_batches_gpu", .constant_bytes = kSolveBatchesStackBytes, .measured_bytes = 0},
  };
  std::uint64_t largest_measured_bytes = 0;
  for (const MeasuredFileFrame& frame : frames) {
    EXPECT_GE(frame.constant_bytes, frame.measured_bytes) << frame.file;
    EXPECT_GE(kPressureStackBytes, frame.constant_bytes) << frame.file;
    EXPECT_GE(kPressureStackBytes, frame.measured_bytes) << frame.file;
    largest_measured_bytes = std::max(largest_measured_bytes, frame.measured_bytes);
  }
  EXPECT_EQ(kPressureStackBytes, largest_measured_bytes);
}

}  // namespace
}  // namespace fluidity::pressure
