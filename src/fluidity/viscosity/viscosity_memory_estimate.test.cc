#include "fluidity/viscosity/viscosity_memory_estimate.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

#include "fluidity/base/memory_count.h"
#include "fluidity/base/ordered_sums.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/stable_order.h"
#include "fluidity/viscosity/viscosity_buffers.h"

namespace fluidity::viscosity {
namespace {

// 10 cell blocks: 640 cells, 2,400 faces.
ViscosityBufferSettings BuildTenBlockSettings(RunOn run_on) {
  return {
      .run_on = run_on,
      .max_face_count = 2400,
      .max_cell_count = 640,
      .max_rate_point_count = 100,
      .max_coefficient_count = 300,
      .max_loaded_blocks = 0,
      .max_sealed_gas_blobs = 2,
      .max_material_faces = 3,
      .max_free_solids = 2,
      .max_solids = 4,
  };
}

// One line of the estimate as the design's table gives it for the ten-block settings.
struct ExpectedEntry {
  std::string_view name;
  std::uint64_t given_count;
  std::uint32_t bytes_each;
  std::uint32_t copies;
  MemoryWhere where;
};

constexpr MemoryWhere kInRunMemory = MemoryWhere::kRunOn;

ExpectedEntry BuildExpectedEntry(
    std::string_view name,
    std::uint64_t given_count,
    std::uint32_t bytes_each,
    std::uint32_t copies,
    MemoryWhere where
) {
  return {.name = name, .given_count = given_count, .bytes_each = bytes_each, .copies = copies, .where = where};
}

// The 21 entries that come before the sum buffers: one for each array or group of identical arrays.
std::vector<ExpectedEntry> BuildExpectedEntries() {
  return {
      BuildExpectedEntry("viscosity: cell viscosity", 640, 8, 1, kInRunMemory),
      BuildExpectedEntry("viscosity: cell vectors", 640, 8, 3, kInRunMemory),
      BuildExpectedEntry("viscosity: kept directions", 640, 8, 32, kInRunMemory),
      BuildExpectedEntry("viscosity: kept responses", 640, 8, 32, kInRunMemory),
      BuildExpectedEntry("viscosity: rate points", 100, 40, 1, kInRunMemory),
      BuildExpectedEntry("viscosity: coefficients", 300, 16, 1, kInRunMemory),
      BuildExpectedEntry("viscosity: point uses", 300, 16, 1, kInRunMemory),
      BuildExpectedEntry("viscosity: first use of face", 2401, 4, 1, kInRunMemory),
      BuildExpectedEntry("viscosity: rate point rates", 100, 8, 1, kInRunMemory),
      BuildExpectedEntry("viscosity: face inertia", 2400, 8, 1, kInRunMemory),
      BuildExpectedEntry("viscosity: face vectors", 2400, 8, 8, kInRunMemory),
      BuildExpectedEntry("viscosity: sealed gas blob vectors", 140, 8, 1, kInRunMemory),
      BuildExpectedEntry("viscosity: material face vectors", 36, 8, 1, kInRunMemory),
      BuildExpectedEntry("viscosity: material face words", 3, 16, 1, kInRunMemory),
      BuildExpectedEntry("viscosity: free solid vectors", 144, 8, 1, kInRunMemory),
      BuildExpectedEntry("viscosity: free solid blocks and factors", 72, 8, 2, kInRunMemory),
      BuildExpectedEntry("viscosity: solid index of rate points", 100, 4, 1, kInRunMemory),
      BuildExpectedEntry("viscosity: solid point coefficients", 600, 8, 1, kInRunMemory),
      BuildExpectedEntry("viscosity: solid viscous push partials", 240, 8, 1, kInRunMemory),
      BuildExpectedEntry("viscosity: viscous push on solids", 24, 8, 1, kInRunMemory),
      BuildExpectedEntry("viscosity: viscous push on solids, CPU copy", 24, 8, 1, MemoryWhere::kCpu),
  };
}

// The size of an entry: its items, bytes each and copies.
void CheckEntrySize(const MemoryEstimateEntry& entry, const ExpectedEntry& expected) {
  EXPECT_EQ(entry.given_count, expected.given_count) << expected.name;
  EXPECT_EQ(entry.bytes_each, expected.bytes_each) << expected.name;
  EXPECT_EQ(entry.copies, expected.copies) << expected.name;
}

void CheckEntryIs(const MemoryEstimateEntry& entry, const ExpectedEntry& expected) {
  EXPECT_EQ(entry.name, expected.name);
  EXPECT_EQ(entry.counted_per, CountedPer::kGivenCount) << expected.name;
  CheckEntrySize(entry, expected);
  EXPECT_EQ(entry.where, expected.where) << expected.name;
  EXPECT_EQ(entry.kept_for, KeptFor::kOneStepTry) << expected.name;
}

const MemoryEstimateEntry* FindEntry(const std::vector<MemoryEstimateEntry>& estimate, std::string_view name) {
  for (const MemoryEstimateEntry& entry : estimate) {
    if (entry.name == name) {
      return &entry;
    }
  }
  return nullptr;
}

TEST(BuildViscosityMemoryEstimate, OneEntryPerArray_OnTheCpu) {
  const std::vector<MemoryEstimateEntry> estimate = BuildViscosityMemoryEstimate(BuildTenBlockSettings(RunOn::kCpu));
  const std::vector<ExpectedEntry> expected = BuildExpectedEntries();
  // The 21 above, then the sum buffers and the order buffers; a CPU run has no status record.
  ASSERT_EQ(estimate.size(), expected.size() + 2);
  for (std::size_t index = 0; index < expected.size(); ++index) {
    CheckEntryIs(estimate[index], expected[index]);
  }
  // The CPU holds no sum working array; the order buffers hold 4 bytes an item and 8,192 bytes of digit counts, for
  // the 2,400 faces, more than the 300 coefficients.
  CheckEntryIs(estimate[expected.size()], BuildExpectedEntry("viscosity: sum buffers", 0, 1, 1, kInRunMemory));
  CheckEntryIs(
      estimate[expected.size() + 1],
      BuildExpectedEntry("viscosity: order buffers", 4 * 2400 + 8192, 1, 1, kInRunMemory)
  );
  EXPECT_EQ(FindEntry(estimate, "viscosity: status record"), nullptr);
}

TEST(BuildViscosityMemoryEstimate, OneEntryPerArray_OnTheGpu) {
  const std::vector<MemoryEstimateEntry> estimate = BuildViscosityMemoryEstimate(BuildTenBlockSettings(RunOn::kGpu));
  const std::vector<ExpectedEntry> expected = BuildExpectedEntries();
  ASSERT_EQ(estimate.size(), expected.size() + 3);
  for (std::size_t index = 0; index < expected.size(); ++index) {
    CheckEntryIs(estimate[index], expected[index]);
  }
  CheckEntryIs(estimate[expected.size()], BuildExpectedEntry("viscosity: status record", 1, 40, 1, kInRunMemory));
  const SumBuffersSize sum_size = ComputeSumBuffersSize(RunOn::kGpu);
  const OrderBuffersSize order_size = ComputeOrderBuffersSize(RunOn::kGpu);
  CheckEntryIs(
      estimate[expected.size() + 1],
      BuildExpectedEntry(
          "viscosity: sum buffers",
          sum_size.bytes_per_item * 10ULL + sum_size.fixed_bytes,
          1,
          1,
          kInRunMemory
      )
  );
  CheckEntryIs(
      estimate[expected.size() + 2],
      BuildExpectedEntry(
          "viscosity: order buffers",
          order_size.bytes_per_item * 2400ULL + order_size.fixed_bytes,
          1,
          1,
          kInRunMemory
      )
  );
  // This list has no entry for the GPU stack of the viscosity functions.
  for (const MemoryEstimateEntry& entry : estimate) {
    EXPECT_NE(entry.where, MemoryWhere::kDriverStack) << entry.name;
  }
}

TEST(BuildViscosityMemoryEstimate, FaceInertiaIsSizedPerFace_NotPerCell) {
  ViscosityBufferSettings settings = BuildTenBlockSettings(RunOn::kCpu);
  const std::vector<MemoryEstimateEntry> ten_blocks = BuildViscosityMemoryEstimate(settings);
  const MemoryEstimateEntry* const inertia = FindEntry(ten_blocks, "viscosity: face inertia");
  ASSERT_NE(inertia, nullptr);
  EXPECT_EQ(inertia->given_count, 2400U);
  EXPECT_NE(inertia->given_count, 640U);

  // Every face entry follows the faces and every cell entry the cells, at settings where the two differ.
  settings.max_cell_count = std::int64_t{64} * 7;
  settings.max_face_count = std::int64_t{240} * 7;
  settings.max_rate_point_count = 30;
  settings.max_coefficient_count = 50;
  const std::vector<MemoryEstimateEntry> seven_blocks = BuildViscosityMemoryEstimate(settings);
  EXPECT_EQ(FindEntry(seven_blocks, "viscosity: face inertia")->given_count, 1680U);
  EXPECT_EQ(FindEntry(seven_blocks, "viscosity: face vectors")->given_count, 1680U);
  EXPECT_EQ(FindEntry(seven_blocks, "viscosity: first use of face")->given_count, 1681U);
  EXPECT_EQ(FindEntry(seven_blocks, "viscosity: cell vectors")->given_count, 448U);
  EXPECT_EQ(FindEntry(seven_blocks, "viscosity: cell viscosity")->given_count, 448U);
}

TEST(ComputeViscosityBufferBytes, EqualsSumOfMemoryEstimate) {
  for (const RunOn run_on : {RunOn::kCpu, RunOn::kGpu}) {
    const ViscosityBufferSettings settings = BuildTenBlockSettings(run_on);
    const std::vector<MemoryEstimateEntry> estimate = BuildViscosityMemoryEstimate(settings);
    const MemoryCounts no_counts = {};
    const std::uint64_t run_on_bytes = ComputeRunMemoryBytes(estimate, no_counts, MemoryWhere::kRunOn);
    const std::uint64_t cpu_bytes = ComputeRunMemoryBytes(estimate, no_counts, MemoryWhere::kCpu);
    // The CPU copy of the push on solids: 24 doubles, one piece of 256 bytes.
    EXPECT_EQ(cpu_bytes, 256U);
    EXPECT_EQ(ComputeViscosityBufferBytes(settings), run_on_bytes + cpu_bytes);
    // Every piece rounds up to 256 bytes, so the sum cannot sit below the unrounded bytes.
    EXPECT_GE(run_on_bytes + cpu_bytes, ComputeMemoryBytes(estimate, no_counts));
  }
}

// The unrounded bytes of the arrays the design's table lists: every entry but the sum buffers, the order buffers and
// the status record.
std::uint64_t ComputeTableBytes(const std::vector<MemoryEstimateEntry>& estimate) {
  std::uint64_t table_bytes = 0;
  for (const MemoryEstimateEntry& entry : estimate) {
    const bool is_in_table = entry.name != "viscosity: sum buffers" && entry.name != "viscosity: order buffers"
        && entry.name != "viscosity: status record";
    if (is_in_table) {
      table_bytes += entry.given_count * entry.bytes_each * entry.copies;
    }
  }
  return table_bytes;
}

TEST(ComputeViscosityBufferBytes, HalfAMillionCells_IsNearOnePointOneGigabytes) {
  // Design 06 section 6, the syrup scene: 0.5 million cells (7,813 blocks of 64), about 3 million rate points and 13
  // million coefficients. The face count follows the block rule, 240 faces a block, which is 3.75 a cell where the
  // design's sizing text takes 3 (1.5 million faces) and eight face vectors; this list has nine, face inertia among
  // them. The arrays of the table sum to 1.13 GB, 4 percent above the design's 1.09 GB. The sum buffers and the order
  // buffers, which the sizing text does not count, add the rest: the order buffers hold one 6-byte item for each of
  // the 13 million coefficients, 78 MB.
  constexpr std::int64_t kBlockCount = 7813;
  const ViscosityBufferSettings settings = {
      .run_on = RunOn::kGpu,
      .max_face_count = kBlockCount * 240,
      .max_cell_count = kBlockCount * 64,
      .max_rate_point_count = 3000000,
      .max_coefficient_count = 13000000,
      .max_loaded_blocks = 0,
      .max_sealed_gas_blobs = 0,
      .max_material_faces = 0,
      .max_free_solids = 0,
      .max_solids = 1,
  };
  const std::vector<MemoryEstimateEntry> estimate = BuildViscosityMemoryEstimate(settings);
  const std::uint64_t table_bytes = ComputeTableBytes(estimate);
  EXPECT_GT(static_cast<double>(table_bytes), 1.09e9 * 0.95);
  EXPECT_LT(static_cast<double>(table_bytes), 1.09e9 * 1.05);
  const auto bytes = static_cast<double>(ComputeViscosityBufferBytes(settings));
  EXPECT_GT(bytes, static_cast<double>(table_bytes));
  EXPECT_LT(bytes, 1.25e9);

  // The kept directions and responses are 512 bytes a cell of it: 32 + 32 vectors of 8 bytes.
  const MemoryEstimateEntry* const kept = FindEntry(estimate, "viscosity: kept directions");
  ASSERT_NE(kept, nullptr);
  EXPECT_EQ(kept->given_count * kept->bytes_each * kept->copies * 2U, std::uint64_t{500032} * 512U);
}

TEST(BuildViscosityMemoryEstimate, BadCounts_GiveNoEntries) {
  ViscosityBufferSettings settings = BuildTenBlockSettings(RunOn::kCpu);
  settings.max_cell_count = 65;
  EXPECT_TRUE(BuildViscosityMemoryEstimate(settings).empty());
  EXPECT_EQ(ComputeViscosityBufferBytes(settings), 0U);
  settings = BuildTenBlockSettings(RunOn::kCpu);
  settings.max_face_count = 2399;
  EXPECT_TRUE(BuildViscosityMemoryEstimate(settings).empty());
  settings = BuildTenBlockSettings(RunOn::kCpu);
  settings.max_coefficient_count = 801;
  EXPECT_TRUE(BuildViscosityMemoryEstimate(settings).empty());
}

}  // namespace
}  // namespace fluidity::viscosity
