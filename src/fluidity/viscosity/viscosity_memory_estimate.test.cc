#include "fluidity/viscosity/viscosity_memory_estimate.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <string_view>
#include <vector>

#include "fluidity/base/memory_count.h"
#include "fluidity/base/ordered_sums.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/stable_order.h"
#include "fluidity/viscosity/rate_points_gpu.h"
#include "fluidity/viscosity/solve_viscosity_and_pressure_gpu.h"
#include "fluidity/viscosity/velocity_solve_gpu.h"
#include "fluidity/viscosity/viscosity_buffers.h"
#include "fluidity/viscosity/viscosity_error.h"
#include "fluidity/viscosity/viscosity_passes_gpu.h"
#include "fluidity/viscosity/viscosity_stack_gpu.h"
#include "fluidity/viscosity/viscous_push_gpu.h"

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
      .max_ingredients = 2,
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

// The 33 entries that come before the sum buffers: one for each array or group of identical arrays.
std::vector<ExpectedEntry> BuildExpectedEntries() {
  return {
      BuildExpectedEntry("viscosity: cell viscosity", 640, 8, 1, kInRunMemory),
      BuildExpectedEntry("viscosity: cell vectors", 640, 8, 3, kInRunMemory),
      BuildExpectedEntry("viscosity: kept directions", 640, 8, 32, kInRunMemory),
      BuildExpectedEntry("viscosity: kept responses", 640, 8, 32, kInRunMemory),
      BuildExpectedEntry("viscosity: rate points", 100, 40, 1, kInRunMemory),
      BuildExpectedEntry("viscosity: coefficients", 300, 16, 1, kInRunMemory),
      BuildExpectedEntry("viscosity: point uses", 300, 16, 1, kInRunMemory),
      BuildExpectedEntry("viscosity: first use of face", 2404, 4, 1, kInRunMemory),
      BuildExpectedEntry("viscosity: grouping destination", 300, 4, 1, kInRunMemory),
      BuildExpectedEntry("viscosity: grouping item order", 300, 4, 1, kInRunMemory),
      BuildExpectedEntry("viscosity: rate point rates", 100, 8, 1, kInRunMemory),
      BuildExpectedEntry("viscosity: first point of block", 11, 4, 1, kInRunMemory),
      BuildExpectedEntry("viscosity: power lost partials", 10, 8, 1, kInRunMemory),
      BuildExpectedEntry("viscosity: face inertia", 2400, 8, 1, kInRunMemory),
      BuildExpectedEntry("viscosity: face vectors", 2400, 8, 8, kInRunMemory),
      BuildExpectedEntry("viscosity: sealed gas blob vectors", 2, 8, 70, kInRunMemory),
      BuildExpectedEntry("viscosity: material face vectors", 18, 8, 1, kInRunMemory),
      BuildExpectedEntry("viscosity: material face words", 3, 16, 1, kInRunMemory),
      BuildExpectedEntry("viscosity: material face velocities before pressure", 3, 8, 1, kInRunMemory),
      BuildExpectedEntry("viscosity: material face blocking indices", 3, 4, 1, kInRunMemory),
      BuildExpectedEntry("viscosity: free solid vectors", 60, 8, 1, kInRunMemory),
      BuildExpectedEntry("viscosity: free solid blocks and factors", 72, 8, 2, kInRunMemory),
      BuildExpectedEntry("viscosity: free solid motions before pressure", 12, 8, 1, kInRunMemory),
      BuildExpectedEntry("viscosity: free solid entries", 2, 4, 1, kInRunMemory),
      BuildExpectedEntry("viscosity: material face joint vectors", 3, 8, 4, kInRunMemory),
      BuildExpectedEntry("viscosity: free solid joint vectors", 12, 8, 3, kInRunMemory),
      BuildExpectedEntry("viscosity: solid index of rate points", 100, 4, 1, kInRunMemory),
      BuildExpectedEntry("viscosity: solid point coefficients", 600, 8, 1, kInRunMemory),
      BuildExpectedEntry("viscosity: solid viscous push partials", 240, 8, 1, kInRunMemory),
      BuildExpectedEntry("viscosity: viscous push on solids", 24, 8, 1, kInRunMemory),
      BuildExpectedEntry("viscosity: viscous push on solids, CPU copy", 24, 8, 1, MemoryWhere::kCpu),
      BuildExpectedEntry("viscosity: viscous push numbers, CPU read", 24, 8, 1, MemoryWhere::kCpu),
      BuildExpectedEntry("viscosity: blocking face marks, CPU copy", 3, 1, 1, MemoryWhere::kCpu),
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
  // The 32 above, then the sum buffers and the order buffers; a CPU run has no status record.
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
  // The GPU adds the two scan arrays of the rate point build (one entry more than the cells each), the GPU copies of
  // the solids, their slip lengths and the ingredient viscosities, the status record, the solve control record, the
  // sum buffers and the order buffers.
  ASSERT_EQ(estimate.size(), expected.size() + 12);
  for (std::size_t index = 0; index < expected.size(); ++index) {
    CheckEntryIs(estimate[index], expected[index]);
  }
  CheckEntryIs(
      estimate[expected.size()],
      BuildExpectedEntry("viscosity: first point of cell", 641, 4, 1, kInRunMemory)
  );
  CheckEntryIs(
      estimate[expected.size() + 1],
      BuildExpectedEntry("viscosity: first coefficient of cell", 641, 4, 1, kInRunMemory)
  );
  CheckEntryIs(estimate[expected.size() + 2], BuildExpectedEntry("viscosity: input solids", 4, 200, 1, kInRunMemory));
  CheckEntryIs(
      estimate[expected.size() + 3],
      BuildExpectedEntry("viscosity: input solid slip lengths", 4, 8, 1, kInRunMemory)
  );
  CheckEntryIs(
      estimate[expected.size() + 4],
      BuildExpectedEntry("viscosity: input ingredient viscosities", 2, 8, 1, kInRunMemory)
  );
  CheckEntryIs(
      estimate[expected.size() + 5],
      BuildExpectedEntry("viscosity: input material faces", 3, 48, 1, kInRunMemory)
  );
  CheckEntryIs(
      estimate[expected.size() + 6],
      BuildExpectedEntry("viscosity: input free solids", 2, 112, 1, kInRunMemory)
  );
  CheckEntryIs(
      estimate[expected.size() + 7],
      BuildExpectedEntry("viscosity: failure scratch coefficients", 27, 16, 1, kInRunMemory)
  );
  CheckEntryIs(estimate[expected.size() + 8], BuildExpectedEntry("viscosity: status record", 1, 40, 1, kInRunMemory));
  CheckEntryIs(
      estimate[expected.size() + 9],
      BuildExpectedEntry("viscosity: solve control record", 1, 160, 1, kInRunMemory)
  );
  const SumBuffersSize sum_size = ComputeSumBuffersSize(RunOn::kGpu);
  const OrderBuffersSize order_size = ComputeOrderBuffersSize(RunOn::kGpu);
  CheckEntryIs(
      estimate[expected.size() + 10],
      BuildExpectedEntry(
          "viscosity: sum buffers",
          sum_size.bytes_per_item * 10ULL + sum_size.fixed_bytes,
          1,
          1,
          kInRunMemory
      )
  );
  CheckEntryIs(
      estimate[expected.size() + 11],
      BuildExpectedEntry(
          "viscosity: order buffers",
          order_size.bytes_per_item * 2400ULL + order_size.fixed_bytes,
          1,
          1,
          kInRunMemory
      )
  );
  // This list has no entry for the GPU stack of the viscosity functions: BuildViscosityStackEstimate gives it apart.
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
  // The face places, the three material faces' unknowns and the end.
  EXPECT_EQ(FindEntry(seven_blocks, "viscosity: first use of face")->given_count, 1684U);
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
    // The CPU copy and the CPU numbers of the push on solids (24 doubles each) and the blocking face marks (3 bytes):
    // three pieces of 256 bytes.
    EXPECT_EQ(cpu_bytes, 768U);
    EXPECT_EQ(ComputeViscosityBufferBytes(settings), run_on_bytes + cpu_bytes);
    // Every piece rounds up to 256 bytes, so the sum cannot sit below the unrounded bytes.
    EXPECT_GE(run_on_bytes + cpu_bytes, ComputeMemoryBytes(estimate, no_counts));
  }
}

// The unrounded bytes of the arrays the design's table lists: every entry but the sum buffers, the order buffers, the
// status record and the solve control record.
std::uint64_t ComputeTableBytes(const std::vector<MemoryEstimateEntry>& estimate) {
  std::uint64_t table_bytes = 0;
  for (const MemoryEstimateEntry& entry : estimate) {
    const bool is_in_table = entry.name != "viscosity: sum buffers" && entry.name != "viscosity: order buffers"
        && entry.name != "viscosity: status record" && entry.name != "viscosity: solve control record";
    if (is_in_table) {
      table_bytes += entry.given_count * entry.bytes_each * entry.copies;
    }
  }
  return table_bytes;
}

TEST(ComputeViscosityBufferBytes, HalfAMillionCells_IsTheSyrupSceneFigure) {
  // Design 06 section 6, the syrup scene: 0.5 million cells, about 3 million rate points and 13 million coefficients,
  // on the GPU, with one solid. The block rule gives 7,813 blocks, so 500,032 cell places and 1,875,120 face places
  // (240 a block, 3.75 a cell). The design's sizing sentence takes 3 faces a cell and eight face vectors and counts
  // neither the sum buffers nor the order buffers, which is why it says 1.09 GB; the arrays below are the 1.23 GB the
  // table sums to, and the full figure is 1.31 GB.
  //
  // The table (bytes):
  //   cell arrays, 68 doubles a cell (1 viscosity + 3 vectors + 64 kept)  500,032 x 8 x 68       272,017,408
  //   rate points 40 + rates 8 + solid index 4 + solid coefficients 48    3,000,000 x 100        300,000,000
  //   coefficients and point uses, 16 each                                13,000,000 x 32        416,000,000
  //   nine face vectors, 8 each                                           1,875,120 x 72         135,008,640
  //   first use of face, 4 each                                           1,875,121 x 4            7,500,484
  //   grouping destination and item order, 4 each                         13,000,000 x 8         104,000,000
  //   push partials (7,813 x 1 x 6), push on solids, CPU copy, CPU numbers (46,878 + 18) x 8        375,168
  //   first point of block, 4 each                                        7,814 x 4                   31,256
  //   power lost partials, 8 each                                         7,813 x 8                   62,504
  //   sum                                                                                        1,234,995,460
  // On the GPU the table has two more arrays, the first point and the first coefficient of each cell (cells + 1 =
  // 500,033 entries of 4 bytes each, the scan of the rate point build): 4,000,264 bytes, and the GPU copies of the
  // caller's spans: one solid (200 bytes), its slip length (8) and one ingredient viscosity (8): 216 bytes.
  // and the failure scratch of 24 coefficients (384 bytes; the near face and free solid copies have no entry here, as
  // the scene has none): 1,238,996,324 in all.
  // Beyond the table: the status record (40), the solve control record (160), the sum buffers (14 x 7,813 + 128 =
  // 109,510) and the order buffers (6 x 13,000,000 + 4,096 = 78,004,096) are 78,113,806 bytes, 1,317,109,746
  // unrounded. Each piece rounds up to 256 bytes (the first point of block rounds 31,256 up to 31,488, the power lost
  // partials 62,504 up to 62,720, each scan array 2,000,132 up to 2,000,384, each of the three copies of spans up to
  // 256, the control record up to 256, the failure scratch up to 512, the CPU numbers of the push up to 256), which
  // gives 1,317,114,112. On the CPU, which has no scan array, the order buffers take 4 bytes an item: 1,287,005,952.
  constexpr std::int64_t kBlockCount = 7813;
  ViscosityBufferSettings settings = {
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
      .max_ingredients = 1,
  };
  const std::vector<MemoryEstimateEntry> estimate = BuildViscosityMemoryEstimate(settings);
  EXPECT_EQ(ComputeTableBytes(estimate), 1238996324U);
  EXPECT_EQ(ComputeViscosityBufferBytes(settings), 1317114112U);
  settings.run_on = RunOn::kCpu;
  EXPECT_EQ(ComputeViscosityBufferBytes(settings), 1287005952U);

  // The kept directions and responses are 512 bytes a cell of it: 32 + 32 vectors of 8 bytes.
  const MemoryEstimateEntry* const kept = FindEntry(estimate, "viscosity: kept directions");
  ASSERT_NE(kept, nullptr);
  EXPECT_EQ(kept->given_count * kept->bytes_each * kept->copies * 2U, std::uint64_t{500032} * 512U);
}

TEST(BuildViscosityMemoryEstimate, MoreCoefficientsThanFaces_SizesTheOrderBuffersByCoefficients) {
  // 1,500 rate points and 12,000 coefficients against 2,400 faces.
  for (const RunOn run_on : {RunOn::kCpu, RunOn::kGpu}) {
    ViscosityBufferSettings settings = BuildTenBlockSettings(run_on);
    settings.max_rate_point_count = 1500;
    settings.max_coefficient_count = 12000;
    const std::vector<MemoryEstimateEntry> estimate = BuildViscosityMemoryEstimate(settings);
    const MemoryEstimateEntry* const order = FindEntry(estimate, "viscosity: order buffers");
    ASSERT_NE(order, nullptr);
    // 4 bytes an item and 8,192 fixed bytes on the CPU; 6 and 4,096 on the GPU.
    const std::uint64_t expected_bytes = run_on == RunOn::kCpu ? 4U * 12000U + 8192U : 6U * 12000U + 4096U;
    EXPECT_EQ(order->given_count * order->bytes_each * order->copies, expected_bytes);
  }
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
  settings = BuildTenBlockSettings(RunOn::kCpu);
  settings.max_solids = 2147483648U;
  EXPECT_TRUE(BuildViscosityMemoryEstimate(settings).empty());
  settings = BuildTenBlockSettings(RunOn::kCpu);
  settings.max_ingredients = 2147483648U;
  EXPECT_TRUE(BuildViscosityMemoryEstimate(settings).empty());
  settings.max_ingredients = 2147483647U;
  EXPECT_FALSE(BuildViscosityMemoryEstimate(settings).empty());
}

TEST(BuildViscosityStackEstimate, OnCpu_CountsNothing) {
  const std::expected<MemoryEstimateEntry, ViscosityFailure> entry = BuildViscosityStackEstimate(RunOn::kCpu);
  ASSERT_TRUE(entry.has_value());
  EXPECT_EQ(entry->name, "viscosity: GPU stack of the viscosity functions");
  EXPECT_EQ(entry->counted_per, CountedPer::kGivenCount);
  EXPECT_EQ(entry->where, MemoryWhere::kDriverStack);
  EXPECT_EQ(entry->kept_for, KeptFor::kWholeRun);
  EXPECT_EQ(entry->given_count, 0U);
  EXPECT_EQ(entry->bytes_each, 0U);
  EXPECT_EQ(ComputeMemoryBytes(std::vector<MemoryEstimateEntry>{*entry}, MemoryCounts{}), 0U);
}

// The stack the GPU functions of every viscosity file may use. The frames are what ptxas sized for sm_86, sm_89 and
// sm_120: the rate point file's largest is 7,776 bytes (WriteFailureOfKey on sm_120), and no function of the passes
// file keeps any local memory. The stack reserved for every resident thread is the largest of the constants, so no
// launch of any viscosity GPU function needs the driver to grow it.
struct MeasuredFileFrame {
  std::string_view file;
  std::uint64_t constant_bytes;
  std::uint64_t measured_bytes;
};

TEST(ViscosityStack, EntryIsAtLeastTheFrameOfEveryGpuFile) {
  const std::vector<MeasuredFileFrame> frames = {
      {.file = "rate_points_gpu", .constant_bytes = kRatePointStackBytes, .measured_bytes = 7776},
      {.file = "viscosity_passes_gpu", .constant_bytes = kViscosityPassStackBytes, .measured_bytes = 0},
      // The push takes the tree sum of ComputeSolidPushValue: 512 bytes, as the record momentum's. The coordinator's
      // CUDA check measures the figure (viscous_push_gpu.h).
      {.file = "viscous_push_gpu", .constant_bytes = kViscousPushStackBytes, .measured_bytes = 512},
      // The frames of the two solve files are measured with ptxas for sm_86, sm_89 and sm_120: 800 bytes for the inner
      // solve (RunInnerSolveStage, after the near face and free solid steps) and 512 for the joint steps.
      {.file = "velocity_solve_gpu", .constant_bytes = kVelocitySolveStackBytes, .measured_bytes = 800},
      {.file = "solve_viscosity_and_pressure_gpu", .constant_bytes = kJointSolveStackBytes, .measured_bytes = 512},
  };
  std::uint64_t largest_measured_bytes = 0;
  for (const MeasuredFileFrame& frame : frames) {
    EXPECT_GE(frame.constant_bytes, frame.measured_bytes) << frame.file;
    EXPECT_GE(kViscosityStackBytes, frame.constant_bytes) << frame.file;
    EXPECT_GE(kViscosityStackBytes, frame.measured_bytes) << frame.file;
    largest_measured_bytes = std::max(largest_measured_bytes, frame.measured_bytes);
  }
  EXPECT_EQ(kViscosityStackBytes, largest_measured_bytes);
}

}  // namespace
}  // namespace fluidity::viscosity
