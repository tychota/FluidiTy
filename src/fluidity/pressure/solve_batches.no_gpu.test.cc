// Needs a build with GPU code on a machine without a usable GPU: label no_gpu. Runs in the CUDA container only.

#include "fluidity/pressure/solve_batches.h"

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/memory_count.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/grid/border_block_steps.h"
#include "fluidity/pressure/pressure_error.h"

namespace fluidity::pressure {
namespace {

constexpr std::uint32_t kMaxCellBlocks = 8;
constexpr std::uint32_t kMaxLoadedBlocks = 4;
constexpr std::array kOneWidth = {grid::BorderWidth::kTouchingCells};

// The bytes of one CPU run memory that holds the whole estimate: both kinds of memory, summed.
std::size_t ComputeBothKindsBytes(const std::vector<MemoryEstimateEntry>& estimate) {
  const MemoryCounts no_counts{};
  return ComputeRunMemoryBytes(estimate, no_counts, MemoryWhere::kRunOn)
      + ComputeRunMemoryBytes(estimate, no_counts, MemoryWhere::kCpu);
}

// A machine without a GPU holds no GPU array, so a batched GPU run is never built: BuildSolveBatches checks that the
// processor can run before it takes any memory, and fails with kRunOnCallFailed whatever the memory it is given. The
// GPU half of the copies (ApplySolveBatches, LoadSolveBatch and the four copies on a GPU run) cannot be reached without
// a batches object of a GPU run, so it is compiled, not run; the GPU test runs it. The same call on the CPU builds.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(BuildSolveBatches, GpuWithoutAGpu_IsRunOnCallFailed) {
  const std::vector<MemoryEstimateEntry> estimate =
      BuildSolveBatchesMemoryEstimate(RunOn::kCpu, kMaxCellBlocks, kMaxLoadedBlocks);
  std::expected<RunMemory, BufferError> run_memory = BuildRunMemory(RunOn::kCpu, ComputeBothKindsBytes(estimate));
  ASSERT_TRUE(run_memory.has_value());

  const std::expected<SolveBatches, PressureFailure> gpu_batches =
      BuildSolveBatches(RunOn::kGpu, kMaxCellBlocks, kMaxLoadedBlocks, kOneWidth, *run_memory, *run_memory);
  ASSERT_FALSE(gpu_batches.has_value());
  EXPECT_EQ(gpu_batches.error().error, PressureError::kRunOnCallFailed);

  const std::expected<SolveBatches, PressureFailure> cpu_batches =
      BuildSolveBatches(RunOn::kCpu, kMaxCellBlocks, kMaxLoadedBlocks, kOneWidth, *run_memory, *run_memory);
  ASSERT_TRUE(cpu_batches.has_value());
  EXPECT_EQ(cpu_batches->run_on(), RunOn::kCpu);
}

}  // namespace
}  // namespace fluidity::pressure
