#include "fluidity/transfer/transfer_arrays.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <expected>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/transfer/cells_from_particles.h"
#include "fluidity/transfer/grid_from_particles.h"
#include "fluidity/transfer/transfer_error.h"

namespace fluidity::transfer {
namespace {

constexpr std::size_t kBlockBytes = 1048576;  // Room for every array of these tests.

// A machine without a GPU cannot run the GPU: the call fails before it touches the block.
TEST(BuildGridFromParticles, OnGpuWithoutAGpu_IsRunOnCallFailed) {
  std::expected<RunMemory, BufferError> cpu_run_memory = BuildRunMemory(RunOn::kCpu, kBlockBytes);
  ASSERT_TRUE(cpu_run_memory.has_value());
  const std::expected<GridFromParticles, TransferFailure> grid_from_particles =
      BuildGridFromParticles(RunOn::kGpu, 8, *cpu_run_memory);
  ASSERT_FALSE(grid_from_particles.has_value());
  EXPECT_EQ(grid_from_particles.error().error, TransferError::kRunOnCallFailed);
  EXPECT_EQ(cpu_run_memory->handed_out_bytes(), 0U);
}

// The processor is reported first, even when another input is also wrong.
TEST(BuildCellsFromParticles, OnGpuWithoutAGpu_ChecksProcessorBeforeIngredients) {
  std::expected<RunMemory, BufferError> cpu_run_memory = BuildRunMemory(RunOn::kCpu, kBlockBytes);
  ASSERT_TRUE(cpu_run_memory.has_value());
  const std::expected<CellsFromParticles, TransferFailure> cells_from_particles =
      BuildCellsFromParticles(RunOn::kGpu, 8, 0, *cpu_run_memory);
  ASSERT_FALSE(cells_from_particles.has_value());
  EXPECT_EQ(cells_from_particles.error().error, TransferError::kRunOnCallFailed);
  EXPECT_EQ(cpu_run_memory->handed_out_bytes(), 0U);
}

}  // namespace
}  // namespace fluidity::transfer
