// The GPU half of the solve batches' copies, private to pressure/: the functions declared in
// pressure/solve_batches_gpu.h.
//
// Thin grid-stride loops over the per-item steps of pressure/solve_batches_steps.h, which a CPU test runs over every
// thread of a launch in launch order and in reverse. The gather thread of loaded value v reads the whole array, which
// no thread writes, and writes only the bytes of loaded value v; the partial thread of partial p reads the values and
// writes only partials[p]. No operation between threads exists: no atomic, no sum across threads, so every value is
// the same bytes whichever order the threads run in. Launches, the wait and the statuses go through
// base/gpu_launch.cuh.
//
// Rounding: a gathered value is a copy of bytes. A partial is the CPU's code (ComputeGroupBlockPartial) compiled for
// the GPU with --fmad=false (no fused multiply-add), so its additions round as the CPU's do and the partial is the
// CPU's bytes.
//
// Stack: the frame of each GPU function is in pressure/solve_batches_gpu.h, measured by ptxas (the build log of the
// CUDA container). Read: docs/method-paper/fluidity-method.typ <sec-solve-in-batches>

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>

#include "fluidity/base/gpu_launch.cuh"
#include "fluidity/base/run_on_call.h"
#include "fluidity/pressure/solve_batches_gpu.h"
#include "fluidity/pressure/solve_batches_steps.h"

namespace fluidity::pressure {
namespace {

// The gather: one thread for each loaded value copies the bytes of that value from the whole array through the piece
// map.
__global__ void GatherBlocksIntoPiece(
    const std::uint8_t* whole_bytes,
    const std::uint32_t* block_in_whole_grid,
    std::uint32_t values_per_block,
    std::uint32_t bytes_per_value,
    std::uint64_t loaded_value_count,
    std::uint8_t* loaded_bytes
) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < loaded_value_count; item += stride.item_step) {
    CopyLoadedValueBytesAt(whole_bytes, block_in_whole_grid, values_per_block, bytes_per_value, item, loaded_bytes);
  }
}

// The partials: one thread for each partial adds the members of its group inside its block.
__global__ void WriteGroupPartials(
    const double* values,
    const std::uint32_t* member_place,
    const std::uint32_t* first_entry_of_partial,
    std::uint32_t partial_count,
    double* group_block_partials
) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < partial_count; item += stride.item_step) {
    const auto partial = static_cast<std::uint32_t>(item);
    group_block_partials[partial] = ComputeGroupPartialAt(values, member_place, first_entry_of_partial, partial);
  }
}

}  // namespace

RunOnCallStatus GatherBlocksIntoPieceOnGpu(
    const std::uint8_t* whole_bytes,
    const std::uint32_t* block_in_whole_grid,
    std::uint32_t loaded_block_count,
    std::uint32_t values_per_block,
    std::uint32_t bytes_per_value,
    std::uint8_t* loaded_bytes
) {
  const std::uint64_t loaded_value_count = std::uint64_t{loaded_block_count} * values_per_block;
  if (loaded_value_count == 0) {
    return RunOnCallStatus::kDone;
  }
  if (const RunOnCallStatus started = ApplyGpuFunction(
          GatherBlocksIntoPiece,
          ComputeLaunchSize(loaded_value_count),
          whole_bytes,
          block_in_whole_grid,
          values_per_block,
          bytes_per_value,
          loaded_value_count,
          loaded_bytes
      );
      started != RunOnCallStatus::kDone) {
    static_cast<void>(CheckGpuWork());
    return started;
  }
  return CheckGpuWork();
}

RunOnCallStatus WriteGroupPartialsOnGpu(
    const double* values,
    const std::uint32_t* member_place,
    const std::uint32_t* first_entry_of_partial,
    std::uint32_t partial_count,
    double* group_block_partials
) {
  if (partial_count == 0) {
    return RunOnCallStatus::kDone;
  }
  if (const RunOnCallStatus started = ApplyGpuFunction(
          WriteGroupPartials,
          ComputeLaunchSize(partial_count),
          values,
          member_place,
          first_entry_of_partial,
          partial_count,
          group_block_partials
      );
      started != RunOnCallStatus::kDone) {
    static_cast<void>(CheckGpuWork());
    return started;
  }
  return CheckGpuWork();
}

RunOnCallStatus ReadSolveBatchesStackOnGpu(std::uint64_t* largest_bytes) {
  const std::array<cudaError_t, 2> errors = {
      ApplyLargerStack(GatherBlocksIntoPiece, largest_bytes),
      ApplyLargerStack(WriteGroupPartials, largest_bytes),
  };
  for (const cudaError_t error : errors) {
    if (error != cudaSuccess) {
      return ToRunOnCallStatus(error);
    }
  }
  return RunOnCallStatus::kDone;
}

}  // namespace fluidity::pressure
