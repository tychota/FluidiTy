// The GPU half of FindLiquidSurface, private to pressure/: the functions declared in pressure/liquid_surface_gpu.h.
//
// Thin grid-stride loops over the per-item steps of pressure/liquid_surface_steps.h, which a CPU test runs over every
// thread of a launch in launch order and in reverse. Each thread reads and writes only the entries its item names: a
// cell place or a face place. Between threads there are only integer atomics: the minimum of the failure key in the
// status record, the sum of the raised shares (a block sum, then one atomic add for the block) and the minimum of the
// bits of the step limit (a block minimum, then one atomic minimum for the block), so the values do not depend on the
// order of the threads, and no floating-point value is summed between threads. After the first failure, one more launch
// lets the thread that holds the smallest key write its failure to the state, which the CPU reads. A launch never reads
// what it writes: the face pieces recompute the cells they need, the curvature reads the content that pass 1 wrote
// and the distances, and the default stream runs the launches in order. Launches, the wait and statuses go through
// base/gpu_launch.cuh.
//
// Rounding: the geometry is the CPU's code compiled for the GPU with --fmad=false (no fused multiply-add), as the CPU
// builds forbid contraction, so the values are the CPU's to the bit unless a value is NaN, which fails its item.
//
// Stack: the frame of each GPU function is in pressure/liquid_surface_gpu.h, measured by ptxas (the build log of the
// CUDA container). Read: docs/method-paper/fluidity-method.typ <sec-liquid-surface>

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "fluidity/base/gpu_launch.cuh"
#include "fluidity/base/run_on_call.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/pressure/liquid_surface_gpu.h"
#include "fluidity/pressure/liquid_surface_steps.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_status_record.h"

namespace fluidity::pressure {
namespace {

constexpr unsigned int kWarpSize = 32;
constexpr unsigned int kFullWarpMask = 0xFFFFFFFFU;

// The bits of a step limit, as the state keeps them. A step limit is not negative, so the order of the bits is the
// order of the values; a NaN has larger bits than +infinity and never lowers the minimum.
__device__ inline std::uint64_t ToStepLimitBits(double step_limit) {
  return static_cast<std::uint64_t>(__double_as_longlong(step_limit));
}

// The sum over the threads of one thread block of `value`, in thread 0. Every thread of the block calls it, once, from
// the same place, because it waits for the whole block. Integers add exactly, so the order of the additions does not
// matter. Warps first (shuffles), then the first warp adds the sums of the warps.
__device__ inline std::uint64_t ComputeBlockSum(std::uint64_t value) {
  __shared__ unsigned long long warp_sums[kWarpSize];
  unsigned long long sum = value;
  for (unsigned int offset = kWarpSize / 2; offset > 0; offset /= 2) {
    sum += __shfl_down_sync(kFullWarpMask, sum, offset);
  }
  const unsigned int lane = threadIdx.x % kWarpSize;
  const unsigned int warp = threadIdx.x / kWarpSize;
  if (lane == 0) {
    warp_sums[warp] = sum;
  }
  __syncthreads();
  const unsigned int warp_count = (blockDim.x + kWarpSize - 1) / kWarpSize;
  sum = threadIdx.x < warp_count ? warp_sums[threadIdx.x] : 0ULL;
  if (warp == 0) {
    for (unsigned int offset = kWarpSize / 2; offset > 0; offset /= 2) {
      sum += __shfl_down_sync(kFullWarpMask, sum, offset);
    }
  }
  return sum;
}

// The minimum over the threads of one thread block of `value`, in thread 0, as ComputeBlockSum. `identity` is the value
// of a thread that has none, the largest value.
__device__ inline std::uint64_t ComputeBlockMinimum(std::uint64_t value, std::uint64_t identity) {
  __shared__ unsigned long long warp_minimums[kWarpSize];
  unsigned long long smallest = value;
  for (unsigned int offset = kWarpSize / 2; offset > 0; offset /= 2) {
    const unsigned long long other = __shfl_down_sync(kFullWarpMask, smallest, offset);
    smallest = other < smallest ? other : smallest;
  }
  const unsigned int lane = threadIdx.x % kWarpSize;
  const unsigned int warp = threadIdx.x / kWarpSize;
  if (lane == 0) {
    warp_minimums[warp] = smallest;
  }
  __syncthreads();
  const unsigned int warp_count = (blockDim.x + kWarpSize - 1) / kWarpSize;
  smallest = threadIdx.x < warp_count ? warp_minimums[threadIdx.x] : static_cast<unsigned long long>(identity);
  if (warp == 0) {
    for (unsigned int offset = kWarpSize / 2; offset > 0; offset /= 2) {
      const unsigned long long other = __shfl_down_sync(kFullWarpMask, smallest, offset);
      smallest = other < smallest ? other : smallest;
    }
  }
  return smallest;
}

// The state starts a call at no failure, a zero count, the fault failure and a step limit of +infinity. One thread.
__global__ void ResetGpuState(LiquidSurfaceGpuState* state) {
  state->status = PressureStatusRecord{};
  state->failure = PressureFailure{.error = PressureError::kInternalFault};
  state->smallest_step_limit_bits = ToStepLimitBits(math::kPositiveInfinity);
}

// Pass 1: one thread for each cell place of the range writes the cell and offers a failure's key. Item i is the cell
// place first_place + i.
__global__ void ClipCells(
    const LiquidSurfaceCall call,
    std::uint64_t first_place,
    std::uint64_t item_count,
    LiquidSurfaceGpuState* state
) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < item_count; item += stride.item_step) {
    const std::uint64_t failure_key = ApplyClipCellAt(call, static_cast<std::uint32_t>(first_place + item));
    if (failure_key != kNoFailureKey) {
      atomicMin(ToAtomicUint64(&state->status.failure_key), failure_key);
    }
  }
}

// Pass 2: one thread for each face place of the blocks of the range writes the face piece, offers a failure's key and
// counts its raised shares; the block adds its count to the status record once. Every thread of the block reaches the
// block sum, so the loop does not return early.
__global__ void ClipFacePieces(
    const LiquidSurfaceCall call,
    std::uint64_t first_place,
    std::uint64_t item_count,
    LiquidSurfaceGpuState* state
) {
  const GridStride stride = ComputeGridStride();
  std::uint64_t raised_share_count = 0;
  for (std::size_t item = stride.first_item; item < item_count; item += stride.item_step) {
    bool was_share_raised = false;
    const std::uint64_t failure_key =
        ApplyClipFacePieceAt(call, static_cast<std::uint32_t>(first_place + item), was_share_raised);
    if (failure_key != kNoFailureKey) {
      atomicMin(ToAtomicUint64(&state->status.failure_key), failure_key);
    }
    raised_share_count += was_share_raised ? 1U : 0U;
  }
  const std::uint64_t block_count = ComputeBlockSum(raised_share_count);
  if (threadIdx.x == 0 && block_count != 0) {
    atomicAdd(ToAtomicUint64(&state->status.count), block_count);
  }
}

// Pass 3: one thread for each cell place of the range writes the cell's eighths and offers a failure's key.
__global__ void CellEighths(
    const LiquidSurfaceCall call,
    std::uint64_t first_place,
    std::uint64_t item_count,
    LiquidSurfaceGpuState* state
) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < item_count; item += stride.item_step) {
    const std::uint64_t failure_key = ApplyCellEighthAt(call, static_cast<std::uint32_t>(first_place + item));
    if (failure_key != kNoFailureKey) {
      atomicMin(ToAtomicUint64(&state->status.failure_key), failure_key);
    }
  }
}

// Pass 4: one thread for each face place of the blocks of the range writes the open centre and offers a failure's key.
__global__ void FacePieceCentres(
    const LiquidSurfaceCall call,
    std::uint64_t first_place,
    std::uint64_t item_count,
    LiquidSurfaceGpuState* state
) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < item_count; item += stride.item_step) {
    const std::uint64_t failure_key = ApplyFacePieceCentreAt(call, static_cast<std::uint32_t>(first_place + item));
    if (failure_key != kNoFailureKey) {
      atomicMin(ToAtomicUint64(&state->status.failure_key), failure_key);
    }
  }
}

// Pass 5: one thread for each cell place of the range writes the curvature of a surface cell, offers a failure's key
// and keeps the smallest step limit it saw; the block lowers the state's limit once. Every thread of the block reaches
// the block minimum, so the loop does not return early.
__global__ void Curvature(
    const LiquidSurfaceCall call,
    const CurvatureCall curvature,
    std::uint64_t first_place,
    std::uint64_t item_count,
    LiquidSurfaceGpuState* state
) {
  const GridStride stride = ComputeGridStride();
  const std::uint64_t no_limit_bits = ToStepLimitBits(math::kPositiveInfinity);
  std::uint64_t smallest_bits = no_limit_bits;
  for (std::size_t item = stride.first_item; item < item_count; item += stride.item_step) {
    double step_limit = math::kPositiveInfinity;
    const std::uint64_t failure_key =
        ApplyCurvatureAt(call, curvature, static_cast<std::uint32_t>(first_place + item), step_limit);
    if (failure_key != kNoFailureKey) {
      atomicMin(ToAtomicUint64(&state->status.failure_key), failure_key);
    }
    const std::uint64_t bits = ToStepLimitBits(step_limit);
    smallest_bits = bits < smallest_bits ? bits : smallest_bits;
  }
  const std::uint64_t block_smallest_bits = ComputeBlockMinimum(smallest_bits, no_limit_bits);
  if (threadIdx.x == 0 && block_smallest_bits < no_limit_bits) {
    atomicMin(ToAtomicUint64(&state->smallest_step_limit_bits), block_smallest_bits);
  }
}

// The failure of the item whose key is `failure_key` in pass `kPass`: its thread writes it to state->failure. The
// threads compare their own key first, recompute only the item that holds it, and write nothing else. One instance for
// each pass, so each keeps only the frame of its own pass.
template <std::uint32_t kPass>
__global__ void WriteFailureOfPass(
    const LiquidSurfaceCall call,
    const CurvatureCall curvature,
    std::uint64_t first_place,
    std::uint64_t item_count,
    std::uint64_t failure_key,
    LiquidSurfaceGpuState* state
) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < item_count; item += stride.item_step) {
    const PressureFailure failure = FindFailureOfPassIfKeyMatches<kPass>(
        call,
        curvature,
        static_cast<std::uint32_t>(first_place + item),
        failure_key
    );
    if (failure.error != PressureError::kNone) {
      state->failure = failure;
    }
  }
}

// For the GPU test of ComputeBlockSum: every thread of every thread block adds its thread index; thread block b adds 0
// + 1 + ... + 255.
__global__ void SumThreadIndices(std::uint64_t* total) {
  const std::uint64_t block_sum = ComputeBlockSum(threadIdx.x);
  if (threadIdx.x == 0) {
    atomicAdd(ToAtomicUint64(total), block_sum);
  }
}

// For the GPU test of ComputeBlockMinimum: every thread offers `no_value`, except thread `lone_thread` of thread block
// `lone_block`, which offers `lone_value`; each thread block takes its minimum and lowers *smallest once.
__global__ void TakeLoneValueMinimum(
    std::uint32_t lone_block,
    std::uint32_t lone_thread,
    std::uint64_t lone_value,
    std::uint64_t no_value,
    std::uint64_t* smallest
) {
  const bool is_lone = blockIdx.x == lone_block && threadIdx.x == lone_thread;
  const std::uint64_t block_smallest = ComputeBlockMinimum(is_lone ? lone_value : no_value, no_value);
  if (threadIdx.x == 0 && block_smallest < no_value) {
    atomicMin(ToAtomicUint64(smallest), block_smallest);
  }
}

// The first cell place of the range.
std::uint64_t ComputeFirstCellPlace(const LiquidSurfaceCall& call) {
  return std::uint64_t{call.blocks.first_block} * static_cast<std::uint64_t>(grid::kCellPlacesPerBlock);
}

// The number of cell places of the range: 64 for each block.
std::uint64_t ComputeCellItemCount(const LiquidSurfaceCall& call) {
  return std::uint64_t{call.blocks.block_count} * static_cast<std::uint64_t>(grid::kCellPlacesPerBlock);
}

// The first face place of the blocks of the range.
std::uint64_t ComputeFirstFacePlace(const LiquidSurfaceCall& call) {
  return std::uint64_t{call.blocks.first_block} * static_cast<std::uint64_t>(grid::kFacePlacesPerBlock);
}

// The number of face places of the blocks of the range: 240 for each block.
std::uint64_t ComputeFaceItemCount(const LiquidSurfaceCall& call) {
  return std::uint64_t{call.blocks.block_count} * static_cast<std::uint64_t>(grid::kFacePlacesPerBlock);
}

}  // namespace

RunOnCallStatus ResetLiquidSurfaceStateOnGpu(LiquidSurfaceGpuState* state) {
  return ApplyGpuFunctionAndWaitOnFailure(ResetGpuState, kOneThread, state);
}

RunOnCallStatus ApplyClipCellsOnGpu(const LiquidSurfaceCall& call, LiquidSurfaceGpuState* state) {
  const std::uint64_t item_count = ComputeCellItemCount(call);
  if (item_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      ClipCells,
      ComputeLaunchSize(item_count),
      call,
      ComputeFirstCellPlace(call),
      item_count,
      state
  );
}

RunOnCallStatus ApplyClipFacePiecesOnGpu(const LiquidSurfaceCall& call, LiquidSurfaceGpuState* state) {
  const std::uint64_t item_count = ComputeFaceItemCount(call);
  if (item_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      ClipFacePieces,
      ComputeLaunchSize(item_count),
      call,
      ComputeFirstFacePlace(call),
      item_count,
      state
  );
}

RunOnCallStatus ApplyCellEighthsOnGpu(const LiquidSurfaceCall& call, LiquidSurfaceGpuState* state) {
  const std::uint64_t item_count = ComputeCellItemCount(call);
  if (item_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      CellEighths,
      ComputeLaunchSize(item_count),
      call,
      ComputeFirstCellPlace(call),
      item_count,
      state
  );
}

RunOnCallStatus ApplyFacePieceCentresOnGpu(const LiquidSurfaceCall& call, LiquidSurfaceGpuState* state) {
  const std::uint64_t item_count = ComputeFaceItemCount(call);
  if (item_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      FacePieceCentres,
      ComputeLaunchSize(item_count),
      call,
      ComputeFirstFacePlace(call),
      item_count,
      state
  );
}

RunOnCallStatus
ApplyCurvatureOnGpu(const LiquidSurfaceCall& call, const CurvatureCall& curvature, LiquidSurfaceGpuState* state) {
  const std::uint64_t item_count = ComputeCellItemCount(call);
  if (item_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      Curvature,
      ComputeLaunchSize(item_count),
      call,
      curvature,
      ComputeFirstCellPlace(call),
      item_count,
      state
  );
}

namespace {

// Launches the writer of pass kPass over the cell places or the face places of the range.
template <std::uint32_t kPass>
RunOnCallStatus ApplyFailureWriter(
    const LiquidSurfaceCall& call,
    const CurvatureCall& curvature,
    std::uint64_t failure_key,
    LiquidSurfaceGpuState* state
) {
  constexpr bool kIsFacePass = kPass == kPassClipFacePieces || kPass == kPassFacePieceCentres;
  const std::uint64_t item_count = kIsFacePass ? ComputeFaceItemCount(call) : ComputeCellItemCount(call);
  if (item_count == 0) {
    return RunOnCallStatus::kDone;
  }
  const std::uint64_t first_place = kIsFacePass ? ComputeFirstFacePlace(call) : ComputeFirstCellPlace(call);
  return ApplyGpuFunctionAndWaitOnFailure(
      WriteFailureOfPass<kPass>,
      ComputeLaunchSize(item_count),
      call,
      curvature,
      first_place,
      item_count,
      failure_key,
      state
  );
}

}  // namespace

RunOnCallStatus WriteLiquidSurfaceFailureOnGpu(
    const LiquidSurfaceCall& call,
    const CurvatureCall& curvature,
    std::uint64_t failure_key,
    LiquidSurfaceGpuState* state
) {
  switch (static_cast<std::uint32_t>(failure_key >> 56U)) {
    case kPassClipCells:
      return ApplyFailureWriter<kPassClipCells>(call, curvature, failure_key, state);
    case kPassClipFacePieces:
      return ApplyFailureWriter<kPassClipFacePieces>(call, curvature, failure_key, state);
    case kPassCellEighths:
      return ApplyFailureWriter<kPassCellEighths>(call, curvature, failure_key, state);
    case kPassFacePieceCentres:
      return ApplyFailureWriter<kPassFacePieceCentres>(call, curvature, failure_key, state);
    case kPassCurvature:
      return ApplyFailureWriter<kPassCurvature>(call, curvature, failure_key, state);
    default:
      return RunOnCallStatus::kDone;
  }
}

RunOnCallStatus ApplyBlockSumToThreadIndicesOnGpu(std::uint32_t thread_block_count, std::uint64_t* total) {
  if (thread_block_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      SumThreadIndices,
      {.thread_block_count = thread_block_count, .thread_block_size = kThreadBlockSize},
      total
  );
}

RunOnCallStatus ApplyBlockMinimumOfLoneValueOnGpu(
    std::uint32_t thread_block_count,
    std::uint32_t lone_block,
    std::uint32_t lone_thread,
    std::uint64_t lone_value,
    std::uint64_t* smallest
) {
  if (thread_block_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      TakeLoneValueMinimum,
      {.thread_block_count = thread_block_count, .thread_block_size = kThreadBlockSize},
      lone_block,
      lone_thread,
      lone_value,
      std::numeric_limits<std::uint64_t>::max(),
      smallest
  );
}

RunOnCallStatus ReadLiquidSurfaceStackOnGpu(std::uint64_t* largest_bytes) {
  const std::array<cudaError_t, 13> errors = {
      ApplyLargerStack(ResetGpuState, largest_bytes),
      ApplyLargerStack(ClipCells, largest_bytes),
      ApplyLargerStack(ClipFacePieces, largest_bytes),
      ApplyLargerStack(CellEighths, largest_bytes),
      ApplyLargerStack(FacePieceCentres, largest_bytes),
      ApplyLargerStack(Curvature, largest_bytes),
      ApplyLargerStack(WriteFailureOfPass<kPassClipCells>, largest_bytes),
      ApplyLargerStack(WriteFailureOfPass<kPassClipFacePieces>, largest_bytes),
      ApplyLargerStack(WriteFailureOfPass<kPassCellEighths>, largest_bytes),
      ApplyLargerStack(WriteFailureOfPass<kPassFacePieceCentres>, largest_bytes),
      ApplyLargerStack(WriteFailureOfPass<kPassCurvature>, largest_bytes),
      ApplyLargerStack(SumThreadIndices, largest_bytes),
      ApplyLargerStack(TakeLoneValueMinimum, largest_bytes),
  };
  for (const cudaError_t error : errors) {
    if (error != cudaSuccess) {
      return ToRunOnCallStatus(error);
    }
  }
  return RunOnCallStatus::kDone;
}

}  // namespace fluidity::pressure
