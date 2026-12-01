// The GPU half of the two grid snapshot stages, private to transfer/: the functions declared in
// transfer/grid_snapshot_gpu.h.
//
// Thin grid-stride loops over the per-item functions of transfer/grid_snapshot_steps.h, which a CPU test runs over
// every thread of a launch in launch order and in reverse. Each thread writes only the entries its item names: the five
// values of its own face place (copy pass), or the entries of its own plate side at its own face place (fill pass). The
// one operation between threads is the integer atomic minimum of the failure key in the status record, so the values do
// not depend on the order of the threads. No floating-point value is summed between threads. After the first failure,
// one more launch lets the thread that holds the smallest key write its failure to a buffer of one entry, which the CPU
// reads once. Launches, the wait and statuses go through base/gpu_launch.cuh. Every call uses the default stream, so
// the fill pass sees every value the copy pass saved.
//
// Rounding: the fills are the CPU's code (ComputeFill) compiled for the GPU with --fmad=false (no fused multiply-add),
// as the CPU builds forbid contraction, so the fields equal the CPU's bit for bit.
//
// Stack: the frame of each GPU function is in transfer/grid_snapshot_gpu.h, measured by ptxas (the build log of the
// CUDA container). A fill thread keeps the most, as the fit and the face search of ComputeFill are its locals. Read:
// docs/method-paper/fluidity-method.typ <sec-transfer>

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>

#include "fluidity/base/gpu_launch.cuh"
#include "fluidity/base/run_on_call.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/transfer/grid_snapshot_gpu.h"
#include "fluidity/transfer/grid_snapshot_steps.h"
#include "fluidity/transfer/transfer_error.h"
#include "fluidity/transfer/transfer_settings.h"
#include "fluidity/transfer/transfer_status_record.h"

namespace fluidity::transfer {
namespace {

// The status record starts a call at no failure and zero counts, one thread.
__global__ void ResetStatusRecord(TransferStatusRecord* status_record) {
  *status_record = TransferStatusRecord{};
}

// The copy pass: one thread for each face place of the grid saves that place's values.
__global__ void SaveFaceValuesOfGrid(const GridSnapshotCall call, std::uint64_t place_count) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t place = stride.first_item; place < place_count; place += stride.item_step) {
    ApplyFaceCopyAt(call, place);
  }
}

// The fill pass: one thread for each plate side of each face place of the range writes that side's entries and offers a
// failure's key.
__global__ void
FillSidesOfRange(const GridSnapshotCall call, std::uint64_t item_count, TransferStatusRecord* status_record) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < item_count; item += stride.item_step) {
    const TransferFailure failure = ApplyFillAt(call, item);
    if (failure.error != TransferError::kNone) {
      atomicMin(ToAtomicUint64(&status_record->failure_key), ComputeFillFailureKey(call, item));
    }
  }
}

// The failure of the fill item whose key is `failure_key`: its thread writes it to *failure_out. The threads recompute
// their items and write the same entries again.
__global__ void WriteFailureOfFill(
    const GridSnapshotCall call,
    std::uint64_t item_count,
    std::uint64_t failure_key,
    TransferFailure* failure_out
) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < item_count; item += stride.item_step) {
    const TransferFailure failure = ApplyFillFailureIfKeyMatches(call, item, failure_key);
    if (failure.error != TransferError::kNone) {
      *failure_out = failure;
    }
  }
}

// Copies `count` values from CPU memory to GPU memory.
template <typename Value>
RunOnCallStatus CopyToGpu(Value* gpu_values, const Value* cpu_values, std::size_t count) {
  return ToRunOnCallStatus(cudaMemcpy(gpu_values, cpu_values, sizeof(Value) * count, cudaMemcpyHostToDevice));
}

// Copies `count` values from GPU memory to CPU memory. The copy waits for the GPU, so it also reports an error of the
// work before it.
template <typename Value>
RunOnCallStatus CopyToCpu(Value* cpu_values, const Value* gpu_values, std::size_t count) {
  return ToRunOnCallStatus(cudaMemcpy(cpu_values, gpu_values, sizeof(Value) * count, cudaMemcpyDeviceToHost));
}

// The number of face places of every block of the grid.
std::uint64_t ComputeGridPlaceCount(const GridSnapshotCall& call) {
  return std::uint64_t{call.tables.block_count} * static_cast<std::uint64_t>(grid::kFacePlacesPerBlock);
}

// The number of fill items of the range: each face place of its blocks and each side number below kMaxSidesAtFace.
std::uint64_t ComputeFillItemCount(const GridSnapshotCall& call) {
  return std::uint64_t{call.blocks.block_count} * static_cast<std::uint64_t>(grid::kFacePlacesPerBlock)
      * static_cast<std::uint64_t>(kMaxSidesAtFace);
}

// Reads the failure of `failure_key` to *failure: one launch lets the thread that holds the key write it to a buffer of
// one entry, which is read. A key that no thread holds (no input gives one) leaves kInternalFault.
RunOnCallStatus ReadFailureOfKey(const GridSnapshotCall& call, std::uint64_t failure_key, TransferFailure* failure) {
  *failure = TransferFailure{.error = TransferError::kInternalFault};
  if (failure_key == kInternalFaultFailureKey) {
    return RunOnCallStatus::kDone;
  }
  GpuArray<TransferFailure> failure_buffer;
  if (const RunOnCallStatus built = failure_buffer.Build(1); built != RunOnCallStatus::kDone) {
    return built;
  }
  if (const RunOnCallStatus copied = CopyToGpu(failure_buffer.values(), failure, 1); copied != RunOnCallStatus::kDone) {
    return copied;
  }
  const std::uint64_t item_count = ComputeFillItemCount(call);
  if (const RunOnCallStatus started = ApplyGpuFunctionAndWaitOnFailure(
          WriteFailureOfFill,
          ComputeLaunchSize(item_count),
          call,
          item_count,
          failure_key,
          failure_buffer.values()
      );
      started != RunOnCallStatus::kDone) {
    return started;
  }
  if (const RunOnCallStatus copied = CopyToCpu(failure, failure_buffer.values(), 1); copied != RunOnCallStatus::kDone) {
    return copied;
  }
  return failure_buffer.Free();
}

}  // namespace

RunOnCallStatus
GridSnapshotOnGpu(const GridSnapshotCall& call, TransferStatusRecord* status_record, TransferFailure* failure) {
  // Steps: 1 reset the record  2 copy pass  3 fill pass  4 read the outcome
  *failure = TransferFailure{};
  // Step 1.
  if (const RunOnCallStatus reset = ApplyGpuFunction(ResetStatusRecord, kOneThread, status_record);
      reset != RunOnCallStatus::kDone) {
    return reset;
  }

  // Step 2: every face place of the grid.
  const std::uint64_t place_count = ComputeGridPlaceCount(call);
  if (place_count != 0) {
    if (const RunOnCallStatus started =
            ApplyGpuFunctionAndWaitOnFailure(SaveFaceValuesOfGrid, ComputeLaunchSize(place_count), call, place_count);
        started != RunOnCallStatus::kDone) {
      return started;
    }
  }

  // Step 3: the fill items of the range.
  const std::uint64_t item_count = ComputeFillItemCount(call);
  if (item_count != 0) {
    if (const RunOnCallStatus started = ApplyGpuFunctionAndWaitOnFailure(
            FillSidesOfRange,
            ComputeLaunchSize(item_count),
            call,
            item_count,
            status_record
        );
        started != RunOnCallStatus::kDone) {
      return started;
    }
  }

  // Step 4: wait for the GPU, read the record and, when a fill failed, the failure.
  if (const RunOnCallStatus waited = CheckGpuWork(); waited != RunOnCallStatus::kDone) {
    return waited;
  }
  TransferStatusRecord record;
  if (const RunOnCallStatus read = CopyToCpu(&record, status_record, 1); read != RunOnCallStatus::kDone) {
    return read;
  }
  if (record.failure_key == kNoFailureKey) {
    return RunOnCallStatus::kDone;
  }
  return ReadFailureOfKey(call, record.failure_key, failure);
}

RunOnCallStatus ReadGridSnapshotStackOnGpu(std::uint64_t* largest_bytes) {
  const std::array<cudaError_t, 4> errors = {
      ApplyLargerStack(ResetStatusRecord, largest_bytes),
      ApplyLargerStack(SaveFaceValuesOfGrid, largest_bytes),
      ApplyLargerStack(FillSidesOfRange, largest_bytes),
      ApplyLargerStack(WriteFailureOfFill, largest_bytes),
  };
  for (const cudaError_t error : errors) {
    if (error != cudaSuccess) {
      return ToRunOnCallStatus(error);
    }
  }
  return RunOnCallStatus::kDone;
}

}  // namespace fluidity::transfer
