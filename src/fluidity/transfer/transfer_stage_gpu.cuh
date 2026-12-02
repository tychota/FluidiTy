// The GPU plumbing that the GPU half of every transfer stage shares: the two copies, the reset of the status record
// and the read of a failure.
//
// Purpose: give the four `_gpu.cu` files (particles to grid, grid snapshot, grid to particles, cells from particles)
//   one copy of the steps that do not depend on the stage, so a fix to the failure read reaches every stage.
//
// Idea: every stage keeps one status record, whose failure key is lowered by atomic minimum. After a pass the CPU
//   reads the record; when it holds a failure key, one launch of the stage's own failure-write function lets the
//   thread that holds the key write its failure to a buffer of one entry, which the CPU reads. The launch is the
//   only part that differs between stages, so the stage passes it in as a function and this file does the rest.
//   Device code rules: no std::array and no host container; only plain pointers and the GpuArray of
//   base/gpu_launch.cuh.
//
// Owns:    ResetStatusRecord, CopyToGpu, CopyToCpu, ReadFailureThroughBuffer, ReadStatusRecordAndFailure
// Uses:    GpuArray, CheckGpuWork, ToRunOnCallStatus (base/gpu_launch.cuh), RunOnCallStatus (base/run_on_call.h),
//          kNoFailureKey and TransferStatusRecord (transfer/transfer_status_record.h), TransferFailure and
//          TransferError (transfer/transfer_error.h), kInternalFaultFailureKey (transfer/particles_to_grid_steps.h)
// Used by: the four stages' `_gpu.cu` files (ReadStatusRecordAndFailure by all but the snapshots, which read their
//          own record); private to the module, never a `.h` or `.cc` file
// Read:    docs/method-paper/fluidity-method.typ <sec-transfer>

#pragma once

#include <cuda_runtime.h>

#include <concepts>
#include <cstddef>
#include <cstdint>

#include "fluidity/base/gpu_launch.cuh"
#include "fluidity/base/run_on_call.h"
#include "fluidity/transfer/particles_to_grid_steps.h"
#include "fluidity/transfer/transfer_error.h"
#include "fluidity/transfer/transfer_status_record.h"

namespace fluidity::transfer {

// The status record starts a call at no failure and zero counts, one thread.
inline __global__ void ResetStatusRecord(TransferStatusRecord* status_record) {
  *status_record = TransferStatusRecord{};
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

// Reads the failure of `failure_key` to *failure through a buffer of one entry on the GPU. `launch_failure_write` takes
// the buffer's pointer, starts the stage's failure-write function, waits, and returns the status of the start: the
// thread that holds the key writes its failure to the buffer. A key that no thread holds (no input gives one) leaves
// kInternalFault in *failure, and `launch_failure_write` is not called.
template <std::invocable<TransferFailure*> LaunchFailureWrite>
RunOnCallStatus ReadFailureThroughBuffer(
    std::uint64_t failure_key,
    TransferFailure* failure,
    LaunchFailureWrite&& launch_failure_write
) {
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
  if (const RunOnCallStatus started = launch_failure_write(failure_buffer.values());
      started != RunOnCallStatus::kDone) {
    return started;
  }
  if (const RunOnCallStatus copied = CopyToCpu(failure, failure_buffer.values(), 1); copied != RunOnCallStatus::kDone) {
    return copied;
  }
  return failure_buffer.Free();
}

// Waits for the GPU, reads the status record on the GPU to *record and, when it holds a failure, returns
// `read_failure_of_key(record->failure_key)`: the status of reading that failure to the stage's answer.
template <std::invocable<std::uint64_t> ReadFailureOfKey>
RunOnCallStatus ReadStatusRecordAndFailure(
    const TransferStatusRecord* status_record,
    TransferStatusRecord* record,
    ReadFailureOfKey&& read_failure_of_key
) {
  if (const RunOnCallStatus waited = CheckGpuWork(); waited != RunOnCallStatus::kDone) {
    return waited;
  }
  if (const RunOnCallStatus read = CopyToCpu(record, status_record, 1); read != RunOnCallStatus::kDone) {
    return read;
  }
  if (record->failure_key == kNoFailureKey) {
    return RunOnCallStatus::kDone;
  }
  return read_failure_of_key(record->failure_key);
}

}  // namespace fluidity::transfer
