// The GPU half of the carried pressure, private to pressure/: the functions declared in
// pressure/carried_pressure_gpu.h.
//
// Thin grid-stride loops over the per-item functions of pressure/carried_pressure_steps.h, which a CPU test runs over
// every thread of a launch in launch order and in reverse. Each thread reads the committed arrays, which no thread
// writes, and writes only the carried pressure of the cell place its item names. The one operation between threads is
// the integer atomic minimum of the failure key in the status record, so the values do not depend on the order of the
// threads. No floating-point value is summed between threads. After the first failure, one more launch lets the thread
// that holds the smallest key write its failure to the state, which the CPU reads. The carrying pass writes no failing
// cell and the failure launch writes nothing else, so a cell is never written twice. Launches, the wait and statuses go
// through base/gpu_launch.cuh.
//
// Rounding: the carried pressure is the CPU's code (ComputeCarriedPressureOfCell) compiled for the GPU with
// --fmad=false (no fused multiply-add), as the CPU builds forbid contraction, so the pressures are the CPU's bytes. The
// GPU test nevertheless compares within 1e-12 of the array's largest magnitude, in case a build contracts.
//
// Stack: the frame of each GPU function is in pressure/carried_pressure_gpu.h, measured by ptxas (the build log of the
// CUDA container). Read: docs/method-paper/fluidity-method.typ <sec-pressure>

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>

#include "fluidity/base/gpu_launch.cuh"
#include "fluidity/base/run_on_call.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/pressure/carried_pressure_gpu.h"
#include "fluidity/pressure/carried_pressure_steps.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_status_record.h"

namespace fluidity::pressure {
namespace {

// What the call keeps on the GPU: the status record, and the failure that the failure launch writes. The failure starts
// as kInternalFault, so a key that no thread holds (no input gives one) reports a fault.
struct CarriedPressureGpuState {
  PressureStatusRecord status;
  PressureFailure failure;
};
static_assert(sizeof(CarriedPressureGpuState) == kCarriedPressureGpuStateBytes, "the header states the state's size");

// The state starts a call at no failure and zero counts, with the fault failure in place. One thread.
__global__ void ResetGpuState(CarriedPressureGpuState* state) {
  state->status = PressureStatusRecord{};
  state->failure = PressureFailure{.error = PressureError::kInternalFault};
}

// The carrying pass: one thread for each cell place of the range carries that cell's pressure and offers a failure's
// key.
__global__ void
CarryPressureOfRange(const CarriedPressureCall call, std::uint64_t item_count, CarriedPressureGpuState* state) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < item_count; item += stride.item_step) {
    const PressureFailure failure = ApplyCarriedPressureAt(call, item);
    if (failure.error != PressureError::kNone) {
      atomicMin(ToAtomicUint64(&state->status.failure_key), ComputeCarriedFailureKey(call, item));
    }
  }
}

// The failure of the item whose key is `failure_key`: its thread writes it to state->failure. The threads recompute
// their items and write nothing else.
__global__ void WriteFailureOfCarriedPressure(
    const CarriedPressureCall call,
    std::uint64_t item_count,
    std::uint64_t failure_key,
    CarriedPressureGpuState* state
) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < item_count; item += stride.item_step) {
    const PressureFailure failure = FindCarriedFailureIfKeyMatches(call, item, failure_key);
    if (failure.error != PressureError::kNone) {
      state->failure = failure;
    }
  }
}

// The number of carried items of the range: each cell place of its blocks.
std::uint64_t ComputeItemCount(const CarriedPressureCall& call) {
  return std::uint64_t{call.blocks.block_count} * static_cast<std::uint64_t>(grid::kCellPlacesPerBlock);
}

// Copies the state on the GPU to CPU memory. The copy waits for the GPU, so it also reports an error of the work
// before it.
RunOnCallStatus CopyGpuStateToCpu(CarriedPressureGpuState* cpu_state, const CarriedPressureGpuState* gpu_state) {
  return ToRunOnCallStatus(cudaMemcpy(cpu_state, gpu_state, sizeof(CarriedPressureGpuState), cudaMemcpyDeviceToHost));
}

// Reads the failure of `failure_key` to *failure: one launch lets the thread that holds the key write it to the
// state, which are read again.
RunOnCallStatus ReadFailureOfKey(
    const CarriedPressureCall& call,
    std::uint64_t failure_key,
    CarriedPressureGpuState* gpu_state,
    PressureFailure* failure
) {
  const std::uint64_t item_count = ComputeItemCount(call);
  if (const RunOnCallStatus started = ApplyGpuFunctionAndWaitOnFailure(
          WriteFailureOfCarriedPressure,
          ComputeLaunchSize(item_count),
          call,
          item_count,
          failure_key,
          gpu_state
      );
      started != RunOnCallStatus::kDone) {
    return started;
  }
  CarriedPressureGpuState state;
  if (const RunOnCallStatus read = CopyGpuStateToCpu(&state, gpu_state); read != RunOnCallStatus::kDone) {
    return read;
  }
  *failure = state.failure;
  return RunOnCallStatus::kDone;
}

}  // namespace

RunOnCallStatus CarriedPressureOnGpu(const CarriedPressureCall& call, PressureFailure* failure) {
  // Steps: 1 allocate and reset the state  2 carrying pass  3 read the outcome
  *failure = PressureFailure{};
  // Step 1.
  GpuArray<CarriedPressureGpuState> gpu_state;
  if (const RunOnCallStatus built = gpu_state.Build(1); built != RunOnCallStatus::kDone) {
    return built;
  }
  if (const RunOnCallStatus reset = ApplyGpuFunctionAndWaitOnFailure(ResetGpuState, kOneThread, gpu_state.values());
      reset != RunOnCallStatus::kDone) {
    return reset;
  }

  // Step 2: every cell place of the range.
  const std::uint64_t item_count = ComputeItemCount(call);
  if (item_count != 0) {
    if (const RunOnCallStatus started = ApplyGpuFunctionAndWaitOnFailure(
            CarryPressureOfRange,
            ComputeLaunchSize(item_count),
            call,
            item_count,
            gpu_state.values()
        );
        started != RunOnCallStatus::kDone) {
      return started;
    }
  }

  // Step 3: wait for the GPU, read the state and, when a cell failed, the failure.
  if (const RunOnCallStatus waited = CheckGpuWork(); waited != RunOnCallStatus::kDone) {
    return waited;
  }
  CarriedPressureGpuState state;
  if (const RunOnCallStatus read = CopyGpuStateToCpu(&state, gpu_state.values()); read != RunOnCallStatus::kDone) {
    return read;
  }
  if (state.status.failure_key == kNoFailureKey) {
    return gpu_state.Free();
  }
  if (state.status.failure_key == kInternalFaultFailureKey) {
    *failure = PressureFailure{.error = PressureError::kInternalFault};
    return gpu_state.Free();
  }
  if (const RunOnCallStatus read = ReadFailureOfKey(call, state.status.failure_key, gpu_state.values(), failure);
      read != RunOnCallStatus::kDone) {
    return read;
  }
  return gpu_state.Free();
}

RunOnCallStatus ReadCarriedPressureStackOnGpu(std::uint64_t* largest_bytes) {
  const std::array<cudaError_t, 3> errors = {
      ApplyLargerStack(ResetGpuState, largest_bytes),
      ApplyLargerStack(CarryPressureOfRange, largest_bytes),
      ApplyLargerStack(WriteFailureOfCarriedPressure, largest_bytes),
  };
  for (const cudaError_t error : errors) {
    if (error != cudaSuccess) {
      return ToRunOnCallStatus(error);
    }
  }
  return RunOnCallStatus::kDone;
}

}  // namespace fluidity::pressure
