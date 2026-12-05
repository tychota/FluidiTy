// The GPU half of the open-sea relaxation, private to pressure/: the functions declared in
// pressure/open_sea_relaxation_gpu.h.
//
// Thin grid-stride loops over the per-item functions of pressure/open_sea_relaxation_steps.h, which a CPU test runs
// over every thread of a launch in launch order and in reverse. Each thread reads and writes only the velocity of the
// face place its item names. The one operation between threads is the integer atomic minimum of the failure key in the
// status record, so the values do not depend on the order of the threads. No floating-point value is summed between
// threads. After the first failure, one more launch lets the thread that holds the smallest key write its failure to
// the state, which the CPU reads. The relaxation pass writes no failing face and the failure launch writes nothing
// else, so a face is never relaxed twice. Launches, the wait and statuses go through base/gpu_launch.cuh.
//
// Rounding: the relaxation is the CPU's code (ComputeRelaxedFace) compiled for the GPU with --fmad=false (no fused
// multiply-add), as the CPU builds forbid contraction. The wave's Cos, Sin, Exp and Tanh are the GPU's own functions,
// so the velocities of the open-sea zone may differ from the CPU's in the last bits.
//
// Stack: the frame of each GPU function is in pressure/open_sea_relaxation_gpu.h, measured by ptxas (the build log of
// the CUDA container). Read: docs/method-paper/fluidity-method.typ <sec-open-sea>

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>

#include "fluidity/base/gpu_launch.cuh"
#include "fluidity/base/run_on_call.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/pressure/open_sea_relaxation_gpu.h"
#include "fluidity/pressure/open_sea_relaxation_steps.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_status_record.h"

namespace fluidity::pressure {
namespace {

// What the call keeps on the GPU: the status record, and the failure that the failure launch writes. The failure starts
// as kInternalFault, so a key that no thread holds (no input gives one) reports a fault.
struct OpenSeaRelaxationGpuState {
  PressureStatusRecord status;
  PressureFailure failure;
};
static_assert(
    sizeof(OpenSeaRelaxationGpuState) == kOpenSeaRelaxationGpuStateBytes,
    "the header states the state's size"
);

// The state starts a call at no failure and zero counts, with the fault failure in place. One thread.
__global__ void ResetGpuState(OpenSeaRelaxationGpuState* state) {
  state->status = PressureStatusRecord{};
  state->failure = PressureFailure{.error = PressureError::kInternalFault};
}

// The relaxation pass: one thread for each face place of the range relaxes that face and offers a failure's key.
__global__ void
RelaxFacesOfRange(const OpenSeaRelaxationCall call, std::uint64_t item_count, OpenSeaRelaxationGpuState* state) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < item_count; item += stride.item_step) {
    const PressureFailure failure = ApplyRelaxationAt(call, item);
    if (failure.error != PressureError::kNone) {
      atomicMin(ToAtomicUint64(&state->status.failure_key), ComputeRelaxationFailureKey(call, item));
    }
  }
}

// The failure of the item whose key is `failure_key`: its thread writes it to state->failure. The threads recompute
// their items and write nothing else.
__global__ void WriteFailureOfRelaxation(
    const OpenSeaRelaxationCall call,
    std::uint64_t item_count,
    std::uint64_t failure_key,
    OpenSeaRelaxationGpuState* state
) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < item_count; item += stride.item_step) {
    const PressureFailure failure = FindRelaxationFailureIfKeyMatches(call, item, failure_key);
    if (failure.error != PressureError::kNone) {
      state->failure = failure;
    }
  }
}

// The number of relaxation items of the range: each face place of its blocks.
std::uint64_t ComputeItemCount(const OpenSeaRelaxationCall& call) {
  return std::uint64_t{call.blocks.block_count} * static_cast<std::uint64_t>(grid::kFacePlacesPerBlock);
}

// Copies the state on the GPU to CPU memory. The copy waits for the GPU, so it also reports an error of the work
// before it.
RunOnCallStatus CopyGpuStateToCpu(OpenSeaRelaxationGpuState* cpu_state, const OpenSeaRelaxationGpuState* gpu_state) {
  return ToRunOnCallStatus(cudaMemcpy(cpu_state, gpu_state, sizeof(OpenSeaRelaxationGpuState), cudaMemcpyDeviceToHost));
}

// Reads the failure of `failure_key` to *failure: one launch lets the thread that holds the key write it to the
// state, which are read again.
RunOnCallStatus ReadFailureOfKey(
    const OpenSeaRelaxationCall& call,
    std::uint64_t failure_key,
    OpenSeaRelaxationGpuState* gpu_state,
    PressureFailure* failure
) {
  const std::uint64_t item_count = ComputeItemCount(call);
  if (const RunOnCallStatus started = ApplyGpuFunctionAndWaitOnFailure(
          WriteFailureOfRelaxation,
          ComputeLaunchSize(item_count),
          call,
          item_count,
          failure_key,
          gpu_state
      );
      started != RunOnCallStatus::kDone) {
    return started;
  }
  OpenSeaRelaxationGpuState state;
  if (const RunOnCallStatus read = CopyGpuStateToCpu(&state, gpu_state); read != RunOnCallStatus::kDone) {
    return read;
  }
  *failure = state.failure;
  return RunOnCallStatus::kDone;
}

}  // namespace

RunOnCallStatus OpenSeaRelaxationOnGpu(const OpenSeaRelaxationCall& call, PressureFailure* failure) {
  // Steps: 1 allocate and reset the state  2 relaxation pass  3 read the outcome
  *failure = PressureFailure{};
  // Step 1.
  GpuArray<OpenSeaRelaxationGpuState> gpu_state;
  if (const RunOnCallStatus built = gpu_state.Build(1); built != RunOnCallStatus::kDone) {
    return built;
  }
  if (const RunOnCallStatus reset = ApplyGpuFunctionAndWaitOnFailure(ResetGpuState, kOneThread, gpu_state.values());
      reset != RunOnCallStatus::kDone) {
    return reset;
  }

  // Step 2: every face place of the range.
  const std::uint64_t item_count = ComputeItemCount(call);
  if (item_count != 0) {
    if (const RunOnCallStatus started = ApplyGpuFunctionAndWaitOnFailure(
            RelaxFacesOfRange,
            ComputeLaunchSize(item_count),
            call,
            item_count,
            gpu_state.values()
        );
        started != RunOnCallStatus::kDone) {
      return started;
    }
  }

  // Step 3: wait for the GPU, read the state and, when a face failed, the failure.
  if (const RunOnCallStatus waited = CheckGpuWork(); waited != RunOnCallStatus::kDone) {
    return waited;
  }
  OpenSeaRelaxationGpuState state;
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

RunOnCallStatus ReadOpenSeaRelaxationStackOnGpu(std::uint64_t* largest_bytes) {
  const std::array<cudaError_t, 3> errors = {
      ApplyLargerStack(ResetGpuState, largest_bytes),
      ApplyLargerStack(RelaxFacesOfRange, largest_bytes),
      ApplyLargerStack(WriteFailureOfRelaxation, largest_bytes),
  };
  for (const cudaError_t error : errors) {
    if (error != cudaSuccess) {
      return ToRunOnCallStatus(error);
    }
  }
  return RunOnCallStatus::kDone;
}

}  // namespace fluidity::pressure
