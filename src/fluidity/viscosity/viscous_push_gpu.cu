// The GPU half of the viscous push on the solids. The declarations, and why the loops are as they are, are in
// viscosity/viscous_push_gpu.h.

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>

#include "fluidity/base/gpu_launch.cuh"
#include "fluidity/base/run_on_call.h"
#include "fluidity/viscosity/viscosity_pass_steps.h"
#include "fluidity/viscosity/viscosity_status_record.h"
#include "fluidity/viscosity/viscous_push_gpu.h"
#include "fluidity/viscosity/viscous_push_steps.h"

namespace fluidity::viscosity {
namespace {

// One thread for each cell block: its partials, and the key of its first point that is not finite.
__global__ void ApplyPushOfBlocks(const ViscosityPassCall call, double* partials, ViscosityStatusRecord* record) {
  const GridStride stride = ComputeGridStride();
  const std::uint64_t block_length = std::uint64_t{call.solid_stride} * kPushValuesOfSolid;
  for (std::size_t item = stride.first_item; item < call.block_count; item += stride.item_step) {
    const auto block = static_cast<std::uint32_t>(item);
    const std::uint64_t failure_key = ApplyPushBlockAt(call, block, partials + (std::uint64_t{block} * block_length));
    if (failure_key != kNoFailureKey) {
      atomicMin(ToAtomicUint64(&record->failure_key), failure_key);
    }
  }
}

// One thread for each of the six numbers of each solid: the tree sum of its partials, and the key of a value that is
// not finite.
__global__ void ApplyPushOfValues(
    const ViscosityPassCall call,
    const double* partials,
    double* push_values,
    std::uint32_t value_count,
    ViscosityStatusRecord* record
) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < value_count; item += stride.item_step) {
    const std::uint64_t failure_key = ApplyPushValueAt(call, partials, push_values, static_cast<std::uint32_t>(item));
    if (failure_key != kNoFailureKey) {
      atomicMin(ToAtomicUint64(&record->failure_key), failure_key);
    }
  }
}

__global__ void WriteFailureOfKey(
    const ViscosityPassCall call,
    const double* partials,
    std::uint64_t failure_key,
    ViscosityStatusRecord* record
) {
  record->failure = FindPushFailureOfKey(call, partials, failure_key);
}

}  // namespace

RunOnCallStatus ApplyPushBlocksOnGpu(const ViscosityPassCall& call, double* partials, ViscosityStatusRecord* record) {
  if (call.block_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      ApplyPushOfBlocks,
      ComputeLaunchSize(call.block_count),
      call,
      partials,
      record
  );
}

RunOnCallStatus ApplyPushValuesOnGpu(
    const ViscosityPassCall& call,
    const double* partials,
    double* push_values,
    std::uint32_t solid_count,
    ViscosityStatusRecord* record
) {
  const std::uint32_t value_count = solid_count * kPushValuesOfSolid;
  if (value_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      ApplyPushOfValues,
      ComputeLaunchSize(value_count),
      call,
      partials,
      push_values,
      value_count,
      record
  );
}

RunOnCallStatus WritePushFailureOnGpu(
    const ViscosityPassCall& call,
    const double* partials,
    std::uint64_t failure_key,
    ViscosityStatusRecord* record
) {
  return ApplyGpuFunctionAndWaitOnFailure(WriteFailureOfKey, kOneThread, call, partials, failure_key, record);
}

RunOnCallStatus ReadViscousPushStackOnGpu(std::uint64_t* largest_bytes) {
  const std::array<cudaError_t, 3> errors = {
      ApplyLargerStack(ApplyPushOfBlocks, largest_bytes),
      ApplyLargerStack(ApplyPushOfValues, largest_bytes),
      ApplyLargerStack(WriteFailureOfKey, largest_bytes),
  };
  for (const cudaError_t error : errors) {
    if (error != cudaSuccess) {
      return ToRunOnCallStatus(error);
    }
  }
  return RunOnCallStatus::kDone;
}

}  // namespace fluidity::viscosity
