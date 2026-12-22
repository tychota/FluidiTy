// The GPU calls of the viscosity stack, private to viscosity/: the functions declared in
// viscosity/viscosity_stack_gpu.h.
//
// Both are plain CUDA runtime queries and one setting of the context's stack limit; no function here launches
// anything. They go through base/gpu_launch.cuh for the error mapping.
// Read: docs/method-paper/fluidity-method.typ <sec-memory-estimate>

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "fluidity/base/gpu_launch.cuh"
#include "fluidity/base/run_on_call.h"
#include "fluidity/viscosity/viscosity_stack_gpu.h"

namespace fluidity::viscosity {

RunOnCallStatus ReserveViscosityStackOnGpu(std::uint64_t bytes_per_thread) {
  // Steps: 1 the stack now  2 raise it  3 check what the driver gave
  // Step 1.
  std::size_t current_bytes = 0;
  if (const cudaError_t error = cudaDeviceGetLimit(&current_bytes, cudaLimitStackSize); error != cudaSuccess) {
    return ToRunOnCallStatus(error);
  }
  if (current_bytes >= bytes_per_thread) {
    return RunOnCallStatus::kDone;
  }
  // Step 2: the driver takes the memory now, so a GPU too full to hold it says so here.
  const cudaError_t set_error = cudaDeviceSetLimit(cudaLimitStackSize, static_cast<std::size_t>(bytes_per_thread));
  if (set_error == cudaErrorMemoryAllocation) {
    // Not a sticky error: reading it clears it, so the next GPU call does not report it again.
    static_cast<void>(cudaGetLastError());
    return RunOnCallStatus::kOutOfMemory;
  }
  if (set_error != cudaSuccess) {
    return ToRunOnCallStatus(set_error);
  }
  // Step 3: the driver may round the value; it must not be below what the functions need.
  std::size_t given_bytes = 0;
  if (const cudaError_t error = cudaDeviceGetLimit(&given_bytes, cudaLimitStackSize); error != cudaSuccess) {
    return ToRunOnCallStatus(error);
  }
  return given_bytes >= bytes_per_thread ? RunOnCallStatus::kDone : RunOnCallStatus::kCallFailed;
}

RunOnCallStatus ComputeViscosityResidentThreadsOnGpu(std::uint64_t* resident_threads) {
  int device = 0;
  if (const cudaError_t error = cudaGetDevice(&device); error != cudaSuccess) {
    return ToRunOnCallStatus(error);
  }
  int threads_per_multiprocessor = 0;
  if (const cudaError_t error =
          cudaDeviceGetAttribute(&threads_per_multiprocessor, cudaDevAttrMaxThreadsPerMultiProcessor, device);
      error != cudaSuccess) {
    return ToRunOnCallStatus(error);
  }
  int multiprocessor_count = 0;
  if (const cudaError_t error = cudaDeviceGetAttribute(&multiprocessor_count, cudaDevAttrMultiProcessorCount, device);
      error != cudaSuccess) {
    return ToRunOnCallStatus(error);
  }
  *resident_threads =
      static_cast<std::uint64_t>(threads_per_multiprocessor) * static_cast<std::uint64_t>(multiprocessor_count);
  return RunOnCallStatus::kDone;
}

}  // namespace fluidity::viscosity
