// The per-thread stack of the viscosity GPU functions, private to viscosity/: the declarations of what
// viscosity/viscosity_stack_gpu.cu defines.
//
// Purpose: give BuildViscosityStackEstimate and BuildViscosityBuffers one number for the stack every viscosity GPU
//   function may need, and the two GPU calls they make with it.
//
// Idea: each GPU file of the module states the largest local memory per thread of its compiled functions
//   (k<Op>StackBytes, measured by ptxas, pinned by that file's GPU test). The driver keeps one stack size for every
//   resident thread of the context, so the module reserves the largest of them once, at setup, and no launch has to
//   grow it. kViscosityStackBytes takes that largest with std::max over the constants, so a later raise of one of
//   them is picked up here and in the estimate without another edit, and a later GPU file of the module adds its
//   constant to the list. The GPU test EveryFunctionFrame_AtMostTheEntry queries every function and pins that none
//   keeps more. The CPU test ViscosityStack.EntryIsAtLeastTheFrameOfEveryGpuFile pins the frames ptxas measured beside
//   the entry. The driver keeps one stack for the whole run, so the stack the pressure module reserves and this one
//   are not added: the larger of the two is what the driver holds.
//
// Owns:    kViscosityStackBytes, ReserveViscosityStackOnGpu, ComputeViscosityResidentThreadsOnGpu
// Uses:    RunOnCallStatus (base/run_on_call.h), kRatePointStackBytes (viscosity/rate_points_gpu.h),
//          kViscosityPassStackBytes (viscosity/viscosity_passes_gpu.h), kVelocitySolveStackBytes
//          (viscosity/velocity_solve_gpu.h), kJointSolveStackBytes (viscosity/solve_viscosity_and_pressure_gpu.h),
//          kViscousPushStackBytes (viscosity/viscous_push_gpu.h)
// Used by: viscosity/viscosity_memory_estimate.cc, viscosity/viscosity_buffers.cc, the GPU test of the stack, and
//          viscosity/viscosity_stack_gpu.cu, which defines the two calls
// Read:    docs/method-paper/fluidity-method.typ <sec-memory-estimate>

#pragma once

#include <algorithm>
#include <cstdint>

#include "fluidity/base/run_on_call.h"
#include "fluidity/viscosity/rate_points_gpu.h"
#include "fluidity/viscosity/solve_viscosity_and_pressure_gpu.h"
#include "fluidity/viscosity/velocity_solve_gpu.h"
#include "fluidity/viscosity/viscosity_passes_gpu.h"
#include "fluidity/viscosity/viscous_push_gpu.h"

namespace fluidity::viscosity {

// The local bytes per thread that the stack of the viscosity GPU functions is reserved for: the largest of the module's
// k<Op>StackBytes. Bytes.
inline constexpr std::uint64_t kViscosityStackBytes = std::max({
    kRatePointStackBytes,
    kViscosityPassStackBytes,
    kVelocitySolveStackBytes,
    kJointSolveStackBytes,
    kViscousPushStackBytes,
});

// Raises the per-thread stack of the current GPU to at least bytes_per_thread (cudaDeviceSetLimit with
// cudaLimitStackSize), taken from the driver now so that a GPU too full for it fails at setup. A stack already large
// enough is left as it is. The limit belongs to the GPU's context and the driver keeps it until the process ends.
// Fails: kOutOfMemory  the GPU could not provide the stack; the error is cleared, so the next GPU call does not see it
//        kCallFailed   another query or the setting failed, or the GPU gave a smaller stack than asked
RunOnCallStatus ReserveViscosityStackOnGpu(std::uint64_t bytes_per_thread);

// Reads the threads the current GPU can hold at once: maxThreadsPerMultiProcessor x multiProcessorCount, the number of
// threads the driver keeps a stack for.
// Requires: resident_threads is not null.
// Fails: kCallFailed  a query failed; *resident_threads is then unchanged
RunOnCallStatus ComputeViscosityResidentThreadsOnGpu(std::uint64_t* resident_threads);

}  // namespace fluidity::viscosity
