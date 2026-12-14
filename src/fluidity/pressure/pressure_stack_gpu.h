// The per-thread stack of the pressure GPU functions, private to pressure/: the declarations of what
// pressure/pressure_stack_gpu.cu defines.
//
// Purpose: give BuildPressureStackEstimate and BuildPressureBuffers one number for the stack every pressure GPU
//   function may need, and the two GPU calls they make with it.
//
// Idea: each GPU file of the module states the largest local memory per thread of its compiled functions
//   (k<Op>StackBytes, measured by ptxas, pinned by that file's GPU test). The driver keeps one stack size for every
//   resident thread of the context, so the module reserves the largest of them once, at setup, and no launch has to
//   grow it. kPressureStackBytes takes that largest with std::max over the constants, so a later raise of one of them
//   is picked up here and in the estimate without another edit. The GPU test EveryFunctionFrame_AtMostTheEntry queries
//   every function and pins that none keeps more. ptxas gives each file the frame its constant states, the
//   largest over sm_86, sm_89 and sm_120 (sm_86 and sm_89 for the two largest files, whose sm_120 frames are smaller;
//   the largest, 2,960 bytes, is liquid_surface_gpu.cu), and the CPU test
//   PressureStack.EntryIsAtLeastTheFrameOfEveryGpuFile pins those numbers beside the entry.
//
// Owns:    kPressureStackBytes, ReservePressureStackOnGpu, ComputePressureResidentThreadsOnGpu
// Uses:    RunOnCallStatus (base/run_on_call.h), the k<Op>StackBytes of the twelve pressure GPU headers
// Used by: pressure/pressure_memory_estimate.cc, pressure/pressure_buffers_cpu.cc, the GPU test of the stack, and
//          pressure/pressure_stack_gpu.cu, which defines the two calls
// Read:    docs/method-paper/fluidity-method.typ <sec-memory-estimate>

#pragma once

#include <algorithm>
#include <cstdint>

#include "fluidity/base/run_on_call.h"
#include "fluidity/pressure/air_pockets_gpu.h"
#include "fluidity/pressure/carried_pressure_gpu.h"
#include "fluidity/pressure/distance_to_surface_gpu.h"
#include "fluidity/pressure/liquid_surface_gpu.h"
#include "fluidity/pressure/material_boundary_gpu.h"
#include "fluidity/pressure/open_sea_relaxation_gpu.h"
#include "fluidity/pressure/pressure_equations_gpu.h"
#include "fluidity/pressure/pressure_ladder_gpu.h"
#include "fluidity/pressure/pressure_solve_gpu.h"
#include "fluidity/pressure/solve_batches_gpu.h"
#include "fluidity/pressure/solve_pieces_gpu.h"
#include "fluidity/pressure/volume_correction_gpu.h"

namespace fluidity::pressure {

// The local bytes per thread that the stack of the pressure GPU functions is reserved for: the largest of the module's
// k<Op>StackBytes. Bytes.
inline constexpr std::uint64_t kPressureStackBytes = std::max({
    kCarriedPressureStackBytes,
    kVolumeCorrectionStackBytes,
    kLadderStackBytes,
    kOpenSeaRelaxationStackBytes,
    kDistanceToSurfaceStackBytes,
    kLiquidSurfaceStackBytes,
    kMaterialBoundaryStackBytes,
    kEquationStackBytes,
    kAirPocketStackBytes,
    kSolveStackBytes,
    kPressureSolveStackBytes,
    kSolveBatchesStackBytes,
});

// Raises the per-thread stack of the current GPU to at least bytes_per_thread (cudaDeviceSetLimit with
// cudaLimitStackSize), taken from the driver now so that a GPU too full for it fails at setup. A stack already large
// enough is left as it is. The limit belongs to the GPU's context and the driver keeps it until the process ends.
// Fails: kOutOfMemory  the GPU could not provide the stack; the error is cleared, so the next GPU call does not see it
//        kCallFailed   another query or the setting failed, or the GPU gave a smaller stack than asked
RunOnCallStatus ReservePressureStackOnGpu(std::uint64_t bytes_per_thread);

// Reads the threads the current GPU can hold at once: maxThreadsPerMultiProcessor x multiProcessorCount, the number of
// threads the driver keeps a stack for.
// Requires: resident_threads is not null.
// Fails: kCallFailed  a query failed; *resident_threads is then unchanged
RunOnCallStatus ComputePressureResidentThreadsOnGpu(std::uint64_t* resident_threads);

}  // namespace fluidity::pressure
