// The GPU half of the carried pressure, private to pressure/: the declarations of what pressure/carried_pressure_gpu.cu
// defines.
//
// Purpose: let pressure/carried_pressure_cpu.cc run ComputeCarriedPressure on the GPU without including a CUDA header.
//
// Idea: the CPU half has checked the call and found that the grid and the arrays live on the GPU. The function here is
//   the launches: one thread for each cell place of the range, a thin loop over the per-item function of
//   pressure/carried_pressure_steps.h. Each thread reads the committed arrays, which no thread writes, and writes only
//   its own cell place of the carried pressure, so no value depends on the order of the threads and no sum is made
//   between threads. The first failure is kept with an integer atomic minimum of its failure key in a status record, so
//   it does not depend on the order of the threads either; no floating-point atomic is used. The status record and the
//   failure live in one GPU allocation of kCarriedPressureGpuStateBytes, the GPU state, that the call takes and frees
//   itself. Only that state comes back, once after the carrying pass and once more when a cell failed: one more launch
//   lets the thread that holds the smallest key write its failure. This header is used only when GPU code is compiled
//   in, so the CPU file names it only under `#if defined(FLUIDITY_HAS_GPU)`. It uses the C++20 subset and includes no
//   CPU-only header.
//
// Stack: ptxas (-Xptxas=-v, release build, the build log of the CUDA container) gave the GPU functions of
//   pressure/carried_pressure_gpu.cu these stack frames, in bytes for each thread (sm_86, sm_89 and sm_120 alike):
//   CarryPressureOfRange 200, WriteFailureOfCarriedPressure 200 and ResetGpuState 0. No function spills.
//   kCarriedPressureStackBytes is the largest, 200 bytes per thread, under the driver's default stack of 1,024 bytes,
//   so no launch asks the driver for a larger stack.
//
// Owns:    CarriedPressureOnGpu, kCarriedPressureGpuStateBytes, kCarriedPressureStackBytes,
//          ReadCarriedPressureStackOnGpu
// Uses:    RunOnCallStatus (base/run_on_call.h), CarriedPressureCall (pressure/carried_pressure_steps.h),
//          PressureFailure (pressure/pressure_error.h)
// Used by: pressure/carried_pressure_cpu.cc, the GPU test of the carried pressure, and
//          pressure/carried_pressure_gpu.cu, which defines them
// Read:    docs/method-paper/fluidity-method.typ <sec-pressure>

#pragma once

#include <cstdint>

#include "fluidity/base/run_on_call.h"
#include "fluidity/pressure/carried_pressure_steps.h"
#include "fluidity/pressure/pressure_error.h"

namespace fluidity::pressure {

// Bytes. The one GPU allocation of a call: the 16-byte status record and the 32-byte failure. The .cu file checks it.
inline constexpr std::uint64_t kCarriedPressureGpuStateBytes = 48;

// Writes the carried pressure of every active cell of call.blocks on the GPU and tells what it found.
//
// Method: 1 Allocate the GPU state and set it to no failure. 2 One thread for each cell place of call.blocks runs
//   ApplyCarriedPressureAt and offers a failure's key to the status record with an integer atomic minimum. 3 Wait for
//   the GPU and read the state; when a cell failed, one more launch lets the thread that holds the smallest key write
//   its failure to the state, which is read again. A range with no block launches nothing.
// Requires: call.tables and every array of the call are GPU memory of one grid; call.blocks lies inside the grid's
//   blocks; call.step_duration and call.fallback_pressure are finite and step_duration is not negative.
// Returns kDone when *failure holds the outcome (a failing cell is an outcome, not a failed call; error kNone when
// there is none), kOutOfMemory when the GPU state could not be allocated, kCallFailed when a launch or a copy failed.
// *failure is unspecified unless the status is kDone.
RunOnCallStatus CarriedPressureOnGpu(const CarriedPressureCall& call, PressureFailure* failure);

// The local bytes per thread that the stack paragraph of this file's header states, and that the GPU test pins: the
// largest local memory any GPU function of CarriedPressureOnGpu may keep. Bytes.
inline constexpr std::uint64_t kCarriedPressureStackBytes = 200;

// Raises *largest_bytes to the most local memory per thread that any GPU function of CarriedPressureOnGpu keeps, as the
// compiler sized it (cudaFuncGetAttributes, localSizeBytes): the state reset, the carrying pass and the failure write.
// Requires: largest_bytes is not null. Fails: kCallFailed  a query failed; all three reads run before any error is
// checked, so *largest_bytes is then raised by every read that succeeded, including those after the failing one
RunOnCallStatus ReadCarriedPressureStackOnGpu(std::uint64_t* largest_bytes);

}  // namespace fluidity::pressure
