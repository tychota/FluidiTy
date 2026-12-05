// The GPU half of the open-sea relaxation, private to pressure/: the declarations of what
// pressure/open_sea_relaxation_gpu.cu defines.
//
// Purpose: let pressure/open_sea_relaxation_cpu.cc run ApplyOpenSeaRelaxation on the GPU without including a CUDA
//   header.
//
// Idea: the CPU half has checked the call and found that the grid and the face velocity live on the GPU. The function
//   here is the launches: one thread for each face place of the range, a thin loop over the per-item function of
//   pressure/open_sea_relaxation_steps.h. Each thread reads and writes only its own face place, so no value depends on
//   the order of the threads. The first failure is kept with an integer atomic minimum of its failure key in a status
//   record, so it does not depend on the order of the threads either; no floating-point atomic is used. The status
//   record and the failure live in one GPU allocation of kOpenSeaRelaxationGpuStateBytes, the GPU state, that the call
//   takes and frees itself, since ApplyOpenSeaRelaxation has no buffers of the module to lend one. Only that state
//   comes back, once after the relaxation pass and once more when a face failed: one more launch lets the thread that
//   holds the smallest key write its failure. This header is used only when GPU code is compiled in, so the CPU file
//   names it only under `#if defined(FLUIDITY_HAS_GPU)`. It uses the C++20 subset and includes no CPU-only header.
//
// Stack: ptxas (-Xptxas=-v, release build, the build log of the CUDA container, CUDA 13.4.1) gave the GPU functions of
//   pressure/open_sea_relaxation_gpu.cu these stack frames, in bytes for each thread (sm_86, sm_89 and sm_120 alike):
//   RelaxFacesOfRange (the relaxation pass) 40, WriteFailureOfRelaxation 40 and ResetGpuState 0.
//   kOpenSeaRelaxationStackBytes is the largest, 40 bytes per thread, less than the driver's default stack of 1,024
//   bytes, so no launch asks the driver for a larger stack.
//
// Owns:    OpenSeaRelaxationOnGpu, kOpenSeaRelaxationGpuStateBytes, kOpenSeaRelaxationStackBytes,
//          ReadOpenSeaRelaxationStackOnGpu
// Uses:    RunOnCallStatus (base/run_on_call.h), OpenSeaRelaxationCall (pressure/open_sea_relaxation_steps.h),
//          PressureFailure (pressure/pressure_error.h)
// Used by: pressure/open_sea_relaxation_cpu.cc, the GPU test of the relaxation, and
// pressure/open_sea_relaxation_gpu.cu,
//          which defines them
// Read:    docs/method-paper/fluidity-method.typ <sec-open-sea>

#pragma once

#include <cstdint>

#include "fluidity/base/run_on_call.h"
#include "fluidity/pressure/open_sea_relaxation_steps.h"
#include "fluidity/pressure/pressure_error.h"

namespace fluidity::pressure {

// Bytes. The one GPU allocation of a call: the 16-byte status record and the 32-byte failure. The .cu file checks it.
inline constexpr std::uint64_t kOpenSeaRelaxationGpuStateBytes = 48;

// Relaxes the faces of call.blocks on the GPU and tells what it found.
//
// Method: 1 Allocate the GPU state and set it to no failure. 2 One thread for each face place of call.blocks runs
//   ApplyRelaxationAt and offers a failure's key to the status record with an integer atomic minimum. 3 Wait for the
//   GPU and read the state; when a face failed, one more launch lets the thread that holds the smallest key write its
//   failure to the state, which is read again. A range with no block launches nothing.
// Requires: call.tables, call.face_velocity and the pointers of call.wave are GPU memory of one grid; call.blocks lies
//   inside the grid's blocks; call.step_duration is not negative and finite.
// Returns kDone when *failure holds the outcome (a failing face is an outcome, not a failed call; error kNone when
// there is none), kOutOfMemory when the GPU state could not be allocated, kCallFailed when a launch or a copy failed.
// *failure is unspecified unless the status is kDone.
RunOnCallStatus OpenSeaRelaxationOnGpu(const OpenSeaRelaxationCall& call, PressureFailure* failure);

// The local bytes per thread that the stack paragraph of this file's header states, and that the GPU test pins: the
// largest local memory any GPU function of OpenSeaRelaxationOnGpu may keep. Bytes.
inline constexpr std::uint64_t kOpenSeaRelaxationStackBytes = 40;

// Raises *largest_bytes to the most local memory per thread that any GPU function of OpenSeaRelaxationOnGpu keeps, as
// the compiler sized it (cudaFuncGetAttributes, localSizeBytes): the state reset, the relaxation pass and the failure
// write. Requires: largest_bytes is not null. Fails: kCallFailed  a query failed; all three reads run before any error
// is checked, so *largest_bytes is then raised
//        by every read that succeeded, including those after the failing one
RunOnCallStatus ReadOpenSeaRelaxationStackOnGpu(std::uint64_t* largest_bytes);

}  // namespace fluidity::pressure
