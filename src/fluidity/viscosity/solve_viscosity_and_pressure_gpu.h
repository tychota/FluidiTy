// The GPU half of the joint solve of viscosity and pressure, private to viscosity/: the declarations of what
// viscosity/solve_viscosity_and_pressure_gpu.cu defines.
//
// Purpose: let viscosity/solve_viscosity_and_pressure_cpu.cc start the steps of the outer loop that are not the inner
//   solve (the connection scale, the base momentum, the direction of a correction, the orthonormal pair, the step and
//   the move of the pressure) on arrays that live on the GPU without including a CUDA header.
//
// Idea: as viscosity/velocity_solve_gpu.h: the function here is one launch, a thin grid-stride loop over the per-thread
//   step of viscosity/solve_viscosity_and_pressure_steps.h, which a CPU test runs over every thread of a launch in
//   launch order and in reverse. Each thread writes only its own item, no sum crosses threads and no floating-point
//   atomic is used; the one atomic is the integer minimum of the failure key in the control record. The launches run on
//   the default stream and return at once. This header is used only when GPU code is compiled in, so the CPU file names
//   it only under `#if defined(FLUIDITY_HAS_GPU)`. It uses the C++20 subset and includes no CPU-only header.
//
// Stack: ptxas (-Xptxas=-v, release build, the build log of the CUDA container) gives the GPU function of
//   viscosity/solve_viscosity_and_pressure_gpu.cu a stack frame for each thread. kJointSolveStackBytes is its size. The
//   first value below is an estimate, not a measurement: the one-thread steps sum the block partials with
//   math::TreeSumOf, which keeps 64 doubles (512 bytes) on the stack, and the CUDA check measures the frame and the
//   constant is then set to the measurement. viscosity/viscosity_stack_gpu.h takes the largest of the constants of the
//   module's GPU files for the stack it reserves once at setup.
//
// Owns:    kJointSolveStackBytes, ReadJointSolveStackOnGpu, ApplyJointStageOnGpu
// Uses:    RunOnCallStatus (base/run_on_call.h), JointState, JointStage, JointStageArgs
//          (viscosity/solve_viscosity_and_pressure_steps.h)
// Used by: viscosity/solve_viscosity_and_pressure_cpu.cc, the GPU test of the joint solve, and
//          viscosity/solve_viscosity_and_pressure_gpu.cu, which defines them
// Read:    docs/method-paper/fluidity-method.typ <sec-viscosity-solve>

#pragma once

#include <cstdint>

#include "fluidity/base/run_on_call.h"
#include "fluidity/viscosity/solve_viscosity_and_pressure_steps.h"

namespace fluidity::viscosity {

// The local bytes per thread of the GPU function of the joint steps: the first value is the estimate the header's stack
// paragraph gives, 512, until the CUDA check measures it (ptxas -Xptxas=-v on sm_86, sm_89 and sm_120); the GPU test
// pins the number. Bytes.
inline constexpr std::uint64_t kJointSolveStackBytes = 512;

// Raises *largest_bytes to the local memory per thread that the GPU function of the joint steps keeps, as the compiler
// sized it (cudaFuncGetAttributes, localSizeBytes).
// Requires: largest_bytes is not null. Fails: kCallFailed  the query failed; *largest_bytes is then unchanged
RunOnCallStatus ReadJointSolveStackOnGpu(std::uint64_t* largest_bytes);

// Starts `thread_count` threads of `stage`: thread t runs ApplyJointStageAt(state, stage, args, t), and the key it
// gives is offered to state.inner.control->status.failure_key by an atomic minimum. Returns at once, without waiting
// for the threads. Launches nothing for a count of 0.
// Requires: the arrays of `state` and `args` and the control record are GPU pointers; the thread count is the one
//   viscosity/solve_viscosity_and_pressure_loop.h gives the stage.
// Fails: kCallFailed  the launch did not start; the launch's own error is read by the next call that waits for the GPU.
RunOnCallStatus
ApplyJointStageOnGpu(const JointState& state, JointStage stage, const JointStageArgs& args, std::uint32_t thread_count);

}  // namespace fluidity::viscosity
