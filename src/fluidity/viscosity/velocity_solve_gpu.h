// The GPU half of the inner solve of the viscous velocity, private to viscosity/: the declarations of what
// viscosity/velocity_solve_gpu.cu defines.
//
// Purpose: let viscosity/velocity_solve_cpu.cc and viscosity/solve_viscosity_and_pressure_cpu.cc start the steps of the
//   inner solve on arrays that live on the GPU without including a CUDA header.
//
// Idea: the CPU half has checked the call, bound every array to one grid and built an InnerSolveState of plain GPU
//   pointers (BuildInnerSolveState), and it chooses the order of the launches (ApplyInnerSolveLaunches, in
//   viscosity/velocity_solve_loop.h). The function here is one launch: a thin grid-stride loop over the per-thread step
//   of viscosity/velocity_solve_device_steps.h, which a CPU test runs over every thread of a launch in launch order and
//   in reverse. Each thread writes only its own item; no sum crosses threads and no floating-point atomic is used; the
//   one atomic is the integer minimum of the failure key in the control record. The launches run on the default stream,
//   so each sees the writes of the one before it, and they return at once: the CPU waits only when it reads the control
//   record. This header is used only when GPU code is compiled in, so the CPU files name it only under
//   `#if defined(FLUIDITY_HAS_GPU)`. It uses the C++20 subset and includes no CPU-only header.
//
// Stack: ptxas (-Xptxas=-v, release build, the build log of the CUDA container) gives the GPU function of
//   viscosity/velocity_solve_gpu.cu a stack frame for each thread. kVelocitySolveStackBytes is its size. The first
//   value below is an estimate, not a measurement: the one-thread steps sum the block partials with math::TreeSumOf,
//   which keeps 64 doubles (512 bytes) on the stack, and the CUDA check measures the frame and the constant is then set
//   to the measurement. viscosity/viscosity_stack_gpu.h takes the largest of the constants of the module's GPU files
//   for the stack it reserves once at setup.
//
// Owns:    kVelocitySolveStackBytes, ReadVelocitySolveStackOnGpu, ApplyInnerSolveStageOnGpu, GpuInnerSolveLaunches
// Uses:    RunOnCallStatus (base/run_on_call.h), InnerSolveState, InnerSolveStage, InnerStageArgs
//          (viscosity/velocity_solve_device_steps.h)
// Used by: viscosity/velocity_solve_cpu.cc, viscosity/solve_viscosity_and_pressure_cpu.cc, the GPU tests of the solves,
//          and viscosity/velocity_solve_gpu.cu, which defines them
// Read:    docs/method-paper/fluidity-method.typ <sec-viscosity-solve>

#pragma once

#include <cstdint>

#include "fluidity/base/run_on_call.h"
#include "fluidity/viscosity/velocity_solve_device_steps.h"

namespace fluidity::viscosity {

// The local bytes per thread of the GPU function of the inner solve: the first value is the estimate the header's stack
// paragraph gives, 512, until the CUDA check measures it (ptxas -Xptxas=-v on sm_86, sm_89 and sm_120); the GPU test
// pins the number. Bytes.
inline constexpr std::uint64_t kVelocitySolveStackBytes = 512;

// Raises *largest_bytes to the local memory per thread that the GPU function of the inner solve keeps, as the compiler
// sized it (cudaFuncGetAttributes, localSizeBytes).
// Requires: largest_bytes is not null. Fails: kCallFailed  the query failed; *largest_bytes is then unchanged
RunOnCallStatus ReadVelocitySolveStackOnGpu(std::uint64_t* largest_bytes);

// Starts `thread_count` threads of `stage`: thread t runs ApplyInnerStageAt(state, stage, args, t), and the key it
// gives is offered to state.control->status.failure_key by an atomic minimum. Returns at once, without waiting for the
// threads. Launches nothing for a count of 0.
// Requires: the arrays of `state` and the control record are GPU pointers; the stage's thread count is the one
//   velocity_solve_loop.h gives it.
// Fails: kCallFailed  the launch did not start; the launch's own error is read by the next call that waits for the GPU.
RunOnCallStatus ApplyInnerSolveStageOnGpu(
    const InnerSolveState& state,
    InnerSolveStage stage,
    const InnerStageArgs& args,
    std::uint32_t thread_count
);

// The launcher of ApplyInnerSolveLaunches for the GPU: each Launch starts one stage on `state`.
struct GpuInnerSolveLaunches {
  const InnerSolveState* state = nullptr;

  [[nodiscard]] RunOnCallStatus
  Launch(InnerSolveStage stage, const InnerStageArgs& args, std::uint32_t thread_count) const {
    return ApplyInnerSolveStageOnGpu(*state, stage, args, thread_count);
  }
};

}  // namespace fluidity::viscosity
