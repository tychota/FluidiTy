// The GPU half of the inner solve of the viscous velocity, private to viscosity/: the functions declared in
// viscosity/velocity_solve_gpu.h.
//
// One thin grid-stride loop over the per-thread step of viscosity/velocity_solve_device_steps.h, which a CPU test runs
// over every thread of a launch in launch order and in reverse. Each thread reads arrays that the earlier launches
// wrote and no thread of its launch writes, and writes only the place its item names, so the values and the failure do
// not depend on the order of the threads. The one operation between threads is the integer atomic minimum of the
// failure key in the control record. No floating-point value is summed between threads: the partial of a block is one
// thread's running sum, and the sum of the partials is one thread's fixed tree (math::TreeSumOf). Every launch runs on
// the default stream, so each sees the writes of the one before it. Launches and statuses go through
// base/gpu_launch.cuh.
//
// Rounding: the steps are the CPU's code compiled for the GPU with --fmad=false (no fused multiply-add), as the CPU
// builds forbid contraction, so the values are the CPU's bytes. The GPU test compares each value with the CPU's at the
// tolerance of design 06 section 6 in case a build contracts.
//
// Stack: the frame of the GPU function is stated in viscosity/velocity_solve_gpu.h, as ptxas measures it.
// Read: docs/method-paper/fluidity-method.typ <sec-viscosity-solve>

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "fluidity/base/gpu_launch.cuh"
#include "fluidity/base/run_on_call.h"
#include "fluidity/viscosity/velocity_solve_device_steps.h"
#include "fluidity/viscosity/velocity_solve_gpu.h"
#include "fluidity/viscosity/viscosity_status_record.h"

namespace fluidity::viscosity {
namespace {

// One stage of the inner solve: each thread runs the step of its item and offers the failure key it gives.
__global__ void RunInnerSolveStage(
    const InnerSolveState state,
    const InnerSolveStage stage,
    const InnerStageArgs args,
    const std::uint32_t thread_count
) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < thread_count; item += stride.item_step) {
    const std::uint64_t failure_key = ApplyInnerStageAt(state, stage, args, static_cast<std::uint32_t>(item));
    if (failure_key != kNoFailureKey) {
      atomicMin(ToAtomicUint64(&state.control->status.failure_key), failure_key);
    }
  }
}

}  // namespace

RunOnCallStatus ApplyInnerSolveStageOnGpu(
    const InnerSolveState& state,
    InnerSolveStage stage,
    const InnerStageArgs& args,
    std::uint32_t thread_count
) {
  if (thread_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      RunInnerSolveStage,
      ComputeLaunchSize(thread_count),
      state,
      stage,
      args,
      thread_count
  );
}

RunOnCallStatus ReadVelocitySolveStackOnGpu(std::uint64_t* largest_bytes) {
  const cudaError_t error = ApplyLargerStack(RunInnerSolveStage, largest_bytes);
  return error == cudaSuccess ? RunOnCallStatus::kDone : ToRunOnCallStatus(error);
}

}  // namespace fluidity::viscosity
