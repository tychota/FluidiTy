// The GPU half of the joint solve of viscosity and pressure, private to viscosity/: the functions declared in
// viscosity/solve_viscosity_and_pressure_gpu.h.
//
// One thin grid-stride loop over the per-thread step of viscosity/solve_viscosity_and_pressure_steps.h, which a CPU
// test runs over every thread of a launch in launch order and in reverse. Each thread reads arrays that the earlier
// launches wrote and no thread of its launch writes, and writes only the place its item names, so the values and the
// failure do not depend on the order of the threads. The one operation between threads is the integer atomic minimum of
// the failure key in the control record. No floating-point value is summed between threads: the partial of a block is
// one thread's running sum, and the sum of the partials is one thread's fixed tree (math::TreeSumOf). Every launch runs
// on the default stream, so each sees the writes of the one before it. Launches and statuses go through
// base/gpu_launch.cuh.
//
// Rounding: the steps are the CPU's code compiled for the GPU with --fmad=false (no fused multiply-add), as the CPU
// builds forbid contraction, so the values are the CPU's bytes.
//
// Stack: the frame of the GPU function is stated in viscosity/solve_viscosity_and_pressure_gpu.h, as ptxas measures it.
// Read: docs/method-paper/fluidity-method.typ <sec-viscosity-solve>

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "fluidity/base/gpu_launch.cuh"
#include "fluidity/base/run_on_call.h"
#include "fluidity/viscosity/solve_viscosity_and_pressure_gpu.h"
#include "fluidity/viscosity/solve_viscosity_and_pressure_steps.h"
#include "fluidity/viscosity/viscosity_status_record.h"

namespace fluidity::viscosity {
namespace {

// One step of the joint solve: each thread runs the step of its item and offers the failure key it gives.
__global__ void RunJointStage(
    const JointState state,
    const JointStage stage,
    const JointStageArgs args,
    const std::uint32_t thread_count
) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < thread_count; item += stride.item_step) {
    const std::uint64_t failure_key = ApplyJointStageAt(state, stage, args, static_cast<std::uint32_t>(item));
    if (failure_key != kNoFailureKey) {
      atomicMin(ToAtomicUint64(&state.inner.control->status.failure_key), failure_key);
    }
  }
}

}  // namespace

RunOnCallStatus ApplyJointStageOnGpu(
    const JointState& state,
    JointStage stage,
    const JointStageArgs& args,
    std::uint32_t thread_count
) {
  if (thread_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      RunJointStage,
      ComputeLaunchSize(thread_count),
      state,
      stage,
      args,
      thread_count
  );
}

RunOnCallStatus ReadJointSolveStackOnGpu(std::uint64_t* largest_bytes) {
  const cudaError_t error = ApplyLargerStack(RunJointStage, largest_bytes);
  return error == cudaSuccess ? RunOnCallStatus::kDone : ToRunOnCallStatus(error);
}

}  // namespace fluidity::viscosity
