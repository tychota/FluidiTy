// The GPU half of RemoveParticles, private to particles/: the functions declared in particles/remove_particles_gpu.h.
//
// Two thin GPU functions over the shared per-entry functions of particles/remove_particles_steps.h, which CPU tests run
// over every thread of the launch in launch order and in reverse: one adds the amounts of a run of the list for each
// thread, one sets the marks. Neither uses an atomic operation: a run is added by one thread in list order and the CPU
// adds the run sums in run order, so the sums are the same on every launch. Two entries never name one particle, so
// the threads that set marks write different bytes. Every call uses the default stream, so the mark function sees the
// indexes the CPU half wrote. Launches, waits, memory and statuses go through base/gpu_launch.cuh.
//
// Rounding: the per-particle products are the CPU's code compiled for the GPU with --fmad=false (no fused
// multiply-add), as the CPU builds forbid contraction.
// Read: docs/method-paper/fluidity-method.typ <sec-particles>

#include <cuda_runtime.h>

#include <cstddef>

#include "fluidity/base/gpu_launch.cuh"
#include "fluidity/base/run_on_call.h"
#include "fluidity/particles/remove_particles_gpu.h"
#include "fluidity/particles/remove_particles_steps.h"

namespace fluidity::particles {
namespace {

// Writes the sum of each run of the list, one thread for each run at a time (grid stride).
__global__ void SumEveryRun(RemoveParticlesCall call, std::size_t run_count, RemovalSum* run_sums) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t run = stride.first_item; run < run_count; run += stride.item_step) {
    run_sums[run] = ComputeRemovalThreadBlockSum(call, run);
  }
}

// Sets the mark of the particle at each list position, one thread for each position at a time (grid stride).
__global__ void MarkEveryListedParticle(RemoveParticlesCall call) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t position = stride.first_item; position < call.index_count; position += stride.item_step) {
    ApplyRemovalMarkAt(call, position);
  }
}

}  // namespace

RunOnCallStatus ComputeRemovalSumsOnGpu(const RemoveParticlesCall& call, RemovalSum* run_sums) {
  // Steps: 1 memory for the sums  2 add every run  3 copy the sums to the CPU  4 free
  const std::size_t run_count = ComputeRemovalThreadBlockCount(call.index_count);
  // Step 1.
  GpuArray<RemovalSum> gpu_run_sums;
  if (const RunOnCallStatus status = gpu_run_sums.Build(run_count); status != RunOnCallStatus::kDone) {
    return status;
  }
  // Step 2: one thread for each run. The copy below waits for the function and reports an error of its run.
  if (const RunOnCallStatus status =
          ApplyGpuFunction(SumEveryRun, ComputeLaunchSize(run_count), call, run_count, gpu_run_sums.values());
      status != RunOnCallStatus::kDone) {
    return status;
  }
  // Step 3.
  if (const RunOnCallStatus status = ToRunOnCallStatus(
          cudaMemcpy(run_sums, gpu_run_sums.values(), run_count * sizeof(RemovalSum), cudaMemcpyDeviceToHost)
      );
      status != RunOnCallStatus::kDone) {
    return status;
  }
  // Step 4.
  return gpu_run_sums.Free();
}

RunOnCallStatus ApplyRemovalMarksOnGpu(const RemoveParticlesCall& call) {
  if (const RunOnCallStatus status =
          ApplyGpuFunction(MarkEveryListedParticle, ComputeLaunchSize(call.index_count), call);
      status != RunOnCallStatus::kDone) {
    return status;
  }
  return CheckGpuWork();
}

}  // namespace fluidity::particles
