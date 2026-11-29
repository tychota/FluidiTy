// The GPU half of ComputeAmounts, private to particles/: the function declared in particles/compute_amounts_gpu.h.
//
// One thread for each block runs ComputeBlockAmountsAt of particles/particle_checks_steps.h, the function the CPU loop
// runs too and a CPU test replays for every thread block and thread: a running sum over the block's particles in
// grouped order, no atomic addition. Each thread writes its own entry of the call's GpuArray, so the partials do not
// depend on the order of the threads. The copy to CPU memory waits for the GPU function. Launches, the copy and
// statuses go through base/gpu_launch.cuh.
// Read: docs/method-paper/fluidity-method.typ <sec-particle-checks>

#include <cuda_runtime.h>

#include <cstddef>

#include "fluidity/base/gpu_launch.cuh"
#include "fluidity/base/run_on_call.h"
#include "fluidity/particles/compute_amounts_gpu.h"
#include "fluidity/particles/particle_checks_steps.h"
#include "fluidity/particles/particle_fields.h"

namespace fluidity::particles {
namespace {

// One item for each block of the range.
__global__ void __launch_bounds__(
    kThreadBlockSize
) WriteBlockAmounts(const ParticleFields fields, std::size_t block_count, ParticleAmounts* amounts) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t block = stride.first_item; block < block_count; block += stride.item_step) {
    amounts[block] = ComputeBlockAmountsAt(fields, block);
  }
}

}  // namespace

RunOnCallStatus ComputeAmountsPerBlockOnGpu(const ParticleFields& fields, ParticleAmounts* per_block_on_cpu) {
  const std::size_t block_count = fields.cell_blocks.block_count;
  if (block_count == 0) {
    return RunOnCallStatus::kDone;
  }
  GpuArray<ParticleAmounts> amounts;
  if (const RunOnCallStatus built = amounts.Build(block_count); built != RunOnCallStatus::kDone) {
    return built;
  }
  if (const RunOnCallStatus started =
          ApplyGpuFunction(WriteBlockAmounts, ComputeLaunchSize(block_count), fields, block_count, amounts.values());
      started != RunOnCallStatus::kDone) {
    return started;
  }
  // The copy waits for the GPU function, so an error while it ran is reported here.
  const cudaError_t copied =
      cudaMemcpy(per_block_on_cpu, amounts.values(), sizeof(ParticleAmounts) * block_count, cudaMemcpyDeviceToHost);
  if (copied != cudaSuccess) {
    return ToRunOnCallStatus(copied);
  }
  return amounts.Free();
}

}  // namespace fluidity::particles
