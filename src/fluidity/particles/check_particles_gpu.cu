// The GPU half of CheckParticles, private to particles/: the functions declared in particles/check_particles_gpu.h.
//
// Thin grid-stride loops, one item for each cell place of the range, over ComputeCellPlaceFailureAt of
// particles/particle_checks_steps.h, which the CPU form runs too and a CPU test replays for every thread block and
// thread. The one operation between threads is the integer atomic minimum of the lowest failing id, whose result does
// not depend on the order the threads apply it. The second function reads that minimum in a later launch of the same
// stream and writes the failure of the one cell place whose failing id equals it: ids are different, so no two threads
// write. Launches and statuses go through base/gpu_launch.cuh.
// Read: docs/method-paper/fluidity-method.typ <sec-particle-checks>

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "fluidity/base/gpu_launch.cuh"
#include "fluidity/base/run_on_call.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/particles/check_particles_gpu.h"
#include "fluidity/particles/particle_checks_steps.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles_error.h"

namespace fluidity::particles {
namespace {

// Step 1 (a), one thread.
__global__ void ResetLowestFailingId(std::uint64_t* lowest_failing_id) {
  *lowest_failing_id = kNoFailingParticleId;
}

// Step 1 (b): one item for each cell place of the range.
__global__ void __launch_bounds__(
    kThreadBlockSize
) OfferFailingIds(const ParticleFields fields, std::size_t cell_place_count, std::uint64_t* lowest_failing_id) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t cell_place = stride.first_item; cell_place < cell_place_count; cell_place += stride.item_step) {
    const ParticlesFailure failure = ComputeCellPlaceFailureAt(fields, cell_place);
    if (failure.error != ParticlesError::kNone) {
      atomicMin(ToAtomicUint64(lowest_failing_id), failure.particle_id);
    }
  }
}

// Step 2: the cell place that holds the lowest failing id writes its failure.
__global__ void __launch_bounds__(kThreadBlockSize) WriteFailureOfLowestId(
    const ParticleFields fields,
    std::size_t cell_place_count,
    const std::uint64_t* lowest_failing_id,
    ParticlesFailure* failure_out
) {
  const std::uint64_t lowest_id = ComputeCurrentUint64(lowest_failing_id);
  const GridStride stride = ComputeGridStride();
  for (std::size_t cell_place = stride.first_item; cell_place < cell_place_count; cell_place += stride.item_step) {
    const ParticlesFailure failure = ComputeCellPlaceFailureAt(fields, cell_place);
    if (failure.error != ParticlesError::kNone && failure.particle_id == lowest_id) {
      *failure_out = failure;
    }
  }
}

std::size_t ComputeCellPlaceCount(const ParticleFields& fields) {
  return static_cast<std::size_t>(fields.cell_blocks.block_count) * grid::kCellPlacesPerBlock;
}

}  // namespace

RunOnCallStatus FindLowestFailingIdOnGpu(const ParticleFields& fields, std::uint64_t* lowest_failing_id) {
  if (const RunOnCallStatus reset = ApplyGpuFunction(ResetLowestFailingId, kOneThread, lowest_failing_id);
      reset != RunOnCallStatus::kDone) {
    return reset;
  }
  const std::size_t cell_place_count = ComputeCellPlaceCount(fields);
  if (cell_place_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      OfferFailingIds,
      ComputeLaunchSize(cell_place_count),
      fields,
      cell_place_count,
      lowest_failing_id
  );
}

RunOnCallStatus WriteLowestFailureOnGpu(
    const ParticleFields& fields,
    const std::uint64_t* lowest_failing_id,
    ParticlesFailure* failure
) {
  const std::size_t cell_place_count = ComputeCellPlaceCount(fields);
  if (cell_place_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunction(
      WriteFailureOfLowestId,
      ComputeLaunchSize(cell_place_count),
      fields,
      cell_place_count,
      lowest_failing_id,
      failure
  );
}

}  // namespace fluidity::particles
