// The GPU half of GroupParticlesByBlock, private to particles/: the functions declared in
// particles/group_particles_by_block_gpu.h.
//
// Thin grid-stride loops over the per-item functions of particles/group_particles_by_block_steps.h, which a CPU test
// runs over every thread of the launch in launch order and in reverse. Each thread writes only the places its item
// names: its own key, its own place of the destination, its own entry of a table. The one operation between threads is
// the integer atomic minimum of the lowest id outside the grid, and of the lowest id that moved too far; the second
// function of the move check writes only the failure of the one thread that holds that id. Launches and statuses go
// through base/gpu_launch.cuh. Every call uses the default stream, so a launch sees what the one before it wrote.
// Read: docs/method-paper/fluidity-method.typ <proc-group-particles>

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "fluidity/base/gpu_launch.cuh"
#include "fluidity/base/run_on_call.h"
#include "fluidity/particles/group_particles_by_block_gpu.h"
#include "fluidity/particles/group_particles_by_block_steps.h"
#include "fluidity/particles/particle_checks_steps.h"
#include "fluidity/particles/particles_error.h"

namespace fluidity::particles {
namespace {

__global__ void SetIdKeys(const GroupingInputs input) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < input.item_count; item += stride.item_step) {
    ApplyIdKeyAt(input, item);
  }
}

__global__ void ResetLowestOutsideId(std::uint64_t* lowest_outside_id) {
  *lowest_outside_id = kNoFailingParticleId;
}

__global__ void SetGroupingKeys(const GroupingInputs input, std::uint64_t* lowest_outside_id) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < input.item_count; item += stride.item_step) {
    const std::uint64_t outside_id = ApplyGroupingKeyAt(input, item);
    if (outside_id != 0) {
      atomicMin(ToAtomicUint64(lowest_outside_id), outside_id);
    }
  }
}

__global__ void FindKeptCount(
    const std::uint64_t* keys,
    const std::uint32_t* order,
    std::size_t item_count,
    std::uint64_t* kept_count
) {
  *kept_count = ComputeKeyCountBelow(keys, order, item_count, kDroppedGroupingKey);
}

__global__ void SetGroupBegin(const GroupTablesCall call, std::size_t entry_count) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t block = stride.first_item; block < entry_count; block += stride.item_step) {
    ApplyGroupBeginAt(call, block);
  }
}

__global__ void SetCellBegin(const GroupTablesCall call, std::size_t entry_count) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t cell_place = stride.first_item; cell_place < entry_count; cell_place += stride.item_step) {
    ApplyCellBeginAt(call, cell_place);
  }
}

__global__ void GatherElements(const GatherCall call) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t place = stride.first_item; place < call.place_count; place += stride.item_step) {
    ApplyGatherElementAt(call, place);
  }
}

__global__ void GatherParts(const GatherCall call) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t place = stride.first_item; place < call.place_count; place += stride.item_step) {
    ApplyGatherPartAt(call, place);
  }
}

__global__ void WriteBackParts(const GatherCall call) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t place = stride.first_item; place < call.place_count; place += stride.item_step) {
    ApplyWritePartBackAt(call, place);
  }
}

__global__ void ResetLowestMovedId(std::uint64_t* lowest_moved_id) {
  *lowest_moved_id = kNoFailingParticleId;
}

__global__ void OfferMovedTooFarIds(const MovedTooFarInputs input, std::uint64_t* lowest_moved_id) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t particle = stride.first_item; particle < input.particle_count; particle += stride.item_step) {
    const ParticlesFailure failure = ComputeMovedTooFarFailureAt(input, particle);
    if (failure.error != ParticlesError::kNone) {
      atomicMin(ToAtomicUint64(lowest_moved_id), failure.particle_id);
    }
  }
}

__global__ void WriteFailureOfLowestMovedId(
    const MovedTooFarInputs input,
    const std::uint64_t* lowest_moved_id,
    ParticlesFailure* failure_out
) {
  const std::uint64_t lowest_id = ComputeCurrentUint64(lowest_moved_id);
  const GridStride stride = ComputeGridStride();
  for (std::size_t particle = stride.first_item; particle < input.particle_count; particle += stride.item_step) {
    const ParticlesFailure failure = ComputeMovedTooFarFailureAt(input, particle);
    if (failure.error != ParticlesError::kNone && failure.particle_id == lowest_id) {
      *failure_out = failure;
    }
  }
}

__global__ void ClearEveryByte(std::uint8_t* bytes, std::size_t count) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t index = stride.first_item; index < count; index += stride.item_step) {
    bytes[index] = 0;
  }
}

}  // namespace

RunOnCallStatus FillIdKeysOnGpu(const GroupingInputs& input) {
  return ApplyGpuFunction(SetIdKeys, ComputeLaunchSize(input.item_count), input);
}

RunOnCallStatus FindLowestOutsideIdOnGpu(const GroupingInputs& input, std::uint64_t* lowest_outside_id) {
  if (const RunOnCallStatus reset = ApplyGpuFunction(ResetLowestOutsideId, kOneThread, lowest_outside_id);
      reset != RunOnCallStatus::kDone) {
    return reset;
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      SetGroupingKeys,
      ComputeLaunchSize(input.item_count),
      input,
      lowest_outside_id
  );
}

RunOnCallStatus CountKeptOnGpu(
    const std::uint64_t* keys,
    const std::uint32_t* order,
    std::size_t item_count,
    std::uint64_t* kept_count
) {
  return ApplyGpuFunction(FindKeptCount, kOneThread, keys, order, item_count, kept_count);
}

RunOnCallStatus WriteGroupTablesOnGpu(const GroupTablesCall& call) {
  const std::size_t group_entry_count = std::size_t{call.block_count} + 1;
  if (const RunOnCallStatus status =
          ApplyGpuFunction(SetGroupBegin, ComputeLaunchSize(group_entry_count), call, group_entry_count);
      status != RunOnCallStatus::kDone) {
    return status;
  }
  const std::size_t cell_entry_count = std::size_t{call.block_count} * kPlacesPerBlock;
  if (cell_entry_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(SetCellBegin, ComputeLaunchSize(cell_entry_count), call, cell_entry_count);
}

RunOnCallStatus GatherArrayOnGpu(const GatherCall& call) {
  return ApplyGpuFunction(GatherElements, ComputeLaunchSize(call.place_count), call);
}

RunOnCallStatus GatherArrayInPlaceOnGpu(GatherCall call) {
  const LaunchSize launch_size = ComputeLaunchSize(call.place_count);
  for (std::size_t part_offset = 0; part_offset < call.element_bytes; part_offset += kGatherPartBytes) {
    call.part_offset = part_offset;
    call.part_bytes = std::min(kGatherPartBytes, call.element_bytes - part_offset);
    if (const RunOnCallStatus gathered = ApplyGpuFunctionAndWaitOnFailure(GatherParts, launch_size, call);
        gathered != RunOnCallStatus::kDone) {
      return gathered;
    }
    if (const RunOnCallStatus written = ApplyGpuFunctionAndWaitOnFailure(WriteBackParts, launch_size, call);
        written != RunOnCallStatus::kDone) {
      return written;
    }
  }
  return RunOnCallStatus::kDone;
}

RunOnCallStatus ClearBytesOnGpu(std::uint8_t* bytes, std::size_t count) {
  return ApplyGpuFunction(ClearEveryByte, ComputeLaunchSize(count), bytes, count);
}

RunOnCallStatus FindLowestMovedTooFarIdOnGpu(const MovedTooFarInputs& input, std::uint64_t* lowest_moved_id) {
  if (const RunOnCallStatus reset = ApplyGpuFunction(ResetLowestMovedId, kOneThread, lowest_moved_id);
      reset != RunOnCallStatus::kDone) {
    return reset;
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      OfferMovedTooFarIds,
      ComputeLaunchSize(input.particle_count),
      input,
      lowest_moved_id
  );
}

RunOnCallStatus WriteMovedTooFarFailureOnGpu(
    const MovedTooFarInputs& input,
    const std::uint64_t* lowest_moved_id,
    ParticlesFailure* failure
) {
  return ApplyGpuFunction(
      WriteFailureOfLowestMovedId,
      ComputeLaunchSize(input.particle_count),
      input,
      lowest_moved_id,
      failure
  );
}

RunOnCallStatus WaitForGroupingOnGpu() {
  return CheckGpuWork();
}

}  // namespace fluidity::particles
