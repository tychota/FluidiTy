// The GPU half of AdjustParticleCount, private to particles/: the functions declared in
// particles/adjust_particle_count_gpu.h.
//
// Thin grid-stride loops over the steps of particles/adjust_particle_count_steps.h, which a CPU test runs over every
// thread of the launch in launch order and in reverse. A counting thread adds its tally to the status record with
// integer atomic additions, which give the same total in any order; every other thread writes only the places its item
// names: its own count, its own entries of the arrays, the waiting list items its place gives it. No floating-point
// atomic is used. Launches and statuses go through base/gpu_launch.cuh. Every call uses the default stream, so a launch
// sees what the one before it wrote.
// Read: docs/method-paper/fluidity-method.typ <proc-adjust-particle-count>

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>

#include "fluidity/base/gpu_launch.cuh"
#include "fluidity/base/run_on_call.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/particles/adjust_particle_count_gpu.h"
#include "fluidity/particles/adjust_particle_count_steps.h"

namespace fluidity::particles {
namespace {

// Adds each non-zero field of `tally` to *status. Integer additions, so the total does not depend on the order of the
// threads.
__device__ void AddTallyToStatus(CountRuleStatus* status, const CountRuleStatus& tally) {
  const auto add = [](std::uint64_t* total, std::uint64_t part) {
    if (part != 0) {
      atomicAdd(ToAtomicUint64(total), static_cast<unsigned long long>(part));
    }
  };
  add(&status->marked_particle_count, tally.marked_particle_count);
  add(&status->mismatched_particle_count, tally.mismatched_particle_count);
  add(&status->split_parent_count, tally.split_parent_count);
  for (int generations = 1; generations < grid::kMaxSizeLevels; ++generations) {
    add(&status->split_parent_count_by_generation[generations], tally.split_parent_count_by_generation[generations]);
  }
  add(&status->merged_chunk_count, tally.merged_chunk_count);
  add(&status->merged_member_count, tally.merged_member_count);
  add(&status->skipped_chunk_count, tally.skipped_chunk_count);
  add(&status->waiting_particle_count, tally.waiting_particle_count);
  add(&status->lone_particle_count, tally.lone_particle_count);
  add(&status->changed_wait_passes_count, tally.changed_wait_passes_count);
}

__global__ void __launch_bounds__(
    kThreadBlockSize
) CountParticles(const CountRuleInputs input, std::uint32_t* particle_counts, CountRuleStatus* status) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t particle_rank = stride.first_item; particle_rank < input.fields.particle_count;
       particle_rank += stride.item_step) {
    AddTallyToStatus(status, ComputeParticleCountAt(input, particle_rank, particle_counts));
  }
}

__global__ void __launch_bounds__(
    kThreadBlockSize
) CountCells(const CountRuleInputs input, std::size_t cell_count, std::uint32_t* cell_counts, CountRuleStatus* status) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t cell_rank = stride.first_item; cell_rank < cell_count; cell_rank += stride.item_step) {
    AddTallyToStatus(status, ComputeCellCountAt(input, cell_rank, cell_counts));
  }
}

__global__ void __launch_bounds__(
    kThreadBlockSize
) WriteBlockItemCounts(const CountRuleInputs input, const CountRulePlaces places, std::uint64_t* block_items) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t block = stride.first_item; block < input.fields.cell_blocks.block_count; block += stride.item_step) {
    block_items[(block * places.id_stride) + places.material_rank] =
        ComputeNewParticlesOfBlock(input, places, static_cast<std::uint32_t>(block));
  }
}

__global__ void ScanBlockItems(std::uint64_t* block_items, std::size_t entry_count) {
  std::uint64_t running_sum = 0;
  for (std::size_t entry = 0; entry < entry_count; ++entry) {
    const std::uint64_t items = block_items[entry];
    block_items[entry] = running_sum;
    running_sum += items;
  }
}

__global__ void __launch_bounds__(
    kThreadBlockSize
) AddBlockEnergies(const CountRuleInputs input, double* energy_change, double* energy_lost) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t block = stride.first_item; block < input.fields.cell_blocks.block_count; block += stride.item_step) {
    ApplyBlockEnergiesAt(input, static_cast<std::uint32_t>(block), energy_change, energy_lost);
  }
}

__global__ void __launch_bounds__(
    kThreadBlockSize
) WriteParticles(const CountRuleInputs input, const CountRulePlaces places, const CountRuleOutputs outputs) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t particle_rank = stride.first_item; particle_rank < input.fields.particle_count;
       particle_rank += stride.item_step) {
    ApplyParticleWriteAt(input, places, outputs, particle_rank);
  }
}

__global__ void __launch_bounds__(kThreadBlockSize) WriteCells(
    const CountRuleInputs input,
    const CountRulePlaces places,
    const CountRuleOutputs outputs,
    std::size_t cell_count
) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t cell_rank = stride.first_item; cell_rank < cell_count; cell_rank += stride.item_step) {
    ApplyCellWriteAt(input, places, outputs, cell_rank);
  }
}

std::size_t ComputeCellCount(const CountRuleInputs& input) {
  return std::size_t{input.fields.cell_blocks.block_count} * grid::kCellPlacesPerBlock;
}

}  // namespace

RunOnCallStatus
CountParticlesOnGpu(const CountRuleInputs& input, std::uint32_t* particle_counts, CountRuleStatus* status) {
  return ApplyGpuFunction(
      CountParticles,
      ComputeLaunchSize(input.fields.particle_count),
      input,
      particle_counts,
      status
  );
}

RunOnCallStatus CountCellsOnGpu(const CountRuleInputs& input, std::uint32_t* cell_counts, CountRuleStatus* status) {
  const std::size_t cell_count = ComputeCellCount(input);
  if (cell_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunction(CountCells, ComputeLaunchSize(cell_count), input, cell_count, cell_counts, status);
}

RunOnCallStatus
WriteBlockItemCountsOnGpu(const CountRuleInputs& input, const CountRulePlaces& places, std::uint64_t* block_items) {
  const std::size_t block_count = input.fields.cell_blocks.block_count;
  if (block_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunction(WriteBlockItemCounts, ComputeLaunchSize(block_count), input, places, block_items);
}

RunOnCallStatus ScanBlockItemCountsOnGpu(std::uint64_t* block_items, std::size_t entry_count) {
  return ApplyGpuFunction(ScanBlockItems, kOneThread, block_items, entry_count);
}

RunOnCallStatus AddBlockEnergiesOnGpu(const CountRuleInputs& input, double* energy_change, double* energy_lost) {
  const std::size_t block_count = input.fields.cell_blocks.block_count;
  if (block_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunction(AddBlockEnergies, ComputeLaunchSize(block_count), input, energy_change, energy_lost);
}

RunOnCallStatus
WriteParticlesOnGpu(const CountRuleInputs& input, const CountRulePlaces& places, const CountRuleOutputs& outputs) {
  return ApplyGpuFunction(WriteParticles, ComputeLaunchSize(input.fields.particle_count), input, places, outputs);
}

RunOnCallStatus
WriteCellsOnGpu(const CountRuleInputs& input, const CountRulePlaces& places, const CountRuleOutputs& outputs) {
  const std::size_t cell_count = ComputeCellCount(input);
  if (cell_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunction(WriteCells, ComputeLaunchSize(cell_count), input, places, outputs, cell_count);
}

RunOnCallStatus WaitForCountRuleOnGpu() {
  return CheckGpuWork();
}

RunOnCallStatus ComputeLargestCountRuleStackOnGpu(std::uint64_t* bytes_per_thread) {
  std::uint64_t largest_bytes = 0;
  const std::array<cudaError_t, 7> errors = {
      ApplyLargerStack(CountParticles, &largest_bytes),
      ApplyLargerStack(CountCells, &largest_bytes),
      ApplyLargerStack(WriteBlockItemCounts, &largest_bytes),
      ApplyLargerStack(ScanBlockItems, &largest_bytes),
      ApplyLargerStack(AddBlockEnergies, &largest_bytes),
      ApplyLargerStack(WriteParticles, &largest_bytes),
      ApplyLargerStack(WriteCells, &largest_bytes),
  };
  for (const cudaError_t error : errors) {
    if (error != cudaSuccess) {
      return ToRunOnCallStatus(error);
    }
  }
  *bytes_per_thread = largest_bytes;
  return RunOnCallStatus::kDone;
}

RunOnCallStatus ReserveCountRuleStackOnGpu(std::uint64_t bytes_per_thread) {
  // Steps: 1 the stack now  2 raise it  3 check what the driver gave
  // Step 1.
  std::size_t current_bytes = 0;
  if (const cudaError_t error = cudaDeviceGetLimit(&current_bytes, cudaLimitStackSize); error != cudaSuccess) {
    return ToRunOnCallStatus(error);
  }
  if (current_bytes >= bytes_per_thread) {
    return RunOnCallStatus::kDone;
  }
  // Step 2: the driver takes the memory now, so a GPU too full to hold it says so here.
  const cudaError_t set_error = cudaDeviceSetLimit(cudaLimitStackSize, static_cast<std::size_t>(bytes_per_thread));
  if (set_error == cudaErrorMemoryAllocation) {
    // Not a sticky error: reading it clears it, so the next GPU call does not report it again.
    static_cast<void>(cudaGetLastError());
    return RunOnCallStatus::kOutOfMemory;
  }
  if (set_error != cudaSuccess) {
    return ToRunOnCallStatus(set_error);
  }
  // Step 3: the driver may round the value; it must not be below what the functions need.
  std::size_t given_bytes = 0;
  if (const cudaError_t error = cudaDeviceGetLimit(&given_bytes, cudaLimitStackSize); error != cudaSuccess) {
    return ToRunOnCallStatus(error);
  }
  return given_bytes >= bytes_per_thread ? RunOnCallStatus::kDone : RunOnCallStatus::kCallFailed;
}

RunOnCallStatus ComputeCountRuleResidentThreadsOnGpu(std::uint64_t* resident_threads) {
  int device = 0;
  if (const cudaError_t error = cudaGetDevice(&device); error != cudaSuccess) {
    return ToRunOnCallStatus(error);
  }
  int threads_per_multiprocessor = 0;
  if (const cudaError_t error =
          cudaDeviceGetAttribute(&threads_per_multiprocessor, cudaDevAttrMaxThreadsPerMultiProcessor, device);
      error != cudaSuccess) {
    return ToRunOnCallStatus(error);
  }
  int multiprocessor_count = 0;
  if (const cudaError_t error = cudaDeviceGetAttribute(&multiprocessor_count, cudaDevAttrMultiProcessorCount, device);
      error != cudaSuccess) {
    return ToRunOnCallStatus(error);
  }
  *resident_threads =
      static_cast<std::uint64_t>(threads_per_multiprocessor) * static_cast<std::uint64_t>(multiprocessor_count);
  return RunOnCallStatus::kDone;
}

}  // namespace fluidity::particles
