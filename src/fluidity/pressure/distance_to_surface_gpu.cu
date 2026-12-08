// The GPU half of the distance to the liquid surface, private to pressure/: the functions declared in
// pressure/distance_to_surface_gpu.h.
//
// Thin grid-stride loops over the per-item functions of pressure/distance_to_surface_steps.h, which a CPU test runs
// over every thread of a launch in launch order and in reverse. Each thread reads and writes only the entries its item
// names: a cell place of the moments pass, a corner place, a cell place or a value of a curvature record. The one
// operation between threads is the integer atomic minimum of the failure key in the status record, so the values do not
// depend on the order of the threads. No floating-point value is summed between threads. After the first failure, one
// more launch lets the thread that holds the smallest key write its failure to the state, which the CPU reads. A launch
// never reads what it writes: pass 2 and the choice read distances that earlier launches wrote, and the default stream
// runs the launches in order. Launches, the wait and statuses go through base/gpu_launch.cuh.
//
// Rounding: the distance is the CPU's code compiled for the GPU with --fmad=false (no fused multiply-add), as the CPU
// builds forbid contraction. It uses only exact differences, products, sums, square roots and minima, so the values are
// the CPU's to the bit unless a value is NaN, which fails its item.
//
// Stack: the frame of each GPU function is in pressure/distance_to_surface_gpu.h, measured by ptxas (the build log of
// the CUDA container). The block walk keeps a stack of pending blocks, kMaxPendingBlocks entries, in each thread of the
// passes. Read: docs/method-paper/fluidity-method.typ <sec-liquid-surface>

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

#include "fluidity/base/gpu_launch.cuh"
#include "fluidity/base/run_on_call.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/pressure/distance_to_surface_gpu.h"
#include "fluidity/pressure/distance_to_surface_steps.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_status_record.h"
#include "fluidity/pressure/surface_tension.h"

namespace fluidity::pressure {
namespace {

// The state starts a call at no failure and a zero count, with the fault failure in place. One thread.
__global__ void ResetGpuState(DistanceGpuState* state) {
  state->status = PressureStatusRecord{};
  state->failure = PressureFailure{.error = PressureError::kInternalFault};
}

// The check of size levels for one material: one thread for each particle offers the key of a bad size level.
__global__ void OfferBadSizeLevels(
    const particles::ParticleFields* fields,
    std::uint32_t material,
    std::uint64_t particle_count,
    DistanceGpuState* state
) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t particle = stride.first_item; particle < particle_count; particle += stride.item_step) {
    const std::uint64_t failure_key = ApplyParticleSizeLevelCheckAt(fields, material, particle);
    if (failure_key != kNoFailureKey) {
      atomicMin(ToAtomicUint64(&state->status.failure_key), failure_key);
    }
  }
}

// The failure of the particle whose key is `failure_key`: its thread writes it to state->failure.
__global__ void WriteBadSizeLevelFailure(
    const particles::ParticleFields* fields,
    std::uint32_t material,
    std::uint64_t particle_count,
    std::uint64_t failure_key,
    DistanceGpuState* state
) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t particle = stride.first_item; particle < particle_count; particle += stride.item_step) {
    const PressureFailure failure = FindParticleSizeLevelFailureIfKeyMatches(fields, material, particle, failure_key);
    if (failure.error != PressureError::kNone) {
      state->failure = failure;
    }
  }
}

// The moments pass: one thread for each cell place of the grid writes the place's cell liquid moments and offers a
// failure's key. The thread scans its block's particles in particle order, so the sums are the CPU's.
__global__ void
ApplyCellMomentsPass(const DistanceToSurfaceCall call, std::uint64_t item_count, DistanceGpuState* state) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t cell_place = stride.first_item; cell_place < item_count; cell_place += stride.item_step) {
    const std::uint64_t failure_key = ApplyCellMomentsPassAt(call, cell_place);
    if (failure_key != kNoFailureKey) {
      atomicMin(ToAtomicUint64(&state->status.failure_key), failure_key);
    }
  }
}

// Pass 1: one thread for each corner place of the grid writes the distance and offers a failure's key.
__global__ void ApplyCornerPass(const DistanceToSurfaceCall call, std::uint64_t item_count, DistanceGpuState* state) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t corner_place = stride.first_item; corner_place < item_count; corner_place += stride.item_step) {
    const std::uint64_t failure_key = ApplyCornerPassAt(call, corner_place);
    if (failure_key != kNoFailureKey) {
      atomicMin(ToAtomicUint64(&state->status.failure_key), failure_key);
    }
  }
}

// Pass 2: one thread for each cell place of the range writes the distance and offers a failure's key. Item i is the
// cell place first_place + i.
__global__ void ApplyCentrePass(
    const DistanceToSurfaceCall call,
    std::uint64_t first_place,
    std::uint64_t item_count,
    DistanceGpuState* state
) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < item_count; item += stride.item_step) {
    const std::uint64_t failure_key = ApplyCentrePassAt(call, first_place + item);
    if (failure_key != kNoFailureKey) {
      atomicMin(ToAtomicUint64(&state->status.failure_key), failure_key);
    }
  }
}

// The choice of pass 3: one thread for each cell place of the range writes the destination of the cell and offers the
// key of a failed choice.
__global__ void ApplyCurvatureChoicePass(
    const DistanceToSurfaceCall call,
    std::uint64_t first_place,
    std::uint64_t item_count,
    std::uint32_t* destination_of_cell,
    DistanceGpuState* state
) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < item_count; item += stride.item_step) {
    const std::uint64_t failure_key = ApplyCurvatureChoiceAt(call, first_place + item, destination_of_cell + item);
    if (failure_key != kNoFailureKey) {
      atomicMin(ToAtomicUint64(&state->status.failure_key), failure_key);
    }
  }
}

// The values of pass 3: one thread for each value (the centre, then the 18 curvature points) of each curvature cell
// writes the smoothed distance and offers a failure's key. Item i is value i % 19 of record i / 19.
__global__ void ApplyCurvatureValuePass(
    const DistanceToSurfaceCall call,
    const std::uint32_t* cell_in_range_of_record,
    std::uint64_t item_count,
    DistancesAtCurvaturePoints* records,
    DistanceGpuState* state
) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < item_count; item += stride.item_step) {
    const std::uint64_t failure_key = ApplyCurvatureValueAt(call, cell_in_range_of_record, records, item);
    if (failure_key != kNoFailureKey) {
      atomicMin(ToAtomicUint64(&state->status.failure_key), failure_key);
    }
  }
}

// The failure of the cell place of the moments pass whose key is `failure_key`: its thread writes it to state->failure.
__global__ void WriteCellMomentsFailure(
    const DistanceToSurfaceCall call,
    std::uint64_t item_count,
    std::uint64_t failure_key,
    DistanceGpuState* state
) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t cell_place = stride.first_item; cell_place < item_count; cell_place += stride.item_step) {
    const PressureFailure failure = FindCellMomentsFailureIfKeyMatches(call, cell_place, failure_key);
    if (failure.error != PressureError::kNone) {
      state->failure = failure;
    }
  }
}

// The failure of the corner place whose key is `failure_key`: its thread writes it to state->failure. The threads
// recompute their items and write nothing else.
__global__ void WriteCornerFailure(
    const DistanceToSurfaceCall call,
    std::uint64_t item_count,
    std::uint64_t failure_key,
    DistanceGpuState* state
) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t corner_place = stride.first_item; corner_place < item_count; corner_place += stride.item_step) {
    const PressureFailure failure = FindCornerFailureIfKeyMatches(call, corner_place, failure_key);
    if (failure.error != PressureError::kNone) {
      state->failure = failure;
    }
  }
}

// The same for the cell place of pass 2.
__global__ void WriteCentreFailure(
    const DistanceToSurfaceCall call,
    std::uint64_t first_place,
    std::uint64_t item_count,
    std::uint64_t failure_key,
    DistanceGpuState* state
) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < item_count; item += stride.item_step) {
    const PressureFailure failure = FindCentreFailureIfKeyMatches(call, first_place + item, failure_key);
    if (failure.error != PressureError::kNone) {
      state->failure = failure;
    }
  }
}

// The same for the cell place of pass 3, whose thread checks the choice and the 19 values of its cell.
__global__ void WriteCurvatureFailure(
    const DistanceToSurfaceCall call,
    std::uint64_t first_place,
    std::uint64_t item_count,
    std::uint64_t failure_key,
    DistanceGpuState* state
) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < item_count; item += stride.item_step) {
    const PressureFailure failure = FindCurvatureFailureIfKeyMatches(call, first_place + item, failure_key);
    if (failure.error != PressureError::kNone) {
      state->failure = failure;
    }
  }
}

// The corner places of the grid: 125 for each block.
std::uint64_t ComputeCornerItemCount(const DistanceToSurfaceCall& call) {
  return std::uint64_t{call.tables.block_count} * static_cast<std::uint64_t>(grid::kCornerPlacesPerBlock);
}

// The first cell place of the range.
std::uint64_t ComputeFirstCellPlace(const DistanceToSurfaceCall& call) {
  return std::uint64_t{call.blocks.first_block} * static_cast<std::uint64_t>(grid::kCellPlacesPerBlock);
}

// The number of cell places of the range: 64 for each block.
std::uint64_t ComputeCellItemCount(const DistanceToSurfaceCall& call) {
  return std::uint64_t{call.blocks.block_count} * static_cast<std::uint64_t>(grid::kCellPlacesPerBlock);
}

// The cell places of the grid: 64 for each block, which the moments pass fills.
std::uint64_t ComputeMomentsItemCount(const DistanceToSurfaceCall& call) {
  return std::uint64_t{call.tables.block_count} * static_cast<std::uint64_t>(grid::kCellPlacesPerBlock);
}

}  // namespace

RunOnCallStatus ResetDistanceStateOnGpu(DistanceGpuState* state) {
  return ApplyGpuFunctionAndWaitOnFailure(ResetGpuState, kOneThread, state);
}

RunOnCallStatus OfferBadParticleSizeLevelsOnGpu(
    const particles::ParticleFields* fields_on_gpu,
    std::span<const std::uint64_t> particle_count_of_material,
    DistanceGpuState* state
) {
  for (std::size_t material = 0; material < particle_count_of_material.size(); ++material) {
    const std::uint64_t particle_count = particle_count_of_material[material];
    if (particle_count == 0) {
      continue;
    }
    if (const RunOnCallStatus started = ApplyGpuFunctionAndWaitOnFailure(
            OfferBadSizeLevels,
            ComputeLaunchSize(particle_count),
            fields_on_gpu,
            static_cast<std::uint32_t>(material),
            particle_count,
            state
        );
        started != RunOnCallStatus::kDone) {
      return started;
    }
  }
  return RunOnCallStatus::kDone;
}

RunOnCallStatus WriteBadParticleSizeLevelFailureOnGpu(
    const particles::ParticleFields* fields_on_gpu,
    std::span<const std::uint64_t> particle_count_of_material,
    std::uint64_t failure_key,
    DistanceGpuState* state
) {
  for (std::size_t material = 0; material < particle_count_of_material.size(); ++material) {
    const std::uint64_t particle_count = particle_count_of_material[material];
    if (particle_count == 0) {
      continue;
    }
    if (const RunOnCallStatus started = ApplyGpuFunctionAndWaitOnFailure(
            WriteBadSizeLevelFailure,
            ComputeLaunchSize(particle_count),
            fields_on_gpu,
            static_cast<std::uint32_t>(material),
            particle_count,
            failure_key,
            state
        );
        started != RunOnCallStatus::kDone) {
      return started;
    }
  }
  return RunOnCallStatus::kDone;
}

RunOnCallStatus ApplyCellMomentsPassOnGpu(const DistanceToSurfaceCall& call, DistanceGpuState* state) {
  const std::uint64_t place_count = ComputeMomentsItemCount(call);
  if (place_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      ApplyCellMomentsPass,
      ComputeLaunchSize(place_count),
      call,
      place_count,
      state
  );
}

RunOnCallStatus ApplyCornerAndCentrePassesOnGpu(const DistanceToSurfaceCall& call, DistanceGpuState* state) {
  const std::uint64_t corner_count = ComputeCornerItemCount(call);
  if (corner_count != 0) {
    if (const RunOnCallStatus started = ApplyGpuFunctionAndWaitOnFailure(
            ApplyCornerPass,
            ComputeLaunchSize(corner_count),
            call,
            corner_count,
            state
        );
        started != RunOnCallStatus::kDone) {
      return started;
    }
  }
  const std::uint64_t centre_count = ComputeCellItemCount(call);
  if (centre_count != 0) {
    if (const RunOnCallStatus started = ApplyGpuFunctionAndWaitOnFailure(
            ApplyCentrePass,
            ComputeLaunchSize(centre_count),
            call,
            ComputeFirstCellPlace(call),
            centre_count,
            state
        );
        started != RunOnCallStatus::kDone) {
      return started;
    }
  }
  return RunOnCallStatus::kDone;
}

RunOnCallStatus ChooseCurvatureCellsOnGpu(
    const DistanceToSurfaceCall& call,
    std::uint32_t* destination_of_cell,
    DistanceGpuState* state
) {
  const std::uint64_t cell_count = ComputeCellItemCount(call);
  if (cell_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      ApplyCurvatureChoicePass,
      ComputeLaunchSize(cell_count),
      call,
      ComputeFirstCellPlace(call),
      cell_count,
      destination_of_cell,
      state
  );
}

RunOnCallStatus ComputeCurvaturePointsOnGpu(
    const DistanceToSurfaceCall& call,
    const std::uint32_t* cell_in_range_of_record,
    std::uint64_t record_count,
    DistancesAtCurvaturePoints* records,
    DistanceGpuState* state
) {
  const std::uint64_t item_count = record_count * static_cast<std::uint64_t>(kCurvatureValueCount);
  if (item_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      ApplyCurvatureValuePass,
      ComputeLaunchSize(item_count),
      call,
      cell_in_range_of_record,
      item_count,
      records,
      state
  );
}

RunOnCallStatus
WriteDistanceFailureOnGpu(const DistanceToSurfaceCall& call, std::uint64_t failure_key, DistanceGpuState* state) {
  const std::uint64_t pass = failure_key >> 56U;
  if (pass == kPassCellMoments) {
    const std::uint64_t place_count = ComputeMomentsItemCount(call);
    if (place_count == 0) {
      return RunOnCallStatus::kDone;
    }
    return ApplyGpuFunctionAndWaitOnFailure(
        WriteCellMomentsFailure,
        ComputeLaunchSize(place_count),
        call,
        place_count,
        failure_key,
        state
    );
  }
  if (pass == kPassCorners) {
    const std::uint64_t corner_count = ComputeCornerItemCount(call);
    if (corner_count == 0) {
      return RunOnCallStatus::kDone;
    }
    return ApplyGpuFunctionAndWaitOnFailure(
        WriteCornerFailure,
        ComputeLaunchSize(corner_count),
        call,
        corner_count,
        failure_key,
        state
    );
  }
  const std::uint64_t cell_count = ComputeCellItemCount(call);
  if (cell_count == 0 || (pass != kPassCentres && pass != kPassCurvaturePoints)) {
    return RunOnCallStatus::kDone;
  }
  if (pass == kPassCentres) {
    return ApplyGpuFunctionAndWaitOnFailure(
        WriteCentreFailure,
        ComputeLaunchSize(cell_count),
        call,
        ComputeFirstCellPlace(call),
        cell_count,
        failure_key,
        state
    );
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      WriteCurvatureFailure,
      ComputeLaunchSize(cell_count),
      call,
      ComputeFirstCellPlace(call),
      cell_count,
      failure_key,
      state
  );
}

RunOnCallStatus ReadDistanceToSurfaceStackOnGpu(std::uint64_t* largest_bytes) {
  const std::array<cudaError_t, 12> errors = {
      ApplyLargerStack(ResetGpuState, largest_bytes),
      ApplyLargerStack(OfferBadSizeLevels, largest_bytes),
      ApplyLargerStack(WriteBadSizeLevelFailure, largest_bytes),
      ApplyLargerStack(ApplyCellMomentsPass, largest_bytes),
      ApplyLargerStack(ApplyCornerPass, largest_bytes),
      ApplyLargerStack(ApplyCentrePass, largest_bytes),
      ApplyLargerStack(ApplyCurvatureChoicePass, largest_bytes),
      ApplyLargerStack(ApplyCurvatureValuePass, largest_bytes),
      ApplyLargerStack(WriteCellMomentsFailure, largest_bytes),
      ApplyLargerStack(WriteCornerFailure, largest_bytes),
      ApplyLargerStack(WriteCentreFailure, largest_bytes),
      ApplyLargerStack(WriteCurvatureFailure, largest_bytes),
  };
  for (const cudaError_t error : errors) {
    if (error != cudaSuccess) {
      return ToRunOnCallStatus(error);
    }
  }
  return RunOnCallStatus::kDone;
}

}  // namespace fluidity::pressure
