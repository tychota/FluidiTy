// The GPU half of FindMaterialBoundaries, private to pressure/: the functions declared in
// pressure/material_boundary_gpu.h.
//
// Thin grid-stride loops over the per-item steps of pressure/material_boundary_steps.h, which a CPU test runs over
// every thread of a launch in launch order and in reverse. Each thread reads and writes only what its item names: the
// destination of its face place, or the entry at its position in the list of crossed pieces. Between threads there is
// only one integer atomic, the minimum of the failure key in the status record, so the values do not depend on the
// order of the threads, and no floating-point value is summed between threads. After the first failure, one more launch
// lets the thread that holds the smallest key write its failure to the state, which the CPU reads. A launch never reads
// what it writes: the choice reads the geometry and the distances and writes the destinations, the grouping between the
// two launches reads the destinations and writes the order, the entries read the order, and the default stream runs the
// launches in order. Launches, the wait and statuses go through base/gpu_launch.cuh.
//
// Rounding: the entries are the CPU's code compiled for the GPU with --fmad=false (no fused multiply-add), as the CPU
// builds forbid contraction, so the values are the CPU's to the bit unless a value is NaN, which fails its item.
//
// Stack: the frame of each GPU function is in pressure/material_boundary_gpu.h, measured by ptxas (the build log of the
// CUDA container). Read: docs/method-paper/fluidity-method.typ <sec-liquid-surface>

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>

#include "fluidity/base/gpu_launch.cuh"
#include "fluidity/base/run_on_call.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/pressure/material_boundary_gpu.h"
#include "fluidity/pressure/material_boundary_steps.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_status_record.h"

namespace fluidity::pressure {
namespace {

// The state starts a call at no failure, a zero count and the fault failure. One thread.
__global__ void ResetGpuState(MaterialBoundaryGpuState* state) {
  state->status = PressureStatusRecord{};
  state->failure = PressureFailure{.error = PressureError::kInternalFault};
}

// The pass: one thread for each face place of the blocks of the range writes the destination of its piece and offers a
// failure's key. Item i is the face place first_place + i.
__global__ void ChooseCrossedPieces(
    const MaterialBoundaryCall call,
    std::uint64_t first_place,
    std::uint64_t item_count,
    std::uint32_t* destination,
    MaterialBoundaryGpuState* state
) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < item_count; item += stride.item_step) {
    const std::uint64_t failure_key =
        ApplyCrossedPieceChoiceAt(call, static_cast<std::uint32_t>(first_place + item), destination + item);
    if (failure_key != kNoFailureKey) {
      atomicMin(ToAtomicUint64(&state->status.failure_key), failure_key);
    }
  }
}

// One thread for each crossed piece writes its entry. Item j is the j-th crossed piece, the face place
// first_place + order[j].
__global__ void WriteCrossedPieceEntries(
    const MaterialBoundaryCall call,
    std::uint64_t first_place,
    std::uint64_t crossed_count,
    const std::uint32_t* order,
    MaterialBoundary* entries,
    MaterialBoundaryGpuState* state
) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < crossed_count; item += stride.item_step) {
    const std::uint64_t failure_key =
        ApplyCrossedPieceEntryAt(call, static_cast<std::uint32_t>(first_place + order[item]), entries + item);
    if (failure_key != kNoFailureKey) {
      atomicMin(ToAtomicUint64(&state->status.failure_key), failure_key);
    }
  }
}

// The failure of the item whose key is `failure_key`: its thread writes it to state->failure. The threads compare their
// own key first, recompute only the item that holds it, and write nothing else.
__global__ void WriteFailure(
    const MaterialBoundaryCall call,
    std::uint64_t first_place,
    std::uint64_t item_count,
    std::uint64_t failure_key,
    MaterialBoundaryGpuState* state
) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < item_count; item += stride.item_step) {
    const PressureFailure failure =
        FindMaterialBoundaryFailureIfKeyMatches(call, static_cast<std::uint32_t>(first_place + item), failure_key);
    if (failure.error != PressureError::kNone) {
      state->failure = failure;
    }
  }
}

// The first face place of the blocks of the item range.
std::uint64_t ComputeFirstFacePlace(grid::CellBlockRange item_blocks) {
  return std::uint64_t{item_blocks.first_block} * static_cast<std::uint64_t>(grid::kFacePlacesPerBlock);
}

// The number of face places of the blocks of the item range: 240 for each block.
std::uint64_t ComputeFaceItemCount(grid::CellBlockRange item_blocks) {
  return std::uint64_t{item_blocks.block_count} * static_cast<std::uint64_t>(grid::kFacePlacesPerBlock);
}

}  // namespace

RunOnCallStatus ResetMaterialBoundaryStateOnGpu(MaterialBoundaryGpuState* state) {
  return ApplyGpuFunctionAndWaitOnFailure(ResetGpuState, kOneThread, state);
}

RunOnCallStatus ApplyCrossedPieceChoiceOnGpu(
    const MaterialBoundaryCall& call,
    grid::CellBlockRange item_blocks,
    std::uint32_t* destination,
    MaterialBoundaryGpuState* state
) {
  const std::uint64_t item_count = ComputeFaceItemCount(item_blocks);
  if (item_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      ChooseCrossedPieces,
      ComputeLaunchSize(item_count),
      call,
      ComputeFirstFacePlace(item_blocks),
      item_count,
      destination,
      state
  );
}

RunOnCallStatus ApplyCrossedPieceEntriesOnGpu(
    const MaterialBoundaryCall& call,
    grid::CellBlockRange item_blocks,
    const std::uint32_t* order,
    std::uint32_t crossed_count,
    MaterialBoundary* entries,
    MaterialBoundaryGpuState* state
) {
  if (crossed_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      WriteCrossedPieceEntries,
      ComputeLaunchSize(crossed_count),
      call,
      ComputeFirstFacePlace(item_blocks),
      std::uint64_t{crossed_count},
      order,
      entries,
      state
  );
}

RunOnCallStatus WriteMaterialBoundaryFailureOnGpu(
    const MaterialBoundaryCall& call,
    grid::CellBlockRange item_blocks,
    std::uint64_t failure_key,
    MaterialBoundaryGpuState* state
) {
  const std::uint64_t item_count = ComputeFaceItemCount(item_blocks);
  if (item_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      WriteFailure,
      ComputeLaunchSize(item_count),
      call,
      ComputeFirstFacePlace(item_blocks),
      item_count,
      failure_key,
      state
  );
}

RunOnCallStatus ReadMaterialBoundaryStackOnGpu(std::uint64_t* largest_bytes) {
  const std::array<cudaError_t, 4> errors = {
      ApplyLargerStack(ResetGpuState, largest_bytes),
      ApplyLargerStack(ChooseCrossedPieces, largest_bytes),
      ApplyLargerStack(WriteCrossedPieceEntries, largest_bytes),
      ApplyLargerStack(WriteFailure, largest_bytes),
  };
  for (const cudaError_t error : errors) {
    if (error != cudaSuccess) {
      return ToRunOnCallStatus(error);
    }
  }
  return RunOnCallStatus::kDone;
}

}  // namespace fluidity::pressure
