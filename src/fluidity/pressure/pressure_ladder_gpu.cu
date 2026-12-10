// The GPU half of BuildPressureLadder and ApplyPressureLadder, private to pressure/: the functions declared in
// pressure/pressure_ladder_gpu.h.
//
// Thin grid-stride loops over the per-item steps of pressure/pressure_ladder_steps.h, which a CPU test runs over every
// thread of a launch in launch order and in reverse. Each thread reads and writes only what its item names: its
// equation, connection, coarse cell, coarse connection, cell block or blob. Between threads there are integer atomics
// only: the minimum of the failure key and the maximum of the size level. No thread reads an entry that another thread
// of the same launch writes; the default stream runs the launches in order, so each launch reads what the ones before
// it wrote. Launches, the wait and statuses go through base/gpu_launch.cuh.
//
// Failures: every item loop that can fail calls ReportOffer with the item's outcome. With write_key = kNoFailureKey it
// offers the item's key with an integer minimum; with a key set it copies the failure of the item whose key it is.
//
// Rounding: every value is summed in the order of the steps, the CPU's code compiled for the GPU with --fmad=false, so
// the values are the CPU's to the bit unless a value is NaN.
//
// Stack: the frame of each GPU function is in pressure/pressure_ladder_gpu.h, measured by ptxas.
// Read: docs/method-paper/fluidity-method.typ <sec-pressure-solve>

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "fluidity/base/gpu_launch.cuh"
#include "fluidity/base/run_on_call.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations_steps.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_ladder_gpu.h"
#include "fluidity/pressure/pressure_ladder_steps.h"
#include "fluidity/pressure/pressure_status_record.h"
#include "fluidity/pressure/solve_pieces_steps.h"

namespace fluidity::pressure {
namespace {

// Reports the outcome of one item: nothing for a success; for a failure, offers its key with an integer atomic minimum
// (write_key is kNoFailureKey), or copies its failure when its key is the one to write.
__device__ void ReportOffer(LadderGpuState* state, std::uint64_t write_key, const OfferedFailure& outcome) {
  if (outcome.failure_key == kNoFailureKey) {
    return;
  }
  if (write_key == kNoFailureKey) {
    atomicMin(ToAtomicUint64(&state->status.failure_key), outcome.failure_key);
  } else if (outcome.failure_key == write_key && outcome.is_failure_writer) {
    state->failure = outcome.failure;
  }
}

// Whether the solve that this pass runs in has ended, so that the launch returns at once. A pass that runs on its own
// (no progress record), and a launch that writes a failure (write_key set), never stop.
__device__ bool IsStopped(const LadderGpuCall& call) {
  return call.write_key == kNoFailureKey && call.progress != nullptr && call.progress->end != SolveEnd::kRunning;
}

// Starts `function` over `count` items and waits when the start failed; no launch for no item.
template <typename... Parameters>
RunOnCallStatus
LaunchOver(std::uint64_t count, void (*function)(Parameters...), std::type_identity_t<Parameters>... arguments) {
  if (count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(function, ComputeLaunchSize(count), arguments...);
}

__global__ void ResetState(LadderGpuState* state) {
  *state = LadderGpuState{};
  state->failure = PressureFailure{.error = PressureError::kInternalFault};
}

__global__ void ResetStatus(LadderGpuState* state) {
  state->status = PressureStatusRecord{};
  state->failure = PressureFailure{.error = PressureError::kInternalFault};
}

__global__ void SetMergeSizeLevel(LadderGpuState* state, std::int32_t level) {
  state->merge_size_level = level;
}

__global__ void FillWords(std::uint32_t* values, std::uint64_t count, std::uint32_t fill) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < count; item += stride.item_step) {
    values[item] = fill;
  }
}

__global__ void CopyWords(const std::uint32_t* from, std::uint64_t count, std::uint32_t* to) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < count; item += stride.item_step) {
    to[item] = from[item];
  }
}

__global__ void
WriteGroupCounts(const std::uint32_t* first_of_group, std::uint32_t group_count, std::uint32_t* counts) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < group_count; item += stride.item_step) {
    counts[item] = first_of_group[item + 1] - first_of_group[item];
  }
}

__global__ void CheckScales(const LadderGpuCall call, LadderGpuState* state) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.arrays.equations.connection_count; item += stride.item_step) {
    ReportOffer(state, call.write_key, CheckScaleOfConnectionAt(call.arrays, static_cast<std::uint32_t>(item)));
  }
}

__global__ void WriteConnectionWeights(const LadderGpuCall call, double* weights_zero) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.arrays.equations.connection_count; item += stride.item_step) {
    ApplyRungZeroConnectionWeightAt(call.arrays, static_cast<std::uint32_t>(item), weights_zero);
  }
}

__global__ void WriteOwnWeightsZero(const LadderGpuCall call, double* own_weights_zero) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.arrays.equations.equation_count; item += stride.item_step) {
    own_weights_zero[item] = ComputeRungZeroOwnWeightOfEquation(call.arrays, static_cast<std::uint32_t>(item));
  }
}

__global__ void WriteMaterialPairFlags(const LadderGpuCall call, std::uint32_t* flags) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.arrays.equations.material_face_count;
       item += stride.item_step) {
    flags[item] = ComputeMaterialPairStartFlagAt(call.arrays.equations, static_cast<std::uint32_t>(item));
  }
}

__global__ void WriteMaterialPairs(
    const LadderGpuCall call,
    const std::uint32_t* pair_sums,
    double* weights_zero,
    std::uint64_t* pair_ends
) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.arrays.equations.material_face_count;
       item += stride.item_step) {
    const auto face = static_cast<std::uint32_t>(item);
    if (ComputeMaterialPairStartFlagAt(call.arrays.equations, face) != 0) {
      ApplyMaterialPairAt(call.arrays.equations, face, pair_sums[face], weights_zero, pair_ends);
    }
  }
}

__global__ void
CheckSmoothedDiagonals(const LadderGpuCall call, const std::uint32_t* blob_equation_counts, LadderGpuState* state) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.arrays.equations.equation_count; item += stride.item_step) {
    ReportOffer(
        state,
        call.write_key,
        CheckSmoothedDiagonalAt(call.arrays, blob_equation_counts, static_cast<std::uint32_t>(item))
    );
  }
}

__global__ void FindMergeSizeLevel(const LadderRungOneCall call, LadderGpuState* state) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.equation_count; item += stride.item_step) {
    const int level = ComputeMergingSizeLevelOfEquation(call, static_cast<std::uint32_t>(item));
    if (level > kNoMergeSizeLevel) {
      atomicMax(&state->merge_size_level, level);
    }
  }
}

__global__ void WriteCoarseCountsOfBlocks(const LadderRungOneCall call, std::uint32_t* counts) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.block_count; item += stride.item_step) {
    counts[item] = ComputeCoarseCountOfBlockAt(call, static_cast<std::uint32_t>(item));
  }
}

__global__ void ApplyCoarseCellsOfBlocks(
    const LadderRungOneCall call,
    const std::uint32_t* first_coarse_cell_of_block,
    const LadderRungOneOutputs outputs
) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.block_count; item += stride.item_step) {
    const auto block = static_cast<std::uint32_t>(item);
    ApplyCoarseCellsOfBlockAt(call, block, first_coarse_cell_of_block[block], outputs);
  }
}

__global__ void WriteMemberDestinations(
    const std::uint32_t* coarse_of_lower,
    std::uint32_t lower_cell_count,
    std::uint32_t group_count,
    std::uint32_t* destinations
) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < lower_cell_count; item += stride.item_step) {
    destinations[item] = coarse_of_lower[item] == kNoCoarseCell ? group_count : coarse_of_lower[item];
  }
}

__global__ void ApplyCoarseOwnWeights(
    const LadderGpuCall call,
    const std::uint32_t* member_list,
    const std::uint32_t* group_starts,
    const double* own_weights_below,
    const std::uint32_t* blob_of_cell,
    std::uint32_t first_cell,
    std::uint32_t cell_count,
    LadderGpuState* state
) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < cell_count; item += stride.item_step) {
    ReportOffer(
        state,
        call.write_key,
        ApplyCoarseOwnWeightAt(
            call.arrays,
            member_list,
            group_starts,
            own_weights_below,
            blob_of_cell,
            first_cell,
            static_cast<std::uint32_t>(item)
        )
    );
  }
}

__global__ void WriteCoarseConnectionKeys(
    const LadderGpuCall call,
    LowerRung lower_rung,
    const std::uint64_t* lower_ends,
    const std::uint32_t* coarse_of_lower,
    std::uint32_t lower_connection_count,
    std::uint64_t* keys
) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < lower_connection_count; item += stride.item_step) {
    const auto place = static_cast<std::uint32_t>(item);
    const std::uint32_t connection_count = call.arrays.equations.connection_count;
    if (lower_rung == LowerRung::kRungZero) {
      keys[item] = place < connection_count
          ? ComputeCoarseConnectionKeyOfRungZeroAt(call.arrays.equations.connections, coarse_of_lower, place)
          : ComputeCoarseConnectionKeyAt(lower_ends, coarse_of_lower, place - connection_count);
    } else {
      keys[item] = ComputeCoarseConnectionKeyAt(lower_ends, coarse_of_lower, place);
    }
  }
}

// The entry that is the last kept one writes the count: the keys that are kept come first in the order, so there is one
// such entry, or none when no connection is kept (the count stays 0).
__global__ void FindKeptCount(
    const std::uint64_t* keys,
    const std::uint32_t* order,
    std::uint32_t lower_connection_count,
    LadderGpuState* state
) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < lower_connection_count; item += stride.item_step) {
    const auto position = static_cast<std::uint32_t>(item);
    if (ComputeIsLastKeptEntryAt(keys, order, lower_connection_count, position)) {
      state->kept_count = position + 1;
    }
  }
}

__global__ void WriteGroupHeadFlags(
    const std::uint64_t* keys,
    const std::uint32_t* order,
    std::uint32_t kept_count,
    std::uint32_t entry_count,
    std::uint32_t* flags
) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < entry_count; item += stride.item_step) {
    flags[item] = ComputeGroupHeadFlagAt(keys, order, kept_count, static_cast<std::uint32_t>(item));
  }
}

__global__ void
WriteGroupStarts(const std::uint32_t* head_sums, std::uint32_t entry_count, std::uint32_t* group_starts) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < entry_count; item += stride.item_step) {
    ApplyGroupStartAt(head_sums, static_cast<std::uint32_t>(item), group_starts);
  }
}

__global__ void ApplyCoarseConnections(
    const LadderGpuCall call,
    const double* weights_below,
    const std::uint32_t* order,
    const std::uint64_t* keys,
    const std::uint32_t* blob_of_cell,
    const std::uint32_t* group_starts,
    std::uint32_t group_count,
    std::uint32_t kept_count,
    std::uint32_t first_connection,
    LadderGpuState* state
) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < group_count; item += stride.item_step) {
    const auto group = static_cast<std::uint32_t>(item);
    const std::uint32_t end_entry = group + 1 < group_count ? group_starts[group + 1] : kept_count;
    ReportOffer(
        state,
        call.write_key,
        ApplyCoarseConnectionAt(
            call.arrays,
            weights_below,
            order,
            keys,
            blob_of_cell,
            first_connection,
            group,
            group_starts[group],
            end_entry
        )
    );
  }
}

__global__ void WriteHighEndDestinations(
    const LadderGpuCall call,
    std::uint32_t first_connection,
    std::uint32_t connection_count,
    std::uint32_t* destinations
) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < connection_count; item += stride.item_step) {
    destinations[item] = ToHighEnd(call.arrays.connection_ends[first_connection + item]);
  }
}

__global__ void WriteEmptyBlobEnds(const LadderGpuCall call, std::uint32_t blob_count) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < blob_count; item += stride.item_step) {
    call.arrays.blob_ends[item] = LadderBlobEnd{};
  }
}

__global__ void
WriteTerminalCounts(const std::uint32_t* first_of_group, std::uint32_t blob_count, std::uint32_t* counts) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < blob_count; item += stride.item_step) {
    counts[item] = ComputeTerminalCellCountOfBlobAt(first_of_group, static_cast<std::uint32_t>(item));
  }
}

__global__ void ApplyTerminalBlobs(
    const LadderGpuCall call,
    const std::uint32_t* first_of_group,
    const std::uint32_t* cells_by_blob,
    const std::uint32_t* listed_sums,
    std::uint32_t blob_count,
    std::uint32_t rung,
    std::uint32_t first_listed_before
) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < blob_count; item += stride.item_step) {
    ApplyTerminalBlobAt(
        call.arrays,
        first_of_group,
        cells_by_blob,
        static_cast<std::uint32_t>(item),
        rung,
        first_listed_before + listed_sums[item]
    );
  }
}

__global__ void WriteContinuingFlags(
    const LadderGpuCall call,
    const std::uint32_t* blob_of_cell,
    std::uint32_t cell_count,
    std::uint32_t* flags
) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < cell_count; item += stride.item_step) {
    flags[item] = ComputeContinuingFlagOfCellAt(call.arrays.blob_ends, blob_of_cell, static_cast<std::uint32_t>(item));
  }
}

__global__ void
WriteContinuingCells(const std::uint32_t* continuing_sums, std::uint32_t cell_count, std::uint32_t* continuing) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < cell_count; item += stride.item_step) {
    ApplyContinuingCellAt(continuing_sums, static_cast<std::uint32_t>(item), continuing);
  }
}

__global__ void FindMergeSizeLevelOfRung(
    const std::uint64_t* cell_ids,
    const std::uint32_t* continuing,
    std::uint32_t member_count,
    LadderGpuState* state
) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < member_count; item += stride.item_step) {
    const int level = ComputeSizeLevelOfContinuingMemberAt(cell_ids, continuing, static_cast<std::uint32_t>(item));
    atomicMax(&state->merge_size_level, level);
  }
}

__global__ void WriteMergedKeys(
    const std::uint64_t* cell_ids,
    const std::uint32_t* continuing,
    const std::uint32_t* blob_of_cell,
    std::uint32_t member_count,
    std::int32_t merge_size_level,
    std::uint64_t* merged_ids,
    std::uint64_t* blob_keys
) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < member_count; item += stride.item_step) {
    ApplyMergedKeysAt(
        cell_ids,
        continuing,
        blob_of_cell,
        merge_size_level,
        static_cast<std::uint32_t>(item),
        merged_ids,
        blob_keys
    );
  }
}

__global__ void WriteNewCellFlags(
    const std::uint64_t* merged_ids,
    const std::uint64_t* blob_keys,
    const std::uint32_t* sorted_members,
    std::uint32_t member_count,
    std::uint32_t* flags
) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < member_count; item += stride.item_step) {
    flags[item] = ComputeNewCellFlagAt(merged_ids, blob_keys, sorted_members, static_cast<std::uint32_t>(item));
  }
}

__global__ void ApplyNextRungCells(
    const std::uint64_t* merged_ids,
    const std::uint64_t* blob_keys,
    const std::uint32_t* sorted_members,
    const std::uint32_t* continuing,
    const std::uint32_t* cell_sums,
    std::uint32_t member_count,
    std::uint32_t* coarse_of_lower,
    std::uint64_t* new_ids,
    std::uint32_t* blob_of_next
) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < member_count; item += stride.item_step) {
    ApplyNextRungCellAt(
        merged_ids,
        blob_keys,
        sorted_members,
        continuing,
        cell_sums,
        static_cast<std::uint32_t>(item),
        coarse_of_lower,
        new_ids,
        blob_of_next
    );
  }
}

__global__ void WriteFactorValueCounts(const LadderGpuCall call, std::uint32_t blob_count, std::uint32_t* values) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < blob_count; item += stride.item_step) {
    values[item] = ComputeFactorValueCountOfBlobAt(call.arrays, static_cast<std::uint32_t>(item));
  }
}

__global__ void ApplyFactorRoom(
    const LadderGpuCall call,
    const std::uint32_t* values,
    const std::uint32_t* value_sums,
    std::uint32_t room,
    std::uint32_t blob_count,
    std::uint32_t* fit_values,
    LadderGpuState* state
) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < blob_count; item += stride.item_step) {
    if (!ApplyFactorRoomAt(values, value_sums, room, static_cast<std::uint32_t>(item), fit_values)) {
      atomicAdd(&state->blobs_without_direct_solve, 1U);
    }
  }
}

__global__ void WriteFactorOffsets(
    const LadderGpuCall call,
    const std::uint32_t* values,
    const std::uint32_t* value_sums,
    const std::uint32_t* fit_sums,
    std::uint32_t room,
    std::uint32_t blob_count
) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < blob_count; item += stride.item_step) {
    call.arrays.blob_ends[item].factor_offset =
        ComputeFactorOffsetAt(values, value_sums, fit_sums, room, static_cast<std::uint32_t>(item));
  }
}

__global__ void ApplyBlobFactors(const LadderGpuCall call, std::uint32_t blob_count, LadderGpuState* state) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < blob_count; item += stride.item_step) {
    const auto blob_index = static_cast<std::uint32_t>(item);
    if (call.write_key != kNoFailureKey && ToLadderFactorFailureKey(blob_index) != call.write_key) {
      continue;
    }
    ReportOffer(state, call.write_key, ApplyBlobFactorAt(call.arrays, blob_index));
  }
}

__global__ void CheckInputErrors(const LadderGpuCall call, const double* volume_error, LadderGpuState* state) {
  if (IsStopped(call)) {
    return;
  }
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.arrays.equations.equation_count; item += stride.item_step) {
    ReportOffer(
        state,
        call.write_key,
        CheckInputErrorAt(call.arrays.equations, volume_error, static_cast<std::uint32_t>(item))
    );
  }
}

__global__ void WriteVolumeErrorValues(const LadderGpuCall call, const double* volume_error, double* values) {
  if (IsStopped(call)) {
    return;
  }
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.arrays.equations.equation_count; item += stride.item_step) {
    ApplyVolumeErrorValueAt(call.arrays.equations, volume_error, static_cast<std::uint32_t>(item), values);
  }
}

__global__ void WriteWeightedCorrectionValues(const LadderGpuCall call, const double* corrections, double* values) {
  if (IsStopped(call)) {
    return;
  }
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.arrays.equations.equation_count; item += stride.item_step) {
    ApplyWeightedCorrectionValueAt(call.arrays.equations, corrections, static_cast<std::uint32_t>(item), values);
  }
}

__global__ void ApplyBlobMeans(
    const LadderGpuCall call,
    BlobMeanKind mean_kind,
    std::uint32_t blob_count,
    double* totals,
    LadderGpuState* state
) {
  if (IsStopped(call)) {
    return;
  }
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < blob_count; item += stride.item_step) {
    const auto blob_index = static_cast<std::uint32_t>(item);
    ReportOffer(
        state,
        call.write_key,
        mean_kind == BlobMeanKind::kResultMean ? ApplyResultMeanOfBlobAt(call.arrays.blobs, blob_index, totals)
                                               : ApplyShareOfBlobAt(call.arrays.blobs, blob_index, totals)
    );
  }
}

__global__ void WriteInputErrors(
    const LadderGpuCall call,
    const double* volume_error,
    const double* totals_per_volume,
    double* errors
) {
  if (IsStopped(call)) {
    return;
  }
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.arrays.equations.equation_count; item += stride.item_step) {
    ApplyInputErrorAt(call.arrays, volume_error, totals_per_volume, static_cast<std::uint32_t>(item), errors);
  }
}

__global__ void
WriteDiagonals(const LadderGpuCall call, std::uint32_t rung, std::uint32_t cell_count, double* diagonals) {
  if (IsStopped(call)) {
    return;
  }
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < cell_count; item += stride.item_step) {
    ApplyDiagonalAt(call.arrays, rung, static_cast<std::uint32_t>(item), diagonals);
  }
}

__global__ void ApplyDownCorrections(
    const LadderGpuCall call,
    std::uint32_t rung_count,
    std::uint32_t rung,
    std::uint32_t cell_count,
    const std::uint32_t* first_of_equations_by_blob,
    const double* errors,
    const double* diagonals,
    double* corrections
) {
  if (IsStopped(call)) {
    return;
  }
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < cell_count; item += stride.item_step) {
    ApplyDownCorrectionAt(
        call.arrays,
        rung_count,
        rung,
        static_cast<std::uint32_t>(item),
        first_of_equations_by_blob,
        errors,
        diagonals,
        corrections
    );
  }
}

__global__ void ApplyTerminalDown(
    const LadderGpuCall call,
    std::uint32_t rung,
    std::uint32_t blob_count,
    const double* errors,
    const double* diagonals,
    double* corrections,
    LadderGpuState* state
) {
  if (IsStopped(call)) {
    return;
  }
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < blob_count; item += stride.item_step) {
    ReportOffer(
        state,
        call.write_key,
        ApplyTerminalBlobDownAt(call.arrays, rung, static_cast<std::uint32_t>(item), errors, diagonals, corrections)
    );
  }
}

__global__ void WriteApplied(
    const LadderGpuCall call,
    std::uint32_t rung,
    std::uint32_t cell_count,
    const double* diagonals,
    const double* corrections,
    double* applied
) {
  if (IsStopped(call)) {
    return;
  }
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < cell_count; item += stride.item_step) {
    ApplyEquationsOfCorrectionsAt(call.arrays, rung, static_cast<std::uint32_t>(item), diagonals, corrections, applied);
  }
}

__global__ void WriteCoarseErrors(
    const LadderGpuCall call,
    std::uint32_t rung_above,
    std::uint32_t coarse_count,
    const double* errors,
    const double* applied,
    double* coarse_errors
) {
  if (IsStopped(call)) {
    return;
  }
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < coarse_count; item += stride.item_step) {
    ApplyCoarseErrorAt(call.arrays, rung_above, static_cast<std::uint32_t>(item), errors, applied, coarse_errors);
  }
}

__global__ void AddCoarseCorrections(
    const LadderGpuCall call,
    std::uint32_t rung,
    std::uint32_t cell_count,
    const double* coarse_corrections,
    double* corrections
) {
  if (IsStopped(call)) {
    return;
  }
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < cell_count; item += stride.item_step) {
    ApplyCoarseCorrectionAt(call.arrays, rung, static_cast<std::uint32_t>(item), coarse_corrections, corrections);
  }
}

__global__ void ApplyUpCorrections(
    const LadderGpuCall call,
    std::uint32_t rung_count,
    std::uint32_t rung,
    std::uint32_t cell_count,
    const std::uint32_t* first_of_equations_by_blob,
    const double* errors,
    const double* diagonals,
    const double* applied,
    double* corrections
) {
  if (IsStopped(call)) {
    return;
  }
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < cell_count; item += stride.item_step) {
    ApplyUpCorrectionAt(
        call.arrays,
        rung_count,
        rung,
        static_cast<std::uint32_t>(item),
        first_of_equations_by_blob,
        errors,
        diagonals,
        applied,
        corrections
    );
  }
}

__global__ void ApplyTerminalUp(
    const LadderGpuCall call,
    std::uint32_t rung,
    std::uint32_t blob_count,
    const double* errors,
    const double* diagonals,
    const double* applied,
    double* corrections
) {
  if (IsStopped(call)) {
    return;
  }
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < blob_count; item += stride.item_step) {
    ApplyTerminalBlobUpAt(call.arrays, rung, static_cast<std::uint32_t>(item), errors, diagonals, applied, corrections);
  }
}

__global__ void CheckResults(const LadderGpuCall call, const double* corrections, LadderGpuState* state) {
  if (IsStopped(call)) {
    return;
  }
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.arrays.equations.equation_count; item += stride.item_step) {
    ReportOffer(
        state,
        call.write_key,
        CheckResultAt(call.arrays.equations, corrections, static_cast<std::uint32_t>(item))
    );
  }
}

__global__ void FillChanges(const LadderGpuCall call, std::uint32_t cell_place_count, double* pressure_change) {
  if (IsStopped(call)) {
    return;
  }
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < cell_place_count; item += stride.item_step) {
    pressure_change[item] = 0.0;
  }
}

__global__ void
WriteResults(const LadderGpuCall call, const double* means, double* corrections, double* pressure_change) {
  if (IsStopped(call)) {
    return;
  }
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.arrays.equations.equation_count; item += stride.item_step) {
    ApplyResultAt(call.arrays, means, static_cast<std::uint32_t>(item), corrections, pressure_change);
  }
}

// One thread: ends the solve with the key that the last stage offered, under pass kPassLadder.
__global__ void SettleStage(const LadderGpuCall call, const LadderGpuState* state) {
  if (IsStopped(call) || call.progress == nullptr) {
    return;
  }
  const std::uint64_t ladder_key = state->status.failure_key;
  if (ladder_key == kNoFailureKey) {
    return;
  }
  call.progress->failure_key = ToSettledLadderFailureKey(ladder_key);
  call.progress->end = SolveEnd::kFailed;
}

// One thread: the failure of the pass launched again with a key goes to the solve's record.
__global__ void CopyFailure(const LadderGpuCall call, const LadderGpuState* state) {
  call.progress->failure = state->failure;
}

}  // namespace

RunOnCallStatus ResetLadderStateOnGpu(LadderGpuState* state) {
  return ApplyGpuFunctionAndWaitOnFailure(ResetState, kOneThread, state);
}

RunOnCallStatus ResetLadderStatusOnGpu(LadderGpuState* state) {
  return ApplyGpuFunctionAndWaitOnFailure(ResetStatus, kOneThread, state);
}

RunOnCallStatus SetMergeSizeLevelOnGpu(LadderGpuState* state, std::int32_t level) {
  return ApplyGpuFunctionAndWaitOnFailure(SetMergeSizeLevel, kOneThread, state, level);
}

RunOnCallStatus FillWordsOnGpu(std::uint32_t* values, std::uint64_t count, std::uint32_t fill) {
  return LaunchOver(count, FillWords, values, count, fill);
}

RunOnCallStatus CopyWordsOnGpu(const std::uint32_t* from, std::uint64_t count, std::uint32_t* to) {
  return LaunchOver(count, CopyWords, from, count, to);
}

RunOnCallStatus
WriteGroupCountsOnGpu(const std::uint32_t* first_of_group, std::uint32_t group_count, std::uint32_t* counts) {
  return LaunchOver(group_count, WriteGroupCounts, first_of_group, group_count, counts);
}

RunOnCallStatus CheckScalesOnGpu(const LadderGpuCall& call, LadderGpuState* state) {
  return LaunchOver(call.arrays.equations.connection_count, CheckScales, call, state);
}

RunOnCallStatus WriteRungZeroWeightsOnGpu(const LadderGpuCall& call, double* weights_zero, double* own_weights_zero) {
  if (const RunOnCallStatus weighed =
          LaunchOver(call.arrays.equations.connection_count, WriteConnectionWeights, call, weights_zero);
      weighed != RunOnCallStatus::kDone) {
    return weighed;
  }
  return LaunchOver(call.arrays.equations.equation_count, WriteOwnWeightsZero, call, own_weights_zero);
}

RunOnCallStatus WriteMaterialPairFlagsOnGpu(const LadderGpuCall& call, std::uint32_t* flags) {
  return LaunchOver(call.arrays.equations.material_face_count, WriteMaterialPairFlags, call, flags);
}

RunOnCallStatus WriteMaterialPairsOnGpu(
    const LadderGpuCall& call,
    const std::uint32_t* pair_sums,
    double* weights_zero,
    std::uint64_t* pair_ends
) {
  return LaunchOver(
      call.arrays.equations.material_face_count,
      WriteMaterialPairs,
      call,
      pair_sums,
      weights_zero,
      pair_ends
  );
}

RunOnCallStatus CheckSmoothedDiagonalsOnGpu(
    const LadderGpuCall& call,
    const std::uint32_t* blob_equation_counts,
    LadderGpuState* state
) {
  return LaunchOver(call.arrays.equations.equation_count, CheckSmoothedDiagonals, call, blob_equation_counts, state);
}

RunOnCallStatus FindMergeSizeLevelOnGpu(const LadderRungOneCall& call, LadderGpuState* state) {
  return LaunchOver(call.equation_count, FindMergeSizeLevel, call, state);
}

RunOnCallStatus WriteCoarseCountsOfBlocksOnGpu(const LadderRungOneCall& call, std::uint32_t* counts) {
  return LaunchOver(call.block_count, WriteCoarseCountsOfBlocks, call, counts);
}

RunOnCallStatus ApplyCoarseCellsOfBlocksOnGpu(
    const LadderRungOneCall& call,
    const std::uint32_t* first_coarse_cell_of_block,
    const LadderRungOneOutputs& outputs
) {
  return LaunchOver(call.block_count, ApplyCoarseCellsOfBlocks, call, first_coarse_cell_of_block, outputs);
}

RunOnCallStatus WriteMemberDestinationsOnGpu(
    const std::uint32_t* coarse_of_lower,
    std::uint32_t lower_cell_count,
    std::uint32_t group_count,
    std::uint32_t* destinations
) {
  return LaunchOver(
      lower_cell_count,
      WriteMemberDestinations,
      coarse_of_lower,
      lower_cell_count,
      group_count,
      destinations
  );
}

RunOnCallStatus ApplyCoarseOwnWeightsOnGpu(
    const LadderGpuCall& call,
    const std::uint32_t* member_list,
    const std::uint32_t* group_starts,
    const double* own_weights_below,
    const std::uint32_t* blob_of_cell,
    std::uint32_t first_cell,
    std::uint32_t cell_count,
    LadderGpuState* state
) {
  return LaunchOver(
      cell_count,
      ApplyCoarseOwnWeights,
      call,
      member_list,
      group_starts,
      own_weights_below,
      blob_of_cell,
      first_cell,
      cell_count,
      state
  );
}

RunOnCallStatus WriteCoarseConnectionKeysOnGpu(
    const LadderGpuCall& call,
    LowerRung lower_rung,
    const std::uint64_t* lower_ends,
    const std::uint32_t* coarse_of_lower,
    std::uint32_t lower_connection_count,
    std::uint64_t* keys
) {
  return LaunchOver(
      lower_connection_count,
      WriteCoarseConnectionKeys,
      call,
      lower_rung,
      lower_ends,
      coarse_of_lower,
      lower_connection_count,
      keys
  );
}

RunOnCallStatus FindKeptCountOnGpu(
    const std::uint64_t* keys,
    const std::uint32_t* order,
    std::uint32_t lower_connection_count,
    LadderGpuState* state
) {
  return LaunchOver(lower_connection_count, FindKeptCount, keys, order, lower_connection_count, state);
}

RunOnCallStatus WriteGroupHeadFlagsOnGpu(
    const std::uint64_t* keys,
    const std::uint32_t* order,
    std::uint32_t kept_count,
    std::uint32_t entry_count,
    std::uint32_t* flags
) {
  return LaunchOver(entry_count, WriteGroupHeadFlags, keys, order, kept_count, entry_count, flags);
}

RunOnCallStatus
WriteGroupStartsOnGpu(const std::uint32_t* head_sums, std::uint32_t entry_count, std::uint32_t* group_starts) {
  return LaunchOver(entry_count, WriteGroupStarts, head_sums, entry_count, group_starts);
}

RunOnCallStatus ApplyCoarseConnectionsOnGpu(
    const LadderGpuCall& call,
    const double* weights_below,
    const std::uint32_t* order,
    const std::uint64_t* keys,
    const std::uint32_t* blob_of_cell,
    const std::uint32_t* group_starts,
    std::uint32_t group_count,
    std::uint32_t kept_count,
    std::uint32_t first_connection,
    LadderGpuState* state
) {
  return LaunchOver(
      group_count,
      ApplyCoarseConnections,
      call,
      weights_below,
      order,
      keys,
      blob_of_cell,
      group_starts,
      group_count,
      kept_count,
      first_connection,
      state
  );
}

RunOnCallStatus WriteHighEndDestinationsOnGpu(
    const LadderGpuCall& call,
    std::uint32_t first_connection,
    std::uint32_t connection_count,
    std::uint32_t* destinations
) {
  return LaunchOver(connection_count, WriteHighEndDestinations, call, first_connection, connection_count, destinations);
}

RunOnCallStatus WriteEmptyBlobEndsOnGpu(const LadderGpuCall& call, std::uint32_t blob_count) {
  return LaunchOver(blob_count, WriteEmptyBlobEnds, call, blob_count);
}

RunOnCallStatus
WriteTerminalCountsOnGpu(const std::uint32_t* first_of_group, std::uint32_t blob_count, std::uint32_t* counts) {
  return LaunchOver(blob_count, WriteTerminalCounts, first_of_group, blob_count, counts);
}

RunOnCallStatus ApplyTerminalBlobsOnGpu(
    const LadderGpuCall& call,
    const std::uint32_t* first_of_group,
    const std::uint32_t* cells_by_blob,
    const std::uint32_t* listed_sums,
    std::uint32_t blob_count,
    std::uint32_t rung,
    std::uint32_t first_listed_before
) {
  return LaunchOver(
      blob_count,
      ApplyTerminalBlobs,
      call,
      first_of_group,
      cells_by_blob,
      listed_sums,
      blob_count,
      rung,
      first_listed_before
  );
}

RunOnCallStatus WriteContinuingFlagsOnGpu(
    const LadderGpuCall& call,
    const std::uint32_t* blob_of_cell,
    std::uint32_t cell_count,
    std::uint32_t* flags
) {
  return LaunchOver(cell_count, WriteContinuingFlags, call, blob_of_cell, cell_count, flags);
}

RunOnCallStatus
WriteContinuingCellsOnGpu(const std::uint32_t* continuing_sums, std::uint32_t cell_count, std::uint32_t* continuing) {
  return LaunchOver(cell_count, WriteContinuingCells, continuing_sums, cell_count, continuing);
}

RunOnCallStatus FindMergeSizeLevelOfRungOnGpu(
    const std::uint64_t* cell_ids,
    const std::uint32_t* continuing,
    std::uint32_t member_count,
    LadderGpuState* state
) {
  return LaunchOver(member_count, FindMergeSizeLevelOfRung, cell_ids, continuing, member_count, state);
}

RunOnCallStatus WriteMergedKeysOnGpu(
    const std::uint64_t* cell_ids,
    const std::uint32_t* continuing,
    const std::uint32_t* blob_of_cell,
    std::uint32_t member_count,
    std::int32_t merge_size_level,
    std::uint64_t* merged_ids,
    std::uint64_t* blob_keys
) {
  return LaunchOver(
      member_count,
      WriteMergedKeys,
      cell_ids,
      continuing,
      blob_of_cell,
      member_count,
      merge_size_level,
      merged_ids,
      blob_keys
  );
}

RunOnCallStatus WriteNewCellFlagsOnGpu(
    const std::uint64_t* merged_ids,
    const std::uint64_t* blob_keys,
    const std::uint32_t* sorted_members,
    std::uint32_t member_count,
    std::uint32_t* flags
) {
  return LaunchOver(member_count, WriteNewCellFlags, merged_ids, blob_keys, sorted_members, member_count, flags);
}

RunOnCallStatus ApplyNextRungCellsOnGpu(
    const std::uint64_t* merged_ids,
    const std::uint64_t* blob_keys,
    const std::uint32_t* sorted_members,
    const std::uint32_t* continuing,
    const std::uint32_t* cell_sums,
    std::uint32_t member_count,
    std::uint32_t* coarse_of_lower,
    std::uint64_t* new_ids,
    std::uint32_t* blob_of_next
) {
  return LaunchOver(
      member_count,
      ApplyNextRungCells,
      merged_ids,
      blob_keys,
      sorted_members,
      continuing,
      cell_sums,
      member_count,
      coarse_of_lower,
      new_ids,
      blob_of_next
  );
}

RunOnCallStatus
WriteFactorValueCountsOnGpu(const LadderGpuCall& call, std::uint32_t blob_count, std::uint32_t* values) {
  return LaunchOver(blob_count, WriteFactorValueCounts, call, blob_count, values);
}

RunOnCallStatus ApplyFactorRoomOnGpu(
    const LadderGpuCall& call,
    const std::uint32_t* values,
    const std::uint32_t* value_sums,
    std::uint32_t room,
    std::uint32_t blob_count,
    std::uint32_t* fit_values,
    LadderGpuState* state
) {
  return LaunchOver(blob_count, ApplyFactorRoom, call, values, value_sums, room, blob_count, fit_values, state);
}

RunOnCallStatus WriteFactorOffsetsOnGpu(
    const LadderGpuCall& call,
    const std::uint32_t* values,
    const std::uint32_t* value_sums,
    const std::uint32_t* fit_sums,
    std::uint32_t room,
    std::uint32_t blob_count
) {
  return LaunchOver(blob_count, WriteFactorOffsets, call, values, value_sums, fit_sums, room, blob_count);
}

RunOnCallStatus ApplyBlobFactorsOnGpu(const LadderGpuCall& call, std::uint32_t blob_count, LadderGpuState* state) {
  return LaunchOver(blob_count, ApplyBlobFactors, call, blob_count, state);
}

RunOnCallStatus CheckInputErrorsOnGpu(const LadderGpuCall& call, const double* volume_error, LadderGpuState* state) {
  return LaunchOver(call.arrays.equations.equation_count, CheckInputErrors, call, volume_error, state);
}

RunOnCallStatus WriteVolumeErrorValuesOnGpu(const LadderGpuCall& call, const double* volume_error, double* values) {
  return LaunchOver(call.arrays.equations.equation_count, WriteVolumeErrorValues, call, volume_error, values);
}

RunOnCallStatus
WriteWeightedCorrectionValuesOnGpu(const LadderGpuCall& call, const double* corrections, double* values) {
  return LaunchOver(call.arrays.equations.equation_count, WriteWeightedCorrectionValues, call, corrections, values);
}

RunOnCallStatus ApplyBlobMeansOnGpu(
    const LadderGpuCall& call,
    BlobMeanKind mean_kind,
    std::uint32_t blob_count,
    double* totals,
    LadderGpuState* state
) {
  return LaunchOver(blob_count, ApplyBlobMeans, call, mean_kind, blob_count, totals, state);
}

RunOnCallStatus WriteInputErrorsOnGpu(
    const LadderGpuCall& call,
    const double* volume_error,
    const double* totals_per_volume,
    double* errors
) {
  return LaunchOver(
      call.arrays.equations.equation_count,
      WriteInputErrors,
      call,
      volume_error,
      totals_per_volume,
      errors
  );
}

RunOnCallStatus
WriteDiagonalsOnGpu(const LadderGpuCall& call, std::uint32_t rung, std::uint32_t cell_count, double* diagonals) {
  return LaunchOver(cell_count, WriteDiagonals, call, rung, cell_count, diagonals);
}

RunOnCallStatus ApplyDownCorrectionsOnGpu(
    const LadderGpuCall& call,
    std::uint32_t rung_count,
    std::uint32_t rung,
    std::uint32_t cell_count,
    const std::uint32_t* first_of_equations_by_blob,
    const double* errors,
    const double* diagonals,
    double* corrections
) {
  return LaunchOver(
      cell_count,
      ApplyDownCorrections,
      call,
      rung_count,
      rung,
      cell_count,
      first_of_equations_by_blob,
      errors,
      diagonals,
      corrections
  );
}

RunOnCallStatus ApplyTerminalDownOnGpu(
    const LadderGpuCall& call,
    std::uint32_t rung,
    std::uint32_t blob_count,
    const double* errors,
    const double* diagonals,
    double* corrections,
    LadderGpuState* state
) {
  return LaunchOver(blob_count, ApplyTerminalDown, call, rung, blob_count, errors, diagonals, corrections, state);
}

RunOnCallStatus WriteAppliedOnGpu(
    const LadderGpuCall& call,
    std::uint32_t rung,
    std::uint32_t cell_count,
    const double* diagonals,
    const double* corrections,
    double* applied
) {
  return LaunchOver(cell_count, WriteApplied, call, rung, cell_count, diagonals, corrections, applied);
}

RunOnCallStatus WriteCoarseErrorsOnGpu(
    const LadderGpuCall& call,
    std::uint32_t rung_above,
    std::uint32_t coarse_count,
    const double* errors,
    const double* applied,
    double* coarse_errors
) {
  return LaunchOver(coarse_count, WriteCoarseErrors, call, rung_above, coarse_count, errors, applied, coarse_errors);
}

RunOnCallStatus AddCoarseCorrectionsOnGpu(
    const LadderGpuCall& call,
    std::uint32_t rung,
    std::uint32_t cell_count,
    const double* coarse_corrections,
    double* corrections
) {
  return LaunchOver(cell_count, AddCoarseCorrections, call, rung, cell_count, coarse_corrections, corrections);
}

RunOnCallStatus ApplyUpCorrectionsOnGpu(
    const LadderGpuCall& call,
    std::uint32_t rung_count,
    std::uint32_t rung,
    std::uint32_t cell_count,
    const std::uint32_t* first_of_equations_by_blob,
    const double* errors,
    const double* diagonals,
    const double* applied,
    double* corrections
) {
  return LaunchOver(
      cell_count,
      ApplyUpCorrections,
      call,
      rung_count,
      rung,
      cell_count,
      first_of_equations_by_blob,
      errors,
      diagonals,
      applied,
      corrections
  );
}

RunOnCallStatus ApplyTerminalUpOnGpu(
    const LadderGpuCall& call,
    std::uint32_t rung,
    std::uint32_t blob_count,
    const double* errors,
    const double* diagonals,
    const double* applied,
    double* corrections
) {
  return LaunchOver(blob_count, ApplyTerminalUp, call, rung, blob_count, errors, diagonals, applied, corrections);
}

RunOnCallStatus CheckResultsOnGpu(const LadderGpuCall& call, const double* corrections, LadderGpuState* state) {
  return LaunchOver(call.arrays.equations.equation_count, CheckResults, call, corrections, state);
}

RunOnCallStatus WriteResultsOnGpu(
    const LadderGpuCall& call,
    const double* means,
    std::uint32_t cell_place_count,
    double* corrections,
    double* pressure_change
) {
  if (const RunOnCallStatus filled = LaunchOver(cell_place_count, FillChanges, call, cell_place_count, pressure_change);
      filled != RunOnCallStatus::kDone) {
    return filled;
  }
  return LaunchOver(call.arrays.equations.equation_count, WriteResults, call, means, corrections, pressure_change);
}

RunOnCallStatus SettleLadderStageOnGpu(const LadderGpuCall& call, const LadderGpuState* state) {
  return ApplyGpuFunctionAndWaitOnFailure(SettleStage, kOneThread, call, state);
}

RunOnCallStatus CopyLadderFailureOnGpu(const LadderGpuCall& call, const LadderGpuState* state) {
  return ApplyGpuFunctionAndWaitOnFailure(CopyFailure, kOneThread, call, state);
}

RunOnCallStatus ReadLadderStackOnGpu(std::uint64_t* largest_bytes) {
  const std::array<cudaError_t, 54> errors = {
      ApplyLargerStack(ResetState, largest_bytes),
      ApplyLargerStack(ResetStatus, largest_bytes),
      ApplyLargerStack(SetMergeSizeLevel, largest_bytes),
      ApplyLargerStack(FillWords, largest_bytes),
      ApplyLargerStack(CopyWords, largest_bytes),
      ApplyLargerStack(WriteGroupCounts, largest_bytes),
      ApplyLargerStack(CheckScales, largest_bytes),
      ApplyLargerStack(WriteConnectionWeights, largest_bytes),
      ApplyLargerStack(WriteOwnWeightsZero, largest_bytes),
      ApplyLargerStack(CheckSmoothedDiagonals, largest_bytes),
      ApplyLargerStack(WriteMaterialPairFlags, largest_bytes),
      ApplyLargerStack(WriteMaterialPairs, largest_bytes),
      ApplyLargerStack(FindMergeSizeLevel, largest_bytes),
      ApplyLargerStack(WriteCoarseCountsOfBlocks, largest_bytes),
      ApplyLargerStack(ApplyCoarseCellsOfBlocks, largest_bytes),
      ApplyLargerStack(WriteMemberDestinations, largest_bytes),
      ApplyLargerStack(ApplyCoarseOwnWeights, largest_bytes),
      ApplyLargerStack(WriteCoarseConnectionKeys, largest_bytes),
      ApplyLargerStack(FindKeptCount, largest_bytes),
      ApplyLargerStack(WriteGroupHeadFlags, largest_bytes),
      ApplyLargerStack(WriteGroupStarts, largest_bytes),
      ApplyLargerStack(ApplyCoarseConnections, largest_bytes),
      ApplyLargerStack(WriteHighEndDestinations, largest_bytes),
      ApplyLargerStack(WriteEmptyBlobEnds, largest_bytes),
      ApplyLargerStack(WriteTerminalCounts, largest_bytes),
      ApplyLargerStack(ApplyTerminalBlobs, largest_bytes),
      ApplyLargerStack(WriteContinuingFlags, largest_bytes),
      ApplyLargerStack(WriteContinuingCells, largest_bytes),
      ApplyLargerStack(FindMergeSizeLevelOfRung, largest_bytes),
      ApplyLargerStack(WriteMergedKeys, largest_bytes),
      ApplyLargerStack(WriteNewCellFlags, largest_bytes),
      ApplyLargerStack(ApplyNextRungCells, largest_bytes),
      ApplyLargerStack(WriteFactorValueCounts, largest_bytes),
      ApplyLargerStack(ApplyFactorRoom, largest_bytes),
      ApplyLargerStack(WriteFactorOffsets, largest_bytes),
      ApplyLargerStack(ApplyBlobFactors, largest_bytes),
      ApplyLargerStack(CheckInputErrors, largest_bytes),
      ApplyLargerStack(WriteVolumeErrorValues, largest_bytes),
      ApplyLargerStack(WriteWeightedCorrectionValues, largest_bytes),
      ApplyLargerStack(ApplyBlobMeans, largest_bytes),
      ApplyLargerStack(WriteInputErrors, largest_bytes),
      ApplyLargerStack(WriteDiagonals, largest_bytes),
      ApplyLargerStack(ApplyDownCorrections, largest_bytes),
      ApplyLargerStack(ApplyTerminalDown, largest_bytes),
      ApplyLargerStack(WriteApplied, largest_bytes),
      ApplyLargerStack(WriteCoarseErrors, largest_bytes),
      ApplyLargerStack(AddCoarseCorrections, largest_bytes),
      ApplyLargerStack(ApplyUpCorrections, largest_bytes),
      ApplyLargerStack(ApplyTerminalUp, largest_bytes),
      ApplyLargerStack(CheckResults, largest_bytes),
      ApplyLargerStack(FillChanges, largest_bytes),
      ApplyLargerStack(WriteResults, largest_bytes),
      ApplyLargerStack(SettleStage, largest_bytes),
      ApplyLargerStack(CopyFailure, largest_bytes),
  };
  for (const cudaError_t error : errors) {
    if (error != cudaSuccess) {
      return ToRunOnCallStatus(error);
    }
  }
  return RunOnCallStatus::kDone;
}

}  // namespace fluidity::pressure
