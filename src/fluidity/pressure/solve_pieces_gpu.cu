// The GPU half of the solve pieces of pressure/flow_imbalance.h and pressure/coupled_solve_pieces.h, private to
// pressure/: the functions declared in pressure/solve_pieces_gpu.h.
//
// Thin grid-stride loops over the per-item steps of pressure/solve_pieces_steps.h, which a CPU test runs over every
// thread of a launch in launch order and in reverse. Each thread reads and writes only what its item names: the entry
// of its connection, equation cell, blob or cell block. A thread for each equation cell gathers the terms of its
// connections in ascending face place, so no thread writes the other end of a connection. Between threads there are
// integer atomics only: the minimum of the failure key in the status record and the minimum of the worst cell place;
// plain stores of the flag that a cell is above its limit, which every storing thread sets to the same 1. No thread
// reads an entry that another thread of the launch writes: a thread that replaces a value reads and writes its own
// entry only. The default stream runs the launches in order, so every launch reads what the launches before it wrote.
// Launches, the wait and statuses go through base/gpu_launch.cuh.
//
// Failures: every item loop calls ReportOffer with the item's outcome. With write_key = kNoFailureKey it offers the
// item's key with an integer minimum; with a key set it copies the failure of the item whose key it is and that is its
// writer (OfferedFailure::is_failure_writer). Two items can hold one key (the two end cells of a connection that fails
// in a gather both offer the key of the connection), and only the cell of the low end writes, so each key has one
// writer.
//
// Rounding: every value is summed in the order of the steps, the CPU's code compiled for the GPU with --fmad=false (no
// fused multiply-add), as the CPU builds forbid contraction, so the values are the CPU's to the bit unless a value is
// NaN.
//
// Stack: the frame of each GPU function is in pressure/solve_pieces_gpu.h, measured by ptxas (the build log of the CUDA
// container). Read: docs/method-paper/fluidity-method.typ <sec-pressure-solve>

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>

#include "fluidity/base/gpu_launch.cuh"
#include "fluidity/base/run_on_call.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/pressure/block_sums_steps.h"
#include "fluidity/pressure/coupled_pieces_steps.h"
#include "fluidity/pressure/coupled_solve_steps.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations_gpu.h"
#include "fluidity/pressure/pressure_equations_steps.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_solve_steps.h"
#include "fluidity/pressure/pressure_status_record.h"
#include "fluidity/pressure/solve_pieces_gpu.h"
#include "fluidity/pressure/solve_pieces_steps.h"

namespace fluidity::pressure {
namespace {

// Reports the outcome of one item: nothing for a success; for a failure, offers its key with an integer atomic minimum
// (write_key is kNoFailureKey), or copies its failure when its key is the one to write and it is the writer of its key.
__device__ void ReportOffer(SolveGpuState* state, std::uint64_t write_key, const OfferedFailure& outcome) {
  if (outcome.failure_key == kNoFailureKey) {
    return;
  }
  if (write_key == kNoFailureKey) {
    atomicMin(ToAtomicUint64(&state->status.failure_key), outcome.failure_key);
  } else if (outcome.failure_key == write_key && outcome.is_failure_writer) {
    state->failure = outcome.failure;
  }
}

// The state starts a call at no failure, the fault failure, the flag at 0 and no worst cell. One thread.
__global__ void ResetGpuState(SolveGpuState* state) {
  state->status = PressureStatusRecord{};
  state->failure = PressureFailure{.error = PressureError::kInternalFault};
  state->is_any_above_limit = 0;
  state->worst_cell_place = grid::kNoIndex;
}

// The status and the failure go back to their start; the flag and the worst cell are kept. One thread.
__global__ void ResetGpuStatus(SolveGpuState* state) {
  state->status = PressureStatusRecord{};
  state->failure = PressureFailure{.error = PressureError::kInternalFault};
}

__global__ void FillDoubles(double* values, std::uint64_t count, double fill) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < count; item += stride.item_step) {
    values[item] = fill;
  }
}

__global__ void FillBytes(std::uint8_t* values, std::uint64_t count, std::uint8_t fill) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < count; item += stride.item_step) {
    values[item] = fill;
  }
}

__global__ void WriteFaceInertias(const SolveGpuCall call, SolveGpuState* state) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.arrays.connection_count; item += stride.item_step) {
    ReportOffer(
        state,
        call.write_key,
        ApplyFaceInertiaAt(call.arrays, call.step_duration, static_cast<std::uint32_t>(item), call.face_output)
    );
  }
}

__global__ void WritePushes(const SolveGpuCall call, SolveGpuState* state) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.arrays.connection_count; item += stride.item_step) {
    ReportOffer(
        state,
        call.write_key,
        ApplyPushOfConnectionAt(
            call.arrays,
            call.pressure,
            call.gas_pressures,
            call.given_terms,
            call.step_duration,
            static_cast<std::uint32_t>(item),
            call.face_output
        )
    );
  }
}

__global__ void ChangeVelocities(const SolveGpuCall call, SolveGpuState* state) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.arrays.connection_count; item += stride.item_step) {
    ReportOffer(
        state,
        call.write_key,
        ApplyPressureAt(
            call.arrays,
            call.pressure,
            call.step_duration,
            static_cast<std::uint32_t>(item),
            call.face_output
        )
    );
  }
}

__global__ void WriteFlowImbalances(const SolveGpuCall call, SolveGpuState* state) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.arrays.equation_count; item += stride.item_step) {
    ReportOffer(
        state,
        call.write_key,
        ApplyFlowImbalanceAt(call.arrays, call.velocity, static_cast<std::uint32_t>(item), call.cell_output)
    );
  }
}

__global__ void WriteVolumeErrors(const SolveGpuCall call, SolveGpuState* state) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.arrays.equation_count; item += stride.item_step) {
    ReportOffer(
        state,
        call.write_key,
        ApplyVolumeErrorAt(
            call.arrays,
            call.pressure,
            call.velocity,
            call.given,
            call.given_terms,
            static_cast<std::uint32_t>(item),
            call.cell_output
        )
    );
  }
}

__global__ void WriteSealedGasEquations(const SolveGpuCall call, SolveGpuState* state) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.arrays.sealed_gas_blob_count; item += stride.item_step) {
    ReportOffer(
        state,
        call.write_key,
        ApplySealedGasEquationAt(
            call.arrays,
            call.step_duration,
            call.pressure,
            call.gas_pressures,
            call.velocity,
            static_cast<std::uint32_t>(item),
            call.blob_volume_errors,
            call.blob_rates
        )
    );
  }
}

// One thread for each sealed gas blob writes the volume error of its equation to call.blob_output, from the blob
// pressures in call.gas_pressures and call.velocity.
__global__ void WriteSealedGasVolumeErrors(const SolveGpuCall call, SolveGpuState* state) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.arrays.sealed_gas_blob_count; item += stride.item_step) {
    ReportOffer(
        state,
        call.write_key,
        ApplySealedGasVolumeErrorAt(
            call.arrays,
            call.step_duration,
            call.given_terms,
            call.gas_pressures,
            call.velocity,
            static_cast<std::uint32_t>(item),
            call.blob_output
        )
    );
  }
}

__global__ void ReduceVolumeErrors(const SolveGpuCall call, SolveGpuState* state) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.arrays.equation_count; item += stride.item_step) {
    ReportOffer(
        state,
        call.write_key,
        ApplyOutflowToVolumeErrorAt(call.arrays, call.values, static_cast<std::uint32_t>(item), call.cell_output)
    );
  }
}

__global__ void WriteOwnWeights(const SolveGpuCall call, SolveGpuState* state) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.arrays.equation_count; item += stride.item_step) {
    ReportOffer(
        state,
        call.write_key,
        ApplyOwnWeightAt(
            call.arrays,
            call.connection_scale,
            call.material_face_scale,
            static_cast<std::uint32_t>(item),
            call.cell_output
        )
    );
  }
}

// One thread for each sealed gas blob writes its own weight to call.blob_output.
__global__ void WriteSealedGasOwnWeights(const SolveGpuCall call, SolveGpuState* state) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.arrays.sealed_gas_blob_count; item += stride.item_step) {
    ReportOffer(
        state,
        call.write_key,
        ApplySealedGasOwnWeightAt(
            call.arrays,
            call.step_duration,
            call.connection_scale,
            static_cast<std::uint32_t>(item),
            call.blob_output
        )
    );
  }
}

__global__ void WriteStartPressures(const SolveGpuCall call) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.arrays.equation_count; item += stride.item_step) {
    ApplyStartPressureAt(call.arrays, static_cast<std::uint32_t>(item), call.cell_output);
  }
}

__global__ void WriteStartPressuresOfBlobs(const SolveGpuCall call) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.arrays.sealed_gas_blob_count; item += stride.item_step) {
    ApplyStartPressureOfBlobAt(call.arrays, static_cast<std::uint32_t>(item), call.blob_output);
  }
}

__global__ void CheckGivenMaterialVelocities(const SolveGpuCall call, SolveGpuState* state) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.arrays.material_face_count; item += stride.item_step) {
    ReportOffer(
        state,
        call.write_key,
        CheckGivenMaterialVelocityAt(call.arrays, call.given.material_velocity, static_cast<std::uint32_t>(item))
    );
  }
}

__global__ void CheckGivenMotions(const SolveGpuCall call, SolveGpuState* state) {
  const GridStride stride = ComputeGridStride();
  const std::size_t entry_count = std::size_t{6} * call.arrays.free_solid_count;
  for (std::size_t item = stride.first_item; item < entry_count; item += stride.item_step) {
    ReportOffer(
        state,
        call.write_key,
        CheckGivenMotionAt(call.given.free_solid_motion, static_cast<std::uint32_t>(item))
    );
  }
}

__global__ void CheckMaterialFaceScales(const SolveGpuCall call, SolveGpuState* state) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.arrays.material_face_count; item += stride.item_step) {
    ReportOffer(
        state,
        call.write_key,
        CheckMaterialFaceScaleAt(call.arrays, call.material_face_scale, static_cast<std::uint32_t>(item))
    );
  }
}

__global__ void WriteMaterialVelocitiesOfFaces(const SolveGpuCall call, SolveGpuState* state) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.arrays.material_face_count; item += stride.item_step) {
    ReportOffer(
        state,
        call.write_key,
        ApplyMaterialVelocityOfFaceAt(
            call.arrays,
            call.pressure,
            static_cast<std::uint32_t>(item),
            call.material_face_output
        )
    );
  }
}

__global__ void WriteMaterialPushes(const SolveGpuCall call, SolveGpuState* state) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.arrays.material_face_count; item += stride.item_step) {
    ReportOffer(
        state,
        call.write_key,
        ApplyMaterialPushAt(
            call.arrays,
            call.pressure,
            call.step_duration,
            static_cast<std::uint32_t>(item),
            call.material_face_output
        )
    );
  }
}

// One thread for each group of pushes writes its six partials, for the pressure in call.pressure.
__global__ void WriteGroupPartialsOfSolids(const SolveGpuCall call) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.arrays.free_solids.group_count; item += stride.item_step) {
    ApplyPushGroupPartialAt(call.arrays, call.arrays.free_solids, call.pressure, static_cast<std::uint32_t>(item));
  }
}

// One thread for each free solid trees its groups' partials into its push sums.
__global__ void WritePushSumsOfSolids(const SolveGpuCall call) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.arrays.free_solid_count; item += stride.item_step) {
    ApplyPushSumOfSolidAt(call.arrays, call.arrays.free_solids, static_cast<std::uint32_t>(item));
  }
}

__global__ void WriteSolidPushes(const SolveGpuCall call, SolveGpuState* state) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.arrays.free_solid_count; item += stride.item_step) {
    ReportOffer(
        state,
        call.write_key,
        ApplySolidPushAt(call.arrays, call.step_duration, static_cast<std::uint32_t>(item), call.solid_output)
    );
  }
}

__global__ void MarkSolvedConnections(const SolveGpuCall call) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.arrays.connection_count; item += stride.item_step) {
    ApplyWasSolvedOfConnectionAt(call.arrays, static_cast<std::uint32_t>(item), call.face_marks);
  }
}

__global__ void MarkSolvedEquations(const SolveGpuCall call) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.arrays.equation_count; item += stride.item_step) {
    ApplyWasSolvedOfEquationAt(call.arrays, static_cast<std::uint32_t>(item), call.cell_marks);
  }
}

__global__ void WriteErrorTerms(const SolveGpuCall call, SolveGpuState* state) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.arrays.equation_count; item += stride.item_step) {
    ReportOffer(
        state,
        call.write_key,
        ApplyErrorTermsAt(
            call.arrays,
            call.values,
            call.max_volume_error_rate,
            static_cast<std::uint32_t>(item),
            call.terms,
            &state->is_any_above_limit
        )
    );
  }
}

__global__ void WriteBlockPartials(const double* values, std::uint32_t block_count, double* partials) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < block_count; item += stride.item_step) {
    partials[item] = ComputeBlockPartial(
        values,
        static_cast<std::uint32_t>(grid::kCellPlacesPerBlock),
        static_cast<std::uint32_t>(item)
    );
  }
}

__global__ void WriteBlockLargests(const double* values, std::uint32_t block_count, double* largest) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < block_count; item += stride.item_step) {
    largest[item] = ComputeLargestOfBlock(
        values,
        static_cast<std::uint32_t>(grid::kCellPlacesPerBlock),
        static_cast<std::uint32_t>(item)
    );
  }
}

__global__ void LowerWorstCell(const SolveGpuCall call, double largest_rate, SolveGpuState* state) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.arrays.equation_count; item += stride.item_step) {
    const std::uint32_t candidate =
        ComputeWorstCandidateAt(call.arrays, call.values, largest_rate, static_cast<std::uint32_t>(item));
    if (candidate != grid::kNoIndex) {
      atomicMin(&state->worst_cell_place, candidate);
    }
  }
}

__global__ void WriteRightSideSquares(const SolveGpuCall call, SolveGpuState* state) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.arrays.equation_count; item += stride.item_step) {
    ReportOffer(
        state,
        call.write_key,
        ApplyRightSideSquareAt(call.arrays, static_cast<std::uint32_t>(item), call.cell_output)
    );
  }
}

// One thread for each equation offers the failure of its weighted value (a value that is not finite in a kSealed blob).
// It writes no value: the weighted values are summed straight from the input by WriteWeightedRunPartials.
__global__ void CheckWeightedValues(const SolveGpuCall call, SolveGpuState* state) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.arrays.equation_count; item += stride.item_step) {
    ReportOffer(
        state,
        call.write_key,
        CheckWeightedValueAt(call.arrays, call.blobs, call.values, call.value_source, static_cast<std::uint32_t>(item))
    );
  }
}

// One thread for each position of the equations listed by blob (work.blob_order). The thread of the first position of
// a run writes the run's partial of filled_volume x value, read from call.values or the carried pressure, at the run's
// rank (work.run_index, the prefix sum of the run flags). The flags were turned into prefix sums, so the start test
// is made again, as pressure_equations_gpu.cu does for the filled volumes.
__global__ void
WriteWeightedRunPartials(const SolveGpuCall call, const EquationGpuWork work, std::uint32_t equation_count) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < equation_count; item += stride.item_step) {
    const auto position = static_cast<std::uint32_t>(item);
    if (ComputeIsBlobRunStartAt(call.arrays.cell_equations, work.blob_order, position)) {
      work.run_partials[work.run_index[position]] = ComputeWeightedRunPartialOfBlobAt(
          call.arrays,
          call.blobs,
          call.values,
          call.value_source,
          work.blob_order,
          equation_count,
          position
      );
    }
  }
}

// One thread for each blob writes its total, math::TreeSum over its run partials in ascending cell block, to
// work.totals[blob]. The same tree as the equations' build (ComputeTotalOfBlobAt).
__global__ void WriteWeightedBlobTotals(const EquationGpuWork work, std::uint32_t blob_count) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < blob_count; item += stride.item_step) {
    work.totals[item] = ComputeTotalOfBlobAt(
        work.run_partials,
        work.run_index[work.first_of_group[item]],
        work.run_index[work.first_of_group[item + 1]]
    );
  }
}

__global__ void WriteMeansOfBlobs(const SolveGpuCall call, std::uint32_t blob_count, SolveGpuState* state) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < blob_count; item += stride.item_step) {
    ReportOffer(
        state,
        call.write_key,
        ApplyMeanOfBlobAt(call.blobs, static_cast<std::uint32_t>(item), call.blob_output)
    );
  }
}

__global__ void RemoveMeans(const SolveGpuCall call) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.arrays.equation_count; item += stride.item_step) {
    ApplyMeanRemovalAt(call.arrays, call.blobs, call.blob_values, static_cast<std::uint32_t>(item), call.cell_output);
  }
}

__global__ void WriteOffsetsOfBlobs(const SolveGpuCall call, std::uint32_t blob_count, SolveGpuState* state) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < blob_count; item += stride.item_step) {
    ReportOffer(
        state,
        call.write_key,
        ApplyOffsetOfBlobAt(call.blobs, static_cast<std::uint32_t>(item), call.blob_values, call.blob_output)
    );
  }
}

__global__ void AddOffsets(const SolveGpuCall call) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.arrays.equation_count; item += stride.item_step) {
    ApplyOffsetAt(call.arrays, call.blobs, call.blob_values, static_cast<std::uint32_t>(item), call.cell_output);
  }
}

__global__ void WriteBlobOffsets(const SolveGpuCall call, std::uint32_t blob_count) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < blob_count; item += stride.item_step) {
    WriteOffsetOfBlobAt(call.blobs_to_write, call.blob_values, static_cast<std::uint32_t>(item));
  }
}

}  // namespace

RunOnCallStatus ResetSolveStateOnGpu(SolveGpuState* state) {
  return ApplyGpuFunctionAndWaitOnFailure(ResetGpuState, kOneThread, state);
}

RunOnCallStatus ResetSolveStatusOnGpu(SolveGpuState* state) {
  return ApplyGpuFunctionAndWaitOnFailure(ResetGpuStatus, kOneThread, state);
}

RunOnCallStatus FillDoublesOnGpu(double* values, std::uint64_t count, double fill) {
  if (count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(FillDoubles, ComputeLaunchSize(count), values, count, fill);
}

RunOnCallStatus FillBytesOnGpu(std::uint8_t* values, std::uint64_t count, std::uint8_t fill) {
  if (count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(FillBytes, ComputeLaunchSize(count), values, count, fill);
}

RunOnCallStatus ApplyFaceInertiaOnGpu(const SolveGpuCall& call, SolveGpuState* state) {
  if (call.arrays.connection_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      WriteFaceInertias,
      ComputeLaunchSize(call.arrays.connection_count),
      call,
      state
  );
}

RunOnCallStatus ApplyPushOnGpu(const SolveGpuCall& call, SolveGpuState* state) {
  if (call.arrays.connection_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(WritePushes, ComputeLaunchSize(call.arrays.connection_count), call, state);
}

RunOnCallStatus ApplyPressureOnGpu(const SolveGpuCall& call, SolveGpuState* state) {
  if (call.arrays.connection_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      ChangeVelocities,
      ComputeLaunchSize(call.arrays.connection_count),
      call,
      state
  );
}

RunOnCallStatus ApplyFlowImbalanceOnGpu(const SolveGpuCall& call, SolveGpuState* state) {
  if (call.arrays.equation_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      WriteFlowImbalances,
      ComputeLaunchSize(call.arrays.equation_count),
      call,
      state
  );
}

RunOnCallStatus ApplyVolumeErrorOnGpu(const SolveGpuCall& call, SolveGpuState* state) {
  if (call.arrays.equation_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      WriteVolumeErrors,
      ComputeLaunchSize(call.arrays.equation_count),
      call,
      state
  );
}

RunOnCallStatus ApplySealedGasEquationsOnGpu(const SolveGpuCall& call, SolveGpuState* state) {
  if (call.arrays.sealed_gas_blob_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      WriteSealedGasEquations,
      ComputeLaunchSize(call.arrays.sealed_gas_blob_count),
      call,
      state
  );
}

RunOnCallStatus ApplyOutflowToVolumeErrorOnGpu(const SolveGpuCall& call, SolveGpuState* state) {
  if (call.arrays.equation_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      ReduceVolumeErrors,
      ComputeLaunchSize(call.arrays.equation_count),
      call,
      state
  );
}

RunOnCallStatus ApplyOwnWeightOnGpu(const SolveGpuCall& call, SolveGpuState* state) {
  if (call.arrays.equation_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(WriteOwnWeights, ComputeLaunchSize(call.arrays.equation_count), call, state);
}

RunOnCallStatus WriteStartPressureOnGpu(const SolveGpuCall& call) {
  if (call.arrays.equation_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(WriteStartPressures, ComputeLaunchSize(call.arrays.equation_count), call);
}

RunOnCallStatus WriteStartPressuresOfBlobsOnGpu(const SolveGpuCall& call) {
  if (call.arrays.sealed_gas_blob_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      WriteStartPressuresOfBlobs,
      ComputeLaunchSize(call.arrays.sealed_gas_blob_count),
      call
  );
}

RunOnCallStatus ApplySealedGasVolumeErrorsOnGpu(const SolveGpuCall& call, SolveGpuState* state) {
  if (call.arrays.sealed_gas_blob_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      WriteSealedGasVolumeErrors,
      ComputeLaunchSize(call.arrays.sealed_gas_blob_count),
      call,
      state
  );
}

RunOnCallStatus ApplySealedGasOwnWeightsOnGpu(const SolveGpuCall& call, SolveGpuState* state) {
  if (call.arrays.sealed_gas_blob_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      WriteSealedGasOwnWeights,
      ComputeLaunchSize(call.arrays.sealed_gas_blob_count),
      call,
      state
  );
}

RunOnCallStatus CheckGivenMaterialVelocitiesOnGpu(const SolveGpuCall& call, SolveGpuState* state) {
  if (call.arrays.material_face_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      CheckGivenMaterialVelocities,
      ComputeLaunchSize(call.arrays.material_face_count),
      call,
      state
  );
}

RunOnCallStatus CheckGivenMotionsOnGpu(const SolveGpuCall& call, SolveGpuState* state) {
  const std::uint64_t entry_count = std::uint64_t{6} * call.arrays.free_solid_count;
  if (entry_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(CheckGivenMotions, ComputeLaunchSize(entry_count), call, state);
}

RunOnCallStatus CheckMaterialFaceScalesOnGpu(const SolveGpuCall& call, SolveGpuState* state) {
  if (call.arrays.material_face_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      CheckMaterialFaceScales,
      ComputeLaunchSize(call.arrays.material_face_count),
      call,
      state
  );
}

RunOnCallStatus ApplyMaterialVelocitiesOfFacesOnGpu(const SolveGpuCall& call, SolveGpuState* state) {
  if (call.arrays.material_face_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      WriteMaterialVelocitiesOfFaces,
      ComputeLaunchSize(call.arrays.material_face_count),
      call,
      state
  );
}

RunOnCallStatus ApplyMaterialPushesOnGpu(const SolveGpuCall& call, SolveGpuState* state) {
  if (call.arrays.material_face_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      WriteMaterialPushes,
      ComputeLaunchSize(call.arrays.material_face_count),
      call,
      state
  );
}

RunOnCallStatus ApplyGroupPartialsOfSolidsOnGpu(const SolveGpuCall& call) {
  if (call.arrays.free_solids.group_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      WriteGroupPartialsOfSolids,
      ComputeLaunchSize(call.arrays.free_solids.group_count),
      call
  );
}

RunOnCallStatus ApplyPushSumsOfSolidsOnGpu(const SolveGpuCall& call) {
  if (call.arrays.free_solid_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(WritePushSumsOfSolids, ComputeLaunchSize(call.arrays.free_solid_count), call);
}

RunOnCallStatus WriteSolidPushesOnGpu(const SolveGpuCall& call, SolveGpuState* state) {
  if (call.arrays.free_solid_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      WriteSolidPushes,
      ComputeLaunchSize(call.arrays.free_solid_count),
      call,
      state
  );
}

RunOnCallStatus WriteWasSolvedOnGpu(const SolveGpuCall& call) {
  if (call.arrays.connection_count > 0) {
    if (const RunOnCallStatus marked = ApplyGpuFunctionAndWaitOnFailure(
            MarkSolvedConnections,
            ComputeLaunchSize(call.arrays.connection_count),
            call
        );
        marked != RunOnCallStatus::kDone) {
      return marked;
    }
  }
  if (call.arrays.equation_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(MarkSolvedEquations, ComputeLaunchSize(call.arrays.equation_count), call);
}

RunOnCallStatus ApplyErrorTermsOnGpu(const SolveGpuCall& call, SolveGpuState* state) {
  if (call.arrays.equation_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(WriteErrorTerms, ComputeLaunchSize(call.arrays.equation_count), call, state);
}

RunOnCallStatus WriteBlockPartialsOnGpu(const double* values, std::uint32_t block_count, double* partials) {
  if (block_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      WriteBlockPartials,
      ComputeLaunchSize(block_count),
      values,
      block_count,
      partials
  );
}

RunOnCallStatus WriteBlockLargestOnGpu(const double* values, std::uint32_t block_count, double* largest) {
  if (block_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      WriteBlockLargests,
      ComputeLaunchSize(block_count),
      values,
      block_count,
      largest
  );
}

RunOnCallStatus ApplyWorstCellOnGpu(const SolveGpuCall& call, double largest_rate, SolveGpuState* state) {
  if (call.arrays.equation_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      LowerWorstCell,
      ComputeLaunchSize(call.arrays.equation_count),
      call,
      largest_rate,
      state
  );
}

RunOnCallStatus ApplyRightSideSquaresOnGpu(const SolveGpuCall& call, SolveGpuState* state) {
  if (call.arrays.equation_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      WriteRightSideSquares,
      ComputeLaunchSize(call.arrays.equation_count),
      call,
      state
  );
}

RunOnCallStatus CheckWeightedValuesOnGpu(const SolveGpuCall& call, SolveGpuState* state) {
  if (call.arrays.equation_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      CheckWeightedValues,
      ComputeLaunchSize(call.arrays.equation_count),
      call,
      state
  );
}

RunOnCallStatus ApplyWeightedBlobTotalsOnGpu(
    const SolveGpuCall& call,
    const EquationGpuWork& work,
    std::uint32_t equation_count,
    std::uint32_t blob_count
) {
  if (equation_count == 0 || blob_count == 0) {
    return RunOnCallStatus::kDone;
  }
  if (const RunOnCallStatus partials = ApplyGpuFunctionAndWaitOnFailure(
          WriteWeightedRunPartials,
          ComputeLaunchSize(equation_count),
          call,
          work,
          equation_count
      );
      partials != RunOnCallStatus::kDone) {
    return partials;
  }
  return ApplyGpuFunctionAndWaitOnFailure(WriteWeightedBlobTotals, ComputeLaunchSize(blob_count), work, blob_count);
}

RunOnCallStatus ApplyMeansOfBlobsOnGpu(const SolveGpuCall& call, std::uint32_t blob_count, SolveGpuState* state) {
  if (blob_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(WriteMeansOfBlobs, ComputeLaunchSize(blob_count), call, blob_count, state);
}

RunOnCallStatus ApplyMeanRemovalOnGpu(const SolveGpuCall& call) {
  if (call.arrays.equation_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(RemoveMeans, ComputeLaunchSize(call.arrays.equation_count), call);
}

RunOnCallStatus ApplyOffsetsOfBlobsOnGpu(const SolveGpuCall& call, std::uint32_t blob_count, SolveGpuState* state) {
  if (blob_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(WriteOffsetsOfBlobs, ComputeLaunchSize(blob_count), call, blob_count, state);
}

RunOnCallStatus ApplyOffsetOnGpu(const SolveGpuCall& call) {
  if (call.arrays.equation_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(AddOffsets, ComputeLaunchSize(call.arrays.equation_count), call);
}

RunOnCallStatus WriteBlobOffsetsOnGpu(const SolveGpuCall& call, std::uint32_t blob_count) {
  if (blob_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(WriteBlobOffsets, ComputeLaunchSize(blob_count), call, blob_count);
}

RunOnCallStatus ReadSolveStackOnGpu(std::uint64_t* largest_bytes) {
  const std::array<cudaError_t, 39> errors = {
      ApplyLargerStack(ResetGpuState, largest_bytes),
      ApplyLargerStack(ResetGpuStatus, largest_bytes),
      ApplyLargerStack(FillDoubles, largest_bytes),
      ApplyLargerStack(FillBytes, largest_bytes),
      ApplyLargerStack(WriteFaceInertias, largest_bytes),
      ApplyLargerStack(WritePushes, largest_bytes),
      ApplyLargerStack(ChangeVelocities, largest_bytes),
      ApplyLargerStack(WriteFlowImbalances, largest_bytes),
      ApplyLargerStack(WriteVolumeErrors, largest_bytes),
      ApplyLargerStack(WriteSealedGasEquations, largest_bytes),
      ApplyLargerStack(WriteSealedGasVolumeErrors, largest_bytes),
      ApplyLargerStack(WriteSealedGasOwnWeights, largest_bytes),
      ApplyLargerStack(ReduceVolumeErrors, largest_bytes),
      ApplyLargerStack(WriteOwnWeights, largest_bytes),
      ApplyLargerStack(WriteStartPressures, largest_bytes),
      ApplyLargerStack(WriteStartPressuresOfBlobs, largest_bytes),
      ApplyLargerStack(CheckGivenMaterialVelocities, largest_bytes),
      ApplyLargerStack(CheckGivenMotions, largest_bytes),
      ApplyLargerStack(CheckMaterialFaceScales, largest_bytes),
      ApplyLargerStack(WriteMaterialVelocitiesOfFaces, largest_bytes),
      ApplyLargerStack(WriteMaterialPushes, largest_bytes),
      ApplyLargerStack(WriteGroupPartialsOfSolids, largest_bytes),
      ApplyLargerStack(WritePushSumsOfSolids, largest_bytes),
      ApplyLargerStack(WriteSolidPushes, largest_bytes),
      ApplyLargerStack(MarkSolvedConnections, largest_bytes),
      ApplyLargerStack(MarkSolvedEquations, largest_bytes),
      ApplyLargerStack(WriteErrorTerms, largest_bytes),
      ApplyLargerStack(WriteBlockPartials, largest_bytes),
      ApplyLargerStack(WriteBlockLargests, largest_bytes),
      ApplyLargerStack(LowerWorstCell, largest_bytes),
      ApplyLargerStack(WriteRightSideSquares, largest_bytes),
      ApplyLargerStack(CheckWeightedValues, largest_bytes),
      ApplyLargerStack(WriteWeightedRunPartials, largest_bytes),
      ApplyLargerStack(WriteWeightedBlobTotals, largest_bytes),
      ApplyLargerStack(WriteMeansOfBlobs, largest_bytes),
      ApplyLargerStack(RemoveMeans, largest_bytes),
      ApplyLargerStack(WriteOffsetsOfBlobs, largest_bytes),
      ApplyLargerStack(AddOffsets, largest_bytes),
      ApplyLargerStack(WriteBlobOffsets, largest_bytes),
  };
  for (const cudaError_t error : errors) {
    if (error != cudaSuccess) {
      return ToRunOnCallStatus(error);
    }
  }
  return RunOnCallStatus::kDone;
}

}  // namespace fluidity::pressure
