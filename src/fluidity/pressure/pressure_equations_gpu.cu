// The GPU half of BuildPressureEquations, ApplyAddedVolumeRate and ComputeBlobOfCell, private to pressure/: the
// functions declared in pressure/pressure_equations_gpu.h.
//
// Thin grid-stride loops over the per-item steps of pressure/pressure_equations_steps.h, which a CPU test runs over
// every thread of a launch in launch order and in reverse. Each thread reads and writes only what its item names: the
// entries of its cell block, cell place, face place, equation, connection, join, blob or run. Between threads there are
// integer atomics only: the minimum of the failure key in the status record, the minimum of a blob's class rank, the
// minimum of a label in the launch over connections and joins, and plain stores of the flag that says a label was
// lowered. Two connections of one equation may lower its label at once; atomicMin keeps the lower one, so a label only
// falls in a launch, as in the CPU's passes, and the passes stop within the CPU's limit with the labels of the CPU
// whatever the order of the threads. The jump launch has one writer for each equation and only lowers. A launch never
// reads what it writes, except the label passes, which read the labels that other threads write by design
// (label_propagation.h). The default stream runs the launches in order, so every launch reads what the launches before
// it wrote. Launches, the wait and statuses go through base/gpu_launch.cuh.
//
// Rounding: every value is summed in the order of the steps, the CPU's code compiled for the GPU with --fmad=false (no
// fused multiply-add), as the CPU builds forbid contraction, so the values are the CPU's to the bit unless a value is
// NaN.
//
// Stack: the frame of each GPU function is in pressure/pressure_equations_gpu.h, measured by ptxas (the build log of
// the CUDA container). Read: docs/method-paper/fluidity-method.typ <sec-pressure>

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>

#include "fluidity/base/gpu_launch.cuh"
#include "fluidity/base/run_on_call.h"
#include "fluidity/pressure/coupled_solve_steps.h"
#include "fluidity/pressure/label_propagation.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations_gpu.h"
#include "fluidity/pressure/pressure_equations_steps.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_status_record.h"

namespace fluidity::pressure {
namespace {

// Offers a failure key to the status record of the state: an integer atomic minimum.
__device__ void OfferFailureKey(EquationGpuState* state, std::uint64_t failure_key) {
  atomicMin(ToAtomicUint64(&state->status.failure_key), failure_key);
}

// The state starts a call at no failure, the fault failure and the flag at 0. One thread.
__global__ void ResetGpuState(EquationGpuState* state) {
  state->status = PressureStatusRecord{};
  state->failure = PressureFailure{.error = PressureError::kInternalFault};
  state->is_label_lowered = 0;
}

// The status and the flag go back to their start; the failure is kept. One thread.
__global__ void ResetGpuStatus(EquationGpuState* state) {
  state->status = PressureStatusRecord{};
  state->is_label_lowered = 0;
}

// One thread for each entry of the list of material boundaries: offers the key of an entry that is out of order or out
// of the grid. Reads the list only.
__global__ void CheckMaterialBoundaries(const EquationCall call, EquationGpuState* state) {
  const GridStride stride = ComputeGridStride();
  const std::uint32_t face_place_count = (call.cell_place_count / kEquationCellsPerBlock) * kEquationFacesPerBlock;
  for (std::size_t item = stride.first_item; item < call.material_boundary_count; item += stride.item_step) {
    const std::uint64_t failure_key =
        ApplyBoundaryListCheckAt(call.material_boundaries, static_cast<std::uint32_t>(item), face_place_count);
    if (failure_key != kNoFailureKey) {
      OfferFailureKey(state, failure_key);
    }
  }
}

__global__ void CopyBoundaries(const MaterialBoundary* from, MaterialBoundary* to, std::uint32_t count) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < count; item += stride.item_step) {
    to[item] = from[item];
  }
}

__global__ void
CountEquationCellsOfBlocks(const CellGeometry* cells, std::uint32_t* equation_of_cell, std::uint32_t block_count) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < block_count; item += stride.item_step) {
    WriteEquationCountOfBlockAt(cells, static_cast<std::uint32_t>(item), equation_of_cell);
  }
}

// One thread: the counts are few, one for each cell block, and the sum is the order of the blocks.
__global__ void SumEquationCountsOfBlocks(std::uint32_t* equation_of_cell, std::uint32_t block_count) {
  static_cast<void>(ApplyEquationCountsToOffsets(equation_of_cell, block_count));
}

__global__ void
NumberCellsOfBlocks(const CellGeometry* cells, std::uint32_t* equation_of_cell, std::uint32_t block_count) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < block_count; item += stride.item_step) {
    ApplyEquationIndexesOfBlockAt(cells, static_cast<std::uint32_t>(item), equation_of_cell);
  }
}

__global__ void CountEquationsOfBlocks(const EquationCall call, const EquationGpuWork work, std::uint32_t block_count) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < block_count; item += stride.item_step) {
    work.block_sums[item] = ComputeEquationCountOfBlockAt(call.cells, static_cast<std::uint32_t>(item));
  }
}

__global__ void WriteEquations(const EquationCall call, const EquationGpuWork work, EquationGpuState* state) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.cell_place_count; item += stride.item_step) {
    const std::uint64_t failure_key = ApplyEquationAt(
        call,
        work.block_sums,
        static_cast<std::uint32_t>(item),
        work.cell_equations,
        work.equation_of_cell,
        work.first_equation_of_block
    );
    if (failure_key != kNoFailureKey) {
      OfferFailureKey(state, failure_key);
    }
  }
}

__global__ void ChooseConnections(const EquationCall call, const EquationGpuWork work, EquationGpuState* state) {
  const GridStride stride = ComputeGridStride();
  const std::size_t face_place_count =
      std::size_t{call.cell_place_count / kEquationCellsPerBlock} * kEquationFacesPerBlock;
  for (std::size_t item = stride.first_item; item < face_place_count; item += stride.item_step) {
    const std::uint64_t failure_key =
        ApplyConnectionChoiceAt(call, static_cast<std::uint32_t>(item), work.connection_flags, work.blob_of_connection);
    if (failure_key != kNoFailureKey) {
      OfferFailureKey(state, failure_key);
    }
  }
}

__global__ void CountConnectionsOfBlocks(const EquationGpuWork work, std::uint32_t block_count) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < block_count; item += stride.item_step) {
    work.block_sums[item] = ComputeConnectionCountOfBlockAt(work.connection_flags, static_cast<std::uint32_t>(item));
  }
}

__global__ void CountSurfaceTensionTermsOfChunks(
    const EquationCall call,
    const EquationGpuWork work,
    std::uint32_t connection_count,
    std::uint32_t block_count
) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < block_count; item += stride.item_step) {
    work.block_sums[item] = ComputeSurfaceTensionTermCountOfChunkAt(
        call,
        work.cell_equations,
        work.connections,
        connection_count,
        static_cast<std::uint32_t>(item)
    );
  }
}

__global__ void WriteConnections(const EquationCall call, const EquationGpuWork work, EquationGpuState* state) {
  const GridStride stride = ComputeGridStride();
  const std::size_t face_place_count =
      std::size_t{call.cell_place_count / kEquationCellsPerBlock} * kEquationFacesPerBlock;
  for (std::size_t item = stride.first_item; item < face_place_count; item += stride.item_step) {
    // A flagged piece that is no connection cannot happen: the choice and this step compute one function. The fault key
    // is offered all the same, so a build that wrote no entry never succeeds.
    const std::uint64_t failure_key = ApplyConnectionEntryAt(
        call,
        work.connection_flags,
        work.block_sums,
        static_cast<std::uint32_t>(item),
        work.connections
    );
    if (failure_key != kNoFailureKey) {
      OfferFailureKey(state, failure_key);
    }
  }
}

__global__ void AddBalances(
    const EquationCall call,
    const EquationGpuWork work,
    std::uint32_t connection_count,
    EquationGpuState* state
) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.equation_count; item += stride.item_step) {
    const BalanceResult balanced = ApplyPiecesToBalanceOfEquation(
        call,
        work.connections,
        connection_count,
        static_cast<std::uint32_t>(item),
        work.cell_equations
    );
    if (balanced.error != PressureError::kNone) {
      OfferFailureKey(state, ComputeBalanceFailureKey(balanced.face_place));
    }
  }
}

__global__ void CheckBalanceSums(const EquationCall call, const EquationGpuWork work, EquationGpuState* state) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.equation_count; item += stride.item_step) {
    const CellEquation& cell = work.cell_equations[item];
    if (CheckBalanceSumsOfEquation(cell).error != PressureError::kNone) {
      OfferFailureKey(state, ComputeBalanceSumFailureKey(cell.cell_index.value));
    }
  }
}

__global__ void WriteStartLabels(const EquationGpuWork work, std::uint32_t equation_count) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < equation_count; item += stride.item_step) {
    work.labels[item] = static_cast<std::uint32_t>(item);
  }
}

// The store of a label in the lowering launches: an atomic minimum. Lowered means the label it replaced was larger.
struct AtomicLabelLowering {
  std::uint32_t* labels;

  __device__ bool operator()(std::uint32_t item, std::uint32_t label) const {
    return atomicMin(&labels[item], label) > label;
  }
};

// One thread for each connection: lowers the labels of its two equations. Sets the flag when it lowered one.
__global__ void
LowerLabelsOverConnections(const EquationGpuWork work, std::uint32_t connection_count, EquationGpuState* state) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < connection_count; item += stride.item_step) {
    if (ApplyJoinedConnectionAt(work.labels, work.connections[item], AtomicLabelLowering{.labels = work.labels})) {
      state->is_label_lowered = 1;
    }
  }
}

// One thread for each join of a free solid: lowers the labels of its two equations. Sets the flag when it lowered one.
__global__ void LowerLabelsOverJoins(const EquationGpuWork work, EquationGpuState* state) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < work.join_count; item += stride.item_step) {
    if (ApplyJoinedPairAt(work.labels, work.join_pairs[item], AtomicLabelLowering{.labels = work.labels})) {
      state->is_label_lowered = 1;
    }
  }
}

// One thread for each blocking-material face: lowers the labels of its two equations when both ends are solved. Sets
// the flag when it lowered one.
__global__ void LowerLabelsOverMaterialFaces(const EquationGpuWork work, EquationGpuState* state) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < work.record.material_face_count; item += stride.item_step) {
    if (ApplyMaterialFaceJoinAt(
            work.labels,
            work.record.material_face_end_low[item],
            work.record.material_face_end_high[item],
            AtomicLabelLowering{.labels = work.labels}
        )) {
      state->is_label_lowered = 1;
    }
  }
}

// One thread for each connection: lowers the labels of its liquid equation and of the hub of its blob when it leads to
// a sealed gas blob. Sets the flag when it lowered one.
__global__ void
LowerLabelsOverBlobConnections(const EquationGpuWork work, std::uint32_t connection_count, EquationGpuState* state) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < connection_count; item += stride.item_step) {
    if (ApplySealedGasJoinAt(
            work.labels,
            work.connections[item],
            work.record.blob_of_connection,
            work.sealed_gas_hubs,
            AtomicLabelLowering{.labels = work.labels}
        )) {
      state->is_label_lowered = 1;
    }
  }
}

// One thread for each equation: pointer jumping. Sets the flag when it lowered a label.
__global__ void JumpLabels(const EquationGpuWork work, std::uint32_t equation_count, EquationGpuState* state) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < equation_count; item += stride.item_step) {
    if (ApplyPointerJump(work.labels, static_cast<std::uint32_t>(item))) {
      state->is_label_lowered = 1;
    }
  }
}

__global__ void WriteRootFlags(const EquationGpuWork work, std::uint32_t equation_count) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < equation_count; item += stride.item_step) {
    work.run_index[item] = ComputeIsBlobRootAt(work.labels, static_cast<std::uint32_t>(item)) ? 1U : 0U;
  }
}

__global__ void WriteBlobNumbers(const EquationGpuWork work, std::uint32_t equation_count, EquationGpuState* state) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < equation_count; item += stride.item_step) {
    const std::uint64_t failure_key = ApplyBlobNumberAt(
        work.labels,
        work.run_index,
        static_cast<std::uint32_t>(item),
        work.cell_equations,
        work.blobs
    );
    if (failure_key != kNoFailureKey) {
      OfferFailureKey(state, failure_key);
    }
  }
}

// The ranks live in work.labels, which the numbering has finished reading.
__global__ void StartBlobRanks(const EquationGpuWork work, std::uint32_t blob_count) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < blob_count; item += stride.item_step) {
    work.labels[item] = ToBlobRank(BlobClass::kSealed);
  }
}

__global__ void OfferRanksOverConnections(const EquationGpuWork work, std::uint32_t connection_count) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < connection_count; item += stride.item_step) {
    std::uint32_t blob = kNoBlob;
    const std::uint32_t rank =
        ComputeBlobRankOfConnectionAt(work.connections[item], work.cell_equations, work.blob_of_connection, &blob);
    if (blob != kNoBlob) {
      atomicMin(&work.labels[blob], rank);
    }
  }
}

// One thread for each blocking-material face: a face with one solved end is a reference end, so it offers the strongest
// rank to the blob of that end.
__global__ void OfferRanksOverMaterialFaces(const EquationGpuWork work) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < work.record.material_face_count; item += stride.item_step) {
    const std::uint32_t blob =
        ComputeBlobOfMaterialFaceAt(work.record, work.cell_equations, static_cast<std::uint32_t>(item));
    if (blob != kNoBlob) {
      atomicMin(&work.labels[blob], ToBlobRank(BlobClass::kHasReferencePressure));
    }
  }
}

__global__ void OfferRanksOverEquations(const EquationGpuWork work, std::uint32_t equation_count) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < equation_count; item += stride.item_step) {
    if (work.cell_equations[item].squeeze_allowance > 0.0) {
      atomicMin(&work.labels[work.cell_equations[item].blob_index], ToBlobRank(BlobClass::kCanBeSqueezed));
    }
  }
}

__global__ void WriteBlobClasses(const EquationGpuWork work, std::uint32_t blob_count) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < blob_count; item += stride.item_step) {
    work.blobs[item].blob_class = ToBlobClass(work.labels[item]);
  }
}

__global__ void WriteDestinations(const EquationGpuWork work, std::uint32_t equation_count) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < equation_count; item += stride.item_step) {
    work.blob_destinations[item] = work.cell_equations[item].blob_index;
  }
}

__global__ void WriteFilledVolumes(const EquationGpuWork work, std::uint32_t equation_count) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < equation_count; item += stride.item_step) {
    work.values[item] = work.cell_equations[item].filled_volume;
  }
}

__global__ void WriteRunFlags(const EquationGpuWork work, std::uint32_t equation_count) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < equation_count; item += stride.item_step) {
    work.run_index[item] =
        ComputeIsBlobRunStartAt(work.cell_equations, work.blob_order, static_cast<std::uint32_t>(item)) ? 1U : 0U;
  }
}

// One thread for each position. The flags were turned into prefix sums, so the start test is made again.
__global__ void WriteRunPartials(const EquationGpuWork work, std::uint32_t equation_count) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < equation_count; item += stride.item_step) {
    const auto position = static_cast<std::uint32_t>(item);
    if (ComputeIsBlobRunStartAt(work.cell_equations, work.blob_order, position)) {
      work.run_partials[work.run_index[position]] =
          ComputeRunPartialOfBlobAt(work.cell_equations, work.blob_order, equation_count, work.values, position);
    }
  }
}

// One thread for each blob sums all run partials of its blob (math::TreeSum). Deterministic and needs no atomic, but a
// blob of millions of cells is one long serial loop in one thread. Enough for the scenes of this task; a large blob
// would sum a long array with one block for each 1024 elements (design 6) instead.
__global__ void WriteBlobTotals(const EquationGpuWork work, std::uint32_t blob_count) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < blob_count; item += stride.item_step) {
    work.totals[item] = ComputeTotalOfBlobAt(
        work.run_partials,
        work.run_index[work.first_of_group[item]],
        work.run_index[work.first_of_group[item + 1]]
    );
  }
}

__global__ void WriteFilledTotals(const EquationGpuWork work, std::uint32_t blob_count) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < blob_count; item += stride.item_step) {
    work.blobs[item].filled_volume = work.totals[item];
  }
}

__global__ void WriteRightHandSides(
    const EquationCall call,
    const EquationGpuWork work,
    std::uint32_t equation_count,
    std::uint32_t connection_count,
    EquationGpuState* state
) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < equation_count; item += stride.item_step) {
    const std::uint64_t failure_key = ApplyRightHandSideAt(
        call,
        work.connections,
        connection_count,
        work.cell_equations,
        work.blobs,
        static_cast<std::uint32_t>(item),
        work.values
    );
    if (failure_key != kNoFailureKey) {
      OfferFailureKey(state, failure_key);
    }
  }
}

__global__ void WriteBlobRates(
    const EquationGpuWork work,
    std::uint32_t blob_count,
    double max_volume_error_rate,
    MismatchCheck mismatch_check,
    EquationGpuState* state
) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < blob_count; item += stride.item_step) {
    const std::uint64_t failure_key = ApplyBlobRateAt(
        work.blobs,
        static_cast<std::uint32_t>(item),
        work.totals[item],
        max_volume_error_rate,
        mismatch_check
    );
    if (failure_key != kNoFailureKey) {
      OfferFailureKey(state, failure_key);
    }
  }
}

__global__ void CheckAddedRates(
    const EquationGpuWork work,
    const double* added_volume_rate,
    std::uint32_t equation_count,
    EquationGpuState* state
) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < equation_count; item += stride.item_step) {
    const std::uint64_t failure_key =
        ApplyAddedRateCheckAt(work.cell_equations, added_volume_rate, static_cast<std::uint32_t>(item));
    if (failure_key != kNoFailureKey) {
      OfferFailureKey(state, failure_key);
    }
  }
}

__global__ void
WriteAddedRates(const EquationGpuWork work, const double* added_volume_rate, std::uint32_t equation_count) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < equation_count; item += stride.item_step) {
    work.cell_equations[item].added_volume_rate = added_volume_rate[work.cell_equations[item].cell_index.value];
  }
}

__global__ void WriteBlobOfCells(
    const EquationGpuWork work,
    std::uint32_t cell_place_count,
    std::uint32_t equation_count,
    std::uint32_t blob_count,
    EquationGpuState* state
) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < cell_place_count; item += stride.item_step) {
    const std::uint64_t failure_key = ApplyBlobOfCellAt(
        work.equation_of_cell,
        work.cell_equations,
        equation_count,
        blob_count,
        static_cast<std::uint32_t>(item),
        work.blob_of_cell
    );
    if (failure_key != kNoFailureKey) {
      OfferFailureKey(state, failure_key);
    }
  }
}

__global__ void CheckSealedGasBlobCells(const EquationCall call, EquationGpuState* state) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.cell_place_count; item += stride.item_step) {
    const std::uint64_t failure_key = ApplySealedGasBlobCellCheckAt(
        call.sealed_gas_blob_of_cell,
        call.sealed_gas_blob_count,
        static_cast<std::uint32_t>(item)
    );
    if (failure_key != kNoFailureKey) {
      OfferFailureKey(state, failure_key);
    }
  }
}

__global__ void
CheckSealedGasBlobFirstCells(const EquationCall call, const EquationGpuWork work, EquationGpuState* state) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.sealed_gas_blob_count; item += stride.item_step) {
    const std::uint64_t failure_key = ApplySealedGasBlobFirstCellCheckAt(
        work.record.sealed_gas_blobs,
        call.sealed_gas_blob_of_cell,
        call.cell_place_count,
        static_cast<std::uint32_t>(item)
    );
    if (failure_key != kNoFailureKey) {
      OfferFailureKey(state, failure_key);
    }
  }
}

__global__ void WriteMaterialFaces(
    const EquationCall call,
    const EquationGpuWork work,
    std::uint32_t face_count,
    EquationGpuState* state
) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < face_count; item += stride.item_step) {
    const std::uint64_t failure_key = ApplyMaterialFaceAt(
        call,
        static_cast<std::uint32_t>(item),
        work.material_face_outputs.coefficients,
        work.material_face_outputs.end_low,
        work.material_face_outputs.end_high,
        work.material_face_outputs.flow_low,
        work.material_face_outputs.flow_high
    );
    if (failure_key != kNoFailureKey) {
      OfferFailureKey(state, failure_key);
    }
  }
}

__global__ void AddMaterialFaceBalances(const EquationGpuWork work, std::uint32_t equation_count) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < equation_count; item += stride.item_step) {
    ApplyMaterialFacesToBalanceOfEquation(
        work.record,
        work.material_face_outputs.flow_low,
        work.material_face_outputs.flow_high,
        static_cast<std::uint32_t>(item),
        work.cell_equations
    );
  }
}

__global__ void WriteBlobConnectionDestinations(
    const EquationGpuWork work,
    std::uint32_t connection_count,
    std::uint32_t blob_count,
    std::uint32_t* destinations
) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < connection_count; item += stride.item_step) {
    destinations[item] = ComputeBlobDestinationOfConnectionAt(
        work.connections,
        work.record.blob_of_connection,
        blob_count,
        static_cast<std::uint32_t>(item)
    );
  }
}

__global__ void WriteSealedGasHubs(const EquationGpuWork work, std::uint32_t blob_count) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < blob_count; item += stride.item_step) {
    work.sealed_gas_hubs[item] = ComputeHubOfSealedGasBlobAt(work.record, static_cast<std::uint32_t>(item));
  }
}

__global__ void WriteSealedGasBlobs(
    const EquationCall call,
    const EquationGpuWork work,
    std::uint32_t blob_count,
    EquationGpuState* state
) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < blob_count; item += stride.item_step) {
    const std::uint64_t failure_key = ApplySealedGasBlobAt(
        work.record,
        work.record.sealed_gas_blobs,
        call.step_duration,
        static_cast<std::uint32_t>(item),
        work.sealed_gas_divisors,
        work.sealed_gas_right_sides
    );
    if (failure_key != kNoFailureKey) {
      OfferFailureKey(state, failure_key);
    }
  }
}

// One thread: decodes the pass and the item of the smallest key and writes that item's failure.
__global__ void WriteFailure(
    const EquationFailureStage stage,
    const EquationCall call,
    const EquationGpuWork work,
    std::uint32_t equation_count,
    const double* added_volume_rate,
    double max_volume_error_rate,
    MismatchCheck mismatch_check,
    std::uint64_t failure_key,
    EquationGpuState* state
) {
  const auto pass = static_cast<std::uint32_t>(failure_key >> 56U);
  const auto item = static_cast<std::uint32_t>(failure_key & (kFailureKeyItemLimit - 1));
  PressureFailure failure;
  if (stage == EquationFailureStage::kMaterialBoundaries) {
    failure = FindBoundaryListFailureIfKeyMatches(call.material_boundaries, item, failure_key);
  } else if (stage == EquationFailureStage::kBuildPasses) {
    if (pass == kPassEquations) {
      failure = FindEquationFailureIfKeyMatches(call, item, failure_key);
    } else if (pass == kPassConnections) {
      failure = FindConnectionFailureIfKeyMatches(call, item, failure_key);
    } else if (pass == kPassBalances) {
      failure = FindBalanceFailureIfKeyMatches(call, item, failure_key);
    } else if (pass == kPassMaterialFaces) {
      failure = FindMaterialFaceFailureIfKeyMatches(call, item, failure_key);
    } else if (pass == kPassBalanceSums) {
      failure = FindBalanceSumFailureIfKeyMatches(work.cell_equations, work.equation_of_cell, item, failure_key);
    }
  } else if (stage == EquationFailureStage::kBlobCells) {
    failure = FindBlobCellFailureIfKeyMatches(work.equation_of_cell, work.values, item, failure_key);
  } else if (stage == EquationFailureStage::kBlobs) {
    failure = FindBlobFailureIfKeyMatches(
        work.blobs,
        work.cell_equations,
        work.equation_of_cell,
        item,
        max_volume_error_rate,
        mismatch_check,
        failure_key
    );
  } else if (stage == EquationFailureStage::kAddedRates) {
    failure = FindAddedRateFailureIfKeyMatches(added_volume_rate, item, failure_key);
  } else if (stage == EquationFailureStage::kSealedGasBlobList) {
    failure = FindSealedGasBlobListFailureIfKeyMatches(
        work.record.sealed_gas_blobs,
        call.sealed_gas_blob_of_cell,
        item,
        failure_key
    );
  } else if (stage == EquationFailureStage::kSealedGasBlobs) {
    failure = FindSealedGasBlobFailureIfKeyMatches(
        work.record,
        work.record.sealed_gas_blobs,
        call.step_duration,
        item,
        failure_key
    );
  } else {
    failure = FindBlobOfCellFailureIfKeyMatches(
        work.equation_of_cell,
        work.cell_equations,
        equation_count,
        item,
        failure_key
    );
  }
  if (failure.error != PressureError::kNone) {
    state->failure = failure;
  }
}

}  // namespace

RunOnCallStatus ResetEquationStateOnGpu(EquationGpuState* state) {
  return ApplyGpuFunctionAndWaitOnFailure(ResetGpuState, kOneThread, state);
}

RunOnCallStatus CheckMaterialBoundariesOnGpu(const EquationCall& call, EquationGpuState* state) {
  if (call.material_boundary_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      CheckMaterialBoundaries,
      ComputeLaunchSize(call.material_boundary_count),
      call,
      state
  );
}

RunOnCallStatus CopyMaterialBoundariesOnGpu(const MaterialBoundary* from, MaterialBoundary* to, std::uint32_t count) {
  if (count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(CopyBoundaries, ComputeLaunchSize(count), from, to, count);
}

RunOnCallStatus ComputeEquationIndexesOnGpu(
    const CellGeometry* cells,
    std::uint32_t* equation_of_cell,
    std::uint32_t block_count,
    std::uint32_t* equation_count
) {
  *equation_count = 0;
  if (block_count == 0) {
    return RunOnCallStatus::kDone;
  }
  if (const RunOnCallStatus counted = ApplyGpuFunctionAndWaitOnFailure(
          CountEquationCellsOfBlocks,
          ComputeLaunchSize(block_count),
          cells,
          equation_of_cell,
          block_count
      );
      counted != RunOnCallStatus::kDone) {
    return counted;
  }
  if (const RunOnCallStatus summed =
          ApplyGpuFunctionAndWaitOnFailure(SumEquationCountsOfBlocks, kOneThread, equation_of_cell, block_count);
      summed != RunOnCallStatus::kDone) {
    return summed;
  }
  // The copy waits for the launches before it. Cell place 1 holds the total until the numbering launch overwrites it.
  std::uint32_t total = 0;
  if (const RunOnCallStatus read =
          ToRunOnCallStatus(cudaMemcpy(&total, equation_of_cell + 1, sizeof(total), cudaMemcpyDeviceToHost));
      read != RunOnCallStatus::kDone) {
    return read;
  }
  if (const RunOnCallStatus numbered = ApplyGpuFunctionAndWaitOnFailure(
          NumberCellsOfBlocks,
          ComputeLaunchSize(block_count),
          cells,
          equation_of_cell,
          block_count
      );
      numbered != RunOnCallStatus::kDone) {
    return numbered;
  }
  *equation_count = total;
  return RunOnCallStatus::kDone;
}

RunOnCallStatus
ComputeEquationBlockCountsOnGpu(const EquationCall& call, const EquationGpuWork& work, std::uint32_t block_count) {
  if (block_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      CountEquationsOfBlocks,
      ComputeLaunchSize(block_count),
      call,
      work,
      block_count
  );
}

RunOnCallStatus ApplyEquationPassOnGpu(const EquationCall& call, const EquationGpuWork& work, EquationGpuState* state) {
  if (call.cell_place_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(WriteEquations, ComputeLaunchSize(call.cell_place_count), call, work, state);
}

RunOnCallStatus
ApplyConnectionChoiceOnGpu(const EquationCall& call, const EquationGpuWork& work, EquationGpuState* state) {
  const std::size_t face_place_count =
      std::size_t{call.cell_place_count / kEquationCellsPerBlock} * kEquationFacesPerBlock;
  if (face_place_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(ChooseConnections, ComputeLaunchSize(face_place_count), call, work, state);
}

RunOnCallStatus ComputeConnectionBlockCountsOnGpu(const EquationGpuWork& work, std::uint32_t block_count) {
  if (block_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(CountConnectionsOfBlocks, ComputeLaunchSize(block_count), work, block_count);
}

RunOnCallStatus ComputeSurfaceTensionTermCountsOnGpu(
    const EquationCall& call,
    const EquationGpuWork& work,
    std::uint32_t connection_count,
    std::uint32_t block_count
) {
  if (block_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      CountSurfaceTensionTermsOfChunks,
      ComputeLaunchSize(block_count),
      call,
      work,
      connection_count,
      block_count
  );
}

RunOnCallStatus
ApplyConnectionEntriesOnGpu(const EquationCall& call, const EquationGpuWork& work, EquationGpuState* state) {
  const std::size_t face_place_count =
      std::size_t{call.cell_place_count / kEquationCellsPerBlock} * kEquationFacesPerBlock;
  if (face_place_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(WriteConnections, ComputeLaunchSize(face_place_count), call, work, state);
}

RunOnCallStatus ApplyBalancesOnGpu(
    const EquationCall& call,
    const EquationGpuWork& work,
    std::uint32_t connection_count,
    EquationGpuState* state
) {
  if (call.equation_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      AddBalances,
      ComputeLaunchSize(call.equation_count),
      call,
      work,
      connection_count,
      state
  );
}

RunOnCallStatus ApplyBalanceSumsOnGpu(const EquationCall& call, const EquationGpuWork& work, EquationGpuState* state) {
  if (call.equation_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(CheckBalanceSums, ComputeLaunchSize(call.equation_count), call, work, state);
}

RunOnCallStatus ApplyStartLabelsOnGpu(const EquationGpuWork& work, std::uint32_t equation_count) {
  if (equation_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(WriteStartLabels, ComputeLaunchSize(equation_count), work, equation_count);
}

RunOnCallStatus ApplyBlobLabelPassOnGpu(
    const EquationGpuWork& work,
    std::uint32_t equation_count,
    std::uint32_t connection_count,
    EquationGpuState* state
) {
  if (const RunOnCallStatus reset = ApplyGpuFunctionAndWaitOnFailure(ResetGpuStatus, kOneThread, state);
      reset != RunOnCallStatus::kDone) {
    return reset;
  }
  if (connection_count > 0) {
    if (const RunOnCallStatus lowered = ApplyGpuFunctionAndWaitOnFailure(
            LowerLabelsOverConnections,
            ComputeLaunchSize(connection_count),
            work,
            connection_count,
            state
        );
        lowered != RunOnCallStatus::kDone) {
      return lowered;
    }
  }
  if (work.join_count > 0) {
    if (const RunOnCallStatus joined =
            ApplyGpuFunctionAndWaitOnFailure(LowerLabelsOverJoins, ComputeLaunchSize(work.join_count), work, state);
        joined != RunOnCallStatus::kDone) {
      return joined;
    }
  }
  if (work.record.material_face_count > 0) {
    if (const RunOnCallStatus faced = ApplyGpuFunctionAndWaitOnFailure(
            LowerLabelsOverMaterialFaces,
            ComputeLaunchSize(work.record.material_face_count),
            work,
            state
        );
        faced != RunOnCallStatus::kDone) {
      return faced;
    }
  }
  if (work.record.sealed_gas_blob_count > 0 && connection_count > 0) {
    if (const RunOnCallStatus gassed = ApplyGpuFunctionAndWaitOnFailure(
            LowerLabelsOverBlobConnections,
            ComputeLaunchSize(connection_count),
            work,
            connection_count,
            state
        );
        gassed != RunOnCallStatus::kDone) {
      return gassed;
    }
  }
  if (equation_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(JumpLabels, ComputeLaunchSize(equation_count), work, equation_count, state);
}

RunOnCallStatus WriteRootFlagsOnGpu(const EquationGpuWork& work, std::uint32_t equation_count) {
  if (equation_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(WriteRootFlags, ComputeLaunchSize(equation_count), work, equation_count);
}

RunOnCallStatus
ApplyBlobNumbersOnGpu(const EquationGpuWork& work, std::uint32_t equation_count, EquationGpuState* state) {
  if (equation_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      WriteBlobNumbers,
      ComputeLaunchSize(equation_count),
      work,
      equation_count,
      state
  );
}

RunOnCallStatus ApplyBlobClassesOnGpu(
    const EquationGpuWork& work,
    std::uint32_t equation_count,
    std::uint32_t connection_count,
    std::uint32_t blob_count
) {
  if (blob_count == 0) {
    return RunOnCallStatus::kDone;
  }
  if (const RunOnCallStatus started =
          ApplyGpuFunctionAndWaitOnFailure(StartBlobRanks, ComputeLaunchSize(blob_count), work, blob_count);
      started != RunOnCallStatus::kDone) {
    return started;
  }
  if (connection_count > 0) {
    if (const RunOnCallStatus offered = ApplyGpuFunctionAndWaitOnFailure(
            OfferRanksOverConnections,
            ComputeLaunchSize(connection_count),
            work,
            connection_count
        );
        offered != RunOnCallStatus::kDone) {
      return offered;
    }
  }
  if (work.record.material_face_count > 0) {
    if (const RunOnCallStatus faced = ApplyGpuFunctionAndWaitOnFailure(
            OfferRanksOverMaterialFaces,
            ComputeLaunchSize(work.record.material_face_count),
            work
        );
        faced != RunOnCallStatus::kDone) {
      return faced;
    }
  }
  if (const RunOnCallStatus squeezed = ApplyGpuFunctionAndWaitOnFailure(
          OfferRanksOverEquations,
          ComputeLaunchSize(equation_count),
          work,
          equation_count
      );
      squeezed != RunOnCallStatus::kDone) {
    return squeezed;
  }
  return ApplyGpuFunctionAndWaitOnFailure(WriteBlobClasses, ComputeLaunchSize(blob_count), work, blob_count);
}

RunOnCallStatus WriteBlobDestinationsOnGpu(const EquationGpuWork& work, std::uint32_t equation_count) {
  if (equation_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(WriteDestinations, ComputeLaunchSize(equation_count), work, equation_count);
}

RunOnCallStatus WriteFilledVolumeValuesOnGpu(const EquationGpuWork& work, std::uint32_t equation_count) {
  if (equation_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(WriteFilledVolumes, ComputeLaunchSize(equation_count), work, equation_count);
}

RunOnCallStatus MarkBlobRunsOnGpu(const EquationGpuWork& work, std::uint32_t equation_count) {
  if (equation_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(WriteRunFlags, ComputeLaunchSize(equation_count), work, equation_count);
}

RunOnCallStatus
ApplyBlobTotalsOnGpu(const EquationGpuWork& work, std::uint32_t equation_count, std::uint32_t blob_count) {
  if (equation_count == 0 || blob_count == 0) {
    return RunOnCallStatus::kDone;
  }
  if (const RunOnCallStatus partials =
          ApplyGpuFunctionAndWaitOnFailure(WriteRunPartials, ComputeLaunchSize(equation_count), work, equation_count);
      partials != RunOnCallStatus::kDone) {
    return partials;
  }
  return ApplyGpuFunctionAndWaitOnFailure(WriteBlobTotals, ComputeLaunchSize(blob_count), work, blob_count);
}

RunOnCallStatus WriteBlobFilledVolumesOnGpu(const EquationGpuWork& work, std::uint32_t blob_count) {
  if (blob_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(WriteFilledTotals, ComputeLaunchSize(blob_count), work, blob_count);
}

RunOnCallStatus ApplyRightHandSidesOnGpu(
    const EquationCall& call,
    const EquationGpuWork& work,
    std::uint32_t equation_count,
    std::uint32_t connection_count,
    EquationGpuState* state
) {
  if (equation_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      WriteRightHandSides,
      ComputeLaunchSize(equation_count),
      call,
      work,
      equation_count,
      connection_count,
      state
  );
}

RunOnCallStatus ApplyBlobRatesOnGpu(
    const EquationGpuWork& work,
    std::uint32_t blob_count,
    double max_volume_error_rate,
    MismatchCheck mismatch_check,
    EquationGpuState* state
) {
  if (blob_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      WriteBlobRates,
      ComputeLaunchSize(blob_count),
      work,
      blob_count,
      max_volume_error_rate,
      mismatch_check,
      state
  );
}

RunOnCallStatus CheckAddedRatesOnGpu(
    const EquationGpuWork& work,
    const double* added_volume_rate,
    std::uint32_t equation_count,
    EquationGpuState* state
) {
  if (equation_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      CheckAddedRates,
      ComputeLaunchSize(equation_count),
      work,
      added_volume_rate,
      equation_count,
      state
  );
}

RunOnCallStatus
WriteAddedRatesOnGpu(const EquationGpuWork& work, const double* added_volume_rate, std::uint32_t equation_count) {
  if (equation_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      WriteAddedRates,
      ComputeLaunchSize(equation_count),
      work,
      added_volume_rate,
      equation_count
  );
}

RunOnCallStatus ApplyBlobOfCellOnGpu(
    const EquationGpuWork& work,
    std::uint32_t cell_place_count,
    std::uint32_t equation_count,
    std::uint32_t blob_count,
    EquationGpuState* state
) {
  if (cell_place_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      WriteBlobOfCells,
      ComputeLaunchSize(cell_place_count),
      work,
      cell_place_count,
      equation_count,
      blob_count,
      state
  );
}

RunOnCallStatus CheckSealedGasBlobListOnGpu(
    const EquationCall& call,
    const EquationGpuWork& work,
    std::uint32_t blob_count,
    EquationGpuState* state
) {
  if (blob_count == 0 && call.sealed_gas_blob_of_cell == nullptr) {
    return RunOnCallStatus::kDone;
  }
  if (const RunOnCallStatus cells = ApplyGpuFunctionAndWaitOnFailure(
          CheckSealedGasBlobCells,
          ComputeLaunchSize(call.cell_place_count),
          call,
          state
      );
      cells != RunOnCallStatus::kDone) {
    return cells;
  }
  if (blob_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      CheckSealedGasBlobFirstCells,
      ComputeLaunchSize(blob_count),
      call,
      work,
      state
  );
}

RunOnCallStatus ApplyMaterialFacesOnGpu(
    const EquationCall& call,
    const EquationGpuWork& work,
    std::uint32_t face_count,
    EquationGpuState* state
) {
  if (face_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      WriteMaterialFaces,
      ComputeLaunchSize(face_count),
      call,
      work,
      face_count,
      state
  );
}

RunOnCallStatus ApplyMaterialFaceBalancesOnGpu(const EquationGpuWork& work, std::uint32_t equation_count) {
  if (equation_count == 0 || work.record.material_face_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      AddMaterialFaceBalances,
      ComputeLaunchSize(equation_count),
      work,
      equation_count
  );
}

RunOnCallStatus WriteBlobConnectionDestinationsOnGpu(
    const EquationGpuWork& work,
    std::uint32_t connection_count,
    std::uint32_t blob_count,
    std::uint32_t* destinations
) {
  if (connection_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      WriteBlobConnectionDestinations,
      ComputeLaunchSize(connection_count),
      work,
      connection_count,
      blob_count,
      destinations
  );
}

RunOnCallStatus WriteSealedGasHubsOnGpu(const EquationGpuWork& work, std::uint32_t blob_count) {
  if (blob_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(WriteSealedGasHubs, ComputeLaunchSize(blob_count), work, blob_count);
}

RunOnCallStatus ApplySealedGasBlobsOnGpu(
    const EquationCall& call,
    const EquationGpuWork& work,
    std::uint32_t blob_count,
    EquationGpuState* state
) {
  if (blob_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      WriteSealedGasBlobs,
      ComputeLaunchSize(blob_count),
      call,
      work,
      blob_count,
      state
  );
}

RunOnCallStatus WriteEquationFailureOnGpu(
    EquationFailureStage stage,
    const EquationCall& call,
    const EquationGpuWork& work,
    std::uint32_t equation_count,
    const double* added_volume_rate,
    double max_volume_error_rate,
    MismatchCheck mismatch_check,
    std::uint64_t failure_key,
    EquationGpuState* state
) {
  return ApplyGpuFunctionAndWaitOnFailure(
      WriteFailure,
      kOneThread,
      stage,
      call,
      work,
      equation_count,
      added_volume_rate,
      max_volume_error_rate,
      mismatch_check,
      failure_key,
      state
  );
}

RunOnCallStatus ReadEquationStackOnGpu(std::uint64_t* largest_bytes) {
  const std::array<cudaError_t, 47> errors = {
      ApplyLargerStack(ResetGpuState, largest_bytes),
      ApplyLargerStack(ResetGpuStatus, largest_bytes),
      ApplyLargerStack(CheckMaterialBoundaries, largest_bytes),
      ApplyLargerStack(CopyBoundaries, largest_bytes),
      ApplyLargerStack(CountEquationCellsOfBlocks, largest_bytes),
      ApplyLargerStack(SumEquationCountsOfBlocks, largest_bytes),
      ApplyLargerStack(NumberCellsOfBlocks, largest_bytes),
      ApplyLargerStack(CountEquationsOfBlocks, largest_bytes),
      ApplyLargerStack(WriteEquations, largest_bytes),
      ApplyLargerStack(ChooseConnections, largest_bytes),
      ApplyLargerStack(CountConnectionsOfBlocks, largest_bytes),
      ApplyLargerStack(WriteConnections, largest_bytes),
      ApplyLargerStack(AddBalances, largest_bytes),
      ApplyLargerStack(CheckBalanceSums, largest_bytes),
      ApplyLargerStack(WriteStartLabels, largest_bytes),
      ApplyLargerStack(LowerLabelsOverConnections, largest_bytes),
      ApplyLargerStack(LowerLabelsOverJoins, largest_bytes),
      ApplyLargerStack(JumpLabels, largest_bytes),
      ApplyLargerStack(WriteRootFlags, largest_bytes),
      ApplyLargerStack(WriteBlobNumbers, largest_bytes),
      ApplyLargerStack(StartBlobRanks, largest_bytes),
      ApplyLargerStack(OfferRanksOverConnections, largest_bytes),
      ApplyLargerStack(OfferRanksOverEquations, largest_bytes),
      ApplyLargerStack(WriteBlobClasses, largest_bytes),
      ApplyLargerStack(WriteDestinations, largest_bytes),
      ApplyLargerStack(WriteFilledVolumes, largest_bytes),
      ApplyLargerStack(WriteRunFlags, largest_bytes),
      ApplyLargerStack(WriteRunPartials, largest_bytes),
      ApplyLargerStack(WriteBlobTotals, largest_bytes),
      ApplyLargerStack(WriteFilledTotals, largest_bytes),
      ApplyLargerStack(WriteRightHandSides, largest_bytes),
      ApplyLargerStack(WriteBlobRates, largest_bytes),
      ApplyLargerStack(CheckAddedRates, largest_bytes),
      ApplyLargerStack(WriteAddedRates, largest_bytes),
      ApplyLargerStack(WriteBlobOfCells, largest_bytes),
      ApplyLargerStack(WriteFailure, largest_bytes),
      ApplyLargerStack(CountSurfaceTensionTermsOfChunks, largest_bytes),
      ApplyLargerStack(LowerLabelsOverMaterialFaces, largest_bytes),
      ApplyLargerStack(LowerLabelsOverBlobConnections, largest_bytes),
      ApplyLargerStack(OfferRanksOverMaterialFaces, largest_bytes),
      ApplyLargerStack(CheckSealedGasBlobCells, largest_bytes),
      ApplyLargerStack(CheckSealedGasBlobFirstCells, largest_bytes),
      ApplyLargerStack(WriteMaterialFaces, largest_bytes),
      ApplyLargerStack(AddMaterialFaceBalances, largest_bytes),
      ApplyLargerStack(WriteBlobConnectionDestinations, largest_bytes),
      ApplyLargerStack(WriteSealedGasHubs, largest_bytes),
      ApplyLargerStack(WriteSealedGasBlobs, largest_bytes),
  };
  for (const cudaError_t error : errors) {
    if (error != cudaSuccess) {
      return ToRunOnCallStatus(error);
    }
  }
  return RunOnCallStatus::kDone;
}

}  // namespace fluidity::pressure
