// Proves that the shared header pressure/pressure_ladder_steps.h compiles as GPU code: label no_gpu.
//
// The GPU functions below are never launched. Compiling them in the CUDA container makes the CUDA compiler read the
// steps of the ladder (the merged cell, the per-block numbering of rung 1, the sums of a coarse cell, the Cholesky
// factor of a blob and the steps of one pass down and up) in GPU code. A shared header that includes a CPU-only header
// fails to compile in the CUDA container. That compile is the proof; the tests only take the functions' addresses,
// which needs no GPU.

#include <gtest/gtest.h>

#include <cstdint>

#include "fluidity/pressure/pressure_ladder_steps.h"

namespace fluidity::pressure {
namespace {

// One thread per cell block of rung 1: counts the coarse cells of the block and numbers them.
__global__ void WriteCoarseCellsOfBlocks(
    const LadderRungOneCall* call,
    const std::uint32_t* first_coarse_cell_of_block,
    LadderRungOneOutputs outputs,
    std::uint32_t* coarse_counts
) {
  const std::uint32_t block = threadIdx.x;
  coarse_counts[block] = ComputeCoarseCountOfBlockAt(*call, block);
  ApplyCoarseCellsOfBlockAt(*call, block, first_coarse_cell_of_block[block], outputs);
}

// One thread per coarse cell: the own weight and the merged cell of the first member.
__global__ void WriteCoarseCells(
    const std::uint32_t* member_list,
    const std::uint32_t* group_starts,
    const double* own_weights_below,
    const std::uint64_t* cell_ids_below,
    int merge_size_level,
    double* own_weights,
    std::uint64_t* merged_ids
) {
  const std::uint32_t cell = threadIdx.x;
  own_weights[cell] =
      ComputeCoarseOwnWeightAt(member_list, group_starts[cell], group_starts[cell + 1], own_weights_below);
  const grid::CellId first_member_cell = {.value = cell_ids_below[member_list[group_starts[cell]]]};
  merged_ids[cell] = ComputeMergedCellId(first_member_cell, merge_size_level).value;
}

// One thread per coarse connection: the weight summed over its connections of the rung below, and the packed ends.
__global__ void WriteCoarseConnections(
    const double* weights_below,
    const std::uint32_t* kept_places,
    const std::uint32_t* connection_order,
    const std::uint32_t* group_starts,
    const std::uint32_t* low_cells,
    const std::uint32_t* high_cells,
    double* weights,
    std::uint64_t* ends
) {
  const std::uint32_t connection = threadIdx.x;
  weights[connection] = ComputeCoarseConnectionWeightAt(
      weights_below,
      kept_places,
      connection_order,
      group_starts[connection],
      group_starts[connection + 1]
  );
  ends[connection] = ToConnectionKey(low_cells[connection], high_cells[connection]);
}

// One thread per blob that is solved directly: the Cholesky factor of its matrix.
__global__ void WriteFactorsOfBlobs(
    double* matrices,
    const std::uint32_t* cell_counts,
    const BlobClass* blob_classes,
    std::uint32_t* error_unknowns
) {
  const std::uint32_t blob = threadIdx.x;
  const std::uint32_t unknown_count = ComputeUnknownCountOfBlob(cell_counts[blob], blob_classes[blob]);
  const CholeskyResult result =
      ComputeCholeskyFactorInPlace(matrices + (blob * kMaxDirectSolveCells * kMaxDirectSolveCells), unknown_count);
  error_unknowns[blob] = result.error == PressureError::kNone ? 0U : result.unknown + 1U;
}

// One thread per cell of a rung: the Jacobi correction down and up, with the remaining error between.
__global__ void WriteJacobiCorrections(
    const double* errors,
    const double* diagonals,
    const double* equations_of_correction,
    double* corrections
) {
  const std::uint32_t cell = threadIdx.x;
  const double down = ComputeJacobiDownCorrection(errors[cell], diagonals[cell]);
  corrections[cell] = ComputeJacobiUpCorrection(down, errors[cell], equations_of_correction[cell], diagonals[cell]);
}

// One thread per equation cell: the error less the share of its blob's total, and the correction less the blob's mean.
__global__ void WriteSealedBlobShares(
    const double* errors,
    const double* filled_volumes,
    const double* totals_per_volume,
    const double* means,
    const std::uint32_t* blobs,
    double* shared_errors,
    double* centred_corrections
) {
  const std::uint32_t cell = threadIdx.x;
  shared_errors[cell] = ComputeErrorLessTotalShare(errors[cell], filled_volumes[cell], totals_per_volume[blobs[cell]]);
  centred_corrections[cell] = ComputeResultLessMean(errors[cell], means[blobs[cell]]);
}

// One thread per blob that is solved directly: the solve with its factor.
__global__ void WriteSolutionsOfBlobs(const double* factors, const std::uint32_t* unknown_counts, double* values) {
  const std::uint32_t blob = threadIdx.x;
  ApplyCholeskySolveInPlace(
      factors + (blob * kMaxDirectSolveCells * kMaxDirectSolveCells),
      unknown_counts[blob],
      values + (blob * kMaxDirectSolveCells)
  );
}

TEST(WriteCoarseCellsOfBlocks, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &WriteCoarseCellsOfBlocks;
  EXPECT_NE(function_address, nullptr);
}

TEST(WriteCoarseCells, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &WriteCoarseCells;
  EXPECT_NE(function_address, nullptr);
}

TEST(WriteCoarseConnections, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &WriteCoarseConnections;
  EXPECT_NE(function_address, nullptr);
}

TEST(WriteFactorsOfBlobs, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &WriteFactorsOfBlobs;
  EXPECT_NE(function_address, nullptr);
}

TEST(WriteJacobiCorrections, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &WriteJacobiCorrections;
  EXPECT_NE(function_address, nullptr);
}

TEST(WriteSealedBlobShares, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &WriteSealedBlobShares;
  EXPECT_NE(function_address, nullptr);
}

TEST(WriteSolutionsOfBlobs, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &WriteSolutionsOfBlobs;
  EXPECT_NE(function_address, nullptr);
}

}  // namespace
}  // namespace fluidity::pressure
