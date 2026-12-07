// Proves that the shared header pressure/pressure_ladder_steps.h compiles as GPU code: label no_gpu.
//
// The GPU functions below are never launched. Compiling them in the CUDA container makes the CUDA compiler read the
// steps of the ladder (the merged cell, the per-block numbering of rung 1, the sums of a coarse cell, the Cholesky
// factor of a blob and the steps of one pass down and up, and the steps of the GPU half: the gathers of a cell, the
// keys of the coarse connections, the terminal blobs, the factor of a blob's matrix and the launches of a pass) in GPU
// code. A shared header that includes a CPU-only header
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

// One thread per item of the build launches of the GPU half: the weights of rung 0, the checks, the keys of the coarse
// connections, the terminal blobs and the factor of a blob's matrix.
__global__ void WriteBuildSteps(
    const LadderStepArrays* arrays,
    const LadderRungOneCall* call,
    const std::uint32_t* blob_equation_counts,
    const std::uint32_t* coarse_of_lower,
    const std::uint64_t* lower_ends,
    const std::uint32_t* first_of_group,
    const std::uint32_t* cells_by_blob,
    double* weights_zero,
    double* values,
    std::uint64_t* keys,
    std::uint32_t* words,
    std::uint64_t* failure_keys
) {
  const std::uint32_t item = threadIdx.x;
  ApplyRungZeroConnectionWeightAt(*arrays, item, weights_zero);
  values[item] = ComputeRungZeroOwnWeightOfEquation(*arrays, item) + ComputeRungZeroDiagonalOfEquation(*arrays, item);
  failure_keys[item] = CheckScaleOfConnectionAt(*arrays, item).failure_key
      ^ CheckSmoothedDiagonalAt(*arrays, blob_equation_counts, item).failure_key
      ^ ApplyBlobFactorAt(*arrays, item).failure_key;
  words[item] = static_cast<std::uint32_t>(ComputeMergingSizeLevelOfEquation(*call, item))
      + ComputeFactorValueCountOfBlobAt(*arrays, item) + ComputeTerminalCellCountOfBlobAt(first_of_group, item);
  keys[item] = ComputeCoarseConnectionKeyOfRungZeroAt(arrays->equations.connections, coarse_of_lower, item)
      ^ ComputeCoarseConnectionKeyAt(lower_ends, coarse_of_lower, item);
  ApplyTerminalBlobAt(*arrays, first_of_group, cells_by_blob, item, 1, 0);
  failure_keys[item] ^= ApplyCoarseConnectionAt(*arrays, values, words, keys, words, 0, item, 0, 1).failure_key
      ^ ApplyCoarseOwnWeightAt(*arrays, words, words, values, words, 0, item).failure_key;
}

// One thread per item of the launches of one pass down and up on the GPU.
__global__ void WritePassSteps(
    const LadderStepArrays* arrays,
    const double* volume_error,
    const std::uint32_t* first_of_equations_by_blob,
    double* values,
    double* more_values,
    std::uint64_t* failure_keys
) {
  const std::uint32_t item = threadIdx.x;
  failure_keys[item] = CheckInputErrorAt(arrays->equations, volume_error, item).failure_key
      ^ ApplyShareOfBlobAt(arrays->blobs, item, values).failure_key
      ^ ApplyTerminalBlobDownAt(*arrays, 1, item, values, more_values, values).failure_key
      ^ CheckResultAt(arrays->equations, values, item).failure_key
      ^ ApplyResultMeanOfBlobAt(arrays->blobs, item, values).failure_key;
  ApplyVolumeErrorValueAt(arrays->equations, volume_error, item, values);
  ApplyWeightedCorrectionValueAt(arrays->equations, values, item, more_values);
  ApplyInputErrorAt(*arrays, volume_error, values, item, more_values);
  ApplyDiagonalAt(*arrays, 1, item, values);
  ApplyDownCorrectionAt(*arrays, 3, 1, item, first_of_equations_by_blob, values, more_values, values);
  ApplyEquationsOfCorrectionsAt(*arrays, 1, item, values, more_values, values);
  ApplyCoarseErrorAt(*arrays, 1, item, values, more_values, values);
  ApplyCoarseCorrectionAt(*arrays, 1, item, more_values, values);
  ApplyUpCorrectionAt(*arrays, 3, 1, item, first_of_equations_by_blob, values, more_values, values, more_values);
  ApplyTerminalBlobUpAt(*arrays, 1, item, values, more_values, values, more_values);
  ApplyResultAt(*arrays, values, item, more_values, values);
}

// One thread per item of the numbering launches of the GPU half: the groups of the coarse connections, the continuing
// cells and the coarse cells of a rung above 1, and the room of the direct solves.
__global__ void WriteNumberingSteps(
    const std::uint64_t* keys,
    const std::uint64_t* cell_ids,
    const std::uint32_t* order,
    const std::uint32_t* blob_of_cell,
    const std::uint32_t* sums,
    const LadderBlobEnd* blob_ends,
    std::uint64_t* more_ids,
    std::uint64_t* blob_keys,
    std::uint32_t* words,
    std::uint32_t* flags
) {
  const std::uint32_t item = threadIdx.x;
  flags[item] = ComputeGroupHeadFlagAt(keys, order, 4, item)
      + ComputeContinuingFlagOfCellAt(blob_ends, blob_of_cell, item)
      + ComputeNewCellFlagAt(more_ids, blob_keys, order, item);
  words[item] = ComputeIsLastKeptEntryAt(keys, order, 8, item) ? 1U : 0U;
  ApplyGroupStartAt(sums, item, words);
  ApplyContinuingCellAt(sums, item, words);
  words[item] += static_cast<std::uint32_t>(ComputeSizeLevelOfContinuingMemberAt(cell_ids, order, item));
  ApplyMergedKeysAt(cell_ids, order, blob_of_cell, 1, item, more_ids, blob_keys);
  ApplyNextRungCellAt(more_ids, blob_keys, order, order, sums, item, words, more_ids, flags);
  words[item] += ApplyFactorRoomAt(sums, sums, 100, item, flags) ? 1U : 0U;
  words[item] += ComputeFactorOffsetAt(sums, sums, sums, 100, item) + (ComputeFits(1, 2, 3) ? 1U : 0U);
}

TEST(WriteNumberingSteps, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &WriteNumberingSteps;
  EXPECT_NE(function_address, nullptr);
}

TEST(WriteBuildSteps, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &WriteBuildSteps;
  EXPECT_NE(function_address, nullptr);
}

TEST(WritePassSteps, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &WritePassSteps;
  EXPECT_NE(function_address, nullptr);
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
