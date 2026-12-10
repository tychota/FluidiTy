// The GPU half of BuildPressureLadder and ApplyPressureLadder, private to pressure/: the declarations of what
// pressure/pressure_ladder_gpu.cu defines.
//
// Purpose: let pressure/pressure_ladder_cpu.cc build and apply the ladder on equations and arrays that live on the GPU
//   without including a CUDA header.
//
// Idea: the CPU half has checked the call (the equations are current, every array is on the GPU) and chooses the order
//   of the launches, one stage at a time. The functions here are those launches: thin grid-stride loops over the
//   per-item steps of pressure/pressure_ladder_steps.h, which a CPU test runs over every thread of a launch in launch
//   order and in reverse. The sorts, the groupings and the prefix sums between launches are base's (BuildStableOrder,
//   BuildGroupsByDestination, ComputeExclusivePrefixSum), which run on the GPU and give the CPU's bytes. Each coarse
//   cell is one thread over its fixed list of members, each coarse connection one thread over its fixed list of lower
//   connections, each cell of a rung one thread over the connections at it (the steps' header gives the order that
//   reproduces the CPU's sums, which add into both ends of a connection in one loop), each cell block of rung 1 one
//   thread, and each terminal blob one thread for its matrix, its Cholesky factor and its two triangular solves. No two
//   threads write one value and no floating-point atomic is used; the integer atomics are the failure key's minimum and
//   the largest size level. A failing item offers its failure key to the status record of the state, and a second
//   launch with the key set lets the item whose key is the smallest write the failure, as pressure/solve_pieces_gpu.h
//   says. The CPU half reads the status after each stage, so the failure is the CPU's first of its stage.
//
// Inside a solve: a pass that runs inside the pressure solve's loop makes no read. LadderGpuCall::progress then points
//   at the solve's progress record: every launch of the pass but the blob totals' (the equations' own launch, over its
//   own scratch) returns at once when the record shows that the solve has ended, and one launch after each stage
//   (SettleLadderStageOnGpu) copies a key that the stage offered into the record under pass kPassLadder, which ends the
//   solve. The CPU half reads the record only at the solve's progress reads, then launches the whole pass again with
//   the key in the call (the launch that writes the failure) and CopyLadderFailureOnGpu copies the failure to the
//   record.
//
// Same bits: the CPU half and the GPU half run the same step for each item and add in the same order, and the GPU
//   functions are compiled without fused multiply-add, so every value is the CPU's bits unless it is NaN. The square
//   root of the Cholesky factor is IEEE 754's exact rounding on both.
//
// Stack: ptxas (-Xptxas=-v) sizes the frame of each function; kLadderStackBytes states the largest and the GPU test
//   pins it. The factor of a direct solve is built in place in the buffers' direct_solve_factors (up to 32 x 32
//   doubles, 8 KB, never on the stack); the stack holds at most the 32 values of one triangular solve (256 bytes) and
//   the 64 sorted keys of one cell block of rung 1 (1,024 bytes).
//
// Owns:    LadderGpuState, kLadderGpuStateBytes, LadderGpuCall, SettleLadderStageOnGpu, CopyLadderFailureOnGpu,
//          kLadderStackBytes, ReadLadderStackOnGpu and the launches declared below
// Uses:    RunOnCallStatus (base/run_on_call.h), LadderStepArrays, LadderRungOneCall, LadderRungOneOutputs
//          (pressure/pressure_ladder_steps.h), ProgressRecord (pressure/pressure_solve_steps.h), PressureStatusRecord
//          (pressure/pressure_status_record.h), PressureFailure (pressure/pressure_error.h), EquationGpuWork
//          (pressure/pressure_equations_gpu.h)
// Used by: pressure/pressure_ladder_cpu.cc, the GPU test of the ladder, and pressure/pressure_ladder_gpu.cu, which
//          defines them
// Read:    docs/method-paper/fluidity-method.typ <sec-pressure-solve>

#pragma once

#include <cstdint>

#include "fluidity/base/run_on_call.h"
#include "fluidity/pressure/pressure_equations_gpu.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_ladder_steps.h"
#include "fluidity/pressure/pressure_solve_steps.h"
#include "fluidity/pressure/pressure_status_record.h"

namespace fluidity::pressure {

// What the ladder keeps on the GPU between launches, in the buffers (pressure/pressure_buffers_access.h): the record of
// LadderLaunchState (pressure/pressure_ladder_steps.h).
using LadderGpuState = LadderLaunchState;

// Bytes. As kLadderLaunchStateBytes.
inline constexpr std::uint64_t kLadderGpuStateBytes = kLadderLaunchStateBytes;

// The arguments every launch reads: the arrays, and `write_key`, which is kNoFailureKey for a launch that offers keys
// and the smallest key found for the launch that writes the failure (it computes every item again and writes the
// failure only).
//
// `progress` is null for the build and for a pass that runs on its own; the pass of a solve's iteration sets it to the
// solve's progress record (see "Inside a solve" above): the launches of the pass then return at once when the record
// shows that the solve has ended, unless write_key is set.
struct LadderGpuCall {
  LadderStepArrays arrays{};
  ProgressRecord* progress = nullptr;
  std::uint64_t write_key = kNoFailureKey;
};

// Which rung the lower connections of the coarse connections of a rung are: rung 0, whose connections hold their ends
// as equations, or a rung above it, whose connections hold their ends packed.
enum class LowerRung : std::uint8_t {
  kRungZero,
  kAboveRungZero,
};

// Which mean ApplyBlobMeansOnGpu takes of the totals of the blobs: the share of the input total of a kSealed blob, or
// the mean of its corrections.
enum class BlobMeanKind : std::uint8_t {
  kInputShare,
  kResultMean,
};

// Sets *state (GPU memory) to no failure, the fault failure and no size level. One thread.
RunOnCallStatus ResetLadderStateOnGpu(LadderGpuState* state);
// Sets the status of *state to no failure and its failure to the fault, and keeps the rest. One thread. Run before each
// stage that offers keys.
RunOnCallStatus ResetLadderStatusOnGpu(LadderGpuState* state);
// Sets state->merge_size_level to `level`. One thread.
RunOnCallStatus SetMergeSizeLevelOnGpu(LadderGpuState* state, std::int32_t level);

// Writes `fill` to the first `count` entries of `values`, one thread for each entry.
RunOnCallStatus FillWordsOnGpu(std::uint32_t* values, std::uint64_t count, std::uint32_t fill);
// Copies the first `count` entries of `from` to `to`, one thread for each entry. The ranges do not overlap.
RunOnCallStatus CopyWordsOnGpu(const std::uint32_t* from, std::uint64_t count, std::uint32_t* to);
// counts[group] = first_of_group[group + 1] - first_of_group[group] for each of `group_count` groups.
RunOnCallStatus
WriteGroupCountsOnGpu(const std::uint32_t* first_of_group, std::uint32_t group_count, std::uint32_t* counts);

// One thread for each connection offers the key of a scale that is not in 0..1 (CheckScaleOfConnectionAt).
RunOnCallStatus CheckScalesOnGpu(const LadderGpuCall& call, LadderGpuState* state);
// One thread for each connection writes its weight on rung 0 to weights_zero (ApplyRungZeroConnectionWeightAt), then
// one thread for each equation writes its own weight to own_weights_zero (ComputeRungZeroOwnWeightOfEquation).
RunOnCallStatus WriteRungZeroWeightsOnGpu(const LadderGpuCall& call, double* weights_zero, double* own_weights_zero);
// flags[face] = ComputeMaterialPairStartFlagAt for each of call.arrays.equations.material_face_count blocking-material
// faces: 1 for the face that starts a pair of rung 0 beyond the connections.
RunOnCallStatus WriteMaterialPairFlagsOnGpu(const LadderGpuCall& call, std::uint32_t* flags);
// With `pair_sums` the exclusive prefix sum of those flags: one thread for each face that starts a pair writes the
// pair's weight to weights_zero[connection_count + pair] and its ends to pair_ends[pair] (ApplyMaterialPairAt).
RunOnCallStatus WriteMaterialPairsOnGpu(
    const LadderGpuCall& call,
    const std::uint32_t* pair_sums,
    double* weights_zero,
    std::uint64_t* pair_ends
);
// One thread for each equation offers the key of a smoothed cell whose diagonal is not above 0
// (CheckSmoothedDiagonalAt).
RunOnCallStatus CheckSmoothedDiagonalsOnGpu(
    const LadderGpuCall& call,
    const std::uint32_t* blob_equation_counts,
    LadderGpuState* state
);
// One thread for each equation raises state->merge_size_level to the size level of its cell when its blob merges.
RunOnCallStatus FindMergeSizeLevelOnGpu(const LadderRungOneCall& call, LadderGpuState* state);

// One thread for each of `call.block_count` cell blocks writes counts[block] = ComputeCoarseCountOfBlockAt.
RunOnCallStatus WriteCoarseCountsOfBlocksOnGpu(const LadderRungOneCall& call, std::uint32_t* counts);
// One thread for each cell block numbers its coarse cells (ApplyCoarseCellsOfBlockAt) from first_coarse_cell_of_block.
RunOnCallStatus ApplyCoarseCellsOfBlocksOnGpu(
    const LadderRungOneCall& call,
    const std::uint32_t* first_coarse_cell_of_block,
    const LadderRungOneOutputs& outputs
);

// destinations[cell] = coarse_of_lower[cell], or `group_count` for a cell with no coarse cell, for each of
// `lower_cell_count` cells: the destinations of the grouping of the members.
RunOnCallStatus WriteMemberDestinationsOnGpu(
    const std::uint32_t* coarse_of_lower,
    std::uint32_t lower_cell_count,
    std::uint32_t group_count,
    std::uint32_t* destinations
);
// One thread for each of `cell_count` coarse cells writes its own weight (ApplyCoarseOwnWeightAt) and offers the key of
// a weight that is not finite. The members are `member_list` at the rung, grouped by `group_starts`.
RunOnCallStatus ApplyCoarseOwnWeightsOnGpu(
    const LadderGpuCall& call,
    const std::uint32_t* member_list,
    const std::uint32_t* group_starts,
    const double* own_weights_below,
    const std::uint32_t* blob_of_cell,
    std::uint32_t first_cell,
    std::uint32_t cell_count,
    LadderGpuState* state
);

// One thread for each of `lower_connection_count` connections of the rung below writes its key
// (ComputeCoarseConnectionKeyOfRungZeroAt for LowerRung::kRungZero, else ComputeCoarseConnectionKeyAt over
// `lower_ends`) to keys. On rung 0 the pairs come after the connections: place `connection_count` and up are the pairs
// of the blocking-material faces, whose ends are `lower_ends` (ComputeCoarseConnectionKeyAt at the place less the
// connection count).
RunOnCallStatus WriteCoarseConnectionKeysOnGpu(
    const LadderGpuCall& call,
    LowerRung lower_rung,
    const std::uint64_t* lower_ends,
    const std::uint32_t* coarse_of_lower,
    std::uint32_t lower_connection_count,
    std::uint64_t* keys
);
// With `order` the lower connections sorted by key: sets state->kept_count to the entries that are not
// kNoConnectionKey.
RunOnCallStatus FindKeptCountOnGpu(
    const std::uint64_t* keys,
    const std::uint32_t* order,
    std::uint32_t lower_connection_count,
    LadderGpuState* state
);
// flags[entry] = 1 for an entry below kept_count whose key differs from the entry before, for each of `entry_count`.
RunOnCallStatus WriteGroupHeadFlagsOnGpu(
    const std::uint64_t* keys,
    const std::uint32_t* order,
    std::uint32_t kept_count,
    std::uint32_t entry_count,
    std::uint32_t* flags
);
// With `head_sums` the exclusive prefix sum of the flags: group_starts[head_sums[entry]] = entry for each head.
RunOnCallStatus
WriteGroupStartsOnGpu(const std::uint32_t* head_sums, std::uint32_t entry_count, std::uint32_t* group_starts);
// One thread for each of `group_count` coarse connections writes its ends and weight (ApplyCoarseConnectionAt) and
// offers the key of a weight that is not finite. Its lower connections are the entries from group_starts[group] to the
// next start (kept_count for the last group) of `order`.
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
);
// destinations[connection] = the high end of connection `connection` of the rung that starts at `first_connection`, for
// each of `connection_count` connections: the destinations of the grouping that lists each cell's high-end connections.
RunOnCallStatus WriteHighEndDestinationsOnGpu(
    const LadderGpuCall& call,
    std::uint32_t first_connection,
    std::uint32_t connection_count,
    std::uint32_t* destinations
);

// One thread for each of `blob_count` blobs sets blob_ends[blob] to its start (a blob that is still merging has none).
RunOnCallStatus WriteEmptyBlobEndsOnGpu(const LadderGpuCall& call, std::uint32_t blob_count);
// counts[blob] = the cells that blob lists if it ends here (ComputeTerminalCellCountOfBlobAt), 0 otherwise.
RunOnCallStatus
WriteTerminalCountsOnGpu(const std::uint32_t* first_of_group, std::uint32_t blob_count, std::uint32_t* counts);
// One thread for each blob marks it as ending at `rung` and lists its cells (ApplyTerminalBlobAt) from
// first_listed_before + listed_sums[blob], with listed_sums the exclusive prefix sum of the counts above.
RunOnCallStatus ApplyTerminalBlobsOnGpu(
    const LadderGpuCall& call,
    const std::uint32_t* first_of_group,
    const std::uint32_t* cells_by_blob,
    const std::uint32_t* listed_sums,
    std::uint32_t blob_count,
    std::uint32_t rung,
    std::uint32_t first_listed_before
);

// flags[cell] = 1 for a cell of the rung whose blob has not ended (blob_ends[blob_of_cell[cell]].terminal_rung == 0).
RunOnCallStatus WriteContinuingFlagsOnGpu(
    const LadderGpuCall& call,
    const std::uint32_t* blob_of_cell,
    std::uint32_t cell_count,
    std::uint32_t* flags
);
// With `continuing_sums` the exclusive prefix sum of the flags: continuing[continuing_sums[cell]] = cell for each
// flagged cell.
RunOnCallStatus
WriteContinuingCellsOnGpu(const std::uint32_t* continuing_sums, std::uint32_t cell_count, std::uint32_t* continuing);
// One thread for each of `member_count` continuing cells raises state->merge_size_level to the size level of its cell
// id.
RunOnCallStatus FindMergeSizeLevelOfRungOnGpu(
    const std::uint64_t* cell_ids,
    const std::uint32_t* continuing,
    std::uint32_t member_count,
    LadderGpuState* state
);
// merged_ids[member] = the merged cell id of continuing cell `member` for `merge_size_level`; blob_keys[member] = its
// blob.
RunOnCallStatus WriteMergedKeysOnGpu(
    const std::uint64_t* cell_ids,
    const std::uint32_t* continuing,
    const std::uint32_t* blob_of_cell,
    std::uint32_t member_count,
    std::int32_t merge_size_level,
    std::uint64_t* merged_ids,
    std::uint64_t* blob_keys
);
// flags[place] = 1 where the member at `place` of `sorted_members` starts a coarse cell (another merged id or blob than
// the place before), for each of `member_count` places.
RunOnCallStatus WriteNewCellFlagsOnGpu(
    const std::uint64_t* merged_ids,
    const std::uint64_t* blob_keys,
    const std::uint32_t* sorted_members,
    std::uint32_t member_count,
    std::uint32_t* flags
);
// Numbers the coarse cells of a rung above rung 1: coarse_of_lower[continuing[member]] = the cell of the member's
// place, and a cell's first member writes its merged id to new_ids and its blob to blob_of_next. `cell_sums` is the
// exclusive prefix sum of the flags above.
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
);

// The direct-solve room. values[blob] = m x m for the blob's m unknowns (ComputeFactorValueCountOfBlobAt).
RunOnCallStatus WriteFactorValueCountsOnGpu(const LadderGpuCall& call, std::uint32_t blob_count, std::uint32_t* values);
// With `value_sums` the exclusive prefix sum of the values: fit_values[blob] = values[blob] when the blob's factor fits
// in `room` values (it has no unknown, or value_sums[blob] + values[blob] is at most room), else 0; counts the blobs
// that do not fit in state->blobs_without_direct_solve.
RunOnCallStatus ApplyFactorRoomOnGpu(
    const LadderGpuCall& call,
    const std::uint32_t* values,
    const std::uint32_t* value_sums,
    std::uint32_t room,
    std::uint32_t blob_count,
    std::uint32_t* fit_values,
    LadderGpuState* state
);
// With `fit_sums` the exclusive prefix sum of fit_values: blob_ends[blob].factor_offset = fit_sums[blob] for a blob
// that fits, kNoIndex for the others.
RunOnCallStatus WriteFactorOffsetsOnGpu(
    const LadderGpuCall& call,
    const std::uint32_t* values,
    const std::uint32_t* value_sums,
    const std::uint32_t* fit_sums,
    std::uint32_t room,
    std::uint32_t blob_count
);
// One thread for each blob builds and factors its matrix (ApplyBlobFactorAt) and offers the key of a blob that fails.
RunOnCallStatus ApplyBlobFactorsOnGpu(const LadderGpuCall& call, std::uint32_t blob_count, LadderGpuState* state);

// ---- One pass down and up ----

// One thread for each equation offers the key of a volume error that is not finite (CheckInputErrorAt).
RunOnCallStatus CheckInputErrorsOnGpu(const LadderGpuCall& call, const double* volume_error, LadderGpuState* state);
// values[equation] = the volume error of the equation's cell, one thread for each equation (the values the blobs' input
// totals sum).
RunOnCallStatus WriteVolumeErrorValuesOnGpu(const LadderGpuCall& call, const double* volume_error, double* values);
// values[equation] = filled_volume x corrections[equation] (the values the blobs' means sum).
RunOnCallStatus
WriteWeightedCorrectionValuesOnGpu(const LadderGpuCall& call, const double* corrections, double* values);
// One thread for each blob replaces totals[blob] of a kSealed blob by its share (ApplyShareOfBlobAt), or its mean
// (ApplyResultMeanOfBlobAt) for BlobMeanKind::kResultMean; offers the key of a failing blob.
RunOnCallStatus ApplyBlobMeansOnGpu(
    const LadderGpuCall& call,
    BlobMeanKind mean_kind,
    std::uint32_t blob_count,
    double* totals,
    LadderGpuState* state
);
// errors[equation] = the input error of each equation (ApplyInputErrorAt).
RunOnCallStatus WriteInputErrorsOnGpu(
    const LadderGpuCall& call,
    const double* volume_error,
    const double* totals_per_volume,
    double* errors
);

// The launches of one rung of the pass; the vectors are those of the rung, `cell_count` cells.
RunOnCallStatus
WriteDiagonalsOnGpu(const LadderGpuCall& call, std::uint32_t rung, std::uint32_t cell_count, double* diagonals);
RunOnCallStatus ApplyDownCorrectionsOnGpu(
    const LadderGpuCall& call,
    std::uint32_t rung_count,
    std::uint32_t rung,
    std::uint32_t cell_count,
    const std::uint32_t* first_of_equations_by_blob,
    const double* errors,
    const double* diagonals,
    double* corrections
);
RunOnCallStatus ApplyTerminalDownOnGpu(
    const LadderGpuCall& call,
    std::uint32_t rung,
    std::uint32_t blob_count,
    const double* errors,
    const double* diagonals,
    double* corrections,
    LadderGpuState* state
);
RunOnCallStatus WriteAppliedOnGpu(
    const LadderGpuCall& call,
    std::uint32_t rung,
    std::uint32_t cell_count,
    const double* diagonals,
    const double* corrections,
    double* applied
);
RunOnCallStatus WriteCoarseErrorsOnGpu(
    const LadderGpuCall& call,
    std::uint32_t rung_above,
    std::uint32_t coarse_count,
    const double* errors,
    const double* applied,
    double* coarse_errors
);
RunOnCallStatus AddCoarseCorrectionsOnGpu(
    const LadderGpuCall& call,
    std::uint32_t rung,
    std::uint32_t cell_count,
    const double* coarse_corrections,
    double* corrections
);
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
);
RunOnCallStatus ApplyTerminalUpOnGpu(
    const LadderGpuCall& call,
    std::uint32_t rung,
    std::uint32_t blob_count,
    const double* errors,
    const double* diagonals,
    const double* applied,
    double* corrections
);
// One thread, after a stage of a pass inside a solve (call.progress set, write_key not): when the solve runs and the
// stage offered a key to state->status, stores the key under pass kPassLadder in call.progress->failure_key
// (ToSettledLadderFailureKey) and ends the solve with kFailed. Nothing otherwise.
RunOnCallStatus SettleLadderStageOnGpu(const LadderGpuCall& call, const LadderGpuState* state);
// One thread, after the pass launched again with a key: copies state->failure, the failure that the item of the key
// wrote (the fault failure when none did), to call.progress->failure.
RunOnCallStatus CopyLadderFailureOnGpu(const LadderGpuCall& call, const LadderGpuState* state);
// One thread for each equation offers the key of a correction that is not finite (CheckResultAt).
RunOnCallStatus CheckResultsOnGpu(const LadderGpuCall& call, const double* corrections, LadderGpuState* state);
// Writes pressure_change: zero at every one of `cell_place_count` cell places, then one thread for each equation
// subtracts its blob's mean from its correction when the blob is kSealed and writes it (ApplyResultAt).
RunOnCallStatus WriteResultsOnGpu(
    const LadderGpuCall& call,
    const double* means,
    std::uint32_t cell_place_count,
    double* corrections,
    double* pressure_change
);

// The local bytes per thread that the stack paragraph of this file's header states, and that the GPU test pins.
inline constexpr std::uint64_t kLadderStackBytes = 1024;

// Raises *largest_bytes to the most local memory per thread that any GPU function of this half keeps
// (cudaFuncGetAttributes, localSizeBytes). Requires: largest_bytes is not null. Fails: kCallFailed  a query failed.
RunOnCallStatus ReadLadderStackOnGpu(std::uint64_t* largest_bytes);

}  // namespace fluidity::pressure
