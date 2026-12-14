// The per-cell, per-block and per-blob steps that build the rungs of the pressure ladder, shared by the CPU and the
// GPU.
//
// Purpose: give each coarse cell of a rung, each cell block of rung 1 and each blob that ends its ladder one function,
//   so the CPU loop and the GPU half build the same rungs with the same sums and the same factors.
//
// Idea: a rung merges the cells of the rung below into coarser cells. The merge follows the size levels: the smallest
//   cells still present are merged first, the eight siblings of one big cell into that big cell, and the other cells
//   pass on unchanged; when only cells of size level 0 remain, a rung merges the cells whose halved coordinates agree,
//   halved with a floor, so a negative coordinate is right too. A merge never crosses a blob. The coefficients of a
//   coarse cell are plain sums of those of its members, taken in ascending member order: its own weight is the sum of
//   their own weights, and the weight of the connection between two coarse cells is the sum of the weights of the
//   connections between their members.
//   Example: the cells of size level 2 at (-3, 0, 0) and (-4, 0, 0) have the same big cell, the cell of size level 1 at
//   (-2, 0, 0). On size level 0 alone, halving with a floor pairs -4 with -3 (into -2), -2 with -1 (into -1) and 0 with
//   1 (into 0): every pair lies in one cell block, blocks being [-4, -1] and [0, 3]. A divide that truncates toward 0
//   would pair -3 with -2, the wrong neighbours, and join -1, 0 and 1 into 0, a group with members in two cell blocks.
//   Sums: the own weight of a coarse cell is the weight of its squeeze allowance and of its connections to air ends,
//   in m3/(Pa s); the number that multiplies its pressure in its equation is that plus the weights of its connections
//   to other coarse cells.
//   One pass down and up the ladder (pressure/pressure_ladder.h, ApplyPressureLadder) adds per-cell steps that read and
//   write each cell of a rung on its own: a weighted Jacobi correction (weight 2/3) down and up, the error that remains
//   after a correction, and the triangular solves of a blob's Cholesky factor.
//   Example: a cell with error 3e-6 m3/s and diagonal 2e-8 m3/(Pa s) takes the correction 2/3 x 3e-6 / 2e-8 = 100 Pa
//   on the way down; its remaining error is the error less its equation applied to the correction.
//
// Words:
//   rung            one of the coarser equation sets of the ladder; rung 0 is the cell equations
//   coarse cell     the cell of the next rung that a cell is merged into
//   member          a cell of the rung below that is merged into a coarse cell
//   merge size level the size level whose cells a rung merges into their big cell; 0 when the rung halves coordinates
//   terminal rung   the rung where a blob has at most kMaxDirectSolveCells cells and is solved directly
//   correction      Pa. What a pass adds to the pressure of a cell: the Jacobi corrections and the direct solve
//   error           m3/s. The volume error of a cell that the pass still has to correct; the remaining error is what is
//                   left after a correction
// Owns:    kMaxDirectSolveCells, kMaxLadderRungs, kNoCoarseCell, kNoMergeSizeLevel, kBlockCellPlaces, LadderRung,
//          LadderBlobEnd, LadderLaunchState, kLadderLaunchStateBytes, kPassLadderScales, kPassLadderDiagonals,
//          kPassLadderOwnWeights, kPassLadderConnectionWeights, kPassLadderFactors, ToLadderDiagonalFailureKey,
//          ToLadderScaleFailureKey, ToLadderOwnWeightFailureKey, ToLadderConnectionFailureKey,
//          ToLadderFactorFailureKey, kPassLadderInputs, kPassLadderInputTotals, kPassLadderResults,
//          kPassLadderResultMeans, ToLadderInputFailureKey, ToLadderInputTotalFailureKey, ToLadderResultFailureKey,
//          ToLadderResultMeanFailureKey, kLadderJacobiWeight, ComputeJacobiDownCorrection, ComputeRemainingError,
//          ComputeJacobiUpCorrection, ComputeErrorLessTotalShare, ComputeResultLessMean, ApplyCholeskySolveInPlace,
//          ComputeMergedCellId, ComputeSizeLevelOfCell, LadderKey, ComputeIsKeyBefore,
//          LadderRungOneCall, LadderRungOneOutputs, ComputeKeyOfEquation, ComputeCoarseCountOfBlockAt,
//          ApplyCoarseCellsOfBlockAt, ComputeCoarseOwnWeightAt, ComputeCoarseConnectionWeightAt, ToConnectionKey,
//          ToLowEnd, ToHighEnd, ComputeUnknownCountOfBlob, CholeskyResult, ComputeCholeskyFactorInPlace,
//          LadderStepArrays, ToHighEndStartOffset, kNoConnectionKey, ComputeLadderConnectionWeight,
//          CheckScaleOfConnectionAt, ApplyRungZeroConnectionWeightAt, ComputeRungZeroOwnWeightOfEquation,
//          ComputeRungZeroDiagonalOfEquation, ComputeRungZeroEquationsOfEquation, ComputeMaterialPairStartFlagAt,
//          ApplyMaterialPairAt, CheckSmoothedDiagonalAt,
//          ComputeMergingSizeLevelOfEquation, ComputeCoarseConnectionKeyOfRungZeroAt, ComputeCoarseConnectionKeyAt,
//          ComputeCoarseConnectionWeightOfOrderedAt, ApplyCoarseConnectionAt, ApplyCoarseOwnWeightAt,
//          ComputeTerminalCellCountOfBlobAt, ApplyTerminalBlobAt, ComputeFactorValueCountOfBlobAt,
//          ComputeIsLastKeptEntryAt, ComputeGroupHeadFlagAt, ApplyGroupStartAt, ComputeContinuingFlagOfCellAt,
//          ApplyContinuingCellAt, ComputeSizeLevelOfContinuingMemberAt, ApplyMergedKeysAt, ComputeNewCellFlagAt,
//          ApplyNextRungCellAt, ComputeFits, ApplyFactorRoomAt, ComputeFactorOffsetAt,
//          kPassLadderTerminalSolves, ToLadderTerminalSolveFailureKey,
//          LadderCellConnections, FindConnectionsOfCell, ComputeDiagonalOfCell, ComputeEquationsOfCell,
//          FindPlaceOfCellIn, ApplyBlobFactorAt, CheckInputErrorAt, ApplyVolumeErrorValueAt,
//          ApplyWeightedCorrectionValueAt, ApplyShareOfBlobAt, ApplyInputErrorAt, FindCoarseCellOfRungCell,
//          ComputeIsSmoothedAt, ApplyDiagonalAt, ApplyDownCorrectionAt, ApplyEquationsOfCorrectionsAt,
//          FindMembersOfCoarseCell, ApplyCoarseErrorAt, ApplyCoarseCorrectionAt, ApplyUpCorrectionAt,
//          ApplyTerminalBlobDownAt, ApplyTerminalBlobUpAt, CheckResultAt, ApplyResultMeanOfBlobAt, ApplyResultAt
// Uses:    FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h), math::IsFinite, math::Sqrt (base/scalar_math.h), the id functions
//          of grid/grid_ids.h, GridTables, ToCellId (grid/grid_tables.h), CellEquation, BlobClass
//          (pressure/pressure_equation_types.h), PressureError (pressure/pressure_error.h), ToPressureFailureKey,
//          kFailureKeyPassLimit (pressure/pressure_status_record.h),
//          EquationArrays, FindConnectionAt, ComputeIsBlobRunStartAt (pressure/pressure_equations_steps.h),
//          OfferedFailure, PieceValue, ComputeMeanOfBlob (pressure/solve_pieces_steps.h), grid::FindFacePieces
//          (grid/touching_cells.h)
// Used by: the CPU half of BuildPressureLadder (pressure/pressure_ladder_cpu.cc), the GPU half
//          (pressure/pressure_ladder_gpu.cu) and their tests
// Read:    docs/method-paper/fluidity-method.typ <sec-pressure-solve>

#pragma once

#include <cstdint>

#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/touching_cells.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations_steps.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_status_record.h"
#include "fluidity/pressure/solve_pieces_steps.h"

namespace fluidity::pressure {

// A blob with this many cells or fewer, at some rung, is solved directly (by a Cholesky factor) and has no coarser
// rung.
inline constexpr std::uint32_t kMaxDirectSolveCells = 32;
// The most rungs a ladder has, rung 0 included. 16 size levels and the 19 halvings of a coordinate on size level 0 need
// at most 36; a blob that has no coarser rung at the 64th is a fault of FluidiTy.
inline constexpr std::uint32_t kMaxLadderRungs = 64;
// The coarse cell of a cell whose blob has its terminal rung at the cell's own rung.
inline constexpr std::uint32_t kNoCoarseCell = 0xFFFFFFFFU;
// The merge size level of a rung that merges nothing: no blob of the rung is above kMaxDirectSolveCells cells.
inline constexpr int kNoMergeSizeLevel = -1;
// The cell places of one cell block, and so the most equations a block holds. grid::kCellPlacesPerBlock, as an unsigned
// number for the local arrays of this header.
inline constexpr std::uint32_t kBlockCellPlaces = 64;
static_assert(kBlockCellPlaces == static_cast<std::uint32_t>(grid::kCellPlacesPerBlock), "a block holds 64 cells");

// The passes of the failure keys of BuildPressureLadder, one for each kind of item that can fail, in the order the CPU
// half checks them: the scale of each connection by face place, the diagonal of each smoothed cell of rung 0 (by cell
// place), then, rung by rung, the own weight of each coarse cell and the weight of each coarse connection (ascending in
// the ladder's arrays), and last the factor of each blob. The
// smallest key is the first failure of the CPU half within a rung, so a GPU half that offers keys reports the same
// failure.
inline constexpr std::uint32_t kPassLadderScales = 1;
inline constexpr std::uint32_t kPassLadderDiagonals = 2;
inline constexpr std::uint32_t kPassLadderOwnWeights = 3;
inline constexpr std::uint32_t kPassLadderConnectionWeights = 4;
inline constexpr std::uint32_t kPassLadderFactors = 5;
static_assert(kPassLadderScales < kPassLadderDiagonals, "the passes are in the order the CPU half checks them");
static_assert(kPassLadderDiagonals < kPassLadderOwnWeights, "the passes are in the CPU order");
static_assert(kPassLadderOwnWeights < kPassLadderConnectionWeights, "the passes are in the CPU order");
static_assert(kPassLadderConnectionWeights < kPassLadderFactors, "the passes are in the CPU order");
static_assert(kPassLadderFactors < kFailureKeyPassLimit, "a pass number must fit the failure key");

// The passes of the failure keys of ApplyPressureLadder, after those of the build, in the order the CPU half checks
// them: the volume error of each equation cell (by cell place), the total of each blob, the direct solve of each blob
// that ends (a fault of FluidiTy: more unknowns than a factor holds), the correction of each equation cell (by cell
// place) and last the mean of each blob.
inline constexpr std::uint32_t kPassLadderInputs = 6;
inline constexpr std::uint32_t kPassLadderInputTotals = 7;
inline constexpr std::uint32_t kPassLadderTerminalSolves = 8;
inline constexpr std::uint32_t kPassLadderResults = 9;
inline constexpr std::uint32_t kPassLadderResultMeans = 10;
static_assert(kPassLadderFactors < kPassLadderInputs, "the passes of the pass follow those of the build");
static_assert(kPassLadderInputs < kPassLadderInputTotals, "the passes are in the order the CPU half checks them");
static_assert(kPassLadderInputTotals < kPassLadderTerminalSolves, "the passes are in the CPU order");
static_assert(kPassLadderTerminalSolves < kPassLadderResults, "the passes are in the CPU order");
static_assert(kPassLadderResults < kPassLadderResultMeans, "the passes are in the CPU order");
static_assert(kPassLadderResultMeans < kFailureKeyPassLimit, "a pass number must fit the failure key");

// The failure key of the volume error that is not finite at the equation cell at `cell_place`.
FLUIDITY_CPU_AND_GPU constexpr std::uint64_t ToLadderInputFailureKey(std::uint64_t cell_place) noexcept {
  return ToPressureFailureKey(kPassLadderInputs, cell_place, 0, 1);
}

// The failure key of the total (or the share of it) of blob `blob_index` that is not finite, or of a blob whose filled
// volume is not above 0 (the failure carries the blob's first cell).
FLUIDITY_CPU_AND_GPU constexpr std::uint64_t ToLadderInputTotalFailureKey(std::uint64_t blob_index) noexcept {
  return ToPressureFailureKey(kPassLadderInputTotals, blob_index, 0, 1);
}

// The failure key of the correction that is not finite at the equation cell at `cell_place`.
FLUIDITY_CPU_AND_GPU constexpr std::uint64_t ToLadderResultFailureKey(std::uint64_t cell_place) noexcept {
  return ToPressureFailureKey(kPassLadderResults, cell_place, 0, 1);
}

// The failure key of the mean of the corrections of blob `blob_index` that is not finite (the failure carries the
// blob's first cell).
FLUIDITY_CPU_AND_GPU constexpr std::uint64_t ToLadderResultMeanFailureKey(std::uint64_t blob_index) noexcept {
  return ToPressureFailureKey(kPassLadderResultMeans, blob_index, 0, 1);
}

// The failure key of the scale of the connection at face place `face_place` that is not finite or not in 0..1 (the
// failure carries the face piece).
FLUIDITY_CPU_AND_GPU constexpr std::uint64_t ToLadderScaleFailureKey(std::uint64_t face_place) noexcept {
  return ToPressureFailureKey(kPassLadderScales, face_place, 0, 1);
}

// The failure key of the diagonal of rung 0 that is not above 0 at the smoothed equation cell at `cell_place` (the
// failure carries the cell).
FLUIDITY_CPU_AND_GPU constexpr std::uint64_t ToLadderDiagonalFailureKey(std::uint64_t cell_place) noexcept {
  return ToPressureFailureKey(kPassLadderDiagonals, cell_place, 0, 1);
}

// The failure key of the own weight that is not finite of the coarse cell at place `ladder_cell` of ladder_own_weights
// (the failure carries the first cell of the cell's blob).
FLUIDITY_CPU_AND_GPU constexpr std::uint64_t ToLadderOwnWeightFailureKey(std::uint64_t ladder_cell) noexcept {
  return ToPressureFailureKey(kPassLadderOwnWeights, ladder_cell, 0, 1);
}

// The failure key of the weight that is not finite of the coarse connection at place `ladder_connection` of
// ladder_connection_weights (the failure carries the first cell of the blob of its lower coarse cell).
FLUIDITY_CPU_AND_GPU constexpr std::uint64_t ToLadderConnectionFailureKey(std::uint64_t ladder_connection) noexcept {
  return ToPressureFailureKey(kPassLadderConnectionWeights, ladder_connection, 0, 1);
}

// The failure key of the factor of blob `blob_index` that is not finite or not positive (the failure carries the
// blob's first cell). Blobs are ordered by their first cell, so the keys order the failures by first cell.
FLUIDITY_CPU_AND_GPU constexpr std::uint64_t ToLadderFactorFailureKey(std::uint64_t blob_index) noexcept {
  return ToPressureFailureKey(kPassLadderFactors, blob_index, 0, 1);
}

// The failure key of the direct solve of blob `blob_index` in a pass, when the blob has a factor and more unknowns than
// kMaxDirectSolveCells (a fault of FluidiTy; the failure is kInternalFault with the blob index as magnitude).
FLUIDITY_CPU_AND_GPU constexpr std::uint64_t ToLadderTerminalSolveFailureKey(std::uint64_t blob_index) noexcept {
  return ToPressureFailureKey(kPassLadderTerminalSolves, blob_index, 0, 1);
}

// Where one rung of the ladder (rung 1 and up) keeps its arrays inside the buffers' ladder arrays. The rung's cells are
// ladder_own_weights[first_cell, first_cell + cell_count); its connections are ladder_connection_weights and
// ladder_connection_ends[first_connection, first_connection + connection_count), ascending by end pair. The step from
// the rung below has lower_cell_count entries of ladder_coarse_cell_of_cell from first_member on, one per cell of the
// rung below, and member_count entries of ladder_member_lists from first_member on: the cells of the rung below that
// have a coarse cell, grouped by coarse cell in ascending coarse cell, each group in ascending cell. Rung 0 has its
// cell_count and connection_count and no other field; its connection_count counts the connections of the equations
// only, not the pairs that only blocking-material faces make (their count is the build's material_pair_count).
struct LadderRung {
  std::uint32_t first_cell = 0;
  std::uint32_t cell_count = 0;
  std::uint32_t first_connection = 0;
  std::uint32_t connection_count = 0;
  std::uint32_t first_member = 0;
  std::uint32_t lower_cell_count = 0;
  std::uint32_t member_count = 0;
};

// What the launches of the ladder keep in one record between launches (on the GPU, in the buffers): the status record
// (the smallest failure key offered), the failure that the launch with write_key set writes (the fault until then), the
// largest size level found, and the counts a launch hands the CPU half. 64 bytes.
struct LadderLaunchState {
  PressureStatusRecord status;
  PressureFailure failure;
  std::int32_t merge_size_level = kNoMergeSizeLevel;  // The largest size level among the cells that merge.
  std::uint32_t kept_count = 0;  // The lower connections that leave a coarse connection.
  std::uint32_t blobs_without_direct_solve = 0;  // The blobs whose factor found no room.
  std::uint32_t reserved = 0;  // Keeps the size a multiple of 8.
};

// Bytes. The 16-byte status record, the 32-byte failure and four 4-byte words. Checked below.
inline constexpr std::uint64_t kLadderLaunchStateBytes = 64;
static_assert(sizeof(LadderLaunchState) == kLadderLaunchStateBytes, "the header states the state's size");

// What the ladder keeps for one blob, by blob index. 16 bytes.
struct LadderBlobEnd {
  // The rung where the blob has at most kMaxDirectSolveCells cells. 0 until the build finds it: the blob is still
  // merging.
  std::uint32_t terminal_rung = 0;
  // Where the blob's cells of its terminal rung are listed in ladder_terminal_cells, in ascending cell of that rung.
  // The first one listed is the grounded cell of a kSealed blob: it has no unknown and no row in the direct solve.
  std::uint32_t first_terminal_cell = 0;
  std::uint32_t cell_count = 0;  // Cells of the blob at its terminal rung.
  // Where the blob's Cholesky factor starts in direct_solve_factors, or grid::kNoIndex when the room is used up and the
  // blob gets one weighted Jacobi pass down and one up at its terminal rung instead.
  std::uint32_t factor_offset = grid::kNoIndex;
};
static_assert(sizeof(LadderBlobEnd) == 16, "the CPU and the GPU read one layout of LadderBlobEnd");
static_assert(sizeof(LadderRung) == 28, "the CPU and the GPU read one layout of LadderRung");

// Gives the size level of a cell id as an int.
FLUIDITY_CPU_AND_GPU constexpr int ComputeSizeLevelOfCell(grid::CellId cell) noexcept {
  return static_cast<int>(grid::ToSizeLevel(cell));
}

// Computes the cell that a cell is merged into on a rung with the merge size level `merge_size_level`.
//
// Method: with kNoMergeSizeLevel the cell stays. With a merge size level of 1 or more, a cell of that size level
//   becomes its big cell (grid::ComputeBigCell) and a cell of another size level stays. With merge size level 0 every
//   coordinate is halved with a floor and the size level stays 0 (grid::ComputeBiggerCellCoord).
// Example: merge size level 2: the cell of size level 2 at (-3, 0, 5) gives the cell of size level 1 at (-2, 0, 2); the
//   cell of size level 1 at (-3, 0, 5) stays. Merge size level 0: the cell of size level 0 at (-3, 0, 5) gives (-2, 0,
//   2).
// Requires: with a merge size level of 1 or more, the size level of the cells that merge equals it; with merge size
//   level 0, the cell is of size level 0 and each coordinate is at least -2^18.
FLUIDITY_CPU_AND_GPU constexpr grid::CellId ComputeMergedCellId(grid::CellId cell, int merge_size_level) noexcept {
  if (merge_size_level < 0) {
    return cell;
  }
  if (merge_size_level >= 1) {
    return ComputeSizeLevelOfCell(cell) == merge_size_level ? grid::ComputeBigCell(cell) : cell;
  }
  const grid::CellCoord cell_coord = grid::ToCellCoord(cell);
  const grid::CellCoord halved_coord = {
      .x = grid::ComputeBiggerCellCoord(cell_coord.x, 1),
      .y = grid::ComputeBiggerCellCoord(cell_coord.y, 1),
      .z = grid::ComputeBiggerCellCoord(cell_coord.z, 1),
  };
  return grid::ToCellId(grid::SizeLevel{0}, halved_coord);
}

// The pair a coarse cell of rung 1 is numbered by inside its cell block: the blob, then the merged cell id.
struct LadderKey {
  std::uint64_t merged_id = 0;  // CellId::value of the merged cell.
  std::uint32_t blob_index = 0;
};

// Says whether `first` comes before `second`: by blob, then by merged cell id value.
FLUIDITY_CPU_AND_GPU constexpr bool ComputeIsKeyBefore(LadderKey first, LadderKey second) noexcept {
  if (first.blob_index != second.blob_index) {
    return first.blob_index < second.blob_index;
  }
  return first.merged_id < second.merged_id;
}

// What the per-block steps of rung 1 read, on the processor they run on.
struct LadderRungOneCall {
  grid::GridTables tables{};
  const CellEquation* cell_equations = nullptr;  // By equation index.
  const std::uint32_t* first_equation_of_block = nullptr;  // By cell block: the equation index of its first equation.
  std::uint32_t block_count = 0;
  std::uint32_t equation_count = 0;
  const std::uint32_t* blob_cell_count = nullptr;  // By blob index: its equations.
  // The size level whose cells rung 1 merges, or kNoMergeSizeLevel. A blob with kMaxDirectSolveCells equations or fewer
  // is not merged.
  int merge_size_level = kNoMergeSizeLevel;
};

// What the per-block steps of rung 1 write.
struct LadderRungOneOutputs {
  std::uint32_t* coarse_cell_of_equation = nullptr;  // By equation index: its coarse cell, a rung 1 cell index.
  std::uint64_t* coarse_ids = nullptr;  // By rung 1 cell: the CellId::value of the merged cell.
  std::uint32_t* coarse_blobs = nullptr;  // By rung 1 cell: its blob index.
};

// Computes the key of one equation on rung 1: its blob and the cell its cell is merged into (its own cell when its blob
// has kMaxDirectSolveCells equations or fewer).
FLUIDITY_CPU_AND_GPU inline LadderKey
ComputeKeyOfEquation(const LadderRungOneCall& call, std::uint32_t equation_index) noexcept {
  const CellEquation& cell_equation = call.cell_equations[equation_index];
  const grid::CellId cell = grid::ToCellId(call.tables, cell_equation.cell_index);
  const bool is_merged = call.blob_cell_count[cell_equation.blob_index] > kMaxDirectSolveCells;
  const grid::CellId merged_cell = is_merged ? ComputeMergedCellId(cell, call.merge_size_level) : cell;
  return {.merged_id = merged_cell.value, .blob_index = cell_equation.blob_index};
}

// Writes the keys of the equations of one cell block, ascending and each once, to `sorted_keys`, and returns how many.
// A block has at most kBlockCellPlaces equations, so `sorted_keys` holds that many entries. For this header's own
// functions.
FLUIDITY_CPU_AND_GPU inline std::uint32_t
ComputeSortedKeysOfBlock(const LadderRungOneCall& call, std::uint32_t block, LadderKey* sorted_keys) noexcept {
  const std::uint32_t first_equation = call.first_equation_of_block[block];
  const std::uint32_t end_equation =
      block + 1 < call.block_count ? call.first_equation_of_block[block + 1] : call.equation_count;
  std::uint32_t key_count = 0;
  for (std::uint32_t equation_index = first_equation; equation_index < end_equation; ++equation_index) {
    const LadderKey key = ComputeKeyOfEquation(call, equation_index);
    std::uint32_t position = 0;
    while (position < key_count && ComputeIsKeyBefore(sorted_keys[position], key)) {
      ++position;
    }
    const bool is_listed = position < key_count && !ComputeIsKeyBefore(key, sorted_keys[position]);
    if (is_listed) {
      continue;
    }
    for (std::uint32_t moved = key_count; moved > position; --moved) {
      sorted_keys[moved] = sorted_keys[moved - 1];
    }
    sorted_keys[position] = key;
    ++key_count;
  }
  return key_count;
}

// Counts the coarse cells of rung 1 in one cell block: the different keys of its equations (blob, merged cell).
//
// Units: a count of cells.
// Example: a block of 64 cells of size level 0 in one blob, all merged: the cells with local coordinates 0..3 on each
//   axis halve to 2 on each axis, 8 coarse cells.
// Requires: block < call.block_count; the equations of the block lie in one cell block of the grid, as they do.
FLUIDITY_CPU_AND_GPU inline std::uint32_t
ComputeCoarseCountOfBlockAt(const LadderRungOneCall& call, std::uint32_t block) noexcept {
  // NOLINTNEXTLINE(modernize-avoid-c-arrays): a plain array, since GPU code cannot call std::array's member functions.
  LadderKey sorted_keys[kBlockCellPlaces];
  return ComputeSortedKeysOfBlock(call, block, sorted_keys);
}

// Numbers the coarse cells of rung 1 in one cell block and gives each of the block's equations its coarse cell.
//
// Method: the block's coarse cells are numbered from first_coarse_cell in ascending key, (blob, merged cell id): the
//   cell at position j of the block's sorted keys is coarse cell first_coarse_cell + j. For each of those it writes the
//   merged cell id and the blob, and for each equation of the block the coarse cell of its key.
// Order: ascending (cell block, blob, merged cell id) over the grid: first_coarse_cell is the exclusive prefix sum of
//   ComputeCoarseCountOfBlockAt over the blocks.
// Requires: block < call.block_count; first_coarse_cell is the number of coarse cells in the blocks before it; the
//   outputs hold every equation and every coarse cell.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: a block and the first coarse cell of the block; the names say which is which.
FLUIDITY_CPU_AND_GPU inline void ApplyCoarseCellsOfBlockAt(
    const LadderRungOneCall& call,
    std::uint32_t block,
    std::uint32_t first_coarse_cell,
    LadderRungOneOutputs outputs
) noexcept {
  // NOLINTNEXTLINE(modernize-avoid-c-arrays): a plain array, since GPU code cannot call std::array's member functions.
  LadderKey sorted_keys[kBlockCellPlaces];
  const std::uint32_t key_count = ComputeSortedKeysOfBlock(call, block, sorted_keys);
  for (std::uint32_t position = 0; position < key_count; ++position) {
    outputs.coarse_ids[first_coarse_cell + position] = sorted_keys[position].merged_id;
    outputs.coarse_blobs[first_coarse_cell + position] = sorted_keys[position].blob_index;
  }
  const std::uint32_t first_equation = call.first_equation_of_block[block];
  const std::uint32_t end_equation =
      block + 1 < call.block_count ? call.first_equation_of_block[block + 1] : call.equation_count;
  for (std::uint32_t equation_index = first_equation; equation_index < end_equation; ++equation_index) {
    const LadderKey key = ComputeKeyOfEquation(call, equation_index);
    std::uint32_t position = 0;
    while (position < key_count && ComputeIsKeyBefore(sorted_keys[position], key)) {
      ++position;
    }
    outputs.coarse_cell_of_equation[equation_index] = first_coarse_cell + position;
  }
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// Computes the own weight of one coarse cell: the sum of the own weights of its members, in the order of the list.
//
// The members are entries [first_entry, end_entry) of `member_list`; each entry is a cell of the rung below.
// Units: m3/(Pa s).
// Example: members with own weights 1e-7, 2e-7 and 4e-7 give 7e-7.
// Requires: first_entry <= end_entry; member_list holds end_entry entries and own_weights_below every cell it lists.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: the two entry numbers bound one list, always written first then end.
FLUIDITY_CPU_AND_GPU inline double ComputeCoarseOwnWeightAt(
    const std::uint32_t* member_list,
    std::uint32_t first_entry,
    std::uint32_t end_entry,
    const double* own_weights_below
) noexcept {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  double own_weight = 0.0;
  for (std::uint32_t entry = first_entry; entry < end_entry; ++entry) {
    own_weight += own_weights_below[member_list[entry]];
  }
  return own_weight;
}

// Computes the weight of the connection between two coarse cells: the sum of the weights of the connections between
// their members, in the order of the list.
//
// The connections are entries [first_entry, end_entry) of `connection_order`; each entry is the place in `kept_places`
// of one connection of the rung below, whose entry is the connection's place in `weights_below`.
// Units: m3/(Pa s).
// Example: three connections of weights 1e-8, 2e-8 and 3e-8 between the members give 6e-8.
// Requires: first_entry <= end_entry; each list holds the entries it is read at.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: the two entry numbers bound one list, always written first then end.
FLUIDITY_CPU_AND_GPU inline double ComputeCoarseConnectionWeightAt(
    const double* weights_below,
    const std::uint32_t* kept_places,
    const std::uint32_t* connection_order,
    std::uint32_t first_entry,
    std::uint32_t end_entry
) noexcept {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  double weight = 0.0;
  for (std::uint32_t entry = first_entry; entry < end_entry; ++entry) {
    weight += weights_below[kept_places[connection_order[entry]]];
  }
  return weight;
}

// Packs the two coarse cells of a connection into one number, the lower first: it sorts the connections by their lower
// cell, then their higher cell.
// Requires: low_cell < high_cell.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: the two cells are a low and a high cell, in that order.
FLUIDITY_CPU_AND_GPU constexpr std::uint64_t ToConnectionKey(std::uint32_t low_cell, std::uint32_t high_cell) noexcept {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  return (static_cast<std::uint64_t>(low_cell) << 32U) | static_cast<std::uint64_t>(high_cell);
}

// The lower coarse cell of a packed connection (ToConnectionKey).
FLUIDITY_CPU_AND_GPU constexpr std::uint32_t ToLowEnd(std::uint64_t connection_key) noexcept {
  return static_cast<std::uint32_t>(connection_key >> 32U);
}

// The higher coarse cell of a packed connection (ToConnectionKey).
FLUIDITY_CPU_AND_GPU constexpr std::uint32_t ToHighEnd(std::uint64_t connection_key) noexcept {
  return static_cast<std::uint32_t>(connection_key & 0xFFFFFFFFULL);
}

// Computes the unknowns of a blob's direct solve: its cells at the terminal rung, less the one grounded cell of a
// kSealed blob, whose pressure is known only up to a constant. The grounded cell is the first one listed for the blob
// in ladder_terminal_cells (its first coarse cell at the terminal rung, the lowest); the unknowns are the cells listed
// after it, in that order, so the matrix of the direct solve, its factor and the triangular solves all ground the same
// cell.
// Example: a kSealed blob of 10 cells has 9 unknowns; a kHasReferencePressure blob of 10 cells has 10.
FLUIDITY_CPU_AND_GPU constexpr std::uint32_t
ComputeUnknownCountOfBlob(std::uint32_t cell_count, BlobClass blob_class) noexcept {
  const bool is_grounded = blob_class == BlobClass::kSealed && cell_count > 0;
  return is_grounded ? cell_count - 1 : cell_count;
}

// What ComputeCholeskyFactorInPlace found: no error, or the first unknown whose pivot is not usable.
struct CholeskyResult {
  PressureError error = PressureError::kNone;
  std::uint32_t unknown = 0;  // The unknown of the pivot that failed.
  double pivot = 0;  // The value that failed: the pivot before its square root, in m3/(Pa s).
};

// Replaces the lower triangle of a symmetric matrix by its Cholesky factor L, with A = L L^T, and zeroes the upper
// triangle.
//
// Method: unknown by unknown, partner by partner up to the diagonal, as the dense algorithm: an entry is the entry less
//   the sum of the products of the earlier entries of its unknown and of its partner, taken in ascending index with one
//   running sum; a diagonal entry then takes the square root, any other divides by the diagonal of its partner. The
//   matrix is m x m, stored by unknown: entry (unknown, partner) is matrix[unknown * unknown_count + partner].
// Units: m3/(Pa s) in the matrix and the factor, whose entries are in the square root of that.
// Example: {{4, 2}, {2, 5}} (lower triangle given: 4, 2, 5) gives the factor {{2, 0}, {1, 2}}.
// Requires: matrix holds unknown_count * unknown_count values and its lower triangle holds the matrix.
// Fails: kEquationsNotPositive  a pivot is not above 0; unknown and pivot say which
//        kNotFinite             a pivot or a factor entry is not finite
//        On failure the matrix holds a partial factor and the result says where it stopped.
FLUIDITY_CPU_AND_GPU inline CholeskyResult
ComputeCholeskyFactorInPlace(double* matrix, std::uint32_t unknown_count) noexcept {
  for (std::uint32_t unknown = 0; unknown < unknown_count; ++unknown) {
    for (std::uint32_t partner = 0; partner <= unknown; ++partner) {
      double remainder = matrix[(unknown * unknown_count) + partner];
      for (std::uint32_t inner = 0; inner < partner; ++inner) {
        remainder -= matrix[(unknown * unknown_count) + inner] * matrix[(partner * unknown_count) + inner];
      }
      if (unknown == partner) {
        if (!math::IsFinite(remainder)) {
          return {.error = PressureError::kNotFinite, .unknown = unknown, .pivot = remainder};
        }
        if (!(remainder > 0.0)) {
          return {.error = PressureError::kEquationsNotPositive, .unknown = unknown, .pivot = remainder};
        }
        matrix[(unknown * unknown_count) + partner] = math::Sqrt(remainder);
      } else {
        const double entry = remainder / matrix[(partner * unknown_count) + partner];
        if (!math::IsFinite(entry)) {
          return {.error = PressureError::kNotFinite, .unknown = unknown, .pivot = remainder};
        }
        matrix[(unknown * unknown_count) + partner] = entry;
      }
    }
    for (std::uint32_t partner = unknown + 1; partner < unknown_count; ++partner) {
      matrix[(unknown * unknown_count) + partner] = 0.0;
    }
  }
  return {};
}

// The weight of the Jacobi pass on a cell: 2/3 of the step to the value that would zero the error of the cell alone.
// The same weight on the way down and up keeps the pass symmetric.
inline constexpr double kLadderJacobiWeight = 2.0 / 3.0;

// Computes the correction of the Jacobi pass down, from a zero guess: the weight times the error over the diagonal.
//
// Units: error m3/s, diagonal m3/(Pa s), correction Pa.
// Example: error 3e-6 m3/s and diagonal 2e-8 m3/(Pa s): 2/3 x 150 = 100 Pa.
// Requires: diagonal above 0 for a cell with a finite result.
FLUIDITY_CPU_AND_GPU constexpr double ComputeJacobiDownCorrection(double error, double diagonal) noexcept {
  return kLadderJacobiWeight * (error / diagonal);
}

// Computes the error that remains after a correction: the error less the equations applied to the correction.
// Units: m3/s.
// Example: error 3e-6 and equations(correction) 1e-6: 2e-6.
// clang-tidy: the error and the equations applied to the correction are two values of one cell, in that order.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU constexpr double ComputeRemainingError(double error, double equations_of_correction) noexcept {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  return error - equations_of_correction;
}

// Computes the correction of the Jacobi pass up: the correction so far plus the weight times the remaining error over
// the diagonal. The remaining error is that of the correction so far, after the coarse correction was added.
//
// Units: Pa; the error m3/s and the diagonal m3/(Pa s).
// Example: correction 100 Pa, error 3e-6, equations(correction) 2.7e-6, diagonal 2e-8: 100 + 2/3 x 15 = 110 Pa.
// clang-tidy: four values of one cell, in the order the sentence gives them.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU constexpr double
ComputeJacobiUpCorrection(double correction, double error, double equations_of_correction, double diagonal) noexcept {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  return correction + (kLadderJacobiWeight * (ComputeRemainingError(error, equations_of_correction) / diagonal));
}

// Computes the volume error of an equation cell of a kSealed blob after the blob's input total is removed: the error
// less the cell's filled_volume times the total per filled volume of the blob. The shares of a blob add to its total,
// so the blob's errors then add to 0 (to rounding). This is the transpose of removing a mean.
// Units: error m3/s, filled_volume m3, total_per_volume m3/s per m3.
// Example: errors 1, 2 and 6 m3/s in cells of 1, 1 and 2 m3: the total is 9 and 9 / 4 = 2.25 per m3; they become -1.25,
//   -0.25 and 1.5, which add to 0.
// clang-tidy: three values of one cell, in the order the sentence gives them.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU constexpr double
ComputeErrorLessTotalShare(double error, double filled_volume, double total_per_volume) noexcept {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  return error - (filled_volume * total_per_volume);
}

// Computes the correction of an equation cell of a kSealed blob after the blob's volume-weighted mean is removed.
// Units: Pa.
// Example: correction 120 Pa and mean 100 Pa: 20 Pa.
FLUIDITY_CPU_AND_GPU constexpr double ComputeResultLessMean(double correction, double mean) noexcept {
  return correction - mean;
}

// Solves L L^T x = b in place for the unknowns of one blob, with the Cholesky factor `factor` that
// ComputeCholeskyFactorInPlace left (unknown_count x unknown_count, lower triangle, stored matrix row by matrix row):
// forward substitution L y = b, then backward substitution L^T x = y, each with one running sum in ascending index of
// the other unknown.
//
// Units: values hold the errors (m3/s) on entry and the corrections (Pa) on return; the factor is in the square root
//   of m3/(Pa s).
// Example: the factor {{2, 0}, {1, 2}} of {{4, 2}, {2, 5}} and the values {4, 7}: y = {2, 2.5} and x = {0.375, 1.25}.
// Requires: `values` holds unknown_count entries; every diagonal entry of the factor is above 0.
FLUIDITY_CPU_AND_GPU inline void
ApplyCholeskySolveInPlace(const double* factor, std::uint32_t unknown_count, double* values) noexcept {
  for (std::uint32_t matrix_row = 0; matrix_row < unknown_count; ++matrix_row) {
    double remainder = values[matrix_row];
    for (std::uint32_t column = 0; column < matrix_row; ++column) {
      remainder -= factor[(matrix_row * unknown_count) + column] * values[column];
    }
    values[matrix_row] = remainder / factor[(matrix_row * unknown_count) + matrix_row];
  }
  for (std::uint32_t reverse_matrix_row = unknown_count; reverse_matrix_row > 0; --reverse_matrix_row) {
    const std::uint32_t matrix_row = reverse_matrix_row - 1;
    double remainder = values[matrix_row];
    for (std::uint32_t column = matrix_row + 1; column < unknown_count; ++column) {
      remainder -= factor[(column * unknown_count) + matrix_row] * values[column];
    }
    values[matrix_row] = remainder / factor[(matrix_row * unknown_count) + matrix_row];
  }
}

// ---- The steps of the GPU half ----
//
// Each GPU function of the ladder (pressure/pressure_ladder_gpu.h) is a grid-stride loop over one of the functions
// below: one equation, one connection, one coarse cell, one coarse connection or one blob. A function reads only what
// its item names and writes the item's own entries, so no two threads write one value and no floating-point atomic
// is used. The CPU half sums into both ends of a connection in one loop over the connections. A cell on the GPU adds
// the same terms in the same order instead: on rung 0 the connections of its cell in ascending face place, and on a
// rung above, the connections where it is the high end (ascending low end: the order of the rung's connection list),
// then those where it is the low end (ascending high end). Every connection that ends in a cell with the cell as its
// high end has a lower low end than any connection that starts there, so in the list of connections ordered by (low,
// high) the first ones come before the others, and the cell meets its terms in the CPU's order.
//   Example: a cell that is the high end of connections (1, 5) and (3, 5) and the low end of (5, 7) adds the weights of
//   (1, 5), (3, 5) and (5, 7), in that order, to its own weight, as the CPU's loop over the connections does.

// The arrays the steps below read and write, all on the processor of the call. A step uses the members it names.
struct LadderStepArrays {
  EquationArrays equations{};  // The equations' arrays: cell_equations, connections, tables and the counts.
  const PressureBlob* blobs = nullptr;  // By blob index.
  const double* connection_scale = nullptr;  // No unit, by face place; null for 1.
  const LadderRung* rungs = nullptr;  // The rung table of the built ladder, by rung.
  double* own_weights = nullptr;  // m3/(Pa s), the cells of rungs 1 and up (LadderRung::first_cell).
  double* connection_weights = nullptr;  // m3/(Pa s), the connections of rungs 1 and up.
  std::uint64_t* connection_ends = nullptr;  // ToConnectionKey of each connection of rungs 1 and up.
  std::uint32_t* member_lists = nullptr;
  std::uint32_t* coarse_cell_of_cell = nullptr;
  LadderBlobEnd* blob_ends = nullptr;  // By blob index.
  std::uint32_t* terminal_cells = nullptr;
  // The connections of a rung of which each cell is the high end, grouped by cell: the entries of cell c of rung r are
  // high_end_lists[first_connection + i] for i from high_end_starts[ToHighEndStartOffset(r, first_cell) + c] up to the
  // next start, each the place of a connection inside the rung, ascending.
  std::uint32_t* high_end_lists = nullptr;
  std::uint32_t* high_end_starts = nullptr;
  double* direct_solve_factors = nullptr;
};

// The place of the first entry of rung `rung` (1 and up) in high_end_starts: each rung has cell_count + 1 entries, so
// the rungs below it add one entry each beyond their cells.
FLUIDITY_CPU_AND_GPU constexpr std::uint32_t
ToHighEndStartOffset(std::uint32_t rung, std::uint32_t first_cell) noexcept {
  return first_cell + (rung - 1);
}

// The value in the keys of the lower connections that no coarse connection comes from.
inline constexpr std::uint64_t kNoConnectionKey = ~std::uint64_t{0};

// The weight of one connection of rung 0: flow_per_pressure times its scale (null: 1), m3/(Pa s).
FLUIDITY_CPU_AND_GPU constexpr double
ComputeLadderConnectionWeight(const CellConnection& connection, const double* connection_scale) noexcept {
  if (connection_scale == nullptr) {
    return connection.flow_per_pressure;
  }
  return connection.flow_per_pressure * connection_scale[connection.face_piece_index.value];
}

// Offers the failure of the scale of connection `connection_index` when it is not in 0..1 (a value that is not finite
// is not): the key is that of its face place, pass kPassLadderScales.
FLUIDITY_CPU_AND_GPU inline OfferedFailure
CheckScaleOfConnectionAt(const LadderStepArrays& arrays, std::uint32_t connection_index) noexcept {
  const CellConnection& connection = arrays.equations.connections[connection_index];
  const double scale = arrays.connection_scale[connection.face_piece_index.value];
  if (scale >= 0.0 && scale <= 1.0) {
    return {};
  }
  return {
      .failure_key = ToLadderScaleFailureKey(connection.face_piece_index.value),
      .failure = PressureFailure{
          .error = PressureError::kBadInput,
          .face_piece_index = connection.face_piece_index,
          .magnitude = scale,
      },
  };
}

// Writes the weight of connection `connection_index` of rung 0 to weights_zero[connection_index].
FLUIDITY_CPU_AND_GPU inline void ApplyRungZeroConnectionWeightAt(
    const LadderStepArrays& arrays,
    std::uint32_t connection_index,
    double* weights_zero
) noexcept {
  const EquationArrays& equations = arrays.equations;
  const CellConnection& connection = equations.connections[connection_index];
  double weight = ComputeLadderConnectionWeight(connection, arrays.connection_scale);
  // The weights of rung 0: g of each blocking-material face with two solved ends on the connection's piece joins the
  // piece's weight, unscaled, in input order.
  const MaterialFaceRun run = FindMaterialFacesOfPiece(
      equations.material_faces,
      equations.material_face_count,
      connection.face_piece_index.value
  );
  for (std::uint32_t face = run.first; face < run.end; ++face) {
    if (equations.material_face_end_low[face] != kNoEquation && equations.material_face_end_high[face] != kNoEquation) {
      weight += equations.material_face_coefficients[face].flow_per_pressure;
    }
  }
  weights_zero[connection_index] = weight;
}

// Computes the own weight of equation `equation_index` on rung 0: its squeeze allowance plus the weights of its
// connections to air ends, added in ascending face place (the CPU adds them in ascending connection, the same order).
FLUIDITY_CPU_AND_GPU inline double
ComputeRungZeroOwnWeightOfEquation(const LadderStepArrays& arrays, std::uint32_t equation_index) noexcept {
  const EquationArrays& equations = arrays.equations;
  const CellEquation& equation = equations.cell_equations[equation_index];
  double own_weight = equation.squeeze_allowance;
  const grid::CellFacePieces pieces = grid::FindFacePieces(equations.tables, equation.cell_index);
  for (int piece = 0; piece < pieces.count; ++piece) {
    const CellConnection* connection =
        FindConnectionAt(equations.connections, equations.connection_count, pieces.faces[piece].value);
    if (connection == nullptr) {
      continue;
    }
    const bool is_low_air = connection->equation_low == kNoEquation && connection->equation_high == equation_index;
    const bool is_high_air = connection->equation_high == kNoEquation && connection->equation_low == equation_index;
    if (is_low_air || is_high_air) {
      own_weight += ComputeLadderConnectionWeight(*connection, arrays.connection_scale);
    }
  }
  // The weights of rung 0: g of each blocking-material face with one solved end, this one, joins the own weight,
  // unscaled, in input order (a face with two solved ends joins the pair weight of its piece instead).
  for (int piece = 0; piece < pieces.count; ++piece) {
    const MaterialFaceRun run =
        FindMaterialFacesOfPiece(equations.material_faces, equations.material_face_count, pieces.faces[piece].value);
    for (std::uint32_t face = run.first; face < run.end; ++face) {
      const std::uint32_t low = equations.material_face_end_low[face];
      const std::uint32_t high = equations.material_face_end_high[face];
      const bool is_one_ended = (low == kNoEquation) != (high == kNoEquation);
      if (is_one_ended && (low == equation_index || high == equation_index)) {
        own_weight += equations.material_face_coefficients[face].flow_per_pressure;
      }
    }
  }
  return own_weight;
}

// Computes the diagonal of equation `equation_index` on rung 0: its squeeze allowance plus the weight of every
// connection at it, air ends included, added in ascending face place. m3/(Pa s).
FLUIDITY_CPU_AND_GPU inline double
ComputeRungZeroDiagonalOfEquation(const LadderStepArrays& arrays, std::uint32_t equation_index) noexcept {
  const EquationArrays& equations = arrays.equations;
  const CellEquation& equation = equations.cell_equations[equation_index];
  double diagonal = equation.squeeze_allowance;
  const grid::CellFacePieces pieces = grid::FindFacePieces(equations.tables, equation.cell_index);
  for (int piece = 0; piece < pieces.count; ++piece) {
    const CellConnection* connection =
        FindConnectionAt(equations.connections, equations.connection_count, pieces.faces[piece].value);
    if (connection != nullptr) {
      diagonal += ComputeLadderConnectionWeight(*connection, arrays.connection_scale);
    }
  }
  // g of every blocking-material face with a solved end here, one solved end or two, unscaled, in input order.
  for (int piece = 0; piece < pieces.count; ++piece) {
    const MaterialFaceRun run =
        FindMaterialFacesOfPiece(equations.material_faces, equations.material_face_count, pieces.faces[piece].value);
    for (std::uint32_t face = run.first; face < run.end; ++face) {
      if (equations.material_face_end_low[face] == equation_index
          || equations.material_face_end_high[face] == equation_index) {
        diagonal += equations.material_face_coefficients[face].flow_per_pressure;
      }
    }
  }
  return diagonal;
}

// Computes the equations of rung 0 applied to `values` (one for each equation) at equation `equation_index`: the
// diagonal times its value, less the weight of each connection between two equations times the value at the other end,
// in ascending face place. m3/s for values in Pa.
FLUIDITY_CPU_AND_GPU inline double ComputeRungZeroEquationsOfEquation(
    const LadderStepArrays& arrays,
    std::uint32_t equation_index,
    double diagonal,
    const double* values
) noexcept {
  const EquationArrays& equations = arrays.equations;
  const CellEquation& equation = equations.cell_equations[equation_index];
  double applied = diagonal * values[equation_index];
  const grid::CellFacePieces pieces = grid::FindFacePieces(equations.tables, equation.cell_index);
  for (int piece = 0; piece < pieces.count; ++piece) {
    const CellConnection* connection =
        FindConnectionAt(equations.connections, equations.connection_count, pieces.faces[piece].value);
    if (connection == nullptr || connection->equation_low == kNoEquation || connection->equation_high == kNoEquation) {
      continue;
    }
    const double weight = ComputeLadderConnectionWeight(*connection, arrays.connection_scale);
    const std::uint32_t other =
        connection->equation_low == equation_index ? connection->equation_high : connection->equation_low;
    applied -= weight * values[other];
  }
  // g of every blocking-material face with two solved ends, one of them here, times the value at the other end,
  // unscaled, in input order.
  for (int piece = 0; piece < pieces.count; ++piece) {
    const MaterialFaceRun run =
        FindMaterialFacesOfPiece(equations.material_faces, equations.material_face_count, pieces.faces[piece].value);
    for (std::uint32_t face = run.first; face < run.end; ++face) {
      const std::uint32_t low = equations.material_face_end_low[face];
      const std::uint32_t high = equations.material_face_end_high[face];
      if (low == kNoEquation || high == kNoEquation || (low != equation_index && high != equation_index)) {
        continue;
      }
      const std::uint32_t other = low == equation_index ? high : low;
      applied -= equations.material_face_coefficients[face].flow_per_pressure * values[other];
    }
  }
  return applied;
}

// Says whether blocking-material face `face` starts a pair of rung 0 beyond the connections:
// 1 for the first face of a face piece when both of the face's ends are solved and the piece is no connection, else 0.
// The faces of one piece are adjacent in the list and have the same ends, so they share one pair; a face with one
// solved end makes no pair, and a face on a connection adds to the connection's weight
// (ApplyRungZeroConnectionWeightAt). The CPU half counts the same pairs in ascending face (CountMaterialOnlyPairs).
FLUIDITY_CPU_AND_GPU inline std::uint32_t
ComputeMaterialPairStartFlagAt(const EquationArrays& equations, std::uint32_t face) noexcept {
  const bool is_pair =
      equations.material_face_end_low[face] != kNoEquation && equations.material_face_end_high[face] != kNoEquation;
  if (!is_pair) {
    return 0;
  }
  const std::uint32_t piece = equations.material_faces[face].face_piece_index.value;
  if (face > 0 && equations.material_faces[face - 1].face_piece_index.value == piece) {
    return 0;
  }
  return FindConnectionAt(equations.connections, equations.connection_count, piece) == nullptr ? 1U : 0U;
}

// Writes the pair of rung 0 that the face `face` starts (ComputeMaterialPairStartFlagAt is 1): its weight, the sum of g
// of the faces on the piece in input order starting from the first, to weights_zero[connection_count + pair_index], and
// its two ends as ToConnectionKey(lower equation, higher equation) to pair_ends[pair_index]. `pair_index` is the
// exclusive prefix sum of the flags at the face, the CPU's pair number.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: a face and a pair number, named for what they are.
FLUIDITY_CPU_AND_GPU inline void ApplyMaterialPairAt(
    const EquationArrays& equations,
    std::uint32_t face,
    std::uint32_t pair_index,
    double* weights_zero,
    std::uint64_t* pair_ends
) noexcept {
  const std::uint32_t low = equations.material_face_end_low[face];
  const std::uint32_t high = equations.material_face_end_high[face];
  const std::uint32_t piece = equations.material_faces[face].face_piece_index.value;
  double weight = equations.material_face_coefficients[face].flow_per_pressure;
  for (std::uint32_t next = face + 1;
       next < equations.material_face_count && equations.material_faces[next].face_piece_index.value == piece;
       ++next) {
    weight += equations.material_face_coefficients[next].flow_per_pressure;
  }
  weights_zero[equations.connection_count + pair_index] = weight;
  pair_ends[pair_index] = ToConnectionKey(low < high ? low : high, low < high ? high : low);
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// Offers the failure of the diagonal of equation `equation_index` when its blob has more than kMaxDirectSolveCells
// equations (`blob_equation_counts`, by blob) and the diagonal on rung 0 is not above 0 (pass kPassLadderDiagonals).
FLUIDITY_CPU_AND_GPU inline OfferedFailure CheckSmoothedDiagonalAt(
    const LadderStepArrays& arrays,
    const std::uint32_t* blob_equation_counts,
    std::uint32_t equation_index
) noexcept {
  const CellEquation& equation = arrays.equations.cell_equations[equation_index];
  if (blob_equation_counts[equation.blob_index] <= kMaxDirectSolveCells) {
    return {};
  }
  const double diagonal = ComputeRungZeroDiagonalOfEquation(arrays, equation_index);
  if (diagonal > 0.0) {
    return {};
  }
  return {
      .failure_key = ToLadderDiagonalFailureKey(equation.cell_index.value),
      .failure = PressureFailure{
          .error = PressureError::kBadInput,
          .cell_index = equation.cell_index,
          .magnitude = diagonal,
      },
  };
}

// The size level of the cell of equation `equation_index` when its blob has more than kMaxDirectSolveCells equations,
// else kNoMergeSizeLevel: the merge size level of rung 1 is the largest of these.
FLUIDITY_CPU_AND_GPU inline int
ComputeMergingSizeLevelOfEquation(const LadderRungOneCall& call, std::uint32_t equation_index) noexcept {
  const CellEquation& cell_equation = call.cell_equations[equation_index];
  if (call.blob_cell_count[cell_equation.blob_index] <= kMaxDirectSolveCells) {
    return kNoMergeSizeLevel;
  }
  return ComputeSizeLevelOfCell(grid::ToCellId(call.tables, cell_equation.cell_index));
}

// Computes the key of connection `lower_connection` of the rung below, for the coarse connections: the packed pair of
// its two coarse cells, or kNoConnectionKey when it leaves no coarse connection (an air end, a cell whose blob ended,
// or both ends in one coarse cell). `coarse_of_lower` is by cell of the rung below. On rung 0 the ends are the
// connection's equations, and on a rung above they are the halves of `lower_ends[lower_connection]`.
FLUIDITY_CPU_AND_GPU inline std::uint64_t ComputeCoarseConnectionKeyOfRungZeroAt(
    const CellConnection* connections,
    const std::uint32_t* coarse_of_lower,
    std::uint32_t lower_connection
) noexcept {
  const CellConnection& connection = connections[lower_connection];
  if (connection.equation_low == kNoEquation || connection.equation_high == kNoEquation) {
    return kNoConnectionKey;
  }
  const std::uint32_t low_coarse = coarse_of_lower[connection.equation_low];
  const std::uint32_t high_coarse = coarse_of_lower[connection.equation_high];
  const bool is_kept = low_coarse != kNoCoarseCell && high_coarse != kNoCoarseCell && low_coarse != high_coarse;
  if (!is_kept) {
    return kNoConnectionKey;
  }
  return ToConnectionKey(
      low_coarse < high_coarse ? low_coarse : high_coarse,
      low_coarse < high_coarse ? high_coarse : low_coarse
  );
}

// As ComputeCoarseConnectionKeyOfRungZeroAt, for a connection of a rung above rung 0, whose ends are `lower_ends`.
FLUIDITY_CPU_AND_GPU inline std::uint64_t ComputeCoarseConnectionKeyAt(
    const std::uint64_t* lower_ends,
    const std::uint32_t* coarse_of_lower,
    std::uint32_t lower_connection
) noexcept {
  const std::uint32_t low_coarse = coarse_of_lower[ToLowEnd(lower_ends[lower_connection])];
  const std::uint32_t high_coarse = coarse_of_lower[ToHighEnd(lower_ends[lower_connection])];
  const bool is_kept = low_coarse != kNoCoarseCell && high_coarse != kNoCoarseCell && low_coarse != high_coarse;
  if (!is_kept) {
    return kNoConnectionKey;
  }
  return ToConnectionKey(
      low_coarse < high_coarse ? low_coarse : high_coarse,
      low_coarse < high_coarse ? high_coarse : low_coarse
  );
}

// Computes the weight of the coarse connection whose lower connections are entries [first_entry, end_entry) of
// `ordered_places` (the places of the lower connections ordered by key, ties in ascending place): the sum of their
// weights in that order, the CPU's sum.
// clang-tidy: the two entry numbers bound one list, always written first then end.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline double ComputeCoarseConnectionWeightOfOrderedAt(
    const double* weights_below,
    const std::uint32_t* ordered_places,
    std::uint32_t first_entry,
    std::uint32_t end_entry
) noexcept {
  double weight = 0.0;
  for (std::uint32_t entry = first_entry; entry < end_entry; ++entry) {
    weight += weights_below[ordered_places[entry]];
  }
  return weight;
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// Writes coarse connection `group` of a rung: its ends and its weight, the sum over entries [first_entry, end_entry) of
// the ordered lower connections; offers the failure of a weight that is not finite (pass kPassLadderConnectionWeights,
// at the ladder place first_connection + group, carrying the first cell of the blob of its lower end, whose blob is
// `blob_of_cell` of the rung).
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline OfferedFailure ApplyCoarseConnectionAt(
    const LadderStepArrays& arrays,
    const double* weights_below,
    const std::uint32_t* ordered_places,
    const std::uint64_t* lower_keys,
    const std::uint32_t* blob_of_cell,
    std::uint32_t first_connection,
    std::uint32_t group,
    std::uint32_t first_entry,
    std::uint32_t end_entry
) noexcept {
  const std::uint64_t key = lower_keys[ordered_places[first_entry]];
  const double weight = ComputeCoarseConnectionWeightOfOrderedAt(weights_below, ordered_places, first_entry, end_entry);
  if (!math::IsFinite(weight)) {
    return {
        .failure_key = ToLadderConnectionFailureKey(std::uint64_t{first_connection} + group),
        .failure = PressureFailure{
            .error = PressureError::kNotFinite,
            .cell_index = arrays.blobs[blob_of_cell[ToLowEnd(key)]].first_cell_index,
            .magnitude = weight,
        },
    };
  }
  arrays.connection_ends[first_connection + group] = key;
  arrays.connection_weights[first_connection + group] = weight;
  return {};
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// Writes the own weight of coarse cell `cell` of the rung that starts at `first_cell`, the sum of the own weights below
// of its members (entries [group_starts[cell], group_starts[cell + 1]) of `member_list`, in order); offers the failure
// of a weight that is not finite (pass kPassLadderOwnWeights, carrying the first cell of the cell's blob).
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline OfferedFailure ApplyCoarseOwnWeightAt(
    const LadderStepArrays& arrays,
    const std::uint32_t* member_list,
    const std::uint32_t* group_starts,
    const double* own_weights_below,
    const std::uint32_t* blob_of_cell,
    std::uint32_t first_cell,
    std::uint32_t cell
) noexcept {
  const double own_weight =
      ComputeCoarseOwnWeightAt(member_list, group_starts[cell], group_starts[cell + 1], own_weights_below);
  if (!math::IsFinite(own_weight)) {
    return {
        .failure_key = ToLadderOwnWeightFailureKey(std::uint64_t{first_cell} + cell),
        .failure = PressureFailure{
            .error = PressureError::kNotFinite,
            .cell_index = arrays.blobs[blob_of_cell[cell]].first_cell_index,
            .magnitude = own_weight,
        },
    };
  }
  arrays.own_weights[first_cell + cell] = own_weight;
  return {};
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// The cells that blob `blob_index` lists when it ends at the rung whose cells are grouped by blob: the number of its
// cells (entries first_of_group[blob_index] up to first_of_group[blob_index + 1] of the cells listed by blob), when
// that is from 1 to kMaxDirectSolveCells, else 0 for a blob that does not end there.
FLUIDITY_CPU_AND_GPU inline std::uint32_t
ComputeTerminalCellCountOfBlobAt(const std::uint32_t* first_of_group, std::uint32_t blob_index) noexcept {
  const std::uint32_t cell_count = first_of_group[blob_index + 1] - first_of_group[blob_index];
  return cell_count > 0 && cell_count <= kMaxDirectSolveCells ? cell_count : 0;
}

// Marks blob `blob_index` as ending at rung `rung` when it has from 1 to kMaxDirectSolveCells cells: writes its entry
// of blob_ends and lists its cells from `first_listed` on in terminal_cells, each blob's cells in ascending cell from
// `cells_by_blob` (the cells of the rung listed by blob, BuildGroupsByDestination). `first_listed` is the number of
// cells that the blobs before it and the earlier rungs list: the caller adds the exclusive prefix sum of
// ComputeTerminalCellCountOfBlobAt to the cells listed on the rungs below.
// clang-tidy: three lists and two counts of one width; the names say which is which.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline void ApplyTerminalBlobAt(
    const LadderStepArrays& arrays,
    const std::uint32_t* first_of_group,
    const std::uint32_t* cells_by_blob,
    std::uint32_t blob_index,
    std::uint32_t rung,
    std::uint32_t first_listed
) noexcept {
  const std::uint32_t cell_count = ComputeTerminalCellCountOfBlobAt(first_of_group, blob_index);
  if (cell_count == 0) {
    return;
  }
  arrays.blob_ends[blob_index] = {
      .terminal_rung = rung,
      .first_terminal_cell = first_listed,
      .cell_count = cell_count,
      .factor_offset = grid::kNoIndex,
  };
  for (std::uint32_t entry = 0; entry < cell_count; ++entry) {
    arrays.terminal_cells[first_listed + entry] = cells_by_blob[first_of_group[blob_index] + entry];
  }
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// The unknowns of the direct solve of blob `blob_index`, and the values of its factor (m x m), or 0 for a blob that has
// no terminal rung yet.
FLUIDITY_CPU_AND_GPU inline std::uint32_t
ComputeFactorValueCountOfBlobAt(const LadderStepArrays& arrays, std::uint32_t blob_index) noexcept {
  const LadderBlobEnd& blob_end = arrays.blob_ends[blob_index];
  const std::uint32_t unknown_count =
      ComputeUnknownCountOfBlob(blob_end.cell_count, arrays.blobs[blob_index].blob_class);
  return unknown_count * unknown_count;
}

// The integer steps that number the cells and connections of a rung from the sorted keys and the prefix sums that
// base computes. Each one reads the entries it names and writes at most its own, so a launch of them has no race.
// Entries here are positions in an order (a stable sort of indexes by key), and "kept" means the key is not
// kNoConnectionKey.

// Whether the entry at `position` of `order` is the last kept entry: its key is kept and the next entry's key is not,
// or it is the last entry. Exactly one position is, when any entry is kept.
FLUIDITY_CPU_AND_GPU constexpr bool ComputeIsLastKeptEntryAt(
    const std::uint64_t* keys,
    const std::uint32_t* order,
    std::uint32_t entry_count,
    std::uint32_t position
) noexcept {
  const bool is_kept = keys[order[position]] != kNoConnectionKey;
  const bool is_last = position + 1 == entry_count || keys[order[position + 1]] == kNoConnectionKey;
  return is_kept && is_last;
}

// The flag (1 or 0) of the entry at `position`: whether it starts a group of equal keys among the first `kept_count`
// entries of `order`. An entry at or after kept_count has 0.
FLUIDITY_CPU_AND_GPU constexpr std::uint32_t ComputeGroupHeadFlagAt(
    const std::uint64_t* keys,
    const std::uint32_t* order,
    std::uint32_t kept_count,
    std::uint32_t position
) noexcept {
  const bool is_kept = position < kept_count;
  const bool is_head = position == 0 || keys[order[position]] != keys[order[position - 1]];
  return is_kept && is_head ? 1U : 0U;
}

// Writes group_starts[head_sums[position]] = position when the entry at `position` starts a group, that is when the
// inclusive prefix sum `head_sums` of the head flags (entry_count + 1 entries, exclusive scan layout) rises there.
FLUIDITY_CPU_AND_GPU constexpr void
ApplyGroupStartAt(const std::uint32_t* head_sums, std::uint32_t position, std::uint32_t* group_starts) noexcept {
  if (head_sums[position + 1] != head_sums[position]) {
    group_starts[head_sums[position]] = position;
  }
}

// The flag (1 or 0) of cell `cell` of a rung: whether its blob has no terminal rung yet, so the cell continues to the
// next rung.
FLUIDITY_CPU_AND_GPU constexpr std::uint32_t ComputeContinuingFlagOfCellAt(
    const LadderBlobEnd* blob_ends,
    const std::uint32_t* blob_of_cell,
    std::uint32_t cell
) noexcept {
  return blob_ends[blob_of_cell[cell]].terminal_rung == 0 ? 1U : 0U;
}

// Writes continuing[continuing_sums[cell]] = cell when the exclusive prefix sum `continuing_sums` of the continuing
// flags rises at `cell`: the continuing cells listed in ascending cell.
FLUIDITY_CPU_AND_GPU constexpr void
ApplyContinuingCellAt(const std::uint32_t* continuing_sums, std::uint32_t cell, std::uint32_t* continuing) noexcept {
  if (continuing_sums[cell + 1] != continuing_sums[cell]) {
    continuing[continuing_sums[cell]] = cell;
  }
}

// The size level of the cell that is entry `member` of the list of continuing cells. The rung merges the largest of
// these (the caller takes the maximum over the members).
FLUIDITY_CPU_AND_GPU inline int ComputeSizeLevelOfContinuingMemberAt(
    const std::uint64_t* cell_ids,
    const std::uint32_t* continuing,
    std::uint32_t member
) noexcept {
  return ComputeSizeLevelOfCell(grid::CellId{.value = cell_ids[continuing[member]]});
}

// Writes the merged cell id and the blob of continuing entry `member`, the two keys the rung is sorted by.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: two id arrays and two output arrays of one width; the names say which is which.
FLUIDITY_CPU_AND_GPU inline void ApplyMergedKeysAt(
    const std::uint64_t* cell_ids,
    const std::uint32_t* continuing,
    const std::uint32_t* blob_of_cell,
    std::int32_t merge_size_level,
    std::uint32_t member,
    std::uint64_t* merged_ids,
    std::uint64_t* blob_keys
) noexcept {
  const grid::CellId cell = {.value = cell_ids[continuing[member]]};
  merged_ids[member] = ComputeMergedCellId(cell, merge_size_level).value;
  blob_keys[member] = blob_of_cell[continuing[member]];
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// The flag (1 or 0) of position `position` in the list of members sorted by (merged id, blob): whether it starts a new
// coarse cell, that is differs from the position before in merged id or blob.
FLUIDITY_CPU_AND_GPU constexpr std::uint32_t ComputeNewCellFlagAt(
    const std::uint64_t* merged_ids,
    const std::uint64_t* blob_keys,
    const std::uint32_t* sorted_members,
    std::uint32_t position
) noexcept {
  const std::uint32_t member = sorted_members[position];
  const bool is_first = position == 0 || merged_ids[member] != merged_ids[sorted_members[position - 1]]
      || blob_keys[member] != blob_keys[sorted_members[position - 1]];
  return is_first ? 1U : 0U;
}

// Numbers the coarse cell of the member at sorted position `position`: coarse_of_lower of the member's lower cell is
// the inclusive count of new cells up to it, less one; the position that starts a coarse cell also writes its merged
// id and blob. `cell_sums` is the exclusive prefix sum of the new cell flags (member_count + 1 entries).
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: three id arrays and three output arrays; the names say which is which.
FLUIDITY_CPU_AND_GPU inline void ApplyNextRungCellAt(
    const std::uint64_t* merged_ids,
    const std::uint64_t* blob_keys,
    const std::uint32_t* sorted_members,
    const std::uint32_t* continuing,
    const std::uint32_t* cell_sums,
    std::uint32_t position,
    std::uint32_t* coarse_of_lower,
    std::uint64_t* new_ids,
    std::uint32_t* blob_of_next
) noexcept {
  const std::uint32_t member = sorted_members[position];
  coarse_of_lower[continuing[member]] = cell_sums[position + 1] - 1;
  if (cell_sums[position + 1] != cell_sums[position]) {
    new_ids[cell_sums[position]] = merged_ids[member];
    blob_of_next[cell_sums[position]] = static_cast<std::uint32_t>(blob_keys[member]);
  }
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// Whether the factor of a blob finds room: the blob has no unknown (`value` 0), or its values end at or below `room`
// after the `value_sum` values of the blobs before it. A blob that does not fit takes no room, and neither does any
// later blob with an unknown, because `value_sum` counts the values of every blob before it, fitting or not.
// clang-tidy: three counts of values; the names say which is which.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU constexpr bool
ComputeFits(std::uint32_t value, std::uint32_t value_sum, std::uint32_t room) noexcept {
  return value == 0 || std::uint64_t{value_sum} + value <= room;
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// Writes fit_values[blob_index], the values of the blob's factor when it fits and 0 when it does not, and returns
// whether it fits; the caller counts the blobs that do not.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU constexpr bool ApplyFactorRoomAt(
    const std::uint32_t* values,
    const std::uint32_t* value_sums,
    std::uint32_t room,
    std::uint32_t blob_index,
    std::uint32_t* fit_values
) noexcept {
  const bool is_fitting = ComputeFits(values[blob_index], value_sums[blob_index], room);
  fit_values[blob_index] = is_fitting ? values[blob_index] : 0U;
  return is_fitting;
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// The offset of blob `blob_index`'s factor in direct_solve_factors: its place in the prefix sum of the fitting values,
// or grid::kNoIndex when it does not fit.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU constexpr std::uint32_t ComputeFactorOffsetAt(
    const std::uint32_t* values,
    const std::uint32_t* value_sums,
    const std::uint32_t* fit_sums,
    std::uint32_t room,
    std::uint32_t blob_index
) noexcept {
  const bool is_fitting = ComputeFits(values[blob_index], value_sums[blob_index], room);
  return is_fitting ? fit_sums[blob_index] : grid::kNoIndex;
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// Computes the connections of cell `cell` of rung `rung` (1 and up) as the places of the entries to visit: the high-end
// entries [high_first, high_end) of high_end_lists (add `rung`'s first_connection for the entry's place in the lists),
// and the low-end connections [low_first, low_end) of the rung itself, which are consecutive.
struct LadderCellConnections {
  std::uint32_t high_first = 0;
  std::uint32_t high_end = 0;
  std::uint32_t low_first = 0;
  std::uint32_t low_end = 0;
};

// clang-tidy: a rung and a cell of the rung; the names say which is which.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline LadderCellConnections
FindConnectionsOfCell(const LadderStepArrays& arrays, std::uint32_t rung, std::uint32_t cell) noexcept {
  const LadderRung& this_rung = arrays.rungs[rung];
  const std::uint32_t* starts = arrays.high_end_starts + ToHighEndStartOffset(rung, this_rung.first_cell);
  const std::uint64_t* ends = arrays.connection_ends + this_rung.first_connection;
  const std::uint64_t first_key = ToConnectionKey(cell, 0);
  std::uint32_t low = 0;
  std::uint32_t high = this_rung.connection_count;
  while (low < high) {
    const std::uint32_t middle = low + ((high - low) / 2);
    if (ends[middle] < first_key) {
      low = middle + 1;
    } else {
      high = middle;
    }
  }
  std::uint32_t low_end = low;
  while (low_end < this_rung.connection_count && ToLowEnd(ends[low_end]) == cell) {
    ++low_end;
  }
  return {.high_first = starts[cell], .high_end = starts[cell + 1], .low_first = low, .low_end = low_end};
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// Computes the diagonal of cell `cell` of rung `rung` (1 and up): its own weight plus the weight of every connection at
// it, in the order the steps' header states. m3/(Pa s).
FLUIDITY_CPU_AND_GPU inline double
ComputeDiagonalOfCell(const LadderStepArrays& arrays, std::uint32_t rung, std::uint32_t cell) noexcept {
  const LadderRung& this_rung = arrays.rungs[rung];
  const double* weights = arrays.connection_weights + this_rung.first_connection;
  const std::uint32_t* high_list = arrays.high_end_lists + this_rung.first_connection;
  const LadderCellConnections connections = FindConnectionsOfCell(arrays, rung, cell);
  double diagonal = arrays.own_weights[this_rung.first_cell + cell];
  for (std::uint32_t entry = connections.high_first; entry < connections.high_end; ++entry) {
    diagonal += weights[high_list[entry]];
  }
  for (std::uint32_t connection = connections.low_first; connection < connections.low_end; ++connection) {
    diagonal += weights[connection];
  }
  return diagonal;
}

// Computes the equations of rung `rung` (1 and up) applied to `values` (the cells of the rung) at cell `cell`: the
// diagonal times its value, less the weight of each connection at it times the value at the other end, in the order the
// steps' header states.
FLUIDITY_CPU_AND_GPU inline double ComputeEquationsOfCell(
    const LadderStepArrays& arrays,
    std::uint32_t rung,
    std::uint32_t cell,
    double diagonal,
    const double* values
) noexcept {
  const LadderRung& this_rung = arrays.rungs[rung];
  const double* weights = arrays.connection_weights + this_rung.first_connection;
  const std::uint64_t* ends = arrays.connection_ends + this_rung.first_connection;
  const std::uint32_t* high_list = arrays.high_end_lists + this_rung.first_connection;
  const LadderCellConnections connections = FindConnectionsOfCell(arrays, rung, cell);
  double applied = diagonal * values[cell];
  for (std::uint32_t entry = connections.high_first; entry < connections.high_end; ++entry) {
    const std::uint32_t connection = high_list[entry];
    applied -= weights[connection] * values[ToLowEnd(ends[connection])];
  }
  for (std::uint32_t connection = connections.low_first; connection < connections.low_end; ++connection) {
    applied -= weights[connection] * values[ToHighEnd(ends[connection])];
  }
  return applied;
}

// Finds the place of `cell` in `cells` (ascending, `count` entries), or `count` when it is absent.
FLUIDITY_CPU_AND_GPU inline std::uint32_t
FindPlaceOfCellIn(const std::uint32_t* cells, std::uint32_t count, std::uint32_t cell) noexcept {
  std::uint32_t low = 0;
  std::uint32_t high = count;
  while (low < high) {
    const std::uint32_t middle = low + ((high - low) / 2);
    if (cells[middle] < cell) {
      low = middle + 1;
    } else {
      high = middle;
    }
  }
  return low < count && cells[low] == cell ? low : count;
}

// Builds the matrix of the direct solve of blob `blob_index` in its room of direct_solve_factors, as ApplyBlobMatrix
// does on the CPU, and factors it in place with ComputeCholeskyFactorInPlace: for each unknown (a cell of the blob at
// its terminal rung, less the grounded first cell of a kSealed blob) its own weight plus the weights of its
// connections, added in the order the header states, and the negated weight of each connection between two unknowns, in
// the lower triangle. A blob that has no room, or no unknown, writes nothing. The failure is at the blob's first cell,
// in pass kPassLadderFactors at the blob index: a blob with no terminal rung or a connection to a cell outside the
// blob's list (kInternalFault, magnitude the blob index), a pivot that is not above 0 (kEquationsNotPositive) or a
// value that is not finite (kNotFinite), the pivot as magnitude.
FLUIDITY_CPU_AND_GPU inline OfferedFailure
ApplyBlobFactorAt(const LadderStepArrays& arrays, std::uint32_t blob_index) noexcept {
  const LadderBlobEnd& blob_end = arrays.blob_ends[blob_index];
  const std::uint64_t failure_key = ToLadderFactorFailureKey(blob_index);
  const PressureBlob& blob = arrays.blobs[blob_index];
  if (blob_end.terminal_rung == 0) {
    return {
        .failure_key = failure_key,
        .failure =
            PressureFailure{.error = PressureError::kInternalFault, .magnitude = static_cast<double>(blob_index)},
    };
  }
  const std::uint32_t unknown_count = ComputeUnknownCountOfBlob(blob_end.cell_count, blob.blob_class);
  if (blob_end.factor_offset == grid::kNoIndex || unknown_count == 0) {
    return {};
  }
  const LadderRung& terminal_rung = arrays.rungs[blob_end.terminal_rung];
  const std::uint32_t* cells = arrays.terminal_cells + blob_end.first_terminal_cell;
  const std::uint32_t cell_count = blob_end.cell_count;
  const std::uint32_t first_unknown_place = cell_count - unknown_count;
  double* matrix = arrays.direct_solve_factors + blob_end.factor_offset;
  for (std::uint32_t value = 0; value < unknown_count * unknown_count; ++value) {
    matrix[value] = 0.0;
  }
  const std::uint64_t* ends = arrays.connection_ends + terminal_rung.first_connection;
  const double* weights = arrays.connection_weights + terminal_rung.first_connection;
  const std::uint32_t* high_list = arrays.high_end_lists + terminal_rung.first_connection;
  for (std::uint32_t place = first_unknown_place; place < cell_count; ++place) {
    const std::uint32_t unknown = place - first_unknown_place;
    const std::uint32_t cell = cells[place];
    const LadderCellConnections connections = FindConnectionsOfCell(arrays, blob_end.terminal_rung, cell);
    double diagonal = arrays.own_weights[terminal_rung.first_cell + cell];
    for (std::uint32_t entry = connections.high_first; entry < connections.high_end; ++entry) {
      const std::uint32_t connection = high_list[entry];
      const std::uint32_t low_place = FindPlaceOfCellIn(cells, cell_count, ToLowEnd(ends[connection]));
      if (low_place == cell_count) {
        return {
            .failure_key = failure_key,
            .failure =
                PressureFailure{.error = PressureError::kInternalFault, .magnitude = static_cast<double>(blob_index)},
        };
      }
      diagonal += weights[connection];
      if (low_place >= first_unknown_place) {
        matrix[(unknown * unknown_count) + (low_place - first_unknown_place)] = -weights[connection];
      }
    }
    for (std::uint32_t connection = connections.low_first; connection < connections.low_end; ++connection) {
      if (FindPlaceOfCellIn(cells, cell_count, ToHighEnd(ends[connection])) == cell_count) {
        return {
            .failure_key = failure_key,
            .failure =
                PressureFailure{.error = PressureError::kInternalFault, .magnitude = static_cast<double>(blob_index)},
        };
      }
      diagonal += weights[connection];
    }
    matrix[(unknown * unknown_count) + unknown] = diagonal;
  }
  const CholeskyResult factored = ComputeCholeskyFactorInPlace(matrix, unknown_count);
  if (factored.error != PressureError::kNone) {
    return {
        .failure_key = failure_key,
        .failure = PressureFailure{
            .error = factored.error,
            .cell_index = blob.first_cell_index,
            .magnitude = factored.pivot,
        },
    };
  }
  return {};
}

// ---- The steps of one pass down and up, on the GPU ----

// Offers the failure of the volume error of equation `equation_index` when it is not finite (pass kPassLadderInputs).
FLUIDITY_CPU_AND_GPU inline OfferedFailure
CheckInputErrorAt(const EquationArrays& equations, const double* volume_error, std::uint32_t equation_index) noexcept {
  const std::uint32_t cell_place = equations.cell_equations[equation_index].cell_index.value;
  if (math::IsFinite(volume_error[cell_place])) {
    return {};
  }
  return {
      .failure_key = ToLadderInputFailureKey(cell_place),
      .failure = ToEquationItemFailure(PressureError::kBadInput, volume_error[cell_place], cell_place),
  };
}

// Writes values[equation_index]: the volume error of the equation's cell (read at its cell place), the value that the
// blobs' input totals sum. The sum itself is the equations' run partials, ComputeRunPartialOfBlobAt.
FLUIDITY_CPU_AND_GPU inline void ApplyVolumeErrorValueAt(
    const EquationArrays& equations,
    const double* volume_error,
    std::uint32_t equation_index,
    double* values
) noexcept {
  values[equation_index] = volume_error[equations.cell_equations[equation_index].cell_index.value];
}

// Writes values[equation_index] = filled_volume x correction, the value that the blobs' means sum.
FLUIDITY_CPU_AND_GPU inline void ApplyWeightedCorrectionValueAt(
    const EquationArrays& equations,
    const double* corrections,
    std::uint32_t equation_index,
    double* values
) noexcept {
  values[equation_index] = equations.cell_equations[equation_index].filled_volume * corrections[equation_index];
}

// Replaces totals[blob] of a kSealed blob by its total per filled volume (the share, ComputeMeanOfBlob); another blob
// keeps its entry. The failure is at the blob's first cell, in pass kPassLadderInputTotals at the blob index.
FLUIDITY_CPU_AND_GPU inline OfferedFailure
ApplyShareOfBlobAt(const PressureBlob* blobs, std::uint32_t blob_index, double* totals) noexcept {
  const PressureBlob& blob = blobs[blob_index];
  if (blob.blob_class != BlobClass::kSealed) {
    return {};
  }
  const PieceValue share = ComputeMeanOfBlob(blob, totals[blob_index]);
  if (share.error != PressureError::kNone) {
    return {
        .failure_key = ToLadderInputTotalFailureKey(blob_index),
        .failure = ToEquationItemFailure(share.error, share.magnitude, blob.first_cell_index.value),
    };
  }
  totals[blob_index] = share.value;
  return {};
}

// Writes errors[equation_index]: the volume error of the equation's cell, less its share of the blob's input total when
// the blob is kSealed (`totals_per_volume` by blob, from ApplyShareOfBlobAt).
// clang-tidy: the volume errors by cell place and the shares by blob are two arrays of the call, named for what they
// hold.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline void ApplyInputErrorAt(
    const LadderStepArrays& arrays,
    const double* volume_error,
    const double* totals_per_volume,
    std::uint32_t equation_index,
    double* errors
) noexcept {
  const CellEquation& equation = arrays.equations.cell_equations[equation_index];
  const double volume_error_of_cell = volume_error[equation.cell_index.value];
  const bool is_sealed = arrays.blobs[equation.blob_index].blob_class == BlobClass::kSealed;
  errors[equation_index] = is_sealed
      ? ComputeErrorLessTotalShare(volume_error_of_cell, equation.filled_volume, totals_per_volume[equation.blob_index])
      : volume_error_of_cell;
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// Finds the coarse cell, in rung `rung` + 1, of cell `cell` of rung `rung`, or kNoCoarseCell. Requires: rung + 1 is
// below the rung count.
FLUIDITY_CPU_AND_GPU inline std::uint32_t
FindCoarseCellOfRungCell(const LadderStepArrays& arrays, std::uint32_t rung, std::uint32_t cell) noexcept {
  return arrays.coarse_cell_of_cell[arrays.rungs[rung + 1].first_member + cell];
}

// Says whether the Jacobi passes smooth cell `cell` of rung `rung`: its blob goes on to the rung above and, on rung 0,
// has more than kMaxDirectSolveCells equations (`first_of_equations_by_blob`, the first position of each blob in the
// equations listed by blob).
FLUIDITY_CPU_AND_GPU inline bool ComputeIsSmoothedAt(
    const LadderStepArrays& arrays,
    std::uint32_t rung_count,
    std::uint32_t rung,
    std::uint32_t cell,
    const std::uint32_t* first_of_equations_by_blob
) noexcept {
  if (rung + 1 >= rung_count || FindCoarseCellOfRungCell(arrays, rung, cell) == kNoCoarseCell) {
    return false;
  }
  if (rung > 0) {
    return true;
  }
  const std::uint32_t blob_index = arrays.equations.cell_equations[cell].blob_index;
  return first_of_equations_by_blob[blob_index + 1] - first_of_equations_by_blob[blob_index] > kMaxDirectSolveCells;
}

// Writes diagonals[cell] of cell `cell` of rung `rung`.
FLUIDITY_CPU_AND_GPU inline void
ApplyDiagonalAt(const LadderStepArrays& arrays, std::uint32_t rung, std::uint32_t cell, double* diagonals) noexcept {
  diagonals[cell] =
      rung == 0 ? ComputeRungZeroDiagonalOfEquation(arrays, cell) : ComputeDiagonalOfCell(arrays, rung, cell);
}

// Writes corrections[cell] of the pass down: the Jacobi correction when the cell is smoothed, else 0.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline void ApplyDownCorrectionAt(
    const LadderStepArrays& arrays,
    std::uint32_t rung_count,
    std::uint32_t rung,
    std::uint32_t cell,
    const std::uint32_t* first_of_equations_by_blob,
    const double* errors,
    const double* diagonals,
    double* corrections
) noexcept {
  const bool is_smoothed = ComputeIsSmoothedAt(arrays, rung_count, rung, cell, first_of_equations_by_blob);
  corrections[cell] = is_smoothed ? ComputeJacobiDownCorrection(errors[cell], diagonals[cell]) : 0.0;
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// Writes applied[cell]: the equations of rung `rung` applied to `corrections` at the cell.
FLUIDITY_CPU_AND_GPU inline void ApplyEquationsOfCorrectionsAt(
    const LadderStepArrays& arrays,
    std::uint32_t rung,
    std::uint32_t cell,
    const double* diagonals,
    const double* corrections,
    double* applied
) noexcept {
  applied[cell] = rung == 0 ? ComputeRungZeroEquationsOfEquation(arrays, cell, diagonals[cell], corrections)
                            : ComputeEquationsOfCell(arrays, rung, cell, diagonals[cell], corrections);
}

// Finds the entries of member_lists of coarse cell `coarse_cell` of rung `rung_above`: the members are grouped by
// coarse cell, so the group is found by two searches. Writes the first entry to *first_entry and returns the end entry.
// clang-tidy: a rung and a coarse cell of the rung; the names say which is which.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline std::uint32_t FindMembersOfCoarseCell(
    const LadderStepArrays& arrays,
    std::uint32_t rung_above,
    std::uint32_t coarse_cell,
    std::uint32_t* first_entry
) noexcept {
  const LadderRung& above = arrays.rungs[rung_above];
  const std::uint32_t* members = arrays.member_lists + above.first_member;
  const std::uint32_t* coarse_of_lower = arrays.coarse_cell_of_cell + above.first_member;
  std::uint32_t low = 0;
  std::uint32_t high = above.member_count;
  while (low < high) {
    const std::uint32_t middle = low + ((high - low) / 2);
    if (coarse_of_lower[members[middle]] < coarse_cell) {
      low = middle + 1;
    } else {
      high = middle;
    }
  }
  *first_entry = low;
  std::uint32_t end = low;
  while (end < above.member_count && coarse_of_lower[members[end]] == coarse_cell) {
    ++end;
  }
  return end;
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// Writes coarse_errors[coarse_cell] of the pass down: the remaining errors (error less the equations applied to the
// correction) of the members of the coarse cell, added in ascending member to a sum that starts at +0.0.
FLUIDITY_CPU_AND_GPU inline void ApplyCoarseErrorAt(
    const LadderStepArrays& arrays,
    std::uint32_t rung_above,
    std::uint32_t coarse_cell,
    const double* errors,
    const double* applied,
    double* coarse_errors
) noexcept {
  std::uint32_t first_entry = 0;
  const std::uint32_t end_entry = FindMembersOfCoarseCell(arrays, rung_above, coarse_cell, &first_entry);
  const std::uint32_t* members = arrays.member_lists + arrays.rungs[rung_above].first_member;
  double coarse_error = 0.0;
  for (std::uint32_t entry = first_entry; entry < end_entry; ++entry) {
    coarse_error += ComputeRemainingError(errors[members[entry]], applied[members[entry]]);
  }
  coarse_errors[coarse_cell] = coarse_error;
}

// Adds the correction of the coarse cell to cell `cell` of rung `rung` when it has one (the pass up, piecewise
// constant).
FLUIDITY_CPU_AND_GPU inline void ApplyCoarseCorrectionAt(
    const LadderStepArrays& arrays,
    std::uint32_t rung,
    std::uint32_t cell,
    const double* coarse_corrections,
    double* corrections
) noexcept {
  const std::uint32_t coarse_cell = FindCoarseCellOfRungCell(arrays, rung, cell);
  if (coarse_cell != kNoCoarseCell) {
    corrections[cell] += coarse_corrections[coarse_cell];
  }
}

// Writes corrections[cell] of the Jacobi pass up on a cell that is smoothed (the remaining error is of the corrections
// after the coarse correction, `applied`).
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline void ApplyUpCorrectionAt(
    const LadderStepArrays& arrays,
    std::uint32_t rung_count,
    std::uint32_t rung,
    std::uint32_t cell,
    const std::uint32_t* first_of_equations_by_blob,
    const double* errors,
    const double* diagonals,
    const double* applied,
    double* corrections
) noexcept {
  if (ComputeIsSmoothedAt(arrays, rung_count, rung, cell, first_of_equations_by_blob)) {
    corrections[cell] = ComputeJacobiUpCorrection(corrections[cell], errors[cell], applied[cell], diagonals[cell]);
  }
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// The part of the pass down at blob `blob_index` when it ends at `rung`: a direct solve with its factor, or the Jacobi
// pass down on each of its cells when it has no factor. The vectors are those of the rung. A blob of more than
// kMaxDirectSolveCells unknowns with a factor is a fault of FluidiTy (kInternalFault, magnitude the blob index, pass
// kPassLadderTerminalSolves at the blob index).
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline OfferedFailure ApplyTerminalBlobDownAt(
    const LadderStepArrays& arrays,
    std::uint32_t rung,
    std::uint32_t blob_index,
    const double* errors,
    const double* diagonals,
    double* corrections
) noexcept {
  const LadderBlobEnd& blob_end = arrays.blob_ends[blob_index];
  if (blob_end.terminal_rung != rung) {
    return {};
  }
  const std::uint32_t* cells = arrays.terminal_cells + blob_end.first_terminal_cell;
  if (blob_end.factor_offset == grid::kNoIndex) {
    for (std::uint32_t place = 0; place < blob_end.cell_count; ++place) {
      corrections[cells[place]] = ComputeJacobiDownCorrection(errors[cells[place]], diagonals[cells[place]]);
    }
    return {};
  }
  const std::uint32_t unknown_count =
      ComputeUnknownCountOfBlob(blob_end.cell_count, arrays.blobs[blob_index].blob_class);
  if (unknown_count > kMaxDirectSolveCells) {
    return {
        .failure_key = ToLadderTerminalSolveFailureKey(blob_index),
        .failure =
            PressureFailure{.error = PressureError::kInternalFault, .magnitude = static_cast<double>(blob_index)},
    };
  }
  const std::uint32_t first_unknown_place = blob_end.cell_count - unknown_count;
  for (std::uint32_t place = 0; place < first_unknown_place; ++place) {
    corrections[cells[place]] = 0.0;
  }
  // NOLINTNEXTLINE(modernize-avoid-c-arrays): a plain array, since GPU code cannot call std::array's member functions.
  double unknown_values[kMaxDirectSolveCells];
  for (std::uint32_t unknown = 0; unknown < unknown_count; ++unknown) {
    unknown_values[unknown] = errors[cells[first_unknown_place + unknown]];
  }
  ApplyCholeskySolveInPlace(arrays.direct_solve_factors + blob_end.factor_offset, unknown_count, unknown_values);
  for (std::uint32_t unknown = 0; unknown < unknown_count; ++unknown) {
    corrections[cells[first_unknown_place + unknown]] = unknown_values[unknown];
  }
  return {};
}

// The part of the pass up at blob `blob_index` when it ends at `rung` with no factor: the Jacobi pass up on each of its
// cells (`applied` is the equations applied to the corrections).
FLUIDITY_CPU_AND_GPU inline void ApplyTerminalBlobUpAt(
    const LadderStepArrays& arrays,
    std::uint32_t rung,
    std::uint32_t blob_index,
    const double* errors,
    const double* diagonals,
    const double* applied,
    double* corrections
) noexcept {
  const LadderBlobEnd& blob_end = arrays.blob_ends[blob_index];
  if (blob_end.terminal_rung != rung || blob_end.factor_offset != grid::kNoIndex) {
    return;
  }
  const std::uint32_t* cells = arrays.terminal_cells + blob_end.first_terminal_cell;
  for (std::uint32_t place = 0; place < blob_end.cell_count; ++place) {
    const std::uint32_t cell = cells[place];
    corrections[cell] = ComputeJacobiUpCorrection(corrections[cell], errors[cell], applied[cell], diagonals[cell]);
  }
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// Offers the failure of the correction of equation `equation_index` when it is not finite (pass kPassLadderResults).
FLUIDITY_CPU_AND_GPU inline OfferedFailure
CheckResultAt(const EquationArrays& equations, const double* corrections, std::uint32_t equation_index) noexcept {
  if (math::IsFinite(corrections[equation_index])) {
    return {};
  }
  const std::uint32_t cell_place = equations.cell_equations[equation_index].cell_index.value;
  return {
      .failure_key = ToLadderResultFailureKey(cell_place),
      .failure = ToEquationItemFailure(PressureError::kNotFinite, corrections[equation_index], cell_place),
  };
}

// Replaces totals[blob] of a kSealed blob by the volume-weighted mean of its corrections (ComputeMeanOfBlob); another
// blob keeps its entry. The failure is at the blob's first cell, in pass kPassLadderResultMeans at the blob index.
FLUIDITY_CPU_AND_GPU inline OfferedFailure
ApplyResultMeanOfBlobAt(const PressureBlob* blobs, std::uint32_t blob_index, double* totals) noexcept {
  const PressureBlob& blob = blobs[blob_index];
  if (blob.blob_class != BlobClass::kSealed) {
    return {};
  }
  const PieceValue mean = ComputeMeanOfBlob(blob, totals[blob_index]);
  if (mean.error != PressureError::kNone) {
    return {
        .failure_key = ToLadderResultMeanFailureKey(blob_index),
        .failure = ToEquationItemFailure(mean.error, mean.magnitude, blob.first_cell_index.value),
    };
  }
  totals[blob_index] = mean.value;
  return {};
}

// Subtracts the blob's mean from corrections[equation_index] when its blob is kSealed, then writes the result to
// pressure_change[cell place].
FLUIDITY_CPU_AND_GPU inline void ApplyResultAt(
    const LadderStepArrays& arrays,
    const double* means,
    std::uint32_t equation_index,
    double* corrections,
    double* pressure_change
) noexcept {
  const CellEquation& equation = arrays.equations.cell_equations[equation_index];
  if (arrays.blobs[equation.blob_index].blob_class == BlobClass::kSealed) {
    corrections[equation_index] = ComputeResultLessMean(corrections[equation_index], means[equation.blob_index]);
  }
  pressure_change[equation.cell_index.value] = corrections[equation_index];
}

}  // namespace fluidity::pressure
