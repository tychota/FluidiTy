// The per-cell, per-block and per-blob steps that build the rungs of the pressure ladder, shared by the CPU and the
// GPU.
//
// Purpose: give each coarse cell of a rung, each cell block of rung 1 and each blob that ends its ladder one function,
//   so the CPU loop (and later the GPU half) build the same rungs with the same sums and the same factors.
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
//
// Words:
//   rung            one of the coarser equation sets of the ladder; rung 0 is the cell equations
//   coarse cell     the cell of the next rung that a cell is merged into
//   member          a cell of the rung below that is merged into a coarse cell
//   merge size level the size level whose cells a rung merges into their big cell; 0 when the rung halves coordinates
//   terminal rung   the rung where a blob has at most kMaxDirectSolveCells cells and is solved directly
// Owns:    kMaxDirectSolveCells, kMaxLadderRungs, kNoCoarseCell, kNoMergeSizeLevel, kBlockCellPlaces, LadderRung,
//          LadderBlobEnd, kPassLadderScales, kPassLadderOwnWeights, kPassLadderConnectionWeights,
//          kPassLadderFactors, ToLadderScaleFailureKey, ToLadderOwnWeightFailureKey, ToLadderConnectionFailureKey,
//          ToLadderFactorFailureKey, ComputeMergedCellId, ComputeSizeLevelOfCell, LadderKey, ComputeIsKeyBefore,
//          LadderRungOneCall, LadderRungOneOutputs, ComputeKeyOfEquation, ComputeCoarseCountOfBlockAt,
//          ApplyCoarseCellsOfBlockAt, ComputeCoarseOwnWeightAt, ComputeCoarseConnectionWeightAt, ToConnectionKey,
//          ToLowEnd, ToHighEnd, ComputeUnknownCountOfBlob, CholeskyResult, ComputeCholeskyFactorInPlace
// Uses:    FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h), math::IsFinite, math::Sqrt (base/scalar_math.h), the id functions
//          of grid/grid_ids.h, GridTables, ToCellId (grid/grid_tables.h), CellEquation, BlobClass
//          (pressure/pressure_equation_types.h), PressureError (pressure/pressure_error.h), ToPressureFailureKey,
//          kFailureKeyPassLimit (pressure/pressure_status_record.h)
// Used by: the CPU half of BuildPressureLadder (pressure/pressure_ladder_cpu.cc) and its tests
// Read:    docs/method-paper/fluidity-method.typ <sec-pressure-solve>

#pragma once

#include <cstdint>

#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_status_record.h"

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
// half checks them: the scale of each connection by face place, then, rung by rung, the own weight of each coarse cell
// and the weight of each coarse connection (ascending in the ladder's arrays), and last the factor of each blob. The
// smallest key is the first failure of the CPU half within a rung, so a GPU half that offers keys reports the same
// failure.
inline constexpr std::uint32_t kPassLadderScales = 1;
inline constexpr std::uint32_t kPassLadderOwnWeights = 2;
inline constexpr std::uint32_t kPassLadderConnectionWeights = 3;
inline constexpr std::uint32_t kPassLadderFactors = 4;
static_assert(kPassLadderScales < kPassLadderOwnWeights, "the passes are in the order the CPU half checks them");
static_assert(kPassLadderOwnWeights < kPassLadderConnectionWeights, "the passes are in the CPU order");
static_assert(kPassLadderConnectionWeights < kPassLadderFactors, "the passes are in the CPU order");
static_assert(kPassLadderFactors < kFailureKeyPassLimit, "a pass number must fit the failure key");

// The failure key of the scale of the connection at face place `face_place` that is not finite or not in 0..1 (the
// failure carries the face piece).
FLUIDITY_CPU_AND_GPU constexpr std::uint64_t ToLadderScaleFailureKey(std::uint64_t face_place) noexcept {
  return ToPressureFailureKey(kPassLadderScales, face_place, 0, 1);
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

// Where one rung of the ladder (rung 1 and up) keeps its arrays inside the buffers' ladder arrays. The rung's cells are
// ladder_own_weights[first_cell, first_cell + cell_count); its connections are ladder_connection_weights and
// ladder_connection_ends[first_connection, first_connection + connection_count), ascending by end pair. The step from
// the rung below has lower_cell_count entries of ladder_coarse_cell_of_cell from first_member on, one per cell of the
// rung below, and member_count entries of ladder_member_lists from first_member on: the cells of the rung below that
// have a coarse cell, grouped by coarse cell in ascending coarse cell, each group in ascending cell. Rung 0 has its
// cell_count and connection_count and no other field.
struct LadderRung {
  std::uint32_t first_cell = 0;
  std::uint32_t cell_count = 0;
  std::uint32_t first_connection = 0;
  std::uint32_t connection_count = 0;
  std::uint32_t first_member = 0;
  std::uint32_t lower_cell_count = 0;
  std::uint32_t member_count = 0;
};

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

}  // namespace fluidity::pressure
