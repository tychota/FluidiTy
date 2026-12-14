#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <numeric>
#include <span>
#include <utility>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/base/stable_order.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/pressure/blob_group_totals.h"
#include "fluidity/pressure/failure_mapping.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_equations_steps.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_ladder.h"
#include "fluidity/pressure/pressure_ladder_steps.h"
#include "fluidity/pressure/pressure_ladder_sweeps.h"
#include "fluidity/pressure/solve_batches.h"
#include "fluidity/pressure/solve_pieces_steps.h"

#if defined(FLUIDITY_HAS_GPU)
#include "fluidity/base/run_on_call.h"
#include "fluidity/pressure/pressure_equations_gpu.h"
#include "fluidity/pressure/pressure_ladder_gpu.h"
#include "fluidity/pressure/pressure_status_record.h"
#endif

// Reading guide for someone who knows C++ but not fluid simulation (details: pressure/pressure_ladder.h).
//
// The ladder is a multigrid preconditioner: a stack of rungs, each a smaller copy of the pressure equations made by
// merging neighbouring cells of the rung below (rung 0 is the cell equations). One pass goes down the rungs smoothing
// the error (weighted Jacobi, a simple neighbour-averaging relaxation), then solves the small equations of each blob
// directly (Cholesky factorization, once a blob has at most kMaxDirectSolveCells cells), then goes back up spreading
// the corrections to the cells. The pass makes the conjugate gradient of pressure_solve_cpu.cc converge in few
// iterations. Pressures are in Pa, errors in m3/s, connection weights in m3/(Pa s). Order matters:
// cells and connections are numbered in fixed orders (rung 1 by block, blob and merged cell id; the rungs above by blob
// and merged cell id) and every sum adds in that order, so the result does not depend on the cut into batches or on
// the processor.

namespace fluidity::pressure {
namespace {

// For this file only: whether a processor can run in this build: the CPU always, the GPU only when GPU code is compiled
// in. Buffers on the GPU exist only where the GPU could build them, so this is a guard, not a probe.
constexpr bool kIsGpuCodeCompiled =
#if defined(FLUIDITY_HAS_GPU)
    true;
#else
    false;
#endif

constexpr bool ComputeCanRunOn(RunOn run_on) {
  return run_on == RunOn::kCpu || kIsGpuCodeCompiled;
}

// For this file only: a failure of a kind without a place, with the number that caused it as magnitude.
std::unexpected<PressureFailure> BuildFailure(PressureError error, double magnitude = 0) {
  return std::unexpected(PressureFailure{.error = error, .magnitude = magnitude});
}

// For this file only: the failure of a ladder array that holds fewer items than the rungs need. magnitude is the bytes
// needed and limit the bytes the array holds.
std::unexpected<PressureFailure>
BuildNoRoomFailure(std::uint64_t items_needed, std::uint64_t items_held, std::uint64_t bytes_each) {
  return std::unexpected(
      PressureFailure{
          .error = PressureError::kOutOfMemory,
          .magnitude = static_cast<double>(items_needed * bytes_each),
          .limit = static_cast<double>(items_held * bytes_each),
      }
  );
}

// For this file only: the failure of a stable order or a prefix sum. No input of the module's own sizes causes one.
std::unexpected<PressureFailure> BuildBufferFailure(BufferError error) {
  return std::unexpected(ToPressureFailure(error, 0));
}

// For this file only: whether `equations` is the build its buffers hold now: a build number that is not 0 and that the
// buffers' record still shows.
bool ComputeAreEquationsCurrent(const PressureEquations& equations) {
  const EquationArrays* record = equations.arrays;
  return record != nullptr && record->build_number_in_buffers != nullptr && equations.build_number != 0
      && *record->build_number_in_buffers == equations.build_number;
}

// For this file only: the weight of one connection in the ladder: flow_per_pressure times its scale, m3/(Pa s).
double ComputeConnectionWeight(const CellConnection& connection, const double* connection_scale) {
  if (connection_scale == nullptr) {
    return connection.flow_per_pressure;
  }
  return connection.flow_per_pressure * connection_scale[connection.face_piece_index.value];
}

// For this file only: whether the blocking-material face `face` has both ends solved, so it adds a pair weight to rung
// 0; a face with one solved end adds to the own weight of that end instead.
bool ComputeIsMaterialFacePair(const EquationArrays& record, std::uint32_t face) {
  return record.material_face_end_low[face] != kNoEquation && record.material_face_end_high[face] != kNoEquation;
}

// For this file only: how many pairs the blocking-material faces add to rung 0 beyond the connections: one for each
// piece that has a face with two solved ends and no connection (the faces of one piece are adjacent in the list, so
// they share the pair). A face on a piece that is a connection adds to that connection's weight and makes no pair.
std::uint32_t CountMaterialOnlyPairs(const EquationArrays& record) {
  std::uint32_t pair_count = 0;
  std::uint32_t last_piece = grid::kNoIndex;
  for (std::uint32_t face = 0; face < record.material_face_count; ++face) {
    const std::uint32_t piece = record.material_faces[face].face_piece_index.value;
    if (!ComputeIsMaterialFacePair(record, face) || piece == last_piece) {
      continue;
    }
    if (FindConnectionAt(record.connections, record.connection_count, piece) == nullptr) {
      ++pair_count;
      last_piece = piece;
    }
  }
  return pair_count;
}

// For this file only: everything one build reads and writes, so the stages take one argument.
struct LadderBuild {
  const PressureEquations* equations = nullptr;
  PressureArrays* arrays = nullptr;
  OrderBuffers* order_buffers = nullptr;
  const double* connection_scale = nullptr;  // By face place, or null for 1.
  std::uint32_t equation_count = 0;
  std::uint32_t connection_count = 0;
  // The pairs of rung 0 that blocking-material faces with two solved ends add beyond the connections, on pieces that
  // are no connection (CountMaterialOnlyPairs). Rung 0 lists connection_count connections, then these.
  std::uint32_t material_pair_count = 0;
  std::uint32_t blob_count = 0;
  std::uint32_t block_count = 0;
  // The weights of the pairs of rung 0 (the connections, then the material-only pairs), in the tail of
  // ladder_connection_weights: the tail is free while rung 1 is built, since rung 1 has at most one connection for each
  // pair of rung 0. A connection's weight includes g of the faces on its piece.
  double* weights_zero = nullptr;
  // The ends of the material-only pairs of rung 0 as ToConnectionKey(equation, equation), in the tail of
  // ladder_connection_ends (free while rung 1 is built, as the weights are): entry j is pair connection_count + j.
  std::uint64_t* material_pair_ends_zero = nullptr;
  // The own weight of each equation on rung 0 (squeeze allowance and the air ends' weights), in group_totals.
  double* anchors_zero = nullptr;
  // The blob of each cell of the rung just built, and the room for the blob of each cell of the next one. Swapped after
  // each rung.
  Buffer<std::uint32_t>* blob_of_cell = nullptr;
  Buffer<std::uint32_t>* blob_of_next_cell = nullptr;
  std::uint32_t next_first_cell = 0;
  std::uint32_t next_first_connection = 0;
  std::uint32_t next_first_member = 0;
  std::uint32_t terminal_cell_count = 0;
  // The solve batches of buffers in the batched layout, or null in one piece. The CPU form then runs the stages that
  // visit the equations and connections of rung 0 in sweeps over the batches (BuildRungsInBatches).
  SolveBatches* batches = nullptr;
};

// For this file only: the kNotFinite failure of a coarse cell or connection, placed at the first cell of its blob. The
// place of its failure key (ToLadderOwnWeightFailureKey, ToLadderConnectionFailureKey) is the ladder index of the cell
// or of the connection; the first cell of the blob is derived from that index, so a failure keyed lower names the blob
// that comes first. `value` is the sum that is not finite.
std::unexpected<PressureFailure>
BuildNotFiniteFailure(const LadderBuild& build, std::uint32_t blob_index, double value) {
  return std::unexpected(
      PressureFailure{
          .error = PressureError::kNotFinite,
          .cell_index = build.equations->blobs[blob_index].first_cell_index,
          .magnitude = value,
      }
  );
}

// For this file only: build stage 1. Checks that the equations are the buffers' current build, that the buffers are on
// the CPU, that the scale fits the grid and that the buffers' arrays hold every cell and face place of the grid.
std::expected<void, PressureFailure> CheckInputs(
    const PressureEquations& equations,
    const grid::FaceValues<double>* connection_scale,
    const PressureBuffers& buffers
) {
  const PressureArrays& arrays = ToPressureArrays(buffers);
  if (equations.arrays != &arrays.equation_arrays || !ComputeAreEquationsCurrent(equations)) {
    return BuildFailure(PressureError::kWrongStageOrder, static_cast<double>(equations.build_number));
  }
  const RunOn run_on = buffers.run_on();
  if (!ComputeCanRunOn(run_on)) {
    return BuildFailure(PressureError::kRunOnCallFailed);
  }
  const std::uint32_t block_count = arrays.equation_arrays.cell_block_count;
  if (connection_scale != nullptr) {
    const bool is_bound = connection_scale->grid_version().value == equations.grid_version.value
        && connection_scale->block_count() == block_count;
    if (!is_bound) {
      return BuildFailure(PressureError::kWrongGridVersion);
    }
    if (connection_scale->run_on() != run_on) {
      return BuildFailure(PressureError::kRunOnCallFailed);
    }
  }
  const std::size_t cell_place_count = std::size_t{block_count} * grid::kCellPlacesPerBlock;
  const std::size_t face_place_count = std::size_t{block_count} * grid::kFacePlacesPerBlock;
  const bool is_cell_room_enough = arrays.air_pocket_keys.size() >= cell_place_count
      && arrays.air_pocket_order.size() >= cell_place_count && arrays.blob_labels.size() >= cell_place_count
      && arrays.equation_blob_destinations.size() >= cell_place_count
      && arrays.equation_blob_order.size() >= cell_place_count
      && arrays.curvature_cell_destinations.size() >= cell_place_count
      && arrays.curvature_cell_order.size() >= cell_place_count
      && arrays.first_partial_of_group.size() >= cell_place_count + 1 && arrays.group_totals.size() >= cell_place_count
      && arrays.block_partials.size() >= cell_place_count && arrays.ladder_blob_ends.size() >= cell_place_count
      && arrays.ladder_terminal_cells.size() >= cell_place_count;
  const bool is_face_room_enough = arrays.connection_pairs.size() >= face_place_count
      && arrays.connection_flags.size() >= face_place_count
      && arrays.crossed_piece_destinations.size() >= face_place_count
      && arrays.crossed_piece_order.size() >= face_place_count;
  // In the batched layout the order buffers hold the larger of max_loaded_blocks * 240 and max_cells items, so they may
  // hold fewer than the face places of the grid: the CPU form then sorts the coarse connections in place (see
  // ApplyOrderOfKeysInPlace), and the sorts that remain count cells.
  const bool is_batched = FindSolveBatches(buffers) != nullptr;
  const bool is_order_room_enough = arrays.order_buffers.has_value()
      && arrays.order_buffers->max_count()
          >= (is_batched ? cell_place_count : std::max(cell_place_count, face_place_count));
  // The GPU half also lists the connections of each rung by their high end and compacts with prefix sums in scratch.
  const bool is_gpu_room_enough = run_on == RunOn::kCpu
      || (arrays.connection_offsets.size() >= cell_place_count + 1
          && arrays.ladder_high_end_lists.size() >= arrays.ladder_connection_weights.size()
          && arrays.ladder_high_end_starts.size() >= arrays.ladder_own_weights.size() + kMaxLadderRungs
          && arrays.ladder_rung_table.size() >= kMaxLadderRungs && arrays.ladder_launch_state.size() >= 1);
  if (!is_cell_room_enough || !is_face_room_enough || !is_order_room_enough || !is_gpu_room_enough) {
    return BuildFailure(PressureError::kBadInput);
  }
  // The scratch of the prefix sums holds one word for each face place or each blocking-material face, whichever is
  // more, and one word more for the sum. A short one is a room that is out, like the arrays below.
  const std::size_t material_face_count = arrays.equation_arrays.material_face_count;
  const std::size_t scan_words_needed = std::max(face_place_count, material_face_count) + 1;
  if (run_on == RunOn::kGpu && arrays.ladder_scan.size() < scan_words_needed) {
    return BuildNoRoomFailure(scan_words_needed, arrays.ladder_scan.size(), sizeof(std::uint32_t));
  }
  const std::size_t ladder_connection_room = arrays.ladder_connection_weights.size();
  // On the GPU the material-only pairs are counted by a launch (BuildMaterialPairsOnGpu), which checks the room again.
  const std::uint64_t material_pair_count =
      run_on == RunOn::kCpu ? CountMaterialOnlyPairs(arrays.equation_arrays) : std::uint64_t{0};
  const std::uint64_t pair_count = std::uint64_t{equations.connection_count} + material_pair_count;
  if (ladder_connection_room < 2 * pair_count || arrays.ladder_connection_ends.size() < ladder_connection_room) {
    return BuildNoRoomFailure(2 * pair_count, ladder_connection_room, sizeof(double));
  }
  return {};
}

// For this file only: build stage 2. Checks that each connection's scale is finite and from 0 to 1, the first such
// failure by face place.
std::expected<void, PressureFailure> CheckScales(const LadderBuild& build) {
  if (build.connection_scale == nullptr) {
    return {};
  }
  const CellConnection* connections = build.arrays->connections.data();
  for (std::uint32_t connection_index = 0; connection_index < build.connection_count; ++connection_index) {
    const CellConnection& connection = connections[connection_index];
    const double scale = build.connection_scale[connection.face_piece_index.value];
    const bool is_scale_valid = scale >= 0.0 && scale <= 1.0;
    if (!is_scale_valid) {
      return std::unexpected(
          PressureFailure{
              .error = PressureError::kBadInput,
              .face_piece_index = connection.face_piece_index,
              .magnitude = scale,
          }
      );
    }
  }
  return {};
}

// For this file only: adds g of every blocking-material face to the diagonal (by equation index) of each solved end, in
// input order. Rung 0's diagonal holds the material's weight whether the face has one solved end or two.
void ApplyMaterialFaceDiagonals(const EquationArrays& record, double* diagonals) {
  for (std::uint32_t face = 0; face < record.material_face_count; ++face) {
    const double weight = record.material_face_coefficients[face].flow_per_pressure;
    if (record.material_face_end_low[face] != kNoEquation) {
      diagonals[record.material_face_end_low[face]] += weight;
    }
    if (record.material_face_end_high[face] != kNoEquation) {
      diagonals[record.material_face_end_high[face]] += weight;
    }
  }
}

// For this file only: build stage 3b. Adds the blocking-material faces to the weights of rung 0, unscaled: g of a face
// with one solved end goes to that end's own weight; g of a face with two solved ends goes to the pair weight of its
// piece, the connection's weight when the piece is a connection, else a pair after the connections (the faces of one
// piece are adjacent and share it).
void ApplyMaterialFacesToRungZero(const LadderBuild& build) {
  const EquationArrays& record = build.arrays->equation_arrays;
  std::uint32_t pair_count = 0;
  std::uint32_t last_pair_piece = grid::kNoIndex;
  for (std::uint32_t face = 0; face < record.material_face_count; ++face) {
    const std::uint32_t low = record.material_face_end_low[face];
    const std::uint32_t high = record.material_face_end_high[face];
    const double weight = record.material_face_coefficients[face].flow_per_pressure;
    if (!ComputeIsMaterialFacePair(record, face)) {
      build.anchors_zero[low == kNoEquation ? high : low] += weight;
      continue;
    }
    const std::uint32_t piece = record.material_faces[face].face_piece_index.value;
    const CellConnection* connection = FindConnectionAt(record.connections, record.connection_count, piece);
    if (connection != nullptr) {
      build.weights_zero[connection - record.connections] += weight;
    } else if (piece == last_pair_piece) {
      build.weights_zero[build.connection_count + pair_count - 1] += weight;
    } else {
      build.weights_zero[build.connection_count + pair_count] = weight;
      build.material_pair_ends_zero[pair_count] = ToConnectionKey(std::min(low, high), std::max(low, high));
      last_pair_piece = piece;
      ++pair_count;
    }
  }
}

// For this file only: build stage 3. Writes the weights of the pairs of rung 0 (the connections' weights) and the own
// weight of each equation (its squeeze allowance and the weights of its connections to air ends, in ascending face
// piece), then adds the blocking-material faces.
void ApplyRungZeroWeights(const LadderBuild& build) {
  const PressureArrays& arrays = *build.arrays;
  const CellEquation* cell_equations = arrays.cell_equations.data();
  const CellConnection* connections = arrays.connections.data();
  for (std::uint32_t equation_index = 0; equation_index < build.equation_count; ++equation_index) {
    build.anchors_zero[equation_index] = cell_equations[equation_index].squeeze_allowance;
  }
  for (std::uint32_t connection_index = 0; connection_index < build.connection_count; ++connection_index) {
    const CellConnection& connection = connections[connection_index];
    const double weight = ComputeConnectionWeight(connection, build.connection_scale);
    build.weights_zero[connection_index] = weight;
    if (connection.equation_low == kNoEquation && connection.equation_high != kNoEquation) {
      build.anchors_zero[connection.equation_high] += weight;
    } else if (connection.equation_high == kNoEquation && connection.equation_low != kNoEquation) {
      build.anchors_zero[connection.equation_low] += weight;
    }
  }
  ApplyMaterialFacesToRungZero(build);
}

// For this file only: build stage 4. Checks that each equation of a blob above kMaxDirectSolveCells equations, whose
// cells the Jacobi passes smooth, has a diagonal above 0 on rung 0: its squeeze allowance plus the weights of all its
// connections, added in ascending connection as ApplyDiagonalsOfRung adds them, and g of its blocking-material faces
// (ApplyMaterialFaceDiagonals). A scale that zeroes every weight of such a
// cell would make the pass divide by 0. The first failure by equation is the one with the smallest key.
// block_partials holds the diagonals meanwhile. `counts_of_blobs` holds the equations of each blob.
std::expected<void, PressureFailure>
CheckSmoothedDiagonals(const LadderBuild& build, const std::uint32_t* counts_of_blobs) {
  PressureArrays& arrays = *build.arrays;
  const CellEquation* cell_equations = arrays.cell_equations.data();
  const CellConnection* connections = arrays.connections.data();
  double* diagonals = arrays.block_partials.data();
  for (std::uint32_t equation_index = 0; equation_index < build.equation_count; ++equation_index) {
    diagonals[equation_index] = cell_equations[equation_index].squeeze_allowance;
  }
  for (std::uint32_t connection_index = 0; connection_index < build.connection_count; ++connection_index) {
    const CellConnection& connection = connections[connection_index];
    const double weight = ComputeConnectionWeight(connection, build.connection_scale);
    if (connection.equation_low != kNoEquation) {
      diagonals[connection.equation_low] += weight;
    }
    if (connection.equation_high != kNoEquation) {
      diagonals[connection.equation_high] += weight;
    }
  }
  ApplyMaterialFaceDiagonals(build.arrays->equation_arrays, diagonals);
  for (std::uint32_t equation_index = 0; equation_index < build.equation_count; ++equation_index) {
    const bool is_smoothed = counts_of_blobs[cell_equations[equation_index].blob_index] > kMaxDirectSolveCells;
    if (is_smoothed && !(diagonals[equation_index] > 0.0)) {
      return std::unexpected(
          PressureFailure{
              .error = PressureError::kBadInput,
              .cell_index = cell_equations[equation_index].cell_index,
              .magnitude = diagonals[equation_index],
          }
      );
    }
  }
  return {};
}

// For this file only: counts the cells of each blob among `cell_count` cells whose blob is in `blob_of_cell`, into
// first_partial_of_group (one entry for each blob).
void ApplyCellCountsOfBlobs(
    const LadderBuild& build,
    const std::uint32_t* blob_of_cell,
    std::uint32_t cell_count,
    std::uint32_t* counts_of_blobs
) {
  for (std::uint32_t blob_index = 0; blob_index < build.blob_count; ++blob_index) {
    counts_of_blobs[blob_index] = 0;
  }
  for (std::uint32_t cell = 0; cell < cell_count; ++cell) {
    ++counts_of_blobs[blob_of_cell[cell]];
  }
}

// For this file only: the largest size level among the cells of the equations from `first_equation` to `end_equation`
// whose blob has more than kMaxDirectSolveCells equations (the blobs that merge), or `merge_size_level` when there is
// none. Those cells' size level is the one whose cells merge on rung 1.
// clang-tidy: an equation range and a size level; the names say which is which.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
int FindMergeSizeLevelOfEquations(
    const LadderBuild& build,
    std::uint32_t first_equation,
    std::uint32_t end_equation,
    int merge_size_level
) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  const PressureArrays& arrays = *build.arrays;
  const std::uint32_t* counts_of_blobs = arrays.first_partial_of_group.data();
  const CellEquation* cell_equations = arrays.cell_equations.data();
  for (std::uint32_t equation_index = first_equation; equation_index < end_equation; ++equation_index) {
    const CellEquation& cell_equation = cell_equations[equation_index];
    if (counts_of_blobs[cell_equation.blob_index] > kMaxDirectSolveCells) {
      const grid::CellId cell = grid::ToCellId(arrays.equation_arrays.tables, cell_equation.cell_index);
      merge_size_level = std::max(merge_size_level, ComputeSizeLevelOfCell(cell));
    }
  }
  return merge_size_level;
}

// For this file only: what the per-block steps of rung 1 read, for the size level whose cells merge.
LadderRungOneCall BuildRungOneCall(const LadderBuild& build, int merge_size_level) {
  const PressureArrays& arrays = *build.arrays;
  return {
      .tables = arrays.equation_arrays.tables,
      .cell_equations = arrays.cell_equations.data(),
      .first_equation_of_block = arrays.first_equation_of_block.data(),
      .block_count = build.block_count,
      .equation_count = build.equation_count,
      .blob_cell_count = arrays.first_partial_of_group.data(),
      .merge_size_level = merge_size_level,
  };
}

// For this file only: the coarse cells that each block from `first_block` to `end_block` makes on rung 1, one count for
// each block, in connection_flags (the counts are per block, so a cut of the blocks into ranges does not change them).
// clang-tidy: a block range; the names say which is which.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
void ApplyCoarseCountsOfBlocks(
    const LadderBuild& build,
    const LadderRungOneCall& call,
    std::uint32_t first_block,
    std::uint32_t end_block
) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  std::uint32_t* counts_of_blocks = build.arrays->connection_flags.data();
  for (std::uint32_t block = first_block; block < end_block; ++block) {
    counts_of_blocks[block] = ComputeCoarseCountOfBlockAt(call, block);
  }
}

// For this file only: the first coarse cell of each block of rung 1, from the counts of the blocks: an exclusive prefix
// sum over the blocks, left in crossed_piece_destinations, one entry for each block and one more for the total.
// Returns the cell count of rung 1. This is what makes rung 1 independent of any cut of the grid: a coarse cell is
// numbered by the coarse cells of the blocks before its block plus those before it in its block, never from 0 in a
// batch.
std::expected<std::uint32_t, PressureFailure> NumberBlocksOfRungOne(const LadderBuild& build) {
  PressureArrays& arrays = *build.arrays;
  const std::expected<void, BufferError> summed = ComputeExclusivePrefixSum(
      arrays.connection_flags,
      build.block_count,
      arrays.crossed_piece_destinations,
      *build.order_buffers
  );
  if (!summed.has_value()) {
    return BuildBufferFailure(summed.error());
  }
  const std::uint32_t cell_count = arrays.crossed_piece_destinations.data()[build.block_count];
  if (cell_count > arrays.ladder_own_weights.size()) {
    return BuildNoRoomFailure(cell_count, arrays.ladder_own_weights.size(), sizeof(double));
  }
  return cell_count;
}

// For this file only: numbers the coarse cells of each block from `first_block` to `end_block` of rung 1, from the
// first coarse cell of the block: writes the coarse cell of each equation, the merged cell id and the blob of each
// coarse cell.
// clang-tidy: a block range; the names say which is which.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
void ApplyCoarseCellsOfBlocks(
    const LadderBuild& build,
    const LadderRungOneCall& call,
    std::uint32_t first_block,
    std::uint32_t end_block
) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  PressureArrays& arrays = *build.arrays;
  const std::uint32_t* first_coarse_cell_of_block = arrays.crossed_piece_destinations.data();
  const LadderRungOneOutputs outputs = {
      .coarse_cell_of_equation = arrays.ladder_coarse_cell_of_cell.data(),
      .coarse_ids = arrays.air_pocket_order.data(),
      .coarse_blobs = arrays.blob_labels.data(),
  };
  for (std::uint32_t block = first_block; block < end_block; ++block) {
    ApplyCoarseCellsOfBlockAt(call, block, first_coarse_cell_of_block[block], outputs);
  }
}

// For this file only: the record of rung 1 once its `cell_count` cells are numbered, and the blob arrays of the rung
// just built.
void FinishRungOneCells(LadderBuild& build, std::uint32_t cell_count) {
  PressureArrays& arrays = *build.arrays;
  build.blob_of_cell = &arrays.blob_labels;
  build.blob_of_next_cell = &arrays.equation_blob_destinations;
  arrays.built_ladder.rungs[1] = {
      .first_cell = 0,
      .cell_count = cell_count,
      .first_connection = 0,
      .connection_count = 0,
      .first_member = 0,
      .lower_cell_count = build.equation_count,
      .member_count = build.equation_count,
  };
  build.next_first_member = build.equation_count;
}

// For this file only: build stage 5. Numbers the coarse cells of rung 1 per cell block (the steps of rung 1), through
// per-block counts and an exclusive prefix sum. Writes the coarse cell of each equation, the merged cell id and the
// blob of each coarse cell, and the cell count of rung 1.
std::expected<void, PressureFailure> BuildRungOneCells(LadderBuild& build) {
  const int merge_size_level = FindMergeSizeLevelOfEquations(build, 0, build.equation_count, kNoMergeSizeLevel);
  const LadderRungOneCall call = BuildRungOneCall(build, merge_size_level);
  ApplyCoarseCountsOfBlocks(build, call, 0, build.block_count);
  const std::expected<std::uint32_t, PressureFailure> cell_count = NumberBlocksOfRungOne(build);
  if (!cell_count.has_value()) {
    return std::unexpected(cell_count.error());
  }
  ApplyCoarseCellsOfBlocks(build, call, 0, build.block_count);
  FinishRungOneCells(build, *cell_count);
  return {};
}

// For this file only: build stage 9. Numbers the coarse cells of rung `rung` (2 and up) from the cells of the rung
// below, by two stable orders, merged cell id then blob, and gives each continuing cell its coarse cell. Returns false,
// and writes nothing, when no cell continues: every blob of the rung below has ended.
std::expected<bool, PressureFailure> BuildNextRungCells(LadderBuild& build, std::uint32_t rung) {
  PressureArrays& arrays = *build.arrays;
  BuiltLadder& ladder = arrays.built_ladder;
  const std::uint32_t lower_cell_count = ladder.rungs[rung - 1].cell_count;
  const std::uint32_t* blob_of_lower = build.blob_of_cell->data();
  const LadderBlobEnd* blob_ends = arrays.ladder_blob_ends.data();
  std::uint32_t* continuing_cells = arrays.equation_blob_order.data();
  std::uint32_t member_count = 0;
  for (std::uint32_t cell = 0; cell < lower_cell_count; ++cell) {
    if (blob_ends[blob_of_lower[cell]].terminal_rung == 0) {
      continuing_cells[member_count] = cell;
      ++member_count;
    }
  }
  if (member_count == 0) {
    return false;
  }
  const std::uint32_t first_member = build.next_first_member;
  if (std::uint64_t{first_member} + lower_cell_count > arrays.ladder_coarse_cell_of_cell.size()) {
    return BuildNoRoomFailure(
        std::uint64_t{first_member} + lower_cell_count,
        arrays.ladder_coarse_cell_of_cell.size(),
        sizeof(std::uint32_t)
    );
  }
  std::uint64_t* ids = arrays.air_pocket_order.data();
  int merge_size_level = 0;
  for (std::uint32_t member = 0; member < member_count; ++member) {
    merge_size_level =
        std::max(merge_size_level, ComputeSizeLevelOfCell(grid::CellId{.value = ids[continuing_cells[member]]}));
  }
  std::uint64_t* merged_ids = arrays.connection_pairs.data();
  std::uint64_t* blob_keys = arrays.air_pocket_keys.data();
  for (std::uint32_t member = 0; member < member_count; ++member) {
    const grid::CellId cell = {.value = ids[continuing_cells[member]]};
    merged_ids[member] = ComputeMergedCellId(cell, merge_size_level).value;
    blob_keys[member] = blob_of_lower[continuing_cells[member]];
  }
  const std::expected<void, BufferError> first_ordered = BuildStableOrder(
      arrays.connection_pairs,
      member_count,
      nullptr,
      arrays.curvature_cell_destinations,
      *build.order_buffers
  );
  if (!first_ordered.has_value()) {
    return BuildBufferFailure(first_ordered.error());
  }
  const std::expected<void, BufferError> second_ordered = BuildStableOrder(
      arrays.air_pocket_keys,
      member_count,
      &arrays.curvature_cell_destinations,
      arrays.curvature_cell_order,
      *build.order_buffers
  );
  if (!second_ordered.has_value()) {
    return BuildBufferFailure(second_ordered.error());
  }
  std::uint32_t* coarse_of_lower = arrays.ladder_coarse_cell_of_cell.data() + first_member;
  for (std::uint32_t cell = 0; cell < lower_cell_count; ++cell) {
    coarse_of_lower[cell] = kNoCoarseCell;
  }
  const std::uint32_t* sorted_members = arrays.curvature_cell_order.data();
  std::uint32_t* blob_of_next = build.blob_of_next_cell->data();
  std::uint32_t cell_count = 0;
  for (std::uint32_t place = 0; place < member_count; ++place) {
    const std::uint32_t member = sorted_members[place];
    const bool is_first_of_cell = place == 0 || merged_ids[member] != merged_ids[sorted_members[place - 1]]
        || blob_keys[member] != blob_keys[sorted_members[place - 1]];
    if (is_first_of_cell) {
      ids[cell_count] = merged_ids[member];
      blob_of_next[cell_count] = static_cast<std::uint32_t>(blob_keys[member]);
      ++cell_count;
    }
    coarse_of_lower[continuing_cells[member]] = cell_count - 1;
  }
  if (std::uint64_t{build.next_first_cell} + cell_count > arrays.ladder_own_weights.size()) {
    return BuildNoRoomFailure(
        std::uint64_t{build.next_first_cell} + cell_count,
        arrays.ladder_own_weights.size(),
        sizeof(double)
    );
  }
  ladder.rungs[rung] = {
      .first_cell = build.next_first_cell,
      .cell_count = cell_count,
      .first_connection = build.next_first_connection,
      .connection_count = 0,
      .first_member = first_member,
      .lower_cell_count = lower_cell_count,
      .member_count = member_count,
  };
  std::swap(build.blob_of_cell, build.blob_of_next_cell);
  return true;
}

// For this file only: build stage 6. Lists the members of each coarse cell of rung `rung`, grouped by coarse cell, each
// group in ascending cell of the rung below, and writes the own weight of each coarse cell as the sum of its members'.
std::expected<void, PressureFailure> ApplyMembersAndOwnWeights(LadderBuild& build, std::uint32_t rung) {
  PressureArrays& arrays = *build.arrays;
  const BuiltLadder& ladder = arrays.built_ladder;
  const LadderRung& this_rung = ladder.rungs[rung];
  const std::uint32_t* coarse_of_lower = arrays.ladder_coarse_cell_of_cell.data() + this_rung.first_member;
  // The member counts of each coarse cell, turned in place into the place of the next member to write; the starts of
  // each group are kept in crossed_piece_destinations.
  std::uint32_t* next_places = arrays.first_partial_of_group.data();
  std::uint32_t* group_starts = arrays.crossed_piece_destinations.data();
  for (std::uint32_t cell = 0; cell <= this_rung.cell_count; ++cell) {
    next_places[cell] = 0;
  }
  for (std::uint32_t lower_cell = 0; lower_cell < this_rung.lower_cell_count; ++lower_cell) {
    if (coarse_of_lower[lower_cell] != kNoCoarseCell) {
      ++next_places[coarse_of_lower[lower_cell]];
    }
  }
  std::uint32_t running_start = 0;
  for (std::uint32_t cell = 0; cell < this_rung.cell_count; ++cell) {
    group_starts[cell] = running_start;
    running_start += next_places[cell];
    next_places[cell] = group_starts[cell];
  }
  group_starts[this_rung.cell_count] = running_start;
  std::uint32_t* member_list = arrays.ladder_member_lists.data() + this_rung.first_member;
  for (std::uint32_t lower_cell = 0; lower_cell < this_rung.lower_cell_count; ++lower_cell) {
    const std::uint32_t coarse_cell = coarse_of_lower[lower_cell];
    if (coarse_cell != kNoCoarseCell) {
      member_list[next_places[coarse_cell]] = lower_cell;
      ++next_places[coarse_cell];
    }
  }
  const double* own_weights_below =
      rung == 1 ? build.anchors_zero : arrays.ladder_own_weights.data() + ladder.rungs[rung - 1].first_cell;
  double* own_weights = arrays.ladder_own_weights.data() + this_rung.first_cell;
  for (std::uint32_t cell = 0; cell < this_rung.cell_count; ++cell) {
    const double own_weight =
        ComputeCoarseOwnWeightAt(member_list, group_starts[cell], group_starts[cell + 1], own_weights_below);
    if (!math::IsFinite(own_weight)) {
      return BuildNotFiniteFailure(build, build.blob_of_cell->data()[cell], own_weight);
    }
    own_weights[cell] = own_weight;
  }
  build.next_first_cell = this_rung.first_cell + this_rung.cell_count;
  build.next_first_member = this_rung.first_member + this_rung.lower_cell_count;
  return {};
}

// For this file only: the number of connections of the rung below `rung`: on rung 0, the connections then the pairs
// that blocking-material faces add beyond them.
std::uint32_t CountLowerConnections(const LadderBuild& build, std::uint32_t rung) {
  if (rung == 1) {
    return build.connection_count + build.material_pair_count;
  }
  return build.arrays->built_ladder.rungs[rung - 1].connection_count;
}

// For this file only: build stage 7a. Looks at the connections of the rung below `rung` from `first_place` to
// `end_place` (ascending places) and, for each that joins two different coarse cells, appends its key (the two coarse
// cells) and its place to the lists of the kept connections, from `kept_count`, which it advances. A connection inside
// one coarse cell, to an air end or in a blob that ended at the rung below is not kept.
// clang-tidy: a rung and a place range; the names say which is which.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
void CollectKeptConnections(
    const LadderBuild& build,
    std::uint32_t rung,
    std::uint32_t first_place,
    std::uint32_t end_place,
    std::uint32_t& kept_count
) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  PressureArrays& arrays = *build.arrays;
  const BuiltLadder& ladder = arrays.built_ladder;
  const std::uint32_t* coarse_of_lower = arrays.ladder_coarse_cell_of_cell.data() + ladder.rungs[rung].first_member;
  const bool is_lower_rung_zero = rung == 1;
  const std::uint32_t lower_first_connection = is_lower_rung_zero ? 0 : ladder.rungs[rung - 1].first_connection;
  const CellConnection* connections = arrays.connections.data();
  const std::uint64_t* lower_ends = arrays.ladder_connection_ends.data() + lower_first_connection;
  std::uint64_t* connection_keys = arrays.connection_pairs.data();
  std::uint32_t* kept_places = arrays.connection_flags.data();
  for (std::uint32_t place = first_place; place < end_place; ++place) {
    std::uint32_t low_cell = 0;
    std::uint32_t high_cell = 0;
    if (is_lower_rung_zero && place < build.connection_count) {
      low_cell = connections[place].equation_low;
      high_cell = connections[place].equation_high;
      if (low_cell == kNoEquation || high_cell == kNoEquation) {
        continue;
      }
    } else if (is_lower_rung_zero) {
      const std::uint64_t pair_key = build.material_pair_ends_zero[place - build.connection_count];
      low_cell = ToLowEnd(pair_key);
      high_cell = ToHighEnd(pair_key);
    } else {
      low_cell = ToLowEnd(lower_ends[place]);
      high_cell = ToHighEnd(lower_ends[place]);
    }
    const std::uint32_t low_coarse = coarse_of_lower[low_cell];
    const std::uint32_t high_coarse = coarse_of_lower[high_cell];
    const bool is_kept = low_coarse != kNoCoarseCell && high_coarse != kNoCoarseCell && low_coarse != high_coarse;
    if (!is_kept) {
      continue;
    }
    connection_keys[kept_count] = ToConnectionKey(std::min(low_coarse, high_coarse), std::max(low_coarse, high_coarse));
    kept_places[kept_count] = place;
    ++kept_count;
  }
}

// For this file only: puts `count` items in ascending order of their `keys`, ties in ascending item, into `order`,
// with no working buffer: the same order as BuildStableOrder gives (a stable order by key). The order buffers of the
// batched layout hold fewer items than the connections of a grid, so the CPU form of the batched layout sorts the kept
// connections here.
void ApplyOrderOfKeysInPlace(const std::uint64_t* keys, std::uint32_t count, std::uint32_t* order) {
  std::iota(order, order + count, std::uint32_t{0});
  std::sort(order, order + count, [keys](std::uint32_t first, std::uint32_t second) {
    return keys[first] != keys[second] ? keys[first] < keys[second] : first < second;
  });
}

// For this file only: build stage 7b. Writes the connections of rung `rung` from the `kept_count` connections that
// CollectKeptConnections listed: listed ascending by (lower, higher) coarse cell, with the weight summed over the
// connections of the members in ascending order.
std::expected<void, PressureFailure>
// clang-tidy: a rung and a count; the names say which is which.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
FinishCoarseConnections(LadderBuild& build, std::uint32_t rung, std::uint32_t kept_count) {
  PressureArrays& arrays = *build.arrays;
  BuiltLadder& ladder = arrays.built_ladder;
  LadderRung& this_rung = ladder.rungs[rung];
  const bool is_lower_rung_zero = rung == 1;
  const std::uint32_t lower_first_connection = is_lower_rung_zero ? 0 : ladder.rungs[rung - 1].first_connection;
  const double* weights_below =
      is_lower_rung_zero ? build.weights_zero : arrays.ladder_connection_weights.data() + lower_first_connection;
  std::uint64_t* connection_keys = arrays.connection_pairs.data();
  std::uint32_t* kept_places = arrays.connection_flags.data();
  if (build.batches != nullptr) {
    ApplyOrderOfKeysInPlace(connection_keys, kept_count, arrays.crossed_piece_order.data());
  } else {
    const std::expected<void, BufferError> ordered = BuildStableOrder(
        arrays.connection_pairs,
        kept_count,
        nullptr,
        arrays.crossed_piece_order,
        *build.order_buffers
    );
    if (!ordered.has_value()) {
      return BuildBufferFailure(ordered.error());
    }
  }
  const std::uint32_t* sorted_connections = arrays.crossed_piece_order.data();
  std::uint64_t* ends = arrays.ladder_connection_ends.data() + this_rung.first_connection;
  double* weights = arrays.ladder_connection_weights.data() + this_rung.first_connection;
  const std::size_t room = arrays.ladder_connection_weights.size() - this_rung.first_connection;
  std::uint32_t connection_count = 0;
  std::uint32_t group_start = 0;
  while (group_start < kept_count) {
    const std::uint64_t key = connection_keys[sorted_connections[group_start]];
    std::uint32_t group_end = group_start + 1;
    while (group_end < kept_count && connection_keys[sorted_connections[group_end]] == key) {
      ++group_end;
    }
    if (connection_count >= room) {
      return BuildNoRoomFailure(
          std::uint64_t{this_rung.first_connection} + connection_count + 1,
          arrays.ladder_connection_weights.size(),
          sizeof(double)
      );
    }
    const double weight =
        ComputeCoarseConnectionWeightAt(weights_below, kept_places, sorted_connections, group_start, group_end);
    if (!math::IsFinite(weight)) {
      return BuildNotFiniteFailure(build, build.blob_of_cell->data()[ToLowEnd(key)], weight);
    }
    ends[connection_count] = key;
    weights[connection_count] = weight;
    ++connection_count;
    group_start = group_end;
  }
  this_rung.connection_count = connection_count;
  build.next_first_connection = this_rung.first_connection + connection_count;
  return {};
}

// For this file only: build stage 7. Writes the connections of rung `rung`: each connection of the rung below that
// joins two different coarse cells, listed ascending by (lower, higher) coarse cell, with the weight summed over the
// connections of the members in ascending order. A connection inside one coarse cell, to an air end or in a blob that
// ended at the rung below leaves no connection.
std::expected<void, PressureFailure> ApplyCoarseConnections(LadderBuild& build, std::uint32_t rung) {
  std::uint32_t kept_count = 0;
  CollectKeptConnections(build, rung, 0, CountLowerConnections(build, rung), kept_count);
  return FinishCoarseConnections(build, rung, kept_count);
}

// For this file only: build stage 8. Finds the blobs that have at most kMaxDirectSolveCells cells on rung `rung` (the
// blobs that did not end earlier), marks rung `rung` as their terminal rung and lists their cells, in ascending blob
// and then ascending cell.
std::expected<void, PressureFailure> ApplyTerminalBlobs(LadderBuild& build, std::uint32_t rung) {
  PressureArrays& arrays = *build.arrays;
  const LadderRung& this_rung = arrays.built_ladder.rungs[rung];
  const std::uint32_t* blob_of_cell = build.blob_of_cell->data();
  std::uint32_t* counts_of_blobs = arrays.first_partial_of_group.data();
  ApplyCellCountsOfBlobs(build, blob_of_cell, this_rung.cell_count, counts_of_blobs);
  LadderBlobEnd* blob_ends = arrays.ladder_blob_ends.data();
  std::uint32_t* fill_of_blobs = arrays.crossed_piece_destinations.data();
  std::uint32_t listed_count = build.terminal_cell_count;
  for (std::uint32_t blob_index = 0; blob_index < build.blob_count; ++blob_index) {
    const std::uint32_t cell_count = counts_of_blobs[blob_index];
    const bool is_ending = cell_count > 0 && cell_count <= kMaxDirectSolveCells;
    if (!is_ending) {
      continue;
    }
    blob_ends[blob_index] = {
        .terminal_rung = rung,
        .first_terminal_cell = listed_count,
        .cell_count = cell_count,
        .factor_offset = grid::kNoIndex,
    };
    fill_of_blobs[blob_index] = 0;
    listed_count += cell_count;
  }
  if (listed_count > arrays.ladder_terminal_cells.size()) {
    return BuildNoRoomFailure(listed_count, arrays.ladder_terminal_cells.size(), sizeof(std::uint32_t));
  }
  std::uint32_t* terminal_cells = arrays.ladder_terminal_cells.data();
  for (std::uint32_t cell = 0; cell < this_rung.cell_count; ++cell) {
    const std::uint32_t blob_index = blob_of_cell[cell];
    if (blob_ends[blob_index].terminal_rung == rung) {
      terminal_cells[blob_ends[blob_index].first_terminal_cell + fill_of_blobs[blob_index]] = cell;
      ++fill_of_blobs[blob_index];
    }
  }
  build.terminal_cell_count = listed_count;
  return {};
}

// For this file only: the stages that finish one rung once its cells are numbered: the members and own weights, the
// connections and the blobs that end here.
std::expected<void, PressureFailure> FinishRung(LadderBuild& build, std::uint32_t rung) {
  if (const std::expected<void, PressureFailure> done = ApplyMembersAndOwnWeights(build, rung); !done.has_value()) {
    return std::unexpected(done.error());
  }
  if (const std::expected<void, PressureFailure> done = ApplyCoarseConnections(build, rung); !done.has_value()) {
    return std::unexpected(done.error());
  }
  return ApplyTerminalBlobs(build, rung);
}

// For this file only: finds the place of `cell` in `cells`, ascending, from `first` on. Returns count when it is
// absent.
std::uint32_t
FindPlaceOfCell(const std::uint32_t* cells, std::uint32_t first, std::uint32_t count, std::uint32_t cell) {
  const std::uint32_t* found = std::lower_bound(cells + first, cells + count, cell);
  const bool is_found = found != cells + count && *found == cell;
  return is_found ? static_cast<std::uint32_t>(found - cells) : count;
}

// For this file only: writes the lower triangle of the matrix of one blob's direct solve into its room in
// direct_solve_factors: for each unknown (a cell of the blob at its terminal rung, less the grounded first cell of a
// kSealed blob) its own weight plus the weights of its connections, and the negated weight of each connection between
// two unknowns. Returns false when a connection of the blob names a cell that is not in the blob's list.
// clang-tidy: a blob index and a count of unknowns; the names say which is which.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
bool ApplyBlobMatrix(const LadderBuild& build, std::uint32_t blob_index, std::uint32_t unknown_count) {
  PressureArrays& arrays = *build.arrays;
  const LadderBlobEnd& blob_end = arrays.ladder_blob_ends.data()[blob_index];
  const LadderRung& terminal_rung = arrays.built_ladder.rungs[blob_end.terminal_rung];
  const std::uint32_t* cells = arrays.ladder_terminal_cells.data() + blob_end.first_terminal_cell;
  const std::uint32_t cell_count = blob_end.cell_count;
  const std::uint32_t first_unknown_place = cell_count - unknown_count;
  double* matrix = arrays.direct_solve_factors.data() + blob_end.factor_offset;
  std::fill(matrix, matrix + (std::size_t{unknown_count} * unknown_count), 0.0);
  const double* own_weights = arrays.ladder_own_weights.data() + terminal_rung.first_cell;
  for (std::uint32_t place = first_unknown_place; place < cell_count; ++place) {
    const std::uint32_t unknown = place - first_unknown_place;
    matrix[(std::size_t{unknown} * unknown_count) + unknown] = own_weights[cells[place]];
  }
  const std::uint64_t* ends = arrays.ladder_connection_ends.data() + terminal_rung.first_connection;
  const double* weights = arrays.ladder_connection_weights.data() + terminal_rung.first_connection;
  for (std::uint32_t place = 0; place < cell_count; ++place) {
    const std::uint64_t first_key = ToConnectionKey(cells[place], 0);
    const std::uint64_t* first_connection = std::lower_bound(ends, ends + terminal_rung.connection_count, first_key);
    for (const std::uint64_t* connection = first_connection;
         connection != ends + terminal_rung.connection_count && ToLowEnd(*connection) == cells[place];
         ++connection) {
      const std::uint32_t high_place = FindPlaceOfCell(cells, place + 1, cell_count, ToHighEnd(*connection));
      if (high_place == cell_count) {
        return false;
      }
      const double weight = weights[connection - ends];
      const bool is_low_unknown = place >= first_unknown_place;
      const bool is_high_unknown = high_place >= first_unknown_place;
      const std::uint32_t low_unknown = is_low_unknown ? place - first_unknown_place : 0;
      const std::uint32_t high_unknown = is_high_unknown ? high_place - first_unknown_place : 0;
      if (is_low_unknown) {
        matrix[(std::size_t{low_unknown} * unknown_count) + low_unknown] += weight;
      }
      if (is_high_unknown) {
        matrix[(std::size_t{high_unknown} * unknown_count) + high_unknown] += weight;
      }
      if (is_low_unknown && is_high_unknown) {
        matrix[(std::size_t{high_unknown} * unknown_count) + low_unknown] = -weight;
      }
    }
  }
  return true;
}

// For this file only: build stage 10. Gives out the direct-solve room in ascending blob index, m x m values for a blob
// of m unknowns, builds the Cholesky factor of each blob that fits, and counts the blobs after the room is used up.
std::expected<void, PressureFailure> BuildDirectSolves(const LadderBuild& build) {
  PressureArrays& arrays = *build.arrays;
  BuiltLadder& ladder = arrays.built_ladder;
  LadderBlobEnd* blob_ends = arrays.ladder_blob_ends.data();
  const std::uint64_t room = arrays.direct_solve_factors.size();
  std::uint64_t used = 0;
  bool is_room_used_up = false;
  std::uint32_t blobs_without_direct_solve = 0;
  for (std::uint32_t blob_index = 0; blob_index < build.blob_count; ++blob_index) {
    LadderBlobEnd& blob_end = blob_ends[blob_index];
    if (blob_end.terminal_rung == 0) {
      return BuildFailure(PressureError::kInternalFault, static_cast<double>(blob_index));
    }
    const PressureBlob& blob = build.equations->blobs[blob_index];
    const std::uint32_t unknown_count = ComputeUnknownCountOfBlob(blob_end.cell_count, blob.blob_class);
    const std::uint64_t value_count = std::uint64_t{unknown_count} * unknown_count;
    const bool is_fitting = unknown_count == 0 || (!is_room_used_up && used + value_count <= room);
    if (!is_fitting) {
      is_room_used_up = true;
      blob_end.factor_offset = grid::kNoIndex;
      ++blobs_without_direct_solve;
      continue;
    }
    blob_end.factor_offset = static_cast<std::uint32_t>(used);
    used += value_count;
    if (!ApplyBlobMatrix(build, blob_index, unknown_count)) {
      return BuildFailure(PressureError::kInternalFault, static_cast<double>(blob_index));
    }
    const CholeskyResult factored =
        ComputeCholeskyFactorInPlace(arrays.direct_solve_factors.data() + blob_end.factor_offset, unknown_count);
    if (factored.error != PressureError::kNone) {
      return std::unexpected(
          PressureFailure{
              .error = factored.error,
              .cell_index = blob.first_cell_index,
              .magnitude = factored.pivot,
          }
      );
    }
  }
  ladder.blobs_without_direct_solve = blobs_without_direct_solve;
  ladder.direct_solve_values_used = static_cast<std::uint32_t>(used);
  return {};
}

// ---- The build and the pass in batches (the CPU form) ----
//
// In the batched layout (buffers with a loaded piece, SolveBatches) the stages that visit the equations and the
// connections of rung 0 run in sweeps: a sweep loads every batch once, in order (LoadSolveBatch), and each batch visits
// the equations, connections and blocks that its range stores, in ascending order. This CPU form computes on the whole
// CPU arrays (they are CPU memory already, so streaming them would copy memory to itself): the loaded piece tells a
// batch which blocks it may read around its range (the blocks of the piece map, ascending), and a batch writes only
// values of its range, so a sum that meets its terms in ascending connection order meets them in the order of the
// one-piece stage. Rung 1 is numbered by block (counts of each block, a prefix sum over the blocks), never from 0 in a
// batch, so it is the same for every cut. Streamed here (visited by range): the equations, connections and cells of
// rung 0, and the cells and blocks of rung 1.
// Whole: the lists of the blocking-material faces, the members and own weights of rung 1, rungs 2 and up with their
// factors, the blob lists, and the totals of the blobs (block partials, then one tree sum).

// For this file only: the face places of one block.
inline constexpr std::uint32_t kFacePlacesInBlock = static_cast<std::uint32_t>(grid::kFacePlacesPerBlock);

// For this file only: the index of the first connection whose face place is in block `block` or after it. The
// connections ascend by face place, so this is a binary search; the block past the last gives the connection count.
std::uint32_t FindFirstConnectionOfBlock(const PressureArrays& arrays, std::uint32_t block) {
  const CellConnection* connections = arrays.connections.data();
  const std::uint32_t connection_count = arrays.equation_arrays.connection_count;
  const std::uint32_t first_face_place = block * kFacePlacesInBlock;
  const CellConnection* found = std::lower_bound(
      connections,
      connections + connection_count,
      first_face_place,
      [](const CellConnection& connection, std::uint32_t face_place) {
        return connection.face_piece_index.value < face_place;
      }
  );
  return static_cast<std::uint32_t>(found - connections);
}

// For this file only: the items that the batch with `range` stores.
BatchItems FindItemsOfRange(const PressureArrays& arrays, grid::CellBlockRange range) {
  const std::uint32_t block_count = arrays.equation_arrays.cell_block_count;
  const std::uint32_t equation_count = arrays.equation_arrays.equation_count;
  const std::uint32_t end_block = range.first_block + range.block_count;
  const std::uint32_t* first_equation_of_block = arrays.first_equation_of_block.data();
  return {
      .first_block = range.first_block,
      .end_block = end_block,
      .first_equation = first_equation_of_block[range.first_block],
      .end_equation = end_block < block_count ? first_equation_of_block[end_block] : equation_count,
      .first_connection = FindFirstConnectionOfBlock(arrays, range.first_block),
      .end_connection = FindFirstConnectionOfBlock(arrays, end_block),
  };
}

// For this file only: whether `equation_index` is one of the equations of the batch.
bool ComputeIsEquationInBatch(const BatchItems& items, std::uint32_t equation_index) {
  return equation_index >= items.first_equation && equation_index < items.end_equation;
}

// For this file only: calls `visit(connection)` for every connection stored in a block of `loaded_blocks` (the blocks
// of the loaded piece, as indexes of the whole grid, ascending), in ascending connection order. Every connection that
// has an end in the batch's range lies in one of them: the piece holds the range and the blocks that touch it.
template <typename Visit>
void VisitConnectionsOfBlocks(
    const PressureArrays& arrays,
    std::span<const grid::CellBlockIndex> loaded_blocks,
    Visit visit
) {
  const CellConnection* connections = arrays.connections.data();
  for (const grid::CellBlockIndex block : loaded_blocks) {
    const std::uint32_t end_connection = FindFirstConnectionOfBlock(arrays, block.value + 1);
    for (std::uint32_t connection = FindFirstConnectionOfBlock(arrays, block.value); connection < end_connection;
         ++connection) {
      visit(connections[connection]);
    }
  }
}

// For this file only: the index of the first blocking-material face whose face place is in block `block` or after it.
// The faces ascend by (face place, material set), so this is a binary search; the block past the last gives the
// face count.
std::uint32_t FindFirstMaterialFaceOfBlock(const EquationArrays& record, std::uint32_t block) {
  const std::uint32_t first_face_place = block * kFacePlacesInBlock;
  const BlockingMaterialFace* found = std::lower_bound(
      record.material_faces,
      record.material_faces + record.material_face_count,
      first_face_place,
      [](const BlockingMaterialFace& face, std::uint32_t face_place) {
        return face.face_piece_index.value < face_place;
      }
  );
  return static_cast<std::uint32_t>(found - record.material_faces);
}

// For this file only: calls `visit(face)` with the index of every blocking-material face stored in a block of
// `loaded_blocks` (as indexes of the whole grid, ascending), in ascending face order, which is the input order. Every
// face with an end in the batch's range lies in one of them, as for the connections. Cost: two binary searches over
// the faces for each loaded block, so a batch costs (loaded blocks x log of the face count) plus the faces it visits,
// not the faces of the whole grid.
template <typename Visit>
void VisitMaterialFacesOfBlocks(
    const EquationArrays& record,
    std::span<const grid::CellBlockIndex> loaded_blocks,
    Visit visit
) {
  for (const grid::CellBlockIndex block : loaded_blocks) {
    const std::uint32_t end_face = FindFirstMaterialFaceOfBlock(record, block.value + 1);
    for (std::uint32_t face = FindFirstMaterialFaceOfBlock(record, block.value); face < end_face; ++face) {
      visit(face);
    }
  }
}

// For this file only: one sweep over the batches of `batches`. Loads every batch once, in order, and runs
// `visit_batch(items, loaded_blocks)` after each load, where `items` are the batch's own items and `loaded_blocks` the
// blocks of its loaded piece. Stops at the first batch that fails to load or whose visit fails, and returns that
// failure: the batches ascend, so it is the failure the one-piece stage finds first. The ladder has no cancel flag.
template <typename VisitBatch>
std::expected<void, PressureFailure>
ApplySweep(const PressureArrays& arrays, SolveBatches& batches, VisitBatch visit_batch) {
  for (std::uint32_t batch = 0; batch < batches.batch_count(); ++batch) {
    if (const std::expected<void, PressureFailure> loaded = LoadSolveBatch(nullptr, batch, batches);
        !loaded.has_value()) {
      return loaded;
    }
    const BatchItems items = FindItemsOfRange(arrays, batches.range(batch));
    if (const std::expected<void, PressureFailure> visited =
            visit_batch(items, batches.loaded_piece().block_in_whole_grid());
        !visited.has_value()) {
      return visited;
    }
  }
  return {};
}

// For this file only: writes the diagonal of each equation of the batch on rung 0 into `diagonals` (by equation): its
// squeeze allowance, plus the weight of every connection that has it at an end (low or high, solved or not) in
// ascending connection order, plus g of every blocking-material face with a solved end at it in input order: the sums
// of ApplyDiagonalsOfRung. m3/(Pa s). Requires: `loaded_blocks` holds every block that stores a connection or a
// blocking-material face of an equation of the batch. The faces are visited per loaded block by a binary search on
// their face place (VisitMaterialFacesOfBlocks), not all of them for each batch.
void ApplyRungZeroDiagonalsOfBatch(
    const PressureArrays& arrays,
    const double* connection_scale,
    std::span<const grid::CellBlockIndex> loaded_blocks,
    const BatchItems& items,
    double* diagonals
) {
  const CellEquation* cell_equations = arrays.cell_equations.data();
  for (std::uint32_t equation_index = items.first_equation; equation_index < items.end_equation; ++equation_index) {
    diagonals[equation_index] = cell_equations[equation_index].squeeze_allowance;
  }
  VisitConnectionsOfBlocks(arrays, loaded_blocks, [&](const CellConnection& connection) {
    const double weight = ComputeConnectionWeight(connection, connection_scale);
    if (ComputeIsEquationInBatch(items, connection.equation_low)) {
      diagonals[connection.equation_low] += weight;
    }
    if (ComputeIsEquationInBatch(items, connection.equation_high)) {
      diagonals[connection.equation_high] += weight;
    }
  });
  const EquationArrays& record = arrays.equation_arrays;
  VisitMaterialFacesOfBlocks(record, loaded_blocks, [&](std::uint32_t face) {
    const double weight = record.material_face_coefficients[face].flow_per_pressure;
    if (ComputeIsEquationInBatch(items, record.material_face_end_low[face])) {
      diagonals[record.material_face_end_low[face]] += weight;
    }
    if (ComputeIsEquationInBatch(items, record.material_face_end_high[face])) {
      diagonals[record.material_face_end_high[face]] += weight;
    }
  });
}

// For this file only: build sweep 1, the weights of rung 0, for one batch. Writes the own weight of each equation of
// the batch (its squeeze allowance, plus the weights of its connections to air ends in ascending connection order) into
// anchors_zero, counts the equation in the count of its blob, checks the scale of each connection stored in the batch
// (the first failure by face place, which is the lowest: the batches ascend) and writes its weight into weights_zero.
// The blocking-material faces are added after the sweep, as the stage in one piece adds them after the connections.
std::expected<void, PressureFailure> ApplyRungZeroWeightsOfBatch(
    const LadderBuild& build,
    const BatchItems& items,
    std::span<const grid::CellBlockIndex> loaded_blocks
) {
  PressureArrays& arrays = *build.arrays;
  const CellEquation* cell_equations = arrays.cell_equations.data();
  const CellConnection* connections = arrays.connections.data();
  std::uint32_t* counts_of_blobs = arrays.first_partial_of_group.data();
  for (std::uint32_t equation_index = items.first_equation; equation_index < items.end_equation; ++equation_index) {
    build.anchors_zero[equation_index] = cell_equations[equation_index].squeeze_allowance;
    ++counts_of_blobs[cell_equations[equation_index].blob_index];
  }
  for (std::uint32_t connection_index = items.first_connection; connection_index < items.end_connection;
       ++connection_index) {
    const CellConnection& connection = connections[connection_index];
    if (build.connection_scale != nullptr) {
      const double scale = build.connection_scale[connection.face_piece_index.value];
      const bool is_scale_valid = scale >= 0.0 && scale <= 1.0;
      if (!is_scale_valid) {
        return std::unexpected(
            PressureFailure{
                .error = PressureError::kBadInput,
                .face_piece_index = connection.face_piece_index,
                .magnitude = scale,
            }
        );
      }
    }
    build.weights_zero[connection_index] = ComputeConnectionWeight(connection, build.connection_scale);
  }
  VisitConnectionsOfBlocks(arrays, loaded_blocks, [&](const CellConnection& connection) {
    const double weight = ComputeConnectionWeight(connection, build.connection_scale);
    const bool is_low_in_batch = ComputeIsEquationInBatch(items, connection.equation_low);
    const bool is_high_in_batch = ComputeIsEquationInBatch(items, connection.equation_high);
    if (is_high_in_batch && connection.equation_low == kNoEquation) {
      build.anchors_zero[connection.equation_high] += weight;
    } else if (is_low_in_batch && connection.equation_high == kNoEquation) {
      build.anchors_zero[connection.equation_low] += weight;
    }
  });
  return {};
}

// For this file only: build sweep 2 for one batch: the check of the diagonal of each smoothed cell of the batch
// (CheckSmoothedDiagonals: the first failure by equation is the lowest) and the largest size level among the cells that
// merge, raised into `merge_size_level`.
std::expected<void, PressureFailure> CheckSmoothedDiagonalsOfBatch(
    const LadderBuild& build,
    const BatchItems& items,
    std::span<const grid::CellBlockIndex> loaded_blocks,
    int& merge_size_level
) {
  PressureArrays& arrays = *build.arrays;
  const CellEquation* cell_equations = arrays.cell_equations.data();
  const std::uint32_t* counts_of_blobs = arrays.first_partial_of_group.data();
  double* diagonals = arrays.block_partials.data();
  ApplyRungZeroDiagonalsOfBatch(arrays, build.connection_scale, loaded_blocks, items, diagonals);
  for (std::uint32_t equation_index = items.first_equation; equation_index < items.end_equation; ++equation_index) {
    const bool is_smoothed = counts_of_blobs[cell_equations[equation_index].blob_index] > kMaxDirectSolveCells;
    if (is_smoothed && !(diagonals[equation_index] > 0.0)) {
      return std::unexpected(
          PressureFailure{
              .error = PressureError::kBadInput,
              .cell_index = cell_equations[equation_index].cell_index,
              .magnitude = diagonals[equation_index],
          }
      );
    }
  }
  merge_size_level = FindMergeSizeLevelOfEquations(build, items.first_equation, items.end_equation, merge_size_level);
  return {};
}

// For this file only: the stages of rung 0 and rung 1 in the batched layout, in five sweeps: 1 the weights of rung 0
// (and the connection scale check), 2 the check of the diagonals and the size level that merges, 3 the coarse cells of
// each block, 4 their numbering (after the prefix sum over the blocks), 5 the connections that rung 1 keeps.
// The same stages as BuildRungs run in one piece, in the same order, and write the same bytes.
std::expected<void, PressureFailure> BuildRungsZeroAndOneInBatches(LadderBuild& build) {
  PressureArrays& arrays = *build.arrays;
  SolveBatches& batches = *build.batches;
  std::uint32_t* counts_of_blobs = arrays.first_partial_of_group.data();
  for (std::uint32_t blob_index = 0; blob_index < build.blob_count; ++blob_index) {
    counts_of_blobs[blob_index] = 0;
  }
  if (const std::expected<void, PressureFailure> weighted = ApplySweep(
          arrays,
          batches,
          [&](const BatchItems& items, std::span<const grid::CellBlockIndex> loaded_blocks) {
            return ApplyRungZeroWeightsOfBatch(build, items, loaded_blocks);
          }
      );
      !weighted.has_value()) {
    return weighted;
  }
  ApplyMaterialFacesToRungZero(build);
  int merge_size_level = kNoMergeSizeLevel;
  if (const std::expected<void, PressureFailure> checked = ApplySweep(
          arrays,
          batches,
          [&](const BatchItems& items, std::span<const grid::CellBlockIndex> loaded_blocks) {
            return CheckSmoothedDiagonalsOfBatch(build, items, loaded_blocks, merge_size_level);
          }
      );
      !checked.has_value()) {
    return checked;
  }
  const LadderRungOneCall call = BuildRungOneCall(build, merge_size_level);
  if (const std::expected<void, PressureFailure> counted = ApplySweep(
          arrays,
          batches,
          [&](const BatchItems& items,
              std::span<const grid::CellBlockIndex> /*loaded_blocks*/) -> std::expected<void, PressureFailure> {
            ApplyCoarseCountsOfBlocks(build, call, items.first_block, items.end_block);
            return {};
          }
      );
      !counted.has_value()) {
    return counted;
  }
  const std::expected<std::uint32_t, PressureFailure> cell_count = NumberBlocksOfRungOne(build);
  if (!cell_count.has_value()) {
    return std::unexpected(cell_count.error());
  }
  if (const std::expected<void, PressureFailure> numbered = ApplySweep(
          arrays,
          batches,
          [&](const BatchItems& items,
              std::span<const grid::CellBlockIndex> /*loaded_blocks*/) -> std::expected<void, PressureFailure> {
            ApplyCoarseCellsOfBlocks(build, call, items.first_block, items.end_block);
            return {};
          }
      );
      !numbered.has_value()) {
    return numbered;
  }
  FinishRungOneCells(build, *cell_count);
  if (const std::expected<void, PressureFailure> members = ApplyMembersAndOwnWeights(build, 1); !members.has_value()) {
    return members;
  }
  std::uint32_t kept_count = 0;
  if (const std::expected<void, PressureFailure> collected = ApplySweep(
          arrays,
          batches,
          [&](const BatchItems& items,
              std::span<const grid::CellBlockIndex> /*loaded_blocks*/) -> std::expected<void, PressureFailure> {
            CollectKeptConnections(build, 1, items.first_connection, items.end_connection, kept_count);
            return {};
          }
      );
      !collected.has_value()) {
    return collected;
  }
  CollectKeptConnections(build, 1, build.connection_count, CountLowerConnections(build, 1), kept_count);
  if (const std::expected<void, PressureFailure> connected = FinishCoarseConnections(build, 1, kept_count);
      !connected.has_value()) {
    return connected;
  }
  return ApplyTerminalBlobs(build, 1);
}

// For this file only: the stages of rung 0 and rung 1 in one piece: the weights of rung 0, the check of the diagonals,
// the numbering of rung 1 per cell block and its members, own weights, connections and blobs that end.
std::expected<void, PressureFailure> BuildRungsZeroAndOneInOnePiece(LadderBuild& build) {
  PressureArrays& arrays = *build.arrays;
  ApplyRungZeroWeights(build);
  const CellEquation* cell_equations = arrays.cell_equations.data();
  std::uint32_t* counts_of_blobs = arrays.first_partial_of_group.data();
  for (std::uint32_t blob_index = 0; blob_index < build.blob_count; ++blob_index) {
    counts_of_blobs[blob_index] = 0;
  }
  for (std::uint32_t equation_index = 0; equation_index < build.equation_count; ++equation_index) {
    ++counts_of_blobs[cell_equations[equation_index].blob_index];
  }
  if (const std::expected<void, PressureFailure> checked = CheckSmoothedDiagonals(build, counts_of_blobs);
      !checked.has_value()) {
    return checked;
  }
  if (const std::expected<void, PressureFailure> built = BuildRungOneCells(build); !built.has_value()) {
    return built;
  }
  return FinishRung(build, 1);
}

// For this file only: the stages of rung 0 and rung 1, in sweeps over the batches in the batched layout, else in one
// piece. The two write the same bytes.
std::expected<void, PressureFailure> BuildRungsZeroAndOne(LadderBuild& build) {
  if (build.batches != nullptr) {
    return BuildRungsZeroAndOneInBatches(build);
  }
  return BuildRungsZeroAndOneInOnePiece(build);
}

// For this file only: the stages after the checks: rung 0, rung 1, the rungs above and the direct solves. Returns the
// rung count, rung 0 included.
std::expected<int, PressureFailure> BuildRungs(LadderBuild& build) {
  PressureArrays& arrays = *build.arrays;
  BuiltLadder& ladder = arrays.built_ladder;
  ladder.rungs[0] = {.cell_count = build.equation_count, .connection_count = build.connection_count};
  ladder.blob_count = build.blob_count;
  ladder.connection_scale = nullptr;
  if (build.equation_count == 0) {
    ladder.rung_count = 1;
    return 1;
  }
  LadderBlobEnd* blob_ends = arrays.ladder_blob_ends.data();
  for (std::uint32_t blob_index = 0; blob_index < build.blob_count; ++blob_index) {
    blob_ends[blob_index] = LadderBlobEnd{};
  }
  if (const std::expected<void, PressureFailure> done = BuildRungsZeroAndOne(build); !done.has_value()) {
    return std::unexpected(done.error());
  }
  std::uint32_t last_rung = 1;
  while (true) {
    const std::uint32_t rung = last_rung + 1;
    if (rung >= kMaxLadderRungs) {
      return BuildFailure(PressureError::kInternalFault, static_cast<double>(rung));
    }
    const std::expected<bool, PressureFailure> is_built = BuildNextRungCells(build, rung);
    if (!is_built.has_value()) {
      return std::unexpected(is_built.error());
    }
    if (!*is_built) {
      break;
    }
    if (const std::expected<void, PressureFailure> done = FinishRung(build, rung); !done.has_value()) {
      return std::unexpected(done.error());
    }
    last_rung = rung;
  }
  if (const std::expected<void, PressureFailure> solved = BuildDirectSolves(build); !solved.has_value()) {
    return std::unexpected(solved.error());
  }
  ladder.rung_count = last_rung + 1;
  return static_cast<int>(ladder.rung_count);
}

// ---- One pass down and up ----

// For this file only: the place of the first cell of `rung` in the vectors of the rungs.
std::uint32_t ComputeFirstPlaceOfRung(const LadderPass& pass, std::uint32_t rung) {
  return rung == 0 ? 0 : pass.equation_count + pass.arrays->built_ladder.rungs[rung].first_cell;
}

// For this file only: the cells of `rung`.
std::uint32_t ComputeCellCountOfRung(const LadderPass& pass, std::uint32_t rung) {
  return rung == 0 ? pass.equation_count : pass.arrays->built_ladder.rungs[rung].cell_count;
}

// For this file only: the coarse cell of `cell` of `rung` in the rung above, or kNoCoarseCell when its blob ended at
// `rung`. Requires: rung + 1 is below the rung count.
// clang-tidy: a rung and a cell of the rung; the names say which is which.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
std::uint32_t FindCoarseCellOfCell(const LadderPass& pass, std::uint32_t rung, std::uint32_t cell) {
  const LadderRung& rung_above = pass.arrays->built_ladder.rungs[rung + 1];
  return pass.arrays->ladder_coarse_cell_of_cell.data()[rung_above.first_member + cell];
}

// For this file only: whether the Jacobi passes smooth `cell` of `rung`: its blob goes on to the rung above and, on
// rung 0, has more than kMaxDirectSolveCells equations (a smaller blob passes one to one into rung 1 and is not
// smoothed).
// clang-tidy: a rung and a cell of the rung; the names say which is which.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
bool ComputeIsSmoothed(const LadderPass& pass, std::uint32_t rung, std::uint32_t cell) {
  if (rung + 1 >= pass.rung_count || FindCoarseCellOfCell(pass, rung, cell) == kNoCoarseCell) {
    return false;
  }
  if (rung > 0) {
    return true;
  }
  const std::uint32_t blob_index = pass.arrays->cell_equations.data()[cell].blob_index;
  return pass.equation_counts_of_blobs[blob_index] > kMaxDirectSolveCells;
}

// For this file only: writes the diagonal of each cell of `rung`: its own weight plus the weight of every connection
// between two cells at it, in m3/(Pa s). On rung 0 the own weight is the squeeze allowance, and the connections to air
// ends count too (at the weight of the ladder's scale), and so does g of every blocking-material face with a solved
// end at the cell (unscaled). Rung 0 adds a face's g and its piece's connection weight as two terms here; the build
// merged them into one pair weight for the rungs above: they are equal up to rounding.
void ApplyDiagonalsOfRung(const LadderPass& pass, std::uint32_t rung) {
  const PressureArrays& arrays = *pass.arrays;
  double* diagonals = pass.diagonals;
  if (rung == 0) {
    const CellEquation* cell_equations = arrays.cell_equations.data();
    const CellConnection* connections = arrays.connections.data();
    for (std::uint32_t equation_index = 0; equation_index < pass.equation_count; ++equation_index) {
      diagonals[equation_index] = cell_equations[equation_index].squeeze_allowance;
    }
    for (std::uint32_t connection_index = 0; connection_index < arrays.equation_arrays.connection_count;
         ++connection_index) {
      const CellConnection& connection = connections[connection_index];
      const double weight = ComputeConnectionWeight(connection, pass.connection_scale);
      if (connection.equation_low != kNoEquation) {
        diagonals[connection.equation_low] += weight;
      }
      if (connection.equation_high != kNoEquation) {
        diagonals[connection.equation_high] += weight;
      }
    }
    ApplyMaterialFaceDiagonals(arrays.equation_arrays, diagonals);
    return;
  }
  const LadderRung& this_rung = arrays.built_ladder.rungs[rung];
  const double* own_weights = arrays.ladder_own_weights.data() + this_rung.first_cell;
  for (std::uint32_t cell = 0; cell < this_rung.cell_count; ++cell) {
    diagonals[cell] = own_weights[cell];
  }
  const std::uint64_t* ends = arrays.ladder_connection_ends.data() + this_rung.first_connection;
  const double* weights = arrays.ladder_connection_weights.data() + this_rung.first_connection;
  for (std::uint32_t connection = 0; connection < this_rung.connection_count; ++connection) {
    diagonals[ToLowEnd(ends[connection])] += weights[connection];
    diagonals[ToHighEnd(ends[connection])] += weights[connection];
  }
}

// For this file only: writes the equations of `rung` applied to `values` (the cells of the rung) into
// equations_of_corrections: the diagonal times the value, less the weight of each connection between two cells times
// the value at the other end. Requires: ApplyDiagonalsOfRung ran for `rung`.
void ApplyEquationsOfRung(const LadderPass& pass, std::uint32_t rung, const double* values) {
  const PressureArrays& arrays = *pass.arrays;
  double* applied = pass.equations_of_corrections;
  const std::uint32_t cell_count = ComputeCellCountOfRung(pass, rung);
  for (std::uint32_t cell = 0; cell < cell_count; ++cell) {
    applied[cell] = pass.diagonals[cell] * values[cell];
  }
  if (rung == 0) {
    const CellConnection* connections = arrays.connections.data();
    for (std::uint32_t connection_index = 0; connection_index < arrays.equation_arrays.connection_count;
         ++connection_index) {
      const CellConnection& connection = connections[connection_index];
      if (connection.equation_low == kNoEquation || connection.equation_high == kNoEquation) {
        continue;
      }
      const double weight = ComputeConnectionWeight(connection, pass.connection_scale);
      applied[connection.equation_low] -= weight * values[connection.equation_high];
      applied[connection.equation_high] -= weight * values[connection.equation_low];
    }
    const EquationArrays& record = arrays.equation_arrays;
    for (std::uint32_t face = 0; face < record.material_face_count; ++face) {
      const std::uint32_t low = record.material_face_end_low[face];
      const std::uint32_t high = record.material_face_end_high[face];
      if (low == kNoEquation || high == kNoEquation) {
        continue;
      }
      const double weight = record.material_face_coefficients[face].flow_per_pressure;
      applied[low] -= weight * values[high];
      applied[high] -= weight * values[low];
    }
    return;
  }
  const LadderRung& this_rung = arrays.built_ladder.rungs[rung];
  const std::uint64_t* ends = arrays.ladder_connection_ends.data() + this_rung.first_connection;
  const double* weights = arrays.ladder_connection_weights.data() + this_rung.first_connection;
  for (std::uint32_t connection = 0; connection < this_rung.connection_count; ++connection) {
    const std::uint32_t low_cell = ToLowEnd(ends[connection]);
    const std::uint32_t high_cell = ToHighEnd(ends[connection]);
    applied[low_cell] -= weights[connection] * values[high_cell];
    applied[high_cell] -= weights[connection] * values[low_cell];
  }
}

// For this file only: the unknowns of the blob's direct solve are solved with its factor: the correction of each of the
// blob's cells at its terminal rung, written to `corrections` (the cells of the rung); the grounded cell of a kSealed
// blob gets 0. Requires: the blob has a factor; `errors` and `corrections` are the vectors of the blob's terminal rung.
std::expected<void, PressureFailure>
ApplyDirectSolveOfBlob(const LadderPass& pass, std::uint32_t blob_index, const double* errors, double* corrections) {
  const PressureArrays& arrays = *pass.arrays;
  const LadderBlobEnd& blob_end = arrays.ladder_blob_ends.data()[blob_index];
  const std::uint32_t* cells = arrays.ladder_terminal_cells.data() + blob_end.first_terminal_cell;
  const PressureBlob& blob = pass.equations->blobs[blob_index];
  const std::uint32_t unknown_count = ComputeUnknownCountOfBlob(blob_end.cell_count, blob.blob_class);
  if (unknown_count > kMaxDirectSolveCells) {
    return BuildFailure(PressureError::kInternalFault, static_cast<double>(blob_index));
  }
  const std::uint32_t first_unknown_place = blob_end.cell_count - unknown_count;
  for (std::uint32_t place = 0; place < first_unknown_place; ++place) {
    corrections[cells[place]] = 0.0;
  }
  std::array<double, kMaxDirectSolveCells> unknown_values{};
  for (std::uint32_t unknown = 0; unknown < unknown_count; ++unknown) {
    unknown_values[unknown] = errors[cells[first_unknown_place + unknown]];
  }
  ApplyCholeskySolveInPlace(
      arrays.direct_solve_factors.data() + blob_end.factor_offset,
      unknown_count,
      unknown_values.data()
  );
  for (std::uint32_t unknown = 0; unknown < unknown_count; ++unknown) {
    corrections[cells[first_unknown_place + unknown]] = unknown_values[unknown];
  }
  return {};
}

// For this file only: the part of the pass down at the blobs that end at `rung`: a direct solve for each blob with a
// factor, the weighted Jacobi pass down for each blob without one. Requires: ApplyDiagonalsOfRung ran for `rung`.
std::expected<void, PressureFailure> ApplyTerminalBlobsDown(const LadderPass& pass, std::uint32_t rung) {
  const PressureArrays& arrays = *pass.arrays;
  const std::uint32_t first_place = ComputeFirstPlaceOfRung(pass, rung);
  const double* errors = pass.errors + first_place;
  double* corrections = pass.corrections + first_place;
  for (std::uint32_t blob_index = 0; blob_index < pass.blob_count; ++blob_index) {
    const LadderBlobEnd& blob_end = arrays.ladder_blob_ends.data()[blob_index];
    if (blob_end.terminal_rung != rung) {
      continue;
    }
    if (blob_end.factor_offset != grid::kNoIndex) {
      if (const std::expected<void, PressureFailure> solved =
              ApplyDirectSolveOfBlob(pass, blob_index, errors, corrections);
          !solved.has_value()) {
        return solved;
      }
      continue;
    }
    const std::uint32_t* cells = arrays.ladder_terminal_cells.data() + blob_end.first_terminal_cell;
    for (std::uint32_t place = 0; place < blob_end.cell_count; ++place) {
      corrections[cells[place]] = ComputeJacobiDownCorrection(errors[cells[place]], pass.diagonals[cells[place]]);
    }
  }
  return {};
}

// For this file only: the part of the pass up at the blobs that end at `rung` without a factor: the weighted Jacobi
// pass up. Requires: ApplyEquationsOfRung ran for `rung` on the corrections.
void ApplyTerminalBlobsUp(const LadderPass& pass, std::uint32_t rung) {
  const PressureArrays& arrays = *pass.arrays;
  const std::uint32_t first_place = ComputeFirstPlaceOfRung(pass, rung);
  const double* errors = pass.errors + first_place;
  double* corrections = pass.corrections + first_place;
  for (std::uint32_t blob_index = 0; blob_index < pass.blob_count; ++blob_index) {
    const LadderBlobEnd& blob_end = arrays.ladder_blob_ends.data()[blob_index];
    if (blob_end.terminal_rung != rung || blob_end.factor_offset != grid::kNoIndex) {
      continue;
    }
    const std::uint32_t* cells = arrays.ladder_terminal_cells.data() + blob_end.first_terminal_cell;
    for (std::uint32_t place = 0; place < blob_end.cell_count; ++place) {
      const std::uint32_t cell = cells[place];
      corrections[cell] = ComputeJacobiUpCorrection(
          corrections[cell],
          errors[cell],
          pass.equations_of_corrections[cell],
          pass.diagonals[cell]
      );
    }
  }
}

// For this file only: pass stages 2 to 4 at `rung`, the pass down: the zero guess, the Jacobi pass down on the cells
// that are smoothed, the direct solves and the passes of the blobs that end here, and the remaining error of each cell
// that goes on, added up into its coarse cell's error in ascending cell (the order of its members).
std::expected<void, PressureFailure> ApplyPassDownAtRung(const LadderPass& pass, std::uint32_t rung) {
  const std::uint32_t first_place = ComputeFirstPlaceOfRung(pass, rung);
  const std::uint32_t cell_count = ComputeCellCountOfRung(pass, rung);
  const double* errors = pass.errors + first_place;
  double* corrections = pass.corrections + first_place;
  ApplyDiagonalsOfRung(pass, rung);
  for (std::uint32_t cell = 0; cell < cell_count; ++cell) {
    corrections[cell] =
        ComputeIsSmoothed(pass, rung, cell) ? ComputeJacobiDownCorrection(errors[cell], pass.diagonals[cell]) : 0.0;
  }
  if (const std::expected<void, PressureFailure> ended = ApplyTerminalBlobsDown(pass, rung); !ended.has_value()) {
    return ended;
  }
  if (rung + 1 >= pass.rung_count) {
    return {};
  }
  ApplyEquationsOfRung(pass, rung, corrections);
  double* coarse_errors = pass.errors + ComputeFirstPlaceOfRung(pass, rung + 1);
  const std::uint32_t coarse_count = ComputeCellCountOfRung(pass, rung + 1);
  for (std::uint32_t coarse_cell = 0; coarse_cell < coarse_count; ++coarse_cell) {
    coarse_errors[coarse_cell] = 0.0;
  }
  for (std::uint32_t cell = 0; cell < cell_count; ++cell) {
    const std::uint32_t coarse_cell = FindCoarseCellOfCell(pass, rung, cell);
    if (coarse_cell != kNoCoarseCell) {
      coarse_errors[coarse_cell] += ComputeRemainingError(errors[cell], pass.equations_of_corrections[cell]);
    }
  }
  return {};
}

// For this file only: pass stage 5 at `rung`, the pass up: the correction of the coarse cell added to each member
// (piecewise constant), then the Jacobi pass up on the cells that are smoothed and on the blobs that end here without a
// factor.
void ApplyPassUpAtRung(const LadderPass& pass, std::uint32_t rung) {
  const std::uint32_t first_place = ComputeFirstPlaceOfRung(pass, rung);
  const std::uint32_t cell_count = ComputeCellCountOfRung(pass, rung);
  const double* errors = pass.errors + first_place;
  double* corrections = pass.corrections + first_place;
  ApplyDiagonalsOfRung(pass, rung);
  if (rung + 1 < pass.rung_count) {
    const double* coarse_corrections = pass.corrections + ComputeFirstPlaceOfRung(pass, rung + 1);
    for (std::uint32_t cell = 0; cell < cell_count; ++cell) {
      const std::uint32_t coarse_cell = FindCoarseCellOfCell(pass, rung, cell);
      if (coarse_cell != kNoCoarseCell) {
        corrections[cell] += coarse_corrections[coarse_cell];
      }
    }
  }
  ApplyEquationsOfRung(pass, rung, corrections);
  for (std::uint32_t cell = 0; cell < cell_count; ++cell) {
    if (ComputeIsSmoothed(pass, rung, cell)) {
      corrections[cell] = ComputeJacobiUpCorrection(
          corrections[cell],
          errors[cell],
          pass.equations_of_corrections[cell],
          pass.diagonals[cell]
      );
    }
  }
  ApplyTerminalBlobsUp(pass, rung);
}

// For this file only: checks that the volume error of every equation cell from `first_equation` to `end_equation` is
// finite, the first failure by equation. kBadInput at the cell.
// clang-tidy: an equation range; the names say which is which.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
std::expected<void, PressureFailure> CheckInputErrorsAreFinite(
    const LadderPass& pass,
    const double* volume_error,
    std::uint32_t first_equation,
    std::uint32_t end_equation
) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  const CellEquation* cell_equations = pass.arrays->cell_equations.data();
  for (std::uint32_t equation_index = first_equation; equation_index < end_equation; ++equation_index) {
    const std::uint32_t cell_place = cell_equations[equation_index].cell_index.value;
    if (!math::IsFinite(volume_error[cell_place])) {
      return std::unexpected(ToEquationItemFailure(PressureError::kBadInput, volume_error[cell_place], cell_place));
    }
  }
  return {};
}

// For this file only: the share of each kSealed blob's input total, per volume, left in group_totals[blob]: the total
// of the blob's volume errors, one partial for each (blob, cell block) pair in ascending cell place and the tree over
// the partials (ApplyGroupTotalsOfBlobs), over the blob's filled volume. The entries of the other blobs are their
// totals, which nothing reads.
std::expected<void, PressureFailure> ApplySharesOfSealedBlobs(const LadderPass& pass, const double* volume_error) {
  PressureArrays& arrays = *pass.arrays;
  const CellEquation* cell_equations = arrays.cell_equations.data();
  if (const std::expected<void, PressureFailure> totals = ApplyGroupTotalsOfBlobs(
          arrays,
          pass.equation_count,
          pass.blob_count,
          [&](std::uint32_t equation_index) {
            return volume_error[cell_equations[equation_index].cell_index.value];
          }
      );
      !totals.has_value()) {
    return totals;
  }
  double* totals_per_volume = arrays.group_totals.data();
  for (std::uint32_t blob_index = 0; blob_index < pass.blob_count; ++blob_index) {
    const PressureBlob& blob = pass.equations->blobs[blob_index];
    if (blob.blob_class != BlobClass::kSealed) {
      continue;
    }
    const PieceValue share = ComputeMeanOfBlob(blob, totals_per_volume[blob_index]);
    if (share.error != PressureError::kNone) {
      return std::unexpected(ToEquationItemFailure(share.error, share.magnitude, blob.first_cell_index.value));
    }
    totals_per_volume[blob_index] = share.value;
  }
  return {};
}

// For this file only: the error of one equation cell, m3/s: its volume error, less the share of its blob's input total
// (by filled_volume) when the blob is kSealed. Requires: ApplySharesOfSealedBlobs ran and group_totals is unchanged.
double ComputeErrorOfEquation(const LadderPass& pass, const double* volume_error, std::uint32_t equation_index) {
  const CellEquation& cell_equation = pass.arrays->cell_equations.data()[equation_index];
  const double volume_error_of_cell = volume_error[cell_equation.cell_index.value];
  const bool is_sealed = pass.equations->blobs[cell_equation.blob_index].blob_class == BlobClass::kSealed;
  return is_sealed ? ComputeErrorLessTotalShare(
                         volume_error_of_cell,
                         cell_equation.filled_volume,
                         pass.arrays->group_totals.data()[cell_equation.blob_index]
                     )
                   : volume_error_of_cell;
}

// For this file only: pass stage 1: the error of each equation cell, from `volume_error`, less the share of its
// blob's input total when the blob is kSealed. Checks every volume error first. The total of each blob is the sum of
// its volume errors, one partial for each (blob, cell block) pair in ascending cell place and the tree over the
// partials (ApplyGroupTotalsOfBlobs); the share is by filled_volume.
std::expected<void, PressureFailure> ApplyInputErrors(const LadderPass& pass, const double* volume_error) {
  if (const std::expected<void, PressureFailure> checked =
          CheckInputErrorsAreFinite(pass, volume_error, 0, pass.equation_count);
      !checked.has_value()) {
    return checked;
  }
  if (const std::expected<void, PressureFailure> shares = ApplySharesOfSealedBlobs(pass, volume_error);
      !shares.has_value()) {
    return shares;
  }
  for (std::uint32_t equation_index = 0; equation_index < pass.equation_count; ++equation_index) {
    pass.errors[equation_index] = ComputeErrorOfEquation(pass, volume_error, equation_index);
  }
  return {};
}

// For this file only: checks that each of the `values` of the equation cells from `first_equation` to `end_equation` is
// finite, the first failure by equation. kNotFinite at the cell.
// clang-tidy: an equation range; the names say which is which.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
std::expected<void, PressureFailure> CheckCorrectionsAreFinite(
    const LadderPass& pass,
    const double* values,
    std::uint32_t first_equation,
    std::uint32_t end_equation
) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  const CellEquation* cell_equations = pass.arrays->cell_equations.data();
  for (std::uint32_t equation_index = first_equation; equation_index < end_equation; ++equation_index) {
    if (!math::IsFinite(values[equation_index])) {
      return std::unexpected(ToEquationItemFailure(
          PressureError::kNotFinite,
          values[equation_index],
          cell_equations[equation_index].cell_index.value
      ));
    }
  }
  return {};
}

// For this file only: the volume-weighted mean of each kSealed blob over `values` (by equation), left in
// group_totals[blob]: the sum of filled_volume x value over the blob's filled_volume, summed as
// ApplyZeroMeanToSealedBlobs sums it (one partial for each (blob, cell block) pair, then the tree over the partials).
std::expected<void, PressureFailure> ApplyMeansOfSealedBlobs(const LadderPass& pass, const double* values) {
  PressureArrays& arrays = *pass.arrays;
  const CellEquation* cell_equations = arrays.cell_equations.data();
  if (const std::expected<void, PressureFailure> totals = ApplyGroupTotalsOfBlobs(
          arrays,
          pass.equation_count,
          pass.blob_count,
          [&](std::uint32_t equation_index) {
            return cell_equations[equation_index].filled_volume * values[equation_index];
          }
      );
      !totals.has_value()) {
    return totals;
  }
  double* means = arrays.group_totals.data();
  for (std::uint32_t blob_index = 0; blob_index < pass.blob_count; ++blob_index) {
    const PressureBlob& blob = pass.equations->blobs[blob_index];
    if (blob.blob_class != BlobClass::kSealed) {
      continue;
    }
    const PieceValue mean = ComputeMeanOfBlob(blob, means[blob_index]);
    if (mean.error != PressureError::kNone) {
      return std::unexpected(ToEquationItemFailure(mean.error, mean.magnitude, blob.first_cell_index.value));
    }
    means[blob_index] = mean.value;
  }
  return {};
}

// For this file only: `value` of equation `equation_index`, less the mean of its blob when the blob is kSealed.
// Requires: ApplyMeansOfSealedBlobs ran and group_totals is unchanged.
// clang-tidy: an equation index and a value; the names say which is which.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
double ComputeResultOfEquation(const LadderPass& pass, std::uint32_t equation_index, double value) {
  const std::uint32_t blob_index = pass.arrays->cell_equations.data()[equation_index].blob_index;
  if (pass.equations->blobs[blob_index].blob_class == BlobClass::kSealed) {
    return ComputeResultLessMean(value, pass.arrays->group_totals.data()[blob_index]);
  }
  return value;
}

// For this file only: pass stage 6: checks that every correction of the cells of rung 0 is finite and removes
// each kSealed blob's volume-weighted mean from it, in place in the vector of rung 0. The mean is the sum of
// filled_volume x correction over the blob's filled volume, summed as ApplyZeroMeanToSealedBlobs sums it.
std::expected<void, PressureFailure> ApplyMeanRemovalToCorrections(const LadderPass& pass) {
  if (const std::expected<void, PressureFailure> checked =
          CheckCorrectionsAreFinite(pass, pass.corrections, 0, pass.equation_count);
      !checked.has_value()) {
    return checked;
  }
  if (const std::expected<void, PressureFailure> means = ApplyMeansOfSealedBlobs(pass, pass.corrections);
      !means.has_value()) {
    return means;
  }
  for (std::uint32_t equation_index = 0; equation_index < pass.equation_count; ++equation_index) {
    pass.corrections[equation_index] = ComputeResultOfEquation(pass, equation_index, pass.corrections[equation_index]);
  }
  return {};
}

// For this file only: writes the rung 0 equations applied to the values `value_of(equation)` into `applied` (by
// equation) for the equations of the batch: the diagonal times the value, less the weight of each connection between
// two equations times the value at the other end (ascending connection order), then the same for each blocking-material
// face with two solved ends (input order, visited per loaded block as the connections are): the sums of
// ApplyEquationsOfRung. `value_of` gives the value at any equation
// (an end of a connection may lie outside the batch), `diagonal_of` the diagonal of an equation of the batch.
template <typename DiagonalOf, typename ValueOf>
void ApplyRungZeroEquationsOfBatch(
    const LadderPass& pass,
    std::span<const grid::CellBlockIndex> loaded_blocks,
    const BatchItems& items,
    DiagonalOf diagonal_of,
    ValueOf value_of,
    double* applied
) {
  const PressureArrays& arrays = *pass.arrays;
  for (std::uint32_t equation_index = items.first_equation; equation_index < items.end_equation; ++equation_index) {
    applied[equation_index] = diagonal_of(equation_index) * value_of(equation_index);
  }
  VisitConnectionsOfBlocks(arrays, loaded_blocks, [&](const CellConnection& connection) {
    if (connection.equation_low == kNoEquation || connection.equation_high == kNoEquation) {
      return;
    }
    const double weight = ComputeConnectionWeight(connection, pass.connection_scale);
    if (ComputeIsEquationInBatch(items, connection.equation_low)) {
      applied[connection.equation_low] -= weight * value_of(connection.equation_high);
    }
    if (ComputeIsEquationInBatch(items, connection.equation_high)) {
      applied[connection.equation_high] -= weight * value_of(connection.equation_low);
    }
  });
  const EquationArrays& record = arrays.equation_arrays;
  VisitMaterialFacesOfBlocks(record, loaded_blocks, [&](std::uint32_t face) {
    const std::uint32_t low = record.material_face_end_low[face];
    const std::uint32_t high = record.material_face_end_high[face];
    if (low == kNoEquation || high == kNoEquation) {
      return;
    }
    const double weight = record.material_face_coefficients[face].flow_per_pressure;
    if (ComputeIsEquationInBatch(items, low)) {
      applied[low] -= weight * value_of(high);
    }
    if (ComputeIsEquationInBatch(items, high)) {
      applied[high] -= weight * value_of(low);
    }
  });
}

// For this file only: what the sweeps of one pass in the batched layout share. The diagonals of rung 0 are kept, as the
// bits of doubles, in air_pocket_keys from sweep 1 to sweep 3 (one entry for each equation): the pass in one piece
// makes them again at each stage, and a batch needs those of the equations around its range, which the other batches
// write.
struct BatchedPass {
  const LadderPass* pass = nullptr;
  SolveBatches* batches = nullptr;
  const double* volume_error = nullptr;
  std::uint64_t* diagonal_words = nullptr;
};

// For this file only: the diagonal of equation `equation_index` on rung 0, m3/(Pa s), kept by sweep 1.
double FindRungZeroDiagonal(const BatchedPass& run, std::uint32_t equation_index) {
  return std::bit_cast<double>(run.diagonal_words[equation_index]);
}

// For this file only: the diagonal of rung 0 of each equation of the batch, by the sums of its connections
// (block_partials holds them while the batch visits and is free after), kept as the bits of doubles in air_pocket_keys.
void ApplyDiagonalsOfBatch(
    const BatchedPass& run,
    const BatchItems& items,
    std::span<const grid::CellBlockIndex> loaded_blocks
) {
  const LadderPass& pass = *run.pass;
  ApplyRungZeroDiagonalsOfBatch(*pass.arrays, pass.connection_scale, loaded_blocks, items, pass.diagonals);
  for (std::uint32_t equation_index = items.first_equation; equation_index < items.end_equation; ++equation_index) {
    run.diagonal_words[equation_index] = std::bit_cast<std::uint64_t>(pass.diagonals[equation_index]);
  }
}

// For this file only: pass sweep 1 (stage 1, first part): checks the volume error of every equation of each batch, and
// writes the diagonal of rung 0 of each equation of the batch (ApplyDiagonalsOfBatch).
std::expected<void, PressureFailure> ApplyFirstSweep(const BatchedPass& run) {
  const LadderPass& pass = *run.pass;
  const PressureArrays& arrays = *pass.arrays;
  return ApplySweep(
      arrays,
      *run.batches,
      [&](const BatchItems& items,
          std::span<const grid::CellBlockIndex> loaded_blocks) -> std::expected<void, PressureFailure> {
        if (const std::expected<void, PressureFailure> checked =
                CheckInputErrorsAreFinite(pass, run.volume_error, items.first_equation, items.end_equation);
            !checked.has_value()) {
          return checked;
        }
        ApplyDiagonalsOfBatch(run, items, loaded_blocks);
        return {};
      }
  );
}

// For this file only: the correction that the weighted Jacobi pass down gives equation `equation_index` of rung 0: 0
// when the cell is not smoothed. Reads the volume error and the shares of the blobs (group_totals), so it can be asked
// for an equation of another batch.
double ComputeDownCorrectionOfEquation(const BatchedPass& run, std::uint32_t equation_index) {
  const LadderPass& pass = *run.pass;
  if (!ComputeIsSmoothed(pass, 0, equation_index)) {
    return 0.0;
  }
  return ComputeJacobiDownCorrection(
      ComputeErrorOfEquation(pass, run.volume_error, equation_index),
      FindRungZeroDiagonal(run, equation_index)
  );
}

// For this file only: the body of pass sweep 2 for one batch (stages 1 to 3 on rung 0): writes the error and the
// weighted Jacobi correction down of its equations (into the vectors of rung 0), applies the equations of rung 0 to the
// corrections of its equations and of the equations around them (computed again from the error and the diagonal, which
// every batch can read), and adds the remaining error of each equation into the error of its coarse cell on rung 1. A
// coarse cell's members lie in one block, so one batch adds all its terms, in ascending member. Requires: the errors of
// rung 1 are 0.
void ApplyDownOfBatch(
    const BatchedPass& run,
    const BatchItems& items,
    std::span<const grid::CellBlockIndex> loaded_blocks
) {
  const LadderPass& pass = *run.pass;
  double* coarse_errors = pass.errors + ComputeFirstPlaceOfRung(pass, 1);
  ApplyRungZeroEquationsOfBatch(
      pass,
      loaded_blocks,
      items,
      [&](std::uint32_t equation_index) {
        return FindRungZeroDiagonal(run, equation_index);
      },
      [&](std::uint32_t equation_index) {
        return ComputeDownCorrectionOfEquation(run, equation_index);
      },
      pass.diagonals
  );
  for (std::uint32_t equation_index = items.first_equation; equation_index < items.end_equation; ++equation_index) {
    const double error = ComputeErrorOfEquation(pass, run.volume_error, equation_index);
    pass.errors[equation_index] = error;
    pass.corrections[equation_index] = ComputeDownCorrectionOfEquation(run, equation_index);
    const std::uint32_t coarse_cell = FindCoarseCellOfCell(pass, 0, equation_index);
    if (coarse_cell != kNoCoarseCell) {
      coarse_errors[coarse_cell] += ComputeRemainingError(error, pass.diagonals[equation_index]);
    }
  }
}

// For this file only: pass sweep 2: ApplyDownOfBatch for each batch.
std::expected<void, PressureFailure> ApplySecondSweep(const BatchedPass& run) {
  return ApplySweep(
      *run.pass->arrays,
      *run.batches,
      [&](const BatchItems& items,
          std::span<const grid::CellBlockIndex> loaded_blocks) -> std::expected<void, PressureFailure> {
        ApplyDownOfBatch(run, items, loaded_blocks);
        return {};
      }
  );
}

// For this file only: the correction of equation `equation_index` of rung 0 before its weighted Jacobi pass up: the
// correction down (written by sweep 2) plus the correction of its coarse cell.
double ComputeSpreadCorrectionOfEquation(const LadderPass& pass, std::uint32_t equation_index) {
  const double* coarse_corrections = pass.corrections + ComputeFirstPlaceOfRung(pass, 1);
  const std::uint32_t coarse_cell = FindCoarseCellOfCell(pass, 0, equation_index);
  double correction = pass.corrections[equation_index];
  if (coarse_cell != kNoCoarseCell) {
    correction += coarse_corrections[coarse_cell];
  }
  return correction;
}

// For this file only: the body of pass sweep 3 for one batch (stage 5 on rung 0, then the check of stage 6): spreads
// the corrections of the coarse cells to its equations, applies the equations of rung 0 to the spread corrections of
// its equations and of the equations around them, makes the weighted Jacobi pass up, checks that the result is finite,
// and writes the result of its equations over their errors in the vector of rung 0 (the error of an equation is read
// only by the batch that holds it, and the corrections that the others read are not changed). Sweep 2 wrote the error
// of each equation (m3/s: the input less its sealed share), and the weighted Jacobi pass up reads that error; the
// remaining error (the error less the equations applied to the correction) only feeds rung 1, so it is not read here.
std::expected<void, PressureFailure>
ApplyUpOfBatch(const BatchedPass& run, const BatchItems& items, std::span<const grid::CellBlockIndex> loaded_blocks) {
  const LadderPass& pass = *run.pass;
  ApplyRungZeroEquationsOfBatch(
      pass,
      loaded_blocks,
      items,
      [&](std::uint32_t equation_index) {
        return FindRungZeroDiagonal(run, equation_index);
      },
      [&](std::uint32_t equation_index) {
        return ComputeSpreadCorrectionOfEquation(pass, equation_index);
      },
      pass.diagonals
  );
  for (std::uint32_t equation_index = items.first_equation; equation_index < items.end_equation; ++equation_index) {
    const double spread = ComputeSpreadCorrectionOfEquation(pass, equation_index);
    pass.errors[equation_index] = ComputeIsSmoothed(pass, 0, equation_index)
        ? ComputeJacobiUpCorrection(
              spread,
              pass.errors[equation_index],
              pass.diagonals[equation_index],
              FindRungZeroDiagonal(run, equation_index)
          )
        : spread;
  }
  return CheckCorrectionsAreFinite(pass, pass.errors, items.first_equation, items.end_equation);
}

// For this file only: pass sweep 3: ApplyUpOfBatch for each batch.
std::expected<void, PressureFailure> ApplyThirdSweep(const BatchedPass& run) {
  return ApplySweep(
      *run.pass->arrays,
      *run.batches,
      [&](const BatchItems& items,
          std::span<const grid::CellBlockIndex> loaded_blocks) -> std::expected<void, PressureFailure> {
        return ApplyUpOfBatch(run, items, loaded_blocks);
      }
  );
}

// For this file only: pass sweep 4 (the rest of stage 6): each batch removes the mean of its blob from the result of
// each of its equations, when the blob is kSealed, and leaves the correction in the vector of rung 0.
std::expected<void, PressureFailure> ApplyFourthSweep(const BatchedPass& run) {
  const LadderPass& pass = *run.pass;
  return ApplySweep(
      *pass.arrays,
      *run.batches,
      [&](const BatchItems& items,
          std::span<const grid::CellBlockIndex> /*loaded_blocks*/) -> std::expected<void, PressureFailure> {
        for (std::uint32_t equation_index = items.first_equation; equation_index < items.end_equation;
             ++equation_index) {
          pass.corrections[equation_index] = ComputeResultOfEquation(pass, equation_index, pass.errors[equation_index]);
        }
        return {};
      }
  );
}

// For this file only: the pass in the batched layout on the CPU, in four sweeps: 1 the checks and the diagonals of
// rung 0, 2 rung 0 down, the whole rungs 1 and up on the processor (down, the direct solves, up), 3 rung 0 up and the
// finite check, 4 the removal of the means. The shares of the sealed blobs come between sweeps 1 and 2, and the means
// between 3 and 4, from the block partials and one tree sum, so they do not depend on the cut. The stages are those of
// ApplyPassOnCpu in one piece and the bytes are the same. The failure is the first one in ascending order, which a
// sweep that stops at its first failing batch meets first. Nothing is written to `pressure_change` before the last
// sweep has succeeded.
std::expected<void, PressureFailure>
ApplyPassOnCpuInBatches(const LadderPass& pass, SolveBatches& batches, const double* volume_error) {
  PressureArrays& arrays = *pass.arrays;
  const BatchedPass run = {
      .pass = &pass,
      .batches = &batches,
      .volume_error = volume_error,
      .diagonal_words = arrays.air_pocket_keys.data(),
  };
  if (const std::expected<void, PressureFailure> first = ApplyFirstSweep(run); !first.has_value()) {
    return first;
  }
  if (const std::expected<void, PressureFailure> shares = ApplySharesOfSealedBlobs(pass, volume_error);
      !shares.has_value()) {
    return shares;
  }
  if (pass.equation_count > 0) {
    double* coarse_errors = pass.errors + ComputeFirstPlaceOfRung(pass, 1);
    for (std::uint32_t coarse_cell = 0; coarse_cell < ComputeCellCountOfRung(pass, 1); ++coarse_cell) {
      coarse_errors[coarse_cell] = 0.0;
    }
  }
  if (const std::expected<void, PressureFailure> second = ApplySecondSweep(run); !second.has_value()) {
    return second;
  }
  for (std::uint32_t rung = 1; rung < pass.rung_count && pass.equation_count > 0; ++rung) {
    if (const std::expected<void, PressureFailure> down = ApplyPassDownAtRung(pass, rung); !down.has_value()) {
      return down;
    }
  }
  for (std::uint32_t rung = pass.equation_count > 0 ? pass.rung_count : 0; rung > 1; --rung) {
    ApplyPassUpAtRung(pass, rung - 1);
  }
  if (const std::expected<void, PressureFailure> third = ApplyThirdSweep(run); !third.has_value()) {
    return third;
  }
  if (const std::expected<void, PressureFailure> means = ApplyMeansOfSealedBlobs(pass, pass.errors);
      !means.has_value()) {
    return means;
  }
  return ApplyFourthSweep(run);
}

// For this file only: the first check of every pass: the equations are the buffers' current build and the ladder was
// built for them.
std::expected<void, PressureFailure>
CheckStageOfPass(const PressureEquations& equations, const PressureBuffers& buffers) {
  const PressureArrays& arrays = ToPressureArrays(buffers);
  const bool is_stage_right = equations.arrays == &arrays.equation_arrays && ComputeAreEquationsCurrent(equations)
      && arrays.built_ladder.equations_build_number == equations.build_number;
  if (!is_stage_right) {
    return BuildFailure(PressureError::kWrongStageOrder, static_cast<double>(equations.build_number));
  }
  return {};
}

// For this file only: the last check of every pass: the arrays of the buffers that the pass uses hold every cell of the
// grid and every rung.
std::expected<void, PressureFailure>
CheckScratchOfPass(const PressureEquations& equations, const PressureBuffers& buffers) {
  const PressureArrays& arrays = ToPressureArrays(buffers);
  const std::uint32_t block_count = arrays.equation_arrays.cell_block_count;
  const RunOn run_on = buffers.run_on();
  const std::size_t cell_place_count = std::size_t{block_count} * grid::kCellPlacesPerBlock;
  const bool is_scratch_enough = arrays.block_partials.size() >= cell_place_count
      && arrays.group_totals.size() >= cell_place_count && arrays.equation_blob_destinations.size() >= cell_place_count
      && arrays.blob_labels.size() >= cell_place_count && arrays.first_partial_of_group.size() >= cell_place_count + 1
      && arrays.ladder_blob_ends.size() >= cell_place_count && arrays.ladder_terminal_cells.size() >= cell_place_count
      && (run_on == RunOn::kCpu
          || (arrays.connection_offsets.size() >= cell_place_count + 1
              && arrays.equation_blob_order.size() >= cell_place_count && arrays.order_buffers.has_value()
              && arrays.order_buffers->max_count() >= cell_place_count));
  if (!is_scratch_enough) {
    return BuildFailure(PressureError::kBadInput);
  }
  const BuiltLadder& ladder = arrays.built_ladder;
  std::uint64_t vector_places_needed = equations.equation_count;
  if (ladder.rung_count > 1) {
    const LadderRung& top_rung = ladder.rungs[ladder.rung_count - 1];
    vector_places_needed += std::uint64_t{top_rung.first_cell} + top_rung.cell_count;
  }
  const std::size_t vector_places_held = std::min(arrays.ladder_corrections.size(), arrays.ladder_errors.size());
  if (vector_places_needed > vector_places_held) {
    return BuildNoRoomFailure(vector_places_needed, vector_places_held, sizeof(double));
  }
  return {};
}

// For this file only: what a call that runs in the batched layout checks before it reads or writes anything: the
// buffers' batches were cut for the equations' grid, the run is on the CPU and the arrays that hold the diagonals of
// rung 0 for the sweeps (air_pocket_keys) have a place for every cell. Succeeds at once for buffers in one piece.
// Fails: kRunOnCallFailed   the buffers are batched and on the GPU (the batched GPU layout is deferred, except the
//                           copies of solve_batches.h and FindMaterialBoundaries)
//        kWrongStageOrder   the batches were never cut (ApplySolveBatches not called, or its last call failed)
//        kWrongGridVersion  the batches were cut for another version of the grid than the equations' (magnitude: the
//                           cell blocks of the buffers' grid)
//        kBadInput          air_pocket_keys is too small for the grid's cell places (magnitude: the cell places)
std::expected<void, PressureFailure>
CheckBatchesOfLadder(const PressureEquations& equations, const PressureBuffers& buffers) {
  const SolveBatches* batches = FindSolveBatches(buffers);
  if (batches == nullptr) {
    return {};
  }
  if (buffers.run_on() != RunOn::kCpu) {
    return BuildFailure(PressureError::kRunOnCallFailed);
  }
  const PressureArrays& arrays = ToPressureArrays(buffers);
  const std::uint32_t block_count = arrays.equation_arrays.cell_block_count;
  if (batches->bound_grid_version().value == 0) {
    return BuildFailure(PressureError::kWrongStageOrder);
  }
  if (batches->bound_grid_version().value != equations.grid_version.value) {
    return BuildFailure(PressureError::kWrongGridVersion, static_cast<double>(block_count));
  }
  const std::size_t cell_place_count = std::size_t{block_count} * grid::kCellPlacesPerBlock;
  if (arrays.air_pocket_keys.size() < cell_place_count) {
    return BuildFailure(PressureError::kBadInput, static_cast<double>(cell_place_count));
  }
  return {};
}

// For this file only: the checks of ApplyPressureLadder before anything is read: the equations are the buffers' current
// build and the ladder was built for them, both arrays are bound to the equations' grid and on the CPU, and the arrays
// of the buffers that the pass uses hold every cell of the grid and every rung.
std::expected<void, PressureFailure> CheckInputsOfPass(
    const PressureEquations& equations,
    const grid::CellValues<double>& volume_error,
    const grid::CellValues<double>& pressure_change,
    const PressureBuffers& buffers
) {
  if (const std::expected<void, PressureFailure> staged = CheckStageOfPass(equations, buffers); !staged.has_value()) {
    return staged;
  }
  const PressureArrays& arrays = ToPressureArrays(buffers);
  const std::uint32_t block_count = arrays.equation_arrays.cell_block_count;
  const bool is_input_bound =
      volume_error.grid_version().value == equations.grid_version.value && volume_error.block_count() == block_count;
  const bool is_output_bound = pressure_change.grid_version().value == equations.grid_version.value
      && pressure_change.block_count() == block_count;
  if (!is_input_bound || !is_output_bound) {
    return BuildFailure(PressureError::kWrongGridVersion, static_cast<double>(block_count));
  }
  const RunOn run_on = buffers.run_on();
  const bool is_on_one_processor =
      ComputeCanRunOn(run_on) && volume_error.run_on() == run_on && pressure_change.run_on() == run_on;
  if (!is_on_one_processor) {
    return BuildFailure(PressureError::kRunOnCallFailed);
  }
  return CheckScratchOfPass(equations, buffers);
}

#if defined(FLUIDITY_HAS_GPU)

// ---- The GPU half: the launches of pressure/pressure_ladder_gpu.h in the order of the CPU half ----

// For this file only: the failure of a GPU call that did not end as kDone. A launch asks for no memory.
PressureFailure ToGpuFailure(RunOnCallStatus status) {
  return ToPressureFailure(ToBufferError(status), 0);
}

// For this file only: the result of a launch as the result of a stage.
std::expected<void, PressureFailure> CheckLaunch(RunOnCallStatus status) {
  if (status != RunOnCallStatus::kDone) {
    return std::unexpected(ToGpuFailure(status));
  }
  return {};
}

// For this file only: the result of a buffer call of base (a sort, a grouping or a prefix sum) as the result of a
// stage.
std::expected<void, PressureFailure> CheckBufferCall(const std::expected<void, BufferError>& called) {
  if (!called.has_value()) {
    return BuildBufferFailure(called.error());
  }
  return {};
}

// For this file only: how the stages of a pass on the GPU learn of a failure. kStandalone: the CPU half reads the
// status after each stage (the build and a pass that runs on its own). kInSolve: a pass inside a solve, which makes no
// read: a launch after each stage settles the stage's key into the solve's progress record. kFailureKey: the pass is
// launched again with the key of a failure, and every stage runs once with the key in the call.
enum class LadderPassMode : std::uint8_t {
  kStandalone,
  kInSolve,
  kFailureKey,
};

// For this file only: what one call on the GPU uses: the arguments of the launches, and the buffers' state (the status
// record, the failure and the counts) and table of the rungs, both on the GPU and kept in the buffers, so that no call
// allocates.
struct GpuRun {
  LadderGpuCall call{};
  Buffer<LadderGpuState>* state = nullptr;
  Buffer<LadderRung>* rung_table = nullptr;
  LadderPassMode mode = LadderPassMode::kStandalone;
};

// For this file only: the arrays every launch reads, from the buffers and the equations.
LadderStepArrays BuildGpuArrays(
    const PressureEquations& equations,
    PressureArrays& arrays,
    const double* connection_scale,
    const LadderRung* rungs
) {
  return {
      .equations = *equations.arrays,
      .blobs = arrays.blobs.data(),
      .connection_scale = connection_scale,
      .rungs = rungs,
      .own_weights = arrays.ladder_own_weights.data(),
      .connection_weights = arrays.ladder_connection_weights.data(),
      .connection_ends = arrays.ladder_connection_ends.data(),
      .member_lists = arrays.ladder_member_lists.data(),
      .coarse_cell_of_cell = arrays.ladder_coarse_cell_of_cell.data(),
      .blob_ends = arrays.ladder_blob_ends.data(),
      .terminal_cells = arrays.ladder_terminal_cells.data(),
      .high_end_lists = arrays.ladder_high_end_lists.data(),
      .high_end_starts = arrays.ladder_high_end_starts.data(),
      .direct_solve_factors = arrays.direct_solve_factors.data(),
  };
}

// For this file only: the call, the buffers' state (reset) and the buffers' table of the rungs, which the build writes
// (WriteRungTable) before its direct solves and every pass reads as the build left it.
std::expected<GpuRun, PressureFailure> BuildGpuRun(
    const PressureEquations& equations,
    PressureArrays& arrays,
    const double* connection_scale,
    LadderPassMode mode = LadderPassMode::kStandalone,
    ProgressRecord* progress = nullptr,
    std::uint64_t write_key = kNoFailureKey
) {
  if (arrays.ladder_launch_state.size() < 1 || arrays.ladder_rung_table.size() < kMaxLadderRungs) {
    return BuildFailure(PressureError::kBadInput);
  }
  GpuRun run = {.state = &arrays.ladder_launch_state, .rung_table = &arrays.ladder_rung_table, .mode = mode};
  run.call.arrays = BuildGpuArrays(equations, arrays, connection_scale, run.rung_table->data());
  run.call.progress = progress;
  run.call.write_key = write_key;
  if (const std::expected<void, PressureFailure> started = CheckLaunch(ResetLadderStateOnGpu(run.state->data()));
      !started.has_value()) {
    return std::unexpected(started.error());
  }
  return run;
}

// For this file only: copies the rung table of the ladder to the GPU, for the launches that read it.
std::expected<void, PressureFailure> WriteRungTable(const GpuRun& run, const BuiltLadder& ladder) {
  const std::expected<void, BufferError> written =
      WriteBuffer<LadderRung>(std::span<const LadderRung>(ladder.rungs.data(), kMaxLadderRungs), *run.rung_table);
  if (!written.has_value()) {
    return std::unexpected(ToPressureFailure(written.error(), kMaxLadderRungs * sizeof(LadderRung)));
  }
  return {};
}

// For this file only: reads the state of the call from the GPU. The copy waits for the GPU, so it also reports an error
// of the work before it.
std::expected<LadderGpuState, PressureFailure> ReadGpuState(const Buffer<LadderGpuState>& state) {
  LadderGpuState on_cpu;
  const std::expected<void, BufferError> read = ReadBuffer<LadderGpuState>(state, std::span(&on_cpu, 1));
  if (!read.has_value()) {
    return std::unexpected(ToPressureFailure(read.error(), kLadderGpuStateBytes));
  }
  return on_cpu;
}

// For this file only: reads entry `place` of a buffer of words on the GPU.
std::expected<std::uint32_t, PressureFailure> ReadWord(const Buffer<std::uint32_t>& words, std::size_t place) {
  std::uint32_t word = 0;
  const std::expected<void, BufferError> read = ReadBuffer<std::uint32_t>(words, place, std::span(&word, 1));
  if (!read.has_value()) {
    return std::unexpected(ToPressureFailure(read.error(), sizeof(std::uint32_t)));
  }
  return word;
}

// For this file only: one stage whose items offer failure keys: `launch(call, state)` runs; when the status record
// holds a key, the same launch runs again with that key in the call, and the item that holds it writes its failure to
// the state, which is the failure of the stage. The smallest key is the CPU half's first failure of the stage. In the
// modes of a pass inside a solve (LadderPassMode) the stage makes no read.
template <typename Launch>
std::expected<void, PressureFailure> ApplyStageOnGpu(GpuRun& run, Launch launch) {
  if (run.mode == LadderPassMode::kInSolve) {
    // Inside a solve: no read. The stage offers its key, and one launch settles it into the solve's record.
    if (const std::expected<void, PressureFailure> started = CheckLaunch(ResetLadderStatusOnGpu(run.state->data()));
        !started.has_value()) {
      return started;
    }
    if (const std::expected<void, PressureFailure> offered = CheckLaunch(launch(run.call, run.state->data()));
        !offered.has_value()) {
      return offered;
    }
    return CheckLaunch(SettleLadderStageOnGpu(run.call, run.state->data()));
  }
  if (run.mode == LadderPassMode::kFailureKey) {
    // The pass again with a key: the item of the key writes its failure to the state, which no stage resets.
    return CheckLaunch(launch(run.call, run.state->data()));
  }
  if (const std::expected<void, PressureFailure> started = CheckLaunch(ResetLadderStatusOnGpu(run.state->data()));
      !started.has_value()) {
    return started;
  }
  run.call.write_key = kNoFailureKey;
  if (const std::expected<void, PressureFailure> offered = CheckLaunch(launch(run.call, run.state->data()));
      !offered.has_value()) {
    return offered;
  }
  const std::expected<LadderGpuState, PressureFailure> offers = ReadGpuState(*run.state);
  if (!offers.has_value()) {
    return std::unexpected(offers.error());
  }
  const std::uint64_t failure_key = offers->status.failure_key;
  if (failure_key == kNoFailureKey) {
    return {};
  }
  if (failure_key == kInternalFaultFailureKey) {
    return BuildFailure(PressureError::kInternalFault);
  }
  run.call.write_key = failure_key;
  const std::expected<void, PressureFailure> written_launch = CheckLaunch(launch(run.call, run.state->data()));
  run.call.write_key = kNoFailureKey;
  if (!written_launch.has_value()) {
    return written_launch;
  }
  const std::expected<LadderGpuState, PressureFailure> written = ReadGpuState(*run.state);
  if (!written.has_value()) {
    return std::unexpected(written.error());
  }
  return std::unexpected(written->failure);
}

// For this file only: lists the equations by blob (a stable grouping by blob, as the equations' build does): the blob
// of each equation in equation_blob_destinations, the equations listed by blob in equation_blob_order, and
// first_partial_of_group[blob] the first position of each blob. Returns the work record the totals of the blobs use
// (BuildBlobWork), with `values` its values and block_partials its partials and group_totals its totals.
EquationGpuWork BuildBlobWork(PressureArrays& arrays) {
  return {
      .cell_equations = arrays.cell_equations.data(),
      .run_index = arrays.connection_offsets.data(),
      .blob_destinations = arrays.equation_blob_destinations.data(),
      .blob_order = arrays.equation_blob_order.data(),
      .first_of_group = arrays.first_partial_of_group.data(),
      .blobs = arrays.blobs.data(),
      .values = nullptr,
      .run_partials = arrays.block_partials.data(),
      .totals = arrays.group_totals.data(),
  };
}

std::expected<EquationGpuWork, PressureFailure> ListEquationsByBlobOnGpu(
    const PressureEquations& equations,
    PressureArrays& arrays,
    OrderBuffers& order_buffers,
    std::uint32_t blob_count
) {
  const EquationGpuWork work = BuildBlobWork(arrays);
  if (const std::expected<void, PressureFailure> keyed =
          CheckLaunch(WriteBlobDestinationsOnGpu(work, equations.equation_count));
      !keyed.has_value()) {
    return std::unexpected(keyed.error());
  }
  if (const std::expected<void, PressureFailure> grouped = CheckBufferCall(BuildGroupsByDestination(
          arrays.equation_blob_destinations,
          equations.equation_count,
          blob_count,
          arrays.first_partial_of_group,
          arrays.equation_blob_order,
          order_buffers
      ));
      !grouped.has_value()) {
    return std::unexpected(grouped.error());
  }
  return work;
}

// For this file only: everything one build on the GPU reads and writes, so the stages take one argument.
struct GpuLadderBuild {
  const PressureEquations* equations = nullptr;
  PressureArrays* arrays = nullptr;
  GpuRun* run = nullptr;
  OrderBuffers* order_buffers = nullptr;  // The buffers' own, checked present by the caller.
  const double* connection_scale = nullptr;  // By face place, on the GPU, or null for 1.
  std::uint32_t equation_count = 0;
  std::uint32_t connection_count = 0;
  std::uint32_t blob_count = 0;
  std::uint32_t block_count = 0;
  // The weights of the connections of rung 0 in the tail of ladder_connection_weights (free while rung 1 is built), and
  // the own weight of each equation in group_totals.
  double* weights_zero = nullptr;
  double* own_weights_zero = nullptr;
  // The pairs of rung 0 that blocking-material faces with two solved ends add beyond the connections (as
  // LadderBuild's): weights_zero holds connection_count + material_pair_count weights, and the ends of the pairs, as
  // ToConnectionKey(equation, equation), are in the tail of ladder_connection_ends.
  std::uint32_t material_pair_count = 0;
  std::uint64_t* material_pair_ends_zero = nullptr;
  // The blob of each cell of the rung just built, and the room for the blob of each cell of the next one.
  Buffer<std::uint32_t>* blob_of_cell = nullptr;
  Buffer<std::uint32_t>* blob_of_next_cell = nullptr;
  std::uint32_t next_first_cell = 0;
  std::uint32_t next_first_connection = 0;
  std::uint32_t next_first_member = 0;
  std::uint32_t terminal_cell_count = 0;
};

// For this file only: the prefix sum of the first `count` words of ladder_scan, in place.
std::expected<void, PressureFailure> ComputeScanOnGpu(const GpuLadderBuild& build, std::size_t count) {
  PressureArrays& arrays = *build.arrays;
  return CheckBufferCall(
      ComputeExclusivePrefixSum(arrays.ladder_scan, count, arrays.ladder_scan, *build.order_buffers)
  );
}

// For this file only: build stage 5 on the GPU. Numbers the coarse cells of rung 1 per cell block, as BuildRungOneCells
// does: the merge size level, the counts of the blocks, their prefix sum, the numbering.
std::expected<void, PressureFailure> BuildRungOneCellsOnGpu(GpuLadderBuild& build) {
  PressureArrays& arrays = *build.arrays;
  const GpuRun& run = *build.run;
  BuiltLadder& ladder = arrays.built_ladder;
  if (const std::expected<void, PressureFailure> reset = CheckLaunch(ResetLadderStateOnGpu(run.state->data()));
      !reset.has_value()) {
    return reset;
  }
  LadderRungOneCall call = {
      .tables = arrays.equation_arrays.tables,
      .cell_equations = arrays.cell_equations.data(),
      .first_equation_of_block = arrays.first_equation_of_block.data(),
      .block_count = build.block_count,
      .equation_count = build.equation_count,
      .blob_cell_count = arrays.curvature_cell_order.data(),
      .merge_size_level = kNoMergeSizeLevel,
  };
  if (const std::expected<void, PressureFailure> found = CheckLaunch(FindMergeSizeLevelOnGpu(call, run.state->data()));
      !found.has_value()) {
    return found;
  }
  const std::expected<LadderGpuState, PressureFailure> state = ReadGpuState(*run.state);
  if (!state.has_value()) {
    return std::unexpected(state.error());
  }
  call.merge_size_level = state->merge_size_level;
  if (const std::expected<void, PressureFailure> counted =
          CheckLaunch(WriteCoarseCountsOfBlocksOnGpu(call, arrays.connection_flags.data()));
      !counted.has_value()) {
    return counted;
  }
  if (const std::expected<void, PressureFailure> summed = CheckBufferCall(ComputeExclusivePrefixSum(
          arrays.connection_flags,
          build.block_count,
          arrays.crossed_piece_destinations,
          *build.order_buffers
      ));
      !summed.has_value()) {
    return summed;
  }
  const std::expected<std::uint32_t, PressureFailure> cell_count =
      ReadWord(arrays.crossed_piece_destinations, build.block_count);
  if (!cell_count.has_value()) {
    return std::unexpected(cell_count.error());
  }
  if (*cell_count > arrays.ladder_own_weights.size()) {
    return BuildNoRoomFailure(*cell_count, arrays.ladder_own_weights.size(), sizeof(double));
  }
  const LadderRungOneOutputs outputs = {
      .coarse_cell_of_equation = arrays.ladder_coarse_cell_of_cell.data(),
      .coarse_ids = arrays.air_pocket_order.data(),
      .coarse_blobs = arrays.blob_labels.data(),
  };
  if (const std::expected<void, PressureFailure> numbered =
          CheckLaunch(ApplyCoarseCellsOfBlocksOnGpu(call, arrays.crossed_piece_destinations.data(), outputs));
      !numbered.has_value()) {
    return numbered;
  }
  build.blob_of_cell = &arrays.blob_labels;
  build.blob_of_next_cell = &arrays.equation_blob_destinations;
  ladder.rungs[1] = {
      .first_cell = 0,
      .cell_count = *cell_count,
      .first_connection = 0,
      .connection_count = 0,
      .first_member = 0,
      .lower_cell_count = build.equation_count,
      .member_count = build.equation_count,
  };
  build.next_first_member = build.equation_count;
  return {};
}

// For this file only: build stage 9 on the GPU. Numbers the coarse cells of rung `rung` (2 and up) from the cells of
// the rung below, as BuildNextRungCells does, with the sorts, the prefix sums and the launches. Returns false, and
// writes nothing, when no cell continues.
std::expected<bool, PressureFailure> BuildNextRungCellsOnGpu(GpuLadderBuild& build, std::uint32_t rung) {
  PressureArrays& arrays = *build.arrays;
  const GpuRun& run = *build.run;
  BuiltLadder& ladder = arrays.built_ladder;
  const std::uint32_t lower_cell_count = ladder.rungs[rung - 1].cell_count;
  const std::uint32_t* blob_of_lower = build.blob_of_cell->data();
  if (const std::expected<void, PressureFailure> flagged =
          CheckLaunch(WriteContinuingFlagsOnGpu(run.call, blob_of_lower, lower_cell_count, arrays.ladder_scan.data()));
      !flagged.has_value()) {
    return std::unexpected(flagged.error());
  }
  if (const std::expected<void, PressureFailure> summed = ComputeScanOnGpu(build, lower_cell_count);
      !summed.has_value()) {
    return std::unexpected(summed.error());
  }
  const std::expected<std::uint32_t, PressureFailure> member_count = ReadWord(arrays.ladder_scan, lower_cell_count);
  if (!member_count.has_value()) {
    return std::unexpected(member_count.error());
  }
  if (*member_count == 0) {
    return false;
  }
  const std::uint32_t first_member = build.next_first_member;
  if (std::uint64_t{first_member} + lower_cell_count > arrays.ladder_coarse_cell_of_cell.size()) {
    return BuildNoRoomFailure(
        std::uint64_t{first_member} + lower_cell_count,
        arrays.ladder_coarse_cell_of_cell.size(),
        sizeof(std::uint32_t)
    );
  }
  std::uint32_t* continuing_cells = arrays.equation_blob_order.data();
  if (const std::expected<void, PressureFailure> listed =
          CheckLaunch(WriteContinuingCellsOnGpu(arrays.ladder_scan.data(), lower_cell_count, continuing_cells));
      !listed.has_value()) {
    return std::unexpected(listed.error());
  }
  const std::uint64_t* ids = arrays.air_pocket_order.data();
  if (const std::expected<void, PressureFailure> set = CheckLaunch(SetMergeSizeLevelOnGpu(run.state->data(), 0));
      !set.has_value()) {
    return std::unexpected(set.error());
  }
  if (const std::expected<void, PressureFailure> found =
          CheckLaunch(FindMergeSizeLevelOfRungOnGpu(ids, continuing_cells, *member_count, run.state->data()));
      !found.has_value()) {
    return std::unexpected(found.error());
  }
  const std::expected<LadderGpuState, PressureFailure> state = ReadGpuState(*run.state);
  if (!state.has_value()) {
    return std::unexpected(state.error());
  }
  std::uint64_t* merged_ids = arrays.connection_pairs.data();
  std::uint64_t* blob_keys = arrays.air_pocket_keys.data();
  if (const std::expected<void, PressureFailure> keyed = CheckLaunch(WriteMergedKeysOnGpu(
          ids,
          continuing_cells,
          blob_of_lower,
          *member_count,
          state->merge_size_level,
          merged_ids,
          blob_keys
      ));
      !keyed.has_value()) {
    return std::unexpected(keyed.error());
  }
  if (const std::expected<void, PressureFailure> first_ordered = CheckBufferCall(BuildStableOrder(
          arrays.connection_pairs,
          *member_count,
          nullptr,
          arrays.curvature_cell_destinations,
          *build.order_buffers
      ));
      !first_ordered.has_value()) {
    return std::unexpected(first_ordered.error());
  }
  if (const std::expected<void, PressureFailure> second_ordered = CheckBufferCall(BuildStableOrder(
          arrays.air_pocket_keys,
          *member_count,
          &arrays.curvature_cell_destinations,
          arrays.curvature_cell_order,
          *build.order_buffers
      ));
      !second_ordered.has_value()) {
    return std::unexpected(second_ordered.error());
  }
  const std::uint32_t* sorted_members = arrays.curvature_cell_order.data();
  if (const std::expected<void, PressureFailure> flagged = CheckLaunch(
          WriteNewCellFlagsOnGpu(merged_ids, blob_keys, sorted_members, *member_count, arrays.ladder_scan.data())
      );
      !flagged.has_value()) {
    return std::unexpected(flagged.error());
  }
  if (const std::expected<void, PressureFailure> summed = ComputeScanOnGpu(build, *member_count); !summed.has_value()) {
    return std::unexpected(summed.error());
  }
  const std::expected<std::uint32_t, PressureFailure> cell_count = ReadWord(arrays.ladder_scan, *member_count);
  if (!cell_count.has_value()) {
    return std::unexpected(cell_count.error());
  }
  if (std::uint64_t{build.next_first_cell} + *cell_count > arrays.ladder_own_weights.size()) {
    return BuildNoRoomFailure(
        std::uint64_t{build.next_first_cell} + *cell_count,
        arrays.ladder_own_weights.size(),
        sizeof(double)
    );
  }
  std::uint32_t* coarse_of_lower = arrays.ladder_coarse_cell_of_cell.data() + first_member;
  if (const std::expected<void, PressureFailure> filled =
          CheckLaunch(FillWordsOnGpu(coarse_of_lower, lower_cell_count, kNoCoarseCell));
      !filled.has_value()) {
    return std::unexpected(filled.error());
  }
  if (const std::expected<void, PressureFailure> numbered = CheckLaunch(ApplyNextRungCellsOnGpu(
          merged_ids,
          blob_keys,
          sorted_members,
          continuing_cells,
          arrays.ladder_scan.data(),
          *member_count,
          coarse_of_lower,
          arrays.air_pocket_order.data(),
          build.blob_of_next_cell->data()
      ));
      !numbered.has_value()) {
    return std::unexpected(numbered.error());
  }
  ladder.rungs[rung] = {
      .first_cell = build.next_first_cell,
      .cell_count = *cell_count,
      .first_connection = build.next_first_connection,
      .connection_count = 0,
      .first_member = first_member,
      .lower_cell_count = lower_cell_count,
      .member_count = *member_count,
  };
  std::swap(build.blob_of_cell, build.blob_of_next_cell);
  return true;
}

// For this file only: build stage 6 on the GPU. Lists the members of each coarse cell of rung `rung`, grouped by coarse
// cell, and writes the own weight of each coarse cell as the sum of its members' (one thread for each coarse cell).
std::expected<void, PressureFailure> ApplyMembersAndOwnWeightsOnGpu(GpuLadderBuild& build, std::uint32_t rung) {
  PressureArrays& arrays = *build.arrays;
  GpuRun& run = *build.run;
  const BuiltLadder& ladder = arrays.built_ladder;
  const LadderRung& this_rung = ladder.rungs[rung];
  const std::uint32_t* coarse_of_lower = arrays.ladder_coarse_cell_of_cell.data() + this_rung.first_member;
  const bool has_ended_cells = this_rung.member_count < this_rung.lower_cell_count;
  const std::uint32_t group_count = this_rung.cell_count + (has_ended_cells ? 1U : 0U);
  if (const std::expected<void, PressureFailure> keyed = CheckLaunch(WriteMemberDestinationsOnGpu(
          coarse_of_lower,
          this_rung.lower_cell_count,
          this_rung.cell_count,
          arrays.crossed_piece_destinations.data()
      ));
      !keyed.has_value()) {
    return keyed;
  }
  if (const std::expected<void, PressureFailure> grouped = CheckBufferCall(BuildGroupsByDestination(
          arrays.crossed_piece_destinations,
          this_rung.lower_cell_count,
          group_count,
          arrays.first_partial_of_group,
          arrays.crossed_piece_order,
          *build.order_buffers
      ));
      !grouped.has_value()) {
    return grouped;
  }
  std::uint32_t* member_list = arrays.ladder_member_lists.data() + this_rung.first_member;
  if (const std::expected<void, PressureFailure> copied =
          CheckLaunch(CopyWordsOnGpu(arrays.crossed_piece_order.data(), this_rung.member_count, member_list));
      !copied.has_value()) {
    return copied;
  }
  const double* own_weights_below =
      rung == 1 ? build.own_weights_zero : arrays.ladder_own_weights.data() + ladder.rungs[rung - 1].first_cell;
  return ApplyStageOnGpu(run, [&](const LadderGpuCall& call, LadderGpuState* state) {
    return ApplyCoarseOwnWeightsOnGpu(
        call,
        member_list,
        arrays.first_partial_of_group.data(),
        own_weights_below,
        build.blob_of_cell->data(),
        this_rung.first_cell,
        this_rung.cell_count,
        state
    );
  });
}

// For this file only: build stage 7 on the GPU. Writes the connections of rung `rung`: the key of each lower
// connection, a stable order by key, the groups of equal keys, and one thread for each group that sums its lower
// connections in that order. Then lists the connections of the rung by their high end for the gathers of a cell.
// NOLINTBEGIN(readability-function-cognitive-complexity): a chain of launches, each checked; one function for each
// would pass the same dozen arrays.
std::expected<void, PressureFailure> ApplyCoarseConnectionsOfRungOnGpu(GpuLadderBuild& build, std::uint32_t rung) {
  PressureArrays& arrays = *build.arrays;
  GpuRun& run = *build.run;
  BuiltLadder& ladder = arrays.built_ladder;
  LadderRung& this_rung = ladder.rungs[rung];
  const bool is_lower_rung_zero = rung == 1;
  const std::uint32_t lower_connection_count =
      is_lower_rung_zero ? build.connection_count + build.material_pair_count : ladder.rungs[rung - 1].connection_count;
  const std::uint32_t lower_first_connection = is_lower_rung_zero ? 0 : ladder.rungs[rung - 1].first_connection;
  const std::uint32_t* coarse_of_lower = arrays.ladder_coarse_cell_of_cell.data() + this_rung.first_member;
  // On rung 0 the ends of the connections are the connections' own; `lower_ends` holds the ends of the pairs that the
  // blocking-material faces add after them.
  const std::uint64_t* lower_ends = is_lower_rung_zero ? build.material_pair_ends_zero
                                                       : arrays.ladder_connection_ends.data() + lower_first_connection;
  const double* weights_below =
      is_lower_rung_zero ? build.weights_zero : arrays.ladder_connection_weights.data() + lower_first_connection;
  std::uint32_t group_count = 0;
  std::uint32_t kept_count = 0;
  if (lower_connection_count > 0) {
    if (const std::expected<void, PressureFailure> keyed = CheckLaunch(WriteCoarseConnectionKeysOnGpu(
            run.call,
            is_lower_rung_zero ? LowerRung::kRungZero : LowerRung::kAboveRungZero,
            lower_ends,
            coarse_of_lower,
            lower_connection_count,
            arrays.connection_pairs.data()
        ));
        !keyed.has_value()) {
      return keyed;
    }
    if (const std::expected<void, PressureFailure> ordered = CheckBufferCall(BuildStableOrder(
            arrays.connection_pairs,
            lower_connection_count,
            nullptr,
            arrays.crossed_piece_order,
            *build.order_buffers
        ));
        !ordered.has_value()) {
      return ordered;
    }
    if (const std::expected<void, PressureFailure> reset = CheckLaunch(ResetLadderStateOnGpu(run.state->data()));
        !reset.has_value()) {
      return reset;
    }
    if (const std::expected<void, PressureFailure> found = CheckLaunch(FindKeptCountOnGpu(
            arrays.connection_pairs.data(),
            arrays.crossed_piece_order.data(),
            lower_connection_count,
            run.state->data()
        ));
        !found.has_value()) {
      return found;
    }
    const std::expected<LadderGpuState, PressureFailure> state = ReadGpuState(*run.state);
    if (!state.has_value()) {
      return std::unexpected(state.error());
    }
    kept_count = state->kept_count;
  }
  if (kept_count > 0) {
    if (const std::expected<void, PressureFailure> flagged = CheckLaunch(WriteGroupHeadFlagsOnGpu(
            arrays.connection_pairs.data(),
            arrays.crossed_piece_order.data(),
            kept_count,
            lower_connection_count,
            arrays.ladder_scan.data()
        ));
        !flagged.has_value()) {
      return flagged;
    }
    if (const std::expected<void, PressureFailure> summed = ComputeScanOnGpu(build, lower_connection_count);
        !summed.has_value()) {
      return summed;
    }
    const std::expected<std::uint32_t, PressureFailure> groups = ReadWord(arrays.ladder_scan, lower_connection_count);
    if (!groups.has_value()) {
      return std::unexpected(groups.error());
    }
    group_count = *groups;
    const std::size_t room = arrays.ladder_connection_weights.size() - this_rung.first_connection;
    if (group_count > room) {
      return BuildNoRoomFailure(
          arrays.ladder_connection_weights.size() + 1,
          arrays.ladder_connection_weights.size(),
          sizeof(double)
      );
    }
    if (const std::expected<void, PressureFailure> started = CheckLaunch(WriteGroupStartsOnGpu(
            arrays.ladder_scan.data(),
            lower_connection_count,
            arrays.crossed_piece_destinations.data()
        ));
        !started.has_value()) {
      return started;
    }
    if (const std::expected<void, PressureFailure> summed = ApplyStageOnGpu(
            run,
            [&](const LadderGpuCall& call, LadderGpuState* state) {
              return ApplyCoarseConnectionsOnGpu(
                  call,
                  weights_below,
                  arrays.crossed_piece_order.data(),
                  arrays.connection_pairs.data(),
                  build.blob_of_cell->data(),
                  arrays.crossed_piece_destinations.data(),
                  group_count,
                  kept_count,
                  this_rung.first_connection,
                  state
              );
            }
        );
        !summed.has_value()) {
      return summed;
    }
  }
  this_rung.connection_count = group_count;
  build.next_first_connection = this_rung.first_connection + group_count;
  // The connections of each cell where it is the high end, listed ascending, and where each cell's list starts.
  std::uint32_t* starts = arrays.ladder_high_end_starts.data() + ToHighEndStartOffset(rung, this_rung.first_cell);
  if (group_count == 0) {
    return CheckLaunch(FillWordsOnGpu(starts, std::uint64_t{this_rung.cell_count} + 1, 0));
  }
  if (const std::expected<void, PressureFailure> keyed = CheckLaunch(WriteHighEndDestinationsOnGpu(
          run.call,
          this_rung.first_connection,
          group_count,
          arrays.crossed_piece_destinations.data()
      ));
      !keyed.has_value()) {
    return keyed;
  }
  if (const std::expected<void, PressureFailure> grouped = CheckBufferCall(BuildGroupsByDestination(
          arrays.crossed_piece_destinations,
          group_count,
          this_rung.cell_count,
          arrays.first_partial_of_group,
          arrays.crossed_piece_order,
          *build.order_buffers
      ));
      !grouped.has_value()) {
    return grouped;
  }
  if (const std::expected<void, PressureFailure> listed = CheckLaunch(CopyWordsOnGpu(
          arrays.crossed_piece_order.data(),
          group_count,
          arrays.ladder_high_end_lists.data() + this_rung.first_connection
      ));
      !listed.has_value()) {
    return listed;
  }
  return CheckLaunch(
      CopyWordsOnGpu(arrays.first_partial_of_group.data(), std::uint64_t{this_rung.cell_count} + 1, starts)
  );
}
// NOLINTEND(readability-function-cognitive-complexity)

// For this file only: build stage 8 on the GPU. Finds the blobs that have at most kMaxDirectSolveCells cells on rung
// `rung` and lists their cells: the cells of the rung grouped by blob (ascending cell in each blob), then one thread
// for each blob that ends.
std::expected<void, PressureFailure> ApplyTerminalBlobsOfRungOnGpu(GpuLadderBuild& build, std::uint32_t rung) {
  PressureArrays& arrays = *build.arrays;
  const GpuRun& run = *build.run;
  const LadderRung& this_rung = arrays.built_ladder.rungs[rung];
  if (const std::expected<void, PressureFailure> grouped = CheckBufferCall(BuildGroupsByDestination(
          *build.blob_of_cell,
          this_rung.cell_count,
          build.blob_count,
          arrays.first_partial_of_group,
          arrays.crossed_piece_order,
          *build.order_buffers
      ));
      !grouped.has_value()) {
    return grouped;
  }
  if (const std::expected<void, PressureFailure> counted = CheckLaunch(
          WriteTerminalCountsOnGpu(arrays.first_partial_of_group.data(), build.blob_count, arrays.ladder_scan.data())
      );
      !counted.has_value()) {
    return counted;
  }
  if (const std::expected<void, PressureFailure> summed = ComputeScanOnGpu(build, build.blob_count);
      !summed.has_value()) {
    return summed;
  }
  const std::expected<std::uint32_t, PressureFailure> listed = ReadWord(arrays.ladder_scan, build.blob_count);
  if (!listed.has_value()) {
    return std::unexpected(listed.error());
  }
  const std::uint64_t listed_count = std::uint64_t{build.terminal_cell_count} + *listed;
  if (listed_count > arrays.ladder_terminal_cells.size()) {
    return BuildNoRoomFailure(listed_count, arrays.ladder_terminal_cells.size(), sizeof(std::uint32_t));
  }
  if (const std::expected<void, PressureFailure> ended = CheckLaunch(ApplyTerminalBlobsOnGpu(
          run.call,
          arrays.first_partial_of_group.data(),
          arrays.crossed_piece_order.data(),
          arrays.ladder_scan.data(),
          build.blob_count,
          rung,
          build.terminal_cell_count
      ));
      !ended.has_value()) {
    return ended;
  }
  build.terminal_cell_count = static_cast<std::uint32_t>(listed_count);
  return {};
}

// For this file only: the stages that finish one rung once its cells are numbered, on the GPU.
std::expected<void, PressureFailure> FinishRungOnGpu(GpuLadderBuild& build, std::uint32_t rung) {
  PressureArrays& arrays = *build.arrays;
  const LadderRung& this_rung = arrays.built_ladder.rungs[rung];
  if (const std::expected<void, PressureFailure> done = ApplyMembersAndOwnWeightsOnGpu(build, rung);
      !done.has_value()) {
    return done;
  }
  build.next_first_cell = this_rung.first_cell + this_rung.cell_count;
  build.next_first_member = this_rung.first_member + this_rung.lower_cell_count;
  if (const std::expected<void, PressureFailure> done = ApplyCoarseConnectionsOfRungOnGpu(build, rung);
      !done.has_value()) {
    return done;
  }
  return ApplyTerminalBlobsOfRungOnGpu(build, rung);
}

// For this file only: build stage 10 on the GPU. Gives out the direct-solve room in ascending blob index, with prefix
// sums of the values of each factor, then one thread for each blob builds and factors its matrix.
std::expected<void, PressureFailure> BuildDirectSolvesOnGpu(const GpuLadderBuild& build) {
  PressureArrays& arrays = *build.arrays;
  GpuRun& run = *build.run;
  BuiltLadder& ladder = arrays.built_ladder;
  const auto room = static_cast<std::uint32_t>(std::min<std::size_t>(arrays.direct_solve_factors.size(), 0xFFFFFFFFU));
  if (const std::expected<void, PressureFailure> counted =
          CheckLaunch(WriteFactorValueCountsOnGpu(run.call, build.blob_count, arrays.ladder_scan.data()));
      !counted.has_value()) {
    return counted;
  }
  if (const std::expected<void, PressureFailure> summed = CheckBufferCall(ComputeExclusivePrefixSum(
          arrays.ladder_scan,
          build.blob_count,
          arrays.connection_offsets,
          *build.order_buffers
      ));
      !summed.has_value()) {
    return summed;
  }
  if (const std::expected<void, PressureFailure> reset = CheckLaunch(ResetLadderStateOnGpu(run.state->data()));
      !reset.has_value()) {
    return reset;
  }
  if (const std::expected<void, PressureFailure> fitted = CheckLaunch(ApplyFactorRoomOnGpu(
          run.call,
          arrays.ladder_scan.data(),
          arrays.connection_offsets.data(),
          room,
          build.blob_count,
          arrays.first_partial_of_group.data(),
          run.state->data()
      ));
      !fitted.has_value()) {
    return fitted;
  }
  const std::expected<LadderGpuState, PressureFailure> state = ReadGpuState(*run.state);
  if (!state.has_value()) {
    return std::unexpected(state.error());
  }
  if (const std::expected<void, PressureFailure> summed = CheckBufferCall(ComputeExclusivePrefixSum(
          arrays.first_partial_of_group,
          build.blob_count,
          arrays.crossed_piece_destinations,
          *build.order_buffers
      ));
      !summed.has_value()) {
    return summed;
  }
  const std::expected<std::uint32_t, PressureFailure> used =
      ReadWord(arrays.crossed_piece_destinations, build.blob_count);
  if (!used.has_value()) {
    return std::unexpected(used.error());
  }
  if (const std::expected<void, PressureFailure> placed = CheckLaunch(WriteFactorOffsetsOnGpu(
          run.call,
          arrays.ladder_scan.data(),
          arrays.connection_offsets.data(),
          arrays.crossed_piece_destinations.data(),
          room,
          build.blob_count
      ));
      !placed.has_value()) {
    return placed;
  }
  const std::uint32_t blob_count = build.blob_count;
  if (const std::expected<void, PressureFailure> factored = ApplyStageOnGpu(
          run,
          [blob_count](const LadderGpuCall& call, LadderGpuState* factor_state) {
            return ApplyBlobFactorsOnGpu(call, blob_count, factor_state);
          }
      );
      !factored.has_value()) {
    return factored;
  }
  ladder.blobs_without_direct_solve = state->blobs_without_direct_solve;
  ladder.direct_solve_values_used = *used;
  return {};
}

// For this file only: the stages after the checks, on the GPU: rung 0, rung 1, the rungs above and the direct solves.
// Returns the rung count, rung 0 included.
// For this file only: build stage 3a on the GPU. Counts the pairs of rung 0 that the blocking-material faces with two
// solved ends add beyond the connections (a launch of flags and their prefix sum, as CountMaterialOnlyPairs counts
// them), checks that the room of ladder_connection_weights still holds twice the pairs, and points the weights and ends
// of rung 0 at their tails. Without faces it changes nothing.
std::expected<void, PressureFailure> BuildMaterialPairsOnGpu(GpuLadderBuild& build) {
  PressureArrays& arrays = *build.arrays;
  const std::uint32_t face_count = arrays.equation_arrays.material_face_count;
  if (face_count == 0) {
    return {};
  }
  if (arrays.ladder_scan.size() < std::size_t{face_count} + 1) {
    return BuildNoRoomFailure(std::uint64_t{face_count} + 1, arrays.ladder_scan.size(), sizeof(std::uint32_t));
  }
  if (const std::expected<void, PressureFailure> flagged =
          CheckLaunch(WriteMaterialPairFlagsOnGpu(build.run->call, arrays.ladder_scan.data()));
      !flagged.has_value()) {
    return flagged;
  }
  if (const std::expected<void, PressureFailure> summed = ComputeScanOnGpu(build, face_count); !summed.has_value()) {
    return summed;
  }
  const std::expected<std::uint32_t, PressureFailure> pairs = ReadWord(arrays.ladder_scan, face_count);
  if (!pairs.has_value()) {
    return std::unexpected(pairs.error());
  }
  build.material_pair_count = *pairs;
  const std::size_t room = arrays.ladder_connection_weights.size();
  const std::uint64_t pair_count = std::uint64_t{build.connection_count} + build.material_pair_count;
  if (room < 2 * pair_count || arrays.ladder_connection_ends.size() < room) {
    return BuildNoRoomFailure(2 * pair_count, room, sizeof(double));
  }
  build.weights_zero = arrays.ladder_connection_weights.data() + (room - pair_count);
  build.material_pair_ends_zero =
      arrays.ladder_connection_ends.data() + (arrays.ladder_connection_ends.size() - build.material_pair_count);
  return {};
}

// For this file only: build stage 3b on the GPU. Writes the pairs of rung 0 after the connections, from the prefix sum
// of the flags that BuildMaterialPairsOnGpu left in ladder_scan (the connections' weights already hold g of the faces
// on their pieces, and the own weights that of the faces with one solved end).
std::expected<void, PressureFailure> WriteMaterialPairsOfRungZeroOnGpu(const GpuLadderBuild& build) {
  if (build.material_pair_count == 0) {
    return {};
  }
  PressureArrays& arrays = *build.arrays;
  return CheckLaunch(WriteMaterialPairsOnGpu(
      build.run->call,
      arrays.ladder_scan.data(),
      build.weights_zero,
      build.material_pair_ends_zero
  ));
}

std::expected<int, PressureFailure> BuildRungsOnGpu(GpuLadderBuild& build) {
  PressureArrays& arrays = *build.arrays;
  GpuRun& run = *build.run;
  BuiltLadder& ladder = arrays.built_ladder;
  ladder.rungs[0] = {.cell_count = build.equation_count, .connection_count = build.connection_count};
  ladder.blob_count = build.blob_count;
  ladder.connection_scale = nullptr;
  if (build.equation_count == 0) {
    ladder.rung_count = 1;
    return 1;
  }
  if (const std::expected<void, PressureFailure> cleared =
          CheckLaunch(WriteEmptyBlobEndsOnGpu(run.call, build.blob_count));
      !cleared.has_value()) {
    return std::unexpected(cleared.error());
  }
  // The room of the material-only pairs is checked before the scales, as the CPU checks every room first (CheckInputs).
  if (const std::expected<void, PressureFailure> counted = BuildMaterialPairsOnGpu(build); !counted.has_value()) {
    return std::unexpected(counted.error());
  }
  if (build.connection_scale != nullptr) {
    if (const std::expected<void, PressureFailure> checked = ApplyStageOnGpu(run, CheckScalesOnGpu);
        !checked.has_value()) {
      return std::unexpected(checked.error());
    }
  }
  if (const std::expected<void, PressureFailure> weighed =
          CheckLaunch(WriteRungZeroWeightsOnGpu(run.call, build.weights_zero, build.own_weights_zero));
      !weighed.has_value()) {
    return std::unexpected(weighed.error());
  }
  if (const std::expected<void, PressureFailure> paired = WriteMaterialPairsOfRungZeroOnGpu(build);
      !paired.has_value()) {
    return std::unexpected(paired.error());
  }
  // The equations of each blob counted: the grouping by blob, its group sizes in curvature_cell_order.
  const std::expected<EquationGpuWork, PressureFailure> listed =
      ListEquationsByBlobOnGpu(*build.equations, arrays, *build.order_buffers, build.blob_count);
  if (!listed.has_value()) {
    return std::unexpected(listed.error());
  }
  if (const std::expected<void, PressureFailure> counted = CheckLaunch(WriteGroupCountsOnGpu(
          arrays.first_partial_of_group.data(),
          build.blob_count,
          arrays.curvature_cell_order.data()
      ));
      !counted.has_value()) {
    return std::unexpected(counted.error());
  }
  const std::uint32_t* counts_of_blobs = arrays.curvature_cell_order.data();
  if (const std::expected<void, PressureFailure> checked = ApplyStageOnGpu(
          run,
          [counts_of_blobs](const LadderGpuCall& call, LadderGpuState* state) {
            return CheckSmoothedDiagonalsOnGpu(call, counts_of_blobs, state);
          }
      );
      !checked.has_value()) {
    return std::unexpected(checked.error());
  }
  if (const std::expected<void, PressureFailure> built = BuildRungOneCellsOnGpu(build); !built.has_value()) {
    return std::unexpected(built.error());
  }
  if (const std::expected<void, PressureFailure> done = FinishRungOnGpu(build, 1); !done.has_value()) {
    return std::unexpected(done.error());
  }
  std::uint32_t last_rung = 1;
  while (true) {
    const std::uint32_t rung = last_rung + 1;
    if (rung >= kMaxLadderRungs) {
      return BuildFailure(PressureError::kInternalFault, static_cast<double>(rung));
    }
    const std::expected<bool, PressureFailure> is_built = BuildNextRungCellsOnGpu(build, rung);
    if (!is_built.has_value()) {
      return std::unexpected(is_built.error());
    }
    if (!*is_built) {
      break;
    }
    if (const std::expected<void, PressureFailure> done = FinishRungOnGpu(build, rung); !done.has_value()) {
      return std::unexpected(done.error());
    }
    last_rung = rung;
  }
  if (const std::expected<void, PressureFailure> written = WriteRungTable(run, ladder); !written.has_value()) {
    return std::unexpected(written.error());
  }
  if (const std::expected<void, PressureFailure> solved = BuildDirectSolvesOnGpu(build); !solved.has_value()) {
    return std::unexpected(solved.error());
  }
  ladder.rung_count = last_rung + 1;
  return static_cast<int>(ladder.rung_count);
}

// For this file only: the whole build on the GPU after the checks of CheckInputs.
std::expected<int, PressureFailure> BuildPressureLadderOnGpu(
    const PressureEquations& equations,
    const grid::FaceValues<double>* connection_scale,
    PressureArrays& arrays
) {
  const double* scale = connection_scale != nullptr ? connection_scale->data() : nullptr;
  std::expected<GpuRun, PressureFailure> run = BuildGpuRun(equations, arrays, scale);
  if (!run.has_value()) {
    return std::unexpected(run.error());
  }
  if (!arrays.order_buffers.has_value()) {
    return BuildFailure(PressureError::kInternalFault);
  }
  GpuLadderBuild build;
  build.equations = &equations;
  build.arrays = &arrays;
  build.run = &*run;
  build.order_buffers = &*arrays.order_buffers;
  build.connection_scale = scale;
  build.equation_count = equations.equation_count;
  build.connection_count = equations.connection_count;
  build.blob_count = static_cast<std::uint32_t>(equations.blobs.size());
  build.block_count = arrays.equation_arrays.cell_block_count;
  build.weights_zero =
      arrays.ladder_connection_weights.data() + (arrays.ladder_connection_weights.size() - equations.connection_count);
  build.material_pair_ends_zero = arrays.ladder_connection_ends.data() + arrays.ladder_connection_ends.size();
  build.own_weights_zero = arrays.group_totals.data();
  return BuildRungsOnGpu(build);
}

// For this file only: lists the equations by blob for the passes on the GPU: the blob of each equation, the equations
// by blob, the start of each blob's run and the run index of the blob totals (the sort, the grouping and the prefix sum
// of base, which wait for the GPU).
std::expected<void, PressureFailure> ApplyBlobListsOnGpu(
    const PressureEquations& equations,
    PressureArrays& arrays,
    OrderBuffers& order_buffers,
    std::uint32_t blob_count
) {
  const std::uint32_t equation_count = equations.equation_count;
  std::expected<EquationGpuWork, PressureFailure> work =
      ListEquationsByBlobOnGpu(equations, arrays, order_buffers, blob_count);
  if (!work.has_value()) {
    return std::unexpected(work.error());
  }
  if (const std::expected<void, PressureFailure> marked = CheckLaunch(MarkBlobRunsOnGpu(*work, equation_count));
      !marked.has_value()) {
    return marked;
  }
  return CheckBufferCall(
      ComputeExclusivePrefixSum(arrays.connection_offsets, equation_count, arrays.connection_offsets, order_buffers)
  );
}

// For this file only: the stages of one pass on the GPU in the mode of `run`, after the checks of CheckInputsOfPass. In
// the mode kStandalone the pass lists the equations by blob itself; in the other two the lists are the ones
// BuildBlobListsOfLadderPasses made.
// NOLINTBEGIN(readability-function-cognitive-complexity): a chain of launches, each checked; one function for each
// would pass the same dozen arrays.
std::expected<void, PressureFailure> ApplyPassStagesOnGpu(
    const PressureEquations& equations,
    const double* volume_errors,
    double* pressure_change,
    PressureArrays& arrays,
    GpuRun& run
) {
  if (!arrays.order_buffers.has_value()) {
    return BuildFailure(PressureError::kInternalFault);
  }
  OrderBuffers& order_buffers = *arrays.order_buffers;
  const BuiltLadder& ladder = arrays.built_ladder;
  const std::uint32_t equation_count = equations.equation_count;
  const std::uint32_t rung_count = ladder.rung_count;
  const auto blob_count = static_cast<std::uint32_t>(equations.blobs.size());
  const std::uint32_t cell_place_count = arrays.equation_arrays.cell_block_count * grid::kCellPlacesPerBlock;
  double* corrections = arrays.ladder_corrections.data();
  double* errors = arrays.ladder_errors.data();
  double* diagonals = arrays.block_partials.data();
  double* applied = arrays.group_totals.data();
  if (equation_count == 0) {
    return CheckLaunch(WriteResultsOnGpu(run.call, applied, cell_place_count, corrections, pressure_change));
  }
  // Pass stage 1: the volume errors are finite, the total of each blob, the share of each sealed blob, the input
  // errors.
  if (const std::expected<void, PressureFailure> checked = ApplyStageOnGpu(
          run,
          [volume_errors](const LadderGpuCall& call, LadderGpuState* state) {
            return CheckInputErrorsOnGpu(call, volume_errors, state);
          }
      );
      !checked.has_value()) {
    return checked;
  }
  EquationGpuWork work = BuildBlobWork(arrays);
  if (run.mode == LadderPassMode::kStandalone) {
    if (const std::expected<void, PressureFailure> listed =
            ApplyBlobListsOnGpu(equations, arrays, order_buffers, blob_count);
        !listed.has_value()) {
      return listed;
    }
  }
  work.values = corrections;
  if (const std::expected<void, PressureFailure> valued =
          CheckLaunch(WriteVolumeErrorValuesOnGpu(run.call, volume_errors, work.values));
      !valued.has_value()) {
    return valued;
  }
  if (const std::expected<void, PressureFailure> totalled =
          CheckLaunch(ApplyBlobTotalsOnGpu(work, equation_count, blob_count));
      !totalled.has_value()) {
    return totalled;
  }
  if (const std::expected<void, PressureFailure> shared = ApplyStageOnGpu(
          run,
          [blob_count, applied](const LadderGpuCall& call, LadderGpuState* state) {
            return ApplyBlobMeansOnGpu(call, BlobMeanKind::kInputShare, blob_count, applied, state);
          }
      );
      !shared.has_value()) {
    return shared;
  }
  if (const std::expected<void, PressureFailure> input =
          CheckLaunch(WriteInputErrorsOnGpu(run.call, volume_errors, applied, errors));
      !input.has_value()) {
    return input;
  }
  const std::uint32_t* first_of_equations_by_blob = arrays.first_partial_of_group.data();
  const auto place_of_rung = [&](std::uint32_t rung) {
    return rung == 0 ? std::uint32_t{0} : equation_count + ladder.rungs[rung].first_cell;
  };
  const auto cell_count_of_rung = [&](std::uint32_t rung) {
    return rung == 0 ? equation_count : ladder.rungs[rung].cell_count;
  };
  // Pass stages 2 to 4: down, rung by rung.
  for (std::uint32_t rung = 0; rung < rung_count; ++rung) {
    const std::uint32_t cell_count = cell_count_of_rung(rung);
    const std::uint32_t place = place_of_rung(rung);
    if (const std::expected<void, PressureFailure> diagonal =
            CheckLaunch(WriteDiagonalsOnGpu(run.call, rung, cell_count, diagonals));
        !diagonal.has_value()) {
      return diagonal;
    }
    if (const std::expected<void, PressureFailure> down = CheckLaunch(ApplyDownCorrectionsOnGpu(
            run.call,
            rung_count,
            rung,
            cell_count,
            first_of_equations_by_blob,
            errors + place,
            diagonals,
            corrections + place
        ));
        !down.has_value()) {
      return down;
    }
    if (const std::expected<void, PressureFailure> ended = ApplyStageOnGpu(
            run,
            [&](const LadderGpuCall& call, LadderGpuState* state) {
              return ApplyTerminalDownOnGpu(
                  call,
                  rung,
                  blob_count,
                  errors + place,
                  diagonals,
                  corrections + place,
                  state
              );
            }
        );
        !ended.has_value()) {
      return ended;
    }
    if (rung + 1 < rung_count) {
      if (const std::expected<void, PressureFailure> applied_down =
              CheckLaunch(WriteAppliedOnGpu(run.call, rung, cell_count, diagonals, corrections + place, applied));
          !applied_down.has_value()) {
        return applied_down;
      }
      if (const std::expected<void, PressureFailure> gathered = CheckLaunch(WriteCoarseErrorsOnGpu(
              run.call,
              rung + 1,
              cell_count_of_rung(rung + 1),
              errors + place,
              applied,
              errors + place_of_rung(rung + 1)
          ));
          !gathered.has_value()) {
        return gathered;
      }
    }
  }
  // Pass stage 5: up, rung by rung.
  for (std::uint32_t reverse_rung = rung_count; reverse_rung > 0; --reverse_rung) {
    const std::uint32_t rung = reverse_rung - 1;
    const std::uint32_t cell_count = cell_count_of_rung(rung);
    const std::uint32_t place = place_of_rung(rung);
    if (const std::expected<void, PressureFailure> diagonal =
            CheckLaunch(WriteDiagonalsOnGpu(run.call, rung, cell_count, diagonals));
        !diagonal.has_value()) {
      return diagonal;
    }
    if (rung + 1 < rung_count) {
      if (const std::expected<void, PressureFailure> spread = CheckLaunch(AddCoarseCorrectionsOnGpu(
              run.call,
              rung,
              cell_count,
              corrections + place_of_rung(rung + 1),
              corrections + place
          ));
          !spread.has_value()) {
        return spread;
      }
    }
    if (const std::expected<void, PressureFailure> applied_up =
            CheckLaunch(WriteAppliedOnGpu(run.call, rung, cell_count, diagonals, corrections + place, applied));
        !applied_up.has_value()) {
      return applied_up;
    }
    if (const std::expected<void, PressureFailure> smoothed = CheckLaunch(ApplyUpCorrectionsOnGpu(
            run.call,
            rung_count,
            rung,
            cell_count,
            first_of_equations_by_blob,
            errors + place,
            diagonals,
            applied,
            corrections + place
        ));
        !smoothed.has_value()) {
      return smoothed;
    }
    if (const std::expected<void, PressureFailure> ended = CheckLaunch(
            ApplyTerminalUpOnGpu(run.call, rung, blob_count, errors + place, diagonals, applied, corrections + place)
        );
        !ended.has_value()) {
      return ended;
    }
  }
  // Pass stage 6: the corrections are finite, the mean of each sealed blob, then the results.
  if (const std::expected<void, PressureFailure> checked = ApplyStageOnGpu(
          run,
          [corrections](const LadderGpuCall& call, LadderGpuState* state) {
            return CheckResultsOnGpu(call, corrections, state);
          }
      );
      !checked.has_value()) {
    return checked;
  }
  work.values = errors;
  if (const std::expected<void, PressureFailure> valued =
          CheckLaunch(WriteWeightedCorrectionValuesOnGpu(run.call, corrections, work.values));
      !valued.has_value()) {
    return valued;
  }
  if (const std::expected<void, PressureFailure> totalled =
          CheckLaunch(ApplyBlobTotalsOnGpu(work, equation_count, blob_count));
      !totalled.has_value()) {
    return totalled;
  }
  if (const std::expected<void, PressureFailure> means = ApplyStageOnGpu(
          run,
          [blob_count, applied](const LadderGpuCall& call, LadderGpuState* state) {
            return ApplyBlobMeansOnGpu(call, BlobMeanKind::kResultMean, blob_count, applied, state);
          }
      );
      !means.has_value()) {
    return means;
  }
  return CheckLaunch(WriteResultsOnGpu(run.call, applied, cell_place_count, corrections, pressure_change));
}
// NOLINTEND(readability-function-cognitive-complexity)
// For this file only: the stages of one pass on the GPU that runs on its own, after the checks of CheckInputsOfPass.
std::expected<void, PressureFailure> ApplyPressureLadderOnGpu(
    const PressureEquations& equations,
    const double* volume_errors,
    double* pressure_change,
    PressureArrays& arrays
) {
  const BuiltLadder& ladder = arrays.built_ladder;
  const double* scale = ladder.connection_scale != nullptr ? ladder.connection_scale->data() : nullptr;
  std::expected<GpuRun, PressureFailure> built_run = BuildGpuRun(equations, arrays, scale);
  if (!built_run.has_value()) {
    return std::unexpected(built_run.error());
  }
  return ApplyPassStagesOnGpu(equations, volume_errors, pressure_change, arrays, *built_run);
}

// For this file only: lists the equations by blob for the passes inside a solve.
std::expected<void, PressureFailure> BuildBlobListsOnGpu(const PressureEquations& equations, PressureArrays& arrays) {
  if (!arrays.order_buffers.has_value()) {
    return BuildFailure(PressureError::kInternalFault);
  }
  if (equations.equation_count == 0) {
    return {};
  }
  return ApplyBlobListsOnGpu(
      equations,
      arrays,
      *arrays.order_buffers,
      static_cast<std::uint32_t>(equations.blobs.size())
  );
}

// For this file only: a pass inside a solve (mode kInSolve, `failure_key` kNoFailureKey) or the pass launched again
// with the ladder's key of a failure (mode kFailureKey).
std::expected<void, PressureFailure> ApplyPassInSolveOnGpu(
    const PressureEquations& equations,
    const double* volume_errors,
    double* pressure_change,
    ProgressRecord* progress,
    std::uint64_t failure_key,
    PressureArrays& arrays
) {
  const BuiltLadder& ladder = arrays.built_ladder;
  const double* scale = ladder.connection_scale != nullptr ? ladder.connection_scale->data() : nullptr;
  const LadderPassMode mode = failure_key == kNoFailureKey ? LadderPassMode::kInSolve : LadderPassMode::kFailureKey;
  std::expected<GpuRun, PressureFailure> built_run = BuildGpuRun(equations, arrays, scale, mode, progress, failure_key);
  if (!built_run.has_value()) {
    return std::unexpected(built_run.error());
  }
  if (const std::expected<void, PressureFailure> staged =
          ApplyPassStagesOnGpu(equations, volume_errors, pressure_change, arrays, *built_run);
      !staged.has_value()) {
    return staged;
  }
  if (mode == LadderPassMode::kFailureKey) {
    return CheckLaunch(CopyLadderFailureOnGpu(built_run->call, built_run->state->data()));
  }
  return {};
}

#endif  // defined(FLUIDITY_HAS_GPU)

}  // namespace

std::expected<int, PressureFailure> BuildPressureLadder(
    const PressureEquations& equations,
    const grid::FaceValues<double>* connection_scale,
    PressureBuffers& buffers
) {
  // Build stages: 1 check the equations, the processor, the scale and the buffers  2 check each scale  3 weights of
  //   rung 0  4 check the diagonal of each smoothed cell  5 number rung 1 per cell block  6 members and own weights
  //   7 connections  8 list the blobs that end  9 number each rung above (and repeat 6 to 8 for it)  10 give out the
  //   direct-solve room and factor each blob that fits
  PressureArrays& arrays = ToPressureArrays(buffers);
  // A batched layout on a GPU run fails before anything is written: the earlier ladder is kept.
  const bool is_batched_on_gpu = FindSolveBatches(buffers) != nullptr && buffers.run_on() != RunOn::kCpu;
  if (is_batched_on_gpu) {
    return BuildFailure(PressureError::kRunOnCallFailed);
  }
  // From here on the earlier ladder is gone whatever happens, unless the equations are stale: a stale call fails with
  // kWrongStageOrder and keeps it. The build number is 0 until the rungs and factors are all written.
  const bool is_stale = equations.arrays != &arrays.equation_arrays || !ComputeAreEquationsCurrent(equations);
  if (!is_stale) {
    arrays.built_ladder = BuiltLadder{};
  }
  if (const std::expected<void, PressureFailure> cut = CheckBatchesOfLadder(equations, buffers); !cut.has_value()) {
    return std::unexpected(cut.error());
  }
  if (const std::expected<void, PressureFailure> checked = CheckInputs(equations, connection_scale, buffers);
      !checked.has_value()) {
    return std::unexpected(checked.error());
  }
  if (!arrays.order_buffers.has_value()) {
    return BuildFailure(PressureError::kInternalFault);
  }
#if defined(FLUIDITY_HAS_GPU)
  if (buffers.run_on() == RunOn::kGpu) {
    const std::expected<int, PressureFailure> gpu_rung_count =
        BuildPressureLadderOnGpu(equations, connection_scale, arrays);
    if (!gpu_rung_count.has_value()) {
      arrays.built_ladder = BuiltLadder{};
      return std::unexpected(gpu_rung_count.error());
    }
    arrays.built_ladder.equations_build_number = equations.build_number;
    arrays.built_ladder.connection_scale = connection_scale;
    return *gpu_rung_count;
  }
#endif
  LadderBuild build;
  build.equations = &equations;
  build.arrays = &arrays;
  build.order_buffers = &*arrays.order_buffers;
  build.connection_scale = connection_scale != nullptr ? connection_scale->data() : nullptr;
  build.equation_count = equations.equation_count;
  build.connection_count = equations.connection_count;
  build.material_pair_count = CountMaterialOnlyPairs(arrays.equation_arrays);
  build.blob_count = static_cast<std::uint32_t>(equations.blobs.size());
  build.block_count = arrays.equation_arrays.cell_block_count;
  const std::size_t pair_count = std::size_t{build.connection_count} + build.material_pair_count;
  build.weights_zero = arrays.ladder_connection_weights.data() + (arrays.ladder_connection_weights.size() - pair_count);
  build.material_pair_ends_zero =
      arrays.ladder_connection_ends.data() + (arrays.ladder_connection_ends.size() - build.material_pair_count);
  build.anchors_zero = arrays.group_totals.data();
  build.batches = FindMutableSolveBatches(buffers);
  // In the batched layout the first sweep of BuildRungs checks the scales, batch by batch.
  if (build.batches == nullptr || build.equation_count == 0) {
    if (const std::expected<void, PressureFailure> checked = CheckScales(build); !checked.has_value()) {
      return std::unexpected(checked.error());
    }
  }
  const std::expected<int, PressureFailure> rung_count = BuildRungs(build);
  if (!rung_count.has_value()) {
    arrays.built_ladder = BuiltLadder{};
    return std::unexpected(rung_count.error());
  }
  arrays.built_ladder.equations_build_number = equations.build_number;
  arrays.built_ladder.connection_scale = connection_scale;
  return *rung_count;
}

namespace {

// For this file only: the pass over the ladder `arrays` hold for `equations`: the vectors of the ladder and the scratch
// of the pass, and the number of equations of each blob on rung 0 (written to equation_blob_destinations).
LadderPass BuildLadderPass(const PressureEquations& equations, PressureArrays& arrays) {
  const BuiltLadder& ladder = arrays.built_ladder;
  LadderPass pass;
  pass.equations = &equations;
  pass.arrays = &arrays;
  pass.connection_scale = ladder.connection_scale != nullptr ? ladder.connection_scale->data() : nullptr;
  pass.equation_count = equations.equation_count;
  pass.rung_count = ladder.rung_count;
  pass.blob_count = static_cast<std::uint32_t>(equations.blobs.size());
  pass.corrections = arrays.ladder_corrections.data();
  pass.errors = arrays.ladder_errors.data();
  pass.diagonals = arrays.block_partials.data();
  pass.equations_of_corrections = arrays.group_totals.data();
  std::uint32_t* equation_counts_of_blobs = arrays.equation_blob_destinations.data();
  for (std::uint32_t blob_index = 0; blob_index < pass.blob_count; ++blob_index) {
    equation_counts_of_blobs[blob_index] = 0;
  }
  for (std::uint32_t equation_index = 0; equation_index < pass.equation_count; ++equation_index) {
    ++equation_counts_of_blobs[arrays.cell_equations.data()[equation_index].blob_index];
  }
  pass.equation_counts_of_blobs = equation_counts_of_blobs;
  return pass;
}

// For this file only: one pass down and up the ladder on the CPU, once the checks are done: reads `volume_error` and
// writes `pressure_change`, one double per cell place each, which may be one array.
std::expected<void, PressureFailure> ApplyPassOnCpu(
    const PressureEquations& equations,
    PressureArrays& arrays,
    SolveBatches* batches,
    const double* volume_error,
    double* pressure_change
) {
  const LadderPass pass = BuildLadderPass(equations, arrays);
  if (batches != nullptr) {
    if (const std::expected<void, PressureFailure> batched = ApplyPassOnCpuInBatches(pass, *batches, volume_error);
        !batched.has_value()) {
      return batched;
    }
  } else {
    if (const std::expected<void, PressureFailure> prepared = ApplyInputErrors(pass, volume_error);
        !prepared.has_value()) {
      return prepared;
    }
    for (std::uint32_t rung = 0; rung < pass.rung_count && pass.equation_count > 0; ++rung) {
      if (const std::expected<void, PressureFailure> down = ApplyPassDownAtRung(pass, rung); !down.has_value()) {
        return down;
      }
    }
    for (std::uint32_t rung = pass.equation_count > 0 ? pass.rung_count : 0; rung > 0; --rung) {
      ApplyPassUpAtRung(pass, rung - 1);
    }
    if (const std::expected<void, PressureFailure> centred = ApplyMeanRemovalToCorrections(pass);
        !centred.has_value()) {
      return centred;
    }
  }
  const std::size_t cell_place_count = std::size_t{arrays.equation_arrays.cell_block_count} * grid::kCellPlacesPerBlock;
  for (std::size_t cell_place = 0; cell_place < cell_place_count; ++cell_place) {
    pressure_change[cell_place] = 0.0;
  }
  for (std::uint32_t equation_index = 0; equation_index < pass.equation_count; ++equation_index) {
    pressure_change[arrays.cell_equations.data()[equation_index].cell_index.value] = pass.corrections[equation_index];
  }
  return {};
}

}  // namespace

std::expected<void, PressureFailure> ApplyPressureLadder(
    const PressureEquations& equations,
    const grid::CellValues<double>& volume_error,
    grid::CellValues<double>& pressure_change,
    PressureBuffers& buffers
) {
  // Pass stages, numbered as the Method of pressure_ladder.h: first the call is checked. 1 the error of each cell, less
  //   the share of a sealed blob's input total  2 the zero guess and 3 down, rung by rung: Jacobi, the remaining error
  //   gathered  4 the direct solves of the blobs that end  5 up, rung by rung: the coarse correction spread, Jacobi
  //   6 check the corrections and remove each sealed blob's mean. Last the corrections are written to the cells of the
  //   equations and 0 to every other cell place.
  if (const std::expected<void, PressureFailure> cut = CheckBatchesOfLadder(equations, buffers); !cut.has_value()) {
    return cut;
  }
  if (const std::expected<void, PressureFailure> checked =
          CheckInputsOfPass(equations, volume_error, pressure_change, buffers);
      !checked.has_value()) {
    return checked;
  }
  PressureArrays& arrays = ToPressureArrays(buffers);
#if defined(FLUIDITY_HAS_GPU)
  if (buffers.run_on() == RunOn::kGpu) {
    return ApplyPressureLadderOnGpu(equations, volume_error.data(), pressure_change.data(), arrays);
  }
#endif
  return ApplyPassOnCpu(
      equations,
      arrays,
      FindMutableSolveBatches(buffers),
      volume_error.data(),
      pressure_change.data()
  );
}

std::expected<void, PressureFailure> ApplyPressureLadderToArrays(
    const PressureEquations& equations,
    const double* volume_error,
    double* pressure_change,
    PressureBuffers& buffers
) {
  if (const std::expected<void, PressureFailure> cut = CheckBatchesOfLadder(equations, buffers); !cut.has_value()) {
    return cut;
  }
  if (const std::expected<void, PressureFailure> staged = CheckStageOfPass(equations, buffers); !staged.has_value()) {
    return staged;
  }
  if (const std::expected<void, PressureFailure> scratch = CheckScratchOfPass(equations, buffers);
      !scratch.has_value()) {
    return scratch;
  }
#if defined(FLUIDITY_HAS_GPU)
  if (buffers.run_on() == RunOn::kGpu) {
    return ApplyPressureLadderOnGpu(equations, volume_error, pressure_change, ToPressureArrays(buffers));
  }
#endif
  if (buffers.run_on() != RunOn::kCpu) {
    return BuildFailure(PressureError::kRunOnCallFailed);
  }
  return ApplyPassOnCpu(
      equations,
      ToPressureArrays(buffers),
      FindMutableSolveBatches(buffers),
      volume_error,
      pressure_change
  );
}

// clang-tidy: the GPU branch of the three functions below writes through the buffers, the record and the output array;
// a build without GPU code only checks them.
// NOLINTBEGIN(misc-const-correctness)
std::expected<void, PressureFailure>
BuildBlobListsOfLadderPasses(const PressureEquations& equations, PressureBuffers& buffers) {
  if (const std::expected<void, PressureFailure> cut = CheckBatchesOfLadder(equations, buffers); !cut.has_value()) {
    return cut;
  }
  if (const std::expected<void, PressureFailure> staged = CheckStageOfPass(equations, buffers); !staged.has_value()) {
    return staged;
  }
  if (const std::expected<void, PressureFailure> scratch = CheckScratchOfPass(equations, buffers);
      !scratch.has_value()) {
    return scratch;
  }
#if defined(FLUIDITY_HAS_GPU)
  if (buffers.run_on() == RunOn::kGpu) {
    return BuildBlobListsOnGpu(equations, ToPressureArrays(buffers));
  }
#endif
  return BuildFailure(PressureError::kRunOnCallFailed);
}

std::expected<void, PressureFailure> ApplyPressureLadderInSolve(
    const PressureEquations& equations,
    [[maybe_unused]] const double* volume_error,
    [[maybe_unused]] double* pressure_change,
    ProgressRecord* progress,
    PressureBuffers& buffers
) {
  if (const std::expected<void, PressureFailure> cut = CheckBatchesOfLadder(equations, buffers); !cut.has_value()) {
    return cut;
  }
  if (const std::expected<void, PressureFailure> staged = CheckStageOfPass(equations, buffers); !staged.has_value()) {
    return staged;
  }
  if (const std::expected<void, PressureFailure> scratch = CheckScratchOfPass(equations, buffers);
      !scratch.has_value()) {
    return scratch;
  }
  if (progress == nullptr) {
    return BuildFailure(PressureError::kBadInput);
  }
#if defined(FLUIDITY_HAS_GPU)
  if (buffers.run_on() == RunOn::kGpu) {
    return ApplyPassInSolveOnGpu(
        equations,
        volume_error,
        pressure_change,
        progress,
        kNoFailureKey,
        ToPressureArrays(buffers)
    );
  }
#endif
  return BuildFailure(PressureError::kRunOnCallFailed);
}

// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: the two arrays and the key are named for what they hold, as ApplyPressureLadderInSolve's.
std::expected<void, PressureFailure> ApplyPressureLadderOnFailureKey(
    const PressureEquations& equations,
    [[maybe_unused]] const double* volume_error,
    [[maybe_unused]] double* pressure_change,
    ProgressRecord* progress,
    std::uint64_t failure_key,
    PressureBuffers& buffers
) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  if (const std::expected<void, PressureFailure> cut = CheckBatchesOfLadder(equations, buffers); !cut.has_value()) {
    return cut;
  }
  if (const std::expected<void, PressureFailure> staged = CheckStageOfPass(equations, buffers); !staged.has_value()) {
    return staged;
  }
  if (const std::expected<void, PressureFailure> scratch = CheckScratchOfPass(equations, buffers);
      !scratch.has_value()) {
    return scratch;
  }
  if (progress == nullptr || failure_key == kNoFailureKey) {
    return BuildFailure(PressureError::kBadInput);
  }
#if defined(FLUIDITY_HAS_GPU)
  if (buffers.run_on() == RunOn::kGpu) {
    return ApplyPassInSolveOnGpu(
        equations,
        volume_error,
        pressure_change,
        progress,
        failure_key,
        ToPressureArrays(buffers)
    );
  }
#endif
  return BuildFailure(PressureError::kRunOnCallFailed);
}

// NOLINTEND(misc-const-correctness)

// ---- The pass in the sweeps of a solve in batches (pressure/pressure_ladder_sweeps.h) ----

namespace {

// For this file only: the diagonals' words, the error and the pass of the steps below, with no batches: the solve loads
// the batches itself.
BatchedPass BuildBatchedPassOfSweeps(const LadderPass& pass, const double* volume_error) {
  return {
      .pass = &pass,
      .batches = nullptr,
      .volume_error = volume_error,
      .diagonal_words = pass.arrays->air_pocket_keys.data(),
  };
}

}  // namespace

std::expected<LadderPass, PressureFailure>
BuildLadderPassInSweeps(const PressureEquations& equations, PressureBuffers& buffers) {
  const SolveBatches* batches = FindSolveBatches(buffers);
  if (batches == nullptr || buffers.run_on() != RunOn::kCpu) {
    return BuildFailure(PressureError::kRunOnCallFailed);
  }
  if (const std::expected<void, PressureFailure> cut = CheckBatchesOfLadder(equations, buffers); !cut.has_value()) {
    return std::unexpected(cut.error());
  }
  if (const std::expected<void, PressureFailure> staged = CheckStageOfPass(equations, buffers); !staged.has_value()) {
    return std::unexpected(staged.error());
  }
  if (const std::expected<void, PressureFailure> scratch = CheckScratchOfPass(equations, buffers);
      !scratch.has_value()) {
    return std::unexpected(scratch.error());
  }
  return BuildLadderPass(equations, ToPressureArrays(buffers));
}

BatchItems FindBatchItemsOfRange(const LadderPass& pass, grid::CellBlockRange range) {
  return FindItemsOfRange(*pass.arrays, range);
}

void ApplyLadderDiagonalsOfBatch(
    const LadderPass& pass,
    const BatchItems& items,
    std::span<const grid::CellBlockIndex> loaded_blocks
) {
  ApplyDiagonalsOfBatch(BuildBatchedPassOfSweeps(pass, nullptr), items, loaded_blocks);
}

std::expected<void, PressureFailure>
ApplyLadderSharesOfSealedBlobs(const LadderPass& pass, const double* volume_error) {
  return ApplySharesOfSealedBlobs(pass, volume_error);
}

void ApplyLadderZeroCoarseErrors(const LadderPass& pass) {
  if (pass.equation_count == 0) {
    return;
  }
  double* coarse_errors = pass.errors + ComputeFirstPlaceOfRung(pass, 1);
  for (std::uint32_t coarse_cell = 0; coarse_cell < ComputeCellCountOfRung(pass, 1); ++coarse_cell) {
    coarse_errors[coarse_cell] = 0.0;
  }
}

void ApplyLadderDownOfBatch(
    const LadderPass& pass,
    const double* volume_error,
    const BatchItems& items,
    std::span<const grid::CellBlockIndex> loaded_blocks
) {
  ApplyDownOfBatch(BuildBatchedPassOfSweeps(pass, volume_error), items, loaded_blocks);
}

std::expected<void, PressureFailure> ApplyLadderCoarseRungs(const LadderPass& pass) {
  for (std::uint32_t rung = 1; rung < pass.rung_count && pass.equation_count > 0; ++rung) {
    if (const std::expected<void, PressureFailure> down = ApplyPassDownAtRung(pass, rung); !down.has_value()) {
      return down;
    }
  }
  for (std::uint32_t rung = pass.equation_count > 0 ? pass.rung_count : 0; rung > 1; --rung) {
    ApplyPassUpAtRung(pass, rung - 1);
  }
  return {};
}

std::expected<void, PressureFailure> ApplyLadderUpOfBatch(
    const LadderPass& pass,
    const BatchItems& items,
    std::span<const grid::CellBlockIndex> loaded_blocks
) {
  return ApplyUpOfBatch(BuildBatchedPassOfSweeps(pass, nullptr), items, loaded_blocks);
}

std::expected<void, PressureFailure> ApplyLadderMeansOfSealedBlobs(const LadderPass& pass) {
  return ApplyMeansOfSealedBlobs(pass, pass.errors);
}

double ComputeLadderCorrectionOfEquation(const LadderPass& pass, std::uint32_t equation_index) {
  return ComputeResultOfEquation(pass, equation_index, pass.errors[equation_index]);
}

}  // namespace fluidity::pressure
