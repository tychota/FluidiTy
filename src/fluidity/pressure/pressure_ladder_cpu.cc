#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <utility>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/base/stable_order.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/pressure/failure_mapping.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_equations_steps.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_ladder.h"
#include "fluidity/pressure/pressure_ladder_steps.h"

namespace fluidity::pressure {
namespace {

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

// For this file only: everything one build reads and writes, so the stages take one argument.
struct LadderBuild {
  const PressureEquations* equations = nullptr;
  PressureArrays* arrays = nullptr;
  OrderBuffers* order_buffers = nullptr;
  const double* connection_scale = nullptr;  // By face place, or null for 1.
  std::uint32_t equation_count = 0;
  std::uint32_t connection_count = 0;
  std::uint32_t blob_count = 0;
  std::uint32_t block_count = 0;
  // The weights of the connections of rung 0, in the tail of ladder_connection_weights: the tail is free while rung 1
  // is built, since rung 1 has at most one connection for each connection of rung 0.
  double* weights_zero = nullptr;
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
};

// For this file only: the kNotFinite failure of a coarse cell or connection, placed at the first cell of its blob, the
// place that its failure key (ToLadderOwnWeightFailureKey, ToLadderConnectionFailureKey) stands for. `value` is the
// sum that is not finite.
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

// For this file only: step 1. Checks that the equations are the buffers' current build, that the buffers are on the
// CPU, that the scale fits the grid and that the buffers' arrays hold every cell and face place of the grid.
std::expected<void, PressureFailure> CheckInputs(
    const PressureEquations& equations,
    const grid::FaceValues<double>* connection_scale,
    const PressureBuffers& buffers
) {
  const PressureArrays& arrays = ToPressureArrays(buffers);
  if (equations.arrays != &arrays.equation_arrays || !ComputeAreEquationsCurrent(equations)) {
    return BuildFailure(PressureError::kWrongStageOrder, static_cast<double>(equations.build_number));
  }
  if (buffers.run_on() != RunOn::kCpu) {
    return BuildFailure(PressureError::kRunOnCallFailed);
  }
  const std::uint32_t block_count = arrays.equation_arrays.cell_block_count;
  if (connection_scale != nullptr) {
    const bool is_bound = connection_scale->grid_version().value == equations.grid_version.value
        && connection_scale->block_count() == block_count;
    if (!is_bound) {
      return BuildFailure(PressureError::kWrongGridVersion);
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
      && arrays.ladder_blob_ends.size() >= cell_place_count && arrays.ladder_terminal_cells.size() >= cell_place_count;
  const bool is_face_room_enough = arrays.connection_pairs.size() >= face_place_count
      && arrays.connection_flags.size() >= face_place_count
      && arrays.crossed_piece_destinations.size() >= face_place_count
      && arrays.crossed_piece_order.size() >= face_place_count;
  const bool is_order_room_enough = arrays.order_buffers.has_value()
      && arrays.order_buffers->max_count() >= std::max(cell_place_count, face_place_count);
  if (!is_cell_room_enough || !is_face_room_enough || !is_order_room_enough) {
    return BuildFailure(PressureError::kBadInput);
  }
  const std::size_t ladder_connection_room = arrays.ladder_connection_weights.size();
  if (ladder_connection_room < 2 * std::size_t{equations.connection_count}
      || arrays.ladder_connection_ends.size() < ladder_connection_room) {
    return BuildNoRoomFailure(2 * std::uint64_t{equations.connection_count}, ladder_connection_room, sizeof(double));
  }
  return {};
}

// For this file only: step 2. Checks that each connection's scale is finite and from 0 to 1, the first such failure by
// face place.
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

// For this file only: step 3. Writes the weights of the connections of rung 0 and the own weight of each equation (its
// squeeze allowance and the weights of its connections to air ends, in ascending face piece).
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

// For this file only: step 4. Numbers the coarse cells of rung 1 per cell block (the steps of rung 1), through
// per-block counts and an exclusive prefix sum. Writes the coarse cell of each equation, the merged cell id and the
// blob of each coarse cell, and the cell count of rung 1.
std::expected<void, PressureFailure> BuildRungOneCells(LadderBuild& build) {
  PressureArrays& arrays = *build.arrays;
  BuiltLadder& ladder = arrays.built_ladder;
  const std::uint32_t* counts_of_blobs = arrays.first_partial_of_group.data();
  const CellEquation* cell_equations = arrays.cell_equations.data();
  int merge_size_level = kNoMergeSizeLevel;
  for (std::uint32_t equation_index = 0; equation_index < build.equation_count; ++equation_index) {
    const CellEquation& cell_equation = cell_equations[equation_index];
    if (counts_of_blobs[cell_equation.blob_index] > kMaxDirectSolveCells) {
      const grid::CellId cell = grid::ToCellId(arrays.equation_arrays.tables, cell_equation.cell_index);
      merge_size_level = std::max(merge_size_level, ComputeSizeLevelOfCell(cell));
    }
  }
  const LadderRungOneCall call = {
      .tables = arrays.equation_arrays.tables,
      .cell_equations = cell_equations,
      .first_equation_of_block = arrays.first_equation_of_block.data(),
      .block_count = build.block_count,
      .equation_count = build.equation_count,
      .blob_cell_count = counts_of_blobs,
      .merge_size_level = merge_size_level,
  };
  std::uint32_t* counts_of_blocks = arrays.connection_flags.data();
  for (std::uint32_t block = 0; block < build.block_count; ++block) {
    counts_of_blocks[block] = ComputeCoarseCountOfBlockAt(call, block);
  }
  const std::expected<void, BufferError> summed = ComputeExclusivePrefixSum(
      arrays.connection_flags,
      build.block_count,
      arrays.crossed_piece_destinations,
      *build.order_buffers
  );
  if (!summed.has_value()) {
    return BuildBufferFailure(summed.error());
  }
  const std::uint32_t* first_coarse_cell_of_block = arrays.crossed_piece_destinations.data();
  const std::uint32_t cell_count = first_coarse_cell_of_block[build.block_count];
  if (cell_count > arrays.ladder_own_weights.size()) {
    return BuildNoRoomFailure(cell_count, arrays.ladder_own_weights.size(), sizeof(double));
  }
  const LadderRungOneOutputs outputs = {
      .coarse_cell_of_equation = arrays.ladder_coarse_cell_of_cell.data(),
      .coarse_ids = arrays.air_pocket_order.data(),
      .coarse_blobs = arrays.blob_labels.data(),
  };
  for (std::uint32_t block = 0; block < build.block_count; ++block) {
    ApplyCoarseCellsOfBlockAt(call, block, first_coarse_cell_of_block[block], outputs);
  }
  build.blob_of_cell = &arrays.blob_labels;
  build.blob_of_next_cell = &arrays.equation_blob_destinations;
  ladder.rungs[1] = {
      .first_cell = 0,
      .cell_count = cell_count,
      .first_connection = 0,
      .connection_count = 0,
      .first_member = 0,
      .lower_cell_count = build.equation_count,
      .member_count = build.equation_count,
  };
  build.next_first_member = build.equation_count;
  return {};
}

// For this file only: step 7. Numbers the coarse cells of rung `rung` (2 and up) from the cells of the rung below, by
// two stable orders, merged cell id then blob, and gives each continuing cell its coarse cell. Returns false, and
// writes nothing, when no cell continues: every blob of the rung below has ended.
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

// For this file only: steps 5 and 8. Lists the members of each coarse cell of rung `rung`, grouped by coarse cell, each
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

// For this file only: step 9. Writes the connections of rung `rung`: each connection of the rung below that joins two
// different coarse cells, listed ascending by (lower, higher) coarse cell, with the weight summed over the connections
// of the members in ascending order. A connection inside one coarse cell, to an air end or in a blob that ended at the
// rung below leaves no connection.
std::expected<void, PressureFailure> ApplyCoarseConnections(LadderBuild& build, std::uint32_t rung) {
  PressureArrays& arrays = *build.arrays;
  BuiltLadder& ladder = arrays.built_ladder;
  LadderRung& this_rung = ladder.rungs[rung];
  const std::uint32_t* coarse_of_lower = arrays.ladder_coarse_cell_of_cell.data() + this_rung.first_member;
  const bool is_lower_rung_zero = rung == 1;
  const std::uint32_t lower_connection_count =
      is_lower_rung_zero ? build.connection_count : ladder.rungs[rung - 1].connection_count;
  const std::uint32_t lower_first_connection = is_lower_rung_zero ? 0 : ladder.rungs[rung - 1].first_connection;
  const CellConnection* connections = arrays.connections.data();
  const std::uint64_t* lower_ends = arrays.ladder_connection_ends.data() + lower_first_connection;
  const double* weights_below =
      is_lower_rung_zero ? build.weights_zero : arrays.ladder_connection_weights.data() + lower_first_connection;
  std::uint64_t* connection_keys = arrays.connection_pairs.data();
  std::uint32_t* kept_places = arrays.connection_flags.data();
  std::uint32_t kept_count = 0;
  for (std::uint32_t place = 0; place < lower_connection_count; ++place) {
    std::uint32_t low_cell = 0;
    std::uint32_t high_cell = 0;
    if (is_lower_rung_zero) {
      low_cell = connections[place].equation_low;
      high_cell = connections[place].equation_high;
      if (low_cell == kNoEquation || high_cell == kNoEquation) {
        continue;
      }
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
  const std::expected<void, BufferError> ordered =
      BuildStableOrder(arrays.connection_pairs, kept_count, nullptr, arrays.crossed_piece_order, *build.order_buffers);
  if (!ordered.has_value()) {
    return BuildBufferFailure(ordered.error());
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

// For this file only: step 10. Finds the blobs that have at most kMaxDirectSolveCells cells on rung `rung` (the blobs
// that did not end earlier), marks rung `rung` as their terminal rung and lists their cells, in ascending blob and then
// ascending cell.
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

// For this file only: step 11. Gives out the direct-solve room in ascending blob index, m x m values for a blob of m
// unknowns, builds the Cholesky factor of each blob that fits, and counts the blobs after the room is used up.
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
  ApplyRungZeroWeights(build);
  const CellEquation* cell_equations = arrays.cell_equations.data();
  std::uint32_t* counts_of_blobs = arrays.first_partial_of_group.data();
  for (std::uint32_t blob_index = 0; blob_index < build.blob_count; ++blob_index) {
    counts_of_blobs[blob_index] = 0;
  }
  for (std::uint32_t equation_index = 0; equation_index < build.equation_count; ++equation_index) {
    ++counts_of_blobs[cell_equations[equation_index].blob_index];
  }
  if (const std::expected<void, PressureFailure> built = BuildRungOneCells(build); !built.has_value()) {
    return std::unexpected(built.error());
  }
  if (const std::expected<void, PressureFailure> done = FinishRung(build, 1); !done.has_value()) {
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

}  // namespace

std::expected<int, PressureFailure> BuildPressureLadder(
    const PressureEquations& equations,
    const grid::FaceValues<double>* connection_scale,
    PressureBuffers& buffers
) {
  // Steps: 1 check the equations, the processor, the scale and the buffers  2 check each scale  3 weights of rung 0
  //   4 number rung 1 per cell block  5 members and own weights  6 connections  7 number the rungs above  8 list the
  //   blobs that end  9 give out the direct-solve room and factor each blob that fits
  PressureArrays& arrays = ToPressureArrays(buffers);
  // The earlier ladder is gone whatever happens: the build number is 0 until the rungs and factors are all written.
  const bool is_stale = equations.arrays != &arrays.equation_arrays || !ComputeAreEquationsCurrent(equations);
  if (!is_stale) {
    arrays.built_ladder = BuiltLadder{};
  }
  if (const std::expected<void, PressureFailure> checked = CheckInputs(equations, connection_scale, buffers);
      !checked.has_value()) {
    return std::unexpected(checked.error());
  }
  if (!arrays.order_buffers.has_value()) {
    return BuildFailure(PressureError::kInternalFault);
  }
  LadderBuild build;
  build.equations = &equations;
  build.arrays = &arrays;
  build.order_buffers = &*arrays.order_buffers;
  build.connection_scale = connection_scale != nullptr ? connection_scale->data() : nullptr;
  build.equation_count = equations.equation_count;
  build.connection_count = equations.connection_count;
  build.blob_count = static_cast<std::uint32_t>(equations.blobs.size());
  build.block_count = arrays.equation_arrays.cell_block_count;
  build.weights_zero =
      arrays.ladder_connection_weights.data() + (arrays.ladder_connection_weights.size() - equations.connection_count);
  build.anchors_zero = arrays.group_totals.data();
  if (const std::expected<void, PressureFailure> checked = CheckScales(build); !checked.has_value()) {
    return std::unexpected(checked.error());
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

}  // namespace fluidity::pressure
