#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <span>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/base/stable_order.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_piece.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/pressure/air_pockets.h"
#include "fluidity/pressure/air_pockets_internal.h"
#include "fluidity/pressure/air_pockets_steps.h"
#include "fluidity/pressure/failure_mapping.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/label_propagation.h"
#include "fluidity/pressure/liquid_surface.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_status_record.h"
#include "fluidity/pressure/solve_batches.h"

#if defined(FLUIDITY_HAS_GPU)
#include <array>
#include <utility>

#include "fluidity/base/run_on_call.h"
#include "fluidity/pressure/air_pockets_gpu.h"
#endif

namespace fluidity::pressure {
namespace {

static_assert(kNoAirPocket == kNoAirLabel, "the pocket index of a cell in no pocket is also its label");

constexpr auto kCellPlacesInBlock = static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
constexpr auto kFacePlacesInBlock = static_cast<std::uint32_t>(grid::kFacePlacesPerBlock);

// For this file only: a failure of a kind without a place.
std::unexpected<PressureFailure> BuildFailure(PressureError error, double magnitude = 0, double limit = 0) {
  return std::unexpected(PressureFailure{.error = error, .magnitude = magnitude, .limit = limit});
}

// For this file only: a failure at a cell place.
std::unexpected<PressureFailure>
BuildCellFailure(PressureError error, std::uint32_t cell_place, double magnitude = 0, double limit = 0) {
  return std::unexpected(
      PressureFailure{
          .error = error,
          .cell_index = {.value = cell_place},
          .magnitude = magnitude,
          .limit = limit,
      }
  );
}

// For this file only: the class of a pocket from its class rank.
AirPocketClass ToAirPocketClass(std::uint32_t class_rank) {
  if (class_rank == kClassRankVented) {
    return AirPocketClass::kVented;
  }
  return class_rank == kClassRankUnknownFrontier ? AirPocketClass::kUnknownFrontier : AirPocketClass::kEnclosed;
}

// For this file only: the pocket a record stands for.
AirPocket ToAirPocket(const AirPocketFields& record) {
  return {
      .blob_id = record.blob_id,
      .first_cell_index = {.value = record.first_cell_place},
      .pocket_class = ToAirPocketClass(record.class_rank),
      .air_volume = record.air_volume,
      .rest_volume = record.rest_volume,
      .rest_pressure = record.rest_pressure,
      .pressure = record.pressure,
      .pressure_above_atmosphere = record.pressure_above_atmosphere,
      .is_resolved = record.is_resolved != 0,
  };
}

// For this file only: the record of a committed pocket, which the history reads: its blob_id and gas.
AirPocketFields ToOldFields(const AirPocket& pocket) {
  AirPocketFields record;
  record.blob_id = pocket.blob_id;
  record.rest_volume = pocket.rest_volume;
  record.rest_pressure = pocket.rest_pressure;
  record.first_cell_place = pocket.first_cell_index.value;
  return record;
}

// For this file only: step 1 of the checks. Every pointer the call reads is given and every setting is in range.
std::expected<void, PressureFailure>
CheckPointersAndSettings(const AirPocketInputs& inputs, const AirPocketArrays& outputs) {
  const bool is_everything_given = inputs.grid != nullptr && inputs.geometry.cells != nullptr
      && inputs.geometry.face_pieces != nullptr && inputs.geometry.arrays_step_try != nullptr
      && inputs.grid_edge_is_open_to_sky != nullptr && outputs.pocket_of_cell != nullptr
      && (inputs.committed == nullptr || inputs.committed->pocket_of_cell != nullptr);
  if (!is_everything_given) {
    return BuildFailure(PressureError::kBadInput);
  }
  const AirPocketSettings& settings = inputs.settings;
  const bool is_atmosphere_usable = math::IsFinite(settings.atmosphere_pressure) && settings.atmosphere_pressure > 0.0;
  if (!is_atmosphere_usable) {
    return BuildFailure(PressureError::kBadInput, settings.atmosphere_pressure);
  }
  const bool is_heat_ratio_usable = math::IsFinite(settings.heat_ratio) && settings.heat_ratio > 0.0;
  if (!is_heat_ratio_usable) {
    return BuildFailure(PressureError::kBadInput, settings.heat_ratio);
  }
  const bool is_min_radius_usable = math::IsFinite(settings.min_radius_in_cells) && settings.min_radius_in_cells >= 0.0;
  if (!is_min_radius_usable) {
    return BuildFailure(PressureError::kBadInput, settings.min_radius_in_cells);
  }
  const bool is_density_usable = math::IsFinite(inputs.lightest_density) && inputs.lightest_density >= 0.0;
  if (!is_density_usable) {
    return BuildFailure(PressureError::kBadInput, inputs.lightest_density);
  }
  const double step_duration = inputs.geometry.step_duration;
  const bool is_step_duration_usable = math::IsFinite(step_duration) && step_duration > 0.0;
  if (!is_step_duration_usable) {
    return BuildFailure(PressureError::kBadInput, step_duration);
  }
  return {};
}

// For this file only: step 2. The range is the whole grid.
std::expected<void, PressureFailure> CheckRangeIsWholeGrid(const AirPocketInputs& inputs) {
  const std::uint32_t block_count = inputs.grid->counts().cell_blocks;
  const bool is_whole_grid = inputs.blocks.first_block == 0 && inputs.blocks.block_count == block_count;
  if (!is_whole_grid) {
    return BuildFailure(PressureError::kBadInput, static_cast<double>(inputs.blocks.block_count));
  }
  return {};
}

// For this file only: step 3. The geometry's arrays hold the result of this try: the mark kept beside them is the
// snapshot's step_try, which is not 0.
std::expected<void, PressureFailure> CheckGeometryIsOfThisTry(const AirPocketInputs& inputs) {
  const bool is_mark_valid =
      inputs.geometry.step_try != 0 && *inputs.geometry.arrays_step_try == inputs.geometry.step_try;
  if (!is_mark_valid) {
    return BuildFailure(PressureError::kWrongStageOrder, static_cast<double>(inputs.geometry.step_try));
  }
  return {};
}

// For this file only: whether values are bound to the grid's version and block count.
template <typename Values>
bool ComputeIsBoundToGrid(const Values& values, const grid::StaggeredGrid& staggered_grid) {
  return values.grid_version().value == staggered_grid.version().value
      && values.block_count() == staggered_grid.counts().cell_blocks;
}

// For this file only: step 4. Every array is bound to the grid's version and block count, and the buffers were built
// for at least as many blocks as the grid has.
std::expected<void, PressureFailure>
CheckArraysAreOfTheGrid(const AirPocketInputs& inputs, const AirPocketArrays& outputs, const PressureBuffers& buffers) {
  const grid::StaggeredGrid& staggered_grid = *inputs.grid;
  const std::uint32_t block_count = staggered_grid.counts().cell_blocks;
  bool is_everything_bound = inputs.geometry.grid_version.value == staggered_grid.version().value
      && ComputeIsBoundToGrid(*inputs.geometry.cells, staggered_grid)
      && ComputeIsBoundToGrid(*inputs.geometry.face_pieces, staggered_grid)
      && ComputeIsBoundToGrid(*inputs.grid_edge_is_open_to_sky, staggered_grid)
      && ComputeIsBoundToGrid(*outputs.pocket_of_cell, staggered_grid);
  if (inputs.holds_tracked_gas != nullptr) {
    is_everything_bound = is_everything_bound && ComputeIsBoundToGrid(*inputs.holds_tracked_gas, staggered_grid);
  }
  if (inputs.committed != nullptr) {
    is_everything_bound =
        is_everything_bound && ComputeIsBoundToGrid(*inputs.committed->pocket_of_cell, staggered_grid);
  }
  const std::uint32_t buffer_block_count = buffers.max_cells() / static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  if (!is_everything_bound || block_count > buffer_block_count) {
    return BuildFailure(PressureError::kWrongGridVersion, static_cast<double>(block_count));
  }
  return {};
}

// For this file only: step 5. The buffers' working arrays hold every cell place, the arrays of pocket_fields hold the
// pockets of the storage and of the committed history, the committed history is usable, and the storage is not empty of
// room for the committed ids.
std::expected<void, PressureFailure>
CheckSizes(const AirPocketInputs& inputs, const AirPocketArrays& outputs, const PressureArrays& arrays) {
  const std::size_t cell_place_count =
      std::size_t{inputs.grid->counts().cell_blocks} * static_cast<std::size_t>(grid::kCellPlacesPerBlock);
  const bool do_arrays_hold_the_cells = arrays.blob_labels.size() >= cell_place_count
      && arrays.block_partials.size() >= cell_place_count && arrays.group_totals.size() >= cell_place_count
      && arrays.air_pocket_keys.size() >= cell_place_count && arrays.air_pocket_order.size() >= cell_place_count
      && arrays.first_partial_of_group.size() >= cell_place_count + 1;
  if (!do_arrays_hold_the_cells) {
    return BuildFailure(PressureError::kBadInput, static_cast<double>(cell_place_count));
  }
  if (!arrays.order_buffers.has_value()) {
    return BuildFailure(PressureError::kInternalFault);
  }
  if (arrays.order_buffers->max_count() < cell_place_count) {
    return BuildFailure(PressureError::kBadInput, static_cast<double>(cell_place_count));
  }
  const std::size_t committed_pocket_count = inputs.committed == nullptr ? 0 : inputs.committed->pockets.size();
  const bool do_records_hold_the_pockets = arrays.air_pocket_fields.size() >= outputs.pocket_storage.size()
      && arrays.air_pocket_old_fields.size() >= committed_pocket_count;
  if (!do_records_hold_the_pockets) {
    return BuildFailure(PressureError::kBadInput, static_cast<double>(outputs.pocket_storage.size()));
  }
  if (inputs.committed == nullptr) {
    return {};
  }
  const BlobHistory& history = inputs.committed->history;
  const bool is_next_blob_id_usable = history.next_blob_id >= 1
      && history.next_blob_id <= std::numeric_limits<std::uint64_t>::max() - outputs.pocket_storage.size();
  if (!is_next_blob_id_usable) {
    return BuildFailure(PressureError::kBadInput, static_cast<double>(history.next_blob_id));
  }
  for (const AirPocket& old_pocket : inputs.committed->pockets) {
    if (old_pocket.blob_id >= history.next_blob_id) {
      return BuildFailure(PressureError::kBadInput, static_cast<double>(old_pocket.blob_id));
    }
    const bool is_tracked = old_pocket.blob_id != 0;
    const bool is_gas_usable = math::IsFinite(old_pocket.rest_volume) && old_pocket.rest_volume > 0.0
        && math::IsFinite(old_pocket.rest_pressure) && old_pocket.rest_pressure > 0.0;
    if (is_tracked && !is_gas_usable) {
      return BuildFailure(PressureError::kBadInput, old_pocket.rest_volume);
    }
  }
  return {};
}

// For this file only: step 6. The grid, the buffers and every array are on one processor, and that processor can run:
// the CPU, or a GPU in a build with GPU code and a usable GPU. The pocket storage is always CPU memory.
std::expected<void, PressureFailure>
CheckProcessors(const AirPocketInputs& inputs, const AirPocketArrays& outputs, const PressureBuffers& buffers) {
  const RunOn run_on = inputs.grid->run_on();
  bool are_arrays_on_one_processor = inputs.geometry.cells->run_on() == run_on
      && inputs.geometry.face_pieces->run_on() == run_on && inputs.grid_edge_is_open_to_sky->run_on() == run_on
      && outputs.pocket_of_cell->run_on() == run_on;
  if (inputs.holds_tracked_gas != nullptr) {
    are_arrays_on_one_processor = are_arrays_on_one_processor && inputs.holds_tracked_gas->run_on() == run_on;
  }
  if (inputs.committed != nullptr) {
    are_arrays_on_one_processor = are_arrays_on_one_processor && inputs.committed->pocket_of_cell->run_on() == run_on;
  }
  if (!are_arrays_on_one_processor) {
    return BuildFailure(PressureError::kRunOnCallFailed);
  }
  return CheckCallIsOnOneProcessor(run_on, buffers.run_on(), run_on);
}

// For this file only: step 6 in the batched layout. The buffers' batches were cut for the grid of the call, the
// loaded piece and the arrays of the batched labels have room for it, and the run is on the CPU: the batched passes run
// on the CPU only, and a run on the GPU with batched buffers fails here until the batched GPU passes exist.
std::expected<void, PressureFailure>
CheckBatchesAreCutForTheGrid(const AirPocketInputs& inputs, PressureBuffers& buffers) {
  const SolveBatches* batches = FindSolveBatches(buffers);
  if (batches == nullptr) {
    return {};
  }
  if (buffers.run_on() != RunOn::kCpu) {
    return BuildFailure(PressureError::kRunOnCallFailed);
  }
  const bool is_cut = batches->bound_grid_version().value != 0;
  if (!is_cut) {
    return BuildFailure(PressureError::kWrongStageOrder);
  }
  const std::uint32_t block_count = inputs.grid->counts().cell_blocks;
  if (batches->bound_grid_version().value != inputs.grid->version().value) {
    return BuildFailure(PressureError::kWrongGridVersion, static_cast<double>(block_count));
  }
  const PressureArrays& arrays = ToPressureArrays(buffers);
  const PressureArrays* loaded = FindLoadedPressureArrays(buffers);
  const std::size_t cell_place_count = std::size_t{block_count} * kCellPlacesInBlock;
  const std::size_t loaded_cell_place_count = std::size_t{batches->max_loaded_blocks()} * kCellPlacesInBlock;
  const bool do_arrays_hold_the_labels = loaded != nullptr && arrays.final_labels.size() >= cell_place_count
      && loaded->blob_labels.size() >= loaded_cell_place_count && arrays.label_joins.size() >= loaded_cell_place_count;
  if (!do_arrays_hold_the_labels) {
    return BuildFailure(PressureError::kBadInput, static_cast<double>(cell_place_count));
  }
  return {};
}

// For this file only: what the passes of one call produce besides the pocket_fields: the number of pockets, the history
// of the gas and the step limit.
struct PassResult {
  std::uint32_t pocket_count = 0;
  GasHistory history;
  StepLimit step_limit;
};

// For this file only: the gas law and the limits of steps 11 and 12 from the inputs.
AirPocketLaw BuildLaw(const AirPocketInputs& inputs) {
  return {
      .atmosphere_pressure = inputs.settings.atmosphere_pressure,
      .heat_ratio = inputs.settings.heat_ratio,
      .lightest_density = inputs.lightest_density,
      .step_duration = inputs.geometry.step_duration,
  };
}

// For this file only: the label passes of step 7. Starts every air cell at its own place and every other cell at
// kNoAirPocket, then lowers the labels over the joined pairs and by pointer jumping, pass after pass, until a pass
// changes nothing. Each pass lowers a label to the smallest label within one more joined pair, so a grid of n cells is
// settled after n passes and the pass that sees no change is the next: more than n + 2 passes contradicts the steps.
// Cost: a pass visits every face piece, so a pocket whose cells lie against the order of the face pieces can take about
// one pass per cell, O(cells x face pieces) in the worst case. That is fine for this reference half of the CPU; note it
// before a large run is put on the CPU.
std::expected<void, PressureFailure> ApplyLabelPassesOnCpu(const AirPocketCall& call, std::uint32_t* labels) {
  for (std::uint32_t cell_place = 0; cell_place < call.cell_place_count; ++cell_place) {
    WriteStartLabelAt(call, cell_place, labels);
  }
  const std::uint64_t pass_limit = std::uint64_t{call.cell_place_count} + 2;
  for (std::uint64_t pass = 0; pass < pass_limit; ++pass) {
    bool is_changed = false;
    for (std::uint32_t face_place = 0; face_place < call.face_place_count; ++face_place) {
      const PressureError error = ApplyJoinedLabelsAt(call, face_place, labels, &is_changed);
      if (error != PressureError::kNone) {
        return std::unexpected(ToOpeningFailure(error, face_place));
      }
    }
    for (std::uint32_t cell_place = 0; cell_place < call.cell_place_count; ++cell_place) {
      if (ApplyPointerJumpAt(labels, cell_place)) {
        is_changed = true;
      }
    }
    if (!is_changed) {
      return {};
    }
  }
  // No input keeps the labels changing after n + 2 passes: each pass lowers some label while any is not settled.
  return BuildFailure(PressureError::kInternalFault, static_cast<double>(pass_limit));
}

// For this file only: the whole-grid place of a place of the loaded piece, through the piece map. `places_in_block` is
// kCellPlacesInBlock for a cell place and kFacePlacesInBlock for a face place: a place keeps its position inside its
// block, and the block keeps its place in the whole grid's order.
std::uint32_t ToWholePlace(
    std::span<const grid::CellBlockIndex> block_in_whole_grid,
    std::uint32_t piece_place,
    std::uint32_t places_in_block
) {
  const std::uint32_t whole_block = block_in_whole_grid[piece_place / places_in_block].value;
  return (whole_block * places_in_block) + (piece_place % places_in_block);
}

// For this file only: one pass of step 7 over the face pieces of the loaded piece: lowers the labels of the two cells
// of every face piece that joins two air cells to the smaller of the two. Sets *is_changed to true when a label
// changed. Fails: kInternalFault for a kBetweenCells face piece stored in a block of `range_in_piece` whose cell the
// piece's tables do not give. A face piece kept in a border block (outside the range) whose cell the tables do not give
// joins nothing: on a grid of several size levels the block that holds its cell need not be loaded, and the readers
// answer only for face pieces of the range. The labels stay right because the join argument needs only edges with at
// least one end in a range: an edge between two ranges is seen by the batch of either end.
std::expected<void, PressureFailure> ApplyJoinedLabelsInPiece(
    const AirPocketCall& call,
    const grid::GridTables& piece_tables,
    std::span<const grid::CellBlockIndex> block_in_whole_grid,
    const grid::CellBlockRange& range_in_piece,
    std::uint32_t* labels,
    bool* is_changed
) {
  const std::uint32_t piece_face_count = piece_tables.block_count * kFacePlacesInBlock;
  for (std::uint32_t face_place = 0; face_place < piece_face_count; ++face_place) {
    if (piece_tables.face_piece_kinds[face_place] != grid::FacePieceKind::kBetweenCells) {
      continue;
    }
    const std::uint32_t whole_face_place = ToWholePlace(block_in_whole_grid, face_place, kFacePlacesInBlock);
    if (ComputeAirOpeningOfFacePiece(call, whole_face_place).kind != AirOpeningKind::kJoinsTwoAirCells) {
      continue;
    }
    const std::uint32_t cell_low = grid::FindCellLow(piece_tables, {.value = face_place}).value;
    const std::uint32_t cell_high = grid::FindCellHigh(piece_tables, {.value = face_place}).value;
    if (cell_low == grid::kNoIndex || cell_high == grid::kNoIndex) {
      const std::uint32_t piece_block = face_place / kFacePlacesInBlock;
      const bool is_in_range = piece_block >= range_in_piece.first_block
          && piece_block - range_in_piece.first_block < range_in_piece.block_count;
      if (is_in_range) {
        return BuildFailure(PressureError::kInternalFault);
      }
      continue;
    }
    // Both calls run whatever the first returns: `||` would skip the second when the first changed a label.
    const bool is_low_lowered = ApplySmallestLabel(labels, cell_low, &cell_high, 1);
    const bool is_high_lowered = ApplySmallestLabel(labels, cell_high, &cell_low, 1);
    if (is_low_lowered || is_high_lowered) {
      *is_changed = true;
    }
  }
  return {};
}

// For this file only: step 7 inside the loaded piece of the batch loaded last. Writes to `labels`, one entry for each
// cell place of the piece, the smallest whole-grid cell place that each air cell reaches through the openings between
// cells of the piece, and kNoAirLabel for every other cell.
//
// Method: the passes of ApplyLabelPassesOnCpu, run on the piece: labels are piece places while the passes run, the
//   openings are those of the whole grid's face pieces (the whole geometry is read at the whole place of each piece
//   face place), and only a face piece that the piece's tables call kBetweenCells joins two cells, since the other cell
//   of a kOutsidePiece face piece lies in a block that was not loaded. The piece lists its blocks in the whole grid's
//   order, so the smallest piece place of a set is the smallest whole place of it. A last pass over the cells turns
//   each label into the whole place it names. A face piece of the piece that has an error in the whole grid joins
//   nothing here: the batch whose range holds its block reports it (FindOpeningFailureInRange).
// Cost: as the one-piece passes, for the face places of the piece. Allocates nothing.
std::expected<void, PressureFailure>
ApplyLabelPassesInPiece(const AirPocketCall& call, const SolveBatches& batches, std::uint32_t* labels) {
  const grid::GridPiece& piece = batches.loaded_piece();
  const grid::GridTables piece_tables = piece.grid().tables(RunOn::kCpu);
  const std::span<const grid::CellBlockIndex> block_in_whole_grid = piece.block_in_whole_grid();
  const std::uint32_t piece_cell_count = piece_tables.block_count * kCellPlacesInBlock;
  for (std::uint32_t cell_place = 0; cell_place < piece_cell_count; ++cell_place) {
    const std::uint32_t whole_cell_place = ToWholePlace(block_in_whole_grid, cell_place, kCellPlacesInBlock);
    labels[cell_place] = ComputeIsAirCell(call, whole_cell_place) ? cell_place : kNoAirLabel;
  }
  const std::uint64_t pass_limit = std::uint64_t{piece_cell_count} + 2;
  bool is_settled = false;
  for (std::uint64_t pass = 0; pass < pass_limit && !is_settled; ++pass) {
    bool is_changed = false;
    if (const std::expected<void, PressureFailure> joined =
            ApplyJoinedLabelsInPiece(call, piece_tables, block_in_whole_grid, piece.range(), labels, &is_changed);
        !joined.has_value()) {
      return joined;
    }
    for (std::uint32_t cell_place = 0; cell_place < piece_cell_count; ++cell_place) {
      if (ApplyPointerJumpAt(labels, cell_place)) {
        is_changed = true;
      }
    }
    is_settled = !is_changed;
  }
  if (!is_settled) {
    // No input keeps the labels changing after n + 2 passes, as in ApplyLabelPassesOnCpu.
    return BuildFailure(PressureError::kInternalFault, static_cast<double>(pass_limit));
  }
  for (std::uint32_t cell_place = 0; cell_place < piece_cell_count; ++cell_place) {
    if (labels[cell_place] != kNoAirLabel) {
      labels[cell_place] = ToWholePlace(block_in_whole_grid, labels[cell_place], kCellPlacesInBlock);
    }
  }
  return {};
}

// For this file only: the failure of the first face piece, in ascending whole face place, stored in a block of the
// range of the batch loaded last whose opening has an error in the whole grid; error kNone when there is none. The
// ranges of the batches hold every block of the grid once, so over a sweep every face place of the grid is looked at
// once, and the smallest failure key (the pass is the same, the item is the face place) is the first failing place.
PressureFailure FindOpeningFailureInRange(const AirPocketCall& call, const SolveBatches& batches) {
  const grid::CellBlockRange range = batches.range(batches.loaded_batch());
  const std::uint32_t first_face_place = range.first_block * kFacePlacesInBlock;
  const std::uint32_t end_face_place = first_face_place + (range.block_count * kFacePlacesInBlock);
  for (std::uint32_t face_place = first_face_place; face_place < end_face_place; ++face_place) {
    const PressureError error = ComputeAirOpeningOfFacePiece(call, face_place).error;
    if (error != PressureError::kNone) {
      return ToOpeningFailure(error, face_place);
    }
  }
  return {};
}

// For this file only: sweep 1 of the labels. Loads each batch in order, labels the air cells inside its piece
// (ApplyLabelPassesInPiece) and writes the labels of its range back to the whole label array, so that after the sweep
// every cell holds the label that its own batch gave it. The smallest failure key over the sweep is the failure: every
// batch is run, and the failing face place that is smallest wins, which is the first failure of the one-piece passes.
std::expected<void, PressureFailure>
ApplyFirstLabelSweep(const AirPocketCall& call, SolveBatches& batches, PressureArrays& arrays, PressureArrays& loaded) {
  PressureFailure smallest_failure;
  for (std::uint32_t batch = 0; batch < batches.batch_count(); ++batch) {
    if (const std::expected<void, PressureFailure> loaded_batch = LoadSolveBatch(nullptr, batch, batches);
        !loaded_batch.has_value()) {
      return loaded_batch;
    }
    if (const std::expected<void, PressureFailure> labelled =
            ApplyLabelPassesInPiece(call, batches, loaded.blob_labels.data());
        !labelled.has_value()) {
      return labelled;
    }
    const PressureFailure failure = FindOpeningFailureInRange(call, batches);
    const bool is_smaller = failure.error != PressureError::kNone
        && (smallest_failure.error == PressureError::kNone
            || failure.face_piece_index.value < smallest_failure.face_piece_index.value);
    if (is_smaller) {
      smallest_failure = failure;
    }
    if (const std::expected<void, PressureFailure> written =
            ReadBatchValues(loaded.blob_labels, kCellPlacesInBlock, batches, arrays.blob_labels);
        !written.has_value()) {
      return written;
    }
  }
  if (smallest_failure.error != PressureError::kNone) {
    return std::unexpected(smallest_failure);
  }
  return {};
}

// For this file only: sweep 2 of the labels. Loads each batch again, labels its piece again (the same labels as in
// sweep 1, since the passes are deterministic), and for each air cell of a border block makes one join: the label this
// batch gave it, and the label its own batch gave it, which sweep 1 left in the whole label array. The joins of the
// batch go to JoinLabelsAcrossBatches, which accumulates in the final labels, reset once before the first batch. Every
// border cell makes its join, whatever the size levels of the blocks of the two labels: a join that is left out can
// leave two labels of one pocket apart.
// Cost: each batch pays the label passes of its piece (ApplyLabelPassesInPiece), one join for each air cell of its
// border blocks, and one ascending pass over all of final_labels at the end of JoinLabelsAcrossBatches, so the sweep
// adds batch_count x cell places on top of the joins. Harmless on the CPU.
std::expected<void, PressureFailure>
ApplyLabelJoinSweep(const AirPocketCall& call, SolveBatches& batches, PressureArrays& arrays, PressureArrays& loaded) {
  if (const std::expected<void, PressureFailure> reset = ResetFinalLabels(arrays.final_labels); !reset.has_value()) {
    return reset;
  }
  for (std::uint32_t batch = 0; batch < batches.batch_count(); ++batch) {
    if (const std::expected<void, PressureFailure> loaded_batch = LoadSolveBatch(nullptr, batch, batches);
        !loaded_batch.has_value()) {
      return loaded_batch;
    }
    std::uint32_t* piece_labels = loaded.blob_labels.data();
    if (const std::expected<void, PressureFailure> labelled = ApplyLabelPassesInPiece(call, batches, piece_labels);
        !labelled.has_value()) {
      return labelled;
    }
    const grid::GridPiece& piece = batches.loaded_piece();
    const std::span<const grid::CellBlockIndex> block_in_whole_grid = piece.block_in_whole_grid();
    const grid::CellBlockRange range_in_piece = piece.range();
    const std::uint32_t piece_block_count = piece.grid().counts().cell_blocks;
    LabelJoin* joins = arrays.label_joins.data();
    std::size_t join_count = 0;
    for (std::uint32_t piece_block = 0; piece_block < piece_block_count; ++piece_block) {
      const bool is_in_range = piece_block >= range_in_piece.first_block
          && piece_block - range_in_piece.first_block < range_in_piece.block_count;
      if (is_in_range) {
        continue;
      }
      for (std::uint32_t place_in_block = 0; place_in_block < kCellPlacesInBlock; ++place_in_block) {
        const std::uint32_t piece_cell_place = (piece_block * kCellPlacesInBlock) + place_in_block;
        const std::uint32_t label_of_this_batch = piece_labels[piece_cell_place];
        if (label_of_this_batch == kNoAirLabel) {
          continue;
        }
        const std::uint32_t whole_cell_place = ToWholePlace(block_in_whole_grid, piece_cell_place, kCellPlacesInBlock);
        joins[join_count] = {.first = label_of_this_batch, .second = arrays.blob_labels.data()[whole_cell_place]};
        ++join_count;
      }
    }
    if (const std::expected<void, PressureFailure> joined =
            JoinLabelsAcrossBatches(std::span<const LabelJoin>(joins, join_count), arrays.final_labels);
        !joined.has_value()) {
      return joined;
    }
  }
  return {};
}

// For this file only: sweep 3 of the labels, the relabel sweep. Loads each batch, copies the whole labels to the loaded
// array, replaces the label of each air cell of the range by its final label, and writes the range back. Afterwards the
// whole label array holds, for every cell, the smallest cell place of its pocket, as the passes of one piece leave it.
// Cost: each batch copies its whole piece, border blocks included, which the relabel does not read, then visits the
// cells of its range once: batch_count x loaded cell places of copying plus one visit of every cell place.
std::expected<void, PressureFailure>
ApplyRelabelSweep(SolveBatches& batches, PressureArrays& arrays, PressureArrays& loaded) {
  for (std::uint32_t batch = 0; batch < batches.batch_count(); ++batch) {
    if (const std::expected<void, PressureFailure> loaded_batch = LoadSolveBatch(nullptr, batch, batches);
        !loaded_batch.has_value()) {
      return loaded_batch;
    }
    if (const std::expected<void, PressureFailure> sent =
            WriteBatchValues(arrays.blob_labels, kCellPlacesInBlock, batches, loaded.blob_labels);
        !sent.has_value()) {
      return sent;
    }
    const grid::CellBlockRange range_in_piece = batches.loaded_piece().range();
    const std::uint32_t first_cell_place = range_in_piece.first_block * kCellPlacesInBlock;
    const std::uint32_t end_cell_place = first_cell_place + (range_in_piece.block_count * kCellPlacesInBlock);
    std::uint32_t* labels = loaded.blob_labels.data();
    for (std::uint32_t cell_place = first_cell_place; cell_place < end_cell_place; ++cell_place) {
      if (labels[cell_place] != kNoAirLabel) {
        labels[cell_place] = arrays.final_labels.data()[labels[cell_place]];
      }
    }
    if (const std::expected<void, PressureFailure> written =
            ReadBatchValues(loaded.blob_labels, kCellPlacesInBlock, batches, arrays.blob_labels);
        !written.has_value()) {
      return written;
    }
  }
  return {};
}

// For this file only: step 7 in batches. Three sweeps over the batches of the buffers: the labels inside each piece,
// the joins of the border cells, and the relabel by the final labels. With BatchLabelJoins::kSkipped the second sweep
// joins nothing, so a cell keeps the label of its own batch (a test seam: air_pockets_internal.h).
std::expected<void, PressureFailure>
ApplyLabelsInBatches(const AirPocketCall& call, PressureBuffers& buffers, BatchLabelJoins joins) {
  SolveBatches* batches = FindMutableSolveBatches(buffers);
  PressureArrays* loaded = FindLoadedPressureArrays(buffers);
  if (batches == nullptr || loaded == nullptr) {
    return BuildFailure(PressureError::kInternalFault);
  }
  PressureArrays& arrays = ToPressureArrays(buffers);
  if (const std::expected<void, PressureFailure> first_sweep = ApplyFirstLabelSweep(call, *batches, arrays, *loaded);
      !first_sweep.has_value()) {
    return first_sweep;
  }
  if (joins == BatchLabelJoins::kSkipped) {
    return {};
  }
  if (const std::expected<void, PressureFailure> second_sweep = ApplyLabelJoinSweep(call, *batches, arrays, *loaded);
      !second_sweep.has_value()) {
    return second_sweep;
  }
  return ApplyRelabelSweep(*batches, arrays, *loaded);
}

// For this file only: step 9, the class of each pocket. A pocket takes the largest class rank offered by the face
// pieces beside it, so it is vented when one opening leads to the atmosphere, else of an unknown frontier when one
// leads to an unknown frontier, else enclosed. The pocket_fields hold kClassRankEnclosed everywhere on entry.
std::expected<void, PressureFailure> ApplyClassesOnCpu(const AirPocketCall& call, const AirPocketWork& work) {
  for (std::uint32_t face_place = 0; face_place < call.face_place_count; ++face_place) {
    const ClassOffer offer = ComputeClassOfferAt(call, work.pocket_of_cell, face_place);
    if (offer.error != PressureError::kNone) {
      return std::unexpected(ToOpeningFailure(offer.error, face_place));
    }
    if (offer.pocket != kNoAirLabel) {
      AirPocketFields& record = work.pocket_fields[offer.pocket];
      record.class_rank = std::max(record.class_rank, offer.class_rank);
    }
  }
  return {};
}

// For this file only: the smallest size level of each pocket: the widest of its cells.
void ApplySizeLevelsOnCpu(const AirPocketCall& call, const AirPocketWork& work) {
  for (std::uint32_t cell_place = 0; cell_place < call.cell_place_count; ++cell_place) {
    const std::uint32_t pocket = work.pocket_of_cell[cell_place];
    if (pocket != kNoAirLabel) {
      AirPocketFields& record = work.pocket_fields[pocket];
      record.smallest_size_level = std::min(record.smallest_size_level, ComputeCellSizeLevelAt(call, cell_place));
    }
  }
}

// For this file only: the stable order of the cell places by the keys in air_pocket_keys, written to blob_labels, which
// holds the labels until step 8 is done and the order afterwards. The cells with the largest key come last.
std::expected<void, PressureFailure> ApplyOrderOfCells(const AirPocketCall& call, PressureArrays& arrays) {
  if (!arrays.order_buffers.has_value()) {
    return BuildFailure(PressureError::kInternalFault);
  }
  if (const std::expected<void, BufferError> ordered = BuildStableOrder(
          arrays.air_pocket_keys,
          call.cell_place_count,
          nullptr,
          arrays.blob_labels,
          *arrays.order_buffers
      );
      !ordered.has_value()) {
    return std::unexpected(ToPressureFailure(ordered.error(), 0));
  }
  return {};
}

// For this file only: the exclusive prefix sum of the flags in first_partial_of_group over the cell places, in place:
// entry i becomes the number of flags before position i, and entry cell_place_count the total.
std::expected<void, PressureFailure> ApplyPrefixSumOfFlags(const AirPocketCall& call, PressureArrays& arrays) {
  if (!arrays.order_buffers.has_value()) {
    return BuildFailure(PressureError::kInternalFault);
  }
  if (const std::expected<void, BufferError> summed = ComputeExclusivePrefixSum(
          arrays.first_partial_of_group,
          call.cell_place_count,
          arrays.first_partial_of_group,
          *arrays.order_buffers
      );
      !summed.has_value()) {
    return std::unexpected(ToPressureFailure(summed.error(), 0));
  }
  return {};
}

// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: a count of pockets and a count of entries (or a radius), each named for what it is.
// For this file only: step 10, the air volume and the resolved flag of each pocket. The keys are the pockets of the
// cells; the stable order lists a pocket's cells in ascending place; the run flags and their prefix sum give each run
// (a pocket's cells of one cell block) an index; each run's partial is one running sum; the volume of a pocket is
// math::TreeSum over its partials in ascending block (design step 20).
std::expected<void, PressureFailure> ApplyAirVolumesOnCpu(
    const AirPocketCall& call,
    const AirPocketWork& work,
    PressureArrays& arrays,
    std::uint32_t pocket_count,
    double min_radius_in_cells
) {
  for (std::uint32_t cell_place = 0; cell_place < call.cell_place_count; ++cell_place) {
    work.keys[cell_place] = work.pocket_of_cell[cell_place];
  }
  if (const std::expected<void, PressureFailure> ordered = ApplyOrderOfCells(call, arrays); !ordered.has_value()) {
    return ordered;
  }
  for (std::uint32_t position = 0; position < call.cell_place_count; ++position) {
    work.prefix_sums[position] = ComputeIsRunStartAt(work.pocket_of_cell, work.order, position) ? 1U : 0U;
  }
  if (const std::expected<void, PressureFailure> summed = ApplyPrefixSumOfFlags(call, arrays); !summed.has_value()) {
    return summed;
  }
  for (std::uint32_t position = 0; position < call.cell_place_count; ++position) {
    if (ComputeIsRunStartAt(work.pocket_of_cell, work.order, position)) {
      work.run_partials[work.prefix_sums[position]] =
          ComputeRunPartialAt(call, work.pocket_of_cell, work.order, position);
    }
  }
  for (std::uint32_t pocket = 0; pocket < pocket_count; ++pocket) {
    const std::uint64_t failure_key = ApplyAirVolumeOfPocketAt(
        call,
        work.pocket_of_cell,
        work.order,
        work.prefix_sums,
        work.run_partials,
        min_radius_in_cells,
        pocket,
        work.pocket_fields
    );
    if (failure_key != kNoFailureKey) {
      return std::unexpected(FindAirVolumeFailureIfKeyMatches(work.pocket_fields, pocket, failure_key));
    }
  }
  return {};
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// For this file only: step 11, the overlap list. Each cell that is in an old pocket and in a new pocket has the key
// (old pocket << 32) | new pocket. The cells are put in ascending key, ties in ascending cell place, by
// BuildStableOrder, and each run of equal keys becomes one entry whose volume is the sum of the new air_volume of its
// cells in ascending place. Entry keys go to air_pocket_order and entry volumes to group_totals. blob_labels holds the
// order and is overwritten. Returns the number of entries.
std::expected<std::uint32_t, PressureFailure>
ApplyOverlapListOnCpu(const AirPocketCall& call, const AirPocketWork& work, PressureArrays& arrays) {
  for (std::uint32_t cell_place = 0; cell_place < call.cell_place_count; ++cell_place) {
    const std::uint64_t failure_key =
        ApplyOverlapKeyAt(work.old_pocket_of_cell, work.pocket_of_cell, cell_place, work.old_pocket_count, work.keys);
    if (failure_key != kNoFailureKey) {
      return std::unexpected(
          FindOverlapKeyFailureIfKeyMatches(work.old_pocket_of_cell, work.old_pocket_count, cell_place, failure_key)
      );
    }
  }
  if (const std::expected<void, PressureFailure> ordered = ApplyOrderOfCells(call, arrays); !ordered.has_value()) {
    return std::unexpected(ordered.error());
  }
  for (std::uint32_t position = 0; position < call.cell_place_count; ++position) {
    work.prefix_sums[position] = ComputeIsOverlapEntryStartAt(work.keys, work.order, position) ? 1U : 0U;
  }
  if (const std::expected<void, PressureFailure> summed = ApplyPrefixSumOfFlags(call, arrays); !summed.has_value()) {
    return std::unexpected(summed.error());
  }
  for (std::uint32_t position = 0; position < call.cell_place_count; ++position) {
    if (ComputeIsOverlapEntryStartAt(work.keys, work.order, position)) {
      ApplyOverlapEntryAt(
          call,
          work.keys,
          work.order,
          position,
          work.prefix_sums[position],
          work.entry_keys,
          work.entry_volumes
      );
    }
  }
  return work.prefix_sums[call.cell_place_count];
}

// For this file only: the numbering of the pockets, step 8, on the CPU. ApplyAirPocketIndexes writes the index of each
// cell; each cell whose label is its own place starts a fresh record. Returns the number of pockets, or kBadInput when
// the storage holds fewer.
std::expected<std::uint32_t, PressureFailure>
ApplyNumberingOnCpu(const AirPocketCall& call, const AirPocketWork& work, std::size_t storage_size) {
  const std::expected<std::uint32_t, PressureFailure> numbered = ApplyAirPocketIndexes(
      std::span<const std::uint32_t>(work.labels, call.cell_place_count),
      std::span<std::uint32_t>(work.pocket_of_cell, call.cell_place_count)
  );
  if (!numbered.has_value()) {
    return numbered;
  }
  if (*numbered > storage_size) {
    return BuildFailure(PressureError::kBadInput, static_cast<double>(*numbered), static_cast<double>(storage_size));
  }
  for (std::uint32_t cell_place = 0; cell_place < call.cell_place_count; ++cell_place) {
    if (work.labels[cell_place] == cell_place) {
      work.pocket_fields[work.pocket_of_cell[cell_place]] = BuildFreshAirPocketFields(cell_place);
    }
  }
  return *numbered;
}

// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: a count of pockets and a count of entries (or a radius), each named for what it is.
// For this file only: steps 11 and 12 on the CPU: the history of last step's gas (when there is a committed history),
// the pressures and the step limit. The pocket_fields hold step 10's class, volume and resolved flag.
std::expected<PassResult, PressureFailure> ApplyHistoryAndPressuresOnCpu(
    const AirPocketInputs& inputs,
    const AirPocketWork& work,
    std::uint32_t pocket_count,
    std::uint32_t entry_count
) {
  const AirPocketLaw law = BuildLaw(inputs);
  PassResult result;
  result.pocket_count = pocket_count;
  if (inputs.committed != nullptr) {
    result.history.next_blob_id = inputs.committed->history.next_blob_id;
    const PressureFailure failure = ApplyGasHistory(
        law,
        work.old_pocket_fields,
        work.old_pocket_count,
        work.entry_keys,
        work.entry_volumes,
        entry_count,
        work.pocket_fields,
        &result.history
    );
    if (failure.error != PressureError::kNone) {
      return std::unexpected(failure);
    }
  }
  if (const PressureFailure failure =
          ApplyPressures(law, work.pocket_fields, pocket_count, &result.history, &result.step_limit);
      failure.error != PressureError::kNone) {
    return std::unexpected(failure);
  }
  if (const PressureFailure failure = FindStepTooLongFailure(law, result.step_limit);
      failure.error != PressureError::kNone) {
    return std::unexpected(failure);
  }
  return result;
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// How the passes of one call get their labels: the passes of step 7 run over the whole grid, or the batches have
// written them (ApplyLabelsInBatches) before the passes start.
enum class LabelSource : std::uint8_t {
  kWholeGridPasses,
  kWrittenByBatches,
};

// For this file only: steps 7 to 12 on the CPU. Leaves the pockets in work.pocket_fields. With
// LabelSource::kWrittenByBatches, step 7 is not run: work.labels holds its result.
std::expected<PassResult, PressureFailure> ApplyPassesOnCpu(
    const AirPocketInputs& inputs,
    const AirPocketCall& call,
    const AirPocketWork& work,
    std::size_t storage_size,
    PressureArrays& arrays,
    LabelSource label_source
) {
  // Step 7: label the air cells with the smallest cell place of their pocket.
  if (label_source == LabelSource::kWholeGridPasses) {
    if (const std::expected<void, PressureFailure> labelled = ApplyLabelPassesOnCpu(call, work.labels);
        !labelled.has_value()) {
      return std::unexpected(labelled.error());
    }
  }
  // Step 8: number the pockets in ascending smallest cell place.
  const std::expected<std::uint32_t, PressureFailure> pocket_count = ApplyNumberingOnCpu(call, work, storage_size);
  if (!pocket_count.has_value()) {
    return std::unexpected(pocket_count.error());
  }
  // Step 9: the class of each pocket.
  if (const std::expected<void, PressureFailure> classified = ApplyClassesOnCpu(call, work); !classified.has_value()) {
    return std::unexpected(classified.error());
  }
  // Step 10: air volumes as per-group totals, and which pockets are resolved.
  ApplySizeLevelsOnCpu(call, work);
  if (const std::expected<void, PressureFailure> summed =
          ApplyAirVolumesOnCpu(call, work, arrays, *pocket_count, inputs.settings.min_radius_in_cells);
      !summed.has_value()) {
    return std::unexpected(summed.error());
  }
  // Step 11: the overlap list of last step's pockets and this step's.
  std::uint32_t entry_count = 0;
  if (inputs.committed != nullptr) {
    for (std::uint32_t old_index = 0; old_index < work.old_pocket_count; ++old_index) {
      arrays.air_pocket_old_fields.data()[old_index] = ToOldFields(inputs.committed->pockets[old_index]);
    }
    const std::expected<std::uint32_t, PressureFailure> entries = ApplyOverlapListOnCpu(call, work, arrays);
    if (!entries.has_value()) {
      return std::unexpected(entries.error());
    }
    entry_count = *entries;
  }
  // Steps 11 (the gas) and 12 (the pressures and the step limit).
  return ApplyHistoryAndPressuresOnCpu(inputs, work, *pocket_count, entry_count);
}

#if defined(FLUIDITY_HAS_GPU)
// For this file only: the failure of a GPU call that did not end as kDone.
PressureFailure ToGpuFailure(RunOnCallStatus status) {
  // A launch asks for no memory, so no bytes are asked.
  return ToPressureFailure(ToBufferError(status), 0);
}

// For this file only: the failure of a buffer call, with `bytes` the bytes asked.
std::unexpected<PressureFailure> BuildBufferFailure(BufferError error, std::uint64_t bytes) {
  return std::unexpected(ToPressureFailure(error, bytes));
}

// For this file only: reads the state of the call from the GPU. The copy waits for the GPU, so it also reports an error
// of the work before it.
std::expected<AirPocketGpuState, PressureFailure> ReadGpuState(const Buffer<AirPocketGpuState>& state) {
  AirPocketGpuState on_cpu;
  const std::expected<void, BufferError> read = ReadBuffer<AirPocketGpuState>(state, std::span(&on_cpu, 1));
  if (!read.has_value()) {
    return BuildBufferFailure(read.error(), kAirPocketGpuStateBytes);
  }
  return on_cpu;
}

// For this file only: reads item `index` of a GPU buffer of 32-bit values.
std::expected<std::uint32_t, PressureFailure> ReadGpuValue(const Buffer<std::uint32_t>& values, std::size_t index) {
  std::uint32_t on_cpu = 0;
  const std::expected<void, BufferError> read = ReadBuffer<std::uint32_t>(values, index, std::span(&on_cpu, 1));
  if (!read.has_value()) {
    return BuildBufferFailure(read.error(), sizeof(std::uint32_t));
  }
  return on_cpu;
}

// For this file only: the failure the state holds after a pass whose items offer keys, or success when the status
// record holds none. The smallest key is the CPU half's first failure, since the key orders by pass, then place. The
// key kInternalFaultFailureKey is the fault; a key that no thread holds leaves the fault the state started with.
std::expected<void, PressureFailure>
ReportFailureOfState(const AirPocketCall& call, const AirPocketWork& work, Buffer<AirPocketGpuState>& state) {
  const std::expected<AirPocketGpuState, PressureFailure> found = ReadGpuState(state);
  if (!found.has_value()) {
    return std::unexpected(found.error());
  }
  const std::uint64_t failure_key = found->status.failure_key;
  if (failure_key == kNoFailureKey) {
    return {};
  }
  if (failure_key == kInternalFaultFailureKey) {
    return BuildFailure(PressureError::kInternalFault);
  }
  if (const RunOnCallStatus started = WriteAirPocketFailureOnGpu(call, work, failure_key, state.data());
      started != RunOnCallStatus::kDone) {
    return std::unexpected(ToGpuFailure(started));
  }
  const std::expected<AirPocketGpuState, PressureFailure> written = ReadGpuState(state);
  if (!written.has_value()) {
    return std::unexpected(written.error());
  }
  return std::unexpected(written->failure);
}

// For this file only: the label passes of step 7 on the GPU. One pass is two launches and the device flag; the CPU
// reads the flag and the status after each pass and stops at the first pass that lowered no label. The pair launch
// stores with an atomic minimum, so the bound is the CPU's: after pass k every label is at most the smallest start
// label within k joined pairs, and more than n + 2 passes contradicts the steps, as on the CPU.
std::expected<void, PressureFailure>
ApplyLabelPassesOnGpu(const AirPocketCall& call, const AirPocketWork& work, Buffer<AirPocketGpuState>& state) {
  if (const RunOnCallStatus started = ApplyStartLabelsOnGpu(call, work); started != RunOnCallStatus::kDone) {
    return std::unexpected(ToGpuFailure(started));
  }
  const std::uint64_t pass_limit = std::uint64_t{call.cell_place_count} + 2;
  for (std::uint64_t pass = 0; pass < pass_limit; ++pass) {
    if (const RunOnCallStatus passed = ApplyLabelPassOnGpu(call, work, state.data());
        passed != RunOnCallStatus::kDone) {
      return std::unexpected(ToGpuFailure(passed));
    }
    const std::expected<AirPocketGpuState, PressureFailure> found = ReadGpuState(state);
    if (!found.has_value()) {
      return std::unexpected(found.error());
    }
    if (found->status.failure_key != kNoFailureKey) {
      return ReportFailureOfState(call, work, state);
    }
    if (found->is_label_lowered == 0) {
      return {};
    }
  }
  return BuildFailure(PressureError::kInternalFault, static_cast<double>(pass_limit));
}

// For this file only: the numbering of the pockets, step 8, on the GPU: the check of each label writes the root flags,
// their exclusive prefix sum gives each root its index and the pocket count, and two launches write the indexes and the
// fresh pocket_fields. Returns the number of pockets, or kBadInput when the storage holds fewer.
std::expected<std::uint32_t, PressureFailure> ApplyNumberingOnGpu(
    const AirPocketCall& call,
    const AirPocketWork& work,
    std::size_t storage_size,
    PressureArrays& arrays,
    Buffer<AirPocketGpuState>& state
) {
  if (const RunOnCallStatus checked = CheckLabelsOnGpu(call, work, state.data()); checked != RunOnCallStatus::kDone) {
    return std::unexpected(ToGpuFailure(checked));
  }
  if (const std::expected<void, PressureFailure> reported = ReportFailureOfState(call, work, state);
      !reported.has_value()) {
    return std::unexpected(reported.error());
  }
  if (const std::expected<void, PressureFailure> summed = ApplyPrefixSumOfFlags(call, arrays); !summed.has_value()) {
    return std::unexpected(summed.error());
  }
  const std::expected<std::uint32_t, PressureFailure> pocket_count =
      ReadGpuValue(arrays.first_partial_of_group, call.cell_place_count);
  if (!pocket_count.has_value()) {
    return pocket_count;
  }
  if (*pocket_count > storage_size) {
    return BuildFailure(
        PressureError::kBadInput,
        static_cast<double>(*pocket_count),
        static_cast<double>(storage_size)
    );
  }
  if (const RunOnCallStatus written = WritePocketIndexesOnGpu(call, work); written != RunOnCallStatus::kDone) {
    return std::unexpected(ToGpuFailure(written));
  }
  return *pocket_count;
}

// For this file only: step 10 on the GPU, the same chain as ApplyAirVolumesOnCpu with a launch for each loop.
std::expected<void, PressureFailure> ApplyAirVolumeChainOnGpu(
    const AirPocketCall& call,
    const AirPocketWork& work,
    PressureArrays& arrays,
    std::uint32_t pocket_count,
    double min_radius_in_cells,
    Buffer<AirPocketGpuState>& state
) {
  if (const RunOnCallStatus sized = ApplySizeLevelsOnGpu(call, work); sized != RunOnCallStatus::kDone) {
    return std::unexpected(ToGpuFailure(sized));
  }
  if (const RunOnCallStatus keyed = WritePocketKeysOnGpu(call, work); keyed != RunOnCallStatus::kDone) {
    return std::unexpected(ToGpuFailure(keyed));
  }
  if (const std::expected<void, PressureFailure> ordered = ApplyOrderOfCells(call, arrays); !ordered.has_value()) {
    return ordered;
  }
  if (const RunOnCallStatus marked = MarkRunStartsOnGpu(call, work); marked != RunOnCallStatus::kDone) {
    return std::unexpected(ToGpuFailure(marked));
  }
  if (const std::expected<void, PressureFailure> summed = ApplyPrefixSumOfFlags(call, arrays); !summed.has_value()) {
    return summed;
  }
  if (const RunOnCallStatus written = WriteRunPartialsOnGpu(call, work); written != RunOnCallStatus::kDone) {
    return std::unexpected(ToGpuFailure(written));
  }
  if (const RunOnCallStatus added = ApplyAirVolumesOnGpu(call, work, pocket_count, min_radius_in_cells, state.data());
      added != RunOnCallStatus::kDone) {
    return std::unexpected(ToGpuFailure(added));
  }
  return ReportFailureOfState(call, work, state);
}

// For this file only: the pocket_fields of the committed pockets to the GPU, a few at a time, so no CPU array grows
// with the pockets.
std::expected<void, PressureFailure>
WriteOldFieldsToGpu(std::span<const AirPocket> pockets, Buffer<AirPocketFields>& old_pocket_fields) {
  constexpr std::size_t kWindowSize = 64;
  std::array<AirPocketFields, kWindowSize> window;
  for (std::size_t first = 0; first < pockets.size(); first += kWindowSize) {
    const std::size_t window_size = std::min(kWindowSize, pockets.size() - first);
    for (std::size_t index = 0; index < window_size; ++index) {
      window[index] = ToOldFields(pockets[first + index]);
    }
    const std::expected<void, BufferError> written = WriteBuffer<AirPocketFields>(
        std::span<const AirPocketFields>(window.data(), window_size),
        old_pocket_fields,
        first
    );
    if (!written.has_value()) {
      return BuildBufferFailure(written.error(), window_size * sizeof(AirPocketFields));
    }
  }
  return {};
}

// For this file only: step 11, the overlap list, on the GPU: the keys, the stable order, the entry flags and their
// prefix sum, and one thread for each entry. Returns the number of entries.
std::expected<std::uint32_t, PressureFailure> ApplyOverlapListOnGpu(
    const AirPocketCall& call,
    const AirPocketWork& work,
    PressureArrays& arrays,
    Buffer<AirPocketGpuState>& state
) {
  if (const RunOnCallStatus keyed = WriteOverlapKeysOnGpu(call, work, state.data()); keyed != RunOnCallStatus::kDone) {
    return std::unexpected(ToGpuFailure(keyed));
  }
  if (const std::expected<void, PressureFailure> reported = ReportFailureOfState(call, work, state);
      !reported.has_value()) {
    return std::unexpected(reported.error());
  }
  if (const std::expected<void, PressureFailure> ordered = ApplyOrderOfCells(call, arrays); !ordered.has_value()) {
    return std::unexpected(ordered.error());
  }
  if (const RunOnCallStatus marked = MarkOverlapEntryStartsOnGpu(call, work); marked != RunOnCallStatus::kDone) {
    return std::unexpected(ToGpuFailure(marked));
  }
  if (const std::expected<void, PressureFailure> summed = ApplyPrefixSumOfFlags(call, arrays); !summed.has_value()) {
    return std::unexpected(summed.error());
  }
  if (const RunOnCallStatus written = WriteOverlapEntriesOnGpu(call, work); written != RunOnCallStatus::kDone) {
    return std::unexpected(ToGpuFailure(written));
  }
  return ReadGpuValue(arrays.first_partial_of_group, call.cell_place_count);
}

// For this file only: steps 7 to 12 on the GPU. Leaves the pockets in work.pocket_fields, on the GPU.
std::expected<PassResult, PressureFailure> ApplyPassesOnGpu(
    const AirPocketInputs& inputs,
    const AirPocketCall& call,
    const AirPocketWork& work,
    std::size_t storage_size,
    PressureArrays& arrays
) {
  auto built = BuildBuffer<AirPocketGpuState>(RunOn::kGpu, 1);
  if (!built.has_value()) {
    return BuildBufferFailure(built.error(), kAirPocketGpuStateBytes);
  }
  Buffer<AirPocketGpuState> state = std::move(*built);
  if (const RunOnCallStatus reset = ResetAirPocketStateOnGpu(state.data()); reset != RunOnCallStatus::kDone) {
    return std::unexpected(ToGpuFailure(reset));
  }
  // Step 7: label the air cells with the smallest cell place of their pocket.
  if (const std::expected<void, PressureFailure> labelled = ApplyLabelPassesOnGpu(call, work, state);
      !labelled.has_value()) {
    return std::unexpected(labelled.error());
  }
  // Step 8: number the pockets in ascending smallest cell place.
  const std::expected<std::uint32_t, PressureFailure> pocket_count =
      ApplyNumberingOnGpu(call, work, storage_size, arrays, state);
  if (!pocket_count.has_value()) {
    return std::unexpected(pocket_count.error());
  }
  // Step 9: the class of each pocket.
  if (const RunOnCallStatus offered = ApplyClassOffersOnGpu(call, work, state.data());
      offered != RunOnCallStatus::kDone) {
    return std::unexpected(ToGpuFailure(offered));
  }
  if (const std::expected<void, PressureFailure> reported = ReportFailureOfState(call, work, state);
      !reported.has_value()) {
    return std::unexpected(reported.error());
  }
  // Step 10: air volumes as per-group totals, and which pockets are resolved.
  if (const std::expected<void, PressureFailure> summed =
          ApplyAirVolumeChainOnGpu(call, work, arrays, *pocket_count, inputs.settings.min_radius_in_cells, state);
      !summed.has_value()) {
    return std::unexpected(summed.error());
  }
  // Step 11: the overlap list of last step's pockets and this step's.
  std::uint32_t entry_count = 0;
  const bool has_history = inputs.committed != nullptr;
  if (has_history) {
    if (const std::expected<void, PressureFailure> written =
            WriteOldFieldsToGpu(inputs.committed->pockets, arrays.air_pocket_old_fields);
        !written.has_value()) {
      return std::unexpected(written.error());
    }
    const std::expected<std::uint32_t, PressureFailure> entries = ApplyOverlapListOnGpu(call, work, arrays, state);
    if (!entries.has_value()) {
      return std::unexpected(entries.error());
    }
    entry_count = *entries;
  }
  // Steps 11 (the gas) and 12 (the pressures and the step limit), one thread.
  const std::uint64_t next_blob_id = has_history ? inputs.committed->history.next_blob_id : 1;
  if (const RunOnCallStatus sequential = ApplyHistoryAndPressuresOnGpu(
          work,
          BuildLaw(inputs),
          has_history ? HistoryUse::kWithHistory : HistoryUse::kWithoutHistory,
          *pocket_count,
          entry_count,
          next_blob_id,
          state.data()
      );
      sequential != RunOnCallStatus::kDone) {
    return std::unexpected(ToGpuFailure(sequential));
  }
  const std::expected<AirPocketGpuState, PressureFailure> found = ReadGpuState(state);
  if (!found.has_value()) {
    return std::unexpected(found.error());
  }
  if (found->has_sequential_failed != 0) {
    return std::unexpected(found->failure);
  }
  PassResult result;
  result.pocket_count = *pocket_count;
  result.history = found->history;
  result.step_limit = found->step_limit;
  return result;
}

// For this file only: the pockets from the pocket_fields on the GPU to the pocket storage, a few at a time.
std::expected<void, PressureFailure>
ReadPocketsFromGpu(const Buffer<AirPocketFields>& pocket_fields, std::span<AirPocket> pockets) {
  constexpr std::size_t kWindowSize = 64;
  std::array<AirPocketFields, kWindowSize> window;
  for (std::size_t first = 0; first < pockets.size(); first += kWindowSize) {
    const std::size_t window_size = std::min(kWindowSize, pockets.size() - first);
    const std::expected<void, BufferError> read =
        ReadBuffer<AirPocketFields>(pocket_fields, first, std::span<AirPocketFields>(window.data(), window_size));
    if (!read.has_value()) {
      return BuildBufferFailure(read.error(), window_size * sizeof(AirPocketFields));
    }
    for (std::size_t index = 0; index < window_size; ++index) {
      pockets[first + index] = ToAirPocket(window[index]);
    }
  }
  return {};
}
#endif

// For this file only: steps 7 to 12 on the processor of the call, then the pockets to the storage. A call with batched
// labels is always on the CPU (CheckBatchesAreCutForTheGrid).
std::expected<PassResult, PressureFailure> ApplyPassesOnProcessor(
    [[maybe_unused]] RunOn run_on,
    const AirPocketInputs& inputs,
    const AirPocketCall& call,
    const AirPocketWork& work,
    std::span<AirPocket> storage,
    PressureArrays& arrays,
    LabelSource label_source
) {
#if defined(FLUIDITY_HAS_GPU)
  if (run_on != RunOn::kCpu) {
    const std::expected<PassResult, PressureFailure> passes =
        ApplyPassesOnGpu(inputs, call, work, storage.size(), arrays);
    if (!passes.has_value()) {
      return passes;
    }
    if (const std::expected<void, PressureFailure> read =
            ReadPocketsFromGpu(arrays.air_pocket_fields, storage.first(passes->pocket_count));
        !read.has_value()) {
      return std::unexpected(read.error());
    }
    return passes;
  }
#endif
  const std::expected<PassResult, PressureFailure> passes =
      ApplyPassesOnCpu(inputs, call, work, storage.size(), arrays, label_source);
  if (!passes.has_value()) {
    return passes;
  }
  for (std::uint32_t pocket = 0; pocket < passes->pocket_count; ++pocket) {
    storage[pocket] = ToAirPocket(work.pocket_fields[pocket]);
  }
  return passes;
}

}  // namespace

std::expected<std::uint32_t, PressureFailure>
ApplyAirPocketIndexes(std::span<const std::uint32_t> labels, std::span<std::uint32_t> pocket_of_cell) {
  if (labels.size() != pocket_of_cell.size()) {
    return BuildFailure(PressureError::kBadInput, static_cast<double>(labels.size()));
  }
  std::uint32_t pocket_count = 0;
  for (std::uint32_t cell_place = 0; cell_place < labels.size(); ++cell_place) {
    // The label is the smallest cell place of the pocket, so it is at most this cell's place, which also keeps it
    // inside the grid, and the cell it names stands for the pocket, so its own label is itself.
    if (ComputeLabelError(labels.data(), cell_place) != PressureError::kNone) {
      return BuildCellFailure(PressureError::kInternalFault, cell_place, static_cast<double>(labels[cell_place]));
    }
    const std::uint32_t label = labels[cell_place];
    if (label == kNoAirPocket) {
      pocket_of_cell[cell_place] = kNoAirPocket;
    } else if (label == cell_place) {
      pocket_of_cell[cell_place] = pocket_count;
      ++pocket_count;
    } else {
      pocket_of_cell[cell_place] = pocket_of_cell[label];
    }
  }
  return pocket_count;
}

namespace {

// For this file only: steps 1 to 7, the checks, in order. They change nothing.
std::expected<void, PressureFailure>
CheckCall(const AirPocketInputs& inputs, const AirPocketArrays& outputs, PressureBuffers& buffers) {
  if (const std::expected<void, PressureFailure> checked = CheckPointersAndSettings(inputs, outputs);
      !checked.has_value()) {
    return checked;
  }
  if (const std::expected<void, PressureFailure> checked = CheckRangeIsWholeGrid(inputs); !checked.has_value()) {
    return checked;
  }
  if (const std::expected<void, PressureFailure> checked = CheckGeometryIsOfThisTry(inputs); !checked.has_value()) {
    return checked;
  }
  if (const std::expected<void, PressureFailure> checked = CheckArraysAreOfTheGrid(inputs, outputs, buffers);
      !checked.has_value()) {
    return checked;
  }
  if (const std::expected<void, PressureFailure> checked = CheckSizes(inputs, outputs, ToPressureArrays(buffers));
      !checked.has_value()) {
    return checked;
  }
  if (const std::expected<void, PressureFailure> checked = CheckProcessors(inputs, outputs, buffers);
      !checked.has_value()) {
    return checked;
  }
  return CheckBatchesAreCutForTheGrid(inputs, buffers);
}

// For this file only: the call of the per-item steps over the arrays of the inputs, on the grid's processor.
AirPocketCall BuildCall(const AirPocketInputs& inputs) {
  const grid::StaggeredGrid& staggered_grid = *inputs.grid;
  const RunOn run_on = staggered_grid.run_on();
  const GeometrySnapshotOnProcessor geometry = ToGeometrySnapshotOnProcessor(inputs.geometry);
  return {
      .tables = staggered_grid.tables(run_on),
      .cells = geometry.cells,
      .face_pieces = geometry.face_pieces,
      .grid_edge_is_open_to_sky = inputs.grid_edge_is_open_to_sky->data(),
      .holds_tracked_gas = inputs.holds_tracked_gas != nullptr ? inputs.holds_tracked_gas->data() : nullptr,
      .cell_place_count = staggered_grid.counts().cell_blocks * kCellPlacesInBlock,
      .face_place_count = staggered_grid.counts().cell_blocks * kFacePlacesInBlock,
  };
}

}  // namespace

std::expected<void, PressureFailure> ApplyAirLabelsInBatches(
    const AirPocketInputs& inputs,
    AirPocketArrays outputs,
    PressureBuffers& buffers,
    BatchLabelJoins joins
) {
  if (const std::expected<void, PressureFailure> checked = CheckCall(inputs, outputs, buffers); !checked.has_value()) {
    return checked;
  }
  if (FindSolveBatches(buffers) == nullptr) {
    return BuildFailure(PressureError::kBadInput);
  }
  return ApplyLabelsInBatches(BuildCall(inputs), buffers, joins);
}

std::expected<AirPockets, PressureFailure>
FindAirPockets(const AirPocketInputs& inputs, AirPocketArrays outputs, PressureBuffers& buffers) {
  // Steps: 1 check the pointers and settings  2 check the range  3 check the geometry's mark  4 check the arrays are of
  //   the grid  5 check the sizes  6 check the processors (in the batched layout also that the batches are cut for the
  //   grid)  7 label the air cells  8 number the pockets  9 classes  10 air volumes and resolved pockets  11 history of
  //   the gas  12 pressures and the step limit
  // Steps 1 to 6 change nothing. In the batched layout step 7 is three sweeps over the batches, the numbering writes
  // the pocket of each cell to the final labels' array, and pocket_of_cell, with the pocket storage, is written once
  // after step 12 has succeeded: a failure leaves the outputs as they were.
  if (const std::expected<void, PressureFailure> checked = CheckCall(inputs, outputs, buffers); !checked.has_value()) {
    return std::unexpected(checked.error());
  }
  PressureArrays& arrays = ToPressureArrays(buffers);
  const grid::StaggeredGrid& staggered_grid = *inputs.grid;
  const RunOn run_on = staggered_grid.run_on();
  const AirPocketCall call = BuildCall(inputs);
  const bool is_batched = FindSolveBatches(buffers) != nullptr;
  const LabelSource label_source = is_batched ? LabelSource::kWrittenByBatches : LabelSource::kWholeGridPasses;
  if (is_batched) {
    if (const std::expected<void, PressureFailure> labelled =
            ApplyLabelsInBatches(call, buffers, BatchLabelJoins::kJoined);
        !labelled.has_value()) {
      return std::unexpected(labelled.error());
    }
  }
  // The labels array serves as the order once step 8 is done; the arrays of the volumes serve the overlap list after
  // step 10: keys, prefix sums, and the order are rewritten, the entries have arrays of their own. In the batched
  // layout the pocket of each cell goes to the final labels' array first, which the labels no longer need.
  std::uint32_t* pocket_of_cell = is_batched ? arrays.final_labels.data() : outputs.pocket_of_cell->data();
  const AirPocketWork work = {
      .labels = arrays.blob_labels.data(),
      .pocket_of_cell = pocket_of_cell,
      .old_pocket_of_cell = inputs.committed != nullptr ? inputs.committed->pocket_of_cell->data() : nullptr,
      .pocket_fields = arrays.air_pocket_fields.data(),
      .old_pocket_fields = arrays.air_pocket_old_fields.data(),
      .old_pocket_count =
          inputs.committed != nullptr ? static_cast<std::uint32_t>(inputs.committed->pockets.size()) : 0,
      .prefix_sums = arrays.first_partial_of_group.data(),
      .order = arrays.blob_labels.data(),
      .keys = arrays.air_pocket_keys.data(),
      .run_partials = arrays.block_partials.data(),
      .entry_keys = arrays.air_pocket_order.data(),
      .entry_volumes = arrays.group_totals.data(),
  };
  const std::expected<PassResult, PressureFailure> passes =
      ApplyPassesOnProcessor(run_on, inputs, call, work, outputs.pocket_storage, arrays, label_source);
  if (!passes.has_value()) {
    return std::unexpected(passes.error());
  }
  if (is_batched) {
    std::uint32_t* final_pocket_of_cell = outputs.pocket_of_cell->data();
    for (std::uint32_t cell_place = 0; cell_place < call.cell_place_count; ++cell_place) {
      final_pocket_of_cell[cell_place] = pocket_of_cell[cell_place];
    }
  }
  return AirPockets{
      .pockets = outputs.pocket_storage.first(passes->pocket_count),
      .pocket_of_cell = outputs.pocket_of_cell,
      .history =
          {
              .vented = passes->history.vented,
              .too_small = passes->history.too_small,
              .unmatched = passes->history.unmatched,
              .next_blob_id = passes->history.next_blob_id,
          },
      .step_limit = passes->step_limit.value,
  };
}

}  // namespace fluidity::pressure
