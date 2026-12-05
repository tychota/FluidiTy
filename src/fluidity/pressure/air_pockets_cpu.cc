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
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/pressure/air_pocket_math.h"
#include "fluidity/pressure/air_pockets.h"
#include "fluidity/pressure/air_pockets_internal.h"
#include "fluidity/pressure/block_sums.h"
#include "fluidity/pressure/failure_mapping.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/label_propagation.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_error.h"

namespace fluidity::pressure {
namespace {

// The overlap key of a cell that is in no old pocket or in no new pocket: it sorts after every real key, since a pocket
// index is below kNoAirPocket.
constexpr std::uint64_t kNoOverlapKey = 0xFFFFFFFFFFFFFFFFULL;
constexpr std::uint32_t kNoEntry = 0xFFFFFFFFU;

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

// For this file only: everything the passes over cells and face pieces read, on the CPU.
struct AirCall {
  grid::GridTables tables{};
  const CellGeometry* cells = nullptr;
  const FacePieceGeometry* face_pieces = nullptr;
  const std::uint8_t* grid_edge_is_open_to_sky = nullptr;
  const std::uint8_t* holds_tracked_gas = nullptr;  // Null: the scene has no gas.
  std::uint32_t cell_place_count = 0;
  std::uint32_t face_place_count = 0;
};

// For this file only: whether a cell place is an air cell: an active cell whose centre is in air and that holds no
// tracked gas.
bool ComputeIsAirCell(const AirCall& call, std::uint32_t cell_place) {
  const bool is_active = call.tables.cell_states[cell_place] == grid::CellState::kActive;
  const bool is_centre_in_air = call.cells[cell_place].content == CellContent::kAir;
  const bool is_free_of_gas = call.holds_tracked_gas == nullptr || call.holds_tracked_gas[cell_place] == 0;
  return is_active && is_centre_in_air && is_free_of_gas;
}

// For this file only: where the air of one face piece leads.
enum class OpeningKind : std::uint8_t {
  kNone,  // No air in the open part, or an air cell beside a cell that is not an air cell.
  kJoinsTwoAirCells,
  kLeadsToAtmosphere,  // Out of the grid through an edge marked as open to the sky.
  kLeadsToUnknownFrontier,  // Out of the grid through an edge that is not marked.
};

// For this file only: the opening of one face piece, or the error that its place or its tables cause.
struct Opening {
  OpeningKind kind = OpeningKind::kNone;
  std::uint32_t air_cell = grid::kNoIndex;  // The air cell of an opening out of the grid, or the first of two.
  std::uint32_t other_air_cell = grid::kNoIndex;  // The second air cell of an opening that joins two.
  PressureError error = PressureError::kNone;
};

// For this file only: the opening of the face piece at `face_place`. A piece with no air, or none kept there, is
// kNone. A piece of kind kOutsidePiece is kBadInput (the grid is a grid piece, which this call does not take); a
// piece whose cell the tables do not give is kInternalFault.
Opening ComputeOpeningOfFacePiece(const AirCall& call, std::uint32_t face_place) {
  const grid::FacePieceKind piece_kind = call.tables.face_piece_kinds[face_place];
  if (piece_kind == grid::FacePieceKind::kNotAPiece) {
    return {};
  }
  if (piece_kind == grid::FacePieceKind::kOutsidePiece) {
    return {.error = PressureError::kBadInput};
  }
  if (!(call.face_pieces[face_place].air_open_area > 0.0)) {
    return {};
  }
  const grid::FacePlaceIndex face = {.value = face_place};
  const std::uint32_t cell_low = grid::FindCellLow(call.tables, face).value;
  const std::uint32_t cell_high = grid::FindCellHigh(call.tables, face).value;
  if (piece_kind == grid::FacePieceKind::kBetweenCells) {
    if (cell_low == grid::kNoIndex || cell_high == grid::kNoIndex) {
      return {.error = PressureError::kInternalFault};
    }
    if (ComputeIsAirCell(call, cell_low) && ComputeIsAirCell(call, cell_high)) {
      return {.kind = OpeningKind::kJoinsTwoAirCells, .air_cell = cell_low, .other_air_cell = cell_high};
    }
    return {};
  }
  // A grid edge piece has a cell on one side only: the high side for kGridEdgeLow, the low side for kGridEdgeHigh.
  const std::uint32_t cell_inside = piece_kind == grid::FacePieceKind::kGridEdgeLow ? cell_high : cell_low;
  if (cell_inside == grid::kNoIndex) {
    return {.error = PressureError::kInternalFault};
  }
  if (!ComputeIsAirCell(call, cell_inside)) {
    return {};
  }
  const bool is_open_to_sky = call.grid_edge_is_open_to_sky[face_place] != 0;
  return {
      .kind = is_open_to_sky ? OpeningKind::kLeadsToAtmosphere : OpeningKind::kLeadsToUnknownFrontier,
      .air_cell = cell_inside,
  };
}

// For this file only: the failure of a face piece whose opening could not be found.
std::unexpected<PressureFailure> BuildOpeningFailure(PressureError error, std::uint32_t face_place) {
  return std::unexpected(PressureFailure{.error = error, .face_piece_index = {.value = face_place}});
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

// For this file only: step 5. The buffers' working arrays hold every cell place, the committed history is usable, and
// the storage is not empty of room for the committed ids.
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

// For this file only: step 6. The grid, the buffers and every array are on the CPU: the GPU half is not built yet.
std::expected<void, PressureFailure>
CheckProcessors(const AirPocketInputs& inputs, const AirPocketArrays& outputs, const PressureBuffers& buffers) {
  bool is_everything_on_cpu = inputs.grid->run_on() == RunOn::kCpu && buffers.run_on() == RunOn::kCpu
      && inputs.geometry.cells->run_on() == RunOn::kCpu && inputs.geometry.face_pieces->run_on() == RunOn::kCpu
      && inputs.grid_edge_is_open_to_sky->run_on() == RunOn::kCpu && outputs.pocket_of_cell->run_on() == RunOn::kCpu;
  if (inputs.holds_tracked_gas != nullptr) {
    is_everything_on_cpu = is_everything_on_cpu && inputs.holds_tracked_gas->run_on() == RunOn::kCpu;
  }
  if (inputs.committed != nullptr) {
    is_everything_on_cpu = is_everything_on_cpu && inputs.committed->pocket_of_cell->run_on() == RunOn::kCpu;
  }
  if (!is_everything_on_cpu) {
    return BuildFailure(PressureError::kRunOnCallFailed);
  }
  return {};
}

// For this file only: the label passes. Starts every air cell at its own place and every other cell at kNoAirPocket,
// then lowers the labels over the joined pairs and by pointer jumping, pass after pass, until a pass changes nothing.
// Each pass lowers a label to the smallest label within one more joined pair, so a grid of n cells is settled after n
// passes and the pass that sees no change is the next: more than n + 2 passes contradicts the steps.
std::expected<void, PressureFailure> ApplyLabelPasses(const AirCall& call, std::uint32_t* labels) {
  for (std::uint32_t cell_place = 0; cell_place < call.cell_place_count; ++cell_place) {
    labels[cell_place] = ComputeIsAirCell(call, cell_place) ? cell_place : kNoAirPocket;
  }
  const std::uint64_t pass_limit = std::uint64_t{call.cell_place_count} + 2;
  for (std::uint64_t pass = 0; pass < pass_limit; ++pass) {
    bool is_changed = false;
    for (std::uint32_t face_place = 0; face_place < call.face_place_count; ++face_place) {
      const Opening opening = ComputeOpeningOfFacePiece(call, face_place);
      if (opening.error != PressureError::kNone) {
        return BuildOpeningFailure(opening.error, face_place);
      }
      if (opening.kind != OpeningKind::kJoinsTwoAirCells) {
        continue;
      }
      // Both calls run whatever the first returns: `||` would skip the second when the first changed a label.
      const bool is_first_lowered = ApplySmallestLabel(labels, opening.air_cell, &opening.other_air_cell, 1);
      const bool is_second_lowered = ApplySmallestLabel(labels, opening.other_air_cell, &opening.air_cell, 1);
      is_changed = is_changed || is_first_lowered || is_second_lowered;
    }
    for (std::uint32_t cell_place = 0; cell_place < call.cell_place_count; ++cell_place) {
      if (labels[cell_place] != kNoAirPocket && ApplyPointerJump(labels, cell_place)) {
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

// For this file only: the classes of the pockets. A pocket is vented when one of its openings leads to the
// atmosphere, else of an unknown frontier when one leads to an unknown frontier, else enclosed. `pockets` holds
// kEnclosed everywhere on entry.
std::expected<void, PressureFailure>
ApplyPocketClasses(const AirCall& call, const std::uint32_t* pocket_of_cell, std::span<AirPocket> pockets) {
  for (std::uint32_t face_place = 0; face_place < call.face_place_count; ++face_place) {
    const Opening opening = ComputeOpeningOfFacePiece(call, face_place);
    if (opening.error != PressureError::kNone) {
      return BuildOpeningFailure(opening.error, face_place);
    }
    if (opening.kind == OpeningKind::kNone || opening.kind == OpeningKind::kJoinsTwoAirCells) {
      continue;
    }
    AirPocket& pocket = pockets[pocket_of_cell[opening.air_cell]];
    if (opening.kind == OpeningKind::kLeadsToAtmosphere) {
      pocket.pocket_class = AirPocketClass::kVented;
    } else if (pocket.pocket_class != AirPocketClass::kVented) {
      pocket.pocket_class = AirPocketClass::kUnknownFrontier;
    }
  }
  return {};
}

// For this file only: the air volume of each pocket as a per-group total (design step 20): for each cell block the
// pocket's cells in ascending place, one running sum starting at +0.0, then math::TreeSum over the block partials in
// ascending block (ComputeGroupTotals). The arrays of `arrays` serve as scratch: air_pocket_keys holds the block last
// counted for each pocket (block + 1, 0 for none) and air_pocket_order the number of partials written so far for each
// pocket; block_partials holds the partials of all pockets side by side, first_partial_of_group where each pocket's
// start, and group_totals the totals.
std::expected<void, PressureFailure> ComputeAirVolumes(
    const AirCall& call,
    const std::uint32_t* pocket_of_cell,
    std::span<AirPocket> pockets,
    PressureArrays& arrays
) {
  const auto pocket_count = static_cast<std::uint32_t>(pockets.size());
  std::uint64_t* last_block_mark = arrays.air_pocket_keys.data();
  std::uint64_t* written_partial_count = arrays.air_pocket_order.data();
  std::uint32_t* first_partial = arrays.first_partial_of_group.data();
  double* block_partials = arrays.block_partials.data();
  const auto cells_per_block = static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);

  // Step 1: count the blocks each pocket touches; entry pocket + 1 of first_partial holds the count.
  for (std::uint32_t pocket = 0; pocket < pocket_count; ++pocket) {
    last_block_mark[pocket] = 0;
    first_partial[pocket + 1] = 0;
  }
  first_partial[0] = 0;
  for (std::uint32_t cell_place = 0; cell_place < call.cell_place_count; ++cell_place) {
    const std::uint32_t pocket = pocket_of_cell[cell_place];
    if (pocket == kNoAirPocket) {
      continue;
    }
    const std::uint64_t block_mark = std::uint64_t{cell_place / cells_per_block} + 1;
    if (last_block_mark[pocket] != block_mark) {
      last_block_mark[pocket] = block_mark;
      ++first_partial[pocket + 1];
    }
  }
  // Step 2: the start of each pocket's partials. Their number is at most the number of air cells.
  for (std::uint32_t pocket = 0; pocket < pocket_count; ++pocket) {
    first_partial[pocket + 1] += first_partial[pocket];
  }
  // Step 3: one partial for each pocket and block: a running sum of the pocket's cells of the block, in ascending
  // place since the cells are visited in that order.
  for (std::uint32_t pocket = 0; pocket < pocket_count; ++pocket) {
    last_block_mark[pocket] = 0;
    written_partial_count[pocket] = 0;
  }
  for (std::uint32_t cell_place = 0; cell_place < call.cell_place_count; ++cell_place) {
    const std::uint32_t pocket = pocket_of_cell[cell_place];
    if (pocket == kNoAirPocket) {
      continue;
    }
    const std::uint64_t block_mark = std::uint64_t{cell_place / cells_per_block} + 1;
    if (last_block_mark[pocket] != block_mark) {
      last_block_mark[pocket] = block_mark;
      block_partials[first_partial[pocket] + written_partial_count[pocket]] = 0.0;
      ++written_partial_count[pocket];
    }
    block_partials[first_partial[pocket] + written_partial_count[pocket] - 1] += call.cells[cell_place].air_volume;
  }
  // Step 4: the tree sum over each pocket's partials.
  if (const std::expected<void, PressureFailure> summed =
          ComputeGroupTotals(arrays.block_partials, arrays.first_partial_of_group, pocket_count, arrays.group_totals);
      !summed.has_value()) {
    return std::unexpected(summed.error());
  }
  for (std::uint32_t pocket = 0; pocket < pocket_count; ++pocket) {
    const double air_volume = arrays.group_totals.data()[pocket];
    if (!math::IsFinite(air_volume)) {
      return BuildCellFailure(PressureError::kNotFinite, pockets[pocket].first_cell_index.value, air_volume);
    }
    pockets[pocket].air_volume = air_volume;
  }
  return {};
}

// For this file only: the width of the widest cell of each pocket, in m, written to widest_cell_width (one entry per
// pocket). Every cell of a pocket is an active cell, so its size level gives its width.
void ComputeWidestCellWidths(
    const AirCall& call,
    const std::uint32_t* pocket_of_cell,
    std::size_t pocket_count,
    double* widest_cell_width
) {
  for (std::size_t pocket = 0; pocket < pocket_count; ++pocket) {
    widest_cell_width[pocket] = 0.0;
  }
  for (std::uint32_t cell_place = 0; cell_place < call.cell_place_count; ++cell_place) {
    const std::uint32_t pocket = pocket_of_cell[cell_place];
    if (pocket == kNoAirPocket) {
      continue;
    }
    const grid::CellPlaceIndex cell = {.value = cell_place};
    const grid::CellBlockIndex block = grid::ToCellBlockIndex(cell);
    const double cell_width = grid::ComputeCellWidth(call.tables.frame, grid::ToSizeLevel(call.tables, block));
    widest_cell_width[pocket] = std::max(widest_cell_width[pocket], cell_width);
  }
}

// For this file only: whether each pocket is resolved: its air volume is above 0 and its equivalent radius is at least
// min_radius_in_cells widths of its widest cell.
void ApplyResolvedFlags(double min_radius_in_cells, const double* widest_cell_width, std::span<AirPocket> pockets) {
  for (std::size_t pocket = 0; pocket < pockets.size(); ++pocket) {
    AirPocket& air_pocket = pockets[pocket];
    const bool has_air = air_pocket.air_volume > 0.0;
    const double equivalent_radius = ComputeEquivalentRadius(has_air ? air_pocket.air_volume : 0.0);
    air_pocket.is_resolved = has_air && equivalent_radius >= min_radius_in_cells * widest_cell_width[pocket];
  }
}

// For this file only: the overlap list. Each cell that is in an old pocket and in a new pocket has the key
// (old pocket << 32) | new pocket. The cells are put in ascending key, ties in ascending cell place, by
// BuildStableOrder, and each run of equal keys becomes one entry whose volume is the sum of the new air_volume of its
// cells in ascending place. Entry keys go to air_pocket_order and entry volumes to group_totals. blob_labels holds the
// order and is overwritten. Returns the number of entries.
std::expected<std::uint32_t, PressureFailure> BuildOverlapList(
    const AirCall& call,
    const AirPockets& committed,
    const std::uint32_t* pocket_of_cell,
    PressureArrays& arrays
) {
  if (!arrays.order_buffers.has_value()) {
    return BuildFailure(PressureError::kInternalFault);
  }
  std::uint64_t* cell_keys = arrays.air_pocket_keys.data();
  const std::uint32_t* old_pocket_of_cell = committed.pocket_of_cell->data();
  std::uint32_t overlapped_cell_count = 0;
  for (std::uint32_t cell_place = 0; cell_place < call.cell_place_count; ++cell_place) {
    const std::uint32_t old_pocket = old_pocket_of_cell[cell_place];
    const std::uint32_t new_pocket = pocket_of_cell[cell_place];
    if (old_pocket != kNoAirPocket && old_pocket >= committed.pockets.size()) {
      return BuildCellFailure(PressureError::kBadInput, cell_place, static_cast<double>(old_pocket));
    }
    const bool is_in_both = old_pocket != kNoAirPocket && new_pocket != kNoAirPocket;
    cell_keys[cell_place] = is_in_both ? (std::uint64_t{old_pocket} << 32U) | new_pocket : kNoOverlapKey;
    if (is_in_both) {
      ++overlapped_cell_count;
    }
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
  const std::uint32_t* order = arrays.blob_labels.data();
  std::uint64_t* entry_keys = arrays.air_pocket_order.data();
  double* entry_volumes = arrays.group_totals.data();
  std::uint32_t entry_count = 0;
  for (std::uint32_t position = 0; position < overlapped_cell_count; ++position) {
    const std::uint32_t cell_place = order[position];
    const std::uint64_t key = cell_keys[cell_place];
    const bool is_next_entry = entry_count == 0 || entry_keys[entry_count - 1] != key;
    if (is_next_entry) {
      entry_keys[entry_count] = key;
      entry_volumes[entry_count] = 0.0;
      ++entry_count;
    }
    entry_volumes[entry_count - 1] += call.cells[cell_place].air_volume;
  }
  return entry_count;
}

// For this file only: what the history of last step's gas needs besides the pockets.
struct HistoryCall {
  const AirPockets* committed = nullptr;
  const std::uint64_t* entry_keys = nullptr;  // (old pocket << 32) | new pocket, ascending.
  const double* entry_volumes = nullptr;  // m3, one per entry.
  std::uint32_t entry_count = 0;
  double* inherited_overlap = nullptr;  // m3, one per new pocket: the overlap behind its blob_id, 0 when none.
  AirPocketSettings settings;
  double atmosphere_root = 0;  // Pa^(1/heat_ratio): the atmosphere pressure to that power.
};

// For this file only: the new pocket of an entry, from its key.
std::uint32_t ToNewPocket(const HistoryCall& call, std::uint32_t entry) {
  return static_cast<std::uint32_t>(call.entry_keys[entry] & 0xFFFFFFFFULL);
}

// For this file only: the entries [first_entry, end_entry) of the overlap list that belong to one old pocket.
struct EntryRange {
  std::uint32_t first_entry = 0;
  std::uint32_t end_entry = 0;
};

// For this file only: what the entries of one old pocket say about where its gas can go: the
// sum of its overlaps, in m3, and the entry of the receiver it nominates, the enclosed resolved pocket with the largest
// overlap (the lowest pocket on a tie), kNoEntry when none is.
struct OutgoingEdges {
  double total_volume = 0;
  std::uint32_t nominated_entry = kNoEntry;
};

// For this file only: sums the overlaps of one old pocket and finds its nomination. An edge into a pocket of class
// kUnknownFrontier is kAirPocketFateUnknown: the gas can no longer be followed.
std::expected<OutgoingEdges, PressureFailure>
SummarizeEdges(const HistoryCall& call, std::span<const AirPocket> pockets, const EntryRange& entries) {
  OutgoingEdges edges;
  for (std::uint32_t entry = entries.first_entry; entry < entries.end_entry; ++entry) {
    const AirPocket& new_pocket = pockets[ToNewPocket(call, entry)];
    if (new_pocket.pocket_class == AirPocketClass::kUnknownFrontier) {
      return BuildCellFailure(
          PressureError::kAirPocketFateUnknown,
          new_pocket.first_cell_index.value,
          call.entry_volumes[entry]
      );
    }
    edges.total_volume += call.entry_volumes[entry];
    const bool is_receiver = new_pocket.pocket_class == AirPocketClass::kEnclosed && new_pocket.is_resolved;
    const bool is_larger_than_nominated =
        edges.nominated_entry == kNoEntry || call.entry_volumes[entry] > call.entry_volumes[edges.nominated_entry];
    if (is_receiver && is_larger_than_nominated) {
      edges.nominated_entry = entry;
    }
  }
  return edges;
}

// For this file only: one share of an old pocket's gas that goes to one new pocket.
struct GasShare {
  double amount = 0;  // m3 Pa^(1/heat_ratio).
  double overlap = 0;  // m3: the overlap of the two pockets.
  std::uint64_t old_blob_id = 0;
  bool is_nominated = false;  // The new pocket is the one the old pocket nominated.
};

// For this file only: gives one share to the new pocket `new_index`: to the history when the pocket is vented or not
// resolved, else to the pocket's gas, stored at atmosphere pressure. A nominated enclosed resolved pocket takes the old
// blob_id when it has none, or when the overlap is larger than that of the old pocket it took it from, or equal with a
// lower old blob_id.
void ApplyGasShare(
    const HistoryCall& call,
    const GasShare& share,
    std::uint32_t new_index,
    std::span<AirPocket> pockets,
    BlobHistory& history
) {
  AirPocket& new_pocket = pockets[new_index];
  if (new_pocket.pocket_class == AirPocketClass::kVented) {
    history.vented += share.amount;
    return;
  }
  if (!new_pocket.is_resolved) {
    history.too_small += share.amount;
    return;
  }
  // The volume that gas fills at the atmosphere pressure is its amount over atmosphere^(1 / heat_ratio).
  new_pocket.rest_volume += share.amount / call.atmosphere_root;
  const double inherited_overlap = call.inherited_overlap[new_index];
  const bool is_first_nomination = new_pocket.blob_id == 0;
  const bool is_larger_overlap = share.overlap > inherited_overlap;
  const bool is_tie_with_lower_blob_id = share.overlap == inherited_overlap && share.old_blob_id < new_pocket.blob_id;
  if (share.is_nominated && (is_first_nomination || is_larger_overlap || is_tie_with_lower_blob_id)) {
    new_pocket.blob_id = share.old_blob_id;
    call.inherited_overlap[new_index] = share.overlap;
  }
}

// For this file only: shares out the gas of every tracked old pocket (design step 11) and returns what became of it.
// The new pockets are `pockets`, with their class and is_resolved set. Their blob_id, rest_volume and rest_pressure are
// 0 on entry; an enclosed resolved pocket gets its inherited gas and blob_id (neither when it got no share). The old
// pockets are visited in ascending index and each one's edges in ascending new pocket, so every sum has one order.
std::expected<BlobHistory, PressureFailure> ApplyGasHistory(const HistoryCall& call, std::span<AirPocket> pockets) {
  const AirPockets& committed = *call.committed;
  BlobHistory history = {.next_blob_id = committed.history.next_blob_id};
  for (std::size_t pocket = 0; pocket < pockets.size(); ++pocket) {
    call.inherited_overlap[pocket] = 0.0;
  }
  std::uint32_t end_entry = 0;
  for (std::uint32_t old_index = 0; old_index < committed.pockets.size(); ++old_index) {
    const AirPocket& old_pocket = committed.pockets[old_index];
    const std::uint32_t first_entry = end_entry;
    while (end_entry < call.entry_count && (call.entry_keys[end_entry] >> 32U) == old_index) {
      ++end_entry;
    }
    if (old_pocket.blob_id == 0) {
      continue;
    }
    const double gas_amount =
        ComputeGasAmount(old_pocket.rest_volume, old_pocket.rest_pressure, call.settings.heat_ratio);
    if (!math::IsFinite(gas_amount)) {
      return BuildFailure(PressureError::kNotFinite, gas_amount);
    }
    const std::expected<OutgoingEdges, PressureFailure> edges =
        SummarizeEdges(call, pockets, {.first_entry = first_entry, .end_entry = end_entry});
    if (!edges.has_value()) {
      return std::unexpected(edges.error());
    }
    if (!math::IsFinite(edges->total_volume)) {
      return BuildFailure(PressureError::kNotFinite, edges->total_volume);
    }
    // No entry, or entries of volume 0 only: the gas found no pocket.
    if (!(edges->total_volume > 0.0)) {
      history.unmatched += gas_amount;
      continue;
    }
    for (std::uint32_t entry = first_entry; entry < end_entry; ++entry) {
      const GasShare share = {
          .amount = gas_amount * (call.entry_volumes[entry] / edges->total_volume),
          .overlap = call.entry_volumes[entry],
          .old_blob_id = old_pocket.blob_id,
          .is_nominated = entry == edges->nominated_entry,
      };
      ApplyGasShare(call, share, ToNewPocket(call, entry), pockets, history);
    }
  }
  return history;
}

// For this file only: the smallest step limit over the enclosed resolved pockets, and the first cell of the pocket
// that holds it.
struct StepLimit {
  double value = std::numeric_limits<double>::infinity();  // s.
  std::uint32_t first_cell_place = grid::kNoIndex;
};

// For this file only: the gas and the pressure of each pocket, and the step limit. An enclosed resolved pocket takes
// the atmosphere as its rest pressure, the volume of its gas (or its own air volume when it got none) as rest volume,
// and a new blob_id when it inherited none; its pressure follows the gas law. Every other pocket is at the atmosphere
// and carries no gas.
std::expected<StepLimit, PressureFailure> ApplyPressures(
    const AirPocketSettings& settings,
    double lightest_density,
    std::span<AirPocket> pockets,
    std::uint64_t* next_blob_id
) {
  StepLimit step_limit;
  for (AirPocket& pocket : pockets) {
    const bool is_pressure_of_its_own = pocket.pocket_class == AirPocketClass::kEnclosed && pocket.is_resolved;
    if (!is_pressure_of_its_own) {
      pocket.blob_id = 0;
      pocket.rest_volume = 0.0;
      pocket.rest_pressure = 0.0;
      pocket.pressure = settings.atmosphere_pressure;
      pocket.pressure_above_atmosphere = 0.0;
      continue;
    }
    if (!(lightest_density > 0.0)) {
      return BuildFailure(PressureError::kBadInput, lightest_density);
    }
    if (!(pocket.rest_volume > 0.0)) {
      pocket.rest_volume = pocket.air_volume;
    }
    pocket.rest_pressure = settings.atmosphere_pressure;
    if (pocket.blob_id == 0) {
      pocket.blob_id = *next_blob_id;
      ++*next_blob_id;
    }
    pocket.pressure =
        ComputeAirPocketPressure(pocket.rest_volume, pocket.rest_pressure, pocket.air_volume, settings.heat_ratio);
    const bool is_pressure_usable = math::IsFinite(pocket.pressure) && pocket.pressure > 0.0;
    if (!is_pressure_usable) {
      return BuildCellFailure(PressureError::kNotFinite, pocket.first_cell_index.value, pocket.pressure);
    }
    pocket.pressure_above_atmosphere = pocket.pressure - settings.atmosphere_pressure;
    const double pocket_step_limit = ComputeAirPocketStepLimit(
        ComputeEquivalentRadius(pocket.air_volume),
        lightest_density,
        pocket.pressure,
        settings.heat_ratio
    );
    if (pocket_step_limit < step_limit.value) {
      step_limit.value = pocket_step_limit;
      step_limit.first_cell_place = pocket.first_cell_index.value;
    }
  }
  return step_limit;
}

}  // namespace

std::expected<std::uint32_t, PressureFailure>
ApplyAirPocketIndexes(std::span<const std::uint32_t> labels, std::span<std::uint32_t> pocket_of_cell) {
  if (labels.size() != pocket_of_cell.size()) {
    return BuildFailure(PressureError::kBadInput, static_cast<double>(labels.size()));
  }
  std::uint32_t pocket_count = 0;
  for (std::uint32_t cell_place = 0; cell_place < labels.size(); ++cell_place) {
    const std::uint32_t label = labels[cell_place];
    if (label == kNoAirPocket) {
      pocket_of_cell[cell_place] = kNoAirPocket;
      continue;
    }
    // The label is the smallest cell place of the pocket, so it is at most this cell's place, which also keeps it
    // inside the grid.
    if (label > cell_place) {
      return BuildCellFailure(PressureError::kInternalFault, cell_place, static_cast<double>(label));
    }
    if (label == cell_place) {
      pocket_of_cell[cell_place] = pocket_count;
      ++pocket_count;
      continue;
    }
    // The cell the label names stands for the pocket, so its own label is itself.
    if (labels[label] != label) {
      return BuildCellFailure(PressureError::kInternalFault, cell_place, static_cast<double>(label));
    }
    pocket_of_cell[cell_place] = pocket_of_cell[label];
  }
  return pocket_count;
}

std::expected<AirPockets, PressureFailure>
FindAirPockets(const AirPocketInputs& inputs, AirPocketArrays outputs, PressureBuffers& buffers) {
  // Steps: 1 check the pointers and settings  2 check the range  3 check the geometry's mark  4 check the arrays are of
  //   the grid  5 check the sizes  6 check the processors  7 label the air cells  8 number the pockets  9 classes
  //   10 air volumes and resolved pockets  11 history of the gas  12 pressures and the step limit
  // Steps 1 to 6 change nothing.
  if (const std::expected<void, PressureFailure> checked = CheckPointersAndSettings(inputs, outputs);
      !checked.has_value()) {
    return std::unexpected(checked.error());
  }
  if (const std::expected<void, PressureFailure> checked = CheckRangeIsWholeGrid(inputs); !checked.has_value()) {
    return std::unexpected(checked.error());
  }
  if (const std::expected<void, PressureFailure> checked = CheckGeometryIsOfThisTry(inputs); !checked.has_value()) {
    return std::unexpected(checked.error());
  }
  if (const std::expected<void, PressureFailure> checked = CheckArraysAreOfTheGrid(inputs, outputs, buffers);
      !checked.has_value()) {
    return std::unexpected(checked.error());
  }
  PressureArrays& arrays = ToPressureArrays(buffers);
  if (const std::expected<void, PressureFailure> checked = CheckSizes(inputs, outputs, arrays); !checked.has_value()) {
    return std::unexpected(checked.error());
  }
  if (const std::expected<void, PressureFailure> checked = CheckProcessors(inputs, outputs, buffers);
      !checked.has_value()) {
    return std::unexpected(checked.error());
  }

  const grid::StaggeredGrid& staggered_grid = *inputs.grid;
  const GeometrySnapshotOnProcessor geometry = ToGeometrySnapshotOnProcessor(inputs.geometry);
  const AirCall call = {
      .tables = staggered_grid.tables(RunOn::kCpu),
      .cells = geometry.cells,
      .face_pieces = geometry.face_pieces,
      .grid_edge_is_open_to_sky = inputs.grid_edge_is_open_to_sky->data(),
      .holds_tracked_gas = inputs.holds_tracked_gas != nullptr ? inputs.holds_tracked_gas->data() : nullptr,
      .cell_place_count = staggered_grid.counts().cell_blocks * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock),
      .face_place_count = staggered_grid.counts().cell_blocks * static_cast<std::uint32_t>(grid::kFacePlacesPerBlock),
  };
  std::uint32_t* labels = arrays.blob_labels.data();
  std::uint32_t* pocket_of_cell = outputs.pocket_of_cell->data();

  // Step 7: label the air cells with the smallest cell place of their pocket.
  if (const std::expected<void, PressureFailure> labelled = ApplyLabelPasses(call, labels); !labelled.has_value()) {
    return std::unexpected(labelled.error());
  }

  // Step 8: number the pockets in ascending smallest cell place.
  const std::expected<std::uint32_t, PressureFailure> numbered = ApplyAirPocketIndexes(
      std::span<const std::uint32_t>(labels, call.cell_place_count),
      std::span<std::uint32_t>(pocket_of_cell, call.cell_place_count)
  );
  if (!numbered.has_value()) {
    return std::unexpected(numbered.error());
  }
  if (*numbered > outputs.pocket_storage.size()) {
    return BuildFailure(
        PressureError::kBadInput,
        static_cast<double>(*numbered),
        static_cast<double>(outputs.pocket_storage.size())
    );
  }
  const std::span<AirPocket> pockets = outputs.pocket_storage.first(*numbered);
  for (std::uint32_t cell_place = 0; cell_place < call.cell_place_count; ++cell_place) {
    if (labels[cell_place] == cell_place) {
      pockets[pocket_of_cell[cell_place]] = AirPocket{
          .first_cell_index = {.value = cell_place},
          .pocket_class = AirPocketClass::kEnclosed,
      };
    }
  }

  // Step 9: the class of each pocket.
  if (const std::expected<void, PressureFailure> classified = ApplyPocketClasses(call, pocket_of_cell, pockets);
      !classified.has_value()) {
    return std::unexpected(classified.error());
  }

  // Step 10: air volumes as per-group totals, then which pockets are resolved (group_totals holds the widest widths).
  if (const std::expected<void, PressureFailure> summed = ComputeAirVolumes(call, pocket_of_cell, pockets, arrays);
      !summed.has_value()) {
    return std::unexpected(summed.error());
  }
  ComputeWidestCellWidths(call, pocket_of_cell, pockets.size(), arrays.group_totals.data());
  ApplyResolvedFlags(inputs.settings.min_radius_in_cells, arrays.group_totals.data(), pockets);

  // Step 11: the gas of last step's pockets goes to this step's pockets.
  BlobHistory history = {.next_blob_id = 1};
  if (inputs.committed != nullptr) {
    const std::expected<std::uint32_t, PressureFailure> entry_count =
        BuildOverlapList(call, *inputs.committed, pocket_of_cell, arrays);
    if (!entry_count.has_value()) {
      return std::unexpected(entry_count.error());
    }
    const HistoryCall history_call = {
        .committed = inputs.committed,
        .entry_keys = arrays.air_pocket_order.data(),
        .entry_volumes = arrays.group_totals.data(),
        .entry_count = *entry_count,
        .inherited_overlap = arrays.block_partials.data(),
        .settings = inputs.settings,
        .atmosphere_root = math::Pow(inputs.settings.atmosphere_pressure, 1.0 / inputs.settings.heat_ratio),
    };
    const std::expected<BlobHistory, PressureFailure> shared_out = ApplyGasHistory(history_call, pockets);
    if (!shared_out.has_value()) {
      return std::unexpected(shared_out.error());
    }
    history = *shared_out;
  }

  // Step 12: the pressure of each pocket, and the step limit over the enclosed resolved ones.
  const std::expected<StepLimit, PressureFailure> step_limit =
      ApplyPressures(inputs.settings, inputs.lightest_density, pockets, &history.next_blob_id);
  if (!step_limit.has_value()) {
    return std::unexpected(step_limit.error());
  }
  if (inputs.geometry.step_duration > step_limit->value) {
    return BuildCellFailure(
        PressureError::kStepTooLongForAirPocket,
        step_limit->first_cell_place,
        inputs.geometry.step_duration,
        step_limit->value
    );
  }
  return AirPockets{
      .pockets = pockets,
      .pocket_of_cell = outputs.pocket_of_cell,
      .history = history,
      .step_limit = step_limit->value,
  };
}

}  // namespace fluidity::pressure
