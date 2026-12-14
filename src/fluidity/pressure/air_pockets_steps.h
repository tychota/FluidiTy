// The per-item steps that find air pockets, which the CPU loops and the GPU functions of FindAirPockets both run.
//
// Purpose: give each cell, face piece, pocket and overlap of FindAirPockets one function, so the two processors label
//   the same cells, add the same volumes in the same order, share out the same gas and find the same first failure.
//
// Idea: the search is a chain of passes, and each pass is one function per item. The label passes give every air cell
//   the smallest cell place of its pocket (label_propagation.h). A prefix sum over the cells that hold their own place
//   numbers the pockets in ascending first cell. The face pieces then offer their class to the pocket beside them, the
//   cells offer their size level, and the volume of each pocket is a per-group total: the pocket's cells of each cell
//   block in ascending place, one running sum, then math::TreeSum over those partials in ascending block (design step
//   20). The stable order of the cells by pocket lists a pocket's cells together, in ascending place, so each step
//   reads its own run of that list and no step adds numbers in an order that depends on the threads. The overlap list
//   is built the same way from the keys (old pocket << 32) | new pocket. A last chain of two steps shares last step's
//   gas out and sets the pressures; it is sequential, since a pocket's gas adds in ascending old pocket, so the GPU
//   runs it in one thread.
//   A failing item returns its failure key (ToPressureFailureKey of the pass, the item's place, detail 0 of 1), so a
//   GPU half can keep the smallest; the failure itself is built by the FindXFailureIfKeyMatches function of the pass.
//   Example: four cells of one pocket at the places 7, 9, 70 and 71 hold the volumes 1e16, 1, -1e16 and 1 m3. Cells 7
//   and 9 are in block 0 and cells 70 and 71 in block 1, so the partials are 1e16 (1e16 + 1 rounds to 1e16) and -1e16
//   and the total is 0.0; one running sum over the four values in ascending place gives 1.0.
//
// Words:
//   air cell        an active cell with air_volume above 0, whatever holds its centre, that holds no tracked gas
//   label           the smallest cell place of the pocket once the passes end (pressure/label_propagation.h)
//   class rank      0 for enclosed, 1 for an unknown frontier, 2 for vented: a pocket takes the largest rank offered
//   run             the entries of a sorted list that share one key (and, for volumes, one cell block)
//   record          the device form of one air pocket, whose fields the steps write one at a time
// Owns:    kPassOpenings, kPassPocketIndexes, kPassAirVolumes, kPassOverlapKeys, kNoAirLabel, kClassRankEnclosed,
//          kClassRankUnknownFrontier, kClassRankVented, kNoSizeLevel, kNoOverlapKey, kNoEntry, AirPocketCall,
//          AirOpeningKind, AirOpening, ComputeIsAirCell, ComputeAirOpeningOfFacePiece, AirPocketFields,
//          kAirPocketFieldsBytes, BuildFreshAirPocketFields, WriteStartLabelAt, ApplyJoinedLabelsAt,
//          ApplyPointerJumpAt, ComputeOpeningFailureKey, ToOpeningFailure, FindOpeningFailureIfKeyMatches,
//          ComputeLabelError, ApplyPocketRootFlagAt, FindPocketIndexFailureIfKeyMatches, ApplyRootPocketAt,
//          ApplyOtherPocketAt, AirPocketWork, ToBlockOfCellPlace, ComputeFirstPositionOfPocket, ClassOffer,
//          ComputeClassOfferAt, ComputeCellSizeLevelAt, ComputeIsRunStartAt, ComputeRunPartialAt,
//          ComputeAirVolumeOfPocketAt, ComputeIsPocketResolved, ApplyAirVolumeOfPocketAt,
//          FindAirVolumeFailureIfKeyMatches, ApplyOverlapKeyAt, FindOverlapKeyFailureIfKeyMatches,
//          ComputeIsOverlapEntryStartAt, ApplyOverlapEntryAt, AirPocketLaw, GasHistory, ApplyGasHistory,
//          StepLimit, ApplyPressures, FindStepTooLongFailure
// Uses:    FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h), math::IsFinite, math::Pow (base/scalar_math.h), math::TreeSum
//          (base/tree_sum.h), GridTables, ComputeCellWidth, ToSizeLevel, FindCellLow, FindCellHigh
//          (grid/grid_tables.h), the id types (grid/grid_ids.h), CellGeometry, FacePieceGeometry
//          (pressure/geometry_types.h), ApplySmallestLabel, PlainLabelLowering, ApplyPointerJump
//          (pressure/label_propagation.h), ComputeAirPocketPressure, ComputeGasAmount, ComputeEquivalentRadius,
//          ComputeAirPocketStepLimit (pressure/air_pocket_math.h), PressureError, PressureFailure
//          (pressure/pressure_error.h), ToPressureFailureKey, kNoFailureKey (pressure/pressure_status_record.h)
// Used by: the CPU half of FindAirPockets (pressure/air_pockets_cpu.cc), its GPU half (pressure/air_pockets_gpu.cu) and
//          the tests of the steps
// Read:    docs/method-paper/fluidity-method.typ <sec-air-pockets>

#pragma once

#include <cassert>
#include <cstddef>
#include <cstdint>

#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/base/tree_sum.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/pressure/air_pocket_math.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/label_propagation.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_status_record.h"

namespace fluidity::pressure {

// The passes of the items of FindAirPockets, as the failure key names them, in the order the CPU half runs the kinds:
// the face pieces that open into air (steps 7 and 9), the cells whose label is checked (step 8), the pockets whose
// volume is added (step 10) and the cells whose overlap key is built (step 11).
inline constexpr std::uint32_t kPassOpenings = 1;
inline constexpr std::uint32_t kPassPocketIndexes = 2;
inline constexpr std::uint32_t kPassAirVolumes = 3;
inline constexpr std::uint32_t kPassOverlapKeys = 4;
static_assert(kPassOverlapKeys < kFailureKeyPassLimit, "a pass number must fit the failure key");

// The label and the pocket index of a cell that is in no air pocket. The value of kNoAirPocket
// (pressure/air_pockets.h).
inline constexpr std::uint32_t kNoAirLabel = 0xFFFFFFFFU;

// The class ranks a face piece offers to a pocket, in the order that decides the class: a pocket takes the largest rank
// offered. Enclosed is the rank of a pocket that is offered none.
inline constexpr std::uint32_t kClassRankEnclosed = 0;
inline constexpr std::uint32_t kClassRankUnknownFrontier = 1;
inline constexpr std::uint32_t kClassRankVented = 2;

// The smallest size level of a pocket before any cell has offered its own: above every size level.
inline constexpr std::uint32_t kNoSizeLevel = 0xFFFFFFFFU;

// The overlap key of a cell that is in no old pocket or in no new pocket: it sorts after every real key, since a pocket
// index is below kNoAirLabel.
inline constexpr std::uint64_t kNoOverlapKey = 0xFFFFFFFFFFFFFFFFULL;

// The entry of a pocket that nominates no receiver.
inline constexpr std::uint32_t kNoEntry = 0xFFFFFFFFU;

// Everything the per-item steps of the passes read, valid on the processor the steps run on.
struct AirPocketCall {
  grid::GridTables tables{};
  const CellGeometry* cells = nullptr;  // By cell place. Read: air_volume.
  const FacePieceGeometry* face_pieces = nullptr;  // By face place. Read: air_open_area.
  // 1 for a grid-edge face piece whose opening leads to the atmosphere, 0 for one that leads to an unknown frontier.
  const std::uint8_t* grid_edge_is_open_to_sky = nullptr;
  const std::uint8_t* holds_tracked_gas = nullptr;  // By cell place, 1 for tracked gas. Null: the scene has no gas.
  std::uint32_t cell_place_count = 0;
  std::uint32_t face_place_count = 0;
};

// Says whether a cell place is an air cell: an active cell with air in it (air_volume above 0, whatever holds the
// cell's centre: a liquid surface cell with air in it counts) that holds no tracked gas. An air_volume that is not
// finite counts too, so that the volume of its pocket reports it (kNotFinite).
FLUIDITY_CPU_AND_GPU inline bool ComputeIsAirCell(const AirPocketCall& call, std::uint32_t cell_place) {
  const bool is_active = call.tables.cell_states[cell_place] == grid::CellState::kActive;
  const double air_volume = call.cells[cell_place].air_volume;
  const bool has_air = air_volume > 0.0 || !math::IsFinite(air_volume);
  const bool is_free_of_gas = call.holds_tracked_gas == nullptr || call.holds_tracked_gas[cell_place] == 0;
  return is_active && has_air && is_free_of_gas;
}

// Where the air of one face piece leads.
enum class AirOpeningKind : std::uint8_t {
  kNone,  // No air in the open part, or an air cell beside a cell that is not an air cell.
  kJoinsTwoAirCells,
  kLeadsToAtmosphere,  // Out of the grid through an edge marked as open to the sky.
  kLeadsToUnknownFrontier,  // Out of the grid through an edge that is not marked.
};

// The opening of one face piece, or the error that its place or its tables cause.
struct AirOpening {
  AirOpeningKind kind = AirOpeningKind::kNone;
  std::uint32_t air_cell = grid::kNoIndex;  // The air cell of an opening out of the grid, or the first of two.
  std::uint32_t other_air_cell = grid::kNoIndex;  // The second air cell of an opening that joins two.
  PressureError error = PressureError::kNone;
};

// Finds the opening of the face piece at `face_place`. A piece with no air, or none kept there, is kNone. A piece of
// kind kOutsidePiece is kBadInput (the grid is a grid piece, which this call does not take); a piece whose cell the
// tables do not give is kInternalFault.
// Requires: face_place is below call.face_place_count; the arrays of call are given.
FLUIDITY_CPU_AND_GPU inline AirOpening
ComputeAirOpeningOfFacePiece(const AirPocketCall& call, std::uint32_t face_place) {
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
      return {.kind = AirOpeningKind::kJoinsTwoAirCells, .air_cell = cell_low, .other_air_cell = cell_high};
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
      .kind = is_open_to_sky ? AirOpeningKind::kLeadsToAtmosphere : AirOpeningKind::kLeadsToUnknownFrontier,
      .air_cell = cell_inside,
  };
}

// The device form of one air pocket: what the passes write one field at a time, and what the history steps read and
// write. The GPU keeps one record for each pocket in a buffer and reads them back; the CPU half uses the same array.
// Fields with a unit say it. A record is written only by the thread that owns its pocket, except class_rank and
// smallest_size_level, which many threads lower or raise with integer atomics (a maximum and a minimum), so their
// values do not depend on the thread order.
struct AirPocketFields {
  std::uint64_t blob_id = 0;  // 0 while the pocket carries no tracked gas.
  double air_volume = 0;  // m3: the per-group total of the cells' air_volume.
  double rest_volume = 0;  // m3 the gas fills at rest_pressure. 0 when not tracked.
  double rest_pressure = 0;  // Pa, absolute. 0 when not tracked.
  double pressure = 0;  // Pa, absolute, now.
  double pressure_above_atmosphere = 0;  // Pa.
  double inherited_overlap = 0;  // m3: the overlap behind the blob_id this pocket took, 0 when it took none.
  std::uint32_t first_cell_place = grid::kNoIndex;  // The smallest cell place of the pocket.
  std::uint32_t class_rank = kClassRankEnclosed;  // The largest class rank offered so far.
  std::uint32_t smallest_size_level = kNoSizeLevel;  // The smallest size level of a cell of the pocket: the widest.
  std::uint32_t is_resolved = 0;  // 1 when the equivalent radius is at least min_radius_in_cells widths of the widest.
};

// Bytes of one record. Checked below.
inline constexpr std::uint32_t kAirPocketFieldsBytes = 72;
static_assert(sizeof(AirPocketFields) == kAirPocketFieldsBytes, "the header states the record's size");

// A record of a pocket whose smallest cell place is `first_cell_place`: enclosed, volume 0, no gas, no size level.
FLUIDITY_CPU_AND_GPU inline AirPocketFields BuildFreshAirPocketFields(std::uint32_t first_cell_place) {
  AirPocketFields record;
  record.first_cell_place = first_cell_place;
  return record;
}

// The arrays the passes write and read besides the geometry, as plain pointers on the processor the steps run on. The
// CPU half points them into the arrays of the pressure buffers and the outputs, and the GPU half passes them to its GPU
// functions. Each name says what the array holds at the stage that uses it; a few arrays serve two stages in turn.
struct AirPocketWork {
  std::uint32_t* labels = nullptr;  // By cell place: the labels of step 7, read by step 8.
  std::uint32_t* pocket_of_cell = nullptr;  // By cell place: the pocket of each cell, written by step 8.
  const std::uint32_t* old_pocket_of_cell = nullptr;  // By cell place: last step's pockets. Null: no history.
  AirPocketFields* pocket_fields = nullptr;  // By pocket: this step's pockets.
  const AirPocketFields* old_pocket_fields = nullptr;  // By old pocket: last step's pockets.
  std::uint32_t old_pocket_count = 0;
  // cell_place_count + 1 values: the root flags of step 8, then their exclusive prefix sum (the pocket index of each
  // root); the run-start flags of step 10, then their prefix sum (the index of each run); the entry-start flags of
  // step 11, then their prefix sum (the index of each entry).
  std::uint32_t* prefix_sums = nullptr;
  std::uint32_t* order = nullptr;  // By position: the cell places in stable order of pocket, then of overlap key.
  std::uint64_t* keys = nullptr;  // By cell place: the pocket as a key, then the overlap key.
  double* run_partials = nullptr;  // By run index: the partial of each run of one pocket in one cell block, m3.
  std::uint64_t* entry_keys = nullptr;  // By entry: the overlap list's keys.
  double* entry_volumes = nullptr;  // By entry: the overlap list's volumes, m3.
};

// Step 7, start: the label of an air cell is its own place, every other cell's is kNoAirLabel.
FLUIDITY_CPU_AND_GPU inline void
WriteStartLabelAt(const AirPocketCall& call, std::uint32_t cell_place, std::uint32_t* labels) {
  labels[cell_place] = ComputeIsAirCell(call, cell_place) ? cell_place : kNoAirLabel;
}

// The failure key of a face piece whose opening has an error: pass kPassOpenings, the face place.
FLUIDITY_CPU_AND_GPU constexpr std::uint64_t ComputeOpeningFailureKey(std::uint32_t face_place) noexcept {
  return ToPressureFailureKey(kPassOpenings, face_place, 0, 1);
}

// The failure of the face piece at `face_place` whose opening has `error`.
FLUIDITY_CPU_AND_GPU inline PressureFailure ToOpeningFailure(PressureError error, std::uint32_t face_place) {
  return {.error = error, .face_piece_index = {.value = face_place}};
}

// Step 7, one face piece: when it joins two air cells, lowers the labels of both to the smaller of the two
// (ApplySmallestLabel each way) through `lower_label`, which stores a label (label_propagation.h). Sets *has_lowered to
// true when a label changed and leaves it as it was otherwise. Returns the error of the opening, kNone when it has
// none; then no label is touched.
// Requires: labels, face_place and the cells of the piece are within the arrays. Threads that run at once pass a
//   `lower_label` that is an atomic minimum on the same array, so that a label only falls, even when two faces of one
//   cell store at the same time; then a stale read costs a later pass, never a wrong or a rising label.
template <typename LowerLabel>
FLUIDITY_CPU_AND_GPU inline PressureError ApplyJoinedLabelsAt(
    const AirPocketCall& call,
    std::uint32_t face_place,
    const std::uint32_t* labels,
    LowerLabel lower_label,
    bool* has_lowered
) {
  const AirOpening opening = ComputeAirOpeningOfFacePiece(call, face_place);
  if (opening.error != PressureError::kNone) {
    return opening.error;
  }
  if (opening.kind != AirOpeningKind::kJoinsTwoAirCells) {
    return PressureError::kNone;
  }
  // Both calls run whatever the first returns: `||` would skip the second when the first changed a label.
  const bool is_first_lowered = ApplySmallestLabel(labels, opening.air_cell, &opening.other_air_cell, 1, lower_label);
  const bool is_second_lowered = ApplySmallestLabel(labels, opening.other_air_cell, &opening.air_cell, 1, lower_label);
  if (is_first_lowered || is_second_lowered) {
    *has_lowered = true;
  }
  return PressureError::kNone;
}

// ApplyJoinedLabelsAt for one thread at a time (the CPU half): the store is PlainLabelLowering on `labels`.
FLUIDITY_CPU_AND_GPU inline PressureError
ApplyJoinedLabelsAt(const AirPocketCall& call, std::uint32_t face_place, std::uint32_t* labels, bool* has_lowered) {
  return ApplyJoinedLabelsAt(call, face_place, labels, PlainLabelLowering{.labels = labels}, has_lowered);
}

// Step 7, one cell: pointer jumping for an air cell (ApplyPointerJump). Returns true when the label changed. A cell in
// no pocket is left alone.
FLUIDITY_CPU_AND_GPU inline bool ApplyPointerJumpAt(std::uint32_t* labels, std::uint32_t cell_place) {
  return labels[cell_place] != kNoAirLabel && ApplyPointerJump(labels, cell_place);
}

// The failure of the face piece `face_place` when `failure_key` is the key of its opening failure, else a failure with
// error kNone. Recomputes the opening, so a thread that only knows the smallest key can write the failure.
FLUIDITY_CPU_AND_GPU inline PressureFailure
FindOpeningFailureIfKeyMatches(const AirPocketCall& call, std::uint32_t face_place, std::uint64_t failure_key) {
  if (failure_key != ComputeOpeningFailureKey(face_place)) {
    return {};
  }
  const AirOpening opening = ComputeAirOpeningOfFacePiece(call, face_place);
  return opening.error == PressureError::kNone ? PressureFailure{} : ToOpeningFailure(opening.error, face_place);
}

// Step 8, the check of one label. A label is kNoAirLabel, or a cell place at or below its own cell's whose own label is
// itself: the smallest cell place of the pocket stands for it. Anything else contradicts the passes that wrote it and
// is kInternalFault, a fault in FluidiTy and not in the scene.
FLUIDITY_CPU_AND_GPU inline PressureError ComputeLabelError(const std::uint32_t* labels, std::uint32_t cell_place) {
  const std::uint32_t label = labels[cell_place];
  if (label == kNoAirLabel) {
    return PressureError::kNone;
  }
  if (label > cell_place) {
    return PressureError::kInternalFault;
  }
  if (label == cell_place) {
    return PressureError::kNone;
  }
  return labels[label] == label ? PressureError::kNone : PressureError::kInternalFault;
}

// Step 8, one cell: writes 1 to is_root[cell_place] when the cell is the first cell of its pocket (its label is its own
// place) and 0 otherwise, and returns the failure key of a label that ComputeLabelError turns down, else kNoFailureKey.
// The exclusive prefix sum of is_root gives the pocket index of each root.
FLUIDITY_CPU_AND_GPU inline std::uint64_t
ApplyPocketRootFlagAt(const std::uint32_t* labels, std::uint32_t cell_place, std::uint32_t* is_root) {
  const bool is_label_valid = ComputeLabelError(labels, cell_place) == PressureError::kNone;
  is_root[cell_place] = (is_label_valid && labels[cell_place] == cell_place) ? 1U : 0U;
  return is_label_valid ? kNoFailureKey : ToPressureFailureKey(kPassPocketIndexes, cell_place, 0, 1);
}

// The failure of the cell `cell_place` when `failure_key` is the key of its label failure, else a failure with error
// kNone. magnitude is the label.
FLUIDITY_CPU_AND_GPU inline PressureFailure
FindPocketIndexFailureIfKeyMatches(const std::uint32_t* labels, std::uint32_t cell_place, std::uint64_t failure_key) {
  const bool is_this_item = failure_key == ToPressureFailureKey(kPassPocketIndexes, cell_place, 0, 1);
  if (!is_this_item || ComputeLabelError(labels, cell_place) == PressureError::kNone) {
    return {};
  }
  return {
      .error = PressureError::kInternalFault,
      .cell_index = {.value = cell_place},
      .magnitude = static_cast<double>(labels[cell_place]),
  };
}

// Step 8, one root cell: its pocket index is pocket_index_of_cell[cell_place] (the exclusive prefix sum of the root
// flags). Writes the index to pocket_of_cell and a fresh record to pocket_fields[index]. Does nothing for a cell that
// is not the first cell of its pocket.
FLUIDITY_CPU_AND_GPU inline void ApplyRootPocketAt(
    const std::uint32_t* labels,
    std::uint32_t cell_place,
    const std::uint32_t* pocket_index_of_cell,
    std::uint32_t* pocket_of_cell,
    AirPocketFields* pocket_fields
) {
  if (labels[cell_place] != cell_place) {
    return;
  }
  const std::uint32_t pocket = pocket_index_of_cell[cell_place];
  pocket_of_cell[cell_place] = pocket;
  pocket_fields[pocket] = BuildFreshAirPocketFields(cell_place);
}

// Step 8, every other cell: kNoAirLabel for a cell in no pocket, the index of the cell its label names for a cell that
// is not the first of its pocket. Run after every root has written its index. Does nothing for a root.
FLUIDITY_CPU_AND_GPU inline void
ApplyOtherPocketAt(const std::uint32_t* labels, std::uint32_t cell_place, std::uint32_t* pocket_of_cell) {
  const std::uint32_t label = labels[cell_place];
  if (label == cell_place) {
    return;
  }
  pocket_of_cell[cell_place] = label == kNoAirLabel ? kNoAirLabel : pocket_of_cell[label];
}

// What one face piece offers to a pocket: the class rank, for the pocket of the air cell beside an opening out of the
// grid. pocket is kNoAirLabel when the piece offers nothing.
struct ClassOffer {
  std::uint32_t pocket = kNoAirLabel;
  std::uint32_t class_rank = kClassRankEnclosed;
  PressureError error = PressureError::kNone;
};

// Step 9, one face piece: an opening to the atmosphere offers kClassRankVented, an opening to an unknown frontier
// offers kClassRankUnknownFrontier, to the pocket of its air cell. Every other piece offers nothing. A pocket takes the
// largest rank offered, so vented beats unknown frontier beats enclosed whatever the order of the pieces. The error of
// an opening is returned as ComputeAirOpeningOfFacePiece gives it.
// Requires: pocket_of_cell holds the pocket of every air cell.
FLUIDITY_CPU_AND_GPU inline ClassOffer
ComputeClassOfferAt(const AirPocketCall& call, const std::uint32_t* pocket_of_cell, std::uint32_t face_place) {
  const AirOpening opening = ComputeAirOpeningOfFacePiece(call, face_place);
  if (opening.error != PressureError::kNone) {
    return {.error = opening.error};
  }
  if (opening.kind == AirOpeningKind::kLeadsToAtmosphere) {
    return {.pocket = pocket_of_cell[opening.air_cell], .class_rank = kClassRankVented};
  }
  if (opening.kind == AirOpeningKind::kLeadsToUnknownFrontier) {
    return {.pocket = pocket_of_cell[opening.air_cell], .class_rank = kClassRankUnknownFrontier};
  }
  return {};
}

// Step 10, one cell: the size level of the cell's block. The cells of a pocket are active cells, so the cell of the
// smallest size level among them is the widest cell.
FLUIDITY_CPU_AND_GPU inline std::uint32_t ComputeCellSizeLevelAt(const AirPocketCall& call, std::uint32_t cell_place) {
  const grid::CellBlockIndex block = grid::ToCellBlockIndex(grid::CellPlaceIndex{.value = cell_place});
  return static_cast<std::uint32_t>(grid::ToSizeLevel(call.tables, block));
}

// clang-tidy: the steps of the volumes and the overlaps take arrays and counts of one type that the design fixes in
// this order, and each name says which one it is.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)

// The cell block of a cell place: 64 cell places in each block.
FLUIDITY_CPU_AND_GPU constexpr std::uint32_t ToBlockOfCellPlace(std::uint32_t cell_place) noexcept {
  return cell_place / static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
}

// Step 10 over the cells listed by pocket: `order` lists every cell place with the cells of pocket 0 first, then pocket
// 1, and so on, each in ascending place, and the cells in no pocket last (a stable order of the cells by pocket index).
// A run is the entries of one pocket in one cell block.
//
// Says whether the entry at `position` of `order` starts a run: it is a cell in a pocket and the entry before it is of
// another pocket or another cell block, or there is none.
FLUIDITY_CPU_AND_GPU inline bool
ComputeIsRunStartAt(const std::uint32_t* pocket_of_cell, const std::uint32_t* order, std::uint32_t position) {
  const std::uint32_t cell_place = order[position];
  if (pocket_of_cell[cell_place] == kNoAirLabel) {
    return false;
  }
  if (position == 0) {
    return true;
  }
  const std::uint32_t previous_cell_place = order[position - 1];
  const bool is_other_pocket = pocket_of_cell[previous_cell_place] != pocket_of_cell[cell_place];
  const bool is_other_block = ToBlockOfCellPlace(previous_cell_place) != ToBlockOfCellPlace(cell_place);
  return is_other_pocket || is_other_block;
}

// The partial of the run that starts at `position`: the air_volume of its cells in the order of the list, one running
// sum that starts at +0.0, in m3. The run ends where the pocket or the cell block changes or the list ends.
// Requires: ComputeIsRunStartAt is true at `position`; cell_place_count is the length of `order`.
FLUIDITY_CPU_AND_GPU inline double ComputeRunPartialAt(
    const AirPocketCall& call,
    const std::uint32_t* pocket_of_cell,
    const std::uint32_t* order,
    std::uint32_t position
) {
  const std::uint32_t first_cell_place = order[position];
  const std::uint32_t pocket = pocket_of_cell[first_cell_place];
  const std::uint32_t block = ToBlockOfCellPlace(first_cell_place);
  double run_partial = 0.0;
  for (std::uint32_t entry = position; entry < call.cell_place_count; ++entry) {
    const std::uint32_t cell_place = order[entry];
    if (pocket_of_cell[cell_place] != pocket || ToBlockOfCellPlace(cell_place) != block) {
      break;
    }
    run_partial += call.cells[cell_place].air_volume;
  }
  return run_partial;
}

// The first position of `order` whose pocket is at least `pocket`: the entries of smaller pockets come before it. A
// binary search over the pockets of the listed cells, which ascend. cell_place_count if there is none.
FLUIDITY_CPU_AND_GPU inline std::uint32_t ComputeFirstPositionOfPocket(
    const std::uint32_t* pocket_of_cell,
    const std::uint32_t* order,
    std::uint32_t cell_place_count,
    std::uint32_t pocket
) {
  std::uint32_t low_position = 0;
  std::uint32_t high_position = cell_place_count;
  while (low_position < high_position) {
    const std::uint32_t middle_position = low_position + ((high_position - low_position) / 2);
    if (pocket_of_cell[order[middle_position]] < pocket) {
      low_position = middle_position + 1;
    } else {
      high_position = middle_position;
    }
  }
  return low_position;
}

// The air volume of `pocket` as a per-group total, in m3: math::TreeSum over its run partials in ascending block.
// run_index[position] is the exclusive prefix sum of the run-start flags, so the partials of a pocket are the entries
// run_index[first position of the pocket] up to run_index[first position of the next pocket], and run_partials holds
// the partial of each run at its index.
FLUIDITY_CPU_AND_GPU inline double ComputeAirVolumeOfPocketAt(
    const std::uint32_t* pocket_of_cell,
    const std::uint32_t* order,
    std::uint32_t cell_place_count,
    const std::uint32_t* run_index,
    const double* run_partials,
    std::uint32_t pocket
) {
  const std::uint32_t first_position = ComputeFirstPositionOfPocket(pocket_of_cell, order, cell_place_count, pocket);
  const std::uint32_t end_position = ComputeFirstPositionOfPocket(pocket_of_cell, order, cell_place_count, pocket + 1);
  const std::uint32_t first_run = run_index[first_position];
  const std::uint32_t end_run = run_index[end_position];
  return math::TreeSum(run_partials + first_run, end_run - first_run);
}

// Says whether a pocket is resolved: its air volume (m3) is above 0 and the radius of the sphere of that volume is at
// least min_radius_in_cells widths of its widest cell (m).
FLUIDITY_CPU_AND_GPU inline bool
ComputeIsPocketResolved(double air_volume, double widest_cell_width, double min_radius_in_cells) {
  const bool has_air = air_volume > 0.0;
  const double equivalent_radius = ComputeEquivalentRadius(has_air ? air_volume : 0.0);
  return has_air && equivalent_radius >= min_radius_in_cells * widest_cell_width;
}

// Step 10, one pocket: writes pocket_fields[pocket].air_volume and, when it is finite, is_resolved from the widest
// cell's width. Returns the failure key of a pocket whose volume is not finite (pass kPassAirVolumes, the pocket), else
// kNoFailureKey.
// Requires: smallest_size_level of the record is below kMaxSizeLevels (every pocket has a cell, which offered it).
FLUIDITY_CPU_AND_GPU inline std::uint64_t ApplyAirVolumeOfPocketAt(
    const AirPocketCall& call,
    const std::uint32_t* pocket_of_cell,
    const std::uint32_t* order,
    const std::uint32_t* run_index,
    const double* run_partials,
    double min_radius_in_cells,
    std::uint32_t pocket,
    AirPocketFields* pocket_fields
) {
  AirPocketFields& record = pocket_fields[pocket];
  record.air_volume =
      ComputeAirVolumeOfPocketAt(pocket_of_cell, order, call.cell_place_count, run_index, run_partials, pocket);
  if (!math::IsFinite(record.air_volume)) {
    record.is_resolved = 0;
    return ToPressureFailureKey(kPassAirVolumes, pocket, 0, 1);
  }
  const double widest_cell_width =
      grid::ComputeCellWidth(call.tables.frame, static_cast<grid::SizeLevel>(record.smallest_size_level));
  record.is_resolved = ComputeIsPocketResolved(record.air_volume, widest_cell_width, min_radius_in_cells) ? 1U : 0U;
  return kNoFailureKey;
}

// The failure of the pocket `pocket` when `failure_key` is the key of its volume failure, else a failure with error
// kNone: kNotFinite at the pocket's first cell, with the volume as magnitude.
FLUIDITY_CPU_AND_GPU inline PressureFailure FindAirVolumeFailureIfKeyMatches(
    const AirPocketFields* pocket_fields,
    std::uint32_t pocket,
    std::uint64_t failure_key
) {
  const bool is_this_item = failure_key == ToPressureFailureKey(kPassAirVolumes, pocket, 0, 1);
  if (!is_this_item || math::IsFinite(pocket_fields[pocket].air_volume)) {
    return {};
  }
  return {
      .error = PressureError::kNotFinite,
      .cell_index = {.value = pocket_fields[pocket].first_cell_place},
      .magnitude = pocket_fields[pocket].air_volume,
  };
}

// Step 11, one cell: writes its overlap key to overlap_keys[cell_place], (old pocket << 32) | new pocket for a cell
// that is in an old pocket and in a new pocket, else kNoOverlapKey. Returns the failure key of a cell whose old pocket
// is not below old_pocket_count (pass kPassOverlapKeys, the cell), else kNoFailureKey.
FLUIDITY_CPU_AND_GPU inline std::uint64_t ApplyOverlapKeyAt(
    const std::uint32_t* old_pocket_of_cell,
    const std::uint32_t* new_pocket_of_cell,
    std::uint32_t cell_place,
    std::uint32_t old_pocket_count,
    std::uint64_t* overlap_keys
) {
  const std::uint32_t old_pocket = old_pocket_of_cell[cell_place];
  const std::uint32_t new_pocket = new_pocket_of_cell[cell_place];
  if (old_pocket != kNoAirLabel && old_pocket >= old_pocket_count) {
    overlap_keys[cell_place] = kNoOverlapKey;
    return ToPressureFailureKey(kPassOverlapKeys, cell_place, 0, 1);
  }
  const bool is_in_both = old_pocket != kNoAirLabel && new_pocket != kNoAirLabel;
  overlap_keys[cell_place] = is_in_both ? (std::uint64_t{old_pocket} << 32U) | new_pocket : kNoOverlapKey;
  return kNoFailureKey;
}

// The failure of the cell `cell_place` when `failure_key` is the key of its overlap failure, else a failure with error
// kNone: kBadInput at the cell, with the old pocket value as magnitude.
FLUIDITY_CPU_AND_GPU inline PressureFailure FindOverlapKeyFailureIfKeyMatches(
    const std::uint32_t* old_pocket_of_cell,
    std::uint32_t old_pocket_count,
    std::uint32_t cell_place,
    std::uint64_t failure_key
) {
  const bool is_this_item = failure_key == ToPressureFailureKey(kPassOverlapKeys, cell_place, 0, 1);
  const std::uint32_t old_pocket = old_pocket_of_cell[cell_place];
  if (!is_this_item || old_pocket == kNoAirLabel || old_pocket < old_pocket_count) {
    return {};
  }
  return {
      .error = PressureError::kBadInput,
      .cell_index = {.value = cell_place},
      .magnitude = static_cast<double>(old_pocket),
  };
}

// Step 11 over the cells listed by overlap key: `order` lists every cell place in ascending overlap_keys, ties in
// ascending place (a stable order), the cells with kNoOverlapKey last. An entry of the overlap list is a run of equal
// keys.
//
// Says whether the entry at `position` of `order` starts a run: its key is a real key and the key before it differs, or
// there is none.
FLUIDITY_CPU_AND_GPU inline bool
ComputeIsOverlapEntryStartAt(const std::uint64_t* overlap_keys, const std::uint32_t* order, std::uint32_t position) {
  const std::uint64_t key = overlap_keys[order[position]];
  if (key == kNoOverlapKey) {
    return false;
  }
  return position == 0 || overlap_keys[order[position - 1]] != key;
}

// Step 11, one entry: writes the key and the volume of the run that starts at `position` to the entry `entry_index`.
// The volume is the sum of the cells' air_volume (m3) in ascending cell place, one running sum from +0.0. `index` is
// the exclusive prefix sum of the start flags at `position`, so the entries are in ascending key. Requires:
// ComputeIsOverlapEntryStartAt is true at `position`; cell_place_count is the length of `order`.
FLUIDITY_CPU_AND_GPU inline void ApplyOverlapEntryAt(
    const AirPocketCall& call,
    const std::uint64_t* overlap_keys,
    const std::uint32_t* order,
    std::uint32_t position,
    std::uint32_t entry_index,
    std::uint64_t* entry_keys,
    double* entry_volumes
) {
  const std::uint64_t key = overlap_keys[order[position]];
  double entry_volume = 0.0;
  for (std::uint32_t entry = position; entry < call.cell_place_count; ++entry) {
    const std::uint32_t cell_place = order[entry];
    if (overlap_keys[cell_place] != key) {
      break;
    }
    entry_volume += call.cells[cell_place].air_volume;
  }
  entry_keys[entry_index] = key;
  entry_volumes[entry_index] = entry_volume;
}

// NOLINTEND(bugprone-easily-swappable-parameters)

// The gas law and the limits the last two steps need, in one record of plain numbers.
struct AirPocketLaw {
  double atmosphere_pressure = 0;  // Pa, absolute, finite and above 0.
  double heat_ratio = 0;  // No unit, finite and above 0.
  double lightest_density = 0;  // kg/m3, finite and not negative.
  double step_duration = 0;  // s, finite and above 0.
};

// What became of last step's tracked gas, in m3 Pa^(1/heat_ratio), and the next blob_id to hand out (BlobHistory).
struct GasHistory {
  double vented = 0;
  double too_small = 0;
  double unmatched = 0;
  std::uint64_t next_blob_id = 1;
};

// Step 11, the history: shares the gas of every tracked old pocket (blob_id above 0) out among the new pockets it
// overlaps, in proportion to the overlaps, and adds up what went to a vented pocket, to a pocket that is not resolved
// and to no pocket. A sequential step: the old pockets are visited in ascending index and each one's entries in
// ascending new pocket, so every sum has one order.
//
// Method: an old pocket's entries are the run of the overlap list whose key has its index in the high 32 bits. Their
//   volumes add to the old pocket's total, and an entry into a pocket of class kUnknownFrontier ends the call with
//   kAirPocketFateUnknown, since the gas can no longer be followed. The pocket nominates, among the entries into
//   enclosed resolved pockets, the one of largest overlap (the lowest pocket on a tie). Each entry then carries
//   gas amount x overlap / total: into a vented pocket it is added to history->vented, into a pocket that is not
//   resolved to history->too_small, else to the pocket's gas, stored at the atmosphere pressure (rest_volume = amount /
//   atmosphere^(1 / heat_ratio)). The nominated pocket takes the old blob_id when it has none, or when the overlap is
//   larger than that of the old pocket it took it from, or equal with a lower old blob_id. An old pocket whose entries
//   add to 0 or that has none goes to history->unmatched.
// Requires: new_pockets[i] holds first_cell_place, class_rank, air_volume and is_resolved for i below new_pocket_count,
//   and blob_id, rest_volume, rest_pressure, pressure, pressure_above_atmosphere and inherited_overlap of 0; the
//   entries are in ascending key; every entry's pockets are in the two arrays. `history` starts with the next_blob_id
//   of the committed history.
// Returns: kNone; kNotFinite (a gas amount, or the total of an old pocket's overlaps, not finite: magnitude it) or
//   kAirPocketFateUnknown (cell_index the first cell of that pocket, magnitude the overlap volume in m3).
// clang-tidy: one sequential loop over old pockets with a nested loop over entries; splitting it would hide the order.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
FLUIDITY_CPU_AND_GPU inline PressureFailure ApplyGasHistory(
    const AirPocketLaw& law,
    const AirPocketFields* old_pockets,
    std::uint32_t old_pocket_count,
    const std::uint64_t* entry_keys,
    const double* entry_volumes,
    std::uint32_t entry_count,
    AirPocketFields* new_pockets,
    GasHistory* history
) {
  const double atmosphere_root = math::Pow(law.atmosphere_pressure, 1.0 / law.heat_ratio);
  std::uint32_t end_entry = 0;
  for (std::uint32_t old_index = 0; old_index < old_pocket_count; ++old_index) {
    const AirPocketFields& old_pocket = old_pockets[old_index];
    const std::uint32_t first_entry = end_entry;
    while (end_entry < entry_count && (entry_keys[end_entry] >> 32U) == old_index) {
      ++end_entry;
    }
    if (old_pocket.blob_id == 0) {
      continue;
    }
    const double gas_amount = ComputeGasAmount(old_pocket.rest_volume, old_pocket.rest_pressure, law.heat_ratio);
    if (!math::IsFinite(gas_amount)) {
      return {
          .error = PressureError::kNotFinite,
          .cell_index = {.value = old_pocket.first_cell_place},
          .magnitude = gas_amount,
      };
    }
    // The overlaps of this old pocket and the entry of the receiver it nominates.
    double total_volume = 0.0;
    std::uint32_t nominated_entry = kNoEntry;
    for (std::uint32_t entry = first_entry; entry < end_entry; ++entry) {
      const AirPocketFields& new_pocket = new_pockets[entry_keys[entry] & 0xFFFFFFFFULL];
      if (new_pocket.class_rank == kClassRankUnknownFrontier) {
        return {
            .error = PressureError::kAirPocketFateUnknown,
            .cell_index = {.value = new_pocket.first_cell_place},
            .magnitude = entry_volumes[entry],
        };
      }
      total_volume += entry_volumes[entry];
      const bool is_receiver = new_pocket.class_rank == kClassRankEnclosed && new_pocket.is_resolved != 0;
      const bool is_larger_than_nominated =
          nominated_entry == kNoEntry || entry_volumes[entry] > entry_volumes[nominated_entry];
      if (is_receiver && is_larger_than_nominated) {
        nominated_entry = entry;
      }
    }
    if (!math::IsFinite(total_volume)) {
      return {
          .error = PressureError::kNotFinite,
          .cell_index = {.value = old_pocket.first_cell_place},
          .magnitude = total_volume,
      };
    }
    // No entry, or entries of volume 0 only: the gas found no pocket.
    if (!(total_volume > 0.0)) {
      history->unmatched += gas_amount;
      continue;
    }
    for (std::uint32_t entry = first_entry; entry < end_entry; ++entry) {
      const double share_amount = gas_amount * (entry_volumes[entry] / total_volume);
      const double share_overlap = entry_volumes[entry];
      AirPocketFields& new_pocket = new_pockets[entry_keys[entry] & 0xFFFFFFFFULL];
      if (new_pocket.class_rank == kClassRankVented) {
        history->vented += share_amount;
        continue;
      }
      if (new_pocket.is_resolved == 0) {
        history->too_small += share_amount;
        continue;
      }
      // The volume that gas fills at the atmosphere pressure is its amount over atmosphere^(1 / heat_ratio).
      new_pocket.rest_volume += share_amount / atmosphere_root;
      const bool is_first_nomination = new_pocket.blob_id == 0;
      const bool is_larger_overlap = share_overlap > new_pocket.inherited_overlap;
      const bool is_tie_with_lower_blob_id =
          share_overlap == new_pocket.inherited_overlap && old_pocket.blob_id < new_pocket.blob_id;
      if (entry == nominated_entry && (is_first_nomination || is_larger_overlap || is_tie_with_lower_blob_id)) {
        new_pocket.blob_id = old_pocket.blob_id;
        new_pocket.inherited_overlap = share_overlap;
      }
    }
  }
  return {};
}

// The smallest step limit over the enclosed resolved pockets, and the first cell of the pocket that holds it.
struct StepLimit {
  double value = math::kPositiveInfinity;  // s.
  std::uint32_t first_cell_place = grid::kNoIndex;
};

// Step 12, the pressures: an enclosed resolved pocket takes the atmosphere as its rest pressure, the volume of its gas
// (or its own air volume when it got none) as rest volume, and a new blob_id (from history->next_blob_id, which goes up
// by one, in ascending pocket) when it inherited none; its pressure follows the gas law. Every other pocket is at the
// atmosphere and carries no gas. *step_limit is the smallest ComputeAirPocketStepLimit over the enclosed resolved
// pockets, +infinity when there is none.
// Returns: kNone; kBadInput (lightest_density is not above 0 although a pocket is enclosed and resolved: magnitude it);
//   kNotFinite (a pressure that is not finite and above 0: cell_index the first cell of the pocket).
FLUIDITY_CPU_AND_GPU inline PressureFailure ApplyPressures(
    const AirPocketLaw& law,
    AirPocketFields* pockets,
    std::uint32_t pocket_count,
    GasHistory* history,
    StepLimit* step_limit
) {
  for (std::uint32_t index = 0; index < pocket_count; ++index) {
    AirPocketFields& pocket = pockets[index];
    const bool is_pressure_of_its_own = pocket.class_rank == kClassRankEnclosed && pocket.is_resolved != 0;
    if (!is_pressure_of_its_own) {
      pocket.blob_id = 0;
      pocket.rest_volume = 0.0;
      pocket.rest_pressure = 0.0;
      pocket.pressure = law.atmosphere_pressure;
      pocket.pressure_above_atmosphere = 0.0;
      continue;
    }
    if (!(law.lightest_density > 0.0)) {
      return {.error = PressureError::kBadInput, .magnitude = law.lightest_density};
    }
    if (!(pocket.rest_volume > 0.0)) {
      pocket.rest_volume = pocket.air_volume;
    }
    pocket.rest_pressure = law.atmosphere_pressure;
    if (pocket.blob_id == 0) {
      pocket.blob_id = history->next_blob_id;
      ++history->next_blob_id;
    }
    pocket.pressure =
        ComputeAirPocketPressure(pocket.rest_volume, pocket.rest_pressure, pocket.air_volume, law.heat_ratio);
    const bool is_pressure_usable = math::IsFinite(pocket.pressure) && pocket.pressure > 0.0;
    if (!is_pressure_usable) {
      return {
          .error = PressureError::kNotFinite,
          .cell_index = {.value = pocket.first_cell_place},
          .magnitude = pocket.pressure,
      };
    }
    pocket.pressure_above_atmosphere = pocket.pressure - law.atmosphere_pressure;
    const double pocket_step_limit = ComputeAirPocketStepLimit(
        ComputeEquivalentRadius(pocket.air_volume),
        law.lightest_density,
        pocket.pressure,
        law.heat_ratio
    );
    if (pocket_step_limit < step_limit->value) {
      step_limit->value = pocket_step_limit;
      step_limit->first_cell_place = pocket.first_cell_place;
    }
  }
  return {};
}

// Step 12, the last check: the failure kStepTooLongForAirPocket when law.step_duration is above the step limit, at the
// first cell of the pocket with the smallest limit (magnitude the step duration, limit the step limit), else a failure
// with error kNone.
FLUIDITY_CPU_AND_GPU inline PressureFailure FindStepTooLongFailure(const AirPocketLaw& law, StepLimit step_limit) {
  if (!(law.step_duration > step_limit.value)) {
    return {};
  }
  return {
      .error = PressureError::kStepTooLongForAirPocket,
      .cell_index = {.value = step_limit.first_cell_place},
      .magnitude = law.step_duration,
      .limit = step_limit.value,
  };
}

}  // namespace fluidity::pressure
