// The per-item steps of the volume correction rate: the same functions run in the CPU loops and in the GPU threads.
//
// Purpose: give each cell, face piece, sorted position and blob of ComputeVolumeCorrectionRate one function, so the two
//   processors label the same cells, add the same numbers in the same order, find the same shifts and report the same
//   first failure.
//
// Idea: a cell that holds liquid or gas has a raw rate, (ln target - ln sensed) / correction_duration, in 1/s. A cell
//   outside a sealed blob adds filled_volume x clamp(raw, +-max_rate) to its added volume rate. A sealed blob (a set of
//   equation cells joined through face pieces with open area, none of which has an air end: no equation cell and no
//   solid at the other end, or the edge of the grid) cannot change its volume, so its cells take one common shift
//   lambda off their raw rates, found by 64 bisections of
//     f(lambda) = sum over the blob of filled_volume x clamp(raw - lambda, +-max_rate) = 0.
//   Bracket: f falls as lambda rises and is continuous, f(lowest raw) >= 0 and f(highest raw) <= 0 (below the lowest
//   raw every term is not negative, above the highest none is positive), so the root lies in [lowest raw, highest
//   raw] of the blob. A blob whose raw rates are all equal has the root at that rate and shifts every rate to 0.
//   Each f(lambda) is a per-group total (design step 20): per cell block the blob's cells in ascending cell place, one
//   running sum, then math::TreeSumOf over the blob's block partials in ascending block. The blobs are labelled by
//   the smallest cell place of each (label_propagation.h), the sealed cells are listed by label with a stable order,
//   and a run of that list, the cells of one blob in one cell block, is one partial, so no total depends on the
//   threads. The blob's thread then moves the bracket and the next middle shift. After the 64th step the middle shift
//   is the shift of the blob. A failing item returns its failure key (ToPressureFailureKey of the pass, the item's
//   place, detail 0 of 1), so a GPU half can keep the smallest; the failure itself is built by the
//   Find...FailureIfKeyMatches function of the pass. Example: four cells of one sealed blob with raw rates 0, 0, 1 and
//   1 (1/s), equal volumes and max_rate 10 have the shift 0.5: the rates become -0.5, -0.5, 0.5 and 0.5 and their
//   volume-weighted sum is 0.
//   Precision: after 64 halvings the shift is known to about max(ulp(lambda), (highest raw - lowest raw) / 2^64), so
//   the blob balances to about that width x its filled volume, in m3/s, far below the volume error the pressure
//   equations tolerate. Main's rebase at the volume-weighted median and its narrower bracket are not ported: the sums
//   here are the per-group totals of design step 20, which no thread count changes, and the rebase needs a sorted
//   weighted median that would break that order.
//
// Words:
//   raw rate       the rate (ln target - ln sensed) / correction_duration of a cell, in 1/s, before the clamp
//   sealed blob    a blob with no air end: it cannot change its volume (see Idea)
//   air end        the end of an open face piece that has no equation and is no solid cell: an air cell, or the grid's
//                  edge
//   run            the entries of the sorted list that hold cells of one blob in one cell block
//   shift          the common rate (1/s) that a sealed blob takes off every raw rate of its cells
// Owns:    kPassVolumeCells, kPassVolumePieces, kPassVolumeContributions, kNoVolumeLabel, kNoSealedKey,
//          kBisectionCount, VolumeCorrectionCall, VolumeCorrectionWork, RawRateResult, ComputeRawRateAt,
//          ApplyRawRateAt, FindRawRateFailureIfKeyMatches, VolumePieceKind, VolumePieceLink, ComputeVolumePieceLink,
//          ComputeVolumePieceFailureKey, ToVolumePieceFailure, FindVolumePieceFailureIfKeyMatches,
//          WriteStartVolumeLabelAt, ApplyJoinedVolumeLabelsAt, ApplyVolumePointerJumpAt, FindAirEndBlobAt,
//          ComputeIsCellSealed, WriteSealedKeyAt, kVolumeCellsPerBlock, ToBlockOfVolumeCell,
//          ComputeIsVolumeRunStartAt, ComputeFirstPositionOfKey,
//          ApplyRunExtremesAt, ApplyBracketAt, ComputeClampedRate, ComputeMiddleShift, ComputeVolumeRunPartialAt,
//          WriteRunPartialAt, ApplyBisectionStepOnRuns, ApplyBisectionStepAt, ApplyContributionAt,
//          FindContributionFailureIfKeyMatches
// Uses:    FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h), math::IsFinite, math::Log (base/scalar_math.h), math::TreeSumOf
//          (base/tree_sum.h), GridTables, FacePieceKind, FindCellLow, FindCellHigh (grid/grid_tables.h), the id types
//          (grid/grid_ids.h), CellGeometry, CellContent, FacePieceGeometry (pressure/geometry_types.h),
//          ComputeHasEquation (pressure/pressure_equations_steps.h), ApplySmallestLabel, PlainLabelLowering,
//          ApplyPointerJump (pressure/label_propagation.h), PressureError, PressureFailure
//          (pressure/pressure_error.h), ToPressureFailureKey, kNoFailureKey (pressure/pressure_status_record.h)
// Used by: the CPU half of ComputeVolumeCorrectionRate (pressure/volume_correction_cpu.cc), its GPU half
//          (pressure/volume_correction_gpu.cu) and the tests of the steps
// Read:    docs/method-paper/fluidity-method.typ <sec-pressure>

#pragma once

#include <cstddef>
#include <cstdint>

#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/base/tree_sum.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/label_propagation.h"
#include "fluidity/pressure/pressure_equations_steps.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_status_record.h"

namespace fluidity::pressure {

// The passes of the items of ComputeVolumeCorrectionRate, as the failure key names them, in the order the CPU half
// runs the kinds: the cells whose raw rate is found, the face pieces whose ends are read, and the cells whose rate is
// added.
inline constexpr std::uint32_t kPassVolumeCells = 1;
inline constexpr std::uint32_t kPassVolumePieces = 2;
inline constexpr std::uint32_t kPassVolumeContributions = 3;
static_assert(kPassVolumeContributions < kFailureKeyPassLimit, "a pass number must fit the failure key");

// The label of a cell that has no equation: above every cell place.
inline constexpr std::uint32_t kNoVolumeLabel = 0xFFFFFFFFU;

// The key of a cell that is in no sealed blob: it sorts after every label.
inline constexpr std::uint64_t kNoSealedKey = 0xFFFFFFFFFFFFFFFFULL;

// The number of bisections of a sealed blob's shift.
inline constexpr std::uint32_t kBisectionCount = 64;

// The cell places in a cell block, as the arrays index them.
inline constexpr std::uint32_t kVolumeCellsPerBlock = 64;
static_assert(kVolumeCellsPerBlock == grid::kCellPlacesPerBlock, "one cell block holds 64 cell places");

// Everything the steps read, valid on the processor they run on.
struct VolumeCorrectionCall {
  grid::GridTables tables{};
  const CellGeometry* cells = nullptr;  // By cell place. Read: content and filled_volume.
  const FacePieceGeometry* face_pieces = nullptr;  // By face place. Read: open_area.
  const double* sensed_volume_ratio = nullptr;  // By cell place, no unit. Read at cells that hold liquid or gas.
  const double* target_volume_ratio = nullptr;  // By cell place, no unit. Read at cells that hold liquid or gas.
  double correction_duration = 0;  // s, finite and above 0.
  double max_rate = 0;  // 1/s, finite and not negative.
  std::uint32_t cell_place_count = 0;
  std::uint32_t face_place_count = 0;
};

// The arrays the steps write and read besides the geometry and the ratios, as plain pointers on the processor the steps
// run on. The CPU half points them into the arrays of the pressure buffers; the GPU half passes them to its GPU
// functions. Each array has one entry for each cell place unless it says otherwise. Names of arrays that several stages
// share say what the array holds at the stage that uses it.
struct VolumeCorrectionWork {
  double* raw_rates = nullptr;  // 1/s: the raw rate of each cell, 0 where the cell has no equation.
  std::uint32_t* labels = nullptr;  // The smallest cell place of the cell's blob, or kNoVolumeLabel.
  std::uint32_t* has_air_end = nullptr;  // By label: 1 when the blob with that label has an air end, else 0.
  std::uint64_t* sealed_keys = nullptr;  // The label of a cell in a sealed blob, else kNoSealedKey.
  std::uint32_t* order = nullptr;  // By position: the cell places in stable order of sealed_keys.
  // cell_place_count + 1 entries: the run-start flags of the sorted list, then their exclusive prefix sum, which is the
  // index of each run and, at the end, the number of runs.
  std::uint32_t* run_indexes = nullptr;
  double* run_partials = nullptr;  // By run: the sum of filled_volume x clamped rate of the run, in m3/s.
  double* run_lowest_rates = nullptr;  // By run: the lowest raw rate of the run, 1/s.
  double* run_highest_rates = nullptr;  // By run: the highest raw rate of the run, 1/s.
  double* lower_shifts = nullptr;  // By label of a sealed blob: the lower end of the bracket, 1/s.
  double* upper_shifts = nullptr;  // By label of a sealed blob: the upper end of the bracket, 1/s.
  // By label of a sealed blob: the middle of the bracket, 1/s; the blob's shift at the end.
  double* middle_shifts = nullptr;
  double* added_volume_rate = nullptr;  // m3/s: the caller's array, which each cell adds its contribution to.
};

// ---- Pass kPassVolumeCells: the raw rate of each cell ----

// The raw rate of one cell, or the error that its inputs cause.
struct RawRateResult {
  double raw_rate = 0;  // 1/s. 0 for a cell that has no equation, and when there is an error.
  PressureError error = PressureError::kNone;
  double magnitude = 0;  // The offending value when error is not kNone.
};

// Computes the raw rate of the cell at `cell_place`: (ln target - ln sensed) / correction_duration, in 1/s, for a cell
// of content kLiquid or kGas, and 0 for any other cell.
// Fails: kBadInput   a sensed or target ratio that is not finite or not above 0, or a negative filled_volume (the
//                    value is the magnitude)
//        kNotFinite  filled_volume that is not finite, or a raw rate that is not (a duration so short that the quotient
//                    overflows)
FLUIDITY_CPU_AND_GPU inline RawRateResult ComputeRawRateAt(const VolumeCorrectionCall& call, std::uint32_t cell_place) {
  const CellGeometry& cell = call.cells[cell_place];
  if (!ComputeHasEquation(cell.content)) {
    return {};
  }
  const double sensed_ratio = call.sensed_volume_ratio[cell_place];
  const double target_ratio = call.target_volume_ratio[cell_place];
  if (!math::IsFinite(sensed_ratio) || !(sensed_ratio > 0.0)) {
    return {.error = PressureError::kBadInput, .magnitude = sensed_ratio};
  }
  if (!math::IsFinite(target_ratio) || !(target_ratio > 0.0)) {
    return {.error = PressureError::kBadInput, .magnitude = target_ratio};
  }
  if (!math::IsFinite(cell.filled_volume)) {
    return {.error = PressureError::kNotFinite, .magnitude = cell.filled_volume};
  }
  if (cell.filled_volume < 0.0) {
    return {.error = PressureError::kBadInput, .magnitude = cell.filled_volume};
  }
  const double raw_rate = (math::Log(target_ratio) - math::Log(sensed_ratio)) / call.correction_duration;
  if (!math::IsFinite(raw_rate)) {
    return {.error = PressureError::kNotFinite, .magnitude = raw_rate};
  }
  return {.raw_rate = raw_rate};
}

// Pass kPassVolumeCells, one cell: writes its raw rate to raw_rates[cell_place] (0 when the cell fails) and returns the
// failure key of its error (pass kPassVolumeCells, the cell place), else kNoFailureKey.
FLUIDITY_CPU_AND_GPU inline std::uint64_t
ApplyRawRateAt(const VolumeCorrectionCall& call, std::uint32_t cell_place, double* raw_rates) {
  const RawRateResult result = ComputeRawRateAt(call, cell_place);
  raw_rates[cell_place] = result.raw_rate;
  if (result.error == PressureError::kNone) {
    return kNoFailureKey;
  }
  return ToPressureFailureKey(kPassVolumeCells, cell_place, 0, 1);
}

// The failure of the cell at `cell_place` when `failure_key` is the key of its raw rate failure, else a failure with
// error kNone. Recomputes the rate, so a thread that only knows the smallest key can write the failure.
FLUIDITY_CPU_AND_GPU inline PressureFailure
FindRawRateFailureIfKeyMatches(const VolumeCorrectionCall& call, std::uint32_t cell_place, std::uint64_t failure_key) {
  if (failure_key != ToPressureFailureKey(kPassVolumeCells, cell_place, 0, 1)) {
    return {};
  }
  const RawRateResult result = ComputeRawRateAt(call, cell_place);
  if (result.error == PressureError::kNone) {
    return {};
  }
  return {.error = result.error, .cell_index = {.value = cell_place}, .magnitude = result.magnitude};
}

// ---- Pass kPassVolumePieces: the joins and the air ends ----

// What one face piece does for the blobs.
enum class VolumePieceKind : std::uint8_t {
  kNone,  // Not a face piece, no open area, no equation at either end, or an equation cell beside a solid cell.
  kJoinsTwoEquationCells,  // Open area above 0 between two cells that have equations.
  kOffersAirEnd,  // Open area above 0 between a cell with an equation and an air cell or the edge of the grid.
};

// The link of one face piece, or the error that its place or its tables cause.
struct VolumePieceLink {
  VolumePieceKind kind = VolumePieceKind::kNone;
  std::uint32_t equation_cell = grid::kNoIndex;  // The equation cell of an air end, or the low cell of a join.
  std::uint32_t other_cell = grid::kNoIndex;  // The high cell of a join, or the air end (kNoIndex: the grid's edge).
  PressureError error = PressureError::kNone;
};

// Computes the link of the face piece at `face_place`, whose ends are the two cells of the piece (none beyond the
// grid's edge). The piece joins two cells that have equations when its open_area is above 0 (the connection rule of
// BuildPressureEquations); it offers an air end when its open_area is above 0, exactly one end has an equation and the
// other end is not a solid cell (an air cell, or the grid's edge); every other piece is kNone.
// Fails: kBadInput        a piece of kind kOutsidePiece (the grid is a grid piece, which this call does not take)
//        kInternalFault   ends that disagree with the piece's kind, or a cell place that is not below cell_place_count
// Requires: face_place is below call.face_place_count; the arrays of call are given.
FLUIDITY_CPU_AND_GPU inline VolumePieceLink
ComputeVolumePieceLink(const VolumeCorrectionCall& call, std::uint32_t face_place) {
  const grid::FacePieceKind piece_kind = call.tables.face_piece_kinds[face_place];
  if (piece_kind == grid::FacePieceKind::kNotAPiece) {
    return {};
  }
  if (piece_kind == grid::FacePieceKind::kOutsidePiece) {
    return {.error = PressureError::kBadInput};
  }
  const grid::FacePlaceIndex face = {.value = face_place};
  const std::uint32_t cell_low = grid::FindCellLow(call.tables, face).value;
  const std::uint32_t cell_high = grid::FindCellHigh(call.tables, face).value;
  const bool has_low_cell = cell_low != grid::kNoIndex;
  const bool has_high_cell = cell_high != grid::kNoIndex;
  const bool are_ends_of_kind = (piece_kind == grid::FacePieceKind::kBetweenCells && has_low_cell && has_high_cell)
      || (piece_kind == grid::FacePieceKind::kGridEdgeLow && !has_low_cell && has_high_cell)
      || (piece_kind == grid::FacePieceKind::kGridEdgeHigh && has_low_cell && !has_high_cell);
  const bool is_low_in_grid = !has_low_cell || cell_low < call.cell_place_count;
  const bool is_high_in_grid = !has_high_cell || cell_high < call.cell_place_count;
  if (!are_ends_of_kind || !is_low_in_grid || !is_high_in_grid) {
    return {.error = PressureError::kInternalFault};
  }
  if (!(call.face_pieces[face_place].open_area > 0.0)) {
    return {};
  }
  const bool has_low_equation = has_low_cell && ComputeHasEquation(call.cells[cell_low].content);
  const bool has_high_equation = has_high_cell && ComputeHasEquation(call.cells[cell_high].content);
  if (has_low_equation && has_high_equation) {
    return {.kind = VolumePieceKind::kJoinsTwoEquationCells, .equation_cell = cell_low, .other_cell = cell_high};
  }
  if (!has_low_equation && !has_high_equation) {
    return {};
  }
  const std::uint32_t equation_cell = has_low_equation ? cell_low : cell_high;
  const std::uint32_t other_cell = has_low_equation ? cell_high : cell_low;
  const bool is_other_solid = other_cell != grid::kNoIndex && call.cells[other_cell].content == CellContent::kSolid;
  if (is_other_solid) {
    return {};
  }
  return {.kind = VolumePieceKind::kOffersAirEnd, .equation_cell = equation_cell, .other_cell = other_cell};
}

// The failure key of a face piece whose link has an error: pass kPassVolumePieces, the face place.
FLUIDITY_CPU_AND_GPU constexpr std::uint64_t ComputeVolumePieceFailureKey(std::uint32_t face_place) noexcept {
  return ToPressureFailureKey(kPassVolumePieces, face_place, 0, 1);
}

// The failure of the face piece at `face_place` whose link has `error`.
FLUIDITY_CPU_AND_GPU inline PressureFailure ToVolumePieceFailure(PressureError error, std::uint32_t face_place) {
  return {.error = error, .face_piece_index = {.value = face_place}};
}

// The failure of the face piece at `face_place` when `failure_key` is the key of its link failure, else a failure with
// error kNone. Recomputes the link, so a thread that only knows the smallest key can write the failure.
FLUIDITY_CPU_AND_GPU inline PressureFailure FindVolumePieceFailureIfKeyMatches(
    const VolumeCorrectionCall& call,
    std::uint32_t face_place,
    std::uint64_t failure_key
) {
  if (failure_key != ComputeVolumePieceFailureKey(face_place)) {
    return {};
  }
  const VolumePieceLink link = ComputeVolumePieceLink(call, face_place);
  return link.error == PressureError::kNone ? PressureFailure{} : ToVolumePieceFailure(link.error, face_place);
}

// Label start, one cell: the label of a cell with an equation is its own place, every other cell's is kNoVolumeLabel.
FLUIDITY_CPU_AND_GPU inline void
WriteStartVolumeLabelAt(const VolumeCorrectionCall& call, std::uint32_t cell_place, std::uint32_t* labels) {
  labels[cell_place] = ComputeHasEquation(call.cells[cell_place].content) ? cell_place : kNoVolumeLabel;
}

// Label pass, one face piece: when it joins two cells that have equations, lowers the labels of both to the smaller of
// the two (ApplySmallestLabel each way) through `lower_label`, which stores a label (label_propagation.h). Sets
// *has_lowered to true when a label changed and leaves it as it was otherwise. Returns the error of the piece's link,
// kNone when it has none; then no label is touched.
// Requires: labels and the cells of the piece are within the arrays. Threads that run at once pass a `lower_label` that
//   is an atomic minimum on the same array, so that a label only falls, even when two pieces of one cell store at the
//   same time; then a stale read costs a later pass, never a wrong or a rising label.
template <typename LowerLabel>
FLUIDITY_CPU_AND_GPU inline PressureError ApplyJoinedVolumeLabelsAt(
    const VolumeCorrectionCall& call,
    std::uint32_t face_place,
    const std::uint32_t* labels,
    LowerLabel lower_label,
    bool* has_lowered
) {
  const VolumePieceLink link = ComputeVolumePieceLink(call, face_place);
  if (link.error != PressureError::kNone) {
    return link.error;
  }
  if (link.kind != VolumePieceKind::kJoinsTwoEquationCells) {
    return PressureError::kNone;
  }
  // Both calls run whatever the first returns: `||` would skip the second when the first changed a label.
  const bool is_first_lowered = ApplySmallestLabel(labels, link.equation_cell, &link.other_cell, 1, lower_label);
  const bool is_second_lowered = ApplySmallestLabel(labels, link.other_cell, &link.equation_cell, 1, lower_label);
  if (is_first_lowered || is_second_lowered) {
    *has_lowered = true;
  }
  return PressureError::kNone;
}

// ApplyJoinedVolumeLabelsAt for one thread at a time (the CPU half): the store is PlainLabelLowering on `labels`.
FLUIDITY_CPU_AND_GPU inline PressureError ApplyJoinedVolumeLabelsAt(
    const VolumeCorrectionCall& call,
    std::uint32_t face_place,
    std::uint32_t* labels,
    bool* has_lowered
) {
  return ApplyJoinedVolumeLabelsAt(call, face_place, labels, PlainLabelLowering{.labels = labels}, has_lowered);
}

// Label pass, one cell: pointer jumping for a cell with an equation (ApplyPointerJump). Returns true when the label
// changed. A cell with no equation is left alone.
FLUIDITY_CPU_AND_GPU inline bool ApplyVolumePointerJumpAt(std::uint32_t* labels, std::uint32_t cell_place) {
  return labels[cell_place] != kNoVolumeLabel && ApplyPointerJump(labels, cell_place);
}

// Air end offer, one face piece: the label of the blob that the piece gives an air end to, or kNoVolumeLabel when the
// piece gives none. Reads the labels, which are final. A piece whose link has an error gives none: the label passes
// have already reported it.
FLUIDITY_CPU_AND_GPU inline std::uint32_t
FindAirEndBlobAt(const VolumeCorrectionCall& call, const std::uint32_t* labels, std::uint32_t face_place) {
  const VolumePieceLink link = ComputeVolumePieceLink(call, face_place);
  if (link.error != PressureError::kNone || link.kind != VolumePieceKind::kOffersAirEnd) {
    return kNoVolumeLabel;
  }
  return labels[link.equation_cell];
}

// ---- Sealed blobs: keys, runs and the bracket ----

// clang-tidy: the steps below take arrays and counts of one type that the design fixes in this order, and each name
// says which one it is.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)

// Says whether a cell is in a sealed blob: it has a label and no piece offered an air end to that label.
FLUIDITY_CPU_AND_GPU inline bool
ComputeIsCellSealed(const std::uint32_t* labels, const std::uint32_t* has_air_end, std::uint32_t cell_place) {
  const std::uint32_t label = labels[cell_place];
  return label != kNoVolumeLabel && has_air_end[label] == 0;
}

// Sealed key, one cell: writes its label as a 64-bit key when the cell is in a sealed blob, else kNoSealedKey, for the
// stable order of the cells by blob.
FLUIDITY_CPU_AND_GPU inline void WriteSealedKeyAt(
    const std::uint32_t* labels,
    const std::uint32_t* has_air_end,
    std::uint32_t cell_place,
    std::uint64_t* sealed_keys
) {
  sealed_keys[cell_place] = ComputeIsCellSealed(labels, has_air_end, cell_place) ? labels[cell_place] : kNoSealedKey;
}

// The cell block of a cell place: 64 cell places in each block.
FLUIDITY_CPU_AND_GPU constexpr std::uint32_t ToBlockOfVolumeCell(std::uint32_t cell_place) noexcept {
  return cell_place / kVolumeCellsPerBlock;
}

// Says whether the entry at `position` of `order` starts a run. `order` lists every cell place with the cells of the
// sealed blob of the smallest label first, then the next label, and so on, each in ascending place, and the cells in no
// sealed blob last (a stable order by sealed_keys). A run is the entries of one blob in one cell block. A run starts at
// a cell in a sealed blob when the entry before it is of another blob or another cell block, or there is none.
FLUIDITY_CPU_AND_GPU inline bool
ComputeIsVolumeRunStartAt(const std::uint64_t* sealed_keys, const std::uint32_t* order, std::uint32_t position) {
  const std::uint32_t cell_place = order[position];
  if (sealed_keys[cell_place] == kNoSealedKey) {
    return false;
  }
  if (position == 0) {
    return true;
  }
  const std::uint32_t previous_cell_place = order[position - 1];
  const bool is_other_blob = sealed_keys[previous_cell_place] != sealed_keys[cell_place];
  const bool is_other_block = ToBlockOfVolumeCell(previous_cell_place) != ToBlockOfVolumeCell(cell_place);
  return is_other_blob || is_other_block;
}

// The first position of `order` whose key is at least `key`: the entries of smaller keys come before it. A binary
// search over the sorted keys. cell_place_count if there is none.
FLUIDITY_CPU_AND_GPU inline std::uint32_t ComputeFirstPositionOfKey(
    const std::uint64_t* sealed_keys,
    const std::uint32_t* order,
    std::uint32_t cell_place_count,
    std::uint64_t key
) {
  std::uint32_t low_position = 0;
  std::uint32_t high_position = cell_place_count;
  while (low_position < high_position) {
    const std::uint32_t middle_position = low_position + ((high_position - low_position) / 2);
    if (sealed_keys[order[middle_position]] < key) {
      low_position = middle_position + 1;
    } else {
      high_position = middle_position;
    }
  }
  return low_position;
}

// Run extremes, one run start: writes the lowest and the highest raw rate (1/s) of the run that starts at `position` to
// the entries of that run (run_indexes[position], the exclusive prefix sum of the run-start flags). The run ends where
// the blob or the cell block changes or the list ends.
// Requires: ComputeIsVolumeRunStartAt is true at `position`.
FLUIDITY_CPU_AND_GPU inline void
ApplyRunExtremesAt(const VolumeCorrectionCall& call, const VolumeCorrectionWork& work, std::uint32_t position) {
  const std::uint32_t first_cell_place = work.order[position];
  const std::uint64_t key = work.sealed_keys[first_cell_place];
  const std::uint32_t block = ToBlockOfVolumeCell(first_cell_place);
  double lowest_rate = work.raw_rates[first_cell_place];
  double highest_rate = lowest_rate;
  for (std::uint32_t entry = position + 1; entry < call.cell_place_count; ++entry) {
    const std::uint32_t cell_place = work.order[entry];
    if (work.sealed_keys[cell_place] != key || ToBlockOfVolumeCell(cell_place) != block) {
      break;
    }
    const double raw_rate = work.raw_rates[cell_place];
    lowest_rate = math::Min(lowest_rate, raw_rate);
    highest_rate = math::Max(highest_rate, raw_rate);
  }
  work.run_lowest_rates[work.run_indexes[position]] = lowest_rate;
  work.run_highest_rates[work.run_indexes[position]] = highest_rate;
}

// The middle of the bracket [lower_shift, upper_shift] in 1/s: half of each end added, so it cannot overflow and lies
// inside the bracket. A bracket of one point gives that point.
FLUIDITY_CPU_AND_GPU constexpr double ComputeMiddleShift(double lower_shift, double upper_shift) noexcept {
  if (lower_shift == upper_shift) {
    return lower_shift;
  }
  return (0.5 * lower_shift) + (0.5 * upper_shift);
}

// Bracket, one cell: when the cell is the first cell of a sealed blob (its key is its own place), writes the bracket of
// the blob's shift, [lowest raw rate, highest raw rate] of the blob in 1/s, to lower_shifts and upper_shifts at the
// cell's place, and the middle of it to middle_shifts. The extremes are taken over the blob's runs. Does nothing for
// another cell.
// Requires: the run extremes and the run indexes are written.
FLUIDITY_CPU_AND_GPU inline void
ApplyBracketAt(const VolumeCorrectionCall& call, const VolumeCorrectionWork& work, std::uint32_t cell_place) {
  if (work.sealed_keys[cell_place] != cell_place) {
    return;
  }
  const std::uint32_t first_position =
      ComputeFirstPositionOfKey(work.sealed_keys, work.order, call.cell_place_count, cell_place);
  const std::uint32_t end_position =
      ComputeFirstPositionOfKey(work.sealed_keys, work.order, call.cell_place_count, std::uint64_t{cell_place} + 1);
  const std::uint32_t first_run = work.run_indexes[first_position];
  const std::uint32_t end_run = work.run_indexes[end_position];
  double lowest_rate = work.run_lowest_rates[first_run];
  double highest_rate = work.run_highest_rates[first_run];
  for (std::uint32_t run = first_run + 1; run < end_run; ++run) {
    lowest_rate = math::Min(lowest_rate, work.run_lowest_rates[run]);
    highest_rate = math::Max(highest_rate, work.run_highest_rates[run]);
  }
  work.lower_shifts[cell_place] = lowest_rate;
  work.upper_shifts[cell_place] = highest_rate;
  work.middle_shifts[cell_place] = ComputeMiddleShift(lowest_rate, highest_rate);
}

// Holds `rate` (1/s) inside [-limit, limit]. A NaN stays a NaN.
FLUIDITY_CPU_AND_GPU constexpr double ComputeClampedRate(double rate, double limit) noexcept {
  if (rate > limit) {
    return limit;
  }
  if (rate < -limit) {
    return -limit;
  }
  return rate;
}

// The partial of the run that starts at `position`, in m3/s: for the cells of the run in the order of the list, one
// running sum that starts at +0.0 of filled_volume x ComputeClampedRate(raw - middle shift of the blob, max_rate). The
// run ends where the blob or the cell block changes or the list ends.
// Requires: ComputeIsVolumeRunStartAt is true at `position`; the middle shifts are written.
FLUIDITY_CPU_AND_GPU inline double
ComputeVolumeRunPartialAt(const VolumeCorrectionCall& call, const VolumeCorrectionWork& work, std::uint32_t position) {
  const std::uint32_t first_cell_place = work.order[position];
  const std::uint64_t key = work.sealed_keys[first_cell_place];
  const double middle_shift = work.middle_shifts[key];
  const std::uint32_t block = ToBlockOfVolumeCell(first_cell_place);
  double run_partial = 0.0;
  for (std::uint32_t entry = position; entry < call.cell_place_count; ++entry) {
    const std::uint32_t cell_place = work.order[entry];
    if (work.sealed_keys[cell_place] != key || ToBlockOfVolumeCell(cell_place) != block) {
      break;
    }
    const double clamped_rate = ComputeClampedRate(work.raw_rates[cell_place] - middle_shift, call.max_rate);
    run_partial += call.cells[cell_place].filled_volume * clamped_rate;
  }
  return run_partial;
}

// Bisection partials, one position: when the position starts a run, writes the run's partial to run_partials at the
// run's index.
FLUIDITY_CPU_AND_GPU inline void
WriteRunPartialAt(const VolumeCorrectionCall& call, const VolumeCorrectionWork& work, std::uint32_t position) {
  if (ComputeIsVolumeRunStartAt(work.sealed_keys, work.order, position)) {
    work.run_partials[work.run_indexes[position]] = ComputeVolumeRunPartialAt(call, work, position);
  }
}

// Bisection step on the runs of one sealed blob: adds the blob's run partials, the runs [first_run, end_run) of
// work.run_partials in ascending cell block, in the fixed tree (math::TreeSumOf), then moves the bracket of the blob
// whose first cell is `blob_key`: the middle shift becomes the lower end when the total is above 0 (the root lies above
// it), else the upper end. The new middle shift is the middle of the new bracket. Requires: run_partials holds the
// partials of the middle shifts of this step. Shared by the one-piece pass and the batched pass, so both do one
// arithmetic.
FLUIDITY_CPU_AND_GPU inline void ApplyBisectionStepOnRuns(
    const VolumeCorrectionWork& work,
    std::uint32_t blob_key,
    std::uint32_t first_run,
    std::uint32_t end_run
) {
  const double* blob_partials = work.run_partials + first_run;
  const double total = math::TreeSumOf(end_run - first_run, [blob_partials](std::size_t run) {
    return blob_partials[run];
  });
  if (total > 0.0) {
    work.lower_shifts[blob_key] = work.middle_shifts[blob_key];
  } else {
    work.upper_shifts[blob_key] = work.middle_shifts[blob_key];
  }
  work.middle_shifts[blob_key] = ComputeMiddleShift(work.lower_shifts[blob_key], work.upper_shifts[blob_key]);
}

// Bisection update, one cell: when the cell is the first cell of a sealed blob, finds the blob's runs and applies
// ApplyBisectionStepOnRuns to them. Does nothing for another cell. Requires: run_partials holds the partials of the
// middle shifts of this step.
FLUIDITY_CPU_AND_GPU inline void
ApplyBisectionStepAt(const VolumeCorrectionCall& call, const VolumeCorrectionWork& work, std::uint32_t cell_place) {
  if (work.sealed_keys[cell_place] != cell_place) {
    return;
  }
  const std::uint32_t first_position =
      ComputeFirstPositionOfKey(work.sealed_keys, work.order, call.cell_place_count, cell_place);
  const std::uint32_t end_position =
      ComputeFirstPositionOfKey(work.sealed_keys, work.order, call.cell_place_count, std::uint64_t{cell_place} + 1);
  ApplyBisectionStepOnRuns(work, cell_place, work.run_indexes[first_position], work.run_indexes[end_position]);
}

// ---- Pass kPassVolumeContributions: the rate that each cell adds ----

// Contribution, one cell: for a cell with an equation, adds filled_volume x ComputeClampedRate(raw - shift, max_rate)
// (m3/s) to added_volume_rate[cell_place]; the shift is the middle shift of the cell's blob when the blob is sealed,
// else 0. A cell with no equation is left alone. Returns the failure key of a cell whose new added volume rate is not
// finite (pass kPassVolumeContributions, the cell place), else kNoFailureKey; a failing cell writes nothing.
FLUIDITY_CPU_AND_GPU inline std::uint64_t
ApplyContributionAt(const VolumeCorrectionCall& call, const VolumeCorrectionWork& work, std::uint32_t cell_place) {
  const CellGeometry& cell = call.cells[cell_place];
  if (!ComputeHasEquation(cell.content)) {
    return kNoFailureKey;
  }
  const bool is_sealed = ComputeIsCellSealed(work.labels, work.has_air_end, cell_place);
  const double shift = is_sealed ? work.middle_shifts[work.labels[cell_place]] : 0.0;
  const double clamped_rate = ComputeClampedRate(work.raw_rates[cell_place] - shift, call.max_rate);
  const double contribution = cell.filled_volume * clamped_rate;
  const double added_volume_rate = work.added_volume_rate[cell_place] + contribution;
  if (!math::IsFinite(added_volume_rate)) {
    return ToPressureFailureKey(kPassVolumeContributions, cell_place, 0, 1);
  }
  work.added_volume_rate[cell_place] = added_volume_rate;
  return kNoFailureKey;
}

// The failure of the cell at `cell_place` when `failure_key` is the key of its contribution failure and the sum it
// failed on is still not finite, else a failure with error kNone: kNotFinite at the cell, with the sum as magnitude.
// A failing cell wrote nothing, so the sum is recomputed from the arrays as they were.
FLUIDITY_CPU_AND_GPU inline PressureFailure FindContributionFailureIfKeyMatches(
    const VolumeCorrectionCall& call,
    const VolumeCorrectionWork& work,
    std::uint32_t cell_place,
    std::uint64_t failure_key
) {
  if (failure_key != ToPressureFailureKey(kPassVolumeContributions, cell_place, 0, 1)) {
    return {};
  }
  const CellGeometry& cell = call.cells[cell_place];
  const bool is_sealed = ComputeIsCellSealed(work.labels, work.has_air_end, cell_place);
  const double shift = is_sealed ? work.middle_shifts[work.labels[cell_place]] : 0.0;
  const double clamped_rate = ComputeClampedRate(work.raw_rates[cell_place] - shift, call.max_rate);
  const double added_volume_rate = work.added_volume_rate[cell_place] + (cell.filled_volume * clamped_rate);
  if (math::IsFinite(added_volume_rate)) {
    return {};
  }
  return {.error = PressureError::kNotFinite, .cell_index = {.value = cell_place}, .magnitude = added_volume_rate};
}
// NOLINTEND(bugprone-easily-swappable-parameters)

}  // namespace fluidity::pressure
