// The per-item steps of the two grid snapshot stages: the same functions run in the CPU loops and in the GPU threads.
//
// Purpose: give each thread of the GPU half of SaveGridBeforeForces and SaveGridAfterPressure one function for its item
//   (a face place, or a face place and a plate side), and give the CPU loops and a CPU test of every thread order the
//   very same functions, so both processors write the same arrays and find the same first failure.
//
// Idea: a snapshot stage has two passes over items. The copy pass gives every face place of the
//   grid its saved velocity, kind, source flag, side and outside-solid flag (ApplyFaceCopyAt). It covers every block,
//   because a fill reads source faces up to 4 cell widths away. The fill pass, which starts when the copy pass is done,
//   gives each plate side of each face place of the range its entry of `filled`, and with a solve its entry of
//   `filled_from_solved` (ApplyFillAt). Each item writes only its own entries: the five values of its place, or the
//   entries of its side at its place. The first failure is the smallest failure key. The key of a fill item is the
//   pass in the top 8 bits and, in the low 56 bits, the place index times kMaxSidesAtFace plus the side's number, so
//   the smallest key is the failure of the lowest face place and, inside it, of the lowest side, which is the order
//   in which the CPU loop meets them, whatever order the threads run in. Inside one item the entry of `filled` is
//   found before the entry of `filled_from_solved`, and the first that fails is the item's failure.
//   Example: the failure of the second side of the face place 17 has the key (1 << 56) | 35.
//
// Words:
//   copy pass   the pass that saves the values of every face place of the grid
//   fill pass   the pass that finds, for every side of every face place of the range, the velocity a particle on that
//               side reads
//   fill item   one face place of the range and one side number below kMaxSidesAtFace: item i is the place
//               i / kMaxSidesAtFace of the range and the side i % kMaxSidesAtFace
// Owns:    kPassFills, SnapshotFaceValues, SnapshotOutputs, GridSnapshotCall, ToReadOnlyArrays,
//          ComputeFilledVelocityFromSolved, ApplyFaceCopyAt, ComputeFillFailureKey, ApplyFillAt,
//          ApplyFillFailureIfKeyMatches
// Uses:    FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h), PlateSide (contact/solid_shapes.h), the id types and
//          kFacePlacesPerBlock (grid/grid_ids.h), GridTables, FacePieceKind, ToAxis (grid/grid_tables.h),
//          FaceValueKind, SidesAtFace, FillKind, FilledVelocity, FilledVelocitiesAtFace (transfer/face_value_types.h),
//          ComputeIsSourceOnSide, ComputeFill (transfer/fill_face.h), FilledVelocityInputs, ComputeFilledVelocity
//          (transfer/filled_velocity.h), GridSnapshotOnProcessor, SolidsAtFacesOnProcessor
//          (transfer/on_processor_views.h), ToTransferFailureKey (transfer/particles_to_grid_steps.h), kMaxSidesAtFace
//          (transfer/transfer_settings.h), TransferError, TransferFailure (transfer/transfer_error.h)
// Used by: the CPU half of the snapshot stages (transfer/grid_snapshot_cpu.cc), their GPU half
//          (transfer/grid_snapshot_gpu.cu) and the tests of the steps in every thread order
// Read:    docs/method-paper/fluidity-method.typ <sec-transfer>

#pragma once

#include <cstdint>

#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/transfer/face_value_types.h"
#include "fluidity/transfer/fill_face.h"
#include "fluidity/transfer/filled_velocity.h"
#include "fluidity/transfer/on_processor_views.h"
#include "fluidity/transfer/particles_to_grid_steps.h"
#include "fluidity/transfer/transfer_error.h"
#include "fluidity/transfer/transfer_settings.h"

namespace fluidity::transfer {

// The pass of the fill items, as the key names it.
inline constexpr std::uint32_t kPassFills = 1;

// The arrays a snapshot stage reads, indexed by face place index, valid on the processor the steps run on.
struct SnapshotFaceValues {
  // m/s. The velocity the snapshot saves: the face values' velocity before the forces, the velocity after the solve
  // after pressure.
  const double* velocity = nullptr;
  const FaceValueKind* value_kind = nullptr;  // The face values' kind: what ParticlesToGrid wrote.
  const SidesAtFace* sides_reaching = nullptr;
  // Null before the forces and when no solve wrote the set's faces. Else 1 for a face that a solve wrote.
  const std::uint8_t* was_solved = nullptr;
};

// The arrays of the snapshot one stage writes, indexed by face place index. filled_from_solved is null when the
// snapshot has no room for one.
struct SnapshotOutputs {
  double* velocity = nullptr;
  FaceValueKind* value_kind = nullptr;
  std::uint8_t* is_source = nullptr;
  contact::PlateSide* side = nullptr;
  std::uint8_t* outside_solid = nullptr;
  FilledVelocitiesAtFace* filled = nullptr;
  FilledVelocitiesAtFace* filled_from_solved = nullptr;
};

// Everything the per-item functions read and write, valid on the processor the functions run on.
struct GridSnapshotCall {
  grid::GridTables tables{};
  // The range: the fill pass writes the entries of the faces of these blocks. The copy pass covers every block.
  grid::CellBlockRange blocks{};
  SnapshotFaceValues face_values{};
  SolidsAtFacesOnProcessor solids{};
  SnapshotOutputs outputs{};
};

// Gives the arrays `outputs` as the read-only record the fill formulas take.
FLUIDITY_CPU_AND_GPU inline GridSnapshotOnProcessor ToReadOnlyArrays(const SnapshotOutputs& outputs) noexcept {
  return {
      .velocity = outputs.velocity,
      .value_kind = outputs.value_kind,
      .is_source = outputs.is_source,
      .side = outputs.side,
      .outside_solid = outputs.outside_solid,
      .filled = outputs.filled,
      .filled_from_solved = outputs.filled_from_solved,
  };
}

// Finds the velocity that a particle on `inputs.side` reads at `inputs.face` from the solved source faces only.
//
// Method: a solved source face of the side is read directly (kind kNotNeeded). Any other face is filled from the solved
//   source faces only (ComputeFill with `was_solved`). A face with no solved source face and no solid of the side gets
//   kind kNoSolvedSource and velocity 0, which is not an error.
// Requires: `snapshot.velocity`, `is_source`, `outside_solid` and `side` are saved for every face place; `was_solved`
//   is not null and covers the same places; `error` is not null.
// Fails: *error is kNone on success; else as ComputeFill (kInternalFault or kNotFinite).
FLUIDITY_CPU_AND_GPU inline FilledVelocity ComputeFilledVelocityFromSolved(
    const grid::GridTables& tables,
    const GridSnapshotOnProcessor& snapshot,
    const SolidsAtFacesOnProcessor& solids,
    const std::uint8_t* was_solved,
    const FilledVelocityInputs& inputs,
    TransferError* error
) {
  *error = TransferError::kNone;
  if (ComputeIsSourceOnSide(snapshot, was_solved, inputs.side, inputs.face.value)) {
    return {.side = inputs.side, .velocity = snapshot.velocity[inputs.face.value], .kind = FillKind::kNotNeeded};
  }
  return ComputeFill(tables, snapshot, solids, inputs.face, inputs.side, was_solved, error);
}

// The copy pass for one face place: saves the velocity, the kind, the source flag, the side and the outside-solid flag
// of the place `place` (below call.tables.block_count x kFacePlacesPerBlock) to call.outputs.
//
// Method: a place that holds no face piece gets velocity 0, kNoValue, is_source 0, the empty side and outside_solid 1.
//   A face that a solve wrote (`was_solved` 1) and that has no kind is saved as kFromSolve, since a solve writes no
//   kind. is_source is 1 for kFromParticles and kFromSolve, and 0 for every other kind.
FLUIDITY_CPU_AND_GPU inline void ApplyFaceCopyAt(const GridSnapshotCall& call, std::uint64_t place) noexcept {
  if (call.tables.face_piece_kinds[place] == grid::FacePieceKind::kNotAPiece) {
    call.outputs.velocity[place] = 0.0;
    call.outputs.value_kind[place] = FaceValueKind::kNoValue;
    call.outputs.is_source[place] = 0;
    call.outputs.side[place] = contact::PlateSide{};
    call.outputs.outside_solid[place] = 1;
    return;
  }
  const FaceValueKind own_kind = call.face_values.value_kind[place];
  const bool is_solved_without_kind = call.face_values.was_solved != nullptr && call.face_values.was_solved[place] != 0
      && own_kind == FaceValueKind::kNoValue;
  const FaceValueKind saved_kind = is_solved_without_kind ? FaceValueKind::kFromSolve : own_kind;
  const bool is_trusted = saved_kind == FaceValueKind::kFromParticles || saved_kind == FaceValueKind::kFromSolve;
  call.outputs.velocity[place] = call.face_values.velocity[place];
  call.outputs.value_kind[place] = saved_kind;
  call.outputs.is_source[place] = is_trusted ? 1 : 0;
  call.outputs.side[place] = call.solids.side[place];
  call.outputs.outside_solid[place] = call.solids.outside_solid[place];
}

// The failure key of the fill item `item_in_range`: the pass kPassFills and the absolute face place index times
// kMaxSidesAtFace plus the item's side number. The place index is of the whole grid, so the keys of two ranges of one
// grid order alike. A place index that does not fit the 56 bits gives kInternalFaultFailureKey.
FLUIDITY_CPU_AND_GPU inline std::uint64_t
ComputeFillFailureKey(const GridSnapshotCall& call, std::uint64_t item_in_range) noexcept {
  const auto sides_per_place = static_cast<std::uint64_t>(kMaxSidesAtFace);
  const std::uint64_t first_item =
      std::uint64_t{call.blocks.first_block} * static_cast<std::uint64_t>(grid::kFacePlacesPerBlock) * sides_per_place;
  return ToTransferFailureKey(kPassFills, first_item + item_in_range);
}

// The fill pass for one item: for the place and the side that `item_in_range` names (item 0 is side 0 of the first
// place of the first block of call.blocks), writes the side's entry of `filled` and, when
// call.outputs.filled_from_solved is not null, of `filled_from_solved` to call.outputs. With no `was_solved` that entry
// is {side, 0, kNoSolvedSource} for a side that reaches the place, so no entry keeps an earlier try's value. Run it
// after the copy pass has saved every place.
//
// Method: a side number at or past the sides reaching the place, and every item of a place that holds no face piece,
//   writes the empty entry {{0, kNoPlate}, 0, kNotNeeded}. Else the entry of `filled` is ComputeFilledVelocity, and the
//   entry of `filled_from_solved` is ComputeFilledVelocityFromSolved, or kNoSolvedSource with velocity 0 when
//   `was_solved` is null. On a failure the item's entries are not written.
// Returns the failure of the item (kInternalFault with the place's side count as magnitude, for a place that reaches
// more sides than kMaxSidesAtFace, reported by the item of side 0 and with no entry written by the others; or the
// error of a fill, kFaceCannotBeFilled, kNotFinite or kInternalFault, with the face and its axis), or an empty failure
// (error kNone).
FLUIDITY_CPU_AND_GPU inline TransferFailure
ApplyFillAt(const GridSnapshotCall& call, std::uint64_t item_in_range) noexcept {
  const auto sides_per_place = static_cast<std::uint64_t>(kMaxSidesAtFace);
  const std::uint64_t place_in_range = item_in_range / sides_per_place;
  const std::uint64_t side_entry = item_in_range % sides_per_place;
  const std::uint64_t place =
      (std::uint64_t{call.blocks.first_block} * static_cast<std::uint64_t>(grid::kFacePlacesPerBlock)) + place_in_range;
  const FilledVelocity empty_entry = {};
  const grid::FacePlaceIndex face = {.value = static_cast<std::uint32_t>(place)};
  const bool is_piece = call.tables.face_piece_kinds[place] != grid::FacePieceKind::kNotAPiece;
  const std::uint64_t side_count =
      is_piece ? static_cast<std::uint64_t>(call.face_values.sides_reaching[place].count) : std::uint64_t{0};
  if (side_count > static_cast<std::uint64_t>(kMaxSidesAtFace)) {
    // ParticlesToGrid never writes a third side: it fails kTooManySidesAtFace first.
    if (side_entry != 0) {
      return TransferFailure{};
    }
    return {
        .error = TransferError::kInternalFault,
        .face = face,
        .axis = grid::ToAxis(face),
        .magnitude = static_cast<double>(side_count),
    };
  }
  if (side_entry >= side_count) {
    call.outputs.filled[place].at_side[side_entry] = empty_entry;
    if (call.outputs.filled_from_solved != nullptr) {
      call.outputs.filled_from_solved[place].at_side[side_entry] = empty_entry;
    }
    return TransferFailure{};
  }
  const GridSnapshotOnProcessor snapshot = ToReadOnlyArrays(call.outputs);
  const FilledVelocityInputs wanted = {
      .face = face,
      .side = call.face_values.sides_reaching[place].side[side_entry],
  };
  TransferError error = TransferError::kNone;
  const FilledVelocity filled_velocity = ComputeFilledVelocity(call.tables, snapshot, call.solids, wanted, &error);
  if (error != TransferError::kNone) {
    return {.error = error, .face = face, .axis = grid::ToAxis(face)};
  }
  if (call.outputs.filled_from_solved == nullptr) {
    call.outputs.filled[place].at_side[side_entry] = filled_velocity;
    return TransferFailure{};
  }
  if (call.face_values.was_solved == nullptr) {
    // No solve wrote this try: no entry may keep an earlier try's value, so GridToParticles never reads one.
    call.outputs.filled[place].at_side[side_entry] = filled_velocity;
    call.outputs.filled_from_solved[place].at_side[side_entry] = {
        .side = wanted.side,
        .velocity = 0.0,
        .kind = FillKind::kNoSolvedSource,
    };
    return TransferFailure{};
  }
  const FilledVelocity solved_only_velocity =
      ComputeFilledVelocityFromSolved(call.tables, snapshot, call.solids, call.face_values.was_solved, wanted, &error);
  if (error != TransferError::kNone) {
    return {.error = error, .face = face, .axis = grid::ToAxis(face)};
  }
  call.outputs.filled[place].at_side[side_entry] = filled_velocity;
  call.outputs.filled_from_solved[place].at_side[side_entry] = solved_only_velocity;
  return TransferFailure{};
}

// The write launch of a failed fill pass for one item: the failure of the item `item_in_range` when its key is
// `failure_key`, else an empty failure (error kNone). It runs ApplyFillAt again, so an item that does not fail writes
// the same entries again.
FLUIDITY_CPU_AND_GPU inline TransferFailure ApplyFillFailureIfKeyMatches(
    const GridSnapshotCall& call,
    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters): an item index and a failure key, in the order of the call.
    std::uint64_t item_in_range,
    std::uint64_t failure_key
) noexcept {
  const TransferFailure failure = ApplyFillAt(call, item_in_range);
  if (failure.error != TransferError::kNone && ComputeFillFailureKey(call, item_in_range) == failure_key) {
    return failure;
  }
  return TransferFailure{};
}

}  // namespace fluidity::transfer
