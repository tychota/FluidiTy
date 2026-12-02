// A copy of the face velocities at one time of a step, with the values that fill the faces no particle reached.
//
// Purpose: declare the snapshot that the grid-to-particle stage reads, so a particle can tell what the grid did to it
//   between the forces and the end of the step.
//
// Idea: a step saves the face velocities twice, before the forces and after the pressure solve. Each save also records,
//   for every face and every plate side that reaches it, the velocity a particle on that side reads. A snapshot is
//   read-only once saved. One snapshot exists per material set and time.
//
// Words:
//   source face  a face whose own value other faces may be filled from
// Owns:    GridTime, GridSnapshot, SaveGridInputs, SaveGridBeforeForces, SaveGridAfterPressure
// Uses:    CPU-only guard (base/cpu_only.h), FaceValues, GridVersion (grid/grid_values.h, grid/grid_ids.h),
//          CellBlockRange (grid/grid_ids.h), StaggeredGrid (grid/staggered_grid.h), MaterialSetKey
//          (transfer/material_set.h), FaceValueKind, FilledVelocitiesAtFace (transfer/face_value_types.h),
//          GridFromParticles (transfer/grid_from_particles.h), SolidsAtFaces (transfer/solids_at_faces.h),
//          TransferBuffers (transfer/transfer_buffers.h), TransferFailure (transfer/transfer_error.h),
//          PlateSide (contact/solid_shapes.h)
// Implementation uses: the per-item steps (transfer/grid_snapshot_steps.h), which the CPU half
//          (transfer/grid_snapshot_cpu.cc) runs in a loop and the GPU half (transfer/grid_snapshot_gpu.h, defined in
//          transfer/grid_snapshot_gpu.cu) runs one thread for each item; ComputeFilledVelocity
//          (transfer/filled_velocity.h), ComputeFill, ComputeIsSourceOnSide (transfer/fill_face.h), ToMaterialSetKey
//          (transfer/material_set.h), CheckGridVersion (grid/grid_values.h), ToGridSnapshotOnProcessor,
//          ToSolidsAtFacesOnProcessor (transfer/transfer_arrays.h), ToTransferFailure (transfer/failure_mapping.h)
// Used by: the snapshot stages and the grid-to-particle stage
// Read:    docs/method-paper/fluidity-method.typ <sec-transfer>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstdint>
#include <expected>
#include <span>

#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/transfer/face_value_types.h"
#include "fluidity/transfer/grid_from_particles.h"
#include "fluidity/transfer/material_set.h"
#include "fluidity/transfer/solids_at_faces.h"
#include "fluidity/transfer/transfer_buffers.h"
#include "fluidity/transfer/transfer_error.h"
#include "fluidity/transfer/transfer_settings.h"

namespace fluidity::transfer {

// When in a step a snapshot was saved.
enum class GridTime : std::uint8_t {
  kBeforeForces,
  kAfterPressure,
};

// The arrays of one snapshot. Built by BuildGridSnapshot (transfer/transfer_arrays.h) with unspecified contents and
// step_try 0.
struct GridSnapshot {
  GridTime time = GridTime::kBeforeForces;
  grid::FaceValues<double> velocity;  // m/s.
  grid::FaceValues<FaceValueKind> value_kind;
  grid::FaceValues<std::uint8_t> is_source;  // 1 when other faces may be filled from this one.
  grid::FaceValues<contact::PlateSide> side;  // The face's own side at `time`.
  grid::FaceValues<std::uint8_t> outside_solid;  // From SolidsAtFaces at `time`.
  // One entry per side in sides_reaching: {side, velocity, kind}. A side that reads the face's own value has the face's
  // velocity and kind kNotNeeded. An entry past the sides reaching the face is the empty value, {{0, kNoPlate}, 0,
  // kNotNeeded}.
  grid::FaceValues<FilledVelocitiesAtFace> filled;
  // After pressure only: the same, filled from solved source faces only, for every face and every side in
  // sides_reaching. An empty grid value (room 0, always on the CPU, null data) before the forces, and after pressure
  // when no solve wrote this set's faces and the caller wants none. With room and no solve, every entry of a side
  // reaching a face is kNoSolvedSource.
  grid::FaceValues<FilledVelocitiesAtFace> filled_from_solved;
  MaterialSetKey material_set{};
  grid::GridVersion grid_version{.value = 0};
  std::uint64_t step_try = 0;  // Which try of which step wrote this. Zero means not valid.
};

// What the snapshot stages read.
struct SaveGridInputs {
  const grid::StaggeredGrid& grid;
  // The cell blocks whose faces are filled. The snapshot's other arrays are written for every block of `grid`, because
  // a fill reads source faces up to 4 cell widths away: a batch loads the border of its range into `grid`.
  grid::CellBlockRange blocks;
  // The set: one entry per material index, each 0 or 1, at least one 1. Must give grid_from_particles.material_set.
  std::span<const std::uint8_t> material_is_counted;
  // velocity, value_kind and sides_reaching are read.
  const GridFromParticles& grid_from_particles;
  const SolidsAtFaces& solids;  // At the snapshot's time: side, outside_solid and the solid velocity.
};

// Saves the face velocities of one material set before the forces, with the velocity every plate side reads at every
// face.
//
// Method: Step 1 checks the inputs. Step 2 copies velocity and value_kind from `inputs.grid_from_particles`, side and
//   outside_solid from `inputs.solids`, and sets is_source to 1 for a face of kind kFromParticles or kFromSolve and to
//   0 for every other kind, for every face piece of every block of `inputs.grid`. Step 3 gives each face piece of
//   `inputs.blocks`, in ascending face place index, one entry of `filled` for each side in its sides_reaching, in that
//   order: the face's own velocity with kind kNotNeeded when the side reads it (ComputeFilledVelocity), else the fill
//   (ComputeFill: a fit over source faces within 2, 3 or 4 cell widths, the nearest source face, or the solid's
//   velocity, with the motion through an oblique solid taken off). An entry past the sides is the empty value. In
//   the blocks of `inputs.blocks`, places that hold no face piece get empty entries. The entries of `filled` for
//   blocks outside `inputs.blocks` are not written. Places that hold no face piece get velocity 0, kNoValue,
//   is_source 0, the empty side and outside_solid 1. With room in `filled_from_solved`, the entry of each side that
//   reaches a face of `inputs.blocks` is also written, as {side, 0, kNoSolvedSource} (as SaveGridAfterPressure with
//   `was_solved` null), and the array is checked for grid version and processor like the others; with no room it is
//   not touched.
// Processors: the stage runs on the processor of `inputs.grid`, the CPU or the GPU, and gives the same arrays and the
//   same failure on both. On the GPU, step 2 is one launch and step 3 another, and the stage writes
//   `transfer_buffers.status_record()` (the smallest failure key of step 3); it reads nothing else of the buffers.
// Order of failures: by step, then by lowest face place index, then side (step 3). The processor check
//   (kRunOnCallFailed) comes before step 1. Step 1 checks, in this order: the material mask, the range, the time of
//   `before_forces` (kBeforeForces), the step try of `grid_from_particles` (not 0), its material set against the mask,
//   then the grid version and block count of every array the call reads or writes. The earlier check wins when two
//   inputs are bad.
// Units: SI, as GridSnapshot.
// Example: one plate at x = 0.6 m, the faces on the plane x = 0.6 m inside it, particles of the side against its
//   normal reaching the face at x = 0.6 m: that face's entry for the side holds the fit of the faces at x = 0.5 m and
//   0.4 m on that side, kind kFitted, and a face at x = 0.5 m read directly holds its own velocity, kind kNotNeeded.
// Requires: the arrays of `inputs.solids`, `inputs.grid_from_particles`, `before_forces` and `transfer_buffers` are on
//   the processor of `inputs.grid`, and bound to `inputs.grid`; the caller does not change them during
//   the call; the arrays of the border blocks of `inputs.grid` hold the values of the whole grid when `inputs.grid` is
//   a grid piece.
// Fails: kBadInput            material_is_counted is not one entry of 0 or 1 with at least one 1 (magnitude = the
//                             material index at fault; its length is not checked, because this stage has no try that
//                             gives the material count, and trailing 0 entries name the same set), `blocks` reaches
//                             past the grid's blocks, or before_forces.time is not kBeforeForces
//        kWrongStageOrder     grid_from_particles.step_try is 0: ParticlesToGrid did not succeed
//        kWrongMaterialSet    grid_from_particles was written for another set than the mask
//        kWrongGridVersion    an input or output array is bound to another grid version or block count
//        kFaceCannotBeFilled  a side reaches a face that has no source face and no solid of that side (the lowest
//                             face place index, its axis)
//        kInternalFault       a face reaches more sides than kMaxSidesAtFace, or the fill reports a fault
//        kNotFinite           a filled value is not finite
//        kRunOnCallFailed     an array is on another processor than `inputs.grid`, `inputs.grid`'s processor cannot run
//                             (CheckCanRunOn), or a GPU launch or copy failed
//        kOutOfMemory         the GPU could not allocate the one-entry buffer that carries a failure back (the bytes
//                             asked are not given)
//        (mapped)             any other status of the GPU half: through ToBufferError and ToTransferFailure, as
//                             kRunOnCallFailed or kInternalFault
//        A failed call sets before_forces.step_try to 0, so any later stage reports kWrongStageOrder. The arrays then
//        hold unspecified values: they are valid, with step_try, grid_version, material_set and time, only when the
//        call succeeds. On the GPU `transfer_buffers.status_record()` is written, whether the call succeeds or
//        fails; on the CPU `transfer_buffers` is not changed.
// Read: docs/method-paper/fluidity-method.typ <sec-transfer>
std::expected<void, TransferFailure>
SaveGridBeforeForces(const SaveGridInputs& inputs, GridSnapshot& before_forces, TransferBuffers& transfer_buffers);

// Saves the face velocities of one material set after the pressure solve, with the velocity every plate side reads at
// every face, from all source faces and from solved source faces only.
//
// Method: Step 1 checks the inputs. Step 2 copies velocity from `velocity_after_pressure`, side and outside_solid from
//   `inputs.solids`, and value_kind from `inputs.grid_from_particles`, except that a face with `was_solved` 1 and kind
//   kNoValue is recorded as kFromSolve (a solve writes no kind); is_source is 1 for a face of kind kFromParticles or
//   kFromSolve and 0 for every other kind, for every face piece of every block of `inputs.grid`. Step 3 gives each face
//   piece of `inputs.blocks`, in ascending face place index, one entry of `filled` for each side in its sides_reaching,
//   in that order, as SaveGridBeforeForces does, from every source face. Step 4, when `was_solved` is not null, gives
//   each of those faces and sides one entry of `filled_from_solved`: the face's own velocity with kind kNotNeeded when
//   the face is a source face of that side that a solve wrote, else the fill from solved source faces only
//   (ComputeFill with `was_solved`). A face with no solved source face and no solid of the side gets kind
//   kNoSolvedSource and velocity 0, which is not a failure. Entries past the sides, and places that hold no face piece,
//   are the empty value. Places that hold no face piece get velocity 0, kNoValue, is_source 0, the empty side and
//   outside_solid 1. The entries of `filled` and `filled_from_solved` for blocks outside `inputs.blocks` are not
//   written. With `was_solved` null and room in `filled_from_solved`, the entry of each side that reaches a face of
//   `inputs.blocks` is {side, 0, kNoSolvedSource}, so no entry keeps an earlier try's value and a particle in a solved
//   cell that reads one fails (GridToParticles, kFaceCannotBeFilled).
// Processors: as SaveGridBeforeForces. On the GPU, steps 3 and 4 are one launch, in which each thread runs both for its
//   own side of its own face.
// Order of failures: by step, then in steps 3 and 4 by face place index, then side, `filled` before
//   `filled_from_solved`. The processor check (kRunOnCallFailed) comes before step 1. Step 1 checks, in this order: the
//   material mask, the range, the time of `after_pressure` (a before-forces output is kWrongStageOrder), the step try
//   of `grid_from_particles` (not 0), its material set against the mask, whether `after_pressure.filled_from_solved`
//   has room when `was_solved` is not null, whether `velocity_after_pressure` is `after_pressure.velocity`, whether
//   `was_solved` is `after_pressure.is_source` or `after_pressure.outside_solid`, then the grid version and block
//   count of every array the call reads or writes. The earlier check wins when two inputs are bad.
// Units: SI, as GridSnapshot. `velocity_after_pressure` is m/s.
// Example: a face on the plane x = 0.6 m of kind kNoValue, with every other X face of kind kFromParticles and solved
//   except the faces on the plane x = 0.7 m, which hold 1e30 and are not solved: `filled` fits all source faces, so
//   the 1e30 enters it, and `filled_from_solved` for the side holds the fit of the solved faces only, kind kFitted,
//   so the 1e30 changes it not at all.
// Requires: `velocity_after_pressure`, `was_solved` (when not null), the arrays of `inputs.solids`,
//   `inputs.grid_from_particles`, `after_pressure` and `transfer_buffers` are on the processor of `inputs.grid` and
//   bound to `inputs.grid` (the empty `after_pressure.filled_from_solved` of a snapshot built without one is on the CPU
//   whatever the processor);
//   `inputs.solids` is at the end pose; `velocity_after_pressure` and `was_solved` are not `after_pressure`'s arrays;
//   the caller does not change them during the call; the arrays of the border blocks of `inputs.grid` hold the values
//   of the whole grid when `inputs.grid` is a grid piece.
// Fails: kBadInput            material_is_counted is not one entry of 0 or 1 with at least one 1 (magnitude = the
//                             material index at fault; its length is not checked, because this stage has no try that
//                             gives the material count, and trailing 0 entries name the same set), `blocks` reaches
//                             past the grid's blocks, or `was_solved` is not null and `after_pressure` was built
//                             without filled_from_solved (magnitude -1), `velocity_after_pressure` is
//                             `after_pressure.velocity` (-2), or `was_solved` is `after_pressure.is_source` or
//                             `after_pressure.outside_solid` (-3)
//        kWrongStageOrder     after_pressure.time is not kAfterPressure, or grid_from_particles.step_try is 0
//        kWrongMaterialSet    grid_from_particles was written for another set than the mask
//        kWrongGridVersion    an input or output array is bound to another grid version or block count
//        kFaceCannotBeFilled  a side reaches a face that has no source face and no solid of that side, in `filled`
//                             (the lowest face place index, its axis). `filled_from_solved` never gives this.
//        kInternalFault       a face reaches more sides than kMaxSidesAtFace, or a fill reports a fault
//        kNotFinite           a filled value is not finite
//        kRunOnCallFailed     an array is on another processor than `inputs.grid`, `inputs.grid`'s processor cannot run
//                             (CheckCanRunOn), or a GPU launch or copy failed
//        kOutOfMemory         the GPU could not allocate the one-entry buffer that carries a failure back (the bytes
//                             asked are not given)
//        (mapped)             any other status of the GPU half: through ToBufferError and ToTransferFailure, as
//                             kRunOnCallFailed or kInternalFault
//        A failed call sets after_pressure.step_try to 0, so any later stage reports kWrongStageOrder. The arrays then
//        hold unspecified values: they are valid, with step_try, grid_version, material_set and time, only when the
//        call succeeds. On the GPU `transfer_buffers.status_record()` is written, whether the call succeeds or
//        fails; on the CPU `transfer_buffers` is not changed.
// Read: docs/method-paper/fluidity-method.typ <sec-transfer>
std::expected<void, TransferFailure> SaveGridAfterPressure(
    const SaveGridInputs& inputs,
    const grid::FaceValues<double>& velocity_after_pressure,
    const grid::FaceValues<std::uint8_t>* was_solved,
    GridSnapshot& after_pressure,
    TransferBuffers& transfer_buffers
);

}  // namespace fluidity::transfer
