// The stage that gives every particle of one material set the grid velocity at its position.
//
// Purpose: turn the two saved grid velocities of one material set into a GridAtParticle for each particle of the
//   counted materials: the grid velocity after pressure, the particle's own motion, the fitted and the exact velocity
//   change, and why the particle follows the grid only, if it does.
//
// Idea: after the solves, each particle reads the velocity of the faces near it, with the weights it gave them. It
//   reads them twice, in the snapshot before the forces and in the one after pressure, so everything the grid did in
//   between reaches the particle once. The particle's own motion is its velocity minus the grid velocity before the
//   forces; it is what the grid did not give it. One thread of work owns one particle, so the result does not depend on
//   how the particles are shared among threads or on how the grid is cut into ranges of cell blocks.
//
// Words:
//   counted material  a material whose entry in material_is_counted is 1; the set is the counted materials
//   range             the cell blocks whose particles this call writes
// Owns:    GridToParticlesInputs, GridToParticlesResult, GridToParticles
// Uses:    CPU-only guard (base/cpu_only.h), Buffer (base/buffer.h), CellBlockRange (grid/grid_ids.h), CellValues
//          (grid/grid_values.h), StaggeredGrid (grid/staggered_grid.h), ParticlesTry (particles/particles_try.h),
//          GridAtParticle, kGridOnlyReasonCount (transfer/grid_at_particle.h), GridFromParticles
//          (transfer/grid_from_particles.h), GridSnapshot (transfer/grid_snapshot.h), TransferBuffers
//          (transfer/transfer_buffers.h), TransferFailure (transfer/transfer_error.h)
// Implementation uses: the per-item steps (transfer/grid_to_particles_steps.h), which the CPU half
//          (transfer/grid_to_particles_cpu.cc) runs in a loop and the GPU half (transfer/grid_to_particles_gpu.h,
//          defined in transfer/grid_to_particles_gpu.cu) runs one thread for each item; ComputeGridAtParticle
//          (transfer/grid_at_particle.h), ToMaterialSetKey (transfer/material_set.h), CheckGridVersion
//          (grid/grid_values.h), BuildFieldsToRead (particles/particles_try.h), CheckGrouping, GroupingSettings
//          (particles/group_particles_by_block.h), ToGridSnapshotOnProcessor (transfer/transfer_arrays.h),
//          ToTransferFailure (transfer/failure_mapping.h)
// Used by: the step
// Read:    docs/method-paper/fluidity-method.typ <sec-grid-to-particles>, <proc-grid-to-particles>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <array>
#include <cstdint>
#include <expected>
#include <span>

#include "fluidity/base/buffer.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/particles/particles_try.h"
#include "fluidity/transfer/grid_at_particle.h"
#include "fluidity/transfer/grid_from_particles.h"
#include "fluidity/transfer/grid_snapshot.h"
#include "fluidity/transfer/transfer_buffers.h"
#include "fluidity/transfer/transfer_error.h"

namespace fluidity::transfer {

// What GridToParticles reads.
struct GridToParticlesInputs {
  const grid::StaggeredGrid& grid;
  // The cell blocks whose particles are written. The snapshots are read for every face a particle of these blocks
  // reaches, so a batch loads the border of its range into `grid`, the snapshots and `particles_try`.
  grid::CellBlockRange blocks;
  // Grouped for `grid` (CheckGrouping with limit 0). Only counted materials are read.
  const particles::ParticlesTry& particles_try;
  // The set: one entry per material index of `particles_try`, each 0 or 1, at least one 1. Both snapshots must be of
  // this set.
  std::span<const std::uint8_t> material_is_counted;
  const GridSnapshot& before_forces;  // Saved by SaveGridBeforeForces.
  const GridSnapshot& after_pressure;  // Saved by SaveGridAfterPressure, in the same try.
  // Written by ParticlesToGrid in the same try as both snapshots. Only sides_reaching is read: the plate sides that
  // reach each face, which say which entries of the snapshots a particle may read.
  const GridFromParticles& grid_from_particles;
  // One entry per cell: 1 when the cell was solved. A particle in such a cell reads, after pressure, the entries of
  // `after_pressure.filled_from_solved`. From the solve that wrote this set's faces; null when none did (as
  // was_solved in SaveGridAfterPressure).
  const grid::CellValues<std::uint8_t>* cell_was_solved;
};

// What a successful GridToParticles counts.
struct GridToParticlesResult {
  // The particles of the counted materials in `blocks`, by their grid_only_reason (index = the reason's number).
  std::array<std::uint64_t, kGridOnlyReasonCount> particle_count_by_reason;
};

// Writes one GridAtParticle for every particle of the counted materials that is grouped in `inputs.blocks`.
//
// Method: Step 1 checks the inputs. Steps 2 to 7 run ComputeGridAtParticle for each particle in its material's grouped
//   order: the nearby faces and their weights with no face left out, the value of each face in both snapshots (read
//   directly, or the value filled for the particle's plate side), the weighted means, the fit, the correction by the
//   mean offset, and the first reason that applies. The reason counts are integer sums. Uncounted materials are not
//   read and their buffers are not touched.
// Processors: the stage runs on the processor of `inputs.grid`, the CPU or the GPU, and gives the same records, the
//   same counts and the same failure on both. On the GPU, the check of the values of the particles (step 1, last
//   part) is one launch and steps 2 to 7 are another, with one thread for each counted particle of the range in
//   each; the stage writes `transfer_buffers.status_record()` (the smallest failure key and the integer reason
//   counts).
// Order of failures: by step, then by lowest stable particle id. The processor check (kRunOnCallFailed) comes before
//   step 1. Step 1 checks, in this order: the material mask, the range, the buffers (one for each material), the
//   time, step try and set of the two snapshots and of `grid_from_particles`, the room of `filled_from_solved` against
//   `cell_was_solved`, the grid version and block count of every array, the arrays of each counted material
//   (BuildFieldsToRead), the grouping (CheckGrouping with limit 0), and the values of the counted particles of `blocks`
//   (CheckParticleInput, lowest id first). The earlier check wins when two inputs are bad.
// Units: SI, as GridAtParticle.
// Example: one counted particle with velocity {1, 0, 0} m/s deep inside a size level, no plate, the same field
//   `{1, 0, 0}` in both snapshots: its entry holds grid_velocity_at_particle {1, 0, 0}, own_motion {0, 0, 0}, reason
//   kNone, and result.particle_count_by_reason[0] is 1.
// Requires: `inputs.grid`, both snapshots, `inputs.grid_from_particles`, `inputs.particles_try`, `grid_at_particles`
//   (each buffer that holds a record), `transfer_buffers` and `cell_was_solved` are on one processor, the processor of
//   `inputs.grid`; the arrays of the snapshots, `inputs.grid_from_particles.sides_reaching` and `cell_was_solved` are
//   bound to `inputs.grid`; `particles_try` was built on the same grid and is the one ParticlesToGrid read; the caller
//   does not change them during the call. In a piece, the piece holds `blocks` and the border blocks that the
//   particles' reach and the fills need.
// Fails: kBadInput            material_is_counted is not one entry of 0 or 1 for each material with at least one 1
//                             (magnitude = the material index at fault or the length), `blocks` reaches past the
//                             grid's blocks, `grid_at_particles` has fewer buffers than materials, a buffer of a
//                             counted material is shorter than the material's particle count (magnitude = the
//                             material index), `cell_was_solved` is not null and `after_pressure` was built without
//                             filled_from_solved, or a counted particle has a position, velocity, fitted change or
//                             mass that is not usable (the lowest id, the value in magnitude)
//        kWrongStageOrder     a snapshot has step_try 0, the two snapshots are of different tries, one has the
//                             wrong time, or `grid_from_particles` is of another try than the snapshots
//        kWrongMaterialSet    a snapshot or `grid_from_particles` was written for another set than the mask
//        kWrongGridVersion    an input array is bound to another grid version or block count
//        kParticlesNotGrouped the grouping is stale or a particle moved since it was grouped
//        kFaceCannotBeFilled  a particle in a solved cell reads a face whose solved-only entry is kNoSolvedSource (the
//                             lowest particle id, the face)
//        kInternalFault       a nearby face has none of its sides_reaching equal to the particle's side (a particle
//                             with no plate included: an empty entry never matches), or the grid or the particles
//                             module reported a fault no input causes, or the id of a failing particle is at or above
//                             2^56, which no failure key holds
//        kNotFinite           a result is not finite (the lowest particle id)
//        kRunOnCallFailed     an array is on another processor than `inputs.grid`, that processor cannot run
//                             (CheckCanRunOn), a GPU launch or copy failed, or a failure mapped from the grid or
//                             particles module
//        kOutOfMemory         the GPU could not allocate the ranges of the materials or the one-entry buffer that
//                             carries a failure back (the bytes asked are not given)
//        After a failure in step 1 nothing is written. After a later failure, the entries of the counted materials
//        in `blocks` hold unspecified values. On the GPU `transfer_buffers.status_record()` is written, whether the
//        call succeeds or fails; on the CPU `transfer_buffers` is not changed.
// Read: docs/method-paper/fluidity-method.typ <sec-grid-to-particles>, <proc-grid-to-particles>
std::expected<GridToParticlesResult, TransferFailure> GridToParticles(
    const GridToParticlesInputs& inputs,
    std::span<Buffer<GridAtParticle>> grid_at_particles,
    TransferBuffers& transfer_buffers
);

}  // namespace fluidity::transfer
