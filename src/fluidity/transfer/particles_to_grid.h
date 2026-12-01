// The stage that moves particle mass, momentum and internal force onto the faces of the grid, for one material set.
//
// Purpose: turn the particles of one material set into the face arrays of GridFromParticles: for each face the mass,
//   the momentum, the force, the weight sum, the velocity and how the velocity came about, and the plate sides of the
//   particles that reach it.
//
// Idea: every counted particle gives each face on its own side of a plate a share of its mass and momentum; the shares
//   of one particle add up to its whole mass and momentum. The stage first checks its inputs, then finds for each
//   particle the sums its weights need, then lets each face add up what reaches it in one fixed order (ComputeFaceSums,
//   the one formula both processors run), and last decides from the weight sum whether a face has a velocity. One
//   writer owns each face, so the result does not depend on how the faces are shared among threads or on how the grid
//   is cut into ranges of cell blocks.
//
// Words:
//   counted material  a material whose entry in material_is_counted is 1; the set is the counted materials
//   weight sum  the sum of the normalised weights a face received; at or below the minimum, a face has too few
//               particles
//   range  the cell blocks whose faces this call writes
// Owns:    ParticlesToGridInputs, ParticlesToGridResult, ParticlesToGrid
// Uses:    CPU-only guard (base/cpu_only.h), Mat3 (base/mat3.h), CellBlockRange (grid/grid_ids.h), StaggeredGrid
//          (grid/staggered_grid.h), ParticlesTry (particles/particles_try.h), GridFromParticles
//          (transfer/grid_from_particles.h), SolidsAtFaces (transfer/solids_at_faces.h), TransferBuffers
//          (transfer/transfer_buffers.h), TransferSettings (transfer/transfer_settings.h), TransferFailure
//          (transfer/transfer_error.h)
// Implementation uses: ToMaterialSetKey (transfer/material_set.h), CheckGridVersion (grid/grid_values.h),
//          BuildFieldsToRead (particles/particles_try.h), CheckGrouping, GroupingSettings
//          (particles/group_particles_by_block.h), the per-item steps (transfer/particles_to_grid_steps.h: the
//          check of the values, ComputeParticleSums, ComputeFaceSums), the GPU half
//          (transfer/particles_to_grid_gpu.h, when GPU code is compiled in), ToTransferFailure
//          (transfer/failure_mapping.h)
// Used by: the step, and the stages that save and read the grid values
// Read:    docs/method-paper/fluidity-method.typ <sec-transfer>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstdint>
#include <expected>
#include <span>

#include "fluidity/base/mat3.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/particles/particles_try.h"
#include "fluidity/transfer/grid_from_particles.h"
#include "fluidity/transfer/solids_at_faces.h"
#include "fluidity/transfer/transfer_buffers.h"
#include "fluidity/transfer/transfer_error.h"
#include "fluidity/transfer/transfer_settings.h"

namespace fluidity::transfer {

// What ParticlesToGrid reads.
struct ParticlesToGridInputs {
  const grid::StaggeredGrid& grid;
  // The cell blocks whose faces are written. The particles of every block of `grid` are read, so a batch loads the
  // border of its range into `grid` and `particles_try`.
  grid::CellBlockRange blocks;
  // Grouped for `grid` (CheckGrouping with limit 0). Only counted materials are read.
  const particles::ParticlesTry& particles_try;
  // The set: one entry per material index of `particles_try`, each 0 or 1, at least one 1.
  std::span<const std::uint8_t> material_is_counted;
  const SolidsAtFaces& solids_at_start;  // Sides and outside_solid at the start of the step.
  // Pa, one matrix per particle in grouped order. One entry per material index, or empty when no material has one; a
  // null entry is a material with no internal force.
  std::span<const Mat3* const> internal_force_per_area;
  std::uint64_t step_try;  // Which try of which step this is. Not zero.
};

// What a successful ParticlesToGrid counts.
struct ParticlesToGridResult {
  std::uint64_t face_count_from_particles;  // Faces of the range whose value_kind is kFromParticles.
  std::uint64_t face_count_too_few_particles;  // Faces of the range whose value_kind is kTooFewParticles.
};

// Writes mass, momentum, force, weight_sum, velocity, value_kind and sides_reaching of every face piece of
// `inputs.blocks`, from the particles of the counted materials (design 04, 5.2).
//
// Method: Step 1 checks the inputs. Step 2 computes, for each counted particle and each axis, the sums of its
//   same-side weights (ComputeParticleSums) into `transfer_buffers`. Step 3 gives each face of the range, in ascending
//   face place index and skipping places that hold no face piece, its sums (ComputeFaceSums): one running sum for each
//   cell block that holds a reaching particle, fed material by material in ascending material index among the counted
//   materials, inside a material in cell place and then grouped order; the block sums are added in increasing block
//   index, starting at zero. Step 4 decides the face's kind from its weight sum: 0 is kNoValue, at or below
//   settings.min_weight_sum_at_face is kTooFewParticles with velocity 0, else kFromParticles with
//   velocity = momentum / mass. A particle adds its mass to a face once, through the weights of the faces on its side:
//   the weights of one particle sum to 1 on each axis. The result counts are integer sums.
// Order of failures: by step, then by lowest stable particle id (steps 1 and 2) or lowest face place index (step 3).
//   The check of the processor (kRunOnCallFailed) of the buffers, the solids and the output arrays against the grid's,
//   and that the processor can run, comes before step 1. The check of the processor of each counted material's
//   particle arrays is inside step 1, after BuildFieldsToRead. On both processors the values of the counted particles
//   are checked after the grouping, as the first part of the passes. Step 1 then checks, in this order: the material
//   mask, the settings (min_weight_sum_at_face), step_try, the range, the force list, the material count against the
//   buffers, the particle count against the buffers, the grid version of every input array, the arrays of each
//   counted material (BuildFieldsToRead), the grouping (CheckGrouping with limit 0), and the values of the counted
//   particles (CheckParticleInput, whose lowest failing id over all counted materials is reported). The earlier check
//   wins when two inputs are bad.
// Units: SI, as GridFromParticles.
// Example: one counted particle of mass 2 kg and velocity {3, 0, 0} m/s deep inside a size level, no plate: the X faces
//   it reaches hold masses that add up to 2 kg and momenta that add up to 6 kg m/s, each face's velocity is a weighted
//   mean of 3 m/s, and result.face_count_from_particles counts the faces with a weight sum above the minimum.
// Requires: `inputs.grid`, `grid_from_particles`, the arrays of `inputs.solids_at_start`, `transfer_buffers` and
//   `particles_try` are on one processor, the CPU or the GPU; on the GPU every pointer of `internal_force_per_area`
//   is GPU memory (the list itself is CPU memory); `grid_from_particles` and the arrays of `inputs.solids_at_start`
//   are bound to `inputs.grid`; `particles_try` was built on the same grid; the caller does not change the particles
//   during the call. In a piece, the piece holds `blocks`, its touching border and
//   the touching border of those: then the sums of a particle of `blocks` or of that first touching layer equal the
//   whole grid's.
// Fails: kBadInput            min_weight_sum_at_face is not finite or is negative (magnitude = it), step_try is 0,
//                             `blocks` reaches past the grid's blocks, material_is_counted is not one entry of 0 or 1
//                             for each material with at least one 1 (magnitude = the material index at fault or the
//                             length), internal_force_per_area is neither empty nor one entry for each material, the
//                             counted particles are more than transfer_buffers.max_particle_count() or the materials
//                             are more than transfer_buffers.material_count(), or a counted particle has a position,
//                             velocity, fitted change or mass that is not usable (the lowest id, the value in
//                             magnitude, as CheckParticleInput)
//        kWrongGridVersion    an input array is bound to another grid version or block count
//        kParticlesNotGrouped the grouping is stale or a particle moved since it was grouped
//        kNoFaceOnSameSide    a counted particle of a block of `blocks` has no same-side face on an axis (the lowest
//                             id, the axis). A loaded particle of a border block is not reported: a particle of the
//                             first touching layer has the whole grid's sums, so the call that owns its block
//                             reports it; a particle further out may have wrong sums and no face of `blocks`
//                             reads them
//        kTooManySidesAtFace  more than kMaxSidesAtFace sides reach one face (the particle that brought the third
//                             side, the lowest such face place index, its axis)
//        kInternalFault       the grid or the particles module reported a fault no input causes, or the id of a
//                             failing particle or a failing face place index is at or above 2^56, which no failure
//                             key holds
//        kRunOnCallFailed     the arrays are not all on the processor of the grid, that processor cannot run, or a
//                             failure mapped from the grid or particles module or from a GPU call (a GPU call that
//                             fails leaves the outputs unspecified)
//        kOutOfMemory         the GPU could not hold the copies of the call's lists (magnitude 0)
//        A failed call sets grid_from_particles.step_try to 0, so any later stage reports kWrongStageOrder. The face
//        arrays then hold unspecified values: they are valid, with step_try, grid_version and material_set, only
//        when the call succeeds. `transfer_buffers` is a working area and holds unspecified values after any call.
// Read: docs/method-paper/fluidity-method.typ <sec-transfer>
std::expected<ParticlesToGridResult, TransferFailure> ParticlesToGrid(
    const ParticlesToGridInputs& inputs,
    const TransferSettings& settings,
    GridFromParticles& grid_from_particles,
    TransferBuffers& transfer_buffers
);

}  // namespace fluidity::transfer
