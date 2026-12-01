// The sums that the particles give each cell, for one material set, and the stage that computes them.
//
// Purpose: declare the arrays that hold, for each cell, the mass and the volumes of the particles inside it, and the
//   stage that fills them on either processor.
//
// Idea: the pressure and the viscosity solves ask each cell for its mixture density and its sensed volume ratio. Both
//   come from sums over the particles of the set that lie in the cell: their mass, their rest volume, their current
//   volume, and their volume by ingredient. A cell with no particle of the set holds zero. One record exists per
//   material set, valid for one step try. The stage gives each cell to one writer, which adds the particles of the
//   cell in one fixed order (ApplyCellSumsAt, the one function both processors run), so the CPU and the GPU give the
//   same bits unless a value is NaN: every product and every sum is a single rounded operation, in the same order,
//   and both sides are compiled without contraction (fused multiply-add).
//
// Words:
//   counted material  a material whose entry in material_is_counted is 1; the set is the counted materials
//   ingredient  one of the substances a material is mixed from; a scene numbers all of them
//   range  the cell blocks whose cells this call writes
// Owns:    CellsFromParticles, CellsFromParticlesInputs, ComputeCellsFromParticles, and, from
//          transfer/cells_from_particles_steps.h, ComputeMixtureDensity and ComputeSensedVolumeRatio
// Uses:    CPU-only guard (base/cpu_only.h), CellValues, GridVersion (grid/grid_values.h, grid/grid_ids.h),
// CellBlockRange
//          (grid/grid_ids.h), StaggeredGrid (grid/staggered_grid.h), ParticlesTry (particles/particles_try.h), Buffer
//          (base/buffer.h), MaterialSetKey (transfer/material_set.h), TransferBuffers (transfer/transfer_buffers.h),
//          TransferFailure (transfer/transfer_error.h)
// Implementation uses: ToMaterialSetKey (transfer/material_set.h), CheckGridVersion (grid/grid_values.h),
//          BuildFieldsToRead (particles/particles_try.h), CheckGrouping, GroupingSettings
//          (particles/group_particles_by_block.h), the per-item steps (transfer/cells_from_particles_steps.h), the GPU
//          half (transfer/cells_from_particles_gpu.h, when GPU code is compiled in), ToTransferFailure
//          (transfer/failure_mapping.h)
// Used by: the pressure solve, the viscosity solve and the step
// Read:    docs/method-paper/fluidity-method.typ <sec-transfer>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstdint>
#include <expected>
#include <span>

#include "fluidity/base/buffer.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/particles/particles_try.h"
#include "fluidity/transfer/cells_from_particles_steps.h"
#include "fluidity/transfer/material_set.h"
#include "fluidity/transfer/transfer_buffers.h"
#include "fluidity/transfer/transfer_error.h"

namespace fluidity::transfer {

// Arrays per cell for one material set, valid for one step try. Built by BuildCellsFromParticles
// (transfer/transfer_arrays.h) with unspecified contents and step_try 0.
struct CellsFromParticles {
  grid::CellValues<double> mass;  // kg. Counted materials and their ingredients together.
  grid::CellValues<double> rest_volume;  // m3.
  grid::CellValues<double> current_volume;  // m3. Sum of volume_ratio * rest_volume.
  std::uint32_t ingredient_count = 0;  // Ingredients of the whole scene.
  // m3. Index: cell place index * ingredient_count + scene ingredient index. Zero for ingredients of materials outside
  // the set.
  Buffer<double> ingredient_volume;
  MaterialSetKey material_set{};
  grid::GridVersion grid_version{.value = 0};
  std::uint64_t step_try = 0;  // Which try of which step wrote this. Zero means not valid.
};

// What ComputeCellsFromParticles reads.
struct CellsFromParticlesInputs {
  const grid::StaggeredGrid& grid;
  // The cell blocks whose cells are written. Only the particles stored in these blocks are read: no border is loaded.
  grid::CellBlockRange blocks;
  // Grouped for `grid` (CheckGrouping with limit 0). Only counted materials are read.
  const particles::ParticlesTry& particles_try;
  // The set: one entry per material index of `particles_try`, each 0 or 1, at least one 1. The set that holds the
  // liquid leaves the gas markers out, so they never change the liquid's mixture density or sensed volume ratio.
  std::span<const std::uint8_t> material_is_counted;
  // One entry per material index: the scene ingredient index of that material's first ingredient. The material's
  // ingredients are the entries from there on, as many as its ingredient count.
  std::span<const std::uint32_t> first_ingredient_of_material;
  std::uint64_t step_try;  // Which try of which step this is. Not zero.
};

// Writes mass, rest_volume, current_volume and ingredient_volume of every cell place of `inputs.blocks`, from the
// particles of the counted materials that stand in those blocks (design 04, 3 and 5.8 rule 7).
//
// Method: Step 1 checks the inputs. Step 2 checks the values of the counted particles of the range
// (CheckParticleInput).
//   Step 3 gives each cell place of the range, in ascending cell place index, its amounts (ApplyCellSumsAt): the
//   counted materials in ascending material index, inside a material the particles of the cell in grouped order
//   (ascending id). A particle adds its mass, its rest volume and its current volume, volume_ratio * rest_volume, to
//   the cell's sums, and fraction * its current volume to each of its ingredients. The ingredients of a material are
//   the scene ingredient indexes from first_ingredient_of_material to that plus the material's ingredient count; a
//   material of one ingredient has fraction 1. A cell with no particle of the set holds zeros, whatever the cell is.
//   A particle adds to the cell that holds it, as FindCellAt says, and to no other.
// Order of failures: by step, then by lowest stable particle id. The check of the processor (kRunOnCallFailed) of the
//   buffers and the output arrays against the grid's, and that the processor can run, comes before step 1. Step 1
//   checks, in this order: the material mask, step_try, the range, the ingredient count and the list of first
//   ingredients, the material count against the buffers, the particle count against the buffers, the grid version
//   of every output array, the size of ingredient_volume, the arrays of each counted material (BuildFieldsToRead) with
//   its ingredients against ingredient_count, the grouping (CheckGrouping with limit 0). Step 2 reports the lowest id
//   of a counted particle of the range with a value that is not usable.
// Units: SI: kg and m3.
// Same bits: the CPU and the GPU give every field the same bits unless a value is NaN, since each cell is one thread's
//   plain products and sums in the one order above, both sides compiled without contraction.
// Example: a cell with two particles of one material with mass 2 kg and 3 kg, rest volume 1e-3 m3 each and volume
//   ratio 0.5: mass 5 kg, rest_volume 2e-3 m3, current_volume 1e-3 m3, ingredient_volume of its one ingredient 1e-3 m3.
// Requires: `inputs.grid`, the arrays of `cells_from_particles`, `transfer_buffers` and `particles_try` are on one
//   processor, the CPU or the GPU; the arrays of `cells_from_particles` are bound to `inputs.grid`; `particles_try`
//   was built on the same grid; the caller does not change the particles during the call.
// Fails: kBadInput            step_try is 0, `blocks` reaches past the grid's blocks, material_is_counted is not one
//                             entry of 0 or 1 for each material with at least one 1 (magnitude = the material index at
//                             fault or the length), the ingredient count is 0 or the list of first ingredients is not
//                             one entry for each material (magnitude = the count or the length), a counted material's
//                             ingredients do not fit below the ingredient count (magnitude = the material index),
//                             ingredient_volume holds fewer values than the grid's blocks need, the counted particles
//                             are more than transfer_buffers.max_particle_count() or the materials are more than
//                             transfer_buffers.material_count(), or a counted particle of the range has a position,
//                             velocity, fitted change or mass that is not usable (the lowest id, the value in
//                             magnitude, as CheckParticleInput)
//        kWrongGridVersion    an output array is bound to another grid version or block count
//        kParticlesNotGrouped the grouping is stale or a particle moved since it was grouped
//        kInternalFault       the grid or the particles module reported a fault no input causes, a counted particle
//                             does not stand in the cell that holds its position, or the id of a failing particle is
//                             at or above 2^56, which no failure key holds
//        kRunOnCallFailed     the arrays are not all on the processor of the grid, that processor cannot run, or a
//                             failure mapped from the grid or particles module or from a GPU call (a GPU call that
//                             fails leaves the outputs unspecified)
//        kOutOfMemory         the GPU could not hold the copies of the call's lists (magnitude 0)
//        A failed call sets cells_from_particles.step_try to 0, so a later stage that reads it fails. The arrays then
//        hold unspecified values: they are valid, with step_try, grid_version and material_set, only when the call
//        succeeds. `transfer_buffers` is a working area and holds unspecified values after any call.
// Read: docs/method-paper/fluidity-method.typ <sec-transfer>
std::expected<void, TransferFailure> ComputeCellsFromParticles(
    const CellsFromParticlesInputs& inputs,
    CellsFromParticles& cells_from_particles,
    TransferBuffers& transfer_buffers
);

}  // namespace fluidity::transfer
