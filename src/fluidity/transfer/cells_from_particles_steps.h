// The per-item steps of ComputeCellsFromParticles and its two shared formulas: the same functions run in the CPU loops
// and in the GPU threads.
//
// Purpose: give each thread of the GPU half of ComputeCellsFromParticles one function for its item (a counted particle,
//   or a cell place), and give the CPU loops and a CPU test of every thread order the very same functions, so both
//   processors write the same arrays and find the same first failure.
//
// Idea: ComputeCellsFromParticles has two passes over items (design 04, 3 and 5.8 rule 7). Pass 1 checks the values of
//   each counted particle that is stored in a block of the range (CheckParticleInput). Pass 2 gives each cell place of
//   the range its amounts (ApplyCellSumsAt): a cell is one thread's own, and it adds up the particles of the counted
//   materials that stand in it, material by material in ascending material index and inside a material in grouped
//   order (ascending id). Each item writes only its own entries: a cell's three sums and its ingredient volumes. The
//   first failure is the smallest failure key: the pass in the top 8 bits and the stable particle id in the low 56
//   bits, so the smallest key is the failure of the earliest pass and, inside the pass, of the lowest id, whatever
//   order the threads run in. Counted particles of the range are numbered 0, 1, 2, ... over the counted materials in
//   ascending material index and, inside a material, in grouped order: item i is the particle that FindRangeParticle
//   names. A material's first number is material_offset[material], which is the same table of offsets the other stages
//   use. Example: a cell of two particles of one material with mass 2 kg and 3 kg, rest volume 1e-3 m3 each and volume
//   ratio 0.5 holds mass 5 kg, rest volume 2e-3 m3 and current volume 1e-3 m3.
//
// Words:
//   counted index  the number of a counted particle of the range among all of them, in the order above
//   range  the cell blocks whose cells this call writes
//   ingredient volume  the current volume of one ingredient in a cell: the sum, over the particles of the cell, of the
//                      particle's fraction of that ingredient times its current volume
// Owns:    kPassCellSums, ComputeMixtureDensity, ComputeSensedVolumeRatio, CellOutputs, CellsFromParticlesCall,
//          RangeParticles, FindRangeParticles, RangeParticle, FindRangeParticle, CheckRangeParticleAt,
//          ApplyCellSumsAt, ApplyCheckFailureIfKeyMatches, ApplyCellFailureIfKeyMatches
// Uses:    FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h), FindCellAt (grid/find_cell_at.h), GridTables
//          (grid/grid_tables.h), the id types and kCellPlacesPerBlock (grid/grid_ids.h), ParticleFields
//          (particles/particle_fields.h), CheckParticleInput (transfer/particle_input_check.h), FindParticlesInCell
//          (transfer/face_sums.h), kPassCheckInput, ToTransferFailureKey (transfer/particles_to_grid_steps.h),
//          TransferError, TransferFailure (transfer/transfer_error.h)
// Used by: the CPU half of ComputeCellsFromParticles (transfer/cells_from_particles_cpu.cc), its GPU half
//          (transfer/cells_from_particles_gpu.cu), the pressure and the viscosity solves, and the tests of the steps in
//          every thread order
// Read:    docs/method-paper/fluidity-method.typ <sec-transfer>

#pragma once

#include <cassert>
#include <cstdint>

#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/grid/find_cell_at.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/transfer/face_sums.h"
#include "fluidity/transfer/particle_input_check.h"
#include "fluidity/transfer/particles_to_grid_steps.h"
#include "fluidity/transfer/transfer_error.h"

namespace fluidity::transfer {

// The pass of the cell sums, as the key names it. Pass 1 is kPassCheckInput.
inline constexpr std::uint32_t kPassCellSums = 2;

// Gives the mixture density of a cell: mass / current_volume, or 0 for a cell with no volume, which is a cell with no
// particle of the set.
// Units: kg and m3 give kg/m3.
// Example: ComputeMixtureDensity(2.0, 2e-3) is 1000.
FLUIDITY_CPU_AND_GPU constexpr double ComputeMixtureDensity(double mass, double current_volume) noexcept {
  if (current_volume == 0.0) {
    return 0.0;
  }
  return mass / current_volume;
}

// Gives the sensed volume ratio of a cell: current_volume / rest_volume, or 0 for a cell with no rest volume, which is
// a cell with no particle of the set. No unit. Example: ComputeSensedVolumeRatio(0.5e-3, 1e-3) is 0.5.
FLUIDITY_CPU_AND_GPU constexpr double ComputeSensedVolumeRatio(double current_volume, double rest_volume) noexcept {
  if (rest_volume == 0.0) {
    return 0.0;
  }
  return current_volume / rest_volume;
}

// The pointers of the arrays one cell is written to. The first three are indexed by cell place index; ingredient_volume
// by cell place index * ingredient_count + scene ingredient index.
struct CellOutputs {
  double* mass;
  double* rest_volume;
  double* current_volume;
  double* ingredient_volume;
};

// Everything the per-item functions read and write, valid on the processor the functions run on.
struct CellsFromParticlesCall {
  grid::GridTables tables{};
  grid::CellBlockRange blocks{};  // The range: pass 2 writes the cells of these blocks; pass 1 checks their particles.
  // One entry for each material of the scene, indexed by material index. Each covers every cell block, and its
  // group_begin and cell_begin describe the grouping the call was checked for. An entry of a material that is not
  // counted is never read.
  const particles::ParticleFields* fields = nullptr;
  std::uint32_t counted_count = 0;  // The number of counted materials.
  // The material indexes of the counted materials, ascending: the order a cell is fed in.
  const std::uint32_t* counted_material_index = nullptr;
  // Indexed by material index: the counted index of the material's first particle of the range, that is, the range's
  // particles of the counted materials before it. A material that is not counted holds the offset of the next counted
  // one.
  const std::uint64_t* material_offset = nullptr;
  // Indexed by material index: the scene ingredient index of the material's first ingredient.
  const std::uint32_t* first_ingredient_of_material = nullptr;
  std::uint32_t ingredient_count = 0;  // Ingredients of the whole scene.
  std::uint64_t range_particle_count = 0;  // The particles of the counted materials that stand in a block of the range.
  CellOutputs outputs{};
};

// Where the particles of the range are in the arrays of one material.
struct RangeParticles {
  std::uint64_t begin;  // Index of the first particle of the range's first block.
  std::uint64_t end;  // One past the last particle of the range's last block. begin == end when the range has none.
};

// Finds the particles that stand in the blocks of `blocks` among the arrays of `fields`: the groups of those blocks are
// next to each other.
// Requires: `fields` covers `blocks` and its grouping is valid (asserted in debug builds).
FLUIDITY_CPU_AND_GPU inline RangeParticles
FindRangeParticles(const particles::ParticleFields& fields, grid::CellBlockRange blocks) noexcept {
  assert(blocks.first_block >= fields.cell_blocks.first_block);
  assert(blocks.first_block - fields.cell_blocks.first_block + blocks.block_count <= fields.cell_blocks.block_count);
  const std::uint32_t first_in_fields = blocks.first_block - fields.cell_blocks.first_block;
  return {
      .begin = fields.group_begin[first_in_fields],
      .end = fields.group_begin[first_in_fields + blocks.block_count],
  };
}

// A counted particle of the range found by its counted index.
struct RangeParticle {
  std::uint32_t material;  // The material index.
  std::uint64_t particle;  // The index in the arrays of fields[material].
};

// Finds the particle with counted index `counted_index` (below call.range_particle_count): the first counted material
// whose particles of the range end after it.
FLUIDITY_CPU_AND_GPU inline RangeParticle
FindRangeParticle(const CellsFromParticlesCall& call, std::uint64_t counted_index) noexcept {
  assert(counted_index < call.range_particle_count);
  std::uint32_t material = call.counted_material_index[0];
  RangeParticles range = FindRangeParticles(call.fields[material], call.blocks);
  for (std::uint32_t counted = 0; counted < call.counted_count; ++counted) {
    material = call.counted_material_index[counted];
    range = FindRangeParticles(call.fields[material], call.blocks);
    const std::uint64_t end_of_material = call.material_offset[material] + (range.end - range.begin);
    if (counted_index < end_of_material) {
      break;
    }
  }
  return {.material = material, .particle = range.begin + (counted_index - call.material_offset[material])};
}

// Pass 1 for one particle: checks the values of the counted particle `counted_index` of the range as CheckParticleInput
// does (position, velocity, fitted change and mass). A particle outside the range is never given here: the stage reads
// no border, so it reports none (design 04, 5.2 step 2, Ruling 21).
// Returns kBadInput with the particle's id and the offending value, or an empty failure (error kNone).
FLUIDITY_CPU_AND_GPU inline TransferFailure
CheckRangeParticleAt(const CellsFromParticlesCall& call, std::uint64_t counted_index) noexcept {
  const RangeParticle counted = FindRangeParticle(call, counted_index);
  TransferFailure failure;
  CheckParticleInput(call.fields[counted.material], counted.particle, counted.particle + 1, &failure);
  return failure;
}

// Pass 2 for one cell: writes the mass, the rest volume, the current volume and the volume of every ingredient of the
// cell place `cell_in_range` of the range (0 is the first cell place of the first block of call.blocks).
//
// Method: the three sums and the ingredient volumes start at 0. The counted materials are visited in ascending material
//   index, and inside a material the particles of this cell in grouped order. For a particle p of material m: the mass
//   is added to the mass; the rest volume to the rest volume; the particle's current volume is
//   volume_ratio * rest_volume, added to the current volume; and for each ingredient k of the material, the amount
//   fraction * current volume (fraction 1 for a material of one ingredient, whose fractions are null) is added to
//   ingredient_volume[cell * ingredient_count + first_ingredient_of_material[m] + k]. Each product is its own rounded
//   operation and each sum one rounded addition, in this order, so a reference written particle by particle, and the
//   other processor, agree to the bit. The columns of ingredients of materials outside the set stay 0. A place that
//   holds no particle of the set, an inactive place included, gets zeros.
// Units: kg, m3 and m3.
// Requires: the grouping of `call.fields` is valid; the columns first_ingredient_of_material[m] .. + the ingredient
//   count of m lie below call.ingredient_count for every counted material (the CPU half checks it).
// Returns the failure of the cell, or an empty failure (error kNone): kInternalFault, with the id of the lowest
// particle whose position does not lie in this cell (the grouping check passed, so no input does that; a position
// outside the grid is one such). On a failure the entries of the cell hold unspecified values.
FLUIDITY_CPU_AND_GPU inline TransferFailure
ApplyCellSumsAt(const CellsFromParticlesCall& call, std::uint64_t cell_in_range) noexcept {
  const std::uint64_t place =
      (std::uint64_t{call.blocks.first_block} * static_cast<std::uint64_t>(grid::kCellPlacesPerBlock)) + cell_in_range;
  const grid::CellPlaceIndex cell = {.value = static_cast<std::uint32_t>(place)};
  double* const ingredient_volume = call.outputs.ingredient_volume + (place * call.ingredient_count);
  for (std::uint32_t ingredient = 0; ingredient < call.ingredient_count; ++ingredient) {
    ingredient_volume[ingredient] = 0.0;
  }
  double mass = 0.0;
  double rest_volume = 0.0;
  double current_volume = 0.0;
  TransferFailure failure;
  for (std::uint32_t counted = 0; counted < call.counted_count; ++counted) {
    const std::uint32_t material = call.counted_material_index[counted];
    const particles::ParticleFields& fields = call.fields[material];
    const ParticleRange cell_particles = FindParticlesInCell(fields, cell);
    for (std::uint64_t particle = cell_particles.begin; particle < cell_particles.end; ++particle) {
      const grid::CellPlaceIndex found_cell = grid::FindCellAt(call.tables, fields.position[particle]);
      if (found_cell.value != cell.value) {
        if (failure.error == TransferError::kNone || fields.id[particle] < failure.particle_id) {
          failure = {.error = TransferError::kInternalFault, .particle_id = fields.id[particle]};
        }
        continue;
      }
      const double particle_current_volume = fields.volume_ratio[particle] * fields.rest_volume[particle];
      mass += fields.mass[particle];
      rest_volume += fields.rest_volume[particle];
      current_volume += particle_current_volume;
      double* const material_volume = ingredient_volume + call.first_ingredient_of_material[material];
      for (std::uint32_t ingredient = 0; ingredient < fields.ingredient_count; ++ingredient) {
        const double fraction = fields.ingredient_fractions == nullptr
            ? 1.0
            : fields.ingredient_fractions[(particle * fields.ingredient_count) + ingredient];
        const double ingredient_amount = fraction * particle_current_volume;
        material_volume[ingredient] += ingredient_amount;
      }
    }
  }
  call.outputs.mass[place] = mass;
  call.outputs.rest_volume[place] = rest_volume;
  call.outputs.current_volume[place] = current_volume;
  return failure;
}

// The write launch of a failed pass 1 for one particle: the failure of the counted particle `counted_index` when its
// key is `failure_key`, else an empty failure (error kNone).
FLUIDITY_CPU_AND_GPU inline TransferFailure ApplyCheckFailureIfKeyMatches(
    const CellsFromParticlesCall& call,
    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters): an item index and a failure key, in the order of the call.
    std::uint64_t counted_index,
    std::uint64_t failure_key
) noexcept {
  const TransferFailure failure = CheckRangeParticleAt(call, counted_index);
  if (failure.error != TransferError::kNone
      && ToTransferFailureKey(kPassCheckInput, failure.particle_id) == failure_key) {
    return failure;
  }
  return TransferFailure{};
}

// The write launch of a failed pass 2 for one cell: the failure of the cell place `cell_in_range` when its key is
// `failure_key`, else an empty failure (error kNone). It runs ApplyCellSumsAt again, so a cell that does not fail
// writes the same values again.
FLUIDITY_CPU_AND_GPU inline TransferFailure ApplyCellFailureIfKeyMatches(
    const CellsFromParticlesCall& call,
    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters): an item index and a failure key, in the order of the call.
    std::uint64_t cell_in_range,
    std::uint64_t failure_key
) noexcept {
  const TransferFailure failure = ApplyCellSumsAt(call, cell_in_range);
  if (failure.error != TransferError::kNone
      && ToTransferFailureKey(kPassCellSums, failure.particle_id) == failure_key) {
    return failure;
  }
  return TransferFailure{};
}

}  // namespace fluidity::transfer
