// The sums that the particles give one face, added in the fixed order, for both processors.
//
// Purpose: give the particle-to-grid stage one shared formula that turns the particles near a face into the face's
//   mass, momentum, force and weight sum, the velocity found from them, how that velocity came about and the plate
//   sides of the particles that reach the face.
//
// Idea: a face owns its sum. It names the cells near it, walks their particles in one fixed order, and adds each
//   same-side particle's contribution. The order is the contract: one running double sum for each cell block that holds
//   a reaching particle, started at zero and fed material by material (ascending material index among the counted
//   materials), inside a material in cell place and then grouped order; the block sums are then added in increasing
//   block index, starting at zero. The same code runs on the CPU and in a GPU function, so one order gives one set of
//   bits. A contribution is (mass * weight) * velocity term, grouped left to right, so that a reference written
//   particle by particle can agree to the bit.
//
// Words:
//   contribution  what one particle adds to one face: four numbers, FaceContribution
//   particle block  the cell block that holds the cell of a particle that reaches the face
//   velocity term  the particle's velocity along the face's axis plus, for a particle that carries a fitted
//                  velocity change, the dot of that matrix row for the axis with the offset from the mean
//   same side  the face is outside every solid and carries the particle's plate side
// Owns:    FaceContribution, ComputeFaceContribution, FaceSums, FaceSumsInputs, ComputeFaceSums; and, for this
//          header's own functions only, ComputeAlongAxis, ComputeMatrixRowDot, ParticleRange, FindParticlesInCell,
//          FacePartials, EntryRange, ApplyCellToFace, ApplyContribution, ApplySideReaching, ComputeIsSameSide,
//          ComputeParticleContribution, ApplyBlockToFace
// Uses:    FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h), Axis (base/axis.h), Mat3 (base/mat3.h), Vec3 (base/vec3.h),
//          PlateSide (contact/solid_shapes.h), CellsNearFace, FindCellsNearFace (grid/face_search.h), FaceWeight,
//          NearbyFaceSums, ComputeFaceWeight (grid/nearby_face_weights.h), GridTables, ToAxis, ToCellBlockIndex
//          (grid/), the id types (grid/grid_ids.h), ParticleFields, kCarriesFittedChange (particles/particle_fields.h),
//          FaceValueKind, SidesAtFace, kMaxSidesAtFace (transfer/), SolidsAtFacesOnProcessor
//          (transfer/on_processor_views.h), TransferError, TransferFailure (transfer/transfer_error.h)
// Used by: the particle-to-grid stage on both processors
// Read:    docs/method-paper/fluidity-method.typ <sec-transfer>

#pragma once

#include <cassert>
#include <cstdint>

#include "fluidity/base/axis.h"
#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/base/mat3.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/face_search.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/nearby_face_weights.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/transfer/face_value_types.h"
#include "fluidity/transfer/on_processor_views.h"
#include "fluidity/transfer/transfer_error.h"
#include "fluidity/transfer/transfer_settings.h"

namespace fluidity::transfer {

// What one particle adds to one face. A value for a particle that is not same side is never made: such a particle adds
// nothing.
struct FaceContribution {
  double mass;  // kg. mass * weight.
  double momentum;  // kg m/s. (mass * weight) * velocity term.
  double force;  // N. 0 without an internal force matrix.
  double weight;  // No unit. The particle's normalised weight at the face.
};

// For this header's own functions only: the value of `vector` along `axis`.
FLUIDITY_CPU_AND_GPU constexpr double ComputeAlongAxis(Vec3 vector, Axis axis) noexcept {
  switch (axis) {
    case Axis::kX:
      return vector.x;
    case Axis::kY:
      return vector.y;
    case Axis::kZ:
      break;
  }
  return vector.z;
}

// For this header's own functions only: the dot of the matrix row of `axis` with `vector`, the operations of
// Mat3 * Vec3 for that matrix row.
FLUIDITY_CPU_AND_GPU constexpr double ComputeMatrixRowDot(Mat3 matrix, Axis axis, Vec3 vector) noexcept {
  switch (axis) {
    case Axis::kX:
      return matrix.xx * vector.x + matrix.xy * vector.y + matrix.xz * vector.z;
    case Axis::kY:
      return matrix.yx * vector.x + matrix.yy * vector.y + matrix.yz * vector.z;
    case Axis::kZ:
      break;
  }
  return matrix.zx * vector.x + matrix.zy * vector.y + matrix.zz * vector.z;
}

// Computes what one same-side particle adds to one face.
//
// Method: with n the face weight, the mass is mass * n; the velocity term is the value of `velocity` along `axis`,
//   plus, only when `fitted_velocity_change` is not null, the dot of its matrix row for `axis` with the weight's
//   offset from the mean; the momentum is the mass term times the velocity term, so (mass * n) * velocity term, left
//   to right.
//   The force is -(rest_volume * dot of the matrix row of `internal_force_per_area` for `axis` with the weight
//   change), and 0 when that matrix is null. Each product is its own rounded operation.
// Units: mass in kg, velocity in m/s, the fitted change in 1/s, the force matrix in Pa, rest_volume in m3, the weight
//   offsets in m and the weight change in 1/m.
// Example: weight 0.5, mass 2 kg, velocity {3, 0, 0} m/s on X, no matrices: mass 1 kg, momentum 3 kg m/s, force 0,
//   weight 0.5. With rest volume 2e-3 m3, matrix row X of the force matrix {1, 2, 3} Pa and weight change
//   {4, 5, 6} 1/m: force -2e-3 x (4 + 10 + 18) = -0.064 N.
// Requires: `face_weight` is the face form of grid::ComputeFaceWeight for the particle; a non-null matrix points at one
//   Mat3.
//
// clang-tidy: the two matrix pointers are two optional terms of one particle; the swappable-parameters check flags
// them.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline FaceContribution ComputeFaceContribution(
    const grid::FaceWeight& face_weight,
    Axis axis,
    double mass,
    Vec3 velocity,
    const Mat3* fitted_velocity_change,
    const Mat3* internal_force_per_area,
    double rest_volume
) noexcept {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  const double weighted_mass = mass * face_weight.weight;
  double velocity_term = ComputeAlongAxis(velocity, axis);
  if (fitted_velocity_change != nullptr) {
    const double fitted_term = ComputeMatrixRowDot(*fitted_velocity_change, axis, face_weight.offset_from_mean);
    velocity_term = velocity_term + fitted_term;
  }
  const double momentum_contribution = weighted_mass * velocity_term;
  double force_contribution = 0.0;
  if (internal_force_per_area != nullptr) {
    const double force_dot = ComputeMatrixRowDot(*internal_force_per_area, axis, face_weight.weight_change);
    const double volume_force = rest_volume * force_dot;
    force_contribution = -volume_force;
  }
  return {
      .mass = weighted_mass,
      .momentum = momentum_contribution,
      .force = force_contribution,
      .weight = face_weight.weight,
  };
}

// The sums of one face, and what they give.
struct FaceSums {
  double mass = 0;  // kg. Sum of the contributions' masses.
  double momentum = 0;  // kg m/s, along the face's axis.
  double force = 0;  // N, along the face's axis.
  double weight_sum = 0;  // No unit. Sum of the normalised weights.
  double velocity = 0;  // m/s. momentum / mass when kind is kFromParticles, else 0.
  FaceValueKind kind = FaceValueKind::kNoValue;
  SidesAtFace sides_reaching{};  // The plate sides of every particle that reaches the face, same side or not.
};

// What ComputeFaceSums reads. Every pointer is valid on the processor the call runs on.
struct FaceSumsInputs {
  // One entry per material of the scene, indexed by material index. Each covers every cell block the face's cells lie
  // in, and its group_begin and cell_begin describe the grouping the particle sums were made for.
  const particles::ParticleFields* fields;
  std::uint32_t counted_count;  // The number of counted materials.
  // The material indices of the counted materials, ascending: the order in which a block's partial is fed.
  const std::uint32_t* counted_material_index;
  // Three per particle: particle i of material m, axis a is at (material_offset[m] + i) * 3 + a. i is the particle's
  // index in the arrays of `fields[m]`.
  const grid::NearbyFaceSums* particle_sums;
  const std::uint64_t* material_offset;  // Indexed by material index.
  SolidsAtFacesOnProcessor solids;  // outside_solid is not null; a null side reads as no plate.
  // Indexed by material index: the Mat3 array of one material's particles (Pa), or null for a material that carries
  // none. The array itself may be null when no material carries one.
  const Mat3* const* internal_force_per_area;
  double min_weight_sum_at_face;  // No unit. A weight sum at or below it is too few particles.
};

// For this header's own functions only: where the particles of one cell are in the arrays of one material.
struct ParticleRange {
  std::uint64_t begin;  // Index of the first particle.
  std::uint64_t end;  // One past the last. begin == end for an empty cell.
};

// For this header's own functions only: finds the particles of the cell at `cell` among the arrays of `fields`.
//
// Method: the cell place within its block picks cell_begin, which counts from the block's group_begin; the range ends
//   where the next place of the block begins, or at the end of the block's group for the last place.
// Requires: `fields` covers the cell's block (asserted in debug builds); with an uncovered block in a release build the
//   range is empty.
FLUIDITY_CPU_AND_GPU inline ParticleRange
FindParticlesInCell(const particles::ParticleFields& fields, grid::CellPlaceIndex cell) noexcept {
  const std::uint32_t block = grid::ToCellBlockIndex(cell).value;
  const bool is_block_covered = block >= fields.cell_blocks.first_block
      && block - fields.cell_blocks.first_block < fields.cell_blocks.block_count;
  assert(is_block_covered);
  if (!is_block_covered) {
    return {.begin = 0, .end = 0};
  }
  const std::uint32_t block_in_fields = block - fields.cell_blocks.first_block;
  const auto places_per_block = static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  const std::uint32_t place_in_block = cell.value % places_per_block;
  const std::uint64_t group_start = fields.group_begin[block_in_fields];
  const std::uint32_t place_in_fields = block_in_fields * places_per_block + place_in_block;
  const std::uint64_t cell_start = group_start + fields.cell_begin[place_in_fields];
  const bool is_last_place = place_in_block + 1 == places_per_block;
  const std::uint64_t cell_end =
      is_last_place ? fields.group_begin[block_in_fields + 1] : group_start + fields.cell_begin[place_in_fields + 1];
  return {.begin = cell_start, .end = cell_end};
}

// For this header's own functions only: four running sums, one block's partial or the face's totals.
struct FacePartials {
  double mass = 0.0;
  double momentum = 0.0;
  double force = 0.0;
  double weight = 0.0;
};

// For this header's own functions only: adds one contribution to `partials`, each sum as one rounded addition.
FLUIDITY_CPU_AND_GPU inline void
ApplyContribution(FacePartials& partials, const FaceContribution& contribution) noexcept {
  partials.mass += contribution.mass;
  partials.momentum += contribution.momentum;
  partials.force += contribution.force;
  partials.weight += contribution.weight;
}

// For this header's own functions only: adds `particle_side` to `sides_reaching` unless it is there. Returns false,
// and changes nothing, when it is new and the list already holds kMaxSidesAtFace sides.
FLUIDITY_CPU_AND_GPU inline bool
ApplySideReaching(SidesAtFace& sides_reaching, contact::PlateSide particle_side) noexcept {
  const int side_count = static_cast<int>(sides_reaching.count);
  for (int side_entry = 0; side_entry < side_count; ++side_entry) {
    if (sides_reaching.side[side_entry] == particle_side) {
      return true;
    }
  }
  if (side_count >= kMaxSidesAtFace) {
    return false;
  }
  sides_reaching.side[side_count] = particle_side;
  ++sides_reaching.count;
  return true;
}

// For this header's own functions only: true when the face is outside every solid and carries `particle_side`. A null
// side array reads as no plate.
FLUIDITY_CPU_AND_GPU inline bool ComputeIsSameSide(
    const SolidsAtFacesOnProcessor& solids,
    grid::FacePlaceIndex face,
    contact::PlateSide particle_side
) noexcept {
  assert(solids.outside_solid != nullptr);
  const bool is_outside_solid = solids.outside_solid[face.value] != 0;
  const contact::PlateSide face_side = solids.side == nullptr ? contact::PlateSide{} : solids.side[face.value];
  return is_outside_solid && face_side == particle_side;
}

// For this header's own functions only: what one particle of `material` adds to the face, given its weight there.
// `force_matrices` is the material's internal force array or null.
FLUIDITY_CPU_AND_GPU inline FaceContribution ComputeParticleContribution(
    const particles::ParticleFields& fields,
    const Mat3* force_matrices,
    const grid::FaceWeight& face_weight,
    Axis axis,
    std::uint64_t particle
) noexcept {
  const bool is_fitted_change_carried = fields.fitted_velocity_change != nullptr && fields.flags != nullptr
      && (fields.flags[particle] & particles::kCarriesFittedChange) != 0;
  const Mat3* const fitted_velocity_change =
      is_fitted_change_carried ? &fields.fitted_velocity_change[particle] : nullptr;
  const Mat3* const internal_force_per_area = force_matrices == nullptr ? nullptr : &force_matrices[particle];
  const double rest_volume = fields.rest_volume == nullptr ? 0.0 : fields.rest_volume[particle];
  return ComputeFaceContribution(
      face_weight,
      axis,
      fields.mass[particle],
      fields.velocity.for_next_step[particle],
      fitted_velocity_change,
      internal_force_per_area,
      rest_volume
  );
}

// For this header's own functions only: the entries of a CellsNearFace list that lie in one particle block.
struct EntryRange {
  int first;  // Index of the first entry.
  int end;  // One past the last entry.
};

// For this header's own functions only: the particles of one material in one cell. Walks them in grouped order, adds
// each same-side particle's contribution to `block_partials` and records every reaching particle's side. Returns false
// with *failure filled when a third side reaches the face. `force_matrices` is the material's internal force array or
// null.
FLUIDITY_CPU_AND_GPU inline bool ApplyCellToFace(
    const grid::GridTables& tables,
    grid::FacePlaceIndex face,
    const FaceSumsInputs& inputs,
    std::uint32_t material,
    grid::CellPlaceIndex cell,
    const Mat3* force_matrices,
    SidesAtFace& sides_reaching,
    FacePartials& block_partials,
    TransferFailure* failure
) noexcept {
  const Axis axis = grid::ToAxis(face);
  const auto axis_number = static_cast<std::uint64_t>(axis);
  const particles::ParticleFields& fields = inputs.fields[material];
  const ParticleRange cell_particles = FindParticlesInCell(fields, cell);
  for (std::uint64_t particle = cell_particles.begin; particle < cell_particles.end; ++particle) {
    const std::uint64_t sums_index = (inputs.material_offset[material] + particle) * 3 + axis_number;
    const grid::FaceWeight face_weight =
        grid::ComputeFaceWeight(tables, face, fields.position[particle], cell, inputs.particle_sums[sums_index]);
    if (!(face_weight.weight > 0.0)) {
      continue;
    }
    const contact::PlateSide particle_side =
        fields.plate_side == nullptr ? contact::PlateSide{} : fields.plate_side[particle];
    if (!ApplySideReaching(sides_reaching, particle_side)) {
      failure->error = TransferError::kTooManySidesAtFace;
      failure->particle_id = fields.id == nullptr ? 0 : fields.id[particle];
      failure->face = face;
      failure->axis = axis;
      failure->magnitude = 0;
      return false;
    }
    if (ComputeIsSameSide(inputs.solids, face, particle_side)) {
      const FaceContribution contribution =
          ComputeParticleContribution(fields, force_matrices, face_weight, axis, particle);
      ApplyContribution(block_partials, contribution);
    }
  }
  return true;
}

// For this header's own functions only: the partials of one particle block. `block_entries` are the entries of
// `cells_near_face` that lie in the block. Walks the counted materials in order and, in each, the block's cells in
// ascending order (the order of the file header). Returns false with *failure filled when a third side reaches the
// face.
FLUIDITY_CPU_AND_GPU inline bool ApplyBlockToFace(
    const grid::GridTables& tables,
    grid::FacePlaceIndex face,
    const FaceSumsInputs& inputs,
    const grid::CellsNearFace& cells_near_face,
    EntryRange block_entries,
    SidesAtFace& sides_reaching,
    FacePartials& block_partials,
    TransferFailure* failure
) noexcept {
  for (std::uint32_t counted = 0; counted < inputs.counted_count; ++counted) {
    const std::uint32_t material = inputs.counted_material_index[counted];
    const Mat3* const force_matrices =
        inputs.internal_force_per_area == nullptr ? nullptr : inputs.internal_force_per_area[material];
    for (int cell_entry = block_entries.first; cell_entry < block_entries.end; ++cell_entry) {
      const bool is_cell_added = ApplyCellToFace(
          tables,
          face,
          inputs,
          material,
          cells_near_face.cells[cell_entry],
          force_matrices,
          sides_reaching,
          block_partials,
          failure
      );
      if (!is_cell_added) {
        return false;
      }
    }
  }
  return true;
}

// Computes the sums of one face (steps 3 and 4 of ParticlesToGrid), in the order of the file header.
//
// Method: 1. FindCellsNearFace names the cells whose particles can reach the face, in ascending cell place index, so
//   the cells of one block are consecutive. 2. For each block in that order: one partial each of mass, momentum, force
//   and weight, started at zero; for each counted material in ascending order, for each of the block's cells in
//   ascending order, for each particle of the cell in grouped order: the particle's weight is ComputeFaceWeight (face
//   form) with the particle's sums of the face's axis. A particle with weight above 0 reaches the face: its plate
//   side joins sides_reaching (a third side fails). When the face is outside every solid and carries the particle's
//   side, ComputeFaceContribution is added to the partials, each as one rounded addition. 3. The block's partials are
//   added to the face's totals, in block order, starting at zero. 4. With weight_sum 0 the kind is kNoValue; with
//   weight_sum at or below `min_weight_sum_at_face` it is kTooFewParticles and the velocity 0; otherwise it is
//   kFromParticles and velocity = momentum / mass.
//   A fitted velocity change counts only for a particle whose flags carry kCarriesFittedChange. The one rule for null
//   arrays across the transfer formulas (design 3): `plate_side` is the only particle array that may be null, and
//   reads as no plate, and so does a null `side` of the solids; the arrays of the fractions and
//   `internal_force_per_area` may be null. Every other array the stage reads is not null. Where this file also reads a
//   null `flags`, `fitted_velocity_change`, `rest_volume` or `id` as a default, that is a defensive guard for a caller
//   outside the stages; no stage passes one.
// Units: as FaceContribution.
// Example: a face reached by one same-side particle of mass 2 kg and weight 0.5, velocity 3 m/s: mass 1 kg, momentum
//   3 kg m/s, weight_sum 0.5, velocity 3 m/s, kind kFromParticles when 0.5 is above the minimum.
//   A face whose block 0 gives 1e16 and block 1 gives -1e16 then 1 has the sum 1e16 + (-1e16 + 1) = 0 (the second
//   partial rounds to -1e16), where one running sum over all three gives 1.
// Requires: `tables` is a built grid and `face` a place of one of its blocks (a place of no face piece has no cells and
//   gives kNoValue); `inputs` is valid for that grid's version and grouping; every counted particle's sums were made
//   by ComputeParticleSums for its position and plate side; every counted mass is above 0 (checked by
//   CheckParticleInput in pass 1); `failure` is not null. If every same-side particle that
//   reaches the face had mass 0, the kind would still be kFromParticles and the velocity NaN.
// Fails: *failure is untouched on success.
//        kTooManySidesAtFace  more than kMaxSidesAtFace different sides reach the face. *failure holds the id of the
//                             particle that brought the third side, the face and its axis. The returned sums mean
//                             nothing.
// Read: docs/method-paper/fluidity-method.typ <sec-transfer>
FLUIDITY_CPU_AND_GPU inline FaceSums ComputeFaceSums(
    const grid::GridTables& tables,
    grid::FacePlaceIndex face,
    const FaceSumsInputs& inputs,
    TransferFailure* failure
) noexcept {
  FaceSums face_sums{};
  const grid::CellsNearFace cells_near_face = grid::FindCellsNearFace(tables, face);
  FacePartials totals;
  int block_first_entry = 0;
  while (block_first_entry < cells_near_face.count) {
    const std::uint32_t particle_block = grid::ToCellBlockIndex(cells_near_face.cells[block_first_entry]).value;
    int block_end_entry = block_first_entry;
    while (block_end_entry < cells_near_face.count
           && grid::ToCellBlockIndex(cells_near_face.cells[block_end_entry]).value == particle_block) {
      ++block_end_entry;
    }
    FacePartials block_partials;
    const bool is_block_added = ApplyBlockToFace(
        tables,
        face,
        inputs,
        cells_near_face,
        {.first = block_first_entry, .end = block_end_entry},
        face_sums.sides_reaching,
        block_partials,
        failure
    );
    if (!is_block_added) {
      return FaceSums{};
    }
    totals.mass += block_partials.mass;
    totals.momentum += block_partials.momentum;
    totals.force += block_partials.force;
    totals.weight += block_partials.weight;
    block_first_entry = block_end_entry;
  }
  face_sums.mass = totals.mass;
  face_sums.momentum = totals.momentum;
  face_sums.force = totals.force;
  face_sums.weight_sum = totals.weight;
  if (totals.weight == 0.0) {
    face_sums.kind = FaceValueKind::kNoValue;
  } else if (totals.weight <= inputs.min_weight_sum_at_face) {
    face_sums.kind = FaceValueKind::kTooFewParticles;
  } else {
    face_sums.kind = FaceValueKind::kFromParticles;
    face_sums.velocity = totals.momentum / totals.mass;
  }
  return face_sums;
}

}  // namespace fluidity::transfer
