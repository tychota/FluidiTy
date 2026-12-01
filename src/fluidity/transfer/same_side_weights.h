// The weights a particle gives the faces on its own side of a plate, and the sums a face needs from them.
//
// Purpose: give the transfer stages one shared formula that turns a particle's position and plate side into the three
//   sums per axis (weight sum, weight change sum, mean offset) of the faces it may exchange velocity with.
//
// Idea: a particle and a face exchange velocity only when the face centre is outside every solid and on the particle's
//   plate side. The grid lists the faces near a position and computes the weights of the faces a caller keeps. This
//   header builds that keep-list from the solids at the faces, and calls the grid; it repeats none of the grid's
//   arithmetic. An axis on which no kept face has weight means the particle has no face on its side there.
//
// Words:
//   same side  the face centre is outside every solid and carries the particle's plate side
// Owns:    FindSameSideFaces, ParticleSums, ComputeParticleSums; and, for this header's functions and its tests only,
//          ComputeHasSameSideWeight
// Uses:    FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h), Axis (base/axis.h), Vec3 (base/vec3.h), PlateSide
//          (contact/solid_shapes.h), NearbyFaceList, NearbyFaceMask, NearbyFaceSums, FindNearbyFaces,
//          ComputeNearbyFaceWeights, ToNearbyFaceSums (grid/nearby_face_weights.h), GridTables (grid/grid_tables.h),
//          TransferError (transfer/transfer_error.h), SolidsAtFacesOnProcessor (transfer/on_processor_views.h)
// Used by: the particle-to-grid stage, the cells-from-particles stage and the grid-to-particle stage
// Read:    docs/method-paper/fluidity-method.typ <sec-transfer>

#pragma once

#include <cassert>
#include <cstdint>

#include "fluidity/base/axis.h"
#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/nearby_face_weights.h"
#include "fluidity/transfer/on_processor_views.h"
#include "fluidity/transfer/transfer_error.h"

namespace fluidity::transfer {

// Makes the mask of the faces of `face_list` that are on the same side as a particle: bit i is set exactly when face i
// has outside_solid not 0 and its side equals `particle_side`. Every other bit, the bits from face_list.count on
// included, is clear.
//
// Method: one test per listed face, read at the face's place index. Testing the side alone is wrong, because a face
//   inside a plate carries {0, kNoPlate}, which a particle with no plate side would match.
// Example: a particle on {7, kAgainstNormal} and a list of three faces: the first is outside every solid on
//   {7, kAgainstNormal}, the second is outside every solid on {7, kAlongNormal}, and the third is inside the plate, so
//   its outside_solid is 0 and its side is {0, kNoPlate}: only bit 0 is set. A particle with no plate side
//   ({0, kNoPlate}) keeps the faces outside every solid that carry no plate side.
// Requires: `face_list` is from FindNearbyFaces with no error, for the grid `solids_at_faces` is bound to; its arrays
//   cover every face place of that grid. `solids_at_faces.outside_solid` is not null (asserted in debug builds). A
//   null `side` reads as {0, kNoPlate} for every face: no plate.
FLUIDITY_CPU_AND_GPU inline grid::NearbyFaceMask FindSameSideFaces(
    const grid::NearbyFaceList& face_list,
    const SolidsAtFacesOnProcessor& solids_at_faces,
    contact::PlateSide particle_side
) noexcept {
  assert(solids_at_faces.outside_solid != nullptr);
  grid::NearbyFaceMask same_side_mask{};
  for (int face_entry = 0; face_entry < face_list.count; ++face_entry) {
    const std::uint32_t face_place = face_list.faces[face_entry].value;
    const bool is_outside_solid = solids_at_faces.outside_solid[face_place] != 0;
    const contact::PlateSide face_side =
        solids_at_faces.side == nullptr ? contact::PlateSide{} : solids_at_faces.side[face_place];
    const bool is_same_side = is_outside_solid && face_side == particle_side;
    if (is_same_side) {
      same_side_mask.bits[face_entry / 64] |= std::uint64_t{1} << static_cast<unsigned>(face_entry % 64);
    }
  }
  return same_side_mask;
}

// For this header's functions and its tests only: true when a weight sum shows at least one kept face with weight.
// A NaN sum has none; the test is written so that NaN gives false.
FLUIDITY_CPU_AND_GPU inline bool ComputeHasSameSideWeight(double weight_sum) noexcept {
  return weight_sum > 0;
}

// The sums of one particle on each axis, from its same-side faces.
struct ParticleSums {
  // NOLINTNEXTLINE(modernize-avoid-c-arrays): a plain array, since GPU code cannot call std::array's member functions.
  grid::NearbyFaceSums axis[3];  // Index 0 is X, 1 is Y, 2 is Z. Meaningless from the failing axis on.
};

// Computes, for each axis in the order X, Y, Z, the sums of the weights that the particle at `position` gives its
// same-side faces: weight sum W, raw weight change sum G and mean offset (grid::NearbyFaceSums). Stops at the first
// axis that fails.
//
// Method: for each axis, FindNearbyFaces lists the faces near the position, FindSameSideFaces keeps the ones on the
//   particle's side, and ComputeNearbyFaceWeights with that mask gives the sums. The grid's block search starts from
//   no block, which gives the same cell as any other start.
// Units: position in m, world; W has no unit, G is in 1/m and the mean offset in m.
// Example: in the interior of one size level with no solid, every axis gives W = 1, G = 0 and mean offset 0, up to
//   rounding.
// Requires: `tables` is a built grid, `solids_at_faces` is bound to its grid version and covers its face places;
//   `solids_at_faces.outside_solid` is not null, which is checked before any face is read. A null `side` is no plate.
// Fails: *error is TransferError::kNone and *failing_axis is untouched on success.
//        kNoFaceOnSameSide  W is at or below 0 on *failing_axis, or is NaN: no kept face has weight there.
//        kInternalFault     `solids_at_faces.outside_solid` is null (*failing_axis is X), the position is outside
//                           every active cell, or the grid reports any other error for *failing_axis. A stage
//                           checks the grouping first and always binds outside_solid, so no input reaches this.
//        On failure the returned sums mean nothing from *failing_axis on.
FLUIDITY_CPU_AND_GPU inline ParticleSums ComputeParticleSums(
    const grid::GridTables& tables,
    Vec3 position,
    contact::PlateSide particle_side,
    const SolidsAtFacesOnProcessor& solids_at_faces,
    TransferError* error,
    Axis* failing_axis
) noexcept {
  *error = TransferError::kNone;
  ParticleSums particle_sums{};
  if (solids_at_faces.outside_solid == nullptr) {
    *error = TransferError::kInternalFault;
    *failing_axis = Axis::kX;
    return particle_sums;
  }
  for (int axis_number = 0; axis_number < 3; ++axis_number) {
    const auto axis = static_cast<Axis>(axis_number);
    grid::GridError grid_error = grid::GridError::kNone;
    const grid::NearbyFaceList face_list =
        grid::FindNearbyFaces(tables, position, axis, grid::CellBlockIndex{.value = grid::kNoIndex}, &grid_error);
    if (grid_error != grid::GridError::kNone) {
      *error = TransferError::kInternalFault;
      *failing_axis = axis;
      return particle_sums;
    }
    const grid::NearbyFaceMask same_side_mask = FindSameSideFaces(face_list, solids_at_faces, particle_side);
    const grid::NearbyFaceWeights face_weights =
        grid::ComputeNearbyFaceWeights(tables, face_list, position, same_side_mask);
    particle_sums.axis[axis_number] = grid::ToNearbyFaceSums(face_weights);
    const bool has_weight = ComputeHasSameSideWeight(face_weights.weight_sum);
    if (!has_weight) {
      *error = TransferError::kNoFaceOnSameSide;
      *failing_axis = axis;
      return particle_sums;
    }
  }
  return particle_sums;
}

}  // namespace fluidity::transfer
