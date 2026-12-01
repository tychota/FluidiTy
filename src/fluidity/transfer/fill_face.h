// The velocity a particle of one plate side reads at a face that has no value of its own for that side.
//
// Purpose: give the snapshot stages and ComputeFilledVelocity one formula that finds the velocity of one face for one
//   plate side from the faces near it, and removes the motion that would go through a solid.
//
// Idea: a face that no particle of a plate side gave a value to has no velocity for that side. The faces of the same
// axis, the
//   same plate side and outside every solid, whose own value is trusted, are its source faces. A straight line fitted
//   through them gives the velocity at the face. Source faces within 2 cell widths are tried first, then 3, then 4. A
//   fit needs source faces that do not all lie on one plane, so the radius grows until it has them. When no radius
//   gives a fit, the nearest source face is copied, and when there is none, the velocity of the solid beside the face
//   is used. Last, a face beside an oblique solid may not let fluid through it: the part of the velocity vector that
//   goes into or out of the solid is taken off the answer.
//
// Words:
//   source face  a face of the filled face's axis whose own value other faces may be filled from, outside every solid,
//                on the plate side asked for
//   offset       the source face's centre minus the filled face's centre, in widths of the filled face's cell
//   solved face  a face that a pressure or viscosity solve wrote (was_solved)
// Owns:    ComputeIsSourceOnSide, ComputeFill; and, for this header's functions only, detail::AxisFill,
//          detail::FillTarget, detail::SolidAtFace, detail::ReadAxis, detail::ToVectorWithAxis,
//          detail::ComputeIsFacePlaceUsable,
//          detail::FindSolidAtFace, detail::ComputeOffsetInCellWidths,
//          detail::FindStartFaceOfAxis, detail::ComputeIsWithinRadius,
//          detail::ComputeAxisFill
// Uses:    FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h), Axis (base/axis.h), math::IsFinite, math::Abs
//          (base/scalar_math.h), Vec3, math::Dot (base/vec3.h), PlateSide, SolidVelocitySample
//          (contact/solid_shapes.h), BuildFaceSearch, FindNextFace, ComputeFaceCenterInQuarterWidths, QuarterWidthPoint
//          (grid/face_search.h), GridTables, ToSizeLevel, ToAxis (grid/grid_tables.h), the id types (grid/grid_ids.h),
//          FillKind, FilledVelocity (transfer/face_value_types.h), LinearFitAccumulator, ApplyFitSource, SolveLinearFit
//          (transfer/linear_fit.h), GridSnapshotOnProcessor, SolidsAtFacesOnProcessor (transfer/on_processor_views.h),
//          TransferError (transfer/transfer_error.h), kFillRadiusTries, ComputeFillRadiusInCells
//          (transfer/transfer_settings.h)
// Used by: the snapshot stages and ComputeFilledVelocity (transfer/filled_velocity.h)
// Read:    docs/method-paper/fluidity-method.typ <sec-transfer>

#pragma once

#include <cstdint>

#include "fluidity/base/axis.h"
#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/face_search.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/transfer/face_value_types.h"
#include "fluidity/transfer/linear_fit.h"
#include "fluidity/transfer/on_processor_views.h"
#include "fluidity/transfer/transfer_error.h"
#include "fluidity/transfer/transfer_settings.h"

namespace fluidity::transfer {

// Says whether the face at `place` is a source face for a particle on `side`: its own value is trusted (is_source),
// its centre is outside every solid, it carries `side`, and, when `was_solved` is not null, a solve wrote it.
//
// Method: reads the snapshot's is_source, outside_solid and side at `place`, and was_solved at `place` when it is not
//   null. A null `side` array reads as {0, kNoPlate} for every face.
// Requires: `place` is a face place of the grid the snapshot is bound to; `snapshot.is_source` and
//   `snapshot.outside_solid` are not null; `was_solved`, when not null, covers the same places.
FLUIDITY_CPU_AND_GPU inline bool ComputeIsSourceOnSide(
    const GridSnapshotOnProcessor& snapshot,
    const std::uint8_t* was_solved,
    contact::PlateSide side,
    std::uint32_t place
) noexcept {
  const bool is_trusted_and_outside_solid = snapshot.is_source[place] != 0 && snapshot.outside_solid[place] != 0;
  if (!is_trusted_and_outside_solid) {
    return false;
  }
  const contact::PlateSide face_side = snapshot.side == nullptr ? contact::PlateSide{} : snapshot.side[place];
  if (face_side == side) {
    return was_solved == nullptr || was_solved[place] != 0;
  }
  return false;
}

namespace detail {

// A velocity along one axis for one plate side, how it was found, and whether anything was found.
struct AxisFill {
  double velocity;  // m/s. 0 when nothing was found.
  FillKind kind;
  bool is_found;  // False when no source face and no solid gave a value.
};

// The point a fit is made for, and which source faces it may use.
struct FillTarget {
  // The centre of the filled face in quarter widths of its cell from the grid's origin: integers, so every offset below
  // is exact and two source faces at one distance compare equal.
  grid::QuarterWidthPoint centre = {};
  int size_level = 0;  // The size level of the filled face's block: the unit of an offset is the width of its cells.
  contact::PlateSide side = {};
  const std::uint8_t* was_solved = nullptr;  // Null: every source face counts. Else only faces with a 1 count.
};

// The solid of the filled side at the face, when there is one.
struct SolidAtFace {
  bool is_present;
  Vec3 normal_out_of_solid;  // No unit, unit vector, world. Zero without a solid.
  Vec3 solid_velocity;  // m/s, world, at the time of the solids array. Zero without a solid.
};

// Reads the part of `vector` along `axis`.
FLUIDITY_CPU_AND_GPU inline double ReadAxis(Vec3 vector, Axis axis) noexcept {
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

// Gives `vector` with its part along `axis` replaced by `value`.
FLUIDITY_CPU_AND_GPU inline Vec3 ToVectorWithAxis(Vec3 vector, Axis axis, double value) noexcept {
  switch (axis) {
    case Axis::kX:
      return {.x = value, .y = vector.y, .z = vector.z};
    case Axis::kY:
      return {.x = vector.x, .y = value, .z = vector.z};
    case Axis::kZ:
      break;
  }
  return {.x = vector.x, .y = vector.y, .z = value};
}

// Says whether `face` is a face piece of one of the grid's blocks.
FLUIDITY_CPU_AND_GPU inline bool ComputeIsFacePlaceUsable(const grid::GridTables& tables, grid::FacePlaceIndex face) {
  if (grid::ToCellBlockIndex(face).value >= tables.block_count) {
    return false;
  }
  return tables.face_piece_kinds[face.value] != grid::FacePieceKind::kNotAPiece;
}

// Finds the solid that a particle on `side` meets at the face: the nearest solid of the face's solid velocity array,
// when it is on that side. A null array holds no solid.
FLUIDITY_CPU_AND_GPU inline SolidAtFace
FindSolidAtFace(const SolidsAtFacesOnProcessor& solids, grid::FacePlaceIndex face, contact::PlateSide side) noexcept {
  const SolidAtFace no_solid = {
      .is_present = false,
      .normal_out_of_solid = Vec3{.x = 0, .y = 0, .z = 0},
      .solid_velocity = Vec3{.x = 0, .y = 0, .z = 0},
  };
  if (solids.solid_velocity == nullptr) {
    return no_solid;
  }
  const contact::SolidVelocitySample& solid_sample = solids.solid_velocity[face.value];
  if (solid_sample.has_solid && solid_sample.side == side) {
    return {
        .is_present = true,
        .normal_out_of_solid = solid_sample.normal_out_of_solid,
        .solid_velocity = solid_sample.solid_velocity,
    };
  }
  return no_solid;
}

// Gives the offset of the face piece `face` from the target, in widths of the target's cell, exactly.
//
// Method: the difference of the two centres in quarter widths, over 4. Each centre is an integer below 2^23, so the
//   difference and the quotient are exact doubles.
// Requires: `face` is a place of a block of the target's size level, or one size level bigger or smaller.
FLUIDITY_CPU_AND_GPU inline Vec3
ComputeOffsetInCellWidths(const grid::GridTables& tables, const FillTarget& target, grid::FacePlaceIndex face) {
  const grid::QuarterWidthPoint face_centre = grid::ComputeFaceCenterInQuarterWidths(tables, face, target.size_level);
  return {
      .x = static_cast<double>(face_centre.x - target.centre.x) / 4.0,
      .y = static_cast<double>(face_centre.y - target.centre.y) / 4.0,
      .z = static_cast<double>(face_centre.z - target.centre.z) / 4.0,
  };
}

// Finds a face piece of `axis` to start the search for another axis from: the one in the block of `face` whose centre
// is nearest to the target, the lowest place among equals. kNoIndex when the block holds none.
FLUIDITY_CPU_AND_GPU inline grid::FacePlaceIndex
FindStartFaceOfAxis(const grid::GridTables& tables, const FillTarget& target, grid::FacePlaceIndex face, Axis axis) {
  const std::uint32_t block = grid::ToCellBlockIndex(face).value;
  const std::uint32_t first_place =
      (block * static_cast<std::uint32_t>(grid::kFacePlacesPerBlock)) + (80U * static_cast<std::uint32_t>(axis));
  grid::FacePlaceIndex nearest = {.value = grid::kNoIndex};
  double nearest_squared_distance = 0;
  for (std::uint32_t place_in_axis = 0; place_in_axis < 80U; ++place_in_axis) {
    const grid::FacePlaceIndex candidate = {.value = first_place + place_in_axis};
    if (tables.face_piece_kinds[candidate.value] == grid::FacePieceKind::kNotAPiece) {
      continue;
    }
    const Vec3 offset_in_cell_widths = ComputeOffsetInCellWidths(tables, target, candidate);
    const double squared_distance = math::Dot(offset_in_cell_widths, offset_in_cell_widths);
    if (nearest.value == grid::kNoIndex || squared_distance < nearest_squared_distance) {
      nearest = candidate;
      nearest_squared_distance = squared_distance;
    }
  }
  return nearest;
}

// Says whether an offset lies strictly within `radius_in_cell_widths` of zero on every axis.
FLUIDITY_CPU_AND_GPU inline bool
ComputeIsWithinRadius(Vec3 offset_in_cell_widths, double radius_in_cell_widths) noexcept {
  const bool is_x_within = math::Abs(offset_in_cell_widths.x) < radius_in_cell_widths;
  const bool is_y_within = math::Abs(offset_in_cell_widths.y) < radius_in_cell_widths;
  const bool is_z_within = math::Abs(offset_in_cell_widths.z) < radius_in_cell_widths;
  return is_x_within && is_y_within && is_z_within;
}

// Steps 2 and 3 of the fill, for the faces of one axis: the velocity along that axis at the target, from the source
// faces near it.
//
// Method: for each radius in ComputeFillRadiusInCells order, walks the face search from `start_face`, streams every
//   source face into a fit (ApplyFitSource, in the search's ascending place order), and returns the fitted value at the
//   first radius whose fit has full rank. When no radius has, copies the nearest source face of the largest radius, the
//   lowest place among equals by centre distance, or else the solid's velocity along the axis, or else finds nothing.
//   The target is the filled face itself when `start_face` is a face of its own axis: the search is then exact. For
//   another axis `start_face` is a face of that axis near the target; the search radius grows by the start's offset
//   from the target and a source face is kept only when it lies strictly within the radius of the target. A search
//   reaches at most 4 cell widths from its start, so at the largest radius some source faces of another axis that lie
//   within 4 cell widths of the target but farther than 4 from the start are not seen.
// Requires: `start_face` is a face piece of the grid, or has the index kNoIndex, which finds no source face.
FLUIDITY_CPU_AND_GPU inline AxisFill ComputeAxisFill(
    const grid::GridTables& tables,
    const GridSnapshotOnProcessor& snapshot,
    const FillTarget& target,
    grid::FacePlaceIndex start_face,
    const SolidAtFace& solid,
    Axis axis
) {
  double start_slack_in_cell_widths = 0;
  if (start_face.value != grid::kNoIndex) {
    const Vec3 start_offset = ComputeOffsetInCellWidths(tables, target, start_face);
    start_slack_in_cell_widths =
        math::Max(math::Abs(start_offset.x), math::Max(math::Abs(start_offset.y), math::Abs(start_offset.z)));
  }
  const bool is_search_exact = start_slack_in_cell_widths == 0.0;
  bool has_nearest_source = false;
  double nearest_squared_distance = 0;
  double nearest_velocity = 0;
  for (int try_index = 0; try_index < kFillRadiusTries && start_face.value != grid::kNoIndex; ++try_index) {
    const double radius_in_cell_widths = ComputeFillRadiusInCells(try_index);
    grid::FaceSearch search =
        grid::BuildFaceSearch(tables, start_face, radius_in_cell_widths + start_slack_in_cell_widths);
    LinearFitAccumulator accumulator;
    has_nearest_source = false;
    for (grid::FacePlaceIndex source = grid::FindNextFace(tables, &search); source.value != grid::kNoIndex;
         source = grid::FindNextFace(tables, &search)) {
      if (!ComputeIsSourceOnSide(snapshot, target.was_solved, target.side, source.value)) {
        continue;
      }
      const Vec3 offset_in_cell_widths = ComputeOffsetInCellWidths(tables, target, source);
      if (!is_search_exact && !ComputeIsWithinRadius(offset_in_cell_widths, radius_in_cell_widths)) {
        continue;
      }
      ApplyFitSource(accumulator, offset_in_cell_widths, snapshot.velocity[source.value]);
      const double squared_distance = math::Dot(offset_in_cell_widths, offset_in_cell_widths);
      // Strictly less keeps the first source of a distance, which is the lowest place.
      if (!has_nearest_source || squared_distance < nearest_squared_distance) {
        has_nearest_source = true;
        nearest_squared_distance = squared_distance;
        nearest_velocity = snapshot.velocity[source.value];
      }
    }
    const LinearFit fit = SolveLinearFit(accumulator);
    if (fit.has_full_rank) {
      return {.velocity = fit.value, .kind = FillKind::kFitted, .is_found = true};
    }
  }
  if (has_nearest_source) {
    return {.velocity = nearest_velocity, .kind = FillKind::kNearestSource, .is_found = true};
  }
  if (solid.is_present) {
    return {.velocity = ReadAxis(solid.solid_velocity, axis), .kind = FillKind::kSolidVelocity, .is_found = true};
  }
  return {.velocity = 0.0, .kind = FillKind::kNotNeeded, .is_found = false};
}

}  // namespace detail

// Finds the velocity a particle on `side` reads at the face `face`, whose own value it does not read.
//
// Method: Step 1 checks that `face` is a face piece. Step 2 finds the solid of `side` at the face. Step 3 fits the
//   velocity along the face's axis from the source faces (detail::ComputeAxisFill), trying radii of 2, 3 and 4 cell
//   widths; with no fit, it copies the nearest source face, or takes the solid's velocity. Step 4, when a solid of
//   `side` is at the face and its normal has a part along the face's axis, builds the velocity vector at the face
//   centre from the solid's velocity with this axis from step 3 and each other axis whose normal part is not zero found
//   the same way, and takes off the motion through the solid:
//   value -= ((vector - solid_velocity) . normal_out_of_solid) * normal_along_axis.
//   Source faces are those of ComputeIsSourceOnSide. With `was_solved` null every source face counts, and a face with
//   nothing to read is the error kFaceCannotBeFilled. With `was_solved` not null only solved faces count, and a face
//   with nothing to read and no solid is not an error: its kind is kNoSolvedSource and its velocity 0.
// Units: m/s, along the face's axis. Offsets are in widths of the filled face's cell.
// Ties: the nearest source face is by centre distance; equal distances go to the lower face place index.
// Example: the face at x = 0.6 m beside a plate, filled for the side along -X, with source faces at x = 0.5 m and
//   0.4 m holding 1 + 2 x: radius 2 sees only the plane x = 0.5 m, which has no full rank; radius 3 sees both planes
//   and fits 1 + 2 x at 0.6 m, so the kind is kFitted.
// Requires: `tables`, `snapshot`, `solids` and `was_solved` (when not null) belong to one grid version; `snapshot`
//   arrays but filled_from_solved are not null; `face` is a place of that grid.
// Fails: *error is kNone on success, and the returned velocity is then valid.
//        kFaceCannotBeFilled  no source face and no solid, and `was_solved` is null
//        kInternalFault       `face` is not a face piece of the grid (the block past the grid's, or kNotAPiece)
//        kNotFinite           the corrected value is not finite
//        On failure the returned value holds `side`, velocity 0 and kind kNotNeeded.
// Read: docs/method-paper/fluidity-method.typ <sec-transfer>
FLUIDITY_CPU_AND_GPU inline FilledVelocity ComputeFill(
    const grid::GridTables& tables,
    const GridSnapshotOnProcessor& snapshot,
    const SolidsAtFacesOnProcessor& solids,
    grid::FacePlaceIndex face,
    contact::PlateSide side,
    const std::uint8_t* was_solved,
    TransferError* error
) {
  // Steps: 1 check the face  2 find the solid  3 fit the face's own axis  4 take off the motion through the solid
  *error = TransferError::kNone;
  const FilledVelocity empty_value = {.side = side, .velocity = 0.0, .kind = FillKind::kNotNeeded};
  // Step 1: no input of a stage names such a face, so this is a fault in FluidiTy.
  if (!detail::ComputeIsFacePlaceUsable(tables, face)) {
    *error = TransferError::kInternalFault;
    return empty_value;
  }
  const Axis axis = grid::ToAxis(face);
  const auto size_level = static_cast<int>(grid::ToSizeLevel(tables, grid::ToCellBlockIndex(face)));
  const detail::FillTarget target = {
      .centre = grid::ComputeFaceCenterInQuarterWidths(tables, face, size_level),
      .size_level = size_level,
      .side = side,
      .was_solved = was_solved,
  };

  // Step 2.
  const detail::SolidAtFace solid = detail::FindSolidAtFace(solids, face, side);

  // Step 3: the face's own axis, from the face itself.
  const detail::AxisFill own_axis_fill = detail::ComputeAxisFill(tables, snapshot, target, face, solid, axis);
  if (!own_axis_fill.is_found) {
    if (was_solved == nullptr) {
      *error = TransferError::kFaceCannotBeFilled;
      return empty_value;
    }
    return {.side = side, .velocity = 0.0, .kind = FillKind::kNoSolvedSource};
  }

  // Step 4: a solid with a normal part along this axis lets nothing through. With a solid at the face every other axis
  // finds a value, at the least the solid's own.
  double value = own_axis_fill.velocity;
  const double normal_along_axis = detail::ReadAxis(solid.normal_out_of_solid, axis);
  if (solid.is_present && normal_along_axis != 0.0) {
    Vec3 velocity_vector = solid.solid_velocity;
    for (int other_axis_number = 0; other_axis_number < 3; ++other_axis_number) {
      const auto other_axis = static_cast<Axis>(other_axis_number);
      if (other_axis == axis) {
        continue;
      }
      if (detail::ReadAxis(solid.normal_out_of_solid, other_axis) == 0.0) {
        continue;
      }
      const grid::FacePlaceIndex start_face = detail::FindStartFaceOfAxis(tables, target, face, other_axis);
      const detail::AxisFill other_axis_fill =
          detail::ComputeAxisFill(tables, snapshot, target, start_face, solid, other_axis);
      velocity_vector = detail::ToVectorWithAxis(velocity_vector, other_axis, other_axis_fill.velocity);
    }
    velocity_vector = detail::ToVectorWithAxis(velocity_vector, axis, own_axis_fill.velocity);
    const double velocity_through_solid = math::Dot(velocity_vector - solid.solid_velocity, solid.normal_out_of_solid);
    value -= velocity_through_solid * normal_along_axis;
  }
  if (!math::IsFinite(value)) {
    *error = TransferError::kNotFinite;
    return empty_value;
  }
  return {.side = side, .velocity = value, .kind = own_axis_fill.kind};
}

}  // namespace fluidity::transfer
