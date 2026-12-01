// The velocity a particle of one plate side reads at a face that has no value of its own for that side.
//
// Purpose: give the snapshot stages and ComputeFilledVelocity one formula that finds the velocity of one face for one
//   plate side from the faces near it, and removes the motion that would go through a solid.
//
// Idea: a face that no particle of a plate side gave a value to has no velocity for that side. The faces of the same
//   axis, the same plate side and outside every solid, whose own value is trusted, are its source faces. A straight
//   line fitted through them gives the velocity at the face. Source faces within 2 cell widths are tried first, then 3,
//   then 4. A fit needs source faces that do not all lie on one plane, so the radius grows until it has them. When no
//   radius gives a fit, the nearest source face is copied, and when there is none, the velocity of the solid beside the
//   face is used. Last, a face beside an oblique solid may not let fluid through it: the part of the velocity vector
//   that goes into or out of the solid is taken off the answer.
//
// Words:
//   source face  a face of the filled face's axis whose own value other faces may be filled from, outside every solid,
//                on the plate side asked for
//   offset       the source face's centre minus the filled face's centre, in widths of the filled face's cell
//   solved face  a face that a pressure or viscosity solve wrote (was_solved)
// Owns:    ComputeIsSourceOnSide, ComputeFill; and, for this header's functions only, detail::AxisFill,
//          detail::FillTarget, detail::SolidAtFace, detail::ReadAxis, detail::ToVectorWithAxis,
//          detail::ComputeIsFacePlaceUsable, detail::FindSolidAtFace, detail::ComputeOffsetInCellWidths,
//          detail::SearchStarts, detail::ComputeQuarterOfOffset, detail::FindQuarterStarts,
//          detail::ComputeIsWithinRadius, detail::FitSources, detail::ApplySourcesOfStart,
//          detail::ComputeAxisFill, detail::ComputeIsFaceWithinOneSizeLevel
// Uses:    FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h), Axis (base/axis.h), math::IsFinite, math::Abs, math::Max
//          (base/scalar_math.h), Vec3, math::Dot (base/vec3.h), PlateSide, SolidVelocitySample
//          (contact/solid_shapes.h), BuildFaceSearch, FindNextFace, ComputeFaceCenterInQuarterWidths, QuarterWidthPoint
//          (grid/face_search.h), FindFacePieces, CellFacePieces (grid/touching_cells.h), GridTables, FindCellLow,
//          FindCellHigh, ToSizeLevel, ToAxis (grid/grid_tables.h), the id types (grid/grid_ids.h),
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
#include "fluidity/grid/touching_cells.h"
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

// Says whether the face piece `face` is of a block whose size level is within one of the target's. Only such a face
// has an offset ComputeOffsetInCellWidths can give, and only such a face is a source of the fill (design 5.4).
FLUIDITY_CPU_AND_GPU inline bool
ComputeIsFaceWithinOneSizeLevel(const grid::GridTables& tables, const FillTarget& target, grid::FacePlaceIndex face) {
  const auto face_size_level = static_cast<int>(grid::ToSizeLevel(tables, grid::ToCellBlockIndex(face)));
  const int size_level_difference = face_size_level - target.size_level;
  return size_level_difference >= -1 && size_level_difference <= 1;
}

// Gives the offset of the face piece `face` from the target, in widths of the target's cell, exactly.
//
// Method: the difference of the two centres in quarter widths, over 4. Each centre is an integer below 2^23, so the
//   difference and the quotient are exact doubles.
// Requires: `face` is a place of a block of the target's size level, or one size level bigger or smaller
//   (ComputeIsFaceWithinOneSizeLevel).
FLUIDITY_CPU_AND_GPU inline Vec3
ComputeOffsetInCellWidths(const grid::GridTables& tables, const FillTarget& target, grid::FacePlaceIndex face) {
  const grid::QuarterWidthPoint face_centre = grid::ComputeFaceCenterInQuarterWidths(tables, face, target.size_level);
  return {
      .x = static_cast<double>(face_centre.x - target.centre.x) / 4.0,
      .y = static_cast<double>(face_centre.y - target.centre.y) / 4.0,
      .z = static_cast<double>(face_centre.z - target.centre.z) / 4.0,
  };
}

// The face pieces a fit's searches start from, and how they share the source faces.
struct SearchStarts {
  // The start of each search, kNoIndex for one that does not run. For the filled face's own axis: the face itself at
  // entry 0. For another axis: entry q is a face piece of that axis beside the filled face, in quarter q.
  // NOLINTNEXTLINE(modernize-avoid-c-arrays): a plain array, since GPU code cannot call std::array's member functions.
  grid::FacePlaceIndex faces[4] = {{grid::kNoIndex}, {grid::kNoIndex}, {grid::kNoIndex}, {grid::kNoIndex}};
  // True for another axis: a search then keeps only the source faces in its start's quarter.
  bool is_split_by_quarter = false;
  Axis filled_axis = Axis::kX;  // The axis of the filled face: the first axis of a quarter.
  Axis searched_axis = Axis::kX;  // The axis whose velocity is fitted: the second axis of a quarter.
};

// Gives the quarter 0..3 of an offset: 2 when its part along `first_axis` is not below 0, plus 1 when its part along
// `second_axis` is not below 0. A zero part counts as not below 0, so every offset is in exactly one quarter.
FLUIDITY_CPU_AND_GPU inline int ComputeQuarterOfOffset(Vec3 offset_in_cell_widths, Axis first_axis, Axis second_axis) {
  const int first_part = ReadAxis(offset_in_cell_widths, first_axis) >= 0.0 ? 2 : 0;
  const int second_part = ReadAxis(offset_in_cell_widths, second_axis) >= 0.0 ? 1 : 0;
  return first_part + second_part;
}

// Finds, for each of the four quarters, the face piece of `searched_axis` beside the filled face to start a search
// from: of the face pieces of that axis on the sides of the filled face's two cells, the one whose centre is nearest to
// the target in that quarter, the lowest place among equals. A quarter with no such face piece gets kNoIndex.
//
// Why four: a search reaches at most 4 cell widths from its start. When a start and a source face in one quarter are
// both of the target's size level, their offsets have one sign on both quarter axes, so when the source is within 4 of
// the target the two are less than 4 apart on those axes, and one start sees them all. A single start would miss the
// sources on the far side of it. At size steps this is not exact: a start of another size level reads its
// radius in widths of its own level, and finds only the faces within one size level of its own, so it can miss sources
// that a search from the filled face would find.
FLUIDITY_CPU_AND_GPU inline SearchStarts FindQuarterStarts(
    const grid::GridTables& tables,
    const FillTarget& target,
    grid::FacePlaceIndex face,
    Axis filled_axis,
    Axis searched_axis
) {
  SearchStarts starts;
  starts.is_split_by_quarter = true;
  starts.filled_axis = filled_axis;
  starts.searched_axis = searched_axis;
  const grid::CellPlaceIndex cell_low = grid::FindCellLow(tables, face);
  const grid::CellPlaceIndex cell_high = grid::FindCellHigh(tables, face);
  for (int side_number = 0; side_number < 2; ++side_number) {
    const grid::CellPlaceIndex cell = side_number == 0 ? cell_low : cell_high;
    const grid::CellFacePieces pieces = grid::FindFacePieces(tables, cell);
    for (int piece_number = 0; piece_number < pieces.count; ++piece_number) {
      const grid::FacePlaceIndex candidate = pieces.faces[piece_number];
      if (grid::ToAxis(candidate) != searched_axis || !ComputeIsFacePlaceUsable(tables, candidate)) {
        continue;
      }
      if (!ComputeIsFaceWithinOneSizeLevel(tables, target, candidate)) {
        continue;
      }
      const Vec3 candidate_offset = ComputeOffsetInCellWidths(tables, target, candidate);
      const int quarter = ComputeQuarterOfOffset(candidate_offset, filled_axis, searched_axis);
      const grid::FacePlaceIndex held = starts.faces[quarter];
      bool is_nearer = held.value == grid::kNoIndex;
      if (!is_nearer) {
        const Vec3 held_offset = ComputeOffsetInCellWidths(tables, target, held);
        const double candidate_squared_distance = math::Dot(candidate_offset, candidate_offset);
        const double held_squared_distance = math::Dot(held_offset, held_offset);
        is_nearer = candidate_squared_distance < held_squared_distance
            || (candidate_squared_distance == held_squared_distance && candidate.value < held.value);
      }
      if (is_nearer) {
        starts.faces[quarter] = candidate;
      }
    }
  }
  return starts;
}

// Says whether an offset lies strictly within `radius_in_cell_widths` of zero on every axis.
FLUIDITY_CPU_AND_GPU inline bool
ComputeIsWithinRadius(Vec3 offset_in_cell_widths, double radius_in_cell_widths) noexcept {
  const bool is_x_within = math::Abs(offset_in_cell_widths.x) < radius_in_cell_widths;
  const bool is_y_within = math::Abs(offset_in_cell_widths.y) < radius_in_cell_widths;
  const bool is_z_within = math::Abs(offset_in_cell_widths.z) < radius_in_cell_widths;
  return is_x_within && is_y_within && is_z_within;
}

// The source faces of a fit so far: the fit's sums and the nearest source face.
struct FitSources {
  LinearFitAccumulator accumulator;
  bool has_nearest_source = false;
  double nearest_squared_distance = 0;  // Cell widths squared.
  std::uint32_t nearest_place = grid::kNoIndex;
  double nearest_velocity = 0;  // m/s.
};

// Adds to `fit_sources` every source face of one search start that lies strictly within `radius_in_cell_widths` of the
// target and, for starts split by quarter, in the start's quarter.
//
// Method: walks a face search from `start_face` out to the radius plus the start's largest offset part from the target
//   (both counted in widths of the target's size level; for a start of another size level the search reads that number
//   in widths of the start's own level, so it is not exact at size steps), skips a source face of a size level more
//   than one from the target's before its offset is computed, streams the kept source faces into the fit in the
//   search's ascending place order (ApplyFitSource), and keeps the nearest one by centre distance, the lowest face
//   place index among equals (compared here, not left to the search order).
// Requires: `start_face` is a face piece of the grid.
FLUIDITY_CPU_AND_GPU inline void ApplySourcesOfStart(
    const grid::GridTables& tables,
    const GridSnapshotOnProcessor& snapshot,
    const FillTarget& target,
    const SearchStarts& starts,
    grid::FacePlaceIndex start_face,
    double radius_in_cell_widths,
    FitSources& fit_sources
) {
  const Vec3 start_offset = ComputeOffsetInCellWidths(tables, target, start_face);
  const double start_slack_in_cell_widths =
      math::Max(math::Abs(start_offset.x), math::Max(math::Abs(start_offset.y), math::Abs(start_offset.z)));
  const int start_quarter = ComputeQuarterOfOffset(start_offset, starts.filled_axis, starts.searched_axis);
  grid::FaceSearch search =
      grid::BuildFaceSearch(tables, start_face, radius_in_cell_widths + start_slack_in_cell_widths);
  for (grid::FacePlaceIndex source = grid::FindNextFace(tables, &search); source.value != grid::kNoIndex;
       source = grid::FindNextFace(tables, &search)) {
    if (!ComputeIsSourceOnSide(snapshot, target.was_solved, target.side, source.value)) {
      continue;
    }
    if (!ComputeIsFaceWithinOneSizeLevel(tables, target, source)) {
      continue;
    }
    const Vec3 offset_in_cell_widths = ComputeOffsetInCellWidths(tables, target, source);
    if (!ComputeIsWithinRadius(offset_in_cell_widths, radius_in_cell_widths)) {
      continue;
    }
    const int source_quarter = ComputeQuarterOfOffset(offset_in_cell_widths, starts.filled_axis, starts.searched_axis);
    if (starts.is_split_by_quarter && source_quarter != start_quarter) {
      continue;
    }
    ApplyFitSource(fit_sources.accumulator, offset_in_cell_widths, snapshot.velocity[source.value]);
    const double squared_distance = math::Dot(offset_in_cell_widths, offset_in_cell_widths);
    const bool is_nearer = squared_distance < fit_sources.nearest_squared_distance
        || (squared_distance == fit_sources.nearest_squared_distance && source.value < fit_sources.nearest_place);
    if (!fit_sources.has_nearest_source || is_nearer) {
      fit_sources.has_nearest_source = true;
      fit_sources.nearest_squared_distance = squared_distance;
      fit_sources.nearest_place = source.value;
      fit_sources.nearest_velocity = snapshot.velocity[source.value];
    }
  }
}

// Steps 2 and 3 of the fill, for the faces of one axis: the velocity along that axis at the target, from the source
// faces near it.
//
// Method: for each radius in ComputeFillRadiusInCells order, adds the source faces of every start of `starts`
//   (ApplySourcesOfStart) and returns the fitted value at the first radius whose fit has full rank. The fit order is
//   the start's quarter, then the search's ascending place order; the order changes the result only by rounding. When
//   no radius has full rank, copies the nearest source face of the largest radius, or else the solid's velocity along
//   the axis, or else finds nothing.
//   Own axis: the one start is the filled face itself, so the search is exact. Another axis: the four quarter starts
//   (FindQuarterStarts) see every source face within the radius, 4 included, when all are of the target's size level.
//   At size steps they can miss some (see the disabled size-step test in grid_snapshot.test.cc).
// Requires: `starts` is from FindQuarterStarts or has the filled face at entry 0 and kNoIndex elsewhere; a start is a
//   face piece of the grid or kNoIndex, which runs no search.
FLUIDITY_CPU_AND_GPU inline AxisFill ComputeAxisFill(
    const grid::GridTables& tables,
    const GridSnapshotOnProcessor& snapshot,
    const FillTarget& target,
    const SearchStarts& starts,
    const SolidAtFace& solid,
    Axis axis
) {
  FitSources fit_sources;
  for (int try_index = 0; try_index < kFillRadiusTries; ++try_index) {
    const double radius_in_cell_widths = ComputeFillRadiusInCells(try_index);
    fit_sources = FitSources{};
    for (const grid::FacePlaceIndex start_face : starts.faces) {
      if (start_face.value != grid::kNoIndex) {
        ApplySourcesOfStart(tables, snapshot, target, starts, start_face, radius_in_cell_widths, fit_sources);
      }
    }
    const LinearFit fit = SolveLinearFit(fit_sources.accumulator);
    if (fit.has_full_rank) {
      return {.velocity = fit.value, .kind = FillKind::kFitted, .is_found = true};
    }
  }
  if (fit_sources.has_nearest_source) {
    return {.velocity = fit_sources.nearest_velocity, .kind = FillKind::kNearestSource, .is_found = true};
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
  detail::SearchStarts own_axis_starts;
  own_axis_starts.faces[0] = face;
  const detail::AxisFill own_axis_fill =
      detail::ComputeAxisFill(tables, snapshot, target, own_axis_starts, solid, axis);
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
      const detail::SearchStarts other_axis_starts = detail::FindQuarterStarts(tables, target, face, axis, other_axis);
      const detail::AxisFill other_axis_fill =
          detail::ComputeAxisFill(tables, snapshot, target, other_axis_starts, solid, other_axis);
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
