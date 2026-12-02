// What the grid says at one particle after a step's solves.
//
// Purpose: declare the record that the grid-to-particle stage writes for each particle, and the reasons that make a
//   particle follow the grid velocity alone.
//
// Idea: after the solves, a particle takes the grid velocity at its position. It also keeps part of its own motion,
//   the velocity it had beyond what the grid gave it before the forces. When the nearby faces cannot hold that, the
//   particle follows the grid only, and GridOnlyReason says why. Both the grid-to-particle stage and the mixing of
//   particle velocity read this record, so the types are shared by both processors.
//
// Words:
//   own motion  a particle's velocity minus the grid velocity at its position before the forces
//   grid only  a particle that follows the grid velocity and keeps no own motion
// Owns:    GridOnlyReason, kGridOnlyReasonCount, GridAtParticle, ComputeGridAtParticle; and, for this header's
//          function only, detail::FaceRead, detail::SnapshotEntries, detail::ReadFaceValue, detail::ApplyAxisValue
// Uses:    FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h), Axis (base/axis.h), Vec3 (base/vec3.h), Mat3, math::IsFinite
//          (base/mat3.h), math::IsFinite (base/scalar_math.h), PlateSide (contact/solid_shapes.h), GridError
//          (grid/grid_error.h), FacePlaceIndex (grid/grid_ids.h), GridTables (grid/grid_tables.h), FindNearbyFaces,
//          ToMaskOfAll, ComputeNearbyFaceWeights, ComputeFaceWeight, NearbyFaceFit (grid/nearby_face_weights.h),
//          FillKind, FaceValueKind, SidesAtFace, FilledVelocity, FilledVelocitiesAtFace (transfer/face_value_types.h),
//          ComputeIsSourceOnSide (transfer/fill_face.h), GridSnapshotOnProcessor (transfer/on_processor_views.h),
//          kMaxSidesAtFace (transfer/transfer_settings.h), TransferError (transfer/transfer_error.h),
//          ApplySpreadInverse (transfer/velocity_fit.h), kHasOwnMotion (particles/particle_fields.h)
// Used by: the grid-to-particle stage and the mixing of particle velocity (transfer/)
// Read:    docs/method-paper/fluidity-method.typ <sec-transfer>

#pragma once

#include <cstdint>

#include "fluidity/base/axis.h"
#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/base/mat3.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/nearby_face_weights.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/transfer/face_value_types.h"
#include "fluidity/transfer/fill_face.h"
#include "fluidity/transfer/on_processor_views.h"
#include "fluidity/transfer/transfer_error.h"
#include "fluidity/transfer/transfer_settings.h"
#include "fluidity/transfer/velocity_fit.h"

namespace fluidity::transfer {

// Why a particle follows the grid velocity only. The first reason that applies, in this order.
enum class GridOnlyReason : std::uint8_t {
  kNone,
  kNewParticle,  // Added this step: it has no own motion yet.
  kTooFewParticlesNearby,  // A nearby face has too few particles in either snapshot.
  kFilledWithoutFitBeforeForces,  // A nearby filled face is kNearestSource or kSolidVelocity.
  kFilledWithoutFitAfterPressure,
  kSpreadNotInvertible,  // The nearby faces do not span three directions on some axis.
};
inline constexpr int kGridOnlyReasonCount = 6;

// What the grid gives one particle. Zero bytes when built; the step reuses the buffer, so an entry the step did not
// write holds an earlier step's values.
struct GridAtParticle {
  Vec3 grid_velocity_at_particle{};  // m/s, after pressure.
  // m/s. Particle velocity minus grid velocity before forces at the particle. Zero when grid_only_reason is not kNone.
  Vec3 own_motion{};
  // 1/s. Best linear fit of the nearby after-pressure face velocities. Papers: APIC matrix C. Zero when not carried.
  Mat3 fitted_velocity_change{};
  // 1/s. Derivative of the interpolated after-pressure velocity. Papers: velocity gradient L.
  Mat3 exact_velocity_change{};
  GridOnlyReason grid_only_reason = GridOnlyReason::kNone;
  bool carries_fitted_change = false;  // False when the reason is not kNone.
};
static_assert(sizeof(GridAtParticle) == 200, "the CPU and the GPU read one layout of GridAtParticle, 200 bytes");

namespace detail {

// The value a particle reads at one face in one snapshot, and how it was found.
struct FaceRead {
  double velocity;  // m/s, along the face's axis.
  FillKind kind;  // kNotNeeded when the particle reads the face's own value.
};

// Which entries of a snapshot a particle reads at a face it cannot read directly.
enum class SnapshotEntries : std::uint8_t {
  kFromAllSources,  // `filled`.
  kFromSolvedSources,  // `filled_from_solved`, which also holds the face's own value for a solved face.
};

// Gives the value a particle on `particle_side` reads at the face `place` of `snapshot`.
//
// Method: the particle's side is looked up first among the face's recorded sides, `recorded_sides.side[0 .. count)`;
//   an empty entry past `count` never matches, not even for a particle with no plate side. Then, with kFromAllSources,
//   a face that is a source face of the side is read directly from `velocity`, which is valid in every block, else
//   from the entry of `filled` of the side's number. With kFromSolvedSources the entry of `filled_from_solved` of the
//   side's number is always read: it holds the face's own velocity for a solved source face. The entry of side number
//   i is the one for `recorded_sides.side[i]`.
// Requires: `recorded_sides` is the face's sides_reaching, from the try both snapshots were saved from.
// Fails: *error is kNone on success.
//        kFaceCannotBeFilled  kFromSolvedSources and the entry is kNoSolvedSource
//        kInternalFault       the face has no recorded side equal to the particle's: the snapshot was not made from
//                             this particle
FLUIDITY_CPU_AND_GPU inline FaceRead ReadFaceValue(
    const GridSnapshotOnProcessor& snapshot,
    SnapshotEntries entries_to_read,
    std::uint32_t place,
    contact::PlateSide particle_side,
    const SidesAtFace& recorded_sides,
    TransferError* error
) noexcept {
  *error = TransferError::kNone;
  int side_number = -1;
  const int recorded_count = recorded_sides.count;
  const int checked_count = recorded_count < kMaxSidesAtFace ? recorded_count : kMaxSidesAtFace;
  for (int side_entry = 0; side_entry < checked_count; ++side_entry) {
    if (recorded_sides.side[side_entry] == particle_side) {
      side_number = side_entry;
      break;
    }
  }
  if (side_number < 0) {
    *error = TransferError::kInternalFault;
    return {.velocity = 0.0, .kind = FillKind::kNotNeeded};
  }
  const bool is_all_sources = entries_to_read == SnapshotEntries::kFromAllSources;
  if (is_all_sources && ComputeIsSourceOnSide(snapshot, nullptr, particle_side, place)) {
    return {.velocity = snapshot.velocity[place], .kind = FillKind::kNotNeeded};
  }
  const FilledVelocitiesAtFace* entries = is_all_sources ? snapshot.filled : snapshot.filled_from_solved;
  const FilledVelocity& entry = entries[place].at_side[side_number];
  if (!is_all_sources && entry.kind == FillKind::kNoSolvedSource) {
    *error = TransferError::kFaceCannotBeFilled;
  }
  return {.velocity = entry.velocity, .kind = entry.kind};
}

// Sets one entry of `vector`: 0 is x, 1 is y, 2 is z.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters): an axis number and a value, in the order of the call.
FLUIDITY_CPU_AND_GPU inline void ApplyAxisValue(Vec3& vector, int axis_number, double value) noexcept {
  if (axis_number == 0) {
    vector.x = value;
  } else if (axis_number == 1) {
    vector.y = value;
  } else {
    vector.z = value;
  }
}

}  // namespace detail

// Computes what the two snapshots say at one particle: the grid velocity after pressure at its position, its own
// motion, the fitted and the exact velocity change, and why it follows the grid only, if it does.
//
// Method: steps 2 to 7 of the procedure <proc-grid-to-particles> of the method paper; step 1, the checks of the
//   inputs, belongs to the stage. For each axis, in the order X, Y, Z: step 2 takes all the nearby faces of the
//   position with their weights (no face is left out); step 3 reads the value of each face with positive weight in
//   both snapshots (ReadFaceValue; a particle in a solved cell reads the solved-only entries after pressure); step 4
//   forms the two weighted means and, from the values minus their mean, the moment of offset times value and the
//   exact change, in list order; step 5 applies the grid's inverse spread to each moment (in SI, the grid returns
//   1/m^2) when the fit is kFull, else keeps the plain means; step 6 subtracts the fit dotted with the mean offset
//   from each mean, which brings a linear field back exactly at the particle; step 7 finds the first reason that
//   applies and, with one, zeroes the own motion and the fitted change. A face of weight 0 (exactly 1.5 widths away)
//   is not read: it has no value and adds nothing.
// Units: m, m/s and s, world frame.
// Order: the reasons, in enum order. A face counts as "nearby" for a reason when its weight is positive.
// Example: in the interior of one size level with the same field a + B x in both snapshots, a particle with velocity
//   a + B x_p gets grid_velocity_at_particle = a + B x_p, own_motion 0, fitted and exact change B, reason kNone.
// Requires: `tables`, both snapshots and `cell_was_solved` (when not null) belong to one grid version and one
//   processor; `cell_was_solved` has one entry per cell place and is null only when no solve wrote the set;
//   `after_pressure.filled_from_solved` is not null when `cell_was_solved` is not null; `sides_reaching` has one entry
//   per face place, the sides of the try that both snapshots were saved from; `error` is not null; `failing_face` is
//   null or valid.
// Fails: *error is kNone on success.
//        kFaceCannotBeFilled  a particle in a solved cell reads a face whose solved-only entry is kNoSolvedSource
//                             (*failing_face is that face)
//        kInternalFault       the position is outside every active cell, or a nearby face has none of its recorded
//                             sides (`sides_reaching`) equal to the particle's side, a particle with no plate
//                             included (*failing_face is that face)
//        kNotFinite           a result is not finite
//        On failure the returned record means nothing.
// Read: docs/method-paper/fluidity-method.typ <sec-grid-to-particles>, <proc-grid-to-particles>, <eq-fit>,
//       <eq-exact-change>
// NOLINTBEGIN(readability-function-cognitive-complexity): the steps share a dozen locals; one function per step would
// pass them all.
FLUIDITY_CPU_AND_GPU inline GridAtParticle ComputeGridAtParticle(
    const grid::GridTables& tables,
    const GridSnapshotOnProcessor& before_forces,
    const GridSnapshotOnProcessor& after_pressure,
    const std::uint8_t* cell_was_solved,
    const SidesAtFace* sides_reaching,
    Vec3 position,
    contact::PlateSide particle_side,
    Vec3 velocity,
    std::uint8_t flags,
    TransferError* error,
    grid::FacePlaceIndex* failing_face = nullptr
) noexcept {
  *error = TransferError::kNone;
  GridAtParticle result{};
  Vec3 grid_velocity_after{};
  Vec3 grid_velocity_before{};
  Vec3 fitted_change_of_axis[3] = {};  // NOLINT(modernize-avoid-c-arrays): GPU code cannot call std::array's members.
  Vec3 exact_change_matrix_of_axis[3] = {};  // NOLINT(modernize-avoid-c-arrays): as above.
  bool has_too_few_particles = false;
  bool has_filled_without_fit_before = false;
  bool has_filled_without_fit_after = false;
  bool has_spread_not_invertible = false;
  detail::SnapshotEntries entries_after = detail::SnapshotEntries::kFromAllSources;
  for (int axis_number = 0; axis_number < 3; ++axis_number) {
    // Step 2: the nearby faces and their weights, none left out.
    grid::GridError grid_error = grid::GridError::kNone;
    const grid::NearbyFaceList face_list = grid::FindNearbyFaces(
        tables,
        position,
        static_cast<Axis>(axis_number),
        grid::CellBlockIndex{.value = grid::kNoIndex},
        &grid_error
    );
    if (grid_error != grid::GridError::kNone) {
      *error = TransferError::kInternalFault;
      return result;
    }
    if (axis_number == 0 && cell_was_solved != nullptr && cell_was_solved[face_list.cell.value] != 0) {
      entries_after = detail::SnapshotEntries::kFromSolvedSources;
    }
    const grid::NearbyFaceWeights face_weights =
        grid::ComputeNearbyFaceWeights(tables, face_list, position, grid::ToMaskOfAll(face_list));

    // Steps 3 and 4: the values of the faces and the two weighted means.
    double mean_before = 0.0;
    double mean_after = 0.0;
    for (int face_number = 0; face_number < face_list.count; ++face_number) {
      const grid::FaceWeight face_weight = grid::ComputeFaceWeight(tables, face_weights, face_number);
      if (!(face_weight.weight > 0.0)) {
        continue;
      }
      const std::uint32_t place = face_list.faces[face_number].value;
      const SidesAtFace& recorded_sides = sides_reaching[place];
      TransferError read_error = TransferError::kNone;
      const detail::FaceRead read_before = detail::ReadFaceValue(
          before_forces,
          detail::SnapshotEntries::kFromAllSources,
          place,
          particle_side,
          recorded_sides,
          &read_error
      );
      if (read_error == TransferError::kNone) {
        const detail::FaceRead read_after =
            detail::ReadFaceValue(after_pressure, entries_after, place, particle_side, recorded_sides, &read_error);
        mean_after += face_weight.weight * read_after.velocity;
        has_filled_without_fit_after = has_filled_without_fit_after || read_after.kind == FillKind::kNearestSource
            || read_after.kind == FillKind::kSolidVelocity;
      }
      if (read_error != TransferError::kNone) {
        *error = read_error;
        if (failing_face != nullptr) {
          *failing_face = face_list.faces[face_number];
        }
        return result;
      }
      mean_before += face_weight.weight * read_before.velocity;
      has_filled_without_fit_before = has_filled_without_fit_before || read_before.kind == FillKind::kNearestSource
          || read_before.kind == FillKind::kSolidVelocity;
      has_too_few_particles = has_too_few_particles
          || before_forces.value_kind[place] == FaceValueKind::kTooFewParticles
          || after_pressure.value_kind[place] == FaceValueKind::kTooFewParticles;
    }
    // The values are centred on their mean first: the fit then does not magnify the rounding of the offsets by the
    // size of the field (grid/nearby_face_weights.h, "What rounding allows for a fit of values").
    // The first loop returned on any read error, so every read in this loop succeeds.
    Vec3 moment_before{};
    Vec3 moment_after{};
    Vec3 exact_change_of_axis{};
    for (int face_number = 0; face_number < face_list.count; ++face_number) {
      const grid::FaceWeight face_weight = grid::ComputeFaceWeight(tables, face_weights, face_number);
      if (!(face_weight.weight > 0.0)) {
        continue;
      }
      const std::uint32_t place = face_list.faces[face_number].value;
      const SidesAtFace& recorded_sides = sides_reaching[place];
      TransferError read_error = TransferError::kNone;
      const detail::FaceRead read_before = detail::ReadFaceValue(
          before_forces,
          detail::SnapshotEntries::kFromAllSources,
          place,
          particle_side,
          recorded_sides,
          &read_error
      );
      const detail::FaceRead read_after =
          detail::ReadFaceValue(after_pressure, entries_after, place, particle_side, recorded_sides, &read_error);
      const double centred_before = read_before.velocity - mean_before;
      const double centred_after = read_after.velocity - mean_after;
      moment_before = moment_before + ((face_weight.weight * centred_before) * face_weight.offset_from_mean);
      moment_after = moment_after + ((face_weight.weight * centred_after) * face_weight.offset_from_mean);
      exact_change_of_axis = exact_change_of_axis + (centred_after * face_weight.weight_change);
    }
    exact_change_matrix_of_axis[axis_number] = exact_change_of_axis;

    // Steps 5 and 6: the fit, and the means corrected by the mean offset.
    double velocity_after = mean_after;
    double velocity_before = mean_before;
    if (face_weights.fit == grid::NearbyFaceFit::kFull) {
      const Vec3 fitted_after = ApplySpreadInverse(face_weights.inverse_weighted_spread, moment_after);
      const Vec3 fitted_before = ApplySpreadInverse(face_weights.inverse_weighted_spread, moment_before);
      fitted_change_of_axis[axis_number] = fitted_after;
      velocity_after = mean_after - math::Dot(fitted_after, face_weights.mean_offset);
      velocity_before = mean_before - math::Dot(fitted_before, face_weights.mean_offset);
    } else {
      has_spread_not_invertible = true;
    }
    detail::ApplyAxisValue(grid_velocity_after, axis_number, velocity_after);
    detail::ApplyAxisValue(grid_velocity_before, axis_number, velocity_before);
  }

  // Step 7: the first reason that applies, and the own motion.
  GridOnlyReason reason = GridOnlyReason::kNone;
  if ((flags & particles::kHasOwnMotion) == 0) {
    reason = GridOnlyReason::kNewParticle;
  } else if (has_too_few_particles) {
    reason = GridOnlyReason::kTooFewParticlesNearby;
  } else if (has_filled_without_fit_before) {
    reason = GridOnlyReason::kFilledWithoutFitBeforeForces;
  } else if (has_filled_without_fit_after) {
    reason = GridOnlyReason::kFilledWithoutFitAfterPressure;
  } else if (has_spread_not_invertible) {
    reason = GridOnlyReason::kSpreadNotInvertible;
  }
  result.grid_velocity_at_particle = grid_velocity_after;
  result.exact_velocity_change = {
      .xx = exact_change_matrix_of_axis[0].x,
      .xy = exact_change_matrix_of_axis[0].y,
      .xz = exact_change_matrix_of_axis[0].z,
      .yx = exact_change_matrix_of_axis[1].x,
      .yy = exact_change_matrix_of_axis[1].y,
      .yz = exact_change_matrix_of_axis[1].z,
      .zx = exact_change_matrix_of_axis[2].x,
      .zy = exact_change_matrix_of_axis[2].y,
      .zz = exact_change_matrix_of_axis[2].z,
  };
  result.grid_only_reason = reason;
  if (reason == GridOnlyReason::kNone) {
    result.own_motion = velocity - grid_velocity_before;
    result.fitted_velocity_change = {
        .xx = fitted_change_of_axis[0].x,
        .xy = fitted_change_of_axis[0].y,
        .xz = fitted_change_of_axis[0].z,
        .yx = fitted_change_of_axis[1].x,
        .yy = fitted_change_of_axis[1].y,
        .yz = fitted_change_of_axis[1].z,
        .zx = fitted_change_of_axis[2].x,
        .zy = fitted_change_of_axis[2].y,
        .zz = fitted_change_of_axis[2].z,
    };
    result.carries_fitted_change = true;
  }
  const bool is_result_finite = math::IsFinite(result.grid_velocity_at_particle) && math::IsFinite(result.own_motion)
      && math::IsFinite(result.fitted_velocity_change) && math::IsFinite(result.exact_velocity_change);
  if (!is_result_finite) {
    *error = TransferError::kNotFinite;
  }
  return result;
}
// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace fluidity::transfer
