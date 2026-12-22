// The linear change of a face velocity through four nearby positions, and the choice of the four.
//
// Purpose: give a fitted shear point the coefficients of the velocity change around a cell centre: four face pieces
//   (or three and the cell's solid point), picked from the candidates near the centre, and the exact linear fit
//   through them, the same on the CPU and the GPU.
//
// Idea: a fit through four positions that nearly lie in one plane or on one line gives a wild change. So the four
//   are picked one at a time, each the nearest candidate that is independent enough of those already picked. The base
//   is the nearest candidate. The first is the nearest one at least 0.01 cell widths from the base. The second is the
//   nearest whose direction from the base is not nearly the first's. The third is the nearest that is not nearly in
//   the plane of the base, first and second. Nearest means the smallest sort key, and the lower face place index
//   wins a tie, so every thread and every processor picks alike. Offsets are in cell widths in every test, so the
//   tests mean the same in a small cell and in a big one. A solid point is sorted by where its solid surface is, and
//   fitted where its slip length moved it to: the slip length changes the value the fit reads at the point, and
//   must not change which positions are picked.
//   Precision: the plain double formulas, in the order of the code. The reference
//   reference/viscosity/fitted_change.py solves the same fit exactly; the coefficients agree to about 1e-9 of the
//   largest one for independent enough sets.
//
// Words:
//   offset      a position minus the cell centre, in cell widths
//   sort key    the squared distance that orders the candidates, in cell widths squared
//   base        the first pick, the nearest candidate
//   pick        one of the four positions the fit goes through
//
// Owns:    kFitReach, kFitIndependence, kMaxFitPositions, NearbyFacePosition, FittedChange, ComputeFittedChange,
//          ComputeFittedChangeFrom
// Uses:    Vec3, math::Dot, math::Cross, math::Abs (base/vec3.h, base/scalar_math.h), FaceCoefficient
//          (viscosity/deformation_rate.h), ViscosityError (viscosity/viscosity_error.h), FacePlaceIndex, kNoIndex
//          (grid/grid_ids.h), kMaxNearbyFaces, kWeightCurveReach (grid/weight_curve.h),
//          FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h)
// Used by: the rate point steps of the fitted shear point
// Read:    docs/method-paper/fluidity-method.typ <sec-viscosity-rate-points>

#pragma once

#include <cstdint>

#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/weight_curve.h"
#include "fluidity/viscosity/deformation_rate.h"
#include "fluidity/viscosity/viscosity_error.h"

namespace fluidity::viscosity {

inline constexpr double kFitReach = 1.5;  // Cell widths, equal to grid::kWeightCurveReach.
static_assert(kFitReach == grid::kWeightCurveReach);

// Cell widths, or cell widths squared or cubed for the squared distance, the squared cross product and the triple
// product it is compared with. `main:native/src/liquid_adaptive_step_3d.cc:132`.
inline constexpr double kFitIndependence = 1.0e-4;

// The most positions one fit reads: every face grid::FindNearbyFaces can list, and the cell's solid point.
inline constexpr int kMaxFitPositions = grid::kMaxNearbyFaces + 1;  // 217.

// One position the fit may read. 40 bytes.
struct NearbyFacePosition {
  grid::FacePlaceIndex face_piece_index{};  // Or grid::kNoIndex for a solid surface point with a known velocity.
  Vec3 offset{};  // Cell widths, from the cell centre. The fit and its tests read it.
  // Cell widths squared, the sort key: |offset|^2 for a face; for the solid point, the squared offset of its surface
  // point before the slip length moves it, so a slip length does not push it out of the four picks.
  double sort_key = 0;
};
static_assert(sizeof(NearbyFacePosition) == 40);

// The change of a face velocity with position: for axis a, the four picks' coefficients c with
// d(velocity)/d(axis a) = sum of c x velocity at the pick.
struct FittedChange {
  // per_axis[a][0] is the base, then the first, second and third pick. The coefficients of one axis add up to 0.
  // NOLINTNEXTLINE(modernize-avoid-c-arrays): a plain array, since GPU code cannot call std::array's member functions.
  FaceCoefficient per_axis[3][4];  // d(face velocity)/d(axis), four coefficients each, 1/m.
};

namespace fitted_change_detail {

// Says whether `candidate` comes before `best` in the sorted order: the smaller sort key, and for equal keys the lower
// face place index (grid::kNoIndex, the solid point, is the highest).
FLUIDITY_CPU_AND_GPU inline bool ComesBefore(const NearbyFacePosition& candidate, const NearbyFacePosition& best) {
  if (candidate.sort_key != best.sort_key) {
    return candidate.sort_key < best.sort_key;
  }
  return candidate.face_piece_index.value < best.face_piece_index.value;
}

// Which test a candidate must pass to be picked after the base.
enum class IndependenceTest : std::uint8_t {
  kDistance,  // |offset|^2, the squared distance from the base.
  kCrossProduct,  // |reference x offset|^2, with the first pick's offset from the base as the reference.
  kTripleProduct,  // |reference . offset|, with the normal of the plane through the base, first and second picks.
};

// The measure a candidate offset from the base (cell widths) has under `test`; it passes when the measure is at least
// kFitIndependence.
FLUIDITY_CPU_AND_GPU inline double
ComputeIndependenceMeasure(IndependenceTest test, Vec3 reference, Vec3 offset_from_base) {
  if (test == IndependenceTest::kDistance) {
    return math::Dot(offset_from_base, offset_from_base);
  }
  if (test == IndependenceTest::kCrossProduct) {
    const Vec3 cross_product = math::Cross(reference, offset_from_base);
    return math::Dot(cross_product, cross_product);
  }
  return math::Abs(math::Dot(reference, offset_from_base));
}

// The x, y or z of a vector, for axis 0, 1 or 2.
FLUIDITY_CPU_AND_GPU inline double ComputeAxisValue(Vec3 vector, int axis) {
  if (axis == 0) {
    return vector.x;
  }
  return axis == 1 ? vector.y : vector.z;
}

// One pick: the position, and its offset from the base (cell widths).
struct Pick {
  bool is_found;
  NearbyFacePosition position;
  Vec3 offset_from_base;
};

// Finds the smallest (sort key, face place index) among the candidates that pass `test`: the first of the sorted order
// that passes. is_found is false when none passes.
template <typename ReadPosition>
FLUIDITY_CPU_AND_GPU inline Pick
FindPick(int position_count, ReadPosition read_position, Vec3 base_offset, IndependenceTest test, Vec3 reference) {
  Pick pick{};
  for (int index = 0; index < position_count; ++index) {
    const NearbyFacePosition candidate = read_position(index);
    const Vec3 candidate_offset = candidate.offset - base_offset;
    if (ComputeIndependenceMeasure(test, reference, candidate_offset) < kFitIndependence) {
      continue;
    }
    if (!pick.is_found || ComesBefore(candidate, pick.position)) {
      pick = {.is_found = true, .position = candidate, .offset_from_base = candidate_offset};
    }
  }
  return pick;
}

// Reads position `index` of an array.
struct ArrayReader {
  const NearbyFacePosition* positions;

  FLUIDITY_CPU_AND_GPU NearbyFacePosition operator()(int index) const {
    return positions[index];
  }
};

}  // namespace fitted_change_detail

// The form the rate point steps call: position i (0 <= i < position_count) is read_position(i), a
// NearbyFacePosition, so a thread holds its grid::NearbyFaceList (888 bytes) and the solid point, never an array of
// kMaxFitPositions positions (8,680 bytes).
//
// Picks four positions and fits the exact linear change through them. This is the choice of
// `main:native/src/liquid_adaptive_step_3d.cc:98-173`, with the offsets in cell widths: candidates sorted by sort_key,
// ties by lower face place index (a solid point, grid::kNoIndex, after every face of the same key); the base is the
// first; the first pick is the first candidate whose squared distance from the base is at least kFitIndependence;
// the second the first whose squared cross product with the first pick's offset (both from the base) is at least
// kFitIndependence; the third the first whose triple product with those two offsets is at least kFitIndependence in
// magnitude. Each pick is the smallest (sort_key, face place index) among the candidates that pass its test, which
// is the first such candidate of the sorted order, so nothing is sorted and the four, and every bit of the result,
// equal ComputeFittedChange's.
//
// The coefficients: with d1, d2, d3 the picks' offsets from the base, n = d1 x d2 and det = n . d3, the change along
// axis a is the sum over the three picks of (d2 x d3, d3 x d1, d1 x d2)[a] / det / cell_width times the pick's
// velocity minus the base's. The base's coefficient is minus the sum of the other three, added in pick order.
//
// Requires: cell_width (m) > 0 and finite; offsets and sort keys finite; fitted_change not null; read_position
//   callable on 0 <= i < position_count. Equal positions in the list are not checked.
// Fails:    kTooFewNearbyFaces when no base or no pick passes its test; kInternalFault when position_count is outside
//   [0, kMaxFitPositions] (no input produces it: a list holds at most kMaxFitPositions - 1 faces and one solid point).
// Output:   *fitted_change is written on success only; on failure it keeps its bytes.
template <typename ReadPosition>
FLUIDITY_CPU_AND_GPU ViscosityError ComputeFittedChangeFrom(
    int position_count,
    ReadPosition read_position,
    double cell_width,
    FittedChange* fitted_change
) {
  // Step 1: a count no list gives is a fault; no position at all is too few.
  if (position_count < 0 || position_count > kMaxFitPositions) {
    return ViscosityError::kInternalFault;
  }
  if (position_count == 0) {
    return ViscosityError::kTooFewNearbyFaces;
  }
  // Step 2: the base is the first of the sorted order, the smallest (sort key, face place index).
  NearbyFacePosition base = read_position(0);
  for (int index = 1; index < position_count; ++index) {
    const NearbyFacePosition candidate = read_position(index);
    if (fitted_change_detail::ComesBefore(candidate, base)) {
      base = candidate;
    }
  }
  // Step 3: the first pick, the smallest passing |offset - base offset|^2 >= kFitIndependence.
  const Vec3 no_reference = {.x = 0.0, .y = 0.0, .z = 0.0};
  const fitted_change_detail::Pick first = fitted_change_detail::FindPick(
      position_count,
      read_position,
      base.offset,
      fitted_change_detail::IndependenceTest::kDistance,
      no_reference
  );
  if (!first.is_found) {
    return ViscosityError::kTooFewNearbyFaces;
  }
  // Step 4: the second pick, the smallest passing |first offset x offset|^2 >= kFitIndependence.
  const fitted_change_detail::Pick second = fitted_change_detail::FindPick(
      position_count,
      read_position,
      base.offset,
      fitted_change_detail::IndependenceTest::kCrossProduct,
      first.offset_from_base
  );
  if (!second.is_found) {
    return ViscosityError::kTooFewNearbyFaces;
  }
  // Step 5: the third pick, the smallest passing |normal . offset| >= kFitIndependence, the normal of the plane
  // through the base, first and second.
  const Vec3 plane_normal = math::Cross(first.offset_from_base, second.offset_from_base);
  const fitted_change_detail::Pick third = fitted_change_detail::FindPick(
      position_count,
      read_position,
      base.offset,
      fitted_change_detail::IndependenceTest::kTripleProduct,
      plane_normal
  );
  if (!third.is_found) {
    return ViscosityError::kTooFewNearbyFaces;
  }
  // Step 6: the exact linear fit. The coefficient of pick k along axis a is column_k[a] / determinant / cell_width,
  // the columns being the cross products that make up the inverse of the matrix of the three offsets from the base.
  const double inverse_determinant_per_metre = (1.0 / math::Dot(plane_normal, third.offset_from_base)) / cell_width;
  const Vec3 second_cross_third = math::Cross(second.offset_from_base, third.offset_from_base);
  const Vec3 third_cross_first = math::Cross(third.offset_from_base, first.offset_from_base);
  const grid::FacePlaceIndex base_face = base.face_piece_index;
  const grid::FacePlaceIndex first_face = first.position.face_piece_index;
  const grid::FacePlaceIndex second_face = second.position.face_piece_index;
  const grid::FacePlaceIndex third_face = third.position.face_piece_index;
  FittedChange result{};
  for (int axis = 0; axis < 3; ++axis) {
    const double first_coefficient =
        fitted_change_detail::ComputeAxisValue(second_cross_third, axis) * inverse_determinant_per_metre;
    const double second_coefficient =
        fitted_change_detail::ComputeAxisValue(third_cross_first, axis) * inverse_determinant_per_metre;
    const double third_coefficient =
        fitted_change_detail::ComputeAxisValue(plane_normal, axis) * inverse_determinant_per_metre;
    double base_coefficient = 0.0;
    base_coefficient -= first_coefficient;
    base_coefficient -= second_coefficient;
    base_coefficient -= third_coefficient;
    result.per_axis[axis][0] = {.face_piece_index = base_face, .coefficient = base_coefficient};
    result.per_axis[axis][1] = {.face_piece_index = first_face, .coefficient = first_coefficient};
    result.per_axis[axis][2] = {.face_piece_index = second_face, .coefficient = second_coefficient};
    result.per_axis[axis][3] = {.face_piece_index = third_face, .coefficient = third_coefficient};
  }
  // Step 7: write the output.
  *fitted_change = result;
  return ViscosityError::kNone;
}

// Picks four of the positions and fits the exact linear change through them, as ComputeFittedChangeFrom does, which
// it calls with position i read from positions[i]. The coefficients and the picks are those of the reader form, bit
// for bit.
//
// The candidates are grid::FindNearbyFaces's for the axis at the cell centre: the face pieces of the cell or of a
// cell touching it, whose size level is the cell's minus 1, the same or plus 1, and whose centre x_f satisfies
// -1.5 h < x_f - x_p <= 1.5 h on each axis, tested in whole quarter widths (grid/nearby_face_weights.h); each enters at
// its liquid_covered_open_centre; the rate point steps pass only the faces rule M of D5 step 3 reads (solved faces and
// solid-flow faces), so a face in air, in a solid or on a free solid never enters. Not as main: main scanned every open
// face of the grid, of any size level, with the closed window |x_f - x_p| <= 1.5 h
// (`main:native/src/liquid_adaptive_step_3d.cc:112-125`); the sets differ at a face exactly 1.5 h on the low side of
// the point on an axis and at faces two size levels away.
//
// Requires: positions holds position_count entries unless position_count is 0 (then it may be null); the rest as
//   ComputeFittedChangeFrom.
// Fails:    as ComputeFittedChangeFrom: kTooFewNearbyFaces when no four exist; kInternalFault when position_count is
//   outside [0, kMaxFitPositions]. *fitted_change keeps its bytes on failure.
FLUIDITY_CPU_AND_GPU inline ViscosityError ComputeFittedChange(
    const NearbyFacePosition* positions,
    int position_count,
    double cell_width,
    FittedChange* fitted_change
) {
  return ComputeFittedChangeFrom(
      position_count,
      fitted_change_detail::ArrayReader{.positions = positions},
      cell_width,
      fitted_change
  );
}

}  // namespace fluidity::viscosity
