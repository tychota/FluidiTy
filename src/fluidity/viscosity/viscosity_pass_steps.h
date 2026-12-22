// The per-item steps of the two viscosity passes and of the power lost: one rate point, one face and one cell block,
// shared by the CPU and the GPU.
//
// Purpose: give the CPU loops, and later the GPU functions, the same code for one item, so both add the same numbers in
//   the same order and write the same bits.
//
// Idea: the viscous operator is two passes. The point pass gives each rate point its scaled rate, the sum over its
//   stored coefficients, in the order of the coefficient array, of coefficient x face velocity: this is
//   sqrt(step duration x point weight) times the plain rate, without the part that known velocities fix. The face
//   pass gives each face its momentum: the face's inertia times its velocity, then, in the order of the list by face
//   (ascending rate point index), the stored coefficient of each point that reads the face times that point's scaled
//   rate. A face with inertia 0 is a given face and its momentum is 0. The power lost to viscosity is the sum over
//   the rate points of weight x rate^2, where the rate adds the known part. Written with the stored numbers it is
//   (scaled rate + sqrt(step duration x weight) x rate_from_solids)^2 / step duration, which needs no division by a
//   scale that can be 0. One cell block adds the powers of its points in the order of the points, one running sum, to
//   one partial; math::TreeSum over the partials in block order gives the total.
//   Example: a point with one stored coefficient 2 on a face of velocity 3 has scaled rate 6; with step duration 0.5
//   and weight 8 its scale is 2, and with rate_from_solids 1 its power is (6 + 2)^2 / 0.5 = 128 = 8 x (3 + 1)^2.
//   Precision: the products and sums are rounded one by one (no fused multiply-add), so the order is part of the
//   result.
//
// Words:
//   scaled rate   the sum of stored coefficient x face velocity of one rate point: sqrt(step duration x weight) times
//                 the plain rate, without rate_from_solids
//   given face    a face whose inertia is 0: it is not solved, and its momentum is 0
// Owns:    kPassPointRates, kPassFaceMomentum, kPassPowerBlocks, ComputeScaledPointRate, ComputeMomentumOfFace,
//          ComputePowerOfPoint, ComputePowerOfBlock, FindBlockOfPoint
// Uses:    FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h), math::Sqrt (base/scalar_math.h), DeformationRatePoint,
//          FaceCoefficient, RatePointUse (viscosity/deformation_rate.h)
// Used by: the viscosity passes (viscosity/viscosity_passes_cpu.cc) and the tests of the steps
// Read:    docs/method-paper/fluidity-method.typ <sec-viscosity-solve>

#pragma once

#include <cstdint>

#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/viscosity/deformation_rate.h"

namespace fluidity::viscosity {

// The pass numbers of the failure order: a failure of the point pass comes before one of the face pass, which comes
// before one of the power lost.
inline constexpr std::uint32_t kPassPointRates = 1;
inline constexpr std::uint32_t kPassFaceMomentum = 2;
inline constexpr std::uint32_t kPassPowerBlocks = 3;

// Computes the scaled rate of one rate point: the sum over its stored coefficients, in the order of the coefficient
// array, of coefficient x face velocity, one running sum from +0.0.
//
// Units: m kg^(1/2) / s, the stored coefficients being in 1/m times sqrt(step duration x weight) and the velocities
//   in m/s.
// Requires: `coefficients` holds the point's entries from point.first_coefficient on, and `face_velocity` holds every
//   face place the entries name. Nothing is written.
FLUIDITY_CPU_AND_GPU inline double ComputeScaledPointRate(
    const DeformationRatePoint& point,
    const FaceCoefficient* coefficients,
    const double* face_velocity
) {
  double scaled_rate = 0.0;
  for (std::int32_t entry = 0; entry < point.coefficient_count; ++entry) {
    const FaceCoefficient& stored = coefficients[point.first_coefficient + entry];
    scaled_rate += stored.coefficient * face_velocity[stored.face_piece_index.value];
  }
  return scaled_rate;
}

// Computes the momentum of one face: 0 for a given face (inertia 0), else the face inertia times the face velocity,
// then the stored coefficient times the scaled rate of each use, in the order of `uses`, in one running sum.
//
// Units: kg m/s for a velocity in m/s and an inertia in kg; the stored coefficients and the scaled rates are as in
//   ComputeScaledPointRate.
// Requires: `uses` holds `use_count` entries, each naming a point of `scaled_point_rate`. Nothing is written.
FLUIDITY_CPU_AND_GPU inline double ComputeMomentumOfFace(
    double face_inertia,
    double face_velocity,
    const RatePointUse* uses,
    std::uint32_t use_count,
    const double* scaled_point_rate
) {
  if (face_inertia == 0.0) {
    return 0.0;
  }
  double momentum = face_inertia * face_velocity;
  for (std::uint32_t use = 0; use < use_count; ++use) {
    momentum += uses[use].coefficient * scaled_point_rate[uses[use].point_index];
  }
  return momentum;
}

// Computes the power one rate point loses: weight x (rate + rate_from_solids)^2, from its scaled rate.
//
// Method: with scale = sqrt(step_duration x weight), the power is (scaled_rate + scale x rate_from_solids)^2 / step
//   duration. A point of weight 0 has scale 0 and stored coefficients 0, so its power is 0.
// Units: W (kg m2 / s3).
// Requires: step_duration above 0.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: the scaled rate and the step duration are different quantities that the call sites name.
FLUIDITY_CPU_AND_GPU inline double
ComputePowerOfPoint(const DeformationRatePoint& point, double scaled_rate, double step_duration) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  const double scale = math::Sqrt(step_duration * point.point_weight);
  const double scaled_total_rate = scaled_rate + (scale * point.rate_from_solids);
  return (scaled_total_rate * scaled_total_rate) / step_duration;
}

// Computes the partial of the power lost of one cell block: the powers of its points, in the order of the points,
// one running sum from +0.0. The block's points are [first_point_of_block[block], first_point_of_block[block + 1]).
//
// Units: W.
// Requires: first_point_of_block holds block + 2 entries, non-decreasing; the points, coefficients and face_velocity
//   as in ComputeScaledPointRate; step_duration above 0. Nothing is written.
FLUIDITY_CPU_AND_GPU inline double ComputePowerOfBlock(
    const std::uint32_t* first_point_of_block,
    std::uint32_t block,
    const DeformationRatePoint* points,
    const FaceCoefficient* coefficients,
    const double* face_velocity,
    double step_duration
) {
  double block_partial = 0.0;
  for (std::uint32_t point = first_point_of_block[block]; point < first_point_of_block[block + 1]; ++point) {
    const double scaled_rate = ComputeScaledPointRate(points[point], coefficients, face_velocity);
    block_partial += ComputePowerOfPoint(points[point], scaled_rate, step_duration);
  }
  return block_partial;
}

// Finds the block that holds rate point `point_index`: the last block whose first point is at or below it.
//
// Example: first_point_of_block {0, 0, 3, 3, 5} (4 blocks): point 0 is in block 1, point 3 in block 3, point 4 in
//   block 3.
// Requires: block_count above 0; first_point_of_block holds block_count + 1 entries, non-decreasing, and point_index
//   is below the last entry.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: the block count and the point index are different quantities that the call sites name.
FLUIDITY_CPU_AND_GPU inline std::uint32_t
FindBlockOfPoint(const std::uint32_t* first_point_of_block, std::uint32_t block_count, std::uint32_t point_index) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  std::uint32_t low = 0;
  std::uint32_t high = block_count;  // The answer is in [low, high).
  while (high - low > 1) {
    const std::uint32_t middle = low + ((high - low) / 2);
    if (first_point_of_block[middle] <= point_index) {
      low = middle;
    } else {
      high = middle;
    }
  }
  return low;
}

}  // namespace fluidity::viscosity
