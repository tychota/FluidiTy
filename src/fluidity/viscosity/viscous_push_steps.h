// The per-item steps of the viscous push on solids: one cell block's partials and one solid's value, shared by the CPU
// and the GPU.
//
// Purpose: give the CPU loop and any GPU function the same code for one item of the push, so both add the same numbers
//   in the same order and write the same bits.
//
// Idea: the liquid pushes a solid with -dt R^T E_s^T W (E x + g): for each rate point that stores the solid, the six
//   stored coefficients R (scaled by sqrt(step duration x weight)) times the point's scaled rate with its known part,
//   sqrt(step duration x weight) (E x + g), added up over the points and negated. The first three numbers of R
//   give the force and the last three the torque about the solid's origin at the start of the step, because the stored
//   coefficients hold the torque arm from that origin to the rate point itself, not to the centre of the face the
//   point reads. One cell block adds its own points in ascending point order into one partial of six numbers for each
//   solid; math::TreeSum over the partials in block order gives the solid's number. A sum in the order of the points,
//   without the blocks, would give other bits: the sum does not depend on how the points are cut into threads.
//   Example: a solid stored by one point in each of four blocks, with R_x x rate 1e16, 1, -1e16 and 1: the tree
//   gives 0, a sum in point order gives 1.
//
// Words:
//   point rate with its known part   sqrt(step duration x weight) (E x + g) of one rate point: the scaled rate plus
//                                    sqrt(step duration x weight) x rate_from_solids, as the power lost adds them
//   partial                          the six numbers one cell block adds for one solid
// Owns:    kPushValuesOfSolid, kNoPointFound, ComputePointRateWithKnownPart, ApplySolidPushPartialsOfBlock,
//          ComputeSolidPushValue, kPassPushSolid, kPassPushPoint, kPassPushValue, FindPointOfUnheldSolid,
//          ApplyPushBlockAt, ApplyPushValueAt, FindPushFailureOfKey
// Uses:    FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h), math::Sqrt and math::IsFinite (base/scalar_math.h),
//          math::TreeSumOf (base/tree_sum.h), ViscosityPassCall, ComputeScaledPointRate, FindPointSolidInputs
//          (viscosity/viscosity_pass_steps.h), ViscosityFailure (viscosity/viscosity_error.h), kNoFailureKey,
//          ToViscosityFailureKey (viscosity/viscosity_status_record.h)
// Used by: ComputeViscousPushOnSolids (viscosity/viscous_push_cpu.cc), its GPU half (viscosity/viscous_push_gpu.cu) and
//          the tests of the steps
// Read:    docs/method-paper/fluidity-method.typ <sec-viscosity-coupled>

#pragma once

#include <cstddef>
#include <cstdint>

#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/base/tree_sum.h"
#include "fluidity/viscosity/viscosity_error.h"
#include "fluidity/viscosity/viscosity_pass_steps.h"
#include "fluidity/viscosity/viscosity_status_record.h"

namespace fluidity::viscosity {

// The numbers of the push on one solid: the force (N s) and the torque (N m s), three each.
inline constexpr std::uint32_t kPushValuesOfSolid = 6;

// What ApplySolidPushPartialsOfBlock gives when every point it read was finite.
inline constexpr std::uint32_t kNoPointFound = 0xFFFFFFFFU;

// Computes sqrt(step duration x weight) (E x + g) of rate point `point_index`: its scaled rate (a free solid's term at
// the motion in the call, the near faces' velocities) plus sqrt(step duration x weight) x rate_from_solids, added in
// the order of ComputePowerOfPoint.
//
// Units: m kg^(1/2) / s.
// Requires: `call` as for ComputeScaledPointRate (velocity, the records' arrays and the stored solid arrays set,
//   step_duration above 0); `point_index` is below call.point_count. Nothing is written.
FLUIDITY_CPU_AND_GPU inline double
ComputePointRateWithKnownPart(const ViscosityPassCall& call, std::uint32_t point_index) {
  const DeformationRatePoint& point = call.points[point_index];
  const double scaled_rate =
      ComputeScaledPointRate(point, call.coefficients, call.velocity, FindPointSolidInputs(call, point_index));
  const double scale = math::Sqrt(call.step_duration * point.point_weight);
  return scaled_rate + (scale * point.rate_from_solids);
}

// Adds to `block_partials` the part of each solid's push that the points of cell block `block` give: for each point of
// the block in ascending order that stores a solid, the six stored coefficients R times the point rate with its known
// part, into the six numbers of that solid. `block_partials` holds kPushValuesOfSolid numbers for each solid, solid s
// at s x kPushValuesOfSolid, and is zero when the call starts, so a solid no point of the block stores keeps +0.0.
// Stops at the first point whose rate is not finite and gives its index; gives kNoPointFound when every point was
// finite.
//
// Units: N s for the first three numbers and N m s for the last three, before the sign of the push.
// Requires: call.first_point_of_block holds block + 2 entries, non-decreasing; the point arrays as for
//   ComputePointRateWithKnownPart; every stored solid index is below the number of solids `block_partials` holds, or
//   -1.
FLUIDITY_CPU_AND_GPU inline std::uint32_t
ApplySolidPushPartialsOfBlock(const ViscosityPassCall& call, std::uint32_t block, double* block_partials) {
  for (std::uint32_t point = call.first_point_of_block[block]; point < call.first_point_of_block[block + 1]; ++point) {
    const std::int32_t solid = call.solid_index_of_point[point];
    if (solid < 0) {
      continue;
    }
    const double point_rate = ComputePointRateWithKnownPart(call, point);
    if (!math::IsFinite(point_rate)) {
      return point;
    }
    double* solid_partial = block_partials + (static_cast<std::uint64_t>(solid) * kPushValuesOfSolid);
    const double* solid_coefficients = call.solid_point_coefficients + (std::uint64_t{point} * kPushValuesOfSolid);
    for (std::uint32_t value = 0; value < kPushValuesOfSolid; ++value) {
      solid_partial[value] += solid_coefficients[value] * point_rate;
    }
  }
  return kNoPointFound;
}

// Computes number `value` (below kPushValuesOfSolid) of the push on solid `solid`: minus math::TreeSum, in block order,
// of the partials the blocks gave. Partial (block, solid, value) is at
// ((block x solid_stride) + solid) x kPushValuesOfSolid + value of `partials`. A solid with no point gives +0.0, not
// -0.0: the sign is applied as 0 minus the sum.
//
// Units: N s or N m s.
// Requires: `partials` holds block_count x solid_stride x kPushValuesOfSolid numbers, `solid` is below solid_stride.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: the block count, the solid stride, the solid and the value are different quantities that the call sites
// name.
FLUIDITY_CPU_AND_GPU inline double ComputeSolidPushValue(
    const double* partials,
    std::uint32_t block_count,
    std::uint32_t solid_stride,
    std::uint32_t solid,
    std::uint32_t value
) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  const double total = math::TreeSumOf(block_count, [partials, solid_stride, solid, value](std::size_t block) {
    return partials[(((std::uint64_t{block} * solid_stride) + solid) * kPushValuesOfSolid) + value];
  });
  return 0.0 - total;
}

// The pass numbers of the push's failure keys: a stored solid that the caller's array does not hold comes first (the
// CPU checks the span before any sum), then a rate point that is not finite, then a push value that is not, as the
// CPU's blocks come before its values. The item of the first two is the point, the item of the last is the solid times
// kPushValuesOfSolid plus the value.
inline constexpr std::uint32_t kPassPushSolid = 0;
inline constexpr std::uint32_t kPassPushPoint = 1;
inline constexpr std::uint32_t kPassPushValue = 2;

// The first point of cell block `block` whose stored solid is at or above call.push_solid_count, else kNoPointFound.
FLUIDITY_CPU_AND_GPU inline std::uint32_t FindPointOfUnheldSolid(const ViscosityPassCall& call, std::uint32_t block) {
  for (std::uint32_t point = call.first_point_of_block[block]; point < call.first_point_of_block[block + 1]; ++point) {
    const std::int32_t solid = call.solid_index_of_point[point];
    if (solid >= 0 && solid >= call.push_solid_count) {
      return point;
    }
  }
  return kNoPointFound;
}

// Zeroes the partials of cell block `block` (call.solid_stride x kPushValuesOfSolid numbers) and adds its points into
// them (ApplySolidPushPartialsOfBlock). Gives the failure key of the first point whose stored solid is not below
// call.push_solid_count (nothing is written then), else of the first point whose rate is not finite, else
// kNoFailureKey. The block's own partials are the only numbers written.
//
// Requires: as ApplySolidPushPartialsOfBlock, with `block_partials` at ((block x call.solid_stride) x
// kPushValuesOfSolid)
//   of the partials array; call.solid_stride is the stride of that array.
FLUIDITY_CPU_AND_GPU inline std::uint64_t
ApplyPushBlockAt(const ViscosityPassCall& call, std::uint32_t block, double* block_partials) {
  const std::uint32_t point_of_unheld_solid = FindPointOfUnheldSolid(call, block);
  if (point_of_unheld_solid != kNoPointFound) {
    return ToViscosityFailureKey(kPassPushSolid, point_of_unheld_solid, 0, 1);
  }
  const std::uint64_t block_length = std::uint64_t{call.solid_stride} * kPushValuesOfSolid;
  for (std::uint64_t value = 0; value < block_length; ++value) {
    block_partials[value] = 0.0;
  }
  const std::uint32_t bad_point = ApplySolidPushPartialsOfBlock(call, block, block_partials);
  if (bad_point == kNoPointFound) {
    return kNoFailureKey;
  }
  return ToViscosityFailureKey(kPassPushPoint, bad_point, 0, 1);
}

// Writes number `thread` of the push, solid thread / kPushValuesOfSolid, value thread % kPushValuesOfSolid, to
// push_values[thread]: minus the tree sum of that value's partials in block order. Gives the failure key of a value
// that is not finite (the value is written all the same), else kNoFailureKey.
//
// Units: N s for a force, N m s for a torque.
// Requires: `partials` as for ComputeSolidPushValue with call.block_count and call.solid_stride; push_values holds
//   thread + 1 numbers.
FLUIDITY_CPU_AND_GPU inline std::uint64_t
ApplyPushValueAt(const ViscosityPassCall& call, const double* partials, double* push_values, std::uint32_t thread) {
  const std::uint32_t solid = thread / kPushValuesOfSolid;
  const std::uint32_t value = thread % kPushValuesOfSolid;
  const double push_value = ComputeSolidPushValue(partials, call.block_count, call.solid_stride, solid, value);
  push_values[thread] = push_value;
  if (math::IsFinite(push_value)) {
    return kNoFailureKey;
  }
  return ToViscosityFailureKey(kPassPushValue, thread, 0, 1);
}

// The failure of the item whose key is `failure_key`: kBadInput for a point whose stored solid the caller's array does
// not hold, kNotFinite at the cell of a point whose rate is not finite
// (magnitude the rate), or kNotFinite with the push value as its magnitude, or kInternalFault when the key names no
// such item or its value is finite.
//
// Requires: `partials` holds what the launches wrote; the call's counts as for the push. Nothing is written.
FLUIDITY_CPU_AND_GPU inline ViscosityFailure
FindPushFailureOfKey(const ViscosityPassCall& call, const double* partials, std::uint64_t failure_key) {
  const auto pass = static_cast<std::uint32_t>(failure_key >> 56U);
  const std::uint64_t item = failure_key & (kFailureKeyItemLimit - 1);
  if (pass == kPassPushSolid && item < call.point_count) {
    const std::int32_t solid = call.solid_index_of_point[item];
    if (solid >= 0 && solid >= call.push_solid_count) {
      ViscosityFailure bad_input;
      bad_input.error = ViscosityError::kBadInput;
      return bad_input;
    }
  }
  if (pass == kPassPushPoint && item < call.point_count) {
    const auto point = static_cast<std::uint32_t>(item);
    const double rate = ComputePointRateWithKnownPart(call, point);
    if (!math::IsFinite(rate)) {
      return BuildPointNotFiniteFailure(call, point, rate);
    }
  }
  if (pass == kPassPushValue) {
    const auto solid = static_cast<std::uint32_t>(item / kPushValuesOfSolid);
    const auto value = static_cast<std::uint32_t>(item % kPushValuesOfSolid);
    if (solid < call.solid_stride) {
      const double push_value = ComputeSolidPushValue(partials, call.block_count, call.solid_stride, solid, value);
      if (!math::IsFinite(push_value)) {
        ViscosityFailure failure;
        failure.error = ViscosityError::kNotFinite;
        failure.magnitude = push_value;
        return failure;
      }
    }
  }
  ViscosityFailure fault;
  fault.error = ViscosityError::kInternalFault;
  return fault;
}

}  // namespace fluidity::viscosity
