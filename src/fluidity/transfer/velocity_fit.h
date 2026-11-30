// The fitted velocity change of a particle, from the spread the grid inverted.
//
// Purpose: turn the weighted sum of offset times face velocity into the matrix row of the fitted change.
//
// Idea: a particle reads the velocity of its nearby faces with weights n_f. The fitted change along one axis is the
//   line `change . offset` that best matches the faces' velocities u_f at their offsets rc_f from the particle's
//   mean position: `spread^-1 (sum n_f u_f rc_f)`, where `spread = sum n_f rc_f rc_f^T`. The same product serves
//   the snapshot before the forces and the one after pressure. The grid inverts the spread once for the particle
//   (grid::NearbyFaceWeights::inverse_weighted_spread), so this header holds the product only and never inverts a
//   second time. No factor of 4 / cell_width is applied: the real spread is used, which is right for every
//   neighbourhood, complete or not.
//
// Owns:    ApplySpreadInverse
// Uses:    Vec3 (base/vec3.h), Mat3 and its product with a Vec3 (base/mat3.h), FLUIDITY_CPU_AND_GPU
//          (base/cpu_and_gpu.h)
// Used by: the read of the grid by a particle (transfer/grid_at_particle.h)
// Read:    docs/method-paper/fluidity-method.typ <sec-transfer>

#pragma once

#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/base/mat3.h"
#include "fluidity/base/vec3.h"

namespace fluidity::transfer {

// Computes the fitted change of one axis: the inverse weighted spread times the weighted offset-value sum.
//
// Units: 1/m^2 for the inverse, m times the velocity for the sum (the offsets are in meters here), so the change is
//   the velocity per meter. Pass offsets and spread in the same length unit.
// Order: the product is Mat3 times Vec3, each axis added in x, y, z order.
// Example: with the inverse of a diagonal spread {1, 1/2, 1/4} the inverse is diag {1, 2, 4}; the sum {1, 1, 1}
//   gives {1, 2, 4}.
FLUIDITY_CPU_AND_GPU constexpr Vec3
ApplySpreadInverse(Mat3 inverse_weighted_spread, Vec3 weighted_offset_value_sum) noexcept {
  return inverse_weighted_spread * weighted_offset_value_sum;
}

}  // namespace fluidity::transfer
