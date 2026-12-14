// The inverse mass of a free solid, as the pressure solve uses it.
//
// Purpose: give the one place that turns a solid's mass and inertia into G, the matrix that maps an impulse on the
//   solid to the change of its velocity.
//
// Idea: a solid moves with six numbers: its linear velocity V (m/s) then its angular velocity Omega (rad/s), in
//   world axes. Its mass matrix is M = diag(mass identity, inertia_at_start). A pressure impulse (N s, then N m s)
//   changes the velocity by G = M^-1. G is 6 x 6 and symmetric: the linear block is I / mass, the angular block is
//   the inverse of the inertia, and the mixed blocks are 0. The inertia is inverted by a Cholesky factor in a fixed
//   loop order, so the CPU and the GPU round alike and G is symmetric to the bit: entry (i, j) and entry (j, i) are
//   one stored number. Precision: no contraction (the build forbids fused multiply-add).
//   This header gives the six axis columns, the unguided solid. A solid that may move along fewer axes is built with
//   the solids module.
//
// Owns:    GuidedInverseMass, ComputeGuidedInverseMass
// Uses:    FreeSolidInertia (pressure/pressure_equation_types.h), PressureError (pressure/pressure_error.h),
//          math::Sqrt, math::IsFinite (base/scalar_math.h), FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h)
// Used by: the pressure equations, for the free-solid term of every cell equation
// Read:    docs/method-paper/fluidity-method.typ <sec-pressure>

#pragma once

#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/base/mat3.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_error.h"

namespace fluidity::pressure {

// G = M^-1 of one free solid: 6 x 6, symmetric, with both indices in the order (V, Omega). 288 bytes.
struct GuidedInverseMass {
  // A C array: GPU code cannot call std::array's member functions (nvcc without --expt-relaxed-constexpr).
  // NOLINTNEXTLINE(modernize-avoid-c-arrays): see the comment above.
  double values[6][6];  // 1/kg (V-V block), 1/(kg m) (mixed block, 0), 1/(kg m2) (Omega-Omega block).
};

static_assert(sizeof(GuidedInverseMass) == 288, "the CPU and the GPU read one layout of GuidedInverseMass");

// Computes G = diag(I / mass, inertia_at_start^-1) of one solid and writes it to result.
//
// Reads only the lower triangle of solid.inertia_at_start for the factor (entries yx, zx, zy); the upper triangle must
// be finite but is otherwise not read. Fails with kBadInput when mass is not > 0, a value of the solid is not finite,
// a pivot of the Cholesky factor is not > 0 (an inertia that is not positive), or an entry of G is not finite (a mass
// so small that 1 / mass overflows). Returns kNone on success. On failure result is left as it was.
FLUIDITY_CPU_AND_GPU inline PressureError
ComputeGuidedInverseMass(const FreeSolidInertia& solid, GuidedInverseMass& result) {
  const Mat3 inertia = solid.inertia_at_start;
  if (!math::IsFinite(solid.mass) || !(solid.mass > 0) || !math::IsFinite(inertia)) {
    return PressureError::kBadInput;
  }
  // Steps: 1 factor inertia = L L^T, lower triangle  2 invert L by forward substitution  3 inertia^-1 = L^-T L^-1
  //   4 fill G: I / mass, the inverse inertia, 0 elsewhere
  // Step 1. Each pivot is the remaining diagonal entry; a pivot that is not > 0 (NaN included) fails.
  const double pivot_x = inertia.xx;
  if (!(pivot_x > 0)) {
    return PressureError::kBadInput;
  }
  const double factor_xx = math::Sqrt(pivot_x);
  const double factor_yx = inertia.yx / factor_xx;
  const double factor_zx = inertia.zx / factor_xx;
  const double pivot_y = inertia.yy - factor_yx * factor_yx;
  if (!(pivot_y > 0)) {
    return PressureError::kBadInput;
  }
  const double factor_yy = math::Sqrt(pivot_y);
  const double factor_zy = (inertia.zy - factor_zx * factor_yx) / factor_yy;
  const double pivot_z = inertia.zz - factor_zx * factor_zx - factor_zy * factor_zy;
  if (!(pivot_z > 0)) {
    return PressureError::kBadInput;
  }
  const double factor_zz = math::Sqrt(pivot_z);
  // Step 2. The inverse of a lower triangular matrix is lower triangular; its entry (i, j) solves column j.
  const double inverse_xx = 1 / factor_xx;
  const double inverse_yy = 1 / factor_yy;
  const double inverse_zz = 1 / factor_zz;
  const double inverse_yx = -(factor_yx * inverse_xx) * inverse_yy;
  const double inverse_zy = -(factor_zy * inverse_yy) * inverse_zz;
  const double inverse_zx = -(factor_zx * inverse_xx + factor_zy * inverse_yx) * inverse_zz;
  // Step 3. Entry (i, j) = sum over k >= max(i, j) of inverse(k, i) inverse(k, j), in increasing k. Only the lower
  // triangle is computed; step 4 copies it, so the two triangles are one number each.
  const double angular_xx = inverse_xx * inverse_xx + inverse_yx * inverse_yx + inverse_zx * inverse_zx;
  const double angular_yx = inverse_yy * inverse_yx + inverse_zy * inverse_zx;
  const double angular_zx = inverse_zz * inverse_zx;
  const double angular_yy = inverse_yy * inverse_yy + inverse_zy * inverse_zy;
  const double angular_zy = inverse_zz * inverse_zy;
  const double angular_zz = inverse_zz * inverse_zz;
  const double inverse_mass = 1 / solid.mass;
  if (!math::IsFinite(inverse_mass) || !math::IsFinite(angular_xx) || !math::IsFinite(angular_yy)
      || !math::IsFinite(angular_zz) || !math::IsFinite(angular_yx) || !math::IsFinite(angular_zx)
      || !math::IsFinite(angular_zy)) {
    return PressureError::kBadInput;
  }
  // Step 4.
  for (auto& matrix_row : result.values) {
    for (double& entry : matrix_row) {
      entry = 0;
    }
  }
  result.values[0][0] = inverse_mass;
  result.values[1][1] = inverse_mass;
  result.values[2][2] = inverse_mass;
  result.values[3][3] = angular_xx;
  result.values[4][3] = angular_yx;
  result.values[3][4] = angular_yx;
  result.values[5][3] = angular_zx;
  result.values[3][5] = angular_zx;
  result.values[4][4] = angular_yy;
  result.values[5][4] = angular_zy;
  result.values[4][5] = angular_zy;
  result.values[5][5] = angular_zz;
  return PressureError::kNone;
}

}  // namespace fluidity::pressure
