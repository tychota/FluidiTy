// The per-item steps of the conjugate gradient solve of the viscous velocity: the diagonal of one face, its scaled
// error, the partial of a dot product over one cell block, and the next direction of one face, shared by the CPU and
// the GPU.
//
// Purpose: give the CPU solve (viscosity/velocity_solve_cpu.cc) and the GPU solve that is to follow one function for
//   each item, so both add the same numbers in the same order.
//
// Idea: the solve finds the velocity u of (M + S^T S) u = momentum, with M the diagonal of the face inertias and S the
//   stored coefficients of the rate points, which already hold the factor sqrt(step duration x weight). It is the
//   conjugate gradient method with the diagonal of the operator as its scaling: the diagonal of a solved face is its
//   face inertia plus, over the uses of the face, the square of the stored coefficient. The squares are of the stored
//   coefficients, so the diagonal has the step duration and the weight in it; a diagonal of the plain coefficients, or
//   of the face inertia alone, would scale the faces of the larger size level and of the smaller one by another amount
//   than the operator does. The scaled error of a face is its error over its diagonal. A dot product is one partial for
//   each cell block, the products of the block's face places in place order added in one running sum, and
//   math::TreeSum then adds the partials in block order. A given face (face inertia 0) is not solved: its diagonal,
//   scaled error and direction are 0, so it adds nothing to a dot product.
//   Example: a face of inertia 2 with two uses of stored coefficients 3 and -4 has diagonal 2 + 9 + 16 = 27; with the
//   error 54 its scaled error is 2.
//   Precision: the products and sums are rounded one by one (no fused multiply-add), so the order is part of the
//   result.
//
// Words:
//   diagonal      kg, the face inertia plus the sum of the squares of the stored coefficients of the face's uses; the
//                 diagonal of the operator
//   error         kg m/s, the momentum minus the operator applied to the velocity, at a solved face
//   scaled error  m/s, the error over the diagonal: the error that the conjugate gradient method scales
//   direction     the search direction of the conjugate gradient method, in m/s
//   given face    a face with face inertia 0: it is not solved, and its diagonal, error and direction are 0
// Owns:    ComputeDiagonalOfFace, ComputeScaledErrorOfFace, ComputeDotOfBlock, DotPartialOfBlock, ComputeDot,
//          ComputeNextDirectionOfFace
// Uses:    FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h), math::TreeSumOf (base/tree_sum.h), RatePointUse
//          (viscosity/deformation_rate.h), kFacePlacesPerBlock (grid/grid_ids.h)
// Used by: the viscous velocity solve (viscosity/velocity_solve_cpu.cc) and the tests of the steps
// Read:    docs/method-paper/fluidity-method.typ <sec-viscosity-solve>

#pragma once

#include <cstddef>
#include <cstdint>

#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/base/tree_sum.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/viscosity/deformation_rate.h"

namespace fluidity::viscosity {

// Computes the diagonal of one face: 0 for a given face (inertia 0), else the face inertia plus the square of the
// stored coefficient of each use, in the order of `uses`, in one running sum.
//
// Units: kg, for an inertia in kg and stored coefficients in 1/m times sqrt(step duration x weight): the square of a
//   stored coefficient is a mass.
// Requires: `uses` holds `use_count` entries. Nothing is written.
FLUIDITY_CPU_AND_GPU inline double
ComputeDiagonalOfFace(double face_inertia, const RatePointUse* uses, std::uint32_t use_count) {
  if (face_inertia == 0.0) {
    return 0.0;
  }
  double diagonal = face_inertia;
  for (std::uint32_t use = 0; use < use_count; ++use) {
    diagonal += uses[use].coefficient * uses[use].coefficient;
  }
  return diagonal;
}

// Computes the scaled error of one face: 0 for a given face (inertia 0), else the error over the diagonal.
//
// Requires: the diagonal of a solved face is above 0.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: the inertia, the error and the diagonal are different quantities that the call sites name.
FLUIDITY_CPU_AND_GPU inline double ComputeScaledErrorOfFace(double face_inertia, double error, double diagonal) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  if (face_inertia == 0.0) {
    return 0.0;
  }
  return error / diagonal;
}

// Computes the partial of the dot product of `first` and `second` over one cell block: the products of the block's face
// places, in place order, one running sum from +0.0. The block's places are [block x kFacePlacesPerBlock, (block + 1)
// x kFacePlacesPerBlock).
//
// Requires: `first` and `second` hold every face place of the block. Nothing is written.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: a dot product is symmetric, so the two arrays may be given in either order.
FLUIDITY_CPU_AND_GPU inline double ComputeDotOfBlock(const double* first, const double* second, std::uint32_t block) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  const std::uint32_t first_place = block * static_cast<std::uint32_t>(grid::kFacePlacesPerBlock);
  const std::uint32_t end_place = first_place + static_cast<std::uint32_t>(grid::kFacePlacesPerBlock);
  double block_dot = 0.0;
  for (std::uint32_t place = first_place; place < end_place; ++place) {
    block_dot += first[place] * second[place];
  }
  return block_dot;
}

// The partial of block `block` of a dot product, as a callable that math::TreeSumOf sums over the blocks.
struct DotPartialOfBlock {
  const double* first = nullptr;
  const double* second = nullptr;

  FLUIDITY_CPU_AND_GPU double operator()(std::size_t block) const {
    return ComputeDotOfBlock(first, second, static_cast<std::uint32_t>(block));
  }
};

// Computes the dot product of `first` and `second` over `block_count` cell blocks: ComputeDotOfBlock for each block,
// then math::TreeSumOf over the partials in block order.
//
// Example: four blocks whose partials are 1e16, 0, 1 and 1 give (1e16 + 0) + (1 + 1) = 1e16 + 2; a running sum over the
// blocks gives 1e16.
// Requires: `first` and `second` hold every face place of the `block_count` blocks. Nothing is written.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: a dot product is symmetric, so the two arrays may be given in either order.
FLUIDITY_CPU_AND_GPU inline double ComputeDot(const double* first, const double* second, std::uint32_t block_count) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  DotPartialOfBlock partial_of_block;
  partial_of_block.first = first;
  partial_of_block.second = second;
  return math::TreeSumOf(block_count, partial_of_block);
}

// Computes the next direction of one face: the scaled error plus the conjugacy coefficient times the direction.
// The solve gives a fresh direction, the scaled error itself, by copying the scaled error and not by a coefficient of
// 0: 0 x a direction that is infinity or NaN is NaN, and the old direction may hold what an earlier call left.
//
// Example: scaled error 2, coefficient 0.5, direction 4 gives 4; coefficient 0 and a finite direction give 2.
// Requires: the direction is finite when the coefficient is 0.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: the scaled error, the coefficient and the direction are different quantities that the call sites name.
FLUIDITY_CPU_AND_GPU inline double
ComputeNextDirectionOfFace(double scaled_error, double conjugacy_coefficient, double direction) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  return scaled_error + (conjugacy_coefficient * direction);
}

}  // namespace fluidity::viscosity
