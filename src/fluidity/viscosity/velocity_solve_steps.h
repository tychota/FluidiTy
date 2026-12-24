// The per-item steps of the conjugate gradient solve of the viscous velocity: the diagonal of one face, its scaled
// error, the partial of a dot product over one cell block, the next direction of one face, and the steps of the free
// solids' 6 x 6 blocks (an entry, the factor, the solve with the factor and the dot product), shared by the CPU and the
// GPU.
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
//   A near material face is one more unknown with its own diagonal (its face mass plus the squared stored coefficients
//   of its uses), scaled like a face. A free solid is six unknowns whose block of the operator is a 6 x 6 matrix: its
//   mass block plus, over the rate points that store it, the outer product of the stored R with itself. The solve
//   scales the solid's error by the inverse of that whole block, not by its diagonal: the block is factored once (L
//   L^T, Cholesky) and each scaled error is two substitutions, so the solid's own block, which the torque arm couples
//   strongly, is inverted exactly (its coupling to the face and near face unknowns is left to the iteration). Example:
//   a block {2, 1; 1, 2} (2 x 2 for short) has the error {3, 0} scaled to {2, -1}, where its diagonal gives {1.5, 0}. A
//   dot product adds, once and in this order, the cell part, the material face part and the free solid part, each by
//   math::TreeSum.
//
// Words:
//   diagonal      kg, the face inertia plus the sum of the squares of the stored coefficients of the face's uses; the
//                 diagonal of the operator
//   error         kg m/s, the momentum minus the operator applied to the velocity, at a solved face
//   scaled error  m/s, the error over the diagonal: the error that the conjugate gradient method scales
//   direction     the search direction of the conjugate gradient method, in m/s
//   given face    a face with face inertia 0: it is not solved, and its diagonal, error and direction are 0
// Owns:    ComputeDiagonalOfFace, ComputeScaledErrorOfFace, ComputeDotOfBlock, DotPartialOfBlock, ComputeDot,
//          ComputeNextDirectionOfFace, SolidPointCoefficients, ComputeFreeSolidBlockEntry, ComputeIsBlockSymmetric,
//          ComputeFreeSolidFactor, ApplyFreeSolidFactor, ComputeMaterialFaceDot, ComputeFreeSolidDot,
//          FreeSolidFactorResult, ComputeFreeSolidFactorOfOperator
// Uses:    FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h), math::TreeSumOf (base/tree_sum.h), math::IsFinite and
//          math::Sqrt (base/scalar_math.h), RatePointUse
//          (viscosity/deformation_rate.h), kFacePlacesPerBlock (grid/grid_ids.h)
// Used by: the viscous velocity solve (viscosity/velocity_solve_cpu.cc) and the tests of the steps
// Read:    docs/method-paper/fluidity-method.typ <sec-viscosity-solve>

#pragma once

#include <cstddef>
#include <cstdint>

#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/base/scalar_math.h"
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

// The rate points' stored solid coefficients that the 6 x 6 block of a free solid sums over: plain pointers, as the
// passes read them (ViscosityPassCall).
struct SolidPointCoefficients {
  const std::int32_t* solid_index_of_point = nullptr;  // One per rate point: the stored solid_entry, or -1.
  const double* coefficients = nullptr;  // Six per rate point: R, scaled by sqrt(step duration x weight).
  const std::uint32_t* first_point_of_block = nullptr;  // block_count + 1 entries, non-decreasing.
  std::uint32_t block_count = 0;
};

// Computes the entry in matrix row `matrix_row` and column `column` of a free solid's block of the operator: its mass
// block entry plus, over the cell blocks by math::TreeSum, the partial of the block: the rate points of the cell block
// that store the solid `solid_entry`, in ascending point order, of the stored R in the matrix row times the stored R in
// the column, one running sum from +0.0. This is the entry that the face pass of ComputeMomentumFromVelocity applies,
// summed the same way (mass part, then the tree over the blocks), so the block is the operator's own.
//
// Units: kg for matrix rows and columns 0 to 2 together, kg m for a mix, kg m2 for 3 to 5 together.
// Example: a solid of mass entry 2 whose two points store R = {1, 0, 0, 0, 0, 0} and {1, 2, 0, 0, 0, 0}, both in one
//   cell block, has the entry (0, 0) 2 + (1 + 1) = 4 and the entry (0, 1) 0 + (0 + 2) = 2.
// Requires: `points` as its comments say; matrix_row and column below 6. Nothing is written.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: the mass entry, the matrix row and the column are different quantities that the call sites name.
FLUIDITY_CPU_AND_GPU inline double ComputeFreeSolidBlockEntry(
    const SolidPointCoefficients& points,
    std::int32_t solid_entry,
    double mass_entry,
    int matrix_row,
    int column
) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  const double point_part =
      math::TreeSumOf(points.block_count, [&points, solid_entry, matrix_row, column](std::size_t block) {
        double block_partial = 0.0;
        for (std::uint32_t point = points.first_point_of_block[block]; point < points.first_point_of_block[block + 1];
             ++point) {
          if (points.solid_index_of_point[point] == solid_entry) {
            const double* point_coefficients = points.coefficients + (std::uint64_t{point} * 6U);
            block_partial += point_coefficients[matrix_row] * point_coefficients[column];
          }
        }
        return block_partial;
      });
  return mass_entry + point_part;
}

// Says whether a 6 x 6 block, by matrix row (entry in matrix row r and column c at 6 r + c), is symmetric to the bit:
// every entry equals its mirror. A NaN is not equal to itself, so it is not symmetric.
FLUIDITY_CPU_AND_GPU inline bool ComputeIsBlockSymmetric(const double* block) {
  for (int matrix_row = 0; matrix_row < 6; ++matrix_row) {
    for (int column = matrix_row + 1; column < 6; ++column) {
      if (!(block[(6 * matrix_row) + column] == block[(6 * column) + matrix_row])) {
        return false;
      }
    }
  }
  return true;
}

// Computes the lower Cholesky factor L of the symmetric 6 x 6 block `block` (L L^T = block) into `factor`, both by
// matrix row, entries above the diagonal 0. Reads the lower triangle of the block only.
//
// Method: matrix row by matrix row, the entry (i, j) of L is (block(i, j) minus the sum over k below j of L(i, k)
//   L(j, k), the sum taken in ascending k from the block entry) over L(j, j); the diagonal entry is the square root of
//   what is left. Each product and each difference is rounded one by one.
// Example: {4, 2; 2, 5} (2 x 2 for short) has the factor {2, 0; 1, 2}.
// Returns: -1 when every pivot, the number under a square root, is finite and above 0; else the matrix row of the first
//   one that is not (the pivot is written to `failed_pivot`, which is left alone on success). The factor holds
//   unspecified values from that matrix row on.
// Requires: `block` and `factor` hold 36 numbers and do not overlap; `failed_pivot` is a valid address.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: the block and the factor are different arrays that the call sites name.
FLUIDITY_CPU_AND_GPU inline int ComputeFreeSolidFactor(const double* block, double* factor, double* failed_pivot) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  for (int matrix_row = 0; matrix_row < 6; ++matrix_row) {
    for (int column = 0; column <= matrix_row; ++column) {
      double remainder = block[(6 * matrix_row) + column];
      for (int inner = 0; inner < column; ++inner) {
        remainder -= factor[(6 * matrix_row) + inner] * factor[(6 * column) + inner];
      }
      if (column == matrix_row) {
        if (!math::IsFinite(remainder) || !(remainder > 0.0)) {
          *failed_pivot = remainder;
          return matrix_row;
        }
        factor[(6 * matrix_row) + column] = math::Sqrt(remainder);
      } else {
        factor[(6 * matrix_row) + column] = remainder / factor[(6 * column) + column];
      }
    }
    for (int column = matrix_row + 1; column < 6; ++column) {
      factor[(6 * matrix_row) + column] = 0.0;
    }
  }
  return -1;
}

// What ComputeFreeSolidFactorOfOperator found: detail kFactorDone (-1) when the factor was written, kFactorBadMass
// (0) when the mass block is not symmetric positive definite (magnitude 0), kFactorNotFinite (1) when an entry of the
// operator's block, or the pivot with no positive value, is not a usable number (magnitude that number).
inline constexpr int kFactorDone = -1;
inline constexpr int kFactorBadMass = 0;
inline constexpr int kFactorNotFinite = 1;
struct FreeSolidFactorResult {
  int detail = kFactorDone;
  double magnitude = 0;
};

// Computes the factor (Cholesky, L L^T) of the whole 6 x 6 block of one free solid of the operator into `factor`: its
// mass block `mass_block` plus, over the rate points that store `solid_entry`, the stored R times R (each entry by
// ComputeFreeSolidBlockEntry, the upper triangle by matrix row then mirrored). The mass block is checked first,
// symmetric to the bit and positive definite (a factor of it exists). This is the one place the factor is made: the CPU
// solve and the GPU step both call it.
//
// Returns: detail kFactorDone, or the first failure in that order (see FreeSolidFactorResult).
// Requires: `mass_block` holds 36 numbers; `factor` holds 36 numbers and does not overlap them; `points` as the block
//   entry needs. Writes `factor` (unspecified values after a failure).
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: the mass block and the factor are different arrays that the call sites name.
FLUIDITY_CPU_AND_GPU inline FreeSolidFactorResult ComputeFreeSolidFactorOfOperator(
    const SolidPointCoefficients& points,
    std::int32_t solid_entry,
    const double* mass_block,
    double* factor
) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  FreeSolidFactorResult result;
  double failed_pivot = 0.0;
  if (!ComputeIsBlockSymmetric(mass_block) || ComputeFreeSolidFactor(mass_block, factor, &failed_pivot) >= 0) {
    result.detail = kFactorBadMass;
    return result;
  }
  double block[36] = {};  // NOLINT(modernize-avoid-c-arrays): the steps take a pointer.
  for (int matrix_row = 0; matrix_row < 6; ++matrix_row) {
    for (int column = matrix_row; column < 6; ++column) {
      const double entry =
          ComputeFreeSolidBlockEntry(points, solid_entry, mass_block[(6 * matrix_row) + column], matrix_row, column);
      if (!math::IsFinite(entry)) {
        result.detail = kFactorNotFinite;
        result.magnitude = entry;
        return result;
      }
      block[(6 * matrix_row) + column] = entry;
      block[(6 * column) + matrix_row] = entry;
    }
  }
  if (ComputeFreeSolidFactor(block, factor, &failed_pivot) >= 0) {
    result.detail = kFactorNotFinite;
    result.magnitude = failed_pivot;
    return result;
  }
  return result;
}

// Computes the scaled error of one free solid: the error times the inverse of the whole 6 x 6 block, by the two
// substitutions of the factor: L y = error, then L^T scaled_error = y, each in ascending (descending) matrix row with
// each sum taken from the right-hand side in ascending k, rounded one by one.
//
// Example: with the factor {2, 0; 1, 2} of {4, 2; 2, 5} (2 x 2 for short) the error {2, 9} gives y = {1, 4} and the
//   scaled error {-0.5, 2}: the block times it is {2, 9}. The diagonal alone would give {0.5, 1.8}.
// Requires: `factor` holds the 36 numbers of ComputeFreeSolidFactor; `error` and `scaled_error` hold 6 numbers each and
//   do not overlap. Writes the six numbers of `scaled_error`.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: the factor and the error are different arrays that the call sites name.
FLUIDITY_CPU_AND_GPU inline void ApplyFreeSolidFactor(const double* factor, const double* error, double* scaled_error) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  for (int matrix_row = 0; matrix_row < 6; ++matrix_row) {
    double remainder = error[matrix_row];
    for (int inner = 0; inner < matrix_row; ++inner) {
      remainder -= factor[(6 * matrix_row) + inner] * scaled_error[inner];
    }
    scaled_error[matrix_row] = remainder / factor[(6 * matrix_row) + matrix_row];
  }
  for (int matrix_row = 5; matrix_row >= 0; --matrix_row) {
    double remainder = scaled_error[matrix_row];
    for (int inner = matrix_row + 1; inner < 6; ++inner) {
      remainder -= factor[(6 * inner) + matrix_row] * scaled_error[inner];
    }
    scaled_error[matrix_row] = remainder / factor[(6 * matrix_row) + matrix_row];
  }
}

// Computes the dot product of `first` and `second` over the `material_face_count` near material faces: math::TreeSum
// of the products, face by face in index order.
//
// Requires: `first` and `second` hold material_face_count numbers. Nothing is written.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: a dot product is symmetric, so the two arrays may be given in either order.
FLUIDITY_CPU_AND_GPU inline double
ComputeMaterialFaceDot(const double* first, const double* second, std::uint32_t material_face_count) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  return math::TreeSumOf(material_face_count, [first, second](std::size_t face) {
    return first[face] * second[face];
  });
}

// Computes the dot product of `first` and `second` over the `free_solid_count` free solids, six numbers each:
// math::TreeSum over the solids in index order of the solid's six products, added in ascending order from +0.0.
//
// Requires: `first` and `second` hold 6 x free_solid_count numbers. Nothing is written.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: a dot product is symmetric, so the two arrays may be given in either order.
FLUIDITY_CPU_AND_GPU inline double
ComputeFreeSolidDot(const double* first, const double* second, std::uint32_t free_solid_count) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  return math::TreeSumOf(free_solid_count, [first, second](std::size_t free_solid) {
    double solid_dot = 0.0;
    for (std::size_t value = 6 * free_solid; value < 6 * (free_solid + 1); ++value) {
      solid_dot += first[value] * second[value];
    }
    return solid_dot;
  });
}

}  // namespace fluidity::viscosity
