// Proves that the shared header viscosity/velocity_solve_steps.h compiles as GPU code: label no_gpu.
//
// The GPU functions below are never launched. Compiling it in the CUDA container makes the CUDA compiler generate GPU
// code for each step of the conjugate gradient solve: the diagonal of a face, its scaled error, the partial of a dot
// product over a cell block, the dot product over the blocks, the next direction of a face, and the steps of a free
// solid's 6 x 6 block (an entry, the symmetry check, the factor, the solve with the factor, and the dot products over
// the material faces and over the free solids). The CUDA compiler generates GPU code for a shared function only where
// GPU code uses it, so each function is used here once. A shared header that includes a CPU-only header fails to
// compile in the CUDA container. That compile is the proof; the tests only take the functions' addresses, which needs
// no GPU.

#include <gtest/gtest.h>

#include "fluidity/viscosity/deformation_rate.h"
#include "fluidity/viscosity/velocity_solve_steps.h"

namespace fluidity::viscosity {
namespace {

// Runs the diagonal of face 0, its scaled error, the dot partial of block 0, the next direction of face 0 and the dot
// product over one block, and writes a number that depends on each result to `output`.
__global__ void ComputeWithEverySharedSolveStep(const RatePointUse* uses, const double* values, double* output) {
  const double diagonal = ComputeDiagonalOfFace(values[0], uses, 1);
  output[0] = diagonal;
  const double scaled_error = ComputeScaledErrorOfFace(values[0], values[1], diagonal);
  output[1] = scaled_error;
  output[2] = ComputeDotOfBlock(values, values, 0);
  output[3] = ComputeNextDirectionOfFace(scaled_error, values[2], values[3]);
  output[4] = ComputeDot(values, values, 1);
}

TEST(ComputeWithEverySharedSolveStep, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &ComputeWithEverySharedSolveStep;
  EXPECT_NE(function_address, nullptr);
}

// Runs the entry of a free solid's block, the symmetry check of a block, its factor, the solve with the factor and the
// dot products over the material faces and the free solids, and writes a number that depends on each to `output`.
// `values` holds at least 72 numbers.
__global__ void ComputeWithEverySharedSolidBlockStep(
    SolidPointCoefficients points,
    const double* values,
    double* factor,
    double* output
) {
  output[0] = ComputeFreeSolidBlockEntry(points, 1, values[0], 0, 1);
  output[1] = ComputeIsBlockSymmetric(values) ? 1.0 : 0.0;
  double failed_pivot = 0.0;
  output[2] = static_cast<double>(ComputeFreeSolidFactor(values, factor, &failed_pivot));
  output[3] = failed_pivot;
  ApplyFreeSolidFactor(factor, values + 36, output + 4);
  output[10] = ComputeMaterialFaceDot(values, values + 36, 3);
  output[11] = ComputeFreeSolidDot(values, values + 36, 2);
}

TEST(ComputeWithEverySharedSolidBlockStep, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &ComputeWithEverySharedSolidBlockStep;
  EXPECT_NE(function_address, nullptr);
}

}  // namespace
}  // namespace fluidity::viscosity
