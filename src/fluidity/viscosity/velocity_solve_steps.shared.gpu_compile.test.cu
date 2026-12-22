// Proves that the shared header viscosity/velocity_solve_steps.h compiles as GPU code: label no_gpu.
//
// The GPU function below is never launched. Compiling it in the CUDA container makes the CUDA compiler generate GPU
// code for each step of the conjugate gradient solve: the diagonal of a face, its scaled error, the partial of a dot
// product over a cell block, the dot product over the blocks and the next direction of a face. The CUDA compiler
// generates GPU code for a shared function only where GPU code uses it, so each function is used here once. A shared
// header that includes a CPU-only header fails to compile in the CUDA container. That compile is the proof; the test
// only takes the function's address, which needs no GPU.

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

}  // namespace
}  // namespace fluidity::viscosity
