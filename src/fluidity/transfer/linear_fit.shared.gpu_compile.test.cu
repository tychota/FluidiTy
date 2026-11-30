// Proves that the shared headers transfer/linear_fit.h and transfer/velocity_fit.h compile as GPU code: label no_gpu.
//
// The GPU function below is never launched. Compiling it in the CUDA container makes the CUDA compiler generate GPU
// code for the fit of a fill and for the fitted-change product. The CUDA compiler generates GPU code for a shared
// function only where GPU code calls it, so each function is called here once. A shared header that uses a CPU-only
// facility, such as indexing a std::array, fails to compile in the CUDA container. That compile is the proof; the
// test only takes the function's address, which needs no GPU.

#include <gtest/gtest.h>

#include "fluidity/base/mat3.h"
#include "fluidity/base/vec3.h"
#include "fluidity/transfer/linear_fit.h"
#include "fluidity/transfer/velocity_fit.h"

namespace fluidity::transfer {
namespace {

// Streams one source into an accumulator, solves it, solves the array form, and applies a spread inverse. Writes the
// results to `results`.
__global__ void ComputeWithEverySharedFit(const Vec3* offsets_in_cell_widths, const double* values, double* results) {
  LinearFitAccumulator accumulator;
  ApplyFitSource(accumulator, offsets_in_cell_widths[0], values[0]);
  const LinearFit streamed_fit = SolveLinearFit(accumulator);
  const LinearFit array_fit = SolveLinearFit(offsets_in_cell_widths, values, 4);
  // Built here: a namespace-scope constant has no storage on the GPU.
  const Mat3 identity = {
      .xx = 1,
      .xy = 0,
      .xz = 0,
      .yx = 0,
      .yy = 1,
      .yz = 0,
      .zx = 0,
      .zy = 0,
      .zz = 1,
  };
  const Vec3 change = ApplySpreadInverse(identity, array_fit.change);
  results[0] = streamed_fit.has_full_rank ? streamed_fit.value : array_fit.value;
  results[1] = change.x + change.y + change.z;
}

TEST(ComputeWithEverySharedFit, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &ComputeWithEverySharedFit;
  EXPECT_NE(function_address, nullptr);
}

}  // namespace
}  // namespace fluidity::transfer
