// Proves that the shared header viscosity/viscosity_pass_steps.h compiles as GPU code: label no_gpu.
//
// The GPU function below is never launched. Compiling it in the CUDA container makes the CUDA compiler generate GPU
// code for each item of the two passes and of the power lost, which GPU code calls for each rate point, face and cell
// block, and for the failure keys and the failure found again from a key. The CUDA compiler generates GPU code for a
// shared function only where GPU code uses it, so each function is used here once. A shared header that includes a
// CPU-only header fails to compile in the CUDA container. That compile is the proof; the test only takes the function's
// address, which needs no GPU.

#include <gtest/gtest.h>

#include <cstdint>

#include "fluidity/viscosity/viscosity_error.h"
#include "fluidity/viscosity/viscosity_pass_steps.h"

namespace fluidity::viscosity {
namespace {

// Runs the point item, the face item, the power of a point, the power of block 0 and the block of point 0, then the
// items of a call (the rate of point 0, the momentum of face place 0, the partial of block 0, the two failure keys and
// the failure found again from a key), and writes a number that depends on each result to `output`.
__global__ void ComputeWithEverySharedPassStep(
    const DeformationRatePoint* points,
    const FaceCoefficient* coefficients,
    const RatePointUse* uses,
    const std::uint32_t* first_point_of_block,
    const double* velocity,
    double* output,
    const ViscosityPassCall call
) {
  const double scaled_rate = ComputeScaledPointRate(points[0], coefficients, velocity);
  output[0] = scaled_rate;
  output[1] = ComputeMomentumOfFace(velocity[0], velocity[1], uses, 1, output);
  output[2] = ComputePowerOfPoint(points[0], scaled_rate, 1.0e-3);
  output[3] = ComputePowerOfBlock(first_point_of_block, 0, points, coefficients, velocity, 1.0e-3);
  output[4] = static_cast<double>(FindBlockOfPoint(first_point_of_block, 1, 0));
  output[5] = ApplyPointRateAt(call, 0) ? 1.0 : 0.0;
  output[6] = ApplyFaceMomentumAt(call, 0) ? 1.0 : 0.0;
  ApplyPowerPartialAt(call, 0);
  const std::uint64_t failure_key = ComputePointRateFailureKey(0) + ComputeFaceMomentumFailureKey(0);
  const ViscosityFailure failure = FindPassFailureOfKey(call, failure_key);
  output[7] = static_cast<double>(failure.error) + failure.magnitude + static_cast<double>(failure.cell_index.value)
      + static_cast<double>(failure.face_piece_index.value);
}

TEST(ComputeWithEverySharedPassStep, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &ComputeWithEverySharedPassStep;
  EXPECT_NE(function_address, nullptr);
}

}  // namespace
}  // namespace fluidity::viscosity
