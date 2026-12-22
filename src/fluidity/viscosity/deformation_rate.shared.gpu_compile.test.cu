// Proves that the shared header viscosity/deformation_rate.h compiles as GPU code: label no_gpu.
//
// The GPU function below is never launched. Compiling it in the CUDA container makes the CUDA compiler generate GPU
// code for the weight formulas and the rate point types, which GPU code builds and reads for each rate point. The CUDA
// compiler generates GPU code for a shared function only where GPU code uses it, so each is used here once. A shared
// header that includes a CPU-only header fails to compile in the CUDA container. That compile is the proof; the test
// only takes the function's address, which needs no GPU.

#include <gtest/gtest.h>

#include "fluidity/viscosity/deformation_rate.h"

namespace fluidity::viscosity {
namespace {

// Writes the sum of every shared formula's result, computed from the four numbers in `output`, to `output[0]`, and
// two weights to the rate point's two double fields.
__global__ void ComputeWithEverySharedRatePointFunction(double* output, DeformationRatePoint* point) {
  const double volume[4] = {output[0], output[1], output[2], output[3]};
  const double viscosity[4] = {output[1], output[2], output[3], output[0]};
  const double mixture_viscosity = ComputeMixtureViscosity(volume, viscosity, 4);
  point->kind = RatePointKind::kEdgeShear;
  point->first_axis = Axis::kX;
  point->second_axis = Axis::kY;
  point->coefficient_count = kMaxFacesPerRatePoint;
  point->point_weight = ComputeShearWeight(volume, viscosity);
  point->rate_from_solids = ComputeStretchWeight(mixture_viscosity, output[0]);
  const FaceCoefficient coefficient = {.face_piece_index = {.value = 0}, .coefficient = output[1]};
  output[0] = point->point_weight + point->rate_from_solids + coefficient.coefficient + kSolidPlaneTolerance
      + ComputeViscousEffectPerStep(output[0], output[1], output[2], output[3]);
}

TEST(ComputeWithEverySharedRatePointFunction, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &ComputeWithEverySharedRatePointFunction;
  EXPECT_NE(function_address, nullptr);
}

}  // namespace
}  // namespace fluidity::viscosity
