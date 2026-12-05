// Proves that the shared header pressure/free_solid_guide_math.h compiles as GPU code: label no_gpu.
//
// The GPU function below is never launched. Compiling it in the CUDA container makes the CUDA compiler generate GPU
// code for the free-solid inverse mass, which GPU code calls for each free solid. The CUDA compiler generates GPU code
// for a shared function only where GPU code uses it, so it is used here once. A shared header that includes a
// CPU-only header fails to compile in the CUDA container. That compile is the proof; the test only takes the
// function's address, which needs no GPU.

#include <gtest/gtest.h>

#include "fluidity/pressure/free_solid_guide_math.h"

namespace fluidity::pressure {
namespace {

// Writes the corner entry of G, computed from the mass in `output[0]` and a diagonal inertia of `output[1..3]`, to
// `output[0]`, or -1 when the solid is not valid.
__global__ void ComputeWithTheSharedInverseMass(double* output) {
  FreeSolidInertia solid;
  solid.mass = output[0];
  solid.inertia_at_start = {
      .xx = output[1],
      .xy = 0,
      .xz = 0,
      .yx = 0,
      .yy = output[2],
      .yz = 0,
      .zx = 0,
      .zy = 0,
      .zz = output[3],
  };
  GuidedInverseMass inverse_mass;
  const PressureError error = ComputeGuidedInverseMass(solid, inverse_mass);
  output[0] = error == PressureError::kNone ? inverse_mass.values[5][5] : -1.0;
}

TEST(ComputeWithTheSharedInverseMass, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &ComputeWithTheSharedInverseMass;
  EXPECT_NE(function_address, nullptr);
}

}  // namespace
}  // namespace fluidity::pressure
