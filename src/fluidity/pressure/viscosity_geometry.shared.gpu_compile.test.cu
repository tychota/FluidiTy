// Proves that the shared header pressure/viscosity_geometry.h compiles as GPU code: label no_gpu.
//
// The GPU function below is never launched. Compiling it in the CUDA container makes the CUDA compiler read both
// records of the header in GPU code: the records have a layout and a default for each field, and no host-only header.
// A shared header that includes a CPU-only header fails to compile in the CUDA container. That compile is the proof;
// the test only takes the function's address, which needs no GPU.

#include <gtest/gtest.h>

#include "fluidity/pressure/viscosity_geometry.h"

namespace fluidity::pressure {
namespace {

// Builds one value of each record of the header from the numbers in `output` and writes their sum to `output[0]`.
__global__ void BuildEveryViscosityRecord(double* output) {
  CellEighthGeometry eighth;
  eighth.filled_volume_in_cell_eighth[7] = output[0];
  eighth.liquid_covered_area = output[1];
  FacePieceCentre centre;
  centre.liquid_covered_open_centre = {.x = output[2], .y = 0, .z = 0};
  output[0] = eighth.filled_volume_in_cell_eighth[7] + eighth.liquid_covered_area + eighth.liquid_covered_solid_centre.x
      + centre.liquid_covered_open_centre.x;
}

TEST(BuildEveryViscosityRecord, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &BuildEveryViscosityRecord;
  EXPECT_NE(function_address, nullptr);
}

}  // namespace
}  // namespace fluidity::pressure
