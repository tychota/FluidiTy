// Proves that the shared header pressure/pressure_equation_types.h compiles as GPU code: label no_gpu.
//
// The GPU function below is never launched. Compiling it in the CUDA container makes the CUDA compiler read every type
// of the header in GPU code: the types have a layout and a default for each field, and no host-only header. A shared
// header that includes a CPU-only header fails to compile in the CUDA container. That compile is the proof; the test
// only takes the function's address, which needs no GPU.

#include <gtest/gtest.h>

#include "fluidity/pressure/pressure_equation_types.h"

namespace fluidity::pressure {
namespace {

// Builds one value of every type of the header from the numbers in `output` and writes their sum to `output[0]`.
__global__ void BuildEveryEquationType(double* output) {
  CellEquation equation;
  equation.added_volume_rate = output[0];
  CellConnection connection;
  connection.flow_per_pressure = output[1];
  connection.equation_low = kNoEquation;
  PressureBlob blob;
  blob.blob_class = BlobClass::kCanBeSqueezed;
  blob.pressure_offset = output[2];
  FreeSolidPush push;
  push.force_per_pressure = {.x = output[3], .y = 0, .z = 0};
  FreeSolidInertia inertia;
  inertia.mass = output[4];
  MaterialBoundary boundary;
  boundary.low_share = output[5];
  BlockingMaterialFace blocking_face;
  blocking_face.face_mass = output[6];
  SealedGasBlob gas_blob;
  gas_blob.gas_volume = output[7];
  const SealedBlobCheck check = SealedBlobCheck::kWhenRatesApplied;
  output[0] = equation.added_volume_rate + connection.flow_per_pressure + blob.pressure_offset
      + push.force_per_pressure.x + inertia.mass + boundary.low_share + blocking_face.face_mass + gas_blob.gas_volume
      + static_cast<double>(check) + static_cast<double>(kNoBlob);
}

TEST(BuildEveryEquationType, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &BuildEveryEquationType;
  EXPECT_NE(function_address, nullptr);
}

}  // namespace
}  // namespace fluidity::pressure
