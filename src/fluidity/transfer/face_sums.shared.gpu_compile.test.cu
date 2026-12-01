// Proves that the shared header transfer/face_sums.h compiles as GPU code: label no_gpu.
//
// The GPU function below is never launched. Compiling it in the CUDA container makes the CUDA compiler generate GPU
// code for ComputeFaceContribution and ComputeFaceSums, which it does only where GPU code calls them. A shared function
// that calls a CPU-only function fails to compile in the CUDA container. That compile is the proof; the test only takes
// the function's address, which needs no GPU.

#include <gtest/gtest.h>

#include "fluidity/base/axis.h"
#include "fluidity/base/mat3.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/nearby_face_weights.h"
#include "fluidity/transfer/face_sums.h"
#include "fluidity/transfer/transfer_error.h"

namespace fluidity::transfer {
namespace {

// Adds up the contribution of one particle and the sums of one face, and writes the numbers and the failure error to
// `results`.
__global__ void ComputeFaceSumsOfOneFace(
    const grid::GridTables* tables,
    const FaceSumsInputs* inputs,
    const grid::FaceWeight* face_weight,
    const Mat3* matrix,
    grid::FacePlaceIndex face,
    double* results
) {
  const FaceContribution contribution =
      ComputeFaceContribution(*face_weight, Axis::kX, 2.0, Vec3{.x = 1.0, .y = 0.0, .z = 0.0}, matrix, matrix, 1e-3);
  TransferFailure failure;
  const FaceSums face_sums = ComputeFaceSums(*tables, face, *inputs, &failure);
  results[0] = contribution.mass + contribution.momentum + contribution.force + contribution.weight;
  results[1] = face_sums.mass + face_sums.momentum + face_sums.force + face_sums.weight_sum + face_sums.velocity;
  results[2] = static_cast<double>(face_sums.kind);
  results[3] = static_cast<double>(face_sums.sides_reaching.count);
  results[4] = static_cast<double>(failure.error);
}

TEST(ComputeFaceSumsOfOneFace, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &ComputeFaceSumsOfOneFace;
  EXPECT_NE(function_address, nullptr);
}

}  // namespace
}  // namespace fluidity::transfer
