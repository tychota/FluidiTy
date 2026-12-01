// Proves that the shared header transfer/same_side_weights.h compiles as GPU code: label no_gpu.
//
// The GPU function below is never launched. Compiling it in the CUDA container makes the CUDA compiler generate GPU
// code for FindSameSideFaces and ComputeParticleSums, and for ParticleSums read and written by GPU code, which it does
// only where GPU code calls them. A shared function that calls a CPU-only function fails to compile in the CUDA
// container. That compile is the proof; the test only takes the function's address, which needs no GPU.

#include <gtest/gtest.h>

#include <cstdint>

#include "fluidity/base/axis.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/nearby_face_weights.h"
#include "fluidity/transfer/on_processor_views.h"
#include "fluidity/transfer/same_side_weights.h"
#include "fluidity/transfer/transfer_error.h"

namespace fluidity::transfer {
namespace {

// Finds the same-side mask of the first position and the sums of every position, and writes the mask words, the error,
// the failing axis and the first weight sum to the results.
__global__ void ComputeSameSideSums(
    const grid::GridTables* tables,
    const SolidsAtFacesOnProcessor* solids_at_faces,
    const Vec3* positions,
    const contact::PlateSide* particle_sides,
    std::uint64_t* mask_words,
    std::uint8_t* errors,
    std::uint8_t* failing_axes,
    double* weight_sums
) {
  grid::GridError grid_error = grid::GridError::kNone;
  const grid::NearbyFaceList face_list = grid::FindNearbyFaces(
      *tables,
      positions[0],
      Axis::kX,
      grid::CellBlockIndex{.value = grid::kNoIndex},
      &grid_error
  );
  const grid::NearbyFaceMask same_side_mask = FindSameSideFaces(face_list, *solids_at_faces, particle_sides[0]);
  for (int word = 0; word < 4; ++word) {
    mask_words[word] = same_side_mask.bits[word];
  }
  TransferError error = TransferError::kNone;
  Axis failing_axis = Axis::kX;
  const ParticleSums particle_sums =
      ComputeParticleSums(*tables, positions[0], particle_sides[0], *solids_at_faces, &error, &failing_axis);
  errors[0] = static_cast<std::uint8_t>(error);
  failing_axes[0] = static_cast<std::uint8_t>(failing_axis);
  for (int axis_number = 0; axis_number < 3; ++axis_number) {
    weight_sums[axis_number] = particle_sums.axis[axis_number].weight_sum;
  }
}

TEST(ComputeSameSideSums, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &ComputeSameSideSums;
  EXPECT_NE(function_address, nullptr);
}

}  // namespace
}  // namespace fluidity::transfer
