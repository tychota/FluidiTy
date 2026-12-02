// Proves that the shared header transfer/grid_at_particle.h compiles as GPU code with ComputeGridAtParticle: label
// no_gpu.
//
// The GPU function below is never launched. Compiling it in the CUDA container makes the CUDA compiler generate GPU
// code for ComputeGridAtParticle with the nearby-face search, the weights and the reads of the two snapshots it calls.
// A shared function that calls a CPU-only function fails to compile in the CUDA container. That compile is the proof;
// the test only takes the function's address, which needs no GPU.

#include <gtest/gtest.h>

#include <cstdint>

#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/transfer/grid_at_particle.h"
#include "fluidity/transfer/on_processor_views.h"
#include "fluidity/transfer/transfer_error.h"

namespace fluidity::transfer {
namespace {

// Computes the record of the first particle and writes it, its error and the failing face to the results.
__global__ void ComputeRecordOfFirstParticle(
    const grid::GridTables* tables,
    const GridSnapshotOnProcessor* before_forces,
    const GridSnapshotOnProcessor* after_pressure,
    const std::uint8_t* cell_was_solved,
    const SidesAtFace* sides_reaching,
    const Vec3* positions,
    const Vec3* velocities,
    const std::uint8_t* flags,
    GridAtParticle* records,
    std::uint8_t* errors,
    std::uint32_t* failing_faces
) {
  TransferError error = TransferError::kNone;
  grid::FacePlaceIndex failing_face = {.value = grid::kNoIndex};
  records[0] = ComputeGridAtParticle(
      *tables,
      *before_forces,
      *after_pressure,
      cell_was_solved,
      sides_reaching,
      positions[0],
      contact::PlateSide{},
      velocities[0],
      flags[0],
      &error,
      &failing_face
  );
  errors[0] = static_cast<std::uint8_t>(error);
  failing_faces[0] = failing_face.value;
}

TEST(ComputeGridAtParticle, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &ComputeRecordOfFirstParticle;
  EXPECT_NE(function_address, nullptr);
}

}  // namespace
}  // namespace fluidity::transfer
