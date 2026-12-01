// Proves that the shared headers transfer/fill_face.h and transfer/filled_velocity.h compile as GPU code: label no_gpu.
//
// The GPU function below is never launched. Compiling it in the CUDA container makes the CUDA compiler generate GPU
// code for ComputeFill and ComputeFilledVelocity with the face search and the fit they call. A shared function that
// calls a CPU-only function fails to compile in the CUDA container. That compile is the proof; the test only takes the
// function's address, which needs no GPU.

#include <gtest/gtest.h>

#include <cstdint>

#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/transfer/face_value_types.h"
#include "fluidity/transfer/fill_face.h"
#include "fluidity/transfer/filled_velocity.h"
#include "fluidity/transfer/on_processor_views.h"
#include "fluidity/transfer/transfer_error.h"

namespace fluidity::transfer {
namespace {

// Fills the first face for the first side twice, once as ComputeFill and once as ComputeFilledVelocity, and writes the
// velocities, the kinds and the errors to the results.
__global__ void ComputeBothFills(
    const grid::GridTables* tables,
    const GridSnapshotOnProcessor* snapshot,
    const SolidsAtFacesOnProcessor* solids,
    const grid::FacePlaceIndex* faces,
    const contact::PlateSide* sides,
    const std::uint8_t* was_solved,
    double* velocities,
    std::uint8_t* kinds,
    std::uint8_t* errors
) {
  TransferError fill_error = TransferError::kNone;
  const FilledVelocity fill = ComputeFill(*tables, *snapshot, *solids, faces[0], sides[0], was_solved, &fill_error);
  TransferError saved_error = TransferError::kNone;
  const FilledVelocity saved =
      ComputeFilledVelocity(*tables, *snapshot, *solids, {.face = faces[0], .side = sides[0]}, &saved_error);
  velocities[0] = fill.velocity;
  velocities[1] = saved.velocity;
  kinds[0] = static_cast<std::uint8_t>(fill.kind);
  kinds[1] = static_cast<std::uint8_t>(saved.kind);
  errors[0] = static_cast<std::uint8_t>(fill_error);
  errors[1] = static_cast<std::uint8_t>(saved_error);
}

TEST(ComputeBothFills, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &ComputeBothFills;
  EXPECT_NE(function_address, nullptr);
}

}  // namespace
}  // namespace fluidity::transfer
