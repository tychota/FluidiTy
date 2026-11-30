// Proves that the shared headers transfer/face_value_types.h, transfer/grid_at_particle.h and
// transfer/on_processor_views.h compile as GPU code: label no_gpu.
//
// The GPU function below is never launched. Compiling it in the CUDA container makes the CUDA compiler generate GPU
// code for the types that GPU code reads and writes through plain pointers. The CUDA compiler generates GPU code for a
// shared type only where GPU code uses it, so each type is used here once. A shared header that includes a CPU-only
// header fails to compile in the CUDA container. That compile is the proof; the test only takes the function's
// address, which needs no GPU.

#include <gtest/gtest.h>

#include <cstdint>

#include "fluidity/transfer/face_value_types.h"
#include "fluidity/transfer/grid_at_particle.h"
#include "fluidity/transfer/on_processor_views.h"

namespace fluidity::transfer {
namespace {

// The outputs the GPU function writes, and the arrays it reads.
struct SharedArrayOutputs {
  GridAtParticle* grid_at_particle;
  SidesAtFace* sides_at_face;
  FilledVelocity* filled_velocity;
  double* results;
};

// Writes one value of each shared type from the first face of the arrays that `solids` and `snapshot` point to.
// The fixed-size members are C arrays, so GPU code indexes them: side[1] and at_side[1] are read and written here.
__global__ void ComputeWithEverySharedArrayType(
    SharedArrayOutputs outputs,
    SolidsAtFacesOnProcessor solids,
    GridSnapshotOnProcessor snapshot
) {
  outputs.grid_at_particle->grid_only_reason = GridOnlyReason::kSpreadNotInvertible;
  outputs.grid_at_particle->own_motion.x = snapshot.velocity[0];
  outputs.grid_at_particle->fitted_velocity_change.xx = solids.time;
  outputs.grid_at_particle->exact_velocity_change.zz = static_cast<double>(kGridOnlyReasonCount);
  outputs.grid_at_particle->carries_fitted_change = snapshot.filled_from_solved == nullptr;
  outputs.sides_at_face->count = snapshot.outside_solid[0] + solids.outside_solid[0] + snapshot.is_source[0];
  outputs.sides_at_face->side[1] = snapshot.side[0];
  outputs.filled_velocity->side = solids.side[0];
  outputs.filled_velocity->velocity = solids.solid_velocity[0].distance;
  outputs.filled_velocity->kind =
      snapshot.value_kind[0] == FaceValueKind::kFromSolve ? FillKind::kNoSolvedSource : FillKind::kNotNeeded;
  outputs.results[0] = snapshot.side[0].plate_id;
  outputs.results[2] = snapshot.filled[0].at_side[1].velocity;
  outputs.results[3] =
      snapshot.filled_from_solved == nullptr ? 0.0 : snapshot.filled_from_solved[0].at_side[1].velocity;
  outputs.results[4] = outputs.sides_at_face->side[1].plate_id;
  outputs.results[1] = snapshot.filled == nullptr ? 0.0 : 1.0;
}

TEST(ComputeWithEverySharedArrayType, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &ComputeWithEverySharedArrayType;
  EXPECT_NE(function_address, nullptr);
}

}  // namespace
}  // namespace fluidity::transfer
