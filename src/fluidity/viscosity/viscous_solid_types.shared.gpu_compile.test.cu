// Proves that the shared header viscosity/viscous_solid_types.h compiles as GPU code: label no_gpu.
//
// The GPU function below is never launched. Compiling it in the CUDA container makes the CUDA compiler generate GPU
// code that reads the fields of the three records, all but ViscousMaterialFace's blocked_area and coverage_volume_rate,
// whose GPU layout only the static_asserts pin. The static_asserts run in device code too: the CUDA compiler checks
// the sizes and offsets that the CPU compiler checks. A shared header that includes a CPU-only header fails to compile
// in the CUDA container. That compile is the proof; the test only takes the function's address, which needs no GPU.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>

#include "fluidity/viscosity/viscous_solid_types.h"

namespace fluidity::viscosity {
namespace {

static_assert(sizeof(ViscousMaterialFace) == 48, "one layout of ViscousMaterialFace on both processors");
static_assert(offsetof(ViscousMaterialFace, face_piece_index) == 0, "one layout of ViscousMaterialFace");
static_assert(offsetof(ViscousMaterialFace, material_set) == 4, "one layout of ViscousMaterialFace");
static_assert(offsetof(ViscousMaterialFace, face_mass) == 8, "one layout of ViscousMaterialFace");
static_assert(offsetof(ViscousMaterialFace, velocity_before_pressure) == 16, "one layout of ViscousMaterialFace");
static_assert(offsetof(ViscousMaterialFace, blocked_area) == 24, "one layout of ViscousMaterialFace");
static_assert(offsetof(ViscousMaterialFace, coverage_volume_rate) == 32, "one layout of ViscousMaterialFace");
static_assert(offsetof(ViscousMaterialFace, blocking_face_index) == 40, "one layout of ViscousMaterialFace");
static_assert(sizeof(FreeSolidForViscousSolve) == 112, "one layout of FreeSolidForViscousSolve on both processors");
static_assert(offsetof(FreeSolidForViscousSolve, mass) == 0, "one layout of FreeSolidForViscousSolve");
static_assert(offsetof(FreeSolidForViscousSolve, inertia_at_start) == 8, "one layout of FreeSolidForViscousSolve");
static_assert(offsetof(FreeSolidForViscousSolve, origin_at_start) == 80, "one layout of FreeSolidForViscousSolve");
static_assert(offsetof(FreeSolidForViscousSolve, solid_entry) == 104, "one layout of FreeSolidForViscousSolve");
static_assert(sizeof(MaterialFaceWords) == 16, "one layout of MaterialFaceWords on both processors");
static_assert(offsetof(MaterialFaceWords, second_word) == 8, "one layout of MaterialFaceWords");
static_assert(sizeof(ViscousPushOnSolid) == 48, "one layout of ViscousPushOnSolid on both processors");
static_assert(offsetof(ViscousPushOnSolid, push) == 0, "one layout of ViscousPushOnSolid");
static_assert(offsetof(ViscousPushOnSolid, turning_push) == 24, "one layout of ViscousPushOnSolid");

// Reads every field of the three records into `total` and writes the push of the first face on the first solid.
__global__ void ComputeWithEverySharedSolidField(
    const ViscousMaterialFace* faces,
    const FreeSolidForViscousSolve* solids,
    const MaterialFaceWords* words,
    ViscousPushOnSolid* pushes,
    double* total
) {
  const ViscousMaterialFace& face = faces[0];
  const FreeSolidForViscousSolve& solid = solids[0];
  const bool has_blocking_face = face.blocking_face_index != kNoBlockingFace;
  *total = static_cast<double>(face.face_piece_index.value) + static_cast<double>(face.material_set) + face.face_mass
      + face.velocity_before_pressure + (has_blocking_face ? 1.0 : 0.0) + solid.mass + solid.inertia_at_start.xx
      + solid.origin_at_start.x + static_cast<double>(solid.solid_entry);
  *total += FindMassOfMaterialFace(words[0].second_word)
      + static_cast<double>(FindFacePlaceOfMaterialFace(words[0].first_word));
  pushes[0].push = Vec3{.x = face.face_mass, .y = 0.0, .z = 0.0};
  pushes[0].turning_push = solid.origin_at_start;
}

TEST(ComputeWithEverySharedSolidField, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &ComputeWithEverySharedSolidField;
  EXPECT_NE(function_address, nullptr);
}

}  // namespace
}  // namespace fluidity::viscosity
