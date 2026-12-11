// Proves that the shared header pressure/coupled_pieces_steps.h compiles as GPU code: label no_gpu.
//
// The GPU functions below are never launched. Compiling them in the CUDA container makes the CUDA compiler read every
// step of the header in GPU code: the checks of the given material velocities, of the given free-solid motions and of
// the scale of the faces, the push of a connection with the far end of a sealed gas blob, the volume error, the own
// weight and the start pressure of a sealed gas blob, the velocity and the push of a blocking-material face, and the
// push of a free solid, with the group partials and the push sums of pressure/pressure_solve_steps.h that it follows.
// It also reads the steps of pressure/solve_pieces_steps.h that the given velocities added (the free-solid flows of a
// cell, the volume error and the own weight with faces). A shared header that includes a CPU-only header fails to
// compile in the CUDA container. That compile is the proof; the tests only take the functions' addresses, which needs
// no GPU.

#include <gtest/gtest.h>

#include <cstdint>

#include "fluidity/pressure/coupled_pieces_steps.h"
#include "fluidity/pressure/pressure_solve_steps.h"

namespace fluidity::pressure {
namespace {

// One thread for each item: the checks, the pushes and the blob steps.
__global__ void ApplyEveryCoupledPieceStep(
    const EquationArrays* arrays,
    const double* pressure,
    const double* velocity,
    const double* material_velocity,
    const double* free_solid_motion,
    const double* material_face_scale,
    const double* connection_scale,
    double* gas_pressures,
    double* push,
    double* volume_errors,
    double* own_weights,
    double* face_values,
    double* solid_pushes,
    std::uint64_t* failure_keys
) {
  const std::uint32_t item = threadIdx.x;
  std::uint64_t key = CheckGivenMaterialVelocityAt(*arrays, material_velocity, item).failure_key
      + CheckGivenMotionAt(free_solid_motion, item).failure_key
      + CheckMaterialFaceScaleAt(*arrays, material_face_scale, item).failure_key
      + ApplyPushOfConnectionAt(*arrays, pressure, gas_pressures, GivenTerms::kLeftOut, 1e-3, item, push).failure_key
      + ApplySealedGasVolumeErrorAt(*arrays, 1e-3, GivenTerms::kIncluded, gas_pressures, velocity, item, volume_errors)
            .failure_key
      + ApplySealedGasOwnWeightAt(*arrays, 1e-3, connection_scale, item, own_weights).failure_key
      + ApplyMaterialVelocityOfFaceAt(*arrays, pressure, item, face_values).failure_key
      + ApplyMaterialPushAt(*arrays, pressure, 1e-3, item, face_values).failure_key
      + ApplySolidPushAt(*arrays, 1e-3, item, solid_pushes).failure_key;
  ApplyStartPressureOfBlobAt(*arrays, item, gas_pressures);
  key += ToCoupledPieceFailureKey(kPassSolidPushes, item);
  failure_keys[item] = key;
}

TEST(ApplyEveryCoupledPieceStep, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &ApplyEveryCoupledPieceStep;
  EXPECT_NE(function_address, nullptr);
}

// One thread for each equation: the steps of the cells that the given velocities and the faces changed, and the group
// partials and push sums of the free solids.
__global__ void ApplyEveryGivenVelocityStep(
    const EquationArrays* arrays,
    const double* pressure,
    const double* velocity,
    const double* material_velocity,
    const double* free_solid_motion,
    const double* motion_before_pressure,
    const double* material_face_scale,
    const double* connection_scale,
    double* cell_values,
    std::uint64_t* failure_keys
) {
  const std::uint32_t item = threadIdx.x;
  const GivenMotion given = {
      .material_velocity = material_velocity,
      .free_solid_motion = free_solid_motion,
      .free_solid_motion_before_pressure = motion_before_pressure,
  };
  const EquationValue error =
      ComputeVolumeErrorOfEquationAt(*arrays, pressure, velocity, given, item, GivenTerms::kIncluded);
  const EquationValue weight = ComputeOwnWeightOfEquation(*arrays, connection_scale, material_face_scale, item);
  cell_values[item] = ApplyFreeSolidFlowsOfEquation(*arrays, given, GivenTerms::kLeftOut, item, error.value)
      + ApplyMaterialFaceWeightsOfEquation(*arrays, material_face_scale, item, weight.value)
      + ApplyMaterialFaceFlowChangesOfEquation(*arrays, pressure, material_velocity, item, GivenTerms::kIncluded, 0.0);
  failure_keys[item] =
      ApplyVolumeErrorAt(*arrays, pressure, velocity, given, GivenTerms::kLeftOut, item, cell_values).failure_key
      + ApplyOwnWeightAt(*arrays, connection_scale, material_face_scale, item, cell_values).failure_key;
  ApplyPushGroupPartialAt(*arrays, arrays->free_solids, pressure, item);
  ApplyPushSumOfSolidAt(*arrays, arrays->free_solids, item);
}

TEST(ApplyEveryGivenVelocityStep, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &ApplyEveryGivenVelocityStep;
  EXPECT_NE(function_address, nullptr);
}

}  // namespace
}  // namespace fluidity::pressure
