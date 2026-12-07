// Proves that the shared header pressure/pressure_solve_steps.h compiles as GPU code: label no_gpu.
//
// The GPU function below is never launched. Compiling it in the CUDA container makes the CUDA compiler read
// ComputeLocalProductOfEquation, ComputeRightSideOfEquation, ComputeCorrectedVelocityOfConnection,
// ComputeErrorLessSealedShare, ComputeSolidVelocityChange, ComputeResponseOfPush, ComputeDotOfSolid and
// ComputeIsWithinVolumeErrorLimit (and the functions they use) in GPU code. A shared header that includes a CPU-only
// header fails to compile in the CUDA container. That compile is the proof; the test only takes the function's
// address, which needs no GPU.

#include <gtest/gtest.h>

#include <cstdint>

#include "fluidity/pressure/pressure_solve_steps.h"

namespace fluidity::pressure {
namespace {

// One thread per push: writes the value of every step for the push `item`.
__global__ void ApplyEverySolveStep(
    const EquationArrays* arrays,
    const FreeSolidPush* pushes,
    const double* direction,
    const double* pressure,
    const double* velocity,
    double step_duration,
    double* values
) {
  const std::uint32_t item = threadIdx.x;
  const FreeSolidPush& push = pushes[item];
  const CellEquation& equation = arrays->cell_equations[push.equation_index];
  const CellConnection& connection = arrays->connections[0];
  const FreeSolidPushSum velocity_change = ComputeSolidVelocityChange(
      arrays->guided_inverse_masses[push.solid_index],
      arrays->free_solid_push_sums[push.solid_index],
      step_duration
  );
  values[item] = ComputeLocalProductOfEquation(*arrays, direction, push.equation_index).value
      + ComputeRightSideOfEquation(*arrays, push.equation_index)
      + ComputeCorrectedVelocityOfConnection(*arrays, pressure, connection, velocity[0]).value
      + ComputeErrorLessSealedShare(equation, PressureBlob{}, 1.0) + velocity_change.force.x
      + ComputeResponseOfPush(push, velocity_change)
      + ComputeDotOfSolid(arrays->free_solid_push_sums[push.solid_index], velocity_change)
      + (ComputeIsWithinVolumeErrorLimit(equation, 1.0, 1e-5) ? 1.0 : 0.0);
}

TEST(ApplyEverySolveStep, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &ApplyEverySolveStep;
  EXPECT_NE(function_address, nullptr);
}

}  // namespace
}  // namespace fluidity::pressure
