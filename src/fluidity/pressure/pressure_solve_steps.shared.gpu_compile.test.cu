// Proves that the shared header pressure/pressure_solve_steps.h compiles as GPU code: label no_gpu.
//
// The GPU function below is never launched. Compiling it in the CUDA container makes the CUDA compiler read
// ComputeLocalProductOfEquation, ComputeRightSideOfEquation, ComputeCorrectedVelocityOfConnection,
// ComputeCorrectedVelocityOfBlobConnection,
// ComputeErrorLessSealedShare, ComputeSolidVelocityChange, ComputeResponseOfPush, ComputeDotOfSolid and
// ComputeIsWithinVolumeErrorLimit (and the functions they use) in GPU code. A shared header that includes a CPU-only
// header fails to compile in the CUDA container. That compile is the proof; the test only takes the function's
// address, which needs no GPU. A second function reads the steps of the GPU half of the solve (the failing items, the
// push sums, the direction, the step, the scalar steps and the packing of the ladder's failure key).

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
      + ComputeCorrectedVelocityOfBlobConnection(*arrays, pressure, connection, velocity[0], pressure[0]).value
      + ComputeErrorLessSealedShare(equation, PressureBlob{}, 1.0) + velocity_change.force.x
      + ComputeResponseOfPush(push, velocity_change)
      + ComputeDotOfSolid(arrays->free_solid_push_sums[push.solid_index], velocity_change)
      + (ComputeIsWithinVolumeErrorLimit(equation, 1.0, 1e-5) ? 1.0 : 0.0);
}

// One thread per item of the launches of the GPU half of the solve: the push groups, the solids, the cells, the
// connections and the scalar steps.
__global__ void ApplyEveryLaunchStep(
    const EquationArrays* arrays,
    const FreeSolidArrays* solids,
    const PressureBlob* blobs,
    const double* direction,
    const double* velocity,
    double* values,
    std::uint64_t* failure_keys,
    std::uint32_t* flags
) {
  const std::uint32_t item = threadIdx.x;
  failure_keys[item] = CheckInputPressureAt(*arrays, direction, item).failure_key
      ^ ApplyLocalProductAt(*arrays, direction, item, values).failure_key
      ^ ApplyPushResponsesAt(*arrays, *solids, item, values).failure_key
      ^ ApplyRightSideAt(*arrays, item, values).failure_key
      ^ ApplyTrueErrorAt(*arrays, blobs, direction, item, values).failure_key
      ^ CheckRunningErrorAt(*arrays, direction, 1e-5, item, flags).failure_key
      ^ ApplyCorrectionAt(*arrays, direction, velocity, item, values).failure_key
      ^ ToLadderFailureKeyOfSettled(ToSettledLadderFailureKey(failure_keys[item]));
  ApplyPushGroupPartialAt(*arrays, *solids, direction, item);
  ApplyPushSumOfSolidAt(*arrays, *solids, item);
  ApplySolidChangeAt(*arrays, *solids, 1e-3, item);
  ApplyDirectionAt(*arrays, direction, 0.5, 1, item, values);
  ApplyStepAt(*arrays, 0.5, direction, direction, item, values, values);
  const ScalarStep carry = ComputeCarryRatioOfRz(values[0], 1, values[1]);
  const ScalarStep step = ComputeStepLengthOfDq(values[0], values[1], values[2]);
  const SolveEnd end = ComputeEndOfRunningError(item, 8, flags[0], 1, values[0], 1e-3, values[1]);
  values[item] += carry.value + step.value + ComputeDotOfFreeSolids(*arrays, 1e-3) + static_cast<double>(end);
}

TEST(ApplyEveryLaunchStep, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &ApplyEveryLaunchStep;
  EXPECT_NE(function_address, nullptr);
}

TEST(ApplyEverySolveStep, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &ApplyEverySolveStep;
  EXPECT_NE(function_address, nullptr);
}

}  // namespace
}  // namespace fluidity::pressure
