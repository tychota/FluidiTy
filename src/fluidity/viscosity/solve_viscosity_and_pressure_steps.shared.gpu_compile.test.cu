// Proves that the shared header viscosity/solve_viscosity_and_pressure_steps.h compiles as GPU code: label no_gpu.
//
// The GPU function below is never launched. Compiling it in the CUDA container makes the CUDA compiler generate GPU
// code for the per-thread step of every stage of the joint solve (through ApplyJointStageAt), for the partial of a dot
// product of two cell arrays and for the failure found again from a key. The CUDA compiler generates GPU code for a
// shared function only where GPU code uses it, so each function is used here once. A shared header that includes a
// CPU-only header fails to compile in the CUDA container. That compile is the proof; the test only takes the
// function's address, which needs no GPU.

#include <gtest/gtest.h>

#include <cstdint>

#include "fluidity/viscosity/solve_viscosity_and_pressure_steps.h"

namespace fluidity::viscosity {
namespace {

// Runs the partial of cell block 0, the failure found again from a key, then one thread of every stage of the joint
// solve, and writes a number that depends on each result to `output`.
__global__ void ComputeWithEverySharedJointStep(const JointState state, const JointStageArgs args, double* output) {
  output[0] = ComputeCellDotOfBlock(args.first, args.second, 0);
  const ViscosityFailure failure =
      FindJointFailureOfKey(state, args.output, ToViscosityFailureKey(kPassJointDirection, 0, 0, 2));
  output[1] = static_cast<double>(failure.error) + failure.magnitude + static_cast<double>(failure.cell_index.value);
  std::uint64_t key_sum = 0;
  for (std::uint32_t stage = 0; stage <= static_cast<std::uint32_t>(JointStage::kErrorLessSealedShare); ++stage) {
    key_sum += ApplyJointStageAt(state, static_cast<JointStage>(stage), args, 0);
  }
  output[2] = static_cast<double>(key_sum);
}

TEST(ComputeWithEverySharedJointStep, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &ComputeWithEverySharedJointStep;
  EXPECT_NE(function_address, nullptr);
}

}  // namespace
}  // namespace fluidity::viscosity
