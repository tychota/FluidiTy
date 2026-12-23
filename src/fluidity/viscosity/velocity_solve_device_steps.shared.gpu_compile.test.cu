// Proves that the shared header viscosity/velocity_solve_device_steps.h compiles as GPU code: label no_gpu.
//
// The GPU function below is never launched. Compiling it in the CUDA container makes the CUDA compiler generate GPU
// code for the per-thread step of every stage of the inner solve (through ApplyInnerStageAt), for the diagonal step,
// for the failure found again from a key, for the largest of a block, for the sum of the partials and for the check of
// a normal number. The CUDA compiler generates GPU code for a shared function only where GPU code uses it, so each
// function is used here once. A shared header that includes a CPU-only header fails to compile in the CUDA container.
// That compile is the proof; the test only takes the function's address, which needs no GPU.

#include <gtest/gtest.h>

#include <cstdint>

#include "fluidity/viscosity/velocity_solve_device_steps.h"

namespace fluidity::viscosity {
namespace {

// Runs the diagonal of face place 0, the largest of block 0, the sum of the partials, the check of a normal number and
// the failure found again from a key, then one thread of every stage of the inner solve, and writes a number that
// depends on each result to `output`.
__global__ void ComputeWithEverySharedInnerSolveStep(const InnerSolveState state, double* output) {
  output[0] = static_cast<double>(ApplyDiagonalAt(state, 0));
  output[1] = ComputeLargestOfBlock(state.direction_call.face_inertia, state.error, 0);
  output[2] = ComputeTreeSumOfPartials(state.partials, state.block_count);
  output[3] = ComputeIsNormalNumber(output[2]) ? 1.0 : 0.0;
  const ViscosityFailure failure = FindSolveFailureOfKey(state, ToViscosityFailureKey(kPassSolveStart, 0, 0, 3));
  output[4] =
      static_cast<double>(failure.error) + failure.magnitude + static_cast<double>(failure.face_piece_index.value);
  const InnerStageArgs args;
  std::uint64_t key_sum = 0;
  for (std::uint32_t stage = 0; stage <= static_cast<std::uint32_t>(InnerSolveStage::kAccept); ++stage) {
    key_sum += ApplyInnerStageAt(state, static_cast<InnerSolveStage>(stage), args, 0);
  }
  output[5] = static_cast<double>(key_sum);
}

TEST(ComputeWithEverySharedInnerSolveStep, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &ComputeWithEverySharedInnerSolveStep;
  EXPECT_NE(function_address, nullptr);
}

}  // namespace
}  // namespace fluidity::viscosity
