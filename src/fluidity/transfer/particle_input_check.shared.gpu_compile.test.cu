// Proves that the shared header transfer/particle_input_check.h compiles as GPU code: label no_gpu.
//
// The GPU function below is never launched. Compiling it in the CUDA container makes the CUDA compiler generate GPU
// code for CheckParticleInput, which it does only where GPU code calls it. ParticleFields and TransferFailure are read
// and written by GPU code. The compile is the proof; the test only takes the function's address, which needs no GPU.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>

#include "fluidity/particles/particle_fields.h"
#include "fluidity/transfer/particle_input_check.h"
#include "fluidity/transfer/transfer_error.h"

namespace fluidity::transfer {
namespace {

// Checks the first `particle_count` particles and writes the error and the failure to the results.
__global__ void ComputeParticleInputCheck(
    particles::ParticleFields particle_fields,
    std::size_t particle_count,
    std::uint8_t* errors,
    TransferFailure* failures
) {
  errors[0] = static_cast<std::uint8_t>(CheckParticleInput(particle_fields, 0, particle_count, &failures[0]));
}

TEST(ComputeParticleInputCheck, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &ComputeParticleInputCheck;
  EXPECT_NE(function_address, nullptr);
}

}  // namespace
}  // namespace fluidity::transfer
