// Needs a build with GPU code on a machine without a usable GPU: label no_gpu. Runs in the CUDA container only.

#include "fluidity/viscosity/viscosity_memory_estimate.h"

#include <gtest/gtest.h>

#include <expected>

#include "fluidity/base/memory_count.h"
#include "fluidity/base/run_on.h"
#include "fluidity/viscosity/viscosity_error.h"

namespace fluidity::viscosity {
namespace {

// The stack of the GPU functions is counted for a GPU that can run, so a machine without one gives kRunOnCallFailed
// rather than an entry of 0 bytes (a run would then reserve no stack and fail at its first launch, not at setup).
TEST(BuildViscosityStackEstimate, OnGpuWithoutAGpu_IsRunOnCallFailed) {
  const std::expected<MemoryEstimateEntry, ViscosityFailure> entry = BuildViscosityStackEstimate(RunOn::kGpu);
  ASSERT_FALSE(entry.has_value());
  EXPECT_EQ(entry.error().error, ViscosityError::kRunOnCallFailed);
}

}  // namespace
}  // namespace fluidity::viscosity
