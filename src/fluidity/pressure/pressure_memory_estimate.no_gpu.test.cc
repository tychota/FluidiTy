// Needs a build with GPU code on a machine without a usable GPU: label no_gpu. Runs in the CUDA container only.

#include "fluidity/pressure/pressure_memory_estimate.h"

#include <gtest/gtest.h>

#include <expected>

#include "fluidity/base/memory_count.h"
#include "fluidity/base/run_on.h"
#include "fluidity/pressure/pressure_error.h"

namespace fluidity::pressure {
namespace {

// The stack of the GPU functions is counted for a GPU that can run, so a machine without one gives kRunOnCallFailed
// rather than an entry of 0 bytes.
TEST(BuildPressureStackEstimate, OnGpuWithoutAGpu_IsRunOnCallFailed) {
  const std::expected<MemoryEstimateEntry, PressureFailure> entry = BuildPressureStackEstimate(RunOn::kGpu);
  ASSERT_FALSE(entry.has_value());
  EXPECT_EQ(entry.error().error, PressureError::kRunOnCallFailed);
}

}  // namespace
}  // namespace fluidity::pressure
