// Needs a build with GPU code on a machine without a usable GPU: label no_gpu. Runs in the CUDA container only.

#include <gtest/gtest.h>

#include <expected>

#include "fluidity/base/run_on.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/testing/ladder_scenes.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

// BuildPressureLadder has no GPU half yet (Task 43), and a machine without a GPU holds no GPU array, so the ladder is
// never handed GPU buffers: the buffers on the GPU fail to build with kRunOnCallFailed, before the call is reached, and
// the same buffers on the CPU build. The processor check of the call itself (kRunOnCallFailed for buffers that are not
// on the CPU) cannot be reached with GPU buffers here, so it is compiled, not run.
TEST(BuildPressureLadder, GpuWithoutAGpu_IsRunOnCallFailed) {
  const BufferSizes sizes = BuildLadderBufferSizes(4, 0);
  const std::expected<PressureBuffersHeld, PressureFailure> gpu_buffers = BuildHeldPressureBuffers(sizes, RunOn::kGpu);
  ASSERT_FALSE(gpu_buffers.has_value());
  EXPECT_EQ(gpu_buffers.error().error, PressureError::kRunOnCallFailed);

  const std::expected<PressureBuffersHeld, PressureFailure> cpu_buffers = BuildHeldPressureBuffers(sizes, RunOn::kCpu);
  EXPECT_TRUE(cpu_buffers.has_value());
}

}  // namespace
}  // namespace fluidity::pressure
