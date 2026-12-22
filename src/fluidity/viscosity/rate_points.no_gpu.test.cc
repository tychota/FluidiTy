// Needs a build with GPU code on a machine without a usable GPU: label no_gpu. Runs in the CUDA container only.

#include "fluidity/viscosity/rate_points.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/viscosity/failure_mapping.h"
#include "fluidity/viscosity/testing/rate_point_fixture.h"
#include "fluidity/viscosity/testing/viscosity_scenes.h"
#include "fluidity/viscosity/viscosity_buffers.h"
#include "fluidity/viscosity/viscosity_error.h"

namespace fluidity::viscosity {
namespace {

// A machine without a GPU holds no GPU array, so BuildRatePoints is never handed one: viscosity buffers on the GPU fail
// to build with kRunOnCallFailed before the call is reached, and the same scene on the CPU builds its rate points
// without the GPU. The processor check of the call itself (the grid, the arrays and the buffers on one processor, and
// that processor able to run) cannot be reached with a GPU array here, so the GPU half is compiled, not run; the GPU
// test (tests/viscosity/rate_points_on_gpu.test.cc) runs it.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(BuildRatePoints, GpuWithoutAGpu_IsRunOnCallFailed) {
  const std::unique_ptr<testing::RatePointFixture> fixture =
      testing::BuildRatePointFixture(testing::ClosedBoxSettings{.n = 4});
  ASSERT_NE(fixture, nullptr);

  // The memory of the buffers on the GPU cannot be reserved, so no GPU buffers exist to hand to the call.
  const ViscosityBufferSettings gpu_settings = {
      .run_on = RunOn::kGpu,
      .max_face_count = 240,
      .max_cell_count = 64,
      .max_rate_point_count = 64,
      .max_coefficient_count = std::int64_t{64} * 24,
      .max_solids = 4,
  };
  const auto bytes = static_cast<std::size_t>(ComputeViscosityBufferBytes(gpu_settings));
  std::expected<RunMemory, BufferError> gpu_memory = BuildRunMemory(RunOn::kGpu, bytes);
  ASSERT_FALSE(gpu_memory.has_value());
  EXPECT_EQ(ToViscosityFailure(gpu_memory.error(), bytes).error, ViscosityError::kRunOnCallFailed);

  EXPECT_TRUE(BuildRatePoints(fixture->inputs(), fixture->buffers()).has_value());
}

}  // namespace
}  // namespace fluidity::viscosity
