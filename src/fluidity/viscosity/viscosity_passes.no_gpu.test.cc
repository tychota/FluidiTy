// Needs a build with GPU code on a machine without a usable GPU: label no_gpu. Runs in the CUDA container only.

#include "fluidity/viscosity/viscosity_passes.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/viscosity/failure_mapping.h"
#include "fluidity/viscosity/rate_points.h"
#include "fluidity/viscosity/testing/rate_point_fixture.h"
#include "fluidity/viscosity/testing/viscosity_scenes.h"
#include "fluidity/viscosity/viscosity_buffers.h"
#include "fluidity/viscosity/viscosity_error.h"

namespace fluidity::viscosity {
namespace {

// A machine without a GPU holds no GPU array, so the passes are never handed one: viscosity buffers on the GPU fail to
// build with kRunOnCallFailed before a pass is reached, and the same scene on the CPU runs its passes without the GPU.
// The processor check of the passes themselves (the buffers and the face arrays on one processor) cannot be reached
// with a GPU array here, so the GPU half is compiled, not run; the GPU test of the passes in tests/viscosity runs it,
// with the buffers and the velocity on different processors.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ViscosityPasses, GpuWithoutAGpu_IsRunOnCallFailed) {
  const std::unique_ptr<testing::RatePointFixture> fixture =
      testing::BuildRatePointFixture(testing::ClosedBoxSettings{.n = 4});
  ASSERT_NE(fixture, nullptr);

  // The memory of the buffers on the GPU cannot be reserved, so no GPU buffers exist to hand to a pass.
  const ViscosityBufferSettings gpu_settings = {
      .run_on = RunOn::kGpu,
      .max_face_count = 240,
      .max_cell_count = 64,
      .max_rate_point_count = 64,
      .max_coefficient_count = std::int64_t{64} * 24,
      .max_solids = 4,
      .max_ingredients = 1,
  };
  const auto bytes = static_cast<std::size_t>(ComputeViscosityBufferBytes(gpu_settings));
  std::expected<RunMemory, BufferError> gpu_memory = BuildRunMemory(RunOn::kGpu, bytes);
  ASSERT_FALSE(gpu_memory.has_value());
  EXPECT_EQ(ToViscosityFailure(gpu_memory.error(), bytes).error, ViscosityError::kRunOnCallFailed);

  // The same scene on the CPU runs the passes and the power lost.
  ASSERT_TRUE(BuildRatePoints(fixture->inputs(), fixture->buffers()).has_value());
  std::optional<pressure::HeldFaceValues<double>> velocity =
      pressure::BuildHeldFaceValues<double>(fixture->staggered_grid(), 0.0);
  ASSERT_TRUE(velocity.has_value());
  EXPECT_TRUE(ComputeScaledPointRates(fixture->buffers(), velocity->values, nullptr, nullptr).has_value());
  EXPECT_TRUE(ComputePowerLostToViscosity(fixture->buffers(), velocity->values).has_value());
}

}  // namespace
}  // namespace fluidity::viscosity
