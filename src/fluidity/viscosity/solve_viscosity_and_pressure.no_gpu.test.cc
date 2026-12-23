// Needs a build with GPU code on a machine without a usable GPU: label no_gpu. Runs in the CUDA container only.

#include "fluidity/viscosity/solve_viscosity_and_pressure.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <expected>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/viscosity/failure_mapping.h"
#include "fluidity/viscosity/viscosity_buffers.h"
#include "fluidity/viscosity/viscosity_error.h"

namespace fluidity::viscosity {
namespace {

// A machine without a GPU holds no GPU array, so the joint solve is never handed one: the memory of GPU buffers cannot
// be reserved, which is kRunOnCallFailed before any solve is reached. The processor check of the joint solve itself
// (the buffers and the arrays on one processor) cannot be reached with a GPU array here, so the GPU half is compiled,
// not run; the GPU test of the solve in tests/viscosity runs it, with an array on the other processor.
TEST(SolveViscosityAndPressure, GpuWithoutAGpu_IsRunOnCallFailed) {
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
  const std::expected<RunMemory, BufferError> gpu_memory = BuildRunMemory(RunOn::kGpu, bytes);
  ASSERT_FALSE(gpu_memory.has_value());
  EXPECT_EQ(ToViscosityFailure(gpu_memory.error(), bytes).error, ViscosityError::kRunOnCallFailed);
}

}  // namespace
}  // namespace fluidity::viscosity
