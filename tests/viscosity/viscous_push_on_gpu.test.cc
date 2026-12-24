// Needs a CUDA GPU: label gpu. Built in the CUDA container, run only on the owner's machine with a GPU.
//
// Runs the viscous push on the solids on the GPU for a sheared channel with a size change and compares it with the
// CPU's on the same scene and the same random velocity: each of the six numbers of each solid is within 1e-15 + 1e-13
// |value| of the CPU's value, compared one by one. The GPU runs the same steps as the CPU with contraction off, so the
// two are expected to be the same bytes; the largest difference is printed, so the hardware run shows it, and only a
// difference past the bound fails. The push is also run twice on the GPU and must give the same words. A velocity that
// is NaN at a face a rate point reads gives the CPU's failure, an output that is too short for a stored solid gives
// kBadInput on both processors with the caller's entries untouched (the device checks the stored solids, as the host
// does on the CPU), and the buffers and the velocity on different processors give kRunOnCallFailed.
//
// kViscousPushStackBytes is set from the compiler's figure for viscosity/viscous_push_gpu.cu (ptxas, -Xptxas=-v); the
// stack test compares the constant with the driver's own figure: the functions keep at most the constant. The sums of
// the push are replayed in every thread order on the CPU by viscous_push_steps_in_every_thread_order_functional_test.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/memory_count.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/run_on_call.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/viscosity/rate_points.h"
#include "fluidity/viscosity/testing/gpu_rate_point_mirror.h"
#include "fluidity/viscosity/testing/rate_point_fixture.h"
#include "fluidity/viscosity/testing/viscosity_scenes.h"
#include "fluidity/viscosity/viscosity_buffers.h"
#include "fluidity/viscosity/viscosity_error.h"
#include "fluidity/viscosity/viscous_push.h"
#include "fluidity/viscosity/viscous_push_gpu.h"
#include "fluidity/viscosity/viscous_solid_types.h"

namespace fluidity::viscosity {
namespace {

using testing::GpuRatePointMirror;
using testing::RatePointFixture;

// The solids of the shear channel: the domain box, the base and the plate.
constexpr std::size_t kChannelSolidCount = 3;

// The GPU velocity of the mirror's grid, with the memory it lives in.
struct GpuVelocity {
  std::unique_ptr<RunMemory> memory;  // Declared before the array that is a piece of it.
  grid::FaceValues<double> values;
};

// One scene on both processors: the same rate points.
struct TwoProcessors {
  std::unique_ptr<RatePointFixture> fixture;
  std::unique_ptr<GpuRatePointMirror> mirror;
  GpuVelocity gpu_velocity;
  std::size_t face_place_count = 0;
};

std::unique_ptr<RatePointFixture> BuildChannel() {
  testing::ShearChannelSettings settings;
  settings.layout = testing::SceneLayout::kSizeChange;
  settings.n = 4;
  settings.top_speed = 1.0;
  settings.profile = [](double height) {
    return height;
  };
  return testing::BuildRatePointFixture(settings);
}

// Builds the rate points of the channel on the CPU and, through the mirror, on the GPU, and a GPU velocity array bound
// to the mirror's grid. Null with a gtest failure when a piece fails.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
std::unique_ptr<TwoProcessors> BuildTwoProcessors() {
  auto both = std::make_unique<TwoProcessors>();
  both->fixture = BuildChannel();
  EXPECT_NE(both->fixture, nullptr);
  if (both->fixture == nullptr) {
    return nullptr;
  }
  RatePointFixture& cpu = *both->fixture;
  both->face_place_count = std::size_t{cpu.staggered_grid().counts().cell_blocks} * grid::kFacePlacesPerBlock;
  const bool is_cpu_built = BuildRatePoints(cpu.inputs(), cpu.buffers()).has_value();
  EXPECT_TRUE(is_cpu_built);
  both->mirror = testing::BuildGpuRatePointMirror(cpu);
  if (!is_cpu_built || both->mirror == nullptr) {
    return nullptr;
  }
  const bool is_gpu_built = BuildRatePoints(both->mirror->inputs(), *both->mirror->buffers).has_value();
  EXPECT_TRUE(is_gpu_built);
  if (!is_gpu_built) {
    return nullptr;
  }
  std::expected<RunMemory, BufferError> memory =
      BuildRunMemory(RunOn::kGpu, ComputeRunMemoryPieceBytes(both->face_place_count * sizeof(double)));
  EXPECT_TRUE(memory.has_value());
  if (!memory.has_value()) {
    return nullptr;
  }
  both->gpu_velocity.memory = std::make_unique<RunMemory>(std::move(*memory));
  auto velocity = grid::BuildFaceValues<double>(both->mirror->staggered_grid(), *both->gpu_velocity.memory);
  EXPECT_TRUE(velocity.has_value());
  if (!velocity.has_value()) {
    return nullptr;
  }
  both->gpu_velocity.values = std::move(*velocity);
  return both;
}

// How many random values in [-1, 1) to draw, and the seed of the generator.
struct RandomValuesSettings {
  std::size_t count = 0;
  std::uint64_t seed = 0;
};

std::vector<double> BuildRandomValues(const RandomValuesSettings& settings) {
  std::mt19937_64 random(settings.seed);
  std::uniform_real_distribution<double> uniform(-1.0, 1.0);
  std::vector<double> values(settings.count);
  for (double& value : values) {
    value = uniform(random);
  }
  return values;
}

// What a push call gave: its failure when it failed, and the entries of the output it was given.
struct Pushed {
  std::optional<ViscosityFailure> failure;
  std::vector<ViscousPushOnSolid> push;
};

// The six numbers of each solid of `push`, force then torque.
std::vector<double> ToNumbers(const std::vector<ViscousPushOnSolid>& push) {
  std::vector<double> numbers;
  for (const ViscousPushOnSolid& solid : push) {
    for (const double number :
         {solid.push.x, solid.push.y, solid.push.z, solid.turning_push.x, solid.turning_push.y, solid.turning_push.z}) {
      numbers.push_back(number);
    }
  }
  return numbers;
}

std::vector<std::uint64_t> ToWords(const std::vector<ViscousPushOnSolid>& push) {
  std::vector<std::uint64_t> words;
  for (const double number : ToNumbers(push)) {
    words.push_back(std::bit_cast<std::uint64_t>(number));
  }
  return words;
}

// The push of `output_count` solids on the CPU for `velocity_values`.
Pushed ComputeOnCpu(
    const TwoProcessors& both,
    const std::vector<double>& velocity_values,
    std::size_t output_count = kChannelSolidCount
) {
  RatePointFixture& cpu = *both.fixture;
  std::optional<pressure::HeldFaceValues<double>> velocity =
      pressure::BuildHeldFaceValues<double>(cpu.staggered_grid(), 0.0);
  EXPECT_TRUE(velocity.has_value());
  Pushed pushed;
  if (!velocity.has_value()) {
    return pushed;
  }
  for (std::size_t place = 0; place < both.face_place_count; ++place) {
    velocity->values.data()[place] = velocity_values[place];
  }
  pushed.push.assign(output_count, ViscousPushOnSolid{.push = {.x = 7.0, .y = 7.0, .z = 7.0}});
  const std::expected<void, ViscosityFailure> computed =
      ComputeViscousPushOnSolidsOnValues(cpu.buffers(), velocity->values, {}, {}, pushed.push);
  if (!computed.has_value()) {
    pushed.failure = computed.error();
  }
  return pushed;
}

// The push of `output_count` solids on the GPU for `velocity_values`.
Pushed ComputeOnGpu(
    TwoProcessors& both,
    const std::vector<double>& velocity_values,
    std::size_t output_count = kChannelSolidCount
) {
  EXPECT_TRUE(
      WriteBuffer<double>(std::span<const double>(velocity_values), both.gpu_velocity.values.buffer()).has_value()
  );
  Pushed pushed;
  pushed.push.assign(output_count, ViscousPushOnSolid{.push = {.x = 7.0, .y = 7.0, .z = 7.0}});
  const std::expected<void, ViscosityFailure> computed =
      ComputeViscousPushOnSolidsOnValues(*both.mirror->buffers, both.gpu_velocity.values, {}, {}, pushed.push);
  if (!computed.has_value()) {
    pushed.failure = computed.error();
  }
  return pushed;
}

// Whether a value the GPU wrote is within 1e-15 + 1e-13 |value| of the CPU's value for the same number.
bool ComputeIsWithinBound(double cpu_value, double gpu_value) {
  return std::abs(gpu_value - cpu_value) <= 1e-15 + (1e-13 * std::abs(cpu_value));
}

TEST(ReadViscousPushStackOnGpu, StackOfThePush_IsWithinTheConstant) {
  std::uint64_t largest_bytes = 0;
  ASSERT_EQ(ReadViscousPushStackOnGpu(&largest_bytes), RunOnCallStatus::kDone);
  EXPECT_LE(largest_bytes, kViscousPushStackBytes);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ViscousPush, OnGpu_MatchesCpu) {
  const std::unique_ptr<TwoProcessors> both = BuildTwoProcessors();
  ASSERT_NE(both, nullptr);
  const std::vector<double> velocity = BuildRandomValues({.count = both->face_place_count, .seed = 40});
  const Pushed cpu = ComputeOnCpu(*both, velocity);
  const Pushed gpu = ComputeOnGpu(*both, velocity);
  ASSERT_FALSE(cpu.failure.has_value());
  ASSERT_FALSE(gpu.failure.has_value());
  const std::vector<double> cpu_numbers = ToNumbers(cpu.push);
  const std::vector<double> gpu_numbers = ToNumbers(gpu.push);
  ASSERT_EQ(cpu_numbers.size(), 6U * kChannelSolidCount);
  ASSERT_EQ(gpu_numbers.size(), cpu_numbers.size());
  EXPECT_TRUE(std::ranges::any_of(cpu_numbers, [](double number) {
    return number != 0.0;
  }));
  double largest_difference = 0.0;
  for (std::size_t index = 0; index < cpu_numbers.size(); ++index) {
    largest_difference = std::max(largest_difference, std::abs(cpu_numbers[index] - gpu_numbers[index]));
    EXPECT_TRUE(ComputeIsWithinBound(cpu_numbers[index], gpu_numbers[index]))
        << "number " << index << ": CPU " << cpu_numbers[index] << ", GPU " << gpu_numbers[index];
  }
  // A difference that is not zero is written, so the hardware run shows it; only one past the bound fails.
  if (largest_difference != 0.0) {
    std::cout << "push: largest GPU difference " << largest_difference << "\n";
  }
}

TEST(ViscousPush, OnGpuTwice_SameFields) {
  const std::unique_ptr<TwoProcessors> both = BuildTwoProcessors();
  ASSERT_NE(both, nullptr);
  const std::vector<double> velocity = BuildRandomValues({.count = both->face_place_count, .seed = 41});
  const Pushed first = ComputeOnGpu(*both, velocity);
  const Pushed second = ComputeOnGpu(*both, velocity);
  ASSERT_FALSE(first.failure.has_value());
  ASSERT_FALSE(second.failure.has_value());
  EXPECT_EQ(ToWords(first.push), ToWords(second.push));
}

// A velocity that is NaN at a face the last rate point reads: the failure of the GPU is the CPU's, the error, the cell
// and the magnitude class (NaN on both).
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ViscousPush, OnGpuWithNotFiniteVelocity_IsTheCpuFailure) {
  const std::unique_ptr<TwoProcessors> both = BuildTwoProcessors();
  ASSERT_NE(both, nullptr);
  const ViscosityBuffers& cpu_buffers = both->fixture->buffers();
  const ViscosityArrays& arrays = cpu_buffers.arrays();
  const std::int32_t last_point = cpu_buffers.rate_point_count() - 1;
  const std::uint32_t face =
      arrays.coefficients.data()[arrays.points.data()[last_point].first_coefficient].face_piece_index.value;
  std::vector<double> velocity = BuildRandomValues({.count = both->face_place_count, .seed = 42});
  velocity[face] = std::numeric_limits<double>::quiet_NaN();
  const Pushed cpu = ComputeOnCpu(*both, velocity);
  const Pushed gpu = ComputeOnGpu(*both, velocity);
  ASSERT_TRUE(cpu.failure.has_value());
  ASSERT_TRUE(gpu.failure.has_value());
  EXPECT_EQ(cpu.failure->error, ViscosityError::kNotFinite);
  EXPECT_EQ(gpu.failure->error, cpu.failure->error);
  EXPECT_EQ(gpu.failure->cell_index.value, cpu.failure->cell_index.value);
  EXPECT_EQ(std::isnan(gpu.failure->magnitude), std::isnan(cpu.failure->magnitude));
  if (!std::isnan(cpu.failure->magnitude)) {
    EXPECT_EQ(gpu.failure->magnitude, cpu.failure->magnitude);
  }
}

// An output of one entry is too short for the solids the rate points store: kBadInput on both processors, and the
// entries the caller gave are not written.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ViscousPush, OnGpuWithOutputShorterThanAStoredSolid_IsBadInputWithTheOutputUntouched) {
  const std::unique_ptr<TwoProcessors> both = BuildTwoProcessors();
  ASSERT_NE(both, nullptr);
  const std::vector<double> velocity = BuildRandomValues({.count = both->face_place_count, .seed = 43});
  const Pushed cpu = ComputeOnCpu(*both, velocity, 1);
  const Pushed gpu = ComputeOnGpu(*both, velocity, 1);
  ASSERT_TRUE(cpu.failure.has_value());
  ASSERT_TRUE(gpu.failure.has_value());
  EXPECT_EQ(cpu.failure->error, ViscosityError::kBadInput);
  EXPECT_EQ(gpu.failure->error, ViscosityError::kBadInput);
  ASSERT_EQ(gpu.push.size(), 1U);
  EXPECT_EQ(gpu.push[0].push.x, 7.0);
  EXPECT_EQ(gpu.push[0].push.y, 7.0);
  EXPECT_EQ(gpu.push[0].push.z, 7.0);
  EXPECT_EQ(gpu.push[0].turning_push.x, 0.0);
  EXPECT_EQ(gpu.push[0].turning_push.y, 0.0);
  EXPECT_EQ(gpu.push[0].turning_push.z, 0.0);
}

// The buffers and the velocity on different processors give kRunOnCallFailed.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ViscousPush, VelocityOnTheOtherProcessorThanTheBuffers_IsRunOnCallFailed) {
  const std::unique_ptr<TwoProcessors> both = BuildTwoProcessors();
  ASSERT_NE(both, nullptr);
  std::optional<pressure::HeldFaceValues<double>> cpu_velocity =
      pressure::BuildHeldFaceValues<double>(both->fixture->staggered_grid(), 0.0);
  ASSERT_TRUE(cpu_velocity.has_value());
  std::array<ViscousPushOnSolid, kChannelSolidCount> output{};
  const std::expected<void, ViscosityFailure> gpu_buffers_cpu_velocity =
      ComputeViscousPushOnSolidsOnValues(*both->mirror->buffers, cpu_velocity->values, {}, {}, output);
  ASSERT_FALSE(gpu_buffers_cpu_velocity.has_value());
  EXPECT_EQ(gpu_buffers_cpu_velocity.error().error, ViscosityError::kRunOnCallFailed);
  const std::expected<void, ViscosityFailure> cpu_buffers_gpu_velocity =
      ComputeViscousPushOnSolidsOnValues(both->fixture->buffers(), both->gpu_velocity.values, {}, {}, output);
  ASSERT_FALSE(cpu_buffers_gpu_velocity.has_value());
  EXPECT_EQ(cpu_buffers_gpu_velocity.error().error, ViscosityError::kRunOnCallFailed);
}

}  // namespace
}  // namespace fluidity::viscosity
