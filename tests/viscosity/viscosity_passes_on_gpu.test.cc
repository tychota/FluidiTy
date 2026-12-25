// Needs a CUDA GPU: label gpu. Built in the CUDA container, run only on the owner's machine with a GPU.
//
// Runs the point pass, the face pass and the power lost on the GPU for a sheared channel with a size change and for a
// cube of liquid in air across a size change, and compares what they write with the CPU's on the same scene and the
// same random velocity (design 06 section 6): each scaled rate, each momentum, each power partial and the total is
// within 1e-15 + 1e-13 |value| of the CPU's value, compared one by one. The GPU runs the same steps as the CPU with
// contraction off, so the two are expected to be the same bytes; the largest difference is printed, so the hardware run
// shows it, and only a difference past the bound fails. The passes are also run twice and must write the same words. A
// velocity that is NaN at a face a rate point reads, and a face inertia that is not finite, give the CPU's failure. The
// buffers and the face arrays on different processors give kRunOnCallFailed from each of the three functions.

#include <gtest/gtest.h>

#include <algorithm>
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
#include "fluidity/viscosity/viscosity_passes.h"
#include "fluidity/viscosity/viscosity_passes_gpu.h"

namespace fluidity::viscosity {
namespace {

using testing::GpuRatePointMirror;
using testing::RatePointFixture;

// Everything the passes leave, read to the CPU.
struct Computed {
  std::vector<double> point_rate;
  std::vector<double> momentum;
  std::vector<double> partials;
  double total = 0.0;
};

// GPU face arrays for the velocity and the momentum of the mirror's grid, with the memory they live in.
struct GpuFaceArrays {
  std::unique_ptr<RunMemory> memory;  // Declared before the arrays that are pieces of it.
  grid::FaceValues<double> velocity;
  grid::FaceValues<double> momentum;
};

// One scene on both processors: the same rate points, the same face inertia.
struct TwoProcessors {
  std::unique_ptr<RatePointFixture> fixture;
  std::unique_ptr<GpuRatePointMirror> mirror;
  std::unique_ptr<GpuFaceArrays> gpu_arrays;
  std::vector<double> face_inertia;  // The values both buffers hold.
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

std::unique_ptr<RatePointFixture> BuildLiquidBlock() {
  testing::LiquidBlockInAirSettings settings;
  settings.layout = testing::SceneLayout::kSizeChange;
  settings.n = 8;
  return testing::BuildRatePointFixture(settings);
}

// Writes `values` to the first entries of the face array `array`, which is bound to the grid of the same processor.
bool WriteFaceValues(const std::vector<double>& values, grid::FaceValues<double>& array) {
  return WriteBuffer<double>(std::span<const double>(values), array.buffer()).has_value();
}

// Reads every place of the face array `array`, on either processor.
std::vector<double> ReadFaceValues(const grid::FaceValues<double>& array, std::size_t place_count) {
  std::vector<double> values(place_count);
  EXPECT_TRUE(ReadBuffer<double>(array.buffer(), std::span<double>(values)).has_value());
  return values;
}

// The two GPU face arrays of `mirror`'s grid; null with a gtest failure when a piece does not build.
std::unique_ptr<GpuFaceArrays> BuildGpuFaceArrays(const grid::StaggeredGrid& staggered_grid, std::size_t face_places) {
  std::expected<RunMemory, BufferError> memory =
      BuildRunMemory(RunOn::kGpu, 2 * ComputeRunMemoryPieceBytes(face_places * sizeof(double)));
  EXPECT_TRUE(memory.has_value());
  if (!memory.has_value()) {
    return nullptr;
  }
  auto arrays = std::make_unique<GpuFaceArrays>();
  arrays->memory = std::make_unique<RunMemory>(std::move(*memory));
  auto velocity = grid::BuildFaceValues<double>(staggered_grid, *arrays->memory);
  auto momentum = grid::BuildFaceValues<double>(staggered_grid, *arrays->memory);
  EXPECT_TRUE(velocity.has_value() && momentum.has_value());
  if (!velocity.has_value() || !momentum.has_value()) {
    return nullptr;
  }
  arrays->velocity = std::move(*velocity);
  arrays->momentum = std::move(*momentum);
  return arrays;
}

// Builds the rate points of the scene of `fixture` on the CPU and, through the mirror, on the GPU, and gives both
// buffers the face inertia of the scene's equations. Null with a gtest failure when a piece fails.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
std::unique_ptr<TwoProcessors> BuildTwoProcessors(std::unique_ptr<RatePointFixture> fixture) {
  EXPECT_NE(fixture, nullptr);
  if (fixture == nullptr || !fixture->face_inertia.has_value()) {
    return nullptr;
  }
  // Still valid after the move below: the unique_ptr hands over the same fixture object.
  const grid::FaceValues<double>& cpu_face_inertia_source = fixture->face_inertia->values;
  auto both = std::make_unique<TwoProcessors>();
  both->fixture = std::move(fixture);
  RatePointFixture& cpu = *both->fixture;
  both->face_place_count = std::size_t{cpu.staggered_grid().counts().cell_blocks} * grid::kFacePlacesPerBlock;
  const bool is_cpu_built = BuildRatePoints(cpu.inputs(), cpu.buffers()).has_value();
  EXPECT_TRUE(is_cpu_built);
  both->mirror = testing::BuildGpuRatePointMirror(cpu);
  if (!is_cpu_built || both->mirror == nullptr) {
    return nullptr;
  }
  const std::expected<void, ViscosityFailure> gpu_built =
      BuildRatePoints(both->mirror->inputs(), *both->mirror->buffers);
  EXPECT_TRUE(gpu_built.has_value());
  both->face_inertia.assign(both->face_place_count, 0.0);
  for (std::size_t place = 0; place < both->face_place_count; ++place) {
    both->face_inertia[place] = cpu_face_inertia_source.data()[place];
  }
  grid::FaceValues<double>& cpu_inertia = cpu.buffers().arrays().face_inertia;
  grid::FaceValues<double>& gpu_inertia = both->mirror->buffers->arrays().face_inertia;
  const bool is_inertia_bound = grid::ApplyGridVersion(cpu_inertia, cpu.staggered_grid()).has_value()
      && grid::ApplyGridVersion(gpu_inertia, both->mirror->staggered_grid()).has_value();
  EXPECT_TRUE(is_inertia_bound);
  if (!gpu_built.has_value() || !is_inertia_bound) {
    return nullptr;
  }
  for (std::size_t place = 0; place < both->face_place_count; ++place) {
    cpu_inertia.data()[place] = both->face_inertia[place];
  }
  EXPECT_TRUE(WriteFaceValues(both->face_inertia, gpu_inertia));
  both->gpu_arrays = BuildGpuFaceArrays(both->mirror->staggered_grid(), both->face_place_count);
  if (both->gpu_arrays == nullptr) {
    return nullptr;
  }
  return both;
}

// Sets the inertia of one face on both processors.
void ApplyFaceInertia(TwoProcessors& both, std::size_t face, double inertia) {
  both.face_inertia[face] = inertia;
  both.fixture->buffers().arrays().face_inertia.data()[face] = inertia;
  EXPECT_TRUE(WriteFaceValues(both.face_inertia, both.mirror->buffers->arrays().face_inertia));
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

// Reads what the passes left in `buffers` (on either processor), the momentum array and the total.
Computed
ReadComputed(const ViscosityBuffers& buffers, const grid::FaceValues<double>& momentum, std::size_t face_places) {
  const ViscosityArrays& arrays = buffers.arrays();
  Computed computed;
  computed.point_rate.resize(static_cast<std::size_t>(buffers.rate_point_count()));
  computed.partials.resize(arrays.cell_viscosity.block_count());
  if (!computed.point_rate.empty()) {
    EXPECT_TRUE(ReadBuffer<double>(arrays.point_rate, std::span<double>(computed.point_rate)).has_value());
  }
  EXPECT_TRUE(ReadBuffer<double>(arrays.power_partials, std::span<double>(computed.partials)).has_value());
  computed.momentum = ReadFaceValues(momentum, face_places);
  return computed;
}

// Runs the passes on the CPU for `velocity` and reads what they left. Fails the test when a pass fails.
Computed ComputeOnCpu(const TwoProcessors& both, const std::vector<double>& velocity_values) {
  RatePointFixture& cpu = *both.fixture;
  std::optional<pressure::HeldFaceValues<double>> velocity =
      pressure::BuildHeldFaceValues<double>(cpu.staggered_grid(), 0.0);
  std::optional<pressure::HeldFaceValues<double>> momentum =
      pressure::BuildHeldFaceValues<double>(cpu.staggered_grid(), -1.0);
  EXPECT_TRUE(velocity.has_value() && momentum.has_value());
  if (!velocity.has_value() || !momentum.has_value()) {
    return {};
  }
  for (std::size_t place = 0; place < both.face_place_count; ++place) {
    velocity->values.data()[place] = velocity_values[place];
  }
  const std::expected<void, ViscosityFailure> applied = ComputeMomentumFromVelocity(
      cpu.buffers(),
      velocity->values,
      nullptr,
      nullptr,
      momentum->values,
      nullptr,
      nullptr
  );
  EXPECT_TRUE(applied.has_value());
  const std::expected<double, ViscosityFailure> power = ComputePowerLostToViscosity(cpu.buffers(), velocity->values);
  EXPECT_TRUE(power.has_value());
  if (!applied.has_value() || !power.has_value()) {
    return {};
  }
  Computed computed = ReadComputed(cpu.buffers(), momentum->values, both.face_place_count);
  computed.total = *power;
  return computed;
}

// Runs the same passes on the GPU for `velocity_values`. Fails the test when a pass fails.
Computed ComputeOnGpu(const TwoProcessors& both, const std::vector<double>& velocity_values) {
  GpuFaceArrays& arrays = *both.gpu_arrays;
  ViscosityBuffers& buffers = *both.mirror->buffers;
  EXPECT_TRUE(WriteFaceValues(velocity_values, arrays.velocity));
  const std::expected<void, ViscosityFailure> applied =
      ComputeMomentumFromVelocity(buffers, arrays.velocity, nullptr, nullptr, arrays.momentum, nullptr, nullptr);
  EXPECT_TRUE(applied.has_value());
  const std::expected<double, ViscosityFailure> power = ComputePowerLostToViscosity(buffers, arrays.velocity);
  EXPECT_TRUE(power.has_value());
  if (!applied.has_value() || !power.has_value()) {
    return {};
  }
  Computed computed = ReadComputed(buffers, arrays.momentum, both.face_place_count);
  computed.total = *power;
  return computed;
}

// Whether a value the GPU wrote is within 1e-15 + 1e-13 |value| of the CPU's value for the same place (design 06
// section 6).
bool ComputeIsWithinBound(double cpu_value, double gpu_value) {
  return std::abs(gpu_value - cpu_value) <= 1e-15 + (1e-13 * std::abs(cpu_value));
}

// Checks every pair of `cpu_values` and `gpu_values` against the bound, one value at a time, and raises
// `largest_difference`.
void CheckValuesWithinBound(
    const std::vector<double>& cpu_values,
    const std::vector<double>& gpu_values,
    const char* what,
    double& largest_difference
) {
  ASSERT_EQ(cpu_values.size(), gpu_values.size()) << what;
  for (std::size_t index = 0; index < cpu_values.size(); ++index) {
    largest_difference = std::max(largest_difference, std::abs(cpu_values[index] - gpu_values[index]));
    EXPECT_TRUE(ComputeIsWithinBound(cpu_values[index], gpu_values[index]))
        << what << " " << index << ": CPU " << cpu_values[index] << ", GPU " << gpu_values[index];
  }
}

void CheckComputedWithinBound(const Computed& cpu, const Computed& gpu, const char* name) {
  double largest_difference = 0.0;
  CheckValuesWithinBound(cpu.point_rate, gpu.point_rate, "scaled rate", largest_difference);
  CheckValuesWithinBound(cpu.momentum, gpu.momentum, "momentum", largest_difference);
  CheckValuesWithinBound(cpu.partials, gpu.partials, "power partial", largest_difference);
  CheckValuesWithinBound({cpu.total}, {gpu.total}, "power lost", largest_difference);
  // A difference that is not zero is written, so the hardware run shows it; only one past the bound fails.
  if (largest_difference != 0.0) {
    std::cout << name << ": largest GPU difference " << largest_difference << "\n";
  }
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ViscosityPasses, OnGpu_MatchesCpu) {
  const char* const names[] = {"channel", "liquid block"};  // NOLINT(modernize-avoid-c-arrays)
  int name_index = 0;
  for (const auto& build_fixture : {&BuildChannel, &BuildLiquidBlock}) {
    const char* const name = names[name_index++];
    const std::unique_ptr<TwoProcessors> both = BuildTwoProcessors(build_fixture());
    ASSERT_NE(both, nullptr) << name;
    const std::vector<double> velocity = BuildRandomValues({.count = both->face_place_count, .seed = 30});
    const Computed cpu = ComputeOnCpu(*both, velocity);
    const Computed gpu = ComputeOnGpu(*both, velocity);
    ASSERT_FALSE(cpu.point_rate.empty()) << name;
    EXPECT_GT(cpu.total, 0.0) << name;
    EXPECT_TRUE(std::ranges::any_of(cpu.momentum, [](double value) {
      return value != 0.0;
    })) << name;
    CheckComputedWithinBound(cpu, gpu, name);
  }
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ViscosityPasses, OnGpuTwice_SameFields) {
  const std::unique_ptr<TwoProcessors> both = BuildTwoProcessors(BuildChannel());
  ASSERT_NE(both, nullptr);
  const std::vector<double> velocity = BuildRandomValues({.count = both->face_place_count, .seed = 31});
  const Computed first = ComputeOnGpu(*both, velocity);
  const Computed second = ComputeOnGpu(*both, velocity);
  ASSERT_FALSE(first.point_rate.empty());
  const auto to_words = [](const std::vector<double>& values) {
    std::vector<std::uint64_t> words;
    words.reserve(values.size());
    for (const double value : values) {
      words.push_back(std::bit_cast<std::uint64_t>(value));
    }
    return words;
  };
  EXPECT_EQ(to_words(first.point_rate), to_words(second.point_rate));
  EXPECT_EQ(to_words(first.momentum), to_words(second.momentum));
  EXPECT_EQ(to_words(first.partials), to_words(second.partials));
  EXPECT_EQ(std::bit_cast<std::uint64_t>(first.total), std::bit_cast<std::uint64_t>(second.total));
}

// Checks that the failure of the GPU is the CPU's: the error, the cell and the face; the magnitude is the same value,
// or NaN on both (a NaN is compared as NaN only).
void CheckSameFailure(const ViscosityFailure& gpu, const ViscosityFailure& cpu) {
  EXPECT_EQ(gpu.error, cpu.error);
  EXPECT_EQ(gpu.cell_index.value, cpu.cell_index.value);
  EXPECT_EQ(gpu.face_piece_index.value, cpu.face_piece_index.value);
  EXPECT_EQ(std::isnan(gpu.magnitude), std::isnan(cpu.magnitude));
  if (!std::isnan(cpu.magnitude)) {
    EXPECT_EQ(gpu.magnitude, cpu.magnitude);
  }
}

// The failure ComputeMomentumFromVelocity gives on the CPU and on the GPU for `velocity_values`.
struct TwoFailures {
  std::optional<ViscosityFailure> cpu;
  std::optional<ViscosityFailure> gpu;
};

TwoFailures ComputeFailures(const TwoProcessors& both, const std::vector<double>& velocity_values) {
  TwoFailures failures;
  RatePointFixture& cpu = *both.fixture;
  std::optional<pressure::HeldFaceValues<double>> velocity =
      pressure::BuildHeldFaceValues<double>(cpu.staggered_grid(), 0.0);
  std::optional<pressure::HeldFaceValues<double>> momentum =
      pressure::BuildHeldFaceValues<double>(cpu.staggered_grid(), -1.0);
  EXPECT_TRUE(velocity.has_value() && momentum.has_value());
  if (!velocity.has_value() || !momentum.has_value()) {
    return failures;
  }
  for (std::size_t place = 0; place < both.face_place_count; ++place) {
    velocity->values.data()[place] = velocity_values[place];
  }
  const std::expected<void, ViscosityFailure> on_cpu = ComputeMomentumFromVelocity(
      cpu.buffers(),
      velocity->values,
      nullptr,
      nullptr,
      momentum->values,
      nullptr,
      nullptr
  );
  if (!on_cpu.has_value()) {
    failures.cpu = on_cpu.error();
  }
  GpuFaceArrays& arrays = *both.gpu_arrays;
  EXPECT_TRUE(WriteFaceValues(velocity_values, arrays.velocity));
  const std::expected<void, ViscosityFailure> on_gpu = ComputeMomentumFromVelocity(
      *both.mirror->buffers,
      arrays.velocity,
      nullptr,
      nullptr,
      arrays.momentum,
      nullptr,
      nullptr
  );
  if (!on_gpu.has_value()) {
    failures.gpu = on_gpu.error();
  }
  return failures;
}

// The power lost is the stored block partials summed by base's fixed tree, on both processors, so the GPU's partials
// and total are the CPU's bytes: every partial word and the total word are compared, not a bound.
TEST(ViscosityPasses, OnGpu_PowerLostIsTheCpuBits) {
  const std::unique_ptr<TwoProcessors> both = BuildTwoProcessors(BuildChannel());
  ASSERT_NE(both, nullptr);
  const std::vector<double> velocity = BuildRandomValues({.count = both->face_place_count, .seed = 33});
  const Computed cpu = ComputeOnCpu(*both, velocity);
  const Computed gpu = ComputeOnGpu(*both, velocity);
  ASSERT_FALSE(cpu.partials.empty());
  ASSERT_EQ(gpu.partials.size(), cpu.partials.size());
  for (std::size_t block = 0; block < cpu.partials.size(); ++block) {
    EXPECT_EQ(std::bit_cast<std::uint64_t>(gpu.partials[block]), std::bit_cast<std::uint64_t>(cpu.partials[block]))
        << "block " << block;
  }
  EXPECT_EQ(std::bit_cast<std::uint64_t>(gpu.total), std::bit_cast<std::uint64_t>(cpu.total));
}

// The power lost of a velocity that is NaN at a face a rate point reads is kNotFinite at the first such point, with the
// same cell and magnitude class on the GPU as on the CPU.
TEST(ViscosityPasses, OnGpuWithNotFiniteVelocity_IsTheCpuPowerFailure) {
  const std::unique_ptr<TwoProcessors> both = BuildTwoProcessors(BuildChannel());
  ASSERT_NE(both, nullptr);
  const ViscosityBuffers& cpu_buffers = both->fixture->buffers();
  const ViscosityArrays& arrays = cpu_buffers.arrays();
  const std::int32_t last_point = cpu_buffers.rate_point_count() - 1;
  const std::uint32_t face =
      arrays.coefficients.data()[arrays.points.data()[last_point].first_coefficient].face_piece_index.value;
  std::vector<double> velocity_values = BuildRandomValues({.count = both->face_place_count, .seed = 34});
  velocity_values[face] = std::numeric_limits<double>::quiet_NaN();
  std::optional<pressure::HeldFaceValues<double>> cpu_velocity =
      pressure::BuildHeldFaceValues<double>(both->fixture->staggered_grid(), 0.0);
  ASSERT_TRUE(cpu_velocity.has_value());
  for (std::size_t place = 0; place < both->face_place_count; ++place) {
    cpu_velocity->values.data()[place] = velocity_values[place];
  }
  ASSERT_TRUE(WriteFaceValues(velocity_values, both->gpu_arrays->velocity));
  const std::expected<double, ViscosityFailure> on_cpu =
      ComputePowerLostToViscosity(both->fixture->buffers(), cpu_velocity->values);
  const std::expected<double, ViscosityFailure> on_gpu =
      ComputePowerLostToViscosity(*both->mirror->buffers, both->gpu_arrays->velocity);
  ASSERT_FALSE(on_cpu.has_value());
  ASSERT_FALSE(on_gpu.has_value());
  EXPECT_EQ(on_cpu.error().error, ViscosityError::kNotFinite);
  CheckSameFailure(on_gpu.error(), on_cpu.error());
}

TEST(ViscosityPasses, OnGpuWithNotFiniteVelocity_IsTheCpuRateFailure) {
  // The face of the last point's first coefficient is NaN: the first point that reads it fails its rate, and the faces
  // it is listed for fail their momentum. The rate comes first, on both processors.
  const std::unique_ptr<TwoProcessors> both = BuildTwoProcessors(BuildChannel());
  ASSERT_NE(both, nullptr);
  const ViscosityBuffers& cpu_buffers = both->fixture->buffers();
  const ViscosityArrays& arrays = cpu_buffers.arrays();
  const std::int32_t last_point = cpu_buffers.rate_point_count() - 1;
  const std::uint32_t face =
      arrays.coefficients.data()[arrays.points.data()[last_point].first_coefficient].face_piece_index.value;
  std::vector<double> velocity = BuildRandomValues({.count = both->face_place_count, .seed = 32});
  velocity[face] = std::numeric_limits<double>::quiet_NaN();
  const TwoFailures failures = ComputeFailures(*both, velocity);
  ASSERT_TRUE(failures.cpu.has_value());
  ASSERT_TRUE(failures.gpu.has_value());
  EXPECT_EQ(failures.cpu->error, ViscosityError::kNotFinite);
  EXPECT_NE(failures.cpu->cell_index.value, grid::kNoIndex);
  CheckSameFailure(*failures.gpu, *failures.cpu);
}

TEST(ViscosityPasses, OnGpuWithNotFiniteFaceInertia_IsTheCpuMomentumFailure) {
  const std::unique_ptr<TwoProcessors> both = BuildTwoProcessors(BuildChannel());
  ASSERT_NE(both, nullptr);
  std::size_t solved_face = 0;
  while (both->face_inertia[solved_face] == 0.0) {
    ++solved_face;
  }
  ApplyFaceInertia(*both, solved_face, std::numeric_limits<double>::infinity());
  const TwoFailures failures = ComputeFailures(*both, BuildRandomValues({.count = both->face_place_count, .seed = 33}));
  ASSERT_TRUE(failures.cpu.has_value());
  ASSERT_TRUE(failures.gpu.has_value());
  EXPECT_EQ(failures.cpu->error, ViscosityError::kNotFinite);
  EXPECT_EQ(failures.cpu->face_piece_index.value, solved_face);
  CheckSameFailure(*failures.gpu, *failures.cpu);
}

// Checks that `result` is a failure and that its error is kRunOnCallFailed. The failure is checked to exist before it
// is read, so a call that succeeds fails the test instead of reading a value that is not there. GoogleTest reports the
// line of the checks below, the same for every call, so `call_name` is traced to tell the calls apart.
template <typename Value>
void CheckIsRunOnCallFailed(const char* call_name, const std::expected<Value, ViscosityFailure>& result) {
  SCOPED_TRACE(call_name);
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().error, ViscosityError::kRunOnCallFailed);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ViscosityPasses, FaceArrayOnTheOtherProcessorThanTheBuffers_IsRunOnCallFailed) {
  const std::unique_ptr<TwoProcessors> both = BuildTwoProcessors(BuildChannel());
  ASSERT_NE(both, nullptr);
  std::optional<pressure::HeldFaceValues<double>> cpu_velocity =
      pressure::BuildHeldFaceValues<double>(both->fixture->staggered_grid(), 0.0);
  std::optional<pressure::HeldFaceValues<double>> cpu_momentum =
      pressure::BuildHeldFaceValues<double>(both->fixture->staggered_grid(), 0.0);
  ASSERT_TRUE(cpu_velocity.has_value() && cpu_momentum.has_value());
  GpuFaceArrays& gpu_arrays = *both->gpu_arrays;
  ViscosityBuffers& gpu_buffers = *both->mirror->buffers;
  ViscosityBuffers& cpu_buffers = both->fixture->buffers();

  // Buffers on the GPU, a velocity on the CPU.
  CheckIsRunOnCallFailed(
      "point pass, buffers on the GPU, velocity on the CPU",
      ComputeScaledPointRates(gpu_buffers, cpu_velocity->values, nullptr, nullptr)
  );
  CheckIsRunOnCallFailed(
      "power lost, buffers on the GPU, velocity on the CPU",
      ComputePowerLostToViscosity(gpu_buffers, cpu_velocity->values)
  );
  CheckIsRunOnCallFailed(
      "momentum, buffers on the GPU, velocity on the CPU",
      ComputeMomentumFromVelocity(
          gpu_buffers,
          cpu_velocity->values,
          nullptr,
          nullptr,
          gpu_arrays.momentum,
          nullptr,
          nullptr
      )
  );
  // Buffers and velocity on the GPU, a momentum on the CPU.
  CheckIsRunOnCallFailed(
      "momentum, buffers and velocity on the GPU, momentum on the CPU",
      ComputeMomentumFromVelocity(
          gpu_buffers,
          gpu_arrays.velocity,
          nullptr,
          nullptr,
          cpu_momentum->values,
          nullptr,
          nullptr
      )
  );
  // Buffers on the CPU, a velocity on the GPU.
  CheckIsRunOnCallFailed(
      "point pass, buffers on the CPU, velocity on the GPU",
      ComputeScaledPointRates(cpu_buffers, gpu_arrays.velocity, nullptr, nullptr)
  );
  CheckIsRunOnCallFailed(
      "power lost, buffers on the CPU, velocity on the GPU",
      ComputePowerLostToViscosity(cpu_buffers, gpu_arrays.velocity)
  );
  CheckIsRunOnCallFailed(
      "momentum, buffers on the CPU, momentum on the GPU",
      ComputeMomentumFromVelocity(
          cpu_buffers,
          cpu_velocity->values,
          nullptr,
          nullptr,
          gpu_arrays.momentum,
          nullptr,
          nullptr
      )
  );
}

// kViscosityPassStackBytes is the measured frame of the pass functions (512 bytes on sm_86, sm_89 and sm_120); this
// compares the constant with the compiler's own figure: the functions keep at most the constant.
TEST(ReadViscosityPassStackOnGpu, StackOfThePasses_IsWithinTheConstant) {
  std::uint64_t largest_bytes = 0;
  ASSERT_EQ(ReadViscosityPassStackOnGpu(&largest_bytes), RunOnCallStatus::kDone);
  EXPECT_LE(largest_bytes, kViscosityPassStackBytes);
}

}  // namespace
}  // namespace fluidity::viscosity
