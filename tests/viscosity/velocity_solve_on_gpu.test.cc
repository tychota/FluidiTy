// Needs a CUDA GPU: label gpu. Built in the CUDA container, run only on the owner's machine with a GPU.
//
// Runs SolveVelocity on the GPU (the buffers, the momentum and the velocity on the GPU) for a sheared channel with a
// size change and a fixed pseudo-random momentum, and compares it with the CPU's solve of the same scene (design 06
// section 6): each solved velocity within 1e-9 m/s + 1e-7 x the largest speed of the CPU's solution, one value at a
// time; the iteration count exactly; the largest momentum error within the same kind of bound. The GPU solve is also
// run twice and must write the same words. A momentum that is NaN at a solved face gives the CPU's failure, and a solve
// that is allowed too few iterations gives kVelocitySolveDidNotConverge. The stack of the solve's GPU function is
// pinned: kVelocitySolveStackBytes is at least what the compiler sized.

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
#include "fluidity/viscosity/velocity_solve.h"
#include "fluidity/viscosity/velocity_solve_gpu.h"
#include "fluidity/viscosity/viscosity_buffers.h"
#include "fluidity/viscosity/viscosity_error.h"

namespace fluidity::viscosity {
namespace {

// NOLINTBEGIN(readability-function-cognitive-complexity): a test expands one branch for each EXPECT_ macro.

using testing::GpuRatePointMirror;
using testing::RatePointFixture;

// The momentum and velocity face arrays of the GPU, with the memory they live in.
struct GpuFaceArrays {
  std::unique_ptr<RunMemory> memory;  // Declared before the arrays that are pieces of it.
  grid::FaceValues<double> velocity;
  grid::FaceValues<double> momentum;
};

// One scene on both processors: the same rate points and face inertia, the same momentum.
struct TwoProcessors {
  std::unique_ptr<RatePointFixture> fixture;
  std::unique_ptr<GpuRatePointMirror> mirror;
  std::unique_ptr<GpuFaceArrays> gpu_arrays;
  std::unique_ptr<pressure::HeldFaceValues<double>> cpu_velocity;
  std::unique_ptr<pressure::HeldFaceValues<double>> cpu_momentum;
  std::vector<double> momentum_values;  // The same on both processors.
  std::size_t face_place_count = 0;
};

// The six work arrays the solve reads and writes, bound to the grid of `buffers`' scene.
bool ApplyWorkArrayBinding(ViscosityBuffers& buffers, const grid::StaggeredGrid& staggered_grid) {
  ViscosityArrays& arrays = buffers.arrays();
  bool is_every_array_bound = true;
  for (grid::FaceValues<double>* array :
       {&arrays.face_inertia,
        &arrays.velocity_diagonal,
        &arrays.error,
        &arrays.scaled_error,
        &arrays.direction,
        &arrays.operator_output}) {
    is_every_array_bound = is_every_array_bound && grid::ApplyGridVersion(*array, staggered_grid).has_value();
  }
  return is_every_array_bound;
}

std::unique_ptr<TwoProcessors> BuildTwoProcessors() {
  auto both = std::make_unique<TwoProcessors>();
  testing::ShearChannelSettings settings;
  settings.layout = testing::SceneLayout::kSizeChange;
  settings.n = 4;
  settings.top_speed = 1.0;
  settings.profile = [](double height) {
    return height;
  };
  both->fixture = testing::BuildRatePointFixture(settings);
  EXPECT_NE(both->fixture, nullptr);
  if (both->fixture == nullptr || !testing::ApplyRatePointsAndWorkArrays(*both->fixture).has_value()) {
    return nullptr;
  }
  RatePointFixture& cpu = *both->fixture;
  both->face_place_count = std::size_t{cpu.staggered_grid().counts().cell_blocks} * grid::kFacePlacesPerBlock;
  both->mirror = testing::BuildGpuRatePointMirror(cpu);
  if (both->mirror == nullptr || !BuildRatePoints(both->mirror->inputs(), *both->mirror->buffers).has_value()
      || !ApplyWorkArrayBinding(*both->mirror->buffers, both->mirror->staggered_grid())) {
    ADD_FAILURE() << "the GPU rate points did not build";
    return nullptr;
  }
  // The face inertia of the scene, on both processors; the momentum at the solved faces only.
  std::vector<double> face_inertia(both->face_place_count);
  both->momentum_values.assign(both->face_place_count, 0.0);
  for (std::size_t place = 0; place < both->face_place_count; ++place) {
    face_inertia[place] = cpu.buffers().arrays().face_inertia.data()[place];
    if (face_inertia[place] > 0.0) {
      const auto hash = static_cast<std::uint32_t>((place + 1) * 2654435761U);
      both->momentum_values[place] = ((static_cast<double>(hash % 1000U) / 1000.0) - 0.5) * 20.0;
    }
  }
  EXPECT_TRUE(
      WriteBuffer<double>(std::span<const double>(face_inertia), both->mirror->buffers->arrays().face_inertia.buffer())
          .has_value()
  );
  both->cpu_velocity = pressure::BuildHeldFaceValuesOnHeap<double>(cpu.staggered_grid(), 0.0);
  both->cpu_momentum = pressure::BuildHeldFaceValuesOnHeap<double>(cpu.staggered_grid(), 0.0);
  if (both->cpu_velocity == nullptr || both->cpu_momentum == nullptr) {
    return nullptr;
  }
  for (std::size_t place = 0; place < both->face_place_count; ++place) {
    both->cpu_momentum->values.data()[place] = both->momentum_values[place];
  }
  std::expected<RunMemory, BufferError> memory =
      BuildRunMemory(RunOn::kGpu, 2 * ComputeRunMemoryPieceBytes(both->face_place_count * sizeof(double)));
  EXPECT_TRUE(memory.has_value());
  if (!memory.has_value()) {
    return nullptr;
  }
  both->gpu_arrays = std::make_unique<GpuFaceArrays>();
  both->gpu_arrays->memory = std::make_unique<RunMemory>(std::move(*memory));
  auto velocity = grid::BuildFaceValues<double>(both->mirror->staggered_grid(), *both->gpu_arrays->memory);
  auto momentum = grid::BuildFaceValues<double>(both->mirror->staggered_grid(), *both->gpu_arrays->memory);
  EXPECT_TRUE(velocity.has_value() && momentum.has_value());
  if (!velocity.has_value() || !momentum.has_value()) {
    return nullptr;
  }
  both->gpu_arrays->velocity = std::move(*velocity);
  both->gpu_arrays->momentum = std::move(*momentum);
  EXPECT_TRUE(
      WriteBuffer<double>(std::span<const double>(both->momentum_values), both->gpu_arrays->momentum.buffer())
          .has_value()
  );
  return both;
}

// What a solve left: the report or failure, and the velocity read back.
struct Solved {
  std::expected<VelocitySolveReport, ViscosityFailure> report = std::unexpected(ViscosityFailure{});
  std::vector<double> velocity;
};

Solved SolveOnCpu(TwoProcessors& both, const VelocitySolveSettings& settings) {
  Solved solved;
  for (std::size_t place = 0; place < both.face_place_count; ++place) {
    both.cpu_velocity->values.data()[place] = 0.0;
  }
  solved.report = SolveVelocity(
      both.fixture->buffers(),
      settings,
      both.cpu_momentum->values,
      nullptr,
      nullptr,
      both.cpu_velocity->values,
      nullptr,
      nullptr
  );
  solved.velocity.assign(both.cpu_velocity->values.data(), both.cpu_velocity->values.data() + both.face_place_count);
  return solved;
}

Solved SolveOnGpu(TwoProcessors& both, const VelocitySolveSettings& settings) {
  Solved solved;
  const std::vector<double> zeros(both.face_place_count, 0.0);
  EXPECT_TRUE(WriteBuffer<double>(std::span<const double>(zeros), both.gpu_arrays->velocity.buffer()).has_value());
  solved.report = SolveVelocity(
      *both.mirror->buffers,
      settings,
      both.gpu_arrays->momentum,
      nullptr,
      nullptr,
      both.gpu_arrays->velocity,
      nullptr,
      nullptr
  );
  solved.velocity.resize(both.face_place_count);
  EXPECT_TRUE(ReadBuffer<double>(both.gpu_arrays->velocity.buffer(), std::span<double>(solved.velocity)).has_value());
  return solved;
}

std::vector<std::uint64_t> ToWords(const std::vector<double>& values) {
  std::vector<std::uint64_t> words;
  words.reserve(values.size());
  for (const double value : values) {
    words.push_back(std::bit_cast<std::uint64_t>(value));
  }
  return words;
}

TEST(SolveVelocity, OnGpu_MatchesCpu) {
  const std::unique_ptr<TwoProcessors> both = BuildTwoProcessors();
  ASSERT_NE(both, nullptr);
  const VelocitySolveSettings settings;
  const Solved cpu = SolveOnCpu(*both, settings);
  const Solved gpu = SolveOnGpu(*both, settings);
  ASSERT_TRUE(cpu.report.has_value());
  ASSERT_TRUE(gpu.report.has_value()) << "error " << static_cast<int>(gpu.report.error().error);
  EXPECT_GT(cpu.report->iteration_count, 0);
  EXPECT_EQ(gpu.report->iteration_count, cpu.report->iteration_count);
  double largest_speed = 0.0;
  for (const double value : cpu.velocity) {
    largest_speed = std::max(largest_speed, std::abs(value));
  }
  EXPECT_GT(largest_speed, 0.0);
  const double bound = 1.0e-9 + (1.0e-7 * largest_speed);
  double largest_difference = 0.0;
  ASSERT_EQ(gpu.velocity.size(), cpu.velocity.size());
  for (std::size_t place = 0; place < cpu.velocity.size(); ++place) {
    largest_difference = std::max(largest_difference, std::abs(gpu.velocity[place] - cpu.velocity[place]));
    EXPECT_LE(std::abs(gpu.velocity[place] - cpu.velocity[place]), bound) << "face place " << place;
  }
  EXPECT_LE(
      std::abs(gpu.report->largest_momentum_error - cpu.report->largest_momentum_error),
      1.0e-9 + (1.0e-7 * cpu.report->largest_momentum_error)
  );
  // A difference that is not zero is written, so the hardware run shows it; only one past the bound fails.
  if (largest_difference != 0.0) {
    std::cout << "velocity solve: largest GPU difference " << largest_difference << " m/s\n";
  }
}

TEST(SolveVelocity, OnGpuTwice_SameFields) {
  const std::unique_ptr<TwoProcessors> both = BuildTwoProcessors();
  ASSERT_NE(both, nullptr);
  const VelocitySolveSettings settings;
  const Solved first = SolveOnGpu(*both, settings);
  const Solved second = SolveOnGpu(*both, settings);
  ASSERT_TRUE(first.report.has_value());
  ASSERT_TRUE(second.report.has_value());
  EXPECT_EQ(first.report->iteration_count, second.report->iteration_count);
  EXPECT_EQ(
      std::bit_cast<std::uint64_t>(first.report->largest_momentum_error),
      std::bit_cast<std::uint64_t>(second.report->largest_momentum_error)
  );
  EXPECT_EQ(ToWords(first.velocity), ToWords(second.velocity));
}

TEST(SolveVelocity, OnGpuWithTooFewIterations_IsDidNotConverge) {
  const std::unique_ptr<TwoProcessors> both = BuildTwoProcessors();
  ASSERT_NE(both, nullptr);
  const VelocitySolveSettings settings = {.max_iterations = 2, .tolerance = 1.0e-10};
  const Solved cpu = SolveOnCpu(*both, settings);
  const Solved gpu = SolveOnGpu(*both, settings);
  ASSERT_FALSE(cpu.report.has_value());
  ASSERT_FALSE(gpu.report.has_value());
  EXPECT_EQ(gpu.report.error().error, ViscosityError::kVelocitySolveDidNotConverge);
  EXPECT_EQ(gpu.report.error().error, cpu.report.error().error);
}

TEST(SolveVelocity, OnGpuWithMomentumOfNaN_IsTheCpuFailureAtTheSmallestFace) {
  const std::unique_ptr<TwoProcessors> both = BuildTwoProcessors();
  ASSERT_NE(both, nullptr);
  std::size_t first_solved = both->face_place_count;
  std::size_t last_solved = 0;
  for (std::size_t place = 0; place < both->face_place_count; ++place) {
    if (both->momentum_values[place] != 0.0) {
      first_solved = std::min(first_solved, place);
      last_solved = place;
    }
  }
  ASSERT_LT(first_solved, both->face_place_count);
  const double not_a_number = std::numeric_limits<double>::quiet_NaN();
  both->cpu_momentum->values.data()[first_solved] = not_a_number;
  both->cpu_momentum->values.data()[last_solved] = not_a_number;
  both->momentum_values[first_solved] = not_a_number;
  both->momentum_values[last_solved] = not_a_number;
  ASSERT_TRUE(
      WriteBuffer<double>(std::span<const double>(both->momentum_values), both->gpu_arrays->momentum.buffer())
          .has_value()
  );
  const VelocitySolveSettings settings;
  const Solved cpu = SolveOnCpu(*both, settings);
  const Solved gpu = SolveOnGpu(*both, settings);
  ASSERT_FALSE(cpu.report.has_value());
  ASSERT_FALSE(gpu.report.has_value());
  EXPECT_EQ(gpu.report.error().error, cpu.report.error().error);
  EXPECT_EQ(gpu.report.error().face_piece_index.value, cpu.report.error().face_piece_index.value);
}

// kVelocitySolveStackBytes is the first value, an estimate that the CUDA check replaces with the compiler's figure;
// this compares the constant with the compiler's own figure: the function keeps at most the constant.
TEST(ReadVelocitySolveStackOnGpu, StackOfTheSolve_IsWithinTheConstant) {
  std::uint64_t largest_bytes = 0;
  ASSERT_EQ(ReadVelocitySolveStackOnGpu(&largest_bytes), RunOnCallStatus::kDone);
  std::cout << "Velocity solve: the GPU function keeps " << largest_bytes << " bytes per thread\n";
  EXPECT_LE(largest_bytes, kVelocitySolveStackBytes);
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::viscosity
