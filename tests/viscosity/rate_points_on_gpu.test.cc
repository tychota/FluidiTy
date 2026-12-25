// Needs a CUDA GPU: label gpu. Built in the CUDA container, run only on the owner's machine with a GPU.
//
// Runs BuildRatePoints on the GPU for a sheared channel with a size change and for a cube of liquid with a free solid,
// and compares what it writes with the CPU's on the same scene (design 06 section 6): the integers, the kinds, the
// axes, the cells and the counts are the same words; each coefficient, weight and the other doubles (the rate from
// solids and the cell viscosity) is within 1e-15 + 1e-13 |value| of the CPU's value, compared one by one. The GPU runs
// the same steps as the CPU with contraction off, so the two are expected to be the same bytes; the largest
// difference is printed, so the hardware run shows it, and only a difference past the bound fails. The build is also
// run twice and must write the same words. A GPU build with room for one point fewer, and a build whose fits have no
// face to read, give the CPU's failure. The stack the GPU functions of the build keep is pinned: kRatePointStackBytes
// is at least what they need, and the driver's default stack is below it.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <iostream>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on_call.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/viscosity/deformation_rate.h"
#include "fluidity/viscosity/rate_point_steps.h"
#include "fluidity/viscosity/rate_points.h"
#include "fluidity/viscosity/rate_points_gpu.h"
#include "fluidity/viscosity/testing/gpu_rate_point_mirror.h"
#include "fluidity/viscosity/testing/rate_point_fixture.h"
#include "fluidity/viscosity/testing/viscosity_scenes.h"
#include "fluidity/viscosity/viscosity_buffers.h"
#include "fluidity/viscosity/viscosity_error.h"
#include "fluidity/viscosity/viscous_solid_types.h"

namespace fluidity::viscosity {
namespace {

using testing::GpuRatePointMirror;
using testing::RatePointFixture;

// The arrays one build left, read to the CPU.
struct Written {
  std::vector<DeformationRatePoint> points;
  std::vector<FaceCoefficient> coefficients;
  std::vector<RatePointUse> point_uses;
  std::vector<std::uint32_t> first_use_of_face;
  std::vector<std::uint32_t> first_point_of_block;
  std::vector<double> cell_viscosity;
  std::vector<std::int32_t> solid_index_of_point;
  std::vector<double> solid_point_coefficients;  // R, kSolidCoefficientCount for each point.
  std::vector<MaterialFaceWords> material_face_words;
  std::vector<double> material_face_velocity_before_pressure;
  std::vector<std::uint32_t> material_face_blocking_index;
  std::vector<double> free_solid_blocks;
  std::vector<std::int32_t> free_solid_entries;
};

template <typename Value>
std::vector<Value> ReadValues(const Buffer<Value>& buffer, std::size_t count) {
  std::vector<Value> on_cpu(count);
  if (count > 0) {
    EXPECT_TRUE(ReadBuffer<Value>(buffer, std::span<Value>(on_cpu)).has_value());
  }
  return on_cpu;
}

// Reads the arrays of `buffers` (on either processor) that a successful build wrote.
Written ReadWritten(const ViscosityBuffers& buffers, const grid::StaggeredGrid& staggered_grid) {
  const ViscosityArrays& arrays = buffers.arrays();
  const auto point_count = static_cast<std::size_t>(buffers.rate_point_count());
  const auto coefficient_count = static_cast<std::size_t>(buffers.rate_coefficient_count());
  const std::size_t block_count = staggered_grid.counts().cell_blocks;
  Written written;
  written.points = ReadValues(arrays.points, point_count);
  written.coefficients = ReadValues(arrays.coefficients, coefficient_count);
  written.point_uses = ReadValues(arrays.point_uses, coefficient_count);
  written.first_use_of_face = ReadValues(arrays.first_use_of_face, (block_count * grid::kFacePlacesPerBlock) + 1);
  written.first_point_of_block = ReadValues(arrays.first_point_of_block, block_count + 1);
  written.cell_viscosity = ReadValues(arrays.cell_viscosity.buffer(), block_count * grid::kCellPlacesPerBlock);
  written.solid_index_of_point = ReadValues(arrays.solid_index_of_point, point_count);
  written.solid_point_coefficients = ReadValues(arrays.solid_point_coefficients, point_count * kSolidCoefficientCount);
  written.material_face_words = ReadValues(arrays.material_face_words, arrays.material_face_words.size());
  written.material_face_velocity_before_pressure =
      ReadValues(arrays.material_face_velocity_before_pressure, arrays.material_face_velocity_before_pressure.size());
  written.material_face_blocking_index =
      ReadValues(arrays.material_face_blocking_index, arrays.material_face_blocking_index.size());
  written.free_solid_blocks = ReadValues(arrays.free_solid_blocks, arrays.free_solid_blocks.size());
  written.free_solid_entries = ReadValues(arrays.free_solid_entries, arrays.free_solid_entries.size());
  return written;
}

// Whether a value the GPU wrote is within 1e-15 + 1e-13 |value| of the CPU's value for the same place (design 06
// section 6).
bool ComputeIsWithinBound(double cpu_value, double gpu_value) {
  return std::abs(gpu_value - cpu_value) <= 1e-15 + (1e-13 * std::abs(cpu_value));
}

// Checks one pair of doubles against the bound, and raises `largest_difference` to their difference. `what` and
// `index` name the value in a failure.
void CheckValueWithinBound(
    double cpu_value,
    double gpu_value,
    const char* name,
    const char* what,
    std::size_t index,
    double& largest_difference
) {
  largest_difference = std::max(largest_difference, std::abs(cpu_value - gpu_value));
  EXPECT_TRUE(ComputeIsWithinBound(cpu_value, gpu_value))
      << name << " " << what << " " << index << ": CPU " << cpu_value << ", GPU " << gpu_value;
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
void CheckWrittenWithinBound(const Written& cpu, const Written& gpu, const char* name) {
  ASSERT_EQ(cpu.points.size(), gpu.points.size()) << name;
  ASSERT_EQ(cpu.coefficients.size(), gpu.coefficients.size()) << name;
  ASSERT_EQ(cpu.cell_viscosity.size(), gpu.cell_viscosity.size()) << name;
  EXPECT_EQ(cpu.first_use_of_face, gpu.first_use_of_face) << name;
  EXPECT_EQ(cpu.first_point_of_block, gpu.first_point_of_block) << name;
  EXPECT_EQ(cpu.solid_index_of_point, gpu.solid_index_of_point) << name;
  EXPECT_EQ(cpu.material_face_blocking_index, gpu.material_face_blocking_index) << name;
  EXPECT_EQ(cpu.free_solid_entries, gpu.free_solid_entries) << name;
  ASSERT_EQ(cpu.material_face_words.size(), gpu.material_face_words.size()) << name;
  for (std::size_t face = 0; face < cpu.material_face_words.size(); ++face) {
    EXPECT_EQ(cpu.material_face_words[face].first_word, gpu.material_face_words[face].first_word) << name;
    EXPECT_EQ(cpu.material_face_words[face].second_word, gpu.material_face_words[face].second_word) << name;
  }
  double largest_difference = 0;
  for (std::size_t index = 0; index < cpu.solid_point_coefficients.size(); ++index) {
    CheckValueWithinBound(
        cpu.solid_point_coefficients[index],
        gpu.solid_point_coefficients[index],
        name,
        "R",
        index,
        largest_difference
    );
  }
  for (std::size_t index = 0; index < cpu.free_solid_blocks.size(); ++index) {
    EXPECT_EQ(cpu.free_solid_blocks[index], gpu.free_solid_blocks[index]) << name << " block " << index;
  }
  for (std::size_t index = 0; index < cpu.material_face_velocity_before_pressure.size(); ++index) {
    EXPECT_EQ(cpu.material_face_velocity_before_pressure[index], gpu.material_face_velocity_before_pressure[index]);
  }
  for (std::size_t index = 0; index < cpu.points.size(); ++index) {
    const DeformationRatePoint& cpu_point = cpu.points[index];
    const DeformationRatePoint& gpu_point = gpu.points[index];
    EXPECT_EQ(cpu_point.kind, gpu_point.kind) << name << " point " << index;
    EXPECT_EQ(cpu_point.first_axis, gpu_point.first_axis) << name << " point " << index;
    EXPECT_EQ(cpu_point.second_axis, gpu_point.second_axis) << name << " point " << index;
    EXPECT_EQ(cpu_point.cell.value, gpu_point.cell.value) << name << " point " << index;
    EXPECT_EQ(cpu_point.first_coefficient, gpu_point.first_coefficient) << name << " point " << index;
    EXPECT_EQ(cpu_point.coefficient_count, gpu_point.coefficient_count) << name << " point " << index;
    CheckValueWithinBound(
        cpu_point.point_weight,
        gpu_point.point_weight,
        name,
        "point weight",
        index,
        largest_difference
    );
    CheckValueWithinBound(
        cpu_point.rate_from_solids,
        gpu_point.rate_from_solids,
        name,
        "rate from solids",
        index,
        largest_difference
    );
  }
  for (std::size_t index = 0; index < cpu.coefficients.size(); ++index) {
    EXPECT_EQ(cpu.coefficients[index].face_piece_index.value, gpu.coefficients[index].face_piece_index.value)
        << name << " coefficient " << index;
    CheckValueWithinBound(
        cpu.coefficients[index].coefficient,
        gpu.coefficients[index].coefficient,
        name,
        "stored coefficient",
        index,
        largest_difference
    );
    EXPECT_EQ(cpu.point_uses[index].point_index, gpu.point_uses[index].point_index) << name << " use " << index;
    CheckValueWithinBound(
        cpu.point_uses[index].coefficient,
        gpu.point_uses[index].coefficient,
        name,
        "use coefficient",
        index,
        largest_difference
    );
  }
  for (std::size_t place = 0; place < cpu.cell_viscosity.size(); ++place) {
    CheckValueWithinBound(
        cpu.cell_viscosity[place],
        gpu.cell_viscosity[place],
        name,
        "cell viscosity",
        place,
        largest_difference
    );
  }
  // A difference that is not zero is written, so the hardware run shows it; only one past the bound fails.
  if (largest_difference != 0.0) {
    std::cout << name << ": largest GPU difference " << largest_difference << "\n";
  }
}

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

std::unique_ptr<RatePointFixture> BuildSpringyLayer() {
  return testing::BuildRatePointFixture(testing::SpringyLayerSettings{});
}

std::unique_ptr<RatePointFixture> BuildCoupledTerms() {
  return testing::BuildRatePointFixture(testing::CoupledTermsSceneSettings{});
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(BuildRatePoints, OnGpu_MatchesCpu) {
  // The last two hold near faces and a free solid: the GPU build takes them with R and the records.
  constexpr std::array<const char*, 4> kNames = {"channel", "liquid block", "springy layer", "coupled terms"};
  int name_index = 0;
  for (const auto& build_fixture : {&BuildChannel, &BuildLiquidBlock, &BuildSpringyLayer, &BuildCoupledTerms}) {
    const char* const name = kNames.at(name_index++);
    const std::unique_ptr<RatePointFixture> fixture = build_fixture();
    ASSERT_NE(fixture, nullptr) << name;
    ASSERT_TRUE(BuildRatePoints(fixture->inputs(), fixture->buffers()).has_value()) << name;
    const Written cpu = ReadWritten(fixture->buffers(), fixture->staggered_grid());
    ASSERT_FALSE(cpu.points.empty()) << name;

    const std::unique_ptr<GpuRatePointMirror> mirror = testing::BuildGpuRatePointMirror(*fixture);
    ASSERT_NE(mirror, nullptr) << name;
    const std::expected<void, ViscosityFailure> built = BuildRatePoints(mirror->inputs(), *mirror->buffers);
    ASSERT_TRUE(built.has_value()) << name << ": error " << static_cast<int>(built.error().error);
    EXPECT_EQ(mirror->buffers->rate_point_count(), fixture->buffers().rate_point_count()) << name;
    EXPECT_EQ(mirror->buffers->rate_coefficient_count(), fixture->buffers().rate_coefficient_count()) << name;
    EXPECT_EQ(mirror->buffers->rate_point_step_try(), fixture->buffers().rate_point_step_try()) << name;
    CheckWrittenWithinBound(cpu, ReadWritten(*mirror->buffers, mirror->staggered_grid()), name);
  }
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(BuildRatePoints, OnGpuTwice_SameFields) {
  const std::unique_ptr<RatePointFixture> fixture = BuildLiquidBlock();
  ASSERT_NE(fixture, nullptr);
  const std::unique_ptr<GpuRatePointMirror> mirror = testing::BuildGpuRatePointMirror(*fixture);
  ASSERT_NE(mirror, nullptr);
  ASSERT_TRUE(BuildRatePoints(mirror->inputs(), *mirror->buffers).has_value());
  const Written first = ReadWritten(*mirror->buffers, mirror->staggered_grid());
  ASSERT_TRUE(BuildRatePoints(mirror->inputs(), *mirror->buffers).has_value());
  const Written second = ReadWritten(*mirror->buffers, mirror->staggered_grid());
  ASSERT_EQ(first.points.size(), second.points.size());
  for (std::size_t index = 0; index < first.points.size(); ++index) {
    EXPECT_EQ(first.points[index].point_weight, second.points[index].point_weight) << index;
    EXPECT_EQ(first.points[index].rate_from_solids, second.points[index].rate_from_solids) << index;
    EXPECT_EQ(first.points[index].first_coefficient, second.points[index].first_coefficient) << index;
  }
  for (std::size_t index = 0; index < first.coefficients.size(); ++index) {
    EXPECT_EQ(first.coefficients[index].coefficient, second.coefficients[index].coefficient) << index;
    EXPECT_EQ(first.point_uses[index].point_index, second.point_uses[index].point_index) << index;
  }
  EXPECT_EQ(first.first_use_of_face, second.first_use_of_face);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(BuildRatePoints, OnGpuWithRoomForOneFewerPoint_GivesTheCpuFailure) {
  const std::unique_ptr<RatePointFixture> whole = BuildChannel();
  ASSERT_NE(whole, nullptr);
  ASSERT_TRUE(BuildRatePoints(whole->inputs(), whole->buffers()).has_value());
  const auto point_count = static_cast<std::int64_t>(whole->buffers().rate_point_count());

  const std::unique_ptr<RatePointFixture> fixture = BuildChannel();
  ASSERT_NE(fixture, nullptr);
  const std::unique_ptr<GpuRatePointMirror> mirror = testing::BuildGpuRatePointMirror(
      *fixture,
      {.max_rate_point_count = point_count - 1, .max_coefficient_count = 0, .max_solids = 4, .max_ingredients = 1}
  );
  ASSERT_NE(mirror, nullptr);
  const std::expected<void, ViscosityFailure> gpu_built = BuildRatePoints(mirror->inputs(), *mirror->buffers);
  ASSERT_FALSE(gpu_built.has_value());

  fixture->held_buffers.buffers.reset();
  std::optional<testing::HeldBuffers> short_buffers = testing::BuildHeldBuffers(
      fixture->staggered_grid(),
      {.max_rate_point_count = point_count - 1, .max_coefficient_count = 0, .max_solids = 4, .max_ingredients = 1}
  );
  ASSERT_TRUE(short_buffers.has_value());
  fixture->held_buffers = std::move(*short_buffers);
  const std::expected<void, ViscosityFailure> cpu_built = BuildRatePoints(fixture->inputs(), fixture->buffers());
  ASSERT_FALSE(cpu_built.has_value());
  EXPECT_EQ(gpu_built.error().error, cpu_built.error().error);
  EXPECT_EQ(gpu_built.error().cell_index.value, cpu_built.error().cell_index.value);
  EXPECT_EQ(gpu_built.error().magnitude, cpu_built.error().magnitude);
  EXPECT_EQ(gpu_built.error().limit, cpu_built.error().limit);
  EXPECT_EQ(mirror->buffers->rate_point_step_try(), 0U);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(BuildRatePoints, OnGpuWithFitsThatHaveNoFaceToRead_GivesTheCpuFailure) {
  const std::unique_ptr<RatePointFixture> fixture = BuildChannel();
  ASSERT_NE(fixture, nullptr);
  ASSERT_TRUE(fixture->face_inertia.has_value());
  const std::size_t face_places =
      std::size_t{fixture->staggered_grid().counts().cell_blocks} * grid::kFacePlacesPerBlock;
  for (std::size_t place = 0; place < face_places; ++place) {
    fixture->face_inertia->values.data()[place] = 0.0;
  }
  const std::unique_ptr<GpuRatePointMirror> mirror = testing::BuildGpuRatePointMirror(*fixture);
  ASSERT_NE(mirror, nullptr);
  const std::expected<void, ViscosityFailure> cpu_built = BuildRatePoints(fixture->inputs(), fixture->buffers());
  const std::expected<void, ViscosityFailure> gpu_built = BuildRatePoints(mirror->inputs(), *mirror->buffers);
  ASSERT_FALSE(cpu_built.has_value());
  ASSERT_FALSE(gpu_built.has_value());
  EXPECT_EQ(gpu_built.error().error, ViscosityError::kTooFewNearbyFaces);
  EXPECT_EQ(gpu_built.error().error, cpu_built.error().error);
  EXPECT_EQ(gpu_built.error().cell_index.value, cpu_built.error().cell_index.value);
  EXPECT_EQ(gpu_built.error().face_piece_index.value, cpu_built.error().face_piece_index.value);
  EXPECT_EQ(mirror->buffers->rate_point_step_try(), 0U);
}

// The GPU copies of the solids and of the ingredient viscosities are in the buffers, so a build that needs more than
// they hold is a kBuffersTooSmall before any array changes (magnitude the number needed, limit the number held), and
// no memory is asked on a call.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(BuildRatePoints, OnGpuWithMoreSolidsOrIngredientsThanTheBuffersHold_IsBuffersTooSmall) {
  const std::unique_ptr<RatePointFixture> fixture = BuildLiquidBlock();
  ASSERT_NE(fixture, nullptr);
  const std::unique_ptr<GpuRatePointMirror> few_solids = testing::BuildGpuRatePointMirror(
      *fixture,
      {.max_rate_point_count = 0, .max_coefficient_count = 0, .max_solids = 0, .max_ingredients = 1}
  );
  ASSERT_NE(few_solids, nullptr);
  const std::size_t solid_count = few_solids->solids.size();
  ASSERT_EQ(solid_count, 1U);
  const std::expected<void, ViscosityFailure> too_many_solids =
      BuildRatePoints(few_solids->inputs(), *few_solids->buffers);
  ASSERT_FALSE(too_many_solids.has_value());
  EXPECT_EQ(too_many_solids.error().error, ViscosityError::kBuffersTooSmall);
  EXPECT_EQ(too_many_solids.error().magnitude, static_cast<double>(solid_count));
  EXPECT_EQ(too_many_solids.error().limit, 0.0);
  EXPECT_EQ(few_solids->buffers->rate_point_step_try(), 0U);

  const std::unique_ptr<GpuRatePointMirror> no_ingredients = testing::BuildGpuRatePointMirror(
      *fixture,
      {.max_rate_point_count = 0, .max_coefficient_count = 0, .max_solids = 4, .max_ingredients = 0}
  );
  ASSERT_NE(no_ingredients, nullptr);
  const std::expected<void, ViscosityFailure> too_many_ingredients =
      BuildRatePoints(no_ingredients->inputs(), *no_ingredients->buffers);
  ASSERT_FALSE(too_many_ingredients.has_value());
  EXPECT_EQ(too_many_ingredients.error().error, ViscosityError::kBuffersTooSmall);
  EXPECT_EQ(too_many_ingredients.error().magnitude, 1.0);
  EXPECT_EQ(too_many_ingredients.error().limit, 0.0);
  EXPECT_EQ(no_ingredients->buffers->rate_point_step_try(), 0U);
}

// The scan of the first point of each cell and the first coefficient of each cell fails when the counts it sums pass
// 2^32 - 1: two counts of 2^31 into buffers of a few entries. No scene can reach that total (the buffers could not hold
// the points), so this runs the scan on its own, through its private form: kBuffersTooSmall with magnitude 2^32 and the
// limit the entries held, as the CPU form gives for a total that overflows.
TEST(BuildRatePoints, OnGpuWithCountsThatSumPast2To32_IsBuffersTooSmallAtTheScan) {
  const std::unique_ptr<RatePointFixture> fixture = testing::BuildRatePointFixture(testing::ClosedBoxSettings{.n = 4});
  ASSERT_NE(fixture, nullptr);
  const std::unique_ptr<testing::GpuRatePointMirror> mirror = testing::BuildGpuRatePointMirror(*fixture);
  ASSERT_NE(mirror, nullptr);
  Buffer<std::uint32_t>& values = mirror->buffers->arrays().first_point_of_cell;
  ASSERT_GE(values.size(), 3U);
  const std::vector<std::uint32_t> counts = {std::uint32_t{1} << 31U, std::uint32_t{1} << 31U, 0};
  ASSERT_TRUE(WriteBuffer<std::uint32_t>(std::span<const std::uint32_t>(counts), values).has_value());
  const ViscosityFailure failure = ApplyRatePointPrefixSumForTest(values, 2, 7, *mirror->buffers);
  EXPECT_EQ(failure.error, ViscosityError::kBuffersTooSmall);
  EXPECT_EQ(failure.magnitude, 4294967296.0);
  EXPECT_EQ(failure.limit, 7.0);
  // Two counts that sum to 2^32 - 1 do not overflow.
  const std::vector<std::uint32_t> fitting = {std::uint32_t{1} << 31U, (std::uint32_t{1} << 31U) - 1U, 0};
  ASSERT_TRUE(WriteBuffer<std::uint32_t>(std::span<const std::uint32_t>(fitting), values).has_value());
  EXPECT_EQ(ApplyRatePointPrefixSumForTest(values, 2, 7, *mirror->buffers).error, ViscosityError::kNone);
}

// The driver's default stack for a GPU function is 1,024 bytes. The GPU functions of the build keep more than that, so
// the viscosity module reserves its stack at setup; kRatePointStackBytes is what they need, so this pins the constant
// against the compiler's own figure.
TEST(ReadRatePointStackOnGpu, StackOfTheBuild_IsAboveTheDriverDefaultAndWithinTheConstant) {
  std::uint64_t largest_bytes = 0;
  ASSERT_EQ(ReadRatePointStackOnGpu(&largest_bytes), RunOnCallStatus::kDone);
  EXPECT_GT(largest_bytes, 1024U);
  EXPECT_LE(largest_bytes, kRatePointStackBytes);
}

}  // namespace
}  // namespace fluidity::viscosity
