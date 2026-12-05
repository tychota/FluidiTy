// Needs a CUDA GPU: label gpu. Built in the CUDA container, run only on the owner's machine with a GPU.
//
// Runs ComputeDistanceToSurface on the GPU for the scenes of pressure/testing/distance_to_surface_scenes.h and compares
// each field with the CPU's on the same scene, to the bit (CheckSameBitsOrBothNaN): the GPU runs the same steps as the
// CPU with contraction off, and a distance is a minimum of exact differences and one square root, so the two give the
// same bits unless a value is NaN. A difference is a failure, and a scene in which nothing is written would match any
// GPU half that writes nothing, so each scene must also hold a curvature record where it has surface tension, and a
// distance below 0 where it has liquid. The fields of every GPU run go to WriteResultDigest, so a repeat run shows that
// the GPU wrote the same bytes twice. The call is also run in a range of some blocks, and a failing call must give the
// CPU's failure.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <iostream>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/buffer_bytes.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/run_on_call.h"
#include "fluidity/base/testing/base_support.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles_try.h"
#include "fluidity/pressure/distance_to_surface_gpu.h"
#include "fluidity/pressure/liquid_surface.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/surface_tension.h"
#include "fluidity/pressure/testing/distance_to_surface_scenes.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

std::unique_ptr<DistanceScene> BuildScene(RunOn run_on, const DistanceCase& distance_case) {
  std::expected<std::unique_ptr<DistanceScene>, PressureFailure> scene = BuildDistanceScene(run_on, distance_case);
  EXPECT_TRUE(scene.has_value()) << distance_case.name;
  return scene.has_value() ? std::move(*scene) : nullptr;
}

// The fields of a call over `blocks`, on the CPU, or a failure.
struct CallResult {
  std::expected<DistanceFieldsOnCpu, PressureFailure> fields;
};

CallResult ApplyToScene(DistanceScene& scene, grid::CellBlockRange blocks) {
  SurfaceDistanceInputs inputs = BuildDistanceInputs(scene);
  inputs.blocks = blocks;
  const std::expected<SurfaceDistances, PressureFailure> distances =
      ComputeDistanceToSurface(inputs, *scene.held.buffers);
  if (!distances.has_value()) {
    return {.fields = std::unexpected(distances.error())};
  }
  return {.fields = ReadDistanceFields(*distances, *scene.held.buffers)};
}

// Checks that two arrays of doubles hold the same bits (or NaNs) everywhere.
void CheckSameDoubles(const std::string& where, const std::vector<double>& cpu, const std::vector<double>& gpu) {
  EXPECT_EQ(cpu.size(), gpu.size()) << where;
  for (std::size_t place = 0; place < std::min(cpu.size(), gpu.size()); ++place) {
    const ::testing::AssertionResult same = CheckSameBitsOrBothNaN(cpu[place], gpu[place]);
    EXPECT_TRUE(same) << where << ": place " << place << ": " << same.message();
  }
}

void CheckSameFields(const std::string& where, const DistanceFieldsOnCpu& cpu, const DistanceFieldsOnCpu& gpu) {
  CheckSameDoubles(where + " corners", cpu.at_corners, gpu.at_corners);
  CheckSameDoubles(where + " centres", cpu.at_centers, gpu.at_centers);
  ASSERT_EQ(cpu.around_surface_cells.size(), gpu.around_surface_cells.size()) << where;
  for (std::size_t record = 0; record < cpu.around_surface_cells.size(); ++record) {
    EXPECT_EQ(cpu.around_surface_cells[record].cell_index.value, gpu.around_surface_cells[record].cell_index.value)
        << where << ": record " << record;
    for (int point = 0; point < kCurvaturePointCount; ++point) {
      const ::testing::AssertionResult same = CheckSameBitsOrBothNaN(
          cpu.around_surface_cells[record].distance[point],
          gpu.around_surface_cells[record].distance[point]
      );
      EXPECT_TRUE(same) << where << ": record " << record << " point " << point << ": " << same.message();
    }
  }
}

// The distances of the fields as one array, for the digest.
std::vector<double> ToDistanceArray(const DistanceFieldsOnCpu& fields) {
  std::vector<double> distances = fields.at_corners;
  for (const double distance : fields.at_centers) {
    distances.push_back(distance);
  }
  for (const DistancesAtCurvaturePoints& record : fields.around_surface_cells) {
    for (const double distance : record.distance) {
      distances.push_back(distance);
    }
  }
  return distances;
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ComputeDistanceToSurface, OnGpu_MatchesCpu) {
  for (const DistanceCase& distance_case : BuildDistanceCases()) {
    const std::unique_ptr<DistanceScene> cpu_scene = BuildScene(RunOn::kCpu, distance_case);
    const std::unique_ptr<DistanceScene> gpu_scene = BuildScene(RunOn::kGpu, distance_case);
    ASSERT_NE(cpu_scene, nullptr) << distance_case.name;
    ASSERT_NE(gpu_scene, nullptr) << distance_case.name;
    const CallResult cpu = ApplyToScene(*cpu_scene, cpu_scene->grid->all_blocks());
    const CallResult gpu = ApplyToScene(*gpu_scene, gpu_scene->grid->all_blocks());
    ASSERT_TRUE(cpu.fields.has_value()) << distance_case.name;
    ASSERT_TRUE(gpu.fields.has_value()) << distance_case.name;
    CheckSameFields(distance_case.name, *cpu.fields, *gpu.fields);
    // A scene in which nothing is written would match any GPU half that writes nothing.
    const bool has_liquid = distance_case.material_is_counted[0] != 0;
    if (has_liquid) {
      const auto negative_count =
          std::count_if(cpu.fields->at_centers.begin(), cpu.fields->at_centers.end(), [](double distance) {
            return distance < 0;
          });
      EXPECT_GE(negative_count, static_cast<std::ptrdiff_t>(distance_case.liquid_cells_at_least)) << distance_case.name;
    }
    if (has_liquid && distance_case.surface_tension_max > 0) {
      EXPECT_GE(cpu.fields->around_surface_cells.size(), distance_case.liquid_cells_at_least) << distance_case.name;
    }
    const std::vector<double> distances = ToDistanceArray(*gpu.fields);
    WriteResultDigest("ComputeDistanceToSurface on the GPU, " + distance_case.name, std::span<const double>(distances));
  }
}

TEST(ComputeDistanceToSurface, OnGpuTwice_SameFields) {
  const std::vector<DistanceCase> cases = BuildDistanceCases();
  ASSERT_FALSE(cases.empty());
  const std::unique_ptr<DistanceScene> scene = BuildScene(RunOn::kGpu, cases.front());
  ASSERT_NE(scene, nullptr);
  const CallResult first = ApplyToScene(*scene, scene->grid->all_blocks());
  const CallResult second = ApplyToScene(*scene, scene->grid->all_blocks());
  ASSERT_TRUE(first.fields.has_value());
  ASSERT_TRUE(second.fields.has_value());
  EXPECT_EQ(ToBits(ToDistanceArray(*first.fields)), ToBits(ToDistanceArray(*second.fields)));
}

// A range of some blocks: the cells of the range and the curvature records are the CPU's, the corners are those of the
// grid.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ComputeDistanceToSurface, OnGpuRangeOfSomeBlocks_MatchesCpu) {
  for (const DistanceCase& distance_case : BuildDistanceCases()) {
    const std::unique_ptr<DistanceScene> cpu_scene = BuildScene(RunOn::kCpu, distance_case);
    const std::unique_ptr<DistanceScene> gpu_scene = BuildScene(RunOn::kGpu, distance_case);
    ASSERT_NE(cpu_scene, nullptr) << distance_case.name;
    ASSERT_NE(gpu_scene, nullptr) << distance_case.name;
    const std::uint32_t block_count = cpu_scene->grid->counts().cell_blocks;
    ASSERT_GE(block_count, 3U) << distance_case.name;
    const grid::CellBlockRange blocks = {.first_block = 1, .block_count = block_count / 2};
    const CallResult cpu = ApplyToScene(*cpu_scene, blocks);
    const CallResult gpu = ApplyToScene(*gpu_scene, blocks);
    ASSERT_TRUE(cpu.fields.has_value()) << distance_case.name;
    ASSERT_TRUE(gpu.fields.has_value()) << distance_case.name;
    CheckSameFields(distance_case.name + " range", *cpu.fields, *gpu.fields);
  }
}

// Cells of 2 m and a radius of 1e308 widths, which is infinity in m: the reach of every point is not finite, so every
// item of pass 1 fails, and the GPU reports the CPU's failure, the one of the lowest corner place, whichever thread
// finishes last. Run several times: with a key that does not order the places, which thread wins would vary.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ComputeDistanceToSurface, OnGpuEveryItemNotFinite_ReportsTheCpuFailure) {
  const std::vector<DistanceCase> cases = BuildDistanceCases();
  ASSERT_FALSE(cases.empty());
  DistanceCase huge_radius = cases.front();
  huge_radius.box_cell_width = 2.0;
  huge_radius.z_limit = 100.0;
  huge_radius.particle_radius_in_cell_widths = 1e308;
  const std::unique_ptr<DistanceScene> cpu_scene = BuildScene(RunOn::kCpu, huge_radius);
  const std::unique_ptr<DistanceScene> gpu_scene = BuildScene(RunOn::kGpu, huge_radius);
  ASSERT_NE(cpu_scene, nullptr);
  ASSERT_NE(gpu_scene, nullptr);
  const CallResult cpu = ApplyToScene(*cpu_scene, cpu_scene->grid->all_blocks());
  ASSERT_FALSE(cpu.fields.has_value());
  EXPECT_EQ(cpu.fields.error().error, PressureError::kNotFinite);
  for (int run = 0; run < 5; ++run) {
    const CallResult gpu = ApplyToScene(*gpu_scene, gpu_scene->grid->all_blocks());
    ASSERT_FALSE(gpu.fields.has_value());
    EXPECT_EQ(ToFieldWords(gpu.fields.error()), ToFieldWords(cpu.fields.error()));
  }
}

// Sets the size level of particle `particle` of material 0 of `scene` to `size_level_value`, in the memory of the try
// (GPU memory in a GPU scene), which the read form only promises not to change: the test makes an input a call cannot
// be given otherwise.
void ApplySizeLevelToParticle(DistanceScene& scene, std::size_t particle, std::uint8_t size_level_value) {
  const auto fields = particles::BuildFieldsToRead(scene.eighths->particles_try, 0, scene.grid->all_blocks());
  ASSERT_TRUE(fields.has_value());
  ASSERT_GT(fields->particle_count, particle);
  const std::expected<void, BufferError> written = WriteBufferBytes(
      &size_level_value,
      sizeof(size_level_value),
      scene.run_on,
      // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast): see above.
      const_cast<particles::ParticleSizeLevel*>(fields->size_level) + particle
  );
  ASSERT_TRUE(written.has_value());
}

// The size levels 16 and 20 are above the biggest size level of any grid. The check of every read particle comes
// before any pass, so the GPU reports the CPU's failure, the first bad particle in particle order, and leaves the
// geometry mark as it was.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ComputeDistanceToSurface, OnGpuTwoBadSizeLevels_ReportsTheCpuFailure) {
  const std::vector<DistanceCase> cases = BuildDistanceCases();
  ASSERT_FALSE(cases.empty());
  const std::unique_ptr<DistanceScene> cpu_scene = BuildScene(RunOn::kCpu, cases.front());
  const std::unique_ptr<DistanceScene> gpu_scene = BuildScene(RunOn::kGpu, cases.front());
  ASSERT_NE(cpu_scene, nullptr);
  ASSERT_NE(gpu_scene, nullptr);
  const auto fields = particles::BuildFieldsToRead(cpu_scene->eighths->particles_try, 0, cpu_scene->grid->all_blocks());
  ASSERT_TRUE(fields.has_value());
  const std::size_t particle_count = fields->particle_count;
  ASSERT_GT(particle_count, 10U);
  for (DistanceScene* scene : {cpu_scene.get(), gpu_scene.get()}) {
    ApplySizeLevelToParticle(*scene, particle_count / 3, 16);
    ApplySizeLevelToParticle(*scene, (2 * particle_count) / 3, 20);
    ToPressureArrays(*scene->held.buffers).geometry_step_try = 7;
  }
  const CallResult cpu = ApplyToScene(*cpu_scene, cpu_scene->grid->all_blocks());
  const CallResult gpu = ApplyToScene(*gpu_scene, gpu_scene->grid->all_blocks());
  ASSERT_FALSE(cpu.fields.has_value());
  ASSERT_FALSE(gpu.fields.has_value());
  EXPECT_EQ(cpu.fields.error().error, PressureError::kBadInput);
  EXPECT_EQ(ToFieldWords(gpu.fields.error()), ToFieldWords(cpu.fields.error()));
  EXPECT_EQ(ToPressureArrays(*cpu_scene->held.buffers).geometry_step_try, 7U);
  EXPECT_EQ(ToPressureArrays(*gpu_scene->held.buffers).geometry_step_try, 7U);
}

TEST(ComputeDistanceToSurface, StackOfTheGpuFunctions_IsWrittenToTheNotes) {
  std::uint64_t largest_bytes = 0;
  ASSERT_EQ(ReadDistanceToSurfaceStackOnGpu(&largest_bytes), RunOnCallStatus::kDone);
  std::cout << "ComputeDistanceToSurface: the GPU function that keeps the most local memory keeps " << largest_bytes
            << " bytes per thread\n";
  WriteResultNote(
      "ComputeDistanceToSurface on the GPU: the most local memory per thread of its GPU functions is "
      + std::to_string(largest_bytes) + " bytes; the driver's default stack is 1024"
  );
  EXPECT_LE(largest_bytes, kDistanceToSurfaceStackBytes);
}

}  // namespace
}  // namespace fluidity::pressure
