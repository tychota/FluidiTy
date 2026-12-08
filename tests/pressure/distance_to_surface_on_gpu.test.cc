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
#include <array>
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
#include "fluidity/pressure/distance_to_surface_steps.h"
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

// The largest distance, m, among the points of the curvature records whose cell has a centre distance of 0 or more (an
// air cell), and whether any point of any record equals `cap` exactly (a point the cap cut).
struct CurvaturePointExtremes {
  double largest_air_cell_distance = 0;
  bool has_point_at_cap = false;
};

CurvaturePointExtremes FindCurvaturePointExtremes(const DistanceFieldsOnCpu& fields, double cap) {
  CurvaturePointExtremes extremes;
  for (const DistancesAtCurvaturePoints& record : fields.around_surface_cells) {
    const bool is_air_cell = fields.at_centers[record.cell_index.value] >= 0;
    for (const double distance : record.distance) {
      extremes.has_point_at_cap = extremes.has_point_at_cap || distance == cap;
      if (is_air_cell) {
        extremes.largest_air_cell_distance = std::max(extremes.largest_air_cell_distance, distance);
      }
    }
  }
  return extremes;
}

// The curvature points of the cells beside drops, and the cap that cuts them. The scenes are drops of particles in
// boxes of cells of 1 mm (BuildDropDistanceCases), compared with the CPU's to the bit as in OnGpu_MatchesCpu. The
// all-liquids drops make the curvature cells of the crossing: the liquid cells that touch air and the air cells that
// touch liquid (744 air cells beside one drop on the CPU). The one-material drop takes the cells within 2 cell widths
// of the surface, whose points lie up to 3.4 cell widths out, and the cap of 3 cuts the last 0.4: both halves cut at
// the same place, since both read ComputeCurvaturePointDistanceAt with the cap of ComputeCurvaturePointDistanceCap. The
// CPU's scene must hold a point between 2 and 3 cell widths (a GPU half with the cap of 2 for the points would differ
// there) and a point cut at 3, which the test requires of the one-material drop. The points of an air cell of the
// all-liquids drops lie within 1.5 cell widths of the particles (the surface of particles is within half a cell of the
// liquid cells that hold them), so the cut does not reach them. The surface test and the equation test run the
// analytic drops, whose air cells that touch liquid have points up to 2.14 widths out (the largest over the 744 air
// cells of one drop and the 1,464 of two); the general bound of the cap, 2.96 widths, is not reached by these scenes.
// Those two tests build their records on the CPU (BuildSurfaceFromFunction, capped with the same
// ComputeCurvaturePointDistanceCap) and copy them, so they show how the GPU uses points between 2 and 2.14 widths, not
// the GPU's cap. Points between 2 and 3 widths also occur in the one-material box of OnGpu_MatchesCpu; the
// one-material particle drop of this test is the only scene that requires a point cut at 3 widths.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ComputeDistanceToSurface, OnGpuDrops_MatchesCpu) {
  for (const DistanceCase& distance_case : BuildDropDistanceCases()) {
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
    EXPECT_GE(cpu.fields->around_surface_cells.size(), distance_case.liquid_cells_at_least) << distance_case.name;
    const double cap = kCurvaturePointCapInWidths * distance_case.box_cell_width;
    const double old_cap = 2.0 * distance_case.box_cell_width;
    const CurvaturePointExtremes extremes = FindCurvaturePointExtremes(*cpu.fields, cap);
    EXPECT_LE(extremes.largest_air_cell_distance, cap) << distance_case.name;
    if (distance_case.material_index != kAllLiquidMaterials) {
      EXPECT_GT(extremes.largest_air_cell_distance, old_cap) << distance_case.name;
      EXPECT_TRUE(extremes.has_point_at_cap) << distance_case.name;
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

// The calls of one scene for the all-liquids field, then material 0, then material 1, all kept: each call's arrays are
// read only after the last call, so a record buffer that a later call wrote again would show.
struct ThreeFieldsResult {
  std::expected<DistanceFieldsOnCpu, PressureFailure> all_liquids;
  std::expected<DistanceFieldsOnCpu, PressureFailure> first_material;
  std::expected<DistanceFieldsOnCpu, PressureFailure> second_material;
};

ThreeFieldsResult ApplyThreeFieldsToScene(DistanceScene& scene) {
  SurfaceDistanceInputs inputs = BuildDistanceInputs(scene);
  inputs.material_index = kAllLiquidMaterials;
  const std::expected<SurfaceDistances, PressureFailure> all_liquids =
      ComputeDistanceToSurface(inputs, *scene.held.buffers);
  inputs.material_index = 0;
  const std::expected<SurfaceDistances, PressureFailure> first_material =
      ComputeDistanceToSurface(inputs, *scene.held.buffers);
  inputs.material_index = 1;
  const std::expected<SurfaceDistances, PressureFailure> second_material =
      ComputeDistanceToSurface(inputs, *scene.held.buffers);
  const std::array<const std::expected<SurfaceDistances, PressureFailure>*, 3> calls = {
      &all_liquids,
      &first_material,
      &second_material,
  };
  for (const std::expected<SurfaceDistances, PressureFailure>* call : calls) {
    if (!call->has_value()) {
      const std::expected<DistanceFieldsOnCpu, PressureFailure> failed = std::unexpected(call->error());
      return {.all_liquids = failed, .first_material = failed, .second_material = failed};
    }
  }
  return {
      .all_liquids = ReadDistanceFields(*all_liquids, *scene.held.buffers),
      .first_material = ReadDistanceFields(*first_material, *scene.held.buffers),
      .second_material = ReadDistanceFields(*second_material, *scene.held.buffers),
  };
}

// The all-liquids call, then each material's, as the step makes them, with the curvature records of every call still
// live at the end: on the GPU they are the CPU's, to the bit, and the CPU's own records of the first two calls differ
// from each other. A buffer shared by the calls would make the "all liquids, alone" check below fail on the GPU; the
// CPU-against-GPU comparison alone cannot see a sharing both halves have.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ComputeDistanceToSurface, OnGpuSeveralFieldsKept_MatchesCpu) {
  const std::vector<DistanceCase> cases = BuildDistanceCases();
  ASSERT_FALSE(cases.empty());
  // The box of 8 cells of 0.05 m on each axis with particles in its 4 lower layers (z_limit 0.2 m), the two lower
  // layers of material 0 and the two upper of material 1 (their particles lie at z 0.1125 m and above), so each of the
  // three fields has records of its own.
  DistanceCase distance_case = cases.front();
  distance_case.material_split = MaterialSplit{.upper_from_height = 0.1, .upper_density = 800.0};
  ASSERT_GT(distance_case.surface_tension_max, 0.0);
  const std::unique_ptr<DistanceScene> cpu_scene = BuildScene(RunOn::kCpu, distance_case);
  const std::unique_ptr<DistanceScene> gpu_scene = BuildScene(RunOn::kGpu, distance_case);
  ASSERT_NE(cpu_scene, nullptr);
  ASSERT_NE(gpu_scene, nullptr);
  const ThreeFieldsResult cpu = ApplyThreeFieldsToScene(*cpu_scene);
  const ThreeFieldsResult gpu = ApplyThreeFieldsToScene(*gpu_scene);
  ASSERT_TRUE(cpu.all_liquids.has_value());
  ASSERT_TRUE(cpu.first_material.has_value());
  ASSERT_TRUE(cpu.second_material.has_value());
  ASSERT_TRUE(gpu.all_liquids.has_value());
  ASSERT_TRUE(gpu.first_material.has_value());
  ASSERT_TRUE(gpu.second_material.has_value());
  CheckSameFields("all liquids, kept", *cpu.all_liquids, *gpu.all_liquids);
  CheckSameFields("material 0, kept", *cpu.first_material, *gpu.first_material);
  CheckSameFields("material 1, kept", *cpu.second_material, *gpu.second_material);
  // A scene that wrote no record, or the same records in both fields, would match a shared buffer.
  EXPECT_FALSE(cpu.all_liquids->around_surface_cells.empty());
  EXPECT_FALSE(cpu.first_material->around_surface_cells.empty());
  EXPECT_FALSE(cpu.second_material->around_surface_cells.empty());
  EXPECT_NE(cpu.all_liquids->around_surface_cells.size(), cpu.first_material->around_surface_cells.size());
  // The records of material 1 differ from those of material 0 and of all liquids: a mix-up of the per-material buffers
  // on the GPU would hand one field another's records.
  EXPECT_NE(ToDistanceArray(*cpu.second_material), ToDistanceArray(*cpu.first_material));
  EXPECT_NE(ToDistanceArray(*cpu.second_material), ToDistanceArray(*cpu.all_liquids));
  EXPECT_NE(ToDistanceArray(*cpu.first_material), ToDistanceArray(*cpu.all_liquids));
  // The kept all-liquids field is the one a call alone gives.
  const std::unique_ptr<DistanceScene> alone_scene = BuildScene(RunOn::kGpu, distance_case);
  ASSERT_NE(alone_scene, nullptr);
  const CallResult alone = ApplyToScene(*alone_scene, alone_scene->grid->all_blocks());
  ASSERT_TRUE(alone.fields.has_value());
  CheckSameFields("all liquids, alone", *alone.fields, *gpu.all_liquids);
  const std::vector<double> first_distances = ToDistanceArray(*gpu.first_material);
  const std::vector<double> second_distances = ToDistanceArray(*gpu.second_material);
  WriteResultDigest("ComputeDistanceToSurface on the GPU, material 0 kept", std::span<const double>(first_distances));
  WriteResultDigest("ComputeDistanceToSurface on the GPU, material 1 kept", std::span<const double>(second_distances));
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
