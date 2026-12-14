#include "fluidity/pressure/liquid_surface.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <limits>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/cell_corners.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/particles/add_particles.h"
#include "fluidity/particles/group_particles_by_block.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles.h"
#include "fluidity/particles/particles_try.h"
#include "fluidity/particles/testing/particles_support.h"
#include "fluidity/pressure/distance_to_surface_steps.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/pressure/material_boundary.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_status_record.h"
#include "fluidity/pressure/smoothed_distance_math.h"
#include "fluidity/pressure/surface_tension.h"
#include "fluidity/pressure/testing/distance_to_surface_scenes.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

constexpr double kTolerance = 1e-13;  // m. Distances here are a few operations on numbers of the size of 0.1 m.
constexpr double kCellWidth = 0.05;  // m, the cells of the box scenes.
constexpr double kDistanceCap = 0.1;  // m, 2 cell widths of the box scenes.
constexpr double kQuarterWidthRadius = 0.25;  // Radius of the unit scenes, in cell widths.
constexpr double kHalfWidthRadius = 0.5;  // The default radius, in cell widths.
constexpr double kWaterSurfaceTension = 0.0728;  // N/m.
constexpr std::uint32_t kBoxBlockCount = 8;  // 8 x 8 x 8 cells, 4 x 4 x 4 per block.
constexpr std::size_t kBoxCornerPlaceCount = std::size_t{kBoxBlockCount} * 125U;  // 125 lattice places per block.
constexpr std::size_t kBoxCellPlaceCount = std::size_t{kBoxBlockCount} * 64U;  // 64 cell places per block.
constexpr std::uint64_t kMarkBefore = 7;  // A geometry mark that a call may leave or set to 0.

// The limits of buffers for `block_count` cell blocks, with two one-material fields.
BufferSizes BuildSizesForBlocks(std::uint32_t block_count) {
  return {
      .max_cells = block_count * 64,
      .max_face_pieces = block_count * 240,
      .max_corners = block_count * 125,
      .max_air_pockets = 8,
      .max_free_solids = 3,
      .max_free_solid_pushes = 64,
      .max_boundary_materials = 2,
      .size_level_count = 1,
  };
}

std::vector<particles::MaterialParticlesSettings> BuildLiquids(std::size_t count) {
  std::vector<particles::MaterialParticlesSettings> materials;
  materials.reserve(count);
  for (std::size_t material = 0; material < count; ++material) {
    materials.push_back({
        .material_id = material + 1,
        .ingredient_count = 1,
        .max_particle_count = particles::kTestMaxParticleCount,
    });
  }
  return materials;
}

// A grid, its particles in one open try, and buffers. Move-only through its members.
struct Scene {
  grid::TestGrid test_grid;
  std::unique_ptr<particles::TestParticles> owner;
  particles::ParticlesTry particles_try;
  PressureBuffersHeld held;
  SolidArrays solid;  // No solid: every corner distance is 1 m, so every face is open and no wall is found.
};

double ComputeDistanceToNoSolid(Vec3 /*position*/, const void* /*context*/) {
  return 1.0;
}

// How the particles of a scene stand in a cell.
enum class Layout : std::uint8_t {
  kOnePerCell,  // One particle at the cell's centre.
  kEighths,  // Eight particles, each at the centre of one eighth of the cell.
};

// The particles of every active cell of `tables` whose centre is below `z_limit` (m), of the size level of the cell.
// Mass and volume are those of a ball of water of the particle's share of the cell; no distance reads them.
std::vector<particles::TestParticle> BuildParticleList(const grid::GridTables& tables, double z_limit, Layout layout) {
  std::vector<particles::TestParticle> listed;
  const std::uint32_t place_count = tables.block_count * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  for (std::uint32_t place = 0; place < place_count; ++place) {
    const grid::CellPlaceIndex cell = {.value = place};
    if (!grid::ComputeIsActiveCellPlace(tables, cell)) {
      continue;
    }
    const Vec3 centre = grid::ComputeCellCenter(tables, cell);
    if (centre.z >= z_limit) {
      continue;
    }
    const grid::SizeLevel size_level = grid::ToSizeLevel(tables, grid::ToCellBlockIndex(cell));
    const double width = grid::ComputeCellWidth(tables.frame, size_level);
    const std::uint32_t count = layout == Layout::kEighths ? 8U : 1U;
    for (std::uint32_t eighth = 0; eighth < count; ++eighth) {
      const double quarter = layout == Layout::kEighths ? width / 4 : 0.0;
      listed.push_back({
          .position =
              {
                  .x = centre.x + (((eighth & 1U) != 0 ? 1.0 : -1.0) * quarter),
                  .y = centre.y + (((eighth & 2U) != 0 ? 1.0 : -1.0) * quarter),
                  .z = centre.z + (((eighth & 4U) != 0 ? 1.0 : -1.0) * quarter),
              },
          .size_level = particles::ToParticleSizeLevel(size_level),
          .mass = 1.0,
          .rest_volume = width * width * width / static_cast<double>(count),
      });
    }
  }
  return listed;
}

// The scene of `listed` particles, all of material 0, over `test_grid`, with `material_count` liquid materials and
// buffers built for `sizes`; null when a build fails.
std::unique_ptr<Scene> BuildSceneFromParticles(
    grid::TestGrid test_grid,
    std::span<const particles::TestParticle> listed,
    std::size_t material_count,
    const BufferSizes& sizes
) {
  const std::vector<particles::MaterialParticlesSettings> materials = BuildLiquids(material_count);
  auto built = particles::BuildTestParticles(
      materials,
      std::max<std::size_t>(listed.size(), 1),
      test_grid.grid.max_cell_blocks()
  );
  auto held = BuildHeldPressureBuffers(sizes, RunOn::kCpu);
  auto solid = BuildSolidFromFunction(test_grid.grid, ComputeDistanceToNoSolid, nullptr, nullptr);
  EXPECT_TRUE(built.has_value() && held.has_value() && solid.has_value());
  if (!built.has_value() || !held.has_value() || !solid.has_value()) {
    return nullptr;
  }
  auto owner = std::make_unique<particles::TestParticles>(std::move(*built));
  auto particles_try = particles::BuildTry(owner->particles);
  EXPECT_TRUE(particles_try.has_value());
  if (!particles_try.has_value()) {
    return nullptr;
  }
  const particles::NewParticlesArrays arrays = particles::BuildNewParticlesArrays(listed);
  const auto added =
      particles::AddParticles(*particles_try, 0, arrays.ToNewParticles(), particles::AddReason::kFromSource);
  EXPECT_TRUE(added.has_value());
  EXPECT_TRUE(particles::GroupParticlesByBlock(*particles_try, test_grid.grid).has_value());
  return std::make_unique<Scene>(Scene{
      .test_grid = std::move(test_grid),
      .owner = std::move(owner),
      .particles_try = std::move(*particles_try),
      .held = std::move(*held),
      .solid = std::move(*solid),
  });
}

// The box of `cells_per_side` cells (a multiple of 4) on each axis, of 0.05 m, with one particle at the centre of each
// cell whose centre is below `z_limit`.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: a cell count, a height in m and a material count; the names say which is which.
std::unique_ptr<Scene> BuildBoxSceneOfCells(std::int32_t cells_per_side, double z_limit, std::size_t material_count) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  auto test_grid =
      BuildBoxGrid(RunOn::kCpu, {}, kCellWidth, {.x = cells_per_side, .y = cells_per_side, .z = cells_per_side});
  EXPECT_TRUE(test_grid.has_value());
  if (!test_grid.has_value()) {
    return nullptr;
  }
  const std::vector<particles::TestParticle> listed =
      BuildParticleList(test_grid->grid.tables(RunOn::kCpu), z_limit, Layout::kOnePerCell);
  const auto blocks_per_side = static_cast<std::uint32_t>(cells_per_side / 4);
  return BuildSceneFromParticles(
      std::move(*test_grid),
      listed,
      material_count,
      BuildSizesForBlocks(blocks_per_side * blocks_per_side * blocks_per_side)
  );
}

// The box of 8 x 8 x 8 cells of 0.05 m with one particle at the centre of each cell whose centre is below `z_limit`.
std::unique_ptr<Scene> BuildBoxScene(double z_limit, std::size_t material_count) {
  return BuildBoxSceneOfCells(8, z_limit, material_count);
}

SurfaceDistanceInputs BuildInputs(const Scene& scene, std::span<const std::uint8_t> mask, double radius_in_widths) {
  return {
      .grid = &scene.test_grid.grid,
      .blocks = scene.test_grid.grid.all_blocks(),
      .particles_try = &scene.particles_try,
      .material_is_counted = mask,
      .particle_radius_in_cell_widths = radius_in_widths,
      .solids = scene.solid.coverage(),
  };
}

std::uint64_t& ToGeometryMark(Scene& scene) {
  return ToPressureArrays(*scene.held.buffers).geometry_step_try;
}

// Copies `count` values of `buffer`, so a later call can be compared with what the buffer held.
std::vector<double> CopyValues(const Buffer<double>& buffer, std::size_t count) {
  std::vector<double> values;
  values.resize(count);
  for (std::size_t index = 0; index < count; ++index) {
    values[index] = buffer.data()[index];
  }
  return values;
}

// The distance to the surface at `point` by a scan of every particle of `fields`, in m, capped at `cap`: the
// definition, written with std::sqrt and a radius from the width of each particle's own size level.
double ComputeDistanceByScan(
    const particles::ParticleFields& fields,
    const grid::GridFrame& frame,
    double radius_in_widths,
    Vec3 point,
    double cap
) {
  double distance = cap;
  for (std::size_t particle = 0; particle < fields.particle_count; ++particle) {
    const Vec3 offset = point - fields.position[particle];
    const double width = grid::ComputeCellWidth(frame, particles::ToSizeLevel(fields.size_level[particle]));
    const double length = std::sqrt((offset.x * offset.x) + (offset.y * offset.y) + (offset.z * offset.z));
    distance = std::min(distance, length - (radius_in_widths * width));
  }
  return distance;
}

// The particle arrays of material 0 over every block of `grid_of_particles`, from the open try.
particles::ParticleFields
ReadMaterialZero(const particles::ParticlesTry& particles_try, const grid::StaggeredGrid& grid_of_particles) {
  const auto fields = particles::BuildFieldsToRead(particles_try, 0, grid_of_particles.all_blocks());
  EXPECT_TRUE(fields.has_value());
  return fields.has_value() ? *fields : particles::ParticleFields{};
}

// Checks every corner place and every cell place of `distances` against the scan of the particles of `fields`, in a
// grid of one size level.
void CheckAgainstScan(
    const grid::StaggeredGrid& staggered_grid,
    const particles::ParticleFields& fields,
    const SurfaceDistances& distances,
    double radius_in_widths
) {
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  const std::uint32_t corner_count = tables.block_count * static_cast<std::uint32_t>(grid::kCornerPlacesPerBlock);
  const std::uint32_t cell_count = tables.block_count * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  const double cap = 2.0 * tables.frame.biggest_cell_width;
  for (std::uint32_t place = 0; place < corner_count; ++place) {
    const Vec3 position = grid::ComputeCornerPosition(tables, {.value = place});
    const double expected = ComputeDistanceByScan(fields, tables.frame, radius_in_widths, position, cap);
    EXPECT_NEAR(distances.at_corners->data()[place], expected, kTolerance) << "corner place " << place;
  }
  for (std::uint32_t place = 0; place < cell_count; ++place) {
    const Vec3 position = grid::ComputeCellCenter(tables, {.value = place});
    const double expected = ComputeDistanceByScan(fields, tables.frame, radius_in_widths, position, cap);
    EXPECT_NEAR(distances.at_centers->data()[place], expected, kTolerance) << "cell place " << place;
  }
}

// The corner place whose position is within 1e-12 m of `point`; kNoIndex when none.
std::uint32_t FindCornerPlaceAt(const grid::GridTables& tables, Vec3 point) {
  const std::uint32_t corner_count = tables.block_count * static_cast<std::uint32_t>(grid::kCornerPlacesPerBlock);
  for (std::uint32_t place = 0; place < corner_count; ++place) {
    const Vec3 position = grid::ComputeCornerPosition(tables, {.value = place});
    const bool is_there = std::abs(position.x - point.x) < 1e-12 && std::abs(position.y - point.y) < 1e-12
        && std::abs(position.z - point.z) < 1e-12;
    if (is_there) {
      return place;
    }
  }
  return grid::kNoIndex;
}

// The box with one particle of material 0 at `position`, of size level 0.
std::unique_ptr<Scene> BuildOneParticleScene(Vec3 position) {
  auto test_grid = BuildBoxGrid(RunOn::kCpu, {}, kCellWidth, {.x = 8, .y = 8, .z = 8});
  EXPECT_TRUE(test_grid.has_value());
  if (!test_grid.has_value()) {
    return nullptr;
  }
  const std::array<particles::TestParticle, 1> listed = {
      particles::TestParticle{
          .position = position,
          .size_level = particles::ParticleSizeLevel{0},
          .mass = 1.0,
          .rest_volume = 1e-3,
      },
  };
  return BuildSceneFromParticles(std::move(*test_grid), listed, 1, BuildSizesForBlocks(kBoxBlockCount));
}

TEST(ComputeDistanceToSurface, OneParticle_IsDistanceMinusRadius) {
  // One particle at the corner {0.2, 0.2, 0.2} m of the box, radius 0.25 widths = 0.0125 m.
  const std::unique_ptr<Scene> scene = BuildOneParticleScene({.x = 0.2, .y = 0.2, .z = 0.2});
  ASSERT_NE(scene, nullptr);
  const std::array<std::uint8_t, 1> mask = {1};
  const SurfaceDistanceInputs inputs = {
      .grid = &scene->test_grid.grid,
      .blocks = scene->test_grid.grid.all_blocks(),
      .particles_try = &scene->particles_try,
      .material_is_counted = mask,
      .particle_radius_in_cell_widths = kQuarterWidthRadius,
      .solids = scene->solid.coverage(),
  };

  const auto distances = ComputeDistanceToSurface(inputs, *scene->held.buffers);

  ASSERT_TRUE(distances.has_value());
  const grid::GridTables tables = scene->test_grid.grid.tables(RunOn::kCpu);
  // The corner 0.05 m away on x: 0.05 - 0.0125 = 0.0375 m. The particle's own corner: -0.0125 m. A corner 0.35 m away:
  // the cap, 2 widths = 0.1 m.
  const std::uint32_t near_place = FindCornerPlaceAt(tables, {.x = 0.25, .y = 0.2, .z = 0.2});
  const std::uint32_t own_place = FindCornerPlaceAt(tables, {.x = 0.2, .y = 0.2, .z = 0.2});
  const std::uint32_t far_place = FindCornerPlaceAt(tables, {.x = 0.4, .y = 0.0, .z = 0.0});
  ASSERT_NE(near_place, grid::kNoIndex);
  ASSERT_NE(own_place, grid::kNoIndex);
  ASSERT_NE(far_place, grid::kNoIndex);
  EXPECT_NEAR(distances->at_corners->data()[near_place], 0.0375, kTolerance);
  EXPECT_NEAR(distances->at_corners->data()[own_place], -0.0125, kTolerance);
  EXPECT_EQ(distances->at_corners->data()[far_place], kDistanceCap);
  EXPECT_EQ(distances->grid_version.value, scene->test_grid.grid.version().value);
  EXPECT_EQ(distances->block_count, kBoxBlockCount);
  const particles::ParticleFields fields = ReadMaterialZero(scene->particles_try, scene->test_grid.grid);
  CheckAgainstScan(scene->test_grid.grid, fields, *distances, kQuarterWidthRadius);
}

// NOLINTBEGIN(readability-function-cognitive-complexity)
// clang-tidy: each ASSERT_ and EXPECT_ macro expands to a branch, and this test checks many places in loops.
TEST(ComputeDistanceToSurface, FarFromParticles_IsCappedAtTwoWidths) {
  const std::unique_ptr<Scene> scene = BuildBoxScene(0.2, 1);  // 8 particles in each of the 256 cells below 0.2 m.
  ASSERT_NE(scene, nullptr);
  const std::array<std::uint8_t, 1> mask = {1};

  const auto distances = ComputeDistanceToSurface(BuildInputs(*scene, mask, kQuarterWidthRadius), *scene->held.buffers);

  ASSERT_TRUE(distances.has_value());
  const grid::GridTables tables = scene->test_grid.grid.tables(RunOn::kCpu);
  // The top plane z = 0.4 m is 0.2125 m above the highest particle centre: 0.2 m from its ball, above the cap.
  std::size_t top_count = 0;
  for (std::uint32_t place = 0; place < kBoxCornerPlaceCount; ++place) {
    if (std::abs(grid::ComputeCornerPosition(tables, {.value = place}).z - 0.4) < 1e-12) {
      EXPECT_EQ(distances->at_corners->data()[place], kDistanceCap) << "corner place " << place;
      ++top_count;
    }
  }
  EXPECT_EQ(top_count, 4U * 25U);  // The top lattice plane of each of the 4 blocks at the top, 25 places each.
  // A corner among the particles is inside the balls only when the radius allows: with 0.25 widths it is below the cap.
  const std::uint32_t inside_place = FindCornerPlaceAt(tables, {.x = 0.1, .y = 0.1, .z = 0.1});
  ASSERT_NE(inside_place, grid::kNoIndex);
  EXPECT_LT(distances->at_corners->data()[inside_place], kDistanceCap);
}
// NOLINTEND(readability-function-cognitive-complexity)

// NOLINTBEGIN(readability-function-cognitive-complexity)
// clang-tidy: each ASSERT_ and EXPECT_ macro expands to a branch, and this test checks many places in loops.
TEST(ComputeDistanceToSurface, UncountedMaterial_IsNotRead) {
  const std::unique_ptr<Scene> scene = BuildBoxScene(0.2, 2);  // The particles are material 0's.
  ASSERT_NE(scene, nullptr);
  const std::array<std::uint8_t, 2> only_material_one = {0, 1};
  const std::array<std::uint8_t, 2> only_material_zero = {1, 0};

  const auto without = ComputeDistanceToSurface(BuildInputs(*scene, only_material_one, 0.5), *scene->held.buffers);

  ASSERT_TRUE(without.has_value());
  const std::size_t corner_count = kBoxCornerPlaceCount;
  for (std::size_t place = 0; place < corner_count; ++place) {
    ASSERT_EQ(without->at_corners->data()[place], kDistanceCap) << "corner place " << place;
  }
  for (std::size_t place = 0; place < kBoxCellPlaceCount; ++place) {
    ASSERT_EQ(without->at_centers->data()[place], kDistanceCap) << "cell place " << place;
  }
  const auto with = ComputeDistanceToSurface(BuildInputs(*scene, only_material_zero, 0.5), *scene->held.buffers);
  ASSERT_TRUE(with.has_value());
  const grid::GridTables tables = scene->test_grid.grid.tables(RunOn::kCpu);
  const std::uint32_t inside_place = FindCornerPlaceAt(tables, {.x = 0.1, .y = 0.1, .z = 0.1});
  ASSERT_NE(inside_place, grid::kNoIndex);
  EXPECT_LT(with->at_corners->data()[inside_place], kDistanceCap);
}
// NOLINTEND(readability-function-cognitive-complexity)

// NOLINTBEGIN(readability-function-cognitive-complexity)
// clang-tidy: each ASSERT_ and EXPECT_ macro expands to a branch, and this test checks many places in loops.
TEST(ComputeDistanceToSurface, OneMaterialField_LeavesAllLiquidsFieldUntouched) {
  const std::unique_ptr<Scene> scene = BuildBoxScene(0.2, 2);
  ASSERT_NE(scene, nullptr);
  const std::array<std::uint8_t, 2> both = {1, 1};
  const std::size_t corner_count = kBoxCornerPlaceCount;
  const std::size_t cell_count = kBoxCellPlaceCount;
  const PressureArrays& arrays = ToPressureArrays(*scene->held.buffers);
  const auto all_liquids = ComputeDistanceToSurface(BuildInputs(*scene, both, 0.5), *scene->held.buffers);
  ASSERT_TRUE(all_liquids.has_value());
  EXPECT_EQ(all_liquids->at_corners, &arrays.corner_distance_to_liquid);
  EXPECT_EQ(all_liquids->at_centers, &arrays.centre_distance);
  const std::vector<double> corners_before = CopyValues(arrays.corner_distance_to_liquid, corner_count);
  const std::vector<double> centres_before = CopyValues(arrays.centre_distance, cell_count);
  // Both one-material buffers hold nothing yet: the all-liquids call wrote none of them.
  for (std::size_t place = 0; place < corner_count; ++place) {
    ASSERT_EQ(arrays.one_material_corner_distances[1].data()[place], 0.0);
  }

  // Material 1 has no particle: its own field is the cap everywhere, in the buffers numbered 1 (its rank among the
  // two).
  SurfaceDistanceInputs one_material = BuildInputs(*scene, both, 0.5);
  one_material.material_index = 1;
  const auto only_one = ComputeDistanceToSurface(one_material, *scene->held.buffers);

  ASSERT_TRUE(only_one.has_value());
  EXPECT_EQ(only_one->at_corners, &arrays.one_material_corner_distances[1]);
  EXPECT_EQ(only_one->at_centers, &arrays.one_material_centre_distances[1]);
  for (std::size_t place = 0; place < corner_count; ++place) {
    ASSERT_EQ(only_one->at_corners->data()[place], kDistanceCap) << "corner place " << place;
    ASSERT_EQ(arrays.corner_distance_to_liquid.data()[place], corners_before[place]) << "corner place " << place;
  }
  for (std::size_t place = 0; place < cell_count; ++place) {
    ASSERT_EQ(arrays.centre_distance.data()[place], centres_before[place]) << "cell place " << place;
  }
  // Material 0 holds the particles, so its field equals the all-liquids field, in the buffers numbered 0.
  one_material.material_index = 0;
  const auto first_only = ComputeDistanceToSurface(one_material, *scene->held.buffers);
  ASSERT_TRUE(first_only.has_value());
  EXPECT_EQ(first_only->at_corners, arrays.one_material_corner_distances.data());
  for (std::size_t place = 0; place < corner_count; ++place) {
    ASSERT_EQ(first_only->at_corners->data()[place], corners_before[place]) << "corner place " << place;
  }
}
// NOLINTEND(readability-function-cognitive-complexity)

TEST(ComputeDistanceToSurface, MoreMaterialFieldsThanBuffers_IsBadInput) {
  const std::unique_ptr<Scene> scene = BuildBoxScene(0.2, 3);
  ASSERT_NE(scene, nullptr);
  const std::array<std::uint8_t, 3> all_three = {1, 1, 1};
  const std::array<std::uint8_t, 3> two = {1, 1, 0};
  // The buffers hold 2 one-material fields (max_boundary_materials 2); 3 counted materials need 3.
  SurfaceDistanceInputs inputs = BuildInputs(*scene, all_three, 0.5);
  inputs.material_index = 0;

  const auto too_many = ComputeDistanceToSurface(inputs, *scene->held.buffers);

  ASSERT_FALSE(too_many.has_value());
  EXPECT_EQ(too_many.error().error, PressureError::kBadInput);
  EXPECT_EQ(too_many.error().magnitude, 3.0);
  inputs.material_is_counted = two;
  EXPECT_TRUE(ComputeDistanceToSurface(inputs, *scene->held.buffers).has_value());
  // The all-liquids field has no such limit.
  inputs.material_is_counted = all_three;
  inputs.material_index = kAllLiquidMaterials;
  EXPECT_TRUE(ComputeDistanceToSurface(inputs, *scene->held.buffers).has_value());
}

TEST(ComputeDistanceToSurface, SurfaceTensionZero_HasNoCurvaturePoints) {
  const std::unique_ptr<Scene> scene = BuildBoxSceneOfCells(4, 0.1, 1);
  ASSERT_NE(scene, nullptr);
  const std::array<std::uint8_t, 1> mask = {1};
  SurfaceDistanceInputs inputs = BuildInputs(*scene, mask, kHalfWidthRadius);

  const auto without_tension = ComputeDistanceToSurface(inputs, *scene->held.buffers);

  ASSERT_TRUE(without_tension.has_value());
  EXPECT_TRUE(without_tension->around_surface_cells.empty());
  EXPECT_FALSE(without_tension->has_curvature_points);
  EXPECT_EQ(without_tension->material_index, kAllLiquidMaterials);
  inputs.surface_tension_max = kWaterSurfaceTension;
  const auto with_tension = ComputeDistanceToSurface(inputs, *scene->held.buffers);
  ASSERT_TRUE(with_tension.has_value());
  EXPECT_TRUE(with_tension->has_curvature_points);
  inputs.material_index = 0;
  const auto one_material = ComputeDistanceToSurface(inputs, *scene->held.buffers);
  ASSERT_TRUE(one_material.has_value());
  EXPECT_EQ(one_material->material_index, 0U);
  EXPECT_TRUE(one_material->has_curvature_points);
  inputs.material_index = kAllLiquidMaterials;
  ASSERT_TRUE(ComputeDistanceToSurface(inputs, *scene->held.buffers).has_value());
  // A box of 4 x 4 x 4 cells with liquid in the 2 layers below 0.1 m, 4 x 4 each: the bottom layer touches the grid
  // edge and the top layer touches air, so all 32 cells have points. The 16 air cells of the layer above the liquid
  // each touch liquid, so they have points too: 32 + 16 = 48. The air cells of the top layer touch only air.
  EXPECT_EQ(with_tension->around_surface_cells.size(), 48U);
}

// NOLINTBEGIN(readability-function-cognitive-complexity)
// clang-tidy: each ASSERT_ and EXPECT_ macro expands to a branch, and this test checks many places in loops.
TEST(ComputeDistanceToSurface, CurvatureCells_AreAscendingWithTheirPointDistances) {
  const std::unique_ptr<Scene> scene = BuildBoxSceneOfCells(4, 0.1, 1);
  ASSERT_NE(scene, nullptr);
  const std::array<std::uint8_t, 1> mask = {1};
  SurfaceDistanceInputs inputs = BuildInputs(*scene, mask, kHalfWidthRadius);
  inputs.surface_tension_max = kWaterSurfaceTension;

  const auto distances = ComputeDistanceToSurface(inputs, *scene->held.buffers);

  ASSERT_TRUE(distances.has_value());
  const std::span<const DistancesAtCurvaturePoints> cells = distances->around_surface_cells;
  ASSERT_EQ(cells.size(), 48U);
  for (std::size_t index = 1; index < cells.size(); ++index) {
    ASSERT_LT(cells[index - 1].cell_index.value, cells[index].cell_index.value);
  }
  const grid::GridTables tables = scene->test_grid.grid.tables(RunOn::kCpu);
  // The 16 cells of the layer just above the liquid (centre height 0.1 m + half a width) are air cells with points.
  const auto is_above_liquid = [&tables](const DistancesAtCurvaturePoints& record) {
    return grid::ComputeCellCenter(tables, record.cell_index).z > 0.1;
  };
  EXPECT_EQ(std::ranges::count_if(cells, is_above_liquid), 16);
  const particles::ParticleFields fields = ReadMaterialZero(scene->particles_try, scene->test_grid.grid);
  const std::array<particles::ParticleFields, 1> field_list = {fields};
  const std::vector<CellLiquidMoments> moments = BuildMomentsByScan(field_list, mask, tables);
  const double smoothing_radius = kSmoothingRadiusInWidths * kCellWidth;
  for (const std::size_t index : {std::size_t{0}, std::size_t{23}, std::size_t{47}}) {
    const Vec3 centre = grid::ComputeCellCenter(tables, cells[index].cell_index);
    EXPECT_NEAR(
        cells[index].centre_distance,
        ComputeSmoothedDistanceByScan(moments, tables, centre, smoothing_radius),
        kTolerance
    ) << "record "
      << index << " centre";
    for (int point = 0; point < kCurvaturePointCount; ++point) {
      const grid::CellCoord offset = ToCurvaturePointOffset(point);
      const Vec3 position = {
          .x = centre.x + (offset.x * kCellWidth),
          .y = centre.y + (offset.y * kCellWidth),
          .z = centre.z + (offset.z * kCellWidth),
      };
      EXPECT_NEAR(
          cells[index].distance[point],
          ComputeSmoothedDistanceByScan(moments, tables, position, smoothing_radius),
          kTolerance
      ) << "record "
        << index << " point " << point;
    }
  }
}
// NOLINTEND(readability-function-cognitive-complexity)

TEST(ComputeDistanceToSurface, RadiusInWidthsNotPositive_IsBadInput) {
  const std::unique_ptr<Scene> scene = BuildBoxScene(0.2, 1);
  ASSERT_NE(scene, nullptr);
  const std::array<std::uint8_t, 1> mask = {1};
  for (const double radius_in_widths :
       {0.0, -0.5, std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
    const auto distances = ComputeDistanceToSurface(BuildInputs(*scene, mask, radius_in_widths), *scene->held.buffers);

    ASSERT_FALSE(distances.has_value()) << radius_in_widths;
    EXPECT_EQ(distances.error().error, PressureError::kBadInput) << radius_in_widths;
  }
}

TEST(ComputeDistanceToSurface, SurfaceTensionNegativeOrNotFinite_IsBadInput) {
  const std::unique_ptr<Scene> scene = BuildBoxScene(0.2, 1);
  ASSERT_NE(scene, nullptr);
  const std::array<std::uint8_t, 1> mask = {1};
  for (const double surface_tension : {-0.1, std::numeric_limits<double>::quiet_NaN()}) {
    SurfaceDistanceInputs inputs = BuildInputs(*scene, mask, 0.5);
    inputs.surface_tension_max = surface_tension;

    const auto distances = ComputeDistanceToSurface(inputs, *scene->held.buffers);

    ASSERT_FALSE(distances.has_value());
    EXPECT_EQ(distances.error().error, PressureError::kBadInput);
  }
}

TEST(ComputeDistanceToSurface, ParticleMovedAfterGrouping_IsParticlesNotGrouped) {
  const std::unique_ptr<Scene> scene = BuildBoxScene(0.2, 1);
  ASSERT_NE(scene, nullptr);
  const std::array<std::uint8_t, 1> mask = {1};
  const auto fields = particles::BuildFieldsToChange(
      scene->particles_try,
      0,
      scene->test_grid.grid.all_blocks(),
      particles::ToFieldList({particles::Field::kPosition})
  );
  ASSERT_TRUE(fields.has_value());
  for (std::size_t particle = 0; particle < fields->particle_count; ++particle) {
    Vec3 position = fields->position.read[particle];
    position.x += particle == 0 ? 1e-3 : 0.0;
    fields->position.write[particle] = position;
  }
  ToGeometryMark(*scene) = kMarkBefore;

  const auto distances = ComputeDistanceToSurface(BuildInputs(*scene, mask, 0.5), *scene->held.buffers);

  ASSERT_FALSE(distances.has_value());
  EXPECT_EQ(distances.error().error, PressureError::kParticlesNotGrouped);
  // A check that fails changes nothing, the geometry mark included.
  EXPECT_EQ(ToGeometryMark(*scene), kMarkBefore);
}

TEST(ComputeDistanceToSurface, ChecksThatFail_LeaveTheGeometryMark) {
  const std::unique_ptr<Scene> scene = BuildBoxScene(0.2, 2);
  ASSERT_NE(scene, nullptr);
  const std::array<std::uint8_t, 2> both = {1, 1};
  const std::array<std::uint8_t, 2> none = {0, 0};
  const std::array<std::uint8_t, 1> wrong_length = {1};
  const std::array<std::uint8_t, 2> not_a_flag = {1, 2};
  ToGeometryMark(*scene) = kMarkBefore;
  SurfaceDistanceInputs inputs = BuildInputs(*scene, wrong_length, 0.5);

  // The mask's length is the material count.
  auto failed = ComputeDistanceToSurface(inputs, *scene->held.buffers);
  ASSERT_FALSE(failed.has_value());
  EXPECT_EQ(failed.error().error, PressureError::kBadInput);
  EXPECT_EQ(failed.error().magnitude, 1.0);
  // Each entry is 0 or 1: entry 1 is 2.
  inputs.material_is_counted = not_a_flag;
  failed = ComputeDistanceToSurface(inputs, *scene->held.buffers);
  ASSERT_FALSE(failed.has_value());
  EXPECT_EQ(failed.error().error, PressureError::kBadInput);
  EXPECT_EQ(failed.error().magnitude, 1.0);
  // A material index below the material count that is counted.
  inputs.material_is_counted = both;
  inputs.material_index = 2;
  failed = ComputeDistanceToSurface(inputs, *scene->held.buffers);
  ASSERT_FALSE(failed.has_value());
  EXPECT_EQ(failed.error().error, PressureError::kBadInput);
  // A one-material field of an all-zero mask has no material.
  inputs.material_is_counted = none;
  inputs.material_index = 0;
  failed = ComputeDistanceToSurface(inputs, *scene->held.buffers);
  ASSERT_FALSE(failed.has_value());
  EXPECT_EQ(failed.error().error, PressureError::kBadInput);
  // A range that ends after the last block, and an empty one.
  inputs.material_is_counted = both;
  inputs.material_index = kAllLiquidMaterials;
  inputs.blocks = {.first_block = 7, .block_count = 2};
  failed = ComputeDistanceToSurface(inputs, *scene->held.buffers);
  ASSERT_FALSE(failed.has_value());
  EXPECT_EQ(failed.error().error, PressureError::kBadInput);
  EXPECT_EQ(failed.error().magnitude, 9.0);
  inputs.blocks = {.first_block = 0, .block_count = 0};
  failed = ComputeDistanceToSurface(inputs, *scene->held.buffers);
  ASSERT_FALSE(failed.has_value());
  EXPECT_EQ(failed.error().error, PressureError::kBadInput);
  EXPECT_EQ(ToGeometryMark(*scene), kMarkBefore);
}

TEST(ComputeDistanceToSurface, BuffersBuiltForFewerBlocks_IsWrongGridVersion) {
  auto test_grid = BuildBoxGrid(RunOn::kCpu, {}, kCellWidth, {.x = 8, .y = 8, .z = 8});
  ASSERT_TRUE(test_grid.has_value());
  // Buffers for 4 blocks, a grid of 8.
  const std::vector<particles::TestParticle> listed =
      BuildParticleList(test_grid->grid.tables(RunOn::kCpu), 0.2, Layout::kOnePerCell);
  const std::unique_ptr<Scene> scene =
      BuildSceneFromParticles(std::move(*test_grid), listed, 1, BuildSizesForBlocks(4));
  ASSERT_NE(scene, nullptr);
  const std::array<std::uint8_t, 1> mask = {1};

  const auto distances = ComputeDistanceToSurface(BuildInputs(*scene, mask, 0.5), *scene->held.buffers);

  ASSERT_FALSE(distances.has_value());
  EXPECT_EQ(distances.error().error, PressureError::kWrongGridVersion);
  EXPECT_EQ(distances.error().magnitude, 8.0);
}

// With a surface tension the call reads the solid distance, so CheckSolids rejects an input that cannot be read: a
// missing one (kBadInput, magnitude the surface tension), one of another grid (kWrongGridVersion, magnitude the grid's
// block count) and one on another processor (kRunOnCallFailed). Without a surface tension and with nothing given,
// nothing is read, so the same inputs pass. The third failure cannot be built on a CPU-only build, which has no GPU
// array to put beside a grid on the CPU (nor on a build without a usable GPU: the scene of a GPU fails to build with
// kRunOnCallFailed, see liquid_surface.distance.no_gpu.test.cc); its code is the comparison of two run_on values, and
// the one-processor check it reuses is tested with the processors named (CheckCallIsOnOneProcessor).
TEST(ComputeDistanceToSurface, SurfaceTensionWithoutSolidDistance_IsBadInput) {
  const std::unique_ptr<Scene> scene = BuildBoxScene(0.2, 1);
  ASSERT_NE(scene, nullptr);
  const std::array<std::uint8_t, 1> mask = {1};
  SurfaceDistanceInputs inputs = BuildInputs(*scene, mask, 0.5);
  inputs.surface_tension_max = kWaterSurfaceTension;
  inputs.solids = {};

  const auto without_solid = ComputeDistanceToSurface(inputs, *scene->held.buffers);

  ASSERT_FALSE(without_solid.has_value());
  EXPECT_EQ(without_solid.error().error, PressureError::kBadInput);
  EXPECT_EQ(without_solid.error().magnitude, kWaterSurfaceTension);
  // No surface tension and nothing given, so nothing is read: a missing one is no failure.
  inputs.surface_tension_max = 0.0;
  EXPECT_TRUE(ComputeDistanceToSurface(inputs, *scene->held.buffers).has_value());
}

TEST(ComputeDistanceToSurface, SolidDistanceOfAnotherGrid_IsWrongGridVersionWithAndWithoutSurfaceTension) {
  const std::unique_ptr<Scene> scene = BuildBoxScene(0.2, 1);
  ASSERT_NE(scene, nullptr);
  // The solid of a grid of one block, for a scene of 8 blocks.
  auto other_grid = BuildBoxGrid(RunOn::kCpu, {}, kCellWidth, {.x = 4, .y = 4, .z = 4});
  ASSERT_TRUE(other_grid.has_value());
  auto other_solid = BuildSolidFromFunction(other_grid->grid, ComputeDistanceToNoSolid, nullptr, nullptr);
  ASSERT_TRUE(other_solid.has_value());
  const std::array<std::uint8_t, 1> mask = {1};
  SurfaceDistanceInputs inputs = BuildInputs(*scene, mask, 0.5);
  inputs.surface_tension_max = kWaterSurfaceTension;
  inputs.solids = other_solid->coverage();

  const auto distances = ComputeDistanceToSurface(inputs, *scene->held.buffers);

  ASSERT_FALSE(distances.has_value());
  EXPECT_EQ(distances.error().error, PressureError::kWrongGridVersion);
  EXPECT_EQ(distances.error().magnitude, static_cast<double>(kBoxBlockCount));
  // No surface tension: a given solid is read all the same, so it is checked all the same.
  inputs.surface_tension_max = 0.0;
  const auto distances_without_tension = ComputeDistanceToSurface(inputs, *scene->held.buffers);
  ASSERT_FALSE(distances_without_tension.has_value());
  EXPECT_EQ(distances_without_tension.error().error, PressureError::kWrongGridVersion);
  // No surface tension and no solid: nothing to read, nothing to check.
  inputs.solids = {};
  EXPECT_TRUE(ComputeDistanceToSurface(inputs, *scene->held.buffers).has_value());
}

TEST(CheckCallIsOnOneProcessor, Mixed_IsRunOnCallFailed) {
  EXPECT_TRUE(CheckCallIsOnOneProcessor(RunOn::kCpu, RunOn::kCpu, RunOn::kCpu).has_value());
  const std::array<std::expected<void, PressureFailure>, 6> failures = {
      CheckCallIsOnOneProcessor(RunOn::kGpu, RunOn::kCpu, RunOn::kCpu),
      CheckCallIsOnOneProcessor(RunOn::kCpu, RunOn::kGpu, RunOn::kCpu),
      CheckCallIsOnOneProcessor(RunOn::kCpu, RunOn::kCpu, RunOn::kGpu),
      CheckCallIsOnOneProcessor(RunOn::kGpu, RunOn::kGpu, RunOn::kCpu),
      CheckCallIsOnOneProcessor(RunOn::kGpu, RunOn::kCpu, RunOn::kGpu),
      CheckCallIsOnOneProcessor(RunOn::kCpu, RunOn::kGpu, RunOn::kGpu),
  };
  for (const std::expected<void, PressureFailure>& failure : failures) {
    ASSERT_FALSE(failure.has_value());
    EXPECT_EQ(failure.error().error, PressureError::kRunOnCallFailed);
  }
}

// NOLINTBEGIN(readability-function-cognitive-complexity)
// clang-tidy: each ASSERT_ and EXPECT_ macro expands to a branch, and this test checks many places in loops.
TEST(ComputeDistanceToSurface, AllZeroMask_IsNoLiquid) {
  const std::unique_ptr<Scene> scene = BuildBoxScene(0.2, 2);
  ASSERT_NE(scene, nullptr);
  const std::array<std::uint8_t, 2> none = {0, 0};
  SurfaceDistanceInputs inputs = BuildInputs(*scene, none, 0.5);
  inputs.surface_tension_max = kWaterSurfaceTension;

  const auto distances = ComputeDistanceToSurface(inputs, *scene->held.buffers);

  ASSERT_TRUE(distances.has_value());
  for (std::size_t place = 0; place < kBoxCornerPlaceCount; ++place) {
    ASSERT_EQ(distances->at_corners->data()[place], kDistanceCap);
  }
  for (std::size_t place = 0; place < kBoxCellPlaceCount; ++place) {
    ASSERT_EQ(distances->at_centers->data()[place], kDistanceCap);
  }
  EXPECT_TRUE(distances->around_surface_cells.empty());
}
// NOLINTEND(readability-function-cognitive-complexity)

// NOLINTBEGIN(readability-function-cognitive-complexity)
// clang-tidy: each ASSERT_ and EXPECT_ macro expands to a branch, and this test checks many places in loops.
TEST(ComputeDistanceToSurface, RangeOfOneBlock_FillsEveryCornerAndTheCentresOfThatBlock) {
  const std::unique_ptr<Scene> scene = BuildOneParticleScene({.x = 0.2, .y = 0.2, .z = 0.2});
  ASSERT_NE(scene, nullptr);
  const std::array<std::uint8_t, 1> mask = {1};
  const SurfaceDistanceInputs inputs = {
      .grid = &scene->test_grid.grid,
      .blocks = {.first_block = 3, .block_count = 1},
      .particles_try = &scene->particles_try,
      .material_is_counted = mask,
      .particle_radius_in_cell_widths = kQuarterWidthRadius,
      .solids = scene->solid.coverage(),
  };

  const auto distances = ComputeDistanceToSurface(inputs, *scene->held.buffers);

  ASSERT_TRUE(distances.has_value());
  const grid::GridTables tables = scene->test_grid.grid.tables(RunOn::kCpu);
  const particles::ParticleFields fields = ReadMaterialZero(scene->particles_try, scene->test_grid.grid);
  // Every lattice place of the grid is a function of position, so every one of the 8 blocks is written.
  for (std::uint32_t place = 0; place < kBoxCornerPlaceCount; ++place) {
    const Vec3 position = grid::ComputeCornerPosition(tables, {.value = place});
    const double expected = ComputeDistanceByScan(fields, tables.frame, kQuarterWidthRadius, position, kDistanceCap);
    EXPECT_NEAR(distances->at_corners->data()[place], expected, kTolerance) << "corner place " << place;
  }
  // The centres are written for the places of block 3 only.
  for (std::uint32_t place = 0; place < kBoxCellPlaceCount; ++place) {
    const bool is_in_range = place / 64U == 3;
    if (is_in_range) {
      const Vec3 position = grid::ComputeCellCenter(tables, {.value = place});
      const double expected = ComputeDistanceByScan(fields, tables.frame, kQuarterWidthRadius, position, kDistanceCap);
      EXPECT_NEAR(distances->at_centers->data()[place], expected, kTolerance) << "cell place " << place;
    } else {
      EXPECT_EQ(distances->at_centers->data()[place], 0.0) << "cell place " << place;
    }
  }
}
// NOLINTEND(readability-function-cognitive-complexity)

TEST(ComputeDistanceToSurface, RadiusOverflow_IsNotFinite) {
  // Cells of 2 m: a radius of 1e308 widths is 2e308 m, which is infinity.
  auto test_grid = BuildBoxGrid(RunOn::kCpu, {}, 2.0, {.x = 4, .y = 4, .z = 4});
  ASSERT_TRUE(test_grid.has_value());
  const std::vector<particles::TestParticle> listed =
      BuildParticleList(test_grid->grid.tables(RunOn::kCpu), 100.0, Layout::kOnePerCell);
  const std::unique_ptr<Scene> scene =
      BuildSceneFromParticles(std::move(*test_grid), listed, 1, BuildSizesForBlocks(1));
  ASSERT_NE(scene, nullptr);
  const std::array<std::uint8_t, 1> mask = {1};
  ToGeometryMark(*scene) = kMarkBefore;

  const auto distances = ComputeDistanceToSurface(BuildInputs(*scene, mask, 1e308), *scene->held.buffers);

  ASSERT_FALSE(distances.has_value());
  EXPECT_EQ(distances.error().error, PressureError::kNotFinite);
  EXPECT_EQ(distances.error().magnitude, 0.0);  // Corner place 0.
  // The failure came after the first write: the geometry mark is 0 now.
  EXPECT_EQ(ToGeometryMark(*scene), 0U);
}

TEST(ComputeDistanceToSurface, RadiusWiderThanTheGrid_WalksEveryBlockOfSizeLevelZero) {
  // A radius of 100 widths is 5 m on the box of 0.4 m: the ball of reach 5.1 m touches far more block positions than
  // the grid has blocks, so every block of size level 0 is walked instead. One particle at {0.2, 0.2, 0.2} m.
  const std::unique_ptr<Scene> scene = BuildOneParticleScene({.x = 0.2, .y = 0.2, .z = 0.2});
  ASSERT_NE(scene, nullptr);
  const std::array<std::uint8_t, 1> mask = {1};
  constexpr double kWideRadiusInWidths = 100.0;

  const auto distances = ComputeDistanceToSurface(BuildInputs(*scene, mask, kWideRadiusInWidths), *scene->held.buffers);

  ASSERT_TRUE(distances.has_value());
  const grid::GridTables tables = scene->test_grid.grid.tables(RunOn::kCpu);
  // The particle's own corner is 5 m inside the ball, the corner 0.05 m away on x is 4.95 m inside, and the corner
  // {0.4, 0, 0} is sqrt(0.12) m from the centre, 0.3464101615 m.
  const std::uint32_t own_place = FindCornerPlaceAt(tables, {.x = 0.2, .y = 0.2, .z = 0.2});
  const std::uint32_t near_place = FindCornerPlaceAt(tables, {.x = 0.25, .y = 0.2, .z = 0.2});
  const std::uint32_t far_place = FindCornerPlaceAt(tables, {.x = 0.4, .y = 0.0, .z = 0.0});
  ASSERT_NE(own_place, grid::kNoIndex);
  ASSERT_NE(near_place, grid::kNoIndex);
  ASSERT_NE(far_place, grid::kNoIndex);
  EXPECT_NEAR(distances->at_corners->data()[own_place], -5.0, kTolerance);
  EXPECT_NEAR(distances->at_corners->data()[near_place], -4.95, kTolerance);
  EXPECT_NEAR(distances->at_corners->data()[far_place], std::sqrt(0.12) - 5.0, kTolerance);
  const particles::ParticleFields fields = ReadMaterialZero(scene->particles_try, scene->test_grid.grid);
  CheckAgainstScan(scene->test_grid.grid, fields, *distances, kWideRadiusInWidths);
}

TEST(ComputeDistanceToSurface, ReadParticleSizeLevelPastTheLimit_IsBadInputBeforeAnyPass) {
  // Size level 16 is not below grid::kMaxSizeLevels. The particle lies far from the corner of place 0, so a pruned
  // walk would never read it: the call must fail by the size level alone, and change nothing.
  const std::unique_ptr<Scene> scene = BuildOneParticleScene({.x = 0.35, .y = 0.35, .z = 0.35});
  ASSERT_NE(scene, nullptr);
  const particles::ParticleFields fields = ReadMaterialZero(scene->particles_try, scene->test_grid.grid);
  ASSERT_EQ(fields.particle_count, 1U);
  // The array is the try's own memory, which the read form only promises not to change.
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast): the test makes the input a call cannot be given otherwise.
  *const_cast<particles::ParticleSizeLevel*>(fields.size_level) = static_cast<particles::ParticleSizeLevel>(16);
  const std::array<std::uint8_t, 1> mask = {1};
  ToGeometryMark(*scene) = kMarkBefore;

  const auto distances = ComputeDistanceToSurface(BuildInputs(*scene, mask, 0.5), *scene->held.buffers);

  ASSERT_FALSE(distances.has_value());
  EXPECT_EQ(distances.error().error, PressureError::kBadInput);
  EXPECT_EQ(distances.error().magnitude, 16.0);
  EXPECT_EQ(ToGeometryMark(*scene), kMarkBefore);
}

TEST(DistanceToSurfaceSteps, RootBlockSpan_HoldsTheBlockCoordinatesOfAnId) {
  // Blocks of 0.2 m from the origin 0: the ball of reach 0.15 m around 0.3 m spans 0.15..0.45 m, blocks 0 to 2.
  const RootBlockSpan inside = ComputeRootBlockSpan(0.0, 0.2, 0.3, 0.15);
  EXPECT_EQ(inside.first_block_coord, 0);
  EXPECT_EQ(inside.last_block_coord, 2);
  // A reach beyond the coordinate range is held to -2^16..2^16 - 1, the block coordinates an id keeps, and the block
  // at -2^16 is one of them.
  const RootBlockSpan wide = ComputeRootBlockSpan(0.0, 0.2, 0.0, 1e30);
  EXPECT_EQ(wide.first_block_coord, -65536);
  EXPECT_EQ(wide.last_block_coord, 65535);
  const grid::CellId lowest_root = {
      .value =
          grid::ComputePackedId(grid::kIdCellMark, grid::SizeLevel{0}, {.x = wide.first_block_coord, .y = 0, .z = 0}),
  };
  EXPECT_EQ(grid::ToCellCoord(lowest_root).x, -65536);
}

TEST(DistanceToSurfaceSteps, RootBlockSpan_BallBeyondOneEnd_HoldsBothEndsToTheRange) {
  // A ball wholly above the range gives the last block coordinate twice, one wholly below the first twice; neither end
  // is left outside the range of an integer.
  const RootBlockSpan above = ComputeRootBlockSpan(0.0, 0.2, 1e30, 1.0);
  EXPECT_EQ(above.first_block_coord, 65535);
  EXPECT_EQ(above.last_block_coord, 65535);
  const RootBlockSpan below = ComputeRootBlockSpan(0.0, 0.2, -1e30, 1.0);
  EXPECT_EQ(below.first_block_coord, -65536);
  EXPECT_EQ(below.last_block_coord, -65536);
}

TEST(DistanceToSurfaceSteps, LargestParticleRadius_IsTheRadiusOfSizeLevelZeroOrZeroWithNoParticle) {
  const auto test_grid = BuildBoxGrid(RunOn::kCpu, {}, kCellWidth, {.x = 8, .y = 8, .z = 8});
  ASSERT_TRUE(test_grid.has_value());
  const grid::GridFrame& frame = test_grid->grid.tables(RunOn::kCpu).frame;

  EXPECT_EQ(ComputeLargestParticleRadius(kHalfWidthRadius, frame, 3), kHalfWidthRadius * kCellWidth);
  EXPECT_EQ(ComputeLargestParticleRadius(kQuarterWidthRadius, frame, 1), kQuarterWidthRadius * kCellWidth);
  EXPECT_EQ(ComputeLargestParticleRadius(kHalfWidthRadius, frame, 0), 0.0);
}

TEST(DistanceToSurfaceSteps, ItemFailureOfACornerPlace_PutsItInTheMagnitude) {
  const PressureFailure corner = ToDistanceItemFailure(PressureError::kNotFinite, kPassCorners, 126);
  EXPECT_EQ(corner.error, PressureError::kNotFinite);
  EXPECT_EQ(corner.magnitude, 126.0);
  EXPECT_EQ(corner.cell_index.value, grid::kNoIndex);
}

TEST(DistanceToSurfaceSteps, ItemFailureOfACellPlace_PutsItInTheCell) {
  const PressureFailure centre = ToDistanceItemFailure(PressureError::kNotFinite, kPassCentres, 70);
  EXPECT_EQ(centre.cell_index.value, 70U);
  EXPECT_EQ(centre.magnitude, 0.0);
  const PressureFailure point = ToDistanceItemFailure(PressureError::kInternalFault, kPassCurvaturePoints, 71);
  EXPECT_EQ(point.error, PressureError::kInternalFault);
  EXPECT_EQ(point.cell_index.value, 71U);
}

TEST(DistanceToSurfaceSteps, ParticleSizeLevelKey_OrdersByMaterialThenParticle) {
  EXPECT_LT(ComputeParticleSizeLevelKey(0, 5), ComputeParticleSizeLevelKey(0, 6));
  EXPECT_LT(ComputeParticleSizeLevelKey(0, 4000000000ULL), ComputeParticleSizeLevelKey(1, 0));
  EXPECT_EQ(ComputeParticleSizeLevelKey(0, 0xFFFFFFFFULL), kInternalFaultFailureKey);
  EXPECT_NE(ComputeParticleSizeLevelKey(0, 0), ComputeDistanceFailureKey(kPassCorners, 0, 0));
}

TEST(ComputeDistanceToSurface, GeometryMark_IsZeroAfterTheAllLiquidsFieldAndOneMaterialCurvatureCells) {
  const std::unique_ptr<Scene> scene = BuildBoxScene(0.2, 2);
  ASSERT_NE(scene, nullptr);
  const std::array<std::uint8_t, 2> both = {1, 1};
  SurfaceDistanceInputs inputs = BuildInputs(*scene, both, 0.5);
  inputs.material_index = 1;
  ToGeometryMark(*scene) = kMarkBefore;

  // One material, no surface tension: only its own field is written, the geometry mark is as it was.
  ASSERT_TRUE(ComputeDistanceToSurface(inputs, *scene->held.buffers).has_value());
  EXPECT_EQ(ToGeometryMark(*scene), kMarkBefore);
  // One material with surface tension also writes the curvature cells of the geometry arrays.
  inputs.surface_tension_max = kWaterSurfaceTension;
  ASSERT_TRUE(ComputeDistanceToSurface(inputs, *scene->held.buffers).has_value());
  EXPECT_EQ(ToGeometryMark(*scene), 0U);
  // The all-liquids field.
  ToGeometryMark(*scene) = kMarkBefore;
  inputs.material_index = kAllLiquidMaterials;
  inputs.surface_tension_max = 0;
  ASSERT_TRUE(ComputeDistanceToSurface(inputs, *scene->held.buffers).has_value());
  EXPECT_EQ(ToGeometryMark(*scene), 0U);
}

// Copies the records of `distances`, so a later call can be compared with what they held.
std::vector<DistancesAtCurvaturePoints> CopyRecords(const SurfaceDistances& distances) {
  std::vector<DistancesAtCurvaturePoints> copied;
  for (const DistancesAtCurvaturePoints& record : distances.around_surface_cells) {
    copied.push_back(record);
  }
  return copied;
}

// Checks that the records of `distances` still hold the cell and the 18 distances of each record of `expected`, to the
// bit.
::testing::AssertionResult
CheckRecordsHeld(const SurfaceDistances& distances, const std::vector<DistancesAtCurvaturePoints>& expected) {
  if (distances.around_surface_cells.size() != expected.size()) {
    return ::testing::AssertionFailure() << "record count " << distances.around_surface_cells.size() << " is not "
                                         << expected.size();
  }
  for (std::size_t record = 0; record < expected.size(); ++record) {
    const DistancesAtCurvaturePoints& held = distances.around_surface_cells[record];
    if (held.cell_index.value != expected[record].cell_index.value) {
      return ::testing::AssertionFailure() << "record " << record << " is of another cell";
    }
    if (held.centre_distance != expected[record].centre_distance) {
      return ::testing::AssertionFailure() << "record " << record << " centre changed";
    }
    for (int point = 0; point < kCurvaturePointCount; ++point) {
      if (held.distance[point] != expected[record].distance[point]) {
        return ::testing::AssertionFailure() << "record " << record << " point " << point << " changed";
      }
    }
  }
  return ::testing::AssertionSuccess();
}

// Adds to material 1 one particle at the centre of each cell whose centre is above `z_floor` (m), then groups the
// particles by block again. False when a step fails.
bool ApplyParticlesOfMaterialOneAbove(Scene& scene, double z_floor) {
  const grid::GridTables tables = scene.test_grid.grid.tables(RunOn::kCpu);
  const std::vector<particles::TestParticle> every_cell =
      BuildParticleList(tables, std::numeric_limits<double>::max(), Layout::kOnePerCell);
  std::vector<particles::TestParticle> listed;
  for (const particles::TestParticle& candidate : every_cell) {
    if (candidate.position.z > z_floor) {
      listed.push_back(candidate);
    }
  }
  const particles::NewParticlesArrays arrays = particles::BuildNewParticlesArrays(listed);
  const auto added =
      particles::AddParticles(scene.particles_try, 1, arrays.ToNewParticles(), particles::AddReason::kFromSource);
  return added.has_value() && particles::GroupParticlesByBlock(scene.particles_try, scene.test_grid.grid).has_value();
}

// NOLINTBEGIN(readability-function-cognitive-complexity)
// clang-tidy: each ASSERT_ and EXPECT_ macro expands to a branch.
TEST(ComputeDistanceToSurface, CurvatureRecordsOfEachField_SurviveTheCallsOfTheOthers) {
  const std::unique_ptr<Scene> scene = BuildBoxSceneOfCells(4, 0.1, 2);
  ASSERT_NE(scene, nullptr);
  // Material 1 holds the top layer of cells, so both materials write records.
  ASSERT_TRUE(ApplyParticlesOfMaterialOneAbove(*scene, 0.15));
  const std::array<std::uint8_t, 2> both = {1, 1};
  const PressureArrays& arrays = ToPressureArrays(*scene->held.buffers);
  SurfaceDistanceInputs inputs = BuildInputs(*scene, both, 0.5);
  inputs.surface_tension_max = kWaterSurfaceTension;

  // The all-liquids field, then material 0 (the two lower layers), then material 1 (the top layer).
  const auto all_liquids = ComputeDistanceToSurface(inputs, *scene->held.buffers);
  ASSERT_TRUE(all_liquids.has_value());
  const std::vector<DistancesAtCurvaturePoints> all_liquids_records = CopyRecords(*all_liquids);
  inputs.material_index = 0;
  const auto first_material = ComputeDistanceToSurface(inputs, *scene->held.buffers);
  ASSERT_TRUE(first_material.has_value());
  const std::vector<DistancesAtCurvaturePoints> first_material_records = CopyRecords(*first_material);
  inputs.material_index = 1;
  const auto second_material = ComputeDistanceToSurface(inputs, *scene->held.buffers);
  ASSERT_TRUE(second_material.has_value());
  const std::vector<DistancesAtCurvaturePoints> second_material_records = CopyRecords(*second_material);

  // Each field's records are in its own buffer, and the scene writes records that differ between the two fields.
  ASSERT_FALSE(all_liquids_records.empty());
  ASSERT_FALSE(first_material_records.empty());
  EXPECT_EQ(all_liquids->around_surface_cells.data(), arrays.curvature_point_distances.data());
  EXPECT_EQ(first_material->around_surface_cells.data(), arrays.one_material_curvature_point_distances[0].data());
  ASSERT_FALSE(second_material_records.empty());
  EXPECT_EQ(second_material->around_surface_cells.data(), arrays.one_material_curvature_point_distances[1].data());
  EXPECT_FALSE(CheckRecordsHeld(*all_liquids, first_material_records));
  EXPECT_FALSE(CheckRecordsHeld(*first_material, second_material_records));
  // The earlier calls' records are what they were when each call returned.
  EXPECT_TRUE(CheckRecordsHeld(*all_liquids, all_liquids_records));
  EXPECT_TRUE(CheckRecordsHeld(*first_material, first_material_records));
  EXPECT_TRUE(CheckRecordsHeld(*second_material, second_material_records));
}
// NOLINTEND(readability-function-cognitive-complexity)

// The order the callers keep: all liquids, then each material, then FindLiquidSurface, then FindMaterialBoundaries.
// A material call after FindLiquidSurface zeroes the geometry mark, so FindMaterialBoundaries fails. The particle
// scenes (tests/pressure/pressure_scenes_gas_and_two_liquids.test.cc, FromParticles) run the whole order on two
// liquids and check the boundaries it finds.
TEST(ComputeDistanceToSurface, MaterialCallAfterFindLiquidSurface_SpoilsGeometryForFindMaterialBoundaries) {
  const std::unique_ptr<Scene> scene = BuildBoxSceneOfCells(4, 0.1, 2);
  ASSERT_NE(scene, nullptr);
  const std::array<std::uint8_t, 2> both = {1, 1};
  auto solids = BuildSolidFromFunction(scene->test_grid.grid, ComputeDistanceToNoSolid, nullptr, nullptr);
  ASSERT_TRUE(solids.has_value());
  SurfaceDistanceInputs inputs = BuildInputs(*scene, both, 0.5);
  inputs.surface_tension_max = kWaterSurfaceTension;
  const auto all_liquids = ComputeDistanceToSurface(inputs, *scene->held.buffers);
  ASSERT_TRUE(all_liquids.has_value());
  inputs.material_index = 0;
  const auto low_material = ComputeDistanceToSurface(inputs, *scene->held.buffers);
  ASSERT_TRUE(low_material.has_value());
  inputs.material_index = 1;
  const auto high_material = ComputeDistanceToSurface(inputs, *scene->held.buffers);
  ASSERT_TRUE(high_material.has_value());
  const LiquidSurfaceInputs surface_inputs = {
      .grid = &scene->test_grid.grid,
      .blocks = scene->test_grid.grid.all_blocks(),
      .distance_to_surface = *all_liquids,
      .solids = solids->coverage(),
      .step_start_time = 0.0,
      .step_duration = 0.01,
      .step_try = 3,
  };
  const std::expected<GeometrySnapshot, PressureFailure> geometry =
      FindLiquidSurface(surface_inputs, *scene->held.buffers);
  ASSERT_TRUE(geometry.has_value());
  const MaterialBoundaryInputs boundary_inputs = {
      .grid = &scene->test_grid.grid,
      .blocks = scene->test_grid.grid.all_blocks(),
      .geometry = *geometry,
      .low_material = *low_material,
      .high_material = *high_material,
      .surface_tension = 0.0,
  };

  // The stated order passes.
  const auto in_order = FindMaterialBoundaries(boundary_inputs, *scene->held.buffers);
  EXPECT_TRUE(in_order.has_value());

  // A material call with curvature after FindLiquidSurface sets the mark to 0, though the geometry itself is intact.
  inputs.material_index = 0;
  ASSERT_TRUE(ComputeDistanceToSurface(inputs, *scene->held.buffers).has_value());
  const auto spoiled = FindMaterialBoundaries(boundary_inputs, *scene->held.buffers);
  ASSERT_FALSE(spoiled.has_value());
  EXPECT_EQ(spoiled.error().error, PressureError::kWrongStageOrder);
}

// NOLINTBEGIN(readability-function-cognitive-complexity)
// clang-tidy: each ASSERT_ and EXPECT_ macro expands to a branch, and this test checks many places in loops.
TEST(ComputeDistanceToSurface, ParticlesSizedToTheirCell_NoAirInsideCoarseCells) {
  // 3 x 3 x 3 coarse cells of 0.1 m, the centre one split into 8 cells of 0.05 m; 8 particles in each cell, of its
  // size.
  const contact::DomainBox split_box = {
      .low_corner = {.x = 0.1, .y = 0.1, .z = 0.1},
      .high_corner = {.x = 0.2, .y = 0.2, .z = 0.2},
  };
  auto test_grid = BuildTwoLevelGrid(RunOn::kCpu, {}, 0.05, {.x = 3, .y = 3, .z = 3}, split_box);
  ASSERT_TRUE(test_grid.has_value());
  const std::uint32_t block_count = test_grid->grid.counts().cell_blocks;
  const std::vector<particles::TestParticle> listed =
      BuildParticleList(test_grid->grid.tables(RunOn::kCpu), 10.0, Layout::kEighths);
  const std::unique_ptr<Scene> scene =
      BuildSceneFromParticles(std::move(*test_grid), listed, 1, BuildSizesForBlocks(block_count));
  ASSERT_NE(scene, nullptr);
  const std::array<std::uint8_t, 1> mask = {1};

  const auto distances = ComputeDistanceToSurface(BuildInputs(*scene, mask, 0.5), *scene->held.buffers);

  ASSERT_TRUE(distances.has_value());
  const grid::GridTables tables = scene->test_grid.grid.tables(RunOn::kCpu);
  // Every corner and centre of every active cell, coarse and fine, is inside its particles' balls: below 0.
  std::size_t checked_cell_count = 0;
  for (std::uint32_t place = 0; place < block_count * 64U; ++place) {
    const grid::CellPlaceIndex cell = {.value = place};
    if (!grid::ComputeIsActiveCellPlace(tables, cell)) {
      continue;
    }
    ++checked_cell_count;
    EXPECT_LT(distances->at_centers->data()[place], 0.0) << "cell place " << place;
    const grid::CellCorners corners = grid::FindCornerPlaces(tables, cell);
    for (const grid::CornerPlaceIndex corner : corners.corners) {
      ASSERT_NE(corner.value, grid::kNoIndex);
      EXPECT_LT(distances->at_corners->data()[corner.value], 0.0) << "cell place " << place;
    }
  }
  EXPECT_EQ(checked_cell_count, 34U);  // 26 coarse and 8 fine cells.
  // The coarse corner at the origin has one particle within reach, the cell's own at {0.025, 0.025, 0.025} m, with
  // radius 0.5 x 0.1 m: sqrt(3) x 0.025 - 0.05 = -0.0066987298 m. One radius in metres, 0.5 x 0.05 m taken from the
  // fine cells, would give sqrt(3) x 0.025 - 0.025 = +0.0183012702 m: air inside a coarse cell.
  const std::uint32_t origin_place = FindCornerPlaceAt(tables, {.x = 0.0, .y = 0.0, .z = 0.0});
  ASSERT_NE(origin_place, grid::kNoIndex);
  constexpr double kWrongRadiusDistance = 0.0183012702;
  EXPECT_NEAR(std::sqrt(3.0) * 0.025 - 0.025, kWrongRadiusDistance, 1e-10);
  EXPECT_NEAR(distances->at_corners->data()[origin_place], (std::sqrt(3.0) * 0.025) - 0.05, kTolerance);
  EXPECT_LT(distances->at_corners->data()[origin_place], -0.006);
}
// NOLINTEND(readability-function-cognitive-complexity)

// NOLINTBEGIN(readability-function-cognitive-complexity)
// clang-tidy: each ASSERT_ and EXPECT_ macro expands to a branch, and this test checks many places in loops.
TEST(ComputeDistanceToSurface, PointHeldByTwoBlocks_HoldsOneValueAtEveryPlace) {
  // The grid of two size levels of the coarse-cell test, with one particle at {0.025, 0.025, 0.025} m. The point {0.1,
  // 0.1, 0.2} m is a lattice point of the coarse block (0.1 m cells) and of the fine block (0.05 m cells), which stores
  // it. It is sqrt(0.075^2 + 0.075^2 + 0.175^2) - 0.05 = 0.15 m from the ball of the particle, above the cap of the
  // fine block, 0.1 m, and below the cap of the coarse block, 0.2 m: the coarse block's place must hold the fine
  // block's value.
  const contact::DomainBox split_box = {
      .low_corner = {.x = 0.1, .y = 0.1, .z = 0.1},
      .high_corner = {.x = 0.2, .y = 0.2, .z = 0.2},
  };
  auto test_grid = BuildTwoLevelGrid(RunOn::kCpu, {}, 0.05, {.x = 3, .y = 3, .z = 3}, split_box);
  ASSERT_TRUE(test_grid.has_value());
  const std::uint32_t block_count = test_grid->grid.counts().cell_blocks;
  const std::array<particles::TestParticle, 1> listed = {
      particles::TestParticle{
          .position = {.x = 0.025, .y = 0.025, .z = 0.025},
          .size_level = particles::ParticleSizeLevel{0},
          .mass = 1.0,
          .rest_volume = 1e-3,
      },
  };
  const std::unique_ptr<Scene> scene =
      BuildSceneFromParticles(std::move(*test_grid), listed, 1, BuildSizesForBlocks(block_count));
  ASSERT_NE(scene, nullptr);
  const std::array<std::uint8_t, 1> mask = {1};

  const auto distances = ComputeDistanceToSurface(BuildInputs(*scene, mask, 0.5), *scene->held.buffers);

  ASSERT_TRUE(distances.has_value());
  const grid::GridTables tables = scene->test_grid.grid.tables(RunOn::kCpu);
  ASSERT_EQ(tables.block_count, 2U);
  std::size_t shared_point_count = 0;
  for (std::uint32_t place = 0; place < block_count * 125U; ++place) {
    const Vec3 position = grid::ComputeCornerPosition(tables, {.value = place});
    for (std::uint32_t other = place + 1; other < block_count * 125U; ++other) {
      const Vec3 other_position = grid::ComputeCornerPosition(tables, {.value = other});
      const bool is_one_point =
          position.x == other_position.x && position.y == other_position.y && position.z == other_position.z;
      if (is_one_point) {
        ++shared_point_count;
        ASSERT_EQ(distances->at_corners->data()[place], distances->at_corners->data()[other])
            << "places " << place << " and " << other;
      }
    }
  }
  // The coarse block's lattice holds 4 x 4 x 4 of its places inside the fine block's box [0, 0.2]^3: 3 x 3 x 3 points
  // at multiples of 0.1 m on each axis, 27 in all.
  EXPECT_EQ(shared_point_count, 27U);
  const std::uint32_t coarse_place = FindCornerPlaceAt(tables, {.x = 0.1, .y = 0.1, .z = 0.2});
  ASSERT_NE(coarse_place, grid::kNoIndex);
  EXPECT_EQ(distances->at_corners->data()[coarse_place], 0.1);
}
// NOLINTEND(readability-function-cognitive-complexity)

// The active cell place whose centre is within 1e-12 m of `point`; kNoIndex when none.
std::uint32_t FindCellPlaceAt(const grid::GridTables& tables, Vec3 point) {
  const std::uint32_t place_count = tables.block_count * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  for (std::uint32_t place = 0; place < place_count; ++place) {
    const grid::CellPlaceIndex cell = {.value = place};
    if (!grid::ComputeIsActiveCellPlace(tables, cell)) {
      continue;
    }
    const Vec3 centre = grid::ComputeCellCenter(tables, cell);
    const bool is_there = std::abs(centre.x - point.x) < 1e-12 && std::abs(centre.y - point.y) < 1e-12
        && std::abs(centre.z - point.z) < 1e-12;
    if (is_there) {
      return place;
    }
  }
  return grid::kNoIndex;
}

// Says whether `block` is the block `around`, one of its 27 same-size-level blocks, its bigger block or one of its
// smaller blocks: the neighbourhood of the design.
bool ComputeIsInDesignNeighbourhood(const grid::GridTables& tables, std::uint32_t around, std::uint32_t block) {
  bool is_in = tables.bigger_block[around] == block;
  for (std::uint32_t entry = 0; entry < 27; ++entry) {
    is_in = is_in || tables.same_size_level_blocks[(std::uint64_t{around} * 27) + entry] == block;
  }
  for (std::uint32_t eighth = 0; eighth < 8; ++eighth) {
    is_in = is_in || tables.smaller_blocks[(std::uint64_t{around} * 8) + eighth] == block;
  }
  return is_in;
}

// NOLINTBEGIN(readability-function-cognitive-complexity)
// clang-tidy: each ASSERT_ and EXPECT_ macro expands to a branch, and this test checks many places in loops.
TEST(ComputeDistanceToSurface, ParticleBeyondTheDesignNeighbourhood_IsStillFound) {
  // The design reads the particles of the 27 same-size-level blocks, the bigger block and the smaller blocks of the
  // point's block. This grid is a counterexample: 8 x 4 x 4 coarse cells of 0.1 m make two coarse blocks side by side,
  // x in [0, 0.4) m and [0.4, 0.8) m, and the coarse cell with centre {0.35, 0.05, 0.05} m is split into 8 cells of
  // 0.05 m, which sit in a fine block. The only particles are the 8 of the coarse cell with centre {0.45, 0.05, 0.05}
  // m, in the second coarse block, with radius 0.5 x 0.1 m. The fine cell with centre {0.375, 0.025, 0.025} m is 0.05 m
  // from the particle at {0.425, 0.025, 0.025} m, so its distance is 0.05 - 0.05 = 0 m, while the design's blocks
  // (the fine block, its bigger block, the first coarse block) hold no particle and would give the cap, 0.1 m.
  const contact::DomainBox split_box = {
      .low_corner = {.x = 0.3, .y = 0.0, .z = 0.0},
      .high_corner = {.x = 0.4, .y = 0.1, .z = 0.1},
  };
  auto test_grid = BuildTwoLevelGrid(RunOn::kCpu, {}, 0.05, {.x = 8, .y = 4, .z = 4}, split_box);
  ASSERT_TRUE(test_grid.has_value());
  const std::uint32_t block_count = test_grid->grid.counts().cell_blocks;
  std::vector<particles::TestParticle> listed;
  listed.reserve(8);
  for (std::uint32_t eighth = 0; eighth < 8; ++eighth) {
    listed.push_back({
        .position =
            {
                .x = 0.45 + (((eighth & 1U) != 0 ? 1.0 : -1.0) * 0.025),
                .y = 0.05 + (((eighth & 2U) != 0 ? 1.0 : -1.0) * 0.025),
                .z = 0.05 + (((eighth & 4U) != 0 ? 1.0 : -1.0) * 0.025),
            },
        .size_level = particles::ParticleSizeLevel{0},
        .mass = 1.0,
        .rest_volume = 0.1 * 0.1 * 0.1 / 8.0,
    });
  }
  const std::unique_ptr<Scene> scene =
      BuildSceneFromParticles(std::move(*test_grid), listed, 1, BuildSizesForBlocks(block_count));
  ASSERT_NE(scene, nullptr);
  const grid::GridTables tables = scene->test_grid.grid.tables(RunOn::kCpu);
  const std::uint32_t fine_place = FindCellPlaceAt(tables, {.x = 0.375, .y = 0.025, .z = 0.025});
  const std::uint32_t particle_place = FindCellPlaceAt(tables, {.x = 0.45, .y = 0.05, .z = 0.05});
  ASSERT_NE(fine_place, grid::kNoIndex);
  ASSERT_NE(particle_place, grid::kNoIndex);
  const std::uint32_t fine_block = fine_place / 64U;
  const std::uint32_t particle_block = particle_place / 64U;
  ASSERT_NE(fine_block, particle_block);
  EXPECT_FALSE(ComputeIsInDesignNeighbourhood(tables, fine_block, particle_block));
  const std::array<std::uint8_t, 1> mask = {1};

  const auto distances = ComputeDistanceToSurface(BuildInputs(*scene, mask, 0.5), *scene->held.buffers);

  ASSERT_TRUE(distances.has_value());
  EXPECT_NEAR(distances->at_centers->data()[fine_place], 0.0, kTolerance);
}
// NOLINTEND(readability-function-cognitive-complexity)

// The cell of a box grid that holds `centre`, by index on each axis (cells of kCellWidth from the origin).
struct BoxCellIndex {
  int x = 0;
  int y = 0;
  int z = 0;
};

BoxCellIndex ToBoxCellIndex(Vec3 centre) {
  return {
      .x = static_cast<int>(std::floor(centre.x / kCellWidth)),
      .y = static_cast<int>(std::floor(centre.y / kCellWidth)),
      .z = static_cast<int>(std::floor(centre.z / kCellWidth)),
  };
}

// The eight particles of each active cell of a box grid for which `offset_in_widths` gives a value: at the cell centre
// plus or minus that many cell widths on each axis (0.25 is the lattice of eight per cell, more moves them out). A cell
// for which it gives a negative value holds no particle. Mass and volume are those of the lattice.
template <typename OffsetOfCell>
std::vector<particles::TestParticle>
BuildEighthsOfCells(const grid::GridTables& tables, OffsetOfCell offset_in_widths) {
  std::vector<particles::TestParticle> listed;
  const std::uint32_t place_count = tables.block_count * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  for (std::uint32_t place = 0; place < place_count; ++place) {
    const grid::CellPlaceIndex cell = {.value = place};
    if (!grid::ComputeIsActiveCellPlace(tables, cell)) {
      continue;
    }
    const Vec3 centre = grid::ComputeCellCenter(tables, cell);
    const double offset = offset_in_widths(ToBoxCellIndex(centre)) * kCellWidth;
    if (offset < 0) {
      continue;
    }
    for (std::uint32_t eighth = 0; eighth < 8; ++eighth) {
      listed.push_back({
          .position =
              {
                  .x = centre.x + (((eighth & 1U) != 0 ? 1.0 : -1.0) * offset),
                  .y = centre.y + (((eighth & 2U) != 0 ? 1.0 : -1.0) * offset),
                  .z = centre.z + (((eighth & 4U) != 0 ? 1.0 : -1.0) * offset),
              },
          .size_level = particles::ParticleSizeLevel{0},
          .mass = 1.0,
          .rest_volume = kCellWidth * kCellWidth * kCellWidth / 8.0,
      });
    }
  }
  return listed;
}

// The box of `cell_counts` cells of kCellWidth with the particles that BuildEighthsOfCells makes, of one liquid.
template <typename OffsetOfCell>
std::unique_ptr<Scene> BuildEighthsScene(grid::CellCoord cell_counts, OffsetOfCell offset_in_widths) {
  auto test_grid = BuildBoxGrid(RunOn::kCpu, {}, kCellWidth, cell_counts);
  EXPECT_TRUE(test_grid.has_value());
  if (!test_grid.has_value()) {
    return nullptr;
  }
  const std::vector<particles::TestParticle> listed =
      BuildEighthsOfCells(test_grid->grid.tables(RunOn::kCpu), offset_in_widths);
  const auto block_count = static_cast<std::uint32_t>((cell_counts.x / 4) * (cell_counts.y / 4) * (cell_counts.z / 4));
  return BuildSceneFromParticles(std::move(*test_grid), listed, 1, BuildSizesForBlocks(block_count));
}

constexpr double kLatticeOffsetInWidths = 0.25;  // Eight particles per cell at a quarter width from the centre.
// A particle of the pushed cell stands this far from the cell centre on each axis. Its distance to the centre is
// sqrt(3) x 0.3 = 0.52 widths, past the radius 0.5: the centre reads air by 0.02 widths.
constexpr double kPushedOffsetInWidths = 0.3;
constexpr double kNoParticleOffset = -1.0;  // BuildEighthsOfCells: no particle in the cell.

bool ComputeIsMiddleCell(BoxCellIndex cell) {
  return cell.x == 1 && cell.y == 1 && cell.z == 1;
}

// The largest of the six distances one width away from `centre`, each computed by the scan of the particles.
double FindLargestAxialNeighbourByScan(
    const particles::ParticleFields& fields,
    const grid::GridFrame& frame,
    Vec3 centre,
    double cap
) {
  double largest = -std::numeric_limits<double>::infinity();
  for (int axis = 0; axis < 3; ++axis) {
    for (const double sign : {1.0, -1.0}) {
      const Vec3 neighbour = {
          .x = centre.x + (axis == 0 ? sign * kCellWidth : 0.0),
          .y = centre.y + (axis == 1 ? sign * kCellWidth : 0.0),
          .z = centre.z + (axis == 2 ? sign * kCellWidth : 0.0),
      };
      largest = std::max(largest, ComputeDistanceByScan(fields, frame, kHalfWidthRadius, neighbour, cap));
    }
  }
  return largest;
}

// NOLINTBEGIN(readability-function-cognitive-complexity)
// clang-tidy: each ASSERT_ and EXPECT_ macro expands to a branch.
TEST(ComputeDistanceToSurface, MiddleCellOfLiquidBlockPushedOut_CentreReadsTheLargestOfSixNeighbours) {
  // 3 x 3 x 3 cells of eight particles; the eight of the middle cell are 0.3 widths from its centre on each axis, so
  // the plain distance at the centre is +0.02 widths (air) with liquid on all six axes.
  const std::unique_ptr<Scene> scene = BuildEighthsScene({.x = 4, .y = 4, .z = 4}, [](BoxCellIndex cell) {
    if (cell.x > 2 || cell.y > 2 || cell.z > 2) {
      return kNoParticleOffset;
    }
    return ComputeIsMiddleCell(cell) ? kPushedOffsetInWidths : kLatticeOffsetInWidths;
  });
  ASSERT_NE(scene, nullptr);
  const grid::GridTables tables = scene->test_grid.grid.tables(RunOn::kCpu);
  const Vec3 middle_centre = {.x = 1.5 * kCellWidth, .y = 1.5 * kCellWidth, .z = 1.5 * kCellWidth};
  const std::uint32_t middle_place = FindCellPlaceAt(tables, middle_centre);
  ASSERT_NE(middle_place, grid::kNoIndex);
  const std::array<std::uint8_t, 1> mask = {1};

  const auto distances = ComputeDistanceToSurface(BuildInputs(*scene, mask, 0.5), *scene->held.buffers);

  ASSERT_TRUE(distances.has_value());
  const particles::ParticleFields fields = ReadMaterialZero(scene->particles_try, scene->test_grid.grid);
  const double plain_distance =
      ComputeDistanceByScan(fields, tables.frame, kHalfWidthRadius, middle_centre, kDistanceCap);
  EXPECT_GT(plain_distance, 0.0);
  EXPECT_LT(plain_distance, kHalfWidthRadius * kCellWidth);
  const double largest_neighbour = FindLargestAxialNeighbourByScan(fields, tables.frame, middle_centre, kDistanceCap);
  EXPECT_LT(largest_neighbour, 0.0);
  EXPECT_NEAR(distances->at_centers->data()[middle_place], largest_neighbour, kTolerance);
  // The corner of the middle cell at {0.1, 0.1, 0.1} m is covered by its own particles and keeps its plain distance.
  const std::uint32_t corner_place = FindCornerPlaceAt(tables, {.x = 0.1, .y = 0.1, .z = 0.1});
  ASSERT_NE(corner_place, grid::kNoIndex);
  EXPECT_NEAR(
      distances->at_corners->data()[corner_place],
      ComputeDistanceByScan(fields, tables.frame, kHalfWidthRadius, {.x = 0.1, .y = 0.1, .z = 0.1}, kDistanceCap),
      kTolerance
  );
}

TEST(ComputeDistanceToSurface, AirPointWithFiveLiquidNeighbours_KeepsItsDistance) {
  // As the block above, with the cell above the middle cell empty: the point reads air by 0.02 widths and has liquid
  // on five of the six axes, so nothing closes it.
  const std::unique_ptr<Scene> scene = BuildEighthsScene({.x = 4, .y = 4, .z = 4}, [](BoxCellIndex cell) {
    if (cell.x > 2 || cell.y > 2 || cell.z > 2 || (cell.x == 1 && cell.y == 1 && cell.z == 2)) {
      return kNoParticleOffset;
    }
    return ComputeIsMiddleCell(cell) ? kPushedOffsetInWidths : kLatticeOffsetInWidths;
  });
  ASSERT_NE(scene, nullptr);
  const grid::GridTables tables = scene->test_grid.grid.tables(RunOn::kCpu);
  const Vec3 middle_centre = {.x = 1.5 * kCellWidth, .y = 1.5 * kCellWidth, .z = 1.5 * kCellWidth};
  const std::uint32_t middle_place = FindCellPlaceAt(tables, middle_centre);
  ASSERT_NE(middle_place, grid::kNoIndex);
  const std::array<std::uint8_t, 1> mask = {1};

  const auto distances = ComputeDistanceToSurface(BuildInputs(*scene, mask, 0.5), *scene->held.buffers);

  ASSERT_TRUE(distances.has_value());
  const particles::ParticleFields fields = ReadMaterialZero(scene->particles_try, scene->test_grid.grid);
  const double plain_distance =
      ComputeDistanceByScan(fields, tables.frame, kHalfWidthRadius, middle_centre, kDistanceCap);
  EXPECT_GT(plain_distance, 0.0);
  EXPECT_NEAR(distances->at_centers->data()[middle_place], plain_distance, kTolerance);
}

TEST(ComputeDistanceToSurface, AirLayerOneWidthBetweenLiquidBlocks_IsNotClosed) {
  // Liquid in the layers 0 to 2 and 4 to 7 of a box of 4 x 4 x 8 cells, air in the layer 3: the point of each layer
  // cell has liquid above and below but air beside it, so it keeps its plain distance.
  const std::unique_ptr<Scene> scene = BuildEighthsScene({.x = 4, .y = 4, .z = 8}, [](BoxCellIndex cell) {
    return cell.z == 3 ? kNoParticleOffset : kLatticeOffsetInWidths;
  });
  ASSERT_NE(scene, nullptr);
  const grid::GridTables tables = scene->test_grid.grid.tables(RunOn::kCpu);
  const particles::ParticleFields fields = ReadMaterialZero(scene->particles_try, scene->test_grid.grid);
  const std::array<std::uint8_t, 1> mask = {1};

  const auto distances = ComputeDistanceToSurface(BuildInputs(*scene, mask, 0.5), *scene->held.buffers);

  ASSERT_TRUE(distances.has_value());
  for (int layer_y = 0; layer_y < 4; ++layer_y) {
    for (int layer_x = 0; layer_x < 4; ++layer_x) {
      const Vec3 centre = {
          .x = (static_cast<double>(layer_x) + 0.5) * kCellWidth,
          .y = (static_cast<double>(layer_y) + 0.5) * kCellWidth,
          .z = 3.5 * kCellWidth,
      };
      const std::uint32_t place = FindCellPlaceAt(tables, centre);
      ASSERT_NE(place, grid::kNoIndex);
      const double plain_distance = ComputeDistanceByScan(fields, tables.frame, kHalfWidthRadius, centre, kDistanceCap);
      EXPECT_GT(plain_distance, 0.0) << "layer cell " << layer_x << " " << layer_y;
      EXPECT_NEAR(distances->at_centers->data()[place], plain_distance, kTolerance)
          << "layer cell " << layer_x << " " << layer_y;
    }
  }
}

TEST(ComputeDistanceToSurface, AirTubeOneByOneWidthInLiquid_IsNotClosed) {
  // Liquid everywhere in a box of 4 x 4 x 8 cells but the column of cells x = 1, y = 1: the point of each tube cell has
  // liquid on four axes and air above and below, so it keeps its plain distance.
  const std::unique_ptr<Scene> scene = BuildEighthsScene({.x = 4, .y = 4, .z = 8}, [](BoxCellIndex cell) {
    return (cell.x == 1 && cell.y == 1) ? kNoParticleOffset : kLatticeOffsetInWidths;
  });
  ASSERT_NE(scene, nullptr);
  const grid::GridTables tables = scene->test_grid.grid.tables(RunOn::kCpu);
  const particles::ParticleFields fields = ReadMaterialZero(scene->particles_try, scene->test_grid.grid);
  const std::array<std::uint8_t, 1> mask = {1};

  const auto distances = ComputeDistanceToSurface(BuildInputs(*scene, mask, 0.5), *scene->held.buffers);

  ASSERT_TRUE(distances.has_value());
  for (int tube_z = 0; tube_z < 8; ++tube_z) {
    const Vec3 centre = {
        .x = 1.5 * kCellWidth,
        .y = 1.5 * kCellWidth,
        .z = (static_cast<double>(tube_z) + 0.5) * kCellWidth,
    };
    const std::uint32_t place = FindCellPlaceAt(tables, centre);
    ASSERT_NE(place, grid::kNoIndex);
    const double plain_distance = ComputeDistanceByScan(fields, tables.frame, kHalfWidthRadius, centre, kDistanceCap);
    EXPECT_GT(plain_distance, 0.0) << "tube cell " << tube_z;
    EXPECT_NEAR(distances->at_centers->data()[place], plain_distance, kTolerance) << "tube cell " << tube_z;
  }
}

TEST(ComputeDistanceToSurface, AirBubbleOneCellInLiquid_IsClosed) {
  // Liquid in every cell of a box of 4 x 4 x 4 cells but the cell {1, 1, 1}: the plain distance at its centre is +0.25
  // widths (the nearest particles are 0.75 widths away), with liquid on all six axes, so the centre reads the largest
  // of its six neighbours.
  const std::unique_ptr<Scene> scene = BuildEighthsScene({.x = 4, .y = 4, .z = 4}, [](BoxCellIndex cell) {
    return ComputeIsMiddleCell(cell) ? kNoParticleOffset : kLatticeOffsetInWidths;
  });
  ASSERT_NE(scene, nullptr);
  const grid::GridTables tables = scene->test_grid.grid.tables(RunOn::kCpu);
  const Vec3 bubble_centre = {.x = 1.5 * kCellWidth, .y = 1.5 * kCellWidth, .z = 1.5 * kCellWidth};
  const std::uint32_t bubble_place = FindCellPlaceAt(tables, bubble_centre);
  ASSERT_NE(bubble_place, grid::kNoIndex);
  const particles::ParticleFields fields = ReadMaterialZero(scene->particles_try, scene->test_grid.grid);
  const std::array<std::uint8_t, 1> mask = {1};

  const auto distances = ComputeDistanceToSurface(BuildInputs(*scene, mask, 0.5), *scene->held.buffers);

  ASSERT_TRUE(distances.has_value());
  const double plain_distance =
      ComputeDistanceByScan(fields, tables.frame, kHalfWidthRadius, bubble_centre, kDistanceCap);
  EXPECT_GT(plain_distance, 0.0);
  const double largest_neighbour = FindLargestAxialNeighbourByScan(fields, tables.frame, bubble_centre, kDistanceCap);
  EXPECT_LT(largest_neighbour, 0.0);
  EXPECT_NEAR(distances->at_centers->data()[bubble_place], largest_neighbour, kTolerance);
}

TEST(ComputeDistanceToSurface, AirBubbleTwoCellsWideInLiquid_IsKept) {
  // Liquid in the layer of one cell around a box of 4 x 4 x 4 cells, air in the 2 x 2 x 2 cells inside: each air
  // centre has an air neighbour on three axes, so it keeps its plain distance.
  const std::unique_ptr<Scene> scene = BuildEighthsScene({.x = 4, .y = 4, .z = 4}, [](BoxCellIndex cell) {
    const bool is_inside = cell.x >= 1 && cell.x <= 2 && cell.y >= 1 && cell.y <= 2 && cell.z >= 1 && cell.z <= 2;
    return is_inside ? kNoParticleOffset : kLatticeOffsetInWidths;
  });
  ASSERT_NE(scene, nullptr);
  const grid::GridTables tables = scene->test_grid.grid.tables(RunOn::kCpu);
  const particles::ParticleFields fields = ReadMaterialZero(scene->particles_try, scene->test_grid.grid);
  const std::array<std::uint8_t, 1> mask = {1};

  const auto distances = ComputeDistanceToSurface(BuildInputs(*scene, mask, 0.5), *scene->held.buffers);

  ASSERT_TRUE(distances.has_value());
  for (const double cell_z : {1.5, 2.5}) {
    for (const double cell_y : {1.5, 2.5}) {
      for (const double cell_x : {1.5, 2.5}) {
        const Vec3 centre = {.x = cell_x * kCellWidth, .y = cell_y * kCellWidth, .z = cell_z * kCellWidth};
        const std::uint32_t place = FindCellPlaceAt(tables, centre);
        ASSERT_NE(place, grid::kNoIndex);
        const double plain_distance =
            ComputeDistanceByScan(fields, tables.frame, kHalfWidthRadius, centre, kDistanceCap);
        EXPECT_GT(plain_distance, 0.0) << cell_x << " " << cell_y << " " << cell_z;
        EXPECT_NEAR(distances->at_centers->data()[place], plain_distance, kTolerance)
            << cell_x << " " << cell_y << " " << cell_z;
      }
    }
  }
}
// NOLINTEND(readability-function-cognitive-complexity)

// A call of the steps over a scene's particles, with the solid distances of its own: the hole rule of
// ComputeClosedDistanceAtPoint read at one point, with no pass in between.
struct WallCall {
  std::unique_ptr<Scene> scene;
  std::vector<double> solid_distance;  // m, by corner place of the grid.
  std::array<particles::ParticleFields, 1> fields{};
  std::array<std::uint8_t, 1> is_read{{1}};
  DistanceToSurfaceCall call{};
};

// The call over `scene`: the particles of material 0, radius 0.5 widths. `solid_function` gives the solid distance (m)
// at each corner place's position; an empty function means no solid at all (a null array), so no wall is known.
std::unique_ptr<WallCall>
BuildWallCall(std::unique_ptr<Scene> scene, const std::function<double(Vec3)>& solid_function) {
  if (scene == nullptr) {
    return nullptr;
  }
  auto made = std::make_unique<WallCall>();
  made->scene = std::move(scene);
  const grid::StaggeredGrid& staggered_grid = made->scene->test_grid.grid;
  made->fields[0] = ReadMaterialZero(made->scene->particles_try, staggered_grid);
  made->call.tables = staggered_grid.tables(RunOn::kCpu);
  made->call.blocks = staggered_grid.all_blocks();
  made->call.fields = made->fields.data();
  made->call.is_read = made->is_read.data();
  made->call.material_count = 1;
  made->call.particle_radius_in_cell_widths = kHalfWidthRadius;
  made->call.largest_particle_radius = kHalfWidthRadius * kCellWidth;
  if (solid_function) {
    const std::uint32_t corner_count =
        made->call.tables.block_count * static_cast<std::uint32_t>(grid::kCornerPlacesPerBlock);
    made->solid_distance.resize(corner_count);
    for (std::uint32_t place = 0; place < corner_count; ++place) {
      made->solid_distance[place] = solid_function(grid::ComputeCornerPosition(made->call.tables, {.value = place}));
    }
    made->call.corner_distance_to_solid = made->solid_distance.data();
  }
  return made;
}

// The closed distance at `point` (m, world) with the cap and the step of a cell of the box grids.
DistanceResult ComputeClosedAt(const WallCall& wall_call, Vec3 point) {
  return ComputeClosedDistanceAtPoint(wall_call.call, point, kDistanceCap, kCellWidth);
}

// The largest distance below 0 among the six neighbours one width away from `centre` (m, world), each by the scan of
// the particles; 1 when none is below 0. The neighbours that read air, walls among them, are left out.
double FindLargestLiquidNeighbourByScan(const WallCall& wall_call, Vec3 centre) {
  double largest = -std::numeric_limits<double>::infinity();
  for (int axis = 0; axis < 3; ++axis) {
    for (const double sign : {1.0, -1.0}) {
      const Vec3 neighbour = {
          .x = centre.x + (axis == 0 ? sign * kCellWidth : 0.0),
          .y = centre.y + (axis == 1 ? sign * kCellWidth : 0.0),
          .z = centre.z + (axis == 2 ? sign * kCellWidth : 0.0),
      };
      const double distance = ComputeDistanceByScan(
          wall_call.fields[0],
          wall_call.call.tables.frame,
          kHalfWidthRadius,
          neighbour,
          kDistanceCap
      );
      if (distance < 0.0) {
        largest = std::max(largest, distance);
      }
    }
  }
  return largest;
}

// The offsets of the scene of a block of liquid cells with x index 0 to 2 and one cell pushed out: the eight particles
// of the cell {2, 1, 1} are 0.3 widths from its centre on each axis, so its centre reads air by 0.02 widths. The
// cells with x index 3 hold no particle.
double ComputeOffsetOfBlockAgainstWall(BoxCellIndex cell) {
  if (cell.x > 2) {
    return kNoParticleOffset;
  }
  return (cell.x == 2 && cell.y == 1 && cell.z == 1) ? kPushedOffsetInWidths : kLatticeOffsetInWidths;
}

constexpr Vec3 kPushedCentre = {.x = 2.5 * kCellWidth, .y = 1.5 * kCellWidth, .z = 1.5 * kCellWidth};

// NOLINTBEGIN(readability-function-cognitive-complexity)
// clang-tidy: each ASSERT_ and EXPECT_ macro expands to a branch.
TEST(ComputeClosedDistanceAtPoint, HoleBesideSolidWallOnGridPlane_IsClosed) {
  // The solid is the half space x >= 3 widths, a grid plane: the cell {3, 1, 1} beside the pushed cell lies in it,
  // holds no particle and reads air. That neighbour is a wall, so the five others close the hole.
  const std::unique_ptr<WallCall> made =
      BuildWallCall(BuildEighthsScene({.x = 4, .y = 4, .z = 4}, ComputeOffsetOfBlockAgainstWall), [](Vec3 position) {
        return (3.0 * kCellWidth) - position.x;
      });
  ASSERT_NE(made, nullptr);
  const double plain_distance =
      ComputeDistanceByScan(made->fields[0], made->call.tables.frame, kHalfWidthRadius, kPushedCentre, kDistanceCap);
  EXPECT_GT(plain_distance, 0.0);
  const DistanceResult closed = ComputeClosedAt(*made, kPushedCentre);
  ASSERT_EQ(closed.error, PressureError::kNone);
  EXPECT_LT(closed.distance, 0.0);
  EXPECT_NEAR(closed.distance, FindLargestLiquidNeighbourByScan(*made, kPushedCentre), kTolerance);
}

TEST(ComputeClosedDistanceAtPoint, HoleBesideWallOffTheGridPlanes_IsClosedWhenTheNextCentreIsInTheSolid) {
  // The solid is the half space x >= (3 + f) widths. At f = 0.25 and 0.4 the centre of the cell {3, 1, 1}, at 3.5
  // widths, is in the solid, the cell holds a sliver of fluid and no particle: a wall. At f = 0.6 the centre is
  // outside the solid, so the cell is real fluid that holds no particle: air, and the hole stays open.
  for (const double zero_in_cell : {0.25, 0.4, 0.6}) {
    const std::unique_ptr<WallCall> made = BuildWallCall(
        BuildEighthsScene({.x = 4, .y = 4, .z = 4}, ComputeOffsetOfBlockAgainstWall),
        [zero_in_cell](Vec3 position) {
          return ((3.0 + zero_in_cell) * kCellWidth) - position.x;
        }
    );
    ASSERT_NE(made, nullptr);
    const double plain_distance =
        ComputeDistanceByScan(made->fields[0], made->call.tables.frame, kHalfWidthRadius, kPushedCentre, kDistanceCap);
    const DistanceResult closed = ComputeClosedAt(*made, kPushedCentre);
    ASSERT_EQ(closed.error, PressureError::kNone) << zero_in_cell;
    if (zero_in_cell < 0.5) {
      EXPECT_NEAR(closed.distance, FindLargestLiquidNeighbourByScan(*made, kPushedCentre), kTolerance) << zero_in_cell;
      EXPECT_LT(closed.distance, 0.0) << zero_in_cell;
    } else {
      EXPECT_EQ(closed.distance, plain_distance) << zero_in_cell;
    }
  }
}

TEST(ComputeClosedDistanceAtPoint, HoleBesideSheetOnGridPlane_IsClosed) {
  // A sheet of no thickness on the plane x = 3 widths: the distance is 0 on the plane and positive on both sides, so
  // no cell centre is inside it, and the closed face pieces between the pushed cell and the cell across are the wall.
  const std::unique_ptr<WallCall> made =
      BuildWallCall(BuildEighthsScene({.x = 4, .y = 4, .z = 4}, ComputeOffsetOfBlockAgainstWall), [](Vec3 position) {
        return std::abs(position.x - (3.0 * kCellWidth));
      });
  ASSERT_NE(made, nullptr);
  const DistanceResult closed = ComputeClosedAt(*made, kPushedCentre);
  ASSERT_EQ(closed.error, PressureError::kNone);
  EXPECT_LT(closed.distance, 0.0);
  EXPECT_NEAR(closed.distance, FindLargestLiquidNeighbourByScan(*made, kPushedCentre), kTolerance);
}

// The offsets of the scene of a block of liquid cells with x index 0 to 2 on the lattice of eight per cell and no cell
// pushed out: the cells with x index 3 hold no particle.
double ComputeOffsetOfBlockAgainstWallWithNoHole(BoxCellIndex cell) {
  return cell.x > 2 ? kNoParticleOffset : kLatticeOffsetInWidths;
}

TEST(ComputeClosedDistanceAtPoint, PointInsideTheSolidWithLiquidBeside_IsClosed) {
  // The centre of the cell {3, 1, 1} lies inside the solid x >= 3.25 widths, 0.329 widths from the nearest particle: a
  // point of the solid with one liquid neighbour and five walls. The rule has no exception for a point inside a solid:
  // it closes and takes the value of its liquid neighbour, so a cell with a sliver of fluid is liquid.
  const std::unique_ptr<WallCall> made = BuildWallCall(
      BuildEighthsScene({.x = 4, .y = 4, .z = 4}, ComputeOffsetOfBlockAgainstWallWithNoHole),
      [](Vec3 position) {
        return (3.25 * kCellWidth) - position.x;
      }
  );
  ASSERT_NE(made, nullptr);
  const Vec3 inside_centre = {.x = 3.5 * kCellWidth, .y = 1.5 * kCellWidth, .z = 1.5 * kCellWidth};
  const double plain_distance =
      ComputeDistanceByScan(made->fields[0], made->call.tables.frame, kHalfWidthRadius, inside_centre, kDistanceCap);
  EXPECT_GT(plain_distance, 0.0);
  EXPECT_LT(plain_distance, kHalfWidthRadius * kCellWidth);
  const DistanceResult closed = ComputeClosedAt(*made, inside_centre);
  ASSERT_EQ(closed.error, PressureError::kNone);
  EXPECT_LT(closed.distance, 0.0);
  EXPECT_NEAR(closed.distance, FindLargestLiquidNeighbourByScan(*made, inside_centre), kTolerance);
}

TEST(ComputeClosedDistanceAtPoint, WallWithNoSolidGiven_IsNoWall) {
  // The scene of the first test with a null solid: nothing is a wall, so the hole stays open and the value is the plain
  // distance, as before walls were read.
  const std::unique_ptr<WallCall> made =
      BuildWallCall(BuildEighthsScene({.x = 4, .y = 4, .z = 4}, ComputeOffsetOfBlockAgainstWall), {});
  ASSERT_NE(made, nullptr);
  const double plain_distance =
      ComputeDistanceByScan(made->fields[0], made->call.tables.frame, kHalfWidthRadius, kPushedCentre, kDistanceCap);
  const DistanceResult kept = ComputeClosedAt(*made, kPushedCentre);
  ASSERT_EQ(kept.error, PressureError::kNone);
  EXPECT_GT(plain_distance, 0.0);
  EXPECT_EQ(kept.distance, plain_distance);
}

// The scene of a box of 4 x 4 x 4 cells full of liquid, the cell {0, 1, 1} pushed out: its centre reads air by 0.02
// widths, with liquid on five axes and the edge of the grid on the sixth.
double ComputeOffsetOfBoxBesideEdge(BoxCellIndex cell) {
  return (cell.x == 0 && cell.y == 1 && cell.z == 1) ? kPushedOffsetInWidths : kLatticeOffsetInWidths;
}

constexpr Vec3 kEdgeCentre = {.x = 0.5 * kCellWidth, .y = 1.5 * kCellWidth, .z = 1.5 * kCellWidth};

TEST(ComputeClosedDistanceAtPoint, HoleBesideClosedGridEdge_IsClosed) {
  // The walls of an open-top box on the edges of the grid, sheets on the planes: the face piece beyond the pushed cell
  // is closed, so the missing neighbour is a wall.
  const contact::DomainBox box = {
      .low_corner = {.x = 0.0, .y = 0.0, .z = 0.0},
      .high_corner = {.x = 4 * kCellWidth, .y = 4 * kCellWidth, .z = 4 * kCellWidth},
  };
  const std::unique_ptr<WallCall> made =
      BuildWallCall(BuildEighthsScene({.x = 4, .y = 4, .z = 4}, ComputeOffsetOfBoxBesideEdge), [&box](Vec3 position) {
        return DistanceToOpenTopBox(position, &box);
      });
  ASSERT_NE(made, nullptr);
  const DistanceResult closed = ComputeClosedAt(*made, kEdgeCentre);
  ASSERT_EQ(closed.error, PressureError::kNone);
  EXPECT_LT(closed.distance, 0.0);
  EXPECT_NEAR(closed.distance, FindLargestLiquidNeighbourByScan(*made, kEdgeCentre), kTolerance);
}

TEST(ComputeClosedDistanceAtPoint, HoleBesideOpenGridEdge_IsKept) {
  // The same scene with a solid that is far from everything: the face piece on the grid edge is open, the edge is air
  // (the sky, the frontier of a sparse grid), so the walk stops there and the plain distance is kept.
  const std::unique_ptr<WallCall> made =
      BuildWallCall(BuildEighthsScene({.x = 4, .y = 4, .z = 4}, ComputeOffsetOfBoxBesideEdge), [](Vec3 /*position*/) {
        return 1.0;
      });
  ASSERT_NE(made, nullptr);
  const double plain_distance =
      ComputeDistanceByScan(made->fields[0], made->call.tables.frame, kHalfWidthRadius, kEdgeCentre, kDistanceCap);
  const DistanceResult kept = ComputeClosedAt(*made, kEdgeCentre);
  ASSERT_EQ(kept.error, PressureError::kNone);
  EXPECT_GT(plain_distance, 0.0);
  EXPECT_EQ(kept.distance, plain_distance);
}

TEST(ComputeClosedDistanceAtPoint, AirLayerOneWidthAgainstWall_IsKept) {
  // Liquid in the cells with x index 0 and 1, air in the layer x = 2 against the solid x >= 3 widths: the centre of the
  // layer has air on four lateral axes, so the wall on the fifth does not close it.
  const std::unique_ptr<WallCall> made = BuildWallCall(
      BuildEighthsScene(
          {.x = 4, .y = 4, .z = 4},
          [](BoxCellIndex cell) {
            return cell.x > 1 ? kNoParticleOffset : kLatticeOffsetInWidths;
          }
      ),
      [](Vec3 position) {
        return (3.0 * kCellWidth) - position.x;
      }
  );
  ASSERT_NE(made, nullptr);
  const double plain_distance =
      ComputeDistanceByScan(made->fields[0], made->call.tables.frame, kHalfWidthRadius, kPushedCentre, kDistanceCap);
  const DistanceResult kept = ComputeClosedAt(*made, kPushedCentre);
  ASSERT_EQ(kept.error, PressureError::kNone);
  EXPECT_GT(plain_distance, 0.0);
  EXPECT_LT(plain_distance, kHalfWidthRadius * kCellWidth);
  EXPECT_EQ(kept.distance, plain_distance);
}

TEST(ComputeClosedDistanceAtPoint, AirBubbleOneCellAgainstWall_IsClosed) {
  // Liquid in the cells with x index 0 to 2 but the cell {2, 1, 1}, against the solid x >= 3 widths: the bubble has
  // liquid on five axes and the wall on the sixth, and is closed, as a bubble in the interior is.
  const std::unique_ptr<WallCall> made = BuildWallCall(
      BuildEighthsScene(
          {.x = 4, .y = 4, .z = 4},
          [](BoxCellIndex cell) {
            const bool is_bubble = cell.x == 2 && cell.y == 1 && cell.z == 1;
            return (cell.x > 2 || is_bubble) ? kNoParticleOffset : kLatticeOffsetInWidths;
          }
      ),
      [](Vec3 position) {
        return (3.0 * kCellWidth) - position.x;
      }
  );
  ASSERT_NE(made, nullptr);
  const double plain_distance =
      ComputeDistanceByScan(made->fields[0], made->call.tables.frame, kHalfWidthRadius, kPushedCentre, kDistanceCap);
  EXPECT_GT(plain_distance, 0.0);
  const DistanceResult closed = ComputeClosedAt(*made, kPushedCentre);
  ASSERT_EQ(closed.error, PressureError::kNone);
  EXPECT_LT(closed.distance, 0.0);
  EXPECT_NEAR(closed.distance, FindLargestLiquidNeighbourByScan(*made, kPushedCentre), kTolerance);
}

// The offsets of the scene of the corner test: the eight cells around the corner {2, 2, 2} widths, the cells with
// indices 2 and 3 on each axis, have their particles 0.2 widths from their centres, so the corner is 0.3 widths from
// the nearest particle on each axis and reads air by 0.02 widths. The cells with x index 3 hold no particle.
double ComputeOffsetAroundCorner(BoxCellIndex cell) {
  if (cell.x > 2) {
    return kNoParticleOffset;
  }
  const bool is_around_corner = cell.x >= 1 && cell.y >= 1 && cell.y <= 2 && cell.z >= 1 && cell.z <= 2;
  return is_around_corner ? 0.2 : kLatticeOffsetInWidths;
}

TEST(ComputeClosedDistanceAtPoint, CornerHoleBesideSolidAndSheetOnGridPlane_IsClosed) {
  // At a corner the segment to the neighbour is a cell edge: a closed face piece that holds it needs its four corners,
  // the neighbour among them, at the solid distance 0 or less, so the solid distance at the neighbour covers a sheet
  // (0 on the plane) as it covers a solid (below 0). The corner {2, 2, 2} widths has its +x neighbour on the plane
  // x = 3 widths.
  constexpr Vec3 kCorner = {.x = 2.0 * kCellWidth, .y = 2.0 * kCellWidth, .z = 2.0 * kCellWidth};
  const std::vector<std::function<double(Vec3)>> solids = {
      [](Vec3 position) {
        return (3.0 * kCellWidth) - position.x;
      },
      [](Vec3 position) {
        return std::abs(position.x - (3.0 * kCellWidth));
      },
  };
  for (std::size_t solid = 0; solid < solids.size(); ++solid) {
    const std::unique_ptr<WallCall> made =
        BuildWallCall(BuildEighthsScene({.x = 4, .y = 4, .z = 4}, ComputeOffsetAroundCorner), solids[solid]);
    ASSERT_NE(made, nullptr);
    const double plain_distance =
        ComputeDistanceByScan(made->fields[0], made->call.tables.frame, kHalfWidthRadius, kCorner, kDistanceCap);
    EXPECT_GT(plain_distance, 0.0) << solid;
    const DistanceResult closed = ComputeClosedAt(*made, kCorner);
    ASSERT_EQ(closed.error, PressureError::kNone) << solid;
    EXPECT_LT(closed.distance, 0.0) << solid;
    EXPECT_NEAR(closed.distance, FindLargestLiquidNeighbourByScan(*made, kCorner), kTolerance) << solid;
  }
}

TEST(ComputeIsWallNeighbour, CornersOnTheEdgeOfAClosedBox_AreWallsBeyondTheClosedSidesOnly) {
  // The walls of an open-top box on the grid edges. The corner {0, 2, 2} widths lies on the wall x = 0: its -x
  // neighbour is beyond the grid edge behind a closed face piece, a wall; its +x neighbour is inside the box, no wall.
  // The corner {2, 2, 4} widths lies on the open top: its +z neighbour is beyond an open edge, air.
  const contact::DomainBox box = {
      .low_corner = {.x = 0.0, .y = 0.0, .z = 0.0},
      .high_corner = {.x = 4 * kCellWidth, .y = 4 * kCellWidth, .z = 4 * kCellWidth},
  };
  const std::unique_ptr<WallCall> made =
      BuildWallCall(BuildEighthsScene({.x = 4, .y = 4, .z = 4}, ComputeOffsetOfBoxBesideEdge), [&box](Vec3 position) {
        return DistanceToOpenTopBox(position, &box);
      });
  ASSERT_NE(made, nullptr);
  const Vec3 on_wall = {.x = 0.0, .y = 2.0 * kCellWidth, .z = 2.0 * kCellWidth};
  const WallNeighbourResult beyond_wall = ComputeIsWallNeighbour(made->call, on_wall, 0, -kCellWidth);
  EXPECT_EQ(beyond_wall.error, PressureError::kNone);
  EXPECT_TRUE(beyond_wall.is_wall);
  const WallNeighbourResult inside_box = ComputeIsWallNeighbour(made->call, on_wall, 0, kCellWidth);
  EXPECT_EQ(inside_box.error, PressureError::kNone);
  EXPECT_FALSE(inside_box.is_wall);
  const Vec3 on_top = {.x = 2.0 * kCellWidth, .y = 2.0 * kCellWidth, .z = 4.0 * kCellWidth};
  const WallNeighbourResult beyond_top = ComputeIsWallNeighbour(made->call, on_top, 2, kCellWidth);
  EXPECT_EQ(beyond_top.error, PressureError::kNone);
  EXPECT_FALSE(beyond_top.is_wall);
}
// NOLINTEND(readability-function-cognitive-complexity)

// A call over the box grid's tables and one hand-made particle in block 0, for the steps. The arrays live in the test.
struct HandMadeCall {
  std::array<Vec3, 1> position{};
  std::array<particles::ParticleSizeLevel, 1> size_level{};
  std::array<std::uint64_t, kBoxBlockCount + 1> group_begin{};
  std::array<particles::ParticleFields, 1> fields{};
  std::array<std::uint8_t, 1> is_read{{1}};
  DistanceToSurfaceCall call{};
};

void BuildHandMadeCall(const grid::StaggeredGrid& staggered_grid, HandMadeCall& made) {
  made.group_begin.fill(1);
  made.group_begin[0] = 0;
  made.fields[0].cell_blocks = staggered_grid.all_blocks();
  made.fields[0].particle_count = 1;
  made.fields[0].position = made.position.data();
  made.fields[0].size_level = made.size_level.data();
  made.fields[0].group_begin = made.group_begin.data();
  made.call.tables = staggered_grid.tables(RunOn::kCpu);
  made.call.blocks = staggered_grid.all_blocks();
  made.call.fields = made.fields.data();
  made.call.is_read = made.is_read.data();
  made.call.material_count = 1;
  made.call.particle_radius_in_cell_widths = kHalfWidthRadius;
  made.call.largest_particle_radius = kHalfWidthRadius * kCellWidth;
}

TEST(DistanceToSurfaceSteps, PrivateForm_PositionOutsideGrid_IsInternalFault) {
  const auto test_grid = BuildBoxGrid(RunOn::kCpu, {}, kCellWidth, {.x = 8, .y = 8, .z = 8});
  ASSERT_TRUE(test_grid.has_value());
  HandMadeCall made;
  BuildHandMadeCall(test_grid->grid, made);

  // The first place of a ninth block: a block the grid of 8 does not have.
  EXPECT_EQ(ComputeCornerDistanceAt(made.call, kBoxCornerPlaceCount).error, PressureError::kInternalFault);
  EXPECT_EQ(ComputeCentreDistanceAt(made.call, kBoxCellPlaceCount).error, PressureError::kInternalFault);
  EXPECT_EQ(ComputeCellMomentsAt(made.call, kBoxCellPlaceCount).error, PressureError::kInternalFault);
  EXPECT_EQ(ComputeCurvatureValueAt(made.call, kBoxCellPlaceCount, 0).error, PressureError::kInternalFault);
}

TEST(DistanceToSurfaceSteps, ParticleSizeLevelPastTheLimit_IsBadInput) {
  const auto test_grid = BuildBoxGrid(RunOn::kCpu, {}, kCellWidth, {.x = 8, .y = 8, .z = 8});
  ASSERT_TRUE(test_grid.has_value());
  HandMadeCall made;
  made.size_level[0] = static_cast<particles::ParticleSizeLevel>(grid::kMaxSizeLevels);
  BuildHandMadeCall(test_grid->grid, made);

  const DistanceResult result = ComputeDistanceAtPoint(made.call, {.x = 0.0, .y = 0.0, .z = 0.0}, kDistanceCap);

  EXPECT_EQ(result.error, PressureError::kBadInput);
}

TEST(DistanceToSurfaceSteps, ParticlePositionNotFinite_IsNotFinite) {
  const auto test_grid = BuildBoxGrid(RunOn::kCpu, {}, kCellWidth, {.x = 8, .y = 8, .z = 8});
  ASSERT_TRUE(test_grid.has_value());
  HandMadeCall made;
  made.position[0] = {.x = std::numeric_limits<double>::quiet_NaN(), .y = 0.0, .z = 0.0};
  BuildHandMadeCall(test_grid->grid, made);

  const DistanceResult result = ComputeDistanceAtPoint(made.call, {.x = 0.0, .y = 0.0, .z = 0.0}, kDistanceCap);

  EXPECT_EQ(result.error, PressureError::kNotFinite);
}

TEST(DistanceToSurfaceSteps, ParticleAtTheOrigin_GivesDistanceMinusRadius) {
  const auto test_grid = BuildBoxGrid(RunOn::kCpu, {}, kCellWidth, {.x = 8, .y = 8, .z = 8});
  ASSERT_TRUE(test_grid.has_value());
  HandMadeCall made;
  BuildHandMadeCall(test_grid->grid, made);
  made.call.particle_radius_in_cell_widths = kQuarterWidthRadius;
  made.call.largest_particle_radius = kQuarterWidthRadius * kCellWidth;

  // The particle is at {0, 0, 0} m, of size level 0: radius 0.25 x 0.05 m = 0.0125 m. A point 0.1 m away is 0.0875 m
  // from the ball, below the cap of 0.1 m; a point 0.3 m away is above the cap.
  const DistanceResult near_result = ComputeDistanceAtPoint(made.call, {.x = 0.1, .y = 0.0, .z = 0.0}, kDistanceCap);
  const DistanceResult capped = ComputeDistanceAtPoint(made.call, {.x = 0.3, .y = 0.0, .z = 0.0}, kDistanceCap);

  ASSERT_EQ(near_result.error, PressureError::kNone);
  EXPECT_NEAR(near_result.distance, 0.0875, kTolerance);
  ASSERT_EQ(capped.error, PressureError::kNone);
  EXPECT_EQ(capped.distance, kDistanceCap);
}

TEST(DistanceToSurfaceSteps, FailureKeys_OrderByPassPlaceAndDetail) {
  constexpr std::uint64_t kPassShift = 56;
  EXPECT_EQ(ComputeDistanceFailureKey(kPassCorners, 7, 0), (std::uint64_t{1} << kPassShift) | 7U);
  EXPECT_EQ(ComputeDistanceFailureKey(kPassCentres, 7, 0), (std::uint64_t{2} << kPassShift) | 7U);
  // 19 details per place for the values of a record (the centre, then the 18 points): item = 5 x 19 + 18.
  EXPECT_EQ(ComputeDistanceFailureKey(kPassCurvaturePoints, 5, 18), (std::uint64_t{3} << kPassShift) | 113U);
  EXPECT_LT(
      ComputeDistanceFailureKey(kPassCurvaturePoints, 5, 18),
      ComputeDistanceFailureKey(kPassCurvaturePoints, 6, 0)
  );
  // A detail past the 19 is no key.
  EXPECT_EQ(ComputeDistanceFailureKey(kPassCurvaturePoints, 5, 19), kInternalFaultFailureKey);
  // The moments pass, one detail for each cell place, comes after the size level check and orders by place.
  EXPECT_EQ(ComputeDistanceFailureKey(kPassCellMoments, 7, 0), (std::uint64_t{5} << kPassShift) | 7U);
  EXPECT_EQ(ComputeDistanceFailureKey(kPassCellMoments, 7, 1), kInternalFaultFailureKey);
  EXPECT_EQ(ComputeDistanceFailureKey(kPassCorners, 5, 1), kInternalFaultFailureKey);
}

}  // namespace
}  // namespace fluidity::pressure
