#include "fluidity/transfer/testing/transfer_scenes.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <ranges>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/particles/group_particles_by_block.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/particles_try.h"
#include "fluidity/particles/testing/particles_support.h"
#include "fluidity/transfer/cells_from_particles.h"
#include "fluidity/transfer/face_value_types.h"
#include "fluidity/transfer/grid_from_particles.h"
#include "fluidity/transfer/grid_snapshot.h"
#include "fluidity/transfer/material_set.h"
#include "fluidity/transfer/solids_at_faces.h"
#include "fluidity/transfer/transfer_arrays.h"
#include "fluidity/transfer/transfer_error.h"

namespace fluidity::transfer {
namespace {

using contact::SolidSide;

constexpr double kPlaneTolerance = 1e-9;  // m. Face centres are within rounding of their plane.

std::uint32_t ComputeBlockCount(const grid::TestGrid& test_grid) {
  return test_grid.grid.counts().cell_blocks;
}

// Reads every place of the bound part of `values` to the CPU.
template <typename Value, int kPlacesPerBlock>
std::vector<Value> ReadAll(const grid::GridValues<Value, kPlacesPerBlock>& values) {
  std::vector<Value> everything(std::size_t{values.block_count()} * kPlacesPerBlock);
  const std::expected<void, grid::GridFailure> read = grid::ReadValues(values, everything);
  EXPECT_TRUE(read.has_value());
  return everything;
}

// A face place that holds a face piece, with its centre and axis.
struct FacePiece {
  std::size_t place;
  Vec3 position;
  Axis axis;
};

std::vector<FacePiece> BuildFacePieces(const grid::StaggeredGrid& staggered_grid) {
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  std::vector<FacePiece> pieces;
  const std::size_t place_count = std::size_t{tables.block_count} * grid::kFacePlacesPerBlock;
  for (std::size_t place = 0; place < place_count; ++place) {
    if (tables.face_piece_kinds[place] == grid::FacePieceKind::kNotAPiece) {
      continue;
    }
    const grid::FacePlaceIndex face = {.value = static_cast<std::uint32_t>(place)};
    pieces.push_back({.place = place, .position = grid::ComputeFacePosition(tables, face), .axis = grid::ToAxis(face)});
  }
  return pieces;
}

TEST(BuildUniformGrid, Has27Blocks) {
  const auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  EXPECT_EQ(ComputeBlockCount(*uniform), 27U);
  EXPECT_EQ(uniform->grid.counts().active_cells, 1728U);
  EXPECT_EQ(uniform->grid.max_cell_blocks(), particles::kTestGridCellBlocks);
}

// The number of cell blocks that hold at least one active cell.
std::uint32_t ComputeBlockCountWithActiveCells(const grid::StaggeredGrid& staggered_grid) {
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  std::uint32_t blocks_with_active_cells = 0;
  for (std::uint32_t block = 0; block < tables.block_count; ++block) {
    bool has_active_cell = false;
    for (int place = 0; place < grid::kCellPlacesPerBlock; ++place) {
      const std::size_t index = (std::size_t{block} * grid::kCellPlacesPerBlock) + static_cast<std::size_t>(place);
      has_active_cell = has_active_cell || tables.cell_states[index] == grid::CellState::kActive;
    }
    blocks_with_active_cells += has_active_cell ? 1 : 0;
  }
  return blocks_with_active_cells;
}

// The 64 size-level-0 cells that cover x in [0.8, 1.6) m are split, so they sit in a size-level-0 block of their own
// that holds no active cell: the grid keeps 10 cell blocks, 9 of them with active cells (1 of size level 0, 8 of size
// level 1).
TEST(BuildSizeStepGrid, HasTwoLevelsAndNineBlocks) {
  const auto size_step = BuildSizeStepGrid(RunOn::kCpu);
  ASSERT_TRUE(size_step.has_value());
  EXPECT_EQ(size_step->grid.counts().active_cells_per_size_level[0], 64U);
  EXPECT_EQ(size_step->grid.counts().active_cells_per_size_level[1], 512U);
  EXPECT_EQ(ComputeBlockCountWithActiveCells(size_step->grid), 9U);
  EXPECT_EQ(ComputeBlockCount(*size_step), 10U);
}

TEST(BuildOneLayerGrid, Has9BlocksAllInZCell5) {
  const auto one_layer = BuildOneLayerGrid(RunOn::kCpu);
  ASSERT_TRUE(one_layer.has_value());
  EXPECT_EQ(ComputeBlockCount(*one_layer), 9U);
  EXPECT_EQ(one_layer->grid.counts().active_cells, 144U);
}

// The layer is the z cell 5, z in [0.5, 0.6) m: no face centre lies outside [0.5, 0.6] m.
TEST(BuildOneLayerGrid, EveryFaceLiesInZCell5) {
  const auto one_layer = BuildOneLayerGrid(RunOn::kCpu);
  ASSERT_TRUE(one_layer.has_value());
  const std::vector<FacePiece> pieces = BuildFacePieces(one_layer->grid);
  ASSERT_FALSE(pieces.empty());
  const auto [lowest, highest] = std::ranges::minmax(pieces | std::views::transform([](const FacePiece& piece) {
                                                       return piece.position.z;
                                                     }));
  EXPECT_NEAR(lowest, 0.5, kPlaneTolerance);
  EXPECT_NEAR(highest, 0.6, kPlaneTolerance);
}

// A spec with no rest volume of its own, so the build gives it mass / 1000.
ParticleSpec BuildSpec(Vec3 position, double mass, std::size_t material_index) {
  return {.position = position, .mass = mass, .material_index = material_index};
}

// Two materials and six specs listed with the materials interleaved. Cell A is x in [0.3, 0.4) and cell B is
// x in [0.5, 0.6), both at y and z in [0.3, 0.4): different cell blocks, A before B. The add order is material 0 first:
//   listed 0 (material 0, cell B) id 1   listed 2 (material 0, cell A) id 2   listed 4 (material 0, cell A) id 3
//   listed 1 (material 1, cell A) id 4   listed 3 (material 1, cell B) id 5   listed 5 (material 1, cell A) id 6
// Grouped by cell block, then cell place, then id: material 0 holds ids 2, 3, 1 and material 1 holds ids 4, 6, 5.
std::vector<ParticleSpec> BuildSixSpecs() {
  const contact::PlateSide along{.plate_id = kPlateId, .side = SolidSide::kAlongNormal};
  const contact::PlateSide against{.plate_id = kPlateId, .side = SolidSide::kAgainstNormal};
  std::vector<ParticleSpec> specs = {
      BuildSpec({.x = 0.55, .y = 0.35, .z = 0.35}, 1, 0),
      BuildSpec({.x = 0.35, .y = 0.35, .z = 0.35}, 2, 1),
      BuildSpec({.x = 0.36, .y = 0.35, .z = 0.35}, 3, 0),
      BuildSpec({.x = 0.56, .y = 0.35, .z = 0.35}, 4, 1),
      BuildSpec({.x = 0.34, .y = 0.35, .z = 0.35}, 5, 0),
      BuildSpec({.x = 0.37, .y = 0.35, .z = 0.35}, 6, 1),
  };
  specs[1].plate_side = along;
  specs[2].flags = particles::kHasOwnMotion;
  specs[3].plate_side = against;
  return specs;
}

constexpr std::array<SceneMaterialKind, 2> kPlainThenPlateSide = {
    SceneMaterialKind::kPlainLiquid,
    SceneMaterialKind::kLiquidWithPlateSide,
};

// The values of one material in grouped order.
struct GroupedMaterial {
  std::vector<std::uint64_t> ids;
  std::vector<double> mass;
  std::vector<double> position_x;
  std::vector<double> rest_volume;
  std::vector<std::uint8_t> flags;
  std::vector<int> size_level;
  std::vector<contact::PlateSide> plate_side;  // Empty when the material carries none.
  friend bool operator==(const GroupedMaterial&, const GroupedMaterial&) = default;
};

GroupedMaterial ReadGroupedMaterial(
    const SceneParticles& scene_particles,
    const grid::StaggeredGrid& staggered_grid,
    std::size_t material
) {
  const auto fields =
      particles::BuildFieldsToRead(scene_particles.particles_try, material, staggered_grid.all_blocks());
  EXPECT_TRUE(fields.has_value());
  GroupedMaterial grouped;
  if (!fields.has_value()) {
    return grouped;
  }
  for (std::size_t particle = 0; particle < fields->particle_count; ++particle) {
    grouped.ids.push_back(fields->id[particle]);
    grouped.mass.push_back(fields->mass[particle]);
    grouped.position_x.push_back(fields->position[particle].x);
    grouped.rest_volume.push_back(fields->rest_volume[particle]);
    grouped.flags.push_back(fields->flags[particle]);
    grouped.size_level.push_back(static_cast<int>(fields->size_level[particle]));
    if (fields->plate_side != nullptr) {
      grouped.plate_side.push_back(fields->plate_side[particle]);
    }
  }
  return grouped;
}

// The velocity for the next step of each particle of one material in grouped order, as x, y, z for each in turn.
std::vector<double> ReadVelocityValues(
    const SceneParticles& scene_particles,
    const grid::StaggeredGrid& staggered_grid,
    std::size_t material
) {
  const auto fields =
      particles::BuildFieldsToRead(scene_particles.particles_try, material, staggered_grid.all_blocks());
  EXPECT_TRUE(fields.has_value());
  std::vector<double> values;
  if (!fields.has_value()) {
    return values;
  }
  for (std::size_t particle = 0; particle < fields->particle_count; ++particle) {
    values.push_back(fields->velocity.for_next_step[particle].x);
    values.push_back(fields->velocity.for_next_step[particle].y);
    values.push_back(fields->velocity.for_next_step[particle].z);
  }
  return values;
}

constexpr std::uint8_t kDefaultFlags = particles::kCarriesFittedChange | particles::kHasOwnMotion;

TEST(BuildSceneParticles, TwoMaterials_IdsFollowAddOrderAndGroupByCellThenId) {
  const auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  const std::vector<ParticleSpec> specs = BuildSixSpecs();
  const auto materials = BuildSceneMaterials(kPlainThenPlateSide);
  const auto scene = BuildSceneParticles(RunOn::kCpu, uniform->grid, specs, materials);
  ASSERT_TRUE(scene.has_value());

  // Every value followed its id through the add, the grouping and the flag write. Listed 2 has its own flags.
  const GroupedMaterial expected_plain = {
      .ids = {2, 3, 1},
      .mass = {3, 5, 1},
      .position_x = {0.36, 0.34, 0.55},
      .rest_volume = {3.0 / 1000, 5.0 / 1000, 1.0 / 1000},
      .flags = {particles::kHasOwnMotion, kDefaultFlags, kDefaultFlags},
      .size_level = {0, 0, 0},
      .plate_side = {},
  };
  const GroupedMaterial expected_with_side = {
      .ids = {4, 6, 5},
      .mass = {2, 6, 4},
      .position_x = {0.35, 0.37, 0.56},
      .rest_volume = {2.0 / 1000, 6.0 / 1000, 4.0 / 1000},
      .flags = {kDefaultFlags, kDefaultFlags, kDefaultFlags},
      .size_level = {0, 0, 0},
      .plate_side = {
          {.plate_id = kPlateId, .side = SolidSide::kAlongNormal},
          {.plate_id = 0, .side = SolidSide::kNoPlate},
          {.plate_id = kPlateId, .side = SolidSide::kAgainstNormal},
      },
  };
  EXPECT_EQ(ReadGroupedMaterial(*scene, uniform->grid, 0), expected_plain);
  EXPECT_EQ(ReadGroupedMaterial(*scene, uniform->grid, 1), expected_with_side);
}

// The rest volume follows the mass set after the spec was made, and a rest volume the spec gives is kept.
TEST(BuildSceneParticles, RestVolume_FollowsTheMassUnlessGiven) {
  const auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  ParticleSpec follows_mass = BuildSpec({.x = 0.35, .y = 0.35, .z = 0.35}, 1, 0);
  follows_mass.mass = 4;
  ParticleSpec copied = follows_mass;
  copied.position = {.x = 0.55, .y = 0.35, .z = 0.35};
  copied.mass = 8;
  ParticleSpec given = follows_mass;
  given.position = {.x = 0.75, .y = 0.35, .z = 0.35};
  given.rest_volume = 0.5;
  const std::vector<ParticleSpec> specs = {follows_mass, copied, given};
  const std::array<SceneMaterialKind, 1> kinds = {SceneMaterialKind::kPlainLiquid};
  const auto materials = BuildSceneMaterials(kinds);
  const auto scene = BuildSceneParticles(RunOn::kCpu, uniform->grid, specs, materials);
  ASSERT_TRUE(scene.has_value());
  const GroupedMaterial grouped = ReadGroupedMaterial(*scene, uniform->grid, 0);
  // Grouped by cell block: x 0.35, 0.55 and 0.75 are in cells 3, 5 and 7, in x order.
  EXPECT_EQ(grouped.mass, (std::vector<double>{4, 8, 4}));
  EXPECT_EQ(grouped.rest_volume, (std::vector<double>{4.0 / 1000, 8.0 / 1000, 0.5}));
}

// A material's limit is kTestMaxParticleCount, or its number of specs when that is larger.
TEST(BuildSceneParticles, ParticleLimit_IsTheTestLimitOrTheSpecCountWhenLarger) {
  const auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  const std::size_t many = particles::kTestMaxParticleCount + 1;
  std::vector<ParticleSpec> specs =
      BuildCloud(static_cast<int>(many), {.x = 0.3, .y = 0.3, .z = 0.3}, {.x = 0.9, .y = 0.9, .z = 0.9});
  specs.push_back(BuildSpec({.x = 0.35, .y = 0.35, .z = 0.35}, 1, 1));
  const auto materials = BuildSceneMaterials(kPlainThenPlateSide);
  const auto scene = BuildSceneParticles(RunOn::kCpu, uniform->grid, specs, materials);
  ASSERT_TRUE(scene.has_value());
  EXPECT_EQ(scene->owner->particles.material(0).max_particle_count, many);
  EXPECT_EQ(scene->owner->particles.material(1).max_particle_count, particles::kTestMaxParticleCount);
  EXPECT_EQ(scene->particles_try.particle_count(0), many);
}

TEST(BuildSceneParticles, Gpu_IsRunOnCallFailed) {
  const auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  const auto materials = BuildSceneMaterials(kPlainThenPlateSide);
  const auto scene = BuildSceneParticles(RunOn::kGpu, uniform->grid, {}, materials);
  ASSERT_FALSE(scene.has_value());
  EXPECT_EQ(scene.error().error, particles::ParticlesError::kRunOnCallFailed);
}

TEST(BuildSceneParticles, MaterialIndexPastTheList_IsBadInput) {
  const auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  const auto materials = BuildSceneMaterials(kPlainThenPlateSide);
  const std::vector<ParticleSpec> specs = {BuildSpec({.x = 0.35, .y = 0.35, .z = 0.35}, 1, 2)};
  const auto scene = BuildSceneParticles(RunOn::kCpu, uniform->grid, specs, materials);
  ASSERT_FALSE(scene.has_value());
  EXPECT_EQ(scene.error().error, particles::ParticlesError::kBadInput);
}

TEST(ApplyVelocityToParticle, AfterGrouping_KeepsTheGrouping) {
  const auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  const std::vector<ParticleSpec> specs = BuildSixSpecs();
  const auto materials = BuildSceneMaterials(kPlainThenPlateSide);
  auto scene = BuildSceneParticles(RunOn::kCpu, uniform->grid, specs, materials);
  ASSERT_TRUE(scene.has_value());

  ASSERT_TRUE(ApplyVelocityToParticle(*scene, uniform->grid, 6, {.x = 1, .y = 2, .z = 3}).has_value());
  EXPECT_TRUE(particles::CheckGrouping(scene->particles_try, uniform->grid, {.max_move_since_grouped = 0}).has_value());
  // Id 6 is the second particle of material 1; every other velocity is still zero.
  const std::vector<double> expected_velocity = {0, 0, 0, 1, 2, 3, 0, 0, 0};
  EXPECT_EQ(ReadVelocityValues(*scene, uniform->grid, 1), expected_velocity);
  EXPECT_EQ(ReadGroupedMaterial(*scene, uniform->grid, 1).ids, (std::vector<std::uint64_t>{4, 6, 5}));
}

// Id 6 changes and the nonzero velocities of ids 4 and 5 stay: a write must copy the other particles' values over.
TEST(ApplyVelocityToParticle, OtherParticlesKeepTheirNonzeroVelocities) {
  const auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  std::vector<ParticleSpec> specs = BuildSixSpecs();
  specs[1].velocity = {.x = 1, .y = 2, .z = 3};  // Id 4.
  specs[3].velocity = {.x = 4, .y = 5, .z = 6};  // Id 5.
  specs[5].velocity = {.x = 7, .y = 8, .z = 9};  // Id 6.
  const auto materials = BuildSceneMaterials(kPlainThenPlateSide);
  auto scene = BuildSceneParticles(RunOn::kCpu, uniform->grid, specs, materials);
  ASSERT_TRUE(scene.has_value());
  // Material 1 in grouped order holds the ids 4, 6, 5.
  const std::vector<double> before = {1, 2, 3, 7, 8, 9, 4, 5, 6};
  EXPECT_EQ(ReadVelocityValues(*scene, uniform->grid, 1), before);

  ASSERT_TRUE(ApplyVelocityToParticle(*scene, uniform->grid, 6, {.x = 10, .y = 20, .z = 30}).has_value());
  const std::vector<double> after = {1, 2, 3, 10, 20, 30, 4, 5, 6};
  EXPECT_EQ(ReadVelocityValues(*scene, uniform->grid, 1), after);
}

TEST(ApplyVelocityToParticle, UnknownId_IsBadInput) {
  const auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  const std::vector<ParticleSpec> specs = BuildSixSpecs();
  const auto materials = BuildSceneMaterials(kPlainThenPlateSide);
  auto scene = BuildSceneParticles(RunOn::kCpu, uniform->grid, specs, materials);
  ASSERT_TRUE(scene.has_value());
  const auto applied = ApplyVelocityToParticle(*scene, uniform->grid, 7, {.x = 1, .y = 0, .z = 0});
  ASSERT_FALSE(applied.has_value());
  EXPECT_EQ(applied.error().error, particles::ParticlesError::kBadInput);
}

TEST(ApplyPositionToParticle, OneUlpMove_BreaksTheGroupingCheck) {
  const auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  const std::vector<ParticleSpec> specs = BuildSixSpecs();
  const auto materials = BuildSceneMaterials(kPlainThenPlateSide);
  auto scene = BuildSceneParticles(RunOn::kCpu, uniform->grid, specs, materials);
  ASSERT_TRUE(scene.has_value());
  const double moved_x = std::nextafter(0.36, 1.0);
  ASSERT_TRUE(ApplyPositionToParticle(*scene, uniform->grid, 2, {.x = moved_x, .y = 0.35, .z = 0.35}).has_value());
  EXPECT_EQ(ReadGroupedMaterial(*scene, uniform->grid, 0).position_x[0], moved_x);
  EXPECT_FALSE(
      particles::CheckGrouping(scene->particles_try, uniform->grid, {.max_move_since_grouped = 0}).has_value()
  );
}

// The positions of the specs as x, y, z for each in turn.
std::vector<double> ToPositionValues(const std::vector<ParticleSpec>& specs) {
  std::vector<double> values;
  for (const ParticleSpec& spec : specs) {
    values.push_back(spec.position.x);
    values.push_back(spec.position.y);
    values.push_back(spec.position.z);
  }
  return values;
}

bool ComputeIsInBox(const ParticleSpec& spec, Vec3 low, Vec3 high) {
  const Vec3 position = spec.position;
  const bool is_in_x = position.x >= low.x && position.x < high.x;
  const bool is_in_y = position.y >= low.y && position.y < high.y;
  const bool is_in_z = position.z >= low.z && position.z < high.z;
  return is_in_x && is_in_y && is_in_z;
}

TEST(BuildCloud, TwoCalls_SamePositions) {
  const Vec3 low = {.x = 0.3, .y = 0.4, .z = 0.5};
  const Vec3 high = {.x = 0.9, .y = 0.8, .z = 0.7};
  const std::vector<ParticleSpec> first = BuildCloud(8, low, high);
  const std::vector<ParticleSpec> second = BuildCloud(8, low, high);
  ASSERT_EQ(first.size(), 8U);
  EXPECT_EQ(ToPositionValues(first), ToPositionValues(second));
  EXPECT_TRUE(std::ranges::all_of(first, [&](const ParticleSpec& spec) {
    return ComputeIsInBox(spec, low, high);
  }));
  EXPECT_TRUE(std::ranges::all_of(first, [](const ParticleSpec& spec) {
    return spec.mass == 0.125e-3;
  }));

  // The first particle takes the first three draws of the generator, x, y and z in turn.
  particles::SplitMix64 generator{.state = particles::kTestSeed};
  const double x_unit = particles::ComputeNextUnitDouble(generator);
  const double y_unit = particles::ComputeNextUnitDouble(generator);
  const double z_unit = particles::ComputeNextUnitDouble(generator);
  const std::vector<double> expected_first_position = {
      low.x + ((high.x - low.x) * x_unit),
      low.y + ((high.y - low.y) * y_unit),
      low.z + ((high.z - low.z) * z_unit),
  };
  const std::vector<double> positions = ToPositionValues(first);
  EXPECT_EQ((std::vector<double>{positions[0], positions[1], positions[2]}), expected_first_position);
  EXPECT_NE(positions[0], positions[3]);
}

// A scene with no particle, for the tests of the arrays and the solids.
struct EmptyScene {
  SceneParticles scene_particles;
  SceneArrays scene_arrays;
};

std::expected<EmptyScene, TransferFailure> BuildEmptyScene(
    const grid::StaggeredGrid& staggered_grid,
    std::uint32_t ingredient_count,
    FilledFromSolved filled_from_solved
) {
  const std::array<SceneMaterialKind, 2> kinds = {SceneMaterialKind::kPlainLiquid, SceneMaterialKind::kMixtureOfThree};
  const auto materials = BuildSceneMaterials(kinds);
  auto scene_particles = BuildSceneParticles(RunOn::kCpu, staggered_grid, {}, materials);
  if (!scene_particles.has_value()) {
    return std::unexpected(TransferFailure{.error = TransferError::kInternalFault});
  }
  auto scene_arrays = BuildSceneArrays(
      RunOn::kCpu,
      scene_particles->owner->particles,
      staggered_grid,
      ingredient_count,
      filled_from_solved
  );
  if (!scene_arrays.has_value()) {
    return std::unexpected(scene_arrays.error());
  }
  return EmptyScene{.scene_particles = std::move(*scene_particles), .scene_arrays = std::move(*scene_arrays)};
}

// Where an X face lies against the plate at x = 0.6 m.
enum class PlaneRegion : std::uint8_t {
  kOnPlane,
  kBefore,
  kAfter,
  kElsewhere,
};

PlaneRegion FindPlaneRegion(const FacePiece& piece) {
  if (piece.axis != Axis::kX) {
    return PlaneRegion::kElsewhere;
  }
  if (std::abs(piece.position.x - 0.6) < kPlaneTolerance) {
    return PlaneRegion::kOnPlane;
  }
  if (std::abs(piece.position.x - 0.5) < kPlaneTolerance) {
    return PlaneRegion::kBefore;
  }
  if (std::abs(piece.position.x - 0.7) < kPlaneTolerance) {
    return PlaneRegion::kAfter;
  }
  return PlaneRegion::kElsewhere;
}

// Whether the face's values are those the plate at x = 0.6 m gives to a face in `region`.
bool ComputeIsExpectedAtPlate(PlaneRegion region, std::uint8_t outside_solid, contact::PlateSide side) {
  switch (region) {
    case PlaneRegion::kOnPlane:
      return outside_solid == 0 && side == contact::PlateSide{};
    case PlaneRegion::kBefore:
      return outside_solid == 1 && side == contact::PlateSide{.plate_id = kPlateId, .side = SolidSide::kAgainstNormal};
    case PlaneRegion::kAfter:
      return outside_solid == 1 && side == contact::PlateSide{.plate_id = kPlateId, .side = SolidSide::kAlongNormal};
    case PlaneRegion::kElsewhere:
      break;
  }
  return true;
}

struct PlateFaceSummary {
  int faces_on_plane = 0;
  int faces_before_plane = 0;
  int faces_after_plane = 0;
  int faces_inside = 0;  // Over every face, of every axis.
  int faces_with_wrong_values = 0;
  friend bool operator==(const PlateFaceSummary&, const PlateFaceSummary&) = default;
};

PlateFaceSummary
ComputePlateFaceSummary(const grid::StaggeredGrid& staggered_grid, const SolidsAtFaces& solids_at_faces) {
  const std::vector<std::uint8_t> outside_solid = ReadAll(solids_at_faces.outside_solid);
  const std::vector<contact::PlateSide> side = ReadAll(solids_at_faces.side);
  PlateFaceSummary summary;
  for (const FacePiece& piece : BuildFacePieces(staggered_grid)) {
    const PlaneRegion region = FindPlaneRegion(piece);
    summary.faces_on_plane += region == PlaneRegion::kOnPlane ? 1 : 0;
    summary.faces_before_plane += region == PlaneRegion::kBefore ? 1 : 0;
    summary.faces_after_plane += region == PlaneRegion::kAfter ? 1 : 0;
    summary.faces_inside += outside_solid[piece.place] == 0 ? 1 : 0;
    summary.faces_with_wrong_values +=
        ComputeIsExpectedAtPlate(region, outside_solid[piece.place], side[piece.place]) ? 0 : 1;
  }
  return summary;
}

TEST(ApplySolidsAtFaces, PlateAtX_XFacesOnThePlaneAreInsideTheSolid) {
  const auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  auto scene = BuildEmptyScene(uniform->grid, 3, FilledFromSolved::kKept);
  ASSERT_TRUE(scene.has_value());
  SolidsAtFaces& solids_at_faces = scene->scene_arrays.solids_at_start;

  const std::array<contact::Solid, 1> solids = {PlateAtX(0.6)};
  ASSERT_TRUE(ApplySolidsAtFaces(solids_at_faces, uniform->grid, solids, 0.25).has_value());
  EXPECT_EQ(solids_at_faces.time, 0.25);
  EXPECT_EQ(solids_at_faces.grid_version.value, uniform->grid.version().value);

  // 144 X faces lie on each of the three planes. No Y or Z face centre is within 0.01 m of the plate, so 144 faces
  // are inside it in all.
  const PlateFaceSummary expected = {
      .faces_on_plane = 144,
      .faces_before_plane = 144,
      .faces_after_plane = 144,
      .faces_inside = 144,
      .faces_with_wrong_values = 0,
  };
  EXPECT_EQ(ComputePlateFaceSummary(uniform->grid, solids_at_faces), expected);
}

// An empty scene on `staggered_grid` whose solids_at_start holds `solids` at `elapsed` seconds.
std::expected<EmptyScene, TransferFailure> BuildSceneWithSolids(
    const grid::StaggeredGrid& staggered_grid,
    std::span<const contact::Solid> solids,
    double elapsed
) {
  auto scene = BuildEmptyScene(staggered_grid, 3, FilledFromSolved::kKept);
  if (!scene.has_value()) {
    return scene;
  }
  const std::expected<void, grid::GridFailure> applied =
      ApplySolidsAtFaces(scene->scene_arrays.solids_at_start, staggered_grid, solids, elapsed);
  if (!applied.has_value()) {
    return std::unexpected(TransferFailure{.error = TransferError::kInternalFault});
  }
  return scene;
}

// The side a face at height `height` m above the plane of a plate has: within 0.2 m (twice the cell width) of the
// plate's surface it has the side it lies on, and inside the plate or farther out it has none.
contact::PlateSide ComputeExpectedPlateSide(double height) {
  const double distance_to_surface = std::abs(height) - 0.01;
  if (distance_to_surface <= 0 || distance_to_surface > 0.2) {
    return {};
  }
  return {.plate_id = kPlateId, .side = height < 0 ? SolidSide::kAgainstNormal : SolidSide::kAlongNormal};
}

struct PlateAtYSummary {
  int faces_inside = 0;
  int faces_against = 0;
  int faces_along = 0;
  int faces_with_wrong_values = 0;
};

PlateAtYSummary
ComputePlateAtYSummary(const grid::StaggeredGrid& staggered_grid, const SolidsAtFaces& solids_at_faces) {
  const std::vector<std::uint8_t> outside_solid = ReadAll(solids_at_faces.outside_solid);
  const std::vector<contact::PlateSide> side = ReadAll(solids_at_faces.side);
  PlateAtYSummary summary;
  for (const FacePiece& piece : BuildFacePieces(staggered_grid)) {
    const double height = piece.position.y - 0.4;
    const bool is_inside = std::abs(height) <= 0.01;
    summary.faces_inside += outside_solid[piece.place] == 0 ? 1 : 0;
    summary.faces_against += side[piece.place].side == SolidSide::kAgainstNormal ? 1 : 0;
    summary.faces_along += side[piece.place].side == SolidSide::kAlongNormal ? 1 : 0;
    const bool is_right =
        (outside_solid[piece.place] == 0) == is_inside && side[piece.place] == ComputeExpectedPlateSide(height);
    summary.faces_with_wrong_values += is_right ? 0 : 1;
  }
  return summary;
}

// PlateAtY(0.4) cuts the Y faces on the plane y = 0.4 m, and gives the faces on each side of it their side.
TEST(ApplySolidsAtFaces, PlateAtY_FacesFollowThePlaneY) {
  const auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  const std::array<contact::Solid, 1> solids = {PlateAtY(0.4)};
  const auto scene = BuildSceneWithSolids(uniform->grid, solids, 0.0);
  ASSERT_TRUE(scene.has_value());
  const PlateAtYSummary summary = ComputePlateAtYSummary(uniform->grid, scene->scene_arrays.solids_at_start);
  EXPECT_EQ(summary.faces_with_wrong_values, 0);
  EXPECT_EQ(summary.faces_inside, 144);
  EXPECT_TRUE(summary.faces_against > 0 && summary.faces_along > 0);
}

struct SearchDistanceSummary {
  int size_level_0_faces_with_side = 0;
  int size_level_0_faces_without_side = 0;
  int size_level_1_faces_with_side = 0;
  int size_level_1_faces_without_side = 0;
};

// Counts the faces 0.29 m from the plate's surface in the size-level-0 block (x = 0.3 m) and the faces at least 0.24 m
// from it in a size-level-1 block (x above 0.85 m), by whether they have a side.
SearchDistanceSummary
ComputeSearchDistanceSummary(const grid::StaggeredGrid& staggered_grid, const SolidsAtFaces& solids_at_faces) {
  const std::vector<contact::PlateSide> side = ReadAll(solids_at_faces.side);
  SearchDistanceSummary summary;
  for (const FacePiece& piece : BuildFacePieces(staggered_grid)) {
    const bool has_side = side[piece.place].side != SolidSide::kNoPlate;
    const bool is_in_size_level_0_at_0p3 = std::abs(piece.position.x - 0.3) < kPlaneTolerance;
    const bool is_in_size_level_1 = piece.position.x > 0.85;
    summary.size_level_0_faces_with_side += is_in_size_level_0_at_0p3 && has_side ? 1 : 0;
    summary.size_level_0_faces_without_side += is_in_size_level_0_at_0p3 && !has_side ? 1 : 0;
    summary.size_level_1_faces_with_side += is_in_size_level_1 && has_side ? 1 : 0;
    summary.size_level_1_faces_without_side += is_in_size_level_1 && !has_side ? 1 : 0;
  }
  return summary;
}

// The search distance is twice the cell width of the face's own cell block: 0.4 m for size-level-0 faces and 0.2 m for
// size-level-1 faces. A face 0.3 m from PlateAtX(0.6) has a side in a size-level-0 block and none in a size-level-1
// block.
TEST(ApplySolidsAtFaces, SizeStepGrid_SearchDistanceFollowsTheFacesOwnCellWidth) {
  const auto size_step = BuildSizeStepGrid(RunOn::kCpu);
  ASSERT_TRUE(size_step.has_value());
  const std::array<contact::Solid, 1> solids = {PlateAtX(0.6)};
  const auto scene = BuildSceneWithSolids(size_step->grid, solids, 0.0);
  ASSERT_TRUE(scene.has_value());
  const SearchDistanceSummary summary =
      ComputeSearchDistanceSummary(size_step->grid, scene->scene_arrays.solids_at_start);
  EXPECT_GT(summary.size_level_0_faces_with_side, 0);
  EXPECT_EQ(summary.size_level_0_faces_without_side, 0);
  EXPECT_GT(summary.size_level_1_faces_without_side, 0);
  EXPECT_EQ(summary.size_level_1_faces_with_side, 0);
}

struct MovingPlateSummary {
  int faces_inside = 0;
  int faces_with_wrong_inside = 0;
  int faces_moving_at_1 = 0;
};

// Against a plate whose middle plane is x = 0.8 m.
MovingPlateSummary
ComputeMovingPlateSummary(const grid::StaggeredGrid& staggered_grid, const SolidsAtFaces& solids_at_faces) {
  const std::vector<std::uint8_t> outside_solid = ReadAll(solids_at_faces.outside_solid);
  const std::vector<contact::SolidVelocitySample> solid_velocity = ReadAll(solids_at_faces.solid_velocity);
  MovingPlateSummary summary;
  for (const FacePiece& piece : BuildFacePieces(staggered_grid)) {
    const bool is_inside = std::abs(piece.position.x - 0.8) <= 0.01;
    const contact::SolidVelocitySample& at_face = solid_velocity[piece.place];
    summary.faces_inside += outside_solid[piece.place] == 0 ? 1 : 0;
    summary.faces_with_wrong_inside += (outside_solid[piece.place] == 0) == is_inside ? 0 : 1;
    summary.faces_moving_at_1 += at_face.has_solid && at_face.solid_velocity.x == 1.0 ? 1 : 0;
  }
  return summary;
}

// A plate moving at 1 m/s along x is at x = 0.8 m after 0.2 s: the faces on the plane x = 0.8 m are inside it and the
// faces on x = 0.6 m are not.
TEST(ApplySolidsAtFaces, MovingPlate_UsesTheElapsedTime) {
  const auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  contact::Solid plate = PlateAtX(0.6);
  plate.motion.linear_velocity = {.x = 1, .y = 0, .z = 0};
  const std::array<contact::Solid, 1> solids = {plate};
  const auto scene = BuildSceneWithSolids(uniform->grid, solids, 0.2);
  ASSERT_TRUE(scene.has_value());
  const MovingPlateSummary summary = ComputeMovingPlateSummary(uniform->grid, scene->scene_arrays.solids_at_start);
  EXPECT_EQ(summary.faces_inside, 144);
  EXPECT_EQ(summary.faces_with_wrong_inside, 0);
  EXPECT_GT(summary.faces_moving_at_1, 0);
}

struct FloorFaceSummary {
  int faces_total = 0;
  int faces_inside = 0;
  int faces_with_solid = 0;
  int faces_on_the_wrong_side = 0;  // Against the independent height above the plane.
  int faces_with_motion = 0;
};

FloorFaceSummary
ComputeFloorFaceSummary(const grid::StaggeredGrid& staggered_grid, const SolidsAtFaces& solids_at_faces) {
  const std::vector<std::uint8_t> outside_solid = ReadAll(solids_at_faces.outside_solid);
  const std::vector<contact::SolidVelocitySample> solid_velocity = ReadAll(solids_at_faces.solid_velocity);
  FloorFaceSummary summary;
  for (const FacePiece& piece : BuildFacePieces(staggered_grid)) {
    // The height of the centre above the plane through {0.6, 0.6, 0.25} with the normal {0.6, 0, 0.8}.
    const double height_along_normal = (0.6 * (piece.position.x - 0.6)) + (0.8 * (piece.position.z - 0.25));
    const std::uint8_t expected_outside_solid = height_along_normal <= 0 ? 0 : 1;
    ++summary.faces_total;
    summary.faces_inside += outside_solid[piece.place] == 0 ? 1 : 0;
    summary.faces_with_solid += solid_velocity[piece.place].has_solid ? 1 : 0;
    summary.faces_on_the_wrong_side += outside_solid[piece.place] == expected_outside_solid ? 0 : 1;
    summary.faces_with_motion += solid_velocity[piece.place].solid_velocity.x == 0.0 ? 0 : 1;
  }
  return summary;
}

TEST(ApplySolidsAtFaces, ObliqueFloor_InsideExactlyBelowThePlane) {
  const auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  auto scene = BuildEmptyScene(uniform->grid, 3, FilledFromSolved::kNotKept);
  ASSERT_TRUE(scene.has_value());
  const std::array<contact::Solid, 1> solids = {ObliqueFloor()};
  ASSERT_TRUE(ApplySolidsAtFaces(scene->scene_arrays.solids_at_end, uniform->grid, solids, 0.0).has_value());

  const FloorFaceSummary summary = ComputeFloorFaceSummary(uniform->grid, scene->scene_arrays.solids_at_end);
  EXPECT_EQ(summary.faces_on_the_wrong_side, 0);
  EXPECT_EQ(summary.faces_with_motion, 0);
  EXPECT_GT(summary.faces_inside, 0);
  // The faces just above the floor are within the search distance too, the faces high above it are not.
  EXPECT_GT(summary.faces_with_solid, summary.faces_inside);
  EXPECT_LT(summary.faces_with_solid, summary.faces_total);
}

contact::PlateSide ComputeSideByX(Vec3 position, Axis /*axis*/) {
  const bool is_along = position.x > 0.65;
  return {.plate_id = 9, .side = is_along ? SolidSide::kAlongNormal : SolidSide::kAgainstNormal};
}

int ComputeWrongSideFaceCount(const grid::StaggeredGrid& staggered_grid, const SolidsAtFaces& solids_at_faces) {
  const std::vector<std::uint8_t> outside_solid = ReadAll(solids_at_faces.outside_solid);
  const std::vector<contact::PlateSide> side = ReadAll(solids_at_faces.side);
  int faces_wrong = 0;
  for (const FacePiece& piece : BuildFacePieces(staggered_grid)) {
    const bool is_right =
        outside_solid[piece.place] == 1 && side[piece.place] == ComputeSideByX(piece.position, piece.axis);
    faces_wrong += is_right ? 0 : 1;
  }
  return faces_wrong;
}

TEST(ApplySolidsAtFacesByFunction, SidesFromTheFunction_AreWrittenForEveryFace) {
  const auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  auto scene = BuildEmptyScene(uniform->grid, 3, FilledFromSolved::kNotKept);
  ASSERT_TRUE(scene.has_value());
  SolidsAtFaces& solids_at_faces = scene->scene_arrays.solids_at_start;
  ASSERT_TRUE(ApplySolidsAtFacesByFunction(solids_at_faces, uniform->grid, 0.5, ComputeSideByX).has_value());
  EXPECT_EQ(solids_at_faces.time, 0.5);
  EXPECT_EQ(ComputeWrongSideFaceCount(uniform->grid, solids_at_faces), 0);
}

// What the arrays of a scene hold, to compare with the numbers a test writes by hand.
struct ArrayFacts {
  std::size_t material_count = 0;
  std::size_t max_particle_count = 0;
  std::vector<std::uint32_t> block_counts;  // The arrays bound to the grid, in the order of the members.
  std::uint32_t filled_from_solved_before_forces_room = 0;
  std::uint32_t filled_from_solved_after_pressure_room = 0;
  bool is_every_version_the_grids = false;
  std::uint64_t step_try = 0;
  std::uint32_t ingredient_count = 0;
  std::size_t ingredient_volume_size = 0;
  friend bool operator==(const ArrayFacts&, const ArrayFacts&) = default;
};

ArrayFacts ToArrayFacts(const SceneArrays& arrays, grid::GridVersion version) {
  const GridFromParticles& grid_from_particles = arrays.grid_from_particles;
  const std::vector<std::uint32_t> block_counts = {
      arrays.solids_at_start.outside_solid.block_count(),
      arrays.solids_at_start.solid_velocity.block_count(),
      arrays.solids_at_end.side.block_count(),
      grid_from_particles.sides_reaching.block_count(),
      arrays.before_forces.filled.block_count(),
      arrays.after_pressure.filled.block_count(),
      arrays.after_pressure.filled_from_solved.block_count(),
      arrays.cells_from_particles.current_volume.block_count(),
  };
  const std::vector<std::uint64_t> versions = {
      arrays.solids_at_start.grid_version.value,
      arrays.solids_at_end.grid_version.value,
      grid_from_particles.grid_version.value,
      arrays.before_forces.grid_version.value,
      arrays.after_pressure.grid_version.value,
      arrays.cells_from_particles.grid_version.value,
      arrays.solids_at_start.side.grid_version().value,
      arrays.cells_from_particles.mass.grid_version().value,
  };
  return {
      .material_count = arrays.transfer_buffers.material_count(),
      .max_particle_count = arrays.transfer_buffers.max_particle_count(),
      .block_counts = block_counts,
      .filled_from_solved_before_forces_room = arrays.before_forces.filled_from_solved.max_cell_blocks(),
      .filled_from_solved_after_pressure_room = arrays.after_pressure.filled_from_solved.max_cell_blocks(),
      .is_every_version_the_grids = std::ranges::all_of(
          versions,
          [&](std::uint64_t found) {
            return found == version.value;
          }
      ),
      .step_try = grid_from_particles.step_try,
      .ingredient_count = arrays.cells_from_particles.ingredient_count,
      .ingredient_volume_size = arrays.cells_from_particles.ingredient_volume.size(),
  };
}

TEST(BuildSceneArrays, KeptFilledFromSolved_BindsEveryArrayToTheGrid) {
  const auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  auto scene = BuildEmptyScene(uniform->grid, 3, FilledFromSolved::kKept);
  ASSERT_TRUE(scene.has_value());
  const ArrayFacts expected = {
      .material_count = 2,
      .max_particle_count = 2 * particles::kTestMaxParticleCount,
      .block_counts = {27, 27, 27, 27, 27, 27, 27, 27},
      .filled_from_solved_before_forces_room = 0,
      .filled_from_solved_after_pressure_room = particles::kTestGridCellBlocks,
      .is_every_version_the_grids = true,
      .step_try = 0,
      .ingredient_count = 3,
      .ingredient_volume_size = std::size_t{particles::kTestGridCellBlocks} * 64 * 3,
  };
  EXPECT_EQ(ToArrayFacts(scene->scene_arrays, uniform->grid.version()), expected);
  EXPECT_EQ(scene->scene_arrays.before_forces.time, GridTime::kBeforeForces);
  EXPECT_EQ(scene->scene_arrays.after_pressure.time, GridTime::kAfterPressure);
}

// The block is exactly the estimate, so the builders took every byte of it.
TEST(BuildSceneArrays, KeptFilledFromSolved_HandsOutExactlyTheEstimate) {
  const auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  auto scene = BuildEmptyScene(uniform->grid, 3, FilledFromSolved::kKept);
  ASSERT_TRUE(scene.has_value());
  EXPECT_EQ(scene->scene_arrays.run_memory->handed_out_bytes(), scene->scene_arrays.run_memory->reserved_bytes());
}

TEST(BuildSceneArrays, NotKeptFilledFromSolved_IsEmptyAfterPressure) {
  const auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  auto scene = BuildEmptyScene(uniform->grid, 1, FilledFromSolved::kNotKept);
  ASSERT_TRUE(scene.has_value());
  const SceneArrays& arrays = scene->scene_arrays;
  EXPECT_EQ(arrays.after_pressure.filled_from_solved.max_cell_blocks(), 0U);
  EXPECT_EQ(arrays.after_pressure.filled.block_count(), 27U);
  EXPECT_EQ(arrays.cells_from_particles.ingredient_volume.size(), std::size_t{particles::kTestGridCellBlocks} * 64);
}

TEST(BuildSceneArrays, NotKeptFilledFromSolved_HandsOutExactlyTheEstimate) {
  const auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  auto scene = BuildEmptyScene(uniform->grid, 1, FilledFromSolved::kNotKept);
  ASSERT_TRUE(scene.has_value());
  EXPECT_EQ(scene->scene_arrays.run_memory->handed_out_bytes(), scene->scene_arrays.run_memory->reserved_bytes());
}

double ComputeVelocityAtFace(Vec3 position, Axis axis) {
  return position.x + (axis == Axis::kY ? 100.0 : 0.0);
}

// Whether the hand-made values of one face piece are what BuildGridFromParticlesByFunction promises with the plate at
// x = 0.6 m: no value on the plate, else the function's velocity and the plate side within 0.2 m of its surface.
bool ComputeIsHandMadeFaceRight(
    const FacePiece& piece,
    double velocity,
    FaceValueKind value_kind,
    const SidesAtFace& sides_reaching
) {
  if (FindPlaneRegion(piece) == PlaneRegion::kOnPlane) {
    return value_kind == FaceValueKind::kNoValue && sides_reaching.count == 0;
  }
  contact::PlateSide expected_side;
  if (std::abs(piece.position.x - 0.6) - 0.01 <= 0.2) {
    const SolidSide side = piece.position.x < 0.6 ? SolidSide::kAgainstNormal : SolidSide::kAlongNormal;
    expected_side = {.plate_id = kPlateId, .side = side};
  }
  return value_kind == FaceValueKind::kFromParticles && velocity == ComputeVelocityAtFace(piece.position, piece.axis)
      && sides_reaching.count == 1 && sides_reaching.side[0] == expected_side;
}

int ComputeWrongHandMadeFaceCount(
    const grid::StaggeredGrid& staggered_grid,
    const GridFromParticles& grid_from_particles
) {
  const std::vector<double> velocity = ReadAll(grid_from_particles.velocity);
  const std::vector<FaceValueKind> value_kind = ReadAll(grid_from_particles.value_kind);
  const std::vector<SidesAtFace> sides_reaching = ReadAll(grid_from_particles.sides_reaching);
  int faces_wrong = 0;
  for (const FacePiece& piece : BuildFacePieces(staggered_grid)) {
    const bool is_right =
        ComputeIsHandMadeFaceRight(piece, velocity[piece.place], value_kind[piece.place], sides_reaching[piece.place]);
    faces_wrong += is_right ? 0 : 1;
  }
  return faces_wrong;
}

constexpr MaterialSetKey kOneMaterialSet = {.lowest_material_index = 0, .counted_material_count = 1};

TEST(BuildGridFromParticlesByFunction, MaterialSet_IsTheKeyGiven) {
  const auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  auto scene = BuildEmptyScene(uniform->grid, 3, FilledFromSolved::kNotKept);
  ASSERT_TRUE(scene.has_value());
  SolidsAtFaces& solids_at_faces = scene->scene_arrays.solids_at_start;
  const std::array<contact::Solid, 1> solids = {PlateAtX(0.6)};
  ASSERT_TRUE(ApplySolidsAtFaces(solids_at_faces, uniform->grid, solids, 0.0).has_value());

  const MaterialSetKey second_set = {.lowest_material_index = 1, .counted_material_count = 2};
  const auto first =
      BuildGridFromParticlesByFunction(uniform->grid, solids_at_faces, kOneMaterialSet, ComputeVelocityAtFace);
  const auto second =
      BuildGridFromParticlesByFunction(uniform->grid, solids_at_faces, second_set, ComputeVelocityAtFace);
  ASSERT_TRUE(first.has_value());
  ASSERT_TRUE(second.has_value());
  EXPECT_EQ(first->grid_from_particles.material_set, kOneMaterialSet);
  EXPECT_EQ(second->grid_from_particles.material_set, second_set);
}

TEST(BuildGridFromParticlesByFunction, PlateAtX_OutsideFacesCarryFunctionValueWithSide) {
  const auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  auto scene = BuildEmptyScene(uniform->grid, 3, FilledFromSolved::kNotKept);
  ASSERT_TRUE(scene.has_value());
  SolidsAtFaces& solids_at_faces = scene->scene_arrays.solids_at_start;
  const std::array<contact::Solid, 1> solids = {PlateAtX(0.6)};
  ASSERT_TRUE(ApplySolidsAtFaces(solids_at_faces, uniform->grid, solids, 0.0).has_value());

  const auto hand_made =
      BuildGridFromParticlesByFunction(uniform->grid, solids_at_faces, kOneMaterialSet, ComputeVelocityAtFace);
  ASSERT_TRUE(hand_made.has_value());
  EXPECT_EQ(hand_made->grid_from_particles.step_try, 1U);
  EXPECT_EQ(hand_made->grid_from_particles.grid_version.value, uniform->grid.version().value);
  EXPECT_EQ(ComputeWrongHandMadeFaceCount(uniform->grid, hand_made->grid_from_particles), 0);
}

}  // namespace
}  // namespace fluidity::transfer
