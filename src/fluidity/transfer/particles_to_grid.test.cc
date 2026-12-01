#include "fluidity/transfer/particles_to_grid.h"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/mat3.h"
#include "fluidity/base/run_memory.h"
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
#include "fluidity/particles/particles_try.h"
#include "fluidity/particles/testing/particles_support.h"
#include "fluidity/transfer/face_value_types.h"
#include "fluidity/transfer/grid_from_particles.h"
#include "fluidity/transfer/material_set.h"
#include "fluidity/transfer/testing/face_visit_reference.h"
#include "fluidity/transfer/testing/transfer_scenes.h"
#include "fluidity/transfer/transfer_arrays.h"
#include "fluidity/transfer/transfer_buffers.h"
#include "fluidity/transfer/transfer_error.h"
#include "fluidity/transfer/transfer_settings.h"

namespace fluidity::transfer {
namespace {

constexpr double kEpsilon = std::numeric_limits<double>::epsilon();
constexpr TransferSettings kNoMinimum = {.min_weight_sum_at_face = 0.0};
constexpr contact::PlateSide kAgainstPlate = {.plate_id = kPlateId, .side = contact::SolidSide::kAgainstNormal};

// The grid, the particles and the arrays of one test. `test_grid` is first, so it is destroyed last.
struct StageScene {
  std::unique_ptr<grid::TestGrid> test_grid;
  SceneParticles scene_particles;
  SceneArrays scene_arrays;
  std::vector<std::uint8_t> material_is_counted;
};

// Builds the scene: the particles of `specs` on `test_grid`, one material of each of `kinds`, all counted, and the
// solids at the faces of `solids` (none: no solid anywhere).
std::optional<StageScene> BuildStageScene(
    grid::TestGrid test_grid,
    std::span<const ParticleSpec> specs,
    std::span<const SceneMaterialKind> kinds,
    std::span<const contact::Solid> solids
) {
  auto moved_grid = std::make_unique<grid::TestGrid>(std::move(test_grid));
  const auto materials = BuildSceneMaterials(kinds);
  auto scene_particles = BuildSceneParticles(RunOn::kCpu, moved_grid->grid, specs, materials);
  if (!scene_particles.has_value()) {
    return std::nullopt;
  }
  auto scene_arrays =
      BuildSceneArrays(RunOn::kCpu, scene_particles->owner->particles, moved_grid->grid, 1, FilledFromSolved::kNotKept);
  if (!scene_arrays.has_value()) {
    return std::nullopt;
  }
  if (!ApplySolidsAtFaces(scene_arrays->solids_at_start, moved_grid->grid, solids, 0.0).has_value()) {
    return std::nullopt;
  }
  return StageScene{
      .test_grid = std::move(moved_grid),
      .scene_particles = std::move(*scene_particles),
      .scene_arrays = std::move(*scene_arrays),
      .material_is_counted = std::vector<std::uint8_t>(kinds.size(), 1),
  };
}

// One particle of the plain liquid on the uniform grid with no solid.
std::optional<StageScene> BuildOneParticleScene(const ParticleSpec& spec) {
  auto uniform = BuildUniformGrid(RunOn::kCpu);
  if (!uniform.has_value()) {
    return std::nullopt;
  }
  const std::array<ParticleSpec, 1> specs = {spec};
  const std::array<SceneMaterialKind, 1> kinds = {SceneMaterialKind::kPlainLiquid};
  return BuildStageScene(*std::move(uniform), specs, kinds, {});
}

// Runs the stage on the whole grid with the scene's own buffers.
std::expected<ParticlesToGridResult, TransferFailure> ApplyStageToScene(
    StageScene& scene,
    const TransferSettings& settings,
    std::uint64_t step_try = 1,
    std::span<const Mat3* const> internal_force_per_area = {}
) {
  const ParticlesToGridInputs inputs = {
      .grid = scene.test_grid->grid,
      .blocks = scene.test_grid->grid.all_blocks(),
      .particles_try = scene.scene_particles.particles_try,
      .material_is_counted = scene.material_is_counted,
      .solids_at_start = scene.scene_arrays.solids_at_start,
      .internal_force_per_area = internal_force_per_area,
      .step_try = step_try,
  };
  return ParticlesToGrid(inputs, settings, scene.scene_arrays.grid_from_particles, scene.scene_arrays.transfer_buffers);
}

// Every face place of the output, on the CPU.
struct FaceData {
  std::vector<double> mass;
  std::vector<double> momentum;
  std::vector<double> force;
  std::vector<double> weight_sum;
  std::vector<double> velocity;
  std::vector<FaceValueKind> value_kind;
  std::vector<grid::FacePieceKind> piece_kind;
};

template <typename Value>
std::vector<Value> ReadAll(const grid::FaceValues<Value>& values) {
  std::vector<Value> everything(std::size_t{values.block_count()} * grid::kFacePlacesPerBlock);
  const std::expected<void, grid::GridFailure> read = grid::ReadValues(values, everything);
  EXPECT_TRUE(read.has_value());
  return everything;
}

FaceData ReadFaceData(const StageScene& scene) {
  const GridFromParticles& output = scene.scene_arrays.grid_from_particles;
  const grid::GridTables tables = scene.test_grid->grid.tables(RunOn::kCpu);
  FaceData data = {
      .mass = ReadAll(output.mass),
      .momentum = ReadAll(output.momentum),
      .force = ReadAll(output.force),
      .weight_sum = ReadAll(output.weight_sum),
      .velocity = ReadAll(output.velocity),
      .value_kind = ReadAll(output.value_kind),
      .piece_kind = {},
  };
  for (std::size_t place = 0; place < data.mass.size(); ++place) {
    data.piece_kind.push_back(tables.face_piece_kinds[place]);
  }
  return data;
}

// The totals of one quantity over the face pieces of each axis, and the totals of the absolute values.
struct AxisTotals {
  std::array<double, 3> sum{};
  std::array<double, 3> sum_of_absolute_values{};
};

AxisTotals ComputeAxisTotals(const FaceData& data, const std::vector<double>& quantity) {
  AxisTotals totals;
  for (std::size_t place = 0; place < quantity.size(); ++place) {
    if (data.piece_kind[place] == grid::FacePieceKind::kNotAPiece) {
      continue;
    }
    const auto axis = static_cast<std::size_t>(grid::ToAxis({.value = static_cast<std::uint32_t>(place)}));
    totals.sum[axis] += quantity[place];
    totals.sum_of_absolute_values[axis] += std::abs(quantity[place]);
  }
  return totals;
}

// The place of the face piece of `axis` whose centre is `centre`, within rounding.
std::optional<std::size_t> FindFaceAt(const StageScene& scene, Axis axis, Vec3 centre) {
  const grid::GridTables tables = scene.test_grid->grid.tables(RunOn::kCpu);
  const std::size_t place_count = std::size_t{tables.block_count} * grid::kFacePlacesPerBlock;
  for (std::size_t place = 0; place < place_count; ++place) {
    const grid::FacePlaceIndex face = {.value = static_cast<std::uint32_t>(place)};
    if (tables.face_piece_kinds[place] == grid::FacePieceKind::kNotAPiece || grid::ToAxis(face) != axis) {
      continue;
    }
    const Vec3 position = grid::ComputeFacePosition(tables, face);
    const bool is_there = std::abs(position.x - centre.x) < 1e-9 && std::abs(position.y - centre.y) < 1e-9
        && std::abs(position.z - centre.z) < 1e-9;
    if (is_there) {
      return place;
    }
  }
  return std::nullopt;
}

// The stored index (0 for the first spec, 1 for the second; ids run 1, 2 in that order) of the particle at each
// grouped index of material 0, for a scene of two particles; nullopt when the arrays cannot be read.
std::optional<std::array<std::size_t, 2>> FindGroupedOrder(const StageScene& scene) {
  const auto fields =
      particles::BuildFieldsToRead(scene.scene_particles.particles_try, 0, scene.test_grid->grid.all_blocks());
  if (!fields.has_value() || fields->particle_count != 2) {
    return std::nullopt;
  }
  return std::array<std::size_t, 2>{
      static_cast<std::size_t>(fields->id[0] - 1),
      static_cast<std::size_t>(fields->id[1] - 1),
  };
}

// A symmetric matrix with entries drawn from [-1e3, 1e3] by `generator`.
Mat3 BuildSymmetricMatrix(particles::SplitMix64& generator) {
  const auto draw = [&generator] {
    return 2e3 * particles::ComputeNextUnitDouble(generator) - 1e3;
  };
  const double xx = draw();
  const double yy = draw();
  const double zz = draw();
  const double xy = draw();
  const double xz = draw();
  const double yz = draw();
  return {.xx = xx, .xy = xy, .xz = xz, .yx = xy, .yy = yy, .yz = yz, .zx = xz, .zy = yz, .zz = zz};
}

// Runs one particle with a random symmetric internal force matrix and checks that each axis's face forces add to 0.
void CheckForcesAddUpToZero(StageScene& scene) {
  particles::SplitMix64 generator{.state = particles::kTestSeed};
  const std::vector<Mat3> matrices = {BuildSymmetricMatrix(generator)};
  const std::array<const Mat3*, 1> matrix_per_material = {matrices.data()};
  const auto result = ApplyStageToScene(scene, kNoMinimum, 1, matrix_per_material);
  ASSERT_TRUE(result.has_value());
  const FaceData data = ReadFaceData(scene);
  const AxisTotals forces = ComputeAxisTotals(data, data.force);
  for (std::size_t axis = 0; axis < 3; ++axis) {
    EXPECT_GT(forces.sum_of_absolute_values[axis], 0.0) << "axis " << axis;
    EXPECT_NEAR(forces.sum[axis], 0.0, 64 * kEpsilon * forces.sum_of_absolute_values[axis]) << "axis " << axis;
  }
}

TEST(ParticlesToGrid, InternalForce_AddsUpToZeroPerParticle) {
  // No plate: one particle near the middle of the uniform grid.
  ParticleSpec spec;
  spec.position = {.x = 0.53, .y = 0.47, .z = 0.58};
  spec.mass = 1.0;
  spec.rest_volume = 1e-3;
  auto without_plate = BuildOneParticleScene(spec);
  ASSERT_TRUE(without_plate.has_value());
  CheckForcesAddUpToZero(*without_plate);

  // A plate at x = 0.6 m: the particle stands at 0.57 m on the side against its normal, so some faces it reaches are
  // not on its side and the weights are normalised over the others.
  ParticleSpec spec_beside_plate;
  spec_beside_plate.position = {.x = 0.57, .y = 0.5, .z = 0.5};
  spec_beside_plate.mass = 1.0;
  spec_beside_plate.rest_volume = 1e-3;
  spec_beside_plate.plate_side = kAgainstPlate;
  auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  const std::array<ParticleSpec, 1> specs = {spec_beside_plate};
  const std::array<SceneMaterialKind, 1> kinds = {SceneMaterialKind::kLiquidWithPlateSide};
  const std::array<contact::Solid, 1> solids = {PlateAtX(0.6)};
  auto with_plate = BuildStageScene(*std::move(uniform), specs, kinds, solids);
  ASSERT_TRUE(with_plate.has_value());
  CheckForcesAddUpToZero(*with_plate);
}

// One particle at the middle of the cell with cell coordinates (5, 5, 5), {0.55, 0.55, 0.55}. On each axis its weights
// are those of the quadratic curve at offsets in cell widths: a face 0 widths away has 0.75, 1 width away 0.125, half a
// width away 0.5, and 1.5 widths away 0. The X face at (0.6, 0.55, 0.55) is half a width away on x (0.5, and the other
// X face of the cell, at 0.5, has 0.5 too, so the x weights sum to 1), at the particle's own y and z (0.75 each, the
// y weights 0.125 + 0.75 + 0.125 sum to 1). Its normalised weight is therefore 0.5 x 0.75 x 0.75 = 0.28125. The
// positions 0.55 m and 0.6 m and the width 0.1 m are not dyadic, so each offset d and each sum that should be 1
// carries rounding: d = 0.5 + 4e-16, the raw weight is 0.2812499999999998 and the sums are 1 - 9e-16, and the weight
// comes out 1 ulp above 0.28125. The far face, at (0.2, 0.15, 0.15), is more than 1.5 widths away on x, so its weight
// is 0. (Other X faces near the particle, such as the 18 at x 0.5 or 0.6, have positive weights too.)
TEST(ParticlesToGrid, WeightSumThresholds_SetValueKind) {
  ParticleSpec spec;
  spec.position = {.x = 0.55, .y = 0.55, .z = 0.55};
  spec.mass = 2.0;
  spec.velocity = {.x = 3.0, .y = 0.0, .z = 0.0};
  auto scene = BuildOneParticleScene(spec);
  ASSERT_TRUE(scene.has_value());
  const auto face_place = FindFaceAt(*scene, Axis::kX, {.x = 0.6, .y = 0.55, .z = 0.55});
  const auto far_face_place = FindFaceAt(*scene, Axis::kX, {.x = 0.2, .y = 0.15, .z = 0.15});
  ASSERT_TRUE(face_place.has_value());
  ASSERT_TRUE(far_face_place.has_value());

  // Minimum 0: the face has weight above 0, so it has a velocity.
  const auto first = ApplyStageToScene(*scene, TransferSettings{.min_weight_sum_at_face = 0.0});
  ASSERT_TRUE(first.has_value());
  FaceData data = ReadFaceData(*scene);
  EXPECT_NEAR(data.weight_sum[*face_place], 0.28125, 4 * kEpsilon);
  EXPECT_EQ(data.value_kind[*face_place], FaceValueKind::kFromParticles);
  EXPECT_EQ(data.velocity[*face_place], 3.0);
  EXPECT_EQ(data.weight_sum[*far_face_place], 0.0);
  EXPECT_EQ(data.value_kind[*far_face_place], FaceValueKind::kNoValue);
  const double face_weight_sum = data.weight_sum[*face_place];

  // Minimum equal to the weight sum: too few particles, and the velocity is 0.
  const auto at_minimum = ApplyStageToScene(*scene, TransferSettings{.min_weight_sum_at_face = face_weight_sum});
  ASSERT_TRUE(at_minimum.has_value());
  data = ReadFaceData(*scene);
  EXPECT_EQ(data.value_kind[*face_place], FaceValueKind::kTooFewParticles);
  EXPECT_EQ(data.velocity[*face_place], 0.0);
  EXPECT_EQ(data.weight_sum[*face_place], face_weight_sum);
  EXPECT_EQ(data.value_kind[*far_face_place], FaceValueKind::kNoValue);
  EXPECT_GT(at_minimum->face_count_too_few_particles, 0U);

  // Minimum one step below the weight sum: the face has a velocity again.
  const double just_below = std::nextafter(face_weight_sum, 0.0);
  const auto above_minimum = ApplyStageToScene(*scene, TransferSettings{.min_weight_sum_at_face = just_below});
  ASSERT_TRUE(above_minimum.has_value());
  data = ReadFaceData(*scene);
  EXPECT_EQ(data.value_kind[*face_place], FaceValueKind::kFromParticles);
  EXPECT_EQ(data.velocity[*face_place], 3.0);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ParticlesToGrid, CountsAreTheFacesOfEachKind) {
  ParticleSpec spec;
  spec.position = {.x = 0.55, .y = 0.55, .z = 0.55};
  spec.mass = 2.0;
  auto scene = BuildOneParticleScene(spec);
  ASSERT_TRUE(scene.has_value());
  const auto result = ApplyStageToScene(*scene, TransferSettings{.min_weight_sum_at_face = 0.1});
  ASSERT_TRUE(result.has_value());
  const FaceData data = ReadFaceData(*scene);
  std::uint64_t from_particles = 0;
  std::uint64_t too_few = 0;
  for (std::size_t place = 0; place < data.value_kind.size(); ++place) {
    if (data.piece_kind[place] == grid::FacePieceKind::kNotAPiece) {
      continue;
    }
    from_particles += data.value_kind[place] == FaceValueKind::kFromParticles ? 1 : 0;
    too_few += data.value_kind[place] == FaceValueKind::kTooFewParticles ? 1 : 0;
  }
  EXPECT_EQ(result->face_count_from_particles, from_particles);
  EXPECT_EQ(result->face_count_too_few_particles, too_few);
  EXPECT_GT(from_particles, 0U);
  EXPECT_GT(too_few, 0U);
  EXPECT_EQ(ToFieldWords(*result), (std::vector<std::uint64_t>{from_particles, too_few}));
}

TEST(ParticlesToGrid, Success_SetsKeyVersionAndTry) {
  ParticleSpec spec;
  spec.position = {.x = 0.55, .y = 0.55, .z = 0.55};
  spec.mass = 2.0;
  auto scene = BuildOneParticleScene(spec);
  ASSERT_TRUE(scene.has_value());
  ASSERT_TRUE(ApplyStageToScene(*scene, kNoMinimum, 7).has_value());
  const GridFromParticles& output = scene->scene_arrays.grid_from_particles;
  EXPECT_EQ(output.step_try, 7U);
  EXPECT_EQ(output.grid_version.value, scene->test_grid->grid.version().value);
  EXPECT_EQ(output.material_set, (MaterialSetKey{.lowest_material_index = 0, .counted_material_count = 1}));
}

// A particle sits on the border of a cell, of a cell block, or of the size step. It belongs to one cell, so its mass
// is added once, and the weights it gives add up to 1 on each axis, so every axis's face totals equal its mass and its
// momentum.
struct BoundaryCase {
  const char* name;
  bool is_size_step_grid;
  Vec3 position;
};

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ParticlesToGrid, ParticleOnCellBoundary_ConservesMass) {
  const std::array<BoundaryCase, 5> cases = {
      BoundaryCase{
          .name = "x on a cell border",
          .is_size_step_grid = false,
          .position = {.x = 0.5, .y = 0.43, .z = 0.37},
      },
      {.name = "all axes on cell borders", .is_size_step_grid = false, .position = {.x = 0.5, .y = 0.5, .z = 0.5}},
      {.name = "on a face centre", .is_size_step_grid = false, .position = {.x = 0.5, .y = 0.55, .z = 0.55}},
      {.name = "on a block border", .is_size_step_grid = false, .position = {.x = 0.4, .y = 0.4, .z = 0.4}},
      {.name = "on the size step", .is_size_step_grid = true, .position = {.x = 0.8, .y = 0.43, .z = 0.37}},
  };
  const Vec3 velocity = {.x = 1.5, .y = -2.0, .z = 0.75};
  constexpr double kMass = 2.5;
  for (const BoundaryCase& boundary_case : cases) {
    ParticleSpec spec;
    spec.position = boundary_case.position;
    spec.velocity = velocity;
    spec.mass = kMass;
    auto grid_result = boundary_case.is_size_step_grid ? BuildSizeStepGrid(RunOn::kCpu) : BuildUniformGrid(RunOn::kCpu);
    ASSERT_TRUE(grid_result.has_value()) << boundary_case.name;
    const std::array<ParticleSpec, 1> specs = {spec};
    const std::array<SceneMaterialKind, 1> kinds = {SceneMaterialKind::kPlainLiquid};
    auto scene = BuildStageScene(*std::move(grid_result), specs, kinds, {});
    ASSERT_TRUE(scene.has_value()) << boundary_case.name;
    const auto result = ApplyStageToScene(*scene, kNoMinimum);
    ASSERT_TRUE(result.has_value()) << boundary_case.name;
    const FaceData data = ReadFaceData(*scene);
    const AxisTotals masses = ComputeAxisTotals(data, data.mass);
    const AxisTotals momenta = ComputeAxisTotals(data, data.momentum);
    const std::array<double, 3> speed = {velocity.x, velocity.y, velocity.z};
    for (std::size_t axis = 0; axis < 3; ++axis) {
      EXPECT_NEAR(masses.sum[axis], kMass, 64 * kEpsilon * masses.sum_of_absolute_values[axis])
          << boundary_case.name << " axis " << axis;
      EXPECT_NEAR(momenta.sum[axis], kMass * speed[axis], 64 * kEpsilon * momenta.sum_of_absolute_values[axis])
          << boundary_case.name << " axis " << axis;
    }
  }
}

TEST(ParticlesToGrid, MaskOfWrongLength_IsBadInput) {
  ParticleSpec spec;
  spec.position = {.x = 0.55, .y = 0.55, .z = 0.55};
  spec.mass = 2.0;
  auto scene = BuildOneParticleScene(spec);
  ASSERT_TRUE(scene.has_value());
  ASSERT_TRUE(ApplyStageToScene(*scene, kNoMinimum, 5).has_value());
  ASSERT_EQ(scene->scene_arrays.grid_from_particles.step_try, 5U);
  scene->material_is_counted = {1, 1};
  const auto too_long = ApplyStageToScene(*scene, kNoMinimum, 6);
  ASSERT_FALSE(too_long.has_value());
  EXPECT_EQ(too_long.error().error, TransferError::kBadInput);
  EXPECT_EQ(too_long.error().magnitude, 2.0);
  EXPECT_EQ(scene->scene_arrays.grid_from_particles.step_try, 0U);
  scene->material_is_counted = {};
  const auto empty = ApplyStageToScene(*scene, kNoMinimum, 6);
  ASSERT_FALSE(empty.has_value());
  EXPECT_EQ(empty.error().error, TransferError::kBadInput);
  scene->material_is_counted = {2};
  const auto bad_entry = ApplyStageToScene(*scene, kNoMinimum, 6);
  ASSERT_FALSE(bad_entry.has_value());
  EXPECT_EQ(bad_entry.error().error, TransferError::kBadInput);
  scene->material_is_counted = {0};
  const auto none_counted = ApplyStageToScene(*scene, kNoMinimum, 6);
  ASSERT_FALSE(none_counted.has_value());
  EXPECT_EQ(none_counted.error().error, TransferError::kBadInput);
}

TEST(ParticlesToGrid, OtherGridVersion_IsWrongGridVersion) {
  ParticleSpec spec;
  spec.position = {.x = 0.55, .y = 0.55, .z = 0.55};
  spec.mass = 2.0;
  auto scene = BuildOneParticleScene(spec);
  ASSERT_TRUE(scene.has_value());
  ASSERT_TRUE(ApplyStageToScene(*scene, kNoMinimum).has_value());

  // An output array bound to no grid (a moved-from array holds version 0).
  {
    grid::FaceValues<double> taken = std::move(scene->scene_arrays.grid_from_particles.velocity);
    const auto result = ApplyStageToScene(*scene, kNoMinimum);
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().error, TransferError::kWrongGridVersion);
    scene->scene_arrays.grid_from_particles.velocity = std::move(taken);
  }
  ASSERT_TRUE(ApplyStageToScene(*scene, kNoMinimum).has_value());

  // An output array bound to a grid of 9 blocks, where this grid has 27: the version number is the same.
  auto one_layer = BuildOneLayerGrid(RunOn::kCpu);
  ASSERT_TRUE(one_layer.has_value());
  ASSERT_TRUE(grid::ApplyGridVersion(scene->scene_arrays.grid_from_particles.mass, one_layer->grid).has_value());
  const auto other_block_count = ApplyStageToScene(*scene, kNoMinimum);
  ASSERT_FALSE(other_block_count.has_value());
  EXPECT_EQ(other_block_count.error().error, TransferError::kWrongGridVersion);
  ASSERT_TRUE(grid::ApplyGridVersion(scene->scene_arrays.grid_from_particles.mass, scene->test_grid->grid).has_value());

  // The solids at the start of the step, written for another grid version.
  scene->scene_arrays.solids_at_start.grid_version = {.value = 2};
  const auto other_solids = ApplyStageToScene(*scene, kNoMinimum);
  ASSERT_FALSE(other_solids.has_value());
  EXPECT_EQ(other_solids.error().error, TransferError::kWrongGridVersion);
}

TEST(ParticlesToGrid, CountAboveBufferLimit_IsBadInput) {
  const std::array<ParticleSpec, 5> specs = {
      ParticleSpec{.position = {.x = 0.45, .y = 0.45, .z = 0.45}, .mass = 1.0},
      {.position = {.x = 0.47, .y = 0.45, .z = 0.45}, .mass = 1.0},
      {.position = {.x = 0.55, .y = 0.45, .z = 0.45}, .mass = 1.0},
      {.position = {.x = 0.57, .y = 0.45, .z = 0.45}, .mass = 1.0},
      {.position = {.x = 0.65, .y = 0.45, .z = 0.45}, .mass = 1.0},
  };
  auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  const std::array<SceneMaterialKind, 1> kinds = {SceneMaterialKind::kPlainLiquid};
  auto scene = BuildStageScene(*std::move(uniform), specs, kinds, {});
  ASSERT_TRUE(scene.has_value());
  constexpr std::uint64_t kBlockBytes = 65536;

  // Buffers for 4 particles: the scene has 5.
  auto few_particles_memory = BuildRunMemory(RunOn::kCpu, kBlockBytes);
  ASSERT_TRUE(few_particles_memory.has_value());
  auto few_particles = BuildTransferBuffers(RunOn::kCpu, 4, 1, *few_particles_memory);
  ASSERT_TRUE(few_particles.has_value());
  const ParticlesToGridInputs inputs = {
      .grid = scene->test_grid->grid,
      .blocks = scene->test_grid->grid.all_blocks(),
      .particles_try = scene->scene_particles.particles_try,
      .material_is_counted = scene->material_is_counted,
      .solids_at_start = scene->scene_arrays.solids_at_start,
      .internal_force_per_area = {},
      .step_try = 1,
  };
  const auto too_many_particles =
      ParticlesToGrid(inputs, kNoMinimum, scene->scene_arrays.grid_from_particles, *few_particles);
  ASSERT_FALSE(too_many_particles.has_value());
  EXPECT_EQ(too_many_particles.error().error, TransferError::kBadInput);
  EXPECT_EQ(too_many_particles.error().magnitude, 5.0);

  // Buffers for exactly 5 particles are enough.
  auto exact_memory = BuildRunMemory(RunOn::kCpu, kBlockBytes);
  ASSERT_TRUE(exact_memory.has_value());
  auto exact = BuildTransferBuffers(RunOn::kCpu, 5, 1, *exact_memory);
  ASSERT_TRUE(exact.has_value());
  EXPECT_TRUE(ParticlesToGrid(inputs, kNoMinimum, scene->scene_arrays.grid_from_particles, *exact).has_value());
}

TEST(ParticlesToGrid, MaterialCountAboveBufferLimit_IsBadInput) {
  const std::array<ParticleSpec, 2> specs = {
      ParticleSpec{.position = {.x = 0.45, .y = 0.45, .z = 0.45}, .mass = 1.0, .material_index = 0},
      {.position = {.x = 0.55, .y = 0.45, .z = 0.45}, .mass = 1.0, .material_index = 1},
  };
  auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  const std::array<SceneMaterialKind, 2> kinds = {SceneMaterialKind::kPlainLiquid, SceneMaterialKind::kPlainLiquid};
  auto scene = BuildStageScene(*std::move(uniform), specs, kinds, {});
  ASSERT_TRUE(scene.has_value());
  constexpr std::uint64_t kBlockBytes = 65536;
  auto one_material_memory = BuildRunMemory(RunOn::kCpu, kBlockBytes);
  ASSERT_TRUE(one_material_memory.has_value());
  auto one_material = BuildTransferBuffers(RunOn::kCpu, 100, 1, *one_material_memory);
  ASSERT_TRUE(one_material.has_value());
  const ParticlesToGridInputs inputs = {
      .grid = scene->test_grid->grid,
      .blocks = scene->test_grid->grid.all_blocks(),
      .particles_try = scene->scene_particles.particles_try,
      .material_is_counted = scene->material_is_counted,
      .solids_at_start = scene->scene_arrays.solids_at_start,
      .internal_force_per_area = {},
      .step_try = 1,
  };
  const auto result = ParticlesToGrid(inputs, kNoMinimum, scene->scene_arrays.grid_from_particles, *one_material);
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().error, TransferError::kBadInput);
  EXPECT_EQ(result.error().magnitude, 2.0);
}

TEST(ParticlesToGrid, UnusableCallNumbers_AreBadInput) {
  ParticleSpec spec;
  spec.position = {.x = 0.55, .y = 0.55, .z = 0.55};
  spec.mass = 2.0;
  auto scene = BuildOneParticleScene(spec);
  ASSERT_TRUE(scene.has_value());
  const double not_a_number = std::numeric_limits<double>::quiet_NaN();
  const auto not_a_number_minimum = ApplyStageToScene(*scene, TransferSettings{.min_weight_sum_at_face = not_a_number});
  ASSERT_FALSE(not_a_number_minimum.has_value());
  EXPECT_EQ(not_a_number_minimum.error().error, TransferError::kBadInput);
  const auto negative_minimum = ApplyStageToScene(*scene, TransferSettings{.min_weight_sum_at_face = -0.5});
  ASSERT_FALSE(negative_minimum.has_value());
  EXPECT_EQ(negative_minimum.error().error, TransferError::kBadInput);
  const auto zero_try = ApplyStageToScene(*scene, kNoMinimum, 0);
  ASSERT_FALSE(zero_try.has_value());
  EXPECT_EQ(zero_try.error().error, TransferError::kBadInput);
  const std::array<const Mat3*, 2> two_matrices = {nullptr, nullptr};
  const auto bad_force_list = ApplyStageToScene(*scene, kNoMinimum, 1, two_matrices);
  ASSERT_FALSE(bad_force_list.has_value());
  EXPECT_EQ(bad_force_list.error().error, TransferError::kBadInput);
}

// The inputs of one call on the scene's own grid, particles and arrays, over every block.
ParticlesToGridInputs BuildInputsOfScene(
    const StageScene& scene,
    std::uint64_t step_try,
    std::span<const Mat3* const> internal_force_per_area = {}
) {
  return {
      .grid = scene.test_grid->grid,
      .blocks = scene.test_grid->grid.all_blocks(),
      .particles_try = scene.scene_particles.particles_try,
      .material_is_counted = scene.material_is_counted,
      .solids_at_start = scene.scene_arrays.solids_at_start,
      .internal_force_per_area = internal_force_per_area,
      .step_try = step_try,
  };
}

// Two bad inputs at once: the check that comes first in the header's order reports. The order is the processor check,
// then the mask, the settings, step_try, the range, the force list, the material count, the particle count, the grid
// versions, the arrays, the grouping and the values: 11 adjacent pairs. Each case below has both inputs bad, and the
// two checks give different errors or magnitudes, so the output says which one reported.
// The processor check against the mask is the one pair this test cannot show: it needs a grid or buffers on the GPU,
// and the test support builds CPU scenes only.
TEST(ParticlesToGrid, TwoBadInputs_TheEarlierCheckReports) {
  ParticleSpec spec;
  spec.position = {.x = 0.55, .y = 0.55, .z = 0.55};
  spec.mass = 2.0;
  auto scene = BuildOneParticleScene(spec);
  ASSERT_TRUE(scene.has_value());
  const std::array<const Mat3*, 2> two_matrices = {nullptr, nullptr};
  const TransferSettings negative_minimum = {.min_weight_sum_at_face = -0.5};

  // Mask against settings: a mask of two entries (magnitude 2) and a negative minimum (magnitude -0.5).
  scene->material_is_counted = {1, 1};
  const auto mask_and_minimum = ApplyStageToScene(*scene, negative_minimum);
  ASSERT_FALSE(mask_and_minimum.has_value());
  EXPECT_EQ(mask_and_minimum.error().error, TransferError::kBadInput);
  EXPECT_EQ(mask_and_minimum.error().magnitude, 2.0);
  scene->material_is_counted = {1};

  // Settings against step_try: a negative minimum (magnitude -0.5) and step_try 0 (magnitude 0).
  const auto minimum_and_try = ApplyStageToScene(*scene, negative_minimum, 0);
  ASSERT_FALSE(minimum_and_try.has_value());
  EXPECT_EQ(minimum_and_try.error().error, TransferError::kBadInput);
  EXPECT_EQ(minimum_and_try.error().magnitude, -0.5);

  // step_try against the range: step_try 0 (magnitude 0) and blocks 20 to 29 of 27 (magnitude 30, the end).
  ParticlesToGridInputs try_inputs = BuildInputsOfScene(*scene, 0);
  try_inputs.blocks = {.first_block = 20, .block_count = 10};
  const auto try_and_range = ParticlesToGrid(
      try_inputs,
      kNoMinimum,
      scene->scene_arrays.grid_from_particles,
      scene->scene_arrays.transfer_buffers
  );
  ASSERT_FALSE(try_and_range.has_value());
  EXPECT_EQ(try_and_range.error().error, TransferError::kBadInput);
  EXPECT_EQ(try_and_range.error().magnitude, 0.0);

  // The range against the force list: blocks 20 to 29 (magnitude 30) and a force list of two entries (magnitude 2).
  ParticlesToGridInputs list_inputs = BuildInputsOfScene(*scene, 1, two_matrices);
  list_inputs.blocks = {.first_block = 20, .block_count = 10};
  const auto range_and_force_list = ParticlesToGrid(
      list_inputs,
      kNoMinimum,
      scene->scene_arrays.grid_from_particles,
      scene->scene_arrays.transfer_buffers
  );
  ASSERT_FALSE(range_and_force_list.has_value());
  EXPECT_EQ(range_and_force_list.error().error, TransferError::kBadInput);
  EXPECT_EQ(range_and_force_list.error().magnitude, 30.0);

  // Three particles of two materials against buffers of one particle and one material.
  const std::array<ParticleSpec, 3> three_specs = {
      ParticleSpec{.position = {.x = 0.45, .y = 0.45, .z = 0.45}, .mass = 1.0, .material_index = 0},
      {.position = {.x = 0.47, .y = 0.45, .z = 0.45}, .mass = 1.0, .material_index = 0},
      {.position = {.x = 0.55, .y = 0.45, .z = 0.45}, .mass = 1.0, .material_index = 1},
  };
  auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  const std::array<SceneMaterialKind, 2> two_kinds = {SceneMaterialKind::kPlainLiquid, SceneMaterialKind::kPlainLiquid};
  auto three_particle_scene = BuildStageScene(*std::move(uniform), three_specs, two_kinds, {});
  ASSERT_TRUE(three_particle_scene.has_value());
  auto memory = BuildRunMemory(RunOn::kCpu, 65536);
  ASSERT_TRUE(memory.has_value());
  auto one_material_buffers = BuildTransferBuffers(RunOn::kCpu, 1, 1, *memory);
  ASSERT_TRUE(one_material_buffers.has_value());
  GridFromParticles& three_particle_output = three_particle_scene->scene_arrays.grid_from_particles;

  // The force list against the material count: a force list of three entries (magnitude 3) and two materials for
  // buffers of one (magnitude 2).
  const std::array<const Mat3*, 3> three_matrices = {nullptr, nullptr, nullptr};
  const auto force_list_and_materials = ParticlesToGrid(
      BuildInputsOfScene(*three_particle_scene, 1, three_matrices),
      kNoMinimum,
      three_particle_output,
      *one_material_buffers
  );
  ASSERT_FALSE(force_list_and_materials.has_value());
  EXPECT_EQ(force_list_and_materials.error().error, TransferError::kBadInput);
  EXPECT_EQ(force_list_and_materials.error().magnitude, 3.0);

  // The material count against the particle count: two materials (magnitude 2) and three particles (magnitude 3),
  // both over the buffers of one material and one particle.
  const auto materials_and_particles = ParticlesToGrid(
      BuildInputsOfScene(*three_particle_scene, 1),
      kNoMinimum,
      three_particle_output,
      *one_material_buffers
  );
  ASSERT_FALSE(materials_and_particles.has_value());
  EXPECT_EQ(materials_and_particles.error().error, TransferError::kBadInput);
  EXPECT_EQ(materials_and_particles.error().magnitude, 2.0);

  // The particle count against the grid versions: three particles (magnitude 3) for buffers of one particle and two
  // materials, and an output array bound to no grid (version 0, kWrongGridVersion).
  auto two_material_buffers = BuildTransferBuffers(RunOn::kCpu, 1, 2, *memory);
  ASSERT_TRUE(two_material_buffers.has_value());
  grid::FaceValues<double> taken_velocity = std::move(three_particle_output.velocity);
  const auto particles_and_versions = ParticlesToGrid(
      BuildInputsOfScene(*three_particle_scene, 1),
      kNoMinimum,
      three_particle_output,
      *two_material_buffers
  );
  ASSERT_FALSE(particles_and_versions.has_value());
  EXPECT_EQ(particles_and_versions.error().error, TransferError::kBadInput);
  EXPECT_EQ(particles_and_versions.error().magnitude, 3.0);
  three_particle_output.velocity = std::move(taken_velocity);

  // The grid versions against the arrays, the arrays against the grouping, and the grouping against the values. The
  // particles of this scene stand on a grid of 9 cell blocks, while the output arrays are bound to the grid of 27, so
  // the arrays of the particles cannot be read over 27 blocks (kBadInput). Particle 1 is at x 0.55 m, and particle 2
  // at x 0.57 m.
  auto one_layer = BuildOneLayerGrid(RunOn::kCpu);
  ASSERT_TRUE(one_layer.has_value());
  const std::array<ParticleSpec, 2> two_specs = {
      ParticleSpec{.position = {.x = 0.55, .y = 0.55, .z = 0.55}, .mass = 1.0},
      {.position = {.x = 0.57, .y = 0.55, .z = 0.55}, .mass = 1.0},
  };
  const std::array<SceneMaterialKind, 1> kinds = {SceneMaterialKind::kPlainLiquid};
  auto layer_particles = BuildSceneParticles(RunOn::kCpu, one_layer->grid, two_specs, BuildSceneMaterials(kinds));
  ASSERT_TRUE(layer_particles.has_value());
  auto big_grid = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(big_grid.has_value());
  auto big_arrays =
      BuildSceneArrays(RunOn::kCpu, layer_particles->owner->particles, big_grid->grid, 1, FilledFromSolved::kNotKept);
  ASSERT_TRUE(big_arrays.has_value());
  ASSERT_TRUE(ApplySolidsAtFaces(big_arrays->solids_at_start, big_grid->grid, {}, 0.0).has_value());
  std::optional<StageScene> big_scene = StageScene{
      .test_grid = std::make_unique<grid::TestGrid>(*std::move(big_grid)),
      .scene_particles = std::move(*layer_particles),
      .scene_arrays = std::move(*big_arrays),
      .material_is_counted = {1},
  };
  const auto arrays_alone = ApplyStageToScene(*big_scene, kNoMinimum);
  ASSERT_FALSE(arrays_alone.has_value());
  EXPECT_EQ(arrays_alone.error().error, TransferError::kBadInput);

  // Grid versions against arrays.
  grid::FaceValues<double> taken_mass = std::move(big_scene->scene_arrays.grid_from_particles.mass);
  const auto versions_and_arrays = ApplyStageToScene(*big_scene, kNoMinimum);
  ASSERT_FALSE(versions_and_arrays.has_value());
  EXPECT_EQ(versions_and_arrays.error().error, TransferError::kWrongGridVersion);
  big_scene->scene_arrays.grid_from_particles.mass = std::move(taken_mass);

  // Arrays against grouping: particle 1 moves to x 0.15 m, another cell block, so the grouping is stale.
  ASSERT_TRUE(ApplyPositionToParticle(big_scene->scene_particles, one_layer->grid, 1, {.x = 0.15, .y = 0.55, .z = 0.55})
                  .has_value());
  const auto stale_alone = particles::CheckGrouping(
      big_scene->scene_particles.particles_try,
      one_layer->grid,
      particles::GroupingSettings{}
  );
  ASSERT_FALSE(stale_alone.has_value());
  const auto arrays_and_grouping = ApplyStageToScene(*big_scene, kNoMinimum);
  ASSERT_FALSE(arrays_and_grouping.has_value());
  EXPECT_EQ(arrays_and_grouping.error().error, TransferError::kBadInput);
}

// The grouping against the values, on a scene whose grid agrees with its particles: particle 2 has a velocity that is
// not a number (kBadInput, particle 2) and particle 1 has moved to another cell block (kParticlesNotGrouped).
TEST(ParticlesToGrid, StaleGrouping_ComesBeforeABadValue) {
  const std::array<ParticleSpec, 2> specs = {
      ParticleSpec{.position = {.x = 0.55, .y = 0.55, .z = 0.55}, .mass = 1.0},
      {.position = {.x = 0.57, .y = 0.55, .z = 0.55}, .mass = 1.0},
  };
  auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  const std::array<SceneMaterialKind, 1> kinds = {SceneMaterialKind::kPlainLiquid};
  auto scene = BuildStageScene(*std::move(uniform), specs, kinds, {});
  ASSERT_TRUE(scene.has_value());
  const double not_a_number = std::numeric_limits<double>::quiet_NaN();
  ASSERT_TRUE(ApplyVelocityToParticle(
                  scene->scene_particles,
                  scene->test_grid->grid,
                  2,
                  {.x = not_a_number, .y = 0.0, .z = 0.0}
  )
                  .has_value());
  const auto value_alone = ApplyStageToScene(*scene, kNoMinimum);
  ASSERT_FALSE(value_alone.has_value());
  EXPECT_EQ(value_alone.error().error, TransferError::kBadInput);
  EXPECT_EQ(value_alone.error().particle_id, 2U);
  ASSERT_TRUE(
      ApplyPositionToParticle(scene->scene_particles, scene->test_grid->grid, 1, {.x = 0.15, .y = 0.55, .z = 0.55})
          .has_value()
  );
  const auto both = ApplyStageToScene(*scene, kNoMinimum);
  ASSERT_FALSE(both.has_value());
  EXPECT_EQ(both.error().error, TransferError::kParticlesNotGrouped);
}

// Two particles with different force matrices and rest volumes, in two cells, give the X face at (0.6, 0.55, 0.55) a
// force that is computed by hand. h = 0.1 m; on each axis the weight curve is 0.75 - d^2 for d (in widths) within 0.5
// and 0.5 (1.5 - |d|)^2 from 0.5 to 1.5, and the weights of a complete neighbourhood add up to 1, so the change of the
// weight with the particle's position is, per axis, -w'(d) / h times the other two weights.
//   A at (0.55, 0.55, 0.55): d = (0.5, 0, 0) widths, weights (0.5, 0.75, 0.75), w'(0.5) = -1, w'(0) = 0, so the
//     change is (10 x 0.75 x 0.75, 0, 0) = (5.625, 0, 0) 1/m.
//   B at (0.55, 0.65, 0.55): d = (0.5, -1, 0), weights (0.5, 0.125, 0.75), w'(-1) = 0.5, so the change is
//     (10 x 0.125 x 0.75, -10 x 0.5 x 0.5 x 0.75, 0) = (0.9375, -1.875, 0) 1/m.
// The force is -(V_A row_X(M_A) . change_A + V_B row_X(M_B) . change_B). The particles are stored in the order B, A;
// their matrices are given in grouped order, which the test reads from the particles' stable ids.
TEST(ParticlesToGrid, InternalForce_IsTheHandValueOfTwoParticles) {
  const std::array<ParticleSpec, 2> specs = {
      ParticleSpec{.position = {.x = 0.55, .y = 0.65, .z = 0.55}, .mass = 1.0, .rest_volume = 5e-4},
      {.position = {.x = 0.55, .y = 0.55, .z = 0.55}, .mass = 1.0, .rest_volume = 2e-3},
  };
  auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  const std::array<SceneMaterialKind, 1> kinds = {SceneMaterialKind::kPlainLiquid};
  auto scene = BuildStageScene(*std::move(uniform), specs, kinds, {});
  ASSERT_TRUE(scene.has_value());
  const Mat3 matrix_of_a = {.xx = 100, .xy = 3, .xz = 5, .yx = 7, .yy = 9, .yz = 13, .zx = 17, .zy = 19, .zz = 23};
  const Mat3 matrix_of_b =
      {.xx = 40, .xy = 30, .xz = 50, .yx = 11, .yy = 90, .yz = 130, .zx = 170, .zy = 190, .zz = 230};
  const std::optional<std::array<std::size_t, 2>> grouped_to_stored = FindGroupedOrder(*scene);
  ASSERT_TRUE(grouped_to_stored.has_value());
  // Grouped order is A then B, so it differs from the stored order (B, A); a stage that indexed by stored order would
  // read the matrices swapped.
  ASSERT_EQ((*grouped_to_stored)[0], 1U);
  ASSERT_EQ((*grouped_to_stored)[1], 0U);
  // Stored 0 is B, stored 1 is A.
  const std::array<Mat3, 2> stored_matrices = {matrix_of_b, matrix_of_a};
  const std::array<Mat3, 2> grouped_matrices = {
      stored_matrices[(*grouped_to_stored)[0]],
      stored_matrices[(*grouped_to_stored)[1]],
  };
  const std::array<const Mat3*, 1> matrix_per_material = {grouped_matrices.data()};
  ASSERT_TRUE(ApplyStageToScene(*scene, kNoMinimum, 1, matrix_per_material).has_value());
  const FaceData data = ReadFaceData(*scene);
  const auto face_place = FindFaceAt(*scene, Axis::kX, {.x = 0.6, .y = 0.55, .z = 0.55});
  ASSERT_TRUE(face_place.has_value());
  const double force_of_a = -2e-3 * (100 * 5.625);
  const double force_of_b = -5e-4 * ((40 * 0.9375) + (30 * -1.875));
  EXPECT_NEAR(data.force[*face_place], force_of_a + force_of_b, 1e-12);
  EXPECT_NEAR(force_of_a + force_of_b, -1.115625, 1e-12);
}

// ---- order of failures, and sides ----------------------------------------------------------------------------------

constexpr double kInfinity = std::numeric_limits<double>::infinity();

// The grouped index (position in the arrays of material 0) of the particle with `particle_id`, or nullopt.
std::optional<std::size_t> FindGroupedIndexOfId(const StageScene& scene, std::uint64_t particle_id) {
  const auto fields =
      particles::BuildFieldsToRead(scene.scene_particles.particles_try, 0, scene.test_grid->grid.all_blocks());
  if (!fields.has_value()) {
    return std::nullopt;
  }
  for (std::size_t index = 0; index < fields->particle_count; ++index) {
    if (fields->id[index] == particle_id) {
      return index;
    }
  }
  return std::nullopt;
}

// `count` specs of material 0 (ids 1..count), 1 kg each, along x at y = z = 0.15 m, far from the particles a test
// places by hand. The spec of id n stands at x 0.05 + 0.1 (n mod 12) m, so the cells 0..11 on x, in three blocks.
std::vector<ParticleSpec> BuildFillerSpecs(std::size_t count) {
  std::vector<ParticleSpec> specs;
  for (std::size_t index = 0; index < count; ++index) {
    ParticleSpec spec;
    spec.position = {.x = 0.05 + (0.1 * static_cast<double>((index + 1) % 12)), .y = 0.15, .z = 0.15};
    spec.mass = 1.0;
    spec.velocity = {.x = 1.0, .y = 0.0, .z = 0.0};
    specs.push_back(spec);
  }
  return specs;
}

// Eighteen particles of two materials (ids 1 to 14 of material 0, 15 to 18 of material 1) on the uniform grid. The
// particle of id 12 stands in cell place 0 of the cell block with cells 4..7 on each axis and the particle of id 5 in
// place 40 of it, so id 12 comes before id 5 in grouped order. Both are bad when a test writes a velocity to them.
std::optional<StageScene> BuildTwoBadParticleScene() {
  std::vector<ParticleSpec> specs = BuildFillerSpecs(18);
  for (std::size_t index = 14; index < 18; ++index) {
    specs[index].material_index = 1;
  }
  specs[11].position = {.x = 0.45, .y = 0.45, .z = 0.45};
  specs[4].position = {.x = 0.45, .y = 0.65, .z = 0.65};
  auto uniform = BuildUniformGrid(RunOn::kCpu);
  if (!uniform.has_value()) {
    return std::nullopt;
  }
  const std::array<SceneMaterialKind, 2> kinds = {
      SceneMaterialKind::kLiquidWithPlateSide,
      SceneMaterialKind::kLiquidWithPlateSide,
  };
  return BuildStageScene(*std::move(uniform), specs, kinds, {});
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ParticlesToGrid, NonFiniteVelocity_IsBadInputForLowestId) {
  auto scene = BuildTwoBadParticleScene();
  ASSERT_TRUE(scene.has_value());
  const std::optional<std::size_t> index_of_5 = FindGroupedIndexOfId(*scene, 5);
  const std::optional<std::size_t> index_of_12 = FindGroupedIndexOfId(*scene, 12);
  ASSERT_TRUE(index_of_5.has_value());
  ASSERT_TRUE(index_of_12.has_value());
  ASSERT_LT(*index_of_12, *index_of_5);  // A report of the first bad particle in grouped order would name id 12.
  // Id 16 is of material 1: a stage that reads only the last material, or reports the last bad one, reports id 16
  // instead of id 5.
  for (const std::uint64_t particle_id : {std::uint64_t{5}, std::uint64_t{12}, std::uint64_t{16}}) {
    ASSERT_TRUE(ApplyVelocityToParticle(
                    scene->scene_particles,
                    scene->test_grid->grid,
                    particle_id,
                    {.x = kInfinity, .y = 0.0, .z = 0.0}
    )
                    .has_value());
  }
  const auto result = ApplyStageToScene(*scene, kNoMinimum);
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().error, TransferError::kBadInput);
  EXPECT_EQ(result.error().particle_id, 5U);
  EXPECT_EQ(result.error().magnitude, kInfinity);
  EXPECT_EQ(scene->scene_arrays.grid_from_particles.step_try, 0U);
}

// Ids 9 and 4 of material 0 and id 14 of material 1 carry a plate side that no face carries (no solid: every face
// holds {0, kNoPlate}), so none has a same-side face. Id 9 stands in an earlier cell place than id 4. The lowest id is
// reported, with the axis X, the first axis the particle sums look at.
TEST(ParticlesToGrid, NoSameSideFace_IsReportedForLowestId) {
  std::vector<ParticleSpec> specs = BuildFillerSpecs(14);
  specs[8].position = {.x = 0.45, .y = 0.65, .z = 0.45};  // Id 9, cell place 8 of its block.
  specs[3].position = {.x = 0.45, .y = 0.75, .z = 0.65};  // Id 4, cell place 44 of its block.
  specs[8].plate_side = kAgainstPlate;
  specs[3].plate_side = kAgainstPlate;
  // Id 14 is of material 1 and has no face on its side either: a stage that reads only the last material, or
  // reports the last bad one, reports id 14 instead of id 4.
  specs[13].material_index = 1;
  specs[13].plate_side = kAgainstPlate;
  auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  const std::array<SceneMaterialKind, 2> kinds = {
      SceneMaterialKind::kLiquidWithPlateSide,
      SceneMaterialKind::kLiquidWithPlateSide,
  };
  auto scene = BuildStageScene(*std::move(uniform), specs, kinds, {});
  ASSERT_TRUE(scene.has_value());
  const std::optional<std::size_t> index_of_4 = FindGroupedIndexOfId(*scene, 4);
  const std::optional<std::size_t> index_of_9 = FindGroupedIndexOfId(*scene, 9);
  ASSERT_TRUE(index_of_4.has_value());
  ASSERT_TRUE(index_of_9.has_value());
  ASSERT_LT(*index_of_9, *index_of_4);
  const auto result = ApplyStageToScene(*scene, kNoMinimum);
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().error, TransferError::kNoFaceOnSameSide);
  EXPECT_EQ(result.error().particle_id, 4U);
  EXPECT_EQ(result.error().axis, Axis::kX);
  EXPECT_EQ(scene->scene_arrays.grid_from_particles.step_try, 0U);
}

// The side a face carries in the three-sides test, by the height of its centre: below 0.52 m no plate, from 0.52 to
// 0.68 m the plate kPlateId against its normal, from 0.68 m a plate 9 along its normal. The thresholds sit between the
// face centres (multiples of 0.05 m), so no rounding decides a face.
contact::PlateSide FindSideByHeight(Vec3 face_position, Axis /*axis*/) {
  constexpr contact::PlateSide kOtherPlateAlong = {.plate_id = 9, .side = contact::SolidSide::kAlongNormal};
  if (face_position.z < 0.52) {
    return {};
  }
  return face_position.z < 0.68 ? kAgainstPlate : kOtherPlateAlong;
}

// Ids 28, 29 and 30 stand in cells of one block at heights 0.49, 0.56 and 0.69 m, on three different plate sides, each
// with faces of its own side around it. The faces in the middle height are reached by all three, so a third side
// reaches them. The failure names the lowest such face, and the particle that brings the third side (id 30, the last
// of the three in the visit).
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ParticlesToGrid, ThreeSides_IsTooManySidesAtFace) {
  std::vector<ParticleSpec> specs = BuildFillerSpecs(30);
  specs[27].position = {.x = 0.55, .y = 0.55, .z = 0.49};
  specs[28].position = {.x = 0.55, .y = 0.55, .z = 0.56};
  specs[28].plate_side = kAgainstPlate;
  specs[29].position = {.x = 0.55, .y = 0.55, .z = 0.69};
  specs[29].plate_side = {.plate_id = 9, .side = contact::SolidSide::kAlongNormal};
  auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  const std::array<SceneMaterialKind, 1> kinds = {SceneMaterialKind::kLiquidWithPlateSide};
  auto scene = BuildStageScene(*std::move(uniform), specs, kinds, {});
  ASSERT_TRUE(scene.has_value());
  ASSERT_TRUE(
      ApplySolidsAtFacesByFunction(scene->scene_arrays.solids_at_start, scene->test_grid->grid, 0.0, FindSideByHeight)
          .has_value()
  );
  const auto result = ApplyStageToScene(*scene, kNoMinimum);
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().error, TransferError::kTooManySidesAtFace);
  EXPECT_EQ(result.error().particle_id, 30U);

  // The lowest face reached by the three particles is the one reported. The reference lists every particle that
  // reaches a face, whatever its side.
  const grid::GridTables tables = scene->test_grid->grid.tables(RunOn::kCpu);
  const std::array<ReferenceParticle, 3> three = {
      ReferenceParticle{.id = 28, .position = specs[27].position},
      ReferenceParticle{.id = 29, .position = specs[28].position},
      ReferenceParticle{.id = 30, .position = specs[29].position},
  };
  std::optional<std::uint32_t> lowest_face_reached_by_three;
  const std::size_t place_count = std::size_t{tables.block_count} * grid::kFacePlacesPerBlock;
  for (std::size_t place = 0; place < place_count && !lowest_face_reached_by_three.has_value(); ++place) {
    if (tables.face_piece_kinds[place] == grid::FacePieceKind::kNotAPiece) {
      continue;
    }
    const grid::FacePlaceIndex face = {.value = static_cast<std::uint32_t>(place)};
    const FaceVisit visit = BuildFaceVisitReference(tables, three, face, FaceSidesAtPlaces{});
    if (visit.id.size() == three.size()) {
      lowest_face_reached_by_three = face.value;
    }
  }
  ASSERT_TRUE(lowest_face_reached_by_three.has_value());
  EXPECT_EQ(result.error().face.value, *lowest_face_reached_by_three);
  EXPECT_EQ(result.error().axis, grid::ToAxis(result.error().face));
}

TEST(ParticlesToGrid, ParticleMovedOneUlp_IsParticlesNotGrouped) {
  const std::array<ParticleSpec, 3> specs = {
      ParticleSpec{.position = {.x = 0.55, .y = 0.55, .z = 0.55}, .mass = 1.0},
      {.position = {.x = 0.57, .y = 0.55, .z = 0.55}, .mass = 1.0},
      {.position = {.x = 0.35, .y = 0.55, .z = 0.55}, .mass = 1.0},
  };
  auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  const std::array<SceneMaterialKind, 1> kinds = {SceneMaterialKind::kPlainLiquid};
  auto scene = BuildStageScene(*std::move(uniform), specs, kinds, {});
  ASSERT_TRUE(scene.has_value());
  ASSERT_TRUE(ApplyStageToScene(*scene, kNoMinimum).has_value());
  const double moved_x = std::nextafter(0.57, kInfinity);
  ASSERT_NE(moved_x, 0.57);
  ASSERT_TRUE(
      ApplyPositionToParticle(scene->scene_particles, scene->test_grid->grid, 2, {.x = moved_x, .y = 0.55, .z = 0.55})
          .has_value()
  );
  const auto result = ApplyStageToScene(*scene, kNoMinimum);
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().error, TransferError::kParticlesNotGrouped);
  EXPECT_EQ(result.error().particle_id, 2U);
}

// A position set after the grouping is never accepted: +infinity moved the particle out of its group, a NaN passes the
// comparison of the grouping check (NaN is not above the limit) and is stopped by the explicit finite check.
TEST(ParticlesToGrid, NonFinitePositionAfterGrouping_IsNeverAccepted) {
  const std::array<ParticleSpec, 2> specs = {
      ParticleSpec{.position = {.x = 0.55, .y = 0.55, .z = 0.55}, .mass = 1.0},
      {.position = {.x = 0.57, .y = 0.55, .z = 0.55}, .mass = 1.0},
  };
  auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  const std::array<SceneMaterialKind, 1> kinds = {SceneMaterialKind::kPlainLiquid};
  auto scene = BuildStageScene(*std::move(uniform), specs, kinds, {});
  ASSERT_TRUE(scene.has_value());
  ASSERT_TRUE(
      ApplyPositionToParticle(scene->scene_particles, scene->test_grid->grid, 2, {.x = kInfinity, .y = 0.55, .z = 0.55})
          .has_value()
  );
  const auto infinite = ApplyStageToScene(*scene, kNoMinimum);
  ASSERT_FALSE(infinite.has_value());
  EXPECT_EQ(infinite.error().error, TransferError::kParticlesNotGrouped);
  EXPECT_EQ(infinite.error().particle_id, 2U);
  ASSERT_TRUE(ApplyPositionToParticle(
                  scene->scene_particles,
                  scene->test_grid->grid,
                  2,
                  {.x = std::numeric_limits<double>::quiet_NaN(), .y = 0.55, .z = 0.55}
  )
                  .has_value());
  const auto not_a_number = ApplyStageToScene(*scene, kNoMinimum);
  ASSERT_FALSE(not_a_number.has_value());
  EXPECT_EQ(not_a_number.error().error, TransferError::kBadInput);
  EXPECT_EQ(not_a_number.error().particle_id, 2U);
}

// The side a face carries in the null-side test: faces with their centre at x of 0.7 m or more carry the plate kPlateId
// along its normal, the others no plate.
contact::PlateSide FindSideBeyondSeven(Vec3 face_position, Axis /*axis*/) {
  return face_position.x >= 0.7 - 1e-9
      ? contact::PlateSide{.plate_id = kPlateId, .side = contact::SolidSide::kAlongNormal}
      : contact::PlateSide{};
}

// The mass and weight sums on the faces at x of 0.7 m or more when `specs` run on the uniform grid with no plate
// anywhere. Gives 0 when the scene cannot be built or the stage fails.
double ComputeMassBeyondSevenWithNoPlate(std::span<const ParticleSpec> specs) {
  auto uniform = BuildUniformGrid(RunOn::kCpu);
  if (!uniform.has_value()) {
    return 0.0;
  }
  const std::array<SceneMaterialKind, 1> kinds = {SceneMaterialKind::kPlainLiquid};
  auto scene = BuildStageScene(*std::move(uniform), specs, kinds, {});
  if (!scene.has_value() || !ApplyStageToScene(*scene, kNoMinimum).has_value()) {
    return 0.0;
  }
  const FaceData data = ReadFaceData(*scene);
  const grid::GridTables tables = scene->test_grid->grid.tables(RunOn::kCpu);
  double mass_beyond_seven = 0;
  for (std::size_t place = 0; place < data.mass.size(); ++place) {
    if (data.piece_kind[place] == grid::FacePieceKind::kNotAPiece) {
      continue;
    }
    const Vec3 centre = grid::ComputeFacePosition(tables, {.value = static_cast<std::uint32_t>(place)});
    if (centre.x >= 0.7 - 1e-9) {
      mass_beyond_seven += data.mass[place] + data.weight_sum[place];
    }
  }
  return mass_beyond_seven;
}

// Particles of a material with no plate_side array read as {0, kNoPlate}: they add to the faces that carry no plate and
// stay out of the faces beyond 0.7 m that carry one. The same particles with an explicit {0, kNoPlate} give the same
// output field for field. A null read as "any side" would put mass on the faces at 0.7 m and beyond.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ParticlesToGrid, NullPlateSide_ReadsAsNoPlate) {
  std::vector<ParticleSpec> specs;
  const std::array<double, 8> xs = {0.5, 0.52, 0.54, 0.56, 0.58, 0.6, 0.61, 0.62};
  for (std::size_t index = 0; index < xs.size(); ++index) {
    ParticleSpec spec;
    spec.position = {.x = xs[index], .y = 0.5 + (0.01 * static_cast<double>(index)), .z = 0.55};
    spec.mass = 1.0 + static_cast<double>(index);
    spec.velocity = {.x = 1.0 + static_cast<double>(index), .y = -2.0, .z = 0.5};
    specs.push_back(spec);
  }
  std::vector<std::vector<std::uint64_t>> words;
  for (const SceneMaterialKind kind : {SceneMaterialKind::kPlainLiquid, SceneMaterialKind::kLiquidWithPlateSide}) {
    auto uniform = BuildUniformGrid(RunOn::kCpu);
    ASSERT_TRUE(uniform.has_value());
    const std::array<SceneMaterialKind, 1> kinds = {kind};
    auto scene = BuildStageScene(*std::move(uniform), specs, kinds, {});
    ASSERT_TRUE(scene.has_value());
    ASSERT_TRUE(ApplySolidsAtFacesByFunction(
                    scene->scene_arrays.solids_at_start,
                    scene->test_grid->grid,
                    0.0,
                    FindSideBeyondSeven
    )
                    .has_value());
    const auto result = ApplyStageToScene(*scene, kNoMinimum);
    ASSERT_TRUE(result.has_value());
    EXPECT_GT(result->face_count_from_particles, 0U);
    const FaceData data = ReadFaceData(*scene);
    const grid::GridTables tables = scene->test_grid->grid.tables(RunOn::kCpu);
    double mass_beyond_seven = 0;
    double mass_elsewhere = 0;
    for (std::size_t place = 0; place < data.mass.size(); ++place) {
      if (data.piece_kind[place] == grid::FacePieceKind::kNotAPiece) {
        continue;
      }
      const Vec3 centre = grid::ComputeFacePosition(tables, {.value = static_cast<std::uint32_t>(place)});
      const bool is_beyond_seven = centre.x >= 0.7 - 1e-9;
      (is_beyond_seven ? mass_beyond_seven : mass_elsewhere) += data.mass[place] + data.weight_sum[place];
    }
    EXPECT_EQ(mass_beyond_seven, 0.0);
    EXPECT_GT(mass_elsewhere, 0.0);
    // The particles do reach the faces at 0.7 m and beyond when those carry no plate, so the zero above is the plate
    // side's doing: a null side read as "any side" would give mass there.
    EXPECT_GT(ComputeMassBeyondSevenWithNoPlate(specs), 0.0);
    words.push_back(ToFieldWords(
        scene->test_grid->grid,
        scene->test_grid->grid.all_blocks(),
        scene->scene_arrays.grid_from_particles
    ));
  }
  ASSERT_EQ(words.size(), 2U);
  EXPECT_FALSE(words[0].empty());
  EXPECT_EQ(words[0], words[1]);
}

}  // namespace
}  // namespace fluidity::transfer
