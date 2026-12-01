#include "fluidity/transfer/face_sums.h"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/mat3.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/find_cell_at.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/nearby_face_weights.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles_try.h"
#include "fluidity/transfer/face_value_types.h"
#include "fluidity/transfer/on_processor_views.h"
#include "fluidity/transfer/same_side_weights.h"
#include "fluidity/transfer/testing/face_visit_reference.h"
#include "fluidity/transfer/testing/transfer_scenes.h"
#include "fluidity/transfer/transfer_arrays.h"
#include "fluidity/transfer/transfer_error.h"

namespace fluidity::transfer {
namespace {

constexpr contact::PlateSide kNoSide = {};

grid::FaceWeight BuildFaceWeight(double weight, Vec3 offset_from_mean, Vec3 weight_change) {
  return {
      .face = {.value = 0},
      .weight = weight,
      .offset = {.x = 0, .y = 0, .z = 0},
      .offset_from_mean = offset_from_mean,
      .weight_change = weight_change,
  };
}

TEST(ComputeFaceContribution, NoFittedChange_MomentumIsMassTimesVelocity) {
  const grid::FaceWeight face_weight = BuildFaceWeight(0.5, {.x = 1, .y = 1, .z = 1}, {.x = 0, .y = 0, .z = 0});
  const FaceContribution contribution =
      ComputeFaceContribution(face_weight, Axis::kX, 2.0, {.x = 3, .y = 4, .z = 5}, nullptr, nullptr, 0.0);
  EXPECT_EQ(contribution.mass, 1.0);
  EXPECT_EQ(contribution.momentum, 3.0);
  EXPECT_EQ(contribution.force, 0.0);
  EXPECT_EQ(contribution.weight, 0.5);
}

// 0.1 x 0.3 x 0.7 groups as (0.1 x 0.3) x 0.7 = 0.020999999999999998 and as 0.1 x (0.3 x 0.7) = 0.021.
TEST(ComputeFaceContribution, MassTimesWeightFirst_ThenTimesTheVelocityTerm) {
  const grid::FaceWeight face_weight = BuildFaceWeight(0.3, {.x = 0, .y = 0, .z = 0}, {.x = 0, .y = 0, .z = 0});
  const FaceContribution contribution =
      ComputeFaceContribution(face_weight, Axis::kX, 0.1, {.x = 0.7, .y = 0, .z = 0}, nullptr, nullptr, 0.0);
  const double mass_term = 0.1 * 0.3;
  EXPECT_EQ(contribution.mass, mass_term);
  EXPECT_EQ(contribution.momentum, mass_term * 0.7);
  EXPECT_NE(contribution.momentum, 0.1 * (0.3 * 0.7));
}

TEST(ComputeFaceContribution, AlongYAndZ_TakeTheVelocityOfThatAxis) {
  const grid::FaceWeight face_weight = BuildFaceWeight(0.5, {.x = 0, .y = 0, .z = 0}, {.x = 0, .y = 0, .z = 0});
  const Vec3 velocity = {.x = 3, .y = 4, .z = 5};
  const FaceContribution along_y = ComputeFaceContribution(face_weight, Axis::kY, 2.0, velocity, nullptr, nullptr, 0.0);
  const FaceContribution along_z = ComputeFaceContribution(face_weight, Axis::kZ, 2.0, velocity, nullptr, nullptr, 0.0);
  EXPECT_EQ(along_y.momentum, 4.0);
  EXPECT_EQ(along_z.momentum, 5.0);
}

TEST(ComputeFaceContribution, FittedChange_AddsTheMatrixRowOfTheAxisDotTheOffsetFromTheMean) {
  const grid::FaceWeight face_weight = BuildFaceWeight(0.5, {.x = 1, .y = 0, .z = -1}, {.x = 0, .y = 0, .z = 0});
  const Mat3 fitted_velocity_change = {.xx = 1, .xy = 2, .xz = 3, .yx = 4, .yy = 5, .yz = 6, .zx = 7, .zy = 8, .zz = 9};
  // Matrix row y is {4, 5, 6}: dot {1, 0, -1} = -2, so the velocity term is 4 - 2 = 2 and the momentum 1 x 2.
  const FaceContribution contribution = ComputeFaceContribution(
      face_weight,
      Axis::kY,
      2.0,
      {.x = 3, .y = 4, .z = 5},
      &fitted_velocity_change,
      nullptr,
      0.0
  );
  EXPECT_EQ(contribution.mass, 1.0);
  EXPECT_EQ(contribution.momentum, 2.0);
}

TEST(ComputeFaceContribution, InternalForce_IsMinusRestVolumeTimesRowDotWeightChange) {
  const grid::FaceWeight face_weight = BuildFaceWeight(0.5, {.x = 0, .y = 0, .z = 0}, {.x = 4, .y = 5, .z = 6});
  const Mat3 internal_force_per_area =
      {.xx = 1, .xy = 2, .xz = 3, .yx = 7, .yy = 8, .yz = 9, .zx = 0, .zy = 0, .zz = 0};
  const FaceContribution contribution = ComputeFaceContribution(
      face_weight,
      Axis::kX,
      2.0,
      {.x = 3, .y = 4, .z = 5},
      nullptr,
      &internal_force_per_area,
      2e-3
  );
  EXPECT_EQ(contribution.force, -0.064);
}

// The particles of one test with the arrays ComputeFaceSums reads, on the uniform grid.
struct SumsScene {
  std::unique_ptr<grid::TestGrid> test_grid;  // First, so it is destroyed last.
  SceneParticles scene_particles;
  SceneArrays scene_arrays;
  std::vector<particles::ParticleFields> fields;
  std::vector<grid::NearbyFaceSums> particle_sums;
  std::vector<std::uint64_t> material_offset;
  std::vector<std::uint32_t> counted_material_index;
  grid::GridTables tables{};
};

// Reads the newest fields of every material.
bool ApplyFieldsRefresh(SumsScene& scene) {
  scene.fields.clear();
  for (std::size_t material = 0; material < scene.scene_particles.particles_try.material_count(); ++material) {
    const auto fields =
        particles::BuildFieldsToRead(scene.scene_particles.particles_try, material, scene.test_grid->grid.all_blocks());
    if (!fields.has_value()) {
      return false;
    }
    scene.fields.push_back(*fields);
  }
  return true;
}

// Builds the scene: the particles (one material for each kind, grouped), the solids at the faces (a plate side by
// face position when `plate_side_at_face` is set, else no solid), and the sums of every particle at the side its
// plate_side array gives. Empty when a step fails or a particle has no face on its side.
std::optional<SumsScene> BuildSumsScene(
    std::span<const ParticleSpec> specs,
    std::span<const SceneMaterialKind> kinds,
    const std::function<contact::PlateSide(Vec3, Axis)>& plate_side_at_face
) {
  auto uniform = BuildUniformGrid(RunOn::kCpu);
  if (!uniform.has_value()) {
    return std::nullopt;
  }
  auto test_grid = std::make_unique<grid::TestGrid>(*std::move(uniform));
  const auto materials = BuildSceneMaterials(kinds);
  auto scene_particles = BuildSceneParticles(RunOn::kCpu, test_grid->grid, specs, materials);
  if (!scene_particles.has_value()) {
    return std::nullopt;
  }
  auto scene_arrays =
      BuildSceneArrays(RunOn::kCpu, scene_particles->owner->particles, test_grid->grid, 1, FilledFromSolved::kNotKept);
  if (!scene_arrays.has_value()) {
    return std::nullopt;
  }
  const bool is_solid_applied = plate_side_at_face
      ? ApplySolidsAtFacesByFunction(scene_arrays->solids_at_start, test_grid->grid, 0.0, plate_side_at_face)
            .has_value()
      : ApplySolidsAtFaces(scene_arrays->solids_at_start, test_grid->grid, {}, 0.0).has_value();
  if (!is_solid_applied) {
    return std::nullopt;
  }
  const grid::GridTables tables = test_grid->grid.tables(RunOn::kCpu);
  SumsScene scene{
      .test_grid = std::move(test_grid),
      .scene_particles = std::move(*scene_particles),
      .scene_arrays = std::move(*scene_arrays),
      .fields = {},
      .particle_sums = {},
      .material_offset = {},
      .counted_material_index = {},
      .tables = tables,
  };
  if (!ApplyFieldsRefresh(scene)) {
    return std::nullopt;
  }
  const SolidsAtFacesOnProcessor solids = ToSolidsAtFacesOnProcessor(scene.scene_arrays.solids_at_start);
  std::uint64_t particle_count = 0;
  for (std::size_t material = 0; material < scene.fields.size(); ++material) {
    scene.material_offset.push_back(particle_count);
    scene.counted_material_index.push_back(static_cast<std::uint32_t>(material));
    particle_count += scene.fields[material].particle_count;
  }
  scene.particle_sums.resize(particle_count * 3);
  for (std::size_t material = 0; material < scene.fields.size(); ++material) {
    const particles::ParticleFields& fields = scene.fields[material];
    for (std::size_t particle = 0; particle < fields.particle_count; ++particle) {
      TransferError error = TransferError::kInternalFault;
      Axis failing_axis = Axis::kX;
      const contact::PlateSide side = fields.plate_side == nullptr ? kNoSide : fields.plate_side[particle];
      const ParticleSums sums =
          ComputeParticleSums(scene.tables, fields.position[particle], side, solids, &error, &failing_axis);
      if (error != TransferError::kNone) {
        return std::nullopt;
      }
      for (std::size_t axis = 0; axis < 3; ++axis) {
        scene.particle_sums[(scene.material_offset[material] + particle) * 3 + axis] = sums.axis[axis];
      }
    }
  }
  return scene;
}

FaceSumsInputs BuildInputs(const SumsScene& scene, double min_weight_sum_at_face) {
  return {
      .fields = scene.fields.data(),
      .counted_count = static_cast<std::uint32_t>(scene.counted_material_index.size()),
      .counted_material_index = scene.counted_material_index.data(),
      .particle_sums = scene.particle_sums.data(),
      .material_offset = scene.material_offset.data(),
      .solids = ToSolidsAtFacesOnProcessor(scene.scene_arrays.solids_at_start),
      .internal_force_per_area = nullptr,
      .min_weight_sum_at_face = min_weight_sum_at_face,
  };
}

// The weight that particle `particle` of material 0 gives the X face `face`.
double ComputeWeightOnXFace(const SumsScene& scene, std::size_t particle, grid::FacePlaceIndex face) {
  const Vec3 position = scene.fields[0].position[particle];
  const grid::CellPlaceIndex cell = grid::FindCellAt(scene.tables, position);
  return grid::ComputeFaceWeight(scene.tables, face, position, cell, scene.particle_sums[particle * 3]).weight;
}

constexpr std::array<SceneMaterialKind, 1> kOnePlainLiquid = {SceneMaterialKind::kPlainLiquid};

// A single particle that carries no fitted change.
ParticleSpec BuildPlainParticle(Vec3 position, Vec3 velocity, double mass) {
  ParticleSpec spec;
  spec.position = position;
  spec.velocity = velocity;
  spec.mass = mass;
  spec.flags = particles::kHasOwnMotion;
  return spec;
}

TEST(ComputeFaceSums, FaceWithOneParticle_EqualsItsContribution) {
  const std::array<ParticleSpec, 1> specs = {
      BuildPlainParticle({.x = 0.42, .y = 0.55, .z = 0.56}, {.x = 3, .y = 0, .z = 0}, 2.0),
  };
  const auto scene = BuildSumsScene(specs, kOnePlainLiquid, {});
  ASSERT_TRUE(scene.has_value());
  const grid::FaceWeight face_weight = grid::ComputeFaceWeight(
      scene->tables,
      kTwoCountedMaterialsFace,
      specs[0].position,
      grid::FindCellAt(scene->tables, specs[0].position),
      scene->particle_sums[0]
  );
  ASSERT_GT(face_weight.weight, 0.0);
  const FaceContribution contribution = ComputeFaceContribution(
      face_weight,
      Axis::kX,
      2.0,
      specs[0].velocity,
      nullptr,
      nullptr,
      scene->fields[0].rest_volume[0]
  );
  TransferFailure failure;
  const FaceSums face_sums =
      ComputeFaceSums(scene->tables, kTwoCountedMaterialsFace, BuildInputs(*scene, 0.0), &failure);
  EXPECT_EQ(failure.error, TransferError::kNone);
  EXPECT_EQ(face_sums.mass, contribution.mass);
  EXPECT_EQ(face_sums.momentum, contribution.momentum);
  EXPECT_EQ(face_sums.force, 0.0);
  EXPECT_EQ(face_sums.weight_sum, contribution.weight);
  EXPECT_EQ(face_sums.velocity, contribution.momentum / contribution.mass);
  EXPECT_EQ(face_sums.kind, FaceValueKind::kFromParticles);
  EXPECT_EQ(face_sums.sides_reaching.count, 1);
  EXPECT_EQ(face_sums.sides_reaching.side[0], kNoSide);
}

// The face weight that the first particle of `material` gives the face kTwoCountedMaterialsFace.
grid::FaceWeight ComputeWeightOfFirstParticle(const SumsScene& scene, std::size_t material) {
  const Vec3 position = scene.fields[material].position[0];
  return grid::ComputeFaceWeight(
      scene.tables,
      kTwoCountedMaterialsFace,
      position,
      grid::FindCellAt(scene.tables, position),
      scene.particle_sums[scene.material_offset[material] * 3]
  );
}

// Two materials with one particle each, near the X face of kTwoCountedMaterialsFace. Material 0's particle carries a
// fitted velocity change and its material has no force array; material 1's particle has a fitted velocity change in its
// array that its flags do not carry, and its material has a force array. The face adds the two contributions in
// material order, so the fitted change reaches the momentum of the first only and the force comes from the second only.
TEST(ComputeFaceSums, FittedChangeFlag_GatesTheMatrixWhileTheForceArrayFollowsItsMaterial) {
  const Mat3 fitted_velocity_change = {.xx = 2, .xy = 0, .xz = 0, .yx = 0, .yy = 0, .yz = 0, .zx = 0, .zy = 0, .zz = 0};
  std::array<ParticleSpec, 2> specs = {
      BuildPlainParticle({.x = 0.42, .y = 0.55, .z = 0.56}, {.x = 3, .y = 0, .z = 0}, 2.0),
      BuildPlainParticle({.x = 0.43, .y = 0.55, .z = 0.56}, {.x = 5, .y = 0, .z = 0}, 4.0),
  };
  specs[0].fitted_velocity_change = fitted_velocity_change;
  specs[0].flags = particles::kHasOwnMotion | particles::kCarriesFittedChange;
  specs[1].fitted_velocity_change = fitted_velocity_change;
  specs[1].material_index = 1;
  const std::array<SceneMaterialKind, 2> kinds = {SceneMaterialKind::kPlainLiquid, SceneMaterialKind::kPlainLiquid};
  const auto scene = BuildSumsScene(specs, kinds, {});
  ASSERT_TRUE(scene.has_value());
  const std::vector<Mat3> force_matrices_of_material_1 = {
      {.xx = 1, .xy = 2, .xz = 3, .yx = 0, .yy = 0, .yz = 0, .zx = 0, .zy = 0, .zz = 0},
  };
  const std::array<const Mat3*, 2> force_matrices_by_material = {nullptr, force_matrices_of_material_1.data()};
  FaceSumsInputs inputs = BuildInputs(*scene, 0.0);
  inputs.internal_force_per_area = force_matrices_by_material.data();

  const grid::FaceWeight weight_0 = ComputeWeightOfFirstParticle(*scene, 0);
  const grid::FaceWeight weight_1 = ComputeWeightOfFirstParticle(*scene, 1);
  ASSERT_GT(weight_0.weight, 0.0);
  ASSERT_GT(weight_1.weight, 0.0);
  const double offset_dot = 2.0 * weight_0.offset_from_mean.x;
  const double expected_momentum_0 = (2.0 * weight_0.weight) * (3.0 + offset_dot);
  const double expected_momentum_1 = (4.0 * weight_1.weight) * 5.0;
  const double rest_volume_1 = scene->fields[1].rest_volume[0];
  const double expected_force_1 =
      -(rest_volume_1
        * (1.0 * weight_1.weight_change.x + 2.0 * weight_1.weight_change.y + 3.0 * weight_1.weight_change.z));
  ASSERT_NE(offset_dot, 0.0);
  ASSERT_NE(expected_force_1, 0.0);

  TransferFailure failure;
  const FaceSums face_sums = ComputeFaceSums(scene->tables, kTwoCountedMaterialsFace, inputs, &failure);
  EXPECT_EQ(failure.error, TransferError::kNone);
  EXPECT_EQ(face_sums.momentum, expected_momentum_0 + expected_momentum_1);
  EXPECT_EQ(face_sums.force, 0.0 + expected_force_1);
  EXPECT_EQ(face_sums.sides_reaching.count, 1);
}

TEST(ComputeFaceSums, WeightSumAtTheMinimum_IsTooFewParticlesWithVelocityZero) {
  const std::array<ParticleSpec, 1> specs = {
      BuildPlainParticle({.x = 0.42, .y = 0.55, .z = 0.56}, {.x = 3, .y = 0, .z = 0}, 2.0),
  };
  const auto scene = BuildSumsScene(specs, kOnePlainLiquid, {});
  ASSERT_TRUE(scene.has_value());
  const double weight = ComputeWeightOnXFace(*scene, 0, kTwoCountedMaterialsFace);
  TransferFailure failure;
  const FaceSums at_minimum =
      ComputeFaceSums(scene->tables, kTwoCountedMaterialsFace, BuildInputs(*scene, weight), &failure);
  EXPECT_EQ(at_minimum.kind, FaceValueKind::kTooFewParticles);
  EXPECT_EQ(at_minimum.velocity, 0.0);
  EXPECT_EQ(at_minimum.weight_sum, weight);
  EXPECT_NE(at_minimum.momentum, 0.0);
}

TEST(ComputeFaceSums, NoParticleReachesTheFace_IsNoValueWithNoSide) {
  const std::array<ParticleSpec, 1> specs = {
      BuildPlainParticle({.x = 0.9, .y = 0.9, .z = 0.9}, {.x = 3, .y = 0, .z = 0}, 2.0),
  };
  const auto scene = BuildSumsScene(specs, kOnePlainLiquid, {});
  ASSERT_TRUE(scene.has_value());
  TransferFailure failure;
  const FaceSums face_sums =
      ComputeFaceSums(scene->tables, kTwoCountedMaterialsFace, BuildInputs(*scene, 0.0), &failure);
  EXPECT_EQ(face_sums.kind, FaceValueKind::kNoValue);
  EXPECT_EQ(face_sums.weight_sum, 0.0);
  EXPECT_EQ(face_sums.mass, 0.0);
  EXPECT_EQ(face_sums.sides_reaching.count, 0);
}

// Three particles of three plate sides around the X face at {0.5, 0.55, 0.55}, in the cells y = 4, 5 and 6. The faces
// carry the side A below y = 0.5 m, B from 0.5 m below 0.6 m and C from 0.6 m, so each particle has faces of its own
// side on every axis, and the face at y = 0.55 m is on B.
constexpr contact::PlateSide kSideA = {.plate_id = 7, .side = contact::SolidSide::kAgainstNormal};
constexpr contact::PlateSide kSideB = {.plate_id = 8, .side = contact::SolidSide::kAlongNormal};
constexpr contact::PlateSide kSideC = {.plate_id = 9, .side = contact::SolidSide::kAlongNormal};

// The X face piece centred at `position`, or an index of no face.
grid::FacePlaceIndex FindXFaceAt(const grid::GridTables& tables, Vec3 position) {
  const std::size_t face_count = std::size_t{tables.block_count} * grid::kFacePlacesPerBlock;
  for (std::size_t place = 0; place < face_count; ++place) {
    const grid::FacePlaceIndex face{.value = static_cast<std::uint32_t>(place)};
    const grid::FacePieceKind kind = tables.face_piece_kinds[place];
    const bool is_piece = kind == grid::FacePieceKind::kBetweenCells || kind == grid::FacePieceKind::kGridEdgeLow
        || kind == grid::FacePieceKind::kGridEdgeHigh;
    if (!is_piece || grid::ToAxis(face) != Axis::kX) {
      continue;
    }
    const Vec3 centre = grid::ComputeFacePosition(tables, face);
    const double distance =
        std::abs(centre.x - position.x) + std::abs(centre.y - position.y) + std::abs(centre.z - position.z);
    if (distance < 1e-9) {
      return face;
    }
  }
  return {.value = grid::kNoIndex};
}

contact::PlateSide FindSideByY(Vec3 face_position, Axis /*axis*/) {
  if (face_position.y < 0.5) {
    return kSideA;
  }
  return face_position.y < 0.6 ? kSideB : kSideC;
}

ParticleSpec BuildParticleOnSide(Vec3 position, contact::PlateSide plate_side) {
  ParticleSpec spec = BuildPlainParticle(position, {.x = 1, .y = 0, .z = 0}, 1.0);
  spec.plate_side = plate_side;
  return spec;
}

TEST(ComputeFaceSums, ThirdSide_IsTooManySidesAtFace) {
  const std::array<ParticleSpec, 3> specs = {
      BuildParticleOnSide({.x = 0.52, .y = 0.48, .z = 0.55}, kSideA),
      BuildParticleOnSide({.x = 0.52, .y = 0.55, .z = 0.55}, kSideB),
      BuildParticleOnSide({.x = 0.52, .y = 0.62, .z = 0.55}, kSideC),
  };
  const std::array<SceneMaterialKind, 1> kinds = {SceneMaterialKind::kLiquidWithPlateSide};
  const auto scene = BuildSumsScene(specs, kinds, FindSideByY);
  ASSERT_TRUE(scene.has_value());
  const grid::FacePlaceIndex face = FindXFaceAt(scene->tables, {.x = 0.5, .y = 0.55, .z = 0.55});
  ASSERT_NE(face.value, grid::kNoIndex);
  TransferFailure failure;
  const FaceSums face_sums = ComputeFaceSums(scene->tables, face, BuildInputs(*scene, 0.0), &failure);
  EXPECT_EQ(failure.error, TransferError::kTooManySidesAtFace);
  EXPECT_EQ(failure.face.value, face.value);
  EXPECT_EQ(failure.axis, Axis::kX);
  EXPECT_EQ(failure.particle_id, 3U);
  EXPECT_EQ(face_sums.kind, FaceValueKind::kNoValue);
  EXPECT_EQ(face_sums.sides_reaching.count, 0);
}

// The momentum contributions of the three particles of the two-block scene, found by giving each a velocity that scales
// its weight at the X face to the target: about 1e16, -1e16 and 0.5. Writes the velocities to the scene's particles and
// refreshes its fields. Empty when a write fails.
std::optional<std::array<double, 3>> ApplyTargetMomentums(SumsScene& scene) {
  const std::array<double, 3> targets = {1e16, -1e16, 0.5};
  std::array<double, 3> contributions{};
  for (std::size_t particle = 0; particle < 3; ++particle) {
    const double weight = ComputeWeightOnXFace(scene, particle, kTwoCountedMaterialsFace);
    if (!(weight > 0.0)) {
      return std::nullopt;
    }
    const double velocity_along_x = targets[particle] / weight;
    const std::uint64_t id = scene.fields[0].id[particle];
    const auto applied = ApplyVelocityToParticle(
        scene.scene_particles,
        scene.test_grid->grid,
        id,
        {.x = velocity_along_x, .y = 0, .z = 0}
    );
    if (!applied.has_value()) {
      return std::nullopt;
    }
    const double weighted_mass = 1.0 * weight;
    contributions[particle] = weighted_mass * velocity_along_x;
  }
  if (!ApplyFieldsRefresh(scene)) {
    return std::nullopt;
  }
  return contributions;
}

// Three particles, one in block 0 (x in [0.3, 0.4) m) and two in the same cell of block 1, around the X face at
// x = 0.4 m. The contract adds block 0's partial c0 to block 1's partial c1 + c2; one running sum over all three adds
// c2 to c0 + c1. With c1 near -1e16 and c2 near 0.5, c1 + c2 rounds to c1 and the two sums differ.
TEST(ComputeFaceSums, TwoBlockPartials_AreAddedInBlockOrder) {
  const std::array<ParticleSpec, 3> specs = {
      BuildPlainParticle({.x = 0.36, .y = 0.55, .z = 0.55}, {.x = 0, .y = 0, .z = 0}, 1.0),
      BuildPlainParticle({.x = 0.45, .y = 0.55, .z = 0.55}, {.x = 0, .y = 0, .z = 0}, 1.0),
      BuildPlainParticle({.x = 0.46, .y = 0.55, .z = 0.55}, {.x = 0, .y = 0, .z = 0}, 1.0),
  };
  auto scene = BuildSumsScene(specs, kOnePlainLiquid, {});
  ASSERT_TRUE(scene.has_value());
  const auto contributions = ApplyTargetMomentums(*scene);
  ASSERT_TRUE(contributions.has_value());
  // The ids follow the add order: the first particle of the grouped arrays is the one in block 0.
  ASSERT_EQ((*contributions).size(), 3U);
  ASSERT_EQ(scene->fields[0].id[0], 1U);
  double block_zero_partial = 0.0;
  block_zero_partial += (*contributions)[0];
  double block_one_partial = 0.0;
  block_one_partial += (*contributions)[1];
  block_one_partial += (*contributions)[2];
  double contract_sum = 0.0;
  contract_sum += block_zero_partial;
  contract_sum += block_one_partial;
  double one_running_sum = 0.0;
  one_running_sum += (*contributions)[0];
  one_running_sum += (*contributions)[1];
  one_running_sum += (*contributions)[2];
  ASSERT_NE(contract_sum, one_running_sum);
  TransferFailure failure;
  const FaceSums face_sums =
      ComputeFaceSums(scene->tables, kTwoCountedMaterialsFace, BuildInputs(*scene, 0.0), &failure);
  EXPECT_EQ(failure.error, TransferError::kNone);
  EXPECT_EQ(face_sums.momentum, contract_sum);
  EXPECT_NE(face_sums.momentum, one_running_sum);
}

}  // namespace
}  // namespace fluidity::transfer
