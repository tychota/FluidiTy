// Functional test: ComputeFaceSums against the visit reference, face by face.
//
// The reference (transfer/testing/face_visit_reference.h) finds the particles of a face one particle at a time and
// adds their contributions in the stated order. ComputeFaceSums finds them from the face's cells. Every face's mass and
// momentum must be equal to the bit.
//
// Sides: a particle that carries a plate side must stand where the faces around it carry that side. FindSideOfParticle
// gives each particle the plate side the stage would give it at its position: the side it prefers if it has weight on
// every axis, else the other plate side, else no plate. The faces' sides come from ApplySolidsAtFaces, which the stage
// reads too, and the reference is given the arrays read from that same record.

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/nearby_face_weights.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles_try.h"
#include "fluidity/transfer/face_sums.h"
#include "fluidity/transfer/on_processor_views.h"
#include "fluidity/transfer/same_side_weights.h"
#include "fluidity/transfer/testing/face_visit_reference.h"
#include "fluidity/transfer/testing/transfer_scenes.h"
#include "fluidity/transfer/transfer_arrays.h"
#include "fluidity/transfer/transfer_error.h"

namespace fluidity::transfer {
namespace {

constexpr contact::PlateSide kNoSide = {};
constexpr contact::PlateSide kAgainstPlate = {.plate_id = kPlateId, .side = contact::SolidSide::kAgainstNormal};
constexpr contact::PlateSide kAlongPlate = {.plate_id = kPlateId, .side = contact::SolidSide::kAlongNormal};

// Faces farther than this on one axis (m) from a particle cannot be reached by it (the widest cell is 0.2 m, so the
// reach is 0.3 m); the reference is not asked about such pairs, which only saves time.
constexpr double kFarAway = 0.5;

bool ComputeIsFacePiece(const grid::GridTables& tables, std::size_t place) {
  const grid::FacePieceKind kind = tables.face_piece_kinds[place];
  return kind == grid::FacePieceKind::kBetweenCells || kind == grid::FacePieceKind::kGridEdgeLow
      || kind == grid::FacePieceKind::kGridEdgeHigh;
}

// The grid, the solids at its faces (read to the CPU as well) and the memory of the arrays. `test_grid` is first, so it
// is destroyed last.
struct SolidScene {
  std::unique_ptr<grid::TestGrid> test_grid;
  SceneParticles probe_particles;
  SceneArrays scene_arrays;
  std::vector<std::uint8_t> outside_solid;
  std::vector<contact::PlateSide> side;
  grid::GridTables tables{};
};

std::optional<SolidScene> BuildSolidScene(grid::TestGrid test_grid, std::span<const contact::Solid> solids) {
  auto moved_grid = std::make_unique<grid::TestGrid>(std::move(test_grid));
  const std::array<SceneMaterialKind, 1> kinds = {SceneMaterialKind::kLiquidWithPlateSide};
  const auto materials = BuildSceneMaterials(kinds);
  auto probe_particles = BuildSceneParticles(RunOn::kCpu, moved_grid->grid, {}, materials);
  if (!probe_particles.has_value()) {
    return std::nullopt;
  }
  auto scene_arrays =
      BuildSceneArrays(RunOn::kCpu, probe_particles->owner->particles, moved_grid->grid, 1, FilledFromSolved::kNotKept);
  if (!scene_arrays.has_value()) {
    return std::nullopt;
  }
  if (!ApplySolidsAtFaces(scene_arrays->solids_at_start, moved_grid->grid, solids, 0.0).has_value()) {
    return std::nullopt;
  }
  const grid::GridTables tables = moved_grid->grid.tables(RunOn::kCpu);
  SolidScene scene{
      .test_grid = std::move(moved_grid),
      .probe_particles = std::move(*probe_particles),
      .scene_arrays = std::move(*scene_arrays),
      .outside_solid = {},
      .side = {},
      .tables = tables,
  };
  const std::size_t place_count = std::size_t{scene.tables.block_count} * grid::kFacePlacesPerBlock;
  scene.outside_solid.resize(place_count);
  scene.side.resize(place_count);
  const bool is_read =
      grid::ReadValues(scene.scene_arrays.solids_at_start.outside_solid, scene.outside_solid).has_value()
      && grid::ReadValues(scene.scene_arrays.solids_at_start.side, scene.side).has_value();
  if (!is_read) {
    return std::nullopt;
  }
  return scene;
}

// True when a particle at `position` on `plate_side` has weight on every axis.
bool ComputeHasFacesOnSide(const SolidScene& scene, Vec3 position, contact::PlateSide plate_side) {
  const SolidsAtFacesOnProcessor solids = ToSolidsAtFacesOnProcessor(scene.scene_arrays.solids_at_start);
  TransferError error = TransferError::kInternalFault;
  Axis failing_axis = Axis::kX;
  ComputeParticleSums(scene.tables, position, plate_side, solids, &error, &failing_axis);
  return error == TransferError::kNone;
}

// The plate side a particle at `position` gets: `preferred` when it has weight on every axis, else the other plate
// side, else no plate. When none works the spec cannot be used: nullopt.
std::optional<contact::PlateSide>
FindSideOfParticle(const SolidScene& scene, Vec3 position, contact::PlateSide preferred) {
  const contact::PlateSide other = preferred == kAgainstPlate ? kAlongPlate : kAgainstPlate;
  for (const contact::PlateSide candidate : {preferred, other, kNoSide}) {
    if (ComputeHasFacesOnSide(scene, position, candidate)) {
      return candidate;
    }
  }
  return std::nullopt;
}

// A position and the plate side the particle there prefers.
struct PlacedParticle {
  Vec3 position;
  contact::PlateSide preferred_side;
};

// The particles of the comparison: a seeded cloud and the positions of the side and size-step scenes of the visit
// reference tests.
std::vector<PlacedParticle> BuildPlacedParticles(
    int cloud_count,
    Vec3 cloud_low,
    Vec3 cloud_high,
    bool is_plate_present,
    std::span<const PlacedParticle> extra
) {
  std::vector<PlacedParticle> placed;
  for (const ParticleSpec& spec : BuildCloud(cloud_count, cloud_low, cloud_high)) {
    const contact::PlateSide preferred = is_plate_present && spec.position.y > 0.4 ? kAlongPlate : kAgainstPlate;
    placed.push_back({.position = spec.position, .preferred_side = is_plate_present ? preferred : kNoSide});
  }
  placed.insert(placed.end(), extra.begin(), extra.end());
  return placed;
}

// Fills the plain fields of a spec by its index: masses and velocities that differ from particle to particle.
ParticleSpec BuildSpec(std::size_t index, Vec3 position, contact::PlateSide plate_side) {
  const auto step = static_cast<double>(index);
  ParticleSpec spec;
  spec.position = position;
  spec.plate_side = plate_side;
  spec.mass = 0.125e-3 * (1.0 + 0.1 * static_cast<double>(index % 5));
  spec.velocity = {
      .x = 0.37 * static_cast<double>(index % 7) - 1.0,
      .y = 0.11 * static_cast<double>(index % 5) - 0.2 + 0.001 * step,
      .z = 0.23 * static_cast<double>(index % 3) - 0.1,
  };
  spec.flags = particles::kHasOwnMotion;
  return spec;
}

struct CheckResult {
  std::string first_difference;  // Empty when every face matched.
  int face_count = 0;
  int face_with_mass_count = 0;
  int face_with_momentum_count = 0;
  int face_with_two_sides_count = 0;
};

std::string BuildDifferenceText(grid::FacePlaceIndex face, const char* what, double stage, double reference) {
  return "face " + std::to_string(face.value) + " " + what + ": stage " + std::to_string(stage) + " reference "
      + std::to_string(reference);
}

// What the stage and the reference read for the particles of one scene.
struct ParticleData {
  std::vector<grid::NearbyFaceSums> particle_sums;
  std::vector<ReferenceParticle> reference_particles;  // Velocity term 1: a contribution is mass * weight.
  // Indexed by axis and then by id - 1: the ids follow the add order, the grouped arrays do not.
  std::array<std::vector<double>, 3> velocity_along_axis;
};

// Makes the sums of every particle and the reference's particles. The error is the words of the first failure.
std::expected<ParticleData, std::string>
BuildParticleData(const SolidScene& scene, const particles::ParticleFields& fields) {
  const SolidsAtFacesOnProcessor solids = ToSolidsAtFacesOnProcessor(scene.scene_arrays.solids_at_start);
  ParticleData data;
  data.particle_sums.resize(fields.particle_count * 3);
  for (std::vector<double>& velocities : data.velocity_along_axis) {
    velocities.resize(fields.particle_count);
  }
  for (std::size_t particle = 0; particle < fields.particle_count; ++particle) {
    TransferError error = TransferError::kInternalFault;
    Axis failing_axis = Axis::kX;
    const ParticleSums sums = ComputeParticleSums(
        scene.tables,
        fields.position[particle],
        fields.plate_side[particle],
        solids,
        &error,
        &failing_axis
    );
    if (error != TransferError::kNone) {
      return std::unexpected("particle " + std::to_string(fields.id[particle]) + " has no face on its side");
    }
    for (std::size_t axis = 0; axis < 3; ++axis) {
      data.particle_sums[particle * 3 + axis] = sums.axis[axis];
    }
    data.reference_particles.push_back({
        .id = fields.id[particle],
        .material_index = 0,
        .position = fields.position[particle],
        .plate_side = fields.plate_side[particle],
        .mass = fields.mass[particle],
        .velocity_term = 1.0,
    });
    const Vec3 velocity = fields.velocity.for_next_step[particle];
    data.velocity_along_axis[0][fields.id[particle] - 1] = velocity.x;
    data.velocity_along_axis[1][fields.id[particle] - 1] = velocity.y;
    data.velocity_along_axis[2][fields.id[particle] - 1] = velocity.z;
  }
  return data;
}

// The reference's mass and momentum at one face, from the reference particles near it.
struct ReferenceSums {
  double mass = 0;
  double momentum = 0;
};

ReferenceSums ComputeReferenceSums(
    const SolidScene& scene,
    const ParticleData& data,
    const FaceSidesAtPlaces& face_sides,
    grid::FacePlaceIndex face
) {
  const Vec3 centre = grid::ComputeFacePosition(scene.tables, face);
  std::vector<ReferenceParticle> near_particles;
  for (const ReferenceParticle& particle : data.reference_particles) {
    const bool is_far = std::abs(centre.x - particle.position.x) > kFarAway
        || std::abs(centre.y - particle.position.y) > kFarAway || std::abs(centre.z - particle.position.z) > kFarAway;
    if (!is_far) {
      near_particles.push_back(particle);
    }
  }
  // With velocity term 1 a contribution is (mass * weight) * 1, exactly mass * weight. Scaling it by the velocity
  // gives (mass * weight) * velocity, the reference's own product.
  const FaceVisit mass_visit = BuildFaceVisitReference(scene.tables, near_particles, face, face_sides);
  FaceVisit momentum_visit = mass_visit;
  const auto axis_number = static_cast<std::size_t>(grid::ToAxis(face));
  for (std::size_t entry = 0; entry < momentum_visit.id.size(); ++entry) {
    const double velocity = data.velocity_along_axis[axis_number][momentum_visit.id[entry] - 1];
    const double mass_contribution = mass_visit.contribution[entry];
    momentum_visit.contribution[entry] = mass_contribution * velocity;
  }
  return {
      .mass = ComputeOrderedSumReference(mass_visit),
      .momentum = ComputeOrderedSumReference(momentum_visit),
  };
}

// The words of the first way the stage's sums differ from the reference's, or an empty string.
std::string FindSumsDifference(grid::FacePlaceIndex face, const FaceSums& face_sums, const ReferenceSums& reference) {
  if (face_sums.mass != reference.mass) {
    return BuildDifferenceText(face, "mass", face_sums.mass, reference.mass);
  }
  if (face_sums.momentum != reference.momentum) {
    return BuildDifferenceText(face, "momentum", face_sums.momentum, reference.momentum);
  }
  return {};
}

// Compares every face piece of the grid: the stage's mass and momentum against the reference's ordered sums.
CheckResult CheckEveryFace(const SolidScene& scene, std::span<const ParticleSpec> specs) {
  CheckResult result;
  const std::array<SceneMaterialKind, 1> kinds = {SceneMaterialKind::kLiquidWithPlateSide};
  const auto materials = BuildSceneMaterials(kinds);
  auto scene_particles = BuildSceneParticles(RunOn::kCpu, scene.test_grid->grid, specs, materials);
  if (!scene_particles.has_value()) {
    result.first_difference = "the particles did not build";
    return result;
  }
  const auto fields_or_failure =
      particles::BuildFieldsToRead(scene_particles->particles_try, 0, scene.test_grid->grid.all_blocks());
  if (!fields_or_failure.has_value()) {
    result.first_difference = "the fields did not build";
    return result;
  }
  const particles::ParticleFields fields = *fields_or_failure;
  const auto data = BuildParticleData(scene, fields);
  if (!data.has_value()) {
    result.first_difference = data.error();
    return result;
  }
  const std::uint64_t material_offset = 0;
  const std::uint32_t counted_material_index = 0;
  const FaceSumsInputs inputs = {
      .fields = &fields,
      .counted_count = 1,
      .counted_material_index = &counted_material_index,
      .particle_sums = data->particle_sums.data(),
      .material_offset = &material_offset,
      .solids = ToSolidsAtFacesOnProcessor(scene.scene_arrays.solids_at_start),
      .internal_force_per_area = nullptr,
      .min_weight_sum_at_face = 0.0,
  };
  const FaceSidesAtPlaces face_sides = {.outside_solid = scene.outside_solid, .side = scene.side};
  const std::size_t place_count = std::size_t{scene.tables.block_count} * grid::kFacePlacesPerBlock;
  for (std::size_t place = 0; place < place_count; ++place) {
    if (!ComputeIsFacePiece(scene.tables, place)) {
      continue;
    }
    const grid::FacePlaceIndex face{.value = static_cast<std::uint32_t>(place)};
    const ReferenceSums reference = ComputeReferenceSums(scene, *data, face_sides, face);
    TransferFailure failure;
    const FaceSums face_sums = ComputeFaceSums(scene.tables, face, inputs, &failure);
    ++result.face_count;
    result.face_with_mass_count += face_sums.mass != 0.0 ? 1 : 0;
    result.face_with_momentum_count += face_sums.momentum != 0.0 ? 1 : 0;
    result.face_with_two_sides_count += face_sums.sides_reaching.count == 2 ? 1 : 0;
    if (result.first_difference.empty() && failure.error != TransferError::kNone) {
      result.first_difference = "face " + std::to_string(place) + " failed";
    } else if (result.first_difference.empty()) {
      result.first_difference = FindSumsDifference(face, face_sums, reference);
    }
  }
  return result;
}

// Builds the specs of the placed particles, each with the side FindSideOfParticle gives it.
std::optional<std::vector<ParticleSpec>> BuildSpecs(const SolidScene& scene, std::span<const PlacedParticle> placed) {
  std::vector<ParticleSpec> specs;
  for (const PlacedParticle& particle : placed) {
    const auto side = FindSideOfParticle(scene, particle.position, particle.preferred_side);
    if (!side.has_value()) {
      return std::nullopt;
    }
    specs.push_back(BuildSpec(specs.size(), particle.position, *side));
  }
  return specs;
}

TEST(ComputeFaceSums, EveryFace_MatchesTheVisitReference) {
  auto size_step = BuildSizeStepGrid(RunOn::kCpu);
  ASSERT_TRUE(size_step.has_value());
  const std::array<contact::Solid, 1> solids = {PlateAtY(0.4)};
  const auto scene = BuildSolidScene(*std::move(size_step), solids);
  ASSERT_TRUE(scene.has_value());
  // The side positions of the visit reference tests (one particle on each side of the plate at one place, so a face
  // has two sides) and the size-step positions (0.84 is the particle of the size-step scenes that no hand list
  // reaches exactly).
  const std::array<PlacedParticle, 6> extra = {
      PlacedParticle{.position = {.x = 0.53, .y = 0.47, .z = 0.55}, .preferred_side = kAlongPlate},
      {.position = {.x = 0.53, .y = 0.47, .z = 0.55}, .preferred_side = kAgainstPlate},
      {.position = {.x = 0.75, .y = 0.37, .z = 0.37}, .preferred_side = kAgainstPlate},
      {.position = {.x = 0.84, .y = 0.37, .z = 0.37}, .preferred_side = kAgainstPlate},
      {.position = {.x = 0.84, .y = 0.43, .z = 0.37}, .preferred_side = kAlongPlate},
      {.position = {.x = 0.79, .y = 0.43, .z = 0.57}, .preferred_side = kAlongPlate},
  };
  const auto placed =
      BuildPlacedParticles(200, {.x = 0.1, .y = 0.1, .z = 0.1}, {.x = 1.5, .y = 0.7, .z = 0.7}, true, extra);
  const auto specs = BuildSpecs(*scene, placed);
  ASSERT_TRUE(specs.has_value());
  const CheckResult result = CheckEveryFace(*scene, *specs);
  EXPECT_EQ(result.first_difference, "");
  EXPECT_GT(result.face_count, 1900);
  EXPECT_GT(result.face_with_mass_count, 100);
  EXPECT_GT(result.face_with_momentum_count, 100);
  EXPECT_GT(result.face_with_two_sides_count, 0);
}

TEST(ComputeFaceSums, UniformGridWithTwoHundredParticles_EveryFaceMatchesTheVisitReference) {
  auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  const auto scene = BuildSolidScene(*std::move(uniform), {});
  ASSERT_TRUE(scene.has_value());
  const auto placed =
      BuildPlacedParticles(200, {.x = 0.2, .y = 0.2, .z = 0.2}, {.x = 1.0, .y = 1.0, .z = 1.0}, false, {});
  const auto specs = BuildSpecs(*scene, placed);
  ASSERT_TRUE(specs.has_value());
  const CheckResult result = CheckEveryFace(*scene, *specs);
  EXPECT_EQ(result.first_difference, "");
  EXPECT_GT(result.face_with_mass_count, 100);
  EXPECT_GT(result.face_with_momentum_count, 100);
  EXPECT_EQ(result.face_with_two_sides_count, 0);
}

// The two-material scene of the visit reference: 12 particles, ids 1 to 6 of material 0 and 7 to 12 of material 1, on
// the uniform grid with no solid. The stage's momentum at kTwoCountedMaterialsFace, with the materials in
// `counted_materials`, against the reference's sums.
struct TwoMaterialsResult {
  double stage_momentum = 0;
  FaceVisit visit;
};

std::optional<TwoMaterialsResult> ComputeTwoMaterialsSums(std::span<const std::uint32_t> counted_materials) {
  auto uniform = BuildUniformGrid(RunOn::kCpu);
  if (!uniform.has_value()) {
    return std::nullopt;
  }
  const auto scene = BuildSolidScene(*std::move(uniform), {});
  if (!scene.has_value()) {
    return std::nullopt;
  }
  std::vector<ParticleSpec> specs;
  for (const ReferenceParticle& particle : kTwoCountedMaterialsParticles) {
    ParticleSpec spec;
    spec.position = particle.position;
    spec.velocity = {.x = particle.velocity_term, .y = 0, .z = 0};
    spec.mass = particle.mass;
    spec.flags = particles::kHasOwnMotion;
    spec.material_index = particle.material_index;
    specs.push_back(spec);
  }
  const std::array<SceneMaterialKind, 2> kinds = {SceneMaterialKind::kPlainLiquid, SceneMaterialKind::kPlainLiquid};
  const auto materials = BuildSceneMaterials(kinds);
  auto scene_particles = BuildSceneParticles(RunOn::kCpu, scene->test_grid->grid, specs, materials);
  if (!scene_particles.has_value()) {
    return std::nullopt;
  }
  std::vector<particles::ParticleFields> fields;
  std::vector<std::uint64_t> material_offset;
  std::uint64_t particle_count = 0;
  for (std::size_t material = 0; material < kinds.size(); ++material) {
    const auto material_fields =
        particles::BuildFieldsToRead(scene_particles->particles_try, material, scene->test_grid->grid.all_blocks());
    if (!material_fields.has_value()) {
      return std::nullopt;
    }
    fields.push_back(*material_fields);
    material_offset.push_back(particle_count);
    particle_count += material_fields->particle_count;
  }
  const SolidsAtFacesOnProcessor solids = ToSolidsAtFacesOnProcessor(scene->scene_arrays.solids_at_start);
  std::vector<grid::NearbyFaceSums> particle_sums(particle_count * 3);
  for (std::size_t material = 0; material < fields.size(); ++material) {
    for (std::size_t particle = 0; particle < fields[material].particle_count; ++particle) {
      TransferError error = TransferError::kInternalFault;
      Axis failing_axis = Axis::kX;
      const ParticleSums sums = ComputeParticleSums(
          scene->tables,
          fields[material].position[particle],
          kNoSide,
          solids,
          &error,
          &failing_axis
      );
      if (error != TransferError::kNone) {
        return std::nullopt;
      }
      for (std::size_t axis = 0; axis < 3; ++axis) {
        particle_sums[(material_offset[material] + particle) * 3 + axis] = sums.axis[axis];
      }
    }
  }
  const FaceSumsInputs inputs = {
      .fields = fields.data(),
      .counted_count = static_cast<std::uint32_t>(counted_materials.size()),
      .counted_material_index = counted_materials.data(),
      .particle_sums = particle_sums.data(),
      .material_offset = material_offset.data(),
      .solids = solids,
      .internal_force_per_area = nullptr,
      .min_weight_sum_at_face = 0.0,
  };
  TransferFailure failure;
  const FaceSums face_sums = ComputeFaceSums(scene->tables, kTwoCountedMaterialsFace, inputs, &failure);
  if (failure.error != TransferError::kNone) {
    return std::nullopt;
  }
  std::vector<ReferenceParticle> counted_particles;
  for (const ReferenceParticle& particle : kTwoCountedMaterialsParticles) {
    for (const std::uint32_t counted_material : counted_materials) {
      if (particle.material_index == counted_material) {
        counted_particles.push_back(particle);
      }
    }
  }
  const FaceSidesAtPlaces face_sides = {.outside_solid = scene->outside_solid, .side = scene->side};
  return TwoMaterialsResult{
      .stage_momentum = face_sums.momentum,
      .visit = BuildFaceVisitReference(scene->tables, counted_particles, kTwoCountedMaterialsFace, face_sides),
  };
}

TEST(ComputeFaceSums, TwoCountedMaterials_FollowTheContractOrder) {
  const std::array<std::uint32_t, 2> counted_materials = {0, 1};
  const auto run = ComputeTwoMaterialsSums(counted_materials);
  ASSERT_TRUE(run.has_value());
  ASSERT_EQ(run->visit.id.size(), 12U);
  EXPECT_EQ(run->stage_momentum, ComputeOrderedSumReference(run->visit));
  EXPECT_EQ(run->stage_momentum, ComputeSumInOrder(run->visit, SumOrder::kMaterialThenGrouped));
  constexpr std::array<SumOrder, 5> kOtherOrders = {
      SumOrder::kCellMajorInBlock,
      SumOrder::kMaterialMajorAcrossFace,
      SumOrder::kMergedIdInsideOneMaterial,
      SumOrder::kOnePartialPerBlockAndMaterial,
      SumOrder::kOneRunningSumAcrossBlocks,
  };
  for (const SumOrder other_order : kOtherOrders) {
    EXPECT_NE(run->stage_momentum, ComputeSumInOrder(run->visit, other_order));
  }
}

TEST(ComputeFaceSums, OnlyTheSecondMaterialCounted_MatchesTheReferenceOfItsParticles) {
  const std::array<std::uint32_t, 1> counted_materials = {1};
  const auto run = ComputeTwoMaterialsSums(counted_materials);
  ASSERT_TRUE(run.has_value());
  ASSERT_EQ(run->visit.id.size(), 6U);
  EXPECT_EQ(run->stage_momentum, ComputeOrderedSumReference(run->visit));
}

}  // namespace
}  // namespace fluidity::transfer
