#include "fluidity/transfer/same_side_weights.h"

#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <span>
#include <utility>

#include "fluidity/base/axis.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/nearby_face_weights.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/transfer/on_processor_views.h"
#include "fluidity/transfer/testing/transfer_scenes.h"
#include "fluidity/transfer/transfer_arrays.h"
#include "fluidity/transfer/transfer_error.h"

namespace fluidity::transfer {
namespace {

constexpr double kEps = std::numeric_limits<double>::epsilon();
constexpr double kCellWidth = 0.1;  // m. The cell width of every grid of the test scenes at its smallest size.
constexpr contact::PlateSide kAgainstThePlate = {.plate_id = kPlateId, .side = contact::SolidSide::kAgainstNormal};
constexpr contact::PlateSide kAlongThePlate = {.plate_id = kPlateId, .side = contact::SolidSide::kAlongNormal};
constexpr contact::PlateSide kNoSide = {};

// The arrays of a scene whose solids are the ones a test names, on a grid that outlives the scene.
struct SolidScene {
  SceneParticles scene_particles;
  SceneArrays scene_arrays;
};

std::expected<SolidScene, TransferFailure>
BuildSolidScene(const grid::StaggeredGrid& staggered_grid, std::span<const contact::Solid> solids) {
  const std::array<SceneMaterialKind, 1> kinds = {SceneMaterialKind::kPlainLiquid};
  const auto materials = BuildSceneMaterials(kinds);
  auto scene_particles = BuildSceneParticles(RunOn::kCpu, staggered_grid, {}, materials);
  if (!scene_particles.has_value()) {
    return std::unexpected(TransferFailure{.error = TransferError::kInternalFault});
  }
  auto scene_arrays =
      BuildSceneArrays(RunOn::kCpu, scene_particles->owner->particles, staggered_grid, 1, FilledFromSolved::kNotKept);
  if (!scene_arrays.has_value()) {
    return std::unexpected(scene_arrays.error());
  }
  const std::expected<void, grid::GridFailure> applied =
      ApplySolidsAtFaces(scene_arrays->solids_at_start, staggered_grid, solids, 0.0);
  if (!applied.has_value()) {
    return std::unexpected(TransferFailure{.error = TransferError::kInternalFault});
  }
  return SolidScene{.scene_particles = std::move(*scene_particles), .scene_arrays = std::move(*scene_arrays)};
}

// What a call of ComputeParticleSums gives.
struct SumsResult {
  ParticleSums particle_sums;
  TransferError error;
  Axis failing_axis;
};

SumsResult ComputeSums(
    const grid::StaggeredGrid& staggered_grid,
    const SolidScene& solid_scene,
    Vec3 position,
    contact::PlateSide particle_side
) {
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  const SolidsAtFacesOnProcessor solids = ToSolidsAtFacesOnProcessor(solid_scene.scene_arrays.solids_at_start);
  TransferError error = TransferError::kInternalFault;
  Axis failing_axis = Axis::kZ;
  const ParticleSums particle_sums =
      ComputeParticleSums(tables, position, particle_side, solids, &error, &failing_axis);
  return {
      .particle_sums = particle_sums,
      .error = error,
      .failing_axis = failing_axis,
  };
}

// True when bit `bit_index` of the mask is set, that is, when face `bit_index` of its list is kept.
bool ComputeIsMaskBitSet(const grid::NearbyFaceMask& mask, int bit_index) {
  const auto word = static_cast<std::size_t>(bit_index / 64);
  const auto bit = static_cast<unsigned>(bit_index % 64);
  return ((mask.bits[word] >> bit) & std::uint64_t{1}) != 0;
}

void CheckVectorIsNearZero(Vec3 vector, double tolerance) {
  EXPECT_NEAR(vector.x, 0.0, tolerance);
  EXPECT_NEAR(vector.y, 0.0, tolerance);
  EXPECT_NEAR(vector.z, 0.0, tolerance);
}

void CheckVectorsAreEqual(Vec3 actual, Vec3 expected) {
  EXPECT_EQ(actual.x, expected.x);
  EXPECT_EQ(actual.y, expected.y);
  EXPECT_EQ(actual.z, expected.z);
}

// The sums over the kept faces of one axis of what each face takes from the particle at `position`: the normalised
// weights, the weight changes and the weighted centred offsets, all three components of the vectors.
struct FaceSumsOfAxis {
  double weight = 0;
  Vec3 weight_change_sum = {};
  Vec3 weighted_centred_offset_sum = {};
  int kept_face_count = 0;
};

FaceSumsOfAxis ComputeKeptFaceSums(
    const grid::StaggeredGrid& staggered_grid,
    const SolidScene& solid_scene,
    Vec3 position,
    contact::PlateSide particle_side,
    int axis_number
) {
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  const SolidsAtFacesOnProcessor solids = ToSolidsAtFacesOnProcessor(solid_scene.scene_arrays.solids_at_start);
  const SumsResult outcome = ComputeSums(staggered_grid, solid_scene, position, particle_side);
  EXPECT_EQ(outcome.error, TransferError::kNone);
  grid::GridError grid_error = grid::GridError::kInternalFault;
  const grid::NearbyFaceList face_list = grid::FindNearbyFaces(
      tables,
      position,
      static_cast<Axis>(axis_number),
      grid::CellBlockIndex{.value = grid::kNoIndex},
      &grid_error
  );
  FaceSumsOfAxis face_sums;
  if (grid_error != grid::GridError::kNone) {
    return face_sums;
  }
  const grid::NearbyFaceMask same_side_mask = FindSameSideFaces(face_list, solids, particle_side);
  for (int face_entry = 0; face_entry < face_list.count; ++face_entry) {
    if (!ComputeIsMaskBitSet(same_side_mask, face_entry)) {
      continue;
    }
    const grid::FaceWeight face_weight = grid::ComputeFaceWeight(
        tables,
        face_list.faces[face_entry],
        position,
        face_list.cell,
        outcome.particle_sums.axis[axis_number]
    );
    face_sums.weight += face_weight.weight;
    face_sums.weight_change_sum = {
        .x = face_sums.weight_change_sum.x + face_weight.weight_change.x,
        .y = face_sums.weight_change_sum.y + face_weight.weight_change.y,
        .z = face_sums.weight_change_sum.z + face_weight.weight_change.z,
    };
    face_sums.weighted_centred_offset_sum = {
        .x = face_sums.weighted_centred_offset_sum.x + face_weight.weight * face_weight.offset_from_mean.x,
        .y = face_sums.weighted_centred_offset_sum.y + face_weight.weight * face_weight.offset_from_mean.y,
        .z = face_sums.weighted_centred_offset_sum.z + face_weight.weight * face_weight.offset_from_mean.z,
    };
    ++face_sums.kept_face_count;
  }
  return face_sums;
}

constexpr Vec3 kBesideThePlate = {.x = 0.57, .y = 0.53, .z = 0.47};

TEST(ComputeParticleSums, InteriorParticle_WeightSumIsOneAndMeanZero) {
  const auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  const auto solid_scene = BuildSolidScene(uniform->grid, {});
  ASSERT_TRUE(solid_scene.has_value());
  const SumsResult outcome = ComputeSums(uniform->grid, *solid_scene, {.x = 0.53, .y = 0.47, .z = 0.61}, kNoSide);
  ASSERT_EQ(outcome.error, TransferError::kNone);
  for (const grid::NearbyFaceSums& sums : outcome.particle_sums.axis) {
    EXPECT_NEAR(sums.weight_sum, 1.0, 4 * kEps);
    CheckVectorIsNearZero(sums.mean_offset, 4 * kEps);
    CheckVectorIsNearZero(sums.raw_weight_change_sum, 16 * kEps / kCellWidth);
  }
}

TEST(ComputeParticleSums, BesidePlate_KeepsOnlyTheFacesAgainstTheNormal) {
  const auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  const std::array<contact::Solid, 1> solids = {PlateAtX(0.6)};
  const auto solid_scene = BuildSolidScene(uniform->grid, solids);
  ASSERT_TRUE(solid_scene.has_value());
  // The X faces of the list lie on x = 0.5, 0.6 and 0.7 m, 9 of each; only the 9 at 0.5 m are on the particle's side.
  // The Y and Z faces lie at x = 0.45, 0.55 and 0.65 m: the 6 columns at 0.45 and 0.55 m are against the normal.
  EXPECT_EQ(ComputeKeptFaceSums(uniform->grid, *solid_scene, kBesideThePlate, kAgainstThePlate, 0).kept_face_count, 9);
  EXPECT_EQ(ComputeKeptFaceSums(uniform->grid, *solid_scene, kBesideThePlate, kAgainstThePlate, 1).kept_face_count, 18);
  EXPECT_EQ(ComputeKeptFaceSums(uniform->grid, *solid_scene, kBesideThePlate, kAgainstThePlate, 2).kept_face_count, 18);
}

// The sums the grid itself makes for kBesideThePlate on one axis from the faces on the plate's side that the list
// of that axis holds.
grid::NearbyFaceSums
ComputeSumsByTheGrid(const grid::StaggeredGrid& staggered_grid, const SolidScene& solid_scene, int axis_number) {
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  grid::GridError grid_error = grid::GridError::kInternalFault;
  const grid::NearbyFaceList face_list = grid::FindNearbyFaces(
      tables,
      kBesideThePlate,
      static_cast<Axis>(axis_number),
      grid::CellBlockIndex{.value = grid::kNoIndex},
      &grid_error
  );
  EXPECT_EQ(grid_error, grid::GridError::kNone);
  const grid::NearbyFaceMask same_side_mask = FindSameSideFaces(
      face_list,
      ToSolidsAtFacesOnProcessor(solid_scene.scene_arrays.solids_at_start),
      kAgainstThePlate
  );
  return grid::ToNearbyFaceSums(grid::ComputeNearbyFaceWeights(tables, face_list, kBesideThePlate, same_side_mask));
}

TEST(ComputeParticleSums, BesidePlate_SumsEqualTheGridsOwnSumsOfTheSameSideFaces) {
  const auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  const std::array<contact::Solid, 1> solids = {PlateAtX(0.6)};
  const auto solid_scene = BuildSolidScene(uniform->grid, solids);
  ASSERT_TRUE(solid_scene.has_value());
  const SumsResult outcome = ComputeSums(uniform->grid, *solid_scene, kBesideThePlate, kAgainstThePlate);
  ASSERT_EQ(outcome.error, TransferError::kNone);
  for (int axis_number = 0; axis_number < 3; ++axis_number) {
    const grid::NearbyFaceSums expected_sums = ComputeSumsByTheGrid(uniform->grid, *solid_scene, axis_number);
    const grid::NearbyFaceSums& actual_sums = outcome.particle_sums.axis[axis_number];
    EXPECT_EQ(actual_sums.weight_sum, expected_sums.weight_sum);
    CheckVectorsAreEqual(actual_sums.raw_weight_change_sum, expected_sums.raw_weight_change_sum);
    CheckVectorsAreEqual(actual_sums.mean_offset, expected_sums.mean_offset);
    EXPECT_GT(actual_sums.weight_sum, 0.0);
  }
}

TEST(ComputeParticleSums, BesidePlate_NormalisedWeightsSumToOne) {
  const auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  const std::array<contact::Solid, 1> solids = {PlateAtX(0.6)};
  const auto solid_scene = BuildSolidScene(uniform->grid, solids);
  ASSERT_TRUE(solid_scene.has_value());
  for (int axis_number = 0; axis_number < 3; ++axis_number) {
    const FaceSumsOfAxis face_sums =
        ComputeKeptFaceSums(uniform->grid, *solid_scene, kBesideThePlate, kAgainstThePlate, axis_number);
    EXPECT_NEAR(face_sums.weight, 1.0, 4 * kEps) << "axis " << axis_number;
  }
}

TEST(ComputeParticleSums, BesidePlate_WeightChangesSumToZero) {
  const auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  const std::array<contact::Solid, 1> solids = {PlateAtX(0.6)};
  const auto solid_scene = BuildSolidScene(uniform->grid, solids);
  ASSERT_TRUE(solid_scene.has_value());
  for (int axis_number = 0; axis_number < 3; ++axis_number) {
    const FaceSumsOfAxis face_sums =
        ComputeKeptFaceSums(uniform->grid, *solid_scene, kBesideThePlate, kAgainstThePlate, axis_number);
    SCOPED_TRACE(axis_number);
    CheckVectorIsNearZero(face_sums.weight_change_sum, 16 * kEps / kCellWidth);
  }
}

TEST(ComputeParticleSums, BesidePlate_CentredOffsetsHaveZeroMean) {
  const auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  const std::array<contact::Solid, 1> solids = {PlateAtX(0.6)};
  const auto solid_scene = BuildSolidScene(uniform->grid, solids);
  ASSERT_TRUE(solid_scene.has_value());
  for (int axis_number = 0; axis_number < 3; ++axis_number) {
    const FaceSumsOfAxis face_sums =
        ComputeKeptFaceSums(uniform->grid, *solid_scene, kBesideThePlate, kAgainstThePlate, axis_number);
    SCOPED_TRACE(axis_number);
    CheckVectorIsNearZero(face_sums.weighted_centred_offset_sum, 16 * kEps * kCellWidth);
  }
}

TEST(ComputeParticleSums, WrongSideOfPlate_IsNoFaceOnSameSideOnX) {
  const auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  const std::array<contact::Solid, 1> solids = {PlateAtX(0.6)};
  const auto solid_scene = BuildSolidScene(uniform->grid, solids);
  ASSERT_TRUE(solid_scene.has_value());
  const SumsResult outcome =
      ComputeSums(uniform->grid, *solid_scene, {.x = 0.55, .y = 0.53, .z = 0.47}, kAlongThePlate);
  EXPECT_EQ(outcome.error, TransferError::kNoFaceOnSameSide);
  EXPECT_EQ(outcome.failing_axis, Axis::kX);
}

TEST(ComputeParticleSums, NoFaceOnSameSideOnTwoAxes_ReportsTheFirstAxis) {
  const auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  const std::array<contact::Solid, 1> solids = {PlateAtX(0.6)};
  const auto solid_scene = BuildSolidScene(uniform->grid, solids);
  ASSERT_TRUE(solid_scene.has_value());
  // A plate side the grid never carries: no face of any axis is on it, so X fails first.
  const contact::PlateSide other_plate_side = {.plate_id = kPlateId + 1, .side = contact::SolidSide::kAlongNormal};
  const SumsResult outcome = ComputeSums(uniform->grid, *solid_scene, kBesideThePlate, other_plate_side);
  EXPECT_EQ(outcome.error, TransferError::kNoFaceOnSameSide);
  EXPECT_EQ(outcome.failing_axis, Axis::kX);
}

TEST(ComputeParticleSums, NullOutsideSolid_IsInternalFaultOnX) {
  const auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  const auto solid_scene = BuildSolidScene(uniform->grid, {});
  ASSERT_TRUE(solid_scene.has_value());
  const grid::GridTables tables = uniform->grid.tables(RunOn::kCpu);
  SolidsAtFacesOnProcessor solids = ToSolidsAtFacesOnProcessor(solid_scene->scene_arrays.solids_at_start);
  solids.outside_solid = nullptr;
  TransferError error = TransferError::kNone;
  Axis failing_axis = Axis::kZ;
  ComputeParticleSums(tables, {.x = 0.53, .y = 0.47, .z = 0.61}, kNoSide, solids, &error, &failing_axis);
  EXPECT_EQ(error, TransferError::kInternalFault);
  EXPECT_EQ(failing_axis, Axis::kX);
}

TEST(ComputeHasSameSideWeight, OnlyAWeightSumAboveZeroHasWeight) {
  EXPECT_TRUE(ComputeHasSameSideWeight(1.0));
  EXPECT_TRUE(ComputeHasSameSideWeight(std::numeric_limits<double>::denorm_min()));
  EXPECT_FALSE(ComputeHasSameSideWeight(0.0));
  EXPECT_FALSE(ComputeHasSameSideWeight(-0.0));
  EXPECT_FALSE(ComputeHasSameSideWeight(-1.0));
  EXPECT_FALSE(ComputeHasSameSideWeight(std::numeric_limits<double>::quiet_NaN()));
}

TEST(ComputeParticleSums, PositionOutsideGrid_IsInternalFault) {
  const auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  const auto solid_scene = BuildSolidScene(uniform->grid, {});
  ASSERT_TRUE(solid_scene.has_value());
  const SumsResult outcome = ComputeSums(uniform->grid, *solid_scene, {.x = 5.0, .y = 0.5, .z = 0.5}, kNoSide);
  EXPECT_EQ(outcome.error, TransferError::kInternalFault);
  EXPECT_EQ(outcome.failing_axis, Axis::kX);
}

// The mask a particle on `particle_side` at kBesideThePlate has on the X faces of its list.
grid::NearbyFaceMask FindMaskOnX(
    const grid::StaggeredGrid& staggered_grid,
    const SolidScene& solid_scene,
    contact::PlateSide particle_side,
    grid::NearbyFaceList* face_list
) {
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  grid::GridError grid_error = grid::GridError::kInternalFault;
  *face_list = grid::FindNearbyFaces(
      tables,
      kBesideThePlate,
      Axis::kX,
      grid::CellBlockIndex{.value = grid::kNoIndex},
      &grid_error
  );
  EXPECT_EQ(grid_error, grid::GridError::kNone);
  return FindSameSideFaces(
      *face_list,
      ToSolidsAtFacesOnProcessor(solid_scene.scene_arrays.solids_at_start),
      particle_side
  );
}

int ComputeBitCount(const grid::NearbyFaceMask& mask) {
  int bit_count = 0;
  for (const std::uint64_t word : mask.bits) {
    bit_count += std::popcount(word);
  }
  return bit_count;
}

TEST(FindSameSideFaces, MaskKeepsOnlySameSideOutsideTheSolid) {
  const auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  const std::array<contact::Solid, 1> solids = {PlateAtX(0.6)};
  const auto solid_scene = BuildSolidScene(uniform->grid, solids);
  ASSERT_TRUE(solid_scene.has_value());
  const grid::GridTables tables = uniform->grid.tables(RunOn::kCpu);
  grid::NearbyFaceList face_list{};
  const grid::NearbyFaceMask mask = FindMaskOnX(uniform->grid, *solid_scene, kAgainstThePlate, &face_list);
  ASSERT_EQ(face_list.count, 27);
  for (int face_entry = 0; face_entry < face_list.count; ++face_entry) {
    const double face_x = grid::ComputeFacePosition(tables, face_list.faces[face_entry]).x;
    const bool is_on_the_particles_side = std::abs(face_x - 0.5) < 1e-9;
    EXPECT_EQ(ComputeIsMaskBitSet(mask, face_entry), is_on_the_particles_side)
        << "face " << face_entry << " at x " << face_x;
  }
  EXPECT_EQ(ComputeBitCount(mask), 9);
}

TEST(FindSameSideFaces, ParticleWithNoPlateSide_DoesNotKeepFacesInsideThePlate) {
  const auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  const std::array<contact::Solid, 1> solids = {PlateAtX(0.6)};
  const auto solid_scene = BuildSolidScene(uniform->grid, solids);
  ASSERT_TRUE(solid_scene.has_value());
  grid::NearbyFaceList face_list{};
  // The 9 faces on the plane x = 0.6 m carry {0, kNoPlate} like the particle, but lie inside the solid.
  const grid::NearbyFaceMask mask = FindMaskOnX(uniform->grid, *solid_scene, kNoSide, &face_list);
  EXPECT_EQ(ComputeBitCount(mask), 0);
}

TEST(FindSameSideFaces, FewerFacesThanTheMaskHolds_LeavesTheOtherBitsClear) {
  const auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  const auto solid_scene = BuildSolidScene(uniform->grid, {});
  ASSERT_TRUE(solid_scene.has_value());
  grid::NearbyFaceList face_list{};
  const grid::NearbyFaceMask mask = FindMaskOnX(uniform->grid, *solid_scene, kNoSide, &face_list);
  ASSERT_EQ(face_list.count, 27);
  EXPECT_EQ(mask.bits[0], (std::uint64_t{1} << 27U) - 1);
  EXPECT_EQ(mask.bits[1], 0U);
  EXPECT_EQ(mask.bits[2], 0U);
  EXPECT_EQ(mask.bits[3], 0U);
}

}  // namespace
}  // namespace fluidity::transfer
