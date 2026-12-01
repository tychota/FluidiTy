// Functional test: the values ParticlesToGrid puts on the faces, against what the physics of a transfer says.
//
// Each test builds a scene on a test grid, runs the stage once on the whole grid and compares the face arrays with a
// quantity that does not come from the stage: conserved totals, a field every face must reproduce, or the angular
// momentum of the particles. Which test rejects which wrong stage: unnormalised weights (the mean of the weights, or
// the raw weights) pass both linear-field velocity checks and fail the mass totals of AnyCloud and of the size-step
// linear test; a fitted term with the wrong sign passes the complete-neighbourhood linear test and AnyCloud, and fails
// the size-step linear test and the angular momentum test; leaving out the mean-offset correction passes the
// complete-neighbourhood linear test and the constant-velocity test, and fails AnyCloud (momentum) and the size-step
// linear test.
//
// Sides: the plate of the first test stands at y = 0.4 m on the size-step grid. A particle that carries a plate side
// must stand where the faces around it carry that side. FindSideOfParticle gives each cloud particle the plate side the
// stage would give it at its position (as the functional test of the face sums does): the side it prefers when it has
// weight on every axis, else the other plate side, else no plate, chosen by whether ComputeParticleSums succeeds.

#include <gtest/gtest.h>

#include <algorithm>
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
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/nearby_face_weights.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/particles/testing/particles_support.h"
#include "fluidity/transfer/face_sums.h"
#include "fluidity/transfer/face_value_types.h"
#include "fluidity/transfer/grid_from_particles.h"
#include "fluidity/transfer/on_processor_views.h"
#include "fluidity/transfer/particles_to_grid.h"
#include "fluidity/transfer/same_side_weights.h"
#include "fluidity/transfer/testing/transfer_scenes.h"
#include "fluidity/transfer/transfer_arrays.h"
#include "fluidity/transfer/transfer_error.h"
#include "fluidity/transfer/transfer_settings.h"

namespace fluidity::transfer {
namespace {

constexpr double kEpsilon = std::numeric_limits<double>::epsilon();
constexpr contact::PlateSide kNoSide = {};
constexpr contact::PlateSide kAgainstPlate = {.plate_id = kPlateId, .side = contact::SolidSide::kAgainstNormal};
constexpr contact::PlateSide kAlongPlate = {.plate_id = kPlateId, .side = contact::SolidSide::kAlongNormal};

// The grid, the particles and the arrays of one test. `test_grid` is first, so it is destroyed last.
struct StageScene {
  std::unique_ptr<grid::TestGrid> test_grid;
  SceneParticles scene_particles;
  SceneArrays scene_arrays;
  std::vector<std::uint8_t> material_is_counted;
};

// Builds the scene: the particles of `specs` on `test_grid`, all of one kind, and the solids at the faces of `solids`.
std::optional<StageScene> BuildStageScene(
    grid::TestGrid test_grid,
    std::span<const ParticleSpec> specs,
    SceneMaterialKind kind,
    std::span<const contact::Solid> solids
) {
  auto moved_grid = std::make_unique<grid::TestGrid>(std::move(test_grid));
  const std::array<SceneMaterialKind, 1> kinds = {kind};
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
      .material_is_counted = {1},
  };
}

// Runs the stage on the whole grid with the scene's own buffers and a minimum weight sum of 0.
std::expected<ParticlesToGridResult, TransferFailure> ApplyStageToScene(StageScene& scene) {
  const ParticlesToGridInputs inputs = {
      .grid = scene.test_grid->grid,
      .blocks = scene.test_grid->grid.all_blocks(),
      .particles_try = scene.scene_particles.particles_try,
      .material_is_counted = scene.material_is_counted,
      .solids_at_start = scene.scene_arrays.solids_at_start,
      .internal_force_per_area = {},
      .step_try = 1,
  };
  return ParticlesToGrid(
      inputs,
      TransferSettings{.min_weight_sum_at_face = 0.0},
      scene.scene_arrays.grid_from_particles,
      scene.scene_arrays.transfer_buffers
  );
}

// The face arrays on the CPU, with the centre and the axis of each face piece.
struct FaceData {
  std::vector<double> mass;
  std::vector<double> momentum;
  std::vector<double> velocity;
  std::vector<FaceValueKind> value_kind;
  std::vector<std::size_t> piece_place;  // The places that hold a face piece, ascending.
  std::vector<Vec3> centre;  // Indexed by place.
  std::vector<Axis> axis;  // Indexed by place.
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
      .velocity = ReadAll(output.velocity),
      .value_kind = ReadAll(output.value_kind),
      .piece_place = {},
      .centre = {},
      .axis = {},
  };
  data.centre.resize(data.mass.size());
  data.axis.resize(data.mass.size());
  for (std::size_t place = 0; place < data.mass.size(); ++place) {
    if (tables.face_piece_kinds[place] == grid::FacePieceKind::kNotAPiece) {
      continue;
    }
    const grid::FacePlaceIndex face = {.value = static_cast<std::uint32_t>(place)};
    data.piece_place.push_back(place);
    data.centre[place] = grid::ComputeFacePosition(tables, face);
    data.axis[place] = grid::ToAxis(face);
  }
  return data;
}

double ComputeAlongAxisValue(Vec3 vector, Axis axis) {
  switch (axis) {
    case Axis::kX:
      return vector.x;
    case Axis::kY:
      return vector.y;
    case Axis::kZ:
      break;
  }
  return vector.z;
}

// The values of a particle, as the scene made it, to compare the face totals with.
struct ParticleValues {
  double mass;
  Vec3 position;
  Vec3 velocity;
};

// A linear velocity field v(x) = a + B x.
struct LinearField {
  Vec3 offset;  // a, m/s.
  Mat3 velocity_change;  // B, 1/s.
};

Vec3 ComputeFieldVelocity(const LinearField& field, Vec3 position) {
  const Vec3 change = field.velocity_change * position;
  return {.x = field.offset.x + change.x, .y = field.offset.y + change.y, .z = field.offset.z + change.z};
}

// The field of the linear-field tests: a = {1, -2, 3}, rows of B {0.5, 0.1, -0.2}, {0.3, -0.4, 0.25}, {-0.1, 0.2, 0.6}.
LinearField BuildTestField() {
  return {
      .offset = {.x = 1.0, .y = -2.0, .z = 3.0},
      .velocity_change =
          {.xx = 0.5, .xy = 0.1, .xz = -0.2, .yx = 0.3, .yy = -0.4, .yz = 0.25, .zx = -0.1, .zy = 0.2, .zz = 0.6},
  };
}

// A spec at `position` on the field: velocity v(x), fitted change B.
ParticleSpec BuildFieldSpec(const LinearField& field, Vec3 position, double mass) {
  ParticleSpec spec;
  spec.position = position;
  spec.velocity = ComputeFieldVelocity(field, position);
  spec.fitted_velocity_change = field.velocity_change;
  spec.mass = mass;
  return spec;
}

// The eight particles of a cell of width `width` centred at `centre`: its eighth centres, `width / 4` off the centre on
// each axis, each of mass 1000 (width / 2)^3 kg.
void ApplyCellParticles(const LinearField& field, Vec3 centre, double width, std::vector<ParticleSpec>& specs) {
  const double quarter = width / 4;
  const double half_width = width / 2;
  const double mass = 1000.0 * half_width * half_width * half_width;
  for (const double z_sign : {-1.0, 1.0}) {
    for (const double y_sign : {-1.0, 1.0}) {
      for (const double x_sign : {-1.0, 1.0}) {
        const Vec3 position = {
            .x = centre.x + x_sign * quarter,
            .y = centre.y + y_sign * quarter,
            .z = centre.z + z_sign * quarter,
        };
        specs.push_back(BuildFieldSpec(field, position, mass));
      }
    }
  }
}

// The largest speed among the particles of `specs`.
double ComputeLargestSpeed(std::span<const ParticleSpec> specs) {
  double largest = 0;
  for (const ParticleSpec& spec : specs) {
    largest = std::max(
        largest,
        std::sqrt(
            spec.velocity.x * spec.velocity.x + spec.velocity.y * spec.velocity.y + spec.velocity.z * spec.velocity.z
        )
    );
  }
  return largest;
}

// ---- plate sides ---------------------------------------------------------------------------------------------------

bool ComputeHasFacesOnSide(const StageScene& scene, Vec3 position, contact::PlateSide plate_side) {
  const grid::GridTables tables = scene.test_grid->grid.tables(RunOn::kCpu);
  const SolidsAtFacesOnProcessor solids = ToSolidsAtFacesOnProcessor(scene.scene_arrays.solids_at_start);
  TransferError error = TransferError::kInternalFault;
  Axis failing_axis = Axis::kX;
  ComputeParticleSums(tables, position, plate_side, solids, &error, &failing_axis);
  return error == TransferError::kNone;
}

std::optional<contact::PlateSide>
FindSideOfParticle(const StageScene& probe, Vec3 position, contact::PlateSide preferred) {
  const contact::PlateSide other = preferred == kAgainstPlate ? kAlongPlate : kAgainstPlate;
  for (const contact::PlateSide candidate : {preferred, other, kNoSide}) {
    if (ComputeHasFacesOnSide(probe, position, candidate)) {
      return candidate;
    }
  }
  return std::nullopt;
}

// M of design 7: for each axis, the sum over the particles and the faces they reach of the absolute value of the
// momentum a particle gives a face. It scales the rounding of the momentum totals. Each contribution is made as the
// stage makes it (ComputeFaceContribution), for the faces on the particle's side.
std::array<double, 3> ComputeAbsoluteMomentumScale(const StageScene& probe, std::span<const ParticleSpec> specs) {
  const grid::GridTables tables = probe.test_grid->grid.tables(RunOn::kCpu);
  const SolidsAtFacesOnProcessor solids = ToSolidsAtFacesOnProcessor(probe.scene_arrays.solids_at_start);
  std::array<double, 3> scale{};
  for (const ParticleSpec& spec : specs) {
    for (std::size_t axis_number = 0; axis_number < 3; ++axis_number) {
      const auto axis = static_cast<Axis>(axis_number);
      grid::GridError grid_error = grid::GridError::kNone;
      const grid::NearbyFaceList face_list = grid::FindNearbyFaces(
          tables,
          spec.position,
          axis,
          grid::CellBlockIndex{.value = grid::kNoIndex},
          &grid_error
      );
      EXPECT_EQ(grid_error, grid::GridError::kNone);
      const grid::NearbyFaceMask same_side_mask = FindSameSideFaces(face_list, solids, spec.plate_side);
      const grid::NearbyFaceWeights face_weights =
          grid::ComputeNearbyFaceWeights(tables, face_list, spec.position, same_side_mask);
      const grid::NearbyFaceSums sums = grid::ToNearbyFaceSums(face_weights);
      for (int position_in_list = 0; position_in_list < face_list.count; ++position_in_list) {
        const std::uint64_t mask_word = same_side_mask.bits[position_in_list / 64];
        const bool is_kept = ((mask_word >> static_cast<unsigned>(position_in_list % 64)) & 1U) != 0;
        if (!is_kept) {
          continue;
        }
        const grid::FaceWeight face_weight =
            grid::ComputeFaceWeight(tables, face_list.faces[position_in_list], spec.position, face_list.cell, sums);
        const FaceContribution contribution = ComputeFaceContribution(
            face_weight,
            axis,
            spec.mass,
            spec.velocity,
            &spec.fitted_velocity_change,
            nullptr,
            0.0
        );
        scale[axis_number] += std::abs(contribution.momentum);
      }
    }
  }
  return scale;
}

// ---- tests ---------------------------------------------------------------------------------------------------------

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ParticlesToGrid, AnyCloud_ConservesMassAndMomentum) {
  // The probe scene holds no particle: it gives the solids at the faces, to choose each particle's side by.
  auto probe_grid = BuildSizeStepGrid(RunOn::kCpu);
  ASSERT_TRUE(probe_grid.has_value());
  const std::array<contact::Solid, 1> solids = {PlateAtY(0.4)};
  const auto probe = BuildStageScene(*std::move(probe_grid), {}, SceneMaterialKind::kLiquidWithPlateSide, solids);
  ASSERT_TRUE(probe.has_value());

  particles::SplitMix64 generator{.state = particles::kTestSeed + 1};
  const auto draw = [&generator] {
    return (2.0 * particles::ComputeNextUnitDouble(generator)) - 1.0;
  };
  std::vector<ParticleSpec> specs = BuildCloud(200, {.x = 0.1, .y = 0.1, .z = 0.1}, {.x = 1.5, .y = 0.7, .z = 0.7});
  std::size_t index = 0;
  for (ParticleSpec& spec : specs) {
    const contact::PlateSide preferred = spec.position.y > 0.4 ? kAlongPlate : kAgainstPlate;
    const auto side = FindSideOfParticle(*probe, spec.position, preferred);
    ASSERT_TRUE(side.has_value());
    spec.plate_side = *side;
    spec.mass = 0.125e-3 * (1.0 + (0.1 * static_cast<double>(index % 5)));
    spec.velocity = {.x = draw(), .y = draw(), .z = draw()};
    spec.fitted_velocity_change = {
        .xx = draw(),
        .xy = draw(),
        .xz = draw(),
        .yx = draw(),
        .yy = draw(),
        .yz = draw(),
        .zx = draw(),
        .zy = draw(),
        .zz = draw(),
    };
    ++index;
  }

  auto size_step = BuildSizeStepGrid(RunOn::kCpu);
  ASSERT_TRUE(size_step.has_value());
  auto scene = BuildStageScene(*std::move(size_step), specs, SceneMaterialKind::kLiquidWithPlateSide, solids);
  ASSERT_TRUE(scene.has_value());
  const auto result = ApplyStageToScene(*scene);
  ASSERT_TRUE(result.has_value());
  const FaceData data = ReadFaceData(*scene);

  // Per axis: the face totals equal the particle totals. M is design 7's scale: the sum of the absolute values of the
  // momentum contributions.
  const std::array<double, 3> momentum_scale = ComputeAbsoluteMomentumScale(*probe, specs);
  std::array<double, 3> mass_totals{};
  std::array<double, 3> momentum_totals{};
  for (const std::size_t place : data.piece_place) {
    const auto axis = static_cast<std::size_t>(data.axis[place]);
    mass_totals[axis] += data.mass[place];
    momentum_totals[axis] += data.momentum[place];
  }
  double particle_mass = 0;
  std::array<double, 3> particle_momentum{};
  for (const ParticleSpec& spec : specs) {
    particle_mass += spec.mass;
    const std::array<double, 3> velocity = {spec.velocity.x, spec.velocity.y, spec.velocity.z};
    for (std::size_t axis = 0; axis < 3; ++axis) {
      particle_momentum[axis] += spec.mass * velocity[axis];
    }
  }
  for (std::size_t axis = 0; axis < 3; ++axis) {
    EXPECT_NEAR(mass_totals[axis], particle_mass, 64 * kEpsilon * particle_mass) << "axis " << axis;
    EXPECT_NEAR(momentum_totals[axis], particle_momentum[axis], 64 * kEpsilon * momentum_scale[axis])
        << "axis " << axis;
  }
  EXPECT_GT(result->face_count_from_particles, 100U);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ParticlesToGrid, ConstantVelocity_EveryFaceHasIt) {
  const Vec3 velocity = {.x = 1.0, .y = -2.0, .z = 3.0};
  const double speed = std::sqrt(14.0);
  std::vector<ParticleSpec> specs = BuildCloud(400, {.x = 0.2, .y = 0.2, .z = 0.2}, {.x = 1.0, .y = 1.0, .z = 1.0});
  std::size_t index = 0;
  for (ParticleSpec& spec : specs) {
    spec.velocity = velocity;
    spec.mass = 0.125e-3 * (1.0 + (0.1 * static_cast<double>(index % 7)));
    ++index;
  }
  auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  auto scene = BuildStageScene(*std::move(uniform), specs, SceneMaterialKind::kPlainLiquid, {});
  ASSERT_TRUE(scene.has_value());
  ASSERT_TRUE(ApplyStageToScene(*scene).has_value());
  const FaceData data = ReadFaceData(*scene);
  int checked_count = 0;
  for (const std::size_t place : data.piece_place) {
    if (data.value_kind[place] != FaceValueKind::kFromParticles) {
      continue;
    }
    EXPECT_NEAR(data.velocity[place], ComputeAlongAxisValue(velocity, data.axis[place]), 8 * kEpsilon * speed)
        << "face " << place;
    ++checked_count;
  }
  EXPECT_GT(checked_count, 500);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ParticlesToGrid, LinearFieldCompleteNeighbourhood_IsReproduced) {
  const LinearField field = BuildTestField();
  // 8 particles in each of the 512 cells with centre in [0.2, 1.0)^3: 4,096 particles.
  std::vector<ParticleSpec> specs;
  for (int z_cell = 2; z_cell < 10; ++z_cell) {
    for (int y_cell = 2; y_cell < 10; ++y_cell) {
      for (int x_cell = 2; x_cell < 10; ++x_cell) {
        const Vec3 centre = {
            .x = 0.1 * (x_cell + 0.5),
            .y = 0.1 * (y_cell + 0.5),
            .z = 0.1 * (z_cell + 0.5),
        };
        ApplyCellParticles(field, centre, 0.1, specs);
      }
    }
  }
  ASSERT_EQ(specs.size(), 4096U);
  const double largest_speed = ComputeLargestSpeed(specs);
  auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  auto scene = BuildStageScene(*std::move(uniform), specs, SceneMaterialKind::kPlainLiquid, {});
  ASSERT_TRUE(scene.has_value());
  ASSERT_TRUE(ApplyStageToScene(*scene).has_value());
  const FaceData data = ReadFaceData(*scene);
  int checked_count = 0;
  for (const std::size_t place : data.piece_place) {
    const Vec3 centre = data.centre[place];
    const bool is_inside =
        centre.x >= 0.4 && centre.x <= 0.8 && centre.y >= 0.4 && centre.y <= 0.8 && centre.z >= 0.4 && centre.z <= 0.8;
    if (!is_inside) {
      continue;
    }
    ASSERT_EQ(data.value_kind[place], FaceValueKind::kFromParticles) << "face " << place;
    const double expected = ComputeAlongAxisValue(ComputeFieldVelocity(field, centre), data.axis[place]);
    EXPECT_NEAR(data.velocity[place], expected, 1e-13 * largest_speed) << "face " << place;
    ++checked_count;
  }
  EXPECT_GT(checked_count, 200);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ParticlesToGrid, LinearFieldParticlesSizedToTheirCell_IsReproduced) {
  const LinearField field = BuildTestField();
  // 8 particles in each active cell with centre x below 1.4 m: the 64 cells of 0.2 m and 384 of 0.1 m, 3,584 particles.
  std::vector<ParticleSpec> specs;
  for (int z_cell = 0; z_cell < 4; ++z_cell) {
    for (int y_cell = 0; y_cell < 4; ++y_cell) {
      for (int x_cell = 0; x_cell < 4; ++x_cell) {
        ApplyCellParticles(
            field,
            {.x = 0.2 * (x_cell + 0.5), .y = 0.2 * (y_cell + 0.5), .z = 0.2 * (z_cell + 0.5)},
            0.2,
            specs
        );
      }
    }
  }
  for (int z_cell = 0; z_cell < 8; ++z_cell) {
    for (int y_cell = 0; y_cell < 8; ++y_cell) {
      for (int x_cell = 8; x_cell < 14; ++x_cell) {
        ApplyCellParticles(
            field,
            {.x = 0.1 * (x_cell + 0.5), .y = 0.1 * (y_cell + 0.5), .z = 0.1 * (z_cell + 0.5)},
            0.1,
            specs
        );
      }
    }
  }
  ASSERT_EQ(specs.size(), 3584U);

  // Ruling 20: momentum conservation wins over exact linear reproduction where mu != 0. At the size step and at the
  // sides of the domain the faces of a particle are not centred on it: the mean offset mu of the faces of axis a is
  // not 0, and no transfer with masses m n_f can both keep the particle's momentum and give every face the field a + B
  // x_f (the sum over faces of m n_f x_f is m (x_p + mu)). A particle with the velocity of the field at x_p would leave
  // the faces off by B mu. A face then receives m n (v_p,a + C_a . (r - mu)), and the sum over the faces is the
  // particle's momentum only because the offset is centred by mu. The field a + B x is therefore reproduced when the
  // particle's velocity is the field's value at its weighted mean face position, x_p + mu: the velocity GridToParticles
  // reads from the field before it subtracts C . mu. Each particle gets that velocity, per axis.
  auto probe_grid = BuildSizeStepGrid(RunOn::kCpu);
  ASSERT_TRUE(probe_grid.has_value());
  const auto probe = BuildStageScene(*std::move(probe_grid), {}, SceneMaterialKind::kPlainLiquid, {});
  ASSERT_TRUE(probe.has_value());
  const grid::GridTables probe_tables = probe->test_grid->grid.tables(RunOn::kCpu);
  const SolidsAtFacesOnProcessor probe_solids = ToSolidsAtFacesOnProcessor(probe->scene_arrays.solids_at_start);
  int particle_with_offset_count = 0;
  for (ParticleSpec& spec : specs) {
    TransferError error = TransferError::kInternalFault;
    Axis failing_axis = Axis::kX;
    const ParticleSums sums =
        ComputeParticleSums(probe_tables, spec.position, kNoSide, probe_solids, &error, &failing_axis);
    ASSERT_EQ(error, TransferError::kNone);
    const auto shifted = [&](std::size_t axis) {
      const Vec3 mean_offset = sums.axis[axis].mean_offset;
      return ComputeFieldVelocity(
          field,
          {
              .x = spec.position.x + mean_offset.x,
              .y = spec.position.y + mean_offset.y,
              .z = spec.position.z + mean_offset.z,
          }
      );
    };
    spec.velocity = {.x = shifted(0).x, .y = shifted(1).y, .z = shifted(2).z};
    const double offset_size = std::abs(sums.axis[0].mean_offset.x) + std::abs(sums.axis[1].mean_offset.y)
        + std::abs(sums.axis[2].mean_offset.z);
    const bool is_near_size_step = std::abs(spec.position.x - 0.8) <= 0.3;
    particle_with_offset_count += (offset_size > 1e-6 && is_near_size_step) ? 1 : 0;
  }
  // The test is not empty: many particles within 0.3 m of the size step at x = 0.8 m, whose faces are in the checked
  // window, stand where their faces are not centred on them.
  EXPECT_GT(particle_with_offset_count, 100);

  const double largest_speed = ComputeLargestSpeed(specs);
  auto size_step = BuildSizeStepGrid(RunOn::kCpu);
  ASSERT_TRUE(size_step.has_value());
  auto scene = BuildStageScene(*std::move(size_step), specs, SceneMaterialKind::kPlainLiquid, {});
  ASSERT_TRUE(scene.has_value());
  ASSERT_TRUE(ApplyStageToScene(*scene).has_value());
  const FaceData data = ReadFaceData(*scene);
  int checked_count = 0;
  std::array<double, 3> mass_totals{};
  for (const std::size_t place : data.piece_place) {
    const auto axis = static_cast<std::size_t>(data.axis[place]);
    mass_totals[axis] += data.mass[place];
    const Vec3 centre = data.centre[place];
    const bool is_inside =
        centre.x >= 0.4 && centre.x <= 1.2 && centre.y >= 0.2 && centre.y <= 0.6 && centre.z >= 0.2 && centre.z <= 0.6;
    if (!is_inside) {
      continue;
    }
    ASSERT_EQ(data.value_kind[place], FaceValueKind::kFromParticles) << "face " << place;
    const double expected = ComputeAlongAxisValue(ComputeFieldVelocity(field, centre), data.axis[place]);
    EXPECT_NEAR(data.velocity[place], expected, 1e-13 * largest_speed)
        << "face " << place << " axis " << static_cast<int>(data.axis[place]) << " at " << centre.x << " " << centre.y
        << " " << centre.z;
    ++checked_count;
  }
  double particle_mass = 0;
  for (const ParticleSpec& spec : specs) {
    particle_mass += spec.mass;
  }
  for (std::size_t axis = 0; axis < 3; ++axis) {
    EXPECT_NEAR(mass_totals[axis], particle_mass, 64 * kEpsilon * particle_mass) << "axis " << axis;
  }
  EXPECT_GT(checked_count, 100);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ParticlesToGrid, CompleteNeighbourhood_ConservesAngularMomentum) {
  // 50 particles in [0.4, 0.8)^3 of the uniform grid: every face they reach has a complete neighbourhood, so the mean
  // offset is 0 and the offsets of the faces of each axis have the spread (h^2 / 4) I, h = 0.1 m. A particle
  // then gives the grid the angular momentum m (x x v + (h^2 / 4) c), where c has the components C_zy - C_yz,
  // C_xz - C_zx, C_yx - C_xy of its fitted change C.
  constexpr double kCellWidth = 0.1;
  particles::SplitMix64 generator{.state = particles::kTestSeed};
  const auto draw_unit = [&generator] {
    return (2.0 * particles::ComputeNextUnitDouble(generator)) - 1.0;
  };
  std::vector<ParticleSpec> specs = BuildCloud(50, {.x = 0.4, .y = 0.4, .z = 0.4}, {.x = 0.8, .y = 0.8, .z = 0.8});
  for (ParticleSpec& spec : specs) {
    spec.mass = 0.125;
    spec.velocity = {.x = draw_unit(), .y = draw_unit(), .z = draw_unit()};
    spec.fitted_velocity_change = {
        .xx = draw_unit(),
        .xy = draw_unit(),
        .xz = draw_unit(),
        .yx = draw_unit(),
        .yy = draw_unit(),
        .yz = draw_unit(),
        .zx = draw_unit(),
        .zy = draw_unit(),
        .zz = draw_unit(),
    };
  }
  auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  auto scene = BuildStageScene(*std::move(uniform), specs, SceneMaterialKind::kPlainLiquid, {});
  ASSERT_TRUE(scene.has_value());
  ASSERT_TRUE(ApplyStageToScene(*scene).has_value());
  const FaceData data = ReadFaceData(*scene);

  Vec3 grid_angular_momentum = {};
  for (const std::size_t place : data.piece_place) {
    const Vec3 position = data.centre[place];
    const double momentum = data.momentum[place];
    // x_f cross (momentum e_axis).
    switch (data.axis[place]) {
      case Axis::kX:
        grid_angular_momentum.y += position.z * momentum;
        grid_angular_momentum.z -= position.y * momentum;
        break;
      case Axis::kY:
        grid_angular_momentum.x -= position.z * momentum;
        grid_angular_momentum.z += position.x * momentum;
        break;
      case Axis::kZ:
        grid_angular_momentum.x += position.y * momentum;
        grid_angular_momentum.y -= position.x * momentum;
        break;
    }
  }
  Vec3 particle_angular_momentum = {};
  double scale = 0;
  for (const ParticleSpec& spec : specs) {
    const Vec3 position = spec.position;
    const Vec3 velocity = spec.velocity;
    const Mat3 change = spec.fitted_velocity_change;
    const double spread = kCellWidth * kCellWidth / 4;
    particle_angular_momentum.x +=
        spec.mass * (position.y * velocity.z - position.z * velocity.y + spread * (change.zy - change.yz));
    particle_angular_momentum.y +=
        spec.mass * (position.z * velocity.x - position.x * velocity.z + spread * (change.xz - change.zx));
    particle_angular_momentum.z +=
        spec.mass * (position.x * velocity.y - position.y * velocity.x + spread * (change.yx - change.xy));
    scale += spec.mass * (1.5 * 3.0 + spread * 6.0);
  }
  EXPECT_NEAR(grid_angular_momentum.x, particle_angular_momentum.x, 1e-12 * scale);
  EXPECT_NEAR(grid_angular_momentum.y, particle_angular_momentum.y, 1e-12 * scale);
  EXPECT_NEAR(grid_angular_momentum.z, particle_angular_momentum.z, 1e-12 * scale);
  // The test is not empty: the angular momentum is far above its tolerance.
  EXPECT_GT(
      std::abs(particle_angular_momentum.x) + std::abs(particle_angular_momentum.y)
          + std::abs(particle_angular_momentum.z),
      1e-3 * scale
  );
}

}  // namespace
}  // namespace fluidity::transfer
