// Functional test: what the transfer stages do with a position that is not finite, and what a failed call leaves
// behind.
//
// Three stages read particle positions: ParticlesToGrid, ComputeCellsFromParticles and GridToParticles. Each first
// checks that the grouping still fits the grid, and then checks that the positions of the counted particles are finite.
// The two checks catch different values. A position of +infinity is outside every cell, so the grouping check fails
// with kParticlesNotGrouped. A position of NaN passes the grouping check, because a comparison with NaN is false, so
// only the explicit finite check stops it, with kBadInput. A stage that skipped the second check would accept the NaN,
// or fail with kInternalFault when a later step found no cell for it. The first three tests move one particle after the
// grouping to each bad value, on each axis, and demand the exact error and the id of that particle from each stage.
//
// The last test shows what a failed call leaves in its output: step_try 0, so the next stage reads an output that is
// not valid and returns kWrongStageOrder. It first runs the stage successfully, so a step_try of 0 cannot be the value
// the array started with.
//
// Which wrong stage each test rejects: a stage that accepts a NaN position, or reports it as kInternalFault, or reports
// +infinity as kBadInput, fails the first three tests; a stage that leaves its old step_try on a failure, so that the
// next stage saves a snapshot of a broken output, fails the last.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/transfer/cells_from_particles.h"
#include "fluidity/transfer/grid_snapshot.h"
#include "fluidity/transfer/testing/transfer_scenes.h"
#include "fluidity/transfer/transfer_error.h"

namespace fluidity::transfer {
namespace {

constexpr double kPositiveInfinity = std::numeric_limits<double>::infinity();
constexpr double kNotANumber = std::numeric_limits<double>::quiet_NaN();

// The ids of the three particles of every scene below are 1, 2 and 3, in the order of the specs. The bad one is the
// middle one, so a stage that reports the first or the last particle of the grouped order fails.
constexpr std::uint64_t kBadParticleId = 2;

// Three particles of one plain liquid in the middle of the uniform grid, where every face they reach has a complete
// neighbourhood.
std::vector<ParticleSpec> BuildThreeSpecs() {
  const std::array<Vec3, 3> positions = {
      Vec3{.x = 0.45, .y = 0.45, .z = 0.45},
      Vec3{.x = 0.55, .y = 0.5, .z = 0.6},
      Vec3{.x = 0.65, .y = 0.7, .z = 0.5},
  };
  std::vector<ParticleSpec> specs;
  for (const Vec3 position : positions) {
    ParticleSpec spec;
    spec.position = position;
    spec.velocity = {.x = 1.0, .y = -2.0, .z = 0.5};
    spec.mass = 0.125e-3;
    specs.push_back(spec);
  }
  return specs;
}

// The position of the bad particle with the axis `axis` replaced by `value`.
Vec3 BuildBadPosition(Vec3 position, Axis axis, double value) {
  Vec3 bad_position = position;
  switch (axis) {
    case Axis::kX:
      bad_position.x = value;
      break;
    case Axis::kY:
      bad_position.y = value;
      break;
    case Axis::kZ:
      bad_position.z = value;
      break;
  }
  return bad_position;
}

constexpr std::array<Axis, 3> kAllAxes = {Axis::kX, Axis::kY, Axis::kZ};

// The checks every call gets, as one description: `run_stage` calls the stage on its scene, `move_particle`
// writes a position for the particle with `particle_id` after the grouping, and `read_step_try` reads the step_try of
// the array the stage writes (empty for GridToParticles, which writes records without one).
struct StageUnderTest {
  std::function<std::expected<void, TransferFailure>()> run_stage;
  std::function<bool(std::uint64_t particle_id, Vec3 position)> move_particle;
  std::function<std::uint64_t()> read_step_try;
};

// Runs the checks of one stage: the call succeeds on the grouped particles, then for each axis a +infinity position
// gives kParticlesNotGrouped and a NaN position gives kBadInput, each with the id of the moved particle, and the stage
// succeeds again when the particle is back where it was.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
void CheckNonFinitePositionIsNeverAccepted(const StageUnderTest& stage, Vec3 bad_particle_position) {
  ASSERT_TRUE(stage.run_stage().has_value());
  for (const Axis axis : kAllAxes) {
    const std::string label = "axis " + std::to_string(static_cast<int>(axis));

    ASSERT_TRUE(stage.move_particle(kBadParticleId, BuildBadPosition(bad_particle_position, axis, kPositiveInfinity)));
    const std::expected<void, TransferFailure> infinite = stage.run_stage();
    ASSERT_FALSE(infinite.has_value()) << label << ": +infinity was accepted";
    EXPECT_EQ(infinite.error().error, TransferError::kParticlesNotGrouped) << label;
    EXPECT_EQ(infinite.error().particle_id, kBadParticleId) << label;
    if (stage.read_step_try) {
      EXPECT_EQ(stage.read_step_try(), 0U) << label << ": step_try after the grouping failure";
    }

    ASSERT_TRUE(stage.move_particle(kBadParticleId, BuildBadPosition(bad_particle_position, axis, kNotANumber)));
    const std::expected<void, TransferFailure> not_a_number = stage.run_stage();
    ASSERT_FALSE(not_a_number.has_value()) << label << ": NaN was accepted";
    EXPECT_EQ(not_a_number.error().error, TransferError::kBadInput) << label;
    EXPECT_EQ(not_a_number.error().particle_id, kBadParticleId) << label;
    if (stage.read_step_try) {
      EXPECT_EQ(stage.read_step_try(), 0U) << label << ": step_try after the bad-input failure";
    }

    ASSERT_TRUE(stage.move_particle(kBadParticleId, bad_particle_position));
    EXPECT_TRUE(stage.run_stage().has_value()) << label << ": the particle is back and the call still fails";
    if (stage.read_step_try) {
      EXPECT_EQ(stage.read_step_try(), 1U) << label << ": step_try after the successful call";
    }
  }
}

// The scene of ParticlesToGrid and of ComputeCellsFromParticles: the three specs on the uniform grid.
ParticlesToGridCase BuildThreeParticlesCase() {
  ParticlesToGridCase scene_case;
  scene_case.name = "ThreeParticles";
  scene_case.kinds = {SceneMaterialKind::kPlainLiquid};
  scene_case.specs = BuildThreeSpecs();
  return scene_case;
}

TEST(ParticlesToGrid, NonFinitePositionAfterGrouping_IsNeverAccepted) {
  const ParticlesToGridCase scene_case = BuildThreeParticlesCase();
  auto scene = BuildParticlesToGridScene(RunOn::kCpu, scene_case);
  ASSERT_TRUE(scene.has_value());
  const StageUnderTest stage = {
      .run_stage = [&scene] -> std::expected<void, TransferFailure> {
        const auto result = ApplyParticlesToGridToScene(*scene, scene->grid_on_cpu().all_blocks());
        if (!result.has_value()) {
          return std::unexpected(result.error());
        }
        return {};
      },
      .move_particle =
          [&scene](std::uint64_t particle_id, Vec3 position) {
            return ApplyPositionToParticle(scene->scene_particles, scene->grid_on_cpu(), particle_id, position)
                .has_value();
          },
      .read_step_try =
          [&scene] {
            return scene->scene_arrays.grid_from_particles.step_try;
          },
  };
  CheckNonFinitePositionIsNeverAccepted(stage, scene_case.specs[kBadParticleId - 1].position);
  EXPECT_EQ(scene->scene_arrays.grid_from_particles.step_try, 1U);
}

TEST(ComputeCellsFromParticles, NonFinitePositionAfterGrouping_IsNeverAccepted) {
  const ParticlesToGridCase scene_case = BuildThreeParticlesCase();
  auto scene = BuildCellsFromParticlesScene(RunOn::kCpu, scene_case);
  ASSERT_TRUE(scene.has_value());
  const StageUnderTest stage = {
      .run_stage =
          [&scene] {
            return ApplyCellsFromParticlesToScene(*scene, scene->scene.grid_on_cpu().all_blocks());
          },
      .move_particle =
          [&scene](std::uint64_t particle_id, Vec3 position) {
            return ApplyPositionToParticle(
                       scene->scene.scene_particles,
                       scene->scene.grid_on_cpu(),
                       particle_id,
                       position
            )
                .has_value();
          },
      .read_step_try =
          [&scene] {
            return scene->scene.scene_arrays.cells_from_particles.step_try;
          },
  };
  CheckNonFinitePositionIsNeverAccepted(stage, scene_case.specs[kBadParticleId - 1].position);
  EXPECT_EQ(scene->scene.scene_arrays.cells_from_particles.step_try, 1U);
}

TEST(GridToParticles, NonFinitePositionAfterGrouping_IsNeverAccepted) {
  const std::vector<ParticleSpec> specs = BuildThreeSpecs();
  auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  const auto velocity_of_face = [](Vec3 /*face_position*/, Axis /*axis*/) {
    return 0.5;
  };
  auto scene = BuildFieldScene(
      *std::move(uniform),
      specs,
      SceneMaterialKind::kPlainLiquid,
      {},
      velocity_of_face,
      velocity_of_face
  );
  ASSERT_TRUE(scene.has_value());
  const StageUnderTest stage = {
      .run_stage = [&scene] -> std::expected<void, TransferFailure> {
        const auto result = ApplyGridToParticlesToScene(*scene, scene->test_grid->grid.all_blocks());
        if (!result.has_value()) {
          return std::unexpected(result.error());
        }
        return {};
      },
      .move_particle =
          [&scene](std::uint64_t particle_id, Vec3 position) {
            return ApplyPositionToParticle(scene->scene_particles, scene->test_grid->grid, particle_id, position)
                .has_value();
          },
      .read_step_try = nullptr,
  };
  CheckNonFinitePositionIsNeverAccepted(stage, specs[kBadParticleId - 1].position);
}

// The scene of the last test: the cloud of the failing case of ParticlesToGrid with its bad velocities left out, so the
// first call succeeds.
ParticlesToGridCase BuildCloudWithoutBadVelocities() {
  const std::vector<ParticlesToGridCase> cases = BuildParticlesToGridCases();
  for (const ParticlesToGridCase& scene_case : cases) {
    if (scene_case.name == "NonFiniteVelocityLowestIdIsFive") {
      ParticlesToGridCase clean_case = scene_case;
      clean_case.velocity_after_grouping.clear();
      return clean_case;
    }
  }
  ADD_FAILURE() << "the case NonFiniteVelocityLowestIdIsFive is not in the list of cases";
  return {};
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ParticlesToGrid, FailedCall_SetsStepTryToZero) {
  const ParticlesToGridCase scene_case = BuildCloudWithoutBadVelocities();
  auto scene = BuildParticlesToGridScene(RunOn::kCpu, scene_case);
  ASSERT_TRUE(scene.has_value());
  const grid::StaggeredGrid& staggered_grid = scene->grid_on_cpu();
  const SaveGridInputs save_inputs = {
      .grid = staggered_grid,
      .blocks = staggered_grid.all_blocks(),
      .material_is_counted = scene->material_is_counted,
      .grid_from_particles = scene->scene_arrays.grid_from_particles,
      .solids = scene->scene_arrays.solids_at_start,
  };

  // A successful call: the output is valid for the try and the snapshot can be saved from it.
  ASSERT_TRUE(ApplyParticlesToGridToScene(*scene, staggered_grid.all_blocks()).has_value());
  ASSERT_EQ(scene->scene_arrays.grid_from_particles.step_try, 1U);
  ASSERT_TRUE(SaveGridBeforeForces(save_inputs, scene->scene_arrays.before_forces, scene->scene_arrays.transfer_buffers)
                  .has_value());
  EXPECT_EQ(scene->scene_arrays.before_forces.step_try, 1U);

  // The same call with +infinity as the velocity of the particles 5, 12 and 16 reports the lowest id and zeroes
  // step_try.
  const Vec3 infinite = {.x = kPositiveInfinity, .y = 0.0, .z = 0.0};
  for (const std::uint64_t particle_id : {std::uint64_t{16}, std::uint64_t{5}, std::uint64_t{12}}) {
    ASSERT_TRUE(ApplyVelocityToParticle(scene->scene_particles, staggered_grid, particle_id, infinite).has_value());
  }
  const auto failed = ApplyParticlesToGridToScene(*scene, staggered_grid.all_blocks());
  ASSERT_FALSE(failed.has_value());
  EXPECT_EQ(failed.error().error, TransferError::kBadInput);
  EXPECT_EQ(failed.error().particle_id, 5U);
  EXPECT_EQ(scene->scene_arrays.grid_from_particles.step_try, 0U);

  // The next stage reads that output and stops.
  const std::expected<void, TransferFailure> saved =
      SaveGridBeforeForces(save_inputs, scene->scene_arrays.before_forces, scene->scene_arrays.transfer_buffers);
  ASSERT_FALSE(saved.has_value());
  EXPECT_EQ(saved.error().error, TransferError::kWrongStageOrder);
  const std::expected<void, TransferFailure> saved_after_pressure = SaveGridAfterPressure(
      {
          .grid = staggered_grid,
          .blocks = staggered_grid.all_blocks(),
          .material_is_counted = scene->material_is_counted,
          .grid_from_particles = scene->scene_arrays.grid_from_particles,
          .solids = scene->scene_arrays.solids_at_end,
      },
      scene->scene_arrays.grid_from_particles.velocity,
      nullptr,
      scene->scene_arrays.after_pressure,
      scene->scene_arrays.transfer_buffers
  );
  ASSERT_FALSE(saved_after_pressure.has_value());
  EXPECT_EQ(saved_after_pressure.error().error, TransferError::kWrongStageOrder);
}

}  // namespace
}  // namespace fluidity::transfer
