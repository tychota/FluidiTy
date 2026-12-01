// Functional test: the velocities GridToParticles gives back, against what the physics of a transfer says.
//
// Each test builds a scene on the uniform test grid with two saved grid velocities given by functions, runs the stage
// on the whole grid and compares each particle's record with a value that does not come from the stage. Which test
// rejects which wrong stage: a stage that measures own motion against the snapshot saved after the forces gives the
// particle back only part of the gravity step (FreeFall, with its control). A stage that drops the mean-offset
// correction or the real spread is rejected only by the linear tests of the unit file: here the cloud is in the
// complete interior, where the mean offset is 0 and the spread is the same as the real one, and with equal snapshots
// the own motion cancels any such error.

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <expected>
#include <functional>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/transfer/grid_at_particle.h"
#include "fluidity/transfer/grid_to_particles.h"
#include "fluidity/transfer/mix_particle_velocity.h"
#include "fluidity/transfer/testing/transfer_scenes.h"
#include "fluidity/transfer/transfer_error.h"

namespace fluidity::transfer {
namespace {

constexpr double kEpsilon = std::numeric_limits<double>::epsilon();

// A field a + B x, with the matrix B written by its three matrix rows.
double ComputeLinearField(Vec3 position, Axis axis) {
  constexpr std::array<Vec3, 3> kFieldChange = {
      Vec3{.x = 0.5, .y = -0.25, .z = 0.125},
      Vec3{.x = -0.375, .y = 0.5, .z = 0.25},
      Vec3{.x = 0.125, .y = 0.25, .z = -0.5},
  };
  constexpr std::array<double, 3> kFieldAtOrigin = {0.3, -0.2, 0.1};
  const auto axis_number = static_cast<std::size_t>(axis);
  return kFieldAtOrigin[axis_number] + math::Dot(kFieldChange[axis_number], position);
}

// Builds a scene of the specs on the uniform grid, with the given before-forces and after-pressure fields.
std::optional<FieldScene> BuildScene(
    const std::vector<ParticleSpec>& specs,
    const std::function<double(Vec3 face_position, Axis axis)>& before_forces,
    const std::function<double(Vec3 face_position, Axis axis)>& after_pressure
) {
  auto test_grid = BuildUniformGrid(RunOn::kCpu);
  if (!test_grid.has_value()) {
    return std::nullopt;
  }
  auto scene =
      BuildFieldScene(*std::move(test_grid), specs, SceneMaterialKind::kPlainLiquid, {}, before_forces, after_pressure);
  if (!scene.has_value()) {
    return std::nullopt;
  }
  return std::move(*scene);
}

// 200 particles inside the complete interior, each with a velocity of its own that the field does not give.
std::vector<ParticleSpec> BuildParticlesWithOwnVelocity() {
  std::vector<ParticleSpec> specs = BuildCloud(200, {.x = 0.4, .y = 0.4, .z = 0.4}, {.x = 0.8, .y = 0.8, .z = 0.8});
  for (std::size_t particle = 0; particle < specs.size(); ++particle) {
    const auto phase = static_cast<double>(particle);
    const Vec3 position = specs[particle].position;
    specs[particle].velocity = {
        .x = ComputeLinearField(position, Axis::kX) + (0.1 * std::sin(phase)),
        .y = ComputeLinearField(position, Axis::kY) + (0.1 * std::cos(phase)),
        .z = ComputeLinearField(position, Axis::kZ) + (0.05 * std::sin(2.0 * phase)),
    };
  }
  return specs;
}

// True when `velocity` equals `expected` within 8 eps of `largest_speed` on each axis.
bool ComputeIsSameVelocity(Vec3 velocity, Vec3 expected, double largest_speed) {
  const Vec3 difference = velocity - expected;
  const double tolerance = 8 * kEpsilon * largest_speed;
  return std::abs(difference.x) <= tolerance && std::abs(difference.y) <= tolerance
      && std::abs(difference.z) <= tolerance;
}

// The number of records whose grid velocity plus own motion is no velocity of `specs` not taken by an earlier record.
// The grouped order differs from the add order, so each record is matched by its value.
std::size_t ComputeUnmatchedRecordCount(const FieldScene& scene, const std::vector<ParticleSpec>& specs) {
  constexpr double kLargestSpeed = 1.5;  // m/s. The field and the perturbation stay below it.
  std::vector<bool> is_taken(specs.size(), false);
  std::size_t unmatched_count = 0;
  for (std::size_t record_index = 0; record_index < specs.size(); ++record_index) {
    const GridAtParticle record = scene.grid_at_particles[0].data()[record_index];
    const Vec3 sum = record.grid_velocity_at_particle + record.own_motion;
    bool is_matched = false;
    for (std::size_t particle = 0; particle < specs.size() && !is_matched; ++particle) {
      is_matched = !is_taken[particle] && ComputeIsSameVelocity(sum, specs[particle].velocity, kLargestSpeed);
      is_taken[particle] = is_taken[particle] || is_matched;
    }
    unmatched_count += is_matched ? 0 : 1;
  }
  return unmatched_count;
}

TEST(GridToParticles, SameSnapshots_ParticleVelocityComesBack) {
  const std::vector<ParticleSpec> specs = BuildParticlesWithOwnVelocity();
  auto scene = BuildScene(specs, ComputeLinearField, ComputeLinearField);
  ASSERT_TRUE(scene.has_value());
  const std::expected<GridToParticlesResult, TransferFailure> result =
      ApplyGridToParticlesToScene(*scene, scene->test_grid->grid.all_blocks());
  ASSERT_TRUE(result.has_value());
  EXPECT_EQ(result->particle_count_by_reason[static_cast<std::size_t>(GridOnlyReason::kNone)], 200U);
  EXPECT_EQ(ComputeUnmatchedRecordCount(*scene, specs), 0U);
}

constexpr Vec3 kOldVelocity = {.x = 0.3, .y = -0.2, .z = 0.1};
constexpr double kGravityStep = 0.01 * -9.81;  // m/s. One step of gravity on the Z faces.

double ComputeOldVelocity(Vec3 /*face_position*/, Axis axis) {
  if (axis == Axis::kX) {
    return kOldVelocity.x;
  }
  return axis == Axis::kY ? kOldVelocity.y : kOldVelocity.z;
}

double ComputeVelocityAfterGravity(Vec3 face_position, Axis axis) {
  return ComputeOldVelocity(face_position, axis) + (axis == Axis::kZ ? kGravityStep : 0.0);
}

// The velocity change of the 300 particles from one run: the new velocity for the next step, minus the old one.
std::vector<Vec3> ComputeVelocityChanges(const FieldScene& scene, double own_motion_kept) {
  std::vector<Vec3> changes;
  changes.reserve(300);
  for (std::size_t record_index = 0; record_index < 300; ++record_index) {
    const GridAtParticle record = scene.grid_at_particles[0].data()[record_index];
    const MixResult mixed = MixParticleVelocity({
        .grid_velocity_at_particle = record.grid_velocity_at_particle,
        .own_motion = record.own_motion,
        .own_motion_kept = own_motion_kept,
        .own_motion_in_travel = 0.0,
        .grid_only_reason = record.grid_only_reason,
    });
    changes.push_back(mixed.velocity.for_next_step - kOldVelocity);
  }
  return changes;
}

// The number of particles whose velocity change along Z is not `expected_change_z` within `tolerance`, or whose change
// along X or Y is not 0.
std::size_t ComputeWrongChangeCount(const std::vector<Vec3>& changes, double expected_change_z, double tolerance) {
  std::size_t wrong_count = 0;
  for (const Vec3 change : changes) {
    const bool is_right = std::abs(change.x) <= tolerance && std::abs(change.y) <= tolerance
        && std::abs(change.z - expected_change_z) <= tolerance;
    wrong_count += is_right ? 0 : 1;
  }
  return wrong_count;
}

// Expects every particle of `scene` to gain one step of gravity for the kept share, and every particle of `control` to
// gain (1 - kept) of it. The control saved the first snapshot after the force, so it fails the same check for any kept
// share above 0.
void CheckGravityGained(const FieldScene& scene, const FieldScene& control, double kept_share) {
  const double tolerance = 1e-12 * std::abs(kGravityStep);
  EXPECT_EQ(ComputeWrongChangeCount(ComputeVelocityChanges(scene, kept_share), kGravityStep, tolerance), 0U);
  const double control_change_z = (1.0 - kept_share) * kGravityStep;
  EXPECT_EQ(ComputeWrongChangeCount(ComputeVelocityChanges(control, kept_share), control_change_z, tolerance), 0U);
}

TEST(GridToParticles, FreeFall_GainsGravityOnceForAnyKeptShare) {
  std::vector<ParticleSpec> specs = BuildCloud(300, {.x = 0.3, .y = 0.3, .z = 0.3}, {.x = 0.9, .y = 0.9, .z = 0.9});
  for (ParticleSpec& spec : specs) {
    spec.velocity = kOldVelocity;
  }
  auto scene = BuildScene(specs, ComputeOldVelocity, ComputeVelocityAfterGravity);
  auto control = BuildScene(specs, ComputeVelocityAfterGravity, ComputeVelocityAfterGravity);
  ASSERT_TRUE(scene.has_value());
  ASSERT_TRUE(control.has_value());
  ASSERT_TRUE(ApplyGridToParticlesToScene(*scene, scene->test_grid->grid.all_blocks()).has_value());
  ASSERT_TRUE(ApplyGridToParticlesToScene(*control, control->test_grid->grid.all_blocks()).has_value());
  for (const double kept_share : {0.0, 0.5, 1.0}) {
    SCOPED_TRACE(kept_share);
    CheckGravityGained(*scene, *control, kept_share);
  }
}

}  // namespace
}  // namespace fluidity::transfer
