#include "fluidity/transfer/mix_particle_velocity.h"

#include <gtest/gtest.h>

#include <array>

#include "fluidity/base/vec3.h"
#include "fluidity/transfer/grid_at_particle.h"

namespace fluidity::transfer {
namespace {

void CheckVelocityIs(const Vec3& actual, const Vec3& expected) {
  EXPECT_EQ(actual.x, expected.x);
  EXPECT_EQ(actual.y, expected.y);
  EXPECT_EQ(actual.z, expected.z);
}

constexpr MixResult kHandExample = MixParticleVelocity({
    .grid_velocity_at_particle = {.x = 1, .y = 0, .z = 0},
    .own_motion = {.x = 0.5, .y = 0, .z = 0},
    .own_motion_kept = 0.5,
    .own_motion_in_travel = 0.25,
    .grid_only_reason = GridOnlyReason::kNone,
});
static_assert(kHandExample.velocity.for_next_step.x == 1.25);
static_assert(kHandExample.velocity.for_this_step.x == 1.125);
static_assert(!kHandExample.used_grid_only);

TEST(MixParticleVelocity, Example_MatchesHandNumbers) {
  const MixResult result = MixParticleVelocity({
      .grid_velocity_at_particle = {.x = 1, .y = 0, .z = 0},
      .own_motion = {.x = 0.2, .y = 0, .z = 0},
      .own_motion_kept = 0.5,
      .own_motion_in_travel = 0.25,
      .grid_only_reason = GridOnlyReason::kNone,
  });
  CheckVelocityIs(result.velocity.for_next_step, {.x = 1.1, .y = 0, .z = 0});
  CheckVelocityIs(result.velocity.for_this_step, {.x = 1.05, .y = 0, .z = 0});
  EXPECT_FALSE(result.used_grid_only);
}

TEST(MixParticleVelocity, Reason_GivesGridVelocityWithFlag) {
  const std::array<GridOnlyReason, 5> reasons = {
      GridOnlyReason::kNewParticle,
      GridOnlyReason::kTooFewParticlesNearby,
      GridOnlyReason::kFilledWithoutFitBeforeForces,
      GridOnlyReason::kFilledWithoutFitAfterPressure,
      GridOnlyReason::kSpreadNotInvertible,
  };
  for (const GridOnlyReason reason : reasons) {
    const MixResult result = MixParticleVelocity({
        .grid_velocity_at_particle = {.x = 1, .y = 2, .z = 3},
        .own_motion = {.x = 4, .y = 5, .z = 6},
        .own_motion_kept = 1,
        .own_motion_in_travel = 1,
        .grid_only_reason = reason,
    });
    CheckVelocityIs(result.velocity.for_next_step, {.x = 1, .y = 2, .z = 3});
    CheckVelocityIs(result.velocity.for_this_step, {.x = 1, .y = 2, .z = 3});
    EXPECT_TRUE(result.used_grid_only);
  }
}

TEST(MixParticleVelocity, TravelShareIndependentOfKept) {
  const MixResult result = MixParticleVelocity({
      .grid_velocity_at_particle = {.x = 1, .y = 2, .z = 3},
      .own_motion = {.x = 4, .y = 5, .z = 6},
      .own_motion_kept = 0,
      .own_motion_in_travel = 1,
      .grid_only_reason = GridOnlyReason::kNone,
  });
  CheckVelocityIs(result.velocity.for_this_step, {.x = 5, .y = 7, .z = 9});
  CheckVelocityIs(result.velocity.for_next_step, {.x = 1, .y = 2, .z = 3});
  EXPECT_FALSE(result.used_grid_only);
}

}  // namespace
}  // namespace fluidity::transfer
