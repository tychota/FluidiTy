#include "fluidity/transfer/particle_input_check.h"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "fluidity/base/mat3.h"
#include "fluidity/base/vec3.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/transfer/transfer_error.h"

namespace fluidity::transfer {
namespace {

constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
constexpr double kInfinity = std::numeric_limits<double>::infinity();

// A hand-made range of particles with ids 1, 2, 3, ... in index order, every value good. A test changes the arrays it
// needs and then takes the fields, which point into the arrays.
struct HandMadeRange {
  explicit HandMadeRange(std::size_t count)
      : ids(count),
        positions(count, Vec3{.x = 0.5, .y = 0.5, .z = 0.5}),
        velocities(count, Vec3{.x = 1, .y = 2, .z = 3}),
        fitted_changes(count, kIdentity),
        masses(count, 1.0),
        this_step_velocities(count, Vec3{.x = kNan, .y = kNan, .z = kNan}),
        flags(count, particles::kCarriesFittedChange) {
    for (std::size_t index = 0; index < count; ++index) {
      ids[index] = index + 1;
    }
  }

  [[nodiscard]] particles::ParticleFields ToFields() const {
    particles::ParticleFields fields;
    fields.particle_count = ids.size();
    fields.id = ids.data();
    fields.position = positions.data();
    fields.velocity.for_next_step = velocities.data();
    fields.velocity.for_this_step = this_step_velocities.data();
    fields.fitted_velocity_change = fitted_changes.data();
    fields.mass = masses.data();
    fields.flags = flags.data();
    return fields;
  }

  std::vector<std::uint64_t> ids;
  std::vector<Vec3> positions;
  std::vector<Vec3> velocities;
  std::vector<Mat3> fitted_changes;
  std::vector<double> masses;
  std::vector<Vec3> this_step_velocities;  // Not finite on purpose: the check must not read them.
  std::vector<std::uint8_t> flags;
};

constexpr TransferFailure kUntouched = {.particle_id = 99, .magnitude = 7.0};

// One bad value in the particle at `index`.
enum class BadValue : std::uint8_t {
  kNegativeMass,
  kZeroMass,
  kNegativeZeroMass,
  kNanMass,
  kInfiniteMass,
  kNonFiniteFittedChange,
  kNonFiniteVelocity,
  kNonFinitePosition,
};

// Writes the bad value for `bad_value` into the particle at `index` and returns the value the check must report.
double ApplyBadValue(HandMadeRange& range, std::size_t index, BadValue bad_value) {
  switch (bad_value) {
    case BadValue::kNegativeMass:
      range.masses[index] = -1.0;
      return -1.0;
    case BadValue::kZeroMass:
      range.masses[index] = 0.0;
      return 0.0;
    case BadValue::kNegativeZeroMass:
      range.masses[index] = -0.0;
      return -0.0;
    case BadValue::kNanMass:
      range.masses[index] = kNan;
      return kNan;
    case BadValue::kInfiniteMass:
      range.masses[index] = kInfinity;
      return kInfinity;
    case BadValue::kNonFiniteFittedChange:
      range.fitted_changes[index].yz = kInfinity;
      return kInfinity;
    case BadValue::kNonFiniteVelocity:
      range.velocities[index].y = -kInfinity;
      return -kInfinity;
    case BadValue::kNonFinitePosition:
      range.positions[index].z = kNan;
      return kNan;
  }
  return 0.0;
}

constexpr std::array<BadValue, 8> kEveryBadValue = {
    BadValue::kNegativeMass,
    BadValue::kZeroMass,
    BadValue::kNegativeZeroMass,
    BadValue::kNanMass,
    BadValue::kInfiniteMass,
    BadValue::kNonFiniteFittedChange,
    BadValue::kNonFiniteVelocity,
    BadValue::kNonFinitePosition,
};

void CheckMagnitudeIs(double actual, double expected) {
  if (std::isnan(expected)) {
    EXPECT_TRUE(std::isnan(actual));
  } else {
    EXPECT_EQ(actual, expected);
    EXPECT_EQ(std::signbit(actual), std::signbit(expected));
  }
}

// Makes a range of five good particles, spoils the one at index 2 (id 3) with `bad_value` and checks the report.
void CheckAloneBadValueIsReported(BadValue bad_value) {
  SCOPED_TRACE(static_cast<int>(bad_value));
  HandMadeRange range(5);
  const double expected_magnitude = ApplyBadValue(range, 2, bad_value);
  TransferFailure failure = kUntouched;
  EXPECT_EQ(CheckParticleInput(range.ToFields(), 0, 5, &failure), TransferError::kBadInput);
  EXPECT_EQ(failure.error, TransferError::kBadInput);
  EXPECT_EQ(failure.particle_id, 3U);
  CheckMagnitudeIs(failure.magnitude, expected_magnitude);
}

TEST(CheckParticleInput, BadValues_AreBadInputLowestIdFirst) {
  for (const BadValue bad_value : kEveryBadValue) {
    CheckAloneBadValueIsReported(bad_value);
  }
  // Two bad particles: the one with the lower id is reported, whatever the bad values are.
  HandMadeRange range(5);
  ApplyBadValue(range, 1, BadValue::kNegativeMass);
  ApplyBadValue(range, 3, BadValue::kNonFinitePosition);
  TransferFailure failure = kUntouched;
  EXPECT_EQ(CheckParticleInput(range.ToFields(), 0, 5, &failure), TransferError::kBadInput);
  EXPECT_EQ(failure.particle_id, 2U);
  EXPECT_EQ(failure.magnitude, -1.0);
}

TEST(CheckParticleInput, LowestIdWins_NotFirstInIndexOrder) {
  HandMadeRange range(3);
  range.ids = {9, 4, 5};
  range.masses[0] = -2.0;
  range.masses[1] = -3.0;
  TransferFailure failure = kUntouched;
  EXPECT_EQ(CheckParticleInput(range.ToFields(), 0, 3, &failure), TransferError::kBadInput);
  EXPECT_EQ(failure.particle_id, 4U);
  EXPECT_EQ(failure.magnitude, -3.0);
}

TEST(CheckParticleInput, SeveralBadValuesInOneParticle_ReportsInTheCheckedOrder) {
  HandMadeRange range(1);
  ApplyBadValue(range, 0, BadValue::kNegativeMass);
  ApplyBadValue(range, 0, BadValue::kNonFiniteFittedChange);
  TransferFailure failure = kUntouched;
  CheckParticleInput(range.ToFields(), 0, 1, &failure);
  EXPECT_EQ(failure.magnitude, kInfinity);
  ApplyBadValue(range, 0, BadValue::kNonFiniteVelocity);
  CheckParticleInput(range.ToFields(), 0, 1, &failure);
  EXPECT_EQ(failure.magnitude, -kInfinity);
  ApplyBadValue(range, 0, BadValue::kNonFinitePosition);
  CheckParticleInput(range.ToFields(), 0, 1, &failure);
  EXPECT_TRUE(std::isnan(failure.magnitude));
}

TEST(CheckParticleInput, VectorWithTwoBadComponents_ReportsTheFirst) {
  HandMadeRange range(1);
  range.velocities[0] = {.x = 1, .y = kInfinity, .z = kNan};
  TransferFailure failure = kUntouched;
  CheckParticleInput(range.ToFields(), 0, 1, &failure);
  EXPECT_EQ(failure.magnitude, kInfinity);
  range.fitted_changes[0] =
      {.xx = 1, .xy = 1, .xz = 1, .yx = 1, .yy = 1, .yz = 1, .zx = 1, .zy = -kInfinity, .zz = kNan};
  range.velocities[0] = {.x = 1, .y = 1, .z = 1};
  CheckParticleInput(range.ToFields(), 0, 1, &failure);
  EXPECT_EQ(failure.magnitude, -kInfinity);
}

TEST(CheckParticleInput, GoodRange_LeavesTheFailureUntouched) {
  HandMadeRange range(4);
  range.masses[1] = 1e-300;
  range.masses[2] = 3.5;
  TransferFailure failure = kUntouched;
  EXPECT_EQ(CheckParticleInput(range.ToFields(), 0, 4, &failure), TransferError::kNone);
  EXPECT_EQ(failure.error, TransferError::kNone);
  EXPECT_EQ(failure.particle_id, 99U);
  EXPECT_EQ(failure.magnitude, 7.0);
}

TEST(CheckParticleInput, FittedChangeNotCarried_IsNotRead) {
  HandMadeRange range(2);
  range.fitted_changes[1].xx = kNan;
  range.flags[1] = 0;
  TransferFailure failure = kUntouched;
  EXPECT_EQ(CheckParticleInput(range.ToFields(), 0, 2, &failure), TransferError::kNone);
}

TEST(CheckParticleInput, BadParticleOutsideTheRange_IsNotChecked) {
  HandMadeRange range(5);
  ApplyBadValue(range, 0, BadValue::kNegativeMass);
  ApplyBadValue(range, 4, BadValue::kNonFinitePosition);
  TransferFailure failure = kUntouched;
  EXPECT_EQ(CheckParticleInput(range.ToFields(), 1, 4, &failure), TransferError::kNone);
  EXPECT_EQ(CheckParticleInput(range.ToFields(), 1, 5, &failure), TransferError::kBadInput);
  EXPECT_EQ(failure.particle_id, 5U);
}

TEST(CheckParticleInput, EmptyRange_ReturnsNone) {
  const HandMadeRange range(3);
  TransferFailure failure = kUntouched;
  EXPECT_EQ(CheckParticleInput(range.ToFields(), 2, 2, &failure), TransferError::kNone);
}

}  // namespace
}  // namespace fluidity::transfer
