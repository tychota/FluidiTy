#include "fluidity/viscosity/viscosity_passes.h"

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
#include <random>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/viscosity/deformation_rate.h"
#include "fluidity/viscosity/rate_points.h"
#include "fluidity/viscosity/testing/rate_point_fixture.h"
#include "fluidity/viscosity/testing/viscosity_scenes.h"
#include "fluidity/viscosity/viscosity_buffers.h"
#include "fluidity/viscosity/viscosity_error.h"
#include "fluidity/viscosity/viscosity_pass_steps.h"
#include "fluidity/viscosity/viscosity_status_record.h"

namespace fluidity::viscosity {
namespace {

// NOLINTBEGIN(readability-function-cognitive-complexity): a test expands one branch for each EXPECT_ macro.

using testing::BuildRatePointFixture;
using testing::RatePointFixture;

constexpr double kShear = 2.0;  // 1/s, the shear of the channel's profile u_x = kShear z.

// A generator of a reproducible sequence, from `seed`.
std::mt19937_64 BuildGenerator(std::uint64_t seed) {
  return std::mt19937_64(seed);
}

// The number of face places of the grid of `fixture`.
std::size_t ComputeFacePlaceCount(const RatePointFixture& fixture) {
  return std::size_t{fixture.staggered_grid().counts().cell_blocks} * grid::kFacePlacesPerBlock;
}

// A face array bound to the grid of `fixture`, every place `fill`.
std::optional<pressure::HeldFaceValues<double>> BuildFaceArray(const RatePointFixture& fixture, double fill) {
  return pressure::BuildHeldFaceValues<double>(fixture.staggered_grid(), fill);
}

// Writes into `velocity` the component along each face's axis of the field `field`, at every face piece place.
template <typename Field>
void ApplyField(const RatePointFixture& fixture, Field field, grid::FaceValues<double>& velocity) {
  const grid::GridTables tables = fixture.staggered_grid().tables(RunOn::kCpu);
  for (std::size_t place = 0; place < ComputeFacePlaceCount(fixture); ++place) {
    if (tables.face_piece_kinds[place] == grid::FacePieceKind::kNotAPiece) {
      continue;
    }
    const grid::FacePlaceIndex face{.value = static_cast<std::uint32_t>(place)};
    const Vec3 value = field(grid::ComputeFacePosition(tables, face));
    const Axis axis = grid::ToAxis(face);
    double component = value.z;
    if (axis == Axis::kX) {
      component = value.x;
    } else if (axis == Axis::kY) {
      component = value.y;
    }
    velocity.data()[place] = component;
  }
}

// The channel of `layout`: 1 Pa s everywhere, u_x = kShear z given at the closed x ends, and the plate at z 1 moving at
// kShear m/s. The liquid fills [0, 1] in z and the whole footprint of the grid.
std::unique_ptr<RatePointFixture> BuildChannel(testing::SceneLayout layout, int cells_across_height = 8) {
  return BuildRatePointFixture(
      testing::ShearChannelSettings{
          .layout = layout,
          .n = cells_across_height,
          .top_speed = kShear,
          .profile = [](double height) {
            return kShear * height;
          },
      }
  );
}

// The liquid volume of the channel of `cells_across_height` cells n: 2/n x 2/n x 1 m3 for one size, 4/n x 4/n x 1 for
// two.
double ComputeChannelVolume(testing::SceneLayout layout, int cells_across_height) {
  const auto cell_count = static_cast<double>(cells_across_height);
  const double footprint = layout == testing::SceneLayout::kSameSize ? 2.0 / cell_count : 4.0 / cell_count;
  return footprint * footprint;
}

void CheckLinearShearPower(testing::SceneLayout layout) {
  constexpr int kCellsAcrossHeight = 8;
  const std::unique_ptr<RatePointFixture> fixture = BuildChannel(layout, kCellsAcrossHeight);
  ASSERT_NE(fixture, nullptr);
  ASSERT_TRUE(testing::ApplyRatePointsAndWorkArrays(*fixture).has_value());
  std::optional<pressure::HeldFaceValues<double>> velocity = BuildFaceArray(*fixture, 0.0);
  ASSERT_TRUE(velocity.has_value());
  ApplyField(
      *fixture,
      [](Vec3 position) {
        return Vec3{.x = kShear * position.z, .y = 0.0, .z = 0.0};
      },
      velocity->values
  );
  const std::expected<double, ViscosityFailure> power =
      ComputePowerLostToViscosity(fixture->buffers(), velocity->values);
  ASSERT_TRUE(power.has_value());
  // 1 Pa s x shear^2 x volume.
  const double expected_power = kShear * kShear * ComputeChannelVolume(layout, kCellsAcrossHeight);
  EXPECT_NEAR(*power, expected_power, 1e-10 * expected_power);
}

TEST(ComputePowerLostToViscosity, LinearShearInAChannelOfOneSize_IsViscosityShearSquaredVolume) {
  CheckLinearShearPower(testing::SceneLayout::kSameSize);
}

TEST(ComputePowerLostToViscosity, LinearShearInAChannelWithASizeChange_IsViscosityShearSquaredVolume) {
  CheckLinearShearPower(testing::SceneLayout::kSizeChange);
}

// The power of a rigid motion of a block of liquid in air: 0 up to round-off of the rates (1e-12 1/s or less).
void CheckRigidMotionLosesNoPower(testing::SceneLayout layout, bool is_rotation) {
  const std::unique_ptr<RatePointFixture> fixture =
      BuildRatePointFixture(testing::LiquidBlockInAirSettings{.layout = layout, .n = 8, .solids = {}});
  ASSERT_NE(fixture, nullptr);
  ASSERT_TRUE(testing::ApplyRatePointsAndWorkArrays(*fixture).has_value());
  std::optional<pressure::HeldFaceValues<double>> velocity = BuildFaceArray(*fixture, 0.0);
  ASSERT_TRUE(velocity.has_value());
  if (is_rotation) {
    // A turn of 2 rad/s about the axis through (0.5, 0.5, 0.5) along (1, 2, 2) / 3.
    ApplyField(
        *fixture,
        [](Vec3 position) {
          const Vec3 omega = {.x = 2.0 / 3.0, .y = 4.0 / 3.0, .z = 4.0 / 3.0};
          const Vec3 arm = {.x = position.x - 0.5, .y = position.y - 0.5, .z = position.z - 0.5};
          return Vec3{
              .x = (omega.y * arm.z) - (omega.z * arm.y),
              .y = (omega.z * arm.x) - (omega.x * arm.z),
              .z = (omega.x * arm.y) - (omega.y * arm.x),
          };
        },
        velocity->values
    );
  } else {
    ApplyField(
        *fixture,
        [](Vec3) {
          return Vec3{.x = 0.3, .y = -0.2, .z = 0.1};
        },
        velocity->values
    );
  }
  const std::expected<double, ViscosityFailure> power =
      ComputePowerLostToViscosity(fixture->buffers(), velocity->values);
  ASSERT_TRUE(power.has_value());
  // A wrong rate would be 10 1/s or more over the liquid's 0.125 m3 at 1 Pa s: tens of W. Measured round-off is about
  // 1e-32 W for both motions; the bound 1e-24 W stands for an RMS rate error of about 1e-12 1/s over that volume.
  EXPECT_GE(*power, 0.0);
  EXPECT_LT(*power, 1e-24);
}

TEST(ComputePowerLostToViscosity, RigidTranslationOfALiquidBlock_IsZero) {
  CheckRigidMotionLosesNoPower(testing::SceneLayout::kSameSize, false);
}

TEST(ComputePowerLostToViscosity, RigidRotationOfALiquidBlockAcrossASizeChange_IsZero) {
  CheckRigidMotionLosesNoPower(testing::SceneLayout::kSizeChange, true);
}

TEST(ComputePowerLostToViscosity, PartialsPerBlockThenTree_NotOneSumInPlaceOrder) {
  // Three rate points by hand in the two blocks of the channel's grid: weight 1 kg m2/s, step duration 1 s, stored
  // coefficient 1 on one face, no part from solids. Point 0 (block 0) reads a face at 1e8 m/s, its power is 1e16 W;
  // points 1 and 2 (block 1) read a face at 1 m/s, 1 W each. The block partials are 1e16 and 2, and 1e16 + 2 is a
  // double. A running sum over the points in place order gives 1e16 + 1 = 1e16 (ties to even), then 1e16 again.
  const std::unique_ptr<RatePointFixture> fixture = BuildChannel(testing::SceneLayout::kSameSize);
  ASSERT_NE(fixture, nullptr);
  ASSERT_TRUE(testing::ApplyRatePointsAndWorkArrays(*fixture).has_value());
  ViscosityBuffers& buffers = fixture->buffers();
  ViscosityArrays& arrays = buffers.arrays();
  const DeformationRatePoint point = {
      .kind = RatePointKind::kStretch,
      .first_axis = Axis::kX,
      .second_axis = Axis::kX,
      .cell = grid::ToCellId(grid::SizeLevel{0}, {.x = 0, .y = 0, .z = 0}),
      .first_coefficient = 0,
      .coefficient_count = 1,
      .point_weight = 1.0,
      .rate_from_solids = 0.0,
  };
  for (std::int32_t index = 0; index < 3; ++index) {
    arrays.points.data()[index] = point;
    arrays.points.data()[index].first_coefficient = index;
    arrays.coefficients.data()[index] = {.face_piece_index = {.value = index == 0 ? 0U : 1U}, .coefficient = 1.0};
  }
  arrays.first_point_of_block.data()[0] = 0;
  arrays.first_point_of_block.data()[1] = 1;
  arrays.first_point_of_block.data()[2] = 3;
  buffers.set_rate_point_counts(3, 3);
  buffers.set_rate_point_step_duration(1.0);
  std::optional<pressure::HeldFaceValues<double>> velocity = BuildFaceArray(*fixture, 0.0);
  ASSERT_TRUE(velocity.has_value());
  velocity->values.data()[0] = 1.0e8;
  velocity->values.data()[1] = 1.0;
  const std::expected<double, ViscosityFailure> power = ComputePowerLostToViscosity(buffers, velocity->values);
  ASSERT_TRUE(power.has_value());
  EXPECT_EQ(*power, 10000000000000002.0);
  // The partials stay in the buffers: 1e16 for block 0, 2 for block 1.
  EXPECT_EQ(arrays.power_partials.data()[0], 1.0e16);
  EXPECT_EQ(arrays.power_partials.data()[1], 2.0);
}

TEST(ComputePowerLostToViscosity, FourBlockPartialsAddedByTheTree_NotByARunningSum) {
  // The channel at n 16 has 4 cell blocks. One rate point in each, weight 1 kg m2/s, step duration 1 s, stored
  // coefficient 1 on one face: the powers are 1e16, 0, 1 and 1 W. The tree adds (1e16 + 0) + (1 + 1) = 1e16 + 2, which
  // is a double. A running sum over the blocks gives ((1e16 + 0) + 1) + 1 = 1e16 (ties to even, twice).
  const std::unique_ptr<RatePointFixture> fixture = BuildChannel(testing::SceneLayout::kSameSize, 16);
  ASSERT_NE(fixture, nullptr);
  ASSERT_TRUE(testing::ApplyRatePointsAndWorkArrays(*fixture).has_value());
  ViscosityBuffers& buffers = fixture->buffers();
  ViscosityArrays& arrays = buffers.arrays();
  ASSERT_EQ(buffers.arrays().cell_viscosity.block_count(), 4U);
  const std::array<std::uint32_t, 4> face_of_block = {0, 2, 1, 1};
  for (std::int32_t block = 0; block < 4; ++block) {
    arrays.points.data()[block] = {
        .kind = RatePointKind::kStretch,
        .first_axis = Axis::kX,
        .second_axis = Axis::kX,
        .cell = grid::ToCellId(grid::SizeLevel{0}, {.x = 0, .y = 0, .z = 4 * block}),
        .first_coefficient = block,
        .coefficient_count = 1,
        .point_weight = 1.0,
        .rate_from_solids = 0.0,
    };
    arrays.coefficients.data()[block] = {
        .face_piece_index = {.value = face_of_block[static_cast<std::size_t>(block)]},
        .coefficient = 1.0,
    };
    arrays.first_point_of_block.data()[block] = static_cast<std::uint32_t>(block);
  }
  arrays.first_point_of_block.data()[4] = 4;
  buffers.set_rate_point_counts(4, 4);
  buffers.set_rate_point_step_duration(1.0);
  std::optional<pressure::HeldFaceValues<double>> velocity = BuildFaceArray(*fixture, 0.0);
  ASSERT_TRUE(velocity.has_value());
  velocity->values.data()[0] = 1.0e8;
  velocity->values.data()[1] = 1.0;
  const std::expected<double, ViscosityFailure> power = ComputePowerLostToViscosity(buffers, velocity->values);
  ASSERT_TRUE(power.has_value());
  EXPECT_EQ(*power, 10000000000000002.0);
}

TEST(FindBlockOfPoint, EmptyAndNonEmptyBlocks_FindsTheLastBlockWhoseFirstPointIsAtOrBelow) {
  // The header's example, 4 blocks: blocks 0 and 2 hold no point, block 1 holds points 0 to 2, block 3 holds 3 and 4.
  const std::array<std::uint32_t, 5> first_point_of_block = {0, 0, 3, 3, 5};
  const std::array<std::uint32_t, 5> expected_block = {1, 1, 1, 3, 3};
  for (std::uint32_t point = 0; point < 5; ++point) {
    EXPECT_EQ(FindBlockOfPoint(first_point_of_block.data(), 4, point), expected_block[point]) << "point " << point;
  }
}

TEST(ComputePowerLostToViscosity, PartialOfABlockWithNoPoint_IsZero) {
  // The same three points in block 1 only: block 0 holds none, and the total is the one partial.
  const std::unique_ptr<RatePointFixture> fixture = BuildChannel(testing::SceneLayout::kSameSize);
  ASSERT_NE(fixture, nullptr);
  ASSERT_TRUE(testing::ApplyRatePointsAndWorkArrays(*fixture).has_value());
  ViscosityBuffers& buffers = fixture->buffers();
  ViscosityArrays& arrays = buffers.arrays();
  for (std::int32_t index = 0; index < 2; ++index) {
    arrays.points.data()[index] = {
        .kind = RatePointKind::kStretch,
        .first_axis = Axis::kX,
        .second_axis = Axis::kX,
        .cell = grid::ToCellId(grid::SizeLevel{0}, {.x = 0, .y = 0, .z = 4}),
        .first_coefficient = index,
        .coefficient_count = 1,
        .point_weight = 0.5,
        .rate_from_solids = 0.0,
    };
    arrays.coefficients.data()[index] = {.face_piece_index = {.value = 1}, .coefficient = 2.0};
  }
  arrays.first_point_of_block.data()[0] = 0;
  arrays.first_point_of_block.data()[1] = 0;
  arrays.first_point_of_block.data()[2] = 2;
  buffers.set_rate_point_counts(2, 2);
  buffers.set_rate_point_step_duration(0.5);
  std::optional<pressure::HeldFaceValues<double>> velocity = BuildFaceArray(*fixture, 0.0);
  ASSERT_TRUE(velocity.has_value());
  velocity->values.data()[1] = 3.0;
  // Scaled rate 2 x 3 = 6 and scale sqrt(0.5 x 0.5) = 0.5, so the plain rate is 12 1/s and each point loses
  // 0.5 x 12^2 = 72 W: 144 W in all.
  const std::expected<double, ViscosityFailure> power = ComputePowerLostToViscosity(buffers, velocity->values);
  ASSERT_TRUE(power.has_value());
  EXPECT_EQ(*power, 144.0);
}

TEST(ComputePowerLostToViscosity, PartOfTheRateFromSolids_IsAddedBeforeTheSquare) {
  // One point of weight 8 kg m2/s, stored coefficient 2 on a face of 3 m/s, step duration 0.5 s, rate_from_solids 1
  // 1/s: scale 2, scaled rate 6, plain rate 3 + 1 = 4, power 8 x 16 = 128 W.
  const std::unique_ptr<RatePointFixture> fixture = BuildChannel(testing::SceneLayout::kSameSize);
  ASSERT_NE(fixture, nullptr);
  ASSERT_TRUE(testing::ApplyRatePointsAndWorkArrays(*fixture).has_value());
  ViscosityBuffers& buffers = fixture->buffers();
  ViscosityArrays& arrays = buffers.arrays();
  arrays.points.data()[0] = {
      .kind = RatePointKind::kStretch,
      .first_axis = Axis::kX,
      .second_axis = Axis::kX,
      .cell = grid::ToCellId(grid::SizeLevel{0}, {.x = 0, .y = 0, .z = 0}),
      .first_coefficient = 0,
      .coefficient_count = 1,
      .point_weight = 8.0,
      .rate_from_solids = 1.0,
  };
  arrays.coefficients.data()[0] = {.face_piece_index = {.value = 1}, .coefficient = 2.0};
  arrays.first_point_of_block.data()[0] = 0;
  arrays.first_point_of_block.data()[1] = 1;
  arrays.first_point_of_block.data()[2] = 1;
  buffers.set_rate_point_counts(1, 1);
  buffers.set_rate_point_step_duration(0.5);
  std::optional<pressure::HeldFaceValues<double>> velocity = BuildFaceArray(*fixture, 0.0);
  ASSERT_TRUE(velocity.has_value());
  velocity->values.data()[1] = 3.0;
  const std::expected<double, ViscosityFailure> power = ComputePowerLostToViscosity(buffers, velocity->values);
  ASSERT_TRUE(power.has_value());
  EXPECT_EQ(*power, 128.0);
}

// The expected momentum of every face from the snapshot's plain numbers: face inertia x velocity + step duration x the
// sum over the face's uses of weight x plain coefficient x plain rate, and 0 at a given face.
std::vector<double> ComputeExpectedMomentum(
    const RatePointFixture& fixture,
    const RatePointsSnapshot& snapshot,
    const grid::FaceValues<double>& velocity
) {
  std::vector<double> plain_rate(snapshot.points.size(), 0.0);
  for (std::size_t point = 0; point < snapshot.points.size(); ++point) {
    for (std::int32_t entry = 0; entry < snapshot.points[point].coefficient_count; ++entry) {
      const FaceCoefficient& coefficient = snapshot.coefficients[snapshot.points[point].first_coefficient + entry];
      plain_rate[point] += coefficient.coefficient * velocity.data()[coefficient.face_piece_index.value];
    }
  }
  const double step_duration = fixture.scene->step_duration;
  std::vector<double> momentum(ComputeFacePlaceCount(fixture), 0.0);
  for (std::size_t face = 0; face < momentum.size(); ++face) {
    const double inertia = fixture.buffers().arrays().face_inertia.data()[face];
    if (inertia == 0.0) {
      continue;
    }
    double drag = 0.0;
    for (std::uint32_t use = snapshot.first_use_of_face[face]; use < snapshot.first_use_of_face[face + 1]; ++use) {
      const RatePointUse& point_use = snapshot.point_uses[use];
      drag += snapshot.points[point_use.point_index].point_weight * point_use.coefficient
          * plain_rate[point_use.point_index];
    }
    momentum[face] = (inertia * velocity.data()[face]) + (step_duration * drag);
  }
  return momentum;
}

TEST(ComputeMomentumFromVelocity, RandomVelocityOfAChannelWithASizeChange_IsMassPlusDtEtWE) {
  const std::unique_ptr<RatePointFixture> fixture = BuildChannel(testing::SceneLayout::kSizeChange);
  ASSERT_NE(fixture, nullptr);
  ASSERT_TRUE(testing::ApplyRatePointsAndWorkArrays(*fixture).has_value());
  std::optional<pressure::HeldFaceValues<double>> velocity = BuildFaceArray(*fixture, 0.0);
  std::optional<pressure::HeldFaceValues<double>> momentum = BuildFaceArray(*fixture, -1.0);
  ASSERT_TRUE(velocity.has_value() && momentum.has_value());
  std::mt19937_64 random = BuildGenerator(18);
  std::uniform_real_distribution<double> uniform(-1.0, 1.0);
  for (std::size_t place = 0; place < ComputeFacePlaceCount(*fixture); ++place) {
    velocity->values.data()[place] = uniform(random);
  }
  const std::expected<void, ViscosityFailure> applied = ComputeMomentumFromVelocity(
      fixture->buffers(),
      velocity->values,
      nullptr,
      nullptr,
      momentum->values,
      nullptr,
      nullptr
  );
  ASSERT_TRUE(applied.has_value());
  const RatePointsSnapshot snapshot = ReadRatePoints(fixture->buffers());
  const std::vector<double> expected = ComputeExpectedMomentum(*fixture, snapshot, velocity->values);
  double largest = 0.0;
  for (const double value : expected) {
    largest = std::max(largest, std::abs(value));
  }
  ASSERT_GT(largest, 0.0);
  std::size_t given_count = 0;
  std::size_t drag_count = 0;
  for (std::size_t face = 0; face < expected.size(); ++face) {
    EXPECT_NEAR(momentum->values.data()[face], expected[face], 1e-12 * largest) << "face " << face;
    given_count += fixture->buffers().arrays().face_inertia.data()[face] == 0.0 ? 1 : 0;
    drag_count += snapshot.first_use_of_face[face + 1] > snapshot.first_use_of_face[face] ? 1 : 0;
    if (fixture->buffers().arrays().face_inertia.data()[face] == 0.0) {
      EXPECT_EQ(momentum->values.data()[face], 0.0) << "face " << face;
    }
  }
  EXPECT_GT(given_count, 0U);
  EXPECT_GT(drag_count, 0U);
}

TEST(ComputeMomentumFromVelocity, FaceOfInertiaZeroThatHasUses_IsGivenAndHoldsZero) {
  // The builder stores 0 on a given face, so no use of a given face is nonzero; the operator still gives a face of
  // inertia 0 momentum 0 whatever its list holds. Set the inertia of the first face that has a nonzero use to 0.
  const std::unique_ptr<RatePointFixture> fixture = BuildChannel(testing::SceneLayout::kSameSize);
  ASSERT_NE(fixture, nullptr);
  ASSERT_TRUE(testing::ApplyRatePointsAndWorkArrays(*fixture).has_value());
  ViscosityArrays& arrays = fixture->buffers().arrays();
  const RatePointsSnapshot snapshot = ReadRatePoints(fixture->buffers());
  std::size_t face_with_use = ComputeFacePlaceCount(*fixture);
  for (std::size_t face = 0; face < ComputeFacePlaceCount(*fixture) && face_with_use == ComputeFacePlaceCount(*fixture);
       ++face) {
    for (std::uint32_t use = snapshot.first_use_of_face[face]; use < snapshot.first_use_of_face[face + 1]; ++use) {
      if (snapshot.point_uses[use].coefficient != 0.0 && arrays.face_inertia.data()[face] > 0.0) {
        face_with_use = face;
      }
    }
  }
  ASSERT_LT(face_with_use, ComputeFacePlaceCount(*fixture));
  std::optional<pressure::HeldFaceValues<double>> velocity = BuildFaceArray(*fixture, 1.0);
  std::optional<pressure::HeldFaceValues<double>> momentum = BuildFaceArray(*fixture, -1.0);
  ASSERT_TRUE(velocity.has_value() && momentum.has_value());
  ASSERT_TRUE(ComputeMomentumFromVelocity(
                  fixture->buffers(),
                  velocity->values,
                  nullptr,
                  nullptr,
                  momentum->values,
                  nullptr,
                  nullptr
  )
                  .has_value());
  EXPECT_NE(momentum->values.data()[face_with_use], 0.0);
  arrays.face_inertia.data()[face_with_use] = 0.0;
  ASSERT_TRUE(ComputeMomentumFromVelocity(
                  fixture->buffers(),
                  velocity->values,
                  nullptr,
                  nullptr,
                  momentum->values,
                  nullptr,
                  nullptr
  )
                  .has_value());
  EXPECT_EQ(momentum->values.data()[face_with_use], 0.0);
}

TEST(ComputeMomentumFromVelocity, TwiceOnTheSameVelocity_GivesTheSameBits) {
  const std::unique_ptr<RatePointFixture> fixture = BuildChannel(testing::SceneLayout::kSameSize);
  ASSERT_NE(fixture, nullptr);
  ASSERT_TRUE(testing::ApplyRatePointsAndWorkArrays(*fixture).has_value());
  std::optional<pressure::HeldFaceValues<double>> velocity = BuildFaceArray(*fixture, 0.0);
  std::optional<pressure::HeldFaceValues<double>> first = BuildFaceArray(*fixture, 0.0);
  std::optional<pressure::HeldFaceValues<double>> second = BuildFaceArray(*fixture, 0.0);
  ASSERT_TRUE(velocity.has_value() && first.has_value() && second.has_value());
  std::mt19937_64 random = BuildGenerator(19);
  std::uniform_real_distribution<double> uniform(-1.0, 1.0);
  for (std::size_t place = 0; place < ComputeFacePlaceCount(*fixture); ++place) {
    velocity->values.data()[place] = uniform(random);
  }
  ASSERT_TRUE(ComputeMomentumFromVelocity(
                  fixture->buffers(),
                  velocity->values,
                  nullptr,
                  nullptr,
                  first->values,
                  nullptr,
                  nullptr
  )
                  .has_value());
  ASSERT_TRUE(ComputeMomentumFromVelocity(
                  fixture->buffers(),
                  velocity->values,
                  nullptr,
                  nullptr,
                  second->values,
                  nullptr,
                  nullptr
  )
                  .has_value());
  for (std::size_t place = 0; place < ComputeFacePlaceCount(*fixture); ++place) {
    EXPECT_EQ(first->values.data()[place], second->values.data()[place]) << "face " << place;
  }
}

TEST(ComputeScaledPointRates, OneFaceVelocity_IsTheStoredCoefficientTimesIt) {
  // Every face at 0 but one: each point that reads that face has scaled rate stored coefficient x velocity, the others
  // 0.
  const std::unique_ptr<RatePointFixture> fixture = BuildChannel(testing::SceneLayout::kSameSize);
  ASSERT_NE(fixture, nullptr);
  ASSERT_TRUE(testing::ApplyRatePointsAndWorkArrays(*fixture).has_value());
  const ViscosityArrays& arrays = fixture->buffers().arrays();
  const FaceCoefficient& first_entry = arrays.coefficients.data()[arrays.points.data()[0].first_coefficient];
  const std::uint32_t face = first_entry.face_piece_index.value;
  std::optional<pressure::HeldFaceValues<double>> velocity = BuildFaceArray(*fixture, 0.0);
  ASSERT_TRUE(velocity.has_value());
  velocity->values.data()[face] = 4.0;
  ASSERT_TRUE(ComputeScaledPointRates(fixture->buffers(), velocity->values, nullptr, nullptr).has_value());
  std::size_t reading_count = 0;
  for (std::int32_t point = 0; point < fixture->buffers().rate_point_count(); ++point) {
    double expected_rate = 0.0;
    for (std::int32_t entry = 0; entry < arrays.points.data()[point].coefficient_count; ++entry) {
      const FaceCoefficient& stored = arrays.coefficients.data()[arrays.points.data()[point].first_coefficient + entry];
      if (stored.face_piece_index.value == face) {
        expected_rate += 4.0 * stored.coefficient;
        ++reading_count;
      }
    }
    EXPECT_EQ(arrays.point_rate.data()[point], expected_rate) << "point " << point;
  }
  EXPECT_GT(reading_count, 0U);
}

TEST(ComputeScaledPointRates, NotFiniteFaceVelocity_IsNotFiniteAtTheFirstPointThatReadsIt) {
  // The face of the last point's first coefficient is read by the points listed for it, the first of which fails. The
  // failure names that point's cell place, which lies in block 0 or 1 of the channel's two blocks.
  const std::unique_ptr<RatePointFixture> fixture = BuildChannel(testing::SceneLayout::kSameSize);
  ASSERT_NE(fixture, nullptr);
  ASSERT_TRUE(testing::ApplyRatePointsAndWorkArrays(*fixture).has_value());
  const ViscosityArrays& arrays = fixture->buffers().arrays();
  const std::int32_t last_point = fixture->buffers().rate_point_count() - 1;
  const std::uint32_t face =
      arrays.coefficients.data()[arrays.points.data()[last_point].first_coefficient].face_piece_index.value;
  std::optional<pressure::HeldFaceValues<double>> velocity = BuildFaceArray(*fixture, 0.0);
  ASSERT_TRUE(velocity.has_value());
  velocity->values.data()[face] = std::numeric_limits<double>::quiet_NaN();
  std::int32_t first_reader = -1;
  for (std::int32_t point = 0; point <= last_point && first_reader < 0; ++point) {
    for (std::int32_t entry = 0; entry < arrays.points.data()[point].coefficient_count; ++entry) {
      if (arrays.coefficients.data()[arrays.points.data()[point].first_coefficient + entry].face_piece_index.value
          == face) {
        first_reader = point;
        break;
      }
    }
  }
  ASSERT_GE(first_reader, 0);
  const std::expected<void, ViscosityFailure> applied =
      ComputeScaledPointRates(fixture->buffers(), velocity->values, nullptr, nullptr);
  ASSERT_FALSE(applied.has_value());
  EXPECT_EQ(applied.error().error, ViscosityError::kNotFinite);
  const grid::GridTables tables = fixture->staggered_grid().tables(RunOn::kCpu);
  EXPECT_EQ(
      applied.error().cell_index.value,
      grid::FindCellPlace(tables, arrays.points.data()[first_reader].cell).value
  );
  // The power lost meets the same value and gives no total.
  const std::expected<double, ViscosityFailure> power =
      ComputePowerLostToViscosity(fixture->buffers(), velocity->values);
  ASSERT_FALSE(power.has_value());
  EXPECT_EQ(power.error().error, ViscosityError::kNotFinite);
}

TEST(ComputeMomentumFromVelocity, NotFiniteFaceInertia_IsNotFiniteAtTheFace) {
  const std::unique_ptr<RatePointFixture> fixture = BuildChannel(testing::SceneLayout::kSameSize);
  ASSERT_NE(fixture, nullptr);
  ASSERT_TRUE(testing::ApplyRatePointsAndWorkArrays(*fixture).has_value());
  ViscosityArrays& arrays = fixture->buffers().arrays();
  std::uint32_t solved_face = 0;
  while (arrays.face_inertia.data()[solved_face] == 0.0) {
    ++solved_face;
  }
  arrays.face_inertia.data()[solved_face] = std::numeric_limits<double>::infinity();
  std::optional<pressure::HeldFaceValues<double>> velocity = BuildFaceArray(*fixture, 1.0);
  std::optional<pressure::HeldFaceValues<double>> momentum = BuildFaceArray(*fixture, 0.0);
  ASSERT_TRUE(velocity.has_value() && momentum.has_value());
  const std::expected<void, ViscosityFailure> applied = ComputeMomentumFromVelocity(
      fixture->buffers(),
      velocity->values,
      nullptr,
      nullptr,
      momentum->values,
      nullptr,
      nullptr
  );
  ASSERT_FALSE(applied.has_value());
  EXPECT_EQ(applied.error().error, ViscosityError::kNotFinite);
  EXPECT_EQ(applied.error().face_piece_index.value, solved_face);
}

TEST(ViscosityPasses, MaterialFaceOrFreeSolidArrayWhileTheRatePointsHoldNone_IsBadInput) {
  const std::unique_ptr<RatePointFixture> fixture = BuildChannel(testing::SceneLayout::kSameSize);
  ASSERT_NE(fixture, nullptr);
  ASSERT_TRUE(testing::ApplyRatePointsAndWorkArrays(*fixture).has_value());
  ViscosityBuffers& buffers = fixture->buffers();
  std::expected<Buffer<double>, BufferError> array = BuildBuffer<double>(RunOn::kCpu, 6);
  ASSERT_TRUE(array.has_value());
  std::optional<pressure::HeldFaceValues<double>> velocity = BuildFaceArray(*fixture, 0.0);
  std::optional<pressure::HeldFaceValues<double>> momentum = BuildFaceArray(*fixture, 0.0);
  ASSERT_TRUE(velocity.has_value() && momentum.has_value());
  Buffer<double>& given = *array;

  // Each of the two inputs of the point pass, alone.
  EXPECT_EQ(
      ComputeScaledPointRates(buffers, velocity->values, &given, nullptr).error().error,
      ViscosityError::kBadInput
  );
  EXPECT_EQ(
      ComputeScaledPointRates(buffers, velocity->values, nullptr, &given).error().error,
      ViscosityError::kBadInput
  );
  // Each of the four arrays of the operator, alone.
  EXPECT_EQ(
      ComputeMomentumFromVelocity(buffers, velocity->values, &given, nullptr, momentum->values, nullptr, nullptr)
          .error()
          .error,
      ViscosityError::kBadInput
  );
  EXPECT_EQ(
      ComputeMomentumFromVelocity(buffers, velocity->values, nullptr, &given, momentum->values, nullptr, nullptr)
          .error()
          .error,
      ViscosityError::kBadInput
  );
  EXPECT_EQ(
      ComputeMomentumFromVelocity(buffers, velocity->values, nullptr, nullptr, momentum->values, &given, nullptr)
          .error()
          .error,
      ViscosityError::kBadInput
  );
  EXPECT_EQ(
      ComputeMomentumFromVelocity(buffers, velocity->values, nullptr, nullptr, momentum->values, nullptr, &given)
          .error()
          .error,
      ViscosityError::kBadInput
  );
  // The power lost: a span of any size.
  const std::array<double, 6> values = {};
  EXPECT_EQ(
      ComputePowerLostToViscosity(buffers, velocity->values, values, {}).error().error,
      ViscosityError::kBadInput
  );
  EXPECT_EQ(
      ComputePowerLostToViscosity(buffers, velocity->values, {}, values).error().error,
      ViscosityError::kBadInput
  );
  // Null and empty are accepted.
  EXPECT_TRUE(ComputeScaledPointRates(buffers, velocity->values, nullptr, nullptr).has_value());
  EXPECT_TRUE(ComputePowerLostToViscosity(buffers, velocity->values, {}, {}).has_value());
}

// With near faces and a free solid in the rate points, an empty span of the power lost stands for the values before
// pressure that BuildRatePoints was given: the same bits as the spans that hold them, and not the power at rest. The
// closed box's walls are the free solid (entry 0), so the points at the walls read its motion.
TEST(ComputePowerLostToViscosity, EmptySpansWithRecords_ReadTheValuesBeforePressure) {
  const std::unique_ptr<RatePointFixture> fixture = BuildRatePointFixture(testing::ClosedBoxSettings{});
  ASSERT_NE(fixture, nullptr);
  const std::array<double, 6> motion = {0.1, -0.2, 0.3, 0.4, 0.5, -0.6};
  fixture->scene->free_solids = {
      {
          .mass = 2.0,
          .inertia_at_start = {.xx = 0.1, .xy = 0, .xz = 0, .yx = 0, .yy = 0.1, .yz = 0, .zx = 0, .zy = 0, .zz = 0.1},
          .origin_at_start = {.x = 0.02, .y = 0.02, .z = 0.02},
          .solid_entry = 0,
      },
  };
  fixture->scene->free_solid_motion_before_pressure.assign(motion.begin(), motion.end());
  // An interior X face, so that the edge points around it read it as a near face.
  const grid::FacePlaceIndex near_face = grid::FindFacePlace(
      fixture->staggered_grid().tables(RunOn::kCpu),
      grid::ToFacePieceId(Axis::kX, grid::SizeLevel{0}, {.x = 2, .y = 1, .z = 1})
  );
  ASSERT_NE(near_face.value, grid::kNoIndex);
  fixture->scene->material_faces = {
      {.face_piece_index = near_face, .material_set = 0, .face_mass = 1.0, .velocity_before_pressure = 0.5},
  };
  testing::HeldBufferLimits limits;
  limits.max_solids = 1;
  limits.max_material_faces = 1;
  limits.max_free_solids = 1;
  std::optional<testing::HeldBuffers> buffers = testing::BuildHeldBuffers(fixture->staggered_grid(), limits);
  ASSERT_TRUE(buffers.has_value());
  fixture->held_buffers.buffers.reset();
  fixture->held_buffers.run_memory.reset();
  fixture->held_buffers = std::move(*buffers);
  ASSERT_TRUE(testing::ApplyRatePointsAndWorkArrays(*fixture).has_value());
  ViscosityBuffers& buffers_in_use = fixture->buffers();
  ASSERT_EQ(buffers_in_use.material_face_count(), 1);
  ASSERT_EQ(buffers_in_use.free_solid_count(), 1);
  std::optional<pressure::HeldFaceValues<double>> velocity = BuildFaceArray(*fixture, 0.0);
  ASSERT_TRUE(velocity.has_value());
  const std::array<double, 1> near_face_velocity = {0.5};
  const std::array<double, 1> near_face_at_rest = {0.0};
  const std::array<double, 6> motion_at_rest = {};
  const auto find_power = [&](std::span<const double> given_near_face_velocity, std::span<const double> solid_motion) {
    const std::expected<double, ViscosityFailure> power =
        ComputePowerLostToViscosity(buffers_in_use, velocity->values, given_near_face_velocity, solid_motion);
    EXPECT_TRUE(power.has_value());
    return power.has_value() ? *power : -1.0;
  };
  const double from_buffers = find_power({}, {});
  EXPECT_GT(from_buffers, 0.0);
  EXPECT_EQ(from_buffers, find_power(near_face_velocity, motion));
  // Each span alone: the other one still reads the buffers.
  EXPECT_EQ(from_buffers, find_power({}, motion));
  EXPECT_EQ(from_buffers, find_power(near_face_velocity, {}));
  // Another value gives another power, for the near face and for the free solid alone.
  EXPECT_NE(from_buffers, find_power(near_face_at_rest, {}));
  EXPECT_NE(from_buffers, find_power({}, motion_at_rest));
  // The free solid is found by its entry array, not by its working vectors: a solve may use them as it wants.
  ViscosityArrays& arrays = buffers_in_use.arrays();
  std::fill_n(arrays.free_solid_vectors.data(), arrays.free_solid_vectors.size(), 7.0);
  EXPECT_EQ(from_buffers, find_power({}, {}));
}

// The hand-made call of the two free solid tests: four cell blocks of one rate point each, point p in block p. Free
// solid 0 is solid 9 and free solid 1 is solid 4; the points store 4, 9, 4 and 9, so free solid 0 owns points 1 and 3
// and free solid 1 owns points 0 and 2. Every point's six stored coefficients R are 1, 2, ..., 6 plus its index. The
// scaled rates are 1e16, 1, -1e16 and 1: a tree adds (1e16 + 1) + (-1e16 + 1) = 0, a running sum 1.
struct FreeSolidCall {
  std::array<std::uint32_t, 5> first_point_of_block = {0, 1, 2, 3, 4};
  std::array<std::int32_t, 4> solid_index_of_point = {4, 9, 4, 9};
  std::array<double, 24> solid_point_coefficients{};
  std::array<double, 4> point_rate = {1.0e16, 1.0, -1.0e16, 1.0};
  std::array<std::int32_t, 2> free_solid_entries = {9, 4};
  std::array<double, 72> free_solid_blocks{};
  std::array<double, 12> free_solid_motion{};

  FreeSolidCall() {
    for (std::size_t point = 0; point < 4; ++point) {
      for (std::size_t value = 0; value < 6; ++value) {
        solid_point_coefficients[(6 * point) + value] = static_cast<double>(value + 1 + point);
      }
    }
    // Mass blocks that are not symmetric, so that a matrix row is not taken for a column: entry (r, c) of free solid s
    // is 100 s + 10 r + c.
    for (std::size_t solid = 0; solid < 2; ++solid) {
      for (std::size_t block_row = 0; block_row < 6; ++block_row) {
        for (std::size_t column = 0; column < 6; ++column) {
          free_solid_blocks[(36 * solid) + (6 * block_row) + column] =
              static_cast<double>((100 * solid) + (10 * block_row) + column);
        }
      }
    }
    for (std::size_t value = 0; value < 12; ++value) {
      free_solid_motion[value] = 0.5 * static_cast<double>(value + 1);
    }
  }

  [[nodiscard]] ViscosityPassCall ToCall() const {
    ViscosityPassCall call;
    call.first_point_of_block = first_point_of_block.data();
    call.solid_index_of_point = solid_index_of_point.data();
    call.solid_point_coefficients = solid_point_coefficients.data();
    call.point_rate = const_cast<double*>(point_rate.data());  // NOLINT(cppcoreguidelines-pro-type-const-cast)
    call.free_solid_entries = free_solid_entries.data();
    call.free_solid_blocks = free_solid_blocks.data();
    call.free_solid_motion = free_solid_motion.data();
    call.free_solid_count = 2;
    call.point_count = 4;
    call.block_count = 4;
    return call;
  }
};

// The free solid's momentum is its mass block matrix row times its motion, plus one partial for each cell block, then
// the tree over the blocks: not one running sum over the points. Each matrix row, each solid: the matrix rows of the
// block are not the columns (the blocks are not symmetric), and the coefficients are those of the matrix row.
TEST(ComputeFreeSolidMomentum, PartialsPerBlockThenTree_NotOneRunningSumOverThePoints) {
  const FreeSolidCall hand;
  const ViscosityPassCall call = hand.ToCall();
  for (std::uint32_t free_solid = 0; free_solid < 2; ++free_solid) {
    // The members of the solid, by block: free solid 0 owns points 1 and 3, free solid 1 owns 0 and 2.
    const std::size_t solid_start = std::size_t{36} * free_solid;
    const std::size_t motion_start = std::size_t{6} * free_solid;
    const std::array<std::size_t, 2> members =
        free_solid == 0 ? std::array<std::size_t, 2>{1, 3} : std::array<std::size_t, 2>{0, 2};
    for (int matrix_row = 0; matrix_row < 6; ++matrix_row) {
      double mass_part = 0.0;
      for (int column = 0; column < 6; ++column) {
        mass_part += hand.free_solid_blocks[solid_start + static_cast<std::size_t>((6 * matrix_row) + column)]
            * hand.free_solid_motion[motion_start + static_cast<std::size_t>(column)];
      }
      // The four block partials (a block without a member gives +0.0), added in the tree's pairs.
      std::array<double, 4> partials = {0.0, 0.0, 0.0, 0.0};
      for (const std::size_t point : members) {
        partials[point] =
            hand.solid_point_coefficients[(6 * point) + static_cast<std::size_t>(matrix_row)] * hand.point_rate[point];
      }
      const double expected = mass_part + ((partials[0] + partials[1]) + (partials[2] + partials[3]));
      EXPECT_EQ(ComputeFreeSolidMomentum(call, free_solid, matrix_row), expected)
          << "free solid " << free_solid << " matrix row " << matrix_row;
    }
  }
  // One solid that owns all four points, every coefficient 1 and a block of zeros: the tree adds (1e16 + 1) + (-1e16 +
  // 1) = 0, where one running sum over the points in order gives 1.
  FreeSolidCall all_four;
  all_four.solid_index_of_point = {9, 9, 9, 9};
  all_four.free_solid_blocks.fill(0.0);
  all_four.solid_point_coefficients.fill(1.0);
  const ViscosityPassCall all_call = all_four.ToCall();
  EXPECT_EQ(ComputeFreeSolidMomentum(all_call, 0, 0), 0.0);
  const double running = (((0.0 + 1.0e16) + 1.0) + -1.0e16) + 1.0;
  EXPECT_EQ(running, 1.0);
}

// The failure keys order the passes, and inside the free solid pass by free solid, then matrix row.
TEST(ViscosityPassKeys, PointFaceMaterialFaceFreeSolid_AreInThePassOrderAndTheItemOrder) {
  const std::uint64_t last_point = ComputePointRateFailureKey(1000000);
  const std::uint64_t first_face = ComputeFaceMomentumFailureKey(0);
  const std::uint64_t last_face = ComputeFaceMomentumFailureKey(1000000);
  const std::uint64_t first_material = ComputeMaterialFaceMomentumFailureKey(0);
  const std::uint64_t last_material = ComputeMaterialFaceMomentumFailureKey(1000000);
  const std::uint64_t first_free_solid = ComputeFreeSolidMomentumFailureKey(0, 0);
  EXPECT_LT(last_point, first_face);
  EXPECT_LT(last_face, first_material);
  EXPECT_LT(last_material, first_free_solid);
  EXPECT_LT(ComputeFreeSolidMomentumFailureKey(0, 5), ComputeFreeSolidMomentumFailureKey(1, 0));
  EXPECT_LT(ComputeFreeSolidMomentumFailureKey(2, 0), ComputeFreeSolidMomentumFailureKey(2, 1));
  EXPECT_LT(ComputeFreeSolidMomentumFailureKey(1000000, 5), ToViscosityFailureKey(kPassPowerBlocks, 0, 0, 1));
}

TEST(ViscosityPasses, MomentumThatIsTheVelocityOrTheFaceInertia_IsBadInput) {
  const std::unique_ptr<RatePointFixture> fixture = BuildChannel(testing::SceneLayout::kSameSize);
  ASSERT_NE(fixture, nullptr);
  ASSERT_TRUE(testing::ApplyRatePointsAndWorkArrays(*fixture).has_value());
  ViscosityBuffers& buffers = fixture->buffers();
  std::optional<pressure::HeldFaceValues<double>> velocity = BuildFaceArray(*fixture, 0.0);
  ASSERT_TRUE(velocity.has_value());
  EXPECT_EQ(
      ComputeMomentumFromVelocity(buffers, velocity->values, nullptr, nullptr, velocity->values, nullptr, nullptr)
          .error()
          .error,
      ViscosityError::kBadInput
  );
  EXPECT_EQ(
      ComputeMomentumFromVelocity(
          buffers,
          velocity->values,
          nullptr,
          nullptr,
          buffers.arrays().face_inertia,
          nullptr,
          nullptr
      )
          .error()
          .error,
      ViscosityError::kBadInput
  );
}

TEST(ViscosityPasses, RatePointsNeverBuilt_IsWrongStageOrder) {
  const std::unique_ptr<RatePointFixture> fixture = BuildChannel(testing::SceneLayout::kSameSize);
  ASSERT_NE(fixture, nullptr);
  std::optional<pressure::HeldFaceValues<double>> velocity = BuildFaceArray(*fixture, 0.0);
  std::optional<pressure::HeldFaceValues<double>> momentum = BuildFaceArray(*fixture, 0.0);
  ASSERT_TRUE(velocity.has_value() && momentum.has_value());
  ViscosityBuffers& buffers = fixture->buffers();
  ASSERT_EQ(buffers.rate_point_step_try(), 0U);
  EXPECT_EQ(
      ComputeScaledPointRates(buffers, velocity->values, nullptr, nullptr).error().error,
      ViscosityError::kWrongStageOrder
  );
  EXPECT_EQ(
      ComputeMomentumFromVelocity(buffers, velocity->values, nullptr, nullptr, momentum->values, nullptr, nullptr)
          .error()
          .error,
      ViscosityError::kWrongStageOrder
  );
  EXPECT_EQ(ComputePowerLostToViscosity(buffers, velocity->values).error().error, ViscosityError::kWrongStageOrder);

  // A failed build leaves the mark 0, so a pass after it fails the same way.
  RatePointInputs inputs = fixture->inputs();
  inputs.step_duration = -1.0;
  ASSERT_FALSE(BuildRatePoints(inputs, buffers).has_value());
  EXPECT_EQ(ComputePowerLostToViscosity(buffers, velocity->values).error().error, ViscosityError::kWrongStageOrder);
}

TEST(ViscosityPasses, ArrayBoundToNoGrid_IsWrongGridVersion) {
  const std::unique_ptr<RatePointFixture> fixture = BuildChannel(testing::SceneLayout::kSameSize);
  ASSERT_NE(fixture, nullptr);
  ASSERT_TRUE(testing::ApplyRatePointsAndWorkArrays(*fixture).has_value());
  ViscosityBuffers& buffers = fixture->buffers();
  const grid::FaceValues<double> unbound;
  std::optional<pressure::HeldFaceValues<double>> velocity = BuildFaceArray(*fixture, 0.0);
  std::optional<pressure::HeldFaceValues<double>> momentum = BuildFaceArray(*fixture, 0.0);
  ASSERT_TRUE(velocity.has_value() && momentum.has_value());
  EXPECT_EQ(
      ComputeScaledPointRates(buffers, unbound, nullptr, nullptr).error().error,
      ViscosityError::kWrongGridVersion
  );
  EXPECT_EQ(ComputePowerLostToViscosity(buffers, unbound).error().error, ViscosityError::kWrongGridVersion);
  EXPECT_TRUE(
      ComputeMomentumFromVelocity(buffers, velocity->values, nullptr, nullptr, momentum->values, nullptr, nullptr)
          .has_value()
  );
  // The velocity, the momentum and the buffers' face inertia each are checked.
  grid::FaceValues<double> unbound_momentum;
  EXPECT_EQ(
      ComputeMomentumFromVelocity(buffers, unbound, nullptr, nullptr, momentum->values, nullptr, nullptr).error().error,
      ViscosityError::kWrongGridVersion
  );
  EXPECT_EQ(
      ComputeMomentumFromVelocity(buffers, velocity->values, nullptr, nullptr, unbound_momentum, nullptr, nullptr)
          .error()
          .error,
      ViscosityError::kWrongGridVersion
  );
  // A moved-from array is bound to no grid.
  grid::FaceValues<double> moved = std::move(buffers.arrays().face_inertia);
  EXPECT_EQ(
      ComputeMomentumFromVelocity(buffers, velocity->values, nullptr, nullptr, momentum->values, nullptr, nullptr)
          .error()
          .error,
      ViscosityError::kWrongGridVersion
  );
  buffers.arrays().face_inertia = std::move(moved);
}

TEST(ViscosityPasses, VelocityAndMomentumBoundToNoGrid_IsWrongGridVersionNotBadInput) {
  // Two unbound arrays both hold a null pointer: that is not an alias.
  const std::unique_ptr<RatePointFixture> fixture = BuildChannel(testing::SceneLayout::kSameSize);
  ASSERT_NE(fixture, nullptr);
  ASSERT_TRUE(testing::ApplyRatePointsAndWorkArrays(*fixture).has_value());
  const grid::FaceValues<double> unbound_velocity;
  grid::FaceValues<double> unbound_momentum;
  EXPECT_EQ(
      ComputeMomentumFromVelocity(
          fixture->buffers(),
          unbound_velocity,
          nullptr,
          nullptr,
          unbound_momentum,
          nullptr,
          nullptr
      )
          .error()
          .error,
      ViscosityError::kWrongGridVersion
  );
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::viscosity
