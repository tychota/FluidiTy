#include "fluidity/viscosity/viscous_push.h"

#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <iostream>
#include <limits>
#include <memory>
#include <span>

#include "fluidity/base/axis.h"
#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/tree_sum.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/viscosity/deformation_rate.h"
#include "fluidity/viscosity/testing/rate_point_fixture.h"
#include "fluidity/viscosity/testing/viscosity_scenes.h"
#include "fluidity/viscosity/viscosity_buffers.h"
#include "fluidity/viscosity/viscosity_error.h"
#include "fluidity/viscosity/viscous_solid_types.h"

namespace fluidity::viscosity {
namespace {

// NOLINTBEGIN(readability-function-cognitive-complexity): a test expands one branch for each EXPECT_ macro.

using testing::RatePointFixture;

constexpr std::size_t kDomainBox = 0;  // The solids of the shear channel, in the order of the scene.
constexpr std::size_t kBase = 1;
constexpr std::size_t kPlate = 2;

std::uint64_t ToBits(double value) {
  return std::bit_cast<std::uint64_t>(value);
}

// The shear channel at the plate's speed 1 m/s over the height 1 m, built with its rate points, and a velocity at the
// linear profile u = z on every X face.
struct ChannelRun {
  std::unique_ptr<RatePointFixture> fixture;
  std::unique_ptr<pressure::HeldFaceValues<double>> velocity;
};

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
std::unique_ptr<ChannelRun> BuildChannelRun(int n, int x_cell_count) {
  testing::ShearChannelSettings settings;
  settings.n = n;
  settings.x_cell_count = x_cell_count;
  settings.top_speed = 1.0;
  settings.profile = [](double height) {
    return height;
  };
  auto run = std::make_unique<ChannelRun>();
  run->fixture = testing::BuildRatePointFixture(settings);
  if (run->fixture == nullptr || !testing::ApplyRatePointsAndWorkArrays(*run->fixture).has_value()) {
    ADD_FAILURE() << "the channel did not build";
    return nullptr;
  }
  const grid::StaggeredGrid& staggered_grid = run->fixture->staggered_grid();
  run->velocity = pressure::BuildHeldFaceValuesOnHeap<double>(staggered_grid, 0.0);
  if (run->velocity == nullptr) {
    ADD_FAILURE() << "the velocity did not build";
    return nullptr;
  }
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  const std::size_t face_places = std::size_t{tables.block_count} * grid::kFacePlacesPerBlock;
  for (std::size_t place = 0; place < face_places; ++place) {
    const grid::FacePlaceIndex face{.value = static_cast<std::uint32_t>(place)};
    if (tables.face_piece_kinds[place] != grid::FacePieceKind::kNotAPiece && grid::ToAxis(face) == Axis::kX) {
      run->velocity->values.data()[place] = grid::ComputeFacePosition(tables, face).z;
    }
  }
  return run;
}

// A channel under the linear profile: the plate moves at U = 1 m/s along +x over liquid of 1 Pa s and height H = 1 m,
// so the liquid holds the plate back with mu A U / H over its area A = (2/16)^2 = 1/64 m2, and pulls the base forward
// by the same. The ends of the channel are given at the profile (both arrays), so the edge points at the ends read the
// plate by the face at z 1, as the others do.
//
// The turning push is the arm of each point times its force. Every point of the plate lies on its surface z 1, which is
// the plate's origin height, and the channel is symmetric in y about the plate's origin, so the plate's turning push is
// 0 in all three numbers. The base is a box 0.25 m thick centred in y, with its origin at its centre, 0.125 m below the
// surface z 0 where its points lie: its force acts at the arm +0.125 m along z, so its turning push about y is 0.125 m
// times its force along x, and its other two numbers are 0.
TEST(ComputeViscousPushOnSolids, LinearShearUnderPlate_IsMinusDtMuAUOverH) {
  const std::unique_ptr<ChannelRun> run = BuildChannelRun(16, 0);
  ASSERT_NE(run, nullptr);
  ViscosityBuffers& buffers = run->fixture->buffers();
  Buffer<ViscousPushOnSolid>& push = buffers.arrays().push_on_solids_cpu;
  ASSERT_EQ(push.size(), 3U);
  const std::expected<void, ViscosityFailure> computed =
      ComputeViscousPushOnSolids(buffers, run->velocity->values, nullptr, nullptr, push);
  ASSERT_TRUE(computed.has_value()) << "error " << static_cast<int>(computed.error().error);
  const double step_duration = run->fixture->scene->step_duration;
  const double plate_area = 1.0 / 64.0;
  const double expected_push = step_duration * plate_area;
  constexpr double kBaseArm = 0.125;  // m, from the base's centre up to the surface z 0.
  const double turning_scale = expected_push * kBaseArm;
  const ViscousPushOnSolid& plate = push.data()[kPlate];
  const ViscousPushOnSolid& base = push.data()[kBase];
  EXPECT_NEAR(plate.push.x, -expected_push, 1e-9 * expected_push);
  EXPECT_NEAR(plate.push.y, 0.0, 1e-9 * expected_push);
  EXPECT_NEAR(plate.push.z, 0.0, 1e-9 * expected_push);
  EXPECT_NEAR(plate.turning_push.x, 0.0, 1e-9 * turning_scale);
  EXPECT_NEAR(plate.turning_push.y, 0.0, 1e-9 * turning_scale);
  EXPECT_NEAR(plate.turning_push.z, 0.0, 1e-9 * turning_scale);
  EXPECT_NEAR(base.push.x, expected_push, 1e-9 * expected_push);
  EXPECT_NEAR(base.push.y, 0.0, 1e-9 * expected_push);
  EXPECT_NEAR(base.push.z, 0.0, 1e-9 * expected_push);
  EXPECT_NEAR(base.turning_push.x, 0.0, 1e-9 * turning_scale);
  EXPECT_NEAR(base.turning_push.y, turning_scale, 1e-9 * turning_scale);
  EXPECT_NEAR(base.turning_push.z, 0.0, 1e-9 * turning_scale);
  // The domain box has slip length +infinity: it holds no force.
  EXPECT_EQ(ToBits(push.data()[kDomainBox].push.x), ToBits(0.0));
  EXPECT_EQ(ToBits(push.data()[kDomainBox].push.y), ToBits(0.0));
  EXPECT_EQ(ToBits(push.data()[kDomainBox].push.z), ToBits(0.0));
}

// A channel of 8 cell blocks in which the rate points are replaced by hand: a stretch point with no coefficient has the
// rate sqrt(step duration x weight) x rate_from_solids, which is its rate_from_solids at step duration 1 and weight 1.
struct HandRun {
  std::unique_ptr<ChannelRun> channel;
};

struct HandPoint {
  std::int32_t solid = -1;
  double rate = 0;  // The rate_from_solids, so the point rate.
  std::array<double, 6> coefficients{};  // The stored R.
};

constexpr std::uint32_t kHandBlockCount = 8;

// Gives the channel the points `points`, point i in block `blocks[i]` (ascending), and the step duration 1.
bool ApplyHandPoints(ChannelRun& run, std::span<const HandPoint> points, std::span<const std::uint32_t> blocks) {
  ViscosityBuffers& buffers = run.fixture->buffers();
  ViscosityArrays& arrays = buffers.arrays();
  if (arrays.cell_viscosity.block_count() != kHandBlockCount || points.size() != blocks.size()) {
    ADD_FAILURE() << "the hand scene needs 8 cell blocks, it has " << arrays.cell_viscosity.block_count();
    return false;
  }
  for (std::size_t index = 0; index < points.size(); ++index) {
    arrays.points.data()[index] = {
        .kind = RatePointKind::kStretch,
        .point_weight = 1.0,
        .rate_from_solids = points[index].rate,
    };
    arrays.solid_index_of_point.data()[index] = points[index].solid;
    for (std::size_t value = 0; value < 6; ++value) {
      arrays.solid_point_coefficients.data()[(6 * index) + value] = points[index].coefficients[value];
    }
  }
  std::size_t next_point = 0;
  for (std::uint32_t block = 0; block <= kHandBlockCount; ++block) {
    while (next_point < blocks.size() && blocks[next_point] < block) {
      ++next_point;
    }
    arrays.first_point_of_block.data()[block] = static_cast<std::uint32_t>(next_point);
  }
  buffers.set_rate_point_counts(static_cast<std::int32_t>(points.size()), 0);
  buffers.set_record_counts(0, 0);
  buffers.set_rate_point_step_duration(1.0);
  return true;
}

// The channel of the three hand tests, built once for the suite: its rate points are replaced by hand in every test, so
// the 256 cells' build (about 40 ms in the debug build) is the same set-up each time and is not repeated. Each test
// writes every array it reads (ApplyHandPoints), so no test reads what another left.
class ComputeViscousPushOnSolidsByHand : public ::testing::Test {
 public:
  static void SetUpTestSuite() {
    channel = BuildChannelRun(8, 16);
  }
  static void TearDownTestSuite() {
    channel.reset();
  }
  // Null when the channel did not build.
  static ChannelRun* FindChannel() {
    return channel.get();
  }

 private:
  static std::unique_ptr<ChannelRun> channel;
};

std::unique_ptr<ChannelRun> ComputeViscousPushOnSolidsByHand::channel;

// The four points of the order test, in blocks 0 to 3: rate 1e16, 1, -1e16, 1 for solid 1.
constexpr std::array<double, 4> kOrderRates = {1e16, 1.0, -1e16, 1.0};

std::array<HandPoint, 6> BuildHandPoints() {
  std::array<HandPoint, 6> points{};
  for (std::size_t index = 0; index < 4; ++index) {
    points[index] = {.solid = 1, .rate = kOrderRates[index], .coefficients = {1.0, 0.0, 0.0, 0.0, 0.5, 0.0}};
  }
  // The solid 0 has one point, in block 5: R = (1, 2, 3, 4, 5, 6) and rate 3, so each of the six numbers is its own.
  points[4] = {.solid = 0, .rate = 3.0, .coefficients = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0}};
  // A point that stores no solid reads nothing.
  points[5] = {.solid = -1, .rate = 1e300, .coefficients = {9.0, 9.0, 9.0, 9.0, 9.0, 9.0}};
  return points;
}

constexpr std::array<std::uint32_t, 6> kHandBlocks = {0, 1, 2, 3, 5, 6};

// Each solid's number is the tree sum, in block order, of its blocks' partials, negated: 1e16, 1, -1e16 and 1 in blocks
// 0 to 3 give the tree's value, which is not the value of a sum in point order. Solid 0's six numbers are each its R
// times 3 with the sign of the push (R^T, not R, and none dropped: a swap of the force and the torque halves, or a
// dropped number, changes one), and a solid no point stores, here solid 2, holds +0.0 (not -0.0).
TEST_F(ComputeViscousPushOnSolidsByHand, BlockPartialsThenTreeSum_NotPlaceOrderSum) {
  ChannelRun* const run = FindChannel();
  ASSERT_NE(run, nullptr);
  const std::array<HandPoint, 6> points = BuildHandPoints();
  ASSERT_TRUE(ApplyHandPoints(*run, points, kHandBlocks));
  ViscosityBuffers& buffers = run->fixture->buffers();
  Buffer<ViscousPushOnSolid>& push = buffers.arrays().push_on_solids_cpu;
  ASSERT_EQ(push.size(), 3U);
  const std::expected<void, ViscosityFailure> computed =
      ComputeViscousPushOnSolids(buffers, run->velocity->values, nullptr, nullptr, push);
  ASSERT_TRUE(computed.has_value()) << "error " << static_cast<int>(computed.error().error);

  const double tree_total = math::TreeSumOf(kHandBlockCount, [](std::size_t block) {
    return block < kOrderRates.size() ? kOrderRates[block] : 0.0;
  });
  double place_order_total = 0.0;
  for (const double rate : kOrderRates) {
    place_order_total += rate;
  }
  ASSERT_NE(ToBits(tree_total), ToBits(place_order_total)) << "the case must tell the two orders apart";
  std::cout << "tree " << tree_total << ", place order " << place_order_total << "\n";
  const ViscousPushOnSolid& tree_solid = push.data()[1];
  EXPECT_EQ(ToBits(tree_solid.push.x), ToBits(0.0 - tree_total));
  EXPECT_EQ(ToBits(tree_solid.push.y), ToBits(0.0));
  EXPECT_EQ(ToBits(tree_solid.push.z), ToBits(0.0));
  EXPECT_EQ(ToBits(tree_solid.turning_push.x), ToBits(0.0));
  EXPECT_EQ(ToBits(tree_solid.turning_push.y), ToBits(0.0 - (0.5 * tree_total)));
  EXPECT_EQ(ToBits(tree_solid.turning_push.z), ToBits(0.0));

  const ViscousPushOnSolid& hand_solid = push.data()[0];
  EXPECT_EQ(hand_solid.push.x, -3.0);
  EXPECT_EQ(hand_solid.push.y, -6.0);
  EXPECT_EQ(hand_solid.push.z, -9.0);
  EXPECT_EQ(hand_solid.turning_push.x, -12.0);
  EXPECT_EQ(hand_solid.turning_push.y, -15.0);
  EXPECT_EQ(hand_solid.turning_push.z, -18.0);
}

// A solid that no rate point stores has the push +0.0 in every number.
TEST_F(ComputeViscousPushOnSolidsByHand, NoSolidPoint_IsZero) {
  ChannelRun* const run = FindChannel();
  ASSERT_NE(run, nullptr);
  const std::array<HandPoint, 6> points = BuildHandPoints();
  ASSERT_TRUE(ApplyHandPoints(*run, points, kHandBlocks));
  ViscosityBuffers& buffers = run->fixture->buffers();
  Buffer<ViscousPushOnSolid>& push = buffers.arrays().push_on_solids_cpu;
  for (std::size_t solid = 0; solid < push.size(); ++solid) {
    push.data()[solid].push = {.x = 7.0, .y = 7.0, .z = 7.0};
  }
  ASSERT_TRUE(ComputeViscousPushOnSolids(buffers, run->velocity->values, nullptr, nullptr, push).has_value());
  const ViscousPushOnSolid& unread = push.data()[kPlate];
  for (const double value : {
           unread.push.x,
           unread.push.y,
           unread.push.z,
           unread.turning_push.x,
           unread.turning_push.y,
           unread.turning_push.z,
       }) {
    EXPECT_EQ(ToBits(value), ToBits(0.0));
  }
}

// The failures: a record array that the rate points do not hold, an output longer than the buffers' solids, an output
// too short for a stored solid, the mark, the grid and a rate that is not finite.
TEST_F(ComputeViscousPushOnSolidsByHand, BadCalls_GiveTheirFailures) {
  ChannelRun* const run = FindChannel();
  ASSERT_NE(run, nullptr);
  const std::array<HandPoint, 6> points = BuildHandPoints();
  ASSERT_TRUE(ApplyHandPoints(*run, points, kHandBlocks));
  ViscosityBuffers& buffers = run->fixture->buffers();
  Buffer<ViscousPushOnSolid>& push = buffers.arrays().push_on_solids_cpu;
  const grid::FaceValues<double>& velocity = run->velocity->values;
  const std::array<double, 3> extra_values = {0.0, 0.0, 0.0};
  const std::span<ViscousPushOnSolid> all(push.data(), push.size());

  const auto error_of = [&](std::span<const double> near_faces, std::span<ViscousPushOnSolid> output) {
    const std::expected<void, ViscosityFailure> result =
        ComputeViscousPushOnSolidsOnValues(buffers, velocity, near_faces, {}, output);
    return result.has_value() ? ViscosityError::kNone : result.error().error;
  };
  EXPECT_EQ(error_of({}, all), ViscosityError::kNone);
  EXPECT_EQ(error_of(extra_values, all), ViscosityError::kBadInput);
  // Solid 1 is stored: an output of one entry is too short; an output past max_solids is too long.
  EXPECT_EQ(error_of({}, all.first(1)), ViscosityError::kBadInput);
  std::array<ViscousPushOnSolid, 4> longer{};
  EXPECT_EQ(error_of({}, longer), ViscosityError::kBadInput);

  buffers.set_rate_point_step_try(0);
  EXPECT_EQ(error_of({}, all), ViscosityError::kWrongStageOrder);
  buffers.set_rate_point_step_try(1);
  const std::unique_ptr<pressure::HeldFaceValues<double>> other_grid =
      pressure::BuildHeldFaceValuesOnHeap<double>(run->fixture->staggered_grid(), 0.0);
  ASSERT_NE(other_grid, nullptr);
  const grid::FaceValues<double> unbound;
  const std::expected<void, ViscosityFailure> unbound_result =
      ComputeViscousPushOnSolidsOnValues(buffers, unbound, {}, {}, all);
  ASSERT_FALSE(unbound_result.has_value());
  EXPECT_EQ(unbound_result.error().error, ViscosityError::kWrongGridVersion);

  // A rate that is not finite in a point that stores a solid: the first such point, in point order.
  buffers.arrays().points.data()[2].rate_from_solids = std::numeric_limits<double>::quiet_NaN();
  const std::expected<void, ViscosityFailure> not_finite =
      ComputeViscousPushOnSolidsOnValues(buffers, velocity, {}, {}, all);
  ASSERT_FALSE(not_finite.has_value());
  EXPECT_EQ(not_finite.error().error, ViscosityError::kNotFinite);
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::viscosity
