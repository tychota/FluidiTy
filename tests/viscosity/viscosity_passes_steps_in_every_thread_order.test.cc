// Functional test: the passes of the GPU viscosity operator, run as the GPU runs them, give what the CPU gives.
//
// The GPU half of the passes is three thin loops over the per-item functions of viscosity/viscosity_pass_steps.h: the
// scaled rate of each rate point, the momentum of each face place and the power partial of each cell block, with the
// total of the partials added by base's fixed tree. This test replays every loop on the CPU, thread by thread, in
// launch order and in reverse, with the GPU's own number of threads and with 7 threads that each take several items, on
// arrays of its own that start at -1. It compares the words of every array the replay writes, and the total, with what
// ComputeMomentumFromVelocity and ComputePowerLostToViscosity leave on the CPU, and the failure the replay reads (the
// smallest failure key, found again by one thread) with the failure the CPU gives, for a velocity that is NaN at a face
// a rate point reads and for a face inertia that is not finite.
//
// The replay builds its own call from the buffers' arrays; the steps are the code the CPU passes also run, so a GPU
// half that drops or wrongly indexes its own copy of a pointer does not show here: only the GPU test checks that.
//
// Which wrong GPU half each test rejects: a thread that writes an item other than its own, or a face pass that reads
// a rate another thread has not written yet, gives other words in one of the orders; a partial that is a running sum
// over the blocks, or a total that is not the fixed tree, gives another total; a failure that is the first to finish
// instead of the smallest key gives another failure in the reverse order; a key that does not order a rate before a
// momentum gives the momentum failure where the CPU gives the rate failure; a failure thread that matches the wrong
// item gives another failure or a fault. A key that no item holds gives kInternalFault.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <vector>

#include "fluidity/base/tree_sum.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/testing/thread_replay.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/viscosity/deformation_rate.h"
#include "fluidity/viscosity/rate_points.h"
#include "fluidity/viscosity/testing/rate_point_fixture.h"
#include "fluidity/viscosity/testing/viscosity_scenes.h"
#include "fluidity/viscosity/viscosity_buffers.h"
#include "fluidity/viscosity/viscosity_error.h"
#include "fluidity/viscosity/viscosity_pass_steps.h"
#include "fluidity/viscosity/viscosity_passes.h"
#include "fluidity/viscosity/viscosity_status_record.h"

namespace fluidity::viscosity {
namespace {

using testing::RatePointFixture;

// The threads of a replay: the GPU's own number (0), and 7, so that each thread takes several items.
constexpr std::size_t kSmallThreadCount = 7;

// What one run of the passes left: the failure, or the words of the point rates, the momentum, the power partials and
// the total.
struct PassResult {
  std::optional<ViscosityFailure> failure;
  std::vector<std::uint64_t> point_rate_words;
  std::vector<std::uint64_t> momentum_words;
  std::vector<std::uint64_t> partial_words;
  std::uint64_t total_word = 0;
};

std::uint64_t ToWord(double value) {
  return std::bit_cast<std::uint64_t>(value);
}

// A channel of 4 cells across the height with a size change, sheared by its plate.
std::unique_ptr<RatePointFixture> BuildChannel() {
  testing::ShearChannelSettings settings;
  settings.layout = testing::SceneLayout::kSizeChange;
  settings.n = 4;
  settings.top_speed = 1.0;
  settings.profile = [](double height) {
    return height;
  };
  return testing::BuildRatePointFixture(settings);
}

// Builds the rate points of `fixture`, binds the buffers' face inertia to its grid and fills it with the inertia of the
// scene's equations, as the joint solve will.
bool ApplyRatePointsAndFaceInertia(RatePointFixture& fixture) {
  if (!BuildRatePoints(fixture.inputs(), fixture.buffers()).has_value()) {
    return false;
  }
  grid::FaceValues<double>& face_inertia = fixture.buffers().arrays().face_inertia;
  if (!grid::ApplyGridVersion(face_inertia, fixture.staggered_grid()).has_value()
      || !fixture.face_inertia.has_value()) {
    return false;
  }
  const std::size_t face_places =
      std::size_t{fixture.staggered_grid().counts().cell_blocks} * grid::kFacePlacesPerBlock;
  for (std::size_t place = 0; place < face_places; ++place) {
    face_inertia.data()[place] = fixture.face_inertia->values.data()[place];
  }
  return true;
}

std::size_t ComputeFacePlaceCount(const RatePointFixture& fixture) {
  return std::size_t{fixture.staggered_grid().counts().cell_blocks} * grid::kFacePlacesPerBlock;
}

// A velocity bound to the grid of `fixture`: random in [-1, 1] at every face place, from `seed`.
std::optional<pressure::HeldFaceValues<double>>
BuildRandomVelocity(const RatePointFixture& fixture, std::uint64_t seed) {
  std::optional<pressure::HeldFaceValues<double>> velocity =
      pressure::BuildHeldFaceValues<double>(fixture.staggered_grid(), 0.0);
  if (!velocity.has_value()) {
    return velocity;
  }
  std::mt19937_64 random(seed);
  std::uniform_real_distribution<double> uniform(-1.0, 1.0);
  for (std::size_t place = 0; place < ComputeFacePlaceCount(fixture); ++place) {
    velocity->values.data()[place] = uniform(random);
  }
  return velocity;
}

// The result of the passes on the CPU for `velocity`: the failure of the point and face passes, or the words they leave
// and the power lost with its partials.
PassResult ComputeOnCpu(RatePointFixture& fixture, const grid::FaceValues<double>& velocity) {
  PassResult result;
  std::optional<pressure::HeldFaceValues<double>> momentum =
      pressure::BuildHeldFaceValues<double>(fixture.staggered_grid(), -1.0);
  EXPECT_TRUE(momentum.has_value());
  if (!momentum.has_value()) {
    return result;
  }
  ViscosityBuffers& buffers = fixture.buffers();
  const std::expected<void, ViscosityFailure> applied =
      ComputeMomentumFromVelocity(buffers, velocity, nullptr, nullptr, momentum->values, nullptr, nullptr);
  if (!applied.has_value()) {
    result.failure = applied.error();
    return result;
  }
  const std::expected<double, ViscosityFailure> power = ComputePowerLostToViscosity(buffers, velocity);
  EXPECT_TRUE(power.has_value());
  if (!power.has_value()) {
    return result;
  }
  const ViscosityArrays& arrays = buffers.arrays();
  for (std::int32_t point = 0; point < buffers.rate_point_count(); ++point) {
    result.point_rate_words.push_back(ToWord(arrays.point_rate.data()[point]));
  }
  for (std::size_t place = 0; place < ComputeFacePlaceCount(fixture); ++place) {
    result.momentum_words.push_back(ToWord(momentum->values.data()[place]));
  }
  for (std::uint32_t block = 0; block < fixture.staggered_grid().counts().cell_blocks; ++block) {
    result.partial_words.push_back(ToWord(arrays.power_partials.data()[block]));
  }
  result.total_word = ToWord(*power);
  return result;
}

// Replays the GPU passes for `fixture` and `velocity`, as the host of viscosity_passes_cpu.cc orders the launches: the
// point pass, the face pass, the failure read, then the power partials and the tree.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): a chain of launches.
PassResult
ComputeReplay(const RatePointFixture& fixture, const grid::FaceValues<double>& velocity, grid::ReplayLaunch launch) {
  PassResult result;
  const ViscosityBuffers& buffers = fixture.buffers();
  const ViscosityArrays& arrays = buffers.arrays();
  const std::uint32_t block_count = fixture.staggered_grid().counts().cell_blocks;
  const auto face_place_count = static_cast<std::uint32_t>(ComputeFacePlaceCount(fixture));
  const auto point_count = static_cast<std::uint32_t>(buffers.rate_point_count());
  std::vector<double> point_rate(std::max(point_count, 1U), -1.0);
  std::vector<double> momentum(face_place_count, -1.0);
  std::vector<double> block_power(block_count, -1.0);

  ViscosityPassCall call;
  call.points = arrays.points.data();
  call.coefficients = arrays.coefficients.data();
  call.point_uses = arrays.point_uses.data();
  call.first_use_of_face = arrays.first_use_of_face.data();
  call.first_point_of_block = arrays.first_point_of_block.data();
  call.face_inertia = arrays.face_inertia.data();
  call.velocity = velocity.data();
  call.point_rate = point_rate.data();
  call.momentum = momentum.data();
  call.block_power = block_power.data();
  call.step_duration = buffers.rate_point_step_duration();
  call.point_count = point_count;
  call.face_place_count = face_place_count;
  call.block_count = block_count;

  std::uint64_t smallest_key = kNoFailureKey;
  grid::ApplyEveryThreadOfLaunch(point_count, launch, [&](std::size_t index) {
    const auto point_index = static_cast<std::uint32_t>(index);
    if (!ApplyPointRateAt(call, point_index)) {
      smallest_key = std::min(smallest_key, ComputePointRateFailureKey(point_index));
    }
    return true;
  });
  grid::ApplyEveryThreadOfLaunch(face_place_count, launch, [&](std::size_t index) {
    const auto face_place = static_cast<std::uint32_t>(index);
    if (!ApplyFaceMomentumAt(call, face_place)) {
      smallest_key = std::min(smallest_key, ComputeFaceMomentumFailureKey(face_place));
    }
    return true;
  });
  if (smallest_key != kNoFailureKey) {
    result.failure = FindPassFailureOfKey(call, smallest_key);
    return result;
  }
  grid::ApplyEveryThreadOfLaunch(block_count, launch, [&](std::size_t index) {
    ApplyPowerPartialAt(call, static_cast<std::uint32_t>(index));
    return true;
  });
  const double total = math::TreeSumOf(block_count, [&](std::size_t block) {
    return block_power[block];
  });
  for (std::uint32_t point = 0; point < point_count; ++point) {
    result.point_rate_words.push_back(ToWord(point_rate[point]));
  }
  for (const double value : momentum) {
    result.momentum_words.push_back(ToWord(value));
  }
  for (const double value : block_power) {
    result.partial_words.push_back(ToWord(value));
  }
  result.total_word = ToWord(total);
  return result;
}

// The fields of a failure as words, so two failures compare in one check; NaN compares by its bits.
std::array<std::uint64_t, 5> ToFailureWords(const ViscosityFailure& failure) {
  return {
      static_cast<std::uint64_t>(failure.error),
      failure.cell_index.value,
      failure.face_piece_index.value,
      ToWord(failure.magnitude),
      ToWord(failure.limit),
  };
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
void CheckSameResult(const PassResult& replayed, const PassResult& cpu) {
  ASSERT_EQ(replayed.failure.has_value(), cpu.failure.has_value());
  if (cpu.failure.has_value() && replayed.failure.has_value()) {
    EXPECT_EQ(ToFailureWords(*replayed.failure), ToFailureWords(*cpu.failure));
    return;
  }
  EXPECT_EQ(replayed.point_rate_words, cpu.point_rate_words);
  EXPECT_EQ(replayed.momentum_words, cpu.momentum_words);
  EXPECT_EQ(replayed.partial_words, cpu.partial_words);
  EXPECT_EQ(replayed.total_word, cpu.total_word);
}

// Runs the replay in both orders, with the GPU's thread count and with 7 threads, and compares each with `cpu`.
void CheckReplaysGiveTheCpuResult(
    const RatePointFixture& fixture,
    const grid::FaceValues<double>& velocity,
    const PassResult& cpu
) {
  for (const grid::LaunchOrder order : grid::kLaunchOrders) {
    for (const std::size_t thread_count : {std::size_t{0}, kSmallThreadCount}) {
      const PassResult replayed = ComputeReplay(fixture, velocity, {.order = order, .thread_count = thread_count});
      CheckSameResult(replayed, cpu);
    }
  }
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ViscosityPassesInEveryThreadOrder, RandomVelocity_GivesTheCpuWords) {
  const std::unique_ptr<RatePointFixture> fixture = BuildChannel();
  ASSERT_NE(fixture, nullptr);
  ASSERT_TRUE(ApplyRatePointsAndFaceInertia(*fixture));
  const std::optional<pressure::HeldFaceValues<double>> velocity = BuildRandomVelocity(*fixture, 20);
  ASSERT_TRUE(velocity.has_value());
  const PassResult cpu = ComputeOnCpu(*fixture, velocity->values);
  ASSERT_FALSE(cpu.failure.has_value());
  ASSERT_FALSE(cpu.point_rate_words.empty());
  // The passes did something: a rate, a momentum and a partial that is not zero, and a total above zero.
  const auto is_nonzero = [](std::uint64_t word) {
    return std::bit_cast<double>(word) != 0.0;
  };
  EXPECT_TRUE(std::ranges::any_of(cpu.point_rate_words, is_nonzero));
  EXPECT_TRUE(std::ranges::any_of(cpu.momentum_words, is_nonzero));
  EXPECT_TRUE(std::ranges::any_of(cpu.partial_words, is_nonzero));
  EXPECT_GT(std::bit_cast<double>(cpu.total_word), 0.0);
  CheckReplaysGiveTheCpuResult(*fixture, velocity->values, cpu);
}

TEST(ViscosityPassesInEveryThreadOrder, NotFiniteVelocityAtAFace_GivesTheCpuRateFailure) {
  // The face of the last point's first coefficient is NaN: the points that read it fail their rate and every face they
  // are listed for fails its momentum. The rate comes first by key, so both the CPU and the replay report the first
  // rate, at its cell, whatever the order of the threads.
  const std::unique_ptr<RatePointFixture> fixture = BuildChannel();
  ASSERT_NE(fixture, nullptr);
  ASSERT_TRUE(ApplyRatePointsAndFaceInertia(*fixture));
  std::optional<pressure::HeldFaceValues<double>> velocity = BuildRandomVelocity(*fixture, 21);
  ASSERT_TRUE(velocity.has_value());
  const ViscosityArrays& arrays = fixture->buffers().arrays();
  const std::int32_t last_point = fixture->buffers().rate_point_count() - 1;
  const std::uint32_t face =
      arrays.coefficients.data()[arrays.points.data()[last_point].first_coefficient].face_piece_index.value;
  velocity->values.data()[face] = std::numeric_limits<double>::quiet_NaN();
  const PassResult cpu = ComputeOnCpu(*fixture, velocity->values);
  ASSERT_TRUE(cpu.failure.has_value());
  EXPECT_EQ(cpu.failure->error, ViscosityError::kNotFinite);
  EXPECT_NE(cpu.failure->cell_index.value, grid::kNoIndex);
  EXPECT_EQ(cpu.failure->face_piece_index.value, grid::kNoIndex);
  CheckReplaysGiveTheCpuResult(*fixture, velocity->values, cpu);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ViscosityPassesInEveryThreadOrder, NotFiniteFaceInertia_GivesTheCpuMomentumFailure) {
  // The inertia of one solved face is infinite: every rate is finite, the momentum of that face is not, and it is the
  // only face that fails.
  const std::unique_ptr<RatePointFixture> fixture = BuildChannel();
  ASSERT_NE(fixture, nullptr);
  ASSERT_TRUE(ApplyRatePointsAndFaceInertia(*fixture));
  ViscosityArrays& arrays = fixture->buffers().arrays();
  std::uint32_t solved_face = 0;
  while (arrays.face_inertia.data()[solved_face] == 0.0) {
    ++solved_face;
  }
  arrays.face_inertia.data()[solved_face] = std::numeric_limits<double>::infinity();
  const std::optional<pressure::HeldFaceValues<double>> velocity = BuildRandomVelocity(*fixture, 22);
  ASSERT_TRUE(velocity.has_value());
  const PassResult cpu = ComputeOnCpu(*fixture, velocity->values);
  ASSERT_TRUE(cpu.failure.has_value());
  EXPECT_EQ(cpu.failure->error, ViscosityError::kNotFinite);
  EXPECT_EQ(cpu.failure->face_piece_index.value, solved_face);
  EXPECT_EQ(cpu.failure->cell_index.value, grid::kNoIndex);
  CheckReplaysGiveTheCpuResult(*fixture, velocity->values, cpu);
}

TEST(ViscosityPassesInEveryThreadOrder, KeyThatNoItemHolds_IsInternalFault) {
  // A key whose pass is the power lost, whose item is past the count, or whose item has a finite value names no item
  // that failed; FindPassFailureOfKey says so by kInternalFault instead of reporting a failure that did not happen.
  const std::unique_ptr<RatePointFixture> fixture = BuildChannel();
  ASSERT_NE(fixture, nullptr);
  ASSERT_TRUE(ApplyRatePointsAndFaceInertia(*fixture));
  const std::optional<pressure::HeldFaceValues<double>> velocity = BuildRandomVelocity(*fixture, 23);
  ASSERT_TRUE(velocity.has_value());
  ASSERT_FALSE(ComputeOnCpu(*fixture, velocity->values).failure.has_value());
  const ViscosityBuffers& buffers = fixture->buffers();
  const ViscosityArrays& arrays = buffers.arrays();
  const auto point_count = static_cast<std::uint32_t>(buffers.rate_point_count());
  const auto face_place_count = static_cast<std::uint32_t>(ComputeFacePlaceCount(*fixture));
  ViscosityPassCall call;
  call.points = arrays.points.data();
  call.first_point_of_block = arrays.first_point_of_block.data();
  std::vector<double> point_rate(std::max(point_count, 1U), 1.0);
  call.point_rate = point_rate.data();
  call.point_count = point_count;
  call.face_place_count = face_place_count;
  call.block_count = fixture->staggered_grid().counts().cell_blocks;
  std::vector<double> momentum(face_place_count, 1.0);
  call.momentum = momentum.data();
  const std::array<std::uint64_t, 6> keys = {
      ToViscosityFailureKey(kPassPowerBlocks, 0, 0, 1),
      ToViscosityFailureKey(kPassPointRates, point_count, 0, 1),
      ToViscosityFailureKey(kPassPointRates, 0, 0, 1),
      ToViscosityFailureKey(kPassFaceMomentum, face_place_count, 0, 1),
      ToViscosityFailureKey(kPassFaceMomentum, 0, 0, 1),
      kInternalFaultFailureKey,
  };
  for (const std::uint64_t key : keys) {
    EXPECT_EQ(FindPassFailureOfKey(call, key).error, ViscosityError::kInternalFault) << "key " << key;
  }
}

}  // namespace
}  // namespace fluidity::viscosity
