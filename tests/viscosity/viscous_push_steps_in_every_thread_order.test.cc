// Functional test: the viscous push on the solids, run as the GPU runs it, gives what the CPU gives.
//
// The GPU half of the push is two thin loops over the per-item steps of viscosity/viscous_push_steps.h: one thread for
// each cell block adds its points into its partials, and one thread for each of the six numbers of each solid takes
// the tree sum of that number's partials in block order. This test replays both loops on the CPU, thread by thread, in
// launch order and in reverse, with the GPU's own number of threads and with 7 threads that each take several items,
// on partials that start at -1. It compares the words of the push with what ComputeViscousPushOnSolidsOnValues gives
// on the CPU, and the failure the replay finds again from the smallest key with the failure the CPU gives, for a
// velocity that is NaN at every face place.
//
// The scene has a free plate and a blob, so the rate points store a solid and a block's partials hold sums that the
// order of the blocks changes. The steps are the code the CPU push also runs, so a GPU half that drops or wrongly
// indexes its own copy of a pointer does not show here: only the GPU test checks that.
//
// Which wrong GPU half each test rejects: a block that does not zero its partials gives the -1 start in the push; a
// partial that is a running sum over the blocks gives other bits; a failure that is the first to finish instead of the
// smallest key gives another failure in the reverse order; a key that does not order a rate before a value gives the
// value failure where the CPU gives the rate failure.

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/testing/thread_replay.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/viscosity/rate_points.h"
#include "fluidity/viscosity/testing/rate_point_fixture.h"
#include "fluidity/viscosity/testing/viscosity_scenes.h"
#include "fluidity/viscosity/viscosity_buffers.h"
#include "fluidity/viscosity/viscosity_error.h"
#include "fluidity/viscosity/viscosity_pass_steps.h"
#include "fluidity/viscosity/viscosity_status_record.h"
#include "fluidity/viscosity/viscous_push.h"
#include "fluidity/viscosity/viscous_push_steps.h"
#include "fluidity/viscosity/viscous_solid_types.h"

namespace fluidity::viscosity {
namespace {

using testing::RatePointFixture;

// The threads of a replay: the GPU's own number (0), and 7, so that each thread takes several items.
constexpr std::size_t kSmallThreadCount = 7;

// The push array holds every solid of the scene.
constexpr std::size_t kAllSolids = std::numeric_limits<std::size_t>::max();

// The push or its failure.
struct PushResult {
  std::optional<ViscosityFailure> failure;
  std::vector<std::uint64_t> push_words;
};

std::uint64_t ToWord(double value) {
  return std::bit_cast<std::uint64_t>(value);
}

// What a scene with a free plate needs for the push: its near faces' velocities and its free solids' motion.
struct SceneRecords {
  std::vector<double> material_face_velocity;
  std::vector<double> free_solid_motion;
};

SceneRecords FindRecordsOf(const RatePointFixture& fixture) {
  SceneRecords records;
  for (const ViscousMaterialFace& face : fixture.scene->material_faces) {
    records.material_face_velocity.push_back(face.velocity_before_pressure);
  }
  records.free_solid_motion = fixture.scene->free_solid_motion_before_pressure;
  return records;
}

// A velocity bound to the grid of `fixture`: `value` at every face place, or a ramp of the place when `value` is 0.
std::optional<pressure::HeldFaceValues<double>> BuildVelocity(const RatePointFixture& fixture, double value) {
  std::optional<pressure::HeldFaceValues<double>> velocity =
      pressure::BuildHeldFaceValues<double>(fixture.staggered_grid(), value);
  if (!velocity.has_value() || value != 0.0) {
    return velocity;
  }
  const std::size_t face_places =
      std::size_t{fixture.staggered_grid().counts().cell_blocks} * grid::kFacePlacesPerBlock;
  for (std::size_t place = 0; place < face_places; ++place) {
    velocity->values.data()[place] = 0.01 * static_cast<double>((place * 7) % 13) - 0.05;
  }
  return velocity;
}

PushResult ComputeOnCpu(
    RatePointFixture& fixture,
    const grid::FaceValues<double>& velocity,
    const SceneRecords& records,
    std::size_t held_solid_count = kAllSolids
) {
  PushResult result;
  std::vector<ViscousPushOnSolid> push(std::min(held_solid_count, fixture.scene->solids.size()));
  const std::expected<void, ViscosityFailure> found = ComputeViscousPushOnSolidsOnValues(
      fixture.buffers(),
      velocity,
      records.material_face_velocity,
      records.free_solid_motion,
      push
  );
  if (!found.has_value()) {
    result.failure = found.error();
    return result;
  }
  for (const ViscousPushOnSolid& solid : push) {
    for (const double number :
         {solid.push.x, solid.push.y, solid.push.z, solid.turning_push.x, solid.turning_push.y, solid.turning_push.z}) {
      result.push_words.push_back(ToWord(number));
    }
  }
  return result;
}

PushResult ComputeOnReplay(
    RatePointFixture& fixture,
    const grid::FaceValues<double>& velocity,
    const SceneRecords& records,
    grid::ReplayLaunch launch,
    std::size_t held_solid_count = kAllSolids
) {
  PushResult result;
  const ViscosityBuffers& buffers = fixture.buffers();
  const ViscosityArrays& arrays = buffers.arrays();
  ViscosityPassCall call;
  call.points = arrays.points.data();
  call.coefficients = arrays.coefficients.data();
  call.first_point_of_block = arrays.first_point_of_block.data();
  call.velocity = velocity.data();
  call.material_face_velocity =
      records.material_face_velocity.empty() ? nullptr : records.material_face_velocity.data();
  call.free_solid_motion = records.free_solid_motion.empty() ? nullptr : records.free_solid_motion.data();
  call.solid_index_of_point = arrays.solid_index_of_point.data();
  call.solid_point_coefficients = arrays.solid_point_coefficients.data();
  call.free_solid_entries = arrays.free_solid_entries.data();
  call.free_solid_count = static_cast<std::uint32_t>(buffers.free_solid_count());
  call.step_duration = buffers.rate_point_step_duration();
  call.point_count = static_cast<std::uint32_t>(buffers.rate_point_count());
  call.block_count = arrays.cell_viscosity.block_count();
  call.solid_stride = static_cast<std::uint32_t>(buffers.settings().max_solids);
  const auto solid_count = static_cast<std::uint32_t>(fixture.scene->solids.size());
  call.push_solid_count = static_cast<std::int32_t>(std::min<std::size_t>(held_solid_count, solid_count));
  std::vector<double> partials(std::size_t{call.block_count} * call.solid_stride * kPushValuesOfSolid, -1.0);
  std::vector<double> push_values(std::size_t{solid_count} * kPushValuesOfSolid, -1.0);

  std::uint64_t smallest_key = kNoFailureKey;
  const std::size_t block_length = std::size_t{call.solid_stride} * kPushValuesOfSolid;
  grid::ApplyEveryThreadOfLaunch(call.block_count, launch, [&](std::size_t index) {
    const std::uint64_t key =
        ApplyPushBlockAt(call, static_cast<std::uint32_t>(index), partials.data() + (index * block_length));
    smallest_key = std::min(smallest_key, key);
    return true;
  });
  grid::ApplyEveryThreadOfLaunch(std::size_t{solid_count} * kPushValuesOfSolid, launch, [&](std::size_t index) {
    const std::uint64_t key =
        ApplyPushValueAt(call, partials.data(), push_values.data(), static_cast<std::uint32_t>(index));
    smallest_key = std::min(smallest_key, key);
    return true;
  });
  if (smallest_key != kNoFailureKey) {
    result.failure = FindPushFailureOfKey(call, partials.data(), smallest_key);
    return result;
  }
  for (const double number : push_values) {
    result.push_words.push_back(ToWord(number));
  }
  return result;
}

std::unique_ptr<RatePointFixture> BuildCoupledTerms() {
  return testing::BuildRatePointFixture(testing::CoupledTermsSceneSettings{});
}

// The push of every solid on a ramp velocity, in every launch order, equals the CPU's words.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
void CheckRampVelocityGivesTheCpuWords(std::unique_ptr<RatePointFixture> fixture) {
  ASSERT_NE(fixture, nullptr);
  ASSERT_TRUE(BuildRatePoints(fixture->inputs(), fixture->buffers()).has_value());
  const SceneRecords records = FindRecordsOf(*fixture);
  std::optional<pressure::HeldFaceValues<double>> velocity = BuildVelocity(*fixture, 0.0);
  ASSERT_TRUE(velocity.has_value());
  const PushResult cpu = ComputeOnCpu(*fixture, velocity->values, records);
  ASSERT_FALSE(cpu.failure.has_value());
  ASSERT_FALSE(cpu.push_words.empty());
  EXPECT_TRUE(std::ranges::any_of(cpu.push_words, [](std::uint64_t word) {
    return word != 0 && word != ToWord(-0.0);
  }));
  for (const grid::LaunchOrder order : grid::kLaunchOrders) {
    for (const std::size_t thread_count : {std::size_t{0}, kSmallThreadCount}) {
      const PushResult replayed =
          ComputeOnReplay(*fixture, velocity->values, records, {.order = order, .thread_count = thread_count});
      ASSERT_FALSE(replayed.failure.has_value());
      EXPECT_EQ(replayed.push_words, cpu.push_words);
    }
  }
}

TEST(ViscousPushStepsInEveryThreadOrder, RampVelocity_GivesTheCpuWordsWhateverTheOrder) {
  CheckRampVelocityGivesTheCpuWords(BuildCoupledTerms());
}

// Two free boxes: the push on each, from partials of the same blocks, in block order.
TEST(ViscousPushStepsInEveryThreadOrder, RampVelocityOnTwoFreeBoxes_GivesTheCpuWordsWhateverTheOrder) {
  CheckRampVelocityGivesTheCpuWords(testing::BuildRatePointFixture(testing::BuildTwoFreeBoxesSettings()));
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ViscousPushStepsInEveryThreadOrder, NanVelocity_GivesTheCpuFailureWhateverTheOrder) {
  const std::unique_ptr<RatePointFixture> fixture = BuildCoupledTerms();
  ASSERT_NE(fixture, nullptr);
  ASSERT_TRUE(BuildRatePoints(fixture->inputs(), fixture->buffers()).has_value());
  const SceneRecords records = FindRecordsOf(*fixture);
  std::optional<pressure::HeldFaceValues<double>> velocity =
      BuildVelocity(*fixture, std::numeric_limits<double>::quiet_NaN());
  ASSERT_TRUE(velocity.has_value());
  const PushResult cpu = ComputeOnCpu(*fixture, velocity->values, records);
  ASSERT_TRUE(cpu.failure.has_value());
  EXPECT_EQ(cpu.failure->error, ViscosityError::kNotFinite);
  for (const grid::LaunchOrder order : grid::kLaunchOrders) {
    for (const std::size_t thread_count : {std::size_t{0}, kSmallThreadCount}) {
      const PushResult replayed =
          ComputeOnReplay(*fixture, velocity->values, records, {.order = order, .thread_count = thread_count});
      ASSERT_TRUE(replayed.failure.has_value());
      EXPECT_EQ(replayed.failure->error, cpu.failure->error);
      EXPECT_EQ(replayed.failure->cell_index.value, cpu.failure->cell_index.value);
      EXPECT_EQ(ToWord(replayed.failure->magnitude), ToWord(cpu.failure->magnitude));
    }
  }
}

// An array that does not hold the solid a rate point stores: kBadInput, before any number, whatever the launch order
// and the rate that a later point has (the first launch checks the span first, as the CPU does).
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ViscousPushStepsInEveryThreadOrder, ArrayWithoutTheStoredSolid_IsBadInputWhateverTheOrder) {
  const std::unique_ptr<RatePointFixture> fixture = BuildCoupledTerms();
  ASSERT_NE(fixture, nullptr);
  ASSERT_TRUE(BuildRatePoints(fixture->inputs(), fixture->buffers()).has_value());
  const SceneRecords records = FindRecordsOf(*fixture);
  // A velocity that is not finite: without the span check the failure would be kNotFinite.
  std::optional<pressure::HeldFaceValues<double>> velocity =
      BuildVelocity(*fixture, std::numeric_limits<double>::quiet_NaN());
  ASSERT_TRUE(velocity.has_value());
  const ViscosityArrays& arrays = fixture->buffers().arrays();
  std::int32_t largest_stored_solid = -1;
  for (std::int32_t point = 0; point < fixture->buffers().rate_point_count(); ++point) {
    largest_stored_solid = std::max(largest_stored_solid, arrays.solid_index_of_point.data()[point]);
  }
  ASSERT_GE(largest_stored_solid, 1);
  const auto held_solid_count = static_cast<std::size_t>(largest_stored_solid);
  const PushResult cpu = ComputeOnCpu(*fixture, velocity->values, records, held_solid_count);
  ASSERT_TRUE(cpu.failure.has_value());
  EXPECT_EQ(cpu.failure->error, ViscosityError::kBadInput);
  for (const grid::LaunchOrder order : grid::kLaunchOrders) {
    for (const std::size_t thread_count : {std::size_t{0}, kSmallThreadCount}) {
      const PushResult replayed = ComputeOnReplay(
          *fixture,
          velocity->values,
          records,
          {.order = order, .thread_count = thread_count},
          held_solid_count
      );
      ASSERT_TRUE(replayed.failure.has_value());
      EXPECT_EQ(replayed.failure->error, ViscosityError::kBadInput);
    }
  }
}

TEST(FindPushFailureOfKey, KeyNoItemHolds_IsInternalFault) {
  ViscosityPassCall call;
  call.solid_stride = 1;
  const ViscosityFailure failure =
      FindPushFailureOfKey(call, nullptr, ToViscosityFailureKey(kPassPushValue + 5, 0, 0, 1));
  EXPECT_EQ(failure.error, ViscosityError::kInternalFault);
}

}  // namespace
}  // namespace fluidity::viscosity
