// Symmetric and never negative: the operator of the two passes, K = M + dt E^T W E, on random velocities of a sheared
// channel with one size of cells and with a size change (design 06 section 7).

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <random>

#include "fluidity/base/tree_sum.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/viscosity/rate_points.h"
#include "fluidity/viscosity/testing/rate_point_fixture.h"
#include "fluidity/viscosity/testing/viscosity_scenes.h"
#include "fluidity/viscosity/viscosity_buffers.h"
#include "fluidity/viscosity/viscosity_passes.h"

namespace fluidity::viscosity {
namespace {

// NOLINTBEGIN(readability-function-cognitive-complexity): a test expands one branch for each EXPECT_ macro.

constexpr int kPairCount = 100;

// The dot product of two face arrays: one partial per cell block over its face places in ascending order, then the
// fixed tree over the blocks.
double ComputeDot(const grid::FaceValues<double>& first, const grid::FaceValues<double>& second) {
  return math::TreeSumOf(first.block_count(), [&](std::size_t block) {
    double block_partial = 0.0;
    for (std::size_t place = block * grid::kFacePlacesPerBlock; place < (block + 1) * grid::kFacePlacesPerBlock;
         ++place) {
      block_partial += first.data()[place] * second.data()[place];
    }
    return block_partial;
  });
}

// A generator of a reproducible sequence, from `seed`.
std::mt19937_64 BuildGenerator(std::uint64_t seed) {
  return std::mt19937_64(seed);
}

// Fills every face place of `velocity` with a uniform number in [-1, 1].
void ApplyRandomValues(std::mt19937_64& random, grid::FaceValues<double>& velocity) {
  std::uniform_real_distribution<double> uniform(-1.0, 1.0);
  const std::size_t place_count = std::size_t{velocity.block_count()} * grid::kFacePlacesPerBlock;
  for (std::size_t place = 0; place < place_count; ++place) {
    velocity.data()[place] = uniform(random);
  }
}

void CheckSymmetricAndNeverNegative(testing::SceneLayout layout) {
  const std::unique_ptr<testing::RatePointFixture> fixture = testing::BuildRatePointFixture(
      testing::ShearChannelSettings{.layout = layout, .n = 8, .top_speed = 1.0, .profile = nullptr}
  );
  ASSERT_NE(fixture, nullptr);
  ASSERT_TRUE(BuildRatePoints(fixture->inputs(), fixture->buffers()).has_value());
  ASSERT_TRUE(fixture->face_inertia.has_value());
  grid::FaceValues<double>& face_inertia = fixture->buffers().arrays().face_inertia;
  ASSERT_TRUE(grid::ApplyGridVersion(face_inertia, fixture->staggered_grid()).has_value());
  const std::size_t place_count =
      std::size_t{fixture->staggered_grid().counts().cell_blocks} * grid::kFacePlacesPerBlock;
  for (std::size_t place = 0; place < place_count; ++place) {
    face_inertia.data()[place] = fixture->face_inertia->values.data()[place];
  }

  std::optional<pressure::HeldFaceValues<double>> first =
      pressure::BuildHeldFaceValues<double>(fixture->staggered_grid(), 0.0);
  std::optional<pressure::HeldFaceValues<double>> second =
      pressure::BuildHeldFaceValues<double>(fixture->staggered_grid(), 0.0);
  std::optional<pressure::HeldFaceValues<double>> first_response =
      pressure::BuildHeldFaceValues<double>(fixture->staggered_grid(), 0.0);
  std::optional<pressure::HeldFaceValues<double>> second_response =
      pressure::BuildHeldFaceValues<double>(fixture->staggered_grid(), 0.0);
  ASSERT_TRUE(first.has_value() && second.has_value() && first_response.has_value() && second_response.has_value());

  std::mt19937_64 random = BuildGenerator(18);
  for (int pair = 0; pair < kPairCount; ++pair) {
    ApplyRandomValues(random, first->values);
    ApplyRandomValues(random, second->values);
    ASSERT_TRUE(ComputeMomentumFromVelocity(
                    fixture->buffers(),
                    first->values,
                    nullptr,
                    nullptr,
                    first_response->values,
                    nullptr,
                    nullptr
    )
                    .has_value());
    ASSERT_TRUE(ComputeMomentumFromVelocity(
                    fixture->buffers(),
                    second->values,
                    nullptr,
                    nullptr,
                    second_response->values,
                    nullptr,
                    nullptr
    )
                    .has_value());
    const double first_energy = ComputeDot(first->values, first_response->values);
    const double second_energy = ComputeDot(second->values, second_response->values);
    const double first_with_second = ComputeDot(first->values, second_response->values);
    const double second_with_first = ComputeDot(second->values, first_response->values);
    // K is positive on the solved faces, so each energy is above 0, and by Cauchy-Schwarz |x.Ky| is at most the
    // geometric mean of the two energies: the scale of the symmetry error.
    EXPECT_GT(first_energy, 0.0) << "pair " << pair;
    EXPECT_GT(second_energy, 0.0) << "pair " << pair;
    EXPECT_NEAR(first_with_second, second_with_first, 1e-12 * std::sqrt(first_energy * second_energy))
        << "pair " << pair;
  }
}

TEST(ComputeMomentumFromVelocity, SymmetricAndNeverNegativeOnAChannelOfOneSize) {
  CheckSymmetricAndNeverNegative(testing::SceneLayout::kSameSize);
}

TEST(ComputeMomentumFromVelocity, SymmetricAndNeverNegativeOnAChannelWithASizeChange) {
  CheckSymmetricAndNeverNegative(testing::SceneLayout::kSizeChange);
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::viscosity
