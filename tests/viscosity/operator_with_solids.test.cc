// The viscous operator K = M + dt E^T W E on every unknown of a scene with a near material face and a free solid: it is
// symmetric and positive on random vectors of the liquid faces, the near face and the solid's six numbers, and the
// velocity solve finds the vector that it maps to a random momentum (design 06 section 7).

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <expected>
#include <iostream>
#include <memory>
#include <random>
#include <utility>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/tree_sum.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/viscosity/testing/rate_point_fixture.h"
#include "fluidity/viscosity/testing/viscosity_scenes.h"
#include "fluidity/viscosity/velocity_solve.h"
#include "fluidity/viscosity/viscosity_buffers.h"
#include "fluidity/viscosity/viscosity_error.h"
#include "fluidity/viscosity/viscosity_passes.h"

namespace fluidity::viscosity {
namespace {

// NOLINTBEGIN(readability-function-cognitive-complexity): a test expands one branch for each EXPECT_ macro.

constexpr int kPairCount = 100;
constexpr int kSolveCount = 20;
constexpr double kViscosity = 50.0;  // Pa s.

// One vector over every unknown of the scene: the face places, the near material face and the free solid's six numbers.
struct Unknowns {
  std::unique_ptr<pressure::HeldFaceValues<double>> faces;
  Buffer<double> material_faces;
  Buffer<double> free_solids;
};

std::expected<Unknowns, BufferError> BuildUnknowns(const testing::RatePointFixture& fixture) {
  Unknowns unknowns;
  unknowns.faces = pressure::BuildHeldFaceValuesOnHeap<double>(fixture.staggered_grid(), 0.0);
  std::expected<Buffer<double>, BufferError> material_faces =
      BuildBuffer<double>(RunOn::kCpu, static_cast<std::size_t>(fixture.buffers().material_face_count()));
  std::expected<Buffer<double>, BufferError> free_solids =
      BuildBuffer<double>(RunOn::kCpu, 6 * static_cast<std::size_t>(fixture.buffers().free_solid_count()));
  if (unknowns.faces == nullptr) {
    return std::unexpected(BufferError::kOutOfMemory);
  }
  if (!material_faces.has_value()) {
    return std::unexpected(material_faces.error());
  }
  if (!free_solids.has_value()) {
    return std::unexpected(free_solids.error());
  }
  unknowns.material_faces = std::move(*material_faces);
  unknowns.free_solids = std::move(*free_solids);
  return unknowns;
}

// Fills every unknown with a uniform number in [-1, 1], the face places included: a given face holds a number that the
// operator does not use.
void ApplyRandomValues(std::mt19937_64& random, Unknowns& unknowns) {
  std::uniform_real_distribution<double> uniform(-1.0, 1.0);
  const std::size_t place_count = std::size_t{unknowns.faces->values.block_count()} * grid::kFacePlacesPerBlock;
  for (std::size_t place = 0; place < place_count; ++place) {
    unknowns.faces->values.data()[place] = uniform(random);
  }
  for (std::size_t face = 0; face < unknowns.material_faces.size(); ++face) {
    unknowns.material_faces.data()[face] = uniform(random);
  }
  for (std::size_t value = 0; value < unknowns.free_solids.size(); ++value) {
    unknowns.free_solids.data()[value] = uniform(random);
  }
}

// The dot product of two vectors over every unknown: the cell blocks' partials by the tree, then the near faces by the
// tree, then the solids by the tree, added in that order.
double ComputeDot(const Unknowns& first, const Unknowns& second) {
  const double face_dot = math::TreeSumOf(first.faces->values.block_count(), [&](std::size_t block) {
    double block_partial = 0.0;
    for (std::size_t place = block * grid::kFacePlacesPerBlock; place < (block + 1) * grid::kFacePlacesPerBlock;
         ++place) {
      block_partial += first.faces->values.data()[place] * second.faces->values.data()[place];
    }
    return block_partial;
  });
  const double material_dot = math::TreeSumOf(first.material_faces.size(), [&](std::size_t face) {
    return first.material_faces.data()[face] * second.material_faces.data()[face];
  });
  const double solid_dot = math::TreeSumOf(first.free_solids.size(), [&](std::size_t value) {
    return first.free_solids.data()[value] * second.free_solids.data()[value];
  });
  return (face_dot + material_dot) + solid_dot;
}

std::expected<void, ViscosityFailure>
ApplyOperator(const testing::RatePointFixture& fixture, Unknowns& input, Unknowns& output) {
  return ComputeMomentumFromVelocity(
      fixture.buffers(),
      input.faces->values,
      &input.material_faces,
      &input.free_solids,
      output.faces->values,
      &output.material_faces,
      &output.free_solids
  );
}

std::unique_ptr<testing::RatePointFixture> BuildFixture() {
  std::unique_ptr<testing::RatePointFixture> fixture =
      testing::BuildRatePointFixture(testing::CoupledTermsSceneSettings{});
  if (fixture == nullptr) {
    return nullptr;
  }
  testing::ApplyLiquidViscosity(*fixture, kViscosity);
  if (!testing::ApplyRatePointsAndWorkArrays(*fixture).has_value()) {
    return nullptr;
  }
  return fixture;
}

// K is symmetric: x . K y = y . K x, and positive: x . K x > 0. The scale of the symmetry error is the geometric mean
// of the two energies, which bounds |x . K y| by Cauchy-Schwarz. The vectors have every kind of unknown, so a term that
// the near face or the solid leaves out of one of the two passes (the point pass reads w and R xi, the face pass gives
// w its terms and the solid its R^T times the rates) shows as an asymmetry.
TEST(ComputeMomentumFromVelocity, SymmetricWithMaterialAndSolids) {
  const std::unique_ptr<testing::RatePointFixture> fixture = BuildFixture();
  ASSERT_NE(fixture, nullptr);
  ASSERT_EQ(fixture->buffers().material_face_count(), 1);
  ASSERT_EQ(fixture->buffers().free_solid_count(), 1);
  std::expected<Unknowns, BufferError> first = BuildUnknowns(*fixture);
  std::expected<Unknowns, BufferError> second = BuildUnknowns(*fixture);
  std::expected<Unknowns, BufferError> first_response = BuildUnknowns(*fixture);
  std::expected<Unknowns, BufferError> second_response = BuildUnknowns(*fixture);
  ASSERT_TRUE(first.has_value() && second.has_value() && first_response.has_value() && second_response.has_value());

  std::mt19937_64 random(28);  // NOLINT(bugprone-random-generator-seed): the fixed seed is the point.
  double largest_cross_term_ratio = 0.0;
  for (int pair = 0; pair < kPairCount; ++pair) {
    ApplyRandomValues(random, *first);
    ApplyRandomValues(random, *second);
    ASSERT_TRUE(ApplyOperator(*fixture, *first, *first_response).has_value());
    ASSERT_TRUE(ApplyOperator(*fixture, *second, *second_response).has_value());
    const double first_energy = ComputeDot(*first, *first_response);
    const double second_energy = ComputeDot(*second, *second_response);
    const double first_with_second = ComputeDot(*first, *second_response);
    const double second_with_first = ComputeDot(*second, *first_response);
    EXPECT_GT(first_energy, 0.0) << "pair " << pair;
    EXPECT_GT(second_energy, 0.0) << "pair " << pair;
    const double scale = std::sqrt(first_energy * second_energy);
    EXPECT_NEAR(first_with_second, second_with_first, 1e-12 * scale) << "pair " << pair;
    // The cross term of at least one pair is not small against the energies: the test would pass trivially if every
    // pair gave 0.
    largest_cross_term_ratio = std::max(largest_cross_term_ratio, std::abs(first_with_second) / scale);
  }
  EXPECT_GT(largest_cross_term_ratio, 1e-3);
}

// The solve finds x with K x = b for random b over every unknown: the true error is within the tolerance, and the count
// of iterations (printed) is near the 18 unknowns' at most.
TEST(SolveVelocity, RandomMomentumWithNearFaceAndPlate_ReachesTheTolerance) {
  const std::unique_ptr<testing::RatePointFixture> fixture = BuildFixture();
  ASSERT_NE(fixture, nullptr);
  std::expected<Unknowns, BufferError> momentum = BuildUnknowns(*fixture);
  std::expected<Unknowns, BufferError> velocity = BuildUnknowns(*fixture);
  std::expected<Unknowns, BufferError> product = BuildUnknowns(*fixture);
  ASSERT_TRUE(momentum.has_value() && velocity.has_value() && product.has_value());
  const ViscosityArrays& arrays = fixture->buffers().arrays();
  const std::size_t place_count = std::size_t{momentum->faces->values.block_count()} * grid::kFacePlacesPerBlock;

  std::mt19937_64 random(29);  // NOLINT(bugprone-random-generator-seed): the fixed seed is the point.
  int largest_iteration_count = 0;
  const VelocitySolveSettings settings;
  for (int solve = 0; solve < kSolveCount; ++solve) {
    ApplyRandomValues(random, *momentum);
    // A given face holds no momentum that the solve reads; the operator gives it 0, which the comparison below reads.
    for (std::size_t place = 0; place < place_count; ++place) {
      if (arrays.face_inertia.data()[place] == 0.0) {
        momentum->faces->values.data()[place] = 0.0;
      }
    }
    const std::expected<VelocitySolveReport, ViscosityFailure> report = SolveVelocity(
        fixture->buffers(),
        settings,
        momentum->faces->values,
        &momentum->material_faces,
        &momentum->free_solids,
        velocity->faces->values,
        &velocity->material_faces,
        &velocity->free_solids
    );
    ASSERT_TRUE(report.has_value()) << "solve " << solve << " error " << static_cast<int>(report.error().error);
    largest_iteration_count = std::max(largest_iteration_count, report->iteration_count);
    // K x with the velocity the solve wrote, against the momentum, at every solved unknown.
    ASSERT_TRUE(ApplyOperator(*fixture, *velocity, *product).has_value());
    double largest_momentum = 0.0;
    double largest_error = 0.0;
    for (std::size_t place = 0; place < place_count; ++place) {
      largest_momentum = std::max(largest_momentum, std::abs(momentum->faces->values.data()[place]));
      largest_error = std::max(
          largest_error,
          std::abs(momentum->faces->values.data()[place] - product->faces->values.data()[place])
      );
    }
    largest_momentum = std::max(largest_momentum, std::abs(momentum->material_faces.data()[0]));
    largest_error =
        std::max(largest_error, std::abs(momentum->material_faces.data()[0] - product->material_faces.data()[0]));
    for (std::size_t value = 0; value < 6; ++value) {
      largest_momentum = std::max(largest_momentum, std::abs(momentum->free_solids.data()[value]));
      largest_error =
          std::max(largest_error, std::abs(momentum->free_solids.data()[value] - product->free_solids.data()[value]));
    }
    EXPECT_LE(largest_error, 1e-10 * largest_momentum) << "solve " << solve;
  }
  std::cout << "inner solve iterations, most over " << kSolveCount << " random momenta: " << largest_iteration_count
            << "\n";
  EXPECT_LE(largest_iteration_count, 30);
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::viscosity
