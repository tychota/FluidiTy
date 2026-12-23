// The velocity solve with near material faces and free solids: the steps of the 6 x 6 block of a free solid on hand
// numbers, and the solve on the scene of the dense reference (testing/coupled_terms_reference.h), one step against the
// dense matrices.

#include "fluidity/viscosity/velocity_solve.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/viscosity/deformation_rate.h"
#include "fluidity/viscosity/testing/coupled_terms_reference.h"
#include "fluidity/viscosity/testing/rate_point_fixture.h"
#include "fluidity/viscosity/testing/viscosity_scenes.h"
#include "fluidity/viscosity/velocity_solve_steps.h"
#include "fluidity/viscosity/viscosity_buffers.h"
#include "fluidity/viscosity/viscosity_error.h"

namespace fluidity::viscosity {
namespace {

// NOLINTBEGIN(readability-function-cognitive-complexity): a test expands one branch for each EXPECT_ macro.

constexpr double kViscosity = 50.0;  // Pa s, the liquid of the scene.
constexpr int kBlockSize = 6;
constexpr int kBlockLength = 36;

std::size_t ToIndex(int value) {
  return static_cast<std::size_t>(value);
}

// ---- The steps of a free solid's 6 x 6 block, on hand numbers ----

// A lower factor with integer entries and nonzero diagonal, by matrix row, and the block it gives: L L^T, whose entries
// are integers too, so the factor and the solves are exact in floating point. Matrix row 3 of L L^T, for one, is L(3,
// 0) L(0, .) + L(3, 2) L(2, .) + L(3, 3) L(3, .) with the matrix rows of L.
constexpr std::array<double, kBlockLength> kHandFactor = {
    2, 0, 0, 0, 0, 0,  //
    1, 2, 0, 0, 0, 0,  //
    0, 1, 1, 0, 0, 0,  //
    1, 0, 1, 3, 0, 0,  //
    0, 2, 0, 1, 2, 0,  //
    1, 1, 0, 0, 1, 1,  //
};
constexpr std::array<double, kBlockLength> kHandBlock = {
    4, 2, 0, 2,  0, 2,  //
    2, 5, 2, 1,  4, 3,  //
    0, 2, 2, 1,  2, 1,  //
    2, 1, 1, 11, 3, 1,  //
    0, 4, 2, 3,  9, 4,  //
    2, 3, 1, 1,  4, 4,  //
};

// The block that is the product L L^T of `factor`, computed in the test (a check of the hand block above).
std::array<double, kBlockLength> ComputeProductOfFactor(const std::array<double, kBlockLength>& factor) {
  std::array<double, kBlockLength> block{};
  for (int matrix_row = 0; matrix_row < kBlockSize; ++matrix_row) {
    for (int column = 0; column < kBlockSize; ++column) {
      double entry = 0.0;
      for (int inner = 0; inner < kBlockSize; ++inner) {
        entry += factor[ToIndex((kBlockSize * matrix_row) + inner)] * factor[ToIndex((kBlockSize * column) + inner)];
      }
      block[ToIndex((kBlockSize * matrix_row) + column)] = entry;
    }
  }
  return block;
}

TEST(ComputeFreeSolidFactor, HandBlockOfIntegers_GivesTheHandFactorExactly) {
  ASSERT_EQ(ComputeProductOfFactor(kHandFactor), kHandBlock);
  std::array<double, kBlockLength> factor{};
  factor.fill(-7.0);  // The entries above the diagonal must be written as 0.
  double failed_pivot = 0.0;
  EXPECT_EQ(ComputeFreeSolidFactor(kHandBlock.data(), factor.data(), &failed_pivot), -1);
  EXPECT_EQ(factor, kHandFactor);
  EXPECT_EQ(failed_pivot, 0.0);
}

TEST(ComputeFreeSolidFactor, PivotNotAboveZero_ReturnsTheMatrixRow) {
  std::array<double, kBlockLength> block = kHandBlock;
  std::array<double, kBlockLength> factor{};
  double failed_pivot = 0.0;
  // Matrix row 2: the pivot is 2 - 1 = 1 now; lower the entry to 1 and it is 1 - 1 = 0.
  block[ToIndex((kBlockSize * 2) + 2)] = 1.0;
  EXPECT_EQ(ComputeFreeSolidFactor(block.data(), factor.data(), &failed_pivot), 2);
  EXPECT_EQ(failed_pivot, 0.0);
  block[ToIndex((kBlockSize * 2) + 2)] = -3.0;
  EXPECT_EQ(ComputeFreeSolidFactor(block.data(), factor.data(), &failed_pivot), 2);
  EXPECT_EQ(failed_pivot, -4.0);
  block = kHandBlock;
  block[0] = std::numeric_limits<double>::quiet_NaN();
  EXPECT_EQ(ComputeFreeSolidFactor(block.data(), factor.data(), &failed_pivot), 0);
  EXPECT_TRUE(std::isnan(failed_pivot));
}

// The scaled error of a free solid is the error times the inverse of the WHOLE block. The hand block has large
// off-diagonal entries, so the error that the block gives to a unit direction is far from its diagonal's.
TEST(ApplyFreeSolidFactor, ErrorOfAHandDirection_IsThatDirectionNotTheErrorOverTheDiagonal) {
  const std::array<double, 6> direction = {1, -2, 3, 0, 1, 2};
  std::array<double, 6> error{};
  for (int matrix_row = 0; matrix_row < kBlockSize; ++matrix_row) {
    for (int column = 0; column < kBlockSize; ++column) {
      error[ToIndex(matrix_row)] +=
          kHandBlock[ToIndex((kBlockSize * matrix_row) + column)] * direction[ToIndex(column)];
    }
  }
  std::array<double, 6> scaled_error{};
  ApplyFreeSolidFactor(kHandFactor.data(), error.data(), scaled_error.data());
  EXPECT_EQ(scaled_error, direction);
  // The diagonal alone does not give the direction: this is what the preconditioner must not be.
  double largest_difference = 0.0;
  for (int value = 0; value < kBlockSize; ++value) {
    const double over_diagonal = error[ToIndex(value)] / kHandBlock[ToIndex((kBlockSize * value) + value)];
    largest_difference = std::max(largest_difference, std::abs(over_diagonal - direction[ToIndex(value)]));
  }
  EXPECT_GT(largest_difference, 0.5);
}

TEST(ComputeIsBlockSymmetric, MirrorEntriesEqualToTheBit_IsSymmetric) {
  std::array<double, kBlockLength> block = kHandBlock;
  EXPECT_TRUE(ComputeIsBlockSymmetric(block.data()));
  block[ToIndex((kBlockSize * 4) + 1)] = std::nextafter(block[ToIndex((kBlockSize * 4) + 1)], 100.0);
  EXPECT_FALSE(ComputeIsBlockSymmetric(block.data()));
  // A NaN in a pair of mirror entries is not equal to itself, so the pair is not symmetric.
  block = kHandBlock;
  block[ToIndex((kBlockSize * 5) + 2)] = std::numeric_limits<double>::quiet_NaN();
  block[ToIndex((kBlockSize * 2) + 5)] = std::numeric_limits<double>::quiet_NaN();
  EXPECT_FALSE(ComputeIsBlockSymmetric(block.data()));
}

// Three points: 0 and 1 in cell block 0, 2 in cell block 1. Points 0 and 2 store solid entry 7, point 1 stores entry 3.
// The entry (matrix row 0, column 1) of solid 7 is the mass entry 0.5 plus, over the cell blocks in the tree, block 0's
// partial (point 0: R in matrix row 0 times R in column 1 = 2 x 3 = 6) and block 1's (point 2: 4 x 5 = 20): 0.5 + (6
// + 20) = 26.5. Point 1 is another solid's.
TEST(ComputeFreeSolidBlockEntry, TwoPointsOfTheSolidInTwoCellBlocks_IsMassPlusTheTreeOfTheBlockPartials) {
  const std::array<std::int32_t, 3> solid_index_of_point = {7, 3, 7};
  const std::array<double, 18> coefficients = {
      2,
      3,
      0,
      0,
      0,
      0,  //
      9,
      9,
      9,
      9,
      9,
      9,  //
      4,
      5,
      0,
      0,
      0,
      0,  //
  };
  const std::array<std::uint32_t, 3> first_point_of_block = {0, 2, 3};
  const SolidPointCoefficients points = {
      .solid_index_of_point = solid_index_of_point.data(),
      .coefficients = coefficients.data(),
      .first_point_of_block = first_point_of_block.data(),
      .block_count = 2,
  };
  EXPECT_EQ(ComputeFreeSolidBlockEntry(points, 7, 0.5, 0, 1), 0.5 + (6.0 + 20.0));
  // The solid 3's block: point 1 alone, 9 x 9 = 81.
  EXPECT_EQ(ComputeFreeSolidBlockEntry(points, 3, 0.0, 2, 4), 81.0);
  // A solid no point stores: the mass entry alone.
  EXPECT_EQ(ComputeFreeSolidBlockEntry(points, 5, 1.25, 1, 1), 1.25);
}

// A block partial that holds 1e16 and then 1 and 1 adds them one by one, and the partials of the cell blocks are added
// by the tree: with four cell blocks of one point each, with products 1e16, 0, 1 and 1 the tree gives (1e16 + 0) + (1 +
// 1) = 1e16 + 2, a running sum 1e16.
TEST(ComputeFreeSolidBlockEntry, FourCellBlocks_AreAddedByTheTreeNotByARunningSum) {
  const std::array<std::int32_t, 4> solid_index_of_point = {1, 1, 1, 1};
  const std::array<double, 24> coefficients = {
      1e16, 1, 0, 0, 0, 0,  //
      0,    1, 0, 0, 0, 0,  //
      1,    1, 0, 0, 0, 0,  //
      1,    1, 0, 0, 0, 0,  //
  };
  const std::array<std::uint32_t, 5> first_point_of_block = {0, 1, 2, 3, 4};
  const SolidPointCoefficients points = {
      .solid_index_of_point = solid_index_of_point.data(),
      .coefficients = coefficients.data(),
      .first_point_of_block = first_point_of_block.data(),
      .block_count = 4,
  };
  // Matrix row 0 and column 1: the products are 1e16 x 1, 0 x 1, 1 x 1 and 1 x 1.
  EXPECT_EQ(ComputeFreeSolidBlockEntry(points, 1, 0.0, 0, 1), 1e16 + 2.0);
}

TEST(ComputeMaterialFaceDot, FourFaces_AreAddedByTheTreeNotByARunningSum) {
  const std::array<double, 4> first = {1e16, 0.0, 1.0, 1.0};
  const std::array<double, 4> second = {1.0, 1.0, 1.0, 1.0};
  EXPECT_EQ(ComputeMaterialFaceDot(first.data(), second.data(), 4), 1e16 + 2.0);
  EXPECT_EQ(ComputeMaterialFaceDot(first.data(), second.data(), 0), 0.0);
}

// Six products of a solid are added in ascending order from +0.0: {1e16, 1, 1} gives 1e16 (each 1 is lost), where the
// sum of the last two first would give 1e16 + 2. The solids are then added by the tree.
TEST(ComputeFreeSolidDot, SixProductsInOrderThenTheTreeOverTheSolids) {
  std::array<double, 24> first{};
  first[0] = 1e16;
  first[1] = 1.0;
  first[2] = 1.0;
  first[ToIndex(6 * 2)] = 1.0;
  first[ToIndex(6 * 3)] = 1.0;
  std::array<double, 24> second{};
  second.fill(1.0);
  EXPECT_EQ(ComputeFreeSolidDot(first.data(), second.data(), 1), 1e16);
  // Four solids: the partials are 1e16, 0 (the second solid's first is 0 for all six), 1 and 1: (1e16 + 0) + (1 + 1).
  for (std::size_t value = 6; value < 12; ++value) {
    first[value] = 0.0;
  }
  EXPECT_EQ(ComputeFreeSolidDot(first.data(), second.data(), 4), 1e16 + 2.0);
}

// ---- The solve on the scene of the dense reference ----

// The 2 x 2 x 2 scene of the reference with its near face and its free plate, the rate points built, and the arrays of
// a solve: the 18 unknowns are the 11 liquid faces, the near face and the six numbers of the plate.
struct CoupledScene {
  std::unique_ptr<testing::RatePointFixture> fixture;
  CoupledTermsReference reference;
  std::array<std::uint32_t, kInteriorFaceCount> face_place{};  // Of each liquid face unknown.
  std::unique_ptr<pressure::HeldFaceValues<double>> momentum;
  std::unique_ptr<pressure::HeldFaceValues<double>> velocity;
  Buffer<double> material_momentum;
  Buffer<double> material_velocity;
  Buffer<double> solid_momentum;
  Buffer<double> solid_motion;
};

// The axis of a face of the scene from its centre: the coordinate on a lattice plane of 0.1 m.
int FindFaceAxisOfCentre(Vec3 centre) {
  const auto is_on_plane = [](double coordinate) {
    const double cells = coordinate / 0.1;
    return std::abs(cells - std::round(cells)) < 1e-9;
  };
  if (is_on_plane(centre.x)) {
    return 0;
  }
  return is_on_plane(centre.y) ? 1 : 2;
}

// The face place with a face piece (face inertia above 0) whose centre is `centre` on `axis`; kNoIndex when none.
std::uint32_t FindSolvedFacePlaceAt(const CoupledScene& scene, Vec3 centre) {
  const grid::GridTables tables = scene.fixture->staggered_grid().tables(RunOn::kCpu);
  const ViscosityArrays& arrays = scene.fixture->buffers().arrays();
  const std::uint32_t place_count = tables.block_count * static_cast<std::uint32_t>(grid::kFacePlacesPerBlock);
  const int axis = FindFaceAxisOfCentre(centre);
  for (std::uint32_t place = 0; place < place_count; ++place) {
    if (!(arrays.face_inertia.data()[place] > 0.0)) {
      continue;
    }
    const grid::FacePlaceIndex face{.value = place};
    const Vec3 position = grid::ComputeFacePosition(tables, face);
    const bool is_same = static_cast<int>(grid::ToAxis(face)) == axis && std::abs(position.x - centre.x) < 1e-12
        && std::abs(position.y - centre.y) < 1e-12 && std::abs(position.z - centre.z) < 1e-12;
    if (is_same) {
      return place;
    }
  }
  return grid::kNoIndex;
}

std::unique_ptr<CoupledScene> BuildCoupledScene() {
  auto scene = std::make_unique<CoupledScene>();
  scene->fixture = testing::BuildRatePointFixture(testing::CoupledTermsSceneSettings{});
  if (scene->fixture == nullptr) {
    return nullptr;
  }
  testing::ApplyLiquidViscosity(*scene->fixture, kViscosity);
  if (!testing::ApplyRatePointsAndWorkArrays(*scene->fixture).has_value()) {
    return nullptr;
  }
  scene->reference = BuildCoupledTermsReference({.viscosity = kViscosity});
  for (int unknown = 0; unknown < kInteriorFaceCount; ++unknown) {
    scene->face_place[ToIndex(unknown)] =
        FindSolvedFacePlaceAt(*scene, scene->reference.unknown_positions[ToIndex(unknown)]);
    if (scene->face_place[ToIndex(unknown)] == grid::kNoIndex) {
      return nullptr;
    }
  }
  const grid::StaggeredGrid& staggered_grid = scene->fixture->staggered_grid();
  scene->momentum = pressure::BuildHeldFaceValuesOnHeap<double>(staggered_grid, 0.0);
  scene->velocity = pressure::BuildHeldFaceValuesOnHeap<double>(staggered_grid, 0.0);
  std::expected<Buffer<double>, BufferError> material_momentum = BuildBuffer<double>(RunOn::kCpu, 1);
  std::expected<Buffer<double>, BufferError> material_velocity = BuildBuffer<double>(RunOn::kCpu, 1);
  std::expected<Buffer<double>, BufferError> solid_momentum = BuildBuffer<double>(RunOn::kCpu, 6);
  std::expected<Buffer<double>, BufferError> solid_motion = BuildBuffer<double>(RunOn::kCpu, 6);
  if (scene->momentum == nullptr || scene->velocity == nullptr || !material_momentum.has_value()
      || !material_velocity.has_value() || !solid_momentum.has_value() || !solid_motion.has_value()) {
    return nullptr;
  }
  scene->material_momentum = std::move(*material_momentum);
  scene->material_velocity = std::move(*material_velocity);
  scene->solid_momentum = std::move(*solid_momentum);
  scene->solid_motion = std::move(*solid_motion);
  return scene;
}

// Writes the 18 numbers of `momentum` (the reference's order) into the arrays of the solve.
void ApplyUnknownsToMomentum(CoupledScene& scene, const std::vector<double>& momentum) {
  for (int unknown = 0; unknown < kInteriorFaceCount; ++unknown) {
    scene.momentum->values.data()[scene.face_place[ToIndex(unknown)]] = momentum[ToIndex(unknown)];
  }
  scene.material_momentum.data()[0] = momentum[ToIndex(kUnknownNearFace)];
  for (int value = 0; value < kBlockSize; ++value) {
    scene.solid_momentum.data()[value] = momentum[ToIndex(kUnknownSolidMotion + value)];
  }
}

// The 18 numbers of the velocity, motion and near face velocity the solve wrote, in the reference's order.
std::vector<double> ReadUnknowns(const CoupledScene& scene) {
  std::vector<double> unknowns(kUnknownCount, 0.0);
  for (int unknown = 0; unknown < kInteriorFaceCount; ++unknown) {
    unknowns[ToIndex(unknown)] = scene.velocity->values.data()[scene.face_place[ToIndex(unknown)]];
  }
  unknowns[ToIndex(kUnknownNearFace)] = scene.material_velocity.data()[0];
  for (int value = 0; value < kBlockSize; ++value) {
    unknowns[ToIndex(kUnknownSolidMotion + value)] = scene.solid_motion.data()[value];
  }
  return unknowns;
}

std::expected<VelocitySolveReport, ViscosityFailure>
SolveCoupledScene(CoupledScene& scene, const VelocitySolveSettings& settings) {
  return SolveVelocity(
      scene.fixture->buffers(),
      settings,
      scene.momentum->values,
      &scene.material_momentum,
      &scene.solid_momentum,
      scene.velocity->values,
      &scene.material_velocity,
      &scene.solid_motion
  );
}

// Solves L L^T x = rhs for the lower factor `factor` of a dense matrix.
std::vector<double> SolveWithDenseFactor(const DenseMatrix& factor, const std::vector<double>& rhs) {
  const int count = factor.output_count;
  std::vector<double> solution(rhs);
  for (int matrix_row = 0; matrix_row < count; ++matrix_row) {
    for (int inner = 0; inner < matrix_row; ++inner) {
      solution[ToIndex(matrix_row)] -= factor.At(matrix_row, inner) * solution[ToIndex(inner)];
    }
    solution[ToIndex(matrix_row)] /= factor.At(matrix_row, matrix_row);
  }
  for (int matrix_row = count - 1; matrix_row >= 0; --matrix_row) {
    for (int inner = matrix_row + 1; inner < count; ++inner) {
      solution[ToIndex(matrix_row)] -= factor.At(inner, matrix_row) * solution[ToIndex(inner)];
    }
    solution[ToIndex(matrix_row)] /= factor.At(matrix_row, matrix_row);
  }
  return solution;
}

std::vector<double> ApplyDense(const DenseMatrix& matrix, const std::vector<double>& vector) {
  std::vector<double> product(ToIndex(matrix.output_count), 0.0);
  for (int matrix_row = 0; matrix_row < matrix.output_count; ++matrix_row) {
    for (int column = 0; column < matrix.input_count; ++column) {
      product[ToIndex(matrix_row)] += matrix.At(matrix_row, column) * vector[ToIndex(column)];
    }
  }
  return product;
}

double ComputeDenseDot(const std::vector<double>& first, const std::vector<double>& second) {
  double dot = 0.0;
  for (std::size_t index = 0; index < first.size(); ++index) {
    dot += first[index] * second[index];
  }
  return dot;
}

double FindLargestMagnitude(const std::vector<double>& values) {
  double largest = 0.0;
  for (const double value : values) {
    largest = std::max(largest, std::abs(value));
  }
  return largest;
}

// One step of the conjugate gradient method from x = 0 on the dense K, scaled as the solve scales: the inverse of each
// liquid face's and the near face's diagonal, and the inverse of the whole 6 x 6 block of the plate. Gives x.
std::vector<double> ComputeDenseOneStep(const DenseMatrix& matrix, const std::vector<double>& momentum) {
  const int solid_first = kUnknownSolidMotion;
  std::vector<double> scaled_error(momentum);
  for (int unknown = 0; unknown < solid_first; ++unknown) {
    scaled_error[ToIndex(unknown)] = momentum[ToIndex(unknown)] / matrix.At(unknown, unknown);
  }
  DenseMatrix block;
  block.output_count = kBlockSize;
  block.input_count = kBlockSize;
  block.entries.resize(kBlockLength);
  for (int matrix_row = 0; matrix_row < kBlockSize; ++matrix_row) {
    for (int column = 0; column < kBlockSize; ++column) {
      block.At(matrix_row, column) = matrix.At(solid_first + matrix_row, solid_first + column);
    }
  }
  const std::optional<DenseMatrix> factor = FindCholeskyFactor(block);
  if (!factor.has_value()) {
    ADD_FAILURE() << "the plate's block is not positive definite";
    return {};
  }
  const std::vector<double> solid_error(momentum.begin() + solid_first, momentum.end());
  const std::vector<double> solid_scaled_error = SolveWithDenseFactor(*factor, solid_error);
  for (int value = 0; value < kBlockSize; ++value) {
    scaled_error[ToIndex(solid_first + value)] = solid_scaled_error[ToIndex(value)];
  }
  const std::vector<double> operator_output = ApplyDense(matrix, scaled_error);
  const double step = ComputeDenseDot(momentum, scaled_error) / ComputeDenseDot(scaled_error, operator_output);
  std::vector<double> velocity(scaled_error);
  for (double& value : velocity) {
    value *= step;
  }
  return velocity;
}

// A momentum with every unknown nonzero and the solid's entries large enough to feel the off-diagonal of its block.
std::vector<double> BuildHandMomentum() {
  std::vector<double> momentum(kUnknownCount);
  for (int unknown = 0; unknown < kUnknownCount; ++unknown) {
    momentum[ToIndex(unknown)] = (unknown % 2 == 0 ? 1.0 : -1.0) * (0.02 + (0.003 * unknown));
  }
  for (int value = 0; value < kBlockSize; ++value) {
    momentum[ToIndex(kUnknownSolidMotion + value)] *= (value < 3) ? 0.05 : 0.0004;
  }
  return momentum;
}

// The first step of the solve, from x = 0, is the dense step of the same method (the diagonal of each liquid face and
// of the near face, the inverse of the plate's whole block): one iteration accepted at a tolerance of 0.9999 gives the
// 18 numbers and the true error. A preconditioner that took only the diagonal of the plate's block gives other numbers
// in the plate's six and so in the rest.
TEST(SolveVelocity, OneIterationOnTheCoupledScene_IsTheDenseStepWithTheWholeBlockOfThePlate) {
  const std::unique_ptr<CoupledScene> scene = BuildCoupledScene();
  ASSERT_NE(scene, nullptr);
  const DenseMatrix dense = BuildVelocityOperator(scene->reference);
  const std::vector<double> momentum = BuildHandMomentum();
  ApplyUnknownsToMomentum(*scene, momentum);
  const std::expected<VelocitySolveReport, ViscosityFailure> report =
      SolveCoupledScene(*scene, {.max_iterations = 1, .tolerance = 0.9999});
  ASSERT_TRUE(report.has_value()) << static_cast<int>(report.error().error);
  EXPECT_EQ(report->iteration_count, 1);
  const std::vector<double> expected = ComputeDenseOneStep(dense, momentum);
  const std::vector<double> unknowns = ReadUnknowns(*scene);
  const double scale = FindLargestMagnitude(expected);
  for (int unknown = 0; unknown < kUnknownCount; ++unknown) {
    EXPECT_NEAR(unknowns[ToIndex(unknown)], expected[ToIndex(unknown)], 1e-9 * scale) << "unknown " << unknown;
  }
  // The true error the report gives is the dense one: momentum minus K x.
  const std::vector<double> product = ApplyDense(dense, expected);
  double expected_true_error = 0.0;
  for (int unknown = 0; unknown < kUnknownCount; ++unknown) {
    expected_true_error =
        std::max(expected_true_error, std::abs(momentum[ToIndex(unknown)] - product[ToIndex(unknown)]));
  }
  EXPECT_NEAR(report->largest_momentum_error, expected_true_error, 1e-9 * FindLargestMagnitude(momentum));
}

TEST(SolveVelocity, CoupledSceneToTheTolerance_IsTheDenseSolutionOfK) {
  const std::unique_ptr<CoupledScene> scene = BuildCoupledScene();
  ASSERT_NE(scene, nullptr);
  const DenseMatrix dense = BuildVelocityOperator(scene->reference);
  const std::optional<DenseMatrix> factor = FindCholeskyFactor(dense);
  ASSERT_TRUE(factor.has_value());
  const std::vector<double> momentum = BuildHandMomentum();
  ApplyUnknownsToMomentum(*scene, momentum);
  const std::expected<VelocitySolveReport, ViscosityFailure> report =
      SolveCoupledScene(*scene, {.max_iterations = 256, .tolerance = 1e-13});
  ASSERT_TRUE(report.has_value()) << static_cast<int>(report.error().error);
  // At most one iteration for each of the 18 unknowns, and the exact method needs about that many.
  EXPECT_LE(report->iteration_count, 20);
  const std::vector<double> expected = SolveWithDenseFactor(*factor, momentum);
  const std::vector<double> unknowns = ReadUnknowns(*scene);
  const double scale = FindLargestMagnitude(expected);
  for (int unknown = 0; unknown < kUnknownCount; ++unknown) {
    EXPECT_NEAR(unknowns[ToIndex(unknown)], expected[ToIndex(unknown)], 1e-9 * scale) << "unknown " << unknown;
  }
}

// The factor that ComputeVelocityDiagonal writes is the Cholesky factor of the plate's 6 x 6 block of the dense
// operator, and the near face's diagonal is the operator's own entry.
TEST(ComputeVelocityDiagonal, CoupledScene_WritesTheNearFaceDiagonalWithThePlatesFactor) {
  const std::unique_ptr<CoupledScene> scene = BuildCoupledScene();
  ASSERT_NE(scene, nullptr);
  const DenseMatrix dense = BuildVelocityOperator(scene->reference);
  ASSERT_TRUE(ComputeVelocityDiagonal(scene->fixture->buffers()).has_value());
  const ViscosityArrays& arrays = scene->fixture->buffers().arrays();
  EXPECT_NEAR(
      arrays.material_face_vectors.data()[kMaterialDiagonalVector],
      dense.At(kUnknownNearFace, kUnknownNearFace),
      1e-12 * dense.At(kUnknownNearFace, kUnknownNearFace)
  );
  for (int unknown = 0; unknown < kInteriorFaceCount; ++unknown) {
    EXPECT_NEAR(
        arrays.velocity_diagonal.data()[scene->face_place[ToIndex(unknown)]],
        dense.At(unknown, unknown),
        1e-12 * dense.At(unknown, unknown)
    ) << "face unknown "
      << unknown;
  }
  // The factor times its transpose is the plate's block, entry by entry, at the closeness of the reference.
  const double* factor = arrays.free_solid_factors.data();
  double largest_entry = 0.0;
  for (int matrix_row = 0; matrix_row < kBlockSize; ++matrix_row) {
    for (int column = 0; column < kBlockSize; ++column) {
      largest_entry =
          std::max(largest_entry, std::abs(dense.At(kUnknownSolidMotion + matrix_row, kUnknownSolidMotion + column)));
    }
  }
  for (int matrix_row = 0; matrix_row < kBlockSize; ++matrix_row) {
    for (int column = 0; column < kBlockSize; ++column) {
      double entry = 0.0;
      for (int inner = 0; inner < kBlockSize; ++inner) {
        entry += factor[(kBlockSize * matrix_row) + inner] * factor[(kBlockSize * column) + inner];
      }
      EXPECT_NEAR(
          entry,
          dense.At(kUnknownSolidMotion + matrix_row, kUnknownSolidMotion + column),
          1e-12 * largest_entry
      ) << "matrix row "
        << matrix_row << " column " << column;
      if (column > matrix_row) {
        EXPECT_EQ(factor[(kBlockSize * matrix_row) + column], 0.0);
      }
    }
  }
  // The block is not diagonal: the stick at points off the origin couples the force and the torque.
  EXPECT_GT(std::abs(dense.At(kUnknownSolidMotion, kUnknownSolidMotion + 4)), 1e-3 * largest_entry);
}

TEST(SolveVelocity, CoupledSceneTwice_GivesTheSameBits) {
  const std::unique_ptr<CoupledScene> scene = BuildCoupledScene();
  ASSERT_NE(scene, nullptr);
  ApplyUnknownsToMomentum(*scene, BuildHandMomentum());
  const VelocitySolveSettings settings;
  const std::expected<VelocitySolveReport, ViscosityFailure> first = SolveCoupledScene(*scene, settings);
  ASSERT_TRUE(first.has_value());
  const std::vector<double> first_unknowns = ReadUnknowns(*scene);
  // Leave other bits in the working vectors of the records: the second call must not read them.
  ViscosityArrays& arrays = scene->fixture->buffers().arrays();
  std::ranges::fill(
      std::span<double>(arrays.material_face_vectors.data(), arrays.material_face_vectors.size()),
      std::numeric_limits<double>::quiet_NaN()
  );
  std::ranges::fill(
      std::span<double>(arrays.free_solid_vectors.data(), arrays.free_solid_vectors.size()),
      std::numeric_limits<double>::infinity()
  );
  const std::expected<VelocitySolveReport, ViscosityFailure> second = SolveCoupledScene(*scene, settings);
  ASSERT_TRUE(second.has_value());
  EXPECT_EQ(first->iteration_count, second->iteration_count);
  EXPECT_EQ(
      std::bit_cast<std::uint64_t>(first->largest_momentum_error),
      std::bit_cast<std::uint64_t>(second->largest_momentum_error)
  );
  const std::vector<double> second_unknowns = ReadUnknowns(*scene);
  for (int unknown = 0; unknown < kUnknownCount; ++unknown) {
    EXPECT_EQ(
        std::bit_cast<std::uint64_t>(first_unknowns[ToIndex(unknown)]),
        std::bit_cast<std::uint64_t>(second_unknowns[ToIndex(unknown)])
    ) << "unknown "
      << unknown;
  }
}

TEST(SolveVelocity, MomentumOfZeroAtEveryUnknown_IsZeroInZeroIterations) {
  const std::unique_ptr<CoupledScene> scene = BuildCoupledScene();
  ASSERT_NE(scene, nullptr);
  scene->material_velocity.data()[0] = 3.0;
  std::ranges::fill(std::span<double>(scene->solid_motion.data(), 6), 4.0);
  const std::expected<VelocitySolveReport, ViscosityFailure> report = SolveCoupledScene(*scene, {});
  ASSERT_TRUE(report.has_value());
  EXPECT_EQ(report->iteration_count, 0);
  for (const double unknown : ReadUnknowns(*scene)) {
    EXPECT_EQ(unknown, 0.0);
  }
}

// The mass block comes from the caller of BuildRatePoints: a block that is not symmetric, or not positive definite, is
// kBadInput with the free solid's index as the magnitude, by SolveVelocity and by ComputeVelocityDiagonal.
TEST(SolveVelocity, FreeSolidMassBlockNotSymmetricOrNotPositive_IsBadInputWithTheSolidIndex) {
  const std::unique_ptr<CoupledScene> scene = BuildCoupledScene();
  ASSERT_NE(scene, nullptr);
  ApplyUnknownsToMomentum(*scene, BuildHandMomentum());
  double* block = scene->fixture->buffers().arrays().free_solid_blocks.data();
  const double original = block[1];
  block[1] = original + 1.0;  // Matrix row 0, column 1 only: the block is not symmetric.
  for (const bool is_diagonal_call : {true, false}) {
    const ViscosityFailure failure = is_diagonal_call ? ComputeVelocityDiagonal(scene->fixture->buffers()).error()
                                                      : SolveCoupledScene(*scene, {}).error();
    EXPECT_EQ(failure.error, ViscosityError::kBadInput);
    EXPECT_EQ(failure.magnitude, 0.0);
  }
  block[1] = original;
  const double original_diagonal = block[(6 * 3) + 3];
  block[(6 * 3) + 3] = -original_diagonal;  // Symmetric, with a negative pivot at matrix row 3.
  for (const bool is_diagonal_call : {true, false}) {
    const ViscosityFailure failure = is_diagonal_call ? ComputeVelocityDiagonal(scene->fixture->buffers()).error()
                                                      : SolveCoupledScene(*scene, {}).error();
    EXPECT_EQ(failure.error, ViscosityError::kBadInput);
    EXPECT_EQ(failure.magnitude, 0.0);
  }
  block[(6 * 3) + 3] = original_diagonal;
  EXPECT_TRUE(ComputeVelocityDiagonal(scene->fixture->buffers()).has_value());
}

TEST(SolveVelocity, MomentumOfNaNAtTheNearFaceOrAtAFreeSolid_IsNotFinite) {
  const std::unique_ptr<CoupledScene> scene = BuildCoupledScene();
  ASSERT_NE(scene, nullptr);
  ApplyUnknownsToMomentum(*scene, BuildHandMomentum());
  scene->material_momentum.data()[0] = std::numeric_limits<double>::quiet_NaN();
  const std::expected<VelocitySolveReport, ViscosityFailure> near_failure = SolveCoupledScene(*scene, {});
  ASSERT_FALSE(near_failure.has_value());
  EXPECT_EQ(near_failure.error().error, ViscosityError::kNotFinite);
  EXPECT_EQ(
      near_failure.error().face_piece_index.value,
      scene->fixture->scene->material_faces[0].face_piece_index.value
  );
  scene->material_momentum.data()[0] = 0.01;
  scene->solid_momentum.data()[4] = std::numeric_limits<double>::infinity();
  const std::expected<VelocitySolveReport, ViscosityFailure> solid_failure = SolveCoupledScene(*scene, {});
  ASSERT_FALSE(solid_failure.has_value());
  EXPECT_EQ(solid_failure.error().error, ViscosityError::kNotFinite);
  EXPECT_EQ(solid_failure.error().face_piece_index.value, grid::kNoIndex);
}

// An array of the records that is not the size the rate points hold, null where they hold some, or one of the working
// arrays of the buffers, or an input that is its output, is kBadInput.
TEST(SolveVelocity, RecordArraysThatAreNotRight_AreBadInput) {
  const std::unique_ptr<CoupledScene> scene = BuildCoupledScene();
  ASSERT_NE(scene, nullptr);
  ApplyUnknownsToMomentum(*scene, BuildHandMomentum());
  ViscosityBuffers& buffers = scene->fixture->buffers();
  const VelocitySolveSettings settings;
  grid::FaceValues<double>& velocity = scene->velocity->values;
  const grid::FaceValues<double>& momentum = scene->momentum->values;
  // The coupled scene has one near face and one free solid: one value and six values are the least that is right.
  std::expected<Buffer<double>, BufferError> longer = BuildBuffer<double>(RunOn::kCpu, 7);
  std::expected<Buffer<double>, BufferError> five_values = BuildBuffer<double>(RunOn::kCpu, 5);
  std::expected<Buffer<double>, BufferError> no_values = BuildBuffer<double>(RunOn::kCpu, 0);
  ASSERT_TRUE(longer.has_value());
  ASSERT_TRUE(five_values.has_value());
  ASSERT_TRUE(no_values.has_value());
  const auto solve = [&](const Buffer<double>* material_momentum,
                         const Buffer<double>* solid_momentum,
                         Buffer<double>* material_velocity,
                         Buffer<double>* solid_motion) {
    return SolveVelocity(
        buffers,
        settings,
        momentum,
        material_momentum,
        solid_momentum,
        velocity,
        material_velocity,
        solid_motion
    );
  };
  const auto is_bad_input = [](const std::expected<VelocitySolveReport, ViscosityFailure>& result) {
    return !result.has_value() && result.error().error == ViscosityError::kBadInput;
  };
  Buffer<double>& material_velocity = scene->material_velocity;
  Buffer<double>& solid_motion = scene->solid_motion;
  EXPECT_TRUE(is_bad_input(solve(nullptr, &scene->solid_momentum, &material_velocity, &solid_motion)));
  EXPECT_TRUE(is_bad_input(solve(&scene->material_momentum, nullptr, &material_velocity, &solid_motion)));
  EXPECT_TRUE(is_bad_input(solve(&scene->material_momentum, &scene->solid_momentum, nullptr, &solid_motion)));
  EXPECT_TRUE(is_bad_input(solve(&scene->material_momentum, &scene->solid_momentum, &material_velocity, nullptr)));
  // Shorter than the records need is bad; longer is accepted, since the first values are the ones read.
  EXPECT_TRUE(is_bad_input(solve(&scene->material_momentum, &*five_values, &material_velocity, &solid_motion)));
  EXPECT_TRUE(is_bad_input(solve(&*no_values, &scene->solid_momentum, &material_velocity, &solid_motion)));
  EXPECT_TRUE(is_bad_input(solve(&scene->material_momentum, &scene->solid_momentum, &*no_values, &solid_motion)));
  EXPECT_TRUE(solve(&scene->material_momentum, &*longer, &material_velocity, &solid_motion).has_value());
  EXPECT_TRUE(solve(&*longer, &scene->solid_momentum, &material_velocity, &solid_motion).has_value());
  // The velocity is the momentum.
  EXPECT_TRUE(is_bad_input(solve(&material_velocity, &scene->solid_momentum, &material_velocity, &solid_motion)));
  EXPECT_TRUE(is_bad_input(solve(&scene->material_momentum, &solid_motion, &material_velocity, &solid_motion)));
  // The face-only private form has no array for the records.
  const VelocityOperator no_use = [](const grid::FaceValues<double>&, grid::FaceValues<double>&) {
    return std::expected<void, ViscosityFailure>{};
  };
  const std::expected<VelocitySolveReport, ViscosityFailure> private_form =
      SolveVelocityWithOperator(buffers, settings, momentum, velocity, no_use);
  ASSERT_FALSE(private_form.has_value());
  EXPECT_EQ(private_form.error().error, ViscosityError::kBadInput);
  // Right arrays solve.
  EXPECT_TRUE(solve(&scene->material_momentum, &scene->solid_momentum, &material_velocity, &solid_motion).has_value());
}

// ---- Two free solids, on hand numbers ----

// Matrix rows of a second lower factor, with a nonzero diagonal: the block it gives differs from kHandBlock in every
// matrix row.
constexpr std::array<double, kBlockLength> kSecondFactor = {
    3, 0, 0, 0, 0, 0,  //
    1, 1, 0, 0, 0, 0,  //
    0, 2, 2, 0, 0, 0,  //
    1, 0, 1, 2, 0, 0,  //
    0, 1, 0, 1, 1, 0,  //
    2, 0, 1, 0, 1, 3,  //
};

// Three rate points in the one cell block of the scene, each storing a free solid and reading no face: the first the
// solid of entry 1, the other two the solid of entry 2. Their six stored coefficients R, by point.
constexpr std::array<double, 18> kPointCoefficients = {
    1.0,
    0.0,
    2.0,
    0.0,
    1.0,
    0.5,  //
    0.5,
    1.0,
    0.0,
    2.0,
    0.0,
    1.0,  //
    0.0,
    2.0,
    1.0,
    0.5,
    1.0,
    0.0,  //
};
constexpr std::array<std::int32_t, 3> kSolidOfPoint = {1, 2, 2};
constexpr std::array<std::int32_t, 2> kSolidEntries = {1, 2};

// A closed box of one cell block whose rate points are replaced by the three above and whose faces are all given, so
// the only unknowns are the twelve numbers of two free solids.
struct TwoSolidScene {
  std::unique_ptr<testing::RatePointFixture> fixture;
  std::unique_ptr<pressure::HeldFaceValues<double>> momentum;
  std::unique_ptr<pressure::HeldFaceValues<double>> velocity;
  Buffer<double> solid_momentum;
  Buffer<double> solid_motion;
};

std::unique_ptr<TwoSolidScene> BuildTwoSolidScene() {
  auto scene = std::make_unique<TwoSolidScene>();
  scene->fixture = testing::BuildRatePointFixture(testing::ClosedBoxSettings{.n = 4, .w = 0.1});
  if (scene->fixture == nullptr) {
    return nullptr;
  }
  testing::RatePointFixture& fixture = *scene->fixture;
  testing::HeldBufferLimits limits;
  limits.max_solids = static_cast<std::uint32_t>(fixture.scene->solids.size());
  limits.max_free_solids = 2;
  std::optional<testing::HeldBuffers> held_buffers = testing::BuildHeldBuffers(fixture.staggered_grid(), limits);
  if (!held_buffers.has_value()) {
    return nullptr;
  }
  fixture.held_buffers.buffers.reset();
  fixture.held_buffers.run_memory.reset();
  fixture.held_buffers = std::move(*held_buffers);
  if (!testing::ApplyRatePointsAndWorkArrays(fixture).has_value()) {
    return nullptr;
  }
  ViscosityBuffers& buffers = fixture.buffers();
  ViscosityArrays& arrays = buffers.arrays();
  if (arrays.cell_viscosity.block_count() != 1) {
    return nullptr;
  }
  const auto face_place_count = static_cast<std::uint32_t>(grid::kFacePlacesPerBlock);
  for (std::uint32_t place = 0; place < face_place_count; ++place) {
    arrays.face_inertia.data()[place] = 0.0;
  }
  for (std::uint32_t place = 0; place <= face_place_count; ++place) {
    arrays.first_use_of_face.data()[place] = 0;
  }
  const DeformationRatePoint point = {.kind = RatePointKind::kStretch, .point_weight = 1.0};
  for (std::size_t index = 0; index < kSolidOfPoint.size(); ++index) {
    arrays.points.data()[index] = point;
    arrays.solid_index_of_point.data()[index] = kSolidOfPoint[index];
    for (std::size_t value = 0; value < 6; ++value) {
      arrays.solid_point_coefficients.data()[(6 * index) + value] = kPointCoefficients[(6 * index) + value];
    }
  }
  arrays.first_point_of_block.data()[0] = 0;
  arrays.first_point_of_block.data()[1] = 3;
  for (std::size_t free_solid = 0; free_solid < kSolidEntries.size(); ++free_solid) {
    arrays.free_solid_entries.data()[free_solid] = kSolidEntries[free_solid];
    const std::array<double, kBlockLength> block = free_solid == 0 ? kHandBlock : ComputeProductOfFactor(kSecondFactor);
    for (std::size_t value = 0; value < kBlockLength; ++value) {
      arrays.free_solid_blocks.data()[(free_solid * kBlockLength) + value] = block[value];
    }
  }
  buffers.set_rate_point_counts(3, 0);
  buffers.set_record_counts(0, 2);
  scene->momentum = pressure::BuildHeldFaceValuesOnHeap<double>(fixture.staggered_grid(), 0.0);
  scene->velocity = pressure::BuildHeldFaceValuesOnHeap<double>(fixture.staggered_grid(), 0.0);
  std::expected<Buffer<double>, BufferError> solid_momentum = BuildBuffer<double>(RunOn::kCpu, 12);
  std::expected<Buffer<double>, BufferError> solid_motion = BuildBuffer<double>(RunOn::kCpu, 12);
  if (scene->momentum == nullptr || scene->velocity == nullptr || !solid_momentum.has_value()
      || !solid_motion.has_value()) {
    return nullptr;
  }
  scene->solid_momentum = std::move(*solid_momentum);
  scene->solid_motion = std::move(*solid_motion);
  for (int value = 0; value < 12; ++value) {
    scene->solid_momentum.data()[value] = (value % 3 == 0 ? -1.0 : 1.0) * (1.0 + (0.5 * value));
  }
  return scene;
}

std::expected<VelocitySolveReport, ViscosityFailure> SolveTwoSolidScene(TwoSolidScene& scene) {
  const VelocitySolveSettings settings;
  return SolveVelocity(
      scene.fixture->buffers(),
      settings,
      scene.momentum->values,
      nullptr,
      &scene.solid_momentum,
      scene.velocity->values,
      nullptr,
      &scene.solid_motion
  );
}

// The block of the operator for free solid `free_solid`: its mass block plus the sum of R R^T over the points that
// store it, by matrix row, computed with plain sums.
std::array<double, kBlockLength> ComputeBlockOfOperator(std::size_t free_solid) {
  std::array<double, kBlockLength> block = free_solid == 0 ? kHandBlock : ComputeProductOfFactor(kSecondFactor);
  for (std::size_t point = 0; point < kSolidOfPoint.size(); ++point) {
    if (kSolidOfPoint[point] != kSolidEntries[free_solid]) {
      continue;
    }
    for (std::size_t matrix_row = 0; matrix_row < 6; ++matrix_row) {
      for (std::size_t column = 0; column < 6; ++column) {
        block[(6 * matrix_row) + column] +=
            kPointCoefficients[(6 * point) + matrix_row] * kPointCoefficients[(6 * point) + column];
      }
    }
  }
  return block;
}

// The factor of the second free solid is its own block's: L L^T is the block of the operator of solid 1 (the entry
// of solid 1, not the first solid's, whose block is another), and the first solid's factor is its own.
TEST(ComputeVelocityDiagonal, TwoFreeSolids_EachFactorIsItsOwnBlockOfTheOperator) {
  const std::unique_ptr<TwoSolidScene> scene = BuildTwoSolidScene();
  ASSERT_NE(scene, nullptr);
  ASSERT_TRUE(ComputeVelocityDiagonal(scene->fixture->buffers()).has_value());
  const double* factors = scene->fixture->buffers().arrays().free_solid_factors.data();
  std::array<std::array<double, kBlockLength>, 2> blocks{};
  for (std::size_t free_solid = 0; free_solid < 2; ++free_solid) {
    blocks[free_solid] = ComputeBlockOfOperator(free_solid);
    const double* factor = factors + (free_solid * kBlockLength);
    for (std::size_t matrix_row = 0; matrix_row < 6; ++matrix_row) {
      for (std::size_t column = 0; column < 6; ++column) {
        double entry = 0.0;
        for (std::size_t inner = 0; inner < 6; ++inner) {
          entry += factor[(6 * matrix_row) + inner] * factor[(6 * column) + inner];
        }
        EXPECT_NEAR(entry, blocks[free_solid][(6 * matrix_row) + column], 1e-12 * 100.0)
            << "solid " << free_solid << " matrix row " << matrix_row << " column " << column;
      }
    }
  }
  // The two blocks differ, so a factor of solid 0 used for solid 1 would show.
  EXPECT_GT(std::abs(blocks[0][0] - blocks[1][0]), 1.0);
}

// With the whole block of each solid inverted exactly and no other unknown, the scaled iteration ends
// in one iteration at the solution of K x = momentum. A solid scaled by another solid's block needs more.
TEST(SolveVelocity, TwoFreeSolids_ScaledByTheirOwnBlocks_SolveInOneIteration) {
  const std::unique_ptr<TwoSolidScene> scene = BuildTwoSolidScene();
  ASSERT_NE(scene, nullptr);
  const std::expected<VelocitySolveReport, ViscosityFailure> report = SolveTwoSolidScene(*scene);
  ASSERT_TRUE(report.has_value()) << "error " << static_cast<int>(report.error().error);
  EXPECT_EQ(report->iteration_count, 1);
  for (std::size_t free_solid = 0; free_solid < 2; ++free_solid) {
    const std::array<double, kBlockLength> block = ComputeBlockOfOperator(free_solid);
    DenseMatrix matrix;
    matrix.output_count = 6;
    matrix.input_count = 6;
    matrix.entries.assign(block.begin(), block.end());
    const std::optional<DenseMatrix> factor = FindCholeskyFactor(matrix);
    ASSERT_TRUE(factor.has_value());
    const std::vector<double> momentum(
        scene->solid_momentum.data() + (6 * free_solid),
        scene->solid_momentum.data() + (6 * free_solid) + 6
    );
    const std::vector<double> expected = SolveWithDenseFactor(*factor, momentum);
    for (std::size_t value = 0; value < 6; ++value) {
      EXPECT_NEAR(scene->solid_motion.data()[(6 * free_solid) + value], expected[value], 1e-9 * 10.0)
          << "solid " << free_solid << " value " << value;
    }
  }
}

// SolveVelocity uses the factors that ComputeVelocityDiagonal wrote while the buffers say they are current, and writes
// them again when they are not: a stored factor of solid 1 scaled by 2 is a preconditioner that is no longer exact
// (more than one iteration), unless a change of the rate point mark has cleared the flag, when the solve factors again.
TEST(SolveVelocity, FreeSolidFactors_AreReusedWhileCurrent_WrittenAgainWhenNot) {
  const std::unique_ptr<TwoSolidScene> scene = BuildTwoSolidScene();
  ASSERT_NE(scene, nullptr);
  ViscosityBuffers& buffers = scene->fixture->buffers();
  ASSERT_FALSE(buffers.are_free_solid_factors_current());
  ASSERT_TRUE(ComputeVelocityDiagonal(buffers).has_value());
  EXPECT_TRUE(buffers.are_free_solid_factors_current());
  double* second_factor = buffers.arrays().free_solid_factors.data() + kBlockLength;
  for (int value = 0; value < kBlockLength; ++value) {
    second_factor[value] *= 2.0;
  }
  const std::expected<VelocitySolveReport, ViscosityFailure> reused = SolveTwoSolidScene(*scene);
  ASSERT_TRUE(reused.has_value());
  EXPECT_GT(reused->iteration_count, 1);
  buffers.set_rate_point_step_try(buffers.rate_point_step_try());
  EXPECT_FALSE(buffers.are_free_solid_factors_current());
  const std::expected<VelocitySolveReport, ViscosityFailure> written_again = SolveTwoSolidScene(*scene);
  ASSERT_TRUE(written_again.has_value());
  EXPECT_EQ(written_again->iteration_count, 1);
}

// The mass block of the second free solid that is not symmetric, or has a negative pivot, is kBadInput with the
// magnitude 1, the solid's index, from both calls: a failure that always named solid 0 would give 0.
TEST(SolveVelocity, SecondFreeSolidMassBlockNotSymmetricOrNotPositive_IsBadInputWithIndexOne) {
  const std::unique_ptr<TwoSolidScene> scene = BuildTwoSolidScene();
  ASSERT_NE(scene, nullptr);
  double* block = scene->fixture->buffers().arrays().free_solid_blocks.data() + kBlockLength;
  const double original = block[1];
  block[1] = original + 1.0;
  for (const bool is_diagonal_call : {true, false}) {
    const ViscosityFailure failure = is_diagonal_call ? ComputeVelocityDiagonal(scene->fixture->buffers()).error()
                                                      : SolveTwoSolidScene(*scene).error();
    EXPECT_EQ(failure.error, ViscosityError::kBadInput);
    EXPECT_EQ(failure.magnitude, 1.0);
  }
  block[1] = original;
  const double original_diagonal = block[(6 * 3) + 3];
  block[(6 * 3) + 3] = -original_diagonal;
  for (const bool is_diagonal_call : {true, false}) {
    const ViscosityFailure failure = is_diagonal_call ? ComputeVelocityDiagonal(scene->fixture->buffers()).error()
                                                      : SolveTwoSolidScene(*scene).error();
    EXPECT_EQ(failure.error, ViscosityError::kBadInput);
    EXPECT_EQ(failure.magnitude, 1.0);
  }
  block[(6 * 3) + 3] = original_diagonal;
  EXPECT_TRUE(ComputeVelocityDiagonal(scene->fixture->buffers()).has_value());
}

// The three parts of a dot product are added in the order cells, material faces, free solids: 1e16 from the cells, 1
// from the material face and 2 from the solid give (1e16 + 1) + 2 = 1e16 + 2, where the solid part before the
// material part gives (1e16 + 2) + 1 = 1e16 + 4 (ties to even).
TEST(ComputeDotOfUnknowns, CellsThenMaterialFacesThenSolids_InThatOrder) {
  std::array<double, 240> first_faces{};
  std::array<double, 240> second_faces{};
  first_faces[0] = 1.0e16;
  second_faces[0] = 1.0;
  const std::array<double, 1> first_materials = {1.0};
  const std::array<double, 1> second_materials = {1.0};
  std::array<double, 6> first_solids{};
  std::array<double, 6> second_solids{};
  first_solids[0] = 2.0;
  second_solids[0] = 1.0;
  const UnknownPointers first = {
      .faces = first_faces.data(),
      .materials = first_materials.data(),
      .solids = first_solids.data(),
  };
  const UnknownPointers second = {
      .faces = second_faces.data(),
      .materials = second_materials.data(),
      .solids = second_solids.data(),
  };
  const UnknownCounts counts = {.block_count = 1, .material_face_count = 1, .free_solid_count = 1};
  EXPECT_EQ(ComputeDotOfUnknowns(first, second, counts), 1.0e16 + 2.0);
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::viscosity
