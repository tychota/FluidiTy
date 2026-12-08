// The blocking-material faces of the pressure equations: the weight of a face, the reference end, the flow before
// pressure, the checks of the list and the joins of the blobs. Unit tests of BuildPressureEquations (material part);
// the box scenes are written by hand.

#include "fluidity/pressure/pressure_equations.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <memory>
#include <span>
#include <vector>

#include "fluidity/grid/grid_ids.h"
#include "fluidity/pressure/cell_equation_math.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations_steps.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/testing/box_scenes.h"

namespace fluidity::pressure {
namespace {

// clang-tidy: a test expands one branch for each EXPECT_ macro, so a loop of checks counts as complex.
// NOLINTBEGIN(readability-function-cognitive-complexity)

constexpr double kStep = 0.01;  // s.
constexpr double kBlockedArea = 0.01;  // m2, the whole piece of a box cell.
constexpr double kFaceMass = 0.5;  // kg.
constexpr double kHandWeight = 2e-6;  // m3/(Pa s) = 0.01 x 0.01^2 / 0.5.
constexpr std::uint32_t kMaxFaces = 32;

BlockingMaterialFace BuildFace(grid::FacePlaceIndex piece, std::uint32_t material_set = 0) {
  return {
      .face_piece_index = piece,
      .material_set = material_set,
      .blocked_area = kBlockedArea,
      .face_mass = kFaceMass,
      .velocity_before_pressure = 0.0,
      .coverage_volume_rate = 0.0,
  };
}

// The inputs of `scene` in a step of kStep seconds with `faces`.
EquationInputs BuildInputs(const BoxScene& scene, const std::vector<BlockingMaterialFace>& faces) {
  EquationInputs inputs = scene.inputs();
  inputs.geometry.step_duration = kStep;
  inputs.blocking_material_faces = std::span<const BlockingMaterialFace>(faces);
  return inputs;
}

std::uint64_t ReadBuildNumber(const PressureBuffers& buffers) {
  return ToPressureArrays(buffers).equations_build_number;
}

std::vector<double> ReadOwnWeights(const PressureBuffers& buffers, const PressureEquations& equations) {
  const PressureArrays& arrays = ToPressureArrays(buffers);
  std::vector<double> weights;
  weights.reserve(equations.equation_count);
  for (std::uint32_t equation = 0; equation < equations.equation_count; ++equation) {
    weights.push_back(arrays.cell_equations.data()[equation].own_weight);
  }
  return weights;
}

std::vector<double> ReadFlowImbalances(const PressureBuffers& buffers, const PressureEquations& equations) {
  const PressureArrays& arrays = ToPressureArrays(buffers);
  std::vector<double> flows;
  flows.reserve(equations.equation_count);
  for (std::uint32_t equation = 0; equation < equations.equation_count; ++equation) {
    flows.push_back(arrays.cell_equations.data()[equation].flow_imbalance_before_pressure);
  }
  return flows;
}

// Two liquid cells side by side along x, (1,1,1) and (2,1,1), with every piece closed.
std::unique_ptr<BoxScene> BuildTwoCellScene() {
  std::unique_ptr<BoxScene> scene = BuildBoxScene({.x = 4, .y = 4, .z = 4}, BoxBuffers::kBuild, kMaxFaces);
  if (scene == nullptr) {
    return nullptr;
  }
  scene->MakeLiquid({.x = 1, .y = 1, .z = 1});
  scene->MakeLiquid({.x = 2, .y = 1, .z = 1});
  return scene;
}

TEST(MaterialFaces, MaterialFaceBetweenTwoCells_WeighsLikeAConnection) {
  std::unique_ptr<BoxScene> scene = BuildTwoCellScene();
  ASSERT_NE(scene, nullptr);
  const grid::FacePlaceIndex piece = scene->FindFaceBetween({.x = 1, .y = 1, .z = 1}, {.x = 2, .y = 1, .z = 1});
  ASSERT_NE(piece.value, grid::kNoIndex);
  const std::vector<BlockingMaterialFace> faces = {BuildFace(piece)};
  const auto built = BuildPressureEquations(BuildInputs(*scene, faces), *scene->held.buffers);
  ASSERT_TRUE(built.has_value());
  EXPECT_EQ(built->equation_count, 2U);
  EXPECT_EQ(built->connection_count, 0U);
  EXPECT_EQ(built->blocking_material_face_count, 1U);
  ASSERT_EQ(built->blobs.size(), 1U);  // The face joins the two cells.
  EXPECT_EQ(built->blobs[0].blob_class, BlobClass::kSealed);

  // g = dt A^2 / m = 0.01 x 0.01^2 / 0.5 = 2e-6 in the own weight of each end, as a connection of that weight would.
  const std::vector<double> weights = ReadOwnWeights(*scene->held.buffers, *built);
  EXPECT_NEAR(weights[0], kHandWeight, 1e-15);
  EXPECT_NEAR(weights[1], kHandWeight, 1e-15);
  const PressureArrays& arrays = ToPressureArrays(*scene->held.buffers);
  EXPECT_NEAR(arrays.blocking_material_face_coefficients.data()[0].flow_per_pressure, kHandWeight, 1e-15);
  EXPECT_NEAR(arrays.blocking_material_face_coefficients.data()[0].velocity_per_pressure, 2e-4, 1e-15);
  const std::uint32_t low = scene->EquationIndexOf(scene->PlaceOf({.x = 1, .y = 1, .z = 1}));
  const std::uint32_t high = scene->EquationIndexOf(scene->PlaceOf({.x = 2, .y = 1, .z = 1}));
  EXPECT_EQ(arrays.blocking_material_list_end_equations[0].data()[0], low);
  EXPECT_EQ(arrays.blocking_material_list_end_equations[1].data()[0], high);

  // The product of the pressures (1, 0) is the row of a connection of weight g: +g and -g.
  const EquationArrays& record = *built->arrays;
  std::vector<double> pressures(2, 0.0);
  pressures[low] = 1.0;
  EXPECT_NEAR(ComputeRowOfProduct(record, low, pressures.data(), 0.0), kHandWeight, 1e-15);
  EXPECT_NEAR(ComputeRowOfProduct(record, high, pressures.data(), 0.0), -kHandWeight, 1e-15);
}

TEST(MaterialFaces, MaterialFaceOneSolvedEnd_IsAReferenceEnd) {
  std::unique_ptr<BoxScene> scene = BuildBoxScene({.x = 4, .y = 4, .z = 4}, BoxBuffers::kBuild, kMaxFaces);
  ASSERT_NE(scene, nullptr);
  for (std::int32_t x = 0; x < 4; ++x) {
    for (std::int32_t y = 0; y < 4; ++y) {
      scene->MakeLiquid({.x = x, .y = y, .z = 0});
    }
  }
  scene->OpenPieces();
  const std::vector<BlockingMaterialFace> no_faces;
  const auto sealed = BuildPressureEquations(BuildInputs(*scene, no_faces), *scene->held.buffers);
  ASSERT_TRUE(sealed.has_value());
  ASSERT_EQ(sealed->blobs.size(), 1U);
  EXPECT_EQ(sealed->blobs[0].blob_class, BlobClass::kSealed);
  EXPECT_EQ(sealed->equation_count, 16U);
  const std::vector<double> weights_without = ReadOwnWeights(*scene->held.buffers, *sealed);

  // A lid of 16 faces over the layer: each is a piece to a solid cell, so each has one solved end.
  std::vector<BlockingMaterialFace> lid;
  for (std::int32_t x = 0; x < 4; ++x) {
    for (std::int32_t y = 0; y < 4; ++y) {
      const grid::FacePlaceIndex piece = scene->FindFaceBetween({.x = x, .y = y, .z = 0}, {.x = x, .y = y, .z = 1});
      ASSERT_NE(piece.value, grid::kNoIndex);
      lid.push_back(BuildFace(piece));
    }
  }
  std::ranges::sort(lid, [](const BlockingMaterialFace& first, const BlockingMaterialFace& second) {
    return first.face_piece_index.value < second.face_piece_index.value;
  });
  ASSERT_EQ(lid.size(), 16U);
  const auto lidded = BuildPressureEquations(BuildInputs(*scene, lid), *scene->held.buffers);
  ASSERT_TRUE(lidded.has_value());
  EXPECT_EQ(lidded->blocking_material_face_count, 16U);
  ASSERT_EQ(lidded->blobs.size(), 1U);
  EXPECT_EQ(lidded->blobs[0].blob_class, BlobClass::kHasReferencePressure);
  EXPECT_EQ(lidded->blobs[0].incompatible_volume_rate, 0.0);
  const std::vector<double> weights_with = ReadOwnWeights(*scene->held.buffers, *lidded);
  ASSERT_EQ(weights_with.size(), weights_without.size());
  for (std::size_t equation = 0; equation < weights_with.size(); ++equation) {
    EXPECT_NEAR(weights_with[equation] - weights_without[equation], kHandWeight, 1e-15) << "equation " << equation;
  }
  // The product of equal pressures is not 0 any more: a one-ended face holds the pressure, g p.
  const EquationArrays& record = *lidded->arrays;
  const std::vector<double> pressures(16, 1.0);
  for (std::uint32_t equation = 0; equation < 16; ++equation) {
    EXPECT_NEAR(ComputeRowOfProduct(record, equation, pressures.data(), 0.0), kHandWeight, 1e-15);
  }
}

TEST(MaterialFaces, MaterialFaceAtCoverageVelocity_SameFlowAsWithout) {
  std::unique_ptr<BoxScene> scene = BuildTwoCellScene();
  ASSERT_NE(scene, nullptr);
  scene->OpenPieces();
  const grid::FacePlaceIndex piece = scene->FindFaceBetween({.x = 1, .y = 1, .z = 1}, {.x = 2, .y = 1, .z = 1});
  ASSERT_NE(piece.value, grid::kNoIndex);
  // The piece is partly covered by the material: coverage 0.002 m3/s of the snapshot's solid_volume_rate, which a face
  // of blocked area 0.005 m2 at 0.4 m/s carries (A u = 0.002).
  scene->snapshot.stored->face_pieces.data()[piece.value].solid_volume_rate = 0.002;
  scene->arrays.velocity_before_pressure.data()[piece.value] = 0.1;
  const std::vector<BlockingMaterialFace> no_faces;
  const auto without = BuildPressureEquations(BuildInputs(*scene, no_faces), *scene->held.buffers);
  ASSERT_TRUE(without.has_value());
  const std::vector<double> flows_without = ReadFlowImbalances(*scene->held.buffers, *without);
  const std::vector<double> weights_without = ReadOwnWeights(*scene->held.buffers, *without);
  ASSERT_EQ(flows_without.size(), 2U);
  const std::uint32_t low = scene->EquationIndexOf(scene->PlaceOf({.x = 1, .y = 1, .z = 1}));
  const std::uint32_t high = 1 - low;
  const double piece_flow = (0.01 * 0.1) + 0.002;
  EXPECT_NEAR(flows_without[low], -piece_flow, 1e-15);
  EXPECT_NEAR(flows_without[high], piece_flow, 1e-15);

  BlockingMaterialFace face = BuildFace(piece);
  face.blocked_area = 0.005;
  face.velocity_before_pressure = 0.4;
  face.coverage_volume_rate = 0.002;
  const std::vector<BlockingMaterialFace> faces = {face};
  const auto with = BuildPressureEquations(BuildInputs(*scene, faces), *scene->held.buffers);
  ASSERT_TRUE(with.has_value());
  const std::vector<double> flows_with = ReadFlowImbalances(*scene->held.buffers, *with);
  const std::vector<double> weights_with = ReadOwnWeights(*scene->held.buffers, *with);
  EXPECT_NEAR(flows_with[0], flows_without[0], 1e-14 * piece_flow);
  EXPECT_NEAR(flows_with[1], flows_without[1], 1e-14 * piece_flow);
  // The piece is a connection too, and the face is on it: one blob, and g = 0.01 x 0.005^2 / 0.5 = 5e-7 on each end.
  EXPECT_EQ(with->connection_count, 1U);
  EXPECT_NEAR(weights_with[0] - weights_without[0], 5e-7, 1e-15);
  EXPECT_NEAR(weights_with[1] - weights_without[1], 5e-7, 1e-15);

  // A face that is faster than the coverage adds the difference: A u - coverage = 0.005 x 0.6 - 0.002 = 0.001 m3/s.
  face.velocity_before_pressure = 0.6;
  const std::vector<BlockingMaterialFace> faster = {face};
  const auto faster_built = BuildPressureEquations(BuildInputs(*scene, faster), *scene->held.buffers);
  ASSERT_TRUE(faster_built.has_value());
  const std::vector<double> flows_faster = ReadFlowImbalances(*scene->held.buffers, *faster_built);
  EXPECT_NEAR(flows_faster[low] - flows_without[low], -0.001, 1e-15);
  EXPECT_NEAR(flows_faster[high] - flows_without[high], 0.001, 1e-15);
}

// The one liquid cell (1,1,1) with every piece closed and one blocking-material face on `piece`, which joins it to a
// solid cell: its own weight and flow imbalance before pressure after the build, and the face velocity after the
// pressure that makes the cell's volume error 0.
struct OneEndedFace {
  double own_weight = 0;  // m3/(Pa s).
  double flow_imbalance_before_pressure = 0;  // m3/s.
  double velocity_after_pressure = 0;  // m/s along +axis.
};

struct OneEndedFaceSettings {
  double velocity_before_pressure = 0;  // m/s along +axis.
  double coverage_volume_rate = 0;  // m3/s along +axis.
  grid::CellCoord low_cell{};
  grid::CellCoord high_cell{};
  bool is_low_end_solved = false;
};

OneEndedFace BuildOneEndedFace(const OneEndedFaceSettings& input) {
  std::unique_ptr<BoxScene> scene = BuildBoxScene({.x = 4, .y = 4, .z = 4}, BoxBuffers::kBuild, kMaxFaces);
  EXPECT_NE(scene, nullptr);
  if (scene == nullptr) {
    return {};
  }
  scene->MakeLiquid({.x = 1, .y = 1, .z = 1});
  const grid::FacePlaceIndex piece = scene->FindFaceBetween(input.low_cell, input.high_cell);
  EXPECT_NE(piece.value, grid::kNoIndex);
  BlockingMaterialFace face = BuildFace(piece);
  face.velocity_before_pressure = input.velocity_before_pressure;
  face.coverage_volume_rate = input.coverage_volume_rate;
  const std::vector<BlockingMaterialFace> faces = {face};
  const auto built = BuildPressureEquations(BuildInputs(*scene, faces), *scene->held.buffers);
  EXPECT_TRUE(built.has_value());
  if (!built.has_value() || built->equation_count != 1) {
    return {};
  }
  const CellEquation& cell_equation = ToPressureArrays(*scene->held.buffers).cell_equations.data()[0];
  // The equation is own_weight p = flow_imbalance_before_pressure for the cell alone (a closed piece takes no other
  // flow).
  const double cell_pressure = cell_equation.flow_imbalance_before_pressure / cell_equation.own_weight;
  const double velocity_per_pressure = 2e-4;  // (m/s)/Pa = dt A / m = 0.01 x 0.01 / 0.5.
  return {
      .own_weight = cell_equation.own_weight,
      .flow_imbalance_before_pressure = cell_equation.flow_imbalance_before_pressure,
      .velocity_after_pressure = ComputeMaterialVelocityAfterPressure(
          input.velocity_before_pressure,
          velocity_per_pressure,
          input.is_low_end_solved ? cell_pressure : 0.0,
          input.is_low_end_solved ? 0.0 : cell_pressure
      ),
  };
}

TEST(MaterialFaces, MaterialFaceOneSolvedEnd_FollowsOwnWeightToRightSide) {
  // Lid above the cell: the solved end is the low end (s = +1). u = 0.2 m/s, coverage 0.0005 m3/s, A = 0.01 m2:
  // A u - coverage = 0.002 - 0.0005 = 1.5e-3 m3/s leaves the cell upward, so flow_imbalance_before_pressure = -s x
  // 1.5e-3 = -1.5e-3. The own weight is g = 2e-6. The equation g p = -1.5e-3 gives p = -750 Pa and the face velocity
  // u + 2e-4 (p - 0) = 0.2 - 0.15 = 0.05 m/s = coverage / A: the face then carries exactly the coverage.
  const OneEndedFace lid_face = BuildOneEndedFace({
      .velocity_before_pressure = 0.2,
      .coverage_volume_rate = 0.0005,
      .low_cell = {.x = 1, .y = 1, .z = 1},
      .high_cell = {.x = 1, .y = 1, .z = 2},
      .is_low_end_solved = true,
  });
  EXPECT_NEAR(lid_face.own_weight, 2e-6, 1e-15);
  EXPECT_NEAR(lid_face.flow_imbalance_before_pressure, -1.5e-3, 1e-15);
  EXPECT_NEAR(lid_face.velocity_after_pressure, 0.05, 1e-12);

  // Floor below the cell: the solved end is the high end (s = -1). u = 0.2 m/s, coverage 0: the flow imbalance is
  // -s x 2e-3 = +2e-3 m3/s, p = 2e-3 / 2e-6 = +1000 Pa and the face velocity is u + 2e-4 (0 - 1000) = 0: the floor
  // stops, as a sealed cell of incompressible liquid needs.
  const OneEndedFace floor_face = BuildOneEndedFace({
      .velocity_before_pressure = 0.2,
      .coverage_volume_rate = 0.0,
      .low_cell = {.x = 1, .y = 1, .z = 0},
      .high_cell = {.x = 1, .y = 1, .z = 1},
      .is_low_end_solved = false,
  });
  EXPECT_NEAR(floor_face.own_weight, 2e-6, 1e-15);
  EXPECT_NEAR(floor_face.flow_imbalance_before_pressure, 2e-3, 1e-15);
  EXPECT_NEAR(floor_face.velocity_after_pressure, 0.0, 1e-12);
}

TEST(MaterialFaces, MaterialFaceErrors_AreBadInput) {
  std::unique_ptr<BoxScene> scene = BuildTwoCellScene();
  ASSERT_NE(scene, nullptr);
  const PressureBuffers& buffers = *scene->held.buffers;
  const grid::FacePlaceIndex piece = scene->FindFaceBetween({.x = 1, .y = 1, .z = 1}, {.x = 2, .y = 1, .z = 1});
  const grid::FacePlaceIndex between_solids =
      scene->FindFaceBetween({.x = 0, .y = 0, .z = 0}, {.x = 1, .y = 0, .z = 0});
  const grid::FacePlaceIndex other_piece = scene->FindFaceBetween({.x = 1, .y = 1, .z = 1}, {.x = 1, .y = 2, .z = 1});
  ASSERT_NE(piece.value, grid::kNoIndex);
  ASSERT_NE(between_solids.value, grid::kNoIndex);
  ASSERT_NE(other_piece.value, grid::kNoIndex);
  ASSERT_NE(piece.value, other_piece.value);
  const auto run = [&](const std::vector<BlockingMaterialFace>& faces) {
    return BuildPressureEquations(BuildInputs(*scene, faces), *scene->held.buffers);
  };
  const auto expect_bad_input = [&](const std::vector<BlockingMaterialFace>& faces, const char* what) {
    const auto failed = run(faces);
    ASSERT_FALSE(failed.has_value()) << what;
    EXPECT_EQ(failed.error().error, PressureError::kBadInput) << what;
    EXPECT_EQ(ReadBuildNumber(buffers), 0U) << what;
  };
  const double not_a_number = std::numeric_limits<double>::quiet_NaN();
  const double infinity = std::numeric_limits<double>::infinity();

  for (const double bad_area : {0.0, -0.01, not_a_number, infinity}) {
    BlockingMaterialFace face = BuildFace(piece);
    face.blocked_area = bad_area;
    expect_bad_input({face}, "blocked area");
  }
  for (const double bad_mass : {0.0, -0.5, not_a_number, infinity}) {
    BlockingMaterialFace face = BuildFace(piece);
    face.face_mass = bad_mass;
    expect_bad_input({face}, "face mass");
  }
  BlockingMaterialFace not_finite_velocity = BuildFace(piece);
  not_finite_velocity.velocity_before_pressure = not_a_number;
  expect_bad_input({not_finite_velocity}, "velocity");
  BlockingMaterialFace not_finite_coverage = BuildFace(piece);
  not_finite_coverage.coverage_volume_rate = infinity;
  expect_bad_input({not_finite_coverage}, "coverage");

  // The failure names the face's piece.
  const auto no_solved_end = run({BuildFace(between_solids)});
  ASSERT_FALSE(no_solved_end.has_value());
  EXPECT_EQ(no_solved_end.error().error, PressureError::kBadInput);
  EXPECT_EQ(no_solved_end.error().face_piece_index.value, between_solids.value);
  expect_bad_input({BuildFace(grid::FacePlaceIndex{4 * 240})}, "piece past the grid");
  expect_bad_input({BuildFace(grid::FacePlaceIndex{grid::kNoIndex})}, "no piece");

  // Order: ascending (piece, set), each pair once.
  const grid::FacePlaceIndex lower = piece.value < other_piece.value ? piece : other_piece;
  const grid::FacePlaceIndex higher = piece.value < other_piece.value ? other_piece : piece;
  expect_bad_input({BuildFace(higher), BuildFace(lower)}, "pieces out of order");
  expect_bad_input({BuildFace(piece, 1), BuildFace(piece, 0)}, "sets out of order");
  expect_bad_input({BuildFace(piece, 1), BuildFace(piece, 1)}, "a pair twice");

  // More faces than the buffers hold.
  const std::vector<BlockingMaterialFace> too_many(kMaxFaces + 1, BuildFace(piece));
  expect_bad_input(too_many, "more faces than the buffers hold");

  // Two sets on one piece are fine: both weigh.
  const auto two_sets = run({BuildFace(piece, 0), BuildFace(piece, 1)});
  ASSERT_TRUE(two_sets.has_value());
  EXPECT_EQ(two_sets->blocking_material_face_count, 2U);
  const std::vector<double> weights = ReadOwnWeights(buffers, *two_sets);
  EXPECT_NEAR(weights[0], 2 * kHandWeight, 1e-15);
  EXPECT_NEAR(weights[1], 2 * kHandWeight, 1e-15);
  EXPECT_NE(ReadBuildNumber(buffers), 0U);
}

TEST(MaterialFaces, MaterialFaceBetweenTwoBlobs_JoinsThem) {
  std::unique_ptr<BoxScene> scene = BuildBoxScene({.x = 4, .y = 4, .z = 4}, BoxBuffers::kBuild, kMaxFaces);
  ASSERT_NE(scene, nullptr);
  scene->MakeLiquid({.x = 0, .y = 0, .z = 0});
  scene->MakeLiquid({.x = 1, .y = 0, .z = 0});
  scene->MakeAir({.x = 0, .y = 0, .z = 1});
  scene->MakeAir({.x = 1, .y = 0, .z = 1});
  scene->OpenPieces();
  const grid::FacePlaceIndex piece = scene->FindFaceBetween({.x = 0, .y = 0, .z = 0}, {.x = 1, .y = 0, .z = 0});
  ASSERT_NE(piece.value, grid::kNoIndex);
  // The piece between the cells is closed (the material blocks it all): each cell has its own air above it.
  scene->snapshot.stored->face_pieces.data()[piece.value] = FacePieceGeometry{};
  const std::vector<BlockingMaterialFace> no_faces;
  const auto apart = BuildPressureEquations(BuildInputs(*scene, no_faces), *scene->held.buffers);
  ASSERT_TRUE(apart.has_value());
  EXPECT_EQ(apart->blobs.size(), 2U);
  const std::vector<BlockingMaterialFace> faces = {BuildFace(piece)};
  const auto together = BuildPressureEquations(BuildInputs(*scene, faces), *scene->held.buffers);
  ASSERT_TRUE(together.has_value());
  EXPECT_EQ(together->blobs.size(), 1U);
  EXPECT_EQ(together->blobs[0].blob_class, BlobClass::kHasReferencePressure);
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::pressure
