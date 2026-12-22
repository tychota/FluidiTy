// Functional test of the edge rules reference: the rules on the shared viscosity scenes and on random grids with a box.
//
// Purpose: run the reference over every edge shear point of the shear channel, closed box and liquid block, and of the
//   first 100 random grids with an axis-aligned fixed box on lattice planes and one 0.3 of a cell width off them.
// Checks: every edge's two faces get one class, the same for a face seen from every edge that holds it; every rule (a)
//   solid has a face through Q with d = h / 2 and exactly one read face; and the crossed-cell test of the rate points
//   and the solid-plane test (design 06 5.7) agree at the box.
//   A derivative with no usable pair of rule (b) is flagged has_no_face_pair and is no failure: the only status an edge
//   gives is kLiquidAtEdgeNotConnected. An edge with such a derivative, either one, makes no rate point;
//   the output counts the derivatives with no pair and the edges that make no point.
//   The hand cases of the table whose scenes build slowly (the cylinder scenes and the stretched closed-side layer, 46
//   to 50 ms in debug) run here, not in the unit file (the 50 ms limit of a unit test).
// Uses:    ComputeOffTableCaseCount, ComputeEdgeRuleResult, FindEdgePair, ComputeFaceClass, CheckEdgeRules,
//          BuildEdgeRuleScene, BuildRandomGridEdgeRuleScene (viscosity/testing/edge_rules_reference.h)

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <iostream>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/mat3.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/viscosity/deformation_rate.h"
#include "fluidity/viscosity/testing/edge_rules_reference.h"
#include "fluidity/viscosity/testing/rate_point_sets_reference.h"
#include "fluidity/viscosity/testing/viscosity_scenes.h"
#include "fluidity/viscosity/viscosity_error.h"

#ifndef FLUIDITY_EDGE_RULE_CASES_PATH
#error "the build defines FLUIDITY_EDGE_RULE_CASES_PATH, the hand table of the edge rules"
#endif

namespace fluidity::viscosity {
namespace {

// The first grids of BuildShuffledRandomGrids that the checks read.
constexpr std::size_t kCheckedGridCount = 100;

// The smallest cell width of the random grids: 1 m cells halved 3 times.
constexpr double kSmallestCellWidth = 0.125;

// What the edges of one or more scenes showed.
struct Totals {
  std::size_t edge_count = 0;  // Edge shear points of the reference.
  std::size_t derivative_count = 0;
  std::size_t both_read_count = 0;
  std::size_t both_missing_count = 0;
  std::size_t rule_a_count = 0;  // One face missing, a solid found.
  std::size_t no_solid_count = 0;  // One face missing, no solid: rule (b).
  std::size_t not_connected_count = 0;  // The edge answers kLiquidAtEdgeNotConnected.
  std::size_t no_pair_count = 0;  // Rule (b) finds no pair: the derivative is flagged has_no_face_pair, no failure.
  std::size_t no_point_edge_count = 0;  // Edges with a derivative that has no pair: they make no rate point.
  std::size_t solid_flow_face_count = 0;
  std::size_t no_place_count = 0;
};

bool ComputeIsRead(FaceClass face_class) {
  return face_class == FaceClass::kSolved || face_class == FaceClass::kSolidFlowFace;
}

// The edge of an edge shear point: the axis it runs along and the corner of its lowest cell.
RateEdge ToRateEdge(const RatePointReference& point) {
  Axis edge_axis = Axis::kX;
  for (const Axis axis : {Axis::kX, Axis::kY, Axis::kZ}) {
    if (axis != point.first_axis && axis != point.second_axis) {
      edge_axis = axis;
    }
  }
  return {
      .lowest_cell = point.cell,
      .edge_axis = edge_axis,
      .corner_number = std::countr_zero(static_cast<unsigned>(point.quarters)),
  };
}

// Checks the solid of a pair with one read face and one missing face: the solid has a face through Q (within the
// widened extent), d is h / 2, and the coefficient is 0 only for a solid of slip length +infinity.
void CheckRuleASolid(
    const EdgeRuleScene& scene,
    const EdgePair& pair,
    const EdgeRuleResult& result,
    const std::string& label
) {
  const auto solid_index = static_cast<std::size_t>(result.solid_index);
  const contact::Solid& shape = scene.solids[solid_index].shape;
  const double distance_to_q = contact::ComputeDistanceToSolid(shape, shape.pose_at_step_start, pair.point_q).distance;
  EXPECT_LE(std::abs(distance_to_q), 2.0 * kSolidPlaneTolerance * pair.cell_width) << label;
  EXPECT_EQ(result.stick_distance, 0.5 * pair.cell_width) << label;
  EXPECT_EQ(result.coefficient == 0.0, std::isinf(scene.solids[solid_index].slip_length)) << label;
}

// Checks a rule (b) result: no solid, distance or coefficient, and a replacement pair of two faces that are read, or
// no pair at all (the derivative is flagged has_no_face_pair).
void CheckRuleBPair(
    const EdgeRuleScene& scene,
    const EdgePair& pair,
    const EdgeRuleResult& result,
    const std::string& label
) {
  const bool has_no_solid = result.solid_index == -1 && result.stick_distance == 0.0 && result.coefficient == 0.0;
  EXPECT_TRUE(has_no_solid) << label;
  if (result.replacement_faces[0].value == grid::kNoIndex && result.replacement_faces[1].value == grid::kNoIndex) {
    return;
  }
  const bool is_pair_read = std::ranges::all_of(result.replacement_faces, [&](grid::FacePlaceIndex face) {
    return face.value != grid::kNoIndex && ComputeIsRead(ComputeFaceClass(scene, face, pair.cell_width));
  });
  EXPECT_TRUE(is_pair_read) << label << ": a replacement pair of two faces that are read";
}

// Checks that has_no_face_pair is set exactly for a rule (b) result with no replacement pair.
void CheckFlagOfNoPair(const EdgeRuleResult& result, bool is_rule_b, const std::string& label) {
  const bool is_pair_replaced = result.replacement_faces[0].value != grid::kNoIndex;
  EXPECT_EQ(result.has_no_face_pair, is_rule_b && !is_pair_replaced)
      << label << ": the flag of a derivative with no pair";
}

// What the classes of one pair say about the rule that gives its solid, coefficient and distance.
void CheckSolidOfPair(
    const EdgeRuleScene& scene,
    const EdgePair& pair,
    const EdgeRuleResult& result,
    const std::string& label,
    Totals& totals
) {
  const bool is_lower_read = ComputeIsRead(result.face_class[0]);
  const bool is_upper_read = ComputeIsRead(result.face_class[1]);
  const bool is_pair_replaced = result.replacement_faces[0].value != grid::kNoIndex;
  const bool is_both_missing = !is_lower_read && !is_upper_read;
  const bool is_rule_b = is_both_missing || (result.solid_index < 0 && is_lower_read != is_upper_read);
  EXPECT_TRUE(is_rule_b || !is_pair_replaced) << label << ": a pair replaced outside rule (b)";
  CheckFlagOfNoPair(result, is_rule_b, label);
  totals.both_read_count += is_lower_read && is_upper_read ? 1 : 0;
  totals.both_missing_count += is_both_missing ? 1 : 0;
  totals.no_solid_count += is_rule_b && !is_both_missing ? 1 : 0;
  if (is_rule_b) {
    totals.no_pair_count += is_pair_replaced ? 0 : 1;
    CheckRuleBPair(scene, pair, result, label);
    return;
  }
  if (is_lower_read && is_upper_read) {
    EXPECT_EQ(result.solid_index, -1) << label;
    return;
  }
  ++totals.rule_a_count;
  CheckRuleASolid(scene, pair, result, label);
}

// Checks one face of a pair: the class is the one of the face alone, no face is in a free solid or near material in
// these scenes, and a face has the same class from every edge that holds it.
void CheckFaceOfPair(
    const EdgePair& pair,
    std::size_t face_number,
    FaceClass face_class,
    const EdgeRuleScene& scene,
    const std::string& label,
    std::unordered_map<std::uint32_t, FaceClass>& class_of_face
) {
  const grid::FacePlaceIndex face = pair.faces[face_number];
  EXPECT_EQ(face_class, ComputeFaceClass(scene, face, pair.cell_width)) << label;
  EXPECT_NE(face_class, FaceClass::kMissingInFreeSolid) << label;
  EXPECT_NE(face_class, FaceClass::kMissingNearMaterial) << label;
  EXPECT_EQ(face_class == FaceClass::kMissingNoPlace, face.value == grid::kNoIndex) << label;
  if (face.value == grid::kNoIndex) {
    return;
  }
  const auto [entry, is_new] = class_of_face.emplace(face.value, face_class);
  EXPECT_EQ(entry->second, face_class) << label << ": a face has two classes, place " << entry->first;
}

// Counts the status an edge point answered, which must be kLiquidAtEdgeNotConnected: the reference never fails with
// kNoFacePairForShear.
void CheckStatus(ViscosityError status, const std::string& label, grid::CellId cell, Totals& totals) {
  EXPECT_EQ(status, ViscosityError::kLiquidAtEdgeNotConnected)
      << label << " cell " << cell.value << " status " << static_cast<int>(status);
  totals.not_connected_count += status == ViscosityError::kLiquidAtEdgeNotConnected ? 1 : 0;
}

// Checks one derivative of one edge: its faces, its classes and its solid or pair, or counts its status.
void CheckDerivative(
    const EdgeRuleScene& scene,
    const RateEdge& edge,
    Axis derivative,
    const std::string& label,
    std::unordered_map<std::uint32_t, FaceClass>& class_of_face,
    Totals& totals,
    bool& is_edge_without_point
) {
  const std::expected<EdgePair, ViscosityFailure> pair = FindEdgePair(scene, edge, derivative);
  const std::expected<EdgeRuleResult, ViscosityFailure> result = ComputeEdgeRuleResult(scene, edge, derivative);
  ASSERT_TRUE(pair.has_value()) << label << " cell " << edge.lowest_cell.value;
  if (!result.has_value()) {
    CheckStatus(result.error().error, label, edge.lowest_cell, totals);
    return;
  }
  for (std::size_t face_number = 0; face_number < 2; ++face_number) {
    CheckFaceOfPair(*pair, face_number, result->face_class[face_number], scene, label, class_of_face);
    totals.solid_flow_face_count += result->face_class[face_number] == FaceClass::kSolidFlowFace ? 1 : 0;
    totals.no_place_count += result->face_class[face_number] == FaceClass::kMissingNoPlace ? 1 : 0;
  }
  CheckSolidOfPair(scene, *pair, *result, label, totals);
  is_edge_without_point = is_edge_without_point || result->has_no_face_pair;
}

// Checks every derivative of every edge shear point of `scene` and adds to `totals`.
void CheckEveryEdge(const EdgeRuleScene& scene, const std::string& label, Totals& totals) {
  std::unordered_map<std::uint32_t, FaceClass> class_of_face;
  for (const RatePointReference& point : BuildRatePointSetsReference(scene.rate_point_geometry)) {
    if (point.kind != RatePointKind::kEdgeShear) {
      continue;
    }
    ++totals.edge_count;
    bool is_edge_without_point = false;
    for (const Axis derivative : {point.first_axis, point.second_axis}) {
      ++totals.derivative_count;
      CheckDerivative(scene, ToRateEdge(point), derivative, label, class_of_face, totals, is_edge_without_point);
    }
    totals.no_point_edge_count += is_edge_without_point ? 1 : 0;
  }
}

// The reference against itself through CheckEdgeRules: every edge agrees.
void CheckAgainstItself(const EdgeRuleScene& scene, const std::string& label) {
  const auto follow = [&scene](RateEdge edge, Axis derivative) {
    return ComputeEdgeRuleResult(scene, edge, derivative);
  };
  const std::expected<void, std::string> agreement = CheckEdgeRules(scene, follow);
  EXPECT_TRUE(agreement.has_value()) << label << ": " << (agreement.has_value() ? "" : agreement.error());
}

void WriteTotals(const std::string& label, const Totals& totals) {
  std::cout << label << ": " << totals.edge_count << " edge points, " << totals.derivative_count
            << " derivatives: " << totals.both_read_count << " both read, " << totals.rule_a_count << " rule (a), "
            << totals.no_solid_count << " one missing and no solid (rule (b)), " << totals.both_missing_count
            << " both missing (rule (b)); " << totals.not_connected_count << " not connected; " << totals.no_pair_count
            << " derivatives with no pair (no failure) on " << totals.no_point_edge_count
            << " edges that make no rate point; " << totals.solid_flow_face_count << " solid-flow faces, "
            << totals.no_place_count << " faces with no place\n";
}

TEST(EdgeRules, FixedCylinderCap_IsTheSolidOfRuleA) {
  EXPECT_EQ(ComputeOffTableCaseCount(FLUIDITY_EDGE_RULE_CASES_PATH, {"cylinder_cap_fixed"}), 0);
}

TEST(EdgeRules, FreeCylinderCap_IsTheSolidOfRuleAAtItsOwnVelocity) {
  EXPECT_EQ(ComputeOffTableCaseCount(FLUIDITY_EDGE_RULE_CASES_PATH, {"cylinder_cap_free"}), 0);
}

TEST(EdgeRules, ClosedSideAboveTheSurface_IsNotAFaceThatIsRead) {
  EXPECT_EQ(ComputeOffTableCaseCount(FLUIDITY_EDGE_RULE_CASES_PATH, {"closed_side_layer"}), 0);
}

TEST(EdgeRules, CylinderCapThatSlides_FailsTheFixedCylinderCase) {
  EdgeRuleVariant variant;
  variant.cylinder_cap_slides = true;
  EXPECT_EQ(ComputeOffTableCaseCount(FLUIDITY_EDGE_RULE_CASES_PATH, {"cylinder_cap_fixed"}, variant), 1);
}

TEST(EdgeRules, CylinderCapThatSlides_FailsTheFreeCylinderCase) {
  EdgeRuleVariant variant;
  variant.cylinder_cap_slides = true;
  EXPECT_EQ(ComputeOffTableCaseCount(FLUIDITY_EDGE_RULE_CASES_PATH, {"cylinder_cap_free"}, variant), 1);
}

TEST(EdgeRules, ShearChannel_EveryEdgeFollowsTheRules) {
  testing::ShearChannelSettings settings;
  settings.n = 8;
  settings.base_slip_length = 0.125;
  auto built = testing::BuildViscousScene(settings);
  ASSERT_TRUE(built.has_value());
  const std::unique_ptr<EdgeRuleSceneData> data = BuildEdgeRuleScene(**built);
  Totals totals;
  CheckEveryEdge(data->Scene(), "channel n 8", totals);
  CheckAgainstItself(data->Scene(), "channel n 8");
  WriteTotals("channel n 8", totals);
  EXPECT_GT(totals.rule_a_count, 0U);
  EXPECT_GT(totals.solid_flow_face_count, 0U);
}

TEST(EdgeRules, ClosedBox_EveryEdgeFollowsTheRules) {
  auto built = testing::BuildViscousScene(testing::ClosedBoxSettings{.n = 4, .w = 0.1});
  ASSERT_TRUE(built.has_value());
  const std::unique_ptr<EdgeRuleSceneData> data = BuildEdgeRuleScene(**built);
  Totals totals;
  CheckEveryEdge(data->Scene(), "closed box n 4", totals);
  CheckAgainstItself(data->Scene(), "closed box n 4");
  WriteTotals("closed box n 4", totals);
  EXPECT_GT(totals.rule_a_count, 0U);
}

TEST(EdgeRules, LiquidBlockWithAFixedBox_EveryEdgeFollowsTheRules) {
  // A fixed box inside the liquid cube, on the lattice planes.
  testing::LiquidBlockInAirSettings settings;
  settings.n = 8;
  settings.solids = {
      {
          .center = {.x = 0.5, .y = 0.5, .z = 0.5},
          .axes = kIdentity,
          .half_size = {.x = 0.125, .y = 0.125, .z = 0.125},
      },
  };
  auto built = testing::BuildViscousScene(settings);
  ASSERT_TRUE(built.has_value());
  const std::unique_ptr<EdgeRuleSceneData> data = BuildEdgeRuleScene(**built);
  EXPECT_FALSE(data->solids[1].is_free);
  Totals totals;
  CheckEveryEdge(data->Scene(), "liquid block n 8", totals);
  CheckAgainstItself(data->Scene(), "liquid block n 8");
  WriteTotals("liquid block n 8", totals);
  EXPECT_GT(totals.rule_a_count, 0U);
  EXPECT_EQ(totals.no_pair_count, 24U);
  EXPECT_EQ(totals.no_point_edge_count, 24U);  // Each edge has one derivative with no pair: 294 - 24 points are made.
  EXPECT_FALSE(ComputeIsAnyCellCrossedBySolid(data->Scene()));
  const grid::GridFrame frame = (**built).pressure_scene->test_grid.grid.tables(RunOn::kCpu).frame;
  EXPECT_FALSE(ComputeAreSolidPlanesOffCellPlanes(frame, data->solids[1].shape));
}

// A box [1, 2]^3 shifted by `shift` m on every axis, as a RandomGridBox.
RandomGridBox BuildShiftedBox(double shift) {
  return {
      .shape = {
          .center = {.x = 1.5 + shift, .y = 1.5 + shift, .z = 1.5 + shift},
          .axes = kIdentity,
          .half_size = {.x = 0.5, .y = 0.5, .z = 0.5},
      },
  };
}

// Checks that no edge failed and that the edges that make no rate point are the expected number (the random grids
// hold some: a derivative with no pair, counted once for an edge whose two derivatives both have none).
void CheckNoFailureAndNoPointEdges(const Totals& totals, std::size_t expected_no_point_edge_count) {
  EXPECT_EQ(totals.not_connected_count, 0U);
  EXPECT_GT(totals.no_pair_count, 0U);
  EXPECT_EQ(totals.no_point_edge_count, expected_no_point_edge_count);
}

// Builds random grid `grid_number` with the box shifted by `shift`, checks every edge and the two plane tests, and
// returns whether a cell is crossed.
bool CheckRandomGrid(
    const grid::RandomGridsWithCheckers& built,
    std::size_t grid_number,
    double shift,
    Totals& totals
) {
  auto data = BuildRandomGridEdgeRuleScene(built, grid_number, BuildShiftedBox(shift));
  EXPECT_TRUE(data.has_value()) << "grid " << grid_number;
  if (!data.has_value()) {
    return false;
  }
  const EdgeRuleScene scene = (*data)->Scene();
  const bool is_crossed = ComputeIsAnyCellCrossedBySolid(scene);
  const grid::GridFrame frame = scene.staggered_grid.tables(RunOn::kCpu).frame;
  const bool are_planes_off = ComputeAreSolidPlanesOffCellPlanes(frame, scene.solids[0].shape);
  EXPECT_EQ(is_crossed, are_planes_off) << "grid " << grid_number << " shift " << shift;
  CheckEveryEdge(scene, "grid " + std::to_string(grid_number), totals);
  return is_crossed;
}

TEST(EdgeRules, RandomGridsWithABoxOnLatticePlanes_FollowTheRulesAndCrossNoCell) {
  const auto start = std::chrono::steady_clock::now();
  const grid::RandomGridsWithCheckers& built = grid::FindRandomGridsWithCheckers();
  ASSERT_GE(built.grids.size(), kCheckedGridCount);
  Totals totals;
  std::size_t crossed_grid_count = 0;
  for (std::size_t grid_number = 0; grid_number < kCheckedGridCount; ++grid_number) {
    crossed_grid_count += CheckRandomGrid(built, grid_number, 0.0, totals) ? 1 : 0;
  }
  WriteTotals("random grids, box on lattice planes", totals);
  EXPECT_EQ(crossed_grid_count, 0U);
  EXPECT_GT(totals.rule_a_count, 0U);
  EXPECT_GT(totals.no_place_count, 0U);
  // 181,838 edge shear points in the geometry alone, 170,119 of them made.
  CheckNoFailureAndNoPointEdges(totals, 11719);
  const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
  std::cout << "random grids on planes: " << elapsed.count() << " s\n";
}

TEST(EdgeRules, RandomGridsWithABoxOffTheLatticePlanes_FollowTheRulesAndCrossACell) {
  const auto start = std::chrono::steady_clock::now();
  const grid::RandomGridsWithCheckers& built = grid::FindRandomGridsWithCheckers();
  ASSERT_GE(built.grids.size(), kCheckedGridCount);
  Totals totals;
  std::size_t crossed_grid_count = 0;
  for (std::size_t grid_number = 0; grid_number < kCheckedGridCount; ++grid_number) {
    // 0.3 of the smallest cell width moves the planes at 1 m and 2 m off the cell planes of every size level.
    crossed_grid_count += CheckRandomGrid(built, grid_number, 0.3 * kSmallestCellWidth, totals) ? 1 : 0;
  }
  WriteTotals("random grids, box 0.3 w off the planes", totals);
  EXPECT_EQ(crossed_grid_count, kCheckedGridCount);
  // 169,194 edge shear points in the geometry alone, 159,008 of them made.
  CheckNoFailureAndNoPointEdges(totals, 10186);
  const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
  std::cout << "random grids off planes: " << elapsed.count() << " s\n";
}

}  // namespace
}  // namespace fluidity::viscosity
