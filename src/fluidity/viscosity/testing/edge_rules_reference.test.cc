#include "fluidity/viscosity/testing/edge_rules_reference.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/mat3.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/viscosity/deformation_rate.h"
#include "fluidity/viscosity/testing/nearby_face_positions_reference.h"
#include "fluidity/viscosity/viscosity_error.h"

#ifndef FLUIDITY_EDGE_RULE_CASES_PATH
#error "the build defines FLUIDITY_EDGE_RULE_CASES_PATH, the hand table of the edge rules"
#endif

namespace fluidity::viscosity {
namespace {

// A solid that stays where it is.
constexpr contact::SolidMotion kNoMotion = {};

constexpr double kCaseTolerance = 1e-14;

// The cases of the hand table whose scene is one of `scene_names`.
std::vector<EdgeRuleCase> FindCasesOf(const std::vector<std::string_view>& scene_names) {
  const std::expected<std::vector<EdgeRuleCase>, std::string> loaded = ReadEdgeRuleCases(FLUIDITY_EDGE_RULE_CASES_PATH);
  if (!loaded.has_value()) {
    ADD_FAILURE() << loaded.error();
    return {};
  }
  std::vector<EdgeRuleCase> chosen;
  for (const EdgeRuleCase& one_case : *loaded) {
    if (std::ranges::find(scene_names, one_case.scene_name) != scene_names.end()) {
      chosen.push_back(one_case);
    }
  }
  return chosen;
}

bool ComputeAreClose(double actual, double expected) {
  return std::abs(actual - expected) <= (kCaseTolerance * std::abs(expected)) + 1e-15;
}

// Whether `actual` is the result of the table: classes and solid index equal, distance, coefficient and velocity close.
bool ComputeIsAsTabled(const EdgeRuleResult& actual, const EdgeRuleResult& expected) {
  return actual.face_class == expected.face_class && actual.solid_index == expected.solid_index
      && ComputeAreClose(actual.stick_distance, expected.stick_distance)
      && ComputeAreClose(actual.coefficient, expected.coefficient)
      && ComputeAreClose(actual.velocity.x, expected.velocity.x)
      && ComputeAreClose(actual.velocity.y, expected.velocity.y)
      && ComputeAreClose(actual.velocity.z, expected.velocity.z);
}

// How many cases of `scene_names` give another result than the table when the reference follows `variant`. Each scene
// is built once. With the default variant the answer is 0.
int ComputeCaseCountOffTable(const std::vector<std::string_view>& scene_names, EdgeRuleVariant variant) {
  int off_table_count = 0;
  for (const std::string_view scene_name : scene_names) {
    const std::unique_ptr<EdgeRuleSceneData> data = BuildNamedEdgeRuleScene(scene_name);
    if (data == nullptr) {
      return -1;
    }
    const EdgeRuleScene scene = data->Scene();
    for (const EdgeRuleCase& one_case : FindCasesOf({scene_name})) {
      const std::expected<EdgeRuleResult, ViscosityFailure> result =
          ComputeEdgeRuleResult(scene, one_case.edge, one_case.derivative, variant);
      if (!result.has_value()) {
        ADD_FAILURE() << one_case.name << ": the reference failed with error "
                      << static_cast<int>(result.error().error);
        ++off_table_count;
        continue;
      }
      const bool is_as_tabled = ComputeIsAsTabled(*result, one_case.expected);
      const bool is_rule = !variant.class_from_face_inertia_alone && !variant.cylinder_cap_slides
          && !variant.nearest_solid_from_q && !variant.extent_without_tolerance;
      if (!is_as_tabled && is_rule) {
        ADD_FAILURE() << one_case.name << ": the table gives solid " << one_case.expected.solid_index << " coefficient "
                      << one_case.expected.coefficient << " d " << one_case.expected.stick_distance
                      << ", the reference gives solid " << result->solid_index << " coefficient " << result->coefficient
                      << " d " << result->stick_distance << " classes " << static_cast<int>(result->face_class[0])
                      << " " << static_cast<int>(result->face_class[1]);
      }
      off_table_count += is_as_tabled ? 0 : 1;
    }
  }
  return off_table_count;
}

// The face of `axis` whose cell on the high side is the cell {x, y, z} of size level 0.
grid::FacePlaceIndex FindFaceBelowCell(const EdgeRuleScene& scene, Axis axis, grid::CellCoord cell) {
  const grid::GridTables tables = scene.staggered_grid.tables(RunOn::kCpu);
  return grid::FindFacePlace(tables, grid::ToFacePieceId(axis, grid::SizeLevel{0}, cell));
}

TEST(EdgeRulesReference, ChannelCases_AreAsTheTableGives) {
  EXPECT_EQ(ComputeCaseCountOffTable({"channel_n4", "channel_n4_base_slip"}, {}), 0);
}

TEST(EdgeRulesReference, ClosedBoxCorner_GivesTheRateOfOnePerSecond) {
  EXPECT_EQ(ComputeCaseCountOffTable({"closed_box_n2"}, {}), 0);
  const std::unique_ptr<EdgeRuleSceneData> data = BuildNamedEdgeRuleScene("closed_box_n2");
  ASSERT_NE(data, nullptr);
  const RateEdge corner = {
      .lowest_cell = grid::ToCellId(grid::SizeLevel{0}, {.x = 0, .y = 0, .z = 0}),
      .edge_axis = Axis::kZ,
  };
  const std::expected<EdgeRuleResult, ViscosityFailure> result = ComputeEdgeRuleResult(data->Scene(), corner, Axis::kX);
  ASSERT_TRUE(result.has_value());
  constexpr double kFaceVelocity = 0.1;  // m/s: a read face at 0.1 m/s gives a rate of 1 1/s at the wall.
  EXPECT_NEAR(result->coefficient * kFaceVelocity, 1.0, 1e-14);
}

TEST(EdgeRulesReference, TwoFixedBoxesTouching_TakeTheLowerIndexWall) {
  EXPECT_EQ(ComputeCaseCountOffTable({"boxes_seam"}, {}), 0);
}

TEST(EdgeRulesReference, TwoFixedBoxesOverlapping_TakeTheLowerIndexWall) {
  EXPECT_EQ(ComputeCaseCountOffTable({"boxes_overlap"}, {}), 0);
}

TEST(EdgeRulesReference, BoxEndingJustShortOfQ_StillGivesItsWall) {
  EXPECT_EQ(ComputeCaseCountOffTable({"box_border"}, {}), 0);
}

TEST(EdgeRulesReference, FreeCube_TakesItsFaceThroughQAndBothFacesOnItsSidePlaneAreMissing) {
  EXPECT_EQ(ComputeCaseCountOffTable({"floating_cube"}, {}), 0);
}

TEST(EdgeRulesReference, NearMaterialFaceAboveTheLayer_TakesTheMaterialStick) {
  EXPECT_EQ(ComputeCaseCountOffTable({"near_layer_low"}, {}), 0);
}

TEST(EdgeRulesReference, NearMaterialFaceBelowTheLayer_TakesTheMaterialStick) {
  EXPECT_EQ(ComputeCaseCountOffTable({"near_layer_mid"}, {}), 0);
}

TEST(EdgeRulesReference, FixedCylinderCap_IsTheWallOfRuleA) {
  EXPECT_EQ(ComputeCaseCountOffTable({"cylinder_cap_fixed"}, {}), 0);
}

TEST(EdgeRulesReference, FreeCylinderCap_IsTheWallOfRuleAAtItsOwnVelocity) {
  EXPECT_EQ(ComputeCaseCountOffTable({"cylinder_cap_free"}, {}), 0);
}

TEST(EdgeRulesReference, AirFace_IsMissingWithNoWallOnItsPlane) {
  EXPECT_EQ(ComputeCaseCountOffTable({"air_face"}, {}), 0);
}

TEST(EdgeRulesReference, ClosedSideAboveTheSurface_IsNotAFaceThatIsRead) {
  EXPECT_EQ(ComputeCaseCountOffTable({"closed_side_layer"}, {}), 0);
}

TEST(EdgeRulesReference, ClassFromFaceInertiaAlone_MakesTheEndFacesMissingAndFailsTheChannelCases) {
  EdgeRuleVariant variant;
  variant.class_from_face_inertia_alone = true;
  EXPECT_GE(ComputeCaseCountOffTable({"channel_n4"}, variant), 3);
}

TEST(EdgeRulesReference, CylinderCapThatSlides_FailsTheFixedCylinderCase) {
  EdgeRuleVariant variant;
  variant.cylinder_cap_slides = true;
  EXPECT_EQ(ComputeCaseCountOffTable({"cylinder_cap_fixed"}, variant), 1);
}

TEST(EdgeRulesReference, CylinderCapThatSlides_FailsTheFreeCylinderCase) {
  EdgeRuleVariant variant;
  variant.cylinder_cap_slides = true;
  EXPECT_EQ(ComputeCaseCountOffTable({"cylinder_cap_free"}, variant), 1);
}

TEST(EdgeRulesReference, NearestSolidFromQ_FailsTheChannelCornerCase) {
  EdgeRuleVariant variant;
  variant.nearest_solid_from_q = true;
  EXPECT_GE(ComputeCaseCountOffTable({"channel_n4"}, variant), 1);
}

TEST(EdgeRulesReference, ExtentWithoutTolerance_LosesTheBoxThatEndsJustShortOfQ) {
  EdgeRuleVariant variant;
  variant.extent_without_tolerance = true;
  EXPECT_EQ(ComputeCaseCountOffTable({"box_border"}, variant), 1);
}

// One naming of the edge along Y at x 1/2, z 1/2 of the cell column y 1: the lowest cell's x and z and its corner.
struct Naming {
  std::int32_t cell_x;
  std::int32_t cell_z;
  int corner_number;
};

// The result of the seam scene's edge named by `naming`, for the derivative of u along `derivative`.
EdgeRuleResult FindResultOfNaming(const EdgeRuleScene& scene, const Naming& naming, Axis derivative) {
  const RateEdge edge = {
      .lowest_cell = grid::ToCellId(grid::SizeLevel{0}, {.x = naming.cell_x, .y = 1, .z = naming.cell_z}),
      .edge_axis = Axis::kY,
      .corner_number = naming.corner_number,
  };
  const std::expected<EdgeRuleResult, ViscosityFailure> result = ComputeEdgeRuleResult(scene, edge, derivative);
  EXPECT_TRUE(result.has_value());
  return result.value_or(EdgeRuleResult{});
}

// The edge along Y at x 1/2, z 1/2 of cell {3,1,4}, corner 1; the same edge from the other three cells around it,
// the third one the lowest touching cell, which holds no liquid.
TEST(EdgeRulesReference, EdgeNamedByAnyOfItsFourCells_GivesOneResult) {
  const std::unique_ptr<EdgeRuleSceneData> data = BuildNamedEdgeRuleScene("boxes_seam");
  ASSERT_NE(data, nullptr);
  const EdgeRuleScene scene = data->Scene();
  const std::array<Naming, 4> namings = {
      Naming{.cell_x = 3, .cell_z = 4, .corner_number = 1},
      Naming{.cell_x = 4, .cell_z = 4, .corner_number = 0},
      Naming{.cell_x = 3, .cell_z = 3, .corner_number = 3},
      Naming{.cell_x = 4, .cell_z = 3, .corner_number = 2},
  };
  for (const Axis derivative : {Axis::kX, Axis::kZ}) {
    const EdgeRuleResult first = FindResultOfNaming(scene, namings[0], derivative);
    for (const Naming& naming : namings) {
      EXPECT_TRUE(ComputeIsAsTabled(FindResultOfNaming(scene, naming, derivative), first))
          << "derivative " << static_cast<int>(derivative);
    }
  }
}

// The error of the reference for `edge`, or kNone when it gives a result, on the channel scene.
ViscosityError FindErrorOfChannelEdge(const RateEdge& edge, Axis derivative) {
  const std::unique_ptr<EdgeRuleSceneData> data = BuildNamedEdgeRuleScene("channel_n4");
  if (data == nullptr) {
    return ViscosityError::kNone;
  }
  const std::expected<EdgeRuleResult, ViscosityFailure> result = ComputeEdgeRuleResult(data->Scene(), edge, derivative);
  return result.has_value() ? ViscosityError::kNone : result.error().error;
}

TEST(EdgeRulesReference, EdgeDerivativeAlongItsOwnAxis_IsBadInput) {
  const grid::CellId cell = grid::ToCellId(grid::SizeLevel{0}, {.x = 0, .y = 0, .z = 1});
  const RateEdge edge = {.lowest_cell = cell, .edge_axis = Axis::kY, .corner_number = 1};
  EXPECT_EQ(FindErrorOfChannelEdge(edge, Axis::kY), ViscosityError::kBadInput);
}

TEST(EdgeRulesReference, CornerNumberOutsideZeroToThree_IsBadInput) {
  const grid::CellId cell = grid::ToCellId(grid::SizeLevel{0}, {.x = 0, .y = 0, .z = 1});
  EXPECT_EQ(
      FindErrorOfChannelEdge({.lowest_cell = cell, .edge_axis = Axis::kY, .corner_number = 4}, Axis::kX),
      ViscosityError::kBadInput
  );
  EXPECT_EQ(
      FindErrorOfChannelEdge({.lowest_cell = cell, .edge_axis = Axis::kY, .corner_number = -1}, Axis::kX),
      ViscosityError::kBadInput
  );
}

TEST(EdgeRulesReference, CellBeyondTheGrid_IsBadInput) {
  const grid::CellId absent = grid::ToCellId(grid::SizeLevel{0}, {.x = 5, .y = 0, .z = 0});
  EXPECT_EQ(
      FindErrorOfChannelEdge({.lowest_cell = absent, .edge_axis = Axis::kY, .corner_number = 1}, Axis::kX),
      ViscosityError::kBadInput
  );
}

TEST(EdgeRulesReference, FaceWithNoPlace_IsMissingNoPlace) {
  const std::unique_ptr<EdgeRuleSceneData> data = BuildNamedEdgeRuleScene("channel_n4");
  ASSERT_NE(data, nullptr);
  EXPECT_EQ(ComputeFaceClass(data->Scene(), grid::FacePlaceIndex{grid::kNoIndex}, 0.25), FaceClass::kMissingNoPlace);
}

TEST(EdgeRulesReference, CheckEdgeRules_AcceptsTheReferenceAndNamesADisagreement) {
  const std::unique_ptr<EdgeRuleSceneData> data = BuildNamedEdgeRuleScene("channel_n4");
  ASSERT_NE(data, nullptr);
  const EdgeRuleScene scene = data->Scene();
  const auto follow = [&scene](EdgeRuleVariant variant) {
    return [&scene, variant](RateEdge edge, Axis derivative) {
      return *ComputeEdgeRuleResult(scene, edge, derivative, variant);
    };
  };
  EXPECT_TRUE(CheckEdgeRules(scene, follow({})).has_value());
  EdgeRuleVariant variant;
  variant.class_from_face_inertia_alone = true;
  const std::expected<void, std::string> disagreement = CheckEdgeRules(scene, follow(variant));
  ASSERT_FALSE(disagreement.has_value());
  EXPECT_NE(disagreement.error().find("derivative of u_"), std::string::npos) << disagreement.error();
}

bool ComputeIsListed(const std::vector<grid::FacePlaceIndex>& faces, grid::FacePlaceIndex face) {
  return std::ranges::any_of(faces, [face](grid::FacePlaceIndex listed) {
    return listed.value == face.value;
  });
}

// Whether a face centre is on the plane x 1/2 at the z cells 2 and 3: the faces the box's end plane makes unread.
bool ComputeIsInsideBoxEndFaces(Vec3 centre) {
  const bool is_on_box_end_plane = std::abs(centre.x - 0.5) < 1e-9;
  const bool is_in_solid_z_cells = std::abs(centre.z - 0.3125) < 1e-9 || std::abs(centre.z - 0.4375) < 1e-9;
  return is_on_box_end_plane && is_in_solid_z_cells;
}

// Compares every candidate face of the cell's x faces with the hand rule (unread on the plane x 1/2 at the z cells 2
// and 3, read elsewhere) and returns how many the hand rule reads.
std::size_t CheckReadFacesAgainstTheHandRule(
    const EdgeRuleScene& scene,
    grid::CellId cell,
    const std::vector<grid::FacePlaceIndex>& read_faces
) {
  const grid::GridTables tables = scene.staggered_grid.tables(RunOn::kCpu);
  const std::vector<NearbyFacePositionReference> candidates =
      BuildNearbyFacePositionsReference(*scene.rate_point_geometry.checker, tables, cell, Axis::kX);
  EXPECT_EQ(candidates.size(), 27U);
  std::size_t expected_read_count = 0;
  for (const NearbyFacePositionReference& candidate : candidates) {
    const bool is_read = ComputeIsListed(read_faces, candidate.face_place);
    const bool should_be_read = !ComputeIsInsideBoxEndFaces(grid::ComputeFacePosition(tables, candidate.face_place));
    EXPECT_EQ(is_read, should_be_read) << "face place " << candidate.face_place.value;
    expected_read_count += should_be_read ? 1 : 0;
  }
  return expected_read_count;
}

// The box x 0.4125 to 3/4, y 1/8 to 3/8, z 1/4 to 1/2 in a closed grid of 8 x 4 x 8 cells of 1/8 m: its plane x 0.4125
// is 0.3 of a cell width above the cell plane x 3/8 (inside the cells x 3). A cell is solid when all 8
// of its corners are on or inside a solid (the domain box counts, so the corners on the walls y 0 and y 1/2 do). By
// hand, for the cell {2,1,3}, whose x faces are the 3 x 3 x 3 candidates on the planes x 1/4, 3/8 and 1/2:
//   the cells x 4, y 0 to 3, z 2 and 3 are solid (corners y from the wall to the box's y planes, z 1/4 to 1/2);
//   the cells x 3 are crossed by the box plane, so they hold liquid, and the faces on x 1/4 and x 3/8 are all solved
//   (18); on x 1/2 the faces of the z cells 2 and 3 (z centres 5/16 and 7/16) have a solid cell at one end and lie
//   0.0875 m inside the box: not a solid-flow face, not read (3 y cells x 2 z cells = 6); the other 3 are solved.
// So 18 + 3 = 21 faces are read and the 6 are not.
TEST(EdgeRulesReference, FittedCellBesideBoxOffTheCellPlanes_ReadsNoFaceInsideTheBox) {
  const std::unique_ptr<EdgeRuleSceneData> data = BuildNamedEdgeRuleScene("fitted_box_off_plane");
  ASSERT_NE(data, nullptr);
  const EdgeRuleScene scene = data->Scene();
  EXPECT_TRUE(ComputeIsAnyCellCrossedBySolid(scene));
  const grid::CellId cell = grid::ToCellId(grid::SizeLevel{0}, {.x = 2, .y = 1, .z = 3});
  const std::vector<grid::FacePlaceIndex> read_faces = ComputeReadFaces(scene, cell, Axis::kX);
  const std::size_t expected_read_count = CheckReadFacesAgainstTheHandRule(scene, cell, read_faces);
  EXPECT_EQ(expected_read_count, 21U);
  EXPECT_EQ(read_faces.size(), 21U);
}

// A box x, y and z from `low` to `high` in a closed grid of `cell_counts` cells of `cell_width`.
std::unique_ptr<EdgeRuleSceneData>
BuildSquareBox(std::array<int, 3> cell_counts, double cell_width, Vec3 low, Vec3 high) {
  HandSceneSettings settings;
  settings.cell_counts = cell_counts;
  settings.cell_width = cell_width;
  settings.closed_sides = {.left = true, .right = true, .front = true, .back = true, .bottom = true, .top = true};
  const contact::Box box = {
      .center = {.x = 0.5 * (low.x + high.x), .y = 0.5 * (low.y + high.y), .z = 0.5 * (low.z + high.z)},
      .axes = kIdentity,
      .half_size = {.x = 0.5 * (high.x - low.x), .y = 0.5 * (high.y - low.y), .z = 0.5 * (high.z - low.z)},
  };
  const contact::Solid solid = contact::ToSolid(box, kNoMotion, 1);
  settings.solids = {
      {
          .shape = solid,
          .slip_length = 0.0,
          .is_free = false,
      },
  };
  auto built = BuildHandEdgeRuleScene(settings);
  if (!built.has_value()) {
    ADD_FAILURE() << "the scene did not build";
    return nullptr;
  }
  return std::move(*built);
}

// A fixed box x [low_x, 3/4], y [1/8, 3/8], z [1/4, 1/2] in a closed grid of 8 x 4 x 8 cells of 1/8 m.
std::unique_ptr<EdgeRuleSceneData> BuildBoxWithLeftPlane(double low_x) {
  return BuildSquareBox({8, 4, 8}, 0.125, {.x = low_x, .y = 0.125, .z = 0.25}, {.x = 0.75, .y = 0.375, .z = 0.5});
}

// What a tolerance case checks about the face between the cells {x - 1, y, z} and {x, y, z}.
void CheckFaceClosedOnSolid(const EdgeRuleScene& scene, Axis axis, grid::CellCoord cell_above_face, double cell_width) {
  const grid::FacePlaceIndex face = FindFaceBelowCell(scene, axis, cell_above_face);
  ASSERT_NE(face.value, grid::kNoIndex);
  const grid::GridTables tables = scene.staggered_grid.tables(RunOn::kCpu);
  const pressure::FacePieceGeometry& piece = scene.geometry.face_pieces->data()[face.value];
  EXPECT_LE(piece.open_area, kSolidPlaneTolerance * grid::ComputeFaceArea(tables, face));
  EXPECT_EQ(piece.ends, pressure::FacePieceEnds::kLiquidToSolid);
  EXPECT_EQ(ComputeFaceClass(scene, face, cell_width), FaceClass::kSolidFlowFace);
}

void CheckBoxPlaneHalfAToleranceOff(double offset) {
  {
    const std::unique_ptr<EdgeRuleSceneData> data = BuildBoxWithLeftPlane(0.5 + offset);
    ASSERT_NE(data, nullptr);
    const EdgeRuleScene scene = data->Scene();
    const grid::GridTables tables = scene.staggered_grid.tables(RunOn::kCpu);
    CheckFaceClosedOnSolid(scene, Axis::kX, {.x = 4, .y = 1, .z = 3}, 0.125);
    const grid::CellPlaceIndex box_cell =
        grid::FindCellPlace(tables, grid::ToCellId(grid::SizeLevel{0}, {.x = 4, .y = 1, .z = 3}));
    EXPECT_EQ(scene.geometry.cells->data()[box_cell.value].content, pressure::CellContent::kSolid);
    EXPECT_FALSE(ComputeIsAnyCellCrossedBySolid(scene)) << "offset " << offset;
    EXPECT_FALSE(ComputeAreSolidPlanesOffCellPlanes(tables.frame, scene.solids[1].shape)) << "offset " << offset;
  }
}

TEST(EdgeRulesReference, BoxPlaneHalfAToleranceBelowAFacePlane_IsOnIt) {
  CheckBoxPlaneHalfAToleranceOff(-0.5 * kSolidPlaneTolerance * 0.125);
}

TEST(EdgeRulesReference, BoxPlaneHalfAToleranceAboveAFacePlane_IsOnIt) {
  CheckBoxPlaneHalfAToleranceOff(0.5 * kSolidPlaneTolerance * 0.125);
}

void CheckBoxPlaneTwoTolerancesOff(double offset) {
  {
    const std::unique_ptr<EdgeRuleSceneData> data = BuildBoxWithLeftPlane(0.5 + offset);
    ASSERT_NE(data, nullptr);
    const EdgeRuleScene scene = data->Scene();
    const grid::GridTables tables = scene.staggered_grid.tables(RunOn::kCpu);
    EXPECT_TRUE(ComputeIsAnyCellCrossedBySolid(scene)) << "offset " << offset;
    EXPECT_TRUE(ComputeAreSolidPlanesOffCellPlanes(tables.frame, scene.solids[1].shape)) << "offset " << offset;
  }
}

TEST(EdgeRulesReference, BoxPlaneTwoTolerancesBelowAFacePlane_IsOffTheCellPlanesAndCrossesACell) {
  CheckBoxPlaneTwoTolerancesOff(-2.0 * kSolidPlaneTolerance * 0.125);
}

TEST(EdgeRulesReference, BoxPlaneTwoTolerancesAboveAFacePlane_IsOffTheCellPlanesAndCrossesACell) {
  CheckBoxPlaneTwoTolerancesOff(2.0 * kSolidPlaneTolerance * 0.125);
}

TEST(EdgeRulesReference, SettlingCubePlaneAt004WithCellsOf001_IsOnTheCellPlanesAfterTheSnap) {
  // The plane 0.03 + 0.01 differs from the lattice value 4 x 0.01 by about 1e-18: not a binary fraction.
  const std::unique_ptr<EdgeRuleSceneData> data =
      BuildSquareBox({6, 6, 6}, 0.01, {.x = 0.02, .y = 0.02, .z = 0.02}, {.x = 0.04, .y = 0.04, .z = 0.04});
  ASSERT_NE(data, nullptr);
  const EdgeRuleScene scene = data->Scene();
  const grid::GridTables tables = scene.staggered_grid.tables(RunOn::kCpu);
  CheckFaceClosedOnSolid(scene, Axis::kZ, {.x = 2, .y = 2, .z = 4}, 0.01);
  const grid::CellPlaceIndex box_cell =
      grid::FindCellPlace(tables, grid::ToCellId(grid::SizeLevel{0}, {.x = 2, .y = 2, .z = 3}));
  EXPECT_EQ(scene.geometry.cells->data()[box_cell.value].content, pressure::CellContent::kSolid);
  EXPECT_FALSE(ComputeIsAnyCellCrossedBySolid(scene));
  EXPECT_FALSE(ComputeAreSolidPlanesOffCellPlanes(tables.frame, scene.solids[1].shape));
}

TEST(EdgeRulesReference, SquareAt01WithCellsOf0005_IsOnTheCellPlanesAfterTheSnap) {
  const std::unique_ptr<EdgeRuleSceneData> data =
      BuildSquareBox({3, 3, 22}, 0.005, {.x = 0.005, .y = 0.005, .z = 0.095}, {.x = 0.010, .y = 0.010, .z = 0.1});
  ASSERT_NE(data, nullptr);
  const EdgeRuleScene scene = data->Scene();
  const grid::GridTables tables = scene.staggered_grid.tables(RunOn::kCpu);
  CheckFaceClosedOnSolid(scene, Axis::kZ, {.x = 1, .y = 1, .z = 20}, 0.005);
  EXPECT_FALSE(ComputeIsAnyCellCrossedBySolid(scene));
  EXPECT_FALSE(ComputeAreSolidPlanesOffCellPlanes(tables.frame, scene.solids[1].shape));
}

}  // namespace
}  // namespace fluidity::viscosity
