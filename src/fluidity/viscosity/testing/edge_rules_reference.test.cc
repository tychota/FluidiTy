#include "fluidity/viscosity/testing/edge_rules_reference.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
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
#include "fluidity/viscosity/testing/rate_point_sets_reference.h"
#include "fluidity/viscosity/testing/viscosity_scenes.h"
#include "fluidity/viscosity/viscosity_error.h"

#ifndef FLUIDITY_EDGE_RULE_CASES_PATH
#error "the build defines FLUIDITY_EDGE_RULE_CASES_PATH, the hand table of the edge rules"
#endif

namespace fluidity::viscosity {
namespace {

// A solid that stays where it is.
constexpr contact::SolidMotion kNoMotion = {};

// Whether two results are the same: the same classes, solid, distance, coefficient, velocity, replacement pair and
// has_no_face_pair.
bool ComputeAreSameResult(const EdgeRuleResult& first, const EdgeRuleResult& second) {
  return first.face_class == second.face_class && first.solid_index == second.solid_index
      && first.stick_distance == second.stick_distance && first.coefficient == second.coefficient
      && first.velocity.x == second.velocity.x && first.velocity.y == second.velocity.y
      && first.velocity.z == second.velocity.z && first.replacement_faces[0].value == second.replacement_faces[0].value
      && first.replacement_faces[1].value == second.replacement_faces[1].value
      && first.has_no_face_pair == second.has_no_face_pair;
}

// How many cases of `scene_names` give another answer than the table when the reference follows `variant`.
int ComputeCaseCountOffTable(const std::vector<std::string_view>& scene_names, EdgeRuleVariant variant) {
  return ComputeOffTableCaseCount(FLUIDITY_EDGE_RULE_CASES_PATH, scene_names, variant);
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
  constexpr double kFaceVelocity = 0.1;  // m/s: a read face at 0.1 m/s gives a rate of 1 1/s at the closed side.
  EXPECT_NEAR(result->coefficient * kFaceVelocity, 1.0, 1e-14);
}

TEST(EdgeRulesReference, TwoFixedBoxesTouching_TakeTheLowerIndexSolid) {
  EXPECT_EQ(ComputeCaseCountOffTable({"boxes_seam"}, {}), 0);
}

TEST(EdgeRulesReference, TwoFixedBoxesOverlapping_TakeTheLowerIndexSolid) {
  EXPECT_EQ(ComputeCaseCountOffTable({"boxes_overlap"}, {}), 0);
}

TEST(EdgeRulesReference, BoxEndingJustShortOfQ_StillCounts) {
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

TEST(EdgeRulesReference, DrivenPlate_GivesItsVelocityAtQ) {
  EXPECT_EQ(ComputeCaseCountOffTable({"channel_n4_top_speed"}, {}), 0);
}

TEST(EdgeRulesReference, AirFace_TakesTheNearestPairByTheSquaredOffset) {
  EXPECT_EQ(ComputeCaseCountOffTable({"air_face"}, {}), 0);
}

TEST(EdgeRulesReference, AirFaceWithTwoPairsAtTheSameOffset_TakesTheLowerFacePlace) {
  EXPECT_EQ(ComputeCaseCountOffTable({"air_face_tie"}, {}), 0);
}

// The four derivatives with no usable pair: each is a result flagged has_no_face_pair, with no coefficient, no solid
// and no replacement pair, not a failure (the table gives them as `no_pair` with solid -1, d 0, coefficient 0).
TEST(EdgeRulesReference, LayerOneCellThickOnABox_MakesNoRatePoint) {
  EXPECT_EQ(ComputeCaseCountOffTable({"air_face_on_box"}, {}), 0);
}

TEST(EdgeRulesReference, EdgeWetOnlyInCellsWhoseCentreIsInAir_MakesNoRatePoint) {
  EXPECT_EQ(ComputeCaseCountOffTable({"air_film"}, {}), 0);
}

TEST(EdgeRulesReference, GridEndWithNoSolid_MakesNoRatePoint) {
  EXPECT_EQ(ComputeCaseCountOffTable({"one_layer_open"}, {}), 0);
}

TEST(EdgeRulesReference, SizeChangeOneCellAway_MakesNoRatePoint) {
  EXPECT_EQ(ComputeCaseCountOffTable({"block_size_change"}, {}), 0);
}

// The wrong rule that fails the build for a derivative with no pair: each of the four cases above differs from the
// table.
TEST(EdgeRulesReference, FailOnNoPair_FailsEachOfTheFourCases) {
  EdgeRuleVariant variant;
  variant.fail_on_no_pair = true;
  EXPECT_EQ(ComputeCaseCountOffTable({"air_face_on_box"}, variant), 1);
  EXPECT_EQ(ComputeCaseCountOffTable({"air_film"}, variant), 1);
  EXPECT_EQ(ComputeCaseCountOffTable({"one_layer_open"}, variant), 1);
  EXPECT_EQ(ComputeCaseCountOffTable({"block_size_change"}, variant), 1);
}

// The edge shear points of a list.
std::size_t ComputeEdgePointCount(const std::vector<RatePointReference>& points) {
  return static_cast<std::size_t>(std::ranges::count_if(points, [](const RatePointReference& point) {
    return point.kind == RatePointKind::kEdgeShear;
  }));
}

// The XY shear points of a list: the edges along Z.
std::size_t ComputeAlongZEdgePointCount(const std::vector<RatePointReference>& points) {
  return static_cast<std::size_t>(std::ranges::count_if(points, [](const RatePointReference& point) {
    return point.kind == RatePointKind::kEdgeShear && point.first_axis == Axis::kX && point.second_axis == Axis::kY;
  }));
}

// The edge of the table's case `open_layer_u_x`: along Y at x 0.2, z 0 of cell {1,1,0}, corner 1. Its derivative of u_x
// has no face pair; its derivative of u_z reads both nominal faces.
constexpr RateEdge kOpenLayerEdge = {
    .lowest_cell = grid::ToCellId(grid::SizeLevel{0}, {.x = 1, .y = 1, .z = 0}),
    .edge_axis = Axis::kY,
    .corner_number = 1,
};

TEST(EdgeRulesReference, EdgeWithOneDerivativeThatHasNoPair_MakesNoRatePoint) {
  const std::unique_ptr<EdgeRuleSceneData> data = BuildNamedEdgeRuleScene("one_layer_open");
  ASSERT_NE(data, nullptr);
  const EdgeRuleScene scene = data->Scene();
  const std::expected<EdgeRuleResult, ViscosityFailure> of_x = ComputeEdgeRuleResult(scene, kOpenLayerEdge, Axis::kX);
  const std::expected<EdgeRuleResult, ViscosityFailure> of_z = ComputeEdgeRuleResult(scene, kOpenLayerEdge, Axis::kZ);
  ASSERT_TRUE(of_x.has_value());
  ASSERT_TRUE(of_z.has_value());
  EXPECT_TRUE(of_x->has_no_face_pair);
  EXPECT_FALSE(of_z->has_no_face_pair);
  EXPECT_TRUE(ComputeIsEdgeWithoutRatePoint(scene, kOpenLayerEdge));
}

TEST(EdgeRulesReference, EdgeWithAPairForBothDerivatives_MakesARatePoint) {
  const std::unique_ptr<EdgeRuleSceneData> data = BuildNamedEdgeRuleScene("channel_n4");
  ASSERT_NE(data, nullptr);
  const grid::CellId interior_cell = grid::ToCellId(grid::SizeLevel{0}, {.x = 0, .y = 0, .z = 0});
  EXPECT_FALSE(ComputeIsEdgeWithoutRatePoint(
      data->Scene(),
      {.lowest_cell = interior_cell, .edge_axis = Axis::kY, .corner_number = 1}
  ));
}

TEST(EdgeRulesReference, SetsOfALayerOfOneCell_DropTheEdgesWithoutAPair) {
  // The layer of 4 x 4 x 1 cells open above and below has 105 edges that are edge points: 40 along X, 40 along Y and 25
  // along Z. Along X and Y, the derivative of the component across the plane of the edge has one missing face and no
  // solid, and no cell beyond the layer to give a pair: those 80 edges make no rate point. The 25 edges along Z
  // differentiate within the layer and keep theirs.
  const std::unique_ptr<EdgeRuleSceneData> data = BuildNamedEdgeRuleScene("one_layer_open");
  ASSERT_NE(data, nullptr);
  const EdgeRuleScene scene = data->Scene();
  const std::vector<RatePointReference> from_geometry = BuildRatePointSetsReference(scene.rate_point_geometry);
  const std::vector<RatePointReference> of_scene = BuildRatePointSetsReferenceOfScene(scene);
  EXPECT_EQ(ComputeEdgePointCount(from_geometry), 105U) << "edge points from geometry alone";
  EXPECT_EQ(ComputeEdgePointCount(of_scene), 25U) << "edge points of the scene";
  EXPECT_EQ(ComputeAlongZEdgePointCount(of_scene), 25U) << "edge points along Z of the scene";
}

TEST(EdgeRulesReference, WetQuartersThatMeetOnlyAtTheEdge_AreNotConnected) {
  EXPECT_EQ(ComputeCaseCountOffTable({"diagonal_liquid"}, {}), 0);
}

TEST(EdgeRulesReference, ClassFromFaceInertiaAlone_MakesTheEndFacesMissingAndFailsTheChannelCases) {
  EdgeRuleVariant variant;
  variant.class_from_face_inertia_alone = true;
  EXPECT_GE(ComputeCaseCountOffTable({"channel_n4"}, variant), 3);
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
      EXPECT_TRUE(ComputeAreSameResult(FindResultOfNaming(scene, naming, derivative), first))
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

// The size change of the channel at n 4: cells of 1/4 m below z 1/2 (size level 1) and of 1/2 m above (size level 0).
TEST(EdgeRulesReference, EdgeBesideASizeChange_IsBadInput) {
  testing::ShearChannelSettings settings;
  settings.layout = testing::SceneLayout::kSizeChange;
  settings.n = 4;
  auto built = testing::BuildViscousScene(settings);
  ASSERT_TRUE(built.has_value());
  const std::unique_ptr<EdgeRuleSceneData> data = BuildEdgeRuleScene(**built);
  // The small cell {0,1,1} of size level 1 spans z 1/4 to 1/2; its corner 3 along Y is the edge at x 1/4, z 1/2, whose
  // cells above are 1/2 m cells.
  const grid::CellId top_cell = grid::ToCellId(grid::SizeLevel{1}, {.x = 0, .y = 1, .z = 1});
  const std::expected<EdgeRuleResult, ViscosityFailure> beside_change = ComputeEdgeRuleResult(
      data->Scene(),
      {.lowest_cell = top_cell, .edge_axis = Axis::kY, .corner_number = 3},
      Axis::kX
  );
  ASSERT_FALSE(beside_change.has_value());
  EXPECT_EQ(beside_change.error().error, ViscosityError::kBadInput);
  // The same corner of the cell below it: the four cells around the edge x 1/4, z 1/4 are all small.
  const grid::CellId low_cell = grid::ToCellId(grid::SizeLevel{1}, {.x = 0, .y = 1, .z = 0});
  const std::expected<EdgeRuleResult, ViscosityFailure> among_small = ComputeEdgeRuleResult(
      data->Scene(),
      {.lowest_cell = low_cell, .edge_axis = Axis::kY, .corner_number = 3},
      Axis::kX
  );
  EXPECT_TRUE(among_small.has_value());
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
      return ComputeEdgeRuleResult(scene, edge, derivative, variant);
    };
  };
  EXPECT_TRUE(CheckEdgeRules(scene, follow({})).has_value());
  EdgeRuleVariant variant;
  variant.class_from_face_inertia_alone = true;
  const std::expected<void, std::string> disagreement = CheckEdgeRules(scene, follow(variant));
  ASSERT_FALSE(disagreement.has_value());
  EXPECT_NE(disagreement.error().find("derivative of u_"), std::string::npos) << disagreement.error();
}

// Runs CheckEdgeRules on the scene named `scene_name` with builders that follow the reference, then with one that
// changes its answer by `change` where it can; returns the text of the first disagreement of the changed builder ("" if
// it agreed). The faithful builder must agree.
std::string FindDisagreementWithChange(
    std::string_view scene_name,
    const std::function<
        std::expected<EdgeRuleResult, ViscosityFailure>(std::expected<EdgeRuleResult, ViscosityFailure>)>& change
) {
  const std::unique_ptr<EdgeRuleSceneData> data = BuildNamedEdgeRuleScene(scene_name);
  if (data == nullptr) {
    return "no scene";
  }
  const EdgeRuleScene scene = data->Scene();
  const auto follow = [&scene](RateEdge edge, Axis derivative) {
    return ComputeEdgeRuleResult(scene, edge, derivative);
  };
  EXPECT_TRUE(CheckEdgeRules(scene, follow).has_value());
  const std::expected<void, std::string> changed = CheckEdgeRules(scene, [&](RateEdge edge, Axis derivative) {
    return change(follow(edge, derivative));
  });
  return changed.has_value() ? "" : changed.error();
}

TEST(EdgeRulesReference, CheckEdgeRules_RejectsAPairThatIsNotTheReferences) {
  // A pair one face place further on: the next face of the same axis, as a pair of another offset would be.
  const std::string disagreement = FindDisagreementWithChange("air_face_tie", [](auto answer) {
    if (answer.has_value() && answer->replacement_faces[0].value != grid::kNoIndex) {
      answer->replacement_faces[0].value += 1;
      answer->replacement_faces[1].value += 1;
    }
    return answer;
  });
  EXPECT_NE(disagreement.find("replacement faces"), std::string::npos) << disagreement;
  EXPECT_NE(disagreement.find("size level"), std::string::npos) << disagreement;
}

TEST(EdgeRulesReference, CheckEdgeRules_RejectsAFlagThatIsNotTheReferences) {
  const std::string cleared = FindDisagreementWithChange("one_layer_open", [](auto answer) {
    if (answer.has_value()) {
      answer->has_no_face_pair = false;
    }
    return answer;
  });
  EXPECT_NE(cleared.find("reference gives"), std::string::npos) << cleared;
  EXPECT_NE(cleared.find("no face pair"), std::string::npos) << cleared;
}

TEST(EdgeRulesReference, CheckEdgeRules_RejectsAMissingStatus) {
  const std::string missing = FindDisagreementWithChange("diagonal_liquid", [](auto answer) {
    return answer.has_value() ? answer : std::expected<EdgeRuleResult, ViscosityFailure>{EdgeRuleResult{}};
  });
  EXPECT_NE(missing.find("build gives classes"), std::string::npos) << missing;
  EXPECT_NE(missing.find("reference gives status"), std::string::npos) << missing;
}

TEST(EdgeRulesReference, CheckEdgeRules_RejectsAWrongStatus) {
  const std::string wrong = FindDisagreementWithChange("diagonal_liquid", [](auto answer) {
    if (!answer.has_value()) {
      return std::expected<EdgeRuleResult, ViscosityFailure>{
          std::unexpected(ViscosityFailure{.error = ViscosityError::kNoFacePairForShear})
      };
    }
    return answer;
  });
  EXPECT_NE(wrong.find("build gives status"), std::string::npos) << wrong;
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
// of its corners are on or inside a solid (the domain box counts, so the corners on the sides y 0 and y 1/2 do). By
// hand, for the cell {2,1,3}, whose x faces are the 3 x 3 x 3 candidates on the planes x 1/4, 3/8 and 1/2:
//   the cells x 4, y 0 to 3, z 2 and 3 are solid (corners y from the domain side to the box's y planes, z 1/4 to 1/2);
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
  // The edge along Y at x 3/8, z 3/8 of this cell (corner 1) has the crossed cell {3,1,3} at it: no edge point.
  const std::expected<EdgeRuleResult, ViscosityFailure> beside_crossed_cell =
      ComputeEdgeRuleResult(scene, {.lowest_cell = cell, .edge_axis = Axis::kY, .corner_number = 1}, Axis::kX);
  ASSERT_FALSE(beside_crossed_cell.has_value());
  EXPECT_EQ(beside_crossed_cell.error().error, ViscosityError::kBadInput);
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
  // The box's centre and half size give its high plane 0.04 exactly (0.5 (0.02 + 0.04) + 0.5 (0.04 - 0.02) is 4 x 0.01
  // in doubles) and its low plane 0.019999999999999997, 3.5e-18 off 2 x 0.01. The face checked lies on the exact plane,
  // so this case shows that a plane at a decimal fraction of the cell width stays closed, not the snap.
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
