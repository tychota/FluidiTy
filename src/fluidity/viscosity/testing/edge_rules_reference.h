// Test-only: which faces an edge shear point reads at solids, and what solid, stick distance, coefficient and velocity
// a missing face takes, stated from contact's shapes, pressure's geometry and plain index lists alone.
//
// Purpose: define the edge rules of the viscous operator (rule M, rule (a) "Stick", rule (b)) without using the rate
//   point builder or its records, so a test compares the builder with a definition and not with itself.
//
// Idea: an edge shear point differentiates one velocity component along the other axis of the plane of the edge: the
//   derivative of u_a along b, for an edge that runs along e. Its nominal pair is the two faces of axis a that lie on
//   the edge's plane across a, one cell width apart along b, on either side of the edge. Each face of the pair is read
//   or missing (rule M). One missing face is replaced by the wall that lies on the plane between the two faces (rule
//   (a), or the material stick); two missing faces, and a missing face with no wall, go to rule (b), which this file
//   leaves to the builder: the result then holds no solid.
//   Rule M gives each face one class, the first test that holds, in this order: no face place (beyond the grid), a near
//   material face, in or on a free solid, then the read test (solved, or a solid-flow face), then not read. A face is
//   solved when the pressure connection of its place has inertia (a liquid end and a not closed piece) and the piece is
//   not closed. Pressure's equations are no input here, so the inertia is read from the piece: a connection exists
//   when one end is liquid, the piece is open (more than 0) and the other end is not solid, which is the face piece
//   end kind kLiquidToLiquid or kLiquidToAir. A face is a solid-flow face when it is closed, its ends are
//   kLiquidToSolid, and its centre lies within kSolidPlaneTolerance x h of the surface of a fixed solid, a driven solid
//   or the domain box.
//   Rule (a) takes the solid whose face lies on the plane through Q, the midpoint of the pair: the faces of the solids
//   that are boxes (free boxes included), flat solids, plates, the closed sides of the domain box and the two flat ends
//   of a cylinder whose axis is a world axis, all with their own axes along the world axes up to quarter turns. A face
//   counts when its out-of-solid normal points from the missing face toward the read face, its plane is within
//   kSolidPlaneTolerance x h of Q and Q lies inside its extent on the other two axes, widened by the same tolerance.
//   The lower solid index wins a tie. The distance is h / 2, the coefficient on the read face is
//   -/+ 0.5 / sqrt(d (d + lambda)) (minus for the lower face of the pair), and the velocity is the solid's at Q.
//   The scene's own pieces. EdgeRuleScene is a view of an EdgeRuleSceneData, which owns the lists and the arrays
//   behind them. Three builders make one: BuildEdgeRuleScene of a shared viscosity scene, BuildRandomGridEdgeRuleScene
//   of a random grid with a box, and BuildHandEdgeRuleScene of a closed box grid with solids and a liquid layer. The
//   cases of the hand table are in tests/viscosity/data/edge_rule_cases.txt, read by ReadEdgeRuleCases and run on the
//   scenes BuildNamedEdgeRuleScene builds. Example: a channel n 4 with the base slip length 0: the interior bottom edge
//   of cell {0,0,0} along Y at x 1/4 and the derivative of u_x has a missing lower face (no cell below the grid) and
//   takes the base box, with d 1/8 m and the coefficient +4 1/m on the upper face.
//
// Words:
//   pair           the two faces of axis a, one cell width apart along b, that an edge derivative reads; the lower
//                  face is the one with the smaller b, index 0 of face_class
//   read face P    the face of the pair that rule M reads; F is the missing one; Q = (P + F) / 2
//   solid-flow face  a closed face on the surface of a fixed solid, a driven solid or the domain box, given at its
//                  solid's flow (design 06 5.7)
//   corner number  0 to 3, the quarter of the edge's lowest cell: bit 0 is the high side of the first axis of the
//                  plane of the edge, bit 1 the high side of the second axis (x before y before z)
// Owns:    EdgeRuleSolid, EdgeRuleScene, EdgeRuleSceneData, FaceClass, EdgeRuleResult, RateEdge, EdgeRuleVariant,
//          EdgePair, FindEdgePair, ComputeFaceClass, ComputeEdgeRuleResult, ComputeReadFaces, CheckEdgeRules,
//          ComputeAreSolidPlanesOffCellPlanes, ComputeIsAnyCellCrossedBySolid, FindNearFacesInLayer,
//          BuildEdgeRuleScene, RandomGridBox, BuildRandomGridEdgeRuleScene, HandSceneSettings, BuildHandEdgeRuleScene,
//          EdgeRuleCase, ReadEdgeRuleCases, BuildNamedEdgeRuleScene
// Uses:    CPU-only guard (base/cpu_only.h), Solid, Box, ComputeDistanceToSolid, ComputeSolidVelocity (contact/
//          solid_shapes.h), StaggeredGrid, GridTables, FacePlaceIndex, CellId, GeometricGrid, GeometrySnapshot,
//          FacePieceGeometry, ViscousScene, SnapSolidDistance, ComputeIsCellCrossedBySolid, RatePointGeometry,
//          BuildNearbyFacePositionsReference, ViscosityFailure, kSolidPlaneTolerance, kFitReach
// Used by: the tests of the viscosity module (the library fluidity_viscosity_test_support), never the library itself
// Read:    docs/method-paper/fluidity-method.typ <sec-viscosity-rate-points>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <array>
#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/viscosity/testing/rate_point_sets_reference.h"
#include "fluidity/viscosity/testing/viscosity_scenes.h"
#include "fluidity/viscosity/viscosity_error.h"

namespace fluidity::viscosity {

// One solid of an edge rule scene: its shape at the start of the step, its slip length (m, +infinity for the domain
// box's free slip) and whether the joint solve moves it (a free solid; a driven plate is moving, not free).
struct EdgeRuleSolid {
  contact::Solid shape;
  double slip_length = 0;
  bool is_free = false;
};

// What the edge rules read: a view of an EdgeRuleSceneData, valid while the data lives.
struct EdgeRuleScene {
  const grid::StaggeredGrid& staggered_grid;
  const pressure::GeometrySnapshot& geometry;
  std::span<const EdgeRuleSolid> solids;  // The index of a solid is its position here.
  std::span<const grid::FacePlaceIndex> near_face_places;  // The near material faces.
  // The cells and face pieces as the crossed-cell test of the rate points reads them. Not in design 06's list of
  // members: that test takes this record, so the scene carries it.
  const RatePointGeometry& rate_point_geometry;
};

// The class rule M gives one face, in the order of the tests of design 06 step 3: classes 1 to 4 with the two read
// classes between classes 3 and 4.
enum class FaceClass : std::uint8_t {
  kSolved,  // Read: face inertia above 0 and not closed.
  kSolidFlowFace,  // Read: closed, kLiquidToSolid, on the surface of a fixed solid, a driven solid or the domain box.
  kMissingNoPlace,  // (class 1) no face place: beyond the grid.
  kMissingNearMaterial,  // (class 2) a near material face.
  kMissingInFreeSolid,  // (class 3) the centre is in or on a free solid.
  kMissingNotRead,  // (class 4) closed or of face inertia 0, and no solid-flow face.
};

// The result for one derivative of one edge.
//
// solid_index is the position in EdgeRuleScene::solids of the solid of rule (a), or -1: rule (b), no wall on the plane,
// both faces read, or the material stick of a near material face. stick_distance is d (m): h / 2 for rule (a) and for
// the material stick, else 0. coefficient is the coefficient on the read face P (1/m, minus for the lower face of the
// pair, plus for the upper): -/+ 0.5 / sqrt(d (d + lambda)) for rule (a), 0 for a slip length of +infinity; -/+ 1 / h
// for the material stick; 0 when solid_index is -1 and there is no stick. velocity is the solid's at Q (m/s, world,
// ComputeSolidVelocity at the start pose, so a free solid's velocity before pressure; its change is R xi at Q), zero
// when solid_index is -1.
struct EdgeRuleResult {
  std::array<FaceClass, 2> face_class = {FaceClass::kSolved, FaceClass::kSolved};  // Lower face, upper face.
  int solid_index = -1;
  double stick_distance = 0;  // m.
  double coefficient = 0;  // 1/m.
  Vec3 velocity{};  // m/s.
};

// An edge as the build makes it once: the lowest touching same-size cell (liquid or not, design 06 D5 step 3), the axis
// the edge runs along, and the corner of that cell (0 to 3, see Words). The results do not depend on which of the four
// cells around the edge names it, with the matching corner number, so the reference reads edges named by any of them.
struct RateEdge {
  grid::CellId lowest_cell{};
  Axis edge_axis = Axis::kX;
  int corner_number = 0;
};

// The wrong rules a builder could follow instead, so a test shows that a check rejects each. The default is the rule.
struct EdgeRuleVariant {
  bool class_from_face_inertia_alone = false;  // A closed face is never a solid-flow face: the x-end faces are missing.
  bool cylinder_cap_slides = false;  // The flat ends of a cylinder are no candidates, as for a free-slip solid.
  bool nearest_solid_from_q = false;  // The solid nearest Q, whatever its faces (decision 46 rejects it).
  bool extent_without_tolerance = false;  // Q must lie inside the exact extent, with no widening.
};

// The two faces of one edge derivative, where they meet and how far apart they are.
struct EdgePair {
  std::array<grid::FacePlaceIndex, 2> faces{};  // Lower along `along_axis`, then upper; kNoIndex beyond the grid.
  Axis along_axis = Axis::kX;  // The axis the pair differentiates along: the other axis of the edge's plane.
  Vec3 point_q{};  // m, world: the midpoint of the two faces, on the plane between them.
  double cell_width = 0;  // m: h, the width of the cells around the edge.
};

// Finds the pair of `edge` for `derivative` (the axis of the differentiated velocity component).
//
// Method: the lowest cell's centre and width give the edge, a half width from the centre on the two axes of the edge's
//   plane (the corner number says on which side), and the two faces of axis `derivative` on the plane across the edge,
//   a cell width apart along the third axis; each is found by the id of its face piece, from the cell's coordinate, so
//   a face beyond the grid has no place. The three other cells around the edge are probed at their centres through the
//   geometric checker: one of another size makes the edge no edge point.
// Fails: kBadInput when the cell is not an active cell of the grid, `derivative` is the edge's own axis, the corner
//   number is outside 0 to 3, or a cell across the edge is another size than the lowest cell.
std::expected<EdgePair, ViscosityFailure>
FindEdgePair(const EdgeRuleScene& scene, const RateEdge& edge, Axis derivative);

// Gives the class rule M gives the face at `face`: (class 1) when its place is kNoIndex, then the tests in the order of
// FaceClass. `cell_width` is the width h (m) of the cells of the pair, for the tolerance kSolidPlaneTolerance x h.
// Reads the geometry's piece at the place, the face's centre and the solids; changes nothing.
FaceClass ComputeFaceClass(
    const EdgeRuleScene& scene,
    grid::FacePlaceIndex face,
    double cell_width,
    EdgeRuleVariant variant = {}
);

// Computes the class of each face of the pair, the solid of rule (a), its distance, coefficient and velocity, for the
// derivative of the velocity component `derivative` (the axis of the differentiated component u; the other axis of
// the edge's plane is the one along which it is differentiated) of `edge`.
//
// Order: the faces are classified (ComputeFaceClass), then the cases: both read, both missing, one missing and a near
//   material face, one missing and a wall.
// Fails: kBadInput when the cell is not an active cell of the grid, `derivative` is the edge's own axis, the corner
//   number is outside 0 to 3, or a cell across the edge is another size than the lowest cell (the edge is no edge
//   point). It does not give kLiquidAtEdgeNotConnected or kNoFacePairForShear: the nearest face pair of rule (b) is
//   left to the builder.
std::expected<EdgeRuleResult, ViscosityFailure>
ComputeEdgeRuleResult(const EdgeRuleScene& scene, const RateEdge& edge, Axis derivative, EdgeRuleVariant variant = {});

// Lists the faces of `axis` that a fitted point of `cell` may read: the candidates of the cell's centre
// (BuildNearbyFacePositionsReference, in its order) that rule M reads, solved faces and solid-flow faces. A missing
// face never enters.
// Requires: `cell` is an active cell of the scene's grid; else the calling test fails and the list is empty.
std::vector<grid::FacePlaceIndex> ComputeReadFaces(const EdgeRuleScene& scene, grid::CellId cell, Axis axis);

// Calls `build_result_of` for both derivatives of every same-size edge that has an edge shear point (the edges of
// BuildRatePointSetsReference) and compares: face classes, solid index and stick distance equal, coefficient and
// velocity within 1e-14 relative (and 1e-300 absolute). Returns the first disagreement as text with the edge, the
// derivative and both results, or the failure of ComputeEdgeRuleResult. Void when every edge agrees.
std::expected<void, std::string>
CheckEdgeRules(const EdgeRuleScene& scene, const std::function<EdgeRuleResult(RateEdge, Axis)>& build_result_of);

// The solid-plane test: whether a plane of the solid lies off the cell face planes. The planes are those of a box, a
// flat solid, a plate or a domain box with its own axes along the world axes (a plane at p is off when
// t = (p - origin) / w has |t - round(t)| > kSolidPlaneTolerance, w the smallest cell width of `frame`; design 06
// 5.7). A solid with other axes, a sphere or a cylinder's wall has no such plane: false is wrong for them, and the
// test fails.
bool ComputeAreSolidPlanesOffCellPlanes(const grid::GridFrame& frame, const contact::Solid& solid);

// Whether any active cell of the scene is crossed by a solid (ComputeIsCellCrossedBySolid, the one crossed-cell
// function of the rate points).
bool ComputeIsAnyCellCrossedBySolid(const EdgeRuleScene& scene);

// The face places of the scene's grid whose centre lies in z of [`low_z`, `high_z`] and within kFitReach cell widths
// of the centre of a liquid cell on each axis, ascending: the near material faces of a layer of material.
std::vector<grid::FacePlaceIndex> FindNearFacesInLayer(const EdgeRuleScene& scene, double low_z, double high_z);

// An owning scene: the solids, the near face places, and what the view needs of the geometry. Held by a unique_ptr
// (the view points into it), never moved or copied.
class EdgeRuleSceneData {
 public:
  struct Owned;

  EdgeRuleSceneData();
  EdgeRuleSceneData(const EdgeRuleSceneData&) = delete;
  EdgeRuleSceneData& operator=(const EdgeRuleSceneData&) = delete;
  EdgeRuleSceneData(EdgeRuleSceneData&&) = delete;
  EdgeRuleSceneData& operator=(EdgeRuleSceneData&&) = delete;
  ~EdgeRuleSceneData();

  std::vector<EdgeRuleSolid> solids;  // A test may add near faces and change slip lengths before Scene().
  std::vector<grid::FacePlaceIndex> near_face_places;
  std::unique_ptr<Owned> owned;  // The grid, geometry and cell lists the view reads; defined in the .cc.

  // The view. Valid while this object lives.
  [[nodiscard]] EdgeRuleScene Scene() const;
};

// Builds the data of a shared viscosity scene: its solids with their slip lengths, `is_free` set for the solids that
// have a free-solid record (the j-th record is the j-th solid, in ascending index, with reports_reaction), no near
// faces. The scene's grid and geometry are read in place: `scene` outlives the result.
std::unique_ptr<EdgeRuleSceneData> BuildEdgeRuleScene(const testing::ViscousScene& scene);

// The box and its position for BuildRandomGridEdgeRuleScene: a fixed contact::Box, slip length 0.
struct RandomGridBox {
  contact::Box shape;
};

// Builds the data of random grid `grid_number` of `built` (grids as the rate point sets are built on them: liquid below
// the plane tilted by 20 degrees about y through {1.5, 1.5, 1.45}), with the solid distance of the one fixed box
// `box.shape` (the exact ComputeDistanceToSolid, not snapped) and the box as the shape of solid 0. `built` outlives the
// result. Fails: the failure of a pressure builder, kBadInput for a grid that does not exist.
std::expected<std::unique_ptr<EdgeRuleSceneData>, pressure::PressureFailure> BuildRandomGridEdgeRuleScene(
    const grid::RandomGridsWithCheckers& built,
    std::size_t grid_number,
    const RandomGridBox& box
);

// A closed grid of one size level with solids and a liquid layer, for the hand cases.
//
// Grid: cell_counts cells of `cell_width` m from the origin. Liquid: fills the grid below z `liquid_height` (m;
// +infinity fills it). Solids: 0 the domain box with `closed_sides` and slip length `domain_slip_length`, then
// `solids`, each at rest unless its own motion says otherwise. The solid distance is the smallest
// ComputeDistanceToSolid, snapped by SnapSolidDistance as the shared viscosity scenes do.
struct HandSceneSettings {
  std::array<int, 3> cell_counts = {1, 1, 1};
  double cell_width = 0.125;  // m.
  contact::ClosedSides closed_sides{};
  double domain_slip_length = 0;  // m.
  std::vector<EdgeRuleSolid> solids;
  double liquid_height = 1e300;  // m.
};

// Builds the data of `settings`. Fails: kBadInput for a count below 1 or a width that is not positive; else the failure
// of a pressure builder.
std::expected<std::unique_ptr<EdgeRuleSceneData>, pressure::PressureFailure> BuildHandEdgeRuleScene(
    const HandSceneSettings& settings
);

// One case of the hand table: the scene's name, the edge, the derivative and the result the table gives.
struct EdgeRuleCase {
  std::string name;
  std::string scene_name;
  RateEdge edge;
  Axis derivative = Axis::kX;
  EdgeRuleResult expected;
};

// Reads the table at `path`. One case a line, fields separated by spaces, `#` starts a comment:
//   name scene size_level x y z edge_axis corner derivative class_low class_high solid d coefficient vx vy vz
// with the axes and the classes as words (X Y Z; solved, solid_flow, no_place, near_material, in_free_solid,
// not_read). Fails with the line number and the problem.
std::expected<std::vector<EdgeRuleCase>, std::string> ReadEdgeRuleCases(const std::string& path);

// Builds the scene of a table's `scene_name`: channel_n4, channel_n4_base_slip, closed_box_n2, boxes_seam,
// boxes_overlap, box_border, floating_cube, near_layer, cylinder_cap_fixed, cylinder_cap_free, air_face,
// closed_side_layer, fitted_box_off_plane. A name that is not listed fails the calling test and gives null.
std::unique_ptr<EdgeRuleSceneData> BuildNamedEdgeRuleScene(std::string_view scene_name);

}  // namespace fluidity::viscosity
