#include "fluidity/viscosity/testing/steps_of_scene.h"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <utility>

#include "fluidity/base/axis.h"
#include "fluidity/base/run_on.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/viscosity/rate_point_steps.h"
#include "fluidity/viscosity/testing/edge_rules_reference.h"
#include "fluidity/viscosity/viscosity_error.h"

namespace fluidity::viscosity::testing {

FaceClass ToReferenceClass(EdgeFaceClass face_class) {
  switch (face_class) {
    case EdgeFaceClass::kSolved:
      return FaceClass::kSolved;
    case EdgeFaceClass::kSolidFlowFace:
      return FaceClass::kSolidFlowFace;
    case EdgeFaceClass::kMissingNoPlace:
      return FaceClass::kMissingNoPlace;
    case EdgeFaceClass::kMissingNotRead:
      return FaceClass::kMissingNotRead;
    case EdgeFaceClass::kMissingNearMaterial:
      return FaceClass::kMissingNearMaterial;
    case EdgeFaceClass::kMissingInFreeSolid:
      return FaceClass::kMissingInFreeSolid;
  }
  return FaceClass::kMissingNotRead;
}

StepsOfScene::StepsOfScene(const EdgeRuleScene& scene, std::span<const double> cell_viscosity_by_place) {
  const grid::GridTables tables = scene.staggered_grid.tables(RunOn::kCpu);
  for (const EdgeRuleSolid& solid : scene.solids) {
    solids.push_back(solid.shape);
    solid_slip_length.push_back(solid.slip_length);
  }
  for (const grid::FacePlaceIndex near_face : scene.near_face_places) {
    material_faces.push_back({.face_piece_index = near_face, .material_set = 0, .face_mass = 1.0});
  }
  for (std::size_t index = 0; index < scene.solids.size(); ++index) {
    const EdgeRuleSolid& solid = scene.solids[index];
    if (!solid.is_free) {
      continue;
    }
    free_solids.push_back({
        .mass = 1.0,
        .inertia_at_start =
            {.xx = 1.0, .xy = 0.0, .xz = 0.0, .yx = 0.0, .yy = 1.0, .yz = 0.0, .zx = 0.0, .zy = 0.0, .zz = 1.0},
        .origin_at_start = solid.shape.pose_at_step_start.origin,
        .solid_entry = static_cast<std::uint32_t>(index),
    });
    const contact::SolidMotion& motion = solid.shape.motion;
    for (const double value : {
             motion.linear_velocity.x,
             motion.linear_velocity.y,
             motion.linear_velocity.z,
             motion.angular_velocity.x,
             motion.angular_velocity.y,
             motion.angular_velocity.z,
         }) {
      free_solid_motion.push_back(value);
    }
  }
  const std::size_t place_count = std::size_t{tables.block_count} * grid::kCellPlacesPerBlock;
  cell_viscosity.assign(place_count, 1.0);
  for (std::size_t place = 0; place < cell_viscosity_by_place.size() && place < place_count; ++place) {
    cell_viscosity[place] = cell_viscosity_by_place[place];
  }
  inputs = {
      .tables = tables,
      .geometry = pressure::ToGeometrySnapshotOnProcessor(scene.geometry),
      .cell_viscosity = cell_viscosity.data(),
      .first_place = 0,
      .end_place = static_cast<std::uint32_t>(place_count),
      .face_inertia = nullptr,
      .solids = solids.data(),
      .solid_slip_length = solid_slip_length.data(),
      .solid_count = static_cast<int>(solids.size()),
      .records = {
          .material_faces = material_faces.data(),
          .material_face_count = static_cast<int>(material_faces.size()),
          .free_solids = free_solids.data(),
          .free_solid_count = static_cast<int>(free_solids.size()),
          .free_solid_motion_before_pressure = free_solid_motion.data(),
      },
  };
}

std::pair<Axis, Axis> ToPlaneAxes(Axis edge_axis) {
  switch (edge_axis) {
    case Axis::kX:
      return {Axis::kY, Axis::kZ};
    case Axis::kY:
      return {Axis::kX, Axis::kZ};
    case Axis::kZ:
      return {Axis::kX, Axis::kY};
  }
  return {Axis::kX, Axis::kY};
}

std::expected<EdgeRuleResult, ViscosityFailure>
ComputeStepsResult(const StepsOfScene& steps, RateEdge edge, Axis derivative) {
  const grid::CellPlaceIndex cell = grid::FindCellPlace(steps.inputs.tables, edge.lowest_cell);
  const auto [first_axis, second_axis] = ToPlaneAxes(edge.edge_axis);
  const EdgeFrame frame = FindEdgeFrame(steps.inputs, cell, first_axis, second_axis, edge.corner_number);
  if (!frame.is_edge_point) {
    return std::unexpected(ViscosityFailure{.error = ViscosityError::kBadInput});
  }
  if (!ComputeIsEdgeConnected(steps.inputs, frame)) {
    return std::unexpected(ViscosityFailure{.error = ViscosityError::kLiquidAtEdgeNotConnected, .cell_index = cell});
  }
  const EdgeDerivativeResult derivative_result = ComputeEdgeDerivative(steps.inputs, frame, derivative);
  EdgeRuleResult result;
  result.face_class = {
      ToReferenceClass(derivative_result.face_class[0]),
      ToReferenceClass(derivative_result.face_class[1]),
  };
  result.solid_index = derivative_result.solid_index;
  result.stick_distance = derivative_result.stick_distance;
  result.coefficient = derivative_result.coefficient;
  result.velocity = derivative_result.velocity;
  result.replacement_faces = {derivative_result.replacement_faces[0], derivative_result.replacement_faces[1]};
  result.has_no_face_pair = ComputeHasNoFacePair(derivative_result);
  return result;
}

}  // namespace fluidity::viscosity::testing
