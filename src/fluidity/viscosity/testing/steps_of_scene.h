// Test-only: the edge steps of the rate point builder read from an EdgeRuleScene, in the form of the edge rules
// reference.
//
// Purpose: let a test run ComputeEdgeDerivative on the scene of the reference (its solids, near faces and free solids)
//   and compare the result with the reference's, without each test file keeping its own copy of the mapping.
//
// Idea: StepsOfScene owns what EdgeShearInputs points to (the solids, their slip lengths, the cell viscosities, the
//   near material face records and the free solid records and motions), built from an EdgeRuleScene: its
//   near_face_places become material faces of mass 1 kg and each free solid of the scene becomes a free solid of mass 1
//   kg and inertia 1 kg m2 with the motion of its shape. ComputeStepsResult runs the steps for one derivative of one
//   edge and gives the result in the reference's form. Example: StepsOfScene steps(scene, {}) with a scene of one free
//   box gives steps.free_solids.size() == 1.
//
// Words:
//   follow   the function that CheckEdgeRules calls for an edge and a derivative (edge_rules_reference.h)
// Owns:    ToReferenceClass, StepsOfScene, ToPlaneAxes, ComputeStepsResult
// Uses:    EdgeRuleScene, EdgeRuleResult, RateEdge, FaceClass (viscosity/testing/edge_rules_reference.h),
//          EdgeShearInputs, EdgeFaceClass, FindEdgeFrame, ComputeIsEdgeConnected, ComputeEdgeDerivative,
//          ComputeHasNoFacePair (viscosity/rate_point_steps.h), ViscousMaterialFace, FreeSolidForViscousSolve
//          (viscosity/viscous_solid_types.h), ViscosityFailure (viscosity/viscosity_error.h)
// Used by: tests/viscosity/rate_points_shear.test.cc, tests/viscosity/rate_points_solids.test.cc
// Read:    docs/method-paper/fluidity-method.typ <sec-viscosity-rate-points>

#pragma once

#include <cstdint>
#include <expected>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/viscosity/rate_point_steps.h"
#include "fluidity/viscosity/testing/edge_rules_reference.h"
#include "fluidity/viscosity/viscosity_error.h"
#include "fluidity/viscosity/viscous_solid_types.h"

namespace fluidity::viscosity::testing {

// The class of rule M of the reference for the class of the steps.
FaceClass ToReferenceClass(EdgeFaceClass face_class);

// What the steps read of a scene, kept alive while they run.
struct StepsOfScene {
  std::vector<contact::Solid> solids;
  std::vector<double> solid_slip_length;
  std::vector<double> cell_viscosity;
  std::vector<ViscousMaterialFace> material_faces;
  std::vector<FreeSolidForViscousSolve> free_solids;
  std::vector<double> free_solid_motion;
  EdgeShearInputs inputs{};

  // Reads `scene`; `cell_viscosity_by_place` (Pa s) is the viscosity of every cell place, and 1 Pa s where it is
  // shorter than the places. Holds pointers into its own vectors: do not copy or move it.
  StepsOfScene(const EdgeRuleScene& scene, std::span<const double> cell_viscosity_by_place);
  StepsOfScene(const StepsOfScene&) = delete;
  StepsOfScene& operator=(const StepsOfScene&) = delete;
};

// The two axes of the plane of an edge along `edge_axis`, in the order x, y, z.
std::pair<Axis, Axis> ToPlaneAxes(Axis edge_axis);

// The result of the steps for one derivative `derivative` of `edge`, in the form of the reference. Fails with kBadInput
// when the edge is no edge point and kLiquidAtEdgeNotConnected when its wet quarters do not connect.
std::expected<EdgeRuleResult, ViscosityFailure>
ComputeStepsResult(const StepsOfScene& steps, RateEdge edge, Axis derivative);

}  // namespace fluidity::viscosity::testing
