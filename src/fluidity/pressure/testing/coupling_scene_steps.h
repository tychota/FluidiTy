// Test-only: the arrays and the steps that the scenes of a liquid coupled with a light solid or a gas pocket share.
//
// Purpose: give the sealed gas and snow layer scene tests one way to hold the arrays of a solve, to run one solve, to
//   start a step from a carried velocity and to carry the flow of the connections to the next step.
//
// Idea: a coupled scene runs many solves of one scene, each from the velocity the last one left. BuildSolveOutputs
//   holds the arrays a solve writes, SolveEquationInputs builds the equations of the inputs and solves them,
//   ApplyVelocityBeforePressure sets the velocity before pressure of every face place, and CopyConnectionVelocity keeps
//   the velocity after pressure of the connections for the next step. Example: a run of 3 steps calls
//   ApplyVelocityBeforePressure, SolveEquationInputs and CopyConnectionVelocity once each a step, and gives the copy
//   to the next ApplyVelocityBeforePressure as the carried velocity.
//
// Words:
//   connection piece   a face place that the solve took as a connection of two cells
//   carried velocity   the velocity after pressure of the connections, 0 at every other face place
// Owns:    SolveOutputsCounts, SolveOutputs, BuildSolveOutputs, StepSolution, SolveEquationInputs, ScenePockets,
//          FindPocketsOfScene, SolveAndCopyOut, ZFaceVelocity,
//          ApplyVelocityBeforePressure, ComputeFacePlaceCount, CopyConnectionVelocity
// Uses:    CPU-only guard (base/cpu_only.h), HeldCellValues, HeldFaceValues (pressure/testing/held_values.h),
//          EquationScene (pressure/testing/pressure_scenes.h), SolvedArrays, SolveResult, SolveSettings
//          (pressure/pressure_solve.h), EquationInputs (pressure/pressure_equations.h), StaggeredGrid
// Implementation uses: BuildPressureEquations, SolvePressure, ToPressureArrays
// Used by: the sealed gas and snow layer scene tests, scene_runs.cc and the batched scenes (the library
//          fluidity_pressure_test_support), never the library itself
// Read:    docs/method-paper/fluidity-method.typ <sec-pressure-solve>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/pressure/air_pockets.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_solve.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {

// How many entries the arrays of a solve hold beside the pressure and the velocity.
struct SolveOutputsCounts {
  std::size_t sealed_gas_blob_count = 0;  // One sealed_gas_pressure entry for each blob.
  std::size_t blocking_material_face_count = 0;  // One material velocity entry for each face.
};

// The arrays one solve writes, with the memory they live in. Held by a unique_ptr, so the pointers in `arrays` stay
// valid.
struct SolveOutputs {
  HeldCellValues<double> pressure;  // Pa above the atmosphere.
  HeldFaceValues<double> velocity;  // m/s along +axis.
  std::vector<double> sealed_gas_pressure;  // Pa above the atmosphere, one per blob.
  std::vector<double> material_velocity;  // m/s along +axis, one per blocking-material face.
  SolvedArrays arrays;
};

// Builds the arrays of a solve over `staggered_grid`, all 0. Null when a builder failed.
std::unique_ptr<SolveOutputs> BuildSolveOutputs(const grid::StaggeredGrid& staggered_grid, SolveOutputsCounts counts);

// What one solve of a step measured.
struct StepSolution {
  bool solved = false;  // False when the equations or the solve failed (the failing call also fails the test).
  SolveResult result;
  std::vector<std::uint32_t> connection_pieces;  // The face places that were connections of the solve, in order.
};

// Builds the equations of `inputs` in the buffers of `scene` and solves them with `settings` into `outputs`. A failure
// of either call is an EXPECT failure and gives a solution with `solved` false and no pieces.
StepSolution SolveEquationInputs(
    EquationScene& scene,
    const EquationInputs& inputs,
    const SolveSettings& settings,
    SolveOutputs& outputs
);

// The air pockets of a scene, with the arrays FindAirPockets writes. Held by a unique_ptr, so the pointers stay valid.
struct ScenePockets {
  HeldFaceValues<std::uint8_t> edge_is_open_to_sky;  // 1 on every face place: the grid's edges open to the sky.
  HeldCellValues<std::uint32_t> pocket_of_cell;  // The pocket of each cell place, kNoAirPocket for none.
  std::vector<AirPocket> pocket_storage;  // The list FindAirPockets writes into: 8 places.
  AirPockets pockets;
};

// Runs FindAirPockets on the geometry of `scene` with the grid's edges open to the sky and no committed pockets, in the
// layout of the scene's buffers. Give `&pockets` to EquationInputs::air_pockets. `holds_tracked_gas` is the array of
// the cells that hold tracked gas (1 in each), or null for none; it must outlive the result. Null when a builder or
// FindAirPockets failed (the failure is an EXPECT failure).
std::unique_ptr<ScenePockets>
FindPocketsOfScene(EquationScene& scene, const grid::CellValues<std::uint8_t>* holds_tracked_gas = nullptr);

// Builds the equations of `inputs` in the buffers of `scene`, solves them with `settings` into `outputs` and copies out
// what the batched tolerance compares (SolvedScene): the discrete words are the counts of equations, connections and
// blobs, the class of each blob, the blob of each equation, and, with `pockets`, the count of pockets, the first cell
// place and class of each and the pocket of every cell place; the pressure of every cell place, the velocity of every
// face place, the material velocities, the sealed gas pressures, the iteration count, the count of free-solid pushes,
// the report's largest volume error rate and the pressure offset of each blob follow. Nothing when a stage failed (an
// EXPECT failure).
std::optional<SolvedScene> SolveAndCopyOut(
    EquationScene& scene,
    const EquationInputs& inputs,
    const SolveSettings& settings,
    SolveOutputs& outputs,
    const ScenePockets* pockets = nullptr
);

// The velocity of the Z faces that a step starts from.
struct ZFaceVelocity {
  double start_velocity = 0;  // m/s along +z: on every Z face when no velocity is carried.
  double gravity_change = 0;  // m/s along +z, added to every Z face: -g dt, or 0 without gravity.
};

// Sets velocity_before_pressure of every face place of `scene`: `carried_velocity` when it is not empty (one value per
// face place), else `z_face.start_velocity` on the Z faces and 0 elsewhere, plus `z_face.gravity_change` on the Z
// faces.
void ApplyVelocityBeforePressure(
    EquationScene& scene,
    std::span<const double> carried_velocity,
    const ZFaceVelocity& z_face
);

// The number of face places of `staggered_grid`.
std::size_t ComputeFacePlaceCount(const grid::StaggeredGrid& staggered_grid);

// The velocity after pressure at the connection pieces of a solve, to carry to the next step, and 0 at every other
// face place: a piece that was no connection holds no flow to carry. One value per face place.
std::vector<double> CopyConnectionVelocity(
    const grid::StaggeredGrid& staggered_grid,
    const SolveOutputs& outputs,
    std::span<const std::uint32_t> connection_pieces
);

}  // namespace fluidity::pressure
