// The pieces of the pressure solve that act on one array at a time: face inertia, push, correction and flow imbalance.
//
// Purpose: expose what SolvePressure does with the equations, one array at a time, so the joint solve of velocity and
//   pressure, the checks and the tests can call each piece alone.
//
// Idea: the equations know, for each connection, how much its velocity and flow change per pascal. A pressure for
//   each cell then gives each connection a push (a change of momentum), the push divided by the mass it accelerates
//   (the face inertia) is a change of velocity, and the flow of the velocities through the faces of a cell is its
//   flow imbalance. Each function below is one of those steps over the whole grid.
//   Example: a cell of 1 m width in a 1 x 1 x 1 grid, 1 m/s along +x on its low x face piece and 0 on the others, all
//   six face pieces open to the air: the flow imbalance of the cell is +1 m3/s (1 m2 x 1 m/s enters).
//
// Every piece (this header and pressure/coupled_solve_pieces.h) fails kWrongStageOrder on equations that are not
// current and kWrongGridVersion on arrays of another grid version, and a failed piece leaves its output arrays with
// unspecified values; it changes nothing else. Material faces and sealed gas blobs come with the gas group: no build
// gives them yet, so no piece of this task reads their terms. 0 on a face piece with no connection: its velocity is
// given, not solved. The pieces run on the CPU for now (the GPU half comes later): equations or arrays on the GPU are
// kRunOnCallFailed.
//
// Words:
//   push          N s, the change of momentum that the pressures give the liquid of one face piece in one step
//   face inertia  kg, the mass of that liquid that one push accelerates
// Owns:    ComputeFaceInertia, ComputePressurePush (without given terms), ApplyPressure, ComputeFlowImbalance
// Uses:    CPU-only guard (base/cpu_only.h), CellValues, FaceValues (grid/grid_values.h), PressureEquations
//          (pressure/pressure_equations.h), PressureFailure (pressure/pressure_error.h)
// Implementation uses: the steps of pressure/solve_pieces_steps.h, the arrays that PressureEquations::arrays points at
// Used by: the joint solve of velocity and pressure (viscosity), the pressure solve, the checks and the tests
// Read:    docs/method-paper/fluidity-method.typ <sec-pressure-solve>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <expected>

#include "fluidity/grid/grid_values.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_error.h"

namespace fluidity::pressure {

// Writes the face inertia of every face place (kg): open_area x pressure_distance x face_density at a face piece that
// holds a connection, 0 at every other face place.
//
// Method: step_duration x open_area / velocity_per_pressure of the connection, which is the same number, since a
//   connection keeps velocity_per_pressure = step_duration / (face_density x pressure_distance).
// Example: open area 0.0025 m2, pressure distance 0.05 m, face density 1,000 kg/m3: 0.125 kg.
// Requires: `face_inertia` is on the CPU, bound to the equations' grid version and block count.
// Fails: kWrongStageOrder   `equations` is not the build its buffers hold (rebuilt since, or after a failed build)
//        kWrongGridVersion  `face_inertia` is bound to another grid version or block count than the equations
//        kRunOnCallFailed   the equations or `face_inertia` are not on the CPU
//        kNotFinite         an inertia that is not finite; face_piece_index is the lowest such face place
//        On failure `face_inertia` holds unspecified values.
std::expected<void, PressureFailure>
ComputeFaceInertia(const PressureEquations& equations, grid::FaceValues<double>& face_inertia);

// Writes the push of every face place (N s): step_duration x open_area x (p_low - p_high + pressure_jump) at a face
// piece that holds a connection, with the reference pressure at an end that is no equation cell; 0 at every other
// face place. The same as the form with GivenTerms in pressure/coupled_solve_pieces.h with GivenTerms::kIncluded.
//
// Units: pressure in Pa, push in N s.
// Example: step 0.001 s, open area 0.0025 m2, 100 Pa in the low cell, 40 Pa in the high cell, no jump: 1.5e-4 N s.
// Requires: `pressure` and `push` are on the CPU, bound to the equations' grid version and block count; `pressure`
//   holds a finite value in every equation cell.
// Fails: kWrongStageOrder   `equations` is not the build its buffers hold
//        kWrongGridVersion  `pressure` or `push` is bound to another grid version or block count
//        kRunOnCallFailed   the equations or an array are not on the CPU
//        kBadInput          the equations hold sealed gas blobs (their far-end pressure is an input these forms
//                           lack; nothing is written), or a pressure that is not finite in an equation cell
//                           read by a connection (face_piece_index the connection)
//        kNotFinite         a push that is not finite; face_piece_index is the lowest such face place
//        On failure `push` holds unspecified values.
std::expected<void, PressureFailure> ComputePressurePush(
    const PressureEquations& equations,
    const grid::CellValues<double>& pressure,
    grid::FaceValues<double>& push
);

// Adds the change that `pressure` causes to the velocity of every connection's face piece (m/s along +axis):
// velocity += push / face_inertia. A face piece with no connection keeps its velocity.
//
// Units: pressure in Pa, velocity in m/s.
// Example: push 1.5e-4 N s, face inertia 0.125 kg: +1.2e-3 m/s.
// Requires: `pressure` and `velocity` are on the CPU, bound to the equations' grid version and block count;
//   `velocity` is not the array the equations keep as velocity_before_pressure (they hold it as a view: it must not
//   change); `velocity` holds a finite value at every connection.
// Fails: kWrongStageOrder   `equations` is not the build its buffers hold
//        kWrongGridVersion  `pressure` or `velocity` is bound to another grid version or block count
//        kRunOnCallFailed   the equations or an array are not on the CPU
//        kBadInput          `velocity` is the array of velocity_before_pressure; a pressure or a velocity that is not
//                           finite where a connection reads it (face_piece_index the connection)
//        kNotFinite         a velocity that is not finite after the change; face_piece_index is the lowest
//        On failure `velocity` holds unspecified values at the connections.
std::expected<void, PressureFailure> ApplyPressure(
    const PressureEquations& equations,
    const grid::CellValues<double>& pressure,
    grid::FaceValues<double>& velocity
);

// Writes the flow imbalance of every cell place (m3/s): the flow of `velocity` through the open area of the
// connections of the cell, inflow minus outflow, 0 in a cell that has no equation. This is the flow of the velocity
// only: the solid volume rate of a face piece is not in it.
//
// Method: for each connection in ascending face_piece_index, open_area x velocity leaves the low cell and enters
//   the high cell, so a cell adds its connections in that order, starting from 0.
// Units: velocity in m/s, flow imbalance in m3/s.
// Example: the one-cell grid above with 1 m/s on the low x face piece: +1 m3/s.
// Requires: `velocity` and `flow_imbalance` are on the CPU, bound to the equations' grid version and block count;
//   `velocity` holds a finite value at every connection.
// Fails: kWrongStageOrder   `equations` is not the build its buffers hold
//        kWrongGridVersion  `velocity` or `flow_imbalance` is bound to another grid version or block count
//        kRunOnCallFailed   the equations or an array are not on the CPU
//        kBadInput          a velocity that is not finite at a connection (face_piece_index the connection)
//        kNotFinite         a flow or an imbalance that is not finite (face_piece_index the connection, or
//                           cell_index the cell, the lowest of the connections' failures first)
//        On failure `flow_imbalance` holds unspecified values.
std::expected<void, PressureFailure> ComputeFlowImbalance(
    const PressureEquations& equations,
    const grid::FaceValues<double>& velocity,
    grid::CellValues<double>& flow_imbalance
);

}  // namespace fluidity::pressure
