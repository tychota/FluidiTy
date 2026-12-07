// The product of the equations with a search direction, for the pressure module's own code and tests.
//
// Purpose: name the one step of an iteration of SolvePressure that applies the equations, so a test can hand it a
//   direction that no solve produces and compare its answer with the product formed by hand.
//
// Idea: one iteration of the conjugate gradient needs q = A d and the number d . q for a search direction d. A is the
//   cell equations (own term and connections) plus, for each free solid, a rank-one term: the push sums P of d change
//   the solid's velocity by dt G P, and each cell the solid pushes gains push . (dt G P). Both come from one call, so
//   the number d . q is exactly the dot of the d and q the call returns. Example: two cells joined by one connection of
//   5e-8 m3/(Pa s), no squeeze, no free solid, d = (3, 1) Pa: q =
//   (+1e-7, -1e-7) m3/s and d . q = 3e-7 - 1e-7 = 2e-7 Pa m3/s.
//
// Owns:    ApplyOperatorToDirection
// Uses:    CPU-only guard (base/cpu_only.h), PressureEquations (pressure/pressure_equations.h), PressureBuffers
//          (pressure/pressure_buffers.h), PressureFailure (pressure/pressure_error.h)
// Implementation uses: the steps of pressure/pressure_solve_steps.h, ComputeBlockPartials and ComputeTotalOfBlocks
//          (pressure/block_sums.h)
// Used by: pressure/pressure_solve_cpu.cc and the tests of SolvePressure
// Read:    docs/method-paper/fluidity-method.typ <sec-pressure-solve>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <expected>

#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_error.h"

namespace fluidity::pressure {

// Writes q = A d into `product` (m3/s, one double for every cell place; 0 at a place with no equation) and returns the
// number d . q (Pa m3/s).
//
// Method (design steps 19 and 20): q_local of each cell is gathered over the cell, the own term first, then its
//   connections in ascending face place; the push sums P of each free solid are per-cell-block partials in ascending
//   push order, then math::TreeSum over the solid's partials in ascending block; k = dt G P of each solid; each push
//   adds push . k to the product of its cell, in the order of the sorted pushes; and d . q = d . q_local + the sum over
//   the solids, in ascending solid, of P . k, with d . q_local one partial for each cell block, then math::TreeSum
//   over every block in the grid's fixed order.
// Units: direction in Pa, product in m3/s, the returned number in Pa m3/s.
// Requires: `equations` is the last build on `buffers`, on the CPU; `direction` and `product` hold one double for
//   every cell place, are not one array, and are neither solve vector 5 nor block_partials of `buffers` (the call
//   keeps the products d_c x q_c in solve vector 5 and the partials in block_partials); `direction` is finite in every
//   equation cell; the equations have no blocking-material face and no sealed gas blob; the free solid pushes the
//   equations view are alive and unchanged.
// Fails: kWrongStageOrder   `equations` is not the build `buffers` hold
//        kRunOnCallFailed   the buffers are not on the CPU
//        kBadInput          `buffers` does not hold `equations`; a direction that is not finite (cell_index the
//                           cell); `direction` and `product` are one array or one of the arrays named above; a
//                           scratch array of the buffers is too short
//        kNotFinite         a product, a push sum or the returned number is not finite (cell_index the cell when a
//                           cell's product failed)
//        On failure `product` holds unspecified values.
std::expected<double, PressureFailure> ApplyOperatorToDirection(
    const PressureEquations& equations,
    const double* direction,
    double* product,
    PressureBuffers& buffers
);

}  // namespace fluidity::pressure
