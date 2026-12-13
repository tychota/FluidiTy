// The product of the equations with a search direction, for the pressure module's own code and tests.
//
// Purpose: name the one step of an iteration of SolvePressure that applies the equations, so a test can hand it a
//   direction that no solve produces and compare its answer with the product formed by hand.
//
// Idea: one iteration of the conjugate gradient needs q = A d and the number d . q for a search direction d. A is the
//   cell equations (own term and connections) plus, for each free solid, a rank-one term: the push sums P of d change
//   the solid's velocity by dt G P, and each cell the solid pushes gains push . (dt G P). Both come from one call, so
//   the number d . q is exactly the dot of the d and q the call returns.
//   Example: two cells joined by one connection of 5e-8 m3/(Pa s), no squeeze, no free solid, d = (3, 1) Pa:
//   q = (+1e-7, -1e-7) m3/s and d . q = 3e-7 - 1e-7 = 2e-7 Pa m3/s.
//   The same file holds the two seams of the solve's tests: a callback that changes the error the iteration keeps, and
//   the volume rate that the free solids take out of each cell for a pressure, which the check of the solve counts.
//
//   The lists that the GPU half gathers the pushes by are built here once, on the CPU, from the sorted pushes and the
//   first equation of each cell block, so the build of the equations and the tests build the same lists.
//
// Owns:    kScratchSolveVector, ApplyOperatorToDirection, ApplyFreeSolidOutflowRates, CheckFlowImbalanceOfArrays,
//          ComputeOffsetsOfSealedBlobs, OnIterationDone, ApplyOnIterationDone, CheckStage, OnCheckVisit,
//          ApplyOnCheckVisit, FreeSolidLists, BuildFreeSolidLists,
//          BuildBlobConnectionListsOfEquations, CheckFreeSolidPushes
// Uses:    CPU-only guard (base/cpu_only.h), PressureEquations (pressure/pressure_equations.h), PressureBuffers
//          (pressure/pressure_buffers.h), PressureFailure (pressure/pressure_error.h), FreeSolidPush
//          (pressure/pressure_equation_types.h)
// Implementation uses: the steps of pressure/pressure_solve_steps.h, ComputeBlockPartials and ComputeTotalOfBlocks
//          (pressure/block_sums.h)
// Used by: pressure/pressure_solve_cpu.cc, CheckFlowImbalance, ComputeCoupledPush and the checks of the given
//          free-solid motion (pressure/solve_pieces_cpu.cc) and the tests of SolvePressure
// Read:    docs/method-paper/fluidity-method.typ <sec-pressure-solve>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <vector>

#include "fluidity/grid/grid_ids.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_solve.h"

namespace fluidity::pressure {

// The index of the solve vector (PressureBuffers' solve_vectors, one double per cell place) that the stages of a solve
// use as scratch after the iterations begin. One index, because the stages that hand a value on through it must agree
// on it. Its uses:
//   the right side of the GPU half (pressure_solve_cpu.cc, kRightSideVector);
//   the gas pressures and the gas ratios of the sealed gas blobs (pressure_solve_cpu.cc);
//   the volume error of the check, and the shift of each sealed blob by blob, which ComputeOffsetsOfSealedBlobs writes
//   (solve_pieces_cpu.cc, kVolumeErrorVector) and the last sweep of the solve in batches reads
//   (pressure_solve_cpu.cc, kSealedBlobShiftVector).
// The two files take their names from this one value; the sealed shifts must be read where they were written.
inline constexpr std::size_t kScratchSolveVector = 6;

// The lists the GPU half gathers the free solids' pushes by (see FreeSolidArrays in pressure/pressure_solve_steps.h).
struct FreeSolidLists {
  // equation_count + 1 entries: the pushes of equation e are push_order[push_starts[e], push_starts[e + 1]).
  std::vector<std::uint32_t> push_starts;
  std::vector<std::uint32_t> push_order;  // One push index for each push, by equation, ascending in each equation.
  // One entry for each group and one more: group g holds the pushes [group_first_push[g], group_first_push[g + 1]).
  // A group is the run of one solid's pushes in one cell block.
  std::vector<std::uint32_t> group_first_push;
  std::vector<std::uint32_t> solid_first_group;  // free solid count + 1 entries: the first group of each solid.
};

#if defined(FLUIDITY_HAS_GPU)
// Lists the connections of `equations` by sealed gas blob on the GPU again (BuildGroupsByDestination of the blob of
// each connection), into the arrays that EquationArrays::blob_connection_order and blob_connection_starts name. The
// build of the equations lists them, but the build of the ladder uses the same scratch, so every call that sums over a
// blob's connections on the GPU (the solve after its ladder, the check) lists them again first. Does nothing for
// equations on the CPU or with no sealed gas blob. Fails: kWrongStageOrder  `equations` are not the current build of
// `buffers`
//        kBadInput         the scratch is too short for the blobs
//        kRunOnCallFailed, kOutOfMemory  a GPU call failed
std::expected<void, PressureFailure>
BuildBlobConnectionListsOfEquations(const PressureEquations& equations, PressureBuffers& buffers);
#endif

// Checks the free solid pushes that `equations` view (the caller's memory, which the solve and the coupled pieces
// read): every solid index is below the equations' solid count, every equation index is below their equation count, and
// the pushes are sorted by solid, then equation, as the sums of a solid take its pushes as one consecutive run. Fails:
// kBadInput  a push is out of range or out of order (magnitude the index of the first such push)
std::expected<void, PressureFailure> CheckFreeSolidPushes(const PressureEquations& equations);

// Builds the lists of `pushes` (sorted by solid, then equation; every solid below `solid_count`, every equation below
// `equation_count`, as the build of the equations checks). `first_equation_of_block` holds, for each cell block, the
// index of its first equation (PressureArrays::first_equation_of_block); the block of an equation is the last block
// whose first equation is at or below it. A solid with no push gets an empty run of groups.
// Example: pushes (solid 0, equation 3), (solid 0, equation 70), (solid 1, equation 3), with blocks starting at
//   equations 0 and 64: groups {push 0}, {push 1}, {push 2}, solid 0 has groups 0 and 1 and solid 1 has group 2.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: the number of free solids and the number of equations are two counts, in that order.
inline FreeSolidLists BuildFreeSolidLists(
    std::span<const FreeSolidPush> pushes,
    std::uint32_t solid_count,
    std::uint32_t equation_count,
    std::span<const std::uint32_t> first_equation_of_block
) {
  FreeSolidLists lists;
  lists.push_starts.assign(std::size_t{equation_count} + 1, 0);
  for (const FreeSolidPush& push : pushes) {
    ++lists.push_starts[std::size_t{push.equation_index} + 1];
  }
  for (std::size_t equation = 0; equation < equation_count; ++equation) {
    lists.push_starts[equation + 1] += lists.push_starts[equation];
  }
  std::vector<std::uint32_t> cursors(equation_count, 0);
  for (std::size_t equation = 0; equation < equation_count; ++equation) {
    cursors[equation] = lists.push_starts[equation];
  }
  lists.push_order.assign(pushes.size(), 0);
  for (std::uint32_t push_index = 0; push_index < pushes.size(); ++push_index) {
    lists.push_order[cursors[pushes[push_index].equation_index]++] = push_index;
  }
  lists.solid_first_group.assign(std::size_t{solid_count} + 1, 0);
  std::uint32_t next_push = 0;
  for (std::uint32_t solid = 0; solid < solid_count; ++solid) {
    lists.solid_first_group[solid] = static_cast<std::uint32_t>(lists.group_first_push.size());
    std::uint32_t last_block = grid::kNoIndex;
    while (next_push < pushes.size() && pushes[next_push].solid_index == solid) {
      const auto block_after = std::ranges::upper_bound(first_equation_of_block, pushes[next_push].equation_index);
      const auto block = static_cast<std::uint32_t>((block_after - first_equation_of_block.begin()) - 1);
      if (block != last_block) {
        lists.group_first_push.push_back(next_push);
        last_block = block;
      }
      ++next_push;
    }
  }
  lists.solid_first_group[solid_count] = static_cast<std::uint32_t>(lists.group_first_push.size());
  lists.group_first_push.push_back(static_cast<std::uint32_t>(pushes.size()));
  return lists;
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// Writes q = A d into `product` (m3/s, one double for every cell place; 0 at a place with no equation) and returns the
// number d . q (Pa m3/s).
//
// Method (design steps 19 and 20): q_local of each cell is gathered over the cell, the own term first, then its
//   connections in ascending face place, then the term g (d_own - d_other) of each blocking-material face that has the
//   cell at an end, in input order (an unsolved end at 0); the push sums P of each free solid are per-cell-block
//   partials in ascending push order, then math::TreeSum over the solid's partials in ascending block; k = dt G P of
//   each solid; each push adds push . k to the product of its cell, in the order of the sorted pushes; each sealed gas
//   blob j has G_j = the sum of g d_c over its connections (the per-group rule) and h_j = G_j / D_j, and each cell
//   loses the sum of g_c h_j over its connections to blobs, in ascending face place; and d . q = d . q_local + the sum
//   over the solids, in ascending solid, of P . k - the sum over the blobs, in ascending blob, of G_j h_j, with d .
//   q_local one partial for each cell block, then math::TreeSum over every block in the grid's fixed order.
// Units: direction in Pa, product in m3/s, the returned number in Pa m3/s.
// Requires: `equations` is the last build on `buffers`, on the CPU; `direction` and `product` hold one double for
//   every cell place, are not one array, and are neither solve vector 5 nor block_partials of `buffers` (the call
//   keeps the products d_c x q_c in solve vector 5 and the partials in block_partials); `direction` is finite in every
//   equation cell; the free solid pushes the equations view are alive and unchanged. With sealed gas blobs the call
//   keeps the ratio of each blob in solve vector 6, so neither array is that vector either.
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

// Writes into `outflow_rate` (m3/s, one double for every cell place) the volume rate that the free solids take out of
// each cell when the pressure is `pressure`: push . (dt G P) summed over the cell's push entries, with P the push sums
// of `pressure` of each solid; 0 at a place with no push. This is the term of the check (design step 21, the A27 sign
// -push . dt G P in the volume error).
//
// Method: the push sums of every solid (per cell block in ascending push order, then math::TreeSum over the solid's
//   partials in ascending block, design step 20), then each push adds its response to its cell in the order of the
//   sorted pushes, as ApplyOperatorToDirection does.
// Units: pressure in Pa, outflow_rate in m3/s.
//   On the GPU (buffers and arrays on the GPU) the same sums run as launches over the pushes that the build of the
//   equations copied to the buffers, on a record of their own (not the solve loop's), and the first failure is the
//   CPU's.
// Requires: `equations` is the last build on `buffers`, the buffers, the equations and both arrays on one processor,
//   the CPU or the GPU; `pressure` and `outflow_rate` hold one double for
//   every cell place and are neither one array nor block_partials of `buffers`; `pressure` is finite in every equation
//   cell; the free solid pushes the equations view are alive and unchanged (blocking-material faces and sealed gas
//   blobs are accepted: this term does not read them). The call overwrites block_partials and the free solid push sums
//   of the build's record.
// Fails: kWrongStageOrder   `equations` is not the build `buffers` hold
//        kRunOnCallFailed   the buffers are not on one processor that can run, or a launch or copy failed
//        kBadInput          `buffers` does not hold `equations`; the arrays are one array or block_partials; a push
//                           out of range or out of order (magnitude the push); a pressure that is not finite
//        kNotFinite         an outflow rate or a push sum that is not finite (cell_index the cell when a cell's failed)
//        On failure `outflow_rate` holds unspecified values.
std::expected<void, PressureFailure> ApplyFreeSolidOutflowRates(
    const PressureEquations& equations,
    const double* pressure,
    double* outflow_rate,
    PressureBuffers& buffers
);

// The stop rule of CheckFlowImbalance (design step 21) on arrays that are not grid values: `pressure` (Pa, by cell
// place) and `velocity` (m/s along +axis, by face place, the velocity after pressure at every connection). The solve in
// batches checks its candidate pressure and velocity with it, so that nothing is written to the caller's arrays before
// the check has passed. The report, the failures and the scratch are those of CheckFlowImbalance
// (pressure/flow_imbalance.h).
// Cancel: `cancel_requested` may be null. In the batched layout the sweep of the check reads it before every load (the
// solve passes its own flag, design F); set, the check fails kCancelled at that load, with no report, and the solve
// vectors 2 to 6 hold unspecified values as after any failed check. In one piece it is not read. The public
// CheckFlowImbalance has no cancel input: it passes null.
// Requires: `equations` is the last build on `buffers`, on the CPU; `pressure` holds one double for every cell place
//   and `velocity` one for every face place; neither is a scratch vector 2 to 6 of `buffers`; the sealed gas pressures
//   are recovered from `pressure`.
// Fails: as CheckFlowImbalance, with kBadInput for a null array and no check of a grid version; kCancelled as above.
std::expected<FlowImbalanceReport, PressureFailure> CheckFlowImbalanceOfArrays(
    const PressureEquations& equations,
    const double* pressure,
    const double* velocity,
    const SolveSettings& settings,
    const std::atomic<bool>* cancel_requested,
    PressureBuffers& buffers
);

// The stages of the check of the flow imbalance, in the order the check in one piece runs them and so the order in
// which a failure of the check is chosen (the stage first, then the smallest failure key of the stage).
enum class CheckStage : std::uint8_t {
  kVolumeErrors,  // The volume error of each cell (keys: a connection's face place, then a cell place).
  kOutflows,  // The volume the free solids take out of each cell (eliminated form only).
  kTermsOfCells,  // The rate, the absolute and the squared volume error of each cell.
  kBalancesOfBlobs,  // The balance of each sealed gas blob (key: the blob index).
  kRightSideSquares,  // The square of each cell's right side, with a surface tension term (key: a cell place).
};

// A test seam of the sweep of the check in the batched layout, named after its event. It is for the CPU check only.
// Each time batch `batch` visits an entry in `stage`, the check calls the callback, when one is set, with `index`: the
// equation index for every stage but kBalancesOfBlobs, the blob index for kBalancesOfBlobs. A visit is one read and
// write of the entry's stage, so a stage that visits an entry in two batches calls twice. A test that counts the calls
// of one sweep shows that every equation is visited once in every stage that runs, and every sealed gas blob once, by
// the batch whose range holds the equation's cell or the blob's first cell. No cost when none is set: one test of a
// null pointer for each visit.
using OnCheckVisit = void (*)(void* context, CheckStage stage, std::uint32_t batch, std::uint32_t index);

// Sets the callback of the next checks in the batched layout, with the `context` it gets, or clears it when `callback`
// is null. For tests only: call it from the thread that runs the checks, while no check is running, and clear it
// before the test ends.
void ApplyOnCheckVisit(OnCheckVisit callback, void* context);

// Computes the shift of each kSealed blob of `equations` (Pa) that ApplyPressureOffset adds to its pressure: the mean
// carried pressure of the blob less the mean of `pressure` over it, each mean the volume-weighted sum of the per-block
// rule of design step 20. The shifts are left in solve vector 6 of `buffers`, by blob index (the entry of another blob
// class is not a shift); nothing is written to `pressure`, to the blobs or to any output. ApplyPressureOffset calls
// this and then adds the shifts, so the solve in batches can add them while it writes its outputs. Requires:
// `equations` is the last build on `buffers`, on the CPU; `pressure` holds one double for every cell place
//   and is neither solve vector 6 nor a scratch of the means.
// Fails: kBadInput   `buffers` does not hold `equations`, or a scratch array is too short
//        kNotFinite  a mean or a shift that is not finite (cell_index the first cell of the blob)
std::expected<void, PressureFailure>
ComputeOffsetsOfSealedBlobs(const PressureEquations& equations, const double* pressure, PressureBuffers& buffers);

// A test seam of SolvePressure, named after its event. It is for the CPU solve only: the GPU solve keeps the error on
// the GPU and never calls it. After every iteration the solve calls the callback, when one is set, with the number of
// iterations done so far and the error the iteration keeps (m3/s, one double for every cell place, the equation cells
// only). The callback may change that error, as a solver whose kept error drifts from b - A p would: the solve then
// tests the changed error. No cost when none is set: one test of a null pointer for each iteration. The solve in
// batches takes the step of an iteration at the start of the next sweep, so it calls the callback then, before the test
// of the running error, which is the same error, and with a callback set it does not fuse its sweeps A and B.
using OnIterationDone = void (*)(void* context, int iteration_count, double* kept_error);

// Sets the callback of the next solves, with the `context` it gets, or clears it when `callback` is null. For tests
// only: call it from the thread that runs the solves, while no solve is running, and clear it before the test ends.
void ApplyOnIterationDone(OnIterationDone callback, void* context);

}  // namespace fluidity::pressure
