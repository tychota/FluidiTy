// The ladder of the pressure solve: the rungs of coarser equations that correct each iteration of the solve.
//
// Purpose: build, from the equations of one build, the coarser sets of equations (the rungs) and the direct solves that
//   end them, once, so one pass down and up the ladder can correct every iteration of the pressure solve.
//
// Idea: rung 0 is the cell equations, with every connection weighted by its flow_per_pressure (times a
//   connection_scale when one is given) and the terms of free solids left out. Rung 1 merges the cells of rung 0 into
//   coarse cells, and each rung above merges the cells of the rung below. The merge follows the size levels (see
//   pressure/pressure_ladder_steps.h): the smallest cells still present are merged into their big cell first, and
//   on size level 0 the cells with the same halved coordinates (halved with a floor, so negative coordinates are right)
//   are merged; a merge never crosses a blob. The coefficients of a coarse cell are plain sums of its members'.
//   A blob that has at most 32 cells at some rung is solved there by a Cholesky factor, its terminal rung, and has no
//   rung above. Rung 0 is never terminal: a blob of at most 32 equations passes one to one into rung 1 and is solved
//   there.
//   Layout (the same in the one-piece and the batched layout): rung 1 is built per cell block, each coarse cell's
//   members lying in one block (siblings, or a 2 x 2 x 2 group on size level 0, inside one block because blocks are 4
//   cells wide and aligned), and numbered by (cell block, blob, merged cell id) through per-block counts and
//   ComputeExclusivePrefixSum. Rungs 2 and up are built from the rung below with two stable orders: first by merged
//   cell id, then by blob, so they are numbered by (blob, merged cell id).
//   Direct-solve room: the factors of the blobs' direct solves take m x m values each, m the blob's unknowns (its cells
//   at its terminal rung, less one grounded cell when the blob is kSealed: the first coarse cell of the blob at that
//   rung), in ascending blob index (the blobs are ordered by their first cell). The room goes out as a prefix: from the
//   first blob whose factor does not fit in the room of the buffers' direct_solve_factors, every later blob with at
//   least one unknown gets none, even a smaller one that would fit. Each is counted in
//   BuiltLadder::blobs_without_direct_solve and keeps no factor. A blob with no unknown takes no room.
//   Example: three drops of 10 liquid cells, each touching air, in a ladder with room for 250 values: each has 10
//   unknowns and needs 100 values, so the first two get factors (100 + 100 <= 250 < 300) and the third is counted.
//   Not yet in the ladder: the pair weights of material faces (the g_k terms of step 18) and sealed gas blobs. They
//   come with the gas group; BuildPressureEquations rejects such inputs until then, so no ladder is built for them.
//
// Words:
//   rung             one of the coarser equation sets of the ladder; rung 0 is the cell equations
//   coarse cell      the cell of the next rung that a cell is merged into; its members are the cells merged into it
//   own weight       of a coarse cell: the weight of its squeeze allowance and of its connections to air ends
//   terminal rung    the rung where a blob has at most 32 cells and is solved directly
// Owns:    BuiltLadder, BuildPressureLadder
// Uses:    CPU-only guard (base/cpu_only.h), FaceValues (grid/grid_values.h), LadderRung
//          (pressure/pressure_ladder_steps.h), PressureEquations (pressure/pressure_equations.h), PressureBuffers
//          (pressure/pressure_buffers.h), PressureFailure (pressure/pressure_error.h)
// Implementation uses: BuildStableOrder and ComputeExclusivePrefixSum (base/stable_order.h), the steps of
//          pressure/pressure_ladder_steps.h, ToPressureArrays (pressure/pressure_buffers_access.h)
// Used by: the pressure solve
// Read:    docs/method-paper/fluidity-method.typ <sec-pressure-solve>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <array>
#include <cstdint>
#include <expected>

#include "fluidity/grid/grid_values.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_ladder_steps.h"

namespace fluidity::pressure {

// What the buffers keep of a ladder, beside its arrays. Private to the module: it lives in PressureArrays.
struct BuiltLadder {
  // The build number of the equations the ladder was built for (PressureEquations::build_number), or 0 when the buffers
  // hold no ladder: before the first build, and after a failed one.
  std::uint64_t equations_build_number = 0;
  // The rungs of the ladder, rung 0 included: rung r is rungs[r] for r below rung_count.
  std::uint32_t rung_count = 0;
  // Blobs whose direct solve found no room in direct_solve_factors.
  std::uint32_t blobs_without_direct_solve = 0;
  // Values of direct_solve_factors in use: the sum of m x m over the blobs that have a factor.
  std::uint32_t direct_solve_values_used = 0;
  std::uint32_t blob_count = 0;  // The blobs of the equations; ladder_blob_ends has one entry for each.
  // The scale each connection of the ladder was weighted with, or null for 1. Kept by the caller, who keeps it as long
  // as the ladder is used.
  const grid::FaceValues<double>* connection_scale = nullptr;
  std::array<LadderRung, kMaxLadderRungs> rungs{};
};

// Builds the rungs of the pressure ladder for `equations`, in `buffers`, with every connection weighted by its
// flow_per_pressure times connection_scale (null: 1, the ladder SolvePressure builds for itself). The terms of free
// solids are left out.
//
// Method: 1 weights: the weight of a connection is flow_per_pressure times its scale; the own weight of an equation is
//   its squeeze allowance plus the weights of its connections to air ends. 2 Rung 1: per cell block, the merged cell
//   id of each equation (the size level whose cells merge is the smallest cells' size level: the largest size level
//   number among the blobs above 32 equations; those blobs only are merged), the coarse cells numbered by (block, blob,
//   merged id), the members and the own weights as sums in ascending member, and the connection between two coarse
//   cells as the sum of the connections between their members, listed ascending by (lower, higher) coarse cell;
//   internal connections vanish. 3 Rungs 2 and up: the same from the rung below, the cells that continue (the blobs
//   above 32 cells) merged and numbered by (blob, merged cell id) with two BuildStableOrder passes. 4 A blob with 32
//   cells or fewer at a rung ends there: its cells are listed. 5 The direct-solve room is given out in ascending blob
//   index and the Cholesky factor of each blob that fits is built in direct_solve_factors.
// Units: m3/(Pa s) for the own weights and the connection weights; the factors are in the square root of that.
// Order: rung 1 by (cell block, blob, merged cell id), the rungs above by (blob, merged cell id); each rung's
//   connections ascending by (lower, higher) coarse cell; sums in ascending member.
// Example: a blob of 4 x 4 x 4 = 64 equations of size level 0 (aligned to even coordinates) and a blob of 20
//   equations: rung 1 merges the first by halved coordinates into 2 x 2 x 2 = 8 coarse cells and passes the second one
//   to one (20 coarse cells); each has at most 32 coarse cells, so both end there. The ladder has rungs 0 and 1, and
//   the call returns 2.
// Requires: `equations` came from BuildPressureEquations on `buffers`; the buffers and the equations' arrays are on the
//   CPU; `connection_scale`, when given, is bound to the equations' grid version and block count and lives as long as
//   the ladder is used.
// Scratch: the build overwrites these arrays of the buffers, whatever they held: air_pocket_keys, air_pocket_order,
//   blob_labels, equation_blob_destinations, equation_blob_order, curvature_cell_destinations, curvature_cell_order,
//   first_partial_of_group, group_totals, connection_pairs, connection_flags, crossed_piece_destinations and
//   crossed_piece_order. A later stage that keeps one of them across this call must copy it first. The equations'
//   arrays (cell_equations, connections, equation_of_cell and the others of BuildPressureEquations) are only read.
// Fails: each failure's cell_index, face_piece_index and magnitude are as stated; limit is the bytes held for
//   kOutOfMemory and 0 otherwise.
//        kWrongStageOrder   `equations` is not the build the buffers hold (rebuilt since, or the last build failed);
//                           magnitude is its build number. Nothing changes.
//        kWrongGridVersion  `connection_scale` is bound to another grid version or block count than the equations
//        kRunOnCallFailed   the buffers are not on the CPU
//        kBadInput          a scale of a connection that is not in 0..1 or not finite (face_piece_index is the first
//                           such connection, magnitude the value); the buffers' arrays are too small for the grid
//        kEquationsNotPositive  the equations of a blob that is solved directly are not positive after grounding:
//                           cell_index is the blob's first cell, magnitude the pivot that failed (m3/(Pa s))
//        kNotFinite         a weight, a sum or a factor is not finite: cell_index is the first cell of the blob of
//                           the coarse cell, of the lower coarse cell of the connection, or of the factor; magnitude
//                           the value
//        kOutOfMemory       the rungs need more cells, members, connections or terminal cells than the ladder arrays
//                           of the buffers hold; magnitude is the bytes needed by the first array that is too small
//        kInternalFault     a state no input produces, such as a blob with no terminal rung after kMaxLadderRungs rungs
//   On failure the buffers hold no ladder: the built ladder's equations_build_number is 0. The failure keys of the
//   items (pressure/pressure_ladder_steps.h) order the failures as the CPU finds them.
// Returns: the number of rungs, rung 0 included: the equations alone, with no equation, count 1.
// Read: docs/method-paper/fluidity-method.typ <sec-pressure-solve>
std::expected<int, PressureFailure> BuildPressureLadder(
    const PressureEquations& equations,
    const grid::FaceValues<double>* connection_scale,
    PressureBuffers& buffers
);

}  // namespace fluidity::pressure
