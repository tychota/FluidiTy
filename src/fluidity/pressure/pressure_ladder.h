// The ladder of the pressure solve: the rungs of coarser equations that correct each iteration of the solve.
//
// Purpose: build, from the equations of one build, the coarser sets of equations (the rungs) and the direct solves that
//   end them, once, and apply one pass down and up the ladder, which corrects every iteration of the pressure solve.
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
//   One pass (ApplyPressureLadder): the volume error of each kSealed blob loses its total, a weighted Jacobi pass runs
//   down each rung and the remaining error is added up into the coarse cells, each blob that ends is solved with its
//   factor (or by Jacobi alone when it has no factor), the coarse corrections are spread to their members and a second
//   Jacobi pass runs up, and last each kSealed blob loses its volume-weighted mean. Example: a sealed blob of 3 cells
//   of 1 m3 each with errors 3, 0 and 0 m3/s has the total 3: the cells get 2, -1 and -1 m3/s before the solve, and the
//   corrections lose their mean after it.
//   On the GPU (buffers and equations on the GPU, a build with GPU code) both functions run the same steps in the same
//   order of sums, so the ladder and the result are the CPU's bits: one thread for each coarse cell over its fixed
//   members, one thread for each coarse connection over its fixed lower connections, one thread for each cell of a rung
//   over the connections at it (rung 0 in ascending face place; a rung above: the connections of which the cell is the
//   high end, ascending, then those of which it is the low end, ascending: the order of the CPU's sums into both ends
//   of a connection), and one thread for each terminal blob for its matrix, its Cholesky factor in direct_solve_factors
//   and its two triangular solves. The sorts, the groupings and the prefix sums are base's, run on the GPU, and the
//   build also writes, for the gathers, the connections of each rung listed by their high end
//   (PressureArrays::ladder_high_end_lists and ladder_high_end_starts). pressure/pressure_ladder_gpu.h is its launches.
//   Inside a solve (the GPU solve's loop): the pass runs without a read, on the solve's progress record; see
//   ApplyPressureLadderInSolve.
//   Blocking-material faces add to the weights of rung 0, with g = step_duration blocked_area^2 / face_mass, never
//   multiplied by connection_scale: a face with two solved ends adds g to the pair weight of its piece (the
//   connection's weight, or a pair of its own when the piece has no connection), a face with one solved end adds g to
//   the own weight of that end, so its blob holds a reference. The connections of a sealed gas blob stay reference ends
//   in the weights of rung 0: each weighs flow_per_pressure in the own weight of its liquid cell, as an air end does,
//   and the rank-one term of the blob is left out, as that of a free solid; the liquid joined to a blob is
//   kCanBeSqueezed, so no mean is removed from it.
//   Batched layout (BufferSizes::max_loaded_blocks above 0, FindSolveBatches not null; design 5 F): both functions run
//   batch by batch in sweeps over the solve batches (pressure/solve_batches.h) and give the bytes of the ladder, and
//   the result within the solver's tolerance, of the calls in one piece, whatever the cut. A sweep loads every batch
//   once, in order (LoadSolveBatch; the ladder has no cancel flag, so a load never returns kCancelled), and each batch
//   visits the equations, connections and cell blocks that its range stores, in ascending order, reading the blocks of
//   its loaded piece around the range. BuildPressureLadder takes 5 sweeps: 1 the scales, the weights and own weights of
//   rung 0, 2 the diagonals of the smoothed cells and the size level that merges, 3 the coarse cells of each block,
//   4 their numbers, 5 the connections that rung 1 keeps. One ApplyPressureLadder takes 4: 1 the check of the volume
//   errors and the diagonals of rung 0, 2 rung 0 down, 3 rung 0 up and the check of the corrections, 4 the removal of
//   the means of the sealed blobs; the whole rungs 1 and up run between sweeps 2 and 3, the shares of the sealed
//   blobs between 1 and 2 and the means between 3 and 4. ReadSolveCopyReport counts them. Rung 1 is numbered by cell
//   block (counts of each block, ComputeExclusivePrefixSum over the blocks), never from 0 in a batch, so it is the
//   same for every cut. A sum meets its terms in the order of the one-piece stage: connections ascend by face piece
//   and the batches ascend, so a cell's diagonal and a coarse cell's sum are the same bits.
//   The CPU form computes on the whole CPU arrays and streams nothing through WriteBatchValues or ReadBatchValues, so
//   the copy report counts only the loads. Visited by range (what a GPU form must stream): the equations, connections
//   and cells of rung 0, the cell blocks and cells of rung 1, rung 0's own weights, weights, diagonals, errors and
//   corrections. Whole (they stay on the processor in a GPU form too): the lists of blocking-material faces, the
//   members and own weights of rung 1, rungs 2 and up with their connections, blobs and factors, the blob lists, the
//   per-blob counts, shares and means, and the block partials with their tree sums. Scratch in the batched layout:
//   the arrays that the one-piece form borrows (below), the sort of the coarse connections done in place (no order
//   buffer, since the order buffers of the batched layout hold fewer items than the connections of a grid), and
//   air_pocket_keys, which holds the diagonals of rung 0 (the bits of doubles) from sweep 1 to sweep 3 of the pass.
//   The CPU form uses the label working buffer (blob_labels) and the connection arrays at their limits as whole-grid
//   scratch, as the rulings on the CPU form allow; a GPU form must not, since there they are streamed and hold only the
//   loaded piece: it needs whole arrays on the processor for the coarse cells' ids and blobs of rung 1 and the lists of
//   kept connections, or estimate entries of their own (pressure: ...). The GPU limit to record for that task: the scan
//   of the GPU ladder (ladder_scan) has ComputeOrderItemCount + 1 items, the larger of max_loaded_blocks * 240,
//   max_cells and max_blocking_material_faces, plus one, in the batched layout, which is below the connection count of
//   a rung that has more connections than that (a rung of a large grid has up to 240 per block), so a GPU batched form
//   must scan a rung's connections by pieces. The CPU form has no such limit: it sorts in place and counts cells.
//   In the batched layout on a GPU run: kRunOnCallFailed; the GPU form streams and comes in a later module. This holds
//   for BuildPressureLadder, ApplyPressureLadder and the forms the solve calls.
//
// Words:
//   rung             one of the coarser equation sets of the ladder; rung 0 is the cell equations
//   coarse cell      the cell of the next rung that a cell is merged into; its members are the cells merged into it
//   own weight       of a coarse cell: the weight of its squeeze allowance and of its connections to air ends
//   terminal rung    the rung where a blob has at most 32 cells and is solved directly
// Owns:    BuiltLadder, BuildPressureLadder, ApplyPressureLadder, ApplyPressureLadderToArrays,
//          BuildBlobListsOfLadderPasses, ApplyPressureLadderInSolve, ApplyPressureLadderOnFailureKey
// Uses:    CPU-only guard (base/cpu_only.h), FaceValues (grid/grid_values.h), LadderRung
//          (pressure/pressure_ladder_steps.h), CellValues (grid/grid_values.h), PressureEquations
//          (pressure/pressure_equations.h), PressureBuffers (pressure/pressure_buffers.h), PressureFailure
//          (pressure/pressure_error.h), ToEquationItemFailure (pressure/pressure_equations_steps.h), math::IsFinite
//          (base/scalar_math.h)
// Implementation uses: BuildStableOrder and ComputeExclusivePrefixSum (base/stable_order.h), LoadSolveBatch
//          (pressure/solve_batches.h), the steps of
//          pressure/pressure_ladder_steps.h, ApplyGroupTotalsOfBlobs (pressure/blob_group_totals.h), ComputeMeanOfBlob
//          (pressure/solve_pieces_steps.h), ToPressureArrays (pressure/pressure_buffers_access.h)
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

// The progress record of the pressure solve's loop (pressure/pressure_solve_steps.h), named only by pointer here.
struct ProgressRecord;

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
//   its squeeze allowance plus the weights of its connections to air ends; a smoothed cell must have a diagonal above 0
//   on rung 0 (kBadInput otherwise). 2 Rung 1: per cell block, the merged cell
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
// Requires: `equations` came from BuildPressureEquations on `buffers`; the buffers, the equations' arrays and
//   `connection_scale`, when given, are on one processor, the CPU or the GPU; `connection_scale`, when given, is bound
//   to the equations' grid version and block count and lives as long as the ladder is used.
// Scratch: the build overwrites these arrays of the buffers, whatever they held: air_pocket_keys, air_pocket_order,
//   blob_labels, equation_blob_destinations, equation_blob_order, curvature_cell_destinations, curvature_cell_order,
//   first_partial_of_group, group_totals, block_partials (CPU), connection_pairs, connection_flags,
//   crossed_piece_destinations and crossed_piece_order, and on the GPU also connection_offsets, ladder_scan and the
//   order buffers; the arrays ladder_high_end_lists and ladder_high_end_starts are the ladder's own. A later stage that
//   keeps one of them across this call must copy it first. The equations' arrays (cell_equations, connections,
//   equation_of_cell and the others of BuildPressureEquations) are only read.
// Fails: each failure's cell_index, face_piece_index and magnitude are as stated; limit is the bytes held for
//   kOutOfMemory and 0 otherwise.
//        kWrongStageOrder   `equations` is not the build the buffers hold (rebuilt since, or the last build failed);
//                           magnitude is its build number. Nothing changes, and the earlier ladder is kept. In the
//                           batched layout also: the batches were never cut (ApplySolveBatches not called, or its last
//                           call failed); that check runs after the ladder is reset, so with current equations no
//                           ladder is left
//        kWrongGridVersion  `connection_scale` is bound to another grid version or block count than the equations; in
//                           the batched layout also: the batches were cut for another version of the grid than the
//                           equations' (magnitude: the cell blocks of the buffers' grid). The batches are checked first
//        kRunOnCallFailed   the buffers are on the GPU in a build without GPU code, or `connection_scale` is on another
//                           processor than the buffers; on the GPU also a launch, a wait or a copy that failed, and a
//                           sort, a grouping or a prefix sum of base that failed (no input of the module's own sizes
//                           causes one); the buffers are in the batched layout and on the GPU (the GPU form streams and
//                           comes in a later module); nothing is written then, the earlier ladder is kept
//        kBadInput          a scale of a connection that is not in 0..1 or not finite (face_piece_index is the first
//                           such connection, magnitude the value); a smoothed cell (an equation of a blob above 32
//                           equations) whose diagonal on rung 0, its squeeze allowance plus the weights of all its
//                           connections, is not above 0, which a scale of 0 on all its connections gives
//                           (cell_index is the first such cell by equation, magnitude the diagonal); the buffers'
//                           arrays are too small for the grid (face places and cell places; the room of the
//                           material-only pairs and of the scan on the GPU is kOutOfMemory below); in the batched
//                           layout, air_pocket_keys holds fewer than the grid's cell places
//        kEquationsNotPositive  the equations of a blob that is solved directly are not positive after grounding:
//                           cell_index is the blob's first cell, magnitude the pivot that failed (m3/(Pa s))
//        kNotFinite         a weight, a sum or a factor is not finite: cell_index is the first cell of the blob of
//                           the coarse cell, of the lower coarse cell of the connection, or of the factor; magnitude
//                           the value
//        kOutOfMemory       the rungs need more cells, members, connections or terminal cells than the ladder arrays
//                           of the buffers hold, or the material-only pairs (two solved ends on a piece that is no
//                           connection) need more weights than ladder_connection_weights holds, or, on the GPU,
//                           ladder_scan holds fewer than the larger of the face places and the blocking-material
//                           faces, plus one, words (the estimate sizes it so); magnitude is the bytes needed by the
//                           first array that is too small. On either processor the room is checked before any scale,
//                           so a call with both failures reports this one.
//                           The GPU half allocates nothing: its state and the table of its rungs are in the buffers
//        kInternalFault     a state no input produces, such as a blob with no terminal rung after kMaxLadderRungs rungs
//   On failure the buffers hold no ladder: the built ladder's equations_build_number is 0, except for stale equations
//   (kWrongStageOrder) and for the batched layout on the GPU, which fail before anything is written and keep the
//   earlier ladder. The failure keys of the
//   items (pressure/pressure_ladder_steps.h) order the failures of one rung as the CPU finds them. Their passes run
//   across all rungs (every own weight sorts before every connection weight), whereas the CPU checks the connections
//   of rung 1 before the own weights of rung 2, so a GPU half checks the status of each rung before it builds the next.
// Returns: the number of rungs, rung 0 included: the equations alone, with no equation, count 1.
// Read: docs/method-paper/fluidity-method.typ <sec-pressure-solve>
std::expected<int, PressureFailure> BuildPressureLadder(
    const PressureEquations& equations,
    const grid::FaceValues<double>* connection_scale,
    PressureBuffers& buffers
);

// Applies the ladder once, down and up (step 18): writes into `pressure_change` (Pa) the correction that one pass down
// and up the ladder of `buffers` gives for the volume errors `volume_error` (m3/s). A search direction of the
// conjugate gradient is made from it. It is linear, symmetric and positive on each blob (semidefinite on a kSealed
// blob: the blob's volume vector gives 0).
//
// Method (the order matters): 1 each kSealed blob's input total (the sum of its volume errors, in the fixed order
//   of design step 20) is removed first, shared out by filled_volume: error = volume_error - filled_volume x total /
//   blob filled_volume. This is the transpose of the mean removal of item 6 below, so that the pass stays symmetric,
//   and it makes the right side of a grounded direct solve consistent. 2 The guess is 0. 3 Down, rung by rung: a
//   weighted Jacobi pass (weight 2/3: correction = 2/3 x error / diagonal), the remaining error error -
//   equations(correction) gathered into the coarse cells as plain sums in ascending member. A blob of at most 32
//   equations at rung 0 passes one to one into rung 1 and is not smoothed at rung 0. 4 At the terminal rung of each
//   blob, a direct solve with its Cholesky factor (a kSealed blob's first cell, the grounded one, gets 0); a blob with
//   no factor (the room ran out: BuiltLadder::blobs_without_direct_solve) gets one weighted Jacobi pass down and one up
//   at its terminal rung instead. 5 Up, rung by rung: the coarse correction is added to each of its members (piecewise
//   constant), then a second weighted Jacobi pass on the remaining error. 6 Last, each kSealed blob's volume-weighted
//   mean (the sum of filled_volume x value over the blob's filled_volume, ComputeMeanOfBlob) is removed from the
//   result, so the blob's mean is 0. Every vector is a double.
// Units: volume_error m3/s; pressure_change Pa; the diagonal and the weights m3/(Pa s).
// Order: the sums of the gathers run in ascending member (ascending cell of the rung below); a blob's total and mean
//   are one partial for each (blob, cell block) pair, in ascending cell place, then math::TreeSum over the blob's
//   partials in ascending block (design step 20).
// Example: a blob of 20 liquid cells, each touching air, ends at rung 1 with a direct solve; one call gives
//   pressure_change with equations(pressure_change) = volume_error to 1e-12 relative (the blob is solved exactly).
// Requires: `equations` is the build `buffers` holds and the ladder was built for it (BuildPressureLadder, after the
//   last BuildPressureEquations); `volume_error` and `pressure_change` are CPU arrays bound to the equations' grid
//   version and block count, and may be one array: volume_error is read in full before pressure_change is written. A
//   volume error in an equation cell is finite. The scale the ladder was built with (BuiltLadder::connection_scale)
//   is still alive and unchanged.
// Scratch: overwrites block_partials, group_totals, first_partial_of_group, blob_labels and
//   equation_blob_destinations of the buffers, and ladder_corrections and ladder_errors (the vectors of the rungs); on
//   the GPU also connection_offsets, equation_blob_order and the order buffers (the equations listed by blob), and in
//   the batched layout also air_pocket_keys; it changes no solve vector and no array of the equations or of the ladder.
// Fails: kWrongStageOrder   `equations` is not the build the buffers hold, or the ladder was not built for it (no
//                           ladder, or built for other equations); magnitude is the build number of `equations`; in
//                           the batched layout also: the batches were never cut (ApplySolveBatches)
//        kWrongGridVersion  an array is bound to another grid version or block count; in the batched layout also: the
//                           batches were cut for another version of the grid than the equations'. The batches are
//                           checked first
//        kRunOnCallFailed   the buffers or an array are not on one processor, or are on the GPU in a build without GPU
//                           code; on the GPU also a launch, a wait or a copy that failed, and a sort, a grouping or a
//                           prefix sum of base that failed; the buffers are in the batched layout and on the GPU (the
//                           GPU form streams and comes in a later module)
//        kBadInput          a volume error in an equation cell is not finite (cell_index the cell, magnitude the
//                           value); a scratch array of the buffers is too short for the grid's cell places (in the
//                           batched layout, air_pocket_keys too)
//        kOutOfMemory       the buffers' ladder vectors are too small for the rungs of the ladder. The GPU half
//                           allocates nothing: its state and the table of its rungs are in the buffers
//        kNotFinite         a blob total, a mean or a result is not finite (cell_index the blob's first cell, or the
//                           cell of the result)
//        kInternalFault     a blob whose filled volume is not above 0, or a terminal blob with a factor and more than
//                           32 unknowns (magnitude the blob index)
//   On failure `pressure_change` is not written. Every cell place of the grid is written on success: the places with
//   an equation hold the correction, the others 0. In the batched layout the failure is the one of the pass in one
//   piece (a sweep stops at its first failing batch, and the batches ascend), and `pressure_change` is written only
//   after the last sweep has succeeded.
// Read: docs/method-paper/fluidity-method.typ <sec-pressure-solve>
std::expected<void, PressureFailure> ApplyPressureLadder(
    const PressureEquations& equations,
    const grid::CellValues<double>& volume_error,
    grid::CellValues<double>& pressure_change,
    PressureBuffers& buffers
);

// The form of ApplyPressureLadder that the pressure solve calls: the same pass on plain arrays of one double per cell
// place, which the solve keeps in the buffers as solve vectors and cannot bind to a grid as CellValues.
//
// Method, order, units, scratch and outputs: as ApplyPressureLadder. `volume_error` (m3/s) and `pressure_change` (Pa)
// may be one array; the places of `pressure_change` with no equation get 0.
// Requires: as ApplyPressureLadder, with the arrays holding one double for every cell place of the equations' grid;
//   neither array is one of the scratch arrays that ApplyPressureLadder lists (the solve vectors are not).
// Fails: as ApplyPressureLadder, except that the arrays have no grid version to check, so there is no
//   kWrongGridVersion, except, in the batched layout, the check of the batches. The arrays are on the processor of
//   `buffers`: GPU memory when the buffers are on the GPU (the solve of the GPU half keeps its vectors there), where
//   the pass runs on the GPU as ApplyPressureLadder does.
std::expected<void, PressureFailure> ApplyPressureLadderToArrays(
    const PressureEquations& equations,
    const double* volume_error,
    double* pressure_change,
    PressureBuffers& buffers
);

// Lists the equations by blob, once, for the passes that run inside a solve (ApplyPressureLadderInSolve and
// ApplyPressureLadderOnFailureKey): the blob of each equation, the equations by blob, the start of each blob's run and
// the run index of the blob totals. Those four lists depend on the equations only, so the solve makes them once after
// BuildPressureLadder, and again after any call that may have overwritten the arrays below, instead of each pass making
// them with the sort, the grouping and the prefix sum of base, each of which waits for the GPU.
// Overwrites equation_blob_destinations, equation_blob_order, first_partial_of_group and connection_offsets, and the
// order buffers.
// Requires: as ApplyPressureLadderToArrays; the ladder was built for `equations`.
// Fails: as ApplyPressureLadderToArrays; kRunOnCallFailed also when the buffers are not on the GPU or the build has no
//   GPU code.
std::expected<void, PressureFailure>
BuildBlobListsOfLadderPasses(const PressureEquations& equations, PressureBuffers& buffers);

// The pass of one iteration of the GPU solve, inside the solve: as ApplyPressureLadderToArrays on the GPU, with these
// differences. It makes no read of the GPU: the stages do not wait for their failures, and the lists by blob are the
// ones BuildBlobListsOfLadderPasses made. Every launch of the pass but the totals of the blobs (the equations' own
// launch, over scratch of its own) returns at once when `progress` shows that the solve has ended, so a pass started
// after the end changes nothing. A stage that finds a failure while the solve runs offers its key; one launch after the
// stage stores the key in `progress` under pass kPassLadder and ends the solve with kFailed
// (pressure/pressure_solve_steps.h, ToSettledLadderFailureKey). The failure itself is written by
// ApplyPressureLadderOnFailureKey, which the solve calls when its read of `progress` shows the key.
// Requires: as ApplyPressureLadderToArrays; the buffers, the equations and both arrays on the GPU; `progress` is the
//   solve's progress record in GPU memory; BuildBlobListsOfLadderPasses ran since the last call that overwrote its
//   arrays.
// Fails: as ApplyPressureLadderToArrays for the checks of the call (kWrongStageOrder, kBadInput, kRunOnCallFailed), and
//   kRunOnCallFailed for a launch that did not start. A failure of the pass itself is not returned: the solve reads it.
std::expected<void, PressureFailure> ApplyPressureLadderInSolve(
    const PressureEquations& equations,
    const double* volume_error,
    double* pressure_change,
    ProgressRecord* progress,
    PressureBuffers& buffers
);

// Runs the pass again, with `failure_key` (the ladder's own key, from ToLadderFailureKeyOfSettled of the key in the
// record) in the call, over the inputs that the pass that failed read: every item whose key is `failure_key` writes
// its failure, and the launch after the pass copies it to progress->failure. The launches of this pass do not stop on
// the finished flag. The solve calls it when its read of the record shows a failure of pass kPassLadder, and then reads
// the record's failure.
// Requires: as ApplyPressureLadderInSolve; `volume_error` is as the pass that failed read it (the solve vector of
//   the kept error, which no launch changed after that pass).
// Fails: as ApplyPressureLadderInSolve.
std::expected<void, PressureFailure> ApplyPressureLadderOnFailureKey(
    const PressureEquations& equations,
    const double* volume_error,
    double* pressure_change,
    ProgressRecord* progress,
    std::uint64_t failure_key,
    PressureBuffers& buffers
);

}  // namespace fluidity::pressure
