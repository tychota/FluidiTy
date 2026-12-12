// The volume correction rate: the rate at which each cell gains or loses liquid volume to bring its sensed volume ratio
// back to its target.
//
// Purpose: turn the volume ratio that the particles sense in each cell, and the ratio the pressure law wants,
//   into a volume rate for each cell, which the pressure equations take as added volume rate.
//
// Idea: a cell whose sensed volume ratio is above its target is too compressed and should lose volume, and the other
//   way round. Each cell that holds liquid or gas gets the raw rate (ln target - ln sensed) / correction_duration, in
//   1/s, and adds filled_volume x clamp(rate, +-max_rate) to its added volume rate, in m3/s. A sealed blob, a set of
//   cells joined through open face pieces with no open face piece to an air cell or to the grid's edge, cannot change
//   its volume as a whole, so its cells take one common shift lambda off their raw rates, found by 64 bisections so
//   that the blob's rates add up to 0 (pressure/volume_correction_steps.h). The function reads the blobs from the
//   geometry snapshot only. Free solids and squeeze are not in the snapshot, so a set of cells that a free solid
//   pushes, or that can be squeezed, is balanced on its own like any other sealed set of cells; the pressure equations,
//   which know them, keep what a blob can absorb out of the flow imbalance they report. The function runs on the
//   processor of the grid and the buffers; its per-item steps are shared by both processors and its GPU half is private
//   to the module.
//   Example: one cell with 0.001 m3 of liquid, a sensed ratio of 1.01, a target of 1 and correction_duration 0.5 s,
//   beside an air cell, has the raw rate -ln(1.01) / 0.5 = -0.0199 1/s and adds 0.001 x -0.0199 = -1.99e-5 m3/s.
//
// Words:
//   raw rate        the rate (ln target - ln sensed) / correction_duration of a cell, before the clamp, in 1/s
//   sealed blob     a set of cells with equations joined through face pieces of open area above 0 with no air end
//   air end         the end of an open face piece that has no equation and is no solid cell, or the edge of the grid
// Owns:    VolumeCorrectionSettings, ComputeVolumeCorrectionRate
// Uses:    CPU-only guard (base/cpu_only.h), StaggeredGrid (grid/staggered_grid.h), CellValues (grid/grid_values.h),
//          GeometrySnapshot (pressure/geometry_snapshot.h), PressureBuffers (pressure/pressure_buffers.h),
//          PressureFailure (pressure/pressure_error.h)
// Implementation uses: the steps of pressure/volume_correction_steps.h, its GPU half
//          (pressure/volume_correction_gpu.h), ToPressureArrays (pressure/pressure_buffers_access.h), BuildStableOrder,
//          ComputeExclusivePrefixSum (base/stable_order.h), CheckCallIsOnOneProcessor (pressure/liquid_surface.h); in
//          the batched layout LoadSolveBatch, WriteBatchValues (pressure/solve_batches.h) and LabelJoinList
//          (pressure/label_join_list.h)
// Used by: the step's pressure stage, which hands the rates to BuildPressureEquations as added volume rate
// Read:    docs/method-paper/fluidity-method.typ <sec-pressure>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <expected>

#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_error.h"

namespace fluidity::pressure {

// How fast the volume ratio is brought back, and the limit of the rate.
struct VolumeCorrectionSettings {
  double correction_duration = 0;  // s, finite and above 0: the time in which the sensed ratio would reach the target.
  double max_rate = 0;  // 1/s, finite and not negative: the limit of the clamped rate of each cell.
};

// Adds the volume correction of every cell that holds liquid or gas to `added_volume_rate`, in m3/s, on the processor
// of `grid`.
//
// Method:
//   1 Raw rates: for each cell of content kLiquid or kGas, in ascending cell place, (ln target - ln sensed) /
//     correction_duration.
//   2 Blobs: the cells with equations are labelled by the smallest cell place of their blob, joined through the face
//     pieces of open area above 0 between two such cells. A blob has an air end when such a piece has an equation at
//     one end and, at the other, a cell without an equation that is not solid, or the edge of the grid (the
//     connection rule of BuildPressureEquations).
//   3 A cell outside a sealed blob adds filled_volume x clamp(raw, +-max_rate).
//   4 A sealed blob finds lambda by exactly 64 bisections on [lowest raw rate, highest raw rate] of the blob. The root
//     lies inside: below the lowest raw rate no term of f is negative, above the highest none is positive, where
//     f(lambda) = sum of filled_volume x clamp(raw - lambda, +-max_rate). Each of its cells then adds filled_volume x
//     clamp(raw - lambda, +-max_rate). Each f is a per-group total (design step 20): per cell block the blob's cells
//     in ascending cell place, one running sum, then math::TreeSumOf over the blob's block partials in ascending
//     block, so no value depends on a thread, a block or a device size. A sealed blob of one cell, or whose raw rates
//     are all equal, shifts to a rate of 0. A cell that holds neither liquid nor gas keeps its added volume rate.
// Batched layout: with buffers built with BufferSizes::max_loaded_blocks above 0 (FindSolveBatches not null) the same
//   steps run batch by batch on the CPU, in sweeps over the solve batches (pressure/solve_batches.h), and every rate is
//   the bytes of the call in one piece. A sweep loads every batch once, in order, and each batch visits the cells or
//   face pieces its range stores in ascending order. The sweeps: 1 the raw rates, 2 the joins of the blobs (each face
//   piece that joins two equation cells is one join, JoinLabelsAcrossBatches in parts), 3 the labels, 4 the air
//   ends, 5 the sealed cells with the count of the runs of each sealed blob and its bracket, then, only when a sealed
//   blob exists, 64 sweeps, one for each bisection (each streams two cell arrays, the raw rates and the labels,
//   through the loaded piece; between two sweeps the processor adds each blob's run partials in the fixed tree and
//   moves its bracket), and last the sweep that adds the rates: 6 sweeps without a sealed blob, 70 with one. A run is
//   the cells of one blob in one cell block in ascending cell place, one running sum from +0.0, and a blob's total is
//   the tree sum of its runs in ascending block, so no sum depends on the cut. The failure is the one of the call in
//   one piece (the first failing cell or face piece of the passes in order); a GPU batched form, whose threads of a
//   batch do not stop in order, must take the minimum failure key over a sweep instead. On the GPU a batched call
//   fails kRunOnCallFailed. In a CPU batched run the passes compute on the whole CPU arrays and only the raw rates and
//   the labels of the bisection sweeps go through the loaded piece, so the copy report counts that traffic alone; this
//   form uses equation_blob_order, an array that a GPU form streams through the loaded piece, as whole-grid scratch
//   (the next run of each label), so a GPU batched form must stream every per-place array through the loaded piece, use
//   no streamed array as whole-grid scratch, and give its own per-block arrays.
// Units: correction_duration in s; rates and max_rate in 1/s; filled_volume in m3; ratios have no unit;
//   added_volume_rate in m3/s.
// Order: both processors add each cell's term to its own entry once, so the entries do not depend on the order of the
//   cells; the failure reported is the first of the passes in order (cell, face piece, cell again), at the lowest item.
// Example: a box of 4 x 4 x 4 cells of 0.1 m, all liquid, every face piece open, the grid's edge pieces closed: one
//   sealed blob of 64 cells. With sensed 1.01 below z = 0.2 m (32 cells) and 1 above, target 1, correction_duration
//   0.5 s and max_rate 10 1/s, the raw rates are -0.0199 1/s and 0 and lambda is -0.00995 1/s: the lower cells add
//   0.001 x -0.00995 = -9.95e-6 m3/s, the upper ones +9.95e-6 m3/s, and the sum of added_volume_rate is 0.
// Requires: `grid`, the geometry's arrays, `sensed_volume_ratio`, `target_volume_ratio`, `added_volume_rate` and
//   `buffers` are on one processor, the grid's, bound to the grid's version and block count and not changed during
//   the call; `buffers` was built for at least as many blocks as the grid has. The range is the whole grid: a blob
//   crosses block borders. The ratios are read only in cells that hold liquid or gas.
// Checks, in this order: the pointers and the settings (kBadInput); the geometry's validity mark (kWrongStageOrder);
//   the grid version and block count of every array and of the buffers (kWrongGridVersion); the sizes of the
//   buffers' arrays (kBadInput, kInternalFault); the processors (kRunOnCallFailed); in the batched layout, that the
//   batches were cut for the grid (kRunOnCallFailed on a GPU, kWrongStageOrder, kWrongGridVersion, kBadInput). All of
//   them run before the first write.
// Fails: kBadInput          a null geometry array or mark; correction_duration not finite or not above 0; max_rate not
//                           finite or negative; a sensed or target ratio that is not finite or not above 0, or a
//                           negative filled_volume, in a cell that holds liquid or gas (cell_index the lowest such
//                           cell, magnitude the value); buffers whose arrays are too small for the grid; a face piece
//                           of kind kOutsidePiece (face_piece_index; the grid is a grid piece)
//        kWrongStageOrder   the geometry's step_try is 0, or the mark kept beside its arrays is another try's; in the
//                           batched layout, the batches were never cut for the grid (ApplySolveBatches)
//        kWrongGridVersion  an array is bound to another grid version or block count, or the grid has more blocks than
//                           the buffers were built for; in the batched layout, the batches were cut for another version
//        kNotFinite         a filled_volume or a raw rate that is not finite (cell_index the lowest such cell), or an
//                           added volume rate that is not finite after the cell's term is added (cell_index the lowest
//                           such cell, magnitude the sum)
//        kRunOnCallFailed   the grid, the buffers and the arrays are not on one processor, that processor cannot run
//                           (CheckCallIsOnOneProcessor), or a GPU call failed; the buffers are in the batched layout
//                           and on the GPU (the batched passes run on the CPU only)
//        kOutOfMemory       the GPU half could not allocate its state; magnitude is the bytes asked
//        kInternalFault     a state no input produces: a face piece whose cells the tables do not give, labels still
//                           changing after more passes than the grid has cells, missing order buffers, or a stable
//                           order that a size check turns down
//        A check that fails changes nothing. Once the passes start, a failure leaves `added_volume_rate` with
//        unspecified values in the cells that hold liquid or gas and the buffers' working arrays unspecified.
// Read: docs/method-paper/fluidity-method.typ <sec-pressure>
std::expected<void, PressureFailure> ComputeVolumeCorrectionRate(
    const grid::StaggeredGrid& grid,
    const GeometrySnapshot& geometry,
    const grid::CellValues<double>& sensed_volume_ratio,
    const grid::CellValues<double>& target_volume_ratio,
    const VolumeCorrectionSettings& settings,
    grid::CellValues<double>& added_volume_rate,
    PressureBuffers& buffers
);

}  // namespace fluidity::pressure
