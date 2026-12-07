// The carried pressure: the committed pressure moved along the committed flow for one step.
//
// Purpose: give the pressure stage a starting pressure for the cells of a step when a pressure law is active (the
//   pressure history), by carrying the last committed pressure with the flow, as main does on its grid.
//
// Idea: the pressure that a cell holds now came from upstream. For each active cell the function takes the committed
//   velocity at the cell centre, goes back one step_duration against it and reads the committed pressure there, linear
//   between the centres of the cells of the cell's own size level (the trilinear weights of the 8 corner cells, divided
//   by the weights of the corners that have a committed pressure). A cell whose back point reaches no committed
//   pressure keeps its own committed pressure, or the fallback pressure when it has none. When no pressure law is
//   active the pressure stage uses the committed pressure itself and does not call this function. The forward point,
//   x_centre + step_duration u, would carry the pressure against the flow and is not used. The function runs on the
//   processor of the grid; its per-cell step is shared by both processors and its GPU half is private to the module
//   (pressure/carried_pressure_steps.h). Example: cells 0.1 m wide, committed pressure 3 x + 2 z Pa (x and z the
//   cell centre in m), centre velocity (0.1, 0, 0) m/s and step_duration 0.5 s: an inner cell at x carries
//   3 (x - 0.05) + 2 z Pa.
//
// Words:
//   committed pressure  the pressure of the last committed step, in Pa, in the cells that have one
//   carried pressure    the committed pressure after it is moved along the flow for one step, in Pa
//   back point          the cell centre moved against the centre velocity for one step
//   centre velocity     the mean of the cell's low and high side values on each axis, m/s; a side's value is the mean
//                       of its face pieces' values weighted by their areas
// Owns:    ComputeCarriedPressure
// Uses:    CPU-only guard (base/cpu_only.h), StaggeredGrid (grid/staggered_grid.h), CellBlockRange, CellValues,
//          FaceValues (grid/grid_ids.h, grid/grid_values.h), PressureBuffers (pressure/pressure_buffers.h),
//          PressureFailure (pressure/pressure_error.h)
// Implementation uses: the step of pressure/carried_pressure_steps.h, its GPU half (pressure/carried_pressure_gpu.h),
//          CheckCallIsOnOneProcessor (pressure/liquid_surface.h)
// Used by: the step's pressure stage, which gives the carried pressure to the pressure law
// Read:    docs/method-paper/fluidity-method.typ <sec-pressure>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstdint>
#include <expected>

#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_error.h"

namespace fluidity::pressure {

// Writes the carried pressure of every active cell of `blocks` to `carried_pressure`, in Pa, on the processor of
// `grid`.
//
// Method:
//   1 Centre velocity: on each axis the mean of the cell's low and high side values, a side's value being the area
//     weighted mean of its face pieces' committed velocity (a side beside smaller cells has 4 face pieces).
//   2 Back point: the cell centre less step_duration x velocity, measured in cells of the cell's own width from the
//     cell centres, as a floor and a fraction on each axis.
//   3 Corners: the cells of the same size level at the 8 coordinates around it. A corner counts when it is an active
//     cell and has_committed_pressure is 1 there; its weight is the product of the three one-axis weights, and the
//     weights are divided by the sum over the corners that count.
//   4 With no weight, or a back point that no cell id can name, the cell keeps its own committed pressure when it has
//     one, else `fallback_pressure`.
// Units: committed_pressure, carried_pressure and fallback_pressure in Pa; committed_velocity in m/s; step_duration in
// s.
// Order: each cell is carried from the committed arrays only, so the result does not depend on the order of the
//   cells; the failure reported is the one of the lowest cell place.
// Where the value is not linear in the back point: the weights of the corners that do not count are dropped and the
//   rest renormalised, so the value is nearer the surviving corners. This happens at the edge of the grid, beside
//   cells without a committed pressure and across a size step, where a same-size corner is split or inside a bigger
//   cell: a small cell whose back point reaches into a bigger cell reads only its small neighbours, or keeps its own
//   pressure.
// Where it differs from main: a travel (step_duration x velocity) that is not finite, or an offset beyond what a
//   cell id can name (2^20 cells on an axis here, the int32 range of a coordinate in main), falls back to the own
//   committed pressure (else `fallback_pressure`), where main fails with OutOfRange on a non-finite travel.
// Example: a box of cells 0.1 m wide with committed pressure 3 x + 2 z, velocity 0.1 m/s on every x face and 0 on the
//   others, step_duration 0.5 s: a cell not in the first layer along x at x carries 3 (x - 0.05) + 2 z Pa to within
//   1e-12, and a cell of the first layer, whose lower corner does not exist, keeps its own pressure, since only its
//   own corner counts.
// Requires: `grid`, the three committed arrays, `carried_pressure` and `buffers` are on one processor, the grid's,
//   bound to the grid's version and block count and not changed during the call; `buffers` was built for at least as
//   many blocks as the grid has; `carried_pressure` is not the array `committed_pressure`; `blocks` lies inside the
//   grid. The arrays are indexed by the places of the whole grid, whatever `blocks` is: a back point reads cells
//   outside the range. committed_pressure is read only where has_committed_pressure is 1.
// Checks, in this order: the settings and the range (kBadInput); the grid version and block count of every array and
//   of the buffers, and that carried_pressure is another array than committed_pressure (kWrongGridVersion, kBadInput);
//   the processors (kRunOnCallFailed). All of them run before the first write.
// Fails: kBadInput          step_duration not finite or negative, fallback_pressure not finite (magnitude the value);
//                           blocks outside the grid; carried_pressure the same array as committed_pressure; while the
//                           cells are carried: a has_committed_pressure value other than 0 and 1 or a committed
//                           pressure that is not finite where the mark is 1 (cell_index the cell it belongs to), or a
//                           committed velocity that is not finite (face_piece_index the face piece), read by a cell of
//                           the range, the failure of the lowest such cell place
//        kWrongGridVersion  an array is bound to another grid version or block count, or the grid has more blocks than
//                           the buffers were built for
//        kRunOnCallFailed   the grid, the buffers and the arrays are not on one processor, that processor cannot run
//                           (CheckCallIsOnOneProcessor), or a GPU call failed
//        kOutOfMemory       the GPU half could not allocate its state; magnitude is the bytes asked
//        kInternalFault     a state no input produces
//        A check that fails changes nothing. Once the cells are carried, a failure leaves `carried_pressure` with
//        unspecified values in the active cells of `blocks`. The buffers are not changed.
// Read: docs/method-paper/fluidity-method.typ <sec-pressure>
std::expected<void, PressureFailure> ComputeCarriedPressure(
    const grid::StaggeredGrid& grid,
    grid::CellBlockRange blocks,
    const grid::CellValues<double>& committed_pressure,
    const grid::CellValues<std::uint8_t>& has_committed_pressure,
    const grid::FaceValues<double>& committed_velocity,
    double step_duration,
    double fallback_pressure,
    grid::CellValues<double>& carried_pressure,
    PressureBuffers& buffers
);

}  // namespace fluidity::pressure
