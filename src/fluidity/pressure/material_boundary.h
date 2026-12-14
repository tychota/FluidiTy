// The boundary between two liquids that do not mix, found from the distance fields of the two materials.
//
// Purpose: list every face piece that the boundary of two liquid materials crosses, with the share of its pressure
//   distance that lies in the low cell's liquid, the surface tension and the curvature of the boundary there, so the
//   pressure equations can give that piece a pressure jump instead of a pressure that is continuous.
//
// Idea: oil over water are two liquid materials that never mix. Each has a distance field of its own, made from its
//   particles only (ComputeDistanceToSurface with a material index). Between a low material a and a high material b
//   (a has the smaller material index), the distance to their boundary is (d_a - d_b) / 2, negative on the side of
//   a. A face piece between two liquid cells whose two centre values of that distance differ in sign is crossed:
//   the boundary lies at the share d_low_cell / (d_low_cell - d_high_cell) of the way from the low cell's centre to
//   the high cell's centre. Two meanings of "low" meet here, and they are not the same. The low material is the one
//   with the smaller material index. The low cell is the cell on the low-coordinate side of the face piece. Either
//   material can be in the low cell: oil can lie on the low side of a face piece or on its high side. The curvature
//   is the curvature of the boundary distance at the low cell, signed so that it is positive when the liquid of the
//   low cell bulges out of the boundary, whichever material that is. The sharp boundary is delivered as it is: no
//   piece is left out.
//
// Words:
//   low material      the liquid material with the smaller material index of the two (water, material 0, in the tests)
//   low cell          the cell on the low-coordinate side of a face piece (grid::FindCellLow)
//   boundary distance (distance of the low material - distance of the high material) / 2, m, at a point; negative on
//                     the low material's side, positive on the high material's side
//   crossed piece     a face piece between two kLiquid cells whose boundary distances at the two centres differ in sign
// Owns:    MaterialBoundaryInputs, FindMaterialBoundaries
// Uses:    CPU-only guard (base/cpu_only.h), StaggeredGrid, CellBlockRange (grid/staggered_grid.h, grid/grid_ids.h),
//          GeometrySnapshot (pressure/geometry_snapshot.h), SurfaceDistances (pressure/liquid_surface.h),
//          MaterialBoundary (pressure/pressure_equation_types.h), PressureBuffers (pressure/pressure_buffers.h),
//          PressureFailure (pressure/pressure_error.h)
// Implementation uses: SolveBatches (pressure/solve_batches.h) for the ranges of the batched layout, the steps of
//          pressure/material_boundary_steps.h, its GPU half
//          (pressure/material_boundary_gpu.h), BuildGroupsByDestination (base/stable_order.h),
//          CheckCallIsOnOneProcessor (pressure/liquid_surface.h), ToPressureArrays
//          (pressure/pressure_buffers_access.h)
// Used by: the step's pressure stage (BuildPressureEquations reads the list), and the tests
// Read:    docs/method-paper/fluidity-method.typ <sec-liquid-surface>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <expected>
#include <span>

#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/pressure/liquid_surface.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_error.h"

namespace fluidity::pressure {

// What FindMaterialBoundaries reads.
struct MaterialBoundaryInputs {
  const grid::StaggeredGrid* grid = nullptr;
  // The range: its blocks' face places are searched, in ascending face place. The two fields must hold the centre
  // distances of every cell across a face piece of the range and, for a surface tension above 0, the curvature points
  // of both cells of every crossed piece. The curvature is read for the low cell and the high cell, and the low cell of
  // a face on plane 0 of a block lies in the block below, so the range must hold the block of both cells of every
  // crossed piece (a range of the whole grid always does). With a surface tension above 0, a piece whose low cell or
  // high cell lies in a block outside the range fails kBadInput even when the fields cover the whole grid.
  grid::CellBlockRange blocks{};
  // The geometry of the try, from FindLiquidSurface. Its validity mark is checked. The order of the calls is: the
  // all-liquids call, each material's call, FindLiquidSurface, then FindMaterialBoundaries. The all-liquids call and a
  // one-material call with surface tension above 0 set the mark to 0, so a material call after FindLiquidSurface
  // spoils this geometry and the stage fails with kWrongStageOrder.
  GeometrySnapshot geometry;
  // Each from ComputeDistanceToSurface with material_index set to that liquid, for the same grid version. The two
  // calls, and the all-liquids call that FindLiquidSurface reads, may all be made before this one: each field has
  // its own buffers, curvature records included, so neither call replaces the other's arrays.
  // low_material has the smaller material_index, high_material the larger; neither is kAllLiquidMaterials.
  SurfaceDistances low_material;
  SurfaceDistances high_material;
  // N/m, finite and not negative: MaterialPair::surface_tension of the two materials. Above 0 needs both fields to hold
  // the curvature points (has_curvature_points); 0 skips the curvature, and every surface_curvature is 0.
  double surface_tension = 0;
};

// Finds the face pieces that the boundary between two liquids that do not mix crosses, with the share, the surface
// tension and the curvature of each.
//
// Method: the checks, then one pass over the face places of the range's blocks in ascending order
//   (pressure/material_boundary_steps.h, pass kPassCrossedPieces). A face piece is looked at only when the snapshot
//   says kLiquidToLiquid: both cells are kLiquid and the piece is open. Its two centre boundary distances b_low_cell
//   and b_high_cell are (distance of the low material - distance of the high material) / 2 at the low and at the high
//   cell's centre. A value of 0 or below counts as the low material's side. The piece is crossed when exactly one of
//   the two values is, so b_low_cell - b_high_cell is never 0, and when the two cells hold one material each: one
//   centre has a distance below 0 in the low material's field and the other a distance below 0 in the high material's
//   field (either cell can hold either). A cell of a third liquid holds neither, so a third liquid between the two
//   never makes a crossed piece. Then low_share = b_low_cell / (b_low_cell - b_high_cell), raised to at least
//   kMinLiquidShare (0.05), and surface_tension is the input's. With a surface tension above 0 the two values in that
//   formula are the smoothed boundary distances at the two centres (from the centre distances of the two cells'
//   records) when that smoothed pair is also crossed and its low value stays on the side of the present one, else the
//   present values, so low_share differs from the formula above wherever the smoothing moves a centre. With a surface
//   tension above 0 the curvature is read
//   at the crossing point, where the line between the centres meets the zero of the boundary distance: the curvature at
//   the low cell's centre and at the high cell's centre, each ComputeSurfaceCurvature of the smoothed boundary distance
//   at that centre and the boundary distance at that cell's 18 curvature points (the half difference of the two fields'
//   values at each point), at that cell's own width, also beside a size step, blended linearly: (1 - u) x the low
//   cell's + u x the high cell's, with u the share before it is raised (the floor of 0.05 is for the pressure distance
//   only). Each cell's value is the curvature of the surface where the boundary distance is 0, seen from its negative
//   side, the low material's; both are negated when b_low_cell is above 0, which says the low cell lies on the high
//   material's side, so that the result is positive when the liquid of the low cell bulges out. A piece that is not
//   crossed gets no entry.
// Example: 0.05 m cells, water (material 0) below z = 0.2375 m, oil (material 1) above, boundary distance z - 0.2375 m.
//   The pieces between the cells with centre z = 0.225 m and z = 0.275 m have b_low_cell = -0.0125 m and
//   b_high_cell = 0.0375 m: low_share 0.25, curvature 0 (a plane). An oil drop of radius R in water, a face piece
//   at its high-coordinate side between an oil low cell and a water high cell: b_low_cell is above 0, the
//   boundary distance (R - r) has curvature -2 / r for its gradient pointing inward, negated: +2 / r at each of the
//   two centres, and between them 2 / R at the crossing point, to the accuracy of the centred differences and of the
//   linear blend, each of second order in the cell width over R (on the box drop grid the blend alone is off by up to
//   0.385 %, as much as the centred differences, and the two partly cancel). At the drop's low-coordinate side the low
//   cell is water, b_low_cell is below 0, nothing is negated: -2 / r.
// Batched layout: when `buffers` were built with BufferSizes::max_loaded_blocks above 0 (FindSolveBatches is not
//   null), the call runs batch by batch through the batches of the buffers. Each batch, in order, looks at
//   the face places of the blocks of its range only, and writes the entries of its crossed pieces to the list after
//   those of the batches before it. The ranges hold every block once, in ascending order, so the list is the list of
//   one pass over the grid, by bytes, for any cut; a face piece beside a border is written once, by the batch whose
//   range holds its face place, never by the batch that has it in its border. The fields and the geometry are whole
//   on the run's processor and the list is in CPU memory in this layout, so no batch loads a piece. On the CPU the
//   copy report is unchanged. On the GPU each batch runs its choice, grouping and entries over the face places of its
//   range into the loaded piece's own arrays of destinations, order and entries (the range holds at most as many
//   blocks as the loaded piece), and the entries of its crossed pieces are read back to the list, counted as
//   bytes_from_processor and timed into copy_elapsed_seconds (ApplyBytesFromProcessor). Apart from that, only the
//   per-batch crossed count (4 bytes) and the 48-byte state (the status record and the failure; read twice per batch,
//   once more on a failure) are read back, as in one piece, and neither is counted.
//   The records of a cell are valid for the whole grid, so a crossed piece at the edge of a range reads the curvature
//   of both of its cells, the one in the range next door included. `blocks` must be the whole grid in this layout
//   (kBadInput otherwise). The first failing batch holds the smallest failing face place, so the failure is the
//   one-piece failure. The batches must be cut for the grid of the call (ApplySolveBatches, which the step does):
//   batches never cut are kWrongStageOrder, batches cut for another grid version are kWrongGridVersion. One piece:
//   nothing of this applies.
// Units: m for distances, N/m for surface_tension, 1/m for the curvature, no unit for low_share.
// Order: the list is sorted by face_piece_index, ascending. The failure reported is the first of that order.
// Processors: on the CPU one loop over the face places stops at the first failure. On the GPU one thread decides each
//   face place, the crossed pieces are compacted in ascending face place with BuildGroupsByDestination and the
//   order buffers and lists of `buffers`, one thread writes each entry, and the failure is the one with the smallest
//   failure key. Both give the same list and the same bytes unless a value is NaN, and the same failure, since the
//   smallest key is the CPU's first failure. On the GPU the returned span points into GPU memory in one piece and into
//   CPU memory in the batched layout (the list is a streamed array there).
// Requires: `buffers` was built for at least as many blocks as the grid has; the grid, the buffers, the geometry's
//   arrays and the two fields are on one processor, which can run (CheckCallIsOnOneProcessor). The grid and the
//   arrays are not changed during the call. The returned span lives in `buffers` until the next call that writes
//   its boundary list.
// Checks, in this order: the pointers and surface_tension (kBadInput); the two fields are of two liquid materials in
//   ascending order and, for a surface tension above 0, hold curvature points (kBadInput); the range (kBadInput); the
//   geometry's validity mark (kWrongStageOrder); the grid version and block count of the geometry's arrays, of both
//   fields and of the buffers (kWrongGridVersion), the sizes of the arrays (kBadInput); the processors
//   (kRunOnCallFailed); in the batched layout only, that the batches were cut (kWrongStageOrder) for this grid
//   (kWrongGridVersion), that the range is the whole grid (kBadInput) and, on a GPU, that the loaded piece's lists hold
//   the largest range (kInternalFault). All of them run before the first write.
// Fails: kBadInput          a null grid, field array or geometry array; a surface tension that is not finite or is
//                           negative; a low_material whose material_index is not below high_material's, or either of
//                           them kAllLiquidMaterials; a surface tension above 0 with a field made without curvature
//                           points; a range outside the grid or empty on a grid with blocks, or one that is not the
//                           whole grid with batched buffers; a field or the
//                           buffers' boundary list or crossed piece lists too small for the grid's places; a
//                           crossed piece whose low cell or high cell lies in a block outside the range (with a
//                           surface tension above 0)
//        kWrongStageOrder   the geometry's step_try is 0, or the mark kept beside its arrays is another try's; or the
//                           batches of batched buffers were never cut (ApplySolveBatches)
//        kWrongGridVersion  the geometry or a field is bound to another grid version or block count, or the grid has
//                           more blocks than the buffers were built for; or the batches of batched buffers were cut for
//                           another grid version
//        kNotFinite         a centre distance of a candidate piece or a curvature point is not finite;
//                           face_piece_index is the piece
//        kSurfaceDirectionUnclear  the gradient of the boundary distance at the low cell or at the high cell is shorter
//                           than kMinSurfaceGradient; face_piece_index is the piece
//        kRunOnCallFailed   the grid, the buffers and the arrays are not on one processor, that processor cannot run,
//                           or a GPU call failed
//        kInternalFault     a face piece of a block the grid does not have, a kLiquidToLiquid piece whose cell the
//                           tables do not give, or a crossed piece whose low cell or high cell has no record of
//                           curvature points in a field although the range holds the cell; a field made with the
//                           curvature rule of ComputeDistanceToSurface (CurvatureRule::kNearSurface: a record for every
//                           cell within two touching steps of a cell of the other sign) gives a record to both cells
//                           of a crossed piece, which are one touching step from each other and hold one liquid each;
//                           on the GPU also order buffers missing, more crossed pieces than
//                           the list holds, a failure key that no item holds, BuildGroupsByDestination returning
//                           kSizeMismatch (which ToPressureFailure maps to kInternalFault), or the entries launch
//                           offering the fault key (kInternalFaultFailureKey), which no call gives; in the batched
//                           layout on the GPU also a loaded piece whose destination, order or entry lists hold fewer
//                           than max_loaded_blocks x 240 face places (buffers from BuildPressureBuffers never do)
//        A check that fails changes nothing. Once the pass starts, a failure leaves the buffers' boundary list with
//        unspecified entries. No span is returned on failure.
// Read: docs/method-paper/fluidity-method.typ <sec-liquid-surface>
std::expected<std::span<const MaterialBoundary>, PressureFailure>
FindMaterialBoundaries(const MaterialBoundaryInputs& inputs, PressureBuffers& buffers);

}  // namespace fluidity::pressure
