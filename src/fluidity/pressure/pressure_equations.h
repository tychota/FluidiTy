// The equations of the pressure solve: what BuildPressureEquations reads, what it returns, and the equation order.
//
// Purpose: turn the liquid geometry of one try, the velocities before pressure, the densities and the pressures at the
//   air ends into one equation for each cell that holds liquid or gas and one connection for each open face piece
//   beside such a cell, so the solve works on numbers and not on the grid.
//
// Idea: the pressure of a cell changes the flow through each of its open face pieces by flow_per_pressure for each
//   pascal of difference with the cell on the other side. Where the other side is air, its pressure is a given
//   number, the reference pressure of that end. The equations are numbered in ascending cell place, and the
//   connections are listed in ascending face place, so every reader of the arrays walks them in one order.
//   Example: a column of 3 liquid cells of 0.05 m, density 1000 kg/m3, open at the top, in a step of 0.001 s: 3
//   equations and 3 connections between them and the air above (2 between cells, 1 to the grid's edge); each connection
//   between two cells has face density 1000 kg/m3, velocity_per_pressure 0.001 / (1000 x 0.05) = 2e-5 (m/s)/Pa
//   and flow_per_pressure 0.05^2 x 2e-5 = 5e-8 m3/(Pa s).
//   This build fills what step 13 of the design says: for each equation cell its cell_index, filled_volume and
//   carried_pressure, and for each connection every field. The other fields of CellEquation (blob_index,
//   added_volume_rate, squeeze_allowance, flow_imbalance_before_pressure, own_weight) stay 0, and
//   PressureEquations::blobs stays empty: the build does not read bulk_stiffness, added_volume_rate, the free solids or
//   the blobs yet. It reads no material faces and no sealed gas blobs either: a non-empty blocking_material_faces or
//   sealed_gas_blobs, or a non-null sealed_gas_blob_of_cell or gas_pressure_above_background, is kBadInput.
//
// Words:
//   equation cell      a cell of content kLiquid or kGas
//   air end            the end of a connection that has no equation: an air cell, or the grid's edge
//   reference pressure the pressure above the atmosphere at an air end, Pa, surface tension included
//   equation order     ascending cell place among the equation cells
// Owns:    EquationInputs, PressureEquations, BuildPressureEquations, ComputeEquationIndexes
// Uses:    CPU-only guard (base/cpu_only.h), StaggeredGrid, CellBlockRange, CellValues, FaceValues, GridVersion
//          (grid/staggered_grid.h, grid/grid_values.h), GeometrySnapshot (pressure/geometry_snapshot.h), AirPockets
//          (pressure/air_pockets.h), the element types of pressure/pressure_equation_types.h, PressureBuffers
//          (pressure/pressure_buffers.h), PressureFailure (pressure/pressure_error.h)
// Implementation uses: the steps of pressure/pressure_equations_steps.h, ToPressureArrays
//          (pressure/pressure_buffers_access.h), CheckCallIsOnOneProcessor (pressure/liquid_surface.h)
// Used by: the solve and the correction of the pressure module, and the solids and gas modules (ComputeEquationIndexes)
// Read:    docs/method-paper/fluidity-method.typ <sec-pressure>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstdint>
#include <expected>
#include <span>

#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/pressure/air_pockets.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_error.h"

namespace fluidity::pressure {

// The arrays of the equations inside the buffers. Its content is private to the module (pressure_equations_steps.h).
struct EquationArrays;

// What BuildPressureEquations reads. The arrays are bound to the grid's version and block count and are on the CPU.
struct EquationInputs {
  const grid::StaggeredGrid* grid = nullptr;
  // The range of blocks. It must be the whole grid: the equations are numbered over every cell place.
  grid::CellBlockRange blocks{};
  GeometrySnapshot geometry;  // Its validity mark is checked.
  // m/s along +axis, one per face place. The liquid's velocity after forces, solid contact and open-sea relaxation.
  // Kept as a view by PressureEquations; must not alias any output of the solve.
  const grid::FaceValues<double>* velocity_before_pressure = nullptr;
  // kg/m3, one per cell place; finite and not negative. 0 in a cell with no particle: the cell takes the density of the
  // touching kLiquid cell with mass and the lowest cell place, through a face piece with open area above 0, else
  // lightest_density.
  const grid::CellValues<double>* mixture_density = nullptr;
  const grid::CellValues<double>* bulk_stiffness =
      nullptr;  // Pa; +infinity where the mixture cannot be squeezed. Not read yet.
  const grid::CellValues<double>* carried_pressure = nullptr;  // Pa, one per cell place; finite.
  const grid::CellValues<double>* added_volume_rate = nullptr;  // m3/s; null means zero. Not read yet.
  // The air pockets of the try: the pressure of an air end whose air cell is in an enclosed resolved pocket. Null:
  // every air end is at atmosphere. The pocket index of a cell that is not below pockets.size(), other than
  // kNoAirPocket, is kBadInput.
  const AirPockets* air_pockets = nullptr;
  // Pa above the atmosphere in each cell that holds tracked gas, and 1 for a cell that holds it. An air end whose air
  // cell holds tracked gas uses the first. Both null: the scene has no gas; exactly one of them given is kBadInput.
  const grid::CellValues<double>* gas_pressure_above_atmosphere = nullptr;
  const grid::CellValues<std::uint8_t>* holds_tracked_gas = nullptr;
  double surface_tension_with_air = 0;  // N/m, finite and not negative.
  std::span<const MaterialBoundary>
      material_boundaries;  // Sorted by face_piece_index, each between two equation cells.
  std::span<const FreeSolidPush> free_solid_pushes;  // Sorted by solid_index, then equation_index. Not read yet.
  std::span<const FreeSolidInertia> free_solids;  // One per free solid. Not read yet.
  SealedBlobCheck sealed_blob_check = SealedBlobCheck::kWhenBuilt;  // Copied to PressureEquations.
  double lightest_density = 0;  // kg/m3. The density of a cell with no particle and no neighbour with mass.
  double max_volume_error_rate = 2e-5;  // 1/s, finite and not negative. Copied to PressureEquations.
  // Not supported yet: a non-empty list, or a non-null pointer below, is kBadInput.
  std::span<const BlockingMaterialFace> blocking_material_faces;
  std::span<const SealedGasBlob> sealed_gas_blobs;
  const grid::CellValues<std::uint32_t>* sealed_gas_blob_of_cell = nullptr;
  const grid::CellValues<double>* gas_pressure_above_background = nullptr;
  std::span<const double> free_solid_motion_before_pressure;  // Not read yet.
};

// The equations of one build. Lives in PressureBuffers; read-only once returned. Valid until the buffers build again or
// a build fails.
struct PressureEquations {
  std::span<const PressureBlob> blobs;  // Ordered by first_cell_index. Empty: this build forms no blob.
  std::uint32_t equation_count = 0;  // Cells that hold liquid or gas.
  std::uint32_t connection_count = 0;  // Face pieces that are connections.
  double step_duration = 0;  // s.
  grid::GridVersion grid_version{};
  const grid::FaceValues<double>* velocity_before_pressure = nullptr;  // The input's view.
  SealedBlobCheck sealed_blob_check = SealedBlobCheck::kWhenBuilt;
  double max_volume_error_rate = 0;  // 1/s.
  const EquationArrays* arrays = nullptr;  // The buffers' own record of the arrays.
  // The build that wrote the equations: ToPressureArrays(buffers).equations_build_number equals it while they are
  // valid.
  std::uint64_t build_number = 0;
  std::uint64_t step_try = 0;  // The geometry's step_try.
  std::uint32_t blocking_material_face_count = 0;  // 0 until material faces are supported.
  std::uint32_t sealed_gas_blob_count = 0;  // 0 until sealed gas blobs are supported.
};

// Builds one equation for each cell that holds liquid or gas and one connection for each open face piece beside such a
// cell, in the arrays of `buffers`.
//
// Method: five checks, then two passes (pressure/pressure_equations_steps.h). Pass kPassEquations visits the cell
// places
//   in ascending order: a cell of content kLiquid or kGas gets the next equation index; its CellEquation holds its
//   place, its filled volume and its carried pressure. Pass kPassConnections visits the face places in ascending order.
//   A face piece with open area above 0 that touches an equation cell, and whose other end is not a solid cell, is
//   a connection (ComputeConnectionAt): between two equation cells the face density is the two halves in series
//   (half widths, or low_share at a material boundary, whose pressure_jump is - sigma x curvature), at an air end
//   the liquid cell's alone, and the reference pressure is p_air + sigma_with_air x curvature, p_air being, in this
//   order, the tracked gas pressure of the air cell when it holds tracked gas, else the pressure of its air pocket,
//   else 0 (atmosphere, also beyond the grid's edge). The liquid cell's own pocket is never read.
// Units: as the fields of CellEquation and CellConnection say.
// Order: equations by ascending cell place; connections by ascending face_piece_index.
// Requires: `buffers` was built for at least as many blocks as the grid has; the grid, the buffers and every array are
// on
//   the CPU and not changed during the call; the arrays are bound to the grid's version and block count.
// Checks, in this order: the pointers and scalar inputs; the inputs of the gas group (kBadInput); the range; the
//   geometry's validity mark; the grid version and block count of every array and of the buffers, and the sizes of the
//   buffers' arrays; the processor. All of them run before the first write.
// Fails: kBadInput         a null grid, array or geometry pointer; a step duration that is not finite and above 0; a
//                          surface tension, max_volume_error_rate or lightest_density (when used) out of range; one of
//                          the two gas arrays given; a non-empty blocking_material_faces or sealed_gas_blobs, a
//                          non-null sealed_gas_blob_of_cell or gas_pressure_above_background; a range that is not the
//                          whole grid; unsorted material boundaries, one outside the grid or at a piece that is not a
//                          connection between two equation cells; a pocket index that names no pocket; a density,
//                          carried pressure or velocity that is not finite, or a density below 0; the buffers' arrays
//                          too small; a pressure distance that is not above 0 at a connection; face_piece_index or
//                          cell_index is the first failing piece or cell
//        kWrongStageOrder  the geometry's step_try is 0, or the mark kept beside its arrays is another try's
//        kWrongGridVersion an array is bound to another grid version or block count, or the grid has more blocks than
//                          the buffers were built for
//        kNotFinite        a filled volume, open area, pressure distance, solid volume rate or surface curvature of the
//                          geometry is not finite, or a computed density or coefficient is not finite
//        kRunOnCallFailed  the grid, the buffers or an array is not on the CPU (the GPU half is not built)
//        kInternalFault    a face piece or equation index the tables and the snapshot contradict, which no input causes
//        On failure the buffers hold no valid equations: an earlier PressureEquations on them is stale, and
//        ToPressureArrays(buffers).equations_build_number is 0.
std::expected<PressureEquations, PressureFailure>
BuildPressureEquations(const EquationInputs& inputs, PressureBuffers& buffers);

// Gives the equation index that BuildPressureEquations gives each cell: the count of cells of content kLiquid or kGas
// before it, kNoEquation for every other cell place. Returns the number of equations. Reads only the geometry.
//
// Requires: `blocks` is the whole of the geometry's arrays (first_block 0, block_count their block count);
//   `equation_of_cell` is bound to the geometry's grid version and block count. The values written for a cell place
//   outside the blocks' cell places are not defined: there is none, the range is the whole grid.
// Fails: kBadInput          a null geometry array, or a range that is not the whole grid
//        kWrongStageOrder   the geometry's step_try is 0, or the mark kept beside its arrays is another try's
//        kWrongGridVersion  the geometry's arrays or `equation_of_cell` are bound to another grid version or block
//                           count than the geometry's
//        kRunOnCallFailed   the arrays are not on the CPU
//        On failure equation_of_cell holds unspecified values.
std::expected<std::uint32_t, PressureFailure> ComputeEquationIndexes(
    const GeometrySnapshot& geometry,
    grid::CellBlockRange blocks,
    grid::CellValues<std::uint32_t>& equation_of_cell
);

}  // namespace fluidity::pressure
