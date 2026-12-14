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
//   This build fills what steps 13 to 15 of the design say: for each equation cell its cell_index, filled_volume,
//   added_volume_rate, squeeze_allowance, carried_pressure, flow_imbalance_before_pressure and own_weight, for each
//   connection every field, and G of each free solid (once per build, in the buffers). Then step 16: the blobs, the
//   connected bodies of liquid: PressureEquations::blobs and the blob_index of each equation. A blob is joined
//   through the connections between two equation cells, through the cells that push one free solid and through the
//   cells whose connections lead to one sealed gas blob; its label is
//   the smallest cell place of its cells, and the blobs are ordered by it. It reads blocking-material faces:
//   each solved end of a face gets g = step_duration blocked_area^2 / face_mass in its own weight, and the face's flow
//   A velocity_before_pressure - coverage_volume_rate replaces the coverage part in its flow imbalance. A face between
//   two equation cells joins their blobs; a face with one solved end is a reference end. It reads sealed gas blobs (C2
//   (b)): a connection whose air cell is in blob j is a blob connection, whose reference pressure is sigma x curvature
//   + the gas pressure above the background of the air cell, and whose g stays in the own weight of its liquid cell
//   once. For each blob the build writes the divisor D = S + the sum of g and the right side r (the arrays of
//   EquationArrays, ComputeSealedGasBlobAt); a cell row then has the right-side term g r / D and the operator the
//   rank-one term - (g / D) (the sum of g p over the blob's connections), ComputeSealedGasTermOfRow. The cells joined
//   to one blob are one liquid blob, kCanBeSqueezed unless another connection is a reference end. Example (sealed gas):
//   one liquid cell of 0.1 m under one air cell that is the whole of a blob of 0.001 m3 at 101325 Pa (ratio 1.4), step
//   0.001 s, density 1000 kg/m3: g = 2e-7, S = 7.0494e-6, D = 7.2494e-6 m3/(Pa s), and the cell's row is g S / D p.
//   Example (material face): two liquid cells of 0.1 m with the piece between them blocked by a material of A 0.01 m2
//   and m 0.5 kg, in a step of 0.01 s: g = 0.01 x 0.01^2 / 0.5 = 2e-6 m3/(Pa s) in the own weight of each cell, one
//   blob, and no connection between them.
//   Example (step 16): two liquid cells joined by one open piece, with a piece to air above the upper one, are one
//   blob of class kHasReferencePressure. The same two cells closed in on every other side, nothing squeezable, are a
//   kSealed blob: the rates of its cells must add up to 0 (within max_volume_error_rate x its filled volume), since
//   the liquid has nowhere to go.
//   On a GPU grid the same operations run on the GPU (pressure/pressure_equations_gpu.h): every array of the call, the
//   material boundaries (as FindMaterialBoundaries returns them) and the buffers are GPU memory, the equations and
//   connections are the CPU's, byte for byte, and PressureEquations::blobs is a span over GPU memory of the right
//   size; the free solids and their pushes and the air pockets' list stay CPU memory and are copied. The pushes are
//   copied once for each build, with the lists that the solve gathers them by, into the buffers (at most
//   max_free_solid_pushes of them), so a solve or a check copies nothing. Example (steps 14
//   and 15): a cell of 0.05 m with bulk stiffness 1e6 Pa in a step of 0.001 s has squeeze_allowance 1.25e-4 / (1e6 x
//   0.001) = 1.25e-7 m3/(Pa s); with a bulk stiffness of +infinity it is exactly 0.
//
// Words:
//   equation cell      a cell of content kLiquid or kGas
//   air end            the end of a connection that has no equation: an air cell, or the grid's edge
//   reference pressure the pressure above the atmosphere at an air end, Pa, surface tension included
//   equation order     ascending cell place among the equation cells
// Owns:    EquationInputs, PressureEquations, BuildPressureEquations, ApplyAddedVolumeRate, ComputeBlobOfCell,
//          ComputeEquationIndexes
// Uses:    CPU-only guard (base/cpu_only.h), StaggeredGrid, CellBlockRange, CellValues, FaceValues, GridVersion
//          (grid/staggered_grid.h, grid/grid_values.h), GeometrySnapshot (pressure/geometry_snapshot.h), AirPockets
//          (pressure/air_pockets.h), the element types of pressure/pressure_equation_types.h, PressureBuffers
//          (pressure/pressure_buffers.h), PressureFailure (pressure/pressure_error.h)
// Implementation uses: the steps of pressure/pressure_equations_steps.h, ToPressureArrays
//          (pressure/pressure_buffers_access.h), ApplySmallestLabel (pressure/label_propagation.h), ComputeGroupTotals
//          (pressure/block_sums.h); in the batched layout LoadSolveBatch, WriteBatchGroups (pressure/solve_batches.h),
//          LabelJoinList (pressure/label_join_list.h) and ComputeExclusivePrefixSum (base/stable_order.h); on a GPU
//          grid the launches of pressure/pressure_equations_gpu.h and base's
//          ComputeExclusivePrefixSum and BuildGroupsByDestination (base/stable_order.h)
// Used by: the solve and the correction of the pressure module, and the solids and gas modules (ComputeEquationIndexes,
//          ApplyAddedVolumeRate, ComputeBlobOfCell)
// Read:    docs/method-paper/fluidity-method.typ <sec-pressure>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <atomic>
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

// What BuildPressureEquations reads. The arrays are bound to the grid's version and block count and are on the
// processor of the grid and the buffers; so are the material boundaries; the other spans below are always CPU memory.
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
  // Pa, one per cell place; above 0 in every cell that holds liquid or gas, +infinity where the mixture cannot be
  // squeezed (squeeze_allowance exactly 0). Not read in the other cells. Not above 0 (NaN included):
  // kPressureLawOutOfRange.
  const grid::CellValues<double>* bulk_stiffness = nullptr;
  const grid::CellValues<double>* carried_pressure = nullptr;  // Pa, one per cell place; finite.
  const grid::CellValues<double>* added_volume_rate = nullptr;  // m3/s, finite; null means zero.
  // The air pockets of the try: the pressure of an air end whose air cell is in an enclosed resolved pocket. Null:
  // every air end is at atmosphere. The pocket index of a cell that is not below pockets.size(), other than
  // kNoAirPocket, is kBadInput.
  const AirPockets* air_pockets = nullptr;
  // Pa above the atmosphere in each cell that holds tracked gas, and 1 for a cell that holds it. An air end whose air
  // cell holds tracked gas uses the first. Both null: the scene has no gas; exactly one of them given is kBadInput.
  const grid::CellValues<double>* gas_pressure_above_atmosphere = nullptr;
  const grid::CellValues<std::uint8_t>* holds_tracked_gas = nullptr;
  double surface_tension_with_air = 0;  // N/m, finite and not negative.
  // Sorted by face_piece_index, each on a connection between two equation cells. On the processor of the grid: CPU
  // memory for a CPU grid; for a GPU grid GPU memory, as FindMaterialBoundaries gives it, and never read by the CPU. A
  // GPU call checks the order and range on the GPU and copies the list on the GPU to the buffers' own, unless the span
  // already lies there (the result of FindMaterialBoundaries on these buffers).
  std::span<const MaterialBoundary> material_boundaries;
  // Sorted by solid_index, then equation_index (equal pairs allowed, each push counts); every solid_index below
  // free_solids.size(), every equation_index below the equation count, every force and torque finite. Kept by the
  // caller: the product functions of pressure_equations_steps.h take the same span. At most the buffers'
  // max_free_solid_pushes (kBadInput above it).
  std::span<const FreeSolidPush> free_solid_pushes;
  // One per free solid, at most the buffers' max_free_solids; each mass above 0 and each inertia positive.
  std::span<const FreeSolidInertia> free_solids;
  SealedBlobCheck sealed_blob_check = SealedBlobCheck::kWhenBuilt;  // Copied to PressureEquations.
  double lightest_density = 0;  // kg/m3. The density of a cell with no particle and no neighbour with mass.
  double max_volume_error_rate = 2e-5;  // 1/s, finite and not negative. Copied to PressureEquations.
  // CPU memory, sorted by (face_piece_index, material_set), each pair once, at most the buffers'
  // max_blocking_material_faces, each face piece below the face places and with at least one end that is an equation
  // cell (kBadInput otherwise, with the face piece), blocked_area and face_mass finite and above 0, the velocity and
  // the coverage volume rate finite. A face may lie on a piece that is also a connection. Copied to the buffers; on a
  // GPU grid the list stays CPU memory and is copied to the GPU, where its values are checked in the build's pass, so a
  // failure of a face is the same kBadInput at the first failing face.
  std::span<const BlockingMaterialFace> blocking_material_faces;
  // The sealed gas blobs, solved with the liquid: at most the buffers' max_sealed_gas_blobs and the cell
  // places, each with gas_volume, background_pressure and heat_ratio finite and above 0 and the rest finite, and with
  // a first_cell_index that is a cell place whose entry in sealed_gas_blob_of_cell is the blob's own index (kBadInput
  // otherwise, with that place). By cell
  // place, the blob of each air cell (an index into the list, kNoBlob elsewhere; an index past the list is kBadInput)
  // and the gas pressure above the background (Pa, finite where read). The two arrays come together (exactly one is
  // kBadInput), a non-empty list needs them, and an empty list needs none. The list is CPU memory; the two arrays are
  // on the processor of the grid. On a GPU grid the list is copied to the GPU and the blob indices and first cells
  // are checked there (the array is GPU memory), after the processor check and the check of the material boundaries,
  // before pass kPassEquations; the CPU checks them after the array sizes and the material-face list, before the
  // processor check, so an input with a bad blob index and a failure that the GPU finds earlier reports a different one
  // on each processor (the failure is the same when only one input is bad).
  std::span<const SealedGasBlob> sealed_gas_blobs;
  const grid::CellValues<std::uint32_t>* sealed_gas_blob_of_cell = nullptr;
  const grid::CellValues<double>* gas_pressure_above_background = nullptr;
  // The motion of each free solid before the pressure, 6 numbers for a solid: V (m/s) then Omega (rad/s), world axes,
  // entries [6 s, 6 s + 6) for solid_index s. Size 0, or 6 for each free solid (kBadInput otherwise). The build does
  // not check the values (the forms that read them do); PressureEquations keeps the span as a view, and the forms of
  // pressure/coupled_solve_pieces.h with CoupledVelocities read it for the free-solid flow of GivenTerms::kIncluded
  // (xi_before). A GPU build copies the numbers once into the buffers' GPU memory and the forms read them there, so
  // the caller keeps the array alive and unchanged as long as the equations are used: a change after the build is not
  // seen by the GPU forms.
  std::span<const double> free_solid_motion_before_pressure;
  // Read before every batch load of a build in the batched layout (SolveBatches, LoadSolveBatch): a flag that is set
  // ends the build with kCancelled and no valid equations. Null: never cancelled. A build in one piece never reads it,
  // and neither does a call on a GPU.
  const std::atomic<bool>* cancel_requested = nullptr;
};

// The equations of one build. Lives in PressureBuffers; read-only once returned. Valid until the buffers build again or
// a build fails: after either, the arrays it points at hold another build's equations or none, and every read through
// it must stop.
struct PressureEquations {
  // Ordered by first_cell_index; in the buffers, so ApplyAddedVolumeRate refreshes it. pressure_offset is 0 until the
  // solve sets it.
  std::span<const PressureBlob> blobs;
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
  std::uint32_t blocking_material_face_count = 0;  // The faces of EquationInputs::blocking_material_faces.
  std::uint32_t sealed_gas_blob_count = 0;  // The blobs of EquationInputs::sealed_gas_blobs.
  // The input's view of the free solid pushes (sorted by solid_index, then equation_index): the solve needs them for
  // the rank-one term of each free solid. The caller keeps the array alive and unchanged as long as the equations are
  // used.
  std::span<const FreeSolidPush> free_solid_pushes;
  // The input's view of the free solids' motion before pressure (EquationInputs::free_solid_motion_before_pressure):
  // empty, or 6 numbers for each free solid. The caller keeps the array alive and unchanged as long as the equations
  // are used.
  std::span<const double> free_solid_motion_before_pressure;
};

// Builds one equation for each cell that holds liquid or gas and one connection for each open face piece beside such a
// cell, in the arrays of `buffers`.
//
// Method: ten checks (listed under Checks), then ten passes (pressure/pressure_equations_steps.h), in the order
//   kPassEquations, kPassConnections, kPassBalances, kPassMaterialFaces, kPassBalanceSums, kPassFreeSolids,
//   kPassPushes, the blobs of step 16 (kPassBlobRightHandSides, kPassBlobs) and kPassSealedGasBlobs. Pass
//   kPassEquations visits the cell places in ascending order: a cell of content kLiquid or kGas gets the next equation
//   index; its CellEquation holds its place, its filled volume, its carried pressure, its added volume rate and its
//   squeeze allowance filled_volume / (bulk_stiffness step_duration), which is also its own weight so far. Pass
//   kPassConnections visits the face places in ascending order. A face piece with open area above 0 that touches an
//   equation cell, and whose other end is not a solid cell, is a connection (ComputeConnectionAt): between two equation
//   cells the face density is the two halves in series (half widths, or low_share at a material boundary, whose
//   pressure_jump is - sigma x curvature), at an air end the liquid cell's alone, and the reference pressure is p_air +
//   sigma_with_air x kappa_x, kappa_x the curvature at the crossing of the connection, (1 - s) x the liquid cell's
//   curvature
//   + s x the air cell's, with s the share of the line between the two centres that lies in liquid before it is raised
//   (ComputeUnraisedLiquidShare of the two centre distances, not the piece's raised liquid_share; an air cell without
//   curvature, has_surface_curvature false, or no air cell at the grid's edge, gives the liquid cell's curvature),
//   p_air being, in this order, the gas pressure above the background of the sealed gas blob the air cell belongs to
//   (a blob connection), else the tracked gas pressure of the air cell when it holds tracked gas, else the pressure of
//   its air pocket, else 0 (atmosphere, also beyond the grid's edge). The liquid cell's own pocket is never read. Pass
//   kPassBalances visits the face places in ascending order and adds every face piece to the cells at its ends:
//   flow_imbalance_before_pressure = - sum of s (open_area velocity_before_pressure + solid_volume_rate) over every
//   face piece of the cell, a connection or not, with s = +1 at the low cell and -1 at the high cell (a piece a solid
//   covers brings its solid_volume_rate, and so does the piece to a solid cell), and own_weight = squeeze_allowance +
//   the flow_per_pressure of each connection, in ascending face_piece_index. A piece with an equation end whose open
//   area or solid volume rate is not finite fails with kNotFinite at that piece, and one whose velocity before pressure
//   is not finite, or whose open area is negative, fails with kBadInput at that piece. Pass kPassMaterialFaces then
//   adds the coefficients and the flow of each blocking-material face to the balances of its solved ends. Pass
//   kPassBalanceSums checks that the two sums of each cell are finite (kNotFinite, at the cell). Pass kPassFreeSolids
//   writes G = inverse mass of each free solid. Pass kPassPushes checks the list of pushes. The product of the
//   equations with a pressure vector and their right-hand side are ComputeRowOfProduct and ComputeRightHandSideOfRow in
//   the steps header. The build computes neither, so it does not check them: the solve checks that each value they
//   return is finite (kNotFinite, with the cell). Then step 16, the blobs (BuildBlobsOfEquations in the
//   implementation): the equations are labelled with the smallest equation index of their blob, joined through the
//   connections that have an equation at both ends, the blocking-material faces with two solved ends, the connections
//   to one sealed gas blob and the pushes of one free solid (consecutive pushes of one solid in the sorted list); the
//   labels are numbered in ascending order into blob_index; a blob is kHasReferencePressure when one of its connections
//   has an air end that is no sealed gas blob, or one of its blocking-material faces has one solved end, else
//   kCanBeSqueezed when one of its cells has squeeze_allowance above 0 or one of its connections leads to a sealed gas
//   blob, else kSealed; filled_volume is the per-group sum of the cells' filled volumes (step 20), and for a kSealed
//   blob incompatible_volume_rate the per-group sum of the cells' right-hand sides (ComputeStartOfRightHandSide and the
//   connections' terms); with sealed_blob_check kWhenBuilt each kSealed blob is then checked, the lowest first. Pass
//   kPassSealedGasBlobs last writes the divisor and the right side of each sealed gas blob.
// Batched layout: with buffers built with BufferSizes::max_loaded_blocks above 0 (FindSolveBatches not null) the same
//   passes run batch by batch, in sweeps over the solve batches (pressure/solve_batches.h), and the result is the bytes
//   of the build in one piece. The geometry and the inputs stay whole; each batch visits the cell places, face places,
//   equations and connections that its range stores, in ascending order, so every pass meets its items in the order of
//   the pass in one piece. The equation index of a cell is the equations before its block (the prefix sum over the
//   blocks of the counts of the equation cells, ComputeExclusivePrefixSum, kept in equation_blob_order while the build
//   runs) plus the equation cells before it in its block, and the connection index of a face piece comes from the
//   counts of connections of the blocks in the same way (kept in connection_offsets, which is then the first
//   connection of each block, one more entry for the total), so no index depends on the cut; indexes counted from 0 in
//   each batch would be other numbers. The sweeps are: 1 the counts of equation cells of each block, 2 the equation
//   entries, 3 the connection counts of each block, 4 the connection entries, 5 the balances (the connections of the
//   loaded blocks stream through the loaded piece, 80 bytes each, as a group of items for each block), 6 the sums of
//   the balances with the start of the right-hand sides, 7 the labels of the blobs, 8 their numbers, 9 their classes
//   with the terms of the connections to the right-hand sides, 10 the check of the right-hand sides: 10 sweeps and,
//   with the passes on the lists that stay whole (blocking-material faces, free solids, sealed gas blobs) and the
//   totals of the blobs (the block partials then one tree sum, step 20), the same failures as the build in one piece. A
//   sweep loads every batch once, in order; EquationInputs::cancel_requested is read before every load. The labels of
//   the blobs are the smallest cell place of the blob, found by the joins of every connection between two equation
//   cells, of the connections to one sealed gas blob, of the blocking-material faces with two solved ends and of the
//   pushes of one free solid (JoinLabelsAcrossBatches in parts, LabelJoinList); the blob numbers go in ascending
//   first cell. The failure is the one of the build in one piece: a pass that stops at its first failure stops at
//   the first failing batch, and the batches ascend. In the batched layout on a GPU run: kRunOnCallFailed; the GPU form
//   streams and comes in a later module. In a CPU batched run the passes compute on the whole CPU arrays and only the
//   connections of sweep 5 go through the loaded piece, so the copy report counts that traffic alone, not the per-sweep
//   traffic of design F (about 250 bytes for each cell and sweep); this form uses connection_offsets and
//   equation_blob_order, arrays that a GPU form streams through the loaded piece, as whole-grid scratch and takes 10
//   sweeps (design F: about 5), so a GPU batched form must stream every per-place array through the loaded piece, use
//   no streamed array as whole-grid scratch, and give its own per-block arrays.
// Units: as the fields of CellEquation and CellConnection say.
// Order: equations by ascending cell place; connections by ascending face_piece_index.
// Requires: `buffers` was built for at least as many blocks as the grid has; the grid, the buffers and every array are
//   on one processor, which can run, and not changed during the call; the arrays are bound to the grid's version and
//   block count.
// Host memory: the CPU build allocates nothing after the checks. A GPU build with free solids still allocates five
//   host lists on each build: the first equation of each cell block, read back from the GPU, and the four lists of
//   BuildFreeSolidLists. With exceptions off, a failed allocation ends the program. (Parked: removing them needs
//   five more buffer entries and a BuildFreeSolidLists that writes into given arrays, and the GPU path is unrun.)
// Checks, in this order: the pointers and scalar inputs; the pairing of the gas group (kBadInput); the range; the
//   geometry's validity mark; the grid version and block count of every array and of the buffers, and the sizes of the
//   buffers' arrays, and on a CPU grid the order and range of the material boundaries; the material-face list; on a
//   CPU grid, the blob indices and first cells of the sealed gas blobs (kBadInput); the processor; in the batched
//   layout, that the batches were cut for the grid (kRunOnCallFailed on a GPU, kWrongStageOrder, kWrongGridVersion,
//   kBadInput); the number of free solids and the size of their motion before pressure (on a GPU grid these two
//   checks run before the launch that checks the material-boundary list); the number of air pockets (kBadInput, on both
//   processors, after all the checks above and before the first write). All of them run before the first write,
//   except the value checks of each blocking-material face (area, mass, finite values, a solved end), which run in its
//   pass after the balances are written (a failed build leaves the outputs unspecified). The face list's own checks
//   (fit, range, order) run with the array sizes. On a GPU grid the order and range of the material boundaries are
//   checked on the GPU as the first launch, after the processor check and before pass kPassEquations; the failure is
//   the same kBadInput at the first failing entry.
// Fails: kBadInput         a null grid, array or geometry pointer; a step duration that is not finite and above 0; a
//                          surface tension, max_volume_error_rate or lightest_density (when used) out of range; one of
//                          the two gas arrays given; exactly one of sealed_gas_blob_of_cell and
//                          gas_pressure_above_background, or a sealed_gas_blobs list without them; more blobs than the
//                          buffers hold or the grid has cells; a blob with a gas_volume, background_pressure or
//                          heat_ratio not above 0 or a value not finite; a blob index past the list (cell_index the
//                          cell); a blob whose first_cell_index is not a cell place of that blob; a gas pressure
//                          above the background that an air end reads and that is not finite; a
//                          blocking-material face list longer than the buffers'
//                          max_blocking_material_faces, out of order or range, or a face with no solved end, a
//                          blocked_area or face_mass not above 0 or not finite, or a velocity or coverage volume rate
//                          not finite (face_piece_index the face's piece); a range that is not the
//                          whole grid; unsorted material boundaries, one outside the grid or at a piece that is not a
//                          connection between two equation cells; a pocket index that names no pocket; a density,
//                          carried pressure, velocity or added volume rate that is not finite, or a density below 0;
//                          an open area below 0 at a piece with an equation end; the buffers' arrays too small; a
//                          pressure distance that is not above 0 at a connection; more free solids than the buffers
//                          hold; more pushes than the buffers' max_free_solid_pushes; a free solid that
//                          ComputeGuidedInverseMass rejects (a mass not above 0, a value not finite, an inertia not
//                          positive); a push whose solid_index is not below free_solids.size() or whose equation_index
//                          is not below the equation count; pushes not sorted; free_solid_motion_before_pressure of a
//                          size other than 0 or 6 per free solid; a null bulk_stiffness; the buffers' blob arrays
//                          smaller than the cell places. face_piece_index or cell_index is the first failing piece or
//                          cell; for a free solid or a push the magnitude is its index; more air pockets than
//                          group_totals holds, max_cells, on both processors (a valid list of pockets cannot; the
//                          magnitude is the pocket count; the pocket pressures are written there). On a GPU call also
//                          (these limits do not exist on the CPU): more joins of free solids than the buffers'
//                          connection_pairs hold, 2 x max_face_pieces (a join is a pair of
//                          consecutive pushes of one solid, equal pairs allowed, so a long push list can exceed it);
//                          more material boundaries than the buffers' material_boundaries hold, one for each face
//                          place (a sorted list in range cannot). For these two limits the magnitude is the count
//        kPressureLawOutOfRange  the bulk stiffness of a cell that holds liquid or gas is not above 0; cell_index
//                          is the first such cell, the magnitude the value
//        kWrongStageOrder  the geometry's step_try is 0, or the mark kept beside its arrays is another try's; in the
//                          batched layout, the batches were never cut for the grid (ApplySolveBatches)
//        kWrongGridVersion an array is bound to another grid version or block count, or the grid has more blocks than
//                          the buffers were built for; in the batched layout, the batches were cut for another version
//        kCancelled        (batched layout) cancel_requested was set when a batch was to be loaded; the buffers hold no
//                          valid equations
//        kNotFinite        a filled volume, open area, pressure distance, solid volume rate or surface curvature of the
//                          geometry (of a piece with an equation end, and the air cell's at an air end) is not finite,
//                          or a computed density, coefficient, squeeze allowance, flow imbalance or own weight is not
//                          finite; a force or torque of a push is not finite; the right-hand side of a cell of a
//                          kSealed blob, or the blob's total rate, is not finite (cell_index: that cell, or the blob's
//                          first cell); the divisor or the right side of a sealed gas blob is not finite (cell_index
//                          the blob's first cell, the value as magnitude)
//        kSealedBlobVolumeMismatch  (sealed_blob_check kWhenBuilt only) a kSealed blob's incompatible_volume_rate is
//                          above max_volume_error_rate x its filled_volume in size; cell_index is the blob's first
//                          cell place, magnitude the rate (m3/s, signed), limit the limit (m3/s); the lowest blob is
//                          reported. With kWhenRatesApplied the build only records the rate
//        kRunOnCallFailed  the grid, the buffers and the arrays are not on one processor, or that processor cannot run
//                          (CheckCallIsOnOneProcessor), or a GPU call failed; the face and blob lists are accepted on
//                          a GPU grid; the buffers are in the batched layout and on the GPU (the GPU form streams and
//                          comes in a later module)
//        kOutOfMemory      (GPU grid) the arrays that list the connections of the sealed gas blobs hold fewer items
//                          than the connections or the blobs need; the bytes asked are those of the largest of the
//                          three arrays (the memory estimate sizes them for every scene the CPU builds)
//        kInternalFault    a face piece or equation index the tables and the snapshot contradict, which no input causes
//        On failure the buffers hold no valid equations: an earlier PressureEquations on them is stale, and
//        ToPressureArrays(buffers).equations_build_number is 0.
std::expected<PressureEquations, PressureFailure>
BuildPressureEquations(const EquationInputs& inputs, PressureBuffers& buffers);

// Replaces the added volume rate of every equation, then refreshes the right-hand sides and the blobs' totals; with
// SealedBlobCheck::kWhenRatesApplied it then checks each kSealed blob. For a caller (gas) that needs the blob totals
// first: it reads the blobs after a build with kWhenRatesApplied, finds the rates that match, and applies them here.
//
// Method: each equation takes added_volume_rate[its cell] (m3/s), the right-hand sides are rebuilt in one pass over the
//   connections (ComputeRightHandSideOfRow gives the same bits), and the incompatible_volume_rate of each kSealed blob
//   is the per-group sum of its cells' right-hand sides (one partial per cell block in ascending cell, then
//   math::TreeSum over the blob's partials in ascending block). filled_volume and the classes do not change. The
//   blobs' check is that of the build: |incompatible_volume_rate| above max_volume_error_rate x filled_volume. A
//   blob of another class has a rate of 0.
// Requires: `equations` is the last build on `buffers` (the PressureEquations returned by BuildPressureEquations);
//   `added_volume_rate` is on the processor of the buffers, one per cell place, bound to the equations' grid version
//   and block count; no solve still needs solve_vectors[0] of the buffers: the call uses solve_vectors[0],
//   blob_labels, block_partials, first_partial_of_group and group_totals as scratch, so calling it between a solve
//   and the solve's use of solve vector 0 destroys that vector.
// Fails: kWrongStageOrder   `equations` is not the build the buffers hold: the buffers have been rebuilt since, the
//                           last build failed or `equations` is no build at all. Nothing changes.
//        kWrongGridVersion  `added_volume_rate` is bound to another grid version or block count than the equations
//        kRunOnCallFailed   `added_volume_rate` is not on the processor of the buffers, that processor cannot run, or a
//                           GPU call failed
//        kBadInput          a rate that is not finite; cell_index is the lowest such cell place
//        kNotFinite         a right-hand side or a blob's total that is not finite; cell_index is the lowest cell place
//                           of a kSealed blob whose right-hand side is not finite (over every kSealed blob), or the
//                           blob's first cell (its total)
//        kSealedBlobVolumeMismatch  (kWhenRatesApplied only) a kSealed blob's rate is above its limit; cell_index is
//                           the blob's first cell place, magnitude its rate (m3/s, signed) and limit the limit (m3/s);
//                           the lowest such blob is reported
//        kInternalFault     the arrays the equations point at contradict themselves, which no input causes
//        On every failure but kWrongStageOrder the equations are no longer valid, as after a failed build: the buffers'
//        build number is 0, and every read through `equations` must stop.
std::expected<void, PressureFailure> ApplyAddedVolumeRate(
    const grid::CellValues<double>& added_volume_rate,
    PressureEquations& equations,
    PressureBuffers& buffers
);

// Writes, for each cell place that has an equation, the index into equations.blobs of its blob, and kNoBlob for every
// other cell place. The blob of a cell is the blob whose first_cell_index is the smallest cell place connected to it.
//
// Requires: `blob_of_cell` is on the processor of the equations' arrays, bound to the equations' grid version and block
//   count.
// Fails: kWrongStageOrder   `equations` is not the build its buffers hold (rebuilt since, or after a failed build)
//        kWrongGridVersion  `blob_of_cell` is bound to another grid version or block count than the equations
//        kRunOnCallFailed   `blob_of_cell` is not on the processor of the equations' arrays, that processor cannot run,
//                           or a GPU call failed
//        kInternalFault     an equation names a blob past the list, which no input causes
//        On failure blob_of_cell holds unspecified values. The equations are not changed.
std::expected<void, PressureFailure>
ComputeBlobOfCell(const PressureEquations& equations, grid::CellValues<std::uint32_t>& blob_of_cell);

// Gives the equation index that BuildPressureEquations gives each cell: the count of cells of content kLiquid or kGas
// before it, kNoEquation for every other cell place. Returns the number of equations. Reads only the geometry.
//
// Processors: the geometry and `equation_of_cell` are on one processor. On a GPU the count of each cell block is
//   written at the block's first cell place, one thread adds them up in ascending block (the exclusive sum) and the
//   result goes back to the CPU, then one thread for each block numbers its cells in ascending cell place. It uses no
//   memory but `equation_of_cell` and gives the CPU's values, which are integers.
//
// Requires: `blocks` is the whole of the geometry's arrays (first_block 0, block_count their block count);
//   `equation_of_cell` is bound to the geometry's grid version and block count. The values written for a cell place
//   outside the blocks' cell places are not defined: there is none, the range is the whole grid.
// Fails: kBadInput          a null geometry array, or a range that is not the whole grid
//        kWrongStageOrder   the geometry's step_try is 0, or the mark kept beside its arrays is another try's
//        kWrongGridVersion  the geometry's arrays or `equation_of_cell` are bound to another grid version or block
//                           count than the geometry's
//        kRunOnCallFailed   the geometry and `equation_of_cell` are not on one processor, that processor cannot run,
//                           or a GPU call failed
//        On failure equation_of_cell holds unspecified values.
std::expected<std::uint32_t, PressureFailure> ComputeEquationIndexes(
    const GeometrySnapshot& geometry,
    grid::CellBlockRange blocks,
    grid::CellValues<std::uint32_t>& equation_of_cell
);

}  // namespace fluidity::pressure
