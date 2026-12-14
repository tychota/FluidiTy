// The arrays inside PressureBuffers, for the code of the pressure module only.
//
// Purpose: let the stages of the pressure module read and write the arrays of PressureBuffers without making them part
//   of its public face.
//
// Idea: PressureBuffers (pressure/pressure_buffers.h) owns a PressureArrays and shows only its processor and size.
//   The stages and the tests of the module include this file, call ToPressureArrays and use the arrays by name.
//   The members follow the entries of the memory estimate in order, one member per entry; an entry with several
//   copies is a vector of buffers, one per copy.
//
// Words:
//   mark  a number kept beside the arrays that tells a reader whether they were written: 0 means not written
// Owns:    PressureArrays, ToPressureArrays, FindLoadedPressureArrays, FindMutableSolveBatches,
//          CheckBatchesAreCutForGrid, BuildPressureBuffersFromEstimate
// Uses:    CPU-only guard (base/cpu_only.h), Buffer (base/buffer.h), SumBuffers (base/ordered_sums.h), OrderBuffers
//          (base/stable_order.h), CellValues, FaceValues (grid/grid_values.h), the array types of
//          pressure/geometry_types.h, pressure/pressure_equation_types.h, pressure/pressure_equations_steps.h,
//          pressure/surface_tension.h, pressure/viscosity_geometry.h and pressure/free_solid_guide_math.h
// Used by: the stages of the pressure module and their tests; private to the module
// Read:    docs/method-paper/fluidity-method.typ <sec-memory-estimate>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/memory_count.h"
#include "fluidity/base/ordered_sums.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/stable_order.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/pressure/air_pockets_steps.h"
#include "fluidity/pressure/cell_equation_math.h"
#include "fluidity/pressure/free_solid_guide_math.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations_steps.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_ladder.h"
#include "fluidity/pressure/pressure_ladder_steps.h"
#include "fluidity/pressure/pressure_solve_steps.h"
#include "fluidity/pressure/smoothed_distance_math.h"
#include "fluidity/pressure/solve_batches.h"
#include "fluidity/pressure/solve_pieces_steps.h"
#include "fluidity/pressure/surface_tension.h"
#include "fluidity/pressure/viscosity_geometry.h"

namespace fluidity::pressure {

// The push sums of one free solid have their type, FreeSolidPushSum (pressure_equations_steps.h), and their bytes are
// stated once more for the estimate.
inline constexpr std::uint32_t kFreeSolidSumBytes = 48;
static_assert(sizeof(FreeSolidPushSum) == kFreeSolidSumBytes, "the estimate and the type of the push sums agree");

// Copies of the solve vectors: seven buffers of one double per cell place. They are p, the error, z, d, q, the
// products and volume_error, one buffer each.
inline constexpr std::uint32_t kSolveVectorCount = 7;

// Every array of the memory estimate, in the estimate's order. Sizes are those of the estimate at the limits the
// buffers were built for (BufferSizes), counted per cell place, face place, corner place or as the entry states.
// Each array comes zeroed. A vector holds one buffer per copy of its entry.
struct PressureArrays {
  // Entry group 1: the distance fields at the corners, then one-material copies (max_boundary_materials of each).
  Buffer<double> corner_distance_to_liquid;  // m, one per corner place.
  Buffer<double> corner_distance_to_solid;  // m, one per corner place.
  std::vector<Buffer<double>> one_material_corner_distances;  // m, one per corner place in each copy.
  std::vector<Buffer<double>> one_material_centre_distances;  // m, one per cell place in each copy.
  // One per cell place in each copy: the curvature records of the call for the counted material of that rank, kept
  // apart from curvature_point_distances (the all-liquids records) and from every other material's, so that no later
  // call of ComputeDistanceToSurface writes them.
  std::vector<Buffer<DistancesAtCurvaturePoints>> one_material_curvature_point_distances;
  // One per cell place in each copy: the cell liquid moments of the read particles of the counted material of that
  // rank, which the curvature records of that material read (the all-liquids moments are cell_liquid_moments).
  std::vector<Buffer<CellLiquidMoments>> one_material_cell_liquid_moments;

  // Entry group 2: the clipped geometry and the curvature cell lists.
  // One per cell place. Grid values, so a GeometrySnapshot can point at them; FindLiquidSurface binds them to the grid.
  grid::CellValues<CellGeometry> cell_geometry;
  Buffer<double> centre_distance;  // m, one per cell place.
  Buffer<DistancesAtCurvaturePoints> curvature_point_distances;  // One per cell place.
  Buffer<CellLiquidMoments> cell_liquid_moments;  // One per cell place: the liquid of all read particles.
  // The curvature cells of the distance to the surface (distance_to_surface_steps.h): the destination of each cell
  // place, the cell places listed by destination, and the start of each destination group.
  Buffer<std::uint32_t> curvature_cell_destinations;  // One per cell place.
  Buffer<std::uint32_t> curvature_cell_order;  // One per cell place.
  Buffer<std::uint32_t> curvature_group_starts;  // kCurvatureDestinationCount + 1.
  grid::FaceValues<FacePieceGeometry> face_piece_geometry;  // One per face place, bound as cell_geometry is.

  // Entry group 3: only with has_viscous_ingredient, else empty.
  // One per cell place and one per face place, grid values bound as cell_geometry is, so a snapshot can point at them.
  grid::CellValues<CellEighthGeometry> cell_eighths;
  grid::FaceValues<FacePieceCentre> face_piece_centres;

  // Entry group 4: the equations and their connections.
  Buffer<MaterialBoundary> material_boundaries;  // One per face place at most.
  // The crossed pieces of the GPU half of FindMaterialBoundaries (material_boundary_steps.h): the destination of each
  // face place of the range, the face places of the range listed by destination, and the start of each destination
  // group.
  Buffer<std::uint32_t> crossed_piece_destinations;  // One per face place.
  Buffer<std::uint32_t> crossed_piece_order;  // One per face place.
  Buffer<std::uint32_t> crossed_group_starts;  // kCrossedPieceDestinationCount + 1.
  Buffer<CellEquation> cell_equations;  // One per cell place at most.
  Buffer<std::uint32_t> equation_of_cell;  // One per cell place.
  Buffer<std::uint32_t> first_equation_of_block;  // One per cell block.
  Buffer<CellConnection> connections;  // One per face place at most.
  Buffer<std::uint32_t> connection_offsets;  // max_cells + 1.
  // Two per connection, 8 bytes each. The type of the pair comes with the equations task. The ladder's build and the
  // build of the equations use it as scratch; the solve in batches (pressure/pressure_solve_cpu.cc) keeps the candidate
  // velocity after pressure of its check in it, one double (as its 8 bytes) for each face place, once the ladder is
  // built.
  Buffer<std::uint64_t> connection_pairs;
  // The GPU half of BuildPressureEquations (pressure_equations_gpu.h): the flag of each face place that is a
  // connection, and, for the blobs' sums, the blob of each equation as the destination of the grouping and the
  // equations listed by blob.
  Buffer<std::uint32_t> connection_flags;  // One per face place.
  Buffer<std::uint32_t> equation_blob_destinations;  // One per cell place.
  Buffer<std::uint32_t> equation_blob_order;  // One per cell place.

  // Entry group 5: the ladder, rungs 1 and up, all rungs together (pressure/pressure_ladder.h, which says where each
  // rung starts: BuiltLadder::rungs).
  Buffer<double> ladder_own_weights;  // m3/(Pa s), 2 * max_cells: of each coarse cell, its squeeze and air-end weight.
  Buffer<double> ladder_connection_weights;  // m3/(Pa s), 2 * max_face_pieces: of each coarse connection.
  // 2 * max_face_pieces: the two coarse cells of each connection, packed by ToConnectionKey.
  Buffer<std::uint64_t> ladder_connection_ends;
  Buffer<std::uint32_t> ladder_member_lists;  // 2 * max_cells.
  Buffer<std::uint32_t> ladder_coarse_cell_of_cell;  // 2 * max_cells.
  Buffer<LadderBlobEnd> ladder_blob_ends;  // One per cell place at most: one per blob.
  Buffer<std::uint32_t> ladder_terminal_cells;  // One per cell place at most: the cells of the blobs' terminal rungs.
  // Pa and m3/s: the vectors of one pass down and up the ladder (ApplyPressureLadder), max_cells + the cells of rungs 1
  // and up: rung 0 by equation first, then each rung from rung 1 on at its first_cell after the equations.
  Buffer<double> ladder_corrections;
  Buffer<double> ladder_errors;
  // The GPU half of the ladder (pressure/pressure_ladder_gpu.h), in the estimate and in the buffers only when they are
  // on the GPU; on the CPU these arrays are empty. The connections of each rung of which each cell is the high end,
  // grouped by cell: the places of the connections inside the rung, at the rung's first_connection, so
  // ladder_connection_items in all. The start of each cell's group, cell_count + 1 entries for each rung from rung 1
  // on, the rungs side by side (ToHighEndStartOffset): ladder_own_weights.size() + kMaxLadderRungs entries. A scratch
  // for the flags and the prefix sums that the compactions of a rung need: ComputeOrderItemCount + 1 entries (in
  // one piece the larger of the face places and max_blocking_material_faces; in the batched layout the largest of
  // max_loaded_blocks * 240, max_cells and max_blocking_material_faces). The table of the rungs that the launches read
  // (kMaxLadderRungs entries) and the state of the ladder's launches (one entry), which every build and every pass
  // reuses, so that nothing allocates in an iteration.
  Buffer<std::uint32_t> ladder_high_end_lists;
  Buffer<std::uint32_t> ladder_high_end_starts;
  Buffer<std::uint32_t> ladder_scan;
  Buffer<LadderRung> ladder_rung_table;
  Buffer<LadderLaunchState> ladder_launch_state;

  // Entry group 6: the solve, the blobs, the sums, the air pockets and the free solids.
  Buffer<double>
      direct_solve_factors;  // max_direct_solve_values, or 32 * max_cells (4 * max_cells in the batched layout).
  std::vector<Buffer<double>> solve_vectors;  // kSolveVectorCount copies, one double per cell place.
  Buffer<std::uint32_t> blob_labels;  // One per cell place: the label working buffer, streamed in the batched layout.
  Buffer<PressureBlob> blobs;  // One per cell place at most.
  Buffer<double> block_partials;  // One per cell place: the grid-wide partials and the per-group partials.
  Buffer<std::uint32_t> first_partial_of_group;  // max_cells + 1.
  Buffer<double> group_totals;  // One per cell place.
  Buffer<std::uint64_t> air_pocket_keys;  // One per cell place.
  Buffer<std::uint64_t> air_pocket_order;  // One per cell place.
  // The pockets of FindAirPockets (air_pockets_steps.h), this step's and last step's, one record each: max_air_pockets.
  Buffer<AirPocketFields> air_pocket_fields;
  Buffer<AirPocketFields> air_pocket_old_fields;
  Buffer<GuidedInverseMass> guided_inverse_masses;  // max_free_solids.
  Buffer<FreeSolidPushSum> free_solid_push_sums;  // max_free_solids.
  Buffer<ProgressRecord> progress_record;  // One: the record of the solve loop (pressure/pressure_solve_steps.h).
  // The blocking-material faces and the sealed gas blobs, in the estimate only when
  // BufferSizes::max_blocking_material_faces or max_sealed_gas_blobs is not 0 (empty otherwise). Faces: the input
  // faces; the coefficients of each (dt A / m and dt A^2 / m); the per-equation material lists, for each end (low
  // end first, copy 0 and 1) the equation index and the flow imbalance the face adds to that end before the pressure,
  // in m3/s; the ladder pairs, the two ends of each pair (copy 0 and 1) and its weight in m3/(Pa s). The velocity
  // after the pressure is the step's SolvedArrays span, not a buffer here.
  Buffer<BlockingMaterialFace> blocking_material_faces;
  Buffer<ConnectionCoefficients> blocking_material_face_coefficients;
  std::vector<Buffer<std::uint32_t>> blocking_material_list_end_equations;
  std::vector<Buffer<double>> blocking_material_list_end_flows;
  std::vector<Buffer<std::uint32_t>> blocking_material_ladder_pair_ends;
  Buffer<double> blocking_material_ladder_pair_weights;
  // GPU only: max_blocking_material_faces doubles, the scratch of ComputeBlockingMaterialVelocities (m/s).
  Buffer<double> blocking_material_velocity_scratch;
  // Sealed gas blobs: the input blobs; D, the divisor of the elimination, in m3/(Pa s); r, the right side of its
  // equation, in m3/s; its blob sum, the sum of connection weight times pressure, in m3/s; and the blob of each face
  // place (one index per face place). The sealed gas pressure is the step's SolvedArrays span, not a buffer here.
  Buffer<SealedGasBlob> sealed_gas_blobs;
  Buffer<double> sealed_gas_divisors;
  Buffer<double> sealed_gas_right_sides;
  Buffer<double> sealed_gas_blob_sums;
  Buffer<std::uint32_t> blob_of_connection;
  // The scalars of the solve loop and the state of the solve pieces' launches, one record each, in the estimate and in
  // the buffers only when they are on the GPU; on the CPU these arrays are empty. Every solve and every piece reuses
  // them, so that nothing allocates in an iteration.
  Buffer<SolveScalars> solve_scalars;
  Buffer<SolveLaunchState> solve_launch_state;
  // The free solids' arrays of the GPU half of the solve and of the check, in the estimate and in the buffers only when
  // they are on the GPU. The build of the equations fills them once from the sorted pushes (free_solids says where each
  // array ends), so no solve and no check allocates or copies the pushes. The pushes of the build
  // (max_free_solid_pushes at most), for each equation the indexes of its pushes in ascending push index (the start of
  // each equation's run, max_cells + 1, and the indexes), the groups of the push sums (the first push of each group,
  // one more entry than groups; one group is the run of one solid's pushes in one cell block), the first group of each
  // solid (one more entry than solids), the partial of each group and entry of a push, and the velocity change of each
  // solid.
  Buffer<FreeSolidPush> free_solid_pushes;
  Buffer<std::uint32_t> free_solid_push_starts;
  Buffer<std::uint32_t> free_solid_push_order;
  Buffer<std::uint32_t> free_solid_group_first_push;
  Buffer<std::uint32_t> free_solid_first_group;
  Buffer<double> free_solid_group_partials;
  Buffer<FreeSolidPushSum> free_solid_velocity_changes;
  // The copy of EquationInputs::free_solid_motion_before_pressure that each build writes (6 doubles for each solid,
  // m/s and rad/s, max_free_solids x 6 at most).
  Buffer<double> free_solid_motion_before_pressure;
  // The record of the check's free solid term (ApplyFreeSolidOutflowRates), apart from progress_record: the check runs
  // inside a solve and must not touch the loop's record.
  Buffer<ProgressRecord> free_solid_term_record;

  // Entry group 7: the working buffers of base, for max_cells / 64 values and max_face_pieces items.
  std::optional<SumBuffers> sum_buffers;
  std::optional<OrderBuffers> order_buffers;

  // Entry group 8: only in the batched layout (BufferSizes::max_loaded_blocks above 0), else empty. Both are in CPU
  // memory, as the whole label array is. The labels of the cells that the batches give join in these two arrays:
  // final_labels is the union-find of JoinLabelsAcrossBatches over the whole grid's cell places, one label per cell
  // place, and label_joins holds the joins of one loaded batch's border cells, at most one for each loaded cell place.
  Buffer<std::uint32_t> final_labels;
  Buffer<LabelJoin> label_joins;

  // The free solids' arrays as the last finished build of the equations filled them (GPU only: empty on the CPU), and
  // the limit of pushes the buffers were built for (BufferSizes::max_free_solid_pushes, on either processor).
  FreeSolidArrays free_solids;
  std::uint32_t max_free_solid_pushes = 0;

  // The validity marks, 0 until a stage writes them. A GeometrySnapshot points at geometry_step_try.
  std::uint64_t geometry_step_try = 0;  // The step_try of the call that wrote the geometry arrays.
  std::uint64_t equations_build_number = 0;  // The build that wrote the equations (not the ladder: see built_ladder).
  // What the pass-1 calls know about their own output and the arrays do not say, kept for WriteSnapshotRange
  // (pressure/pressure_buffers.h). Each is written by the call that writes the array it describes, on success, and
  // read only by a range copy.
  // The curvature records the last call that wrote them left at the start of their buffer: [0] for the all-liquids
  // buffer (curvature_point_distances), [1 + rank] for the one-material buffer of that rank. Sized
  // 1 + one_material_curvature_point_distances.size() when the buffers are built. Records beyond the count are not
  // meaningful.
  std::vector<std::uint32_t> curvature_record_counts;
  // The snapshot's largest values of the last FindLiquidSurface call that succeeded: the liquid-to-air pieces whose
  // liquid_share it raised to 0.05, and the smallest surface tension step limit, s (+infinity without surface tension).
  std::uint32_t lengthened_distance_count = 0;
  double surface_tension_step_limit = std::numeric_limits<double>::infinity();
  // The record of the equation arrays that PressureEquations::arrays points at, and the count of builds started, which
  // keeps a build number from being given twice.
  EquationArrays equation_arrays;
  // What BuildPressureLadder left of the ladder beside its arrays: the rungs, the counts and the equations it was built
  // for.
  BuiltLadder built_ladder;
};

// The arrays of `buffers`. The reference is valid as long as `buffers` lives.
inline PressureArrays& ToPressureArrays(PressureBuffers& buffers) {
  return *buffers.arrays_;
}
inline const PressureArrays& ToPressureArrays(const PressureBuffers& buffers) {
  return *buffers.arrays_;
}

// The private form of BuildPressureBuffers: walks `estimate` instead of BuildPressureMemoryEstimate(sizes, run_on),
// so a test can hand it an estimate that disagrees with the builder. It does not check `sizes` or CheckCanRunOn: the
// public form does both first.
//
// Method: takes the next entry, checks its name and bytes_each against the array it builds (kInternalFault when
// they differ), builds the entry's copies from the block its `where` names with the item count the entry states, and
// ends by checking that every entry was used and that the bytes each block handed out equal
// ComputeRunMemoryBytes(estimate, counts of sizes, where) (kInternalFault otherwise). When `run_memory` and
// `cpu_run_memory` are one object, its bytes equal the two sums added.
// Fails: kOutOfMemory, kRunOnCallFailed as BuildPressureBuffers; kInternalFault as above.
std::expected<std::unique_ptr<PressureBuffers>, PressureFailure> BuildPressureBuffersFromEstimate(
    const BufferSizes& sizes,
    RunOn run_on,
    RunMemory& run_memory,
    RunMemory& cpu_run_memory,
    std::span<const MemoryEstimateEntry> estimate
);

// The loaded piece of the batched layout: a PressureArrays whose streamed members (the entries that
// BuildPressureMemoryEstimate lists a second time, at max_loaded_blocks blocks, with MemoryWhere::kRunOn) are built
// for the loaded blocks, every other member empty. Null in one piece. Valid as long as `buffers` lives.
// NOLINTBEGIN(misc-const-correctness)
// clang-tidy: unique_ptr::get is const, but the pointer handed out lets the caller write, so the argument stays
// mutable.
inline PressureArrays* FindLoadedPressureArrays(PressureBuffers& buffers) {
  return buffers.loaded_arrays_.get();
}

// The same loaded piece, read only.
inline const PressureArrays* FindLoadedPressureArrays(const PressureBuffers& buffers) {
  return buffers.loaded_arrays_.get();
}

// The SolveBatches of `buffers`, for the code that loads batches and counts copies; null in one piece.
inline SolveBatches* FindMutableSolveBatches(PressureBuffers& buffers) {
  return buffers.batches_.get();
}
// NOLINTEND(misc-const-correctness)

// What a call that runs batch by batch checks before its first write: the buffers' batches were cut for `grid`, the
// loaded piece (its labels and its first solve vector, the two cell arrays that a sweep streams) and the arrays of the
// batched labels have room for it, and the run is on the CPU.
//
// Returns success at once for buffers in one piece (no SolveBatches), so a caller checks it for every call. The batched
// passes run on the CPU only: in the batched layout on a GPU run: kRunOnCallFailed; the GPU form streams and comes in a
// later module.
// Fails: kRunOnCallFailed   the buffers are batched and on the GPU
//        kWrongStageOrder   the batches were never cut (ApplySolveBatches not called, or its last call failed)
//        kWrongGridVersion  the batches were cut for another version of the grid; magnitude the grid's block count
//        kBadInput          the loaded piece or a label array is too small for the grid; magnitude the cell places
inline std::expected<void, PressureFailure>
CheckBatchesAreCutForGrid(const grid::StaggeredGrid& grid, const PressureBuffers& buffers) {
  const SolveBatches* batches = FindSolveBatches(buffers);
  if (batches == nullptr) {
    return {};
  }
  if (buffers.run_on() != RunOn::kCpu) {
    return std::unexpected(PressureFailure{.error = PressureError::kRunOnCallFailed});
  }
  if (batches->bound_grid_version().value == 0) {
    return std::unexpected(PressureFailure{.error = PressureError::kWrongStageOrder});
  }
  const std::uint32_t block_count = grid.counts().cell_blocks;
  if (batches->bound_grid_version().value != grid.version().value) {
    return std::unexpected(
        PressureFailure{.error = PressureError::kWrongGridVersion, .magnitude = static_cast<double>(block_count)}
    );
  }
  const PressureArrays& arrays = ToPressureArrays(buffers);
  const std::size_t cell_place_count = std::size_t{block_count} * static_cast<std::size_t>(grid::kCellPlacesPerBlock);
  const std::size_t loaded_cell_place_count =
      std::size_t{batches->max_loaded_blocks()} * static_cast<std::size_t>(grid::kCellPlacesPerBlock);
  const PressureArrays* loaded = FindLoadedPressureArrays(buffers);
  const bool does_loaded_piece_hold_the_cell_arrays = loaded != nullptr
      && loaded->blob_labels.size() >= loaded_cell_place_count && !loaded->solve_vectors.empty()
      && loaded->solve_vectors[0].size() >= loaded_cell_place_count;
  const bool do_arrays_hold_the_labels = does_loaded_piece_hold_the_cell_arrays
      && arrays.final_labels.size() >= cell_place_count && arrays.label_joins.size() >= loaded_cell_place_count;
  if (!do_arrays_hold_the_labels) {
    return std::unexpected(
        PressureFailure{.error = PressureError::kBadInput, .magnitude = static_cast<double>(cell_place_count)}
    );
  }
  return {};
}

}  // namespace fluidity::pressure
