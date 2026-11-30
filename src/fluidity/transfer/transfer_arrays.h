// Builders of the arrays that transfer reads and writes, and their plain-pointer forms.
//
// Purpose: make the per-face and per-cell arrays of one material set once, at the limits of the run, so no stage
//   allocates, and hand the arrays to code that runs on either processor.
//
// Idea: a run reserves one block of memory per processor (RunMemory). Every array here but an empty
//   filled_from_solved is one piece of that block, built with room for max_cell_blocks blocks, with step_try 0. A
//   stage binds the arrays to the grid version it works on, with two exceptions: ingredient_volume is a plain buffer
//   of ingredient_count values per cell place and is never bound; an empty filled_from_solved takes no piece, is on
//   the CPU whatever the run's processor, and a stage never binds it to a GPU grid. Pieces are handed out in the
//   order the members are declared; a piece that was handed out is never given back, even when a later piece of the
//   same builder does not fit, so a failed builder leaves the earlier pieces counted in handed_out_bytes() of the
//   block.
//
// Words:
//   room  the number of cell blocks an array was built for (max_cell_blocks)
// Owns:    BuildSolidsAtFaces, BuildGridFromParticles, FilledFromSolved, BuildGridSnapshot, BuildCellsFromParticles,
//          ToSolidsAtFacesOnProcessor, ToGridSnapshotOnProcessor
// Uses:    CPU-only guard (base/cpu_only.h), RunMemory (base/run_memory.h), RunOn (base/run_on.h), SolidsAtFaces,
//          GridFromParticles, GridSnapshot, CellsFromParticles, SolidsAtFacesOnProcessor, GridSnapshotOnProcessor,
//          TransferFailure (transfer/)
// Implementation uses: grid::BuildFaceValues, grid::BuildCellValues (grid/grid_values.h), ToTransferFailure
//          (transfer/failure_mapping.h)
// Used by: the step, which builds the arrays once per run, and the tests of the stages
// Read:    docs/method-paper/fluidity-method.typ <sec-transfer>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstdint>
#include <expected>

#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/transfer/cells_from_particles.h"
#include "fluidity/transfer/grid_from_particles.h"
#include "fluidity/transfer/grid_snapshot.h"
#include "fluidity/transfer/on_processor_views.h"
#include "fluidity/transfer/solids_at_faces.h"
#include "fluidity/transfer/transfer_error.h"

namespace fluidity::transfer {

// Whether a snapshot keeps the values filled from solved source faces.
enum class FilledFromSolved : std::uint8_t {
  kNotKept,  // A set that no solve writes, or a snapshot before the forces: the array stays empty.
  kKept,  // A set that a solve writes, after pressure only.
};

// Builds the arrays of a SolidsAtFaces with room for `max_cell_blocks` blocks on `run_on`, each as one piece of
// `run_memory`, in the order outside_solid, side, solid_velocity. The arrays are bound to no grid; time is 0 and
// grid_version is {0}.
//
// Requires: run_on == run_memory.run_on() when run_on can run (assert in debug builds).
// Fails: kRunOnCallFailed  CheckCanRunOn(run_on) failed (a GPU asked for on a machine or build without one); nothing is
//                          taken from run_memory
//        kBadInput         max_cell_blocks is 0 or above the grid's limit
//        kOutOfMemory      run_memory could not hold a piece; magnitude = the bytes asked for that piece. Pieces taken
//                          before it stay counted in run_memory.handed_out_bytes().
//        kInternalFault    a state no input produces
//        On failure nothing is returned.
// Read: docs/method-paper/fluidity-method.typ <sec-transfer>
std::expected<SolidsAtFaces, TransferFailure>
BuildSolidsAtFaces(RunOn run_on, std::uint32_t max_cell_blocks, RunMemory& run_memory);

// Builds the arrays of a GridFromParticles, in the order mass, momentum, force, weight_sum, velocity, value_kind,
// sides_reaching. step_try is 0, material_set is {0, 0} and grid_version is {0}. Requires and fails as
// BuildSolidsAtFaces.
std::expected<GridFromParticles, TransferFailure>
BuildGridFromParticles(RunOn run_on, std::uint32_t max_cell_blocks, RunMemory& run_memory);

// Builds the arrays of a GridSnapshot for `time`, in the order velocity, value_kind, is_source, side, outside_solid,
// filled and, with kKept only, filled_from_solved. With kNotKept, filled_from_solved is an empty grid value: room 0,
// on the CPU, a null data(), whatever `run_on` is, and nothing is taken from run_memory for it. step_try is 0.
// Requires and fails as BuildSolidsAtFaces, and also fails kBadInput for time kBeforeForces with kKept (design 3 and
// 5.5: the array exists after pressure only); nothing is taken from run_memory in that case.
std::expected<GridSnapshot, TransferFailure> BuildGridSnapshot(
    RunOn run_on,
    std::uint32_t max_cell_blocks,
    GridTime time,
    FilledFromSolved filled_from_solved,
    RunMemory& run_memory
);

// Builds the arrays of a CellsFromParticles, in the order mass, rest_volume, current_volume, ingredient_volume. The
// last holds max_cell_blocks * 64 * ingredient_count doubles. step_try is 0. Requires and fails as BuildSolidsAtFaces,
// and also fails kBadInput when ingredient_count is 0; nothing is taken from run_memory in that case.
std::expected<CellsFromParticles, TransferFailure> BuildCellsFromParticles(
    RunOn run_on,
    std::uint32_t max_cell_blocks,
    std::uint32_t ingredient_count,
    RunMemory& run_memory
);

// Gives the pointers to the arrays of `solids_at_faces`, valid while it lives and on the processor it was built for.
// Requires: the three arrays are on one processor (assert in debug builds).
SolidsAtFacesOnProcessor ToSolidsAtFacesOnProcessor(const SolidsAtFaces& solids_at_faces);

// Gives the pointers to the arrays of `snapshot`, valid while it lives and on the processor it was built for.
// filled_from_solved is null when the snapshot keeps none; that empty value is not read for its processor.
// Requires: the other arrays are on one processor (assert in debug builds).
GridSnapshotOnProcessor ToGridSnapshotOnProcessor(const GridSnapshot& snapshot);

}  // namespace fluidity::transfer
