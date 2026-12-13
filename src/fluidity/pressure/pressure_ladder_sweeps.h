// The pass of the pressure ladder in the sweeps of a solve in batches, for the pressure module's own code.
//
// Purpose: let the solve in batches (pressure/pressure_solve_cpu.cc) run the stages of the ladder's pass that visit the
//   equations and connections of rung 0 inside its own sweeps, so that one iteration takes 3 sweeps (4 with a sealed
//   blob) and not one sweep for each stage of the ladder and one more for each stage of the solve.
//
// Idea: ApplyPressureLadderToArrays in the batched layout (pressure/pressure_ladder.h) loads every batch 4 times for
// one
//   pass. The solve needs only two of those loads for the pass, the weighted Jacobi pass down and up at rung 0, and it
//   adds its own work to each load. So the pass is cut into the steps below. Each step that visits a batch is called by
//   the solve while the batch is loaded, and the steps on the whole rungs, the shares and the means of the sealed blobs
//   run on the processor between two sweeps. The bytes of the pass are those of ApplyPressureLadderToArrays: the steps
//   are the bodies of its sweeps.
//   Example: a solve loads the batches once for sweep B, calls ApplyLadderDownOfBatch for each, runs
//   ApplyLadderCoarseRungs, loads the batches once for sweep C and calls ApplyLadderUpOfBatch for each.
//
// Words:
//   pass          one pass down and up the ladder of the equations' build: reads the error, gives the correction z
//   batch items   the blocks of a batch's range, the equations of those blocks and the connections stored in them
// Owns:    BatchItems, LadderPass, BuildLadderPassInSweeps, FindBatchItemsOfRange, ApplyLadderDiagonalsOfBatch,
//          ApplyLadderSharesOfSealedBlobs, ApplyLadderZeroCoarseErrors, ApplyLadderDownOfBatch,
//          ApplyLadderCoarseRungs, ApplyLadderUpOfBatch, ApplyLadderMeansOfSealedBlobs,
//          ComputeLadderCorrectionOfEquation
// Uses:    CPU-only guard (base/cpu_only.h), CellBlockIndex, CellBlockRange (grid/grid_ids.h), PressureEquations
//          (pressure/pressure_equations.h), PressureBuffers (pressure/pressure_buffers.h), PressureFailure
//          (pressure/pressure_error.h)
// Implementation uses: the stages of pressure/pressure_ladder_cpu.cc
// Used by: pressure/pressure_solve_cpu.cc
// Read:    docs/method-paper/fluidity-method.typ <sec-pressure-solve>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstdint>
#include <expected>
#include <span>

#include "fluidity/grid/grid_ids.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_error.h"

namespace fluidity::pressure {

// The items that the range of one batch stores: its blocks, the equations of its blocks (ascending, contiguous: the
// equations are numbered by block) and the connections whose face place lies in its blocks.
struct BatchItems {
  std::uint32_t first_block = 0;
  std::uint32_t end_block = 0;
  std::uint32_t first_equation = 0;
  std::uint32_t end_equation = 0;
  std::uint32_t first_connection = 0;
  std::uint32_t end_connection = 0;
};

// Everything one pass reads and writes, so the stages take one argument. The vectors of a rung are the cells of the
// rung in one array: rung 0 (by equation) first, then each rung above after the equations, at its first_cell.
struct LadderPass {
  const PressureEquations* equations = nullptr;
  PressureArrays* arrays = nullptr;
  const double* connection_scale = nullptr;  // By face place, or null for 1.
  std::uint32_t equation_count = 0;
  std::uint32_t rung_count = 0;
  std::uint32_t blob_count = 0;
  double* corrections = nullptr;  // Pa, the vectors of the rungs (ladder_corrections).
  double* errors = nullptr;  // m3/s, the vectors of the rungs (ladder_errors).
  double* diagonals = nullptr;  // m3/(Pa s), of the cells of one rung (block_partials).
  double* equations_of_corrections = nullptr;  // m3/s, of the cells of one rung (group_totals).
  const std::uint32_t* equation_counts_of_blobs = nullptr;  // By blob: its equations on rung 0.
};

// Starts a pass over the ladder `buffers` hold for `equations`: counts the equations of each blob (into the buffers'
// equation_blob_destinations) and points the pass at the vectors of the ladder. The diagonals of rung 0 are kept, as
// the bits of doubles, in air_pocket_keys from ApplyLadderDiagonalsOfBatch on: a solve in batches must not use that
// array for anything else while it passes through the ladder. Fails: as ApplyPressureLadderToArrays, without the
// failures of its volume error: kWrongStageOrder (equations not the
//   current build, ladder not built for them, or the batches never cut), kWrongGridVersion (batches cut for another
//   version), kRunOnCallFailed (not on the CPU, or buffers in one piece), kBadInput (a scratch array too short),
//   kOutOfMemory (the ladder vectors too small).
std::expected<LadderPass, PressureFailure>
BuildLadderPassInSweeps(const PressureEquations& equations, PressureBuffers& buffers);

// The items of the batch whose range is `range`.
BatchItems FindBatchItemsOfRange(const LadderPass& pass, grid::CellBlockRange range);

// Sweep step: writes the diagonal of rung 0 (m3/(Pa s)) of each equation of the batch, in air_pocket_keys. The
// diagonals do not depend on the error, so a solve calls this once, in the sweep of its start. `loaded_blocks` are the
// blocks of the loaded piece, ascending.
void ApplyLadderDiagonalsOfBatch(
    const LadderPass& pass,
    const BatchItems& items,
    std::span<const grid::CellBlockIndex> loaded_blocks
);

// Processor step, before the sweep of ApplyLadderDownOfBatch: the share of each kSealed blob's total of `volume_error`
// (m3/s, by cell place) per volume, kept in group_totals, as one partial for each (blob, cell block) pair and one tree
// sum (design step 20), so it does not depend on the cut. Does nothing else.
// Fails: kNotFinite  a share that is not finite (cell_index the first cell of the blob)
std::expected<void, PressureFailure> ApplyLadderSharesOfSealedBlobs(const LadderPass& pass, const double* volume_error);

// Processor step, before the sweep of ApplyLadderDownOfBatch: sets the error of every coarse cell of rung 1 to 0, which
// the batches add the remaining errors of their equations to.
void ApplyLadderZeroCoarseErrors(const LadderPass& pass);

// Sweep step: the weighted Jacobi pass down at rung 0 for the equations of the batch: writes their error and correction
// down, and adds the remaining error of each to the error of its coarse cell on rung 1. `volume_error` (m3/s, by cell
// place) must hold the error of every equation of the loaded piece, not only of the batch: the batch computes the
// correction down of the equations around it again from their errors. Requires: ApplyLadderDiagonalsOfBatch ran for
// every batch, ApplyLadderZeroCoarseErrors ran, and, with kSealed blobs, ApplyLadderSharesOfSealedBlobs ran for this
// `volume_error`.
void ApplyLadderDownOfBatch(
    const LadderPass& pass,
    const double* volume_error,
    const BatchItems& items,
    std::span<const grid::CellBlockIndex> loaded_blocks
);

// Processor step, after the sweep of ApplyLadderDownOfBatch: rungs 1 and up, the weighted Jacobi passes down, the
// direct solves and the passes up, all on the whole rungs. Does nothing for equations of no cell. Fails: as
// BuildPressureLadder's direct solves: kNotFinite, kEquationsNotPositive
std::expected<void, PressureFailure> ApplyLadderCoarseRungs(const LadderPass& pass);

// Sweep step: the weighted Jacobi pass up at rung 0 for the equations of the batch: spreads the corrections of the
// coarse cells, makes the pass up and leaves the correction before the mean of the sealed blobs is removed (z_raw, Pa)
// in the errors of the pass. Fails: kNotFinite at the first equation of the batch whose correction is not finite
// (cell_index its cell, magnitude the value)
std::expected<void, PressureFailure> ApplyLadderUpOfBatch(
    const LadderPass& pass,
    const BatchItems& items,
    std::span<const grid::CellBlockIndex> loaded_blocks
);

// Processor step, after the last sweep of ApplyLadderUpOfBatch: the volume-weighted mean of z_raw over each kSealed
// blob, kept in group_totals, as one partial for each (blob, cell block) pair and one tree sum.
// Fails: kNotFinite  a mean that is not finite (cell_index the first cell of the blob)
std::expected<void, PressureFailure> ApplyLadderMeansOfSealedBlobs(const LadderPass& pass);

// The correction z of equation `equation_index` (Pa): z_raw less the mean of its blob when the blob is kSealed.
// Requires: ApplyLadderMeansOfSealedBlobs ran and group_totals is unchanged.
double ComputeLadderCorrectionOfEquation(const LadderPass& pass, std::uint32_t equation_index);

}  // namespace fluidity::pressure
