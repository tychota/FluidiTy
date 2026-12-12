// The numbering of air pockets from labels and the batched labels, for the pressure module's own code and tests.
//
// Purpose: name the one step of FindAirPockets that turns the labels of the cells into the index of each cell's
//   pocket, so a test can hand it labels that no input produces and read its answer. Name too the labels that the
//   batched layout writes (three sweeps over the solve batches), so a test can run them with their joins left out.
//
// Idea: after the label passes every air cell holds the smallest cell place of its pocket, and a cell in no pocket
//   holds kNoAirPocket. The pockets are numbered in ascending smallest cell place, so a cell whose label is its own
//   place starts the next pocket and every other cell takes the index of the cell its label names. A label that is not
//   the place of a cell that holds itself, or that lies beyond the cell, contradicts the passes that wrote it: it is a
//   fault in FluidiTy, not in the scene.
//   Example: labels {0, 0, kNoAirPocket, 3, 0, 3} give the pocket indexes {0, 0, kNoAirPocket, 1, 0, 1} and 2 pockets.
//
// Owns:    ApplyAirPocketIndexes, BatchLabelJoins, ApplyAirLabelsInBatches
// Uses:    CPU-only guard (base/cpu_only.h), kNoAirPocket, AirPocketInputs, AirPocketArrays (pressure/air_pockets.h),
//          PressureBuffers (pressure/pressure_buffers.h), PressureFailure (pressure/pressure_error.h)
// Used by: pressure/air_pockets_cpu.cc and the tests of FindAirPockets
// Read:    docs/method-paper/fluidity-method.typ <sec-air-pockets>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstdint>
#include <expected>
#include <span>

#include "fluidity/pressure/air_pockets.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_error.h"

namespace fluidity::pressure {

// Writes the pocket index of each cell and returns the number of pockets.
//
// Method: one pass over the cells in ascending place. A cell whose label is kNoAirPocket gets kNoAirPocket. A cell
//   whose label is its own place starts the next pocket, whose index is the number of pockets so far. Any other cell
//   takes the index of the cell its label names, which came earlier in the pass.
// Requires: labels and pocket_of_cell hold one entry per cell place and do not overlap.
// Fails: kBadInput        the two spans differ in size
//        kInternalFault   a label that is neither kNoAirPocket nor a cell place at or below its own cell, or that names
//                         a cell whose label is not its own place; cell_index is the cell. The entries of
//                         pocket_of_cell before it are written.
std::expected<std::uint32_t, PressureFailure>
ApplyAirPocketIndexes(std::span<const std::uint32_t> labels, std::span<std::uint32_t> pocket_of_cell);

// Whether the second sweep of the batched labels joins the labels of the border cells. kSkipped is wrong on purpose:
// a test seam, never used by FindAirPockets.
enum class BatchLabelJoins : std::uint8_t {
  kJoined,
  kSkipped,
};

// Runs steps 1 to 6 of FindAirPockets and then the labels of step 7 in the batched layout, and stops: leaves in the
// buffers' label array, for every cell place of the grid, the label that step 7 gives (the smallest cell place of the
// cell's pocket, kNoAirPocket for a cell in no pocket), or, with BatchLabelJoins::kSkipped, the label that the batch of
// the cell gave it, found inside its loaded piece without the joins. Writes nothing else of the call: no output, no
// pocket. The label array is the buffers' own (pressure_buffers_access.h, PressureArrays::blob_labels).
//
// Method: three sweeps over the batches, each loading every batch once in order (no cancel flag: nothing is
//   cancellable). 1 each batch labels the air cells inside its loaded piece, the smallest whole cell place that a cell
//   reaches through openings between cells of the piece, and writes the labels of its range to the whole label array.
//   2 each batch is loaded again and labels its piece again; for every air cell of a border block it joins the label
//   this batch gave it with the label the cell's own batch gave it (the whole label array holds it since sweep 1), and
//   JoinLabelsAcrossBatches accumulates the joins in the final labels (one label for each cell place). 3 each batch
//   replaces the labels of its range by their final labels. Two cells of one pocket that no piece holds together get
//   one label from the joins: a pocket that crosses a border of two ranges is labelled by the batch that sees both of
//   its cells at the border, and the joins carry its smallest label to every other batch's cells.
// Fails: as FindAirPockets for its steps 1 to 6, kBadInput when the buffers are not in the batched layout (one piece),
//   and for the sweeps the failure of LoadSolveBatch, of a copy, or the first failure of the openings (the failing
//   face piece of the smallest place), as the one-piece passes give it. On failure the label array is unspecified.
std::expected<void, PressureFailure> ApplyAirLabelsInBatches(
    const AirPocketInputs& inputs,
    AirPocketArrays outputs,
    PressureBuffers& buffers,
    BatchLabelJoins joins
);

}  // namespace fluidity::pressure
