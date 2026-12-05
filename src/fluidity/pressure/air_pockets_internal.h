// The numbering of air pockets from labels, for the pressure module's own code and tests.
//
// Purpose: name the one step of FindAirPockets that turns the labels of the cells into the index of each cell's
//   pocket, so a test can hand it labels that no input produces and read its answer.
//
// Idea: after the label passes every air cell holds the smallest cell place of its pocket, and a cell in no pocket
// holds
//   kNoAirPocket. The pockets are numbered in ascending smallest cell place, so a cell whose label is its own place
//   starts the next pocket and every other cell takes the index of the cell its label names. A label that is not the
//   place of a cell that holds itself, or that lies beyond the cell, contradicts the passes that wrote it: it is a
//   fault in FluidiTy, not in the scene. Example: labels {0, 0, kNoAirPocket, 3, 0, 3} give the pocket indexes {0, 0,
//   kNoAirPocket, 1, 0, 1} and 2 pockets.
//
// Owns:    ApplyAirPocketIndexes
// Uses:    CPU-only guard (base/cpu_only.h), kNoAirPocket (pressure/air_pockets.h), PressureFailure
//          (pressure/pressure_error.h)
// Used by: pressure/air_pockets_cpu.cc and the tests of FindAirPockets
// Read:    docs/method-paper/fluidity-method.typ <sec-air-pockets>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstdint>
#include <expected>
#include <span>

#include "fluidity/pressure/air_pockets.h"
#include "fluidity/pressure/pressure_error.h"

namespace fluidity::pressure {

// Writes the pocket index of each cell and returns the number of pockets.
//
// Method: one pass over the cells in ascending place. A cell whose label is kNoAirPocket gets kNoAirPocket. A cell
// whose
//   label is its own place starts the next pocket, whose index is the number of pockets so far. Any other cell takes
//   the index of the cell its label names, which came earlier in the pass.
// Requires: labels and pocket_of_cell hold one entry per cell place and do not overlap.
// Fails: kBadInput        the two spans differ in size
//        kInternalFault   a label that is neither kNoAirPocket nor a cell place at or below its own cell, or that names
//        a
//                         cell whose label is not its own place; cell_index is the cell. The entries of pocket_of_cell
//                         before it are written.
std::expected<std::uint32_t, PressureFailure>
ApplyAirPocketIndexes(std::span<const std::uint32_t> labels, std::span<std::uint32_t> pocket_of_cell);

}  // namespace fluidity::pressure
