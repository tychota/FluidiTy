// The two checks that the CPU half of every transfer stage makes the same way.
//
// Purpose: give the four stages (particles to grid, grid snapshot, grid to particles, cells from particles) one copy
//   of the check that an array belongs to the grid of the call and of the failure a check reports for a bad number,
//   so the stages cannot drift apart.
//
// Idea: a stage reads and writes arrays that were built for one grid version. Before any array is read, each is checked
//   by version and by block count, and a number of the call that no input may hold is reported as kBadInput with the
//   number as its magnitude.
//
// Owns:    BuildBadInput, CheckBoundToGrid
// Uses:    CPU-only guard (base/cpu_only.h), GridFailure (grid/grid_error.h), CheckGridVersion
//          (grid/grid_values.h), StaggeredGrid (grid/staggered_grid.h), ToTransferFailure
//          (transfer/failure_mapping.h), TransferFailure (transfer/transfer_error.h)
// Used by: the four stages' `_cpu.cc` files; private to the module
// Read:    docs/method-paper/fluidity-method.typ <sec-transfer>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <expected>

#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/transfer/failure_mapping.h"
#include "fluidity/transfer/transfer_error.h"

namespace fluidity::transfer {

// A bad-input failure with `magnitude` and no particle or face.
inline TransferFailure BuildBadInput(double magnitude) {
  return {.error = TransferError::kBadInput, .magnitude = magnitude};
}

// Checks that `values` is bound to the grid of the call, by version and by block count. Fails with the mapped grid
// failure when the version is stale, and with kWrongGridVersion when the block count differs from the grid's.
template <typename Values>
std::expected<void, TransferFailure> CheckBoundToGrid(const grid::StaggeredGrid& staggered_grid, const Values& values) {
  const std::expected<void, grid::GridFailure> version_checked =
      grid::CheckGridVersion(staggered_grid, values.grid_version());
  if (!version_checked.has_value()) {
    return std::unexpected(ToTransferFailure(version_checked.error()));
  }
  if (values.block_count() != staggered_grid.counts().cell_blocks) {
    return std::unexpected(TransferFailure{.error = TransferError::kWrongGridVersion});
  }
  return {};
}

}  // namespace fluidity::transfer
