// The per-blob partial layout of the CPU sums over the equations, private to pressure/.
//
// Purpose: give the CPU half of the equations build (pressure/pressure_equations_cpu.cc) and of the solve pieces
//   (pressure/solve_pieces_cpu.cc) one function that adds a value for each equation into the total of its blob, in the
//   fixed order of design step 20, so the two cannot drift apart.
//
// Idea: a blob's total is never one running sum over its cells: that order would depend on how the grid is cut into
//   cell blocks. Each (blob, cell block) pair has one partial, which adds the pair's equations in ascending cell place,
//   and math::TreeSum adds a blob's partials in ascending cell block (ComputeGroupTotals). The GPU half builds the same
//   partials from the equations listed by blob, one partial for each run of one blob in one cell block, so every total
//   is the same bits on both processors.
//   Example: a blob of equations in cell places 10, 11 (cell block 0) and 70 (cell block 1) has the partials
//   v10 + v11 and v70; its total is their tree sum.
//
// Words:
//   run partial      the sum of the values of one blob's equations in one cell block
// Owns:    ApplyGroupTotalsOfBlobs
// Uses:    CPU-only guard (base/cpu_only.h), PressureArrays (pressure/pressure_buffers_access.h), CellEquation,
//          kNoEquation (pressure/pressure_equation_types.h), ComputeGroupTotals (pressure/block_sums.h),
//          PressureFailure (pressure/pressure_error.h), kCellPlacesPerBlock (grid/grid_values.h)
// Used by: pressure/pressure_equations_cpu.cc, pressure/solve_pieces_cpu.cc
// Read:    docs/method-paper/fluidity-method.typ <sec-fixed-order-sums>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstdint>
#include <expected>

#include "fluidity/grid/grid_values.h"
#include "fluidity/pressure/block_sums.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_error.h"

namespace fluidity::pressure {

// Leaves in group_totals[blob] the total over the blob's equations of `weighted_value(equation_index)`, for every blob
// below blob_count, and fills the layout of the partials in block_partials.
//
// Method: the value of each equation is added to the partial of its (blob, cell block) pair. The equations run in
// ascending cell place, so each pair meets its cells in ascending place and the pairs of a blob meet in ascending
// block. A blob's partials sit side by side in block_partials, and first_partial_of_group[blob] says where they start.
// blob_labels[blob] holds the last block seen for the blob while the layout is built (the labels are no longer needed),
// and first_partial_of_group the counts, then the next free entry of block_partials for each blob. The total of each
// blob is math::TreeSum over its partials.
// Units: those of `weighted_value`.
// Requires: the arrays are CPU buffers, bound to equation_count equations whose blob_index is below blob_count, and
//   long enough for the blobs and the block partials: the call writes blob_labels, first_partial_of_group and
//   block_partials before ComputeGroupTotals checks any size, so a short array is not reported.
// Fails: kBadInput  group_totals, or another array that ComputeGroupTotals reads, is too short (see Requires)
// clang-tidy: the number of equations and the number of blobs are two counts, in that order.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
template <typename WeightedValue>
std::expected<void, PressureFailure> ApplyGroupTotalsOfBlobs(
    PressureArrays& arrays,
    std::uint32_t equation_count,
    std::uint32_t blob_count,
    WeightedValue weighted_value
) {
  const auto cells_per_block = static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  const CellEquation* cell_equations = arrays.cell_equations.data();
  std::uint32_t* last_block = arrays.blob_labels.data();
  std::uint32_t* first_partial = arrays.first_partial_of_group.data();
  double* partials = arrays.block_partials.data();
  for (std::uint32_t blob = 0; blob < blob_count; ++blob) {
    last_block[blob] = kNoEquation;
    first_partial[blob] = 0;
  }
  first_partial[blob_count] = 0;
  for (std::uint32_t equation = 0; equation < equation_count; ++equation) {
    const std::uint32_t blob = cell_equations[equation].blob_index;
    const std::uint32_t block = cell_equations[equation].cell_index.value / cells_per_block;
    if (last_block[blob] != block) {
      last_block[blob] = block;
      ++first_partial[blob];
    }
  }
  std::uint32_t partial_count = 0;
  for (std::uint32_t blob = 0; blob < blob_count; ++blob) {
    const std::uint32_t blob_partial_count = first_partial[blob];
    first_partial[blob] = partial_count;
    partial_count += blob_partial_count;
    last_block[blob] = kNoEquation;
  }
  first_partial[blob_count] = partial_count;
  for (std::uint32_t equation = 0; equation < equation_count; ++equation) {
    const std::uint32_t blob = cell_equations[equation].blob_index;
    const std::uint32_t block = cell_equations[equation].cell_index.value / cells_per_block;
    if (last_block[blob] != block) {
      last_block[blob] = block;
      partials[first_partial[blob]] = 0.0;
      ++first_partial[blob];
    }
    partials[first_partial[blob] - 1] += weighted_value(equation);
  }
  // Each first_partial entry is now the end of its blob's partials, which is where the next blob's start was: shift
  // back.
  for (std::uint32_t blob = blob_count; blob >= 1; --blob) {
    first_partial[blob] = first_partial[blob - 1];
  }
  first_partial[0] = 0;
  return ComputeGroupTotals(arrays.block_partials, arrays.first_partial_of_group, blob_count, arrays.group_totals);
}
// NOLINTEND(bugprone-easily-swappable-parameters)

}  // namespace fluidity::pressure
