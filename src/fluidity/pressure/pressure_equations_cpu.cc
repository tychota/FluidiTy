#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <span>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/pressure/air_pockets.h"
#include "fluidity/pressure/block_sums.h"
#include "fluidity/pressure/free_solid_guide_math.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/label_propagation.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_equations_steps.h"
#include "fluidity/pressure/pressure_error.h"

namespace fluidity::pressure {
namespace {

static_assert(kNoPocketIndex == kNoAirPocket, "the steps and the air pockets name the same pocket index for no pocket");

// For this file only: a failure of a kind without a place, with the number that caused it as magnitude.
std::unexpected<PressureFailure> BuildFailure(PressureError error, double magnitude = 0) {
  return std::unexpected(PressureFailure{.error = error, .magnitude = magnitude});
}

// For this file only: whether values are bound to the grid's version and block count.
template <typename Values>
bool ComputeIsBoundToGrid(const Values& values, const grid::StaggeredGrid& staggered_grid) {
  return values.grid_version().value == staggered_grid.version().value
      && values.block_count() == staggered_grid.counts().cell_blocks;
}

// For this file only: step 1. Checks that every array the call reads is given and that the numbers are in range.
std::expected<void, PressureFailure> CheckInputsAreGiven(const EquationInputs& inputs) {
  const bool is_everything_given = inputs.grid != nullptr && inputs.geometry.cells != nullptr
      && inputs.geometry.face_pieces != nullptr && inputs.geometry.arrays_step_try != nullptr
      && inputs.velocity_before_pressure != nullptr && inputs.mixture_density != nullptr
      && inputs.bulk_stiffness != nullptr && inputs.carried_pressure != nullptr;
  if (!is_everything_given) {
    return BuildFailure(PressureError::kBadInput);
  }
  const double step_duration = inputs.geometry.step_duration;
  const bool is_step_valid = math::IsFinite(step_duration) && step_duration > 0.0;
  if (!is_step_valid) {
    return BuildFailure(PressureError::kBadInput, step_duration);
  }
  const double surface_tension = inputs.surface_tension_with_air;
  const bool is_tension_valid = math::IsFinite(surface_tension) && surface_tension >= 0.0;
  if (!is_tension_valid) {
    return BuildFailure(PressureError::kBadInput, surface_tension);
  }
  const double volume_error_rate = inputs.max_volume_error_rate;
  const bool is_rate_valid = math::IsFinite(volume_error_rate) && volume_error_rate >= 0.0;
  if (!is_rate_valid) {
    return BuildFailure(PressureError::kBadInput, volume_error_rate);
  }
  return {};
}

// For this file only: step 2. Checks the inputs of the gas group: this build reads no material face and no sealed gas
// blob, and the two arrays of the tracked gas come together or not at all.
std::expected<void, PressureFailure> CheckGasGroupIsNotGiven(const EquationInputs& inputs) {
  const bool is_gas_group_given = !inputs.blocking_material_faces.empty() || !inputs.sealed_gas_blobs.empty()
      || inputs.sealed_gas_blob_of_cell != nullptr || inputs.gas_pressure_above_background != nullptr;
  if (is_gas_group_given) {
    return BuildFailure(PressureError::kBadInput);
  }
  const bool is_gas_given = inputs.gas_pressure_above_atmosphere != nullptr;
  const bool is_gas_mask_given = inputs.holds_tracked_gas != nullptr;
  if (is_gas_given != is_gas_mask_given) {
    return BuildFailure(PressureError::kBadInput);
  }
  if (inputs.air_pockets != nullptr && inputs.air_pockets->pocket_of_cell == nullptr) {
    return BuildFailure(PressureError::kBadInput);
  }
  return {};
}

// For this file only: step 3. Checks that the range is the whole grid: the equations are numbered over every cell
// place.
std::expected<void, PressureFailure> CheckRangeIsTheWholeGrid(const EquationInputs& inputs) {
  const std::uint32_t block_count = inputs.grid->counts().cell_blocks;
  if (inputs.blocks.first_block != 0 || inputs.blocks.block_count != block_count) {
    return BuildFailure(PressureError::kBadInput, static_cast<double>(inputs.blocks.block_count));
  }
  return {};
}

// For this file only: step 4. Checks that the geometry's arrays hold the result of this try: the mark kept beside them
// is the snapshot's step_try, which is not 0.
std::expected<void, PressureFailure> CheckGeometryIsOfThisTry(const GeometrySnapshot& geometry) {
  const bool is_mark_valid = geometry.step_try != 0 && *geometry.arrays_step_try == geometry.step_try;
  if (!is_mark_valid) {
    return BuildFailure(PressureError::kWrongStageOrder, static_cast<double>(geometry.step_try));
  }
  return {};
}

// For this file only: step 5. Checks that every array is bound to the grid's version and block count, that the buffers
// were built for at least as many blocks as the grid has, and that the buffers' arrays hold every place they are
// written at, the blob arrays included. The material boundaries are sorted by face piece, each below the face places of
// the grid.
std::expected<void, PressureFailure>
CheckArraysHoldTheGrid(const EquationInputs& inputs, const PressureBuffers& buffers) {
  const grid::StaggeredGrid& staggered_grid = *inputs.grid;
  const std::uint32_t block_count = staggered_grid.counts().cell_blocks;
  const auto block_count_value = static_cast<double>(block_count);
  bool are_arrays_bound = inputs.geometry.grid_version.value == staggered_grid.version().value
      && ComputeIsBoundToGrid(*inputs.geometry.cells, staggered_grid)
      && ComputeIsBoundToGrid(*inputs.geometry.face_pieces, staggered_grid)
      && ComputeIsBoundToGrid(*inputs.velocity_before_pressure, staggered_grid)
      && ComputeIsBoundToGrid(*inputs.mixture_density, staggered_grid)
      && ComputeIsBoundToGrid(*inputs.bulk_stiffness, staggered_grid)
      && ComputeIsBoundToGrid(*inputs.carried_pressure, staggered_grid);
  if (inputs.added_volume_rate != nullptr) {
    are_arrays_bound = are_arrays_bound && ComputeIsBoundToGrid(*inputs.added_volume_rate, staggered_grid);
  }
  if (inputs.gas_pressure_above_atmosphere != nullptr) {
    are_arrays_bound = are_arrays_bound && ComputeIsBoundToGrid(*inputs.gas_pressure_above_atmosphere, staggered_grid)
        && ComputeIsBoundToGrid(*inputs.holds_tracked_gas, staggered_grid);
  }
  if (inputs.air_pockets != nullptr) {
    are_arrays_bound = are_arrays_bound && ComputeIsBoundToGrid(*inputs.air_pockets->pocket_of_cell, staggered_grid);
  }
  if (!are_arrays_bound) {
    return BuildFailure(PressureError::kWrongGridVersion, block_count_value);
  }
  const std::uint32_t buffer_block_count = buffers.max_cells() / static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  if (block_count > buffer_block_count) {
    return BuildFailure(PressureError::kWrongGridVersion, block_count_value);
  }
  const std::size_t cell_place_count = std::size_t{block_count} * static_cast<std::size_t>(grid::kCellPlacesPerBlock);
  const std::size_t face_place_count = std::size_t{block_count} * static_cast<std::size_t>(grid::kFacePlacesPerBlock);
  const PressureArrays& arrays = ToPressureArrays(buffers);
  const bool do_arrays_hold_the_grid = arrays.cell_equations.size() >= cell_place_count
      && arrays.equation_of_cell.size() >= cell_place_count && arrays.first_equation_of_block.size() >= block_count
      && arrays.connections.size() >= face_place_count;
  const bool do_blob_arrays_hold_the_grid = arrays.blob_labels.size() >= cell_place_count
      && arrays.blobs.size() >= cell_place_count && arrays.block_partials.size() >= cell_place_count
      && arrays.first_partial_of_group.size() >= cell_place_count + 1 && arrays.group_totals.size() >= cell_place_count
      && !arrays.solve_vectors.empty() && arrays.solve_vectors[0].size() >= cell_place_count;
  if (!do_arrays_hold_the_grid || !do_blob_arrays_hold_the_grid) {
    return BuildFailure(PressureError::kBadInput, block_count_value);
  }
  std::uint64_t previous_face_place = 0;
  bool is_first = true;
  for (const MaterialBoundary& boundary : inputs.material_boundaries) {
    const std::uint32_t face_place = boundary.face_piece_index.value;
    const bool is_in_order = is_first || face_place > previous_face_place;
    if (face_place >= face_place_count || !is_in_order) {
      return std::unexpected(
          ToConnectionItemFailure(PressureError::kBadInput, static_cast<double>(face_place), face_place)
      );
    }
    previous_face_place = face_place;
    is_first = false;
  }
  return {};
}

// For this file only: step 6. Checks that the grid, the buffers and every array are on the CPU: the GPU half of the
// build is not written.
std::expected<void, PressureFailure>
CheckProcessorIsTheCpu(const EquationInputs& inputs, const PressureBuffers& buffers) {
  const bool are_arrays_on_the_cpu = inputs.grid->run_on() == RunOn::kCpu && buffers.run_on() == RunOn::kCpu
      && inputs.geometry.cells->run_on() == RunOn::kCpu && inputs.geometry.face_pieces->run_on() == RunOn::kCpu
      && inputs.velocity_before_pressure->run_on() == RunOn::kCpu && inputs.mixture_density->run_on() == RunOn::kCpu
      && inputs.bulk_stiffness->run_on() == RunOn::kCpu && inputs.carried_pressure->run_on() == RunOn::kCpu
      && (inputs.added_volume_rate == nullptr || inputs.added_volume_rate->run_on() == RunOn::kCpu);
  const bool is_gas_on_the_cpu = inputs.gas_pressure_above_atmosphere == nullptr
      || (inputs.gas_pressure_above_atmosphere->run_on() == RunOn::kCpu
          && inputs.holds_tracked_gas->run_on() == RunOn::kCpu);
  const bool are_pockets_on_the_cpu =
      inputs.air_pockets == nullptr || inputs.air_pockets->pocket_of_cell->run_on() == RunOn::kCpu;
  if (!are_arrays_on_the_cpu || !is_gas_on_the_cpu || !are_pockets_on_the_cpu) {
    return BuildFailure(PressureError::kRunOnCallFailed);
  }
  return {};
}

// For this file only: pass kPassEquations on the CPU. Visits the cell places in ascending order, numbers the cells that
// hold liquid or gas, writes their equations and the equation of each cell place, and the first equation of each block.
// Returns the equation count.
std::expected<std::uint32_t, PressureFailure> ApplyEquationPass(const EquationCall& call, PressureArrays& arrays) {
  const auto cells_per_block = static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  std::uint32_t equation_count = 0;
  for (std::uint32_t cell_place = 0; cell_place < call.cell_place_count; ++cell_place) {
    if (cell_place % cells_per_block == 0) {
      arrays.first_equation_of_block.data()[cell_place / cells_per_block] = equation_count;
    }
    if (!ComputeHasEquation(call.cells[cell_place].content)) {
      arrays.equation_of_cell.data()[cell_place] = kNoEquation;
      continue;
    }
    const CellEquationResult result = ComputeCellEquationAt(call, cell_place);
    if (result.error != PressureError::kNone) {
      return std::unexpected(ToEquationItemFailure(result.error, result.magnitude, cell_place));
    }
    arrays.cell_equations.data()[equation_count] = result.equation;
    arrays.equation_of_cell.data()[cell_place] = equation_count;
    ++equation_count;
  }
  return equation_count;
}

// For this file only: pass kPassConnections on the CPU. Visits the face places in ascending order and writes the
// connection of each piece that is one, in that order. `connections` holds a place for every face place of the grid, so
// the list cannot overflow. Returns the connection count.
std::expected<std::uint32_t, PressureFailure>
ApplyConnectionPass(const EquationCall& call, std::uint32_t face_place_count, CellConnection* connections) {
  std::uint32_t connection_count = 0;
  for (std::uint32_t face_place = 0; face_place < face_place_count; ++face_place) {
    const ConnectionResult result = ComputeConnectionAt(call, face_place);
    if (result.error != PressureError::kNone) {
      return std::unexpected(ToConnectionItemFailure(result.error, result.magnitude, face_place));
    }
    if (result.is_connection) {
      connections[connection_count] = result.connection;
      ++connection_count;
    }
  }
  return connection_count;
}

// For this file only: step 6b. Checks that the free solids fit the buffers (one G and one push sum each) and that the
// motion before pressure, when given, holds 6 numbers for each free solid. The magnitude is the offending count.
std::expected<void, PressureFailure>
CheckFreeSolidsFitTheBuffers(const EquationInputs& inputs, const PressureBuffers& buffers) {
  const PressureArrays& arrays = ToPressureArrays(buffers);
  const std::size_t free_solid_count = inputs.free_solids.size();
  const bool do_solids_fit = free_solid_count <= arrays.guided_inverse_masses.size()
      && free_solid_count <= arrays.free_solid_push_sums.size()
      && free_solid_count <= std::numeric_limits<std::uint32_t>::max();
  if (!do_solids_fit) {
    return BuildFailure(PressureError::kBadInput, static_cast<double>(free_solid_count));
  }
  const std::size_t motion_count = inputs.free_solid_motion_before_pressure.size();
  const bool is_motion_sized = motion_count == 0 || motion_count == 6 * free_solid_count;
  if (!is_motion_sized) {
    return BuildFailure(PressureError::kBadInput, static_cast<double>(motion_count));
  }
  return {};
}

// For this file only: pass kPassBalances on the CPU. Visits the face places in ascending order and adds each face
// piece to the balances of its ends (ApplyFacePieceToBalances): the flow before pressure of every piece, a connection
// or not, and the flow_per_pressure of each connection. A piece with an equation end whose values are not finite
// fails with that piece. (The check of each cell's sums is its own pass, ApplyBalanceSumPass.) `connections` is the
// list of the connection pass, in ascending face_piece_index, so the next unread connection is the one at the next
// face place that is a connection.
std::expected<void, PressureFailure> ApplyBalancePass(
    const EquationCall& call,
    std::uint32_t face_place_count,
    const CellConnection* connections,
    std::uint32_t connection_count,
    CellEquation* cell_equations
) {
  std::uint32_t next_connection = 0;
  for (std::uint32_t face_place = 0; face_place < face_place_count; ++face_place) {
    const bool is_connection =
        next_connection < connection_count && connections[next_connection].face_piece_index.value == face_place;
    const CellConnection* connection = is_connection ? &connections[next_connection] : nullptr;
    const PieceCheck checked = ApplyFacePieceToBalances(call, face_place, connection, cell_equations);
    if (checked.error != PressureError::kNone) {
      return std::unexpected(ToConnectionItemFailure(checked.error, checked.magnitude, face_place));
    }
    if (is_connection) {
      ++next_connection;
    }
  }
  return {};
}

// For this file only: pass kPassBalanceSums on the CPU. After every face piece is added, checks in ascending equation
// order (the order of the cell places) that the flow imbalance and the own weight of each cell are finite: a sum of
// finite pieces can still overflow. Fails kNotFinite at the lowest such cell.
std::expected<void, PressureFailure>
ApplyBalanceSumPass(const CellEquation* cell_equations, std::uint32_t equation_count) {
  for (std::uint32_t equation = 0; equation < equation_count; ++equation) {
    const CellEquation& cell = cell_equations[equation];
    if (!math::IsFinite(cell.flow_imbalance_before_pressure)) {
      return std::unexpected(
          ToEquationItemFailure(PressureError::kNotFinite, cell.flow_imbalance_before_pressure, cell.cell_index.value)
      );
    }
    if (!math::IsFinite(cell.own_weight)) {
      return std::unexpected(ToEquationItemFailure(PressureError::kNotFinite, cell.own_weight, cell.cell_index.value));
    }
  }
  return {};
}

// For this file only: pass kPassFreeSolids on the CPU. Writes G of each free solid, once for the build. A solid that
// ComputeGuidedInverseMass rejects (a mass that is not above 0, a value that is not finite, an inertia that is not
// positive) fails with kBadInput and its index.
std::expected<void, PressureFailure>
ApplyFreeSolidPass(std::span<const FreeSolidInertia> free_solids, GuidedInverseMass* inverse_masses) {
  for (std::size_t solid = 0; solid < free_solids.size(); ++solid) {
    const PressureError error = ComputeGuidedInverseMass(free_solids[solid], inverse_masses[solid]);
    if (error != PressureError::kNone) {
      return std::unexpected(ToFreeSolidItemFailure(error, static_cast<std::uint32_t>(solid)));
    }
  }
  return {};
}

// For this file only: pass kPassPushes on the CPU. Checks each push in list order: its solid is in the list and its
// equation below the equation count (kBadInput), the list is sorted by (solid_index, equation_index) (kBadInput), and
// its force and torque are finite (kNotFinite). The failure's magnitude is the push's index.
// clang-tidy: the number of free solids and the number of equations are two counts, in that order.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
std::expected<void, PressureFailure>
ApplyPushPass(std::span<const FreeSolidPush> pushes, std::size_t free_solid_count, std::uint32_t equation_count) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  for (std::size_t push = 0; push < pushes.size(); ++push) {
    const FreeSolidPush& current = pushes[push];
    const auto push_index = static_cast<std::uint32_t>(push);
    const bool is_solid_listed = current.solid_index < free_solid_count;
    const bool is_equation_counted = current.equation_index < equation_count;
    if (!is_solid_listed || !is_equation_counted) {
      return std::unexpected(ToPushItemFailure(PressureError::kBadInput, push_index));
    }
    if (push > 0) {
      const FreeSolidPush& previous = pushes[push - 1];
      const bool is_after_previous = previous.solid_index < current.solid_index
          || (previous.solid_index == current.solid_index && previous.equation_index <= current.equation_index);
      if (!is_after_previous) {
        return std::unexpected(ToPushItemFailure(PressureError::kBadInput, push_index));
      }
    }
    if (!math::IsFinite(current.force_per_pressure) || !math::IsFinite(current.torque_per_pressure)) {
      return std::unexpected(ToPushItemFailure(PressureError::kNotFinite, push_index));
    }
  }
  return {};
}

// For this file only: the partial layout and totals of per-group sums (design step 20). The groups are the blobs; the
// value of each equation (by equation index) is added to its blob's partial of its cell block. The equations run in
// ascending cell place, so each (blob, cell block) pair meets its cells in ascending place and the pairs of a blob meet
// in ascending block. Layout: a blob's partials sit side by side in block_partials, first_partial_of_group[blob] says
// where. blob_labels[blob] holds the last block seen for the blob while the layout is built (its labels are no longer
// needed), and first_partial_of_group the counts, then the next free entry of block_partials for each blob. The total
// of each blob is left in group_totals[blob]: math::TreeSum over its partials, never one running sum over its cells.
// clang-tidy: the number of equations and the number of blobs are two counts, in that order.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
std::expected<void, PressureFailure> ApplyGroupTotalsOfBlobs(
    PressureArrays& arrays,
    std::uint32_t equation_count,
    std::uint32_t blob_count,
    const double* values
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
    partials[first_partial[blob] - 1] += values[equation];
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

// For this file only: the label passes of the blobs. labels[equation] starts as the equation index; each pass lowers a
// label over the connections between two equation cells and over the consecutive pushes of one free solid (the cells
// that push one solid are one set), then by pointer jumping, until a pass changes nothing: the label of each equation
// is then the smallest equation index of its blob, which is the smallest cell place, since the equations ascend with
// the cells. A set of n equations is settled after n passes and the next pass sees no change; more than n + 2 passes
// contradicts the steps (kInternalFault). Cost: a pass visits every connection, so this reference half of the CPU is
// O(equations x connections) in the worst case, as the air pocket search.
std::expected<void, PressureFailure> ApplyBlobLabelPasses(
    std::uint32_t* labels,
    std::uint32_t equation_count,
    const CellConnection* connections,
    std::uint32_t connection_count,
    std::span<const FreeSolidPush> pushes
) {
  for (std::uint32_t equation = 0; equation < equation_count; ++equation) {
    labels[equation] = equation;
  }
  const std::uint64_t pass_limit = std::uint64_t{equation_count} + 2;
  for (std::uint64_t pass = 0; pass < pass_limit; ++pass) {
    bool is_changed = false;
    for (std::uint32_t index = 0; index < connection_count; ++index) {
      const std::uint32_t low = connections[index].equation_low;
      const std::uint32_t high = connections[index].equation_high;
      if (low == kNoEquation || high == kNoEquation) {
        continue;
      }
      const bool is_low_lowered = ApplySmallestLabel(labels, low, &high, 1);
      const bool is_high_lowered = ApplySmallestLabel(labels, high, &low, 1);
      is_changed = is_changed || is_low_lowered || is_high_lowered;
    }
    for (std::size_t push = 1; push < pushes.size(); ++push) {
      if (pushes[push].solid_index != pushes[push - 1].solid_index) {
        continue;
      }
      const std::uint32_t previous_equation = pushes[push - 1].equation_index;
      const std::uint32_t equation = pushes[push].equation_index;
      const bool is_equation_lowered = ApplySmallestLabel(labels, equation, &previous_equation, 1);
      const bool is_previous_lowered = ApplySmallestLabel(labels, previous_equation, &equation, 1);
      is_changed = is_changed || is_equation_lowered || is_previous_lowered;
    }
    for (std::uint32_t equation = 0; equation < equation_count; ++equation) {
      is_changed = ApplyPointerJump(labels, equation) || is_changed;
    }
    if (!is_changed) {
      return {};
    }
  }
  return BuildFailure(PressureError::kInternalFault, static_cast<double>(pass_limit));
}

// For this file only: numbers the blobs in ascending first cell and writes the blob_index of each equation. An equation
// whose label is its own index starts a blob; every other equation takes the blob of its label, which is a lower
// equation and so is numbered already. Starts each blob as a sealed blob with no volume, to be raised by the class and
// total passes. Returns the number of blobs.
std::expected<std::uint32_t, PressureFailure> ApplyBlobNumbering(PressureArrays& arrays, std::uint32_t equation_count) {
  const std::uint32_t* labels = arrays.blob_labels.data();
  CellEquation* cell_equations = arrays.cell_equations.data();
  std::uint32_t blob_count = 0;
  for (std::uint32_t equation = 0; equation < equation_count; ++equation) {
    const std::uint32_t label = labels[equation];
    if (label > equation) {
      return std::unexpected(ToEquationItemFailure(
          PressureError::kInternalFault,
          static_cast<double>(label),
          cell_equations[equation].cell_index.value
      ));
    }
    if (label == equation) {
      arrays.blobs.data()[blob_count] = PressureBlob{.first_cell_index = cell_equations[equation].cell_index};
      cell_equations[equation].blob_index = blob_count;
      ++blob_count;
    } else {
      cell_equations[equation].blob_index = cell_equations[label].blob_index;
    }
  }
  return blob_count;
}

// For this file only: the class of each blob. A blob takes the strongest class its parts offer: kHasReferencePressure
// when one of its connections has an air end, kCanBeSqueezed when one of its cells has a squeeze allowance above 0,
// else it stays kSealed.
// clang-tidy: the number of equations and the number of connections are two counts, in that order.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
void ApplyBlobClasses(PressureArrays& arrays, std::uint32_t equation_count, std::uint32_t connection_count) {
  const CellEquation* cell_equations = arrays.cell_equations.data();
  PressureBlob* blobs = arrays.blobs.data();
  for (std::uint32_t index = 0; index < connection_count; ++index) {
    const CellConnection& connection = arrays.connections.data()[index];
    const bool is_low_air = connection.equation_low == kNoEquation;
    const bool is_high_air = connection.equation_high == kNoEquation;
    if (!is_low_air && !is_high_air) {
      continue;
    }
    const std::uint32_t equation = is_low_air ? connection.equation_high : connection.equation_low;
    PressureBlob& blob = blobs[cell_equations[equation].blob_index];
    blob.blob_class = ComputeStrongerBlobClass(blob.blob_class, BlobClass::kHasReferencePressure);
  }
  for (std::uint32_t equation = 0; equation < equation_count; ++equation) {
    if (cell_equations[equation].squeeze_allowance > 0.0) {
      PressureBlob& blob = blobs[cell_equations[equation].blob_index];
      blob.blob_class = ComputeStrongerBlobClass(blob.blob_class, BlobClass::kCanBeSqueezed);
    }
  }
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// For this file only: the filled volume of each blob, the per-group sum of its cells' filled volumes. The sums use the
// first solve vector as the value of each equation.
std::expected<void, PressureFailure>
ApplyBlobFilledVolumes(PressureArrays& arrays, std::uint32_t equation_count, std::uint32_t blob_count) {
  double* values = arrays.solve_vectors[0].data();
  for (std::uint32_t equation = 0; equation < equation_count; ++equation) {
    values[equation] = arrays.cell_equations.data()[equation].filled_volume;
  }
  if (const std::expected<void, PressureFailure> summed =
          ApplyGroupTotalsOfBlobs(arrays, equation_count, blob_count, values);
      !summed.has_value()) {
    return summed;
  }
  for (std::uint32_t blob = 0; blob < blob_count; ++blob) {
    arrays.blobs.data()[blob].filled_volume = arrays.group_totals.data()[blob];
  }
  return {};
}

// For this file only: the incompatible volume rate of each kSealed blob, and its check. The right-hand side of each
// equation is built in one pass over the connections (ComputeStartOfRightHandSide, then each connection's terms in
// ascending face_piece_index: the bits of ComputeRightHandSideOfRow); one that is not finite in a kSealed blob fails
// kNotFinite at its cell (the lowest first). The rate of a kSealed blob is then the per-group sum of its cells'
// right-hand sides, 0 for the other classes. Then each kSealed blob is checked in ascending first cell
// (ComputeSealedBlobError): a rate that is not finite fails kNotFinite, a rate above the limit fails
// kSealedBlobVolumeMismatch when `is_mismatch_checked`. Both failures name the blob (ToBlobItemFailure).
// clang-tidy: the numbers of equations, connections and blobs are three counts, in that order.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
std::expected<void, PressureFailure> ApplyBlobRates(
    PressureArrays& arrays,
    std::uint32_t equation_count,
    std::uint32_t connection_count,
    std::uint32_t blob_count,
    bool is_mismatch_checked,
    double max_volume_error_rate
) {
  double* right_hand_sides = arrays.solve_vectors[0].data();
  for (std::uint32_t equation = 0; equation < equation_count; ++equation) {
    right_hand_sides[equation] = ComputeStartOfRightHandSide(arrays.cell_equations.data()[equation]);
  }
  for (std::uint32_t index = 0; index < connection_count; ++index) {
    ApplyConnectionToRightHandSides(arrays.connections.data()[index], right_hand_sides);
  }
  PressureBlob* blobs = arrays.blobs.data();
  for (std::uint32_t equation = 0; equation < equation_count; ++equation) {
    const CellEquation& cell = arrays.cell_equations.data()[equation];
    const bool is_sealed = blobs[cell.blob_index].blob_class == BlobClass::kSealed;
    if (is_sealed && !math::IsFinite(right_hand_sides[equation])) {
      return std::unexpected(
          ToEquationItemFailure(PressureError::kNotFinite, right_hand_sides[equation], cell.cell_index.value)
      );
    }
    if (!is_sealed) {
      right_hand_sides[equation] = 0.0;
    }
  }
  if (const std::expected<void, PressureFailure> summed =
          ApplyGroupTotalsOfBlobs(arrays, equation_count, blob_count, right_hand_sides);
      !summed.has_value()) {
    return summed;
  }
  for (std::uint32_t blob = 0; blob < blob_count; ++blob) {
    const bool is_sealed = blobs[blob].blob_class == BlobClass::kSealed;
    blobs[blob].incompatible_volume_rate = is_sealed ? arrays.group_totals.data()[blob] : 0.0;
  }
  for (std::uint32_t blob = 0; blob < blob_count; ++blob) {
    if (blobs[blob].blob_class != BlobClass::kSealed) {
      continue;
    }
    const PressureError error = ComputeSealedBlobError(blobs[blob], max_volume_error_rate);
    const bool is_failure = error == PressureError::kNotFinite
        || (error == PressureError::kSealedBlobVolumeMismatch && is_mismatch_checked);
    if (is_failure) {
      return std::unexpected(ToBlobItemFailure(
          error,
          blobs[blob].incompatible_volume_rate,
          max_volume_error_rate * blobs[blob].filled_volume,
          blobs[blob].first_cell_index.value
      ));
    }
  }
  return {};
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// For this file only: step 16, the blobs of the build (labels, numbering, classes, filled volumes, rates and the sealed
// check of the build). Returns the number of blobs.
std::expected<std::uint32_t, PressureFailure> BuildBlobsOfEquations(
    PressureArrays& arrays,
    std::uint32_t equation_count,
    std::uint32_t connection_count,
    std::span<const FreeSolidPush> pushes,
    SealedBlobCheck sealed_blob_check,
    double max_volume_error_rate
) {
  if (const std::expected<void, PressureFailure> labelled = ApplyBlobLabelPasses(
          arrays.blob_labels.data(),
          equation_count,
          arrays.connections.data(),
          connection_count,
          pushes
      );
      !labelled.has_value()) {
    return std::unexpected(labelled.error());
  }
  const std::expected<std::uint32_t, PressureFailure> blob_count = ApplyBlobNumbering(arrays, equation_count);
  if (!blob_count.has_value()) {
    return blob_count;
  }
  ApplyBlobClasses(arrays, equation_count, connection_count);
  if (const std::expected<void, PressureFailure> filled = ApplyBlobFilledVolumes(arrays, equation_count, *blob_count);
      !filled.has_value()) {
    return std::unexpected(filled.error());
  }
  const bool is_mismatch_checked = sealed_blob_check == SealedBlobCheck::kWhenBuilt;
  if (const std::expected<void, PressureFailure> rated = ApplyBlobRates(
          arrays,
          equation_count,
          connection_count,
          *blob_count,
          is_mismatch_checked,
          max_volume_error_rate
      );
      !rated.has_value()) {
    return std::unexpected(rated.error());
  }
  return *blob_count;
}

// For this file only: whether `equations` is the build its buffers hold now: a build number that is not 0 and that the
// buffers' record still shows.
bool ComputeAreEquationsCurrent(const PressureEquations& equations) {
  const EquationArrays* record = equations.arrays;
  return record != nullptr && record->build_number_in_buffers != nullptr && equations.build_number != 0
      && *record->build_number_in_buffers == equations.build_number;
}

// For this file only: the pressure of each air pocket above the atmosphere, in pocket order, for the steps (which take
// plain arrays). Empty without pockets.
std::vector<double> ToPocketPressures(const AirPockets* air_pockets) {
  std::vector<double> pressures;
  if (air_pockets == nullptr) {
    return pressures;
  }
  pressures.reserve(air_pockets->pockets.size());
  for (const AirPocket& pocket : air_pockets->pockets) {
    pressures.push_back(pocket.pressure_above_atmosphere);
  }
  return pressures;
}

}  // namespace

std::expected<PressureEquations, PressureFailure>
BuildPressureEquations(const EquationInputs& inputs, PressureBuffers& buffers) {
  // Steps: 0 stale the earlier equations  1 check the arrays are given and the numbers in range  2 check the gas
  //   group inputs  3 check the range  4 check the geometry's mark  5 check the arrays hold the grid and the
  //   boundaries are sorted  6 check the processor and that the free solids fit  then pass kPassEquations: each
  //   cell place in ascending order (steps 13, 14), pass kPassConnections: each face place in ascending order (step
  //   13), pass kPassBalances: the face pieces added to the balances of their cells (step 14), pass
  //   kPassBalanceSums: the sums of each cell are finite, pass kPassFreeSolids: G of each free solid (step 15) and
  //   pass kPassPushes: the sorted list of pushes
  PressureArrays& arrays = ToPressureArrays(buffers);
  // A build that fails leaves no equations: the number is 0 until the build has written them all.
  arrays.equations_build_number = 0;
  if (const std::expected<void, PressureFailure> checked = CheckInputsAreGiven(inputs); !checked.has_value()) {
    return std::unexpected(checked.error());
  }
  if (const std::expected<void, PressureFailure> checked = CheckGasGroupIsNotGiven(inputs); !checked.has_value()) {
    return std::unexpected(checked.error());
  }
  if (const std::expected<void, PressureFailure> checked = CheckRangeIsTheWholeGrid(inputs); !checked.has_value()) {
    return std::unexpected(checked.error());
  }
  if (const std::expected<void, PressureFailure> checked = CheckGeometryIsOfThisTry(inputs.geometry);
      !checked.has_value()) {
    return std::unexpected(checked.error());
  }
  if (const std::expected<void, PressureFailure> checked = CheckArraysHoldTheGrid(inputs, buffers);
      !checked.has_value()) {
    return std::unexpected(checked.error());
  }
  if (const std::expected<void, PressureFailure> checked = CheckProcessorIsTheCpu(inputs, buffers);
      !checked.has_value()) {
    return std::unexpected(checked.error());
  }
  if (const std::expected<void, PressureFailure> checked = CheckFreeSolidsFitTheBuffers(inputs, buffers);
      !checked.has_value()) {
    return std::unexpected(checked.error());
  }

  const grid::StaggeredGrid& staggered_grid = *inputs.grid;
  const std::vector<double> pocket_pressures = ToPocketPressures(inputs.air_pockets);
  if (pocket_pressures.size() > std::numeric_limits<std::uint32_t>::max()) {
    return BuildFailure(PressureError::kBadInput, static_cast<double>(pocket_pressures.size()));
  }
  EquationCall call = {
      .tables = staggered_grid.tables(RunOn::kCpu),
      .cell_place_count = staggered_grid.counts().cell_blocks * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock),
      .equation_count = 0,
      .cells = inputs.geometry.cells->data(),
      .face_pieces = inputs.geometry.face_pieces->data(),
      .mixture_density = inputs.mixture_density->data(),
      .carried_pressure = inputs.carried_pressure->data(),
      .bulk_stiffness = inputs.bulk_stiffness->data(),
      .added_volume_rate = inputs.added_volume_rate != nullptr ? inputs.added_volume_rate->data() : nullptr,
      .velocity_before_pressure = inputs.velocity_before_pressure->data(),
      .equation_of_cell = arrays.equation_of_cell.data(),
      .pocket_of_cell = inputs.air_pockets != nullptr ? inputs.air_pockets->pocket_of_cell->data() : nullptr,
      .pocket_pressure_above_atmosphere = pocket_pressures.data(),
      .pocket_count = static_cast<std::uint32_t>(pocket_pressures.size()),
      .gas_pressure_above_atmosphere =
          inputs.gas_pressure_above_atmosphere != nullptr ? inputs.gas_pressure_above_atmosphere->data() : nullptr,
      .holds_tracked_gas = inputs.holds_tracked_gas != nullptr ? inputs.holds_tracked_gas->data() : nullptr,
      .material_boundaries = inputs.material_boundaries.data(),
      .material_boundary_count = static_cast<std::uint32_t>(inputs.material_boundaries.size()),
      .step_duration = inputs.geometry.step_duration,
      .surface_tension_with_air = inputs.surface_tension_with_air,
      .lightest_density = inputs.lightest_density,
  };
  const std::expected<std::uint32_t, PressureFailure> equation_count = ApplyEquationPass(call, arrays);
  if (!equation_count.has_value()) {
    return std::unexpected(equation_count.error());
  }
  call.equation_count = *equation_count;
  const std::uint32_t face_place_count =
      staggered_grid.counts().cell_blocks * static_cast<std::uint32_t>(grid::kFacePlacesPerBlock);
  const std::expected<std::uint32_t, PressureFailure> connection_count =
      ApplyConnectionPass(call, face_place_count, arrays.connections.data());
  if (!connection_count.has_value()) {
    return std::unexpected(connection_count.error());
  }
  if (const std::expected<void, PressureFailure> balanced = ApplyBalancePass(
          call,
          face_place_count,
          arrays.connections.data(),
          *connection_count,
          arrays.cell_equations.data()
      );
      !balanced.has_value()) {
    return std::unexpected(balanced.error());
  }
  if (const std::expected<void, PressureFailure> summed =
          ApplyBalanceSumPass(arrays.cell_equations.data(), call.equation_count);
      !summed.has_value()) {
    return std::unexpected(summed.error());
  }
  if (const std::expected<void, PressureFailure> built_masses =
          ApplyFreeSolidPass(inputs.free_solids, arrays.guided_inverse_masses.data());
      !built_masses.has_value()) {
    return std::unexpected(built_masses.error());
  }
  if (const std::expected<void, PressureFailure> checked_pushes =
          ApplyPushPass(inputs.free_solid_pushes, inputs.free_solids.size(), *equation_count);
      !checked_pushes.has_value()) {
    return std::unexpected(checked_pushes.error());
  }

  EquationArrays& record = arrays.equation_arrays;
  record.cell_equations = arrays.cell_equations.data();
  record.connections = arrays.connections.data();
  record.equation_of_cell = arrays.equation_of_cell.data();
  record.first_equation_of_block = arrays.first_equation_of_block.data();
  record.equation_count = *equation_count;
  record.connection_count = *connection_count;
  record.guided_inverse_masses = arrays.guided_inverse_masses.data();
  record.free_solid_push_sums = arrays.free_solid_push_sums.data();
  record.free_solid_count = static_cast<std::uint32_t>(inputs.free_solids.size());
  record.cell_block_count = staggered_grid.counts().cell_blocks;
  record.build_number_in_buffers = &arrays.equations_build_number;
  const std::expected<std::uint32_t, PressureFailure> blob_count = BuildBlobsOfEquations(
      arrays,
      *equation_count,
      *connection_count,
      inputs.free_solid_pushes,
      inputs.sealed_blob_check,
      inputs.max_volume_error_rate
  );
  if (!blob_count.has_value()) {
    return std::unexpected(blob_count.error());
  }
  ++record.builds_finished;
  arrays.equations_build_number = record.builds_finished;
  return PressureEquations{
      .blobs = std::span<const PressureBlob>(arrays.blobs.data(), *blob_count),
      .equation_count = *equation_count,
      .connection_count = *connection_count,
      .step_duration = inputs.geometry.step_duration,
      .grid_version = staggered_grid.version(),
      .velocity_before_pressure = inputs.velocity_before_pressure,
      .sealed_blob_check = inputs.sealed_blob_check,
      .max_volume_error_rate = inputs.max_volume_error_rate,
      .arrays = &record,
      .build_number = record.builds_finished,
      .step_try = inputs.geometry.step_try,
      .blocking_material_face_count = 0,
      .sealed_gas_blob_count = 0,
  };
}

// clang-tidy: the design's signature takes the equations by non-const reference: the call refreshes the blobs they view
// and invalidates them on failure, though the span itself is not reseated.
std::expected<void, PressureFailure> ApplyAddedVolumeRate(
    const grid::CellValues<double>& added_volume_rate,
    // NOLINTNEXTLINE(misc-const-correctness)
    PressureEquations& equations,
    PressureBuffers& buffers
) {
  PressureArrays& arrays = ToPressureArrays(buffers);
  // Equations that are not the buffers' current build fail without touching the current build's number.
  if (equations.arrays != &arrays.equation_arrays || !ComputeAreEquationsCurrent(equations)) {
    return BuildFailure(PressureError::kWrongStageOrder, static_cast<double>(equations.build_number));
  }
  // Every later failure leaves the equations unusable, as a failed build does.
  const auto fail = [&arrays](const PressureFailure& failure) {
    arrays.equations_build_number = 0;
    return std::unexpected(failure);
  };
  const EquationArrays& record = arrays.equation_arrays;
  const bool is_bound = added_volume_rate.grid_version().value == equations.grid_version.value
      && added_volume_rate.block_count() == record.cell_block_count;
  if (!is_bound) {
    return fail(
        PressureFailure{
            .error = PressureError::kWrongGridVersion,
            .magnitude = static_cast<double>(added_volume_rate.block_count()),
        }
    );
  }
  if (added_volume_rate.run_on() != RunOn::kCpu || buffers.run_on() != RunOn::kCpu) {
    return fail(PressureFailure{.error = PressureError::kRunOnCallFailed});
  }
  const std::uint32_t equation_count = record.equation_count;
  for (std::uint32_t equation = 0; equation < equation_count; ++equation) {
    const std::uint32_t cell_place = arrays.cell_equations.data()[equation].cell_index.value;
    const double rate = added_volume_rate.data()[cell_place];
    if (!math::IsFinite(rate)) {
      return fail(ToEquationItemFailure(PressureError::kBadInput, rate, cell_place));
    }
  }
  for (std::uint32_t equation = 0; equation < equation_count; ++equation) {
    CellEquation& cell = arrays.cell_equations.data()[equation];
    cell.added_volume_rate = added_volume_rate.data()[cell.cell_index.value];
  }
  const bool is_mismatch_checked = equations.sealed_blob_check == SealedBlobCheck::kWhenRatesApplied;
  const auto blob_count = static_cast<std::uint32_t>(equations.blobs.size());
  if (const std::expected<void, PressureFailure> rated = ApplyBlobRates(
          arrays,
          equation_count,
          record.connection_count,
          blob_count,
          is_mismatch_checked,
          equations.max_volume_error_rate
      );
      !rated.has_value()) {
    return fail(rated.error());
  }
  return {};
}

std::expected<void, PressureFailure>
ComputeBlobOfCell(const PressureEquations& equations, grid::CellValues<std::uint32_t>& blob_of_cell) {
  if (!ComputeAreEquationsCurrent(equations)) {
    return BuildFailure(PressureError::kWrongStageOrder, static_cast<double>(equations.build_number));
  }
  const EquationArrays& record = *equations.arrays;
  const bool is_bound = blob_of_cell.grid_version().value == equations.grid_version.value
      && blob_of_cell.block_count() == record.cell_block_count;
  if (!is_bound) {
    return BuildFailure(PressureError::kWrongGridVersion, static_cast<double>(blob_of_cell.block_count()));
  }
  if (blob_of_cell.run_on() != RunOn::kCpu) {
    return BuildFailure(PressureError::kRunOnCallFailed);
  }
  const std::size_t cell_place_count =
      std::size_t{record.cell_block_count} * static_cast<std::size_t>(grid::kCellPlacesPerBlock);
  for (std::size_t cell_place = 0; cell_place < cell_place_count; ++cell_place) {
    const std::uint32_t equation = record.equation_of_cell[cell_place];
    if (equation == kNoEquation) {
      blob_of_cell.data()[cell_place] = kNoBlob;
      continue;
    }
    const bool is_equation_known = equation < record.equation_count;
    const std::uint32_t blob = is_equation_known ? record.cell_equations[equation].blob_index : kNoBlob;
    if (blob >= equations.blobs.size()) {
      return std::unexpected(ToEquationItemFailure(
          PressureError::kInternalFault,
          static_cast<double>(blob),
          static_cast<std::uint32_t>(cell_place)
      ));
    }
    blob_of_cell.data()[cell_place] = blob;
  }
  return {};
}

std::expected<std::uint32_t, PressureFailure> ComputeEquationIndexes(
    const GeometrySnapshot& geometry,
    grid::CellBlockRange blocks,
    grid::CellValues<std::uint32_t>& equation_of_cell
) {
  if (geometry.cells == nullptr || geometry.arrays_step_try == nullptr) {
    return BuildFailure(PressureError::kBadInput);
  }
  const std::uint32_t block_count = geometry.cells->block_count();
  if (blocks.first_block != 0 || blocks.block_count != block_count) {
    return BuildFailure(PressureError::kBadInput, static_cast<double>(blocks.block_count));
  }
  if (const std::expected<void, PressureFailure> checked = CheckGeometryIsOfThisTry(geometry); !checked.has_value()) {
    return std::unexpected(checked.error());
  }
  const bool is_bound = geometry.grid_version.value == geometry.cells->grid_version().value
      && equation_of_cell.grid_version().value == geometry.grid_version.value
      && equation_of_cell.block_count() == block_count;
  if (!is_bound) {
    return BuildFailure(PressureError::kWrongGridVersion, static_cast<double>(block_count));
  }
  if (geometry.cells->run_on() != RunOn::kCpu || equation_of_cell.run_on() != RunOn::kCpu) {
    return BuildFailure(PressureError::kRunOnCallFailed);
  }
  const std::size_t cell_place_count = std::size_t{block_count} * static_cast<std::size_t>(grid::kCellPlacesPerBlock);
  std::uint32_t equation_count = 0;
  for (std::size_t cell_place = 0; cell_place < cell_place_count; ++cell_place) {
    if (ComputeHasEquation(geometry.cells->data()[cell_place].content)) {
      equation_of_cell.data()[cell_place] = equation_count;
      ++equation_count;
    } else {
      equation_of_cell.data()[cell_place] = kNoEquation;
    }
  }
  return equation_count;
}

}  // namespace fluidity::pressure
