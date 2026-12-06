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
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/pressure/air_pockets.h"
#include "fluidity/pressure/free_solid_guide_math.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_equations_steps.h"
#include "fluidity/pressure/pressure_error.h"

namespace fluidity::pressure {
namespace {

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
// written at. The material boundaries are sorted by face piece, each below the face places of the grid.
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
  if (!do_arrays_hold_the_grid) {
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
    // A cell that holds liquid or gas lies in an active cell place; a snapshot that says otherwise is not a result of
    // FindLiquidSurface.
    if (!grid::ComputeIsActiveCellPlace(call.tables, {.value = cell_place})) {
      return std::unexpected(ToEquationItemFailure(PressureError::kInternalFault, 0.0, cell_place));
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

// For this file only: checks that every material boundary lies on a connection between two equation cells. The
// connections and the boundaries are both in ascending face piece, so one walk finds each boundary's connection.
std::expected<void, PressureFailure> CheckMaterialBoundariesAreConnections(
    std::span<const MaterialBoundary> boundaries,
    const CellConnection* connections,
    std::uint32_t connection_count
) {
  std::uint32_t next_connection = 0;
  for (const MaterialBoundary& boundary : boundaries) {
    const std::uint32_t face_place = boundary.face_piece_index.value;
    while (next_connection < connection_count && connections[next_connection].face_piece_index.value < face_place) {
      ++next_connection;
    }
    const bool is_between_equations = next_connection < connection_count
        && connections[next_connection].face_piece_index.value == face_place
        && connections[next_connection].equation_low != kNoEquation
        && connections[next_connection].equation_high != kNoEquation;
    if (!is_between_equations) {
      return std::unexpected(ToConnectionItemFailure(PressureError::kBadInput, boundary.low_share, face_place));
    }
  }
  return {};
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

// For this file only: pass kPassBalances on the CPU. Adds each connection, in ascending face piece, to the balances of
// its ends (flow imbalance and own weight), then checks that every balance is finite.
std::expected<void, PressureFailure> ApplyBalancePass(
    const CellConnection* connections,
    std::uint32_t connection_count,
    CellEquation* cell_equations,
    std::uint32_t equation_count
) {
  for (std::uint32_t index = 0; index < connection_count; ++index) {
    ApplyConnectionToBalances(connections[index], cell_equations);
  }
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
  // Steps: 0 stale the earlier equations  1 check the arrays are given and the numbers in range  2 check the gas group
  //   inputs  3 check the range  4 check the geometry's mark  5 check the arrays hold the grid and the boundaries are
  //   sorted  6 check the processor and that the free solids fit  then pass kPassEquations: each cell place in
  //   ascending order (steps 13, 14), pass kPassConnections: each face place in ascending order (step 13), pass
  //   kPassBalances: the connections added to the balances of their cells (step 14), pass kPassFreeSolids: G of each
  //   free solid (step 15) and pass kPassPushes: the sorted list of pushes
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
  if (const std::expected<void, PressureFailure> checked = CheckMaterialBoundariesAreConnections(
          inputs.material_boundaries,
          arrays.connections.data(),
          *connection_count
      );
      !checked.has_value()) {
    return std::unexpected(checked.error());
  }
  if (const std::expected<void, PressureFailure> balanced =
          ApplyBalancePass(arrays.connections.data(), *connection_count, arrays.cell_equations.data(), *equation_count);
      !balanced.has_value()) {
    return std::unexpected(balanced.error());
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
  ++record.builds_started;
  arrays.equations_build_number = record.builds_started;
  return PressureEquations{
      .blobs = {},
      .equation_count = *equation_count,
      .connection_count = *connection_count,
      .step_duration = inputs.geometry.step_duration,
      .grid_version = staggered_grid.version(),
      .velocity_before_pressure = inputs.velocity_before_pressure,
      .sealed_blob_check = inputs.sealed_blob_check,
      .max_volume_error_rate = inputs.max_volume_error_rate,
      .arrays = &record,
      .build_number = record.builds_started,
      .step_try = inputs.geometry.step_try,
      .blocking_material_face_count = 0,
      .sealed_gas_blob_count = 0,
  };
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
