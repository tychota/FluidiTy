#include <cstddef>
#include <cstdint>
#include <expected>

#include "fluidity/base/run_on.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/pressure/coupled_solve_pieces.h"
#include "fluidity/pressure/flow_imbalance.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_equations_steps.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/solve_pieces_steps.h"

namespace fluidity::pressure {
namespace {

// For this file only: a failure of a kind without a place, with the number that caused it as magnitude.
std::unexpected<PressureFailure> BuildFailure(PressureError error, double magnitude = 0) {
  return std::unexpected(PressureFailure{.error = error, .magnitude = magnitude});
}

// For this file only: whether `equations` is the build its buffers hold now: a build number that is not 0 and that the
// buffers' record still shows.
bool ComputeAreEquationsCurrent(const PressureEquations& equations) {
  const EquationArrays* record = equations.arrays;
  return record != nullptr && record->build_number_in_buffers != nullptr && equations.build_number != 0
      && *record->build_number_in_buffers == equations.build_number;
}

// For this file only: whether values are bound to the equations' grid version and block count.
template <typename Values>
bool ComputeIsBoundToEquations(const Values& values, const PressureEquations& equations) {
  return values.grid_version().value == equations.grid_version.value
      && values.block_count() == equations.arrays->cell_block_count;
}

// For this file only: the checks every piece makes before it reads or writes: the equations are current, every array is
// bound to their grid version and block count, and the equations and every array are on the CPU.
template <typename... Arrays>
std::expected<void, PressureFailure>
CheckEquationsAndArrays(const PressureEquations& equations, const Arrays&... arrays) {
  if (!ComputeAreEquationsCurrent(equations)) {
    return BuildFailure(PressureError::kWrongStageOrder, static_cast<double>(equations.build_number));
  }
  const bool is_every_array_bound = (ComputeIsBoundToEquations(arrays, equations) && ...);
  if (!is_every_array_bound) {
    return BuildFailure(PressureError::kWrongGridVersion, static_cast<double>(equations.arrays->cell_block_count));
  }
  const bool is_every_array_on_cpu =
      equations.arrays->run_on == RunOn::kCpu && ((arrays.run_on() == RunOn::kCpu) && ...);
  if (!is_every_array_on_cpu) {
    return BuildFailure(PressureError::kRunOnCallFailed);
  }
  return {};
}

// For this file only: the forms without a blob buffer lack the far-end pressure of a sealed gas blob, so they return
// kBadInput for equations that hold one, before anything is written.
std::expected<void, PressureFailure> CheckHasNoSealedGasBlob(const PressureEquations& equations) {
  if (equations.sealed_gas_blob_count > 0) {
    return BuildFailure(PressureError::kBadInput, static_cast<double>(equations.sealed_gas_blob_count));
  }
  return {};
}

// For this file only: the cell places and the face places of the equations' grid.
std::size_t ComputeCellPlaceCount(const PressureEquations& equations) {
  return std::size_t{equations.arrays->cell_block_count} * static_cast<std::size_t>(grid::kCellPlacesPerBlock);
}

std::size_t ComputeFacePlaceCount(const PressureEquations& equations) {
  return std::size_t{equations.arrays->cell_block_count} * static_cast<std::size_t>(grid::kFacePlacesPerBlock);
}

// For this file only: the failure of `connection`'s face piece whose step returned `value`.
std::unexpected<PressureFailure> ToConnectionFailure(const PieceValue& value, const CellConnection& connection) {
  return std::unexpected(ToConnectionItemFailure(value.error, value.magnitude, connection.face_piece_index.value));
}

// For this file only: the failure of the cell of `equation` whose step returned `value`.
std::unexpected<PressureFailure> ToCellFailure(const PieceValue& value, const CellEquation& equation) {
  return std::unexpected(ToEquationItemFailure(value.error, value.magnitude, equation.cell_index.value));
}

// For this file only: writes `fill` to every entry of `values`.
template <typename Value>
void ApplyFill(Value* values, std::size_t count, Value fill) {
  for (std::size_t place = 0; place < count; ++place) {
    values[place] = fill;
  }
}

// For this file only: the push of every connection, 0 at every other face place.
std::expected<void, PressureFailure> ApplyPushes(
    const PressureEquations& equations,
    const grid::CellValues<double>& pressure,
    GivenTerms given_terms,
    grid::FaceValues<double>& push
) {
  const EquationArrays& record = *equations.arrays;
  ApplyFill(push.data(), ComputeFacePlaceCount(equations), 0.0);
  for (std::uint32_t index = 0; index < record.connection_count; ++index) {
    const CellConnection& connection = record.connections[index];
    const PieceValue value =
        ComputePushOfConnection(record, pressure.data(), connection, equations.step_duration, given_terms);
    if (value.error != PressureError::kNone) {
      return ToConnectionFailure(value, connection);
    }
    push.data()[connection.face_piece_index.value] = value.value;
  }
  return {};
}

}  // namespace

std::expected<void, PressureFailure>
ComputeFaceInertia(const PressureEquations& equations, grid::FaceValues<double>& face_inertia) {
  if (const std::expected<void, PressureFailure> checked = CheckEquationsAndArrays(equations, face_inertia);
      !checked.has_value()) {
    return checked;
  }
  const EquationArrays& record = *equations.arrays;
  ApplyFill(face_inertia.data(), ComputeFacePlaceCount(equations), 0.0);
  for (std::uint32_t index = 0; index < record.connection_count; ++index) {
    const CellConnection& connection = record.connections[index];
    const PieceValue value = ComputeFaceInertiaOfConnection(connection, equations.step_duration);
    if (value.error != PressureError::kNone) {
      return ToConnectionFailure(value, connection);
    }
    face_inertia.data()[connection.face_piece_index.value] = value.value;
  }
  return {};
}

std::expected<void, PressureFailure> ComputePressurePush(
    const PressureEquations& equations,
    const grid::CellValues<double>& pressure,
    grid::FaceValues<double>& push
) {
  return ComputePressurePush(equations, pressure, GivenTerms::kIncluded, push);
}

std::expected<void, PressureFailure> ComputePressurePush(
    const PressureEquations& equations,
    const grid::CellValues<double>& pressure,
    GivenTerms given_terms,
    grid::FaceValues<double>& push
) {
  if (const std::expected<void, PressureFailure> checked = CheckEquationsAndArrays(equations, pressure, push);
      !checked.has_value()) {
    return checked;
  }
  if (const std::expected<void, PressureFailure> checked = CheckHasNoSealedGasBlob(equations); !checked.has_value()) {
    return checked;
  }
  return ApplyPushes(equations, pressure, given_terms, push);
}

std::expected<void, PressureFailure> ApplyPressure(
    const PressureEquations& equations,
    const grid::CellValues<double>& pressure,
    grid::FaceValues<double>& velocity
) {
  if (const std::expected<void, PressureFailure> checked = CheckEquationsAndArrays(equations, pressure, velocity);
      !checked.has_value()) {
    return checked;
  }
  // The equations keep velocity_before_pressure as a view, and a connection copied it: it must not change.
  const grid::FaceValues<double>* velocity_before_pressure = equations.velocity_before_pressure;
  if (velocity_before_pressure != nullptr && velocity_before_pressure->data() == velocity.data()) {
    return BuildFailure(PressureError::kBadInput);
  }
  const EquationArrays& record = *equations.arrays;
  for (std::uint32_t index = 0; index < record.connection_count; ++index) {
    const CellConnection& connection = record.connections[index];
    const double velocity_in = velocity.data()[connection.face_piece_index.value];
    if (!math::IsFinite(velocity_in)) {
      return ToConnectionFailure({.error = PressureError::kBadInput, .magnitude = velocity_in}, connection);
    }
    const PieceValue change =
        ComputeVelocityChangeOfConnection(record, pressure.data(), connection, equations.step_duration);
    if (change.error != PressureError::kNone) {
      return ToConnectionFailure(change, connection);
    }
    const PieceValue velocity_out = ComputeCheckedSum(velocity_in + change.value);
    if (velocity_out.error != PressureError::kNone) {
      return ToConnectionFailure(velocity_out, connection);
    }
    velocity.data()[connection.face_piece_index.value] = velocity_out.value;
  }
  return {};
}

std::expected<void, PressureFailure> ComputeFlowImbalance(
    const PressureEquations& equations,
    const grid::FaceValues<double>& velocity,
    grid::CellValues<double>& flow_imbalance
) {
  if (const std::expected<void, PressureFailure> checked = CheckEquationsAndArrays(equations, velocity, flow_imbalance);
      !checked.has_value()) {
    return checked;
  }
  const EquationArrays& record = *equations.arrays;
  // Steps: 1 clear every cell  2 add each connection's flow to its two cells  3 check each cell's sum
  ApplyFill(flow_imbalance.data(), ComputeCellPlaceCount(equations), 0.0);
  for (std::uint32_t index = 0; index < record.connection_count; ++index) {
    const CellConnection& connection = record.connections[index];
    const PieceValue flow = ComputeOpenFlowOfConnection(connection, velocity.data()[connection.face_piece_index.value]);
    if (flow.error != PressureError::kNone) {
      return ToConnectionFailure(flow, connection);
    }
    ApplyFlowToEnds(record, connection, flow.value, flow_imbalance.data());
  }
  for (std::uint32_t equation_index = 0; equation_index < record.equation_count; ++equation_index) {
    const CellEquation& equation = record.cell_equations[equation_index];
    const PieceValue sum = ComputeCheckedSum(flow_imbalance.data()[equation.cell_index.value]);
    if (sum.error != PressureError::kNone) {
      return ToCellFailure(sum, equation);
    }
  }
  return {};
}

std::expected<void, PressureFailure> ComputeVolumeError(
    const PressureEquations& equations,
    const grid::CellValues<double>& pressure,
    const grid::FaceValues<double>& velocity,
    GivenTerms given_terms,
    grid::CellValues<double>& volume_error
) {
  if (const std::expected<void, PressureFailure> checked =
          CheckEquationsAndArrays(equations, pressure, velocity, volume_error);
      !checked.has_value()) {
    return checked;
  }
  if (const std::expected<void, PressureFailure> checked = CheckHasNoSealedGasBlob(equations); !checked.has_value()) {
    return checked;
  }
  if (volume_error.data() == pressure.data()) {
    return BuildFailure(PressureError::kBadInput);
  }
  const EquationArrays& record = *equations.arrays;
  const bool is_included = given_terms == GivenTerms::kIncluded;
  // Steps: 1 start each cell's flow imbalance  2 add each connection's flow to its two cells  3 turn each cell's flow
  // imbalance into its volume error. The flow imbalance of a cell is kept in `volume_error` until step 3.
  ApplyFill(volume_error.data(), ComputeCellPlaceCount(equations), 0.0);
  if (is_included) {
    for (std::uint32_t equation_index = 0; equation_index < record.equation_count; ++equation_index) {
      const CellEquation& equation = record.cell_equations[equation_index];
      volume_error.data()[equation.cell_index.value] = equation.flow_imbalance_before_pressure;
    }
  }
  for (std::uint32_t index = 0; index < record.connection_count; ++index) {
    const CellConnection& connection = record.connections[index];
    const double velocity_at_face = velocity.data()[connection.face_piece_index.value];
    const PieceValue flow = is_included ? ComputeFlowChangeOfConnection(connection, velocity_at_face)
                                        : ComputeOpenFlowOfConnection(connection, velocity_at_face);
    if (flow.error != PressureError::kNone) {
      return ToConnectionFailure(flow, connection);
    }
    ApplyFlowToEnds(record, connection, flow.value, volume_error.data());
  }
  for (std::uint32_t equation_index = 0; equation_index < record.equation_count; ++equation_index) {
    const CellEquation& equation = record.cell_equations[equation_index];
    const std::uint32_t cell_place = equation.cell_index.value;
    const PieceValue error = ComputeVolumeErrorOfEquation(
        equation,
        volume_error.data()[cell_place],
        pressure.data()[cell_place],
        given_terms
    );
    if (error.error != PressureError::kNone) {
      return ToCellFailure(error, equation);
    }
    volume_error.data()[cell_place] = error.value;
  }
  return {};
}

std::expected<void, PressureFailure> ComputeOwnWeight(
    const PressureEquations& equations,
    const grid::FaceValues<double>* connection_scale,
    grid::CellValues<double>& own_weight
) {
  const std::expected<void, PressureFailure> checked = connection_scale == nullptr
      ? CheckEquationsAndArrays(equations, own_weight)
      : CheckEquationsAndArrays(equations, own_weight, *connection_scale);
  if (!checked.has_value()) {
    return checked;
  }
  if (const std::expected<void, PressureFailure> no_blob = CheckHasNoSealedGasBlob(equations); !no_blob.has_value()) {
    return no_blob;
  }
  const EquationArrays& record = *equations.arrays;
  const double* scale_values = connection_scale == nullptr ? nullptr : connection_scale->data();
  // Steps: 1 start each cell with its squeeze allowance  2 add each connection's term to its two cells, in ascending
  // face_piece_index  3 check each cell's own weight
  ApplyFill(own_weight.data(), ComputeCellPlaceCount(equations), 0.0);
  for (std::uint32_t equation_index = 0; equation_index < record.equation_count; ++equation_index) {
    const CellEquation& equation = record.cell_equations[equation_index];
    own_weight.data()[equation.cell_index.value] = equation.squeeze_allowance;
  }
  for (std::uint32_t index = 0; index < record.connection_count; ++index) {
    const CellConnection& connection = record.connections[index];
    const PieceValue term = ComputeOwnWeightTermOfConnection(connection, scale_values);
    if (term.error != PressureError::kNone) {
      return ToConnectionFailure(term, connection);
    }
    ApplyTermToEnds(record, connection, term.value, own_weight.data());
  }
  for (std::uint32_t equation_index = 0; equation_index < record.equation_count; ++equation_index) {
    const CellEquation& equation = record.cell_equations[equation_index];
    const PieceValue sum = ComputeCheckedSum(own_weight.data()[equation.cell_index.value]);
    if (sum.error != PressureError::kNone) {
      return ToCellFailure(sum, equation);
    }
  }
  return {};
}

std::expected<void, PressureFailure>
ComputeStartPressure(const PressureEquations& equations, grid::CellValues<double>& pressure) {
  if (const std::expected<void, PressureFailure> checked = CheckEquationsAndArrays(equations, pressure);
      !checked.has_value()) {
    return checked;
  }
  if (const std::expected<void, PressureFailure> checked = CheckHasNoSealedGasBlob(equations); !checked.has_value()) {
    return checked;
  }
  const EquationArrays& record = *equations.arrays;
  ApplyFill(pressure.data(), ComputeCellPlaceCount(equations), 0.0);
  for (std::uint32_t equation_index = 0; equation_index < record.equation_count; ++equation_index) {
    const CellEquation& equation = record.cell_equations[equation_index];
    pressure.data()[equation.cell_index.value] = equation.carried_pressure;
  }
  return {};
}

std::expected<void, PressureFailure> ComputeWasSolved(
    const PressureEquations& equations,
    grid::FaceValues<std::uint8_t>& was_solved,
    grid::CellValues<std::uint8_t>& cell_was_solved
) {
  if (const std::expected<void, PressureFailure> checked =
          CheckEquationsAndArrays(equations, was_solved, cell_was_solved);
      !checked.has_value()) {
    return checked;
  }
  const EquationArrays& record = *equations.arrays;
  ApplyFill(was_solved.data(), ComputeFacePlaceCount(equations), std::uint8_t{0});
  ApplyFill(cell_was_solved.data(), ComputeCellPlaceCount(equations), std::uint8_t{0});
  for (std::uint32_t index = 0; index < record.connection_count; ++index) {
    was_solved.data()[record.connections[index].face_piece_index.value] = 1;
  }
  for (std::uint32_t equation_index = 0; equation_index < record.equation_count; ++equation_index) {
    cell_was_solved.data()[record.cell_equations[equation_index].cell_index.value] = 1;
  }
  return {};
}

}  // namespace fluidity::pressure
