#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/pressure/block_sums.h"
#include "fluidity/pressure/coupled_solve_pieces.h"
#include "fluidity/pressure/flow_imbalance.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_equations_steps.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_solve.h"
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

// For this file only: the flow imbalance of `velocity` in every equation cell of `sums` (m3/s; 0 at every other cell
// place): the build's flow_imbalance_before_pressure of the cell, the sum over every face piece of open_area x velocity
// before pressure + solid_volume_rate, plus open_area x (velocity - velocity_before_pressure) of each
// connection in ascending face_piece_index. A piece that is no connection keeps its velocity before pressure.
std::expected<void, PressureFailure>
ApplyFlowImbalances(const PressureEquations& equations, const double* velocity, double* sums) {
  const EquationArrays& record = *equations.arrays;
  ApplyFill(sums, ComputeCellPlaceCount(equations), 0.0);
  for (std::uint32_t equation_index = 0; equation_index < record.equation_count; ++equation_index) {
    const CellEquation& equation = record.cell_equations[equation_index];
    sums[equation.cell_index.value] = equation.flow_imbalance_before_pressure;
  }
  for (std::uint32_t index = 0; index < record.connection_count; ++index) {
    const CellConnection& connection = record.connections[index];
    const PieceValue flow_change =
        ComputeFlowChangeOfConnection(connection, velocity[connection.face_piece_index.value]);
    if (flow_change.error != PressureError::kNone) {
      return ToConnectionFailure(flow_change, connection);
    }
    ApplyFlowToEnds(record, connection, flow_change.value, sums);
  }
  return {};
}

// For this file only: the volume error of every equation cell (m3/s) in `volume_error` (0 at every other cell place),
// as ComputeVolumeError defines it. The flow imbalance of a cell is kept in `volume_error` until the last step.
// clang-tidy: the pressure and the velocity are two arrays of the call, named for what they hold.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
std::expected<void, PressureFailure> ApplyVolumeErrors(
    const PressureEquations& equations,
    const double* pressure,
    const double* velocity,
    GivenTerms given_terms,
    double* volume_error
) {
  const EquationArrays& record = *equations.arrays;
  // Steps: 1 each cell's flow imbalance (kIncluded: ApplyFlowImbalances; kLeftOut: the flow of the velocity through the
  // open areas of the connections only)  2 turn each cell's flow imbalance into its volume error.
  if (given_terms == GivenTerms::kIncluded) {
    if (const std::expected<void, PressureFailure> imbalances = ApplyFlowImbalances(equations, velocity, volume_error);
        !imbalances.has_value()) {
      return imbalances;
    }
  } else {
    ApplyFill(volume_error, ComputeCellPlaceCount(equations), 0.0);
    for (std::uint32_t index = 0; index < record.connection_count; ++index) {
      const CellConnection& connection = record.connections[index];
      const PieceValue flow = ComputeOpenFlowOfConnection(connection, velocity[connection.face_piece_index.value]);
      if (flow.error != PressureError::kNone) {
        return ToConnectionFailure(flow, connection);
      }
      ApplyFlowToEnds(record, connection, flow.value, volume_error);
    }
  }
  for (std::uint32_t equation_index = 0; equation_index < record.equation_count; ++equation_index) {
    const CellEquation& equation = record.cell_equations[equation_index];
    const std::uint32_t cell_place = equation.cell_index.value;
    const PieceValue error =
        ComputeVolumeErrorOfEquation(equation, volume_error[cell_place], pressure[cell_place], given_terms);
    if (error.error != PressureError::kNone) {
      return ToCellFailure(error, equation);
    }
    volume_error[cell_place] = error.value;
  }
  return {};
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// For this file only: the solve vectors that CheckFlowImbalance and the blob means use as scratch (the names of the
// design: p 0, error 1, z 2, d 3, q 4, products 5, volume_error 6). Each holds one double per cell place.
constexpr std::size_t kRightSideByEquationVector = 2;  // The right side of each equation, by equation index.
constexpr std::size_t kRightSideSquareVector = 3;  // The square of the right side, by cell place.
constexpr std::size_t kSquaredErrorVector = 4;  // The square of the volume error, by cell place.
constexpr std::size_t kAbsoluteErrorVector = 5;  // The absolute volume error, by cell place.
constexpr std::size_t kVolumeErrorVector = 6;  // The volume error, by cell place; the shift of each blob, by blob.
static_assert(kVolumeErrorVector < kSolveVectorCount);

// For this file only: whether `buffers` is the buffers that hold `equations`, and each scratch array is long enough for
// the grid's cell places. kBadInput otherwise.
std::expected<void, PressureFailure>
CheckBuffersHoldEquations(const PressureEquations& equations, PressureBuffers& buffers) {
  const PressureArrays& arrays = ToPressureArrays(buffers);
  if (&arrays.equation_arrays != equations.arrays || arrays.solve_vectors.size() < kSolveVectorCount) {
    return BuildFailure(PressureError::kBadInput);
  }
  const std::size_t cell_place_count = ComputeCellPlaceCount(equations);
  const bool is_every_scratch_long_enough = arrays.solve_vectors[kVolumeErrorVector].size() >= cell_place_count
      && arrays.solve_vectors[kRightSideByEquationVector].size() >= cell_place_count
      && arrays.block_partials.size() >= cell_place_count && arrays.group_totals.size() >= cell_place_count
      && arrays.blobs.size() >= cell_place_count && arrays.sum_buffers.has_value();
  if (!is_every_scratch_long_enough) {
    return BuildFailure(PressureError::kBadInput);
  }
  return {};
}

// For this file only: whether `values` is one of the scratch solve vectors from `first_vector` to the last.
bool ComputeIsScratchVector(const PressureArrays& arrays, std::size_t first_vector, const double* values) {
  for (std::size_t vector = first_vector; vector < kSolveVectorCount; ++vector) {
    if (arrays.solve_vectors[vector].data() == values) {
      return true;
    }
  }
  return false;
}

// For this file only: the total of the block partials of `values` (one double per cell place) in the fixed order of
// design step 20: one partial for each cell block in ascending place, then math::TreeSum over the partials.
std::expected<double, PressureFailure>
ComputeTotalOfCellValues(PressureArrays& arrays, const Buffer<double>& values, std::uint32_t block_count) {
  const std::expected<void, PressureFailure> partials = ComputeBlockPartials(
      values,
      static_cast<std::uint32_t>(grid::kCellPlacesPerBlock),
      block_count,
      arrays.block_partials
  );
  if (!partials.has_value()) {
    return std::unexpected(partials.error());
  }
  if (!arrays.sum_buffers.has_value()) {
    return BuildFailure(PressureError::kBadInput);
  }
  return ComputeTotalOfBlocks(arrays.block_partials, block_count, *arrays.sum_buffers);
}

// For this file only: the total of each blob of `weighted_value(equation_index)` (design step 20), left in
// group_totals[blob]. The value of each equation is added to the partial of its (blob, cell block) pair, the equations
// running in ascending cell place, then math::TreeSum over a blob's partials in ascending block (ComputeGroupTotals).
// Layout: a blob's partials sit side by side in block_partials, first_partial_of_group[blob] says where; blob_labels
// holds the last block seen for each blob while the layout is built.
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

// For this file only: replaces group_totals[blob] of each kSealed blob by the volume-weighted mean of
// `values_by_cell_place` over the blob's cells (the sum of filled_volume x value over the blob's filled_volume), in Pa
// or the unit of the values. The other blobs' entries are left unspecified. kBadInput for a value that is not finite in
// a kSealed blob; kNotFinite for a mean that is not finite; kInternalFault for a blob without volume.
std::expected<void, PressureFailure> ApplyMeansOfSealedBlobs(
    const PressureEquations& equations,
    const double* values_by_cell_place,
    bool is_carried_pressure_used,
    PressureArrays& arrays
) {
  const EquationArrays& record = *equations.arrays;
  const auto blob_count = static_cast<std::uint32_t>(equations.blobs.size());
  for (std::uint32_t equation_index = 0; equation_index < record.equation_count; ++equation_index) {
    const CellEquation& equation = record.cell_equations[equation_index];
    const bool is_sealed = equations.blobs[equation.blob_index].blob_class == BlobClass::kSealed;
    const double value =
        is_carried_pressure_used ? equation.carried_pressure : values_by_cell_place[equation.cell_index.value];
    if (is_sealed && !math::IsFinite(value)) {
      return std::unexpected(ToEquationItemFailure(PressureError::kBadInput, value, equation.cell_index.value));
    }
  }
  const std::expected<void, PressureFailure> totals =
      ApplyGroupTotalsOfBlobs(arrays, record.equation_count, blob_count, [&](std::uint32_t equation_index) {
        const CellEquation& equation = record.cell_equations[equation_index];
        const double value =
            is_carried_pressure_used ? equation.carried_pressure : values_by_cell_place[equation.cell_index.value];
        return equation.filled_volume * value;
      });
  if (!totals.has_value()) {
    return totals;
  }
  for (std::uint32_t blob = 0; blob < blob_count; ++blob) {
    const PressureBlob& entry = equations.blobs[blob];
    if (entry.blob_class != BlobClass::kSealed) {
      continue;
    }
    if (!(entry.filled_volume > 0.0)) {
      return std::unexpected(
          ToEquationItemFailure(PressureError::kInternalFault, entry.filled_volume, entry.first_cell_index.value)
      );
    }
    const double mean = arrays.group_totals.data()[blob] / entry.filled_volume;
    if (!math::IsFinite(mean)) {
      return std::unexpected(ToEquationItemFailure(PressureError::kNotFinite, mean, entry.first_cell_index.value));
    }
    arrays.group_totals.data()[blob] = mean;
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
  // Steps: 1 the flow imbalance of every cell (ApplyFlowImbalances)  2 check each cell's sum
  if (const std::expected<void, PressureFailure> imbalances =
          ApplyFlowImbalances(equations, velocity.data(), flow_imbalance.data());
      !imbalances.has_value()) {
    return imbalances;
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
  return ApplyVolumeErrors(equations, pressure.data(), velocity.data(), given_terms, volume_error.data());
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

namespace {

// For this file only: the scratch arrays of CheckFlowImbalance, one double per cell place each.
struct ErrorScratch {
  double* volume_error;
  double* absolute_error;
  double* squared_error;
};

// For this file only: what the pass over the cells of CheckFlowImbalance found.
struct CellRates {
  FlowImbalanceReport report;  // The worst rate and cell; the sums are not filled yet.
  bool is_any_above_limit = false;  // A cell has |volume_error| above its limit.
};

// For this file only: the rate of each equation cell, the worst one (the lowest cell place among equal rates, since the
// cells ascend and only a larger rate replaces it) and whether any cell is above its limit. Fills the absolute and the
// squared volume error of every cell place (0 where there is no equation).
std::expected<CellRates, PressureFailure>
ComputeRatesOfCells(const PressureEquations& equations, const SolveSettings& settings, const ErrorScratch& scratch) {
  const EquationArrays& record = *equations.arrays;
  const std::size_t cell_place_count = ComputeCellPlaceCount(equations);
  ApplyFill(scratch.absolute_error, cell_place_count, 0.0);
  ApplyFill(scratch.squared_error, cell_place_count, 0.0);
  CellRates rates;
  for (std::uint32_t equation_index = 0; equation_index < record.equation_count; ++equation_index) {
    const CellEquation& equation = record.cell_equations[equation_index];
    const std::uint32_t cell_place = equation.cell_index.value;
    const double cell_volume_error = scratch.volume_error[cell_place];
    const PieceValue rate = ComputeVolumeErrorRate(equation, cell_volume_error);
    if (rate.error != PressureError::kNone) {
      return std::unexpected(ToEquationItemFailure(rate.error, rate.magnitude, cell_place));
    }
    const PieceValue squared = ComputeCheckedSum(cell_volume_error * cell_volume_error);
    if (squared.error != PressureError::kNone) {
      return std::unexpected(ToEquationItemFailure(squared.error, squared.magnitude, cell_place));
    }
    scratch.absolute_error[cell_place] = cell_volume_error < 0.0 ? -cell_volume_error : cell_volume_error;
    scratch.squared_error[cell_place] = squared.value;
    if (rates.report.worst_cell_index.value == grid::kNoIndex || rate.value > rates.report.max_volume_error_rate) {
      rates.report.max_volume_error_rate = rate.value;
      rates.report.worst_cell_index = equation.cell_index;
    }
    if (ComputeIsAboveVolumeErrorLimit(equation, cell_volume_error, settings.max_volume_error_rate)) {
      rates.is_any_above_limit = true;
    }
  }
  return rates;
}

// For this file only: fills the sums of `report` from the scratch arrays: one partial for each cell block, then the
// tree. The volume changes are in m3 (the step duration times the sum in m3/s), the norm in m3/s.
std::expected<void, PressureFailure>
ApplySumsToReport(const PressureEquations& equations, PressureArrays& arrays, FlowImbalanceReport& report) {
  const std::uint32_t block_count = equations.arrays->cell_block_count;
  const std::expected<double, PressureFailure> signed_sum =
      ComputeTotalOfCellValues(arrays, arrays.solve_vectors[kVolumeErrorVector], block_count);
  if (!signed_sum.has_value()) {
    return std::unexpected(signed_sum.error());
  }
  const std::expected<double, PressureFailure> absolute_sum =
      ComputeTotalOfCellValues(arrays, arrays.solve_vectors[kAbsoluteErrorVector], block_count);
  if (!absolute_sum.has_value()) {
    return std::unexpected(absolute_sum.error());
  }
  const std::expected<double, PressureFailure> squared_sum =
      ComputeTotalOfCellValues(arrays, arrays.solve_vectors[kSquaredErrorVector], block_count);
  if (!squared_sum.has_value()) {
    return std::unexpected(squared_sum.error());
  }
  report.net_volume_change = equations.step_duration * *signed_sum;
  report.total_volume_change = equations.step_duration * *absolute_sum;
  report.equation_error_norm = std::sqrt(*squared_sum);
  const bool is_report_finite = math::IsFinite(report.net_volume_change) && math::IsFinite(report.total_volume_change)
      && math::IsFinite(report.equation_error_norm);
  if (!is_report_finite) {
    return BuildFailure(PressureError::kNotFinite, report.equation_error_norm);
  }
  return {};
}

// For this file only: whether some connection has a pressure jump other than 0.
bool ComputeIsJumpPresent(const EquationArrays& record) {
  for (std::uint32_t index = 0; index < record.connection_count; ++index) {
    if (record.connections[index].pressure_jump != 0.0) {
      return true;
    }
  }
  return false;
}

// For this file only: the 2-norm of the right sides of the equations (m3/s), as ComputeRightHandSideOfRow gives them,
// built in one pass over the connections.
std::expected<double, PressureFailure>
ComputeNormOfRightSides(const PressureEquations& equations, PressureArrays& arrays) {
  const EquationArrays& record = *equations.arrays;
  double* right_side = arrays.solve_vectors[kRightSideByEquationVector].data();
  double* right_side_square = arrays.solve_vectors[kRightSideSquareVector].data();
  ApplyFill(right_side_square, ComputeCellPlaceCount(equations), 0.0);
  for (std::uint32_t equation_index = 0; equation_index < record.equation_count; ++equation_index) {
    right_side[equation_index] = ComputeStartOfRightHandSide(record.cell_equations[equation_index]);
  }
  for (std::uint32_t index = 0; index < record.connection_count; ++index) {
    ApplyConnectionToRightHandSides(record.connections[index], right_side);
  }
  for (std::uint32_t equation_index = 0; equation_index < record.equation_count; ++equation_index) {
    const CellEquation& equation = record.cell_equations[equation_index];
    const PieceValue square = ComputeCheckedSum(right_side[equation_index] * right_side[equation_index]);
    if (square.error != PressureError::kNone) {
      return std::unexpected(ToEquationItemFailure(square.error, square.magnitude, equation.cell_index.value));
    }
    right_side_square[equation.cell_index.value] = square.value;
  }
  const std::expected<double, PressureFailure> square_sum =
      ComputeTotalOfCellValues(arrays, arrays.solve_vectors[kRightSideSquareVector], record.cell_block_count);
  if (!square_sum.has_value()) {
    return std::unexpected(square_sum.error());
  }
  return std::sqrt(*square_sum);
}

// For this file only: the checks of CheckFlowImbalance before it reads anything: the equations are current, the
// arrays are bound and on the CPU, no sealed gas blob, `buffers` holds the equations, no array is a scratch vector, the
// settings are finite and not negative.
std::expected<void, PressureFailure> CheckInputsOfFlowImbalance(
    const PressureEquations& equations,
    const grid::CellValues<double>& pressure,
    const grid::FaceValues<double>& velocity,
    const SolveSettings& settings,
    PressureBuffers& buffers
) {
  if (const std::expected<void, PressureFailure> checked = CheckEquationsAndArrays(equations, pressure, velocity);
      !checked.has_value()) {
    return checked;
  }
  if (const std::expected<void, PressureFailure> checked = CheckHasNoSealedGasBlob(equations); !checked.has_value()) {
    return checked;
  }
  if (const std::expected<void, PressureFailure> checked = CheckBuffersHoldEquations(equations, buffers);
      !checked.has_value()) {
    return checked;
  }
  const PressureArrays& arrays = ToPressureArrays(buffers);
  const bool is_scratch_given = ComputeIsScratchVector(arrays, kRightSideByEquationVector, pressure.data())
      || ComputeIsScratchVector(arrays, kRightSideByEquationVector, velocity.data());
  const bool is_max_rate_valid =
      math::IsFinite(settings.max_volume_error_rate) && settings.max_volume_error_rate >= 0.0;
  const bool is_jump_fraction_valid =
      math::IsFinite(settings.jump_error_fraction) && settings.jump_error_fraction >= 0.0;
  if (is_scratch_given || !is_max_rate_valid || !is_jump_fraction_valid) {
    return BuildFailure(PressureError::kBadInput);
  }
  return {};
}

}  // namespace

std::expected<FlowImbalanceReport, PressureFailure> CheckFlowImbalance(
    const PressureEquations& equations,
    const grid::CellValues<double>& pressure,
    const grid::FaceValues<double>& velocity,
    const SolveSettings& settings,
    PressureBuffers& buffers
) {
  if (const std::expected<void, PressureFailure> checked =
          CheckInputsOfFlowImbalance(equations, pressure, velocity, settings, buffers);
      !checked.has_value()) {
    return std::unexpected(checked.error());
  }
  PressureArrays& arrays = ToPressureArrays(buffers);
  const ErrorScratch scratch = {
      .volume_error = arrays.solve_vectors[kVolumeErrorVector].data(),
      .absolute_error = arrays.solve_vectors[kAbsoluteErrorVector].data(),
      .squared_error = arrays.solve_vectors[kSquaredErrorVector].data(),
  };
  // Step 1: the volume error of every cell, from `velocity` and `pressure` only.
  if (const std::expected<void, PressureFailure> applied =
          ApplyVolumeErrors(equations, pressure.data(), velocity.data(), GivenTerms::kIncluded, scratch.volume_error);
      !applied.has_value()) {
    return std::unexpected(applied.error());
  }
  // Step 2: the rate of each cell, the worst cell and whether a cell is above its limit.
  std::expected<CellRates, PressureFailure> rates = ComputeRatesOfCells(equations, settings, scratch);
  if (!rates.has_value()) {
    return std::unexpected(rates.error());
  }
  FlowImbalanceReport report = rates->report;
  // Step 3: the sums, one partial for each cell block, then the tree.
  if (const std::expected<void, PressureFailure> summed = ApplySumsToReport(equations, arrays, report);
      !summed.has_value()) {
    return std::unexpected(summed.error());
  }
  if (rates->is_any_above_limit) {
    return std::unexpected(
        PressureFailure{
            .error = PressureError::kNotConverged,
            .cell_index = report.worst_cell_index,
            .magnitude = report.max_volume_error_rate,
            .limit = settings.max_volume_error_rate,
        }
    );
  }
  // Step 4: with a jump on some connection, the norm of the volume errors is also limited by a fraction of the norm of
  // the right side.
  if (!ComputeIsJumpPresent(*equations.arrays)) {
    return report;
  }
  const std::expected<double, PressureFailure> right_side_norm = ComputeNormOfRightSides(equations, arrays);
  if (!right_side_norm.has_value()) {
    return std::unexpected(right_side_norm.error());
  }
  const double norm_limit = settings.jump_error_fraction * *right_side_norm;
  if (!math::IsFinite(norm_limit)) {
    return BuildFailure(PressureError::kNotFinite, norm_limit);
  }
  if (report.equation_error_norm > norm_limit) {
    return std::unexpected(
        PressureFailure{
            .error = PressureError::kNotConverged,
            .cell_index = report.worst_cell_index,
            .magnitude = report.equation_error_norm,
            .limit = norm_limit,
        }
    );
  }
  return report;
}

std::expected<void, PressureFailure> ApplyZeroMeanToSealedBlobs(
    const PressureEquations& equations,
    grid::CellValues<double>& values,
    PressureBuffers& buffers
) {
  if (const std::expected<void, PressureFailure> checked = CheckEquationsAndArrays(equations, values);
      !checked.has_value()) {
    return checked;
  }
  if (const std::expected<void, PressureFailure> checked = CheckBuffersHoldEquations(equations, buffers);
      !checked.has_value()) {
    return checked;
  }
  PressureArrays& arrays = ToPressureArrays(buffers);
  const EquationArrays& record = *equations.arrays;
  if (const std::expected<void, PressureFailure> means =
          ApplyMeansOfSealedBlobs(equations, values.data(), false, arrays);
      !means.has_value()) {
    return means;
  }
  for (std::uint32_t equation_index = 0; equation_index < record.equation_count; ++equation_index) {
    const CellEquation& equation = record.cell_equations[equation_index];
    if (equations.blobs[equation.blob_index].blob_class == BlobClass::kSealed) {
      const double mean = arrays.group_totals.data()[equation.blob_index];
      values.data()[equation.cell_index.value] = values.data()[equation.cell_index.value] - mean;
    }
  }
  return {};
}

std::expected<void, PressureFailure>
ApplyPressureOffset(const PressureEquations& equations, grid::CellValues<double>& pressure, PressureBuffers& buffers) {
  if (const std::expected<void, PressureFailure> checked = CheckEquationsAndArrays(equations, pressure);
      !checked.has_value()) {
    return checked;
  }
  if (const std::expected<void, PressureFailure> checked = CheckBuffersHoldEquations(equations, buffers);
      !checked.has_value()) {
    return checked;
  }
  PressureArrays& arrays = ToPressureArrays(buffers);
  const bool is_scratch_given = ComputeIsScratchVector(arrays, kVolumeErrorVector, pressure.data());
  if (is_scratch_given || equations.blobs.data() != arrays.blobs.data()) {
    return BuildFailure(PressureError::kBadInput);
  }
  const EquationArrays& record = *equations.arrays;
  const auto blob_count = static_cast<std::uint32_t>(equations.blobs.size());
  double* shifts = arrays.solve_vectors[kVolumeErrorVector].data();
  // Steps: 1 the mean pressure of each kSealed blob, kept in `shifts`  2 the mean carried pressure  3 the shift of each
  // blob, mean carried minus mean pressure  4 write the shifts to the pressure and to the blobs
  if (const std::expected<void, PressureFailure> means =
          ApplyMeansOfSealedBlobs(equations, pressure.data(), false, arrays);
      !means.has_value()) {
    return means;
  }
  for (std::uint32_t blob = 0; blob < blob_count; ++blob) {
    shifts[blob] = arrays.group_totals.data()[blob];
  }
  if (const std::expected<void, PressureFailure> means =
          ApplyMeansOfSealedBlobs(equations, pressure.data(), true, arrays);
      !means.has_value()) {
    return means;
  }
  for (std::uint32_t blob = 0; blob < blob_count; ++blob) {
    if (equations.blobs[blob].blob_class != BlobClass::kSealed) {
      continue;
    }
    shifts[blob] = arrays.group_totals.data()[blob] - shifts[blob];
    if (!math::IsFinite(shifts[blob])) {
      return std::unexpected(
          ToEquationItemFailure(PressureError::kNotFinite, shifts[blob], equations.blobs[blob].first_cell_index.value)
      );
    }
  }
  for (std::uint32_t equation_index = 0; equation_index < record.equation_count; ++equation_index) {
    const CellEquation& equation = record.cell_equations[equation_index];
    if (equations.blobs[equation.blob_index].blob_class == BlobClass::kSealed) {
      pressure.data()[equation.cell_index.value] =
          pressure.data()[equation.cell_index.value] + shifts[equation.blob_index];
    }
  }
  for (std::uint32_t blob = 0; blob < blob_count; ++blob) {
    if (equations.blobs[blob].blob_class == BlobClass::kSealed) {
      arrays.blobs.data()[blob].pressure_offset = shifts[blob];
    }
  }
  return {};
}

}  // namespace fluidity::pressure
