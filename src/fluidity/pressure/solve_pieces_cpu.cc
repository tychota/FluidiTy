#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <span>
#include <utility>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/base/tree_sum.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/pressure/blob_group_totals.h"
#include "fluidity/pressure/block_sums.h"
#include "fluidity/pressure/cell_equation_math.h"
#include "fluidity/pressure/coupled_solve_pieces.h"
#include "fluidity/pressure/flow_imbalance.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_equations_steps.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_solve.h"
#include "fluidity/pressure/pressure_solve_internal.h"
#include "fluidity/pressure/solve_batches.h"
#include "fluidity/pressure/solve_pieces_steps.h"

#if defined(FLUIDITY_HAS_GPU)
#include <vector>

#include "fluidity/base/buffer_bytes.h"
#include "fluidity/base/ordered_sums.h"
#include "fluidity/base/run_on_call.h"
#include "fluidity/base/stable_order.h"
#include "fluidity/pressure/failure_mapping.h"
#include "fluidity/pressure/pressure_equations_gpu.h"
#include "fluidity/pressure/pressure_status_record.h"
#include "fluidity/pressure/solve_pieces_gpu.h"
#endif

// Reading guide for someone who knows C++ but not fluid simulation (details: pressure/flow_imbalance.h and
// pressure/coupled_solve_pieces.h).
//
// The pieces are the single operations of the pressure solve, each usable on its own by the joint solve of velocity and
// pressure: the volume error of each cell (m3/s: the flow that the velocities carry out of the cell, minus what the
// cell must lose), the own weight of each cell (m3/(Pa s)), the velocity after pressure of each face piece (m/s), and
// the check that accepts a solve. Besides the connections between cells they handle blocking-material faces (a moving
// material that holds a face), free solids (a solid that moves as one piece, pushed by the pressure) and sealed gas
// blobs (a closed air volume whose pressure follows its volume). Every piece checks its inputs before the first write,
// and every sum adds in a fixed order so the CPU and the GPU agree to the bit.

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

// For this file only: whether a processor can run in this build: the CPU always, the GPU only when GPU code is compiled
// in. Equations on the GPU exist only where the GPU could build them, so this is a guard, not a probe.
constexpr bool kIsGpuCodeCompiled =
#if defined(FLUIDITY_HAS_GPU)
    true;
#else
    false;
#endif

constexpr bool ComputeCanRunOn(RunOn run_on) {
  return run_on == RunOn::kCpu || kIsGpuCodeCompiled;
}

#if defined(FLUIDITY_HAS_GPU)
// For this file only: whether the equations' arrays are on the GPU, so the piece runs there.
bool ComputeIsOnGpu(const PressureEquations& equations) {
  return equations.arrays->run_on == RunOn::kGpu;
}
#endif

// For this file only: the checks every piece makes before it reads or writes: the equations are current, every array is
// bound to their grid version and block count, and the equations and every array are on one processor that can run.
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
  const RunOn run_on = equations.arrays->run_on;
  const bool is_every_array_on_one_processor = ComputeCanRunOn(run_on) && ((arrays.run_on() == run_on) && ...);
  if (!is_every_array_on_one_processor) {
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

// For this file only: the checks of a blob buffer, which holds one value for each sealed gas blob (entries [0,
// sealed_gas_blob_count)): it is not shorter than the count, and, when it is read or written, it is on the processor of
// the equations. kBadInput for a short buffer (magnitude its size), kRunOnCallFailed for another processor.
std::expected<void, PressureFailure>
CheckSealedGasBuffer(const PressureEquations& equations, const Buffer<double>& sealed_gas_buffer) {
  const std::size_t blob_count = equations.sealed_gas_blob_count;
  if (sealed_gas_buffer.size() < blob_count) {
    return BuildFailure(PressureError::kBadInput, static_cast<double>(sealed_gas_buffer.size()));
  }
  if (blob_count > 0 && sealed_gas_buffer.run_on() != equations.arrays->run_on) {
    return BuildFailure(PressureError::kRunOnCallFailed);
  }
  return {};
}

// For this file only: nothing is given: the forms of SolvePressure's arithmetic, which eliminate the material faces and
// the free solids.
const GivenMotion kNothingGiven;

// For this file only: the checks of one buffer of a coupled form that holds `count` values: it is not shorter than
// `count`, and, when it is read or written, it is on the processor of the equations. kBadInput for a short buffer
// (magnitude its size), kRunOnCallFailed for another processor.
std::expected<void, PressureFailure>
CheckCoupledBuffer(const PressureEquations& equations, const Buffer<double>& buffer, std::size_t count) {
  if (buffer.size() < count) {
    return BuildFailure(PressureError::kBadInput, static_cast<double>(buffer.size()));
  }
  if (count > 0 && buffer.run_on() != equations.arrays->run_on) {
    return BuildFailure(PressureError::kRunOnCallFailed);
  }
  return {};
}

// For this file only: the failure of the sealed gas blob `blob_index` whose step returned `error` with `magnitude`,
// at the blob's first cell.
std::unexpected<PressureFailure>
ToSealedGasFailure(const EquationArrays& record, std::uint32_t blob_index, PressureError error, double magnitude) {
  return std::unexpected(
      ToEquationItemFailure(error, magnitude, record.sealed_gas_blobs[blob_index].first_cell_index.value)
  );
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

// For this file only: the push of every connection, 0 at every other face place. A connection to a sealed gas blob has
// its far end at the blob's pressure in `sealed_gas_pressure` (Pa, by blob; null for equations with no blob).
std::expected<void, PressureFailure> ApplyPushes(
    const PressureEquations& equations,
    const grid::CellValues<double>& pressure,
    const double* sealed_gas_pressure,
    GivenTerms given_terms,
    grid::FaceValues<double>& push
) {
  const EquationArrays& record = *equations.arrays;
  ApplyFill(push.data(), ComputeFacePlaceCount(equations), 0.0);
  for (std::uint32_t index = 0; index < record.connection_count; ++index) {
    const CellConnection& connection = record.connections[index];
    const std::uint32_t gas_blob =
        record.sealed_gas_blob_count > 0 ? record.blob_of_connection[connection.face_piece_index.value] : kNoBlob;
    const PieceValue value = gas_blob == kNoBlob
        ? ComputePushOfConnection(record, pressure.data(), connection, equations.step_duration, given_terms)
        : ComputePushOfBlobConnection(
              record,
              pressure.data(),
              connection,
              sealed_gas_pressure[gas_blob],
              equations.step_duration,
              given_terms
          );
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

// For this file only: adds to `sums` (by cell place) the flow change of every blocking-material face, faces in
// input order: the face carries ComputeFlowChangeOfMaterialFace m3/s from its low end to its high end, so the low end
// loses it and the high end gains it. Without `given_velocity` the face's velocity after the solve is recovered from
// `pressure` (u_k - u = ComputeMaterialVelocityAfterPressure(0, dt A / m, p_low, p_high), an unsolved end at 0, so the
// face carries g (p_low - p_high)); with it (m/s, by face) the face's velocity is that one and `pressure` is not read.
// The build's flow_imbalance_before_pressure holds the part before pressure, A u - coverage_volume_rate.
void ApplyMaterialFaceFlowChanges(
    const EquationArrays& record,
    const double* pressure,
    const double* given_velocity,
    GivenTerms given_terms,
    double* sums
) {
  for (std::uint32_t face = 0; face < record.material_face_count; ++face) {
    const double flow_change = ComputeFlowChangeOfMaterialFace(record, face, pressure, given_velocity, given_terms);
    const std::uint32_t low = record.material_face_end_low[face];
    const std::uint32_t high = record.material_face_end_high[face];
    if (low != kNoEquation) {
      const std::uint32_t cell_place = record.cell_equations[low].cell_index.value;
      sums[cell_place] = sums[cell_place] - flow_change;
    }
    if (high != kNoEquation) {
      const std::uint32_t cell_place = record.cell_equations[high].cell_index.value;
      sums[cell_place] = sums[cell_place] + flow_change;
    }
  }
}

// For this file only: takes from `sums` (by cell place) the flow of the given free-solid motion at every push, in the
// order of the sorted pushes (ascending solid, then cell), so a cell with several pushes adds them by ascending solid:
// push . (xi - xi_before) with GivenTerms::kIncluded (xi_before is `given.free_solid_motion_before_pressure`), push .
// xi with kLeftOut (ComputeMotionFlowOfPush).
// Sign, the one that gives step 15's free-solid term +dt push^T G push in SolvePressure's operator: SolvePressure
// eliminates a solid as xi - xi_before = dt G P with P = the sum of push_e p_e, and its check subtracts push_e . dt G P
// from the volume error of the push's cell (error = b - A p). A cell's error therefore holds -push_e . (xi -
// xi_before), and with xi = xi_before + dt G P its dependence on the pressure is -dt push_e^T G push_e' p_e', which
// is the operator's +dt push^T G push on the left side.
void ApplyFreeSolidFlows(
    const PressureEquations& equations,
    const GivenMotion& given,
    GivenTerms given_terms,
    double* sums
) {
  const EquationArrays& record = *equations.arrays;
  const double* motion_before_pressure =
      given_terms == GivenTerms::kIncluded ? given.free_solid_motion_before_pressure : nullptr;
  for (const FreeSolidPush& push : equations.free_solid_pushes) {
    const std::uint32_t cell_place = record.cell_equations[push.equation_index].cell_index.value;
    sums[cell_place] =
        sums[cell_place] - ComputeMotionFlowOfPush(push, given.free_solid_motion, motion_before_pressure);
  }
}

// For this file only: adds g of every blocking-material face to the own weight (by cell place) of each solved end, in
// input order, not multiplied by any connection scale: the material's inertia is not a liquid face's. With
// `material_face_scale` (no unit, one per face) each face adds g x its scale instead, the joint solve's face_mass /
// velocity_diagonal; null: g itself, bit for bit.
void ApplyMaterialFaceWeights(const EquationArrays& record, const double* material_face_scale, double* own_weight) {
  for (std::uint32_t face = 0; face < record.material_face_count; ++face) {
    const double face_weight = record.material_face_coefficients[face].flow_per_pressure;
    const double weight = material_face_scale == nullptr ? face_weight : face_weight * material_face_scale[face];
    const std::uint32_t low = record.material_face_end_low[face];
    const std::uint32_t high = record.material_face_end_high[face];
    if (low != kNoEquation) {
      const std::uint32_t cell_place = record.cell_equations[low].cell_index.value;
      own_weight[cell_place] = own_weight[cell_place] + weight;
    }
    if (high != kNoEquation) {
      const std::uint32_t cell_place = record.cell_equations[high].cell_index.value;
      own_weight[cell_place] = own_weight[cell_place] + weight;
    }
  }
}

// For this file only: the volume error of every equation cell (m3/s) in `volume_error` (0 at every other cell place),
// as ComputeVolumeError defines it. The flow imbalance of a cell is kept in `volume_error` until the last step. With a
// `given` material velocity the faces' flow is that of the given velocity, with a given free-solid motion each push
// takes its flow from its cell (the forms with CoupledVelocities); a null pointer of `given` keeps the elimination.
// clang-tidy: the pressure and the velocity are two arrays of the call, named for what they hold.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
std::expected<void, PressureFailure> ApplyVolumeErrors(
    const PressureEquations& equations,
    const double* pressure,
    const double* velocity,
    GivenTerms given_terms,
    const GivenMotion& given,
    double* volume_error
) {
  const EquationArrays& record = *equations.arrays;
  // Steps: 1 each cell's flow imbalance (kIncluded: ApplyFlowImbalances; kLeftOut: the flow of the velocity through the
  // open areas of the connections only)  2 the flow of the blocking-material faces  3 the flow of the given free-solid
  // motion at each push  4 turn each cell's flow imbalance into its volume error.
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
  ApplyMaterialFaceFlowChanges(record, pressure, given.material_velocity, given_terms, volume_error);
  if (given.free_solid_motion != nullptr) {
    ApplyFreeSolidFlows(equations, given, given_terms, volume_error);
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

// For this file only: the volume error of every sealed gas blob (m3/s, by blob) in `volume_error` from the blob
// pressures in `sealed_gas_pressure` (Pa, by blob) and `velocity`, as ComputeSealedGasVolumeErrorOfBlob defines it.
// kBadInput at the blob's first cell for a blob pressure that is not finite. The cost of one call grows as blobs x
// connections, since ComputeSumOverBlobConnections scans the connection list for each blob; a scene with many sealed
// bubbles would build one list of connections for each blob once.
// clang-tidy: the pressure, the velocity and the error are three arrays of the call, named for what they hold.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
std::expected<void, PressureFailure> ApplySealedGasVolumeErrors(
    const PressureEquations& equations,
    const double* sealed_gas_pressure,
    const double* velocity,
    GivenTerms given_terms,
    double* volume_error
) {
  const EquationArrays& record = *equations.arrays;
  for (std::uint32_t blob = 0; blob < record.sealed_gas_blob_count; ++blob) {
    if (!math::IsFinite(sealed_gas_pressure[blob])) {
      return ToSealedGasFailure(record, blob, PressureError::kBadInput, sealed_gas_pressure[blob]);
    }
    const PieceValue error = ComputeSealedGasVolumeErrorOfBlob(
        record,
        blob,
        equations.step_duration,
        sealed_gas_pressure[blob],
        velocity,
        given_terms
    );
    if (error.error != PressureError::kNone) {
      return ToSealedGasFailure(record, blob, error.error, error.magnitude);
    }
    volume_error[blob] = error.value;
  }
  return {};
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// For this file only: the own weight of every equation cell (m3/(Pa s)) in `own_weight`, 0 at every other cell place,
// as ComputeOwnWeight defines it. `material_face_scale` is null or one scale for each blocking-material face.
std::expected<void, PressureFailure> ApplyOwnWeights(
    const PressureEquations& equations,
    const grid::FaceValues<double>* connection_scale,
    const double* material_face_scale,
    double* own_weight
) {
  const EquationArrays& record = *equations.arrays;
  const double* scale_values = connection_scale == nullptr ? nullptr : connection_scale->data();
  // Steps: 1 start each cell with its squeeze allowance  2 add each connection's term to its two cells, in ascending
  // face_piece_index  3 add g of each blocking-material face to its solved ends  4 check each cell's own weight
  ApplyFill(own_weight, ComputeCellPlaceCount(equations), 0.0);
  for (std::uint32_t equation_index = 0; equation_index < record.equation_count; ++equation_index) {
    const CellEquation& equation = record.cell_equations[equation_index];
    own_weight[equation.cell_index.value] = equation.squeeze_allowance;
  }
  for (std::uint32_t index = 0; index < record.connection_count; ++index) {
    const CellConnection& connection = record.connections[index];
    const PieceValue term = ComputeOwnWeightTermOfConnection(connection, scale_values);
    if (term.error != PressureError::kNone) {
      return ToConnectionFailure(term, connection);
    }
    ApplyTermToEnds(record, connection, term.value, own_weight);
  }
  ApplyMaterialFaceWeights(record, material_face_scale, own_weight);
  for (std::uint32_t equation_index = 0; equation_index < record.equation_count; ++equation_index) {
    const CellEquation& equation = record.cell_equations[equation_index];
    const PieceValue sum = ComputeCheckedSum(own_weight[equation.cell_index.value]);
    if (sum.error != PressureError::kNone) {
      return ToCellFailure(sum, equation);
    }
  }
  return {};
}

// For this file only: the carried pressure in every equation cell of `pressure`, 0 at every other cell place.
void ApplyStartPressures(const PressureEquations& equations, double* pressure) {
  const EquationArrays& record = *equations.arrays;
  ApplyFill(pressure, ComputeCellPlaceCount(equations), 0.0);
  for (std::uint32_t equation_index = 0; equation_index < record.equation_count; ++equation_index) {
    const CellEquation& equation = record.cell_equations[equation_index];
    pressure[equation.cell_index.value] = equation.carried_pressure;
  }
}

// For this file only: the solve vectors that CheckFlowImbalance and the blob means use as scratch (the names of the
// design: p 0, error 1, z 2, d 3, q 4, products 5, volume_error 6). Each holds one double per cell place.
// The right side of each equation, by equation index, on the CPU; on the GPU the rate of each cell, by cell place.
constexpr std::size_t kRightSideByEquationVector = 2;
constexpr std::size_t kRightSideSquareVector = 3;  // The square of the right side, by cell place.
constexpr std::size_t kSquaredErrorVector = 4;  // The square of the volume error, by cell place.
constexpr std::size_t kAbsoluteErrorVector = 5;  // The absolute volume error, by cell place.
// The volume error, by cell place; the shift of each blob, by blob.
constexpr std::size_t kVolumeErrorVector = kScratchSolveVector;
// The volume rate the free solids take out of each cell for the pressure passed, by cell place. Step 1 reads it and
// nothing else needs vector 3 before then (the squares of the right side are written in step 4).
constexpr std::size_t kFreeSolidOutflowVector = kRightSideSquareVector;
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
      && arrays.solve_vectors[kFreeSolidOutflowVector].size() >= cell_place_count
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

#if defined(FLUIDITY_HAS_GPU)
// For this file only: the failure of a GPU call that did not end as kDone. A launch asks for no memory, so no bytes are
// asked.
PressureFailure ToGpuFailure(RunOnCallStatus status) {
  return ToPressureFailure(ToBufferError(status), 0);
}

// For this file only: the failure of a buffer call, with `bytes` the bytes asked.
std::unexpected<PressureFailure> BuildBufferFailure(BufferError error, std::uint64_t bytes) {
  return std::unexpected(ToPressureFailure(error, bytes));
}

// For this file only: the result of a launch as a result of the stage.
std::expected<void, PressureFailure> CheckLaunch(RunOnCallStatus status) {
  if (status != RunOnCallStatus::kDone) {
    return std::unexpected(ToGpuFailure(status));
  }
  return {};
}

// For this file only: the total of the block partials of `values` on the GPU, as the CPU form below: one partial for
// each cell block in ascending place (WriteBlockPartialsOnGpu), then the tree over them (ComputeTotalOfBlocks reads the
// partials where they are).
std::expected<double, PressureFailure>
ComputeTotalOfCellValuesOnGpu(PressureArrays& arrays, const Buffer<double>& values, std::uint32_t block_count) {
  const std::uint64_t value_count = std::uint64_t{block_count} * static_cast<std::uint64_t>(grid::kCellPlacesPerBlock);
  if (values.size() < value_count || arrays.block_partials.size() < block_count || !arrays.sum_buffers.has_value()
      || static_cast<const void*>(&values) == static_cast<const void*>(&arrays.block_partials)) {
    return BuildFailure(PressureError::kBadInput);
  }
  if (const std::expected<void, PressureFailure> launched =
          CheckLaunch(WriteBlockPartialsOnGpu(values.data(), block_count, arrays.block_partials.data()));
      !launched.has_value()) {
    return std::unexpected(launched.error());
  }
  return ComputeTotalOfBlocks(arrays.block_partials, block_count, *arrays.sum_buffers);
}
#endif

// For this file only: the total of the block partials of `values` (one double per cell place) in the fixed order of
// design step 20: one partial for each cell block in ascending place, then math::TreeSum over the partials.
std::expected<double, PressureFailure>
ComputeTotalOfCellValues(PressureArrays& arrays, const Buffer<double>& values, std::uint32_t block_count) {
#if defined(FLUIDITY_HAS_GPU)
  if (values.run_on() == RunOn::kGpu) {
    return ComputeTotalOfCellValuesOnGpu(arrays, values, block_count);
  }
#endif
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

// For this file only: replaces group_totals[blob] of each kSealed blob by the volume-weighted mean of
// `values_by_cell_place` over the blob's cells (the sum of filled_volume x value over the blob's filled_volume), in Pa
// or the unit of the values. The other blobs' entries are left unspecified. kBadInput for a value that is not finite in
// a kSealed blob; kNotFinite for a mean that is not finite; kInternalFault for a blob without volume.
std::expected<void, PressureFailure> ApplyMeansOfSealedBlobs(
    const PressureEquations& equations,
    const double* values_by_cell_place,
    ValueSource value_source,
    PressureArrays& arrays
) {
  const EquationArrays& record = *equations.arrays;
  const auto blob_count = static_cast<std::uint32_t>(equations.blobs.size());
  for (std::uint32_t equation_index = 0; equation_index < record.equation_count; ++equation_index) {
    const PieceValue weighted = ComputeWeightedValueOfEquation(
        record,
        equations.blobs.data(),
        values_by_cell_place,
        equation_index,
        value_source
    );
    if (weighted.error != PressureError::kNone) {
      return ToCellFailure(weighted, record.cell_equations[equation_index]);
    }
  }
  const std::expected<void, PressureFailure> totals =
      ApplyGroupTotalsOfBlobs(arrays, record.equation_count, blob_count, [&](std::uint32_t equation_index) {
        return ComputeWeightedValueOfEquation(
                   record,
                   equations.blobs.data(),
                   values_by_cell_place,
                   equation_index,
                   value_source
        )
            .value;
      });
  if (!totals.has_value()) {
    return totals;
  }
  for (std::uint32_t blob = 0; blob < blob_count; ++blob) {
    const PressureBlob& entry = equations.blobs[blob];
    if (entry.blob_class != BlobClass::kSealed) {
      continue;
    }
    const PieceValue mean = ComputeMeanOfBlob(entry, arrays.group_totals.data()[blob]);
    if (mean.error != PressureError::kNone) {
      return std::unexpected(ToEquationItemFailure(mean.error, mean.magnitude, entry.first_cell_index.value));
    }
    arrays.group_totals.data()[blob] = mean.value;
  }
  return {};
}

}  // namespace

#if defined(FLUIDITY_HAS_GPU)
namespace {

// For this file only: the stages of one piece on the GPU: the arguments of the launches (one call) and the state, the
// status record and the failure, on the GPU: the buffers' own (`held_state`) when the call has buffers, so that nothing
// allocates in an iteration, else one of the call's own (`owned_state`).
struct GpuRun {
  SolveGpuCall call{};
  Buffer<SolveGpuState> owned_state;
  Buffer<SolveGpuState>* held_state = nullptr;
};

// For this file only: the state of `run`, held or owned.
Buffer<SolveGpuState>& StateOf(GpuRun& run) {
  return run.held_state != nullptr ? *run.held_state : run.owned_state;
}

// For this file only: the buffers' state of the solve pieces' launches, or null when the buffers have none.
Buffer<SolveGpuState>* FindHeldState(PressureArrays& arrays) {
  return arrays.solve_launch_state.size() >= 1 ? &arrays.solve_launch_state : nullptr;
}

// For this file only: the arguments every launch reads from the equations.
SolveGpuCall BuildGpuCall(const PressureEquations& equations) {
  SolveGpuCall call;
  call.arrays = *equations.arrays;
  call.blobs = equations.blobs.data();
  call.step_duration = equations.step_duration;
  return call;
}

// For this file only: the call and a state that starts a piece at no failure: the held state when the call has buffers,
// else a one-entry buffer of its own (a synchronizing allocation, which a solver that calls the pieces in every
// iteration avoids by calling the forms with buffers).
std::expected<GpuRun, PressureFailure>
BuildGpuRun(const PressureEquations& equations, Buffer<SolveGpuState>* held_state = nullptr) {
  GpuRun run;
  run.call = BuildGpuCall(equations);
  run.held_state = held_state;
  if (held_state == nullptr) {
    std::expected<Buffer<SolveGpuState>, BufferError> built = BuildBuffer<SolveGpuState>(RunOn::kGpu, 1);
    if (!built.has_value()) {
      return BuildBufferFailure(built.error(), kSolveGpuStateBytes);
    }
    run.owned_state = std::move(*built);
  }
  if (const std::expected<void, PressureFailure> started = CheckLaunch(ResetSolveStateOnGpu(StateOf(run).data()));
      !started.has_value()) {
    return std::unexpected(started.error());
  }
  return run;
}

// For this file only: reads the state of the call from the GPU. The copy waits for the GPU, so it also reports an error
// of the work before it.
std::expected<SolveGpuState, PressureFailure> ReadGpuState(const Buffer<SolveGpuState>& state) {
  SolveGpuState on_cpu;
  const std::expected<void, BufferError> read = ReadBuffer<SolveGpuState>(state, std::span(&on_cpu, 1));
  if (!read.has_value()) {
    return BuildBufferFailure(read.error(), kSolveGpuStateBytes);
  }
  return on_cpu;
}

// For this file only: one stage of a piece: `launch(call, state)` runs a launch whose items offer failure keys; when
// the status record holds a key, the same launch runs again with that key in the call, and the item that holds it
// writes its failure to the state, which is the failure of the stage. The smallest key is the CPU half's first failure,
// since the key orders by pass, then place. The launch of a stage writes only the entry of its own item, so running it
// twice changes no value that a successful stage keeps.
template <typename Launch>
std::expected<void, PressureFailure> ApplyStageOnGpu(GpuRun& run, Launch launch) {
  if (const std::expected<void, PressureFailure> started = CheckLaunch(ResetSolveStatusOnGpu(StateOf(run).data()));
      !started.has_value()) {
    return started;
  }
  run.call.write_key = kNoFailureKey;
  if (const std::expected<void, PressureFailure> offered = CheckLaunch(launch(run.call, StateOf(run).data()));
      !offered.has_value()) {
    return offered;
  }
  const std::expected<SolveGpuState, PressureFailure> offers = ReadGpuState(StateOf(run));
  if (!offers.has_value()) {
    return std::unexpected(offers.error());
  }
  const std::uint64_t failure_key = offers->status.failure_key;
  if (failure_key == kNoFailureKey) {
    return {};
  }
  if (failure_key == kInternalFaultFailureKey) {
    return BuildFailure(PressureError::kInternalFault);
  }
  run.call.write_key = failure_key;
  const std::expected<void, PressureFailure> written_launch = CheckLaunch(launch(run.call, StateOf(run).data()));
  run.call.write_key = kNoFailureKey;
  if (!written_launch.has_value()) {
    return written_launch;
  }
  const std::expected<SolveGpuState, PressureFailure> written = ReadGpuState(StateOf(run));
  if (!written.has_value()) {
    return std::unexpected(written.error());
  }
  return std::unexpected(written->failure);
}

// For this file only: the arrays of a piece are filled with 0 first, as the CPU half fills them, so a face or a cell
// that no item writes reads 0.
std::expected<void, PressureFailure> ApplyFillOnGpu(double* values, std::size_t count) {
  return CheckLaunch(FillDoublesOnGpu(values, count, 0.0));
}

std::expected<void, PressureFailure>
ComputeFaceInertiaOnGpuArrays(const PressureEquations& equations, grid::FaceValues<double>& face_inertia) {
  std::expected<GpuRun, PressureFailure> run = BuildGpuRun(equations);
  if (!run.has_value()) {
    return std::unexpected(run.error());
  }
  run->call.face_output = face_inertia.data();
  if (const std::expected<void, PressureFailure> filled =
          ApplyFillOnGpu(face_inertia.data(), ComputeFacePlaceCount(equations));
      !filled.has_value()) {
    return filled;
  }
  return ApplyStageOnGpu(*run, ApplyFaceInertiaOnGpu);
}

// For this file only: the push of every connection on the GPU. `gas_pressures` (GPU memory, Pa above the atmosphere, by
// blob) is null for equations with no sealed gas blob.
std::expected<void, PressureFailure> ComputePressurePushOnGpuArrays(
    const PressureEquations& equations,
    const grid::CellValues<double>& pressure,
    const double* gas_pressures,
    GivenTerms given_terms,
    grid::FaceValues<double>& push
) {
  std::expected<GpuRun, PressureFailure> run = BuildGpuRun(equations);
  if (!run.has_value()) {
    return std::unexpected(run.error());
  }
  run->call.pressure = pressure.data();
  run->call.gas_pressures = gas_pressures;
  run->call.given_terms = given_terms;
  run->call.face_output = push.data();
  if (const std::expected<void, PressureFailure> filled = ApplyFillOnGpu(push.data(), ComputeFacePlaceCount(equations));
      !filled.has_value()) {
    return filled;
  }
  return ApplyStageOnGpu(*run, ApplyPushOnGpu);
}

std::expected<void, PressureFailure> ApplyPressureOnGpuArrays(
    const PressureEquations& equations,
    const grid::CellValues<double>& pressure,
    grid::FaceValues<double>& velocity
) {
  std::expected<GpuRun, PressureFailure> run = BuildGpuRun(equations);
  if (!run.has_value()) {
    return std::unexpected(run.error());
  }
  run->call.pressure = pressure.data();
  run->call.face_output = velocity.data();
  return ApplyStageOnGpu(*run, ApplyPressureOnGpu);
}

std::expected<void, PressureFailure> ComputeFlowImbalanceOnGpuArrays(
    const PressureEquations& equations,
    const grid::FaceValues<double>& velocity,
    grid::CellValues<double>& flow_imbalance
) {
  std::expected<GpuRun, PressureFailure> run = BuildGpuRun(equations);
  if (!run.has_value()) {
    return std::unexpected(run.error());
  }
  run->call.velocity = velocity.data();
  run->call.cell_output = flow_imbalance.data();
  if (const std::expected<void, PressureFailure> filled =
          ApplyFillOnGpu(flow_imbalance.data(), ComputeCellPlaceCount(equations));
      !filled.has_value()) {
    return filled;
  }
  return ApplyStageOnGpu(*run, ApplyFlowImbalanceOnGpu);
}

// For this file only: the forms that sum over a sealed gas blob's connections have no buffers here to list them by blob
// again, and the build of the ladder overwrites that list, so their launches scan the connections as the CPU half does.
void ApplyScanOfBlobConnections(SolveGpuCall& call) {
  call.arrays.blob_connection_order = nullptr;
  call.arrays.blob_connection_starts = nullptr;
}

// For this file only: the volume error of every cell on the GPU, with the velocities of `given` (GPU memory), then, for
// equations with sealed gas blobs, of every blob's equation from `gas_pressures` into `gas_volume_errors` (GPU memory,
// by blob; both null for equations with no blob).
// clang-tidy: the pressure, the velocity and the blob arrays are named for what they hold.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
std::expected<void, PressureFailure> ComputeVolumeErrorOnGpuArrays(
    const PressureEquations& equations,
    const grid::CellValues<double>& pressure,
    const grid::FaceValues<double>& velocity,
    const GivenMotion& given,
    GivenTerms given_terms,
    grid::CellValues<double>& volume_error,
    const double* gas_pressures,
    double* gas_volume_errors
) {
  std::expected<GpuRun, PressureFailure> run = BuildGpuRun(equations);
  if (!run.has_value()) {
    return std::unexpected(run.error());
  }
  ApplyScanOfBlobConnections(run->call);
  run->call.pressure = pressure.data();
  run->call.velocity = velocity.data();
  run->call.given = given;
  run->call.given_terms = given_terms;
  run->call.cell_output = volume_error.data();
  if (const std::expected<void, PressureFailure> filled =
          ApplyFillOnGpu(volume_error.data(), ComputeCellPlaceCount(equations));
      !filled.has_value()) {
    return filled;
  }
  if (const std::expected<void, PressureFailure> cells = ApplyStageOnGpu(*run, ApplyVolumeErrorOnGpu);
      !cells.has_value()) {
    return cells;
  }
  if (equations.sealed_gas_blob_count == 0) {
    return {};
  }
  run->call.gas_pressures = gas_pressures;
  run->call.blob_output = gas_volume_errors;
  return ApplyStageOnGpu(*run, ApplySealedGasVolumeErrorsOnGpu);
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// For this file only: the own weight of every cell on the GPU, with the g of each face scaled by `material_face_scale`
// (GPU memory, by face; null: unscaled), then, for equations with sealed gas blobs, the own weight of every blob into
// `gas_own_weights` (GPU memory, by blob; null for equations with no blob).
std::expected<void, PressureFailure> ComputeOwnWeightOnGpuArrays(
    const PressureEquations& equations,
    const grid::FaceValues<double>* connection_scale,
    const double* material_face_scale,
    grid::CellValues<double>& own_weight,
    double* gas_own_weights
) {
  std::expected<GpuRun, PressureFailure> run = BuildGpuRun(equations);
  if (!run.has_value()) {
    return std::unexpected(run.error());
  }
  ApplyScanOfBlobConnections(run->call);
  run->call.connection_scale = connection_scale == nullptr ? nullptr : connection_scale->data();
  run->call.material_face_scale = material_face_scale;
  run->call.cell_output = own_weight.data();
  if (const std::expected<void, PressureFailure> filled =
          ApplyFillOnGpu(own_weight.data(), ComputeCellPlaceCount(equations));
      !filled.has_value()) {
    return filled;
  }
  if (const std::expected<void, PressureFailure> cells = ApplyStageOnGpu(*run, ApplyOwnWeightOnGpu);
      !cells.has_value()) {
    return cells;
  }
  if (equations.sealed_gas_blob_count == 0) {
    return {};
  }
  run->call.blob_output = gas_own_weights;
  return ApplyStageOnGpu(*run, ApplySealedGasOwnWeightsOnGpu);
}

// For this file only: the carried pressure of every cell on the GPU and, for equations with sealed gas blobs, of every
// blob into `gas_pressures` (GPU memory, by blob; null for equations with no blob).
std::expected<void, PressureFailure> ComputeStartPressureOnGpuArrays(
    const PressureEquations& equations,
    grid::CellValues<double>& pressure,
    double* gas_pressures
) {
  SolveGpuCall call = BuildGpuCall(equations);
  call.cell_output = pressure.data();
  call.blob_output = gas_pressures;
  if (const std::expected<void, PressureFailure> filled =
          ApplyFillOnGpu(pressure.data(), ComputeCellPlaceCount(equations));
      !filled.has_value()) {
    return filled;
  }
  if (const std::expected<void, PressureFailure> cells = CheckLaunch(WriteStartPressureOnGpu(call));
      !cells.has_value()) {
    return cells;
  }
  return CheckLaunch(WriteStartPressuresOfBlobsOnGpu(call));
}

std::expected<void, PressureFailure> ComputeWasSolvedOnGpuArrays(
    const PressureEquations& equations,
    grid::FaceValues<std::uint8_t>& was_solved,
    grid::CellValues<std::uint8_t>& cell_was_solved
) {
  SolveGpuCall call = BuildGpuCall(equations);
  call.face_marks = was_solved.data();
  call.cell_marks = cell_was_solved.data();
  if (const std::expected<void, PressureFailure> face_filled =
          CheckLaunch(FillBytesOnGpu(was_solved.data(), ComputeFacePlaceCount(equations), std::uint8_t{0}));
      !face_filled.has_value()) {
    return face_filled;
  }
  if (const std::expected<void, PressureFailure> cell_filled =
          CheckLaunch(FillBytesOnGpu(cell_was_solved.data(), ComputeCellPlaceCount(equations), std::uint8_t{0}));
      !cell_filled.has_value()) {
    return cell_filled;
  }
  return CheckLaunch(WriteWasSolvedOnGpu(call));
}

// For this file only: the checks of the values a coupled form is given, on the GPU, where one thread checks each value
// (the host cannot read them). Each fails as the CPU loop does, with the lowest failing item.
std::expected<void, PressureFailure>
CheckGivenMaterialVelocitiesOnGpuArrays(const PressureEquations& equations, const double* material_velocity) {
  std::expected<GpuRun, PressureFailure> run = BuildGpuRun(equations);
  if (!run.has_value()) {
    return std::unexpected(run.error());
  }
  run->call.given.material_velocity = material_velocity;
  return ApplyStageOnGpu(*run, CheckGivenMaterialVelocitiesOnGpu);
}

std::expected<void, PressureFailure>
CheckGivenMotionsOnGpuArrays(const PressureEquations& equations, const double* free_solid_motion) {
  std::expected<GpuRun, PressureFailure> run = BuildGpuRun(equations);
  if (!run.has_value()) {
    return std::unexpected(run.error());
  }
  run->call.given.free_solid_motion = free_solid_motion;
  return ApplyStageOnGpu(*run, CheckGivenMotionsOnGpu);
}

std::expected<void, PressureFailure>
CheckMaterialFaceScalesOnGpuArrays(const PressureEquations& equations, const double* material_face_scale) {
  std::expected<GpuRun, PressureFailure> run = BuildGpuRun(equations);
  if (!run.has_value()) {
    return std::unexpected(run.error());
  }
  run->call.material_face_scale = material_face_scale;
  return ApplyStageOnGpu(*run, CheckMaterialFaceScalesOnGpu);
}

// For this file only: the push of `pressure` on each blocking-material face and on each free solid on the GPU, into the
// two buffers (GPU memory): the faces first (one thread for each), then the solids by the per-group rule (one thread
// for each group of pushes writes its partials, one thread for each solid trees them and takes dt times each entry).
// The first two launches of the solids overwrite the free solids' group partials and push sums, the scratch of the
// solve.
std::expected<void, PressureFailure> ComputeCoupledPushOnGpuArrays(
    const PressureEquations& equations,
    const grid::CellValues<double>& pressure,
    Buffer<double>& blocking_material_push,
    Buffer<double>& free_solid_push
) {
  std::expected<GpuRun, PressureFailure> run = BuildGpuRun(equations);
  if (!run.has_value()) {
    return std::unexpected(run.error());
  }
  run->call.pressure = pressure.data();
  // Step 1: the push on each blocking-material face.
  run->call.material_face_output = blocking_material_push.data();
  if (const std::expected<void, PressureFailure> faces = ApplyStageOnGpu(*run, ApplyMaterialPushesOnGpu);
      !faces.has_value()) {
    return faces;
  }
  // Step 2: the push on each free solid: the group partials, the push sums, then dt times each entry.
  run->call.solid_output = free_solid_push.data();
  if (const std::expected<void, PressureFailure> partials = CheckLaunch(ApplyGroupPartialsOfSolidsOnGpu(run->call));
      !partials.has_value()) {
    return partials;
  }
  if (const std::expected<void, PressureFailure> sums = CheckLaunch(ApplyPushSumsOfSolidsOnGpu(run->call));
      !sums.has_value()) {
    return sums;
  }
  return ApplyStageOnGpu(*run, WriteSolidPushesOnGpu);
}

// For this file only: the velocity after `pressure` of each blocking-material face on the GPU, into the equations'
// scratch (GPU memory, one double for each face, made with the buffers), then read back to `velocity_after_pressure`
// (CPU memory) when every velocity is finite.
std::expected<void, PressureFailure> ComputeBlockingMaterialVelocitiesOnGpuArrays(
    const PressureEquations& equations,
    const grid::CellValues<double>& pressure,
    std::span<double> velocity_after_pressure
) {
  const std::size_t face_count = equations.arrays->material_face_count;
  if (face_count == 0) {
    return {};
  }
  std::expected<GpuRun, PressureFailure> run = BuildGpuRun(equations);
  if (!run.has_value()) {
    return std::unexpected(run.error());
  }
  run->call.pressure = pressure.data();
  run->call.material_face_output = equations.arrays->material_face_scratch;
  if (const std::expected<void, PressureFailure> computed = ApplyStageOnGpu(*run, ApplyMaterialVelocitiesOfFacesOnGpu);
      !computed.has_value()) {
    return computed;
  }
  const std::expected<void, BufferError> read = ReadBufferBytes(
      RunOn::kGpu,
      equations.arrays->material_face_scratch,
      face_count * sizeof(double),
      velocity_after_pressure.data()
  );
  if (!read.has_value()) {
    return BuildBufferFailure(read.error(), face_count * sizeof(double));
  }
  return {};
}

}  // namespace
#endif

namespace {

// For this file only: the checks of the given material velocities, for equations that hold blocking-material faces: the
// pointer is not null, the buffer is not shorter than the number of faces and on the equations' processor, and every
// value is finite (kBadInput, at the face's piece; on the GPU one thread checks each value and the lowest face fails).
std::expected<const double*, PressureFailure>
CheckGivenMaterialVelocities(const PressureEquations& equations, const Buffer<double>* material_velocity) {
  const EquationArrays& record = *equations.arrays;
  if (material_velocity == nullptr) {
    return BuildFailure(PressureError::kBadInput);
  }
  if (const std::expected<void, PressureFailure> sized =
          CheckCoupledBuffer(equations, *material_velocity, record.material_face_count);
      !sized.has_value()) {
    return std::unexpected(sized.error());
  }
#if defined(FLUIDITY_HAS_GPU)
  if (ComputeIsOnGpu(equations)) {
    if (const std::expected<void, PressureFailure> checked =
            CheckGivenMaterialVelocitiesOnGpuArrays(equations, material_velocity->data());
        !checked.has_value()) {
      return std::unexpected(checked.error());
    }
    return material_velocity->data();
  }
#endif
  for (std::uint32_t face = 0; face < record.material_face_count; ++face) {
    const double face_velocity = material_velocity->data()[face];
    if (!math::IsFinite(face_velocity)) {
      return std::unexpected(ToConnectionItemFailure(
          PressureError::kBadInput,
          face_velocity,
          record.material_faces[face].face_piece_index.value
      ));
    }
  }
  return material_velocity->data();
}

// For this file only: the checks of the free-solid motions, for equations that hold free solids: the pointer is not
// null, the buffer holds 6 numbers for each solid on the equations' processor, every number is finite (kBadInput, the
// value as magnitude; on the GPU one thread checks each value and the lowest entry fails), and the pushes the equations
// view are in range and in order (they are the caller's memory, read on the CPU on either processor).
std::expected<const double*, PressureFailure>
CheckGivenFreeSolidMotion(const PressureEquations& equations, const Buffer<double>* free_solid_motion) {
  const EquationArrays& record = *equations.arrays;
  const std::size_t motion_count = std::size_t{6} * record.free_solid_count;
  if (free_solid_motion == nullptr) {
    return BuildFailure(PressureError::kBadInput);
  }
  if (const std::expected<void, PressureFailure> sized =
          CheckCoupledBuffer(equations, *free_solid_motion, motion_count);
      !sized.has_value()) {
    return std::unexpected(sized.error());
  }
#if defined(FLUIDITY_HAS_GPU)
  if (ComputeIsOnGpu(equations)) {
    if (const std::expected<void, PressureFailure> checked =
            CheckGivenMotionsOnGpuArrays(equations, free_solid_motion->data());
        !checked.has_value()) {
      return std::unexpected(checked.error());
    }
  }
#endif
  if (record.run_on == RunOn::kCpu) {
    for (std::size_t entry = 0; entry < motion_count; ++entry) {
      if (!math::IsFinite(free_solid_motion->data()[entry])) {
        return BuildFailure(PressureError::kBadInput, free_solid_motion->data()[entry]);
      }
    }
  }
  if (const std::expected<void, PressureFailure> pushes_checked = CheckFreeSolidPushes(equations);
      !pushes_checked.has_value()) {
    return std::unexpected(pushes_checked.error());
  }
  return free_solid_motion->data();
}

// For this file only: the checks of the motion before pressure that GivenTerms::kIncluded reads: the equations hold 6
// numbers for each free solid and they are finite (kBadInput). The numbers are the input's own CPU memory, checked on
// the CPU on both processors. Returns them.
std::expected<std::span<const double>, PressureFailure> CheckMotionBeforePressure(const PressureEquations& equations) {
  const std::size_t motion_count = std::size_t{6} * equations.arrays->free_solid_count;
  const std::span<const double> before = equations.free_solid_motion_before_pressure;
  if (before.size() != motion_count) {
    return BuildFailure(PressureError::kBadInput, static_cast<double>(before.size()));
  }
  for (const double entry : before) {
    if (!math::IsFinite(entry)) {
      return BuildFailure(PressureError::kBadInput, entry);
    }
  }
  return before;
}

// For this file only: the checks of CoupledVelocities, before anything is written. The material velocities are needed
// when the equations hold blocking-material faces and the free-solid motions when they hold free solids; a null pointer
// with a count of 0 is accepted. With GivenTerms::kIncluded and free solids the equations' motion before pressure is
// needed too, and with kLeftOut it is not read. Returns the pointers the loops and the launches read; for equations on
// the GPU the motion before pressure is the array the build copied into the buffers.
std::expected<GivenMotion, PressureFailure>
CheckCoupledVelocities(const PressureEquations& equations, const CoupledVelocities& coupled, GivenTerms given_terms) {
  const EquationArrays& record = *equations.arrays;
  GivenMotion checked;
  if (record.material_face_count > 0) {
    const std::expected<const double*, PressureFailure> material =
        CheckGivenMaterialVelocities(equations, coupled.blocking_material_velocity);
    if (!material.has_value()) {
      return std::unexpected(material.error());
    }
    checked.material_velocity = *material;
  }
  if (record.free_solid_count == 0) {
    return checked;
  }
  const std::expected<const double*, PressureFailure> motion =
      CheckGivenFreeSolidMotion(equations, coupled.free_solid_motion);
  if (!motion.has_value()) {
    return std::unexpected(motion.error());
  }
  checked.free_solid_motion = *motion;
  if (given_terms == GivenTerms::kIncluded) {
    const std::expected<std::span<const double>, PressureFailure> before = CheckMotionBeforePressure(equations);
    if (!before.has_value()) {
      return std::unexpected(before.error());
    }
    checked.free_solid_motion_before_pressure = before->data();
#if defined(FLUIDITY_HAS_GPU)
    if (ComputeIsOnGpu(equations)) {
      // The build copied the same numbers into the buffers' array (6 numbers for each solid, checked above to be
      // there).
      checked.free_solid_motion_before_pressure = record.free_solids.motion_before_pressure;
    }
#endif
  }
  return checked;
}

// For this file only: the checks of the scale of the material faces in ComputeOwnWeight: null (no scale: g itself) or a
// buffer with one scale for each blocking-material face that is not shorter than the count, on the equations' processor
// and holding finite values that are not negative (kBadInput at the face's piece; on the GPU one thread checks each
// value and the lowest face fails). Returns the scales the loops and the launches read, or null for no scale.
std::expected<const double*, PressureFailure>
CheckMaterialFaceScale(const PressureEquations& equations, const Buffer<double>* material_face_scale) {
  const EquationArrays& record = *equations.arrays;
  if (material_face_scale == nullptr || record.material_face_count == 0) {
    return nullptr;
  }
  if (const std::expected<void, PressureFailure> sized =
          CheckCoupledBuffer(equations, *material_face_scale, record.material_face_count);
      !sized.has_value()) {
    return std::unexpected(sized.error());
  }
#if defined(FLUIDITY_HAS_GPU)
  if (ComputeIsOnGpu(equations)) {
    if (const std::expected<void, PressureFailure> checked =
            CheckMaterialFaceScalesOnGpuArrays(equations, material_face_scale->data());
        !checked.has_value()) {
      return std::unexpected(checked.error());
    }
    return material_face_scale->data();
  }
#endif
  for (std::uint32_t face = 0; face < record.material_face_count; ++face) {
    const double scale = material_face_scale->data()[face];
    if (!math::IsFinite(scale) || scale < 0.0) {
      return std::unexpected(
          ToConnectionItemFailure(PressureError::kBadInput, scale, record.material_faces[face].face_piece_index.value)
      );
    }
  }
  return material_face_scale->data();
}

}  // namespace

std::expected<void, PressureFailure>
ComputeFaceInertia(const PressureEquations& equations, grid::FaceValues<double>& face_inertia) {
  if (const std::expected<void, PressureFailure> checked = CheckEquationsAndArrays(equations, face_inertia);
      !checked.has_value()) {
    return checked;
  }
#if defined(FLUIDITY_HAS_GPU)
  if (ComputeIsOnGpu(equations)) {
    return ComputeFaceInertiaOnGpuArrays(equations, face_inertia);
  }
#endif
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
#if defined(FLUIDITY_HAS_GPU)
  if (ComputeIsOnGpu(equations)) {
    return ComputePressurePushOnGpuArrays(equations, pressure, nullptr, given_terms, push);
  }
#endif
  return ApplyPushes(equations, pressure, nullptr, given_terms, push);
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
#if defined(FLUIDITY_HAS_GPU)
  if (ComputeIsOnGpu(equations)) {
    return ApplyPressureOnGpuArrays(equations, pressure, velocity);
  }
#endif
  const EquationArrays& record = *equations.arrays;
  for (std::uint32_t index = 0; index < record.connection_count; ++index) {
    const CellConnection& connection = record.connections[index];
    const PieceValue velocity_out = ComputeVelocityAfterPressureOfConnection(
        record,
        pressure.data(),
        connection,
        equations.step_duration,
        velocity.data()[connection.face_piece_index.value]
    );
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
#if defined(FLUIDITY_HAS_GPU)
  if (ComputeIsOnGpu(equations)) {
    return ComputeFlowImbalanceOnGpuArrays(equations, velocity, flow_imbalance);
  }
#endif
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
#if defined(FLUIDITY_HAS_GPU)
  if (ComputeIsOnGpu(equations)) {
    return ComputeVolumeErrorOnGpuArrays(
        equations,
        pressure,
        velocity,
        kNothingGiven,
        given_terms,
        volume_error,
        nullptr,
        nullptr
    );
  }
#endif
  return ApplyVolumeErrors(
      equations,
      pressure.data(),
      velocity.data(),
      given_terms,
      kNothingGiven,
      volume_error.data()
  );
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
#if defined(FLUIDITY_HAS_GPU)
  if (ComputeIsOnGpu(equations)) {
    return ComputeOwnWeightOnGpuArrays(equations, connection_scale, nullptr, own_weight, nullptr);
  }
#endif
  return ApplyOwnWeights(equations, connection_scale, nullptr, own_weight.data());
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
#if defined(FLUIDITY_HAS_GPU)
  if (ComputeIsOnGpu(equations)) {
    return ComputeStartPressureOnGpuArrays(equations, pressure, nullptr);
  }
#endif
  ApplyStartPressures(equations, pressure.data());
  return {};
}

std::expected<void, PressureFailure> ComputePressurePush(
    const PressureEquations& equations,
    const grid::CellValues<double>& pressure,
    const Buffer<double>& sealed_gas_pressure,
    GivenTerms given_terms,
    grid::FaceValues<double>& push
) {
  if (const std::expected<void, PressureFailure> checked = CheckEquationsAndArrays(equations, pressure, push);
      !checked.has_value()) {
    return checked;
  }
  if (const std::expected<void, PressureFailure> checked = CheckSealedGasBuffer(equations, sealed_gas_pressure);
      !checked.has_value()) {
    return checked;
  }
#if defined(FLUIDITY_HAS_GPU)
  if (ComputeIsOnGpu(equations)) {
    return ComputePressurePushOnGpuArrays(
        equations,
        pressure,
        equations.sealed_gas_blob_count > 0 ? sealed_gas_pressure.data() : nullptr,
        given_terms,
        push
    );
  }
#endif
  return ApplyPushes(equations, pressure, sealed_gas_pressure.data(), given_terms, push);
}

std::expected<void, PressureFailure> ComputeVolumeError(
    const PressureEquations& equations,
    const grid::CellValues<double>& pressure,
    const Buffer<double>& sealed_gas_pressure,
    const grid::FaceValues<double>& velocity,
    GivenTerms given_terms,
    grid::CellValues<double>& volume_error,
    Buffer<double>& sealed_gas_volume_error
) {
  if (const std::expected<void, PressureFailure> checked =
          CheckEquationsAndArrays(equations, pressure, velocity, volume_error);
      !checked.has_value()) {
    return checked;
  }
  if (const std::expected<void, PressureFailure> checked = CheckSealedGasBuffer(equations, sealed_gas_pressure);
      !checked.has_value()) {
    return checked;
  }
  if (const std::expected<void, PressureFailure> checked = CheckSealedGasBuffer(equations, sealed_gas_volume_error);
      !checked.has_value()) {
    return checked;
  }
  const bool is_blob_buffer_aliased =
      equations.sealed_gas_blob_count > 0 && sealed_gas_volume_error.data() == sealed_gas_pressure.data();
  if (volume_error.data() == pressure.data() || is_blob_buffer_aliased) {
    return BuildFailure(PressureError::kBadInput);
  }
#if defined(FLUIDITY_HAS_GPU)
  if (ComputeIsOnGpu(equations)) {
    return ComputeVolumeErrorOnGpuArrays(
        equations,
        pressure,
        velocity,
        kNothingGiven,
        given_terms,
        volume_error,
        sealed_gas_pressure.data(),
        sealed_gas_volume_error.data()
    );
  }
#endif
  // Steps: 1 the volume error of every cell  2 the volume error of every sealed gas blob
  if (const std::expected<void, PressureFailure> cells = ApplyVolumeErrors(
          equations,
          pressure.data(),
          velocity.data(),
          given_terms,
          kNothingGiven,
          volume_error.data()
      );
      !cells.has_value()) {
    return cells;
  }
  return ApplySealedGasVolumeErrors(
      equations,
      sealed_gas_pressure.data(),
      velocity.data(),
      given_terms,
      sealed_gas_volume_error.data()
  );
}

std::expected<void, PressureFailure> ComputeVolumeError(
    const PressureEquations& equations,
    const grid::CellValues<double>& pressure,
    const Buffer<double>& sealed_gas_pressure,
    const grid::FaceValues<double>& velocity,
    CoupledVelocities coupled_velocities,
    GivenTerms given_terms,
    grid::CellValues<double>& volume_error,
    Buffer<double>& sealed_gas_volume_error
) {
  if (const std::expected<void, PressureFailure> checked =
          CheckEquationsAndArrays(equations, pressure, velocity, volume_error);
      !checked.has_value()) {
    return checked;
  }
  if (const std::expected<void, PressureFailure> checked = CheckSealedGasBuffer(equations, sealed_gas_pressure);
      !checked.has_value()) {
    return checked;
  }
  if (const std::expected<void, PressureFailure> checked = CheckSealedGasBuffer(equations, sealed_gas_volume_error);
      !checked.has_value()) {
    return checked;
  }
  const std::expected<GivenMotion, PressureFailure> given =
      CheckCoupledVelocities(equations, coupled_velocities, given_terms);
  if (!given.has_value()) {
    return std::unexpected(given.error());
  }
  const bool is_blob_buffer_aliased =
      equations.sealed_gas_blob_count > 0 && sealed_gas_volume_error.data() == sealed_gas_pressure.data();
  if (volume_error.data() == pressure.data() || is_blob_buffer_aliased) {
    return BuildFailure(PressureError::kBadInput);
  }
#if defined(FLUIDITY_HAS_GPU)
  if (ComputeIsOnGpu(equations)) {
    return ComputeVolumeErrorOnGpuArrays(
        equations,
        pressure,
        velocity,
        *given,
        given_terms,
        volume_error,
        sealed_gas_pressure.data(),
        sealed_gas_volume_error.data()
    );
  }
#endif
  // Steps: 1 the volume error of every cell, with the given material velocities and free-solid motions  2 the volume
  // error of every sealed gas blob
  if (const std::expected<void, PressureFailure> cells =
          ApplyVolumeErrors(equations, pressure.data(), velocity.data(), given_terms, *given, volume_error.data());
      !cells.has_value()) {
    return cells;
  }
  return ApplySealedGasVolumeErrors(
      equations,
      sealed_gas_pressure.data(),
      velocity.data(),
      given_terms,
      sealed_gas_volume_error.data()
  );
}

namespace {

// For this file only: the sum, over the pushes of one free solid (`solid_pushes`, sorted by equation), of the entry
// `entry` (0 to 5) of (force_per_pressure, torque_per_pressure) times the pressure of the push's cell (Pa, by cell
// place): the per-group rule of design step 20, one partial for each run of pushes in one cell block, in ascending push
// order, then math::TreeSumOf over the partials in ascending cell block. No array of partials is kept. The bits are
// those of the push sums of SolvePressure.
double ComputePushEntrySumOfSolid(
    const EquationArrays& record,
    std::span<const FreeSolidPush> solid_pushes,
    const double* pressure,
    int entry
) {
  constexpr auto kCellsPerBlock = static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  const auto block_of_push = [&record, solid_pushes](std::size_t push) {
    return record.cell_equations[solid_pushes[push].equation_index].cell_index.value / kCellsPerBlock;
  };
  // Step 1: the number of runs of one cell block.
  std::size_t partial_count = 0;
  for (std::size_t push = 0; push < solid_pushes.size(); ++push) {
    if (push == 0 || block_of_push(push) != block_of_push(push - 1)) {
      ++partial_count;
    }
  }
  // Step 2: the tree reads the partials in index order, so one cursor over the pushes serves every call.
  std::size_t next_push = 0;
  return math::TreeSumOf(partial_count, [&](std::size_t /*partial*/) {
    double partial_sum = 0.0;
    const std::uint32_t block_of_run = block_of_push(next_push);
    while (next_push < solid_pushes.size() && block_of_push(next_push) == block_of_run) {
      const FreeSolidPush& push = solid_pushes[next_push];
      const double pressure_of_cell = pressure[record.cell_equations[push.equation_index].cell_index.value];
      const double entry_per_pressure = ReadSixEntry(push.force_per_pressure, push.torque_per_pressure, entry);
      partial_sum = partial_sum + (entry_per_pressure * pressure_of_cell);
      ++next_push;
    }
    return partial_sum;
  });
}

}  // namespace

std::expected<void, PressureFailure> ComputeCoupledPush(
    const PressureEquations& equations,
    const grid::CellValues<double>& pressure,
    Buffer<double>& blocking_material_push,
    Buffer<double>& free_solid_push
) {
  if (const std::expected<void, PressureFailure> checked = CheckEquationsAndArrays(equations, pressure);
      !checked.has_value()) {
    return checked;
  }
  const EquationArrays& record = *equations.arrays;
  const std::size_t motion_count = std::size_t{6} * record.free_solid_count;
  if (const std::expected<void, PressureFailure> sized =
          CheckCoupledBuffer(equations, blocking_material_push, record.material_face_count);
      !sized.has_value()) {
    return sized;
  }
  if (const std::expected<void, PressureFailure> sized = CheckCoupledBuffer(equations, free_solid_push, motion_count);
      !sized.has_value()) {
    return sized;
  }
  if (const std::expected<void, PressureFailure> pushes_checked = CheckFreeSolidPushes(equations);
      !pushes_checked.has_value()) {
    return pushes_checked;
  }
  const std::span<const FreeSolidPush> pushes = equations.free_solid_pushes;
  const bool is_one_array =
      record.material_face_count > 0 && motion_count > 0 && blocking_material_push.data() == free_solid_push.data();
  if (is_one_array) {
    return BuildFailure(PressureError::kBadInput);
  }
#if defined(FLUIDITY_HAS_GPU)
  if (ComputeIsOnGpu(equations)) {
    return ComputeCoupledPushOnGpuArrays(equations, pressure, blocking_material_push, free_solid_push);
  }
#endif
  // Step 1: the push on each blocking-material face.
  for (std::uint32_t face = 0; face < record.material_face_count; ++face) {
    const double push = ComputePushOfMaterialFace(record, face, pressure.data(), equations.step_duration);
    if (!math::IsFinite(push)) {
      return std::unexpected(
          ToConnectionItemFailure(PressureError::kNotFinite, push, record.material_faces[face].face_piece_index.value)
      );
    }
    blocking_material_push.data()[face] = push;
  }
  // Step 2: the push on each free solid, the six entries of dt x the sum of push_e p_e by the per-group rule.
  std::size_t first_push = 0;
  for (std::uint32_t solid = 0; solid < record.free_solid_count; ++solid) {
    std::size_t end_push = first_push;
    while (end_push < pushes.size() && pushes[end_push].solid_index == solid) {
      ++end_push;
    }
    for (int entry = 0; entry < 6; ++entry) {
      const double entry_sum =
          ComputePushEntrySumOfSolid(record, pushes.subspan(first_push, end_push - first_push), pressure.data(), entry);
      const double solid_push = equations.step_duration * entry_sum;
      if (!math::IsFinite(solid_push)) {
        return BuildFailure(PressureError::kNotFinite, solid_push);
      }
      free_solid_push.data()[(std::size_t{6} * solid) + static_cast<std::size_t>(entry)] = solid_push;
    }
    first_push = end_push;
  }
  return {};
}

std::expected<void, PressureFailure> ComputeOwnWeight(
    const PressureEquations& equations,
    const grid::FaceValues<double>* connection_scale,
    grid::CellValues<double>& own_weight,
    Buffer<double>& sealed_gas_own_weight
) {
  return ComputeOwnWeight(equations, connection_scale, nullptr, own_weight, sealed_gas_own_weight);
}

std::expected<void, PressureFailure> ComputeOwnWeight(
    const PressureEquations& equations,
    const grid::FaceValues<double>* connection_scale,
    const Buffer<double>* material_face_scale,
    grid::CellValues<double>& own_weight,
    Buffer<double>& sealed_gas_own_weight
) {
  const std::expected<void, PressureFailure> checked = connection_scale == nullptr
      ? CheckEquationsAndArrays(equations, own_weight)
      : CheckEquationsAndArrays(equations, own_weight, *connection_scale);
  if (!checked.has_value()) {
    return checked;
  }
  if (const std::expected<void, PressureFailure> sized = CheckSealedGasBuffer(equations, sealed_gas_own_weight);
      !sized.has_value()) {
    return sized;
  }
  const std::expected<const double*, PressureFailure> face_scale_values =
      CheckMaterialFaceScale(equations, material_face_scale);
  if (!face_scale_values.has_value()) {
    return std::unexpected(face_scale_values.error());
  }
#if defined(FLUIDITY_HAS_GPU)
  if (ComputeIsOnGpu(equations)) {
    return ComputeOwnWeightOnGpuArrays(
        equations,
        connection_scale,
        *face_scale_values,
        own_weight,
        equations.sealed_gas_blob_count > 0 ? sealed_gas_own_weight.data() : nullptr
    );
  }
#endif
  // Steps: 1 the own weight of every cell (it checks each scale at a connection, the blobs' ones included)  2 the own
  // weight of every sealed gas blob
  if (const std::expected<void, PressureFailure> cells =
          ApplyOwnWeights(equations, connection_scale, *face_scale_values, own_weight.data());
      !cells.has_value()) {
    return cells;
  }
  const EquationArrays& record = *equations.arrays;
  const double* scale_values = connection_scale == nullptr ? nullptr : connection_scale->data();
  for (std::uint32_t blob = 0; blob < record.sealed_gas_blob_count; ++blob) {
    const PieceValue weight = ComputeSealedGasOwnWeightOfBlob(record, blob, equations.step_duration, scale_values);
    if (weight.error != PressureError::kNone) {
      return ToSealedGasFailure(record, blob, weight.error, weight.magnitude);
    }
    sealed_gas_own_weight.data()[blob] = weight.value;
  }
  return {};
}

std::expected<void, PressureFailure> ComputeStartPressure(
    const PressureEquations& equations,
    grid::CellValues<double>& pressure,
    Buffer<double>& sealed_gas_pressure
) {
  if (const std::expected<void, PressureFailure> checked = CheckEquationsAndArrays(equations, pressure);
      !checked.has_value()) {
    return checked;
  }
  if (const std::expected<void, PressureFailure> sized = CheckSealedGasBuffer(equations, sealed_gas_pressure);
      !sized.has_value()) {
    return sized;
  }
#if defined(FLUIDITY_HAS_GPU)
  if (ComputeIsOnGpu(equations)) {
    return ComputeStartPressureOnGpuArrays(
        equations,
        pressure,
        equations.sealed_gas_blob_count > 0 ? sealed_gas_pressure.data() : nullptr
    );
  }
#endif
  ApplyStartPressures(equations, pressure.data());
  const EquationArrays& record = *equations.arrays;
  for (std::uint32_t blob = 0; blob < record.sealed_gas_blob_count; ++blob) {
    sealed_gas_pressure.data()[blob] = record.sealed_gas_blobs[blob].pressure_above_atmosphere;
  }
  return {};
}

std::expected<void, PressureFailure> ComputeBlockingMaterialVelocities(
    const PressureEquations& equations,
    const grid::CellValues<double>& pressure,
    std::span<double> velocity_after_pressure
) {
  if (const std::expected<void, PressureFailure> checked = CheckEquationsAndArrays(equations, pressure);
      !checked.has_value()) {
    return checked;
  }
  const EquationArrays& record = *equations.arrays;
  if (velocity_after_pressure.size() != record.material_face_count) {
    return BuildFailure(PressureError::kBadInput, static_cast<double>(velocity_after_pressure.size()));
  }
#if defined(FLUIDITY_HAS_GPU)
  if (ComputeIsOnGpu(equations)) {
    return ComputeBlockingMaterialVelocitiesOnGpuArrays(equations, pressure, velocity_after_pressure);
  }
#endif
  for (std::uint32_t face = 0; face < record.material_face_count; ++face) {
    const double face_velocity = ComputeMaterialVelocityOfFace(record, face, pressure.data());
    if (!math::IsFinite(face_velocity)) {
      return std::unexpected(ToConnectionItemFailure(
          PressureError::kNotFinite,
          face_velocity,
          record.material_faces[face].face_piece_index.value
      ));
    }
    velocity_after_pressure[face] = face_velocity;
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
#if defined(FLUIDITY_HAS_GPU)
  if (ComputeIsOnGpu(equations)) {
    return ComputeWasSolvedOnGpuArrays(equations, was_solved, cell_was_solved);
  }
#endif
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

// For this file only: the volume error of every equation cell and then its rate, the worst one (the lowest cell place
// among equal rates, since the cells ascend and only a larger rate replaces it) and whether any cell is above its
// limit. Fills the volume error, the absolute and the squared volume error of every cell place (0 where there is no
// equation).
// clang-tidy: the velocity and the free solid outflow are two arrays of the call, named for what they hold.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
std::expected<CellRates, PressureFailure> ComputeRatesOfCellsOnCpu(
    const PressureEquations& equations,
    const double* pressure,
    const double* velocity,
    const double* free_solid_outflow_rate,
    const GivenMotion& given,
    const SolveSettings& settings,
    const ErrorScratch& scratch
) {
  const EquationArrays& record = *equations.arrays;
  // Step 1: the volume error of every cell, from `velocity` and `pressure` only, less the volume the free solids'
  // motion takes out of the cell (m3/s) when the caller gives it (null: the equations hold no free solid).
  if (const std::expected<void, PressureFailure> applied =
          ApplyVolumeErrors(equations, pressure, velocity, GivenTerms::kIncluded, given, scratch.volume_error);
      !applied.has_value()) {
    return std::unexpected(applied.error());
  }
  if (free_solid_outflow_rate != nullptr) {
    for (std::uint32_t equation_index = 0; equation_index < record.equation_count; ++equation_index) {
      const std::uint32_t cell_place = record.cell_equations[equation_index].cell_index.value;
      scratch.volume_error[cell_place] = scratch.volume_error[cell_place] - free_solid_outflow_rate[cell_place];
      if (!math::IsFinite(scratch.volume_error[cell_place])) {
        return std::unexpected(
            ToEquationItemFailure(PressureError::kNotFinite, scratch.volume_error[cell_place], cell_place)
        );
      }
    }
  }
  // Step 2: the terms of each cell, the worst cell and whether a cell is above its limit.
  const std::size_t cell_place_count = ComputeCellPlaceCount(equations);
  ApplyFill(scratch.absolute_error, cell_place_count, 0.0);
  ApplyFill(scratch.squared_error, cell_place_count, 0.0);
  CellRates rates;
  for (std::uint32_t equation_index = 0; equation_index < record.equation_count; ++equation_index) {
    const CellEquation& equation = record.cell_equations[equation_index];
    const std::uint32_t cell_place = equation.cell_index.value;
    const CellErrorTerms terms =
        ComputeErrorTermsOfEquation(equation, scratch.volume_error[cell_place], settings.max_volume_error_rate);
    if (terms.error != PressureError::kNone) {
      return std::unexpected(ToEquationItemFailure(terms.error, terms.magnitude, cell_place));
    }
    scratch.absolute_error[cell_place] = terms.absolute_error;
    scratch.squared_error[cell_place] = terms.squared_error;
    if (rates.report.worst_cell_index.value == grid::kNoIndex || terms.rate > rates.report.max_volume_error_rate) {
      rates.report.max_volume_error_rate = terms.rate;
      rates.report.worst_cell_index = equation.cell_index;
    }
    if (terms.is_above_limit) {
      rates.is_any_above_limit = true;
    }
  }
  return rates;
}
// NOLINTEND(bugprone-easily-swappable-parameters)

#if defined(FLUIDITY_HAS_GPU)
// clang-tidy: the pressure and the velocity are two arrays of the call, named for what they hold.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// For this file only: the same two steps on the GPU, with the velocities of `given` (GPU memory) in the cells' volume
// errors. The volume error of each cell (ApplyVolumeErrorAt, a gather), then
// the terms of each cell (ApplyErrorTermsAt) with the rate kept in solve vector 2; the largest rate is the largest of
// one maximum for each cell block (exact in any order), and the worst cell is the lowest cell place that holds it.
std::expected<CellRates, PressureFailure> ComputeRatesOfCellsOnGpu(
    const PressureEquations& equations,
    const double* pressure,
    const double* velocity,
    const double* free_solid_outflow_rate,
    const GivenMotion& given,
    const SolveSettings& settings,
    PressureArrays& arrays,
    const ErrorScratch& scratch
) {
  const std::size_t cell_place_count = ComputeCellPlaceCount(equations);
  const std::uint32_t block_count = equations.arrays->cell_block_count;
  double* rate = arrays.solve_vectors[kRightSideByEquationVector].data();
  std::expected<GpuRun, PressureFailure> run = BuildGpuRun(equations, FindHeldState(arrays));
  if (!run.has_value()) {
    return std::unexpected(run.error());
  }
  run->call.pressure = pressure;
  run->call.velocity = velocity;
  run->call.given = given;
  run->call.given_terms = GivenTerms::kIncluded;
  run->call.cell_output = scratch.volume_error;
  run->call.max_volume_error_rate = settings.max_volume_error_rate;
  for (double* filled : {scratch.volume_error, scratch.absolute_error, scratch.squared_error, rate}) {
    if (const std::expected<void, PressureFailure> zeroed = ApplyFillOnGpu(filled, cell_place_count);
        !zeroed.has_value()) {
      return std::unexpected(zeroed.error());
    }
  }
  // Step 1: the volume error of every cell.
  if (const std::expected<void, PressureFailure> applied = ApplyStageOnGpu(*run, ApplyVolumeErrorOnGpu);
      !applied.has_value()) {
    return std::unexpected(applied.error());
  }
  // The volume the free solids' motion takes out of each cell, when the equations hold a free solid.
  if (free_solid_outflow_rate != nullptr) {
    run->call.values = free_solid_outflow_rate;
    if (const std::expected<void, PressureFailure> reduced = ApplyStageOnGpu(*run, ApplyOutflowToVolumeErrorOnGpu);
        !reduced.has_value()) {
      return std::unexpected(reduced.error());
    }
  }
  // Step 2: the terms of each cell and whether a cell is above its limit.
  run->call.values = scratch.volume_error;
  run->call.terms = {.rate = rate, .absolute_error = scratch.absolute_error, .squared_error = scratch.squared_error};
  if (const std::expected<void, PressureFailure> termed = ApplyStageOnGpu(*run, ApplyErrorTermsOnGpu);
      !termed.has_value()) {
    return std::unexpected(termed.error());
  }
  if (!arrays.sum_buffers.has_value()) {
    return BuildFailure(PressureError::kBadInput);
  }
  if (const std::expected<void, PressureFailure> maxima =
          CheckLaunch(WriteBlockLargestOnGpu(rate, block_count, arrays.block_partials.data()));
      !maxima.has_value()) {
    return std::unexpected(maxima.error());
  }
  const std::expected<double, BufferError> largest =
      ComputeLargestMagnitude(arrays.block_partials, block_count, *arrays.sum_buffers);
  if (!largest.has_value()) {
    return BuildBufferFailure(largest.error(), 0);
  }
  run->call.values = rate;
  if (const std::expected<void, PressureFailure> worst =
          CheckLaunch(ApplyWorstCellOnGpu(run->call, *largest, StateOf(*run).data()));
      !worst.has_value()) {
    return std::unexpected(worst.error());
  }
  const std::expected<SolveGpuState, PressureFailure> found = ReadGpuState(StateOf(*run));
  if (!found.has_value()) {
    return std::unexpected(found.error());
  }
  CellRates rates;
  rates.report.max_volume_error_rate = *largest;
  rates.report.worst_cell_index = {.value = found->worst_cell_place};
  rates.is_any_above_limit = found->is_any_above_limit != 0;
  return rates;
}
// NOLINTEND(bugprone-easily-swappable-parameters)
#endif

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

#if defined(FLUIDITY_HAS_GPU)
// For this file only: the 2-norm of the right sides on the GPU: the square of each equation's right side, gathered over
// its connections (ApplyRightSideSquareAt), summed through the cell blocks and the tree.
std::expected<double, PressureFailure>
ComputeNormOfRightSidesOnGpu(const PressureEquations& equations, PressureArrays& arrays) {
  std::expected<GpuRun, PressureFailure> run = BuildGpuRun(equations, FindHeldState(arrays));
  if (!run.has_value()) {
    return std::unexpected(run.error());
  }
  double* right_side_square = arrays.solve_vectors[kRightSideSquareVector].data();
  run->call.cell_output = right_side_square;
  if (const std::expected<void, PressureFailure> zeroed =
          ApplyFillOnGpu(right_side_square, ComputeCellPlaceCount(equations));
      !zeroed.has_value()) {
    return std::unexpected(zeroed.error());
  }
  if (const std::expected<void, PressureFailure> squared = ApplyStageOnGpu(*run, ApplyRightSideSquaresOnGpu);
      !squared.has_value()) {
    return std::unexpected(squared.error());
  }
  const std::expected<double, PressureFailure> square_sum = ComputeTotalOfCellValues(
      arrays,
      arrays.solve_vectors[kRightSideSquareVector],
      equations.arrays->cell_block_count
  );
  if (!square_sum.has_value()) {
    return std::unexpected(square_sum.error());
  }
  return std::sqrt(*square_sum);
}
#endif

// For this file only: the 2-norm of the right sides of the equations (m3/s), as ComputeRightHandSideOfRow gives them,
// built in one pass over the connections.
std::expected<double, PressureFailure>
ComputeNormOfRightSides(const PressureEquations& equations, PressureArrays& arrays) {
#if defined(FLUIDITY_HAS_GPU)
  if (ComputeIsOnGpu(equations)) {
    return ComputeNormOfRightSidesOnGpu(equations, arrays);
  }
#endif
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
    if (record.sealed_gas_blob_count > 0) {
      right_side[equation_index] = right_side[equation_index] + ComputeSealedGasRightSideOfCell(record, equation_index);
    }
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

#if defined(FLUIDITY_HAS_GPU)
// For this file only: the means of the kSealed blobs on the GPU, left in `totals[blob]` (the other blobs' entries are
// unspecified): the failures of the values first (CheckWeightedValueAt), then the equations listed by blob with
// the launches of the equations' build (a stable grouping by blob, the run flags and their prefix sum), one partial for
// each run of a blob in one cell block that sums filled_volume x value straight from `values_by_cell_place` or the
// carried pressure, a tree over a blob's partials (the layout of ApplyGroupTotalsOfBlobs), then the mean of each
// kSealed blob (ApplyMeanOfBlobAt). It writes no solve vector and holds no array of weighted values; it overwrites
// connection_offsets, equation_blob_destinations, equation_blob_order, first_partial_of_group, block_partials and
// the order buffers.
std::expected<void, PressureFailure> ApplyMeansOfSealedBlobsOnGpu(
    const PressureEquations& equations,
    const double* values_by_cell_place,
    ValueSource value_source,
    PressureArrays& arrays,
    double* totals
) {
  const EquationArrays& record = *equations.arrays;
  const auto blob_count = static_cast<std::uint32_t>(equations.blobs.size());
  if (!arrays.order_buffers.has_value()) {
    return BuildFailure(PressureError::kBadInput);
  }
  std::expected<GpuRun, PressureFailure> run = BuildGpuRun(equations, FindHeldState(arrays));
  if (!run.has_value()) {
    return std::unexpected(run.error());
  }
  run->call.values = values_by_cell_place;
  run->call.value_source = value_source;
  if (const std::expected<void, PressureFailure> weighed = ApplyStageOnGpu(*run, CheckWeightedValuesOnGpu);
      !weighed.has_value()) {
    return weighed;
  }
  if (record.equation_count > 0 && blob_count > 0) {
    const EquationGpuWork work = {
        .cell_equations = arrays.cell_equations.data(),
        .run_index = arrays.connection_offsets.data(),
        .blob_destinations = arrays.equation_blob_destinations.data(),
        .blob_order = arrays.equation_blob_order.data(),
        .first_of_group = arrays.first_partial_of_group.data(),
        .blobs = arrays.blobs.data(),
        .values = nullptr,
        .run_partials = arrays.block_partials.data(),
        .totals = totals,
    };
    if (const std::expected<void, PressureFailure> keyed =
            CheckLaunch(WriteBlobDestinationsOnGpu(work, record.equation_count));
        !keyed.has_value()) {
      return keyed;
    }
    if (const std::expected<void, BufferError> grouped = BuildGroupsByDestination(
            arrays.equation_blob_destinations,
            record.equation_count,
            blob_count,
            arrays.first_partial_of_group,
            arrays.equation_blob_order,
            *arrays.order_buffers
        );
        !grouped.has_value()) {
      return BuildBufferFailure(grouped.error(), 0);
    }
    if (const std::expected<void, PressureFailure> marked = CheckLaunch(MarkBlobRunsOnGpu(work, record.equation_count));
        !marked.has_value()) {
      return marked;
    }
    if (const std::expected<void, BufferError> summed = ComputeExclusivePrefixSum(
            arrays.connection_offsets,
            record.equation_count,
            arrays.connection_offsets,
            *arrays.order_buffers
        );
        !summed.has_value()) {
      return BuildBufferFailure(summed.error(), 0);
    }
    if (const std::expected<void, PressureFailure> totalled =
            CheckLaunch(ApplyWeightedBlobTotalsOnGpu(run->call, work, record.equation_count, blob_count));
        !totalled.has_value()) {
      return totalled;
    }
  }
  run->call.blob_output = totals;
  return ApplyStageOnGpu(*run, [blob_count](const SolveGpuCall& call, SolveGpuState* state) {
    return ApplyMeansOfBlobsOnGpu(call, blob_count, state);
  });
}

// For this file only: ApplyZeroMeanToSealedBlobs on the GPU: the means of the kSealed blobs in group_totals, then each
// kSealed equation's value less its blob's mean.
std::expected<void, PressureFailure> ApplyZeroMeanToSealedBlobsOnGpuArrays(
    const PressureEquations& equations,
    grid::CellValues<double>& values,
    PressureArrays& arrays
) {
  if (const std::expected<void, PressureFailure> means = ApplyMeansOfSealedBlobsOnGpu(
          equations,
          values.data(),
          ValueSource::kGivenValues,
          arrays,
          arrays.group_totals.data()
      );
      !means.has_value()) {
    return means;
  }
  SolveGpuCall call = BuildGpuCall(equations);
  call.blob_values = arrays.group_totals.data();
  call.cell_output = values.data();
  return CheckLaunch(ApplyMeanRemovalOnGpu(call));
}

// For this file only: ApplyPressureOffset on the GPU: the mean pressure of each kSealed blob in solve vector 6 (the
// shifts), the mean carried pressure in group_totals, the shift of each blob, the shift added to each kSealed
// equation's pressure and written to the blob's pressure_offset.
std::expected<void, PressureFailure> ApplyPressureOffsetOnGpuArrays(
    const PressureEquations& equations,
    grid::CellValues<double>& pressure,
    PressureArrays& arrays
) {
  double* shifts = arrays.solve_vectors[kVolumeErrorVector].data();
  const auto blob_count = static_cast<std::uint32_t>(equations.blobs.size());
  if (const std::expected<void, PressureFailure> pressure_means =
          ApplyMeansOfSealedBlobsOnGpu(equations, pressure.data(), ValueSource::kGivenValues, arrays, shifts);
      !pressure_means.has_value()) {
    return pressure_means;
  }
  if (const std::expected<void, PressureFailure> carried_means = ApplyMeansOfSealedBlobsOnGpu(
          equations,
          pressure.data(),
          ValueSource::kCarriedPressure,
          arrays,
          arrays.group_totals.data()
      );
      !carried_means.has_value()) {
    return carried_means;
  }
  std::expected<GpuRun, PressureFailure> run = BuildGpuRun(equations, FindHeldState(arrays));
  if (!run.has_value()) {
    return std::unexpected(run.error());
  }
  run->call.blob_values = arrays.group_totals.data();
  run->call.blob_output = shifts;
  if (const std::expected<void, PressureFailure> offsets = ApplyStageOnGpu(
          *run,
          [blob_count](const SolveGpuCall& call, SolveGpuState* state) {
            return ApplyOffsetsOfBlobsOnGpu(call, blob_count, state);
          }
      );
      !offsets.has_value()) {
    return offsets;
  }
  SolveGpuCall call = BuildGpuCall(equations);
  call.blob_values = shifts;
  call.cell_output = pressure.data();
  call.blobs_to_write = arrays.blobs.data();
  if (const std::expected<void, PressureFailure> added = CheckLaunch(ApplyOffsetOnGpu(call)); !added.has_value()) {
    return added;
  }
  return CheckLaunch(WriteBlobOffsetsOnGpu(call, blob_count));
}
#endif

// For this file only: what the pass over the sealed gas blobs of CheckFlowImbalance found.
struct SealedGasRates {
  double max_rate = 0;  // 1/s, the largest |volume error| of a blob's equation over its gas_volume; 0 without blobs.
  grid::CellPlaceIndex worst_cell_index{.value = grid::kNoIndex};  // The first cell of the blob of the largest rate.
  bool is_any_above_limit = false;  // A blob has |volume_error| above max_volume_error_rate x its gas_volume.
};

// For this file only: the equation of every sealed gas blob after the solve (step 21): the blob's pressure
// recovered from `pressure` (ComputeSealedGasPressureOfBlob), or read from `given_sealed_gas_pressure` (Pa, by blob;
// null: recover it), and the volume error of its equation from `velocity` (ComputeSealedGasEquationOfBlob), the worst
// rate (the lowest blob among equal rates) and whether a blob is above its limit. The CPU half of the pass; the GPU
// half is ComputeRatesOfSealedGasBlobsOnGpu. clang-tidy: the pressure and the velocity are two arrays of the call,
// named for what they hold. NOLINTBEGIN(bugprone-easily-swappable-parameters)
std::expected<SealedGasRates, PressureFailure> ComputeRatesOfSealedGasBlobs(
    const PressureEquations& equations,
    const double* pressure,
    const double* given_sealed_gas_pressure,
    const double* velocity,
    const SolveSettings& settings
) {
  const EquationArrays& record = *equations.arrays;
  SealedGasRates rates;
  for (std::uint32_t blob = 0; blob < record.sealed_gas_blob_count; ++blob) {
    const std::uint32_t first_cell_place = record.sealed_gas_blobs[blob].first_cell_index.value;
    const double gas_pressure = given_sealed_gas_pressure == nullptr
        ? ComputeSealedGasPressureOfBlob(record, blob, pressure)
        : given_sealed_gas_pressure[blob];
    if (!math::IsFinite(gas_pressure)) {
      const PressureError error =
          given_sealed_gas_pressure == nullptr ? PressureError::kNotFinite : PressureError::kBadInput;
      return std::unexpected(ToEquationItemFailure(error, gas_pressure, first_cell_place));
    }
    const SealedGasEquationResult blob_equation =
        ComputeSealedGasEquationOfBlob(record, blob, equations.step_duration, gas_pressure, velocity);
    if (blob_equation.error != PressureError::kNone) {
      return std::unexpected(ToEquationItemFailure(blob_equation.error, blob_equation.magnitude, first_cell_place));
    }
    if (blob == 0 || blob_equation.rate > rates.max_rate) {
      rates.max_rate = blob_equation.rate;
      rates.worst_cell_index = {.value = first_cell_place};
    }
    const double limit = settings.max_volume_error_rate * record.sealed_gas_blobs[blob].gas_volume;
    if (ComputeAbsoluteVolumeError(blob_equation.volume_error) > limit) {
      rates.is_any_above_limit = true;
    }
  }
  return rates;
}
// NOLINTEND(bugprone-easily-swappable-parameters)

#if defined(FLUIDITY_HAS_GPU)
// For this file only: ComputeRatesOfSealedGasBlobs on the GPU: one thread for each blob writes the volume error and the
// rate of its equation (ApplySealedGasEquationsOnGpu), the failure of the lowest failing blob is the CPU's, and the two
// arrays are read back with the blobs' list to find the worst rate (the lowest blob among equal rates) and whether a
// blob is above its limit, as the CPU loop does. Uses solve vectors 2 and 3 (the rates and errors by blob), which the
// cells' stage of the check has consumed; the pressure of each blob is read from `given_sealed_gas_pressure` (GPU
// memory) when that is given, else recovered from `pressure`.
// clang-tidy: the pressure and the velocity are two arrays of the call, named for what they hold.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
std::expected<SealedGasRates, PressureFailure> ComputeRatesOfSealedGasBlobsOnGpu(
    const PressureEquations& equations,
    const double* pressure,
    const double* given_sealed_gas_pressure,
    const double* velocity,
    const SolveSettings& settings,
    PressureArrays& arrays
) {
  const EquationArrays& record = *equations.arrays;
  const std::uint32_t blob_count = record.sealed_gas_blob_count;
  SealedGasRates rates;
  if (blob_count == 0) {
    return rates;
  }
  std::expected<GpuRun, PressureFailure> run = BuildGpuRun(equations, FindHeldState(arrays));
  if (!run.has_value()) {
    return std::unexpected(run.error());
  }
  run->call.pressure = pressure;
  run->call.gas_pressures = given_sealed_gas_pressure;
  run->call.velocity = velocity;
  run->call.blob_volume_errors = arrays.solve_vectors[kRightSideSquareVector].data();
  run->call.blob_rates = arrays.solve_vectors[kRightSideByEquationVector].data();
  if (const std::expected<void, PressureFailure> was_applied = ApplyStageOnGpu(*run, ApplySealedGasEquationsOnGpu);
      !was_applied.has_value()) {
    return std::unexpected(was_applied.error());
  }
  std::vector<double> volume_errors(blob_count, 0.0);
  std::vector<double> blob_rates(blob_count, 0.0);
  std::vector<SealedGasBlob> blobs(blob_count);
  const std::expected<void, BufferError> read_errors =
      ReadBuffer<double>(arrays.solve_vectors[kRightSideSquareVector], 0, std::span<double>(volume_errors));
  if (!read_errors.has_value()) {
    return BuildBufferFailure(read_errors.error(), volume_errors.size() * sizeof(double));
  }
  const std::expected<void, BufferError> read_rates =
      ReadBuffer<double>(arrays.solve_vectors[kRightSideByEquationVector], 0, std::span<double>(blob_rates));
  if (!read_rates.has_value()) {
    return BuildBufferFailure(read_rates.error(), blob_rates.size() * sizeof(double));
  }
  const std::expected<void, BufferError> read_blobs =
      ReadBuffer<SealedGasBlob>(arrays.sealed_gas_blobs, 0, std::span<SealedGasBlob>(blobs));
  if (!read_blobs.has_value()) {
    return BuildBufferFailure(read_blobs.error(), blobs.size() * sizeof(SealedGasBlob));
  }
  for (std::uint32_t blob = 0; blob < blob_count; ++blob) {
    if (blob == 0 || blob_rates[blob] > rates.max_rate) {
      rates.max_rate = blob_rates[blob];
      rates.worst_cell_index = blobs[blob].first_cell_index;
    }
    const double limit = settings.max_volume_error_rate * blobs[blob].gas_volume;
    if (ComputeAbsoluteVolumeError(volume_errors[blob]) > limit) {
      rates.is_any_above_limit = true;
    }
  }
  return rates;
}
// NOLINTEND(bugprone-easily-swappable-parameters)
#endif

constexpr auto kCellPlacesOfBlock = static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);

// ---- The check in batches (design 5 F, the CPU form) ----
//
// In the batched layout the check is one sweep: every batch is loaded once (LoadSolveBatch, with the cancel flag of the
// solve when the solve's own check calls it, none for the public forms) and checks the entries that its range holds,
// and nothing is written to the report before the sweep ends. Which entries one batch reads, by kind:
//   - Equations and sealed gas blobs: each is visited by exactly one batch. A cell's volume error, its terms and the
//     square of its right side are written by the batch whose range holds the cell; a blob's balance is checked by the
//     batch whose range holds the blob's first cell, whichever batches hold the rest of its cells. A border equation is
//     never visited by the neighbouring batch. The test seam ApplyOnCheckVisit counts these visits.
//   - Connections and blocking-material faces: one on a batch border is read by both batches, once for each end cell's
//     own term, as the check in one piece adds a connection's or a face's flow to both of its ends. Each end writes
//     only its own cell, so no value is written twice.
//   - Free-solid pushes: in the given-motion form each push is read with its cell, by the batch that visits the cell;
//     in the eliminated form the outflow of every cell comes whole from the step before the sweep (below), and the
//     sweep takes each cell's own outflow from it with that cell.
// The arrays read are the whole CPU arrays, which are CPU memory already, so no batch streams them.
// What stays on the processor between the sweep and the report: the free solids' outflow before it (ApplyFreeSolid-
// OutflowRates: push sums by block partials, then one tree sum), and after it the three sums of the report (one partial
// for each cell block in ascending block order, then math::TreeSum), so they do not depend on the cut.
// Failures: a sweep keeps, for each stage of the check, the failure of the smallest key, and the stages are read in the
// order of the check in one piece (volume errors, outflows, terms of the cells, then the sums, then the balances of the
// blobs, then the squares of the right sides), so the failure is the one of the check in one piece and not the one of
// the smallest key over all stages: a failure of an earlier stage in a later batch comes before one of a later stage
// in an earlier batch, whatever their keys.

// For this file only: the number of stages of the check.
constexpr std::size_t kCheckStageCount = 5;

// For this file only: what the check reads, shared by its batches.
struct CheckInputs {
  const PressureEquations* equations = nullptr;
  const double* pressure = nullptr;  // Pa, by cell place.
  const double* given_sealed_gas_pressure = nullptr;  // Pa above the atmosphere, by blob; null: recovered.
  const double* velocity = nullptr;  // m/s along +axis, by face place.
  const double* free_solid_outflow_rate = nullptr;  // m3/s, by cell place; null without free solids.
  const GivenMotion* given = nullptr;
  const SolveSettings* settings = nullptr;
  ErrorScratch scratch{};
  double* right_side_square = nullptr;  // m^6/s^2, by cell place; null without a surface tension term.
  const std::atomic<bool>* cancel_requested = nullptr;  // Read before every load of the sweep; null: not read.
  OnCheckVisit on_visit = nullptr;  // The test seam of the sweep (ApplyOnCheckVisit); null in production.
  void* visit_context = nullptr;
};

// For this file only: what a sweep of the check found: the smallest failure of each stage, the worst cell, the worst
// blob, and whether a cell or a blob is above its limit.
struct CheckFindings {
  std::array<OfferedFailure, kCheckStageCount> smallest_of_stage{};
  CellRates cells;
  SealedGasRates blobs;
  std::uint32_t worst_blob_index = kNoBlob;
};

// For this file only: the callback of the tests (ApplyOnCheckVisit) and its context; null in production.
struct CheckVisitCallback {
  OnCheckVisit on_visit = nullptr;
  void* context = nullptr;
};

CheckVisitCallback& FindCheckVisitCallback() {
  static CheckVisitCallback callback;
  return callback;
}

// For this file only: offers `offer` to the smallest failure of `stage`.
void OfferToCheckStage(CheckFindings& found, CheckStage stage, const OfferedFailure& offer) {
  OfferedFailure& smallest = found.smallest_of_stage[static_cast<std::size_t>(stage)];
  if (offer.failure_key < smallest.failure_key) {
    smallest = offer;
  }
}

// For this file only: the equations of the batch whose range is `range`: the equations are numbered by block, so they
// are one run, from the first equation of the first block to the first equation of the block after the range.
std::pair<std::uint32_t, std::uint32_t> FindEquationsOfRange(const PressureArrays& arrays, grid::CellBlockRange range) {
  const EquationArrays& record = arrays.equation_arrays;
  const auto first_equation_of = [&](std::uint32_t block) {
    return block < record.cell_block_count ? arrays.first_equation_of_block.data()[block] : record.equation_count;
  };
  return {first_equation_of(range.first_block), first_equation_of(range.first_block + range.block_count)};
}

// For this file only: ApplyVolumeErrorAt for a form that gives the free solids' motion, on the CPU. The step is the
// shared ComputeVolumeErrorOfEquationWithPushFlows, so the arithmetic of the connections, the faces and the volume
// error has one copy for both processors. Only how the cell's pushes are found differs: the GPU half reads them from
// lists that only the GPU build fills (arrays.free_solids.push_order), so here they are found in the sorted list of the
// equations (ascending solid, then cell) by one search for each solid, and taken in ascending solid, the order of the
// loop of ApplyFreeSolidFlows in one piece.
OfferedFailure ApplyVolumeErrorWithGivenMotionAt(const CheckInputs& inputs, std::uint32_t equation_index) {
  const EquationArrays& record = *inputs.equations->arrays;
  const std::span<const FreeSolidPush> pushes = inputs.equations->free_solid_pushes;
  const auto key_of = [](const FreeSolidPush& push) {
    return std::pair{push.solid_index, push.equation_index};
  };
  const auto take_push_flows = [&](double flow) {
    for (std::uint32_t solid = 0; solid < record.free_solid_count; ++solid) {
      auto push = std::ranges::lower_bound(pushes, std::pair{solid, equation_index}, std::less<>{}, key_of);
      for (; push != pushes.end() && key_of(*push) == std::pair{solid, equation_index}; ++push) {
        flow = flow
            - ComputeMotionFlowOfPush(
                   *push,
                   inputs.given->free_solid_motion,
                   inputs.given->free_solid_motion_before_pressure
            );
      }
    }
    return flow;
  };
  const EquationValue value = ComputeVolumeErrorOfEquationWithPushFlows(
      record,
      inputs.pressure,
      inputs.velocity,
      *inputs.given,
      equation_index,
      GivenTerms::kIncluded,
      take_push_flows
  );
  if (value.error != PressureError::kNone) {
    return ToEquationOffer(record, value, equation_index);
  }
  inputs.scratch.volume_error[record.cell_equations[equation_index].cell_index.value] = value.value;
  return {};
}

// For this file only: tells the test seam, when one is set, that batch `batch` visits the equation or blob `index` in
// `stage`.
void NoteVisitOfCheck(const CheckInputs& inputs, CheckStage stage, std::uint32_t batch, std::uint32_t index) {
  if (inputs.on_visit != nullptr) {
    inputs.on_visit(inputs.visit_context, stage, batch, index);
  }
}

// For this file only: the cells of batch `batch`, `equation_run` the equations of its range. The stages run on the run
// in the order of the check in one piece, each writing only the entries of its own cells.
void ApplyCellsOfCheckBatch(
    const CheckInputs& inputs,
    std::uint32_t batch,
    std::pair<std::uint32_t, std::uint32_t> equation_run,
    CheckFindings& found
) {
  const EquationArrays& record = *inputs.equations->arrays;
  for (std::uint32_t equation_index = equation_run.first; equation_index < equation_run.second; ++equation_index) {
    NoteVisitOfCheck(inputs, CheckStage::kVolumeErrors, batch, equation_index);
    OfferToCheckStage(
        found,
        CheckStage::kVolumeErrors,
        inputs.given->free_solid_motion != nullptr ? ApplyVolumeErrorWithGivenMotionAt(inputs, equation_index)
                                                   : ApplyVolumeErrorAt(
                                                         record,
                                                         inputs.pressure,
                                                         inputs.velocity,
                                                         *inputs.given,
                                                         GivenTerms::kIncluded,
                                                         equation_index,
                                                         inputs.scratch.volume_error
                                                     )
    );
  }
  if (inputs.free_solid_outflow_rate != nullptr) {
    for (std::uint32_t equation_index = equation_run.first; equation_index < equation_run.second; ++equation_index) {
      NoteVisitOfCheck(inputs, CheckStage::kOutflows, batch, equation_index);
      OfferToCheckStage(
          found,
          CheckStage::kOutflows,
          ApplyOutflowToVolumeErrorAt(
              record,
              inputs.free_solid_outflow_rate,
              equation_index,
              inputs.scratch.volume_error
          )
      );
    }
  }
  for (std::uint32_t equation_index = equation_run.first; equation_index < equation_run.second; ++equation_index) {
    NoteVisitOfCheck(inputs, CheckStage::kTermsOfCells, batch, equation_index);
    const CellEquation& equation = record.cell_equations[equation_index];
    const std::uint32_t cell_place = equation.cell_index.value;
    const CellErrorTerms terms = ComputeErrorTermsOfEquation(
        equation,
        inputs.scratch.volume_error[cell_place],
        inputs.settings->max_volume_error_rate
    );
    if (terms.error != PressureError::kNone) {
      OfferToCheckStage(
          found,
          CheckStage::kTermsOfCells,
          {
              .failure_key = ComputeCheckCellFailureKey(cell_place),
              .failure = ToEquationItemFailure(terms.error, terms.magnitude, cell_place),
          }
      );
      continue;
    }
    inputs.scratch.absolute_error[cell_place] = terms.absolute_error;
    inputs.scratch.squared_error[cell_place] = terms.squared_error;
    // The batches ascend and so do the cells of a batch: only a larger rate replaces the worst, so the worst cell is
    // the lowest place among equal rates, as in one piece.
    if (found.cells.report.worst_cell_index.value == grid::kNoIndex
        || terms.rate > found.cells.report.max_volume_error_rate) {
      found.cells.report.max_volume_error_rate = terms.rate;
      found.cells.report.worst_cell_index = equation.cell_index;
    }
    if (terms.is_above_limit) {
      found.cells.is_any_above_limit = true;
    }
  }
  if (inputs.right_side_square != nullptr) {
    for (std::uint32_t equation_index = equation_run.first; equation_index < equation_run.second; ++equation_index) {
      NoteVisitOfCheck(inputs, CheckStage::kRightSideSquares, batch, equation_index);
      OfferToCheckStage(
          found,
          CheckStage::kRightSideSquares,
          ApplyRightSideSquareAt(record, equation_index, inputs.right_side_square)
      );
    }
  }
}

// For this file only: the balances of the sealed gas blobs whose first cell lies in the blocks of `range`, the range of
// batch `batch`. A blob's pressure is recovered from `pressure` or read from the given pressures; the worst blob is the
// one of the largest rate, the lowest blob among equal rates, whatever the order the batches visit the blobs in.
void ApplyBlobsOfCheckBatch(
    const CheckInputs& inputs,
    std::uint32_t batch,
    grid::CellBlockRange range,
    CheckFindings& found
) {
  const EquationArrays& record = *inputs.equations->arrays;
  const std::uint32_t first_cell_place = range.first_block * kCellPlacesOfBlock;
  const std::uint32_t end_cell_place = (range.first_block + range.block_count) * kCellPlacesOfBlock;
  for (std::uint32_t blob = 0; blob < record.sealed_gas_blob_count; ++blob) {
    const std::uint32_t blob_first_cell = record.sealed_gas_blobs[blob].first_cell_index.value;
    if (blob_first_cell < first_cell_place || blob_first_cell >= end_cell_place) {
      continue;
    }
    NoteVisitOfCheck(inputs, CheckStage::kBalancesOfBlobs, batch, blob);
    const double gas_pressure = inputs.given_sealed_gas_pressure == nullptr
        ? ComputeSealedGasPressureOfBlob(record, blob, inputs.pressure)
        : inputs.given_sealed_gas_pressure[blob];
    if (!math::IsFinite(gas_pressure)) {
      const PressureError error =
          inputs.given_sealed_gas_pressure == nullptr ? PressureError::kNotFinite : PressureError::kBadInput;
      OfferToCheckStage(
          found,
          CheckStage::kBalancesOfBlobs,
          {
              .failure_key = ComputeSealedGasEquationFailureKey(blob),
              .failure = ToEquationItemFailure(error, gas_pressure, blob_first_cell),
          }
      );
      continue;
    }
    const SealedGasEquationResult blob_equation =
        ComputeSealedGasEquationOfBlob(record, blob, inputs.equations->step_duration, gas_pressure, inputs.velocity);
    if (blob_equation.error != PressureError::kNone) {
      OfferToCheckStage(
          found,
          CheckStage::kBalancesOfBlobs,
          {
              .failure_key = ComputeSealedGasEquationFailureKey(blob),
              .failure = ToEquationItemFailure(blob_equation.error, blob_equation.magnitude, blob_first_cell),
          }
      );
      continue;
    }
    if (found.worst_blob_index == kNoBlob || blob_equation.rate > found.blobs.max_rate
        || (blob_equation.rate == found.blobs.max_rate && blob < found.worst_blob_index)) {
      found.blobs.max_rate = blob_equation.rate;
      found.worst_blob_index = blob;
      found.blobs.worst_cell_index = {.value = blob_first_cell};
    }
    const double limit = inputs.settings->max_volume_error_rate * record.sealed_gas_blobs[blob].gas_volume;
    if (ComputeAbsoluteVolumeError(blob_equation.volume_error) > limit) {
      found.blobs.is_any_above_limit = true;
    }
  }
}

// For this file only: the check of the batched layout, once the inputs are checked and the outflow of the free solids
// is formed: the sweep, then the sums and the limits in the order of the check in one piece. Fails kWrongStageOrder
// when the batches were never cut and kWrongGridVersion when they were cut for another version of the grid.
std::expected<FlowImbalanceReport, PressureFailure>
CheckFlowImbalanceInBatches(const CheckInputs& inputs, PressureBuffers& buffers) {
  const PressureEquations& equations = *inputs.equations;
  PressureArrays& arrays = ToPressureArrays(buffers);
  SolveBatches& batches = *FindMutableSolveBatches(buffers);
  if (batches.bound_grid_version().value == 0) {
    return BuildFailure(PressureError::kWrongStageOrder);
  }
  if (batches.bound_grid_version().value != equations.grid_version.value) {
    return BuildFailure(PressureError::kWrongGridVersion, static_cast<double>(equations.arrays->cell_block_count));
  }
  CheckFindings found;
  for (std::uint32_t batch = 0; batch < batches.batch_count(); ++batch) {
    if (const std::expected<void, PressureFailure> loaded = LoadSolveBatch(inputs.cancel_requested, batch, batches);
        !loaded.has_value()) {
      return std::unexpected(loaded.error());
    }
    const grid::CellBlockRange range = batches.range(batch);
    // Each batch zeroes the entries of its own cells, so the sums read 0 at a cell with no equation.
    const std::size_t first_place = std::size_t{range.first_block} * kCellPlacesOfBlock;
    const std::size_t end_place = first_place + (std::size_t{range.block_count} * kCellPlacesOfBlock);
    for (std::size_t place = first_place; place < end_place; ++place) {
      inputs.scratch.volume_error[place] = 0.0;
      inputs.scratch.absolute_error[place] = 0.0;
      inputs.scratch.squared_error[place] = 0.0;
      if (inputs.right_side_square != nullptr) {
        inputs.right_side_square[place] = 0.0;
      }
    }
    ApplyCellsOfCheckBatch(inputs, batch, FindEquationsOfRange(arrays, range), found);
    ApplyBlobsOfCheckBatch(inputs, batch, range, found);
  }
  // Stages 1 to 3: a failure of the cells.
  for (const CheckStage stage : {CheckStage::kVolumeErrors, CheckStage::kOutflows, CheckStage::kTermsOfCells}) {
    const OfferedFailure& smallest = found.smallest_of_stage[static_cast<std::size_t>(stage)];
    if (smallest.failure_key != kNoFailureKey) {
      return std::unexpected(smallest.failure);
    }
  }
  FlowImbalanceReport report = found.cells.report;
  if (const std::expected<void, PressureFailure> summed = ApplySumsToReport(equations, arrays, report);
      !summed.has_value()) {
    return std::unexpected(summed.error());
  }
  if (found.cells.is_any_above_limit) {
    return std::unexpected(
        PressureFailure{
            .error = PressureError::kNotConverged,
            .cell_index = report.worst_cell_index,
            .magnitude = report.max_volume_error_rate,
            .limit = inputs.settings->max_volume_error_rate,
        }
    );
  }
  const OfferedFailure& smallest_of_blobs =
      found.smallest_of_stage[static_cast<std::size_t>(CheckStage::kBalancesOfBlobs)];
  if (smallest_of_blobs.failure_key != kNoFailureKey) {
    return std::unexpected(smallest_of_blobs.failure);
  }
  report.max_sealed_gas_volume_error_rate = found.blobs.max_rate;
  if (found.blobs.is_any_above_limit) {
    return std::unexpected(
        PressureFailure{
            .error = PressureError::kNotConverged,
            .cell_index = found.blobs.worst_cell_index,
            .magnitude = found.blobs.max_rate,
            .limit = inputs.settings->max_volume_error_rate,
        }
    );
  }
  if (equations.arrays->surface_tension_term_count == 0) {
    return report;
  }
  const OfferedFailure& smallest_of_squares =
      found.smallest_of_stage[static_cast<std::size_t>(CheckStage::kRightSideSquares)];
  if (smallest_of_squares.failure_key != kNoFailureKey) {
    return std::unexpected(smallest_of_squares.failure);
  }
  const std::expected<double, PressureFailure> square_sum = ComputeTotalOfCellValues(
      arrays,
      arrays.solve_vectors[kRightSideByEquationVector],
      equations.arrays->cell_block_count
  );
  if (!square_sum.has_value()) {
    return std::unexpected(square_sum.error());
  }
  const double norm_limit = inputs.settings->jump_error_fraction * std::sqrt(*square_sum);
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

// For this file only: the checks of CheckFlowImbalance before it reads anything: the equations are current, the
// arrays are bound and on the processor of the equations, sealed gas blobs only on the CPU, `buffers` holds the
// equations, no array is a scratch vector, the settings are finite and not negative.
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

// For this file only: CheckFlowImbalance on raw arrays, once the checks of the caller are done: `pressure` (Pa, by cell
// place) and `velocity` (m/s along +axis, by face place) are on the equations' processor, bound to their grid, and none
// of the scratch vectors. The pressure of each sealed gas blob is recovered from `pressure` (null
// `given_sealed_gas_pressure`) or read from `given_sealed_gas_pressure` (Pa, by blob, one value for each blob), and the
// material faces and the free solids are eliminated (`given` holds null pointers) or given (the pointers of `given`:
// the cells' equations then use the given velocities and the check adds no free-solid term recovered from `pressure`).
// `cancel_requested` (may be null) is read before every load of the sweep in the batched layout, and not read in one
// piece.
// clang-tidy: the pressure, the blob pressures and the velocity are three arrays of the call, named for what they hold.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
std::expected<FlowImbalanceReport, PressureFailure> CheckFlowImbalanceOfRawArrays(
    const PressureEquations& equations,
    const double* pressure,
    const double* given_sealed_gas_pressure,
    const double* velocity,
    const GivenMotion& given,
    const SolveSettings& settings,
    const std::atomic<bool>* cancel_requested,
    PressureBuffers& buffers
) {
  PressureArrays& arrays = ToPressureArrays(buffers);
  const bool is_batched = FindSolveBatches(buffers) != nullptr;
  if (is_batched && buffers.run_on() != RunOn::kCpu) {
    return BuildFailure(PressureError::kRunOnCallFailed);
  }
#if defined(FLUIDITY_HAS_GPU)
  // The sums over a blob's connections read the connections listed by blob, which the build of the ladder may have
  // overwritten since the equations were built.
  if (ComputeIsOnGpu(equations)) {
    if (const std::expected<void, PressureFailure> listed = BuildBlobConnectionListsOfEquations(equations, buffers);
        !listed.has_value()) {
      return std::unexpected(listed.error());
    }
  }
#endif
  const ErrorScratch scratch = {
      .volume_error = arrays.solve_vectors[kVolumeErrorVector].data(),
      .absolute_error = arrays.solve_vectors[kAbsoluteErrorVector].data(),
      .squared_error = arrays.solve_vectors[kSquaredErrorVector].data(),
  };
  // Steps 1 and 2: the volume error of every cell, from `velocity` and `pressure` only, then the rate of each cell, the
  // worst cell and whether a cell is above its limit.
  // The free solids that the pressure pushes take a volume out of the cells they push, push . (dt G P) for each push
  // (m3/s, counted as an outflow of the cell, as the equations count it): the term is computed here from `pressure`,
  // and is not given by the caller, on either processor.
  const bool has_free_solids = equations.arrays->free_solid_count > 0 && given.free_solid_motion == nullptr;
  double* free_solid_outflow_rate = nullptr;
  if (has_free_solids) {
    free_solid_outflow_rate = arrays.solve_vectors[kFreeSolidOutflowVector].data();
    if (const std::expected<void, PressureFailure> outflow =
            ApplyFreeSolidOutflowRates(equations, pressure, free_solid_outflow_rate, buffers);
        !outflow.has_value()) {
      return std::unexpected(outflow.error());
    }
  }
  if (is_batched) {
    const CheckVisitCallback& visit = FindCheckVisitCallback();
    return CheckFlowImbalanceInBatches(
        {
            .equations = &equations,
            .pressure = pressure,
            .given_sealed_gas_pressure = given_sealed_gas_pressure,
            .velocity = velocity,
            .free_solid_outflow_rate = free_solid_outflow_rate,
            .given = &given,
            .settings = &settings,
            .scratch = scratch,
            .right_side_square = equations.arrays->surface_tension_term_count > 0
                ? arrays.solve_vectors[kRightSideByEquationVector].data()
                : nullptr,
            .cancel_requested = cancel_requested,
            .on_visit = visit.on_visit,
            .visit_context = visit.context,
        },
        buffers
    );
  }
#if defined(FLUIDITY_HAS_GPU)
  const std::expected<CellRates, PressureFailure> rates = ComputeIsOnGpu(equations)
      ? ComputeRatesOfCellsOnGpu(
            equations,
            pressure,
            velocity,
            free_solid_outflow_rate,
            given,
            settings,
            arrays,
            scratch
        )
      : ComputeRatesOfCellsOnCpu(equations, pressure, velocity, free_solid_outflow_rate, given, settings, scratch);
#else
  const std::expected<CellRates, PressureFailure> rates =
      ComputeRatesOfCellsOnCpu(equations, pressure, velocity, free_solid_outflow_rate, given, settings, scratch);
#endif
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
  // Step 3b: the equation of each sealed gas blob, from the pressure and the velocity alone. Not in the sums of the
  // cells.
#if defined(FLUIDITY_HAS_GPU)
  const std::expected<SealedGasRates, PressureFailure> gas_rates = ComputeIsOnGpu(equations)
      ? ComputeRatesOfSealedGasBlobsOnGpu(equations, pressure, given_sealed_gas_pressure, velocity, settings, arrays)
      : ComputeRatesOfSealedGasBlobs(equations, pressure, given_sealed_gas_pressure, velocity, settings);
#else
  const std::expected<SealedGasRates, PressureFailure> gas_rates =
      ComputeRatesOfSealedGasBlobs(equations, pressure, given_sealed_gas_pressure, velocity, settings);
#endif
  if (!gas_rates.has_value()) {
    return std::unexpected(gas_rates.error());
  }
  report.max_sealed_gas_volume_error_rate = gas_rates->max_rate;
  if (gas_rates->is_any_above_limit) {
    return std::unexpected(
        PressureFailure{
            .error = PressureError::kNotConverged,
            .cell_index = gas_rates->worst_cell_index,
            .magnitude = gas_rates->max_rate,
            .limit = settings.max_volume_error_rate,
        }
    );
  }
  // Step 4: with a surface tension term on some connection (counted by the build), the norm of the volume errors is
  // also limited by a fraction of the norm of the right side.
  if (equations.arrays->surface_tension_term_count == 0) {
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
// NOLINTEND(bugprone-easily-swappable-parameters)

// For this file only: CheckFlowImbalance with the pressure of each sealed gas blob recovered from `pressure` (null
// `given_sealed_gas_pressure`) or read from `given_sealed_gas_pressure`, and with the material faces and the free
// solids eliminated or given (see CheckFlowImbalanceOfRawArrays), once the arrays are checked to be grid values of the
// equations.
// clang-tidy: the pressure, the blob pressures and the velocity are three arrays of the call, named for what they hold.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
std::expected<FlowImbalanceReport, PressureFailure> CheckFlowImbalanceOfBlobPressures(
    const PressureEquations& equations,
    const grid::CellValues<double>& pressure,
    const double* given_sealed_gas_pressure,
    const grid::FaceValues<double>& velocity,
    const GivenMotion& given,
    const SolveSettings& settings,
    PressureBuffers& buffers
) {
  if (const std::expected<void, PressureFailure> checked =
          CheckInputsOfFlowImbalance(equations, pressure, velocity, settings, buffers);
      !checked.has_value()) {
    return std::unexpected(checked.error());
  }
  return CheckFlowImbalanceOfRawArrays(
      equations,
      pressure.data(),
      given_sealed_gas_pressure,
      velocity.data(),
      given,
      settings,
      nullptr,
      buffers
  );
}
// NOLINTEND(bugprone-easily-swappable-parameters)

}  // namespace

void ApplyOnCheckVisit(OnCheckVisit callback, void* context) {
  CheckVisitCallback& stored = FindCheckVisitCallback();
  stored.on_visit = callback;
  stored.context = context;
}

std::expected<FlowImbalanceReport, PressureFailure> CheckFlowImbalance(
    const PressureEquations& equations,
    const grid::CellValues<double>& pressure,
    const grid::FaceValues<double>& velocity,
    const SolveSettings& settings,
    PressureBuffers& buffers
) {
  return CheckFlowImbalanceOfBlobPressures(equations, pressure, nullptr, velocity, kNothingGiven, settings, buffers);
}

std::expected<FlowImbalanceReport, PressureFailure> CheckFlowImbalanceOfArrays(
    const PressureEquations& equations,
    const double* pressure,
    const double* velocity,
    const SolveSettings& settings,
    const std::atomic<bool>* cancel_requested,
    PressureBuffers& buffers
) {
  if (!ComputeAreEquationsCurrent(equations)) {
    return BuildFailure(PressureError::kWrongStageOrder, static_cast<double>(equations.build_number));
  }
  if (const std::expected<void, PressureFailure> checked = CheckBuffersHoldEquations(equations, buffers);
      !checked.has_value()) {
    return std::unexpected(checked.error());
  }
  const PressureArrays& arrays = ToPressureArrays(buffers);
  const bool is_scratch_given = pressure == nullptr || velocity == nullptr
      || ComputeIsScratchVector(arrays, kRightSideByEquationVector, pressure)
      || ComputeIsScratchVector(arrays, kRightSideByEquationVector, velocity);
  const bool is_max_rate_valid =
      math::IsFinite(settings.max_volume_error_rate) && settings.max_volume_error_rate >= 0.0;
  const bool is_jump_fraction_valid =
      math::IsFinite(settings.jump_error_fraction) && settings.jump_error_fraction >= 0.0;
  if (is_scratch_given || !is_max_rate_valid || !is_jump_fraction_valid) {
    return BuildFailure(PressureError::kBadInput);
  }
  if (equations.arrays->run_on != RunOn::kCpu) {
    return BuildFailure(PressureError::kRunOnCallFailed);
  }
  return CheckFlowImbalanceOfRawArrays(
      equations,
      pressure,
      nullptr,
      velocity,
      kNothingGiven,
      settings,
      cancel_requested,
      buffers
  );
}

std::expected<FlowImbalanceReport, PressureFailure> CheckFlowImbalance(
    const PressureEquations& equations,
    const grid::CellValues<double>& pressure,
    const Buffer<double>& sealed_gas_pressure,
    const grid::FaceValues<double>& velocity,
    const SolveSettings& settings,
    PressureBuffers& buffers
) {
  if (const std::expected<void, PressureFailure> checked =
          CheckInputsOfFlowImbalance(equations, pressure, velocity, settings, buffers);
      !checked.has_value()) {
    return std::unexpected(checked.error());
  }
  if (const std::expected<void, PressureFailure> sized = CheckSealedGasBuffer(equations, sealed_gas_pressure);
      !sized.has_value()) {
    return std::unexpected(sized.error());
  }
  return CheckFlowImbalanceOfBlobPressures(
      equations,
      pressure,
      equations.sealed_gas_blob_count > 0 ? sealed_gas_pressure.data() : nullptr,
      velocity,
      kNothingGiven,
      settings,
      buffers
  );
}

std::expected<FlowImbalanceReport, PressureFailure> CheckFlowImbalance(
    const PressureEquations& equations,
    const grid::CellValues<double>& pressure,
    const Buffer<double>& sealed_gas_pressure,
    const grid::FaceValues<double>& velocity,
    CoupledVelocities coupled_velocities,
    const SolveSettings& settings,
    PressureBuffers& buffers
) {
  if (const std::expected<void, PressureFailure> checked =
          CheckInputsOfFlowImbalance(equations, pressure, velocity, settings, buffers);
      !checked.has_value()) {
    return std::unexpected(checked.error());
  }
  if (const std::expected<void, PressureFailure> sized = CheckSealedGasBuffer(equations, sealed_gas_pressure);
      !sized.has_value()) {
    return std::unexpected(sized.error());
  }
  const std::expected<GivenMotion, PressureFailure> given =
      CheckCoupledVelocities(equations, coupled_velocities, GivenTerms::kIncluded);
  if (!given.has_value()) {
    return std::unexpected(given.error());
  }
  return CheckFlowImbalanceOfBlobPressures(
      equations,
      pressure,
      equations.sealed_gas_blob_count > 0 ? sealed_gas_pressure.data() : nullptr,
      velocity,
      *given,
      settings,
      buffers
  );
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
#if defined(FLUIDITY_HAS_GPU)
  if (ComputeIsOnGpu(equations)) {
    return ApplyZeroMeanToSealedBlobsOnGpuArrays(equations, values, arrays);
  }
#endif
  const EquationArrays& record = *equations.arrays;
  if (const std::expected<void, PressureFailure> means =
          ApplyMeansOfSealedBlobs(equations, values.data(), ValueSource::kGivenValues, arrays);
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
ComputeOffsetsOfSealedBlobs(const PressureEquations& equations, const double* pressure, PressureBuffers& buffers) {
  if (const std::expected<void, PressureFailure> checked = CheckBuffersHoldEquations(equations, buffers);
      !checked.has_value()) {
    return checked;
  }
  PressureArrays& arrays = ToPressureArrays(buffers);
  const auto blob_count = static_cast<std::uint32_t>(equations.blobs.size());
  double* shifts = arrays.solve_vectors[kVolumeErrorVector].data();
  // Steps: 1 the mean pressure of each kSealed blob, kept in `shifts`  2 the mean carried pressure  3 the shift of each
  // blob, mean carried minus mean pressure
  if (const std::expected<void, PressureFailure> means =
          ApplyMeansOfSealedBlobs(equations, pressure, ValueSource::kGivenValues, arrays);
      !means.has_value()) {
    return means;
  }
  for (std::uint32_t blob = 0; blob < blob_count; ++blob) {
    shifts[blob] = arrays.group_totals.data()[blob];
  }
  if (const std::expected<void, PressureFailure> means =
          ApplyMeansOfSealedBlobs(equations, pressure, ValueSource::kCarriedPressure, arrays);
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
#if defined(FLUIDITY_HAS_GPU)
  if (ComputeIsOnGpu(equations)) {
    return ApplyPressureOffsetOnGpuArrays(equations, pressure, arrays);
  }
#endif
  const EquationArrays& record = *equations.arrays;
  const auto blob_count = static_cast<std::uint32_t>(equations.blobs.size());
  const double* shifts = arrays.solve_vectors[kVolumeErrorVector].data();
  // Steps: 1 the shift of each kSealed blob (ComputeOffsetsOfSealedBlobs)  2 write the shifts to the pressure and to
  // the blobs
  if (const std::expected<void, PressureFailure> offsets =
          ComputeOffsetsOfSealedBlobs(equations, pressure.data(), buffers);
      !offsets.has_value()) {
    return offsets;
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
