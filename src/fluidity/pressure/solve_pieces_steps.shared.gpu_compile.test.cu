// Proves that the shared header pressure/solve_pieces_steps.h compiles as GPU code: label no_gpu.
//
// The GPU function below is never launched. Compiling it in the CUDA container makes the CUDA compiler read
// ComputePressureAtEnd, ComputeFaceInertiaOfConnection, ComputePushOfConnection, ComputeVelocityChangeOfConnection,
// ComputeOpenFlowOfConnection, ComputeFlowChangeOfConnection, ApplyFlowToEnds, ComputeOwnWeightTermOfConnection,
// ApplyTermToEnds, ComputeVolumeErrorOfEquation, ComputeCheckedSum, ComputeVolumeErrorRate,
// ComputeIsAboveVolumeErrorLimit and the three failure keys in GPU code. A shared
// header that includes a CPU-only header fails to compile in the CUDA container. That compile is the proof; the test
// only takes the function's address, which needs no GPU.

#include <gtest/gtest.h>

#include <cstdint>

#include "fluidity/pressure/solve_pieces_steps.h"

namespace fluidity::pressure {
namespace {

// One thread per connection: writes the value of every step for the connection `item`, and the failure keys.
__global__ void ApplyEverySolvePieceStep(
    const EquationArrays* arrays,
    const double* pressure,
    const double* velocity,
    const double* connection_scale,
    double step_duration,
    double* values,
    double* sums,
    std::uint64_t* failure_keys
) {
  const std::uint32_t item = threadIdx.x;
  const CellConnection& connection = arrays->connections[item];
  const double pressure_at_end = ComputePressureAtEnd(
      *arrays,
      pressure,
      connection.equation_low,
      connection.reference_pressure,
      GivenTerms::kLeftOut
  );
  const double velocity_at_face = velocity[connection.face_piece_index.value];
  const PieceValue open_flow = ComputeOpenFlowOfConnection(connection, velocity_at_face);
  const PieceValue term = ComputeOwnWeightTermOfConnection(connection, connection_scale);
  values[item] = pressure_at_end + ComputeFaceInertiaOfConnection(connection, step_duration).value
      + ComputePushOfConnection(*arrays, pressure, connection, step_duration, GivenTerms::kIncluded).value
      + ComputeVelocityChangeOfConnection(*arrays, pressure, connection, step_duration).value + open_flow.value
      + ComputeFlowChangeOfConnection(connection, velocity_at_face).value + term.value
      + ComputeVolumeErrorOfEquation(arrays->cell_equations[0], open_flow.value, pressure_at_end, GivenTerms::kIncluded)
            .value
      + ComputeCheckedSum(term.value).value + ComputeVolumeErrorRate(arrays->cell_equations[0], open_flow.value).value
      + (ComputeIsAboveVolumeErrorLimit(arrays->cell_equations[0], open_flow.value, 1e-5) ? 1.0 : 0.0);
  ApplyFlowToEnds(*arrays, connection, open_flow.value, sums);
  ApplyTermToEnds(*arrays, connection, term.value, sums);
  failure_keys[item] = ComputeSolveFacePieceFailureKey(connection.face_piece_index.value)
      + ComputeSolveCellFailureKey(arrays->cell_equations[0].cell_index.value)
      + ComputeCheckCellFailureKey(arrays->cell_equations[0].cell_index.value);
}

TEST(ApplyEverySolvePieceStep, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &ApplyEverySolvePieceStep;
  EXPECT_NE(function_address, nullptr);
}

}  // namespace
}  // namespace fluidity::pressure
