// Proves that the shared header pressure/pressure_equations_steps.h compiles as GPU code: label no_gpu.
//
// The GPU function below is never launched. Compiling it in the CUDA container makes the CUDA compiler read
// ComputeHasEquation, ComputeCellEquationAt, ComputeDensityOfCell, FindMaterialBoundaryAt, ComputeAirPressure,
// ComputeEquationOfEnd, ComputeConnectionAt, ComputeEquationFailureKey, ComputeConnectionFailureKey,
// ToEquationItemFailure and ToConnectionItemFailure, and the functions they use, in GPU code. A shared header that
// includes a CPU-only header fails to compile in the CUDA container. That compile is the proof; the test only takes
// the function's address, which needs no GPU.

#include <gtest/gtest.h>

#include <cstdint>

#include "fluidity/pressure/pressure_equations_steps.h"

namespace fluidity::pressure {
namespace {

// One thread per item: the equation of the cell place, the connection of the face place, their failure keys and
// failures, then the smaller steps.
__global__ void ApplyEveryEquationStep(
    const EquationCall* call,
    CellEquation* equations,
    CellConnection* connections,
    std::uint64_t* failure_keys,
    PressureFailure* failures,
    double* values
) {
  const std::uint32_t item = threadIdx.x;
  const CellEquationResult equation = ComputeCellEquationAt(*call, item);
  equations[item] = equation.equation;
  const ConnectionResult connection = ComputeConnectionAt(*call, item);
  connections[item] = connection.connection;
  failure_keys[item] = ComputeEquationFailureKey(item) + ComputeConnectionFailureKey(item);
  failures[item] = ToEquationItemFailure(equation.error, equation.magnitude, item);
  failures[item + 1] = ToConnectionItemFailure(connection.error, connection.magnitude, item);
  values[0] = ComputeHasEquation(call->cells[item].content) ? 1.0 : 0.0;
  values[1] = ComputeDensityOfCell(*call, item).density;
  values[2] = ComputeAirPressure(*call, item).pressure;
  values[3] = static_cast<double>(ComputeEquationOfEnd(*call, item).equation_index);
  values[4] =
      FindMaterialBoundaryAt(call->material_boundaries, call->material_boundary_count, item) != nullptr ? 1.0 : 0.0;
}

TEST(ApplyEveryEquationStep, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &ApplyEveryEquationStep;
  EXPECT_NE(function_address, nullptr);
}

}  // namespace
}  // namespace fluidity::pressure
