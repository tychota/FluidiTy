// Proves that the shared header pressure/pressure_equations_steps.h compiles as GPU code: label no_gpu.
//
// The GPU function below is never launched. Compiling it in the CUDA container makes the CUDA compiler read
// ComputeHasEquation, ComputeCellEquationAt, ComputeDensityOfCell, FindMaterialBoundaryAt, ComputeAirPressure,
// ComputeEquationOfEnd, ComputeConnectionAt, ComputeEquationFailureKey, ComputeConnectionFailureKey,
// ToEquationItemFailure, ToConnectionItemFailure, ApplyFacePieceToBalances, ComputeFreeSolidPushSums,
// ReadSixEntry, ComputeFreeSolidTermOfRow, ComputeRowOfProduct, ComputeRightHandSideOfRow, ComputeBlobFailureKey,
// ToBlobItemFailure, ComputeStrongerBlobClass, ComputeStartOfRightHandSide, ApplyConnectionToRightHandSides and
// ComputeSealedBlobError, and the functions they use, in GPU code. A shared header that includes a CPU-only header
// fails to compile in the CUDA container. That compile is the proof; the test only takes the function's address, which
// needs no GPU.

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
    double* values,
    const EquationArrays* arrays,
    const FreeSolidPush* pushes,
    FreeSolidPushSum* push_sums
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
  // The balance, free-solid, product and right-hand-side functions of the steps 14 and 15.
  const PieceCheck balanced = ApplyFacePieceToBalances(*call, item, &connections[item], equations);
  values[5] = balanced.magnitude;
  ComputeFreeSolidPushSums(pushes, 1, 1, values, push_sums);
  values[6] = ReadSixEntry(push_sums[0].force, push_sums[0].torque, static_cast<int>(item));
  values[7] = ComputeFreeSolidTermOfRow(pushes, 1, arrays->guided_inverse_masses, push_sums, call->step_duration, item);
  values[8] = ComputeRowOfProduct(*arrays, item, values, values[7]);
  values[9] = ComputeRightHandSideOfRow(*arrays, item);
  // The blob functions of step 16.
  values[10] = ComputeStartOfRightHandSide(equations[item]);
  ApplyConnectionToRightHandSides(connections[item], values);
  PressureBlob blob;
  blob.filled_volume = values[10];
  blob.incompatible_volume_rate = values[9];
  blob.blob_class = ComputeStrongerBlobClass(blob.blob_class, BlobClass::kCanBeSqueezed);
  failure_keys[item] = failure_keys[item] + ComputeBlobFailureKey(item);
  failures[item] = ToBlobItemFailure(ComputeSealedBlobError(blob, values[10]), values[9], values[10], item);
}

TEST(ApplyEveryEquationStep, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &ApplyEveryEquationStep;
  EXPECT_NE(function_address, nullptr);
}

}  // namespace
}  // namespace fluidity::pressure
