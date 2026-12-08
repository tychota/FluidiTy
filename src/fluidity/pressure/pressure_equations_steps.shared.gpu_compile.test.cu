// Proves that the shared header pressure/pressure_equations_steps.h compiles as GPU code: label no_gpu.
//
// The GPU function below is never launched. Compiling it in the CUDA container makes the CUDA compiler read
// ComputeHasEquation, ComputeCellEquationAt, ComputeDensityOfCell, FindMaterialBoundaryAt, ComputeAirPressure,
// ComputeEquationOfEnd, ComputeConnectionAt, ComputeEquationFailureKey, ComputeConnectionFailureKey,
// ToEquationItemFailure, ToConnectionItemFailure, ApplyFacePieceToBalances, ComputeMaterialFaceAt,
// ApplyMaterialFaceToBalances, ComputeMaterialFaceTermOfRow, ComputeFreeSolidPushSums,
// ReadSixEntry, ComputeFreeSolidTermOfRow, ComputeRowOfProduct, ComputeRightHandSideOfRow, ComputeBlobFailureKey,
// ToBlobItemFailure, ComputeStrongerBlobClass, ComputeStartOfRightHandSide, ApplyConnectionToRightHandSides and
// ComputeSealedBlobError and the steps of the GPU half (ComputeFlowOfPiece, ApplyEquationAt, ApplyConnectionChoiceAt,
// ApplyConnectionEntryAt, ApplyPiecesToBalanceOfEquation, the label joins, the numbering and classes of the blobs, the
// run partials and totals, the right-hand side of an equation, the blob rates, ApplyAddedRateCheckAt,
// ApplyBlobOfCellAt, ApplyBoundaryListCheckAt, ComputeHasSurfaceTensionTerm,
// ComputeSurfaceTensionTermCountOfChunkAt, the sealed gas functions (ComputeSealedGasBlobOfCell,
// ComputeSumOverBlobConnections, ComputeSealedGasBlobAt, ComputeSealedGasTermOfRow, ComputeSealedGasRightSideOfRow,
// ComputeLiquidEquationOfConnection, ComputeSealedGasBlobFailureKey) and the three steps of the equation indexes of a
// geometry alone), and the functions they use, in GPU code. A shared header that includes a CPU-only header fails to
// compile in the CUDA container. That compile is the proof; the test only takes the function's address, which needs no
// GPU.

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
  // The blocking-material face of C2 (a): its coefficients and flow, its balances and its term of a row.
  const MaterialFaceResult material_face = ComputeMaterialFaceAt(*call, call->blocking_material_faces[item]);
  ApplyMaterialFaceToBalances(material_face, equations);
  values[9] =
      values[9] + material_face.coefficients.flow_per_pressure + ComputeMaterialFaceTermOfRow(*arrays, item, values);
  // The sealed gas blob of C2 (b): its blob, divisor and right side, its terms of a row and its failure key.
  values[9] = values[9] + static_cast<double>(ComputeSealedGasBlobOfCell(*call, item));
  const SealedGasBlobResult sealed_gas =
      ComputeSealedGasBlobAt(*arrays, arrays->sealed_gas_blobs[0], 0, call->step_duration);
  values[9] = values[9] + sealed_gas.divisor + sealed_gas.right_side + ComputeSealedGasTermOfRow(*arrays, item, values)
      + ComputeSealedGasRightSideOfRow(*arrays, item)
      + static_cast<double>(ComputeLiquidEquationOfConnection(connections[item]));
  failure_keys[item] = failure_keys[item] + ComputeSealedGasBlobFailureKey(item);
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

// One thread per item: the steps that only the GPU half runs.
__global__ void ApplyEveryGpuHalfStep(
    const EquationCall* call,
    CellEquation* equations,
    CellConnection* connections,
    std::uint32_t* indexes,
    std::uint64_t* failure_keys,
    PressureFailure* failures,
    double* values,
    PressureBlob* blobs
) {
  const std::uint32_t item = threadIdx.x;
  indexes[0] = ComputeEquationCountOfBlockAt(call->cells, item);
  failure_keys[0] = ApplyEquationAt(*call, indexes, item, equations, indexes + 1, indexes + 2);
  failure_keys[1] = ApplyConnectionChoiceAt(*call, item, indexes + 3);
  indexes[4] = ComputeConnectionCountOfBlockAt(indexes + 3, item);
  failure_keys[2] = ApplyConnectionEntryAt(*call, indexes + 3, indexes, item, connections);
  const BalanceResult balanced = ApplyPiecesToBalanceOfEquation(*call, connections, 1, item, equations);
  values[0] = balanced.magnitude + ComputeFlowOfPiece(*call, item).flow;
  values[1] = CheckBalanceSumsOfEquation(equations[item]).magnitude;
  failures[0] = FindEquationFailureIfKeyMatches(*call, item, failure_keys[0]);
  failures[1] = FindConnectionFailureIfKeyMatches(*call, item, failure_keys[1]);
  failures[2] = FindBalanceFailureIfKeyMatches(*call, item, failure_keys[2]);
  failures[3] = FindBalanceSumFailureIfKeyMatches(equations, indexes, item, failure_keys[0]);
  // The blobs.
  const PlainLabelLowering lowering = {indexes};
  bool is_lowered = ApplyJoinedConnectionAt(indexes, connections[item], lowering);
  is_lowered = ApplyJoinedPairAt(indexes, ToJoinPair(item, item + 1), lowering) || is_lowered;
  indexes[5] = (ComputeIsBlobRootAt(indexes, item) || is_lowered) ? 1U : 0U;
  failure_keys[3] = ApplyBlobNumberAt(indexes, indexes + 6, item, equations, blobs);
  indexes[7] = FindBlobOfAirEndAt(connections[item], equations) + ToBlobRank(ToBlobClass(item));
  indexes[8] = ComputeIsBlobRunStartAt(equations, indexes, item) ? 1U : 0U;
  values[2] = ComputeRunPartialOfBlobAt(equations, indexes, 4, values, item);
  values[3] = ComputeTotalOfBlobAt(values, 0, item);
  values[4] = ComputeRightHandSideOfEquation(*call, connections, 1, equations, item);
  failure_keys[4] = ApplyRightHandSideAt(*call, connections, 1, equations, blobs, item, values);
  failures[4] = FindBlobCellFailureIfKeyMatches(indexes, values, item, failure_keys[4]);
  failure_keys[5] = ApplyBlobRateAt(blobs, item, values[3], values[4], MismatchCheck::kChecked);
  failures[5] =
      FindBlobFailureIfKeyMatches(blobs, equations, indexes, item, values[4], MismatchCheck::kChecked, failure_keys[5]);
  failure_keys[6] = ApplyAddedRateCheckAt(equations, values, item);
  failures[6] = FindAddedRateFailureIfKeyMatches(values, item, failure_keys[6]);
  failure_keys[7] = ApplyBlobOfCellAt(indexes, equations, 4, 4, item, indexes + 9);
  failures[7] = FindBlobOfCellFailureIfKeyMatches(indexes, equations, 4, item, failure_keys[7]);
  // The list of material boundaries and the equation indexes of a geometry alone.
  failure_keys[8] = ApplyBoundaryListCheckAt(call->material_boundaries, item, 240);
  failures[8] = FindBoundaryListFailureIfKeyMatches(call->material_boundaries, item, failure_keys[8]);
  WriteEquationCountOfBlockAt(call->cells, item, indexes);
  indexes[10] = ApplyEquationCountsToOffsets(indexes, 1);
  ApplyEquationIndexesOfBlockAt(call->cells, item, indexes);
  // The count of the surface tension terms.
  indexes[11] = ComputeSurfaceTensionTermCountOfChunkAt(*call, equations, connections, 1, item)
      + (ComputeHasSurfaceTensionTerm(*call, equations, connections[item]) ? 1U : 0U);
}

TEST(ApplyEveryGpuHalfStep, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &ApplyEveryGpuHalfStep;
  EXPECT_NE(function_address, nullptr);
}

TEST(ApplyEveryEquationStep, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &ApplyEveryEquationStep;
  EXPECT_NE(function_address, nullptr);
}

}  // namespace
}  // namespace fluidity::pressure
