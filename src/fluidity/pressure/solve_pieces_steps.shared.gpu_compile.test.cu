// Proves that the shared header pressure/solve_pieces_steps.h compiles as GPU code: label no_gpu.
//
// The GPU function below is never launched. Compiling it in the CUDA container makes the CUDA compiler read
// ComputePressureAtEnd, ComputeFaceInertiaOfConnection, ComputePushOfConnection, ComputeVelocityChangeOfConnection,
// ComputeOpenFlowOfConnection, ComputeFlowChangeOfConnection, ApplyFlowToEnds, ComputeOwnWeightTermOfConnection,
// ApplyTermToEnds, ComputeVolumeErrorOfEquation, ComputeCheckedSum, ComputeVolumeErrorRate,
// ComputeIsAboveVolumeErrorLimit, the three failure keys, the gathers over the cells of a thread for each equation
// (ComputeFlowOfEquation and its callers), the stop rule's terms, the blob means, the sealed gas blob's pressure, row,
// volume error, own weight and right side term, the push of a connection to a blob, the velocity of a blocking-material
// face, its flow change (eliminated or given), its push, the flow of a free solid's given motion at a push and every
// per-thread step (the functions named ...At) in GPU code. A shared header that includes a CPU-only
// header fails to compile in the CUDA container. That compile is the proof; the test only takes the function's address,
// which needs no GPU.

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
  const PieceValue blob_push =
      ComputePushOfBlobConnection(*arrays, pressure, connection, pressure_at_end, step_duration, GivenTerms::kLeftOut);
  const PieceValue end_push =
      ComputePushOfEndPressures(connection, pressure_at_end, 1.0, step_duration, GivenTerms::kIncluded);
  const PieceValue open_flow = ComputeOpenFlowOfConnection(connection, velocity_at_face);
  const PieceValue term = ComputeOwnWeightTermOfConnection(connection, connection_scale);
  values[item] = pressure_at_end + blob_push.value + end_push.value
      + ComputeFaceInertiaOfConnection(connection, step_duration).value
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

// One thread per equation: calls every per-thread step of the gathers, the stop rule and the blob means, so the CUDA
// compiler reads them in GPU code.
__global__ void ApplyEveryEquationStep(
    const EquationArrays* arrays,
    const PressureBlob* blobs,
    const double* pressure,
    const double* velocity,
    const double* connection_scale,
    double step_duration,
    double* cell_values,
    double* blob_values,
    std::uint8_t* marks,
    std::uint32_t* flags,
    const std::uint32_t* order_by_blob,
    std::uint64_t* failure_keys
) {
  const std::uint32_t item = threadIdx.x;
  std::uint64_t key = ApplyFaceInertiaAt(*arrays, step_duration, item, cell_values).failure_key;
  key += ApplyPushAt(*arrays, pressure, GivenTerms::kIncluded, step_duration, item, cell_values).failure_key;
  key += ApplyPressureAt(*arrays, pressure, step_duration, item, cell_values).failure_key;
  key += ApplyFlowImbalanceAt(*arrays, velocity, item, cell_values).failure_key;
  key += ApplyVolumeErrorAt(*arrays, pressure, velocity, GivenTerms::kLeftOut, item, cell_values).failure_key;
  key += ApplyOwnWeightAt(*arrays, connection_scale, item, cell_values).failure_key;
  ApplyStartPressureAt(*arrays, item, cell_values);
  ApplyWasSolvedOfConnectionAt(*arrays, item, marks);
  ApplyWasSolvedOfEquationAt(*arrays, item, marks);
  key += ApplyErrorTermsAt(
             *arrays,
             cell_values,
             1e-5,
             item,
             {.rate = cell_values, .absolute_error = cell_values, .squared_error = cell_values},
             flags
  )
             .failure_key;
  key += ApplyRightSideSquareAt(*arrays, item, cell_values).failure_key;
  key += ComputeWorstCandidateAt(*arrays, cell_values, 1.0, item);
  key += CheckWeightedValueAt(*arrays, blobs, cell_values, ValueSource::kCarriedPressure, item).failure_key;
  blob_values[item] = ComputeWeightedRunPartialOfBlobAt(
      *arrays,
      blobs,
      cell_values,
      ValueSource::kGivenValues,
      order_by_blob,
      arrays->equation_count,
      item
  );
  key += ToEquationOffer(*arrays, {.face_place = item}, item).is_failure_writer ? 1U : 0U;
  key += ComputeAbsoluteVolumeError(cell_values[item]) > 0.0 ? 1U : 0U;
  key += ApplyMeanOfBlobAt(blobs, item, blob_values).failure_key;
  ApplyMeanRemovalAt(*arrays, blobs, blob_values, item, cell_values);
  key += ApplyOffsetOfBlobAt(blobs, item, blob_values, cell_values).failure_key;
  ApplyOffsetAt(*arrays, blobs, blob_values, item, cell_values);
  cell_values[item] += ComputeLargestOfBlock(cell_values, 64, 0) + ComputeOffsetOfBlob(1.0, 2.0).value
      + ComputeMeanOfBlob(blobs[0], 1.0).value + ComputeBlobMeanFailureKey(item);
  const SealedGasRowResult gas_row =
      ComputeSealedGasRowOfBlob(*arrays, item, step_duration, cell_values[item], velocity);
  cell_values[item] += ComputeSealedGasRightSideOfCell(*arrays, item)
      + ComputeSealedGasPressureOfBlob(*arrays, item, pressure) + gas_row.volume_error + gas_row.rate
      + ComputeMaterialVelocityOfFace(*arrays, item, pressure)
      + ComputeFlowChangeOfMaterialFace(*arrays, item, pressure, nullptr, GivenTerms::kLeftOut)
      + ComputeFlowChangeOfMaterialFace(*arrays, item, pressure, velocity, GivenTerms::kIncluded)
      + ComputePushOfMaterialFace(*arrays, item, pressure, step_duration)
      + ComputeMotionFlowOfPush({.solid_index = item}, velocity, nullptr)
      + ComputeMotionFlowOfPush({.solid_index = item}, velocity, pressure);
  cell_values[item] +=
      ComputeSealedGasVolumeErrorOfBlob(*arrays, item, step_duration, cell_values[item], velocity, GivenTerms::kLeftOut)
          .value
      + ComputeSealedGasOwnWeightOfBlob(*arrays, item, step_duration, connection_scale).value;
  failure_keys[item] = key;
}

TEST(ApplyEveryEquationStep, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &ApplyEveryEquationStep;
  EXPECT_NE(function_address, nullptr);
}

}  // namespace
}  // namespace fluidity::pressure
