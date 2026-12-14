// Proves that the shared header pressure/coupled_solve_steps.h compiles as GPU code: label no_gpu.
//
// The GPU functions below are never launched. Compiling them in the CUDA container makes the CUDA compiler read every
// step of the header in GPU code: the checks of the list of sealed gas blobs (ApplySealedGasBlobCellCheckAt,
// ApplySealedGasBlobFirstCellCheckAt and their failure writer), the material pass (ApplyMaterialFaceAt,
// FindMaterialFaceFailureIfKeyMatches), the gather of the faces into the balances of a cell
// (ApplyMaterialFacesToBalanceOfEquation), the destination of a connection in the grouping by blob, the hub of a blob,
// the joins of the label passes, the rank offers of the classes, the pass of the sealed gas blobs, and the steps of the
// operator, the correction, the outputs and the check of the solve (ApplyMaterialFaceTermsAt, ApplySealedGasRatioAt,
// ComputeGasDotOfBlobs, ApplySealedGasTermAt, ApplySealedGasPressureAt, ApplyCorrectionWithGasAt,
// ApplyMaterialVelocityAt, ApplySealedGasEquationAt). A shared header that includes a CPU-only header fails to compile
// in the CUDA container. That compile is the proof; the tests only take the functions' addresses, which needs no GPU.

#include <gtest/gtest.h>

#include <cstdint>

#include "fluidity/pressure/coupled_solve_steps.h"

namespace fluidity::pressure {
namespace {

// A lowering of labels that a thread would do with an atomic minimum, as one thread does it.
struct PlainLowering {
  std::uint32_t* labels;

  __device__ bool operator()(std::uint32_t item, std::uint32_t label) const {
    const bool is_lowered = labels[item] > label;
    labels[item] = is_lowered ? label : labels[item];
    return is_lowered;
  }
};

// One thread: the steps of the build of the equations that read the faces and the blobs.
__global__ void ApplyEveryBuildStep(
    const EquationCall call,
    const EquationArrays* record,
    const SealedGasBlob* blobs,
    const std::uint32_t* sealed_gas_blob_of_cell,
    CellEquation* cell_equations,
    ConnectionCoefficients* coefficients,
    std::uint32_t* end_low,
    std::uint32_t* end_high,
    double* flow_low,
    double* flow_high,
    double* divisors,
    double* right_sides,
    std::uint32_t* labels,
    std::uint32_t* hubs,
    std::uint32_t* blob_of_connection,
    std::uint64_t* failure_keys
) {
  const std::uint32_t item = threadIdx.x;
  failure_keys[item] = ApplySealedGasBlobCellCheckAt(sealed_gas_blob_of_cell, 4, item)
      + ApplySealedGasBlobFirstCellCheckAt(blobs, sealed_gas_blob_of_cell, 64, item)
      + ApplyMaterialFaceAt(call, item, coefficients, end_low, end_high, flow_low, flow_high)
      + ApplySealedGasBlobAt(*record, blobs, 1e-3, item, divisors, right_sides) + ComputeMaterialFaceFailureKey(item)
      + ComputeSealedGasBlobCellFailureKey(item) + ComputeSealedGasBlobFirstCellFailureKey(item);
  ApplyMaterialFacesToBalanceOfEquation(*record, flow_low, flow_high, item, cell_equations);
  const PressureFailure listed = FindSealedGasBlobListFailureIfKeyMatches(blobs, sealed_gas_blob_of_cell, item, 1);
  const PressureFailure faced = FindMaterialFaceFailureIfKeyMatches(call, item, 1);
  const PressureFailure gassed = FindSealedGasBlobFailureIfKeyMatches(*record, blobs, 1e-3, item, 1);
  hubs[item] = ComputeHubOfSealedGasBlobAt(*record, item)
      + ComputeBlobDestinationOfConnectionAt(record->connections, blob_of_connection, 4, item)
      + ComputeBlobOfMaterialFaceAt(*record, cell_equations, item);
  std::uint32_t blob = 0;
  const std::uint32_t rank =
      ComputeBlobRankOfConnectionAt(record->connections[item], cell_equations, blob_of_connection, &blob);
  const bool is_joined =
      ApplySealedGasJoinAt(labels, record->connections[item], blob_of_connection, hubs, PlainLowering{labels})
      || ApplyMaterialFaceJoinAt(labels, end_low[item], end_high[item], PlainLowering{labels});
  labels[item] = rank + blob + (is_joined ? 1U : 0U) + static_cast<std::uint32_t>(listed.error)
      + static_cast<std::uint32_t>(faced.error) + static_cast<std::uint32_t>(gassed.error);
}

TEST(ApplyEveryBuildStep, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &ApplyEveryBuildStep;
  EXPECT_NE(function_address, nullptr);
}

// One thread: the steps of the operator, the correction, the outputs and the check of the solve.
__global__ void ApplyEverySolveStep(
    const EquationArrays* arrays,
    const double* direction,
    const double* pressure,
    const double* velocity_before,
    double* product,
    double* gas_sums,
    double* gas_ratios,
    double* gas_pressures,
    double* velocity_after,
    double* material_velocities,
    double* volume_errors,
    double* rates,
    std::uint64_t* failure_keys
) {
  const std::uint32_t item = threadIdx.x;
  const OfferedFailure faces = ApplyMaterialFaceTermsAt(*arrays, direction, item, product);
  ApplySealedGasRatioAt(*arrays, direction, item, gas_sums, gas_ratios);
  const OfferedFailure terms = ApplySealedGasTermAt(*arrays, gas_ratios, item, product);
  const OfferedFailure blob_pressure = ApplySealedGasPressureAt(*arrays, pressure, item, gas_pressures);
  const OfferedFailure correction =
      ApplyCorrectionWithGasAt(*arrays, pressure, velocity_before, gas_pressures, item, velocity_after);
  ApplyMaterialVelocityAt(*arrays, pressure, item, material_velocities);
  const OfferedFailure offered =
      ApplySealedGasEquationAt(*arrays, 1e-3, pressure, velocity_after, item, volume_errors, rates);
  product[item] = ComputeGasDotOfBlobs(arrays->sealed_gas_blob_count, gas_sums, gas_ratios)
      + ComputeSealedGasSumOfBlob(*arrays, item, direction);
  failure_keys[item] =
      faces.failure_key + terms.failure_key + blob_pressure.failure_key + correction.failure_key + offered.failure_key;
}

TEST(ApplyEverySolveStep, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &ApplyEverySolveStep;
  EXPECT_NE(function_address, nullptr);
}

}  // namespace
}  // namespace fluidity::pressure
