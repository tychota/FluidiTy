// Proves that the shared header viscosity/fitted_change.h compiles as GPU code: label no_gpu.
//
// The GPU function below is never launched. Compiling it in the CUDA container makes the CUDA compiler generate GPU
// code for both forms of the fit, which GPU code calls for each fitted shear point. The CUDA compiler generates GPU
// code for a shared function only where GPU code uses it, so each form is used here once. A shared header that
// includes a CPU-only header fails to compile in the CUDA container. That compile is the proof; the test only takes
// the function's address, which needs no GPU.

#include <gtest/gtest.h>

#include "fluidity/viscosity/fitted_change.h"

namespace fluidity::viscosity {
namespace {

// Reads the positions that a form of the fit takes from a plain array: position i of the array.
struct ArrayReader {
  const NearbyFacePosition* positions;

  FLUIDITY_CPU_AND_GPU NearbyFacePosition operator()(int index) const {
    return positions[index];
  }
};

// Fits the change through the positions in `positions` with the array form and with the reader form, and writes the
// first coefficient of each and the error values to `output`.
__global__ void ComputeWithEverySharedFittedChangeFunction(
    const NearbyFacePosition* positions,
    int position_count,
    double cell_width,
    double* output
) {
  FittedChange from_array{};
  FittedChange from_reader{};
  const ViscosityError array_error = ComputeFittedChange(positions, position_count, cell_width, &from_array);
  const ViscosityError reader_error =
      ComputeFittedChangeFrom(position_count, ArrayReader{.positions = positions}, cell_width, &from_reader);
  output[0] = from_array.per_axis[0][0].coefficient + kFitReach + kFitIndependence + kMaxFitPositions;
  output[1] = from_reader.per_axis[2][3].coefficient;
  output[2] = static_cast<double>(static_cast<int>(array_error)) + static_cast<double>(static_cast<int>(reader_error));
}

TEST(ComputeWithEverySharedFittedChangeFunction, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &ComputeWithEverySharedFittedChangeFunction;
  EXPECT_NE(function_address, nullptr);
}

}  // namespace
}  // namespace fluidity::viscosity
