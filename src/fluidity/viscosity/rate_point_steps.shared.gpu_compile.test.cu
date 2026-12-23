// Proves that the shared header viscosity/rate_point_steps.h compiles as GPU code: label no_gpu.
//
// The GPU function below is never launched. Compiling it in the CUDA container makes the CUDA compiler generate GPU
// code for each item of the rate point build, which GPU code calls for each cell. The CUDA compiler generates GPU code
// for a shared function only where GPU code uses it, so each function is used here once. A shared header that
// includes a CPU-only header fails to compile in the CUDA container. That compile is the proof; the test only takes
// the function's address, which needs no GPU.

#include <gtest/gtest.h>

#include "fluidity/viscosity/rate_point_steps.h"

namespace fluidity::viscosity {
namespace {

// Runs the viscosity item, the coefficient count, the stretch item, the edge shear points, the fitted shear points, the
// given faces and the scale for the one cell at place 0 of `tables`, and writes a number that depends on each result to
// `output`.
__global__ void ComputeWithEverySharedRatePointStep(
    grid::GridTables tables,
    const pressure::FacePieceGeometry* face_pieces,
    const CellAmountsOnProcessor amounts,
    const EdgeShearInputs shear_inputs,
    DeformationRatePoint* points,
    FaceCoefficient* coefficients,
    double* output
) {
  const grid::CellPlaceIndex cell{.value = 0};
  const CellViscosityResult cell_viscosity = ComputeCellViscosity(tables, cell, amounts);
  const std::int32_t coefficient_count = ComputeStretchCoefficientCount(tables, face_pieces, cell);
  PointSolid solids[3] = {};  // NOLINT(modernize-avoid-c-arrays)
  const StretchPointOutputs outputs = {
      .points = points,
      .coefficients = coefficients,
      .first_coefficient = 0,
      .solids = solids,
  };
  const RatePointItemResult item = BuildStretchPointsOfCell(shear_inputs, cell, cell_viscosity.viscosity, outputs);
  CellShearPoints shear_points;
  const RatePointItemResult shear_item = BuildShearPointsOfCell(shear_inputs, cell, shear_points);
  CellFittedPoints fitted_points;
  const RatePointItemResult fitted_item = BuildFittedPointsOfCell(shear_inputs, cell, fitted_points);
  const RatePointItemResult given_item = ApplyGivenStretchFaces(shear_inputs, points, coefficients);
  const RatePointItemResult scale_item = ApplyCoefficientScale(points[0], coefficients, 1.0e-3);
  output[3] = static_cast<double>(static_cast<int>(fitted_item.error)) + static_cast<double>(fitted_points.point_count)
      + static_cast<double>(fitted_points.coefficient_count) + static_cast<double>(static_cast<int>(given_item.error))
      + static_cast<double>(static_cast<int>(scale_item.error));
  output[0] = cell_viscosity.viscosity + static_cast<double>(coefficient_count);
  output[1] = static_cast<double>(static_cast<int>(item.error))
      + static_cast<double>(static_cast<int>(cell_viscosity.item.error)) + static_cast<double>(solids[0].solid_index);
  output[2] = static_cast<double>(static_cast<int>(shear_item.error)) + static_cast<double>(shear_points.point_count)
      + static_cast<double>(shear_points.coefficient_count);
}

TEST(ComputeWithEverySharedRatePointStep, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &ComputeWithEverySharedRatePointStep;
  EXPECT_NE(function_address, nullptr);
}

}  // namespace
}  // namespace fluidity::viscosity
