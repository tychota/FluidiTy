// The pieces of the pressure solve that carry sealed gas pressures and blocking-material velocities: the forms with a
// blob buffer of pressure/coupled_solve_pieces.h, ComputeBlockingMaterialVelocities and the form of CheckFlowImbalance
// that is given the blob pressures (pressure/flow_imbalance.h). Every hand value is that of the spring fixture below.

#include "fluidity/pressure/coupled_solve_pieces.h"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/pressure/flow_imbalance.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_solve.h"
#include "fluidity/pressure/solve_pieces_steps.h"
#include "fluidity/pressure/testing/box_scenes.h"
#include "fluidity/pressure/testing/held_values.h"

namespace fluidity::pressure {
namespace {

// clang-tidy: a test expands one branch for each EXPECT_ macro, so a loop of checks counts as complex.
// NOLINTBEGIN(readability-function-cognitive-complexity)

constexpr double kSentinel = 7777.0;  // Written before a call, so a place the call forgets to write shows.
constexpr double kRelativeTolerance = 1e-15;
constexpr double kZeroTolerance = 1e-12;  // m3/s, for the values that are 0.

void CheckNearRelative(double actual, double expected, double relative_tolerance) {
  EXPECT_NEAR(actual, expected, relative_tolerance * std::abs(expected));
}

// The spring fixture of the solve's SpringStep test: one liquid cell of 1 m width and density 1 kg/m3 at (1,1,1), air
// below it that is open to the atmosphere, and above it one air cell that is the whole of sealed gas blob 0: V 1.4 m3,
// p0 1 Pa absolute, ratio 1.4, so S = V / (ratio p0 dt) = 1 m3/(Pa s), carried c Pa. Both Z pieces have area 1 m2 and
// pressure distance 0.5 m and move up at 1 m/s before pressure; the step lasts 1 s. So g = A dt / (rho d) = 2
// m3/(Pa s) on each piece, the velocity per pressure is 2 m/s/Pa, the face inertia 0.5 kg, and the blob has one
// connection, the upper piece, so its divisor is D = S + g = 3 m3/(Pa s).
struct SpringStep {
  std::unique_ptr<BoxScene> scene;
  std::unique_ptr<HeldCellValues<std::uint32_t>> blob_of_cell;
  std::unique_ptr<HeldCellValues<double>> gas_background;
  std::vector<SealedGasBlob> blobs;
  PressureEquations equations;
  grid::FacePlaceIndex lower_piece{.value = grid::kNoIndex};
  grid::FacePlaceIndex upper_piece{.value = grid::kNoIndex};
  std::uint32_t liquid_place = 0;
  std::uint32_t gas_place = 0;

  [[nodiscard]] EquationInputs inputs() const {
    EquationInputs built = scene->inputs();
    built.geometry.step_duration = 1.0;
    built.sealed_gas_blobs = std::span<const SealedGasBlob>(blobs);
    built.sealed_gas_blob_of_cell = &blob_of_cell->values;
    built.gas_pressure_above_background = &gas_background->values;
    return built;
  }
};

bool BuildSpringStep(double carried_gas_pressure, SpringStep& built) {
  built.scene = BuildBoxScene({.x = 4, .y = 4, .z = 4}, BoxBuffers::kBuild, 0, 1, 1.0);
  EXPECT_NE(built.scene, nullptr);
  if (built.scene == nullptr) {
    return false;
  }
  BoxScene& scene = *built.scene;
  const std::size_t cell_place_count = scene.CellPlaceCount();
  for (std::size_t place = 0; place < cell_place_count; ++place) {
    scene.arrays.mixture_density.data()[place] = 1.0;
  }
  scene.MakeAir({.x = 1, .y = 1, .z = 0});
  scene.MakeLiquid({.x = 1, .y = 1, .z = 1});
  scene.MakeAir({.x = 1, .y = 1, .z = 2});
  scene.OpenPieces();
  built.lower_piece = scene.FindFaceBetween({.x = 1, .y = 1, .z = 0}, {.x = 1, .y = 1, .z = 1});
  built.upper_piece = scene.FindFaceBetween({.x = 1, .y = 1, .z = 1}, {.x = 1, .y = 1, .z = 2});
  EXPECT_NE(built.lower_piece.value, grid::kNoIndex);
  EXPECT_NE(built.upper_piece.value, grid::kNoIndex);
  scene.arrays.velocity_before_pressure.data()[built.lower_piece.value] = 1.0;
  scene.arrays.velocity_before_pressure.data()[built.upper_piece.value] = 1.0;
  built.blob_of_cell = BuildHeldCellValuesOnHeap<std::uint32_t>(scene.test_grid.grid, kNoBlob);
  built.gas_background = BuildHeldCellValuesOnHeap<double>(scene.test_grid.grid, 0.0);
  EXPECT_NE(built.blob_of_cell, nullptr);
  EXPECT_NE(built.gas_background, nullptr);
  if (built.blob_of_cell == nullptr || built.gas_background == nullptr) {
    return false;
  }
  built.gas_place = scene.PlaceOf({.x = 1, .y = 1, .z = 2});
  built.liquid_place = scene.PlaceOf({.x = 1, .y = 1, .z = 1});
  built.blob_of_cell->values.data()[built.gas_place] = 0;
  built.blobs.push_back({
      .first_cell_index = {.value = built.gas_place},
      .gas_volume = 1.4,
      .background_pressure = 1.0,
      .heat_ratio = 1.4,
      .pressure_above_atmosphere = carried_gas_pressure,
      .heat_volume_rate = 0.0,
      .boundary_volume_rate = 0.0,
  });
  const std::expected<PressureEquations, PressureFailure> equations =
      BuildPressureEquations(built.inputs(), *scene.held.buffers);
  EXPECT_TRUE(equations.has_value());
  if (!equations.has_value()) {
    return false;
  }
  built.equations = *equations;
  return true;
}

// The arrays of one call on a spring fixture: the pressure of the liquid cell, the velocity of both Z pieces, the blob
// pressure q and room for the outputs, every output place holding kSentinel.
struct SpringArrays {
  std::unique_ptr<HeldCellValues<double>> pressure;
  std::unique_ptr<HeldCellValues<double>> cell_output;
  std::unique_ptr<HeldFaceValues<double>> velocity;
  std::unique_ptr<HeldFaceValues<double>> face_output;
  Buffer<double> gas_pressure;
  Buffer<double> gas_output;
};

// clang-tidy: the two pressures are named for what they hold.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
bool BuildSpringArrays(const SpringStep& spring, double liquid_pressure, double gas_pressure, SpringArrays& arrays) {
  const grid::StaggeredGrid& staggered_grid = spring.scene->test_grid.grid;
  arrays.pressure = BuildHeldCellValuesOnHeap<double>(staggered_grid, 0.0);
  arrays.cell_output = BuildHeldCellValuesOnHeap<double>(staggered_grid, kSentinel);
  arrays.velocity = BuildHeldFaceValuesOnHeap<double>(staggered_grid, 0.0);
  arrays.face_output = BuildHeldFaceValuesOnHeap<double>(staggered_grid, kSentinel);
  auto built_gas = BuildBuffer<double>(RunOn::kCpu, 1);
  auto built_output = BuildBuffer<double>(RunOn::kCpu, 1);
  const bool is_built = arrays.pressure != nullptr && arrays.cell_output != nullptr && arrays.velocity != nullptr
      && arrays.face_output != nullptr && built_gas.has_value() && built_output.has_value();
  EXPECT_TRUE(is_built);
  if (!is_built) {
    return false;
  }
  arrays.gas_pressure = std::move(*built_gas);
  arrays.gas_output = std::move(*built_output);
  arrays.pressure->values.data()[spring.liquid_place] = liquid_pressure;
  arrays.velocity->values.data()[spring.lower_piece.value] = 0.5;
  arrays.velocity->values.data()[spring.upper_piece.value] = 0.5;
  arrays.gas_pressure.data()[0] = gas_pressure;
  arrays.gas_output.data()[0] = kSentinel;
  return true;
}

CellConnection& FindConnectionToEdit(const SpringStep& spring, grid::FacePlaceIndex face_piece) {
  PressureArrays& arrays = ToPressureArrays(*spring.scene->held.buffers);
  for (std::uint32_t index = 0; index < spring.equations.connection_count; ++index) {
    if (arrays.connections.data()[index].face_piece_index.value == face_piece.value) {
      return arrays.connections.data()[index];
    }
  }
  ADD_FAILURE() << "no connection at the face piece";
  return arrays.connections.data()[0];
}

TEST(CoupledSolvePieces, SealedGasEquationFromGivenPressure) {
  // Spring step, p = 0.25 Pa in the cell, 0.5 m/s on both Z pieces (the solved case of the solve's SpringStep test).
  // Blob equation (C2): E = inflow(u) + heat + boundary - S (q - c). The blob's one connection is the upper piece,
  // whose air end is its high end, so s = -1 and the inflow is - s (A u) = +1 x 0.5 = 0.5 m3/s. With q = 0.5 Pa: E =
  // 0.5 - 1 x (0.5 - 0) = 0. With q = 0.6 Pa: E = 0.5 - 0.6 = -0.1 m3/s. The cell's flow of the given velocity is 0.5
  // m3/s in through the lower piece and 0.5 m3/s out through the upper one, so its error is 0 whatever q is (its flow
  // imbalance before pressure is 1 - 1 = 0, the lower piece adds 1 x (0.5 - 1) = -0.5 and the upper piece, leaving,
  // adds +0.5); with no squeeze allowance and no added volume rate that holds for kIncluded and kLeftOut. kLeftOut
  // counts the same blob equation: open areas only and no c, 0.5 - 1 x q: -0.1 at q = 0.6.
  SpringStep spring;
  ASSERT_TRUE(BuildSpringStep(0.0, spring));
  SpringArrays arrays;
  ASSERT_TRUE(BuildSpringArrays(spring, 0.25, 0.5, arrays));
  const auto run = [&](GivenTerms given_terms) {
    return ComputeVolumeError(
        spring.equations,
        arrays.pressure->values,
        arrays.gas_pressure,
        arrays.velocity->values,
        given_terms,
        arrays.cell_output->values,
        arrays.gas_output
    );
  };
  ASSERT_TRUE(run(GivenTerms::kIncluded).has_value());
  EXPECT_NEAR(arrays.gas_output.data()[0], 0.0, kZeroTolerance);
  EXPECT_NEAR(arrays.cell_output->values.data()[spring.liquid_place], 0.0, kZeroTolerance);
  arrays.gas_pressure.data()[0] = 0.6;
  ASSERT_TRUE(run(GivenTerms::kIncluded).has_value());
  CheckNearRelative(arrays.gas_output.data()[0], -0.1, kRelativeTolerance);
  EXPECT_NEAR(arrays.cell_output->values.data()[spring.liquid_place], 0.0, kZeroTolerance);
  arrays.gas_output.data()[0] = kSentinel;
  ASSERT_TRUE(run(GivenTerms::kLeftOut).has_value());
  CheckNearRelative(arrays.gas_output.data()[0], -0.1, kRelativeTolerance);
  EXPECT_NEAR(arrays.cell_output->values.data()[spring.liquid_place], 0.0, kZeroTolerance);
}

TEST(CoupledSolvePieces, SealedGasEquationCountsTheHeatAndBoundaryRatesAndCarriedPressure) {
  // As the equation above with c = 0.3 Pa, heat_volume_rate 0.02 and boundary_volume_rate 0.03 m3/s, q = 0.5 Pa and 0.5
  // m/s: kIncluded E = 0.5 + 0.02 + 0.03 - 1 x (0.5 - 0.3) = 0.35 m3/s; kLeftOut leaves out the rates, the solid
  // volume rate and c: 0.5 - 1 x 0.5 = 0.
  SpringStep spring;
  ASSERT_TRUE(BuildSpringStep(0.3, spring));
  spring.blobs[0].heat_volume_rate = 0.02;
  spring.blobs[0].boundary_volume_rate = 0.03;
  const std::expected<PressureEquations, PressureFailure> rebuilt =
      BuildPressureEquations(spring.inputs(), *spring.scene->held.buffers);
  ASSERT_TRUE(rebuilt.has_value());
  spring.equations = *rebuilt;
  SpringArrays arrays;
  ASSERT_TRUE(BuildSpringArrays(spring, 0.25, 0.5, arrays));
  ASSERT_TRUE(ComputeVolumeError(
                  spring.equations,
                  arrays.pressure->values,
                  arrays.gas_pressure,
                  arrays.velocity->values,
                  GivenTerms::kIncluded,
                  arrays.cell_output->values,
                  arrays.gas_output
  )
                  .has_value());
  CheckNearRelative(arrays.gas_output.data()[0], 0.35, 1e-14);
  ASSERT_TRUE(ComputeVolumeError(
                  spring.equations,
                  arrays.pressure->values,
                  arrays.gas_pressure,
                  arrays.velocity->values,
                  GivenTerms::kLeftOut,
                  arrays.cell_output->values,
                  arrays.gas_output
  )
                  .has_value());
  EXPECT_NEAR(arrays.gas_output.data()[0], 0.0, kZeroTolerance);
}

TEST(CoupledSolvePieces, SealedGasBlobSqueezeWithSolidVolumeRate) {
  // The spring step with a blob of 2.8 m3 (S = 2.8 / (1.4 x 1 x 1) = 2 m3/(Pa s)) and a solid volume rate of 0.1 m3/s
  // on the upper connection, q = 0.5 Pa, c = 0 and 0.5 m/s on both pieces. The blob's inflow is A u + solid volume rate
  // = 0.5 + 0.1 = 0.6 m3/s. kIncluded: E = 0.6 - 2 x (0.5 - 0) = -0.4 m3/s. kLeftOut leaves the solid volume rate out
  // and keeps the whole squeeze term S q: E = 0.5 - 2 x 0.5 = -0.5 m3/s. A form that dropped S (or took S = 1) would
  // give +0.1 and 0 for the two.
  SpringStep spring;
  ASSERT_TRUE(BuildSpringStep(0.0, spring));
  spring.blobs[0].gas_volume = 2.8;
  const std::expected<PressureEquations, PressureFailure> rebuilt =
      BuildPressureEquations(spring.inputs(), *spring.scene->held.buffers);
  ASSERT_TRUE(rebuilt.has_value());
  spring.equations = *rebuilt;
  FindConnectionToEdit(spring, spring.upper_piece).solid_volume_rate = 0.1;
  SpringArrays arrays;
  ASSERT_TRUE(BuildSpringArrays(spring, 0.25, 0.5, arrays));
  const auto run = [&](GivenTerms given_terms) {
    return ComputeVolumeError(
        spring.equations,
        arrays.pressure->values,
        arrays.gas_pressure,
        arrays.velocity->values,
        given_terms,
        arrays.cell_output->values,
        arrays.gas_output
    );
  };
  ASSERT_TRUE(run(GivenTerms::kIncluded).has_value());
  CheckNearRelative(arrays.gas_output.data()[0], -0.4, 1e-14);
  ASSERT_TRUE(run(GivenTerms::kLeftOut).has_value());
  CheckNearRelative(arrays.gas_output.data()[0], -0.5, 1e-14);
}

TEST(ComputePressurePush, SealedGasFarEndFromGivenPressure) {
  // Spring step, p = 0.25 Pa, q = 0.5 Pa. Lower piece: low end the open air at reference 0, high end the cell: push =
  // dt A (p_low - p_high) = 1 x 1 x (0 - 0.25) = -0.25 N s. Upper piece: low end the cell, high end the blob at q +
  // reference = 0.5 + 0: push = 1 x 1 x (0.25 - 0.5) = -0.25 N s. Both GivenTerms give the same, as the references and
  // jumps are 0. A face inertia of A d rho = 0.5 kg turns it into velocity 1 + (-0.25 / 0.5) = 0.5 m/s on both.
  SpringStep spring;
  ASSERT_TRUE(BuildSpringStep(0.0, spring));
  SpringArrays arrays;
  ASSERT_TRUE(BuildSpringArrays(spring, 0.25, 0.5, arrays));
  auto face_inertia = BuildHeldFaceValues<double>(spring.scene->test_grid.grid, kSentinel);
  ASSERT_TRUE(face_inertia.has_value());
  ASSERT_TRUE(ComputeFaceInertia(spring.equations, face_inertia->values).has_value());
  for (const GivenTerms given_terms : {GivenTerms::kIncluded, GivenTerms::kLeftOut}) {
    ASSERT_TRUE(ComputePressurePush(
                    spring.equations,
                    arrays.pressure->values,
                    arrays.gas_pressure,
                    given_terms,
                    arrays.face_output->values
    )
                    .has_value());
    for (const grid::FacePlaceIndex piece : {spring.lower_piece, spring.upper_piece}) {
      const double push = arrays.face_output->values.data()[piece.value];
      CheckNearRelative(push, -0.25, kRelativeTolerance);
      CheckNearRelative(face_inertia->values.data()[piece.value], 0.5, kRelativeTolerance);
      CheckNearRelative(1.0 + (push / face_inertia->values.data()[piece.value]), 0.5, kRelativeTolerance);
    }
  }
}

TEST(ComputePressurePush, SealedGasFarEndCarriesItsReferencePressure) {
  // The upper piece's air end carries a reference pressure of 0.1 Pa (surface tension): the far end of kIncluded is q +
  // reference = 0.5 + 0.1 = 0.6 Pa and the push 1 x 1 x (0.25 - 0.6) = -0.35 N s; kLeftOut counts the reference as 0:
  // -0.25 N s. The lower piece is unchanged: -0.25 N s. A push that dropped the reference would give -0.25 for
  // kIncluded.
  SpringStep spring;
  ASSERT_TRUE(BuildSpringStep(0.0, spring));
  FindConnectionToEdit(spring, spring.upper_piece).reference_pressure = 0.1;
  SpringArrays arrays;
  ASSERT_TRUE(BuildSpringArrays(spring, 0.25, 0.5, arrays));
  ASSERT_TRUE(ComputePressurePush(
                  spring.equations,
                  arrays.pressure->values,
                  arrays.gas_pressure,
                  GivenTerms::kIncluded,
                  arrays.face_output->values
  )
                  .has_value());
  CheckNearRelative(arrays.face_output->values.data()[spring.upper_piece.value], -0.35, kRelativeTolerance);
  CheckNearRelative(arrays.face_output->values.data()[spring.lower_piece.value], -0.25, kRelativeTolerance);
  ASSERT_TRUE(ComputePressurePush(
                  spring.equations,
                  arrays.pressure->values,
                  arrays.gas_pressure,
                  GivenTerms::kLeftOut,
                  arrays.face_output->values
  )
                  .has_value());
  CheckNearRelative(arrays.face_output->values.data()[spring.upper_piece.value], -0.25, kRelativeTolerance);
  CheckNearRelative(arrays.face_output->values.data()[spring.lower_piece.value], -0.25, kRelativeTolerance);
}

TEST(ComputeOwnWeight, SealedGasOwnWeight) {
  // Spring step: the blob's weight is S + sum of g x scale over its connections. One connection, the upper piece. With
  // scale 0.5 on every piece: 1 + 2 x 0.5 = 2 m3/(Pa s); the cell's is 2 x 0.5 + 2 x 0.5 = 2. With a null scale: 1 + 2
  // = 3 = D_j, the divisor the build keeps, bit for bit.
  SpringStep spring;
  ASSERT_TRUE(BuildSpringStep(0.0, spring));
  SpringArrays arrays;
  ASSERT_TRUE(BuildSpringArrays(spring, 0.25, 0.5, arrays));
  auto scale = BuildHeldFaceValues<double>(spring.scene->test_grid.grid, 0.5);
  ASSERT_TRUE(scale.has_value());
  ASSERT_TRUE(
      ComputeOwnWeight(spring.equations, &scale->values, arrays.cell_output->values, arrays.gas_output).has_value()
  );
  CheckNearRelative(arrays.gas_output.data()[0], 2.0, kRelativeTolerance);
  CheckNearRelative(arrays.cell_output->values.data()[spring.liquid_place], 2.0, kRelativeTolerance);
  ASSERT_TRUE(ComputeOwnWeight(spring.equations, nullptr, arrays.cell_output->values, arrays.gas_output).has_value());
  CheckNearRelative(arrays.gas_output.data()[0], 3.0, kRelativeTolerance);
  CheckNearRelative(arrays.cell_output->values.data()[spring.liquid_place], 4.0, kRelativeTolerance);
  EXPECT_EQ(arrays.gas_output.data()[0], spring.equations.arrays->sealed_gas_divisors[0]);
}

TEST(ComputeOwnWeight, SealedGasScaleNotFinite_IsBadInputAtTheFacePiece) {
  SpringStep spring;
  ASSERT_TRUE(BuildSpringStep(0.0, spring));
  SpringArrays arrays;
  ASSERT_TRUE(BuildSpringArrays(spring, 0.25, 0.5, arrays));
  auto scale = BuildHeldFaceValues<double>(spring.scene->test_grid.grid, 0.5);
  ASSERT_TRUE(scale.has_value());
  scale->values.data()[spring.upper_piece.value] = -1.0;
  const auto done = ComputeOwnWeight(spring.equations, &scale->values, arrays.cell_output->values, arrays.gas_output);
  ASSERT_FALSE(done.has_value());
  EXPECT_EQ(done.error().error, PressureError::kBadInput);
  EXPECT_EQ(done.error().face_piece_index.value, spring.upper_piece.value);
}

TEST(ComputeStartPressure, SealedGasStartIsCarried) {
  // Spring step with the blob carried at 0.3 Pa: c_j = pressure_above_atmosphere = 0.3 exactly. The liquid cell carries
  // 0 here, so its start is 0.
  SpringStep spring;
  ASSERT_TRUE(BuildSpringStep(0.3, spring));
  SpringArrays arrays;
  ASSERT_TRUE(BuildSpringArrays(spring, 0.25, 0.5, arrays));
  ASSERT_TRUE(ComputeStartPressure(spring.equations, arrays.cell_output->values, arrays.gas_output).has_value());
  EXPECT_EQ(arrays.gas_output.data()[0], 0.3);
  EXPECT_EQ(arrays.cell_output->values.data()[spring.liquid_place], 0.0);
}

TEST(CoupledSolvePieces, SealedGasBlobBufferShorterThanTheCount_IsBadInputAndWritesNothing) {
  SpringStep spring;
  ASSERT_TRUE(BuildSpringStep(0.3, spring));
  SpringArrays arrays;
  ASSERT_TRUE(BuildSpringArrays(spring, 0.25, 0.5, arrays));
  auto empty_input = BuildBuffer<double>(RunOn::kCpu, 0);
  auto empty_output = BuildBuffer<double>(RunOn::kCpu, 0);
  ASSERT_TRUE(empty_input.has_value() && empty_output.has_value());
  const auto expect_nothing_written = [&] {
    for (std::size_t place = 0; place < spring.scene->CellPlaceCount(); ++place) {
      EXPECT_EQ(arrays.cell_output->values.data()[place], kSentinel);
    }
    EXPECT_EQ(arrays.face_output->values.data()[spring.lower_piece.value], kSentinel);
    EXPECT_EQ(arrays.face_output->values.data()[spring.upper_piece.value], kSentinel);
  };
  EXPECT_EQ(
      ComputePressurePush(
          spring.equations,
          arrays.pressure->values,
          *empty_input,
          GivenTerms::kIncluded,
          arrays.face_output->values
      )
          .error()
          .error,
      PressureError::kBadInput
  );
  EXPECT_EQ(
      ComputeVolumeError(
          spring.equations,
          arrays.pressure->values,
          arrays.gas_pressure,
          arrays.velocity->values,
          GivenTerms::kIncluded,
          arrays.cell_output->values,
          *empty_output
      )
          .error()
          .error,
      PressureError::kBadInput
  );
  EXPECT_EQ(
      ComputeOwnWeight(spring.equations, nullptr, arrays.cell_output->values, *empty_output).error().error,
      PressureError::kBadInput
  );
  EXPECT_EQ(
      ComputeStartPressure(spring.equations, arrays.cell_output->values, *empty_output).error().error,
      PressureError::kBadInput
  );
  expect_nothing_written();
}

// ---- A blocking material ----

// One liquid cell of 0.1 m and 1000 kg/m3 at (1,1,1) with air below it and a blocking material on its top piece,
// which borders the solid cell above: the material face has one solved end, the cell (low end of the piece). The
// material has A 0.01 m2, m 0.5 kg and u* 0 m/s; a step of 0.01 s, so the velocity per pressure of the material is dt A
// / m = 2e-4 m/s/Pa.
struct LiquidUnderMaterial {
  std::unique_ptr<BoxScene> scene;
  std::vector<BlockingMaterialFace> faces;
  PressureEquations equations;
  std::uint32_t liquid_place = 0;
};

bool BuildLiquidUnderMaterial(LiquidUnderMaterial& built) {
  built.scene = BuildBoxScene({.x = 4, .y = 4, .z = 4}, BoxBuffers::kBuild, 1);
  EXPECT_NE(built.scene, nullptr);
  if (built.scene == nullptr) {
    return false;
  }
  BoxScene& scene = *built.scene;
  scene.MakeAir({.x = 1, .y = 1, .z = 0});
  scene.MakeLiquid({.x = 1, .y = 1, .z = 1});
  scene.OpenPieces();
  const grid::FacePlaceIndex air_piece = scene.FindFaceBetween({.x = 1, .y = 1, .z = 0}, {.x = 1, .y = 1, .z = 1});
  const grid::FacePlaceIndex lid = scene.FindFaceBetween({.x = 1, .y = 1, .z = 1}, {.x = 1, .y = 1, .z = 2});
  EXPECT_NE(air_piece.value, grid::kNoIndex);
  EXPECT_NE(lid.value, grid::kNoIndex);
  scene.snapshot.stored->face_pieces.data()[air_piece.value] = {.open_area = 0.01, .pressure_distance = 0.1};
  scene.arrays.velocity_before_pressure.data()[air_piece.value] = 1.0;
  built.faces.push_back({
      .face_piece_index = lid,
      .material_set = 0,
      .blocked_area = 0.01,
      .face_mass = 0.5,
      .velocity_before_pressure = 0.0,
      .coverage_volume_rate = 0.0,
  });
  EquationInputs inputs = scene.inputs();
  inputs.geometry.step_duration = 0.01;
  inputs.blocking_material_faces = std::span<const BlockingMaterialFace>(built.faces);
  const std::expected<PressureEquations, PressureFailure> equations =
      BuildPressureEquations(inputs, *scene.held.buffers);
  EXPECT_TRUE(equations.has_value());
  if (!equations.has_value()) {
    return false;
  }
  built.equations = *equations;
  built.liquid_place = scene.PlaceOf({.x = 1, .y = 1, .z = 1});
  return true;
}

TEST(ComputeBlockingMaterialVelocities, MatchesFormula) {
  // The material's velocity after the pressure is u* + (dt A / m) (p_low - p_high) with the solid end at 0: 0 + 2e-4 x
  // (3000 - 0) = 0.6 m/s. A span of 2 or of 0 values for the one face is the wrong size: kBadInput, nothing written.
  LiquidUnderMaterial material;
  ASSERT_TRUE(BuildLiquidUnderMaterial(material));
  auto pressure = BuildHeldCellValues<double>(material.scene->test_grid.grid, 0.0);
  ASSERT_TRUE(pressure.has_value());
  pressure->values.data()[material.liquid_place] = 3000.0;
  std::array<double, 1> velocity = {kSentinel};
  ASSERT_TRUE(ComputeBlockingMaterialVelocities(material.equations, pressure->values, velocity).has_value());
  CheckNearRelative(velocity[0], 0.6, kRelativeTolerance);
  std::array<double, 2> too_long = {kSentinel, kSentinel};
  const auto long_done = ComputeBlockingMaterialVelocities(material.equations, pressure->values, too_long);
  ASSERT_FALSE(long_done.has_value());
  EXPECT_EQ(long_done.error().error, PressureError::kBadInput);
  EXPECT_EQ(too_long[0], kSentinel);
  EXPECT_EQ(too_long[1], kSentinel);
  const auto empty_done = ComputeBlockingMaterialVelocities(material.equations, pressure->values, std::span<double>());
  ASSERT_FALSE(empty_done.has_value());
  EXPECT_EQ(empty_done.error().error, PressureError::kBadInput);
}

TEST(ComputeBlockingMaterialVelocities, StaleEquations_IsWrongStageOrder) {
  LiquidUnderMaterial material;
  ASSERT_TRUE(BuildLiquidUnderMaterial(material));
  auto pressure = BuildHeldCellValues<double>(material.scene->test_grid.grid, 0.0);
  ASSERT_TRUE(pressure.has_value());
  const std::expected<PressureEquations, PressureFailure> rebuilt =
      BuildPressureEquations(material.scene->inputs(), *material.scene->held.buffers);
  ASSERT_TRUE(rebuilt.has_value());
  std::array<double, 1> velocity = {kSentinel};
  const auto done = ComputeBlockingMaterialVelocities(material.equations, pressure->values, velocity);
  ASSERT_FALSE(done.has_value());
  EXPECT_EQ(done.error().error, PressureError::kWrongStageOrder);
  EXPECT_EQ(velocity[0], kSentinel);
}

TEST(ComputeBlockingMaterialVelocities, PressureNotFinite_IsNotFiniteAtTheFacePiece) {
  LiquidUnderMaterial material;
  ASSERT_TRUE(BuildLiquidUnderMaterial(material));
  auto pressure = BuildHeldCellValues<double>(material.scene->test_grid.grid, 0.0);
  ASSERT_TRUE(pressure.has_value());
  pressure->values.data()[material.liquid_place] = std::numeric_limits<double>::infinity();
  std::array<double, 1> velocity = {kSentinel};
  const auto done = ComputeBlockingMaterialVelocities(material.equations, pressure->values, velocity);
  ASSERT_FALSE(done.has_value());
  EXPECT_EQ(done.error().error, PressureError::kNotFinite);
  EXPECT_EQ(done.error().face_piece_index.value, material.faces[0].face_piece_index.value);
}

// ---- The stop rule with the blob pressures given ----

TEST(CheckFlowImbalance, GivenBlobPressureChecked) {
  // Spring step, p = 0.25 Pa and 0.5 m/s on both Z pieces: the cell's error is 0 and the blob's is E = 0.5 - S (q - 0)
  // = 0.5 - q. With q = 0.5 + 1.4e-5: E = -1.4e-5 m3/s, a rate of 1.4e-5 / 1.4 m3 = 1e-5 1/s, below the limit 2e-5.
  // With q = 0.6: E = -0.1, a rate of 0.1 / 1.4 = 0.0714 1/s: kNotConverged at the blob's first cell. A blob buffer of
  // size 0 holds no value for the blob: kBadInput.
  SpringStep spring;
  ASSERT_TRUE(BuildSpringStep(0.0, spring));
  SpringArrays arrays;
  ASSERT_TRUE(BuildSpringArrays(spring, 0.25, 0.5 + 1.4e-5, arrays));
  PressureBuffers& buffers = *spring.scene->held.buffers;
  const SolveSettings settings;
  const auto accepted = CheckFlowImbalance(
      spring.equations,
      arrays.pressure->values,
      arrays.gas_pressure,
      arrays.velocity->values,
      settings,
      buffers
  );
  ASSERT_TRUE(accepted.has_value());
  CheckNearRelative(accepted->max_sealed_gas_volume_error_rate, 1e-5, 1e-9);
  EXPECT_NEAR(accepted->max_volume_error_rate, 0.0, kZeroTolerance);
  arrays.gas_pressure.data()[0] = 0.6;
  const auto failed = CheckFlowImbalance(
      spring.equations,
      arrays.pressure->values,
      arrays.gas_pressure,
      arrays.velocity->values,
      settings,
      buffers
  );
  ASSERT_FALSE(failed.has_value());
  EXPECT_EQ(failed.error().error, PressureError::kNotConverged);
  EXPECT_EQ(failed.error().cell_index.value, spring.gas_place);
  CheckNearRelative(failed.error().magnitude, 0.1 / 1.4, 1e-9);
  auto empty = BuildBuffer<double>(RunOn::kCpu, 0);
  ASSERT_TRUE(empty.has_value());
  const auto short_buffer =
      CheckFlowImbalance(spring.equations, arrays.pressure->values, *empty, arrays.velocity->values, settings, buffers);
  ASSERT_FALSE(short_buffer.has_value());
  EXPECT_EQ(short_buffer.error().error, PressureError::kBadInput);
}

TEST(CheckFlowImbalance, GivenBlobPressureNotFinite_IsBadInputAtTheBlobsFirstCell) {
  // A given blob pressure that is infinite or NaN is an input that cannot be checked: kBadInput, at the blob's first
  // cell (the cell's own equation is 0 here and passes).
  SpringStep spring;
  ASSERT_TRUE(BuildSpringStep(0.0, spring));
  SpringArrays arrays;
  ASSERT_TRUE(BuildSpringArrays(spring, 0.25, 0.5, arrays));
  PressureBuffers& buffers = *spring.scene->held.buffers;
  const SolveSettings settings;
  for (const double bad_pressure :
       {std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()}) {
    arrays.gas_pressure.data()[0] = bad_pressure;
    const auto failed = CheckFlowImbalance(
        spring.equations,
        arrays.pressure->values,
        arrays.gas_pressure,
        arrays.velocity->values,
        settings,
        buffers
    );
    ASSERT_FALSE(failed.has_value());
    EXPECT_EQ(failed.error().error, PressureError::kBadInput);
    EXPECT_EQ(failed.error().cell_index.value, spring.gas_place);
  }
}

TEST(CheckFlowImbalance, GivenBlobPressureIsNotRecovered) {
  // The form that recovers the pressure from the cell's 0.25 Pa gets p_gas = (1 + 2 x 0.25) / 3 = 0.5 Pa; the given
  // form reads q = 0.5 + 1.4e-5 as it is. The two reports differ by the 1.4e-5 Pa that was given.
  SpringStep spring;
  ASSERT_TRUE(BuildSpringStep(0.0, spring));
  SpringArrays arrays;
  ASSERT_TRUE(BuildSpringArrays(spring, 0.25, 0.5 + 1.4e-5, arrays));
  PressureBuffers& buffers = *spring.scene->held.buffers;
  const SolveSettings settings;
  const auto recovered =
      CheckFlowImbalance(spring.equations, arrays.pressure->values, arrays.velocity->values, settings, buffers);
  ASSERT_TRUE(recovered.has_value());
  EXPECT_NEAR(recovered->max_sealed_gas_volume_error_rate, 0.0, 1e-12);
  const auto given = CheckFlowImbalance(
      spring.equations,
      arrays.pressure->values,
      arrays.gas_pressure,
      arrays.velocity->values,
      settings,
      buffers
  );
  ASSERT_TRUE(given.has_value());
  CheckNearRelative(given->max_sealed_gas_volume_error_rate, 1e-5, 1e-9);
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::pressure
