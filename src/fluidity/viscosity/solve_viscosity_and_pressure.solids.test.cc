#include "fluidity/viscosity/solve_viscosity_and_pressure.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <iostream>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/pressure/coupled_solve_pieces.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_equations_steps.h"
#include "fluidity/pressure/pressure_solve.h"
#include "fluidity/pressure/solve_pieces_steps.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/viscosity/deformation_rate.h"
#include "fluidity/viscosity/rate_points.h"
#include "fluidity/viscosity/testing/coupled_terms_reference.h"
#include "fluidity/viscosity/testing/rate_point_fixture.h"
#include "fluidity/viscosity/testing/viscosity_scenes.h"
#include "fluidity/viscosity/viscosity_buffers.h"
#include "fluidity/viscosity/viscosity_error.h"
#include "fluidity/viscosity/viscous_solid_types.h"

namespace fluidity::viscosity {
namespace {

// NOLINTBEGIN(readability-function-cognitive-complexity): a test expands one branch for each EXPECT_ macro.

using testing::BuildHeldBuffers;
using testing::BuildHeldSolvedArrays;
using testing::BuildRatePointFixture;
using testing::HeldBufferLimits;
using testing::HeldSolvedArrays;
using testing::RatePointFixture;

constexpr double kViscosity = 50;  // Pa s, the coupled terms scene's.
constexpr double kSentinel = 7.0;  // What the outputs hold before a call: no solve writes it.
constexpr std::uint64_t kStaleMark = 99;  // A mark left by an earlier call.

// The limits of the comparison with the dense reference, as the coupled blob test derives them: the outer loop stops
// when pressure's check accepts, 1e-11 1/s of each equation's filled volume, and the inner solve at 1e-12 of its
// largest momentum entry.
constexpr double kAcceptanceRate = 1e-11;  // 1/s.
constexpr double kInnerTolerance = 1e-12;
constexpr double kGivenFlowSpeed = 0.3;  // m/s, the flow given through a wall's closed faces.
constexpr double kLimitRelative = 1e-8;

ViscositySettings BuildTightSettings() {
  ViscositySettings settings;
  settings.pressure_acceptance.max_volume_error_rate = kAcceptanceRate;
  settings.velocity_solve.tolerance = kInnerTolerance;
  return settings;
}

// The full coupled scene: the sealed gas blob, the near material face between cells 1 and 3, and the free plate.
testing::CoupledTermsSceneSettings BuildFullSceneSettings() {
  return {};
}

// A scene, its fixture and the arrays of a joint solve. Held by a unique_ptr: the arrays point into it.
struct SolidsRun {
  std::unique_ptr<RatePointFixture> fixture;
  std::unique_ptr<HeldSolvedArrays> solved;
};

std::unique_ptr<SolidsRun> BuildSolidsRun(const testing::CoupledTermsSceneSettings& settings) {
  auto run = std::make_unique<SolidsRun>();
  run->fixture = BuildRatePointFixture(settings);
  if (run->fixture == nullptr) {
    ADD_FAILURE() << "the scene did not build";
    return nullptr;
  }
  testing::ApplyLiquidViscosity(*run->fixture, kViscosity);
  run->solved = BuildHeldSolvedArrays(*run->fixture);
  if (run->solved == nullptr) {
    ADD_FAILURE() << "the solved arrays did not build";
    return nullptr;
  }
  return run;
}

std::expected<ViscosityResult, ViscosityFailure>
SolveSolidsRun(SolidsRun& run, const ViscositySettings& settings, const std::atomic<bool>* cancel_requested = nullptr) {
  return SolveViscosityAndPressure(
      run.fixture->ToViscosityInputs(),
      settings,
      cancel_requested,
      run.fixture->buffers(),
      run.solved->arrays,
      run.solved->extra
  );
}

void PrintCounts(const char* name, const ViscosityResult& result) {
  std::cout << name << ": " << result.pressure_iteration_count << " outer, " << result.velocity_solve_count
            << " inner solves, " << result.velocity_iteration_count << " inner iterations\n";
}

// The axis and the high cell (by number) of each of the scene's 12 liquid faces, in the unknown order of the dense
// reference: 0-1, 0-2, 0-4, 2-3, 1-5, 2-6, 3-7, 4-5, 4-6, 5-7, 6-7 and the face between cells 1 and 3, the near face.
struct LiquidFace {
  Axis axis = Axis::kX;
  int high_cell_number = 0;
};

constexpr std::array<LiquidFace, 12> kLiquidFaces = {
    LiquidFace{.axis = Axis::kX, .high_cell_number = 1},
    LiquidFace{.axis = Axis::kY, .high_cell_number = 2},
    LiquidFace{.axis = Axis::kZ, .high_cell_number = 4},
    LiquidFace{.axis = Axis::kX, .high_cell_number = 3},
    LiquidFace{.axis = Axis::kZ, .high_cell_number = 5},
    LiquidFace{.axis = Axis::kZ, .high_cell_number = 6},
    LiquidFace{.axis = Axis::kZ, .high_cell_number = 7},
    LiquidFace{.axis = Axis::kX, .high_cell_number = 5},
    LiquidFace{.axis = Axis::kY, .high_cell_number = 6},
    LiquidFace{.axis = Axis::kY, .high_cell_number = 7},
    LiquidFace{.axis = Axis::kX, .high_cell_number = 7},
    LiquidFace{.axis = Axis::kY, .high_cell_number = 3},
};
constexpr std::size_t kInteriorFaces = 11;  // The liquid faces before the near face.

grid::CellCoord ToCoord(int cell_number) {
  return {.x = cell_number % 2, .y = (cell_number / 2) % 2, .z = cell_number / 4};
}

grid::FacePlaceIndex FindLiquidFacePlace(const RatePointFixture& fixture, std::size_t index) {
  const grid::GridTables tables = fixture.staggered_grid().tables(RunOn::kCpu);
  return grid::FindFacePlace(
      tables,
      grid::ToFacePieceId(kLiquidFaces[index].axis, grid::SizeLevel{0}, ToCoord(kLiquidFaces[index].high_cell_number))
  );
}

grid::CellPlaceIndex FindCellPlaceOf(const RatePointFixture& fixture, int cell_number) {
  const grid::GridTables tables = fixture.staggered_grid().tables(RunOn::kCpu);
  return grid::FindCellPlace(tables, grid::ToCellId(grid::SizeLevel{0}, ToCoord(cell_number)));
}

double FindLargestAbsolute(std::span<const double> values) {
  double largest = 0;
  for (const double value : values) {
    largest = std::max(largest, std::abs(value));
  }
  return largest;
}

std::uint64_t ToBits(double value) {
  return std::bit_cast<std::uint64_t>(value);
}

// One joint step of the full scene is the dense reference's step, against both routes of the dense solve: the 11 liquid
// face velocities, the near face's w, the plate's six numbers, the 7 cell pressures and the blob pressure.
TEST(SolveViscosityAndPressureWithSolids, FullSceneOneStep_IsTheDenseReferencesStep) {
  const std::unique_ptr<SolidsRun> run = BuildSolidsRun(BuildFullSceneSettings());
  ASSERT_NE(run, nullptr);
  ASSERT_EQ(run->fixture->scene->equations.blocking_material_face_count, 1U);
  ASSERT_EQ(run->fixture->scene->material_faces.size(), 1U);
  ASSERT_EQ(run->fixture->scene->free_solids.size(), 1U);
  const CoupledTermsReference reference = BuildCoupledTermsReference({.viscosity = kViscosity});
  const std::optional<DenseStepResult> dense = SolveStepThroughPressure(reference);
  const std::optional<DenseStepResult> dense_saddle = SolveStepThroughSaddlePoint(reference);
  ASSERT_TRUE(dense.has_value());
  ASSERT_TRUE(dense_saddle.has_value());

  const std::expected<ViscosityResult, ViscosityFailure> result = SolveSolidsRun(*run, BuildTightSettings());
  ASSERT_TRUE(result.has_value()) << "error " << static_cast<int>(result.error().error);
  PrintCounts("full scene, one step", *result);
  // The numbers are exact: the same operations in the same order, with no fused multiply-add. The four stretch z
  // points under the plate read its motion in E, so the plate's velocity along z and its tilts are in the operator.
  EXPECT_EQ(result->pressure_iteration_count, 8);
  EXPECT_EQ(result->velocity_iteration_count, 251);
  EXPECT_EQ(run->solved->arrays.step_try, run->fixture->scene->equations.step_try);

  const pressure::SolvedArrays& outputs = run->solved->arrays;
  const std::span<const double> dense_faces(dense->velocity.data(), kInteriorFaces);
  const double velocity_scale = FindLargestAbsolute(dense_faces);
  double largest_velocity_difference = 0;
  for (std::size_t unknown = 0; unknown < kInteriorFaces; ++unknown) {
    const grid::FacePlaceIndex face = FindLiquidFacePlace(*run->fixture, unknown);
    ASSERT_NE(face.value, grid::kNoIndex);
    const double built = outputs.velocity_after_pressure->data()[face.value];
    largest_velocity_difference = std::max(largest_velocity_difference, std::abs(built - dense->velocity[unknown]));
    EXPECT_NEAR(built, dense->velocity[unknown], kLimitRelative * velocity_scale) << reference.unknown_names[unknown];
    EXPECT_NEAR(built, dense_saddle->velocity[unknown], kLimitRelative * velocity_scale)
        << reference.unknown_names[unknown];
  }
  // The near face's w, in the coupling span and in the blocking face's entry.
  const double dense_near_face_velocity = dense->velocity[kUnknownNearFace];
  ASSERT_EQ(run->solved->extra.material_face_velocity_after_solve.size(), 1U);
  const double near_face_velocity = run->solved->extra.material_face_velocity_after_solve[0];
  EXPECT_NEAR(near_face_velocity, dense_near_face_velocity, kLimitRelative * velocity_scale);
  EXPECT_EQ(ToBits(outputs.blocking_material_velocity_after_pressure[0]), ToBits(near_face_velocity));
  // The plate's motion.
  ASSERT_EQ(run->solved->extra.free_solid_motion.size(), 6U);
  const std::span<const double> dense_motion(dense->velocity.data() + kUnknownSolidMotion, 6);
  const double motion_scale = FindLargestAbsolute(dense_motion);
  double largest_motion_difference = 0;
  for (std::size_t value = 0; value < 6; ++value) {
    const double built = run->solved->extra.free_solid_motion[value];
    largest_motion_difference = std::max(largest_motion_difference, std::abs(built - dense_motion[value]));
    EXPECT_NEAR(built, dense_motion[value], kLimitRelative * motion_scale) << "motion " << value;
  }
  // The pressures.
  const double pressure_scale = FindLargestAbsolute(dense->pressure);
  double largest_pressure_difference = 0;
  for (int cell_number = 1; cell_number < 8; ++cell_number) {
    const grid::CellPlaceIndex cell = FindCellPlaceOf(*run->fixture, cell_number);
    ASSERT_NE(cell.value, grid::kNoIndex);
    const double built = outputs.pressure->data()[cell.value];
    const double expected = dense->pressure[static_cast<std::size_t>(cell_number - 1)];
    largest_pressure_difference = std::max(largest_pressure_difference, std::abs(built - expected));
    EXPECT_NEAR(built, expected, kLimitRelative * pressure_scale) << "cell " << cell_number;
  }
  ASSERT_EQ(outputs.sealed_gas_pressure.size(), 1U);
  EXPECT_NEAR(outputs.sealed_gas_pressure[0], dense->pressure[kPressureBlob], kLimitRelative * pressure_scale);
  EXPECT_NEAR(outputs.sealed_gas_pressure[0], dense_saddle->pressure[kPressureBlob], kLimitRelative * pressure_scale);
  std::cout << "full scene: largest velocity difference " << largest_velocity_difference << " m/s (dense scale "
            << velocity_scale << "), near face w " << near_face_velocity << " (dense " << dense_near_face_velocity
            << "), largest motion difference " << largest_motion_difference << " (dense scale " << motion_scale
            << "), largest pressure difference " << largest_pressure_difference << " Pa (dense scale " << pressure_scale
            << ")\n";
}

// Every output array holds the sentinel, and the mark is stale, as a caller's arrays do before a call.
void ApplySentinels(SolidsRun& run) {
  pressure::SolvedArrays& outputs = run.solved->arrays;
  const std::size_t cell_places = std::size_t{outputs.pressure->block_count()} * grid::kCellPlacesPerBlock;
  const std::size_t face_places =
      std::size_t{outputs.velocity_after_pressure->block_count()} * grid::kFacePlacesPerBlock;
  std::fill_n(outputs.pressure->data(), cell_places, kSentinel);
  std::fill_n(outputs.velocity_after_pressure->data(), face_places, kSentinel);
  std::ranges::fill(outputs.blocking_material_velocity_after_pressure, kSentinel);
  std::ranges::fill(outputs.sealed_gas_pressure, kSentinel);
  std::ranges::fill(run.solved->extra.material_face_velocity_after_solve, kSentinel);
  std::ranges::fill(run.solved->extra.free_solid_motion, kSentinel);
  outputs.step_try = kStaleMark;
}

// Whether every output array still holds the sentinel and the mark is 0 (the call failed and wrote nothing).
void CheckOutputsAreUntouched(const SolidsRun& run) {
  const pressure::SolvedArrays& outputs = run.solved->arrays;
  EXPECT_EQ(outputs.step_try, 0U);
  const std::size_t cell_places = std::size_t{outputs.pressure->block_count()} * grid::kCellPlacesPerBlock;
  const std::size_t face_places =
      std::size_t{outputs.velocity_after_pressure->block_count()} * grid::kFacePlacesPerBlock;
  for (std::size_t place = 0; place < cell_places; ++place) {
    ASSERT_EQ(outputs.pressure->data()[place], kSentinel) << "cell place " << place;
  }
  for (std::size_t place = 0; place < face_places; ++place) {
    ASSERT_EQ(outputs.velocity_after_pressure->data()[place], kSentinel) << "face place " << place;
  }
  for (const double value : outputs.blocking_material_velocity_after_pressure) {
    EXPECT_EQ(value, kSentinel);
  }
  for (const double value : outputs.sealed_gas_pressure) {
    EXPECT_EQ(value, kSentinel);
  }
  for (const double value : run.solved->extra.material_face_velocity_after_solve) {
    EXPECT_EQ(value, kSentinel);
  }
  for (const double value : run.solved->extra.free_solid_motion) {
    EXPECT_EQ(value, kSentinel);
  }
}

// A joint solve of `run` with the given inputs and the run's own arrays; the outputs must stay untouched when it fails.
std::expected<ViscosityResult, ViscosityFailure> SolveWithInputs(SolidsRun& run, const ViscosityInputs& inputs) {
  return SolveViscosityAndPressure(
      inputs,
      BuildTightSettings(),
      nullptr,
      run.fixture->buffers(),
      run.solved->arrays,
      run.solved->extra
  );
}

// A blocking face on another face piece than its near face's is not one source, even with equal mass and velocity (the
// springy layer's faces all have equal values): kBadInput naming the near face's piece, with the two place numbers.
TEST(SolveViscosityAndPressureWithSolids, BlockingFaceOnAnotherPiece_IsBadInput) {
  const std::unique_ptr<SolidsRun> run = BuildSolidsRun(BuildFullSceneSettings());
  ASSERT_NE(run, nullptr);
  const std::vector<pressure::BlockingMaterialFace>& blocking_faces = run->fixture->scene->blocking_faces;
  ASSERT_EQ(blocking_faces.size(), 1U);
  const ViscousMaterialFace& near_face = run->fixture->scene->material_faces[0];
  std::vector<pressure::BlockingMaterialFace> moved = blocking_faces;
  moved[0].face_piece_index = {.value = near_face.face_piece_index.value + 1};
  ViscosityInputs inputs = run->fixture->ToViscosityInputs();
  inputs.blocking_material_faces = moved;
  ApplySentinels(*run);
  const std::expected<ViscosityResult, ViscosityFailure> result = SolveWithInputs(*run, inputs);
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().error, ViscosityError::kBadInput);
  EXPECT_EQ(result.error().face_piece_index.value, near_face.face_piece_index.value);
  EXPECT_EQ(result.error().magnitude, static_cast<double>(near_face.face_piece_index.value));
  EXPECT_EQ(result.error().limit, static_cast<double>(moved[0].face_piece_index.value));
  CheckOutputsAreUntouched(*run);
}

// A blocking face whose face mass, velocity before pressure, blocked area or coverage differs by one unit in the last
// place from its near face's is not one source: kBadInput naming the near face's piece, with the near face's value and
// the blocking face's. Each of the four fields is changed on its own.
TEST(SolveViscosityAndPressureWithSolids, BlockingFaceValuesDiffer_IsBadInput) {
  const std::unique_ptr<SolidsRun> run = BuildSolidsRun(BuildFullSceneSettings());
  ASSERT_NE(run, nullptr);
  const std::vector<pressure::BlockingMaterialFace>& blocking_faces = run->fixture->scene->blocking_faces;
  ASSERT_EQ(blocking_faces.size(), 1U);
  const ViscousMaterialFace& near_face = run->fixture->scene->material_faces[0];
  struct OneSourceField {
    const char* name;
    double pressure::BlockingMaterialFace::* blocking_value;
    double ViscousMaterialFace::* near_value;
  };
  const std::array<OneSourceField, 4> fields = {
      OneSourceField{
          .name = "face_mass",
          .blocking_value = &pressure::BlockingMaterialFace::face_mass,
          .near_value = &ViscousMaterialFace::face_mass,
      },
      OneSourceField{
          .name = "velocity_before_pressure",
          .blocking_value = &pressure::BlockingMaterialFace::velocity_before_pressure,
          .near_value = &ViscousMaterialFace::velocity_before_pressure,
      },
      OneSourceField{
          .name = "blocked_area",
          .blocking_value = &pressure::BlockingMaterialFace::blocked_area,
          .near_value = &ViscousMaterialFace::blocked_area,
      },
      OneSourceField{
          .name = "coverage_volume_rate",
          .blocking_value = &pressure::BlockingMaterialFace::coverage_volume_rate,
          .near_value = &ViscousMaterialFace::coverage_volume_rate,
      },
  };
  for (const OneSourceField& field : fields) {
    std::vector<pressure::BlockingMaterialFace> changed = blocking_faces;
    changed[0].*field.blocking_value = std::nextafter(changed[0].*field.blocking_value, 1e9);
    ViscosityInputs inputs = run->fixture->ToViscosityInputs();
    inputs.blocking_material_faces = changed;
    ApplySentinels(*run);
    const std::expected<ViscosityResult, ViscosityFailure> result = SolveWithInputs(*run, inputs);
    ASSERT_FALSE(result.has_value()) << field.name;
    EXPECT_EQ(result.error().error, ViscosityError::kBadInput) << field.name;
    EXPECT_EQ(result.error().face_piece_index.value, near_face.face_piece_index.value) << field.name;
    EXPECT_EQ(result.error().magnitude, near_face.*field.near_value) << field.name;
    EXPECT_EQ(result.error().limit, changed[0].*field.blocking_value) << field.name;
    CheckOutputsAreUntouched(*run);
  }
  // The scene's own values are one source: the same call with the unchanged list solves.
  ApplySentinels(*run);
  EXPECT_TRUE(SolveWithInputs(*run, run->fixture->ToViscosityInputs()).has_value());
}

// A blocking face that no near face points at has no velocity unknown: kBadInput naming the blocking face's piece, with
// its index. A near face that points at none leaves the rate points unbuilt (the closed piece joins no wet quarters),
// so the scene's equations and list are given a second blocking face (the same piece, material set 1) that nothing
// points at.
TEST(SolveViscosityAndPressureWithSolids, BlockingFaceWithoutNearFace_IsBadInput) {
  const std::unique_ptr<SolidsRun> run = BuildSolidsRun(BuildFullSceneSettings());
  ASSERT_NE(run, nullptr);
  std::vector<pressure::BlockingMaterialFace> blocking_faces = run->fixture->scene->blocking_faces;
  ASSERT_EQ(blocking_faces.size(), 1U);
  blocking_faces.push_back(blocking_faces[0]);
  blocking_faces[1].material_set = 1;
  pressure::PressureEquations two_faces = run->fixture->scene->equations;
  two_faces.blocking_material_face_count = 2;
  ViscosityInputs inputs = run->fixture->ToViscosityInputs();
  inputs.pressure_equations = &two_faces;
  inputs.blocking_material_faces = blocking_faces;
  std::array<double, 2> two_velocities{};
  run->solved->arrays.blocking_material_velocity_after_pressure = std::span<double>(two_velocities);
  ApplySentinels(*run);
  const std::expected<ViscosityResult, ViscosityFailure> result = SolveWithInputs(*run, inputs);
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().error, ViscosityError::kBadInput);
  EXPECT_EQ(result.error().face_piece_index.value, blocking_faces[1].face_piece_index.value);
  EXPECT_EQ(result.error().magnitude, 1.0);
  EXPECT_EQ(run->solved->arrays.step_try, 0U);
  EXPECT_EQ(two_velocities[0], kSentinel);
  EXPECT_EQ(two_velocities[1], kSentinel);
}

// A second near face on the same piece (material set 1), for the two checks that need two near faces. The buffers are
// built again with room for both.
struct TwoNearFacesRun {
  std::unique_ptr<SolidsRun> run;
  std::vector<ViscousMaterialFace> near_faces;
  std::vector<double> material_face_velocity;  // The coupling span for two near faces.
};

TwoNearFacesRun BuildTwoNearFacesRun() {
  TwoNearFacesRun two;
  two.run = BuildSolidsRun(BuildFullSceneSettings());
  if (two.run == nullptr) {
    return two;
  }
  RatePointFixture& fixture = *two.run->fixture;
  const testing::ViscousScene& scene = *fixture.scene;
  HeldBufferLimits limits;
  limits.max_solids = static_cast<std::uint32_t>(scene.solids.size());
  limits.max_material_faces = 2;
  limits.max_free_solids = static_cast<std::uint32_t>(scene.free_solids.size());
  limits.max_sealed_gas_blobs = static_cast<std::uint32_t>(scene.sealed_gas_blobs.size());
  std::optional<testing::HeldBuffers> buffers = BuildHeldBuffers(fixture.staggered_grid(), limits);
  if (!buffers.has_value()) {
    ADD_FAILURE() << "the buffers did not build";
    two.run = nullptr;
    return two;
  }
  fixture.held_buffers.buffers.reset();
  fixture.held_buffers = std::move(*buffers);
  two.near_faces = scene.material_faces;
  ViscousMaterialFace second = two.near_faces[0];
  second.material_set = 1;
  two.near_faces.push_back(second);
  two.material_face_velocity.assign(2, kSentinel);
  two.run->solved->extra.material_face_velocity_after_solve = std::span<double>(two.material_face_velocity);
  return two;
}

// Two near faces that point at one blocking face are not one source: kBadInput naming the second one's piece, with the
// blocking face's index.
TEST(SolveViscosityAndPressureWithSolids, TwoNearFacesPointAtOne_IsBadInput) {
  TwoNearFacesRun two = BuildTwoNearFacesRun();
  ASSERT_NE(two.run, nullptr);
  ViscosityInputs inputs = two.run->fixture->ToViscosityInputs();
  inputs.rate_point_inputs.material_faces = two.near_faces;
  ApplySentinels(*two.run);
  const std::expected<ViscosityResult, ViscosityFailure> result = SolveWithInputs(*two.run, inputs);
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().error, ViscosityError::kBadInput);
  EXPECT_EQ(result.error().face_piece_index.value, two.near_faces[1].face_piece_index.value);
  EXPECT_EQ(result.error().magnitude, 0.0);
  EXPECT_EQ(result.error().limit, 0.0);
  EXPECT_EQ(two.run->solved->arrays.step_try, 0U);
  for (const double value : two.material_face_velocity) {
    EXPECT_EQ(value, kSentinel);
  }
  // The second near face pointing at the blocking face after the last one is the first rejected: when it points at a
  // blocking face beyond the list instead, the index is named with the size of the list.
  two.near_faces[1].blocking_face_index = 1;
  inputs.rate_point_inputs.material_faces = two.near_faces;
  const std::expected<ViscosityResult, ViscosityFailure> beyond = SolveWithInputs(*two.run, inputs);
  ASSERT_FALSE(beyond.has_value());
  EXPECT_EQ(beyond.error().error, ViscosityError::kBadInput);
  EXPECT_EQ(beyond.error().magnitude, 1.0);
  EXPECT_EQ(beyond.error().limit, 1.0);
}

// Entry k of blocking_material_velocity_after_pressure is the solved w of the near face that points at k, to the bit
// (and the same value as the coupling span's), and not what pressure's elimination of the face gives from the
// accepted pressures. The scene's sealed gas blob is an equation of the solve and is accepted.
TEST(SolveViscosityAndPressureWithSolids, BlockingVelocityIsSolvedMaterialFaceAndBlobEquationAccepted) {
  const std::unique_ptr<SolidsRun> run = BuildSolidsRun(BuildFullSceneSettings());
  ASSERT_NE(run, nullptr);
  ASSERT_EQ(run->fixture->scene->equations.sealed_gas_blob_count, 1U);
  const std::expected<ViscosityResult, ViscosityFailure> result = SolveSolidsRun(*run, BuildTightSettings());
  ASSERT_TRUE(result.has_value()) << "error " << static_cast<int>(result.error().error);
  const pressure::SolvedArrays& outputs = run->solved->arrays;
  ASSERT_EQ(outputs.blocking_material_velocity_after_pressure.size(), 1U);
  ASSERT_EQ(run->solved->extra.material_face_velocity_after_solve.size(), 1U);
  const double solved_w = run->solved->extra.material_face_velocity_after_solve[0];
  EXPECT_EQ(ToBits(outputs.blocking_material_velocity_after_pressure[0]), ToBits(solved_w));
  std::array<double, 1> eliminated{};
  ASSERT_TRUE(
      pressure::ComputeBlockingMaterialVelocities(run->fixture->scene->equations, *outputs.pressure, eliminated)
          .has_value()
  );
  std::cout << "near face: solved w " << solved_w << " m/s, pressure's elimination " << eliminated[0] << " m/s\n";
  EXPECT_GT(std::abs(solved_w - eliminated[0]), 1e-4 * std::abs(solved_w));
  EXPECT_TRUE(std::isfinite(outputs.sealed_gas_pressure[0]));
  EXPECT_NE(outputs.sealed_gas_pressure[0], 0.0);
  EXPECT_EQ(outputs.step_try, run->fixture->scene->equations.step_try);
}

// Two near faces on the piece between cells 1 and 3 (material sets 0 and 1), and two blocking faces on it that differ
// in blocked area (0.004 and 0.002 m2) and agree in mass and velocity, so either near face can point at either. The
// equations are built again with both blocking faces, with the two areas listed in the other order when
// `is_listed_reversed`. The run is built in place (ApplySwappableFaces): `blocking_velocity` is an array of the object
// and the run's span points at it, so the object is never returned or moved.
struct SwappableFacesRun {
  TwoNearFacesRun two;
  std::array<double, 2> blocking_velocity{};
};

void ApplySwappableFaces(SwappableFacesRun& swappable, bool is_listed_reversed) {
  swappable.two = BuildTwoNearFacesRun();
  if (swappable.two.run == nullptr) {
    return;
  }
  RatePointFixture& fixture = *swappable.two.run->fixture;
  std::vector<pressure::BlockingMaterialFace>& blocking_faces = fixture.scene->blocking_faces;
  blocking_faces.push_back(blocking_faces[0]);
  blocking_faces[1].material_set = 1;
  blocking_faces[1].blocked_area = 0.002;
  blocking_faces[1].coverage_volume_rate = blocking_faces[1].blocked_area * blocking_faces[1].velocity_before_pressure;
  if (is_listed_reversed) {
    // The list stays sorted by (face piece, material set): the areas change places, not the faces.
    std::swap(blocking_faces[0].blocked_area, blocking_faces[1].blocked_area);
    std::swap(blocking_faces[0].coverage_volume_rate, blocking_faces[1].coverage_volume_rate);
  }
  if (!testing::ApplyStepStart(fixture, nullptr).has_value()) {
    ADD_FAILURE() << "the equations did not build with two blocking faces";
    swappable.two.run = nullptr;
    return;
  }
  swappable.two.run->solved->arrays.blocking_material_velocity_after_pressure =
      std::span<double>(swappable.blocking_velocity);
}

// Gives each near face of `run` that points at a blocking face that face's blocked_area and coverage_volume_rate, the
// values the one-source rule asks it to repeat.
void ApplyBlockedParts(SwappableFacesRun& run) {
  const std::vector<pressure::BlockingMaterialFace>& blocking_faces = run.two.run->fixture->scene->blocking_faces;
  for (ViscousMaterialFace& near_face : run.two.near_faces) {
    if (near_face.blocking_face_index == kNoBlockingFace) {
      continue;
    }
    near_face.blocked_area = blocking_faces[near_face.blocking_face_index].blocked_area;
    near_face.coverage_volume_rate = blocking_faces[near_face.blocking_face_index].coverage_volume_rate;
  }
}

// Entry k of the blocking faces' velocity is the w of the near face whose blocking_face_index is k, and not the w of
// the near face with the same index in the list: with the first near face pointing at blocking face 1 and the second
// at blocking face 0, the entries are the other way round from the order of the near faces. The two near faces solve
// to different w, since each is pushed by the pressure over the area of the blocking face it points at.
TEST(SolveViscosityAndPressureWithSolids, BlockingEntryIsTheNearFacePointingAtIt_NotTheOneOfItsOwnIndex) {
  std::array<std::array<double, 2>, 2> blocking_by_case{};
  std::array<std::array<double, 2>, 2> near_by_case{};
  for (const std::uint32_t first_points_at : {0U, 1U}) {
    SwappableFacesRun swappable;
    ApplySwappableFaces(swappable, false);
    ASSERT_NE(swappable.two.run, nullptr);
    swappable.two.near_faces[0].blocking_face_index = first_points_at;
    swappable.two.near_faces[1].blocking_face_index = 1U - first_points_at;
    ApplyBlockedParts(swappable);
    ViscosityInputs inputs = swappable.two.run->fixture->ToViscosityInputs();
    inputs.rate_point_inputs.material_faces = swappable.two.near_faces;
    ApplySentinels(*swappable.two.run);
    std::ranges::fill(swappable.blocking_velocity, kSentinel);
    const std::expected<ViscosityResult, ViscosityFailure> result = SolveWithInputs(*swappable.two.run, inputs);
    ASSERT_TRUE(result.has_value()) << "error " << static_cast<int>(result.error().error);
    for (std::size_t entry = 0; entry < 2; ++entry) {
      blocking_by_case[first_points_at][entry] = swappable.blocking_velocity[entry];
      near_by_case[first_points_at][entry] = swappable.two.material_face_velocity[entry];
    }
    std::cout << "near faces' w " << near_by_case[first_points_at][0] << ", " << near_by_case[first_points_at][1]
              << "; first points at " << first_points_at << "\n";
  }
  for (std::size_t first_points_at = 0; first_points_at < 2; ++first_points_at) {
    const std::array<double, 2>& near_w = near_by_case[first_points_at];
    EXPECT_GT(std::abs(near_w[0] - near_w[1]), 1e-6 * std::abs(near_w[0]));
    // The first near face points at blocking face `first_points_at`, the second at the other one.
    EXPECT_EQ(ToBits(blocking_by_case[first_points_at][first_points_at]), ToBits(near_w[0]));
    EXPECT_EQ(ToBits(blocking_by_case[first_points_at][1 - first_points_at]), ToBits(near_w[1]));
  }

  // The same physics with the blocking faces listed in the other order (the list is sorted by material set, so the
  // 0.002 m2 area is now the first entry): the first near face still meets the 0.004 m2 area, now listed second, and
  // the second near face the 0.002 m2 area, now listed first. Each near face's push follows the blocking face it
  // points at, so each w is the one of the first case. The pressure sums of the two listings add the same numbers in
  // another order, (s + a) + b against (s + b) + a, so the match is to rounding: the bit patterns of the two w differ
  // by at most 4, 4 units in the last place (both w are positive, so the patterns order as the values do; measured
  // 0 for near face 0 and 1 for near face 1, in the debug build).
  SwappableFacesRun reversed;
  ApplySwappableFaces(reversed, true);
  ASSERT_NE(reversed.two.run, nullptr);
  reversed.two.near_faces[0].blocking_face_index = 1;
  reversed.two.near_faces[1].blocking_face_index = 0;
  ApplyBlockedParts(reversed);
  ViscosityInputs reversed_inputs = reversed.two.run->fixture->ToViscosityInputs();
  reversed_inputs.rate_point_inputs.material_faces = reversed.two.near_faces;
  ApplySentinels(*reversed.two.run);
  std::ranges::fill(reversed.blocking_velocity, kSentinel);
  const std::expected<ViscosityResult, ViscosityFailure> reversed_result =
      SolveWithInputs(*reversed.two.run, reversed_inputs);
  ASSERT_TRUE(reversed_result.has_value()) << "error " << static_cast<int>(reversed_result.error().error);
  for (std::size_t near_face = 0; near_face < 2; ++near_face) {
    const double reversed_w = reversed.two.material_face_velocity[near_face];
    std::cout << "near face " << near_face << ": w " << near_by_case[0][near_face] << ", listed in the other order "
              << reversed_w << "\n";
    ASSERT_GT(reversed_w, 0.0);
    ASSERT_GT(near_by_case[0][near_face], 0.0);
    const std::uint64_t reversed_bits = ToBits(reversed_w);
    const std::uint64_t first_bits = ToBits(near_by_case[0][near_face]);
    const std::uint64_t unit_count =
        reversed_bits > first_bits ? reversed_bits - first_bits : first_bits - reversed_bits;
    std::cout << "near face " << near_face << ": " << unit_count << " units in the last place apart\n";
    EXPECT_LE(unit_count, 4U);
  }
  EXPECT_EQ(ToBits(reversed.blocking_velocity[1]), ToBits(reversed.two.material_face_velocity[0]));
  EXPECT_EQ(ToBits(reversed.blocking_velocity[0]), ToBits(reversed.two.material_face_velocity[1]));
}

// The swap scene's first case solved: near face 0 (material set 0) points at blocking face 0 of 0.004 m2, near face 1
// (set 1) at blocking face 1 of 0.002 m2, both on the piece between cells 1 and 3, beside the free plate.
struct TwoSetsSolved {
  SwappableFacesRun swappable;
  bool is_solved = false;
};

void ApplyTwoSetsSolve(TwoSetsSolved& two_sets) {
  ApplySwappableFaces(two_sets.swappable, false);
  if (two_sets.swappable.two.run == nullptr) {
    return;
  }
  two_sets.swappable.two.near_faces[0].blocking_face_index = 0;
  two_sets.swappable.two.near_faces[1].blocking_face_index = 1;
  ApplyBlockedParts(two_sets.swappable);
  ViscosityInputs inputs = two_sets.swappable.two.run->fixture->ToViscosityInputs();
  inputs.rate_point_inputs.material_faces = two_sets.swappable.two.near_faces;
  const std::expected<ViscosityResult, ViscosityFailure> result = SolveWithInputs(*two_sets.swappable.two.run, inputs);
  if (!result.has_value()) {
    ADD_FAILURE() << "error " << static_cast<int>(result.error().error);
    return;
  }
  PrintCounts("two sets on one piece", *result);
  two_sets.is_solved = true;
}

// The y stretch point of the cell numbered `cell_number`, as its index among the built points, or -1.
std::int32_t FindStretchYPointOfCell(const RatePointsSnapshot& snapshot, int cell_number) {
  const grid::CellId wanted = grid::ToCellId(grid::SizeLevel{0}, ToCoord(cell_number));
  for (std::size_t point = 0; point < snapshot.points.size(); ++point) {
    const DeformationRatePoint& built = snapshot.points[point];
    if (built.kind == RatePointKind::kStretch && built.first_axis == Axis::kY && built.cell.value == wanted.value) {
      return static_cast<std::int32_t>(point);
    }
  }
  return -1;
}

// A piece that two blocking sets hold moves each set's blocked part with that set's own w, so the y stretch points of
// its two cells hold one coefficient on each w: sign x blocked_area / open_volume, +0.004 / 0.001 = +4 and +0.002 /
// 0.001 = +2 in cell 1 (the piece on its high side), -4 and -2 in cell 3. Pressure replaces both sets' coverage with
// A_k w_k, so reading only one set would leave the other's part at w_before.
TEST(SolveViscosityAndPressureWithSolids, TwoSetsOnOnePiece_StretchPointsReadEachSetOnItsW) {
  TwoSetsSolved two_sets;
  ApplyTwoSetsSolve(two_sets);
  ASSERT_TRUE(two_sets.is_solved);
  const RatePointFixture& fixture = *two_sets.swappable.two.run->fixture;
  const RatePointsSnapshot snapshot = ReadRatePoints(fixture.buffers());
  const std::vector<pressure::BlockingMaterialFace>& blocking_faces = fixture.scene->blocking_faces;
  ASSERT_EQ(blocking_faces.size(), 2U);
  for (const int cell_number : {1, 3}) {
    const std::int32_t point = FindStretchYPointOfCell(snapshot, cell_number);
    ASSERT_GE(point, 0) << "cell " << cell_number;
    const DeformationRatePoint& built = snapshot.points[static_cast<std::size_t>(point)];
    const double open_volume = fixture.geometry.cells->data()[FindCellPlaceOf(fixture, cell_number).value].open_volume;
    const double side_sign = cell_number == 1 ? 1.0 : -1.0;
    std::vector<FaceCoefficient> material_coefficients;
    for (std::int32_t entry = 0; entry < built.coefficient_count; ++entry) {
      const FaceCoefficient& coefficient =
          snapshot.coefficients[static_cast<std::size_t>(built.first_coefficient) + static_cast<std::size_t>(entry)];
      if (coefficient.face_piece_index.value >= kFirstMaterialUnknown) {
        material_coefficients.push_back(coefficient);
      }
    }
    ASSERT_EQ(material_coefficients.size(), 2U) << "cell " << cell_number;
    for (std::uint32_t material = 0; material < 2; ++material) {
      const FaceCoefficient& coefficient = material_coefficients[material];
      const double expected = side_sign * blocking_faces[material].blocked_area / open_volume;
      EXPECT_EQ(coefficient.face_piece_index.value, kFirstMaterialUnknown + material) << "cell " << cell_number;
      EXPECT_NEAR(coefficient.coefficient, expected, 1e-13 * std::abs(expected)) << "cell " << cell_number;
    }
    EXPECT_NEAR(material_coefficients[0].coefficient, 4.0 * side_sign, 1e-12);
    EXPECT_NEAR(material_coefficients[1].coefficient, 2.0 * side_sign, 1e-12);
  }
}

// The stretch rate of `point` (1/s) at the solved state of `run`: each face coefficient times the solved face velocity,
// each material coefficient times the solved w of its near face, the stored solid coefficients R (scale divided out)
// times the free plate's solved motion, then rate_from_solids. Adds the size of each term to `term_size_sum`.
double ComputeSolvedStretchRate(
    const SolidsRun& run,
    const RatePointsSnapshot& snapshot,
    std::size_t point,
    std::span<const double> material_face_velocity,
    double& term_size_sum
) {
  const DeformationRatePoint& built = snapshot.points[point];
  const double* face_velocity = run.solved->arrays.velocity_after_pressure->data();
  double rate = 0.0;
  for (std::int32_t entry = 0; entry < built.coefficient_count; ++entry) {
    const FaceCoefficient& coefficient =
        snapshot.coefficients[static_cast<std::size_t>(built.first_coefficient) + static_cast<std::size_t>(entry)];
    const std::uint32_t unknown = coefficient.face_piece_index.value;
    const bool is_material = unknown >= kFirstMaterialUnknown;
    const double velocity =
        is_material ? material_face_velocity[unknown - kFirstMaterialUnknown] : face_velocity[unknown];
    rate += coefficient.coefficient * velocity;
    term_size_sum += std::abs(coefficient.coefficient * velocity);
  }
  const ViscosityArrays& arrays = run.fixture->buffers().arrays();
  const auto plate_entry = static_cast<std::int32_t>(run.fixture->scene->free_solids[0].solid_entry);
  if (arrays.solid_index_of_point.data()[point] == plate_entry) {
    const double scale = std::sqrt(run.fixture->buffers().rate_point_step_duration() * built.point_weight);
    for (std::size_t value = 0; value < 6; ++value) {
      const double stored = arrays.solid_point_coefficients.data()[(std::size_t{6} * point) + value];
      const double motion_term = stored / scale * run.solved->extra.free_solid_motion[value];
      rate += motion_term;
      term_size_sum += std::abs(motion_term);
    }
  }
  term_size_sum += std::abs(built.rate_from_solids);
  return rate + built.rate_from_solids;
}

// The sign of the stretch invariant with a free solid and two blocking sets on one piece, at the solved state: in every
// cell with an equation, pressure's flow at the solved velocities (the faces, each blocking face's w as A_k w_k -
// coverage, the plate's motion as push . (xi - xi_before); ComputeVolumeError with the given velocities, less the
// added volume rate and the squeeze term) is minus the open volume times the sum of the cell's three stretch rates
// there. A stretch point that read one set only would miss the other's A (w - w_before) / V in cells 1 and 3.
TEST(
    SolveViscosityAndPressureWithSolids,
    TwoSetsOnOnePieceBesideAFreePlate_StretchRatesAreMinusTheSolvedFlowImbalance
) {
  TwoSetsSolved two_sets;
  ApplyTwoSetsSolve(two_sets);
  ASSERT_TRUE(two_sets.is_solved);
  const SolidsRun& run = *two_sets.swappable.two.run;
  const RatePointFixture& fixture = *run.fixture;
  const pressure::SolvedArrays& outputs = run.solved->arrays;
  const pressure::PressureEquations& equations = fixture.scene->equations;
  ASSERT_EQ(equations.blocking_material_face_count, 2U);
  ASSERT_EQ(fixture.scene->free_solids.size(), 1U);

  // Pressure's flow at the solved state, with the solved blocking velocities and plate motion given.
  std::expected<Buffer<double>, BufferError> blocking_velocity = BuildBuffer<double>(RunOn::kCpu, 2);
  std::expected<Buffer<double>, BufferError> plate_motion = BuildBuffer<double>(RunOn::kCpu, 6);
  std::expected<Buffer<double>, BufferError> blob_pressure =
      BuildBuffer<double>(RunOn::kCpu, outputs.sealed_gas_pressure.size());
  std::expected<Buffer<double>, BufferError> blob_volume_error =
      BuildBuffer<double>(RunOn::kCpu, outputs.sealed_gas_pressure.size());
  ASSERT_TRUE(blocking_velocity.has_value() && plate_motion.has_value());
  ASSERT_TRUE(blob_pressure.has_value() && blob_volume_error.has_value());
  std::ranges::copy(two_sets.swappable.blocking_velocity, blocking_velocity->data());
  std::ranges::copy(run.solved->extra.free_solid_motion, plate_motion->data());
  std::ranges::copy(outputs.sealed_gas_pressure, blob_pressure->data());
  std::optional<pressure::HeldCellValues<double>> volume_error =
      pressure::BuildHeldCellValues<double>(fixture.staggered_grid(), 0.0);
  ASSERT_TRUE(volume_error.has_value());
  ASSERT_TRUE(
      pressure::ComputeVolumeError(
          equations,
          *outputs.pressure,
          *blob_pressure,
          *outputs.velocity_after_pressure,
          {.blocking_material_velocity = &*blocking_velocity, .free_solid_motion = &*plate_motion},
          pressure::GivenTerms::kIncluded,
          volume_error->values,
          *blob_volume_error
      )
          .has_value()
  );

  // The three stretch rates of each cell at the solved state.
  const RatePointsSnapshot snapshot = ReadRatePoints(fixture.buffers());
  const grid::GridTables tables = fixture.staggered_grid().tables(RunOn::kCpu);
  const std::size_t cell_places =
      std::size_t{fixture.staggered_grid().counts().cell_blocks} * grid::kCellPlacesPerBlock;
  std::vector<double> rate_sum(cell_places, 0.0);
  std::vector<double> term_size_sum(cell_places, 0.0);
  for (std::size_t point = 0; point < snapshot.points.size(); ++point) {
    if (snapshot.points[point].kind != RatePointKind::kStretch) {
      continue;
    }
    const grid::CellPlaceIndex cell = grid::FindCellPlace(tables, snapshot.points[point].cell);
    rate_sum[cell.value] += ComputeSolvedStretchRate(
        run,
        snapshot,
        point,
        two_sets.swappable.two.material_face_velocity,
        term_size_sum[cell.value]
    );
  }

  const pressure::EquationArrays& equation_arrays = *equations.arrays;
  const double* pressure_values = outputs.pressure->data();
  int compared_cell_count = 0;
  int strong_cell_count = 0;
  for (std::size_t place = 0; place < cell_places; ++place) {
    const std::uint32_t equation_index = equation_arrays.equation_of_cell[place];
    if (equation_index == pressure::kNoEquation) {
      continue;
    }
    const pressure::CellEquation& equation = equation_arrays.cell_equations[equation_index];
    const double squeeze_term = equation.squeeze_allowance * (pressure_values[place] - equation.carried_pressure);
    const double solved_flow = volume_error->values.data()[place] - equation.added_volume_rate + squeeze_term;
    const double open_volume = fixture.geometry.cells->data()[place].open_volume;
    const double expected = -open_volume * rate_sum[place];
    const double scale = open_volume * term_size_sum[place];
    const double tolerance = 1e-12 * scale;
    EXPECT_NEAR(solved_flow, expected, tolerance) << "cell place " << place;
    ++compared_cell_count;
    // A cell whose flow is far above the tolerance tests the sign of the relation: a relation of the other sign would
    // miss there by twice the flow.
    strong_cell_count += std::abs(solved_flow) > 1e6 * tolerance ? 1 : 0;
  }
  EXPECT_EQ(compared_cell_count, 7);
  // Most cells hold both sides near 0 (the solve accepts at 1e-11 1/s); the cell with the added volume rate (-1e-6 m3/s
  // against a tolerance of about 1e-15) does not. At least one such cell must stay, or the test would reduce to "both
  // sides near 0" and not see the sign.
  EXPECT_GE(strong_cell_count, 1);
}

// A span that does not have the size the scene gives it is kBadInput and writes nothing: the blocking velocities
// (one for each blocking face), the sealed gas pressures, the near faces' w (one for each near face) and the free
// solids' motion (six for each).
TEST(SolveViscosityAndPressureWithSolids, CouplingSpansWrongSize_IsBadInput) {
  const std::unique_ptr<SolidsRun> run = BuildSolidsRun(BuildFullSceneSettings());
  ASSERT_NE(run, nullptr);
  std::array<double, 12> room{};
  for (const std::size_t size : {std::size_t{0}, std::size_t{2}}) {
    for (int which = 0; which < 3; ++which) {
      ApplySentinels(*run);
      std::ranges::fill(room, kSentinel);
      pressure::SolvedArrays outputs = run->solved->arrays;
      ViscousCouplingArrays extra = run->solved->extra;
      if (which == 0) {
        outputs.blocking_material_velocity_after_pressure = std::span<double>(room.data(), size);
      } else if (which == 1) {
        extra.material_face_velocity_after_solve = std::span<double>(room.data(), size);
      } else {
        extra.free_solid_motion = std::span<double>(room.data(), size == 0 ? 0 : 7);
      }
      const std::expected<ViscosityResult, ViscosityFailure> result = SolveViscosityAndPressure(
          run->fixture->ToViscosityInputs(),
          BuildTightSettings(),
          nullptr,
          run->fixture->buffers(),
          outputs,
          extra
      );
      ASSERT_FALSE(result.has_value()) << "span " << which << " size " << size;
      EXPECT_EQ(result.error().error, ViscosityError::kBadInput);
      EXPECT_EQ(outputs.step_try, 0U);
      for (const double value : room) {
        EXPECT_EQ(value, kSentinel);
      }
    }
  }
  // The sealed gas span of another size, as the blob scenes pin it.
  ApplySentinels(*run);
  pressure::SolvedArrays outputs = run->solved->arrays;
  outputs.sealed_gas_pressure = std::span<double>(room.data(), 2);
  EXPECT_FALSE(SolveViscosityAndPressure(
                   run->fixture->ToViscosityInputs(),
                   BuildTightSettings(),
                   nullptr,
                   run->fixture->buffers(),
                   outputs,
                   run->solved->extra
  )
                   .has_value());
  // The call cleared the mark of its own copy of the arrays.
  run->solved->arrays.step_try = outputs.step_try;
  CheckOutputsAreUntouched(*run);
}

// The motion of the free solids before pressure has one source, the equations: a motion given to the rate points is
// kBadInput, and so is a motion in the equations that is not six numbers for each free solid.
TEST(SolveViscosityAndPressureWithSolids, MotionBeforePressureFromAnotherSource_IsBadInput) {
  const std::unique_ptr<SolidsRun> run = BuildSolidsRun(BuildFullSceneSettings());
  ASSERT_NE(run, nullptr);
  ViscosityInputs inputs = run->fixture->ToViscosityInputs();
  inputs.rate_point_inputs.free_solid_motion_before_pressure = run->fixture->scene->free_solid_motion_before_pressure;
  ApplySentinels(*run);
  const std::expected<ViscosityResult, ViscosityFailure> given = SolveWithInputs(*run, inputs);
  ASSERT_FALSE(given.has_value());
  EXPECT_EQ(given.error().error, ViscosityError::kBadInput);
  CheckOutputsAreUntouched(*run);
  // The equations' motion cut to five numbers.
  pressure::PressureEquations cut = run->fixture->scene->equations;
  cut.free_solid_motion_before_pressure = cut.free_solid_motion_before_pressure.first(5);
  ViscosityInputs cut_inputs = run->fixture->ToViscosityInputs();
  cut_inputs.pressure_equations = &cut;
  const std::expected<ViscosityResult, ViscosityFailure> short_motion = SolveWithInputs(*run, cut_inputs);
  ASSERT_FALSE(short_motion.has_value());
  EXPECT_EQ(short_motion.error().error, ViscosityError::kBadInput);
  CheckOutputsAreUntouched(*run);
}

// The flag set before the first inner solve: kCancelled, every output array as it was, the mark 0.
TEST(SolveViscosityAndPressureWithSolids, CancelWithCoupling_AllOutputsUntouched) {
  const std::unique_ptr<SolidsRun> run = BuildSolidsRun(BuildFullSceneSettings());
  ASSERT_NE(run, nullptr);
  ApplySentinels(*run);
  const std::atomic<bool> cancel_requested{true};
  const std::expected<ViscosityResult, ViscosityFailure> result =
      SolveSolidsRun(*run, BuildTightSettings(), &cancel_requested);
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().error, ViscosityError::kCancelled);
  CheckOutputsAreUntouched(*run);
}

// Two calls on equal inputs give equal bits in every output, the coupling spans included.
TEST(SolveViscosityAndPressureWithSolids, TwoCallsOnEqualInputs_GiveEqualBits) {
  const std::unique_ptr<SolidsRun> first = BuildSolidsRun(BuildFullSceneSettings());
  const std::unique_ptr<SolidsRun> second = BuildSolidsRun(BuildFullSceneSettings());
  ASSERT_NE(first, nullptr);
  ASSERT_NE(second, nullptr);
  ASSERT_TRUE(SolveSolidsRun(*first, BuildTightSettings()).has_value());
  ASSERT_TRUE(SolveSolidsRun(*second, BuildTightSettings()).has_value());
  const pressure::SolvedArrays& first_outputs = first->solved->arrays;
  const pressure::SolvedArrays& second_outputs = second->solved->arrays;
  const std::size_t face_places =
      std::size_t{first_outputs.velocity_after_pressure->block_count()} * grid::kFacePlacesPerBlock;
  for (std::size_t place = 0; place < face_places; ++place) {
    ASSERT_EQ(
        ToBits(first_outputs.velocity_after_pressure->data()[place]),
        ToBits(second_outputs.velocity_after_pressure->data()[place])
    );
  }
  for (std::size_t value = 0; value < first->solved->extra.free_solid_motion.size(); ++value) {
    EXPECT_EQ(
        ToBits(first->solved->extra.free_solid_motion[value]),
        ToBits(second->solved->extra.free_solid_motion[value])
    );
  }
  EXPECT_EQ(
      ToBits(first_outputs.blocking_material_velocity_after_pressure[0]),
      ToBits(second_outputs.blocking_material_velocity_after_pressure[0])
  );
}

// The motion of each free solid before pressure in step n + 1 is the motion step n solved, plus gravity x step duration
// along -z on its velocity, and not the scene's own motion.
TEST(RunViscousSceneSteps, FreeSolidMotion_IsLastMotionPlusGravityDt) {
  constexpr double kGravity = 9.81;  // m/s2, along -z.
  const std::unique_ptr<SolidsRun> one_step = BuildSolidsRun(BuildFullSceneSettings());
  const std::unique_ptr<SolidsRun> two_steps = BuildSolidsRun(BuildFullSceneSettings());
  ASSERT_NE(one_step, nullptr);
  ASSERT_NE(two_steps, nullptr);
  one_step->fixture->scene->gravity = kGravity;
  two_steps->fixture->scene->gravity = kGravity;
  const std::vector<double> own_motion = two_steps->fixture->scene->free_solid_motion_before_pressure;
  const double step_duration = one_step->fixture->scene->step_duration;
  ASSERT_TRUE(
      testing::RunViscousSceneSteps(*one_step->fixture, *one_step->solved, 1, BuildTightSettings()).has_value()
  );
  const std::vector<double> motion_after_one = one_step->solved->free_solid_motion;
  ASSERT_EQ(motion_after_one.size(), 6U);
  ASSERT_TRUE(
      testing::RunViscousSceneSteps(*two_steps->fixture, *two_steps->solved, 2, BuildTightSettings()).has_value()
  );
  const std::vector<double>& second_step_motion = two_steps->fixture->scene->free_solid_motion_before_pressure;
  ASSERT_EQ(second_step_motion.size(), 6U);
  for (std::size_t value = 0; value < 6; ++value) {
    const double expected = motion_after_one[value] + (value == 2 ? -kGravity * step_duration : 0.0);
    EXPECT_EQ(ToBits(second_step_motion[value]), ToBits(expected)) << "value " << value;
  }
  EXPECT_NE(ToBits(second_step_motion[0]), ToBits(own_motion[0]));
  // The equations of step 2 hold that motion.
  const pressure::PressureEquations& equations = two_steps->fixture->scene->equations;
  ASSERT_EQ(equations.free_solid_motion_before_pressure.size(), 6U);
  EXPECT_EQ(ToBits(equations.free_solid_motion_before_pressure[2]), ToBits(second_step_motion[2]));
  // The carry fails when it does not hold six numbers for each free solid.
  const std::array<double, 5> short_motion{};
  EXPECT_FALSE(testing::ApplyStepStart(*two_steps->fixture, nullptr, {}, short_motion).has_value());
}

// The velocity before pressure of a near face in step n + 1 is the w step n solved, moved by its spring over the step,
// and not the scene's own value. The dragged layer's faces carry no spring and no gravity, so step 2 reads
// w exactly; with a spring of stiffness k set on the scene, the extension first grows by dt w, and the velocity is w -
// dt k extension / face mass.
TEST(RunViscousSceneSteps, NearFaceVelocity_IsLastSolvedPlusSpringDt) {
  constexpr double kStiffness = 4.0;  // N/m.
  constexpr double kFirstExtension = 2e-4;  // m.
  const testing::DraggedLayerSettings settings = {};
  std::unique_ptr<RatePointFixture> free_run = BuildRatePointFixture(settings);
  std::unique_ptr<RatePointFixture> spring_run = BuildRatePointFixture(settings);
  ASSERT_NE(free_run, nullptr);
  ASSERT_NE(spring_run, nullptr);
  const std::unique_ptr<HeldSolvedArrays> free_solved = BuildHeldSolvedArrays(*free_run);
  const std::unique_ptr<HeldSolvedArrays> spring_solved = BuildHeldSolvedArrays(*spring_run);
  ASSERT_NE(free_solved, nullptr);
  ASSERT_NE(spring_solved, nullptr);
  const auto give_ends = [](RatePointFixture& fixture) {
    testing::ApplyDraggedLayerEnds(*fixture.scene, [](double /*height*/) {
      return 1e-3;
    });
  };
  give_ends(*free_run);
  give_ends(*spring_run);
  testing::ViscousScene& spring_scene = *spring_run->scene;
  ASSERT_FALSE(spring_scene.material_faces.empty());
  spring_scene.material_face_spring_stiffness = kStiffness;
  spring_scene.material_face_extension.assign(spring_scene.material_faces.size(), kFirstExtension);
  ASSERT_TRUE(testing::RunViscousSceneSteps(*free_run, *free_solved, 2, BuildTightSettings()).has_value());
  ASSERT_TRUE(testing::RunViscousSceneSteps(*spring_run, *spring_solved, 2, BuildTightSettings()).has_value());
  // Step 1 of each is the one-step run; the w it solved is what the carry reads, so run one step again on a copy of the
  // scene to read it: the solved arrays after two steps hold step 2's, and step 1's is recomputed from a one-step run.
  const std::unique_ptr<RatePointFixture> first_run = BuildRatePointFixture(settings);
  ASSERT_NE(first_run, nullptr);
  const std::unique_ptr<HeldSolvedArrays> first_solved = BuildHeldSolvedArrays(*first_run);
  ASSERT_NE(first_solved, nullptr);
  give_ends(*first_run);
  ASSERT_TRUE(testing::RunViscousSceneSteps(*first_run, *first_solved, 1, BuildTightSettings()).has_value());
  const std::vector<double> first_w = first_solved->material_face_velocity;
  const testing::ViscousScene& free_scene = *free_run->scene;
  ASSERT_EQ(first_w.size(), free_scene.material_faces.size());
  const double step_duration = free_scene.step_duration;
  double largest_first_w = 0;
  for (std::size_t face = 0; face < first_w.size(); ++face) {
    largest_first_w = std::max(largest_first_w, std::abs(first_w[face]));
    EXPECT_EQ(ToBits(free_scene.material_faces[face].velocity_before_pressure), ToBits(first_w[face]))
        << "face " << face;
    const double extension = kFirstExtension + (step_duration * first_w[face]);
    const double expected =
        first_w[face] - (step_duration * kStiffness * extension / spring_scene.material_faces[face].face_mass);
    EXPECT_EQ(ToBits(spring_scene.material_faces[face].velocity_before_pressure), ToBits(expected)) << "face " << face;
    EXPECT_EQ(ToBits(spring_scene.material_face_extension[face]), ToBits(extension)) << "face " << face;
  }
  // The layer was dragged: the carried velocity is not the scene's own 0.
  EXPECT_GT(largest_first_w, 0.0);
  // The carry fails when it does not hold one value for each near face.
  const std::array<double, 1> short_carry{};
  EXPECT_FALSE(testing::ApplyStepStart(*free_run, nullptr, {}, {}, short_carry).has_value());
}

// Gravity enters the carry of a near face on a z face only. The dragged layer's near faces are X faces: with gravity
// set on the scene, each still starts the step at the w the step before solved, bit for bit. The springy layer's near
// faces are Z faces: each starts at w - g dt (the springy layer's spring is set off, so only gravity acts).
TEST(RunViscousSceneSteps, NearFaceCarry_AppliesGravityOnAZFaceOnly) {
  constexpr double kGravity = 9.81;  // m/s2, along -z.
  constexpr double kSolvedVelocity = 3e-4;  // m/s.
  const std::unique_ptr<RatePointFixture> dragged_run = BuildRatePointFixture(testing::DraggedLayerSettings{});
  const std::unique_ptr<RatePointFixture> springy_run = BuildRatePointFixture(testing::SpringyLayerSettings{});
  ASSERT_NE(dragged_run, nullptr);
  ASSERT_NE(springy_run, nullptr);
  for (RatePointFixture* run : {dragged_run.get(), springy_run.get()}) {
    testing::ViscousScene& scene = *run->scene;
    ASSERT_FALSE(scene.material_faces.empty());
    scene.gravity = kGravity;
    scene.material_face_spring_stiffness = 0;  // The springy layer's own spring would add its force.
    const std::vector<double> solved_velocity(scene.material_faces.size(), kSolvedVelocity);
    ASSERT_TRUE(testing::ApplyStepStart(*run, nullptr, {}, {}, solved_velocity).has_value());
    const double gravity_change = -kGravity * scene.step_duration;
    const bool is_z_run = run == springy_run.get();
    for (std::size_t face = 0; face < scene.material_faces.size(); ++face) {
      const ViscousMaterialFace& near_face = scene.material_faces[face];
      EXPECT_EQ(grid::ToAxis(near_face.face_piece_index) == Axis::kZ, is_z_run) << "face " << face;
      const double expected = is_z_run ? kSolvedVelocity + gravity_change : kSolvedVelocity;
      EXPECT_EQ(ToBits(near_face.velocity_before_pressure), ToBits(expected)) << "face " << face;
    }
  }
}

// A spring with a stiffness above 0 needs one extension for each near face: a shorter array is kBadInput and changes
// nothing, where the carry used to skip the spring of the faces past its end.
TEST(RunViscousSceneSteps, SpringWithAShortExtension_IsBadInput) {
  std::unique_ptr<RatePointFixture> run = BuildRatePointFixture(testing::DraggedLayerSettings{});
  ASSERT_NE(run, nullptr);
  testing::ViscousScene& scene = *run->scene;
  ASSERT_GT(scene.material_faces.size(), 1U);
  scene.material_face_spring_stiffness = 4.0;
  scene.material_face_extension.assign(scene.material_faces.size() - 1, 2e-4);
  const std::vector<double> solved_velocity(scene.material_faces.size(), 1e-4);
  const double velocity_before = scene.material_faces[0].velocity_before_pressure;
  const std::expected<void, ViscosityFailure> started = testing::ApplyStepStart(*run, nullptr, {}, {}, solved_velocity);
  ASSERT_FALSE(started.has_value());
  EXPECT_EQ(started.error().error, ViscosityError::kBadInput);
  EXPECT_EQ(ToBits(scene.material_faces[0].velocity_before_pressure), ToBits(velocity_before));
  EXPECT_EQ(scene.material_face_extension.size(), scene.material_faces.size() - 1);
  // With one extension for each face it carries.
  scene.material_face_extension.assign(scene.material_faces.size(), 2e-4);
  EXPECT_TRUE(testing::ApplyStepStart(*run, nullptr, {}, {}, solved_velocity).has_value());
}

// The base momentum of the free solid holds the point part: the stretch terms that known flows fix. The domain box's
// closed faces next to the plate are given a flow (the piece's solid volume rate, 0.3 m/s over its area), so the rate
// points that store the plate have a nonzero rate_from_solids. Matrix row r of the base momentum is then the matrix row
// r of the plate's mass block times its motion before pressure, less the sum over the points that store the plate of
// R[r] x sqrt(step duration x weight) x rate_from_solids. The test recomputes it from the stored points in plain point
// order, so the tree sum of the solve and the running sum agree to round-off only.
//
// What this test does not pin: the use terms of a near face's base momentum (coefficient x sqrt(step duration x
// weight) x rate_from_solids over the near face's uses). No scene has a use with a nonzero rate_from_solids: the uses
// of a near face are interior edge points, which read no solid, so each term is exactly 0 on every scene the module
// builds, and a sign or scale error in that term passes every test. A scene whose near face has a use that reads a
// driven solid would pin it; none is built, and this test does not try.
TEST(SolveViscosityAndPressureWithSolids, FreeSolidBaseMomentum_HoldsThePointPartOfGivenFlows) {
  std::unique_ptr<SolidsRun> run = BuildSolidsRun(BuildFullSceneSettings());
  ASSERT_NE(run, nullptr);
  RatePointFixture& fixture = *run->fixture;
  const grid::GridTables tables = fixture.staggered_grid().tables(RunOn::kCpu);
  // The snapshot gives read access only; the scene owns the arrays, and this test sets the flow of some pieces.
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
  auto* pieces = const_cast<pressure::FacePieceGeometry*>(fixture.scene->pressure_scene->geometry.face_pieces->data());
  const std::uint32_t face_place_count = fixture.staggered_grid().counts().cell_blocks * grid::kFacePlacesPerBlock;
  for (std::uint32_t place = 0; place < face_place_count; ++place) {
    pressure::FacePieceGeometry& piece = pieces[place];
    const bool is_closed_by_a_wall =
        piece.open_area == 0.0 && piece.solid_volume_rate == 0.0 && piece.ends != pressure::FacePieceEnds::kNoLiquid;
    if (is_closed_by_a_wall) {
      piece.solid_volume_rate = kGivenFlowSpeed * grid::ComputeFaceArea(tables, {.value = place});
    }
  }
  const std::expected<ViscosityResult, ViscosityFailure> result = SolveSolidsRun(*run, BuildTightSettings());
  ASSERT_TRUE(result.has_value()) << "error " << static_cast<int>(result.error().error);
  PrintCounts("given flows beside the plate", *result);

  const ViscosityBuffers& buffers = fixture.buffers();
  const ViscosityArrays& arrays = buffers.arrays();
  ASSERT_EQ(buffers.free_solid_count(), 1);
  const std::int32_t solid_entry = arrays.free_solid_entries.data()[0];
  const std::span<const double> motion = fixture.scene->equations.free_solid_motion_before_pressure;
  ASSERT_EQ(motion.size(), 6U);
  int storing_point_count = 0;
  double largest_point_part = 0;
  for (std::size_t matrix_row = 0; matrix_row < 6; ++matrix_row) {
    double mass_part = 0;
    for (std::size_t column = 0; column < 6; ++column) {
      mass_part += arrays.free_solid_blocks.data()[(6 * matrix_row) + column] * motion[column];
    }
    double point_part = 0;
    storing_point_count = 0;
    for (std::int32_t point = 0; point < buffers.rate_point_count(); ++point) {
      if (arrays.solid_index_of_point.data()[point] != solid_entry) {
        continue;
      }
      ++storing_point_count;
      const DeformationRatePoint& rate_point = arrays.points.data()[point];
      const double scale = std::sqrt(buffers.rate_point_step_duration() * rate_point.point_weight);
      point_part += arrays.solid_point_coefficients.data()[(6 * static_cast<std::size_t>(point)) + matrix_row] * scale
          * rate_point.rate_from_solids;
    }
    largest_point_part = std::max(largest_point_part, std::abs(point_part));
    const double expected = mass_part - point_part;
    const double built = arrays.free_solid_vectors
                             .data()[(std::size_t{kFreeSolidBaseMomentumVector} * kFreeSolidMotionValues) + matrix_row];
    EXPECT_NEAR(built, expected, 1e-12 * (std::abs(mass_part) + std::abs(point_part))) << "matrix row " << matrix_row;
  }
  // The case is a real one: points store the plate and the point part is not negligible beside what it is added to.
  EXPECT_GT(storing_point_count, 0);
  EXPECT_GT(largest_point_part, 1e-6);
  std::cout << "points that store the plate " << storing_point_count << ", largest point part " << largest_point_part
            << "\n";
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::viscosity
