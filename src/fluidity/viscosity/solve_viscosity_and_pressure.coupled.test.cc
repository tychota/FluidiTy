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
#include "fluidity/base/run_on.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_solve.h"
#include "fluidity/viscosity/testing/coupled_terms_reference.h"
#include "fluidity/viscosity/testing/rate_point_fixture.h"
#include "fluidity/viscosity/testing/viscosity_scenes.h"
#include "fluidity/viscosity/viscosity_error.h"

namespace fluidity::viscosity {
namespace {

// NOLINTBEGIN(readability-function-cognitive-complexity): a test expands one branch for each EXPECT_ macro.

using testing::BuildHeldSolvedArrays;
using testing::BuildRatePointFixture;
using testing::HeldSolvedArrays;
using testing::RatePointFixture;

constexpr double kViscosity = 50;  // Pa s, the coupled terms scene's.
constexpr double kSentinel = 7.0;  // What the outputs hold before a call: no solve writes it.
constexpr std::uint64_t kStaleMark = 99;  // A mark left by an earlier call.

// The scene of the unit: the blob, no material at the face between cells 1 and 3 (open, the twin) and the plate a
// driven solid at the given motion. It is the system that the dense reference builds with
// CoupledTermsSettings::is_open_twin.
testing::CoupledTermsSceneSettings BuildBlobSceneSettings() {
  testing::CoupledTermsSceneSettings settings;
  settings.has_near_material_face = false;
  settings.has_free_solid = false;
  return settings;
}

// A scene, its fixture and the arrays of a joint solve. Held by a unique_ptr: the arrays point into it.
struct BlobRun {
  std::unique_ptr<RatePointFixture> fixture;
  std::unique_ptr<HeldSolvedArrays> solved;
};

std::unique_ptr<BlobRun> BuildBlobRun(const testing::CoupledTermsSceneSettings& settings) {
  auto run = std::make_unique<BlobRun>();
  run->fixture = BuildRatePointFixture(settings);
  if (run->fixture == nullptr) {
    ADD_FAILURE() << "the scene did not build";
    return nullptr;
  }
  testing::ApplyLiquidViscosity(*run->fixture, kViscosity);
  run->solved = BuildHeldSolvedArrays(run->fixture->staggered_grid(), 1);
  if (run->solved == nullptr) {
    ADD_FAILURE() << "the solved arrays did not build";
    return nullptr;
  }
  return run;
}

// The limits of the comparison with the dense reference, derived from the stop rule and not from the outer loop's
// last direction. The outer loop stops when pressure's check accepts: every equation's volume error is at most
// max_volume_error_rate x its filled volume (1e-3 m3 here) per second, so e = 1e-11 x 1e-3 = 1e-14 m3/s. The 8
// equations (7 cells and the blob) have a volume error vector of at most sqrt(8) x e = 2.8e-14 m3/s in the 2-norm. The
// driven twin's pressure operator (BuildPressureOperator, symmetric and positive) has its smallest eigenvalue at
// 7.55e-8 m3/(Pa s), measured with a dense eigenvalue solve (the full scene's is 9.9e-7, not the twin's), so its
// inverse has 2-norm 1.3e7 Pa s/m3 and a stop that accepts can leave the pressures off by at most 1.3e7 x 2.8e-14 =
// 3.7e-7 Pa, whichever iteration it stops at. The comparison bound is kLimitRelative = 1e-8 of the largest dense
// pressure (232 Pa), 2.3e-6 Pa: 6 times above that reach. The velocities follow from the pressure error through the
// push of the pressure difference on a face, dt A dp / m, with dt = 0.01 s, a face area A = 0.01 m2 and the smallest
// face inertia m = 0.5 kg (a connection of the blob): 7.4e-11 m/s for a dp of 3.7e-7 Pa. The two cells of a face
// make a difference of at most 2 dp, so a face moves by at most 1.5e-10 m/s. That is 1.9 times below the bound of 1e-8
// of the largest dense velocity (0.028 m/s), 2.8e-10 m/s. The inner solve's tolerance (kInnerTolerance, 1e-12 of the
// largest momentum entry) adds less than that. The step measured 3.9e-15 m/s and 6.6e-11 Pa. A difference that a
// pressure taken one step late makes is of the order of the pressure itself (checked below).
constexpr double kAcceptanceRate = 1e-11;  // 1/s.
constexpr double kInnerTolerance = 1e-12;
constexpr double kLimitRelative = 1e-8;

ViscositySettings BuildTightSettings() {
  ViscositySettings settings;
  settings.pressure_acceptance.max_volume_error_rate = kAcceptanceRate;
  settings.velocity_solve.tolerance = kInnerTolerance;
  return settings;
}

std::expected<ViscosityResult, ViscosityFailure>
SolveBlobRun(BlobRun& run, const ViscositySettings& settings, const std::atomic<bool>* cancel_requested = nullptr) {
  return SolveViscosityAndPressure(
      run.fixture->ToViscosityInputs(),
      settings,
      cancel_requested,
      run.fixture->buffers(),
      run.solved->arrays
  );
}

void PrintCounts(const char* name, const ViscosityResult& result) {
  std::cout << name << ": " << result.pressure_iteration_count << " outer, " << result.velocity_solve_count
            << " inner solves, " << result.velocity_iteration_count << " inner iterations\n";
}

// The axis and the high cell (by number) of each of the twin's 12 liquid faces, in the unknown order of the dense
// reference: 0-1, 0-2, 0-4, 2-3, 1-5, 2-6, 3-7, 4-5, 4-6, 5-7, 6-7 and the face between cells 1 and 3.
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

grid::CellCoord ToCoord(int cell_number) {
  return {.x = cell_number % 2, .y = (cell_number / 2) % 2, .z = cell_number / 4};
}

// The face place of liquid face `index` of kLiquidFaces.
grid::FacePlaceIndex FindLiquidFacePlace(const RatePointFixture& fixture, std::size_t index) {
  const grid::GridTables tables = fixture.staggered_grid().tables(RunOn::kCpu);
  return grid::FindFacePlace(
      tables,
      grid::ToFacePieceId(kLiquidFaces[index].axis, grid::SizeLevel{0}, ToCoord(kLiquidFaces[index].high_cell_number))
  );
}

// The cell place of the cell with number `cell_number`.
grid::CellPlaceIndex FindCellPlaceOf(const RatePointFixture& fixture, int cell_number) {
  const grid::GridTables tables = fixture.staggered_grid().tables(RunOn::kCpu);
  return grid::FindCellPlace(tables, grid::ToCellId(grid::SizeLevel{0}, ToCoord(cell_number)));
}

double FindLargestAbsolute(const std::vector<double>& values) {
  double largest = 0;
  for (const double value : values) {
    largest = std::max(largest, std::abs(value));
  }
  return largest;
}

// Compares the outputs of a solved blob run with a dense step: the 12 liquid face velocities, the 7 cell pressures and
// the blob pressure q, each within kLimitRelative of the largest dense value of its kind (EXPECT failures name the
// unknown), and prints the largest differences.
void CheckOutputsAreTheDenseStep(
    const BlobRun& run,
    const CoupledTermsReference& reference,
    const DenseStepResult& dense,
    const DenseStepResult* dense_saddle = nullptr
) {
  const pressure::SolvedArrays& outputs = run.solved->arrays;
  const std::vector<double> dense_velocities(dense.velocity.begin(), dense.velocity.begin() + 12);
  const double velocity_scale = FindLargestAbsolute(dense_velocities);
  const double pressure_scale = FindLargestAbsolute(dense.pressure);
  double largest_velocity_difference = 0;
  for (std::size_t unknown = 0; unknown < kLiquidFaces.size(); ++unknown) {
    const grid::FacePlaceIndex face = FindLiquidFacePlace(*run.fixture, unknown);
    ASSERT_NE(face.value, grid::kNoIndex);
    const double built = outputs.velocity_after_pressure->data()[face.value];
    largest_velocity_difference = std::max(largest_velocity_difference, std::abs(built - dense.velocity[unknown]));
    EXPECT_NEAR(built, dense.velocity[unknown], kLimitRelative * velocity_scale) << reference.unknown_names[unknown];
    if (dense_saddle != nullptr) {
      EXPECT_NEAR(built, dense_saddle->velocity[unknown], kLimitRelative * velocity_scale)
          << reference.unknown_names[unknown];
    }
  }
  double largest_pressure_difference = 0;
  for (int cell_number = 1; cell_number < 8; ++cell_number) {
    const grid::CellPlaceIndex cell = FindCellPlaceOf(*run.fixture, cell_number);
    ASSERT_NE(cell.value, grid::kNoIndex);
    const double built = outputs.pressure->data()[cell.value];
    const double expected = dense.pressure[static_cast<std::size_t>(cell_number - 1)];
    largest_pressure_difference = std::max(largest_pressure_difference, std::abs(built - expected));
    EXPECT_NEAR(built, expected, kLimitRelative * pressure_scale) << "cell " << cell_number;
  }
  ASSERT_EQ(outputs.sealed_gas_pressure.size(), 1U);
  const double blob_pressure = outputs.sealed_gas_pressure[0];
  const double dense_blob_pressure = dense.pressure[kPressureBlob];
  largest_pressure_difference = std::max(largest_pressure_difference, std::abs(blob_pressure - dense_blob_pressure));
  EXPECT_NEAR(blob_pressure, dense_blob_pressure, kLimitRelative * pressure_scale);
  if (dense_saddle != nullptr) {
    EXPECT_NEAR(blob_pressure, dense_saddle->pressure[kPressureBlob], kLimitRelative * pressure_scale);
  }
  std::cout << "blob scene: largest velocity difference " << largest_velocity_difference << " m/s (dense scale "
            << velocity_scale << "), largest pressure difference " << largest_pressure_difference << " Pa (dense scale "
            << pressure_scale << "); blob pressure " << blob_pressure << " Pa, carried "
            << reference.carried_pressure[kPressureBlob] << " Pa\n";
}

// One joint step of the blob scene is the dense reference's step, against both routes of the dense solve. The two
// systems are the same: pressure's equations for the cells and the blob (the blob an unknown of the outer loop, with
// the squeeze S = V / (gamma p0 dt) and the reference offset at its three connections), the rate points of the open
// twin, the plate's motion given. The outer count is pinned: the pressure unknowns number 8 (7 cells and the blob), and
// each correction of the outer loop is orthogonal to the ones before it in the joint dot product (cells plus blob), so
// the loop needs at most 8 corrections. A Gram-Schmidt overlap that leaves the blob out loses that orthogonality and
// takes more (236 of the 256 in the check of the mutant).
TEST(SolveViscosityAndPressureWithBlob, OneStep_IsTheDenseReferencesStep) {
  const std::unique_ptr<BlobRun> run = BuildBlobRun(BuildBlobSceneSettings());
  ASSERT_NE(run, nullptr);
  ASSERT_EQ(run->fixture->scene->equations.sealed_gas_blob_count, 1U);
  const CoupledTermsReference reference = BuildCoupledTermsReference({.viscosity = kViscosity, .is_open_twin = true});
  const std::optional<DenseStepResult> dense = SolveStepThroughPressure(reference);
  const std::optional<DenseStepResult> dense_saddle = SolveStepThroughSaddlePoint(reference);
  ASSERT_TRUE(dense.has_value());
  ASSERT_TRUE(dense_saddle.has_value());

  const std::expected<ViscosityResult, ViscosityFailure> result = SolveBlobRun(*run, BuildTightSettings());
  ASSERT_TRUE(result.has_value()) << "error " << static_cast<int>(result.error().error);
  PrintCounts("blob scene, one step", *result);
  EXPECT_LE(result->pressure_iteration_count, kPressureCount);
  EXPECT_EQ(run->solved->arrays.step_try, run->fixture->scene->equations.step_try);
  CheckOutputsAreTheDenseStep(*run, reference, *dense, &*dense_saddle);

  // The plate's faces and every other face that is not solved keep the velocity before pressure.
  const pressure::SolvedArrays& outputs = run->solved->arrays;
  for (std::size_t place = 0;
       place < std::size_t{outputs.velocity_after_pressure->block_count()} * grid::kFacePlacesPerBlock;
       ++place) {
    if (run->fixture->face_inertia_data()[place] == 0.0) {
      EXPECT_EQ(
          std::bit_cast<std::uint64_t>(outputs.velocity_after_pressure->data()[place]),
          std::bit_cast<std::uint64_t>(run->fixture->velocity_before_pressure().data()[place])
      ) << "face place "
        << place;
    }
  }
}

// The same comparison when the outer loop restarts: with 3 kept pairs the loop drops them every 3 corrections, so it
// does not end where its finite termination would put it, and the pressures are what the stop rule leaves. The bound
// of the comparison holds all the same, since it rests on the stop rule (see kLimitRelative), not on the count.
TEST(SolveViscosityAndPressureWithBlob, OneStepWithRestarts_IsTheDenseReferencesStep) {
  const std::unique_ptr<BlobRun> run = BuildBlobRun(BuildBlobSceneSettings());
  ASSERT_NE(run, nullptr);
  const CoupledTermsReference reference = BuildCoupledTermsReference({.viscosity = kViscosity, .is_open_twin = true});
  const std::optional<DenseStepResult> dense = SolveStepThroughPressure(reference);
  ASSERT_TRUE(dense.has_value());
  ViscositySettings settings = BuildTightSettings();
  settings.kept_response_count = 3;
  const std::expected<ViscosityResult, ViscosityFailure> result = SolveBlobRun(*run, settings);
  ASSERT_TRUE(result.has_value()) << "error " << static_cast<int>(result.error().error);
  PrintCounts("blob scene, one step, 3 kept pairs", *result);
  EXPECT_GT(result->pressure_iteration_count, 3);
  CheckOutputsAreTheDenseStep(*run, reference, *dense);
}

// The equations may not hold more sealed gas blobs than the buffers were built for: kBuffersTooSmall, found before
// anything is written, with the equations' count and the buffers' count in the failure.
TEST(SolveViscosityAndPressureWithBlob, MoreBlobsThanTheBuffersHold_IsBuffersTooSmall) {
  const std::unique_ptr<BlobRun> run = BuildBlobRun(BuildBlobSceneSettings());
  ASSERT_NE(run, nullptr);
  testing::HeldBufferLimits limits;
  limits.max_solids = static_cast<std::uint32_t>(run->fixture->scene->solids.size());
  limits.max_sealed_gas_blobs = 0;
  std::optional<testing::HeldBuffers> without_blobs = testing::BuildHeldBuffers(run->fixture->staggered_grid(), limits);
  ASSERT_TRUE(without_blobs.has_value());
  // The old buffers go before the memory they live in.
  run->fixture->held_buffers.buffers.reset();
  run->fixture->held_buffers = std::move(*without_blobs);
  run->solved->arrays.sealed_gas_pressure[0] = kSentinel;
  run->solved->arrays.step_try = kStaleMark;
  const std::expected<ViscosityResult, ViscosityFailure> result = SolveBlobRun(*run, BuildTightSettings());
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().error, ViscosityError::kBuffersTooSmall);
  EXPECT_EQ(result.error().magnitude, 1.0);
  EXPECT_EQ(result.error().limit, 0.0);
  EXPECT_EQ(run->solved->arrays.sealed_gas_pressure[0], kSentinel);
  EXPECT_EQ(run->solved->arrays.step_try, 0U);
}

// The blob pressure written is the one of this step, not the carried one of the step before: it is the dense step's,
// and the carried value (30 Pa) is far from it, so a solve that read the blob a step late, at the carried pressure in
// the pushes and in the output, would be off by more than the bound.
TEST(SolveViscosityAndPressureWithBlob, BlobPressure_IsThisStepsNotTheCarriedOne) {
  const testing::CoupledTermsSceneSettings scene_settings = BuildBlobSceneSettings();
  const std::unique_ptr<BlobRun> run = BuildBlobRun(scene_settings);
  ASSERT_NE(run, nullptr);
  const CoupledTermsReference reference = BuildCoupledTermsReference({.viscosity = kViscosity, .is_open_twin = true});
  const std::optional<DenseStepResult> dense = SolveStepThroughPressure(reference);
  ASSERT_TRUE(dense.has_value());
  const std::expected<ViscosityResult, ViscosityFailure> result = SolveBlobRun(*run, BuildTightSettings());
  ASSERT_TRUE(result.has_value());
  PrintCounts("blob scene, carried pressure far from the solved one", *result);
  const double blob_pressure = run->solved->arrays.sealed_gas_pressure[0];
  const double carried_pressure = scene_settings.blob_pressure_above_atmosphere;
  const double pressure_scale = FindLargestAbsolute(dense->pressure);
  EXPECT_NEAR(blob_pressure, dense->pressure[kPressureBlob], kLimitRelative * pressure_scale);
  // The distance between this step's pressure and the carried one is 1e5 times the bound.
  EXPECT_GT(std::abs(blob_pressure - carried_pressure), 1e5 * kLimitRelative * pressure_scale);
}

// The same scene on two calls with equal inputs gives equal bits in every output, the blob pressure included.
TEST(SolveViscosityAndPressureWithBlob, TwoCallsOnEqualInputs_GiveEqualBits) {
  const std::unique_ptr<BlobRun> first = BuildBlobRun(BuildBlobSceneSettings());
  const std::unique_ptr<BlobRun> second = BuildBlobRun(BuildBlobSceneSettings());
  ASSERT_NE(first, nullptr);
  ASSERT_NE(second, nullptr);
  const std::expected<ViscosityResult, ViscosityFailure> first_result = SolveBlobRun(*first, BuildTightSettings());
  const std::expected<ViscosityResult, ViscosityFailure> second_result = SolveBlobRun(*second, BuildTightSettings());
  ASSERT_TRUE(first_result.has_value());
  ASSERT_TRUE(second_result.has_value());
  PrintCounts("blob scene, first of two equal calls", *first_result);
  PrintCounts("blob scene, second of two equal calls", *second_result);
  EXPECT_EQ(
      std::bit_cast<std::uint64_t>(first->solved->arrays.sealed_gas_pressure[0]),
      std::bit_cast<std::uint64_t>(second->solved->arrays.sealed_gas_pressure[0])
  );
  const std::size_t face_place_count =
      std::size_t{first->solved->arrays.velocity_after_pressure->block_count()} * grid::kFacePlacesPerBlock;
  for (std::size_t place = 0; place < face_place_count; ++place) {
    ASSERT_EQ(
        std::bit_cast<std::uint64_t>(first->solved->arrays.velocity_after_pressure->data()[place]),
        std::bit_cast<std::uint64_t>(second->solved->arrays.velocity_after_pressure->data()[place])
    ) << "face place "
      << place;
  }
}

// The mark is 0 until the last array is written, and the blob pressure is the last (array number 3).
TEST(SolveViscosityAndPressureWithBlob, MarkIsSetAfterTheBlobPressureIsWritten) {
  const std::unique_ptr<BlobRun> run = BuildBlobRun(BuildBlobSceneSettings());
  ASSERT_NE(run, nullptr);
  run->solved->arrays.sealed_gas_pressure[0] = kSentinel;
  run->solved->arrays.step_try = kStaleMark;
  std::vector<std::uint64_t> marks;
  std::vector<double> blob_values;
  const ViscousCouplingArrays no_coupling_arrays;
  const std::expected<ViscosityResult, ViscosityFailure> result = SolveViscosityAndPressureReportingWrites(
      run->fixture->ToViscosityInputs(),
      BuildTightSettings(),
      nullptr,
      run->fixture->buffers(),
      run->solved->arrays,
      no_coupling_arrays,
      [&](int /*array_number*/) {
        marks.push_back(run->solved->arrays.step_try);
        blob_values.push_back(run->solved->arrays.sealed_gas_pressure[0]);
      }
  );
  ASSERT_TRUE(result.has_value());
  PrintCounts("blob scene, marks", *result);
  ASSERT_EQ(marks.size(), 3U);
  EXPECT_EQ(marks[0], 0U);
  EXPECT_EQ(marks[1], 0U);
  EXPECT_EQ(marks[2], 0U);
  EXPECT_EQ(blob_values[0], kSentinel);
  EXPECT_EQ(blob_values[1], kSentinel);
  EXPECT_NE(blob_values[2], kSentinel);
  EXPECT_EQ(run->solved->arrays.step_try, run->fixture->scene->equations.step_try);
}

// A failure writes nothing: the blob pressure keeps its bytes and the mark is 0.
TEST(SolveViscosityAndPressureWithBlob, Cancelled_KeepsTheOutputsAsTheyWere) {
  const std::unique_ptr<BlobRun> run = BuildBlobRun(BuildBlobSceneSettings());
  ASSERT_NE(run, nullptr);
  run->solved->arrays.sealed_gas_pressure[0] = kSentinel;
  run->solved->arrays.step_try = kStaleMark;
  const std::atomic<bool> cancel_requested{true};
  const std::expected<ViscosityResult, ViscosityFailure> result =
      SolveBlobRun(*run, BuildTightSettings(), &cancel_requested);
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().error, ViscosityError::kCancelled);
  EXPECT_EQ(run->solved->arrays.sealed_gas_pressure[0], kSentinel);
  EXPECT_EQ(run->solved->arrays.step_try, 0U);
}

// The span of the blob pressures must have one value for each blob of the equations: none, or two, for the one blob is
// kBadInput, and so is a span of one value for equations with no blob.
TEST(SolveViscosityAndPressureWithBlob, SealedGasPressureSpanOfAnotherSize_IsBadInput) {
  const std::unique_ptr<BlobRun> run = BuildBlobRun(BuildBlobSceneSettings());
  ASSERT_NE(run, nullptr);
  std::array<double, 2> two_values = {kSentinel, kSentinel};
  for (const std::size_t size : {std::size_t{0}, std::size_t{2}}) {
    pressure::SolvedArrays outputs = run->solved->arrays;
    outputs.sealed_gas_pressure = std::span<double>(two_values.data(), size);
    outputs.step_try = kStaleMark;
    const std::expected<ViscosityResult, ViscosityFailure> result = SolveViscosityAndPressure(
        run->fixture->ToViscosityInputs(),
        BuildTightSettings(),
        nullptr,
        run->fixture->buffers(),
        outputs
    );
    ASSERT_FALSE(result.has_value()) << "size " << size;
    EXPECT_EQ(result.error().error, ViscosityError::kBadInput) << "size " << size;
    EXPECT_EQ(outputs.step_try, 0U);
    EXPECT_EQ(two_values[0], kSentinel);
    EXPECT_EQ(two_values[1], kSentinel);
  }
}

// A blocking-material face (with its blob) and a free solid stay kBadInput until the rate points hold them.
TEST(SolveViscosityAndPressureWithBlob, BlockingFaceOrFreeSolid_IsStillBadInput) {
  testing::CoupledTermsSceneSettings with_material = BuildBlobSceneSettings();
  with_material.has_near_material_face = true;
  testing::CoupledTermsSceneSettings with_free_solid = BuildBlobSceneSettings();
  with_free_solid.has_free_solid = true;
  for (const testing::CoupledTermsSceneSettings& settings : {with_material, with_free_solid}) {
    const std::unique_ptr<BlobRun> run = BuildBlobRun(settings);
    ASSERT_NE(run, nullptr);
    run->solved->arrays.sealed_gas_pressure[0] = kSentinel;
    run->solved->arrays.step_try = kStaleMark;
    const std::expected<ViscosityResult, ViscosityFailure> result = SolveBlobRun(*run, BuildTightSettings());
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().error, ViscosityError::kBadInput);
    EXPECT_EQ(run->solved->arrays.sealed_gas_pressure[0], kSentinel);
    EXPECT_EQ(run->solved->arrays.step_try, 0U);
  }
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::viscosity
