// Functional tests of the inclined solid of design 06 section 5.7 (kInclinedSolidNotSupported): a linear shear between
// two plates tilted by 30 degrees, the viscous push of the liquid on the middle box of the upper plate against the
// stress mu U / spacing.
//
// The expected value is derived in the test from the scene's numbers: no number is copied from a run. Every solve
// prints the outer and inner iteration counts and its seconds (decision 36).

#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <iostream>
#include <memory>
#include <optional>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_solve.h"
#include "fluidity/viscosity/solve_viscosity_and_pressure.h"
#include "fluidity/viscosity/testing/rate_point_fixture.h"
#include "fluidity/viscosity/testing/viscosity_scenes.h"
#include "fluidity/viscosity/viscosity_error.h"
#include "fluidity/viscosity/viscous_solid_types.h"

namespace fluidity::viscosity {
namespace {

// NOLINTBEGIN(readability-function-cognitive-complexity): a test expands one branch for each EXPECT_ macro.

using testing::BuildRatePointFixture;
using testing::InclinedShearSettings;
using testing::RatePointFixture;

constexpr double kViscosity = 1.0;  // Pa s, the scene's.
constexpr double kStepDuration = 0.005;  // s.
constexpr double kPlateSpeed = 0.5;  // m/s along t.
constexpr int kStepCount = 10;
constexpr double kRelativeLimit = 0.10;  // The design's tolerance on the stress.
constexpr double kDomainWidthY = 0.125;  // m, the domain's extent in y.

// A scene started at the linear profile, with the arrays of its solves. Held by a unique_ptr: the arrays point into it.
struct InclinedRun {
  InclinedShearSettings scene_settings;
  std::unique_ptr<RatePointFixture> fixture;
  std::unique_ptr<testing::HeldSolvedArrays> solved;
};

// Builds the scene and starts every face that has an open part at the linear profile at its centre. A closed piece (an
// x end, which the domain box closes) keeps the value the scene gave it, in both arrays. Null, with a test failure,
// when a piece does not build.
std::unique_ptr<InclinedRun> BuildInclinedRun() {
  auto run = std::make_unique<InclinedRun>();
  run->scene_settings = {.dt = kStepDuration, .plate_speed = kPlateSpeed};
  run->fixture = BuildRatePointFixture(run->scene_settings);
  if (run->fixture == nullptr) {
    ADD_FAILURE() << "the scene did not build";
    return nullptr;
  }
  run->solved = testing::BuildHeldSolvedArrays(*run->fixture);
  if (run->solved == nullptr) {
    ADD_FAILURE() << "the solved arrays did not build";
    return nullptr;
  }
  const grid::GridTables tables = run->fixture->staggered_grid().tables(RunOn::kCpu);
  const std::size_t face_place_count =
      std::size_t{run->fixture->staggered_grid().counts().cell_blocks} * grid::kFacePlacesPerBlock;
  for (std::size_t place = 0; place < face_place_count; ++place) {
    const bool is_piece = tables.face_piece_kinds[place] != grid::FacePieceKind::kNotAPiece;
    if (!is_piece || !(run->fixture->geometry.face_pieces->data()[place].open_area > 0.0)) {
      continue;
    }
    const grid::FacePlaceIndex face{.value = static_cast<std::uint32_t>(place)};
    const Vec3 profile =
        testing::ComputeInclinedShearVelocity(run->scene_settings, grid::ComputeFacePosition(tables, face));
    run->fixture->velocity_before_pressure().data()[place] = math::ComputeAlongAxis(profile, grid::ToAxis(face));
  }
  return run;
}

// What a run of the steps measured.
struct InclinedMeasurement {
  double middle_stress = 0;  // Pa, the middle box's viscous push along t over dt, per liquid-covered area.
  double three_box_stress = 0;  // Pa, the three upper boxes' push over the liquid-covered part of the plate.
  int outer_iteration_count = 0;
  int velocity_solve_count = 0;
  int velocity_iteration_count = 0;
  double seconds = 0;
};

// The stress that a push gives: minus the push along t (the liquid drags a box that moves along +t back) over the step
// duration and the area. Pa.
double ComputeStressOfPush(const ViscousPushOnSolid& push, double area) {
  const Vec3 along_plate = {
      .x = testing::kInclinedTiltCosine,
      .y = 0.0,
      .z = testing::kInclinedTiltSine,
  };
  const double push_along_plate = math::Dot(push.push, along_plate);
  return -push_along_plate / (kStepDuration * area);
}

// Runs `kStepCount` steps of `run` under `settings` and measures the push on the upper boxes. A null optional, with a
// test failure, when a step fails.
std::optional<InclinedMeasurement> ComputeInclinedMeasurement(InclinedRun& run, const ViscositySettings& settings) {
  const auto start = std::chrono::steady_clock::now();
  const std::expected<std::vector<ViscosityResult>, ViscosityFailure> results =
      testing::RunViscousSceneSteps(*run.fixture, *run.solved, kStepCount, settings);
  const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
  if (!results.has_value()) {
    ADD_FAILURE() << "a step failed after " << elapsed.count() << " s, error "
                  << static_cast<int>(results.error().error) << " magnitude " << results.error().magnitude << " limit "
                  << results.error().limit;
    return std::nullopt;
  }
  InclinedMeasurement measurement;
  measurement.seconds = elapsed.count();
  for (const ViscosityResult& result : *results) {
    measurement.outer_iteration_count += result.pressure_iteration_count;
    measurement.velocity_solve_count += result.velocity_solve_count;
    measurement.velocity_iteration_count += result.velocity_iteration_count;
  }
  const auto& pushes = results->back().viscous_push_on_solids;
  const std::size_t middle_entry = testing::kInclinedMiddleBoxEntry;
  if (pushes.size() <= middle_entry + 1) {
    ADD_FAILURE() << "the result holds " << pushes.size() << " pushes";
    return std::nullopt;
  }
  // The liquid-covered area of the middle box is its length along t times the domain's width in y. The three boxes
  // together cover the plate's length in the domain, 1 m in x over cos 30, times the width.
  const double middle_area = testing::kInclinedMiddleBoxLength * kDomainWidthY;
  const double plate_area = kDomainWidthY / testing::kInclinedTiltCosine;
  measurement.middle_stress = ComputeStressOfPush(pushes[middle_entry], middle_area);
  const double three_box_stress_area = ComputeStressOfPush(pushes[middle_entry - 1], 1.0)
      + ComputeStressOfPush(pushes[middle_entry], 1.0) + ComputeStressOfPush(pushes[middle_entry + 1], 1.0);
  measurement.three_box_stress = three_box_stress_area / plate_area;
  return measurement;
}

// The scene builds, balances (its liquid is one sealed body, whose net inflow pressure checks) and the pressure solve
// of its first step at the linear profile converges: the guard of the known open entry below, which fails whether or
// not the scene builds.
TEST(InclinedSolid, SceneBuilds_PressureOfTheFirstStepConverges) {
  const std::unique_ptr<InclinedRun> run = BuildInclinedRun();
  ASSERT_NE(run, nullptr);
  ASSERT_EQ(run->fixture->scene->solids.size(), testing::kInclinedMiddleBoxEntry + 2);
  ASSERT_TRUE(testing::ApplyStepStart(*run->fixture, nullptr).has_value());
  const pressure::SolveSettings pressure_settings;
  const std::expected<pressure::SolveResult, pressure::PressureFailure> solved_pressure = pressure::SolvePressure(
      run->fixture->scene->equations,
      pressure_settings,
      nullptr,
      run->solved->arrays,
      run->fixture->pressure_buffers()
  );
  ASSERT_TRUE(solved_pressure.has_value()) << "pressure error " << static_cast<int>(solved_pressure.error().error);
  std::cout << "  pressure alone: " << solved_pressure->iteration_count << " iterations\n";
}

// The stress on the middle box of the upper plate of a linear shear between plates tilted by 30 degrees, after 10 steps
// from the linear profile, is mu U / spacing within 10 %.
//
// Expected: the steady shear of a liquid of viscosity mu between plates `spacing` apart, the upper moving at U along
// its plane, changes its velocity by U over the spacing along the normal and the stress mu U / spacing on each plate: 1
// Pa s x 0.5 m/s / 0.25 m = 2 Pa. The liquid starts at that profile, which is steady, so the stress holds through the
// steps. Measured: the push of the liquid on the middle box along t over dt, over its liquid-covered area, 1/3 m x 1/8
// m = 1/24 m2. The three boxes' sum over the liquid-covered part of the plate in the domain (1 / cos 30 x 1/8 = 0.1443
// m2) is printed beside it. The domain box closes the x and y sides at slip length +infinity; the X faces of the x
// sides between the plates are given at the linear profile in both arrays (decision 47), the plate's part of an end
// face at the plate's velocity.
//
// The mixed cells, where the fit meets more than one solid: those beside a y side or an x side and a plate, whose
// fitted solid point is the plate's (the domain box has slip length +infinity, so the search for a solid point leaves
// it out), and those across a seam of the upper boxes (the nearest box, the lower index on a tie, decision 46).
//
// Known open (docs/known-open-physics.md): the joint solve does not reach the pressure acceptance. The outer loop stops
// at kPressureSolveDidNotConverge in the first step, after 256 outer iterations (5.1 s), at a volume error rate of
// 9.4e-4 1/s against 2e-5, in a cell beside the upper plate that holds 1.1e-9 m3 of liquid (3.6e-5 of its volume); with
// the inner tolerance at 1e-12 it stops at 6.7e-4, at 1e-13 at 3.1e-4, and at 1e-14 the inner solve does not converge.
// Pressure alone converges in 15 iterations on the same scene. With the acceptance loosened to 2e-3 (a diagnostic only,
// never asked of this test) the 10 steps finish in 305 outer iterations, 620 inner solves and 72,683 inner iterations
// (5.6 s), and the middle box reads 0.505 Pa, 75 % under 2 Pa; the three boxes read 0.544 Pa. Tightened stop rules
// (inner tolerance 1e-13); no tolerance widened. The ctest entry of this disabled test expects it to fail.
TEST(InclinedSolid, DISABLED_ShearBetweenTiltedPlates_MiddleBoxPushIsMuUOverSpacing_KnownOpen) {
  const std::unique_ptr<InclinedRun> run = BuildInclinedRun();
  ASSERT_NE(run, nullptr);
  ViscositySettings settings;
  settings.velocity_solve.tolerance = 1e-13;
  const std::optional<InclinedMeasurement> measurement = ComputeInclinedMeasurement(*run, settings);
  ASSERT_TRUE(measurement.has_value());
  const double expected_stress = kViscosity * kPlateSpeed / testing::kInclinedPlateSpacing;
  const double relative_error = std::abs(measurement->middle_stress - expected_stress) / expected_stress;
  std::cout << "  middle box stress " << measurement->middle_stress << " Pa, expected " << expected_stress
            << " Pa, relative error " << relative_error << " (limit " << kRelativeLimit << ")\n"
            << "  three boxes over 0.1443 m2: " << measurement->three_box_stress << " Pa\n"
            << "  " << kStepCount << " steps, " << measurement->outer_iteration_count << " outer iterations, "
            << measurement->velocity_solve_count << " inner solves, " << measurement->velocity_iteration_count
            << " inner iterations, " << measurement->seconds << " s\n";
  EXPECT_LT(relative_error, kRelativeLimit);
  EXPECT_LT(measurement->seconds, 5.0);
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::viscosity
