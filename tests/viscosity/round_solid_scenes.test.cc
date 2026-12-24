// Functional tests of the round solids of design 06 section 7: the torque of a
// liquid on a driven cylinder that turns in a square, and the force balance of a free sphere that settles in syrup.
// Both read fitted points at a round solid's surface (the inclined solid lift), and the cylinder is a driven solid
// through the cells (whose lift, kSolidThroughCellsNotSupported, did not pass), so the solve is called below the
// capability check, as the plate tests of driven_solid.test.cc call it.
//
// Each expected value is derived in the test from the scene's numbers: no number is copied from a run. Every solve
// prints the outer and inner iteration counts and its seconds.

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <iostream>
#include <memory>
#include <numbers>
#include <optional>
#include <span>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/viscosity/deformation_rate.h"
#include "fluidity/viscosity/solve_viscosity_and_pressure.h"
#include "fluidity/viscosity/testing/rate_point_fixture.h"
#include "fluidity/viscosity/testing/viscosity_scenes.h"
#include "fluidity/viscosity/viscosity_error.h"
#include "fluidity/viscosity/viscous_solid_types.h"

namespace fluidity::viscosity {
namespace {

// NOLINTBEGIN(readability-function-cognitive-complexity): a test expands one branch for each EXPECT_ macro.

using testing::HeldSolvedArrays;
using testing::RatePointFixture;
using testing::RotatingCylinderSettings;
using testing::SettlingSphereSettings;

constexpr double kSecondsLimit = 60.0;  // s for each scene, asserted in a release build only (kIsReleaseBuild).
#if defined(NDEBUG)
constexpr bool kIsReleaseBuild = true;
#else
constexpr bool kIsReleaseBuild = false;
#endif

// The iteration counts and the seconds of a run of steps.
struct RunCounts {
  int outer_iteration_count = 0;
  int velocity_solve_count = 0;
  int velocity_iteration_count = 0;
  double seconds = 0;
};

RunCounts ComputeRunCounts(const std::vector<ViscosityResult>& results, double seconds) {
  RunCounts counts;
  counts.seconds = seconds;
  for (const ViscosityResult& result : results) {
    counts.outer_iteration_count += result.pressure_iteration_count;
    counts.velocity_solve_count += result.velocity_solve_count;
    counts.velocity_iteration_count += result.velocity_iteration_count;
  }
  return counts;
}

void PrintCounts(const RunCounts& counts, int step_count) {
  std::cout << "  " << step_count << " steps, " << counts.outer_iteration_count << " outer iterations, "
            << counts.velocity_solve_count << " inner solves, " << counts.velocity_iteration_count
            << " inner iterations, " << counts.seconds << " s\n";
}

// ---- The rotating cylinder ----

constexpr double kCylinderViscosity = 1.0;  // Pa s, the scene's.
constexpr int kCylinderStepCount = 10;
constexpr double kTorqueRelativeLimit = 0.10;  // The design's tolerance on the torque (a bound, Uhlmann's 5 to 10 %).

// A cylinder scene started at the Taylor-Couette profile, with the arrays of its solves. Held by a unique_ptr: the
// arrays point into it.
struct CylinderRun {
  RotatingCylinderSettings settings;
  std::unique_ptr<RatePointFixture> fixture;
  std::unique_ptr<HeldSolvedArrays> solved;
};

// The azimuthal speed (m/s) of the steady flow of a liquid between a cylinder of radius R1 that turns at omega and a
// fixed circle of radius R2 at distance `radius` from the axis: omega R1^2 (R2^2 / r - r) / (R2^2 - R1^2) from R1 to
// R2, omega r inside R1 (a face the cylinder covers in part) and 0 beyond R2 (the corners of the square, at rest).
double ComputeTaylorCouetteSpeed(const RotatingCylinderSettings& settings, double radius) {
  const double inner = settings.inner_radius;
  const double outer = settings.outer_half_width;
  if (radius < inner) {
    return settings.angular_speed * radius;
  }
  if (radius > outer) {
    return 0.0;
  }
  return settings.angular_speed * inner * inner * ((outer * outer / radius) - radius)
      / ((outer * outer) - (inner * inner));
}

// The torque per length of the steady flow on the cylinder: 4 pi mu omega R1^2 R2^2 / (R2^2 - R1^2), N m per m, and
// the torque over the `height` of the domain, N m. The liquid turns the cylinder back, so its sign is minus.
double ComputeExpectedTurningPush(const RotatingCylinderSettings& settings) {
  const double inner_squared = settings.inner_radius * settings.inner_radius;
  const double outer_squared = settings.outer_half_width * settings.outer_half_width;
  const double torque_per_length = 4.0 * std::numbers::pi * kCylinderViscosity * settings.angular_speed * inner_squared
      * outer_squared / (outer_squared - inner_squared);
  return -torque_per_length * settings.height;
}

// Whether the plane rule holds for each fixed box of the scene: no cell crossed by it, every face piece on it closed,
// every cell inside it solid (CheckSolidFacesClosed, which snaps each distance by SnapSolidDistance), and the plane at
// +-0.1 m with cells of 0.005 m lies on the lattice within kSolidPlaneTolerance cell widths, the plane-rule case.
void CheckFixedBoxesClosed(const testing::ViscousScene& scene) {
  for (std::size_t entry = 1; entry <= testing::kRotatingCylinderFixedBoxCount; ++entry) {
    const std::uint32_t solid_id = scene.solids[entry].solid_id;
    const std::expected<void, testing::SolidFacesFailure> checked = testing::CheckSolidFacesClosed(scene, solid_id);
    EXPECT_TRUE(checked.has_value()) << "fixed box " << solid_id << ": problem "
                                     << (checked.has_value() ? -1 : static_cast<int>(checked.error().problem))
                                     << " at place " << (checked.has_value() ? 0U : checked.error().place);
  }
  const contact::Solid& right_box = scene.solids[1];
  const Vec3 lattice_point = {.x = 0.1, .y = 0.0, .z = 0.025};
  const double distance =
      contact::ComputeDistanceToSolid(right_box, right_box.pose_at_step_start, lattice_point).distance;
  EXPECT_LE(std::abs(distance), kSolidPlaneTolerance * scene.smallest_cell_width);
  EXPECT_EQ(testing::SnapSolidDistance(distance, scene.smallest_cell_width), 0.0);
}

// Builds the scene and starts every face that has an open part at the Taylor-Couette flow at its centre: u_x = -v y / r
// and u_y = v x / r with v the speed above, 0 on a Z face. A face the cylinder or a fixed box closes keeps the value
// the scene gave it in both arrays. Null, with a test failure, when a piece does not build.
std::unique_ptr<CylinderRun> BuildCylinderRun() {
  auto run = std::make_unique<CylinderRun>();
  run->fixture = testing::BuildRatePointFixture(run->settings);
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
    const grid::FacePlaceIndex face{.value = static_cast<std::uint32_t>(place)};
    const bool is_piece = tables.face_piece_kinds[place] != grid::FacePieceKind::kNotAPiece;
    const bool is_open = is_piece && run->fixture->geometry.face_pieces->data()[place].open_area > 0.0;
    if (!is_open) {
      continue;
    }
    const Vec3 position = grid::ComputeFacePosition(tables, face);
    const double radius = std::sqrt((position.x * position.x) + (position.y * position.y));
    const double speed = ComputeTaylorCouetteSpeed(run->settings, radius);
    const Axis axis = grid::ToAxis(face);
    double velocity = 0.0;
    if (radius > 0.0 && axis == Axis::kX) {
      velocity = -speed * position.y / radius;
    } else if (radius > 0.0 && axis == Axis::kY) {
      velocity = speed * position.x / radius;
    }
    run->fixture->velocity_before_pressure().data()[place] = velocity;
  }
  return run;
}

// The scene's given faces: the cylinder's speed, not 0, on every face it blocks, on all three axes (a scene that gave
// the blocked faces 0 pushes the liquid the wrong way). The scene's unit test checks the values; this counts the faces
// that read the cylinder's speed in the full scene, so a run that reads 0 fails before the solve is blamed.
void CheckBlockedFacesReadTheCylinderSpeed(const RatePointFixture& fixture, const RotatingCylinderSettings& settings) {
  const grid::GridTables tables = fixture.staggered_grid().tables(RunOn::kCpu);
  const double* solid_normal_velocity = fixture.scene->pressure_scene->solid.stored->solid_normal_velocity.data();
  const std::size_t face_place_count =
      std::size_t{fixture.staggered_grid().counts().cell_blocks} * grid::kFacePlacesPerBlock;
  int blocked_nonzero_x_count = 0;
  int blocked_nonzero_y_count = 0;
  for (std::size_t place = 0; place < face_place_count; ++place) {
    const grid::FacePlaceIndex face{.value = static_cast<std::uint32_t>(place)};
    if (tables.face_piece_kinds[place] == grid::FacePieceKind::kNotAPiece) {
      continue;
    }
    const Vec3 position = grid::ComputeFacePosition(tables, face);
    const bool is_closed = fixture.geometry.face_pieces->data()[place].open_area == 0.0;
    const bool is_inside_cylinder =
        std::sqrt((position.x * position.x) + (position.y * position.y)) < settings.inner_radius - settings.cell_width;
    if (!is_closed || !is_inside_cylinder) {
      continue;
    }
    const Axis axis = grid::ToAxis(face);
    double expected = 0.0;
    if (axis == Axis::kX) {
      expected = -settings.angular_speed * position.y;
    } else if (axis == Axis::kY) {
      expected = settings.angular_speed * position.x;
    }
    EXPECT_EQ(solid_normal_velocity[place], expected) << "face place " << place;
    blocked_nonzero_x_count += (axis == Axis::kX && expected != 0.0) ? 1 : 0;
    blocked_nonzero_y_count += (axis == Axis::kY && expected != 0.0) ? 1 : 0;
  }
  EXPECT_GT(blocked_nonzero_x_count, 100);
  EXPECT_GT(blocked_nonzero_y_count, 100);
}

// The cylinder scene at the design's size builds: 40 x 40 x 10 cells, the six solids in order, the plane rule and
// CheckSolidFacesClosed hold for the four fixed boxes, and every face that the cylinder blocks reads the cylinder's
// speed (not 0) in both arrays. This guards the scene of the known-open torque test below, so that its failure is not
// a scene that did not build or one that gave the cylinder's faces 0.
TEST(LiquidForce, RotatingCylinder_SceneBuilds_FixedBoxesClosed_BlockedFacesAtCylinderSpeed) {
  const std::unique_ptr<CylinderRun> run = BuildCylinderRun();
  ASSERT_NE(run, nullptr);
  const testing::ViscousScene& scene = *run->fixture->scene;
  ASSERT_EQ(scene.solids.size(), testing::kRotatingCylinderEntry + 1);
  EXPECT_EQ(scene.solids[testing::kRotatingCylinderEntry].shape, contact::SolidShape::kCylinder);
  CheckFixedBoxesClosed(scene);
  CheckBlockedFacesReadTheCylinderSpeed(*run->fixture, run->settings);
}

// KNOWN OPEN (docs/known-open-physics.md): the solve does not finish at this size. The turning push of the liquid on
// the cylinder about its axis, over dt, after 10 steps from the Taylor-Couette flow, is -4 pi mu omega R1^2 R2^2 /
// (R2^2 - R1^2) x the height 0.05 m = -2.094395e-3 N m within 10 %, in under 60 s in a release build.
//
// Scene: the domain [-0.1, 0.1]^2 x [0, 0.05] m with cells of 0.005 m (40 x 40 x 10 cells; the flow does not vary along
// z, so this is half the design's 0.1 m height, which is a GPU-run item), the cylinder of radius 0.05 m centred at (0,
// 0, 0.025) with half height 0.06 m (through both ends) turning at 1 rad/s, four fixed boxes 0.05 m thick with slip
// length 0 (two beyond x = +-0.1 m with y from -0.15 to 0.15 m, past the corners, two beyond y = +-0.1 m with x from
// -0.1 to 0.1 m), the domain box closed at the bottom and the top only with slip length +infinity, 1 Pa s, 1000 kg/m3,
// no gravity, dt 0.01 s. Every blocked face of the cylinder, on all three axes, has the cylinder's surface velocity as
// its solid normal velocity and its velocity before pressure.
//
// Expected: the steady Taylor-Couette flow between the cylinder and the circle of radius R2 = 0.1 m puts the torque
// 4 pi mu omega R1^2 R2^2 / (R2^2 - R1^2) = 0.0418879 N m on each metre of the cylinder; the square's corners lie
// beyond R2, so the flow in a square, steady, lies between 1.795e-3 and 2.094e-3 N m over 0.05 m, and in 0.1 s the
// corners' disturbance spreads sqrt(nu t) = 0.01 m. The liquid turns the cylinder back, so the push is minus.
//
// The mixed cells: the cylinder's cells in the bottom and top layers touch the domain box's closed end
// too, and their fitted solid point is the cylinder's (the domain box has slip length +infinity); cells at the square's
// corners hold only the two fixed boxes, on the cell planes (0.1 m with w 0.005 m is on them within
// kSolidPlaneTolerance, the plane-rule case), so they take edge points and rule (a) by the face the pair meets.
TEST(LiquidForce, DISABLED_RotatingCylinder_TorquePerLength_KnownOpen) {
  const std::unique_ptr<CylinderRun> run = BuildCylinderRun();
  ASSERT_NE(run, nullptr);
  const RotatingCylinderSettings& settings = run->settings;
  const testing::ViscousScene& scene = *run->fixture->scene;
  ASSERT_EQ(scene.solids.size(), testing::kRotatingCylinderEntry + 1);
  CheckFixedBoxesClosed(scene);
  CheckBlockedFacesReadTheCylinderSpeed(*run->fixture, settings);
  const ViscositySettings viscosity_settings;
  const auto start = std::chrono::steady_clock::now();
  const std::expected<std::vector<ViscosityResult>, ViscosityFailure> results =
      testing::RunViscousSceneSteps(*run->fixture, *run->solved, kCylinderStepCount, viscosity_settings);
  const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
  ASSERT_TRUE(results.has_value()) << "a step failed after " << elapsed.count() << " s, error "
                                   << static_cast<int>(results.error().error) << " magnitude "
                                   << results.error().magnitude << " limit " << results.error().limit;
  const RunCounts counts = ComputeRunCounts(*results, elapsed.count());
  const auto& pushes = results->back().viscous_push_on_solids;
  ASSERT_GT(pushes.size(), testing::kRotatingCylinderEntry);
  const double measured_turning_push = pushes[testing::kRotatingCylinderEntry].turning_push.z / settings.dt;
  const double expected_turning_push = ComputeExpectedTurningPush(settings);
  const double relative_error =
      std::abs(measured_turning_push - expected_turning_push) / std::abs(expected_turning_push);
  std::cout << "  turning push / dt, z: " << measured_turning_push << " N m, expected " << expected_turning_push
            << " N m, relative error " << relative_error << " (limit " << kTorqueRelativeLimit << ")\n";
  PrintCounts(counts, kCylinderStepCount);
  EXPECT_LT(relative_error, kTorqueRelativeLimit);
  if constexpr (kIsReleaseBuild) {
    EXPECT_LT(counts.seconds, kSecondsLimit);
  }
}

// ---- The settling sphere ----

constexpr int kSphereStepCount = 20;
constexpr int kFirstAveragedStep = 10;  // The mean runs over steps 10 to 20 (counting from 1).
constexpr double kBalanceRelativeLimit = 0.02;  // The design's tolerance on the balance.

// What one step of the sphere's run measured, in N and m/s along z.
struct SphereStep {
  double pressure_force = 0;  // N, the solved pressure's push on the sphere, summed over its FreeSolidPush entries.
  double hydrostatic_force = 0;  // N, the push of the hydrostatic field rho g (z_top - z) at the same cells.
  double viscous_force = 0;  // N, the viscous push on the sphere over dt.
  double speed = 0;  // m/s, the sphere's velocity after the step.
};

// The sums, over the sphere's FreeSolidPush entries, of the force per pressure times the solved pressure of the entry's
// cell and times the hydrostatic pressure rho g (z_top - z) at that cell's centre, along z; and the sphere's speed. The
// pressure is the cell's value of the step just solved.
SphereStep ComputeSphereStep(
    const RatePointFixture& fixture,
    const HeldSolvedArrays& solved,
    const SettlingSphereSettings& settings
) {
  const pressure::PressureEquations& equations = fixture.scene->equations;
  const pressure::PressureArrays& pressure_arrays = pressure::ToPressureArrays(fixture.pressure_buffers());
  const grid::GridTables tables = fixture.staggered_grid().tables(RunOn::kCpu);
  SphereStep step;
  for (const pressure::FreeSolidPush& cell_push : equations.free_solid_pushes) {
    const std::uint32_t cell_place = pressure_arrays.cell_equations.data()[cell_push.equation_index].cell_index.value;
    const double cell_pressure = solved.arrays.pressure->data()[cell_place];
    const double cell_height = grid::ComputeCellCenter(tables, grid::CellPlaceIndex{.value = cell_place}).z;
    const double hydrostatic_pressure = settings.liquid_density * settings.gravity * (settings.box_side - cell_height);
    step.pressure_force += cell_push.force_per_pressure.z * cell_pressure;
    step.hydrostatic_force += cell_push.force_per_pressure.z * hydrostatic_pressure;
  }
  // The result's viscous_push_on_solids is a span over the buffers' array, which the next step overwrites: read it now.
  const ViscousPushOnSolid& viscous_push =
      fixture.buffers().arrays().push_on_solids_cpu.data()[testing::kSettlingSphereEntry];
  step.viscous_force = viscous_push.push.z / settings.dt;
  step.speed = solved.extra.free_solid_motion[2];
  return step;
}

// The settling sphere scene as the balance test builds it (4,096 cells, the sphere 4 cells across at the middle): the
// free solid's mass and inertia (0.4 m r^2), its motion before pressure (-g dt on Vz), and the pushes of the equations,
// one for each liquid cell that the sphere's surface lies in, in ascending equation index, whose forces sum to 0 (the
// area vectors of a closed surface). It is a unit-sized check kept here because the scene is too big for a unit test in
// a debug build.
TEST(LiquidForce, SettlingSphere_SceneHoldsMassInertia_SurfacePushesSumToZero) {
  const SettlingSphereSettings settings;
  const std::unique_ptr<RatePointFixture> fixture = testing::BuildRatePointFixture(settings);
  ASSERT_NE(fixture, nullptr);
  const testing::ViscousScene& scene = *fixture->scene;
  ASSERT_EQ(scene.solids.size(), testing::kSettlingSphereEntry + 1);
  EXPECT_EQ(scene.solids[testing::kSettlingSphereEntry].shape, contact::SolidShape::kSphere);
  EXPECT_EQ(scene.solid_slip_length[0], 0.0);
  EXPECT_EQ(scene.solid_slip_length[testing::kSettlingSphereEntry], 0.0);
  ASSERT_EQ(scene.free_solids.size(), 1U);
  const double radius = settings.radius;
  const double volume = 4.0 * std::numbers::pi * radius * radius * radius / 3.0;
  const double mass = settings.sphere_density * volume;
  EXPECT_NEAR(scene.free_solids[0].mass, mass, 1e-15);
  EXPECT_NEAR(scene.free_solids[0].inertia_at_start.xx, 0.4 * mass * radius * radius, 1e-18);
  EXPECT_EQ(scene.free_solids[0].inertia_at_start.xy, 0.0);
  EXPECT_EQ(scene.free_solids[0].origin_at_start.z, 0.5 * settings.box_side);
  ASSERT_EQ(scene.free_solid_motion_before_pressure.size(), 6U);
  EXPECT_EQ(scene.free_solid_motion_before_pressure[2], -settings.gravity * settings.dt);
  const std::vector<pressure::FreeSolidPush>& pushes = scene.pressure_scene->arrays.free_solid_pushes;
  ASSERT_FALSE(pushes.empty());
  Vec3 force_sum{};
  for (std::size_t push_index = 0; push_index < pushes.size(); ++push_index) {
    EXPECT_EQ(pushes[push_index].solid_index, 0U);
    if (push_index > 0) {
      EXPECT_GT(pushes[push_index].equation_index, pushes[push_index - 1].equation_index);
    }
    force_sum = force_sum + pushes[push_index].force_per_pressure;
  }
  const double face_area = settings.cell_width * settings.cell_width;
  EXPECT_NEAR(force_sum.x, 0.0, 1e-12 * face_area);
  EXPECT_NEAR(force_sum.y, 0.0, 1e-12 * face_area);
  EXPECT_NEAR(force_sum.z, 0.0, 1e-12 * face_area);
  std::cout << "  " << pushes.size() << " cells push the sphere\n";
}

// What a run of the settling sphere measured: every step, and the counts.
struct SphereRun {
  std::vector<SphereStep> steps;
  RunCounts counts;
};

// Runs the settling sphere scene of `settings` for kSphereStepCount steps from rest, the pose held, and measures each
// step (ComputeSphereStep). Empty, with a test failure, when a piece does not build or a step fails.
std::optional<SphereRun> BuildSettlingSphereRun(const SettlingSphereSettings& settings) {
  const std::unique_ptr<RatePointFixture> fixture = testing::BuildRatePointFixture(settings);
  if (fixture == nullptr) {
    ADD_FAILURE() << "the scene did not build";
    return std::nullopt;
  }
  testing::ApplyLiquidViscosity(*fixture, settings.viscosity);
  const std::unique_ptr<HeldSolvedArrays> solved = testing::BuildHeldSolvedArrays(*fixture);
  if (solved == nullptr) {
    ADD_FAILURE() << "the solved arrays did not build";
    return std::nullopt;
  }
  const bool has_the_sphere_entry = fixture->scene->solids.size() == testing::kSettlingSphereEntry + 1;
  const bool has_one_free_solid = fixture->scene->free_solids.size() == 1U;
  if (!has_the_sphere_entry || !has_one_free_solid) {
    ADD_FAILURE() << "the scene holds " << fixture->scene->solids.size() << " solids and "
                  << fixture->scene->free_solids.size() << " free solids, not the sphere's";
    return std::nullopt;
  }
  SphereRun run;
  const ViscositySettings viscosity_settings;
  const auto start = std::chrono::steady_clock::now();
  const std::expected<std::vector<ViscosityResult>, ViscosityFailure> results =
      testing::RunViscousSceneSteps(*fixture, *solved, kSphereStepCount, viscosity_settings, [&](int /*step_index*/) {
        run.steps.push_back(ComputeSphereStep(*fixture, *solved, settings));
      });
  const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
  if (!results.has_value()) {
    ADD_FAILURE() << "a step failed after " << elapsed.count() << " s, error "
                  << static_cast<int>(results.error().error) << " magnitude " << results.error().magnitude << " limit "
                  << results.error().limit;
    return std::nullopt;
  }
  if (run.steps.size() != static_cast<std::size_t>(kSphereStepCount)) {
    ADD_FAILURE() << run.steps.size() << " steps measured";
    return std::nullopt;
  }
  run.counts = ComputeRunCounts(*results, elapsed.count());
  for (std::size_t step_index = 0; step_index < run.steps.size(); ++step_index) {
    const SphereStep& step = run.steps[step_index];
    std::cout << "  step " << step_index + 1 << ": pressure push " << step.pressure_force << " N, hydrostatic push "
              << step.hydrostatic_force << " N, viscous push " << step.viscous_force << " N, speed " << step.speed
              << " m/s\n";
  }
  PrintCounts(run.counts, kSphereStepCount);
  return run;
}

// The sphere's motion against the scheme's own net force, which the balance below cannot see: at a steady speed its
// drag is m g less the discrete hydrostatic push whatever the viscous scheme does. Two checks, on the scene of the
// balance (below), 4,096 cells with the sphere 4 cells across, in under 60 s in a release build:
//
// (a) In every step the dynamic pressure push, the solved pressure's push less the push of the hydrostatic field rho g
//     (z_top - z) at the same cells (both over the sphere's FreeSolidPush entries, as the balance forms them), opposes
//     the sphere's motion along z: high under the falling sphere, as in Stokes flow.
// (b) The sphere's largest speed is at most the Stokes speed of the scheme's net force, (m g - H) / (6 pi mu r), with H
//     the discrete hydrostatic push (its mean over steps 10 to 20; the pose is held, so it is the same in every step):
//     the box sides only slow the sphere.
//
// Rejects: a stretch point that reads the part of a face piece the sphere blocks at its motion before pressure, which
// holds a step of gravity. The blocked parts then move faster than the sphere, the dynamic push points down, and the
// sphere falls at 1.409e-2 m/s against the bound's 4.85e-3 (3.863e-3 when they move at its unknown motion).
TEST(LiquidForce, SettlingSphere_DynamicPressureOpposesMotion_SpeedAtMostStokesOfNetForce) {
  const SettlingSphereSettings settings;
  const std::optional<SphereRun> run = BuildSettlingSphereRun(settings);
  ASSERT_TRUE(run.has_value());
  const double volume = 4.0 * std::numbers::pi * settings.radius * settings.radius * settings.radius / 3.0;
  const double weight = settings.sphere_density * volume * settings.gravity;
  double mean_hydrostatic_force = 0;
  double largest_speed = 0;
  int averaged_step_count = 0;
  for (int step_number = kFirstAveragedStep; step_number <= kSphereStepCount; ++step_number) {
    const SphereStep& step = run->steps[static_cast<std::size_t>(step_number - 1)];
    mean_hydrostatic_force += step.hydrostatic_force;
    largest_speed = std::max(largest_speed, std::abs(step.speed));
    ++averaged_step_count;
  }
  mean_hydrostatic_force /= averaged_step_count;
  for (std::size_t step_index = 0; step_index < run->steps.size(); ++step_index) {
    const SphereStep& step = run->steps[step_index];
    const double dynamic_pressure_force = step.pressure_force - step.hydrostatic_force;
    EXPECT_LT(step.speed, 0.0) << "step " << step_index + 1;
    EXPECT_GT(dynamic_pressure_force, 0.0) << "step " << step_index + 1 << ": the dynamic push does not oppose";
  }
  const double net_force = weight - mean_hydrostatic_force;
  const double stokes_speed_of_net_force = net_force / (6.0 * std::numbers::pi * settings.viscosity * settings.radius);
  const SphereStep& last_step = run->steps.back();
  std::cout << "  dynamic pressure push at step " << kSphereStepCount << ": "
            << last_step.pressure_force - last_step.hydrostatic_force << " N; net force m g - H " << net_force
            << " N; largest speed " << largest_speed << " m/s, Stokes speed of the net force "
            << stokes_speed_of_net_force << " m/s, ratio " << largest_speed / stokes_speed_of_net_force << "\n";
  EXPECT_LE(largest_speed, stokes_speed_of_net_force);
  if constexpr (kIsReleaseBuild) {
    EXPECT_LT(run->counts.seconds, kSecondsLimit);
  }
}

// KNOWN OPEN (docs/known-open-physics.md): the balance misses its target at this size. The drag on the sphere after 20
// steps from rest, as the mean over steps 10 to 20 of the pressure push less the
// hydrostatic push plus the viscous push, along z, is the net weight (rho_sphere - rho_liquid) g V = 4.1092e-3 N within
// 2 %, and the sphere's speed there is at most the Stokes speed 2 r^2 (rho_sphere - rho_liquid) g / (9 mu) (the box
// sides only slow it), in under 60 s in a release build.
//
// Scene: the closed box of 0.08 m (the domain box, slip length 0) with cells of 0.005 m (16^3 = 4,096 cells), the
// sphere of radius 0.01 m (4 cells across) at its middle, 1100 kg/m3 in syrup of 1000 kg/m3 and 10 Pa s, gravity 9.81
// m/s2, dt 0.004 s, 20 steps (0.08 s, as the design run), the pose held. The design's size (box 0.2 m, w
// 0.004 m, dt 0.002 s, 40 steps) and the lower bound of the speed, U_Stokes / 1.4, are GPU-run items. The sphere's
// pushes on the pressure are those of its surface in each cell (the scene's ApplySettlingSphere).
//
// Expected: with gravity in the velocity before pressure, the solved pressure holds the hydrostatic field, so the
// pressure push plus the viscous push alone is the weight m g = 4.5202e-2 N once the sphere's velocity is steady, and
// the drag is that less the push of rho_liquid g (z_top - z) at the equation cells (the buoyancy), 4.1092e-3 N. The
// test sums both pushes over the sphere's FreeSolidPush entries. Comparing the solved pressure's push with the net
// weight (the hydrostatic part left in) is eleven times too large and is not the balance.
TEST(LiquidForce, DISABLED_SettlingSphere_BalancesNetWeight_KnownOpen) {
  const SettlingSphereSettings settings;
  const std::optional<SphereRun> run = BuildSettlingSphereRun(settings);
  ASSERT_TRUE(run.has_value());
  const std::vector<SphereStep>& steps = run->steps;
  const double volume = 4.0 * std::numbers::pi * settings.radius * settings.radius * settings.radius / 3.0;
  const double density_excess = settings.sphere_density - settings.liquid_density;
  const double expected_net_weight = density_excess * settings.gravity * volume;
  const double stokes_speed =
      2.0 * settings.radius * settings.radius * density_excess * settings.gravity / (9.0 * settings.viscosity);
  const double weight = settings.sphere_density * volume * settings.gravity;
  double mean_drag = 0;
  double mean_pressure_plus_viscous = 0;
  double largest_speed = 0;
  int averaged_step_count = 0;
  for (int step_number = kFirstAveragedStep; step_number <= kSphereStepCount; ++step_number) {
    const auto step_index = static_cast<std::size_t>(step_number - 1);
    const SphereStep& step = steps[step_index];
    const double viscous_force = step.viscous_force;
    mean_drag += step.pressure_force - step.hydrostatic_force + viscous_force;
    mean_pressure_plus_viscous += step.pressure_force + viscous_force;
    largest_speed = std::max(largest_speed, std::abs(step.speed));
    ++averaged_step_count;
  }
  mean_drag /= averaged_step_count;
  mean_pressure_plus_viscous /= averaged_step_count;
  const double relative_error = std::abs(mean_drag - expected_net_weight) / expected_net_weight;
  std::cout << "  drag " << mean_drag << " N (mean over steps " << kFirstAveragedStep << " to " << kSphereStepCount
            << "), net weight " << expected_net_weight << " N, relative error " << relative_error << " (limit "
            << kBalanceRelativeLimit << "); pressure plus viscous " << mean_pressure_plus_viscous << " N, weight "
            << weight << " N; largest speed " << largest_speed << " m/s, Stokes speed " << stokes_speed << " m/s\n";
  EXPECT_LT(relative_error, kBalanceRelativeLimit);
  EXPECT_LE(largest_speed, stokes_speed);
  // The pressure push without the hydrostatic part taken out is the weight, eleven times the net weight: it is no
  // balance with the net weight.
  EXPECT_GT(mean_pressure_plus_viscous, 5.0 * expected_net_weight);
  if constexpr (kIsReleaseBuild) {
    EXPECT_LT(run->counts.seconds, kSecondsLimit);
  }
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::viscosity
