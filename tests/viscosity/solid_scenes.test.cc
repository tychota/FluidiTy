// Functional tests of the joint solve with free solids in a viscous liquid: a cube settling in syrup, a neutral cube
// in shear, a box floating in syrup and a box in a block of liquid. Each calls the solve directly, whatever the
// exclusions of the step (a round or inclined solid is not built here; every solid is axis-aligned).
//
// A multi-step scene holds the pose and the geometry it was built with, as the scenes of pressure's own tests do: a
// step changes only the velocities. The velocity before pressure of a step is the last solved velocity plus g dt, and a
// free solid's motion before pressure is its last solved motion plus g dt on V. Each free cube scene first runs the
// plane rule (SnapSolidDistance at the points of its six planes) and CheckSolidFacesClosed, so its faces are known to
// lie on cell planes.
//
// The expected value of every check is derived in the test from the scene's numbers; no number is copied from a run.
//
// Every test prints the outer and inner iteration counts of its solves and their seconds.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <iostream>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_solve.h"
#include "fluidity/pressure/pressure_solve_steps.h"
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

constexpr double kGravity = 9.81;  // m/s2, along -z.
constexpr int kMaxOuterIterations = 256;  // pressure's SolveSettings::max_pressure_iterations default.

// The scene, its fixture and the arrays of the joint solve. Held by a unique_ptr: the arrays point into it.
struct SceneRun {
  std::unique_ptr<RatePointFixture> fixture;
  std::unique_ptr<HeldSolvedArrays> solved;
};

// What a run of steps cost: the iteration counts summed over the steps, and the seconds.
struct RunCost {
  int outer_iterations = 0;
  int inner_solves = 0;
  int inner_iterations = 0;
  int largest_outer_iterations = 0;  // Of one step.
  double seconds = 0;
};

// The tolerances of the comparison with SolvePressure: two solutions accepted by the stop rule differ by a field of
// volume error at most 2 x max_volume_error_rate in each cell, so by a velocity of at most that rate times the height
// of the scene per second, and by a pressure of at most density / dt times that velocity times the height.
struct StopRuleBounds {
  double velocity = 0;  // m/s.
  double pressure = 0;  // Pa.
};

StopRuleBounds ComputeStopRuleBounds(double density, double step_duration, double height) {
  const pressure::SolveSettings stop_rule;
  const double velocity_bound = 2.0 * stop_rule.max_volume_error_rate * height;
  return {.velocity = velocity_bound, .pressure = density / step_duration * velocity_bound * height};
}

// Builds the fixture and the arrays of `settings`' scene, with the liquid's viscosity `viscosity`. Null, with a test
// failure, when a piece does not build.
template <typename Settings>
std::unique_ptr<SceneRun> BuildSceneRun(const Settings& settings, double viscosity) {
  auto run = std::make_unique<SceneRun>();
  run->fixture = testing::BuildRatePointFixture(settings);
  if (run->fixture == nullptr) {
    ADD_FAILURE() << "the scene did not build";
    return nullptr;
  }
  testing::ApplyLiquidViscosity(*run->fixture, viscosity);
  run->solved = testing::BuildHeldSolvedArrays(*run->fixture);
  if (run->solved == nullptr) {
    ADD_FAILURE() << "the solved arrays did not build";
    return nullptr;
  }
  return run;
}

// Runs `step_count` steps of `run`'s scene and prints the cost under `name`. Fails the test when a step fails or
// reaches the iteration limit of the outer loop.
std::expected<RunCost, ViscosityFailure> SolveStepsAndPrint(
    SceneRun& run,
    int step_count,
    const ViscositySettings& settings,
    const std::string& name,
    const std::function<void(int step_index)>& after_each_step = {}
) {
  const auto start = std::chrono::steady_clock::now();
  const std::expected<std::vector<ViscosityResult>, ViscosityFailure> results =
      testing::RunViscousSceneSteps(*run.fixture, *run.solved, step_count, settings, after_each_step);
  const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
  if (!results.has_value()) {
    ADD_FAILURE() << name << ": a step failed, error " << static_cast<int>(results.error().error) << " magnitude "
                  << results.error().magnitude << " limit " << results.error().limit;
    return std::unexpected(results.error());
  }
  RunCost cost;
  cost.seconds = elapsed.count();
  for (const ViscosityResult& result : *results) {
    cost.outer_iterations += result.pressure_iteration_count;
    cost.inner_solves += result.velocity_solve_count;
    cost.inner_iterations += result.velocity_iteration_count;
    cost.largest_outer_iterations = std::max(cost.largest_outer_iterations, result.pressure_iteration_count);
  }
  EXPECT_LT(cost.largest_outer_iterations, kMaxOuterIterations) << name << " reached the outer iteration limit";
  std::cout << name << ": " << step_count << " steps, " << cost.outer_iterations << " outer iterations (largest "
            << cost.largest_outer_iterations << " in a step), " << cost.inner_solves << " inner solves, "
            << cost.inner_iterations << " inner iterations, " << cost.seconds << " s\n";
  return cost;
}

// The mean of `values` at the step numbers first_step to last_step, counted from 1.
double ComputeMeanOverSteps(const std::vector<double>& values, std::size_t first_step, std::size_t last_step) {
  double sum = 0;
  for (std::size_t step = first_step; step <= last_step; ++step) {
    sum += values[step - 1];
  }
  return sum / static_cast<double>(last_step - first_step + 1);
}

// The plane rule for the free cube, solid `solid_id` of the scene: at the point of each of the cube's six planes
// (the cube's centre with the plane's coordinate) the distance to the cube, snapped by SnapSolidDistance, is exactly 0,
// and CheckSolidFacesClosed finds its faces closed. A plane at 0.04 m with cells of 0.01 m is not a binary fraction,
// so the unsnapped distance is a round-off away from 0.
void CheckCubeOnCellPlanes(const testing::ViscousScene& scene, std::uint32_t solid_id, Vec3 centre, double half_side) {
  const auto found = std::ranges::find_if(scene.solids, [solid_id](const contact::Solid& solid) {
    return solid.solid_id == solid_id;
  });
  ASSERT_NE(found, scene.solids.end());
  for (const double side : {-1.0, 1.0}) {
    const std::array<Vec3, 3> on_planes = {
        Vec3{.x = centre.x + (side * half_side), .y = centre.y, .z = centre.z},
        Vec3{.x = centre.x, .y = centre.y + (side * half_side), .z = centre.z},
        Vec3{.x = centre.x, .y = centre.y, .z = centre.z + (side * half_side)},
    };
    for (const Vec3 on_plane : on_planes) {
      const double distance = contact::ComputeDistanceToSolid(*found, found->pose_at_step_start, on_plane).distance;
      EXPECT_EQ(testing::SnapSolidDistance(distance, scene.smallest_cell_width), 0.0)
          << "side " << side << " distance " << distance;
    }
  }
  const std::expected<void, testing::SolidFacesFailure> closed = testing::CheckSolidFacesClosed(scene, solid_id);
  EXPECT_TRUE(closed.has_value()) << (closed.has_value() ? 0 : static_cast<int>(closed.error().problem));
}

// ---- The cube settling in syrup ----

// The closed box of the settling cube: 0.1 x 0.1 x 0.1 m, cells of 0.01 m (1,000 cells), syrup of `viscosity` and 1400
// kg/m3 filling it, a cube of 0.02 m (2 cells across) of `cube_density` at the centre, dt 0.02 s.
testing::FloatingCubeSettings BuildSettlingCubeSettings(double viscosity, double cube_density) {
  return {
      .domain = {.x = 0.1, .y = 0.1, .z = 0.1},
      .w = 0.01,
      .cube = {.centre = {.x = 0.05, .y = 0.05, .z = 0.05}, .side = 0.02},
      .densities = {.liquid = 1400.0, .cube = cube_density},
      .viscosity = viscosity,
      .gravity = kGravity,
      .dt = 0.02,
  };
}

constexpr int kSettlingStepCount = 25;  // 0.5 s.
constexpr std::size_t kFirstSpeedStep = 21;  // The speed is the mean of -V_z over steps 21 to 25.

// What a settling run found: the speed, and the cost of its steps.
struct SettlingRun {
  bool is_ok = false;
  double speed = 0;  // m/s, the mean of -V_z over steps 21 to 25.
  std::vector<double> downward_speed;  // m/s, -V_z after each step.
  RunCost cost;
};

// Runs the settling cube of `viscosity` and `cube_density` for 25 steps of 0.02 s from rest, the pose held, under
// `name`. The scene's cube first passes the plane rule's check.
SettlingRun SolveSettlingCube(double viscosity, double cube_density, const std::string& name) {
  SettlingRun settling;
  const testing::FloatingCubeSettings settings = BuildSettlingCubeSettings(viscosity, cube_density);
  const std::unique_ptr<SceneRun> run = BuildSceneRun(settings, viscosity);
  if (run == nullptr) {
    return settling;
  }
  CheckCubeOnCellPlanes(*run->fixture->scene, 2, settings.cube.centre, 0.5 * settings.cube.side);
  const auto record_speed = [&](int /*step_index*/) {
    settling.downward_speed.push_back(-run->solved->extra.free_solid_motion[2]);
  };
  const ViscositySettings default_settings;
  const std::expected<RunCost, ViscosityFailure> cost =
      SolveStepsAndPrint(*run, kSettlingStepCount, default_settings, name, record_speed);
  if (!cost.has_value()) {
    return settling;
  }
  settling.cost = *cost;
  settling.speed = ComputeMeanOverSteps(settling.downward_speed, kFirstSpeedStep, kSettlingStepCount);
  settling.is_ok = true;
  return settling;
}

// A cube of side s = n w settling in a closed box of syrup: the speed is the net weight over the drag, and the drag is
// proportional to the viscosity (Stokes linearity, the discrete drag mu c V with c a number of the held geometry). The
// net weight is the cube's weight less the push of the pressure on its faces: the pressure under the cube is read at
// the centres of the cells beside its faces, half a cell outside, so the hydrostatic difference between the bottom and
// top faces spans s + w and not s, and the buoyancy is (n + 1) / n x rho_liquid g s^3 (at n = 2
// a buoyancy of 1.5 x). The ratios of the speeds are then
//   speed(mu 20) / speed(mu 10)          = 1 / 2
//   speed(4200 kg/m3) / speed(2800)      = (4200 - 1400 x 3/2) / (2800 - 1400 x 3/2) = 2100 / 700 = 3.
// Tolerances as the design's: 2 % for the viscosity ratio and 3 % for the density ratio.
TEST(ViscosityScene, CubeSettlingInSyrup_StokesLinearity) {
  const SettlingRun base = SolveSettlingCube(10.0, 2800.0, "settling cube, mu 10, 2800 kg/m3");
  const SettlingRun twice_viscous = SolveSettlingCube(20.0, 2800.0, "settling cube, mu 20, 2800 kg/m3");
  const SettlingRun heavier = SolveSettlingCube(10.0, 4200.0, "settling cube, mu 10, 4200 kg/m3");
  ASSERT_TRUE(base.is_ok);
  ASSERT_TRUE(twice_viscous.is_ok);
  ASSERT_TRUE(heavier.is_ok);
  const testing::FloatingCubeSettings settings = BuildSettlingCubeSettings(10.0, 2800.0);
  const double cells_across = settings.cube.side / settings.w;
  const double liquid_density = settings.densities.liquid;
  const double effective_liquid_density = liquid_density * (cells_across + 1.0) / cells_across;
  const double expected_viscosity_ratio = 0.5;
  const double expected_density_ratio = (4200.0 - effective_liquid_density) / (2800.0 - effective_liquid_density);
  const double viscosity_ratio = twice_viscous.speed / base.speed;
  const double density_ratio = heavier.speed / base.speed;
  std::cout << "speeds " << base.speed << " " << twice_viscous.speed << " " << heavier.speed << " m/s; ratios "
            << viscosity_ratio << " (expected " << expected_viscosity_ratio << ") and " << density_ratio
            << " (expected " << expected_density_ratio << ")\n";
  EXPECT_NEAR(expected_density_ratio, 3.0, 1e-12);
  EXPECT_NEAR(viscosity_ratio, expected_viscosity_ratio, 0.02 * expected_viscosity_ratio);
  EXPECT_NEAR(density_ratio, expected_density_ratio, 0.03 * expected_density_ratio);
}

// A smoke check of the near-wall correction at 2 cells across (the design's bound is for 8 cells across and is a GPU
// run item): the terminal speed of the first run lies in (0, 0.02405 / 0.5529] = (0, 0.04350] m/s. 0.02405 m/s is the
// wall-corrected speed of the design (Stokes with the shape factor 1.08 and the Faxen correction 0.5529 of the box
// sides), and 0.04350 m/s the unbounded Stokes speed with the shape factor. The box sides only slow the cube, so the
// unbounded speed is an upper bound.
TEST(ViscosityScene, NearWallCorrectedStokes) {
  const SettlingRun base = SolveSettlingCube(10.0, 2800.0, "near-wall smoke, mu 10, 2800 kg/m3");
  ASSERT_TRUE(base.is_ok);
  constexpr double kWallCorrectedStokesSpeed = 0.02405;  // m/s, with the shape factor and the Faxen correction.
  constexpr double kFaxenCorrection = 0.5529;
  const double upper_bound = kWallCorrectedStokesSpeed / kFaxenCorrection;  // The unbounded Stokes speed.
  std::cout << "terminal speed " << base.speed << " m/s, bound (0, " << upper_bound << "]\n";
  EXPECT_GT(base.speed, 0.0);
  EXPECT_LE(base.speed, upper_bound);
}

// ---- The neutral cube in shear ----

constexpr double kShearRate = 0.2;  // 1/s: u_x = kShearRate z.
constexpr int kShearCellsAcross = 18;
constexpr double kShearDomainSide = 0.12;  // m.

// The channel of the neutral cube: domain [0, `domain_length_x`] x [0, 0.12]^2 m, cells of 0.12 / 18 m, liquid 1400
// kg/m3 at 10 Pa s, no gravity; the solids of ShearChannelSettings with the plate moving +x at 0.2 x 0.12 = 0.024 m/s;
// a cube of 0.02 m (3 cells across) of 1400 kg/m3 centred at `centre_x_in_cells` w along x and at 9.5 w along y and z,
// its faces on cell planes. The design's channel is 0.12 m long (5,832 cells, the cube at 9.5 w).
testing::FloatingCubeSettings BuildNeutralCubeSettings(double domain_length_x, double centre_x_in_cells) {
  const double w = kShearDomainSide / kShearCellsAcross;
  const double centre = 9.5 * w;
  return {
      .domain = {.x = domain_length_x, .y = kShearDomainSide, .z = kShearDomainSide},
      .w = w,
      .cube = {.centre = {.x = centre_x_in_cells * w, .y = centre, .z = centre}, .side = 3.0 * w},
      .densities = {.liquid = 1400.0, .cube = 1400.0},
      .viscosity = 10.0,
      .gravity = 0.0,
      .dt = 0.01,
      .is_in_shear_channel = true,
      .plate_speed = kShearRate * kShearDomainSide,
      .profile = [](double height) {
        return kShearRate * height;
      },
  };
}

// Gives every solved X face of `fixture` the velocity u_x = shear z of the liquid's linear profile before pressure (the
// x ends already hold it, in both arrays).
void ApplyLinearShearProfile(RatePointFixture& fixture, double shear) {
  const grid::GridTables tables = fixture.staggered_grid().tables(RunOn::kCpu);
  const std::size_t face_places = std::size_t{tables.block_count} * grid::kFacePlacesPerBlock;
  for (std::size_t place = 0; place < face_places; ++place) {
    const grid::FacePlaceIndex face{.value = static_cast<std::uint32_t>(place)};
    if (fixture.face_inertia_data()[place] > 0.0 && grid::ToAxis(face) == Axis::kX) {
      fixture.velocity_before_pressure().data()[place] = shear * grid::ComputeFacePosition(tables, face).z;
    }
  }
}

// What a run of the neutral cube found: the mean over steps 11 to 20 of the cube's turn rate and of its speed along x.
struct NeutralCubeRun {
  bool is_ok = false;
  double turn_rate = 0;  // rad/s: Omega_y.
  double speed_along_x = 0;  // m/s: V_x.
  double liquid_speed_at_centre = 0;  // m/s: 0.2 z_c.
};

// Runs the neutral cube of `settings`, at rest in the liquid that already holds the linear profile u_x = 0.2 z between
// the base box below z 0 and the plate at z 0.12 that moves at 0.024 m/s, for 20 steps of 0.01 s under `name`. Held
// pose: the cube stays axis-aligned with its faces on cell planes, so its edge points take the stick of rule M and no
// inclined lift is needed.
NeutralCubeRun SolveNeutralCube(const testing::FloatingCubeSettings& settings, const std::string& name) {
  NeutralCubeRun neutral;
  const std::unique_ptr<SceneRun> run = BuildSceneRun(settings, settings.viscosity);
  if (run == nullptr) {
    return neutral;
  }
  CheckCubeOnCellPlanes(*run->fixture->scene, 4, settings.cube.centre, 0.5 * settings.cube.side);
  ApplyLinearShearProfile(*run->fixture, kShearRate);
  std::vector<double> turn_rate;
  std::vector<double> speed_along_x;
  const auto record = [&](int /*step_index*/) {
    turn_rate.push_back(run->solved->extra.free_solid_motion[4]);
    speed_along_x.push_back(run->solved->extra.free_solid_motion[0]);
  };
  const ViscositySettings default_settings;
  const std::expected<RunCost, ViscosityFailure> cost = SolveStepsAndPrint(*run, 20, default_settings, name, record);
  if (!cost.has_value()) {
    return neutral;
  }
  neutral.turn_rate = ComputeMeanOverSteps(turn_rate, 11, 20);
  neutral.speed_along_x = ComputeMeanOverSteps(speed_along_x, 11, 20);
  neutral.liquid_speed_at_centre = kShearRate * settings.cube.centre.z;
  neutral.is_ok = true;
  return neutral;
}

// The cube, neutrally buoyant and at rest, turns with the vorticity of the shear, half the shear rate, wherever it
// sits (exact for a cube in Stokes flow by cubic symmetry): Omega_y = 0.2 / 2 = 0.1 rad/s. The cube is at rest and
// spins up in a few steps (viscous diffusion over its size takes rho s^2 / mu = 1400 x 0.02^2 / 10 = 0.056 s;
// its mass 0.0112 kg over the Stokes drag 6 pi mu a = 2.34 N s/m, with a = 0.0124 m the radius of the sphere of the
// cube's volume, is about 4.8e-3 s); turn rate the mean of Omega_y over steps 11 to 20.
//
// The ends of the channel hold the liquid's profile given and do not let it give way along x, so a cube near an end
// turns in a liquid that cannot follow it. The design's 5 % on Omega_y therefore holds for a cube far enough from
// both ends: the domain 0.24 m long (36 x 18 x 18 cells, 11,664 cells) with the cube centred along x at 18.5 w, 17
// and 16 cells from the ends. Its V_x is held to the same 5 %.
TEST(ViscosityScene, NeutralCubeInShear_TurnsAtHalfTheShearRate) {
  const testing::FloatingCubeSettings settings = BuildNeutralCubeSettings(0.24, 18.5);
  const NeutralCubeRun centred = SolveNeutralCube(settings, "neutral cube in shear, 0.24 m long");
  ASSERT_TRUE(centred.is_ok);
  const double expected_turn_rate = 0.5 * kShearRate;
  std::cout << "centred cube: turn rate " << centred.turn_rate << " rad/s (expected " << expected_turn_rate
            << "), speed along x " << centred.speed_along_x << " m/s (the liquid's " << centred.liquid_speed_at_centre
            << ")\n";
  EXPECT_NEAR(centred.turn_rate, expected_turn_rate, 0.05 * expected_turn_rate);
  EXPECT_NEAR(centred.speed_along_x, centred.liquid_speed_at_centre, 0.05 * centred.liquid_speed_at_centre);
}

// The design's channel, 0.12 m long with the cube at 9.5 w along x, 8 and 7 cells from the ends (the cube's faces are
// on the planes 8 w and 11 w of 18 w), kept as the record of the end effect that the test above removes: the cube turns
// 17 % too fast there, 0.1174 rad/s for 0.1 rad/s (the centred run in the 0.24 m channel gives 0.0985 rad/s). The
// solve is not the cause (acceptance 1e-6 and inner tolerance 1e-10 give 0.11741 again) and neither are the y sides
// (doubling the channel along y: 0.11747). V_x passes the design's 5 % here too (0.0128 for the liquid's 0.0127 m/s).
// The turn rate is only held to the sign of the shear: the value is the end effect's, not the design's.
TEST(ViscosityScene, NeutralCubeInShear_ShortChannelRecordsTheEndEffect) {
  const testing::FloatingCubeSettings settings = BuildNeutralCubeSettings(kShearDomainSide, 9.5);
  const NeutralCubeRun short_channel = SolveNeutralCube(settings, "neutral cube in shear, 0.12 m long");
  ASSERT_TRUE(short_channel.is_ok);
  std::cout << "short channel: turn rate " << short_channel.turn_rate
            << " rad/s (the design's 0.1; recorded 0.1174), speed "
            << "along x " << short_channel.speed_along_x << " m/s (the liquid's "
            << short_channel.liquid_speed_at_centre << ")\n";
  EXPECT_NEAR(
      short_channel.speed_along_x,
      short_channel.liquid_speed_at_centre,
      0.05 * short_channel.liquid_speed_at_centre
  );
  EXPECT_GT(short_channel.turn_rate, 0.0);
}

// ---- The floating box ----

constexpr double kFloatCellWidth = 0.01;  // m.
constexpr double kFloatBoxSide = 0.04;  // m.
constexpr double kFloatDraft = 0.02;  // m: the box below the liquid's top.
constexpr double kFloatLiquidHeight = 0.06;  // m.
constexpr double kFloatLiquidDensity = 1000.0;  // kg/m3.
constexpr int kFloatStepCount = 20;

// The domain of 0.12 m (1,728 cells of 0.01 m) with an open top, liquid of 10 Pa s to z 0.06, and a box of 0.04 m of
// `box_density` centred at (0.06, 0.06, 0.06), so that its draft is 0.02 m; dt 0.01 s.
testing::FloatingCubeSettings BuildFloatingBoxSettings(double box_density) {
  return {
      .domain = {.x = 0.12, .y = 0.12, .z = 0.12},
      .w = kFloatCellWidth,
      .cube = {.centre = {.x = 0.06, .y = 0.06, .z = 0.06}, .side = kFloatBoxSide},
      .densities = {.liquid = kFloatLiquidDensity, .cube = box_density},
      .viscosity = 10.0,
      .gravity = kGravity,
      .dt = 0.01,
      .liquid_height = kFloatLiquidHeight,
  };
}

// What the viscous and the inviscid run of the floating box found.
struct FloatingRun {
  bool is_ok = false;
  std::vector<double> vertical_speed;  // m/s, V_z after each step.
  std::vector<double> face_velocity;  // m/s, the velocity after pressure at the end of the run, every face place.
};

// Runs 20 steps of the floating box by the joint solve (viscosity 10 Pa s), the pose held.
FloatingRun SolveFloatingBoxViscous(double box_density, const std::string& name) {
  FloatingRun floating;
  const testing::FloatingCubeSettings settings = BuildFloatingBoxSettings(box_density);
  const std::unique_ptr<SceneRun> run = BuildSceneRun(settings, settings.viscosity);
  if (run == nullptr) {
    return floating;
  }
  CheckCubeOnCellPlanes(*run->fixture->scene, 2, settings.cube.centre, 0.5 * settings.cube.side);
  const auto record = [&](int /*step_index*/) {
    floating.vertical_speed.push_back(run->solved->extra.free_solid_motion[2]);
  };
  const ViscositySettings default_settings;
  const std::expected<RunCost, ViscosityFailure> cost =
      SolveStepsAndPrint(*run, kFloatStepCount, default_settings, name, record);
  if (!cost.has_value()) {
    return floating;
  }
  const grid::GridTables tables = run->fixture->staggered_grid().tables(RunOn::kCpu);
  const std::size_t face_places = std::size_t{tables.block_count} * grid::kFacePlacesPerBlock;
  floating.face_velocity.assign(
      run->solved->arrays.velocity_after_pressure->data(),
      run->solved->arrays.velocity_after_pressure->data() + face_places
  );
  floating.is_ok = true;
  return floating;
}

// Runs 20 steps of the same scene with no viscous term: each step is SolvePressure on the equations that
// ApplyStepStart builds (the velocity before pressure the last velocity after pressure, the box's motion the last
// motion plus g dt on V), and the box's motion after pressure is its motion before pressure plus the velocity change
// that the pressure's push gives (the solve's own record of it).
FloatingRun SolveFloatingBoxInviscid(double box_density, const std::string& name) {
  FloatingRun floating;
  const testing::FloatingCubeSettings settings = BuildFloatingBoxSettings(box_density);
  const std::unique_ptr<SceneRun> run = BuildSceneRun(settings, settings.viscosity);
  if (run == nullptr) {
    return floating;
  }
  const pressure::SolveSettings stop_rule;
  std::vector<double> last_motion(6, 0.0);
  const auto start = std::chrono::steady_clock::now();
  int outer_iterations = 0;
  for (int step = 0; step < kFloatStepCount; ++step) {
    const grid::FaceValues<double>* last_velocity = step == 0 ? nullptr : run->solved->arrays.velocity_after_pressure;
    const std::span<const double> motion = step == 0 ? std::span<const double>{} : std::span<const double>(last_motion);
    const std::expected<void, ViscosityFailure> started =
        testing::ApplyStepStart(*run->fixture, last_velocity, {}, motion);
    if (!started.has_value()) {
      ADD_FAILURE() << name << ": the step did not start";
      return floating;
    }
    const std::expected<pressure::SolveResult, pressure::PressureFailure> result = pressure::SolvePressure(
        run->fixture->scene->equations,
        stop_rule,
        nullptr,
        run->solved->arrays,
        run->fixture->pressure_buffers()
    );
    if (!result.has_value()) {
      ADD_FAILURE() << name << ": SolvePressure failed, error " << static_cast<int>(result.error().error);
      return floating;
    }
    outer_iterations += result->iteration_count;
    const pressure::PressureArrays& arrays = pressure::ToPressureArrays(run->fixture->pressure_buffers());
    const std::vector<double>& before = run->fixture->scene->free_solid_motion_before_pressure;
    const Vec3 velocity_change = pressure::ComputeSolidVelocityChange(
                                     arrays.guided_inverse_masses.data()[0],
                                     arrays.free_solid_push_sums.data()[0],
                                     run->fixture->scene->step_duration
    )
                                     .force;
    last_motion = before;
    last_motion[0] += velocity_change.x;
    last_motion[1] += velocity_change.y;
    last_motion[2] += velocity_change.z;
    floating.vertical_speed.push_back(last_motion[2]);
  }
  const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
  std::cout << name << ": " << kFloatStepCount << " steps, " << outer_iterations << " iterations of SolvePressure, "
            << elapsed.count() << " s\n";
  const grid::GridTables tables = run->fixture->staggered_grid().tables(RunOn::kCpu);
  const std::size_t face_places = std::size_t{tables.block_count} * grid::kFacePlacesPerBlock;
  floating.face_velocity.assign(
      run->solved->arrays.velocity_after_pressure->data(),
      run->solved->arrays.velocity_after_pressure->data() + face_places
  );
  floating.is_ok = true;
  return floating;
}

// The largest |V_z| of a run, m/s.
double FindLargestSpeed(const std::vector<double>& speeds) {
  double largest = 0.0;
  for (const double speed : speeds) {
    largest = std::max(largest, std::abs(speed));
  }
  return largest;
}

// A box of side H floating with draft d in liquid of density rho_l, the pose held. The pressure's push is read at the
// centres of the cells beside the box's faces: under the bottom face the cell centre lies half a cell (w / 2) below
// it, in liquid at depth d + w / 2 of the top (the cell above the top face is air, 0 Pa), so the discrete buoyancy is
//   rho_l g A (d + w / 2)     with A = H^2
// against the weight rho_box g A H. The box is therefore at rest when
//   rho_box = rho_l (d + w / 2) / H = 1000 x 0.025 / 0.04 = 625 kg/m3.
// (The design's 500 kg/m3 is at rest for the continuum draft d = rho_box H / rho_l = 0.02 m; the discrete buoyancy of
// that box is 1.25 times its weight, and it rises: Plan decision; see the second test.) At that density the syrup,
// 10 Pa s, adds nothing at rest: after 20 steps (0.2 s) the box has not moved to the design's 1e-6 w (its V_z stays
// below 1e-6 w / 0.2 s = 5e-8 m/s, so that it moves under 1e-6 w in the whole run) and the viscous run agrees with
// SolvePressure on the same scene: the velocity of the box and of every face to the stop rule's bound.
TEST(ViscosityScene, FloatingBoxInSyrup_SameRestAsInviscid) {
  constexpr double kBoxDensity = kFloatLiquidDensity * (kFloatDraft + (0.5 * kFloatCellWidth)) / kFloatBoxSide;
  EXPECT_NEAR(kBoxDensity, 625.0, 1e-9);
  const FloatingRun viscous = SolveFloatingBoxViscous(kBoxDensity, "floating box, 10 Pa s");
  const FloatingRun inviscid = SolveFloatingBoxInviscid(kBoxDensity, "floating box, SolvePressure");
  ASSERT_TRUE(viscous.is_ok);
  ASSERT_TRUE(inviscid.is_ok);
  const StopRuleBounds bounds = ComputeStopRuleBounds(kFloatLiquidDensity, 0.01, 0.12);
  const double step_duration = 0.01;
  const double run_duration = kFloatStepCount * step_duration;
  const double drift_bound = 1e-6 * kFloatCellWidth / run_duration;
  const double viscous_speed = FindLargestSpeed(viscous.vertical_speed);
  const double inviscid_speed = FindLargestSpeed(inviscid.vertical_speed);
  double largest_difference = 0.0;
  for (int step = 0; step < kFloatStepCount; ++step) {
    largest_difference = std::max(
        largest_difference,
        std::abs(
            viscous.vertical_speed[static_cast<std::size_t>(step)]
            - inviscid.vertical_speed[static_cast<std::size_t>(step)]
        )
    );
  }
  double largest_face_difference = 0.0;
  for (std::size_t place = 0; place < viscous.face_velocity.size(); ++place) {
    largest_face_difference =
        std::max(largest_face_difference, std::abs(viscous.face_velocity[place] - inviscid.face_velocity[place]));
  }
  std::cout << "largest |V_z|: viscous " << viscous_speed << ", inviscid " << inviscid_speed << " m/s (bound "
            << drift_bound << "); largest difference of V_z " << largest_difference << ", of a face velocity "
            << largest_face_difference << " m/s (bound " << bounds.velocity << ")\n";
  EXPECT_LT(viscous_speed, drift_bound);
  EXPECT_LT(inviscid_speed, drift_bound);
  EXPECT_LT(largest_difference, bounds.velocity);
  EXPECT_LT(largest_face_difference, bounds.velocity);
}

// The design's box of 500 kg/m3 (continuum draft 0.02 m): the pressure's push is the discrete buoyancy, (d + w / 2) / d
// = 0.025 / 0.02 = 1.25 times the weight (the (n + 1) / n of the buoyancy above at n = d / w = 2), so the net force is
// 0.25 weights, an upward acceleration of g x (1.25 - 1) = 2.4525 m/s2 on the box's own mass. The syrup only resists
// the rise and the liquid's inertia only adds to the mass, so after each step the viscous speed is positive and not
// above the free rise at that acceleration, 2.4525 m/s2 x t, and not above the inviscid run's of the same scene
// (SolvePressure) by more than the stop rule's bound. This records the counterexample to a rest at 500 kg/m3 as
// measured; no tolerance of the rest test is widened for it.
TEST(ViscosityScene, FloatingBoxOfFiveHundred_RisesByTheDiscreteBuoyancy) {
  const FloatingRun viscous = SolveFloatingBoxViscous(500.0, "floating box, 500 kg/m3, 10 Pa s");
  const FloatingRun inviscid = SolveFloatingBoxInviscid(500.0, "floating box, 500 kg/m3, SolvePressure");
  ASSERT_TRUE(viscous.is_ok);
  ASSERT_TRUE(inviscid.is_ok);
  const double buoyancy_over_weight = (kFloatDraft + (0.5 * kFloatCellWidth)) / kFloatDraft;
  const double net_acceleration = kGravity * (buoyancy_over_weight - 1.0);
  const StopRuleBounds bounds = ComputeStopRuleBounds(kFloatLiquidDensity, 0.01, 0.12);
  const double step_duration = 0.01;
  std::cout << "500 kg/m3: V_z after 20 steps " << viscous.vertical_speed.back() << " m/s viscous, "
            << inviscid.vertical_speed.back() << " inviscid; free rise of the net force "
            << net_acceleration * kFloatStepCount * step_duration << " m/s\n";
  for (int step = 0; step < kFloatStepCount; ++step) {
    const double viscous_speed = viscous.vertical_speed[static_cast<std::size_t>(step)];
    const double inviscid_speed = inviscid.vertical_speed[static_cast<std::size_t>(step)];
    const double free_rise = net_acceleration * (step + 1) * step_duration;
    EXPECT_GT(viscous_speed, 0.0) << "step " << step + 1;
    EXPECT_LE(viscous_speed, free_rise) << "step " << step + 1;
    EXPECT_LE(viscous_speed, inviscid_speed + bounds.velocity) << "step " << step + 1;
  }
}

// ---- The box in a block of liquid ----

// The momentum that one step of the joint solve changed in the whole block (every solved face, every near face and
// the free body), about one centre.
struct BlockMomentum {
  Vec3 linear_change{};  // kg m/s: the sum of mass x change of speed.
  Vec3 angular_change{};  // kg m2/s: the same sums with the lever arm of each face centre, and I x change of Omega.
};

// A vector of `value` along `axis`.
Vec3 ToAxisVector(Axis axis, double value) {
  if (axis == Axis::kX) {
    return {.x = value, .y = 0.0, .z = 0.0};
  }
  if (axis == Axis::kY) {
    return {.x = 0.0, .y = value, .z = 0.0};
  }
  return {.x = 0.0, .y = 0.0, .z = value};
}

// Adds a momentum change of `value` along `axis` at `position` to the linear sum of `sums` and, with its lever arm
// about `centre`, to its angular sum.
void ApplyAtPosition(BlockMomentum& sums, Axis axis, Vec3 position, Vec3 centre, double value) {
  const Vec3 along_axis = ToAxisVector(axis, value);
  sums.linear_change = sums.linear_change + along_axis;
  sums.angular_change = sums.angular_change + math::Cross(position - centre, along_axis);
}

// Sums, for the step just solved on `run`, the momentum change of the whole block about `centre`: every solved face
// (face inertia x change of velocity), every near face (face mass x change of its velocity) and the free body (mass x
// change of V and inertia x change of Omega, about its own centre, which is `centre`).
BlockMomentum ComputeBlockMomentum(const SceneRun& run, Vec3 centre) {
  BlockMomentum sums;
  const testing::ViscousScene& scene = *run.fixture->scene;
  const grid::GridTables tables = run.fixture->staggered_grid().tables(RunOn::kCpu);
  const std::size_t face_places = std::size_t{tables.block_count} * grid::kFacePlacesPerBlock;
  const double* velocity_before = run.fixture->velocity_before_pressure().data();
  const double* velocity_after = run.solved->arrays.velocity_after_pressure->data();
  for (std::size_t place = 0; place < face_places; ++place) {
    if (tables.face_piece_kinds[place] != grid::FacePieceKind::kBetweenCells) {
      continue;
    }
    const grid::FacePlaceIndex face{.value = static_cast<std::uint32_t>(place)};
    const Axis axis = grid::ToAxis(face);
    const Vec3 position = grid::ComputeFacePosition(tables, face);
    const double face_inertia = run.fixture->face_inertia_data()[place];
    if (face_inertia > 0.0) {
      ApplyAtPosition(sums, axis, position, centre, face_inertia * (velocity_after[place] - velocity_before[place]));
    }
  }
  for (std::size_t entry = 0; entry < scene.material_faces.size(); ++entry) {
    const ViscousMaterialFace& near_face = scene.material_faces[entry];
    const double velocity_change =
        run.solved->extra.material_face_velocity_after_solve[entry] - near_face.velocity_before_pressure;
    ApplyAtPosition(
        sums,
        grid::ToAxis(near_face.face_piece_index),
        grid::ComputeFacePosition(tables, near_face.face_piece_index),
        centre,
        near_face.face_mass * velocity_change
    );
  }
  for (std::size_t body = 0; body < scene.free_solids.size(); ++body) {
    const FreeSolidForViscousSolve& solid = scene.free_solids[body];
    const std::span<const double> after = run.solved->extra.free_solid_motion;
    const std::vector<double>& before = scene.free_solid_motion_before_pressure;
    const Vec3 velocity_change = {
        .x = after[(6 * body) + 0] - before[(6 * body) + 0],
        .y = after[(6 * body) + 1] - before[(6 * body) + 1],
        .z = after[(6 * body) + 2] - before[(6 * body) + 2],
    };
    const Vec3 turn_change = {
        .x = after[(6 * body) + 3] - before[(6 * body) + 3],
        .y = after[(6 * body) + 4] - before[(6 * body) + 4],
        .z = after[(6 * body) + 5] - before[(6 * body) + 5],
    };
    sums.linear_change = sums.linear_change + (velocity_change * solid.mass);
    sums.angular_change = sums.angular_change + (solid.inertia_at_start * turn_change);
  }
  return sums;
}

// The largest absolute component of `vector`.
double FindLargestComponent(Vec3 vector) {
  return std::max({std::abs(vector.x), std::abs(vector.y), std::abs(vector.z)});
}

// The stop rules of the momentum tests: the volume error of a cell 1e-12 1/s and the velocity solve 1e-14 of the
// largest momentum entry, so that the sums below carry no solve error beyond round-off.
ViscositySettings BuildMomentumSettings() {
  ViscositySettings settings;
  settings.pressure_acceptance.max_volume_error_rate = 1e-12;
  settings.velocity_solve.tolerance = 1e-14;
  return settings;
}

// What a block run found.
struct BlockRun {
  bool is_ok = false;
  double largest_linear_change = 0;  // kg m/s: the largest |momentum change| over the steps and axes.
  double largest_angular_change = 0;  // kg m2/s: the largest |angular momentum change| about the body's centre.
  double linear_scale = 0;  // kg m/s: the body's momentum at the start, mass x speed.
  double angular_scale = 0;  // kg m2/s: the body's angular momentum at the start plus its linear momentum at the lever
                             // of one cell (the liquid's lever arms are cells).
  RunCost cost;
};

// Runs the 5 steps of 0.01 s of a body of 0.02 m, the pose held, in a block of liquid 0.08 m across (cells 4 to 12 of
// 16 of 0.01 m, 1,000 kg/m3, 1 Pa s, no gravity, air around it), and sums each step's momentum change. The body is a
// free box of 1000 kg/m3 moving at 0.01 m/s along +x and turning at 0.5 rad/s about z, or (`is_springy`) a cube of
// material faces of the same mass in its place, at the same speed.
BlockRun SolveBoxInLiquidBlock(bool is_springy, const std::string& name) {
  BlockRun block;
  testing::BoxInLiquidBlockSettings settings;
  settings.is_springy = is_springy;
  settings.body_turn_rate = is_springy ? Vec3{} : Vec3{.x = 0.0, .y = 0.0, .z = 0.5};
  const std::unique_ptr<SceneRun> run = BuildSceneRun(settings, settings.viscosity);
  if (run == nullptr) {
    return block;
  }
  if (!is_springy) {
    CheckCubeOnCellPlanes(*run->fixture->scene, 2, settings.body.centre, 0.5 * settings.body.side);
  }
  const double body_mass = settings.body_density * std::pow(settings.body.side, 3);
  const double inertia = body_mass * settings.body.side * settings.body.side / 6.0;  // A cube: m s^2 / 6.
  block.linear_scale = body_mass * FindLargestComponent(settings.body_velocity);
  block.angular_scale = (inertia * FindLargestComponent(settings.body_turn_rate)) + (block.linear_scale * settings.w);
  const auto sum_step = [&](int /*step_index*/) {
    const BlockMomentum sums = ComputeBlockMomentum(*run, settings.body.centre);
    block.largest_linear_change = std::max(block.largest_linear_change, FindLargestComponent(sums.linear_change));
    block.largest_angular_change = std::max(block.largest_angular_change, FindLargestComponent(sums.angular_change));
  };
  const std::expected<RunCost, ViscosityFailure> cost =
      SolveStepsAndPrint(*run, 5, BuildMomentumSettings(), name, sum_step);
  if (!cost.has_value()) {
    return block;
  }
  block.cost = *cost;
  block.is_ok = true;
  return block;
}

// The block of liquid changes its momentum only at its air ends: the viscous stress is internal, and the pressure of
// every liquid cell has an equal and opposite push on the two faces of the cell, on the body and on the liquid, so the
// momentum change of the liquid and the body (summed over the solved faces, the near faces and the body) is the push
// of the pressure at the air ends over the equations' reference pressure, which is 0 here: no given velocity, no
// jump, no driven solid. The expected change is therefore 0 in each of the six components (force, and torque about
// the body's centre), at each of the 5 steps, to 1e-10 of the body's momentum m V = 8e-5 kg m/s (and of its angular
// momentum I Omega plus the momentum at a lever of one cell). That holds only if the stick of the body is in E and in
// E^T alike, in translation and in turning: a stick term in E whose column E^T lacks leaves a net viscous force. Pose
// held. The same sum is checked for a springy cube of material faces in the box's place.
TEST(ViscosityScene, BoxInLiquidBlock_MomentumChangedOnlyAtAirEnds) {
  const BlockRun free_box = SolveBoxInLiquidBlock(false, "box in a liquid block");
  const BlockRun springy = SolveBoxInLiquidBlock(true, "springy cube in a liquid block");
  ASSERT_TRUE(free_box.is_ok);
  ASSERT_TRUE(springy.is_ok);
  constexpr double kTolerance = 1e-10;
  for (const BlockRun* block : {&free_box, &springy}) {
    std::cout << (block == &free_box ? "box" : "springy cube") << ": largest momentum change "
              << block->largest_linear_change << " kg m/s (limit " << kTolerance * block->linear_scale << "), angular "
              << block->largest_angular_change << " kg m2/s (limit " << kTolerance * block->angular_scale << ")\n";
    EXPECT_LT(block->largest_linear_change, kTolerance * block->linear_scale);
    EXPECT_LT(block->largest_angular_change, kTolerance * block->angular_scale);
  }
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::viscosity
