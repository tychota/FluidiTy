// Functional tests of the viscous push on solids, in the joint solve's result: a free cube settling in syrup, whose
// momentum change is the pressure's push plus the viscous push, and a neutral cube in a sheared channel, whose result
// holds one push for each solid in the order of the solid list.
//
// Every test prints the outer and inner iteration counts of its solve.

#include "fluidity/viscosity/solve_viscosity_and_pressure.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <iostream>
#include <memory>
#include <span>

#include "fluidity/base/axis.h"
#include "fluidity/base/run_on.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/viscosity/testing/rate_point_fixture.h"
#include "fluidity/viscosity/testing/viscosity_scenes.h"
#include "fluidity/viscosity/viscosity_buffers.h"
#include "fluidity/viscosity/viscosity_error.h"
#include "fluidity/viscosity/viscous_solid_types.h"

namespace fluidity::viscosity {
namespace {

// NOLINTBEGIN(readability-function-cognitive-complexity): a test expands one branch for each EXPECT_ macro.

using testing::HeldSolvedArrays;
using testing::RatePointFixture;

// The limits of the dense comparisons of the solids tests: the outer loop stops when pressure's check accepts, 1e-11
// 1/s of each equation's filled volume, and the inner solve at 1e-12 of its largest momentum entry.
constexpr double kAcceptanceRate = 1e-11;  // 1/s.
constexpr double kInnerTolerance = 1e-12;

ViscositySettings BuildTightSettings() {
  ViscositySettings settings;
  settings.pressure_acceptance.max_volume_error_rate = kAcceptanceRate;
  settings.velocity_solve.tolerance = kInnerTolerance;
  return settings;
}

// A scene, its fixture and the arrays of its joint solve. Held by a unique_ptr: the arrays point into it.
struct PushRun {
  std::unique_ptr<RatePointFixture> fixture;
  std::unique_ptr<HeldSolvedArrays> solved;
};

std::unique_ptr<PushRun> BuildPushRun(const testing::FloatingCubeSettings& settings) {
  auto run = std::make_unique<PushRun>();
  run->fixture = testing::BuildRatePointFixture(settings);
  if (run->fixture == nullptr) {
    ADD_FAILURE() << "the scene did not build";
    return nullptr;
  }
  testing::ApplyLiquidViscosity(*run->fixture, settings.viscosity);
  run->solved = testing::BuildHeldSolvedArrays(*run->fixture);
  if (run->solved == nullptr) {
    ADD_FAILURE() << "the solved arrays did not build";
    return nullptr;
  }
  return run;
}

std::expected<ViscosityResult, ViscosityFailure> SolvePushRun(PushRun& run) {
  const std::expected<ViscosityResult, ViscosityFailure> result = SolveViscosityAndPressure(
      run.fixture->ToViscosityInputs(),
      BuildTightSettings(),
      nullptr,
      run.fixture->buffers(),
      run.solved->arrays,
      run.solved->extra
  );
  if (result.has_value()) {
    std::cout << result->pressure_iteration_count << " outer, " << result->velocity_solve_count << " inner solves, "
              << result->velocity_iteration_count << " inner iterations\n";
  }
  return result;
}

// The settling cube: a closed box of 0.1 m, cells of 0.01 m (1,000 cells), syrup of 10 Pa s and 1400 kg/m3 filling it,
// a cube of 0.02 m (2 cells across) of 2800 kg/m3 at the centre, one step of 0.02 s under gravity.
testing::FloatingCubeSettings BuildSettlingCubeSettings() {
  return {
      .domain = {.x = 0.1, .y = 0.1, .z = 0.1},
      .w = 0.01,
      .cube = {.centre = {.x = 0.05, .y = 0.05, .z = 0.05}, .side = 0.02},
      .densities = {.liquid = 1400.0, .cube = 2800.0},
      .viscosity = 10.0,
      .gravity = 9.81,
      .dt = 0.02,
  };
}

// The free cube's momentum equation: its 6 x 6 mass block times the change of its motion over the step is the push of
// the pressure on it plus the viscous push, since the equation of the joint solve is M xi + dt R^T E_s^T W (E x + g) =
// M xi_before + the pressure's push. The pressure's push is summed here from the equations' FreeSolidPush entries and
// the accepted pressure of the cell each one names (step duration x the entry's force or torque per pressure x that
// pressure), and the viscous push is the result's entry of the cube (solid 2 of the scene). The balance holds to the
// inner solve's tolerance times the largest momentum entry (design section 7), 1e-12 of it here.
TEST(SolveViscosityAndPressure, FreeBox_PressurePlusViscousPushIsMomentumChange) {
  const std::unique_ptr<PushRun> run = BuildPushRun(BuildSettlingCubeSettings());
  ASSERT_NE(run, nullptr);
  RatePointFixture& fixture = *run->fixture;
  ASSERT_TRUE(testing::ApplyStepStart(fixture, nullptr).has_value());
  ASSERT_EQ(fixture.scene->free_solids.size(), 1U);
  const std::expected<ViscosityResult, ViscosityFailure> result = SolvePushRun(*run);
  ASSERT_TRUE(result.has_value()) << "error " << static_cast<int>(result.error().error);
  ASSERT_EQ(result->viscous_push_on_solids.size(), 2U);
  const ViscousPushOnSolid& viscous_push = result->viscous_push_on_solids[1];

  const pressure::PressureEquations& equations = fixture.scene->equations;
  const pressure::PressureArrays& pressure_arrays = pressure::ToPressureArrays(fixture.pressure_buffers());
  std::array<double, 6> pressure_push{};
  for (const pressure::FreeSolidPush& cell_push : equations.free_solid_pushes) {
    ASSERT_EQ(cell_push.solid_index, 0U);
    const std::uint32_t cell_place = pressure_arrays.cell_equations.data()[cell_push.equation_index].cell_index.value;
    const double cell_pressure = run->solved->arrays.pressure->data()[cell_place];
    const std::array<double, 6> push_per_pressure = {
        cell_push.force_per_pressure.x,
        cell_push.force_per_pressure.y,
        cell_push.force_per_pressure.z,
        cell_push.torque_per_pressure.x,
        cell_push.torque_per_pressure.y,
        cell_push.torque_per_pressure.z,
    };
    for (std::size_t matrix_row = 0; matrix_row < 6; ++matrix_row) {
      pressure_push[matrix_row] += equations.step_duration * push_per_pressure[matrix_row] * cell_pressure;
    }
  }

  const ViscosityArrays& arrays = fixture.buffers().arrays();
  const std::span<const double> motion_before = equations.free_solid_motion_before_pressure;
  ASSERT_EQ(motion_before.size(), 6U);
  ASSERT_EQ(run->solved->extra.free_solid_motion.size(), 6U);
  const std::array<double, 6> viscous = {
      viscous_push.push.x,
      viscous_push.push.y,
      viscous_push.push.z,
      viscous_push.turning_push.x,
      viscous_push.turning_push.y,
      viscous_push.turning_push.z,
  };
  double scale = 0;
  std::array<double, 6> change{};
  for (std::size_t matrix_row = 0; matrix_row < 6; ++matrix_row) {
    for (std::size_t column = 0; column < 6; ++column) {
      change[matrix_row] += arrays.free_solid_blocks.data()[(6 * matrix_row) + column]
          * (run->solved->extra.free_solid_motion[column] - motion_before[column]);
    }
    scale = std::max({scale, std::abs(change[matrix_row]), std::abs(pressure_push[matrix_row])});
  }
  std::cout << "momentum change z " << change[2] << ", pressure push z " << pressure_push[2] << ", viscous push z "
            << viscous[2] << "\n";
  // The viscous push is a real part of the balance, not a rounding of it.
  EXPECT_GT(std::abs(viscous[2]), 1e-4 * scale);
  for (std::size_t matrix_row = 0; matrix_row < 6; ++matrix_row) {
    EXPECT_NEAR(change[matrix_row], pressure_push[matrix_row] + viscous[matrix_row], kInnerTolerance * scale)
        << "matrix row " << matrix_row;
  }
}

// The neutral cube in shear: domain 0.12 m with 18 cells of w across (5,832 cells), syrup of 1400 kg/m3 at 10 Pa s, no
// gravity, a base below z 0 and a plate at z 0.12 m moving +x at 0.024 m/s, the X faces at the two ends given (both
// arrays) at u = 0.2 z, and a cube of 3 cells (0.02 m, 1400 kg/m3) at rest in the liquid's linear profile; one step of
// 0.01 s.
testing::FloatingCubeSettings BuildNeutralCubeSettings() {
  constexpr double kWidth = 0.12 / 18.0;
  return {
      .domain = {.x = 0.12, .y = 0.12, .z = 0.12},
      .w = kWidth,
      .cube = {.centre = {.x = 9.5 * kWidth, .y = 9.5 * kWidth, .z = 9.5 * kWidth}, .side = 0.02},
      .densities = {.liquid = 1400.0, .cube = 1400.0},
      .viscosity = 10.0,
      .gravity = 0.0,
      .dt = 0.01,
      .is_in_shear_channel = true,
      .plate_speed = 0.024,
      .profile = [](double height) {
        return 0.2 * height;
      },
  };
}

// The push along x on the plate (the top layer of cells, speed U) or on the base (the bottom layer, speed 0), found
// from the accepted velocity without the coefficients R of the rate points: dt times the sum, over the X faces of the
// layer of cells that touches the solid, of viscosity x A_face x (u_face - U) / (w / 2), the shear force of a sticking
// solid half a cell from the face. A solved face counts whole. A face at an x end is given, not solved, and its edge
// point under the solid carries half a face: an edge point's weight is the sum of its four quarter volumes (one from
// each of the four cells around the edge), and at a domain end two of the four quarters are outside the domain, so the
// point holds half the volume of an interior one. (With the end faces left out the sum falls short by 1.6e-5 N s, and
// with them at a whole face it overshoots by as much.)
double ComputeStickShearPushOfLayer(
    const testing::FloatingCubeSettings& settings,
    const grid::GridTables& tables,
    const double* face_inertia,
    const grid::FaceValues<double>& velocity,
    bool is_plate
) {
  constexpr double kEndFaceShare = 0.5;
  const double face_area = settings.w * settings.w;
  const double solid_speed = is_plate ? settings.plate_speed : 0.0;
  const double layer_height = is_plate ? settings.domain.z - 0.5 * settings.w : 0.5 * settings.w;
  const std::size_t face_places = std::size_t{tables.block_count} * grid::kFacePlacesPerBlock;
  double shear_force_sum = 0;
  for (std::size_t place = 0; place < face_places; ++place) {
    const grid::FacePlaceIndex face{.value = static_cast<std::uint32_t>(place)};
    const Vec3 position = grid::ComputeFacePosition(tables, face);
    const bool is_in_layer = grid::ToAxis(face) == Axis::kX && std::abs(position.z - layer_height) < 0.5 * settings.w
        && position.y > 0.0 && position.y < settings.domain.y;
    const bool is_end_face = position.x < 1e-9 || std::abs(position.x - settings.domain.x) < 1e-9;
    const bool is_solved_face = face_inertia[place] > 0.0;
    double face_share = 0.0;
    if (is_in_layer && is_end_face) {
      face_share = kEndFaceShare;
    } else if (is_in_layer && is_solved_face) {
      face_share = 1.0;
    }
    shear_force_sum +=
        face_share * settings.viscosity * face_area * (velocity.data()[place] - solid_speed) / (0.5 * settings.w);
  }
  return settings.dt * shear_force_sum;
}

// The result holds one push for each solid, in the order of the scene's solid list: the domain box (slip length
// +infinity, so no force), the base, the plate and the cube. The plate is held back and the base pulled forward by the
// shear, each by dt mu A U / H = 0.000288 N s at the liquid's own linear profile. The scene is not at that profile
// after the step: its x ends are free slip (the domain box) while the end faces are given at the profile, so the first
// columns of cells beside the ends lag it (joint_solve.test.cc measured this), and the plate's push is 27 % and the
// base's 14 % off the profile's value. The cube is not the cause. The test therefore checks each push against the stick
// shear force summed from the accepted velocity (ComputeStickShearPushOfLayer), and the sign of each. The cube starts
// at the liquid's speed at its centre and at no turn, in a flow that turns at 0.1 rad/s about +y, so the liquid pushes
// it to turn.
TEST(SolveViscosityAndPressure, ViscousPushOnSolids_OnePerSolidInOrder) {
  const testing::FloatingCubeSettings settings = BuildNeutralCubeSettings();
  const std::unique_ptr<PushRun> run = BuildPushRun(settings);
  ASSERT_NE(run, nullptr);
  RatePointFixture& fixture = *run->fixture;
  // The liquid at the linear profile on every solved X face before the step.
  const grid::GridTables tables = fixture.staggered_grid().tables(RunOn::kCpu);
  const std::size_t face_places = std::size_t{tables.block_count} * grid::kFacePlacesPerBlock;
  for (std::size_t place = 0; place < face_places; ++place) {
    const grid::FacePlaceIndex face{.value = static_cast<std::uint32_t>(place)};
    const bool is_solved_x_face = fixture.face_inertia_data()[place] > 0.0 && grid::ToAxis(face) == Axis::kX;
    if (is_solved_x_face) {
      fixture.velocity_before_pressure().data()[place] = settings.profile(grid::ComputeFacePosition(tables, face).z);
    }
  }
  // The cube starts at the liquid's own speed at its centre, turning not at all: a cube at rest would be dragged along.
  fixture.scene->free_solid_motion_before_pressure[0] = settings.profile(settings.cube.centre.z);
  ASSERT_TRUE(testing::ApplyStepStart(fixture, nullptr).has_value());
  ASSERT_EQ(fixture.scene->solids.size(), 4U);
  const std::expected<ViscosityResult, ViscosityFailure> result = SolvePushRun(*run);
  ASSERT_TRUE(result.has_value()) << "error " << static_cast<int>(result.error().error);
  ASSERT_EQ(result->viscous_push_on_solids.size(), 4U);
  const ViscousPushOnSolid& domain_box = result->viscous_push_on_solids[0];
  const ViscousPushOnSolid& base = result->viscous_push_on_solids[1];
  const ViscousPushOnSolid& plate = result->viscous_push_on_solids[2];
  const ViscousPushOnSolid& cube = result->viscous_push_on_solids[3];
  const double plate_area = 0.12 * 0.12;
  const double expected = settings.dt * settings.viscosity * plate_area * settings.plate_speed / 0.12;
  std::cout << "expected plate push " << -expected << "; plate " << plate.push.x << ", base " << base.push.x
            << "; cube force " << cube.push.x << " " << cube.push.y << " " << cube.push.z << " turning "
            << cube.turning_push.x << " " << cube.turning_push.y << " " << cube.turning_push.z << "\n";
  for (const double value : {
           domain_box.push.x,
           domain_box.push.y,
           domain_box.push.z,
           domain_box.turning_push.x,
           domain_box.turning_push.y,
           domain_box.turning_push.z,
       }) {
    EXPECT_EQ(value, 0.0);
  }
  const double independent_plate_push = ComputeStickShearPushOfLayer(
      settings,
      tables,
      fixture.face_inertia_data(),
      *run->solved->arrays.velocity_after_pressure,
      true
  );
  const double independent_base_push = ComputeStickShearPushOfLayer(
      settings,
      tables,
      fixture.face_inertia_data(),
      *run->solved->arrays.velocity_after_pressure,
      false
  );
  EXPECT_NEAR(plate.push.x, independent_plate_push, 1e-10 * expected);
  EXPECT_NEAR(base.push.x, independent_base_push, 1e-10 * expected);
  EXPECT_LT(plate.push.x, 0.0);
  EXPECT_GT(base.push.x, 0.0);
  EXPECT_GT(cube.turning_push.y, 0.0);
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::viscosity
