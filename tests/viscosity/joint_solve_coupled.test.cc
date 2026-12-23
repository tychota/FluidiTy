// Functional tests of the joint solve with its coupled terms on whole scenes: the springy layer (the near faces and
// the blocking-material faces), the layer with a free box, the sealed gas column and the heated pocket.
//
// Two checks. The response is linear: every source of the step (the velocity before pressure of the liquid, the near
// faces and the free box, the heat and the carried pressure of the blob) scaled by a factor scales every output by the
// same factor, the solve being a linear map of its sources. And a nearly inviscid liquid (1e-12 Pa s) gives the same
// solution as pressure::SolvePressure on the same equations, with the coupled terms in both: pressure eliminates a
// blocking face's velocity, the joint solve solves it with the liquid's viscosity next to it, and they agree when the
// viscosity is 0.
//
// Every test prints the outer and inner iteration counts and the seconds of each solve.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <iostream>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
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

using testing::HeldSolvedArrays;
using testing::RatePointFixture;

// The scene, its fixture and the arrays of the joint solve. Held by a unique_ptr: the arrays point into it.
struct CoupledRun {
  std::unique_ptr<RatePointFixture> fixture;
  std::unique_ptr<HeldSolvedArrays> solved;
};

template <typename Settings>
std::unique_ptr<CoupledRun> BuildCoupledRun(const Settings& settings) {
  auto run = std::make_unique<CoupledRun>();
  run->fixture = testing::BuildRatePointFixture(settings);
  if (run->fixture == nullptr) {
    ADD_FAILURE() << "the scene did not build";
    return nullptr;
  }
  run->solved = testing::BuildHeldSolvedArrays(*run->fixture);
  if (run->solved == nullptr) {
    ADD_FAILURE() << "the solved arrays did not build";
    return nullptr;
  }
  return run;
}

// The outputs of a solve, copied: the velocity after pressure at every face piece, the pressure at every cell place,
// the blob pressures, the blocking faces' velocities, the near faces' w and the free solids' motion.
struct CoupledOutputs {
  std::vector<double> velocity;
  std::vector<double> pressure;
  std::vector<double> blob_pressure;
  std::vector<double> blocking_velocity;
  std::vector<double> near_face_velocity;
  std::vector<double> free_solid_motion;
};

CoupledOutputs CopyOutputs(const CoupledRun& run) {
  CoupledOutputs outputs;
  const grid::GridTables tables = run.fixture->staggered_grid().tables(RunOn::kCpu);
  const std::size_t face_places = std::size_t{tables.block_count} * grid::kFacePlacesPerBlock;
  const std::size_t cell_places = std::size_t{tables.block_count} * grid::kCellPlacesPerBlock;
  const pressure::SolvedArrays& arrays = run.solved->arrays;
  for (std::size_t place = 0; place < face_places; ++place) {
    if (tables.face_piece_kinds[place] != grid::FacePieceKind::kNotAPiece) {
      outputs.velocity.push_back(arrays.velocity_after_pressure->data()[place]);
    }
  }
  for (std::size_t place = 0; place < cell_places; ++place) {
    outputs.pressure.push_back(arrays.pressure->data()[place]);
  }
  outputs.blob_pressure.assign(arrays.sealed_gas_pressure.begin(), arrays.sealed_gas_pressure.end());
  outputs.blocking_velocity.assign(
      arrays.blocking_material_velocity_after_pressure.begin(),
      arrays.blocking_material_velocity_after_pressure.end()
  );
  outputs.near_face_velocity.assign(
      run.solved->extra.material_face_velocity_after_solve.begin(),
      run.solved->extra.material_face_velocity_after_solve.end()
  );
  outputs.free_solid_motion.assign(
      run.solved->extra.free_solid_motion.begin(),
      run.solved->extra.free_solid_motion.end()
  );
  return outputs;
}

// What one solve cost.
struct SolveTrace {
  ViscosityResult result;
  double seconds = 0;
};

// Solves the run's current equations with `settings`, printing the counts under `name`.
std::expected<SolveTrace, ViscosityFailure>
SolveAndPrint(CoupledRun& run, const ViscositySettings& settings, const std::string& name) {
  const auto start = std::chrono::steady_clock::now();
  const std::expected<ViscosityResult, ViscosityFailure> result = SolveViscosityAndPressure(
      run.fixture->ToViscosityInputs(),
      settings,
      nullptr,
      run.fixture->buffers(),
      run.solved->arrays,
      run.solved->extra
  );
  const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
  if (!result.has_value()) {
    ADD_FAILURE() << name << ": the solve failed, error " << static_cast<int>(result.error().error) << " face "
                  << result.error().face_piece_index.value << " mag " << result.error().magnitude << " limit "
                  << result.error().limit;
    return std::unexpected(result.error());
  }
  std::cout << name << ": " << result->pressure_iteration_count << " outer iterations, " << result->velocity_solve_count
            << " inner solves, " << result->velocity_iteration_count << " inner iterations, " << elapsed.count()
            << " s\n";
  return SolveTrace{.result = *result, .seconds = elapsed.count()};
}

// The largest |value| of `values`, 0 for none.
double FindLargestMagnitude(const std::vector<double>& values) {
  double largest = 0.0;
  for (const double value : values) {
    largest = std::max(largest, std::abs(value));
  }
  return largest;
}

// The largest |actual - factor x base| over the entries, as a fraction of the largest |factor x base| of the group
// (the group's own scale, so a group that is 0 everywhere compares to 0).
double ComputeLinearityError(const std::vector<double>& base, const std::vector<double>& actual, double factor) {
  if (base.size() != actual.size()) {
    return 1.0;
  }
  const double scale = std::abs(factor) * FindLargestMagnitude(base);
  double largest_error = 0.0;
  for (std::size_t index = 0; index < base.size(); ++index) {
    largest_error = std::max(largest_error, std::abs(actual[index] - (factor * base[index])));
  }
  return scale > 0.0 ? largest_error / scale : largest_error;
}

// A deterministic divergent field in m/s: the same at every call.
double ComputeDivergentValue(std::size_t place) {
  const auto hash = static_cast<std::uint32_t>((place + 1) * 2654435761U);
  return ((static_cast<double>(hash % 1000U) / 1000.0) - 0.5) * 0.01;
}

// The sources of a step as the scene built them, to scale.
struct BaseSources {
  std::vector<double> face_velocity;  // The velocity before pressure at every face piece (0 elsewhere).
  std::vector<pressure::BlockingMaterialFace> blocking_faces;
  std::vector<ViscousMaterialFace> near_faces;
  std::vector<double> free_solid_motion;
  std::vector<pressure::SealedGasBlob> blobs;
};

// Takes the run's sources, with a divergent velocity before pressure on every solved face (face inertia above 0), and
// leaves gravity out of the later steps starts (the scene's gravity becomes 0, so ApplyStepStart adds none).
BaseSources TakeBaseSources(CoupledRun& run) {
  RatePointFixture& fixture = *run.fixture;
  fixture.scene->gravity = 0.0;
  const grid::GridTables tables = fixture.staggered_grid().tables(RunOn::kCpu);
  const std::size_t face_places = std::size_t{tables.block_count} * grid::kFacePlacesPerBlock;
  BaseSources base;
  base.face_velocity.assign(face_places, 0.0);
  for (std::size_t place = 0; place < face_places; ++place) {
    if (fixture.face_inertia_data()[place] > 0.0) {
      base.face_velocity[place] = ComputeDivergentValue(place);
    }
  }
  base.blocking_faces = fixture.scene->blocking_faces;
  base.near_faces = fixture.scene->material_faces;
  base.free_solid_motion = fixture.scene->free_solid_motion_before_pressure;
  base.blobs = fixture.scene->sealed_gas_blobs;
  return base;
}

// Scales every source of the run to `factor` x its base value and starts the step on them: the liquid velocities, each
// blocking face (velocity and coverage flow) and near face (the same two), the free solid's motion, each blob's
// carried pressure and heat. The blob's background pressure stays: it is a coefficient of the solve and not a source.
bool ApplyScaledSources(CoupledRun& run, const BaseSources& base, double factor) {
  RatePointFixture& fixture = *run.fixture;
  for (std::size_t place = 0; place < base.face_velocity.size(); ++place) {
    if (fixture.face_inertia_data()[place] > 0.0) {
      fixture.velocity_before_pressure().data()[place] = factor * base.face_velocity[place];
    }
  }
  for (std::size_t index = 0; index < base.blocking_faces.size(); ++index) {
    fixture.scene->blocking_faces[index].velocity_before_pressure =
        factor * base.blocking_faces[index].velocity_before_pressure;
    fixture.scene->blocking_faces[index].coverage_volume_rate =
        factor * base.blocking_faces[index].coverage_volume_rate;
    fixture.scene->material_faces[index].velocity_before_pressure =
        factor * base.near_faces[index].velocity_before_pressure;
    fixture.scene->material_faces[index].coverage_volume_rate = factor * base.near_faces[index].coverage_volume_rate;
  }
  for (std::size_t index = 0; index < base.free_solid_motion.size(); ++index) {
    fixture.scene->free_solid_motion_before_pressure[index] = factor * base.free_solid_motion[index];
  }
  for (std::size_t index = 0; index < base.blobs.size(); ++index) {
    fixture.scene->sealed_gas_blobs[index].pressure_above_atmosphere =
        factor * base.blobs[index].pressure_above_atmosphere;
    fixture.scene->sealed_gas_blobs[index].heat_volume_rate = factor * base.blobs[index].heat_volume_rate;
    fixture.scene->sealed_gas_blobs[index].boundary_volume_rate = factor * base.blobs[index].boundary_volume_rate;
  }
  return testing::ApplyStepStart(fixture, nullptr).has_value();
}

// Tight limits, so that the accepted solution is the linear map's to far below the check: the stop rule's default
// leaves a volume error of 2e-5 1/s.
ViscositySettings BuildTightSettings() {
  ViscositySettings settings;
  settings.velocity_solve.tolerance = 1e-13;
  settings.velocity_solve.max_iterations = 1024;
  settings.pressure_acceptance.max_volume_error_rate = 1e-10;
  return settings;
}

// Solves the run at the factors 1, 2.5 and -0.7 of its sources and checks that every output group at a factor is the
// factor times the group at 1, to `tolerance` of the group's largest magnitude.
void CheckResponseIsLinear(CoupledRun& run, const std::string& name, double tolerance) {
  const BaseSources base = TakeBaseSources(run);
  const ViscositySettings settings = BuildTightSettings();
  ASSERT_TRUE(ApplyScaledSources(run, base, 1.0));
  ASSERT_TRUE(SolveAndPrint(run, settings, name + " factor 1").has_value());
  const CoupledOutputs unit = CopyOutputs(run);
  // A group that the scene has is not 0 everywhere, so the factor check is not an equality of zeros.
  const std::array<const std::vector<double>*, 6> groups = {
      &unit.velocity,
      &unit.pressure,
      &unit.blob_pressure,
      &unit.blocking_velocity,
      &unit.near_face_velocity,
      &unit.free_solid_motion,
  };
  for (const std::vector<double>* group : groups) {
    if (!group->empty()) {
      EXPECT_GT(FindLargestMagnitude(*group), 0.0) << name;
    }
  }
  for (const double factor : {2.5, -0.7}) {
    ASSERT_TRUE(ApplyScaledSources(run, base, factor));
    ASSERT_TRUE(SolveAndPrint(run, settings, name + " factor " + std::to_string(factor)).has_value());
    const CoupledOutputs scaled = CopyOutputs(run);
    const double velocity_error = ComputeLinearityError(unit.velocity, scaled.velocity, factor);
    const double pressure_error = ComputeLinearityError(unit.pressure, scaled.pressure, factor);
    const double blob_error = ComputeLinearityError(unit.blob_pressure, scaled.blob_pressure, factor);
    const double blocking_error = ComputeLinearityError(unit.blocking_velocity, scaled.blocking_velocity, factor);
    const double near_error = ComputeLinearityError(unit.near_face_velocity, scaled.near_face_velocity, factor);
    const double motion_error = ComputeLinearityError(unit.free_solid_motion, scaled.free_solid_motion, factor);
    std::cout << name << " factor " << factor << ": largest relative errors, velocity " << velocity_error
              << ", pressure " << pressure_error << ", blob " << blob_error << ", blocking face " << blocking_error
              << ", near face " << near_error << ", free solid " << motion_error << "\n";
    EXPECT_LT(velocity_error, tolerance);
    EXPECT_LT(pressure_error, tolerance);
    EXPECT_LT(blob_error, tolerance);
    EXPECT_LT(blocking_error, tolerance);
    EXPECT_LT(near_error, tolerance);
    EXPECT_LT(motion_error, tolerance);
  }
}

constexpr double kLinearityTolerance = 1e-10;

TEST(SolveViscosityAndPressure, ResponseIsLinearWithCouplingTerms) {
  // The layer: 1 Pa s, near faces and blocking faces.
  std::unique_ptr<CoupledRun> layer = BuildCoupledRun(testing::SpringyLayerSettings{.viscosity = 1.0});
  ASSERT_NE(layer, nullptr);
  CheckResponseIsLinear(*layer, "layer", kLinearityTolerance);
  // The column: 0.1 Pa s, a blob carried at 3 Pa and heat on.
  std::unique_ptr<CoupledRun> column = BuildCoupledRun(
      testing::GasColumnSettings{.viscosity = 0.1, .blob_pressure_above_atmosphere = 3.0, .heat_volume_rate = 2e-6}
  );
  ASSERT_NE(column, nullptr);
  CheckResponseIsLinear(*column, "column", kLinearityTolerance);
}

TEST(SolveViscosityAndPressure, ResponseIsLinearWithMaterialAndSolids) {
  // The layer with the free box, in cells of 0.025 m: the box is two cells from each wall.
  std::unique_ptr<CoupledRun> layer_with_box =
      BuildCoupledRun(testing::SpringyLayerSettings{.cell_width = 0.025, .viscosity = 1.0, .has_free_box = true});
  ASSERT_NE(layer_with_box, nullptr);
  CheckResponseIsLinear(*layer_with_box, "layer with box", kLinearityTolerance);
}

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

// The largest |a - b| over two vectors of one size (1e300 for different sizes).
double FindLargestDifference(const std::vector<double>& first, const std::vector<double>& second) {
  if (first.size() != second.size()) {
    return 1e300;
  }
  double largest = 0.0;
  for (std::size_t index = 0; index < first.size(); ++index) {
    largest = std::max(largest, std::abs(first[index] - second[index]));
  }
  return largest;
}

// Solves `settings`' scene with a liquid of 1e-12 Pa s by the joint solve and by SolvePressure on a second scene of the
// same build, and checks that the velocity, the pressure, the blob pressure and the velocity of each blocking face
// agree to the stop rule's bounds (the joint solve's blocking velocity is the solved w of the near face behind it).
template <typename Settings>
void CheckNearlyInviscidEqualsSolvePressure(const std::string& name, const Settings& settings, double height) {
  std::unique_ptr<CoupledRun> joint = BuildCoupledRun(settings);
  std::unique_ptr<CoupledRun> reference = BuildCoupledRun(settings);
  ASSERT_NE(joint, nullptr);
  ASSERT_NE(reference, nullptr);
  testing::ApplyLiquidViscosity(*joint->fixture, 1e-12);
  for (CoupledRun* run : {joint.get(), reference.get()}) {
    ASSERT_TRUE(testing::ApplyStepStart(*run->fixture, nullptr).has_value());
  }
  const pressure::SolveSettings stop_rule;
  const ViscositySettings default_settings;
  const std::expected<SolveTrace, ViscosityFailure> joint_trace = SolveAndPrint(*joint, default_settings, name);
  ASSERT_TRUE(joint_trace.has_value());
  const std::expected<pressure::SolveResult, pressure::PressureFailure> reference_result = pressure::SolvePressure(
      reference->fixture->scene->equations,
      stop_rule,
      nullptr,
      reference->solved->arrays,
      reference->fixture->pressure_buffers()
  );
  ASSERT_TRUE(reference_result.has_value()) << "error " << static_cast<int>(reference_result.error().error);
  const CoupledOutputs joint_outputs = CopyOutputs(*joint);
  const CoupledOutputs reference_outputs = CopyOutputs(*reference);
  const StopRuleBounds bounds = ComputeStopRuleBounds(
      joint->fixture->scene->pressure_scene->arrays.lightest_density,
      joint->fixture->scene->step_duration,
      height
  );
  const double velocity_difference = FindLargestDifference(joint_outputs.velocity, reference_outputs.velocity);
  const double pressure_difference = FindLargestDifference(joint_outputs.pressure, reference_outputs.pressure);
  const double blob_difference = FindLargestDifference(joint_outputs.blob_pressure, reference_outputs.blob_pressure);
  const double blocking_difference =
      FindLargestDifference(joint_outputs.blocking_velocity, reference_outputs.blocking_velocity);
  std::cout << name << ": SolvePressure took " << reference_result->iteration_count
            << " iterations; largest differences " << velocity_difference << " m/s, " << pressure_difference
            << " Pa, blob " << blob_difference << " Pa, blocking faces " << blocking_difference << " m/s (bounds "
            << bounds.velocity << " m/s, " << bounds.pressure << " Pa)\n";
  EXPECT_LE(joint_trace->result.flow_imbalance.max_volume_error_rate, stop_rule.max_volume_error_rate);
  EXPECT_LE(reference_result->report.max_volume_error_rate, stop_rule.max_volume_error_rate);
  EXPECT_LT(velocity_difference, bounds.velocity);
  EXPECT_LT(pressure_difference, bounds.pressure);
  EXPECT_LT(blob_difference, bounds.pressure);
  EXPECT_LT(blocking_difference, bounds.velocity);
}

TEST(SolveViscosityAndPressure, NearlyInviscidCoupled_EqualsSolvePressure) {
  // The layer one step from x* + 0.1 w, the column one step, the heated pocket one step.
  const testing::SpringyLayerSettings layer_settings;
  const testing::GasColumnSettings column_settings;
  const testing::HeatedPocketSettings pocket_settings;
  CheckNearlyInviscidEqualsSolvePressure("layer", layer_settings, 0.4);
  CheckNearlyInviscidEqualsSolvePressure("column", column_settings, 0.4);
  CheckNearlyInviscidEqualsSolvePressure("pocket", pocket_settings, 0.4);
}

TEST(SolveViscosityAndPressure, NearlyInviscidWithLayerAndBox_EqualsSolvePressure) {
  const testing::SpringyLayerSettings box_settings = {.cell_width = 0.025, .has_free_box = true};
  CheckNearlyInviscidEqualsSolvePressure("layer with box", box_settings, 0.4);
}

constexpr double kCubeVelocityBefore = -0.1;  // m/s, along z: the free cube's motion before pressure.

// The share of the free cube's velocity left after one step from kCubeVelocityBefore (no gravity), in a closed box full
// of a liquid of `viscosity` (Pa s): 512 cells of 0.01 m, the cube 2 cells across with 2 or more cells of liquid to
// every side. NaN with a failed check when the scene or the solve fails.
double SolveCubeShareLeftAfterAStep(double viscosity) {
  const testing::FloatingCubeSettings settings = {
      .domain = {.x = 0.08, .y = 0.08, .z = 0.08},
      .w = 0.01,
      .cube = {.centre = {.x = 0.05, .y = 0.05, .z = 0.05}, .side = 0.02},
      .densities = {.liquid = 1400.0, .cube = 2800.0},
      .viscosity = viscosity,
      .gravity = 0.0,
  };
  std::unique_ptr<CoupledRun> run = BuildCoupledRun(settings);
  if (run == nullptr) {
    return std::nan("");
  }
  testing::ApplyLiquidViscosity(*run->fixture, viscosity);
  run->fixture->scene->free_solid_motion_before_pressure[2] = kCubeVelocityBefore;
  const std::expected<std::vector<ViscosityResult>, ViscosityFailure> results =
      testing::RunViscousSceneSteps(*run->fixture, *run->solved, 1, ViscositySettings{});
  if (!results.has_value()) {
    ADD_FAILURE() << "the step failed, error " << static_cast<int>(results.error().error);
    return std::nan("");
  }
  std::cout << "cube without gravity, " << viscosity << " Pa s: " << results->front().pressure_iteration_count
            << " outer iterations, " << results->front().velocity_solve_count << " inner solves, "
            << results->front().velocity_iteration_count << " inner iterations\n";
  return run->solved->extra.free_solid_motion[2] / kCubeVelocityBefore;
}

// A free cube in a closed box of liquid, with no gravity, is slowed by the liquid in one step. As the viscosity grows
// the drag grows in proportion to it, so the share of the cube's velocity that is left after a step falls as
// 1 / viscosity: a liquid 1000 times as viscous leaves 1/1000 of it, within a factor 2 for what does not grow with the
// viscosity at 1e3 Pa s (the cube's and the liquid's own inertia). A stretch point that read the pieces the cube closes
// at the motion before pressure, in rate_from_solids, would pin the liquid there to that motion: the share would then
// tend to a number of the geometry and not fall (measured with that reading: 0.107 at 1e3 Pa s and 0.065 at 1e6 Pa s,
// a ratio of 0.61; with the cube read at its motion: 0.0416 and 4.5e-5, a ratio of 0.0011).
TEST(SolveViscosityAndPressure, FreeCubeInClosedBox_ShareLeftAfterAStepFallsAsOneOverViscosity) {
  const double share_at_thousand = SolveCubeShareLeftAfterAStep(1e3);
  const double share_at_million = SolveCubeShareLeftAfterAStep(1e6);
  std::cout << "share of the cube's velocity left after a step: " << share_at_thousand << " at 1e3 Pa s, "
            << share_at_million << " at 1e6 Pa s, ratio " << share_at_million / share_at_thousand << "\n";
  EXPECT_GT(share_at_thousand, 0.0);
  EXPECT_GT(share_at_million, 0.0);
  EXPECT_LE(share_at_million, 2.0 * 1e-3 * share_at_thousand);
}

constexpr double kNearFaceVelocityBefore = -0.05;  // m/s, along z: every near face's velocity before pressure.

// The mean share of the near faces' velocity left after one step from kNearFaceVelocityBefore, in the springy layer of
// cells of 0.05 m (128 cells) with a liquid of `viscosity` (Pa s), no gravity and no spring. Each top face of the layer
// moves down with its blocking face, and the geometry carries that motion's flow: the piece's solid_volume_rate and the
// blocking face's coverage are blocked_area x w_before. NaN with a failed check when the scene or the solve fails.
double SolveNearFaceShareLeftAfterAStep(double viscosity) {
  std::unique_ptr<CoupledRun> run =
      BuildCoupledRun(testing::SpringyLayerSettings{.viscosity = viscosity, .gravity = 0.0});
  if (run == nullptr) {
    return std::nan("");
  }
  testing::ApplyLiquidViscosity(*run->fixture, viscosity);
  testing::ViscousScene& scene = *run->fixture->scene;
  scene.material_face_spring_stiffness = 0.0;
  pressure::FacePieceGeometry* pieces =
      pressure::ToPressureArrays(*scene.pressure_scene->held.buffers).face_piece_geometry.data();
  for (ViscousMaterialFace& near_face : scene.material_faces) {
    pressure::BlockingMaterialFace& blocking_face = scene.blocking_faces[near_face.blocking_face_index];
    blocking_face.velocity_before_pressure = kNearFaceVelocityBefore;
    blocking_face.coverage_volume_rate = blocking_face.blocked_area * kNearFaceVelocityBefore;
    pieces[blocking_face.face_piece_index.value].solid_volume_rate = blocking_face.coverage_volume_rate;
    near_face.velocity_before_pressure = blocking_face.velocity_before_pressure;
    near_face.coverage_volume_rate = blocking_face.coverage_volume_rate;
  }
  const std::expected<std::vector<ViscosityResult>, ViscosityFailure> results =
      testing::RunViscousSceneSteps(*run->fixture, *run->solved, 1, ViscositySettings{});
  if (!results.has_value()) {
    ADD_FAILURE() << "the step failed, error " << static_cast<int>(results.error().error);
    return std::nan("");
  }
  std::cout << "layer without gravity, " << viscosity << " Pa s: " << results->front().pressure_iteration_count
            << " outer iterations, " << results->front().velocity_solve_count << " inner solves, "
            << results->front().velocity_iteration_count << " inner iterations\n";
  const std::span<const double> velocity_after = run->solved->extra.material_face_velocity_after_solve;
  double velocity_sum = 0.0;
  for (const double velocity : velocity_after) {
    velocity_sum += velocity;
  }
  return velocity_sum / static_cast<double>(velocity_after.size()) / kNearFaceVelocityBefore;
}

// The layer's top faces move down into a box of liquid whose sides and floor stick, with no gravity: the liquid that
// follows them shears along the four sides, so the drag on the faces grows with the viscosity and the share of their
// velocity left after a step falls as 1 / viscosity, as for the free cube. A stretch point that read the blocked part
// of a near face at w_before, in rate_from_solids, would pin the liquid above it to that velocity (measured with that
// reading: 0.248 at 1e3 Pa s and 0.273 at 1e6 Pa s, a ratio of 1.10; with the part read on w: 0.0120 and 1.58e-5, a
// ratio of 0.0013).
TEST(SolveViscosityAndPressure, LayerTopFacesWithoutGravity_ShareLeftAfterAStepFallsAsOneOverViscosity) {
  const double share_at_thousand = SolveNearFaceShareLeftAfterAStep(1e3);
  const double share_at_million = SolveNearFaceShareLeftAfterAStep(1e6);
  std::cout << "share of the near faces' velocity left after a step: " << share_at_thousand << " at 1e3 Pa s, "
            << share_at_million << " at 1e6 Pa s, ratio " << share_at_million / share_at_thousand << "\n";
  EXPECT_GT(share_at_thousand, 0.0);
  EXPECT_GT(share_at_million, 0.0);
  EXPECT_LE(share_at_million, 2.0 * 1e-3 * share_at_thousand);
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::viscosity
