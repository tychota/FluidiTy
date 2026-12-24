// Functional test of the values that the viscous traction tests of `main` expect: the planar extension of two liquids
// (ExpectPlanarExtensionTraction) and the Couette flow of two liquids between a moving plate and a base
// (ExpectMovingWallCouetteTraction), asserted on the same-size scenes of the rebuild, in Z up, by position.
//
// Supporting evidence only (design 06 section 7, "Comparison with `main`"): `main` is not built, its values are
// written in viscosity/testing/viscosity_main_comparison_cases.h, each with the file and the expression it came from.
// The method is the same apart from the solid rule; the cases of `main` that change the size of the cells have no
// counterpart there and are not read. The limits are those of `main`.
//
// Every case prints its outer and inner iteration counts and its seconds.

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
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/buffer.h"
#include "fluidity/base/memory_count.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/transfer/cells_from_particles.h"
#include "fluidity/transfer/transfer_arrays.h"
#include "fluidity/transfer/transfer_error.h"
#include "fluidity/viscosity/deformation_rate.h"
#include "fluidity/viscosity/rate_points.h"
#include "fluidity/viscosity/solve_viscosity_and_pressure.h"
#include "fluidity/viscosity/testing/rate_point_fixture.h"
#include "fluidity/viscosity/testing/viscosity_main_comparison_cases.h"
#include "fluidity/viscosity/testing/viscosity_scenes.h"
#include "fluidity/viscosity/viscosity_error.h"

namespace fluidity::viscosity {
namespace {

// NOLINTBEGIN(readability-function-cognitive-complexity): a test expands one branch for each EXPECT_ macro.

namespace main_comparison = testing::main_comparison;
using testing::BuildRatePointFixture;
using testing::HeldSolvedArrays;
using testing::RatePointFixture;
using testing::SceneLayout;

// A scene, its fixture and the arrays of the joint solve. Held by a unique_ptr: the arrays point into it.
struct AnalyticRun {
  std::unique_ptr<RatePointFixture> fixture;
  std::unique_ptr<HeldSolvedArrays> solved;
};

// Gives `fixture` two liquids: ingredient 0 at 1 Pa s in the cells where the scene's viscosity is 1 Pa s, ingredient 1
// at `upper_viscosity` in every other cell with liquid. The fixture holds one ingredient; this replaces its cell
// amounts and its buffers by ones that hold two. False when a piece does not build.
bool ApplyTwoLiquids(RatePointFixture& fixture, double upper_viscosity) {
  constexpr std::uint32_t kIngredientCount = 2;
  const grid::StaggeredGrid& staggered_grid = fixture.staggered_grid();
  const std::uint32_t room = std::max<std::uint32_t>(staggered_grid.counts().cell_blocks, 1);
  const std::size_t cell_places = std::size_t{room} * static_cast<std::size_t>(grid::kCellPlacesPerBlock);
  const std::size_t byte_count = (3 * ComputeRunMemoryPieceBytes(cell_places * sizeof(double)))
      + ComputeRunMemoryPieceBytes(cell_places * kIngredientCount * sizeof(double));
  std::expected<RunMemory, BufferError> block = BuildRunMemory(RunOn::kCpu, byte_count);
  if (!block.has_value()) {
    return false;
  }
  testing::HeldAmounts held;
  held.run_memory = std::make_unique<RunMemory>(std::move(*block));
  std::expected<transfer::CellsFromParticles, transfer::TransferFailure> built =
      transfer::BuildCellsFromParticles(RunOn::kCpu, room, kIngredientCount, *held.run_memory);
  if (!built.has_value()) {
    return false;
  }
  held.amounts = std::move(*built);
  const bool is_bound = grid::ApplyGridVersion(held.amounts.mass, staggered_grid).has_value()
      && grid::ApplyGridVersion(held.amounts.rest_volume, staggered_grid).has_value()
      && grid::ApplyGridVersion(held.amounts.current_volume, staggered_grid).has_value();
  if (!is_bound) {
    return false;
  }
  held.amounts.grid_version = staggered_grid.version();
  held.amounts.step_try = fixture.geometry.step_try;
  for (std::size_t place = 0; place < cell_places; ++place) {
    const double filled_volume = fixture.geometry.cells->data()[place].filled_volume;
    held.amounts.mass.data()[place] = 1000.0 * filled_volume;
    held.amounts.rest_volume.data()[place] = filled_volume;
    held.amounts.current_volume.data()[place] = filled_volume;
    const bool is_upper_liquid = fixture.scene->cell_viscosity[place] != 1.0;
    held.amounts.ingredient_volume.data()[place * kIngredientCount] = is_upper_liquid ? 0.0 : filled_volume;
    held.amounts.ingredient_volume.data()[(place * kIngredientCount) + 1] = is_upper_liquid ? filled_volume : 0.0;
  }
  testing::HeldBufferLimits limits;
  limits.max_solids = static_cast<std::uint32_t>(fixture.scene->solids.size());
  limits.max_ingredients = kIngredientCount;
  std::optional<testing::HeldBuffers> buffers = testing::BuildHeldBuffers(staggered_grid, limits);
  if (!buffers.has_value()) {
    return false;
  }
  fixture.held_amounts = std::move(held);
  fixture.held_buffers = std::move(*buffers);
  fixture.ingredient_viscosity = {1.0, upper_viscosity};
  fixture.amounts_pointer = &fixture.held_amounts.amounts;
  return true;
}

// Builds the run of the scene of `settings` with a liquid of 1 Pa s where the scene says so and of `upper_viscosity`
// elsewhere. Null (with a test failure) when a piece does not build.
template <typename Settings>
std::unique_ptr<AnalyticRun> BuildRunWithTwoLiquids(const Settings& settings, double upper_viscosity) {
  auto run = std::make_unique<AnalyticRun>();
  run->fixture = BuildRatePointFixture(settings);
  if (run->fixture == nullptr || !ApplyTwoLiquids(*run->fixture, upper_viscosity)) {
    ADD_FAILURE() << "the scene did not build";
    return nullptr;
  }
  run->solved = testing::BuildHeldSolvedArrays(run->fixture->staggered_grid());
  if (run->solved == nullptr) {
    ADD_FAILURE() << "the solved arrays did not build";
    return nullptr;
  }
  return run;
}

// The number of face places of the grid of `fixture`.
std::size_t ComputeFacePlaceCount(const RatePointFixture& fixture) {
  return std::size_t{fixture.staggered_grid().counts().cell_blocks} * grid::kFacePlacesPerBlock;
}

// Writes `field(position, axis)` into the velocity before pressure at every face piece of the run's scene.
template <typename Field>
void ApplyVelocityBeforePressure(AnalyticRun& run, Field field) {
  const grid::GridTables tables = run.fixture->staggered_grid().tables(RunOn::kCpu);
  for (std::size_t place = 0; place < ComputeFacePlaceCount(*run.fixture); ++place) {
    if (tables.face_piece_kinds[place] == grid::FacePieceKind::kNotAPiece) {
      continue;
    }
    const grid::FacePlaceIndex face{.value = static_cast<std::uint32_t>(place)};
    run.fixture->velocity_before_pressure().data()[place] =
        field(grid::ComputeFacePosition(tables, face), grid::ToAxis(face));
  }
}

// The rate of a point (1/s): the sum of coefficient x velocity over its face pieces, then rate_from_solids.
double ComputeRateOfPoint(
    const RatePointsSnapshot& snapshot,
    const DeformationRatePoint& point,
    const grid::FaceValues<double>& velocity
) {
  double rate = 0.0;
  for (std::int32_t entry = 0; entry < point.coefficient_count; ++entry) {
    const FaceCoefficient& coefficient =
        snapshot.coefficients[static_cast<std::size_t>(point.first_coefficient) + static_cast<std::size_t>(entry)];
    rate += coefficient.coefficient * velocity.data()[coefficient.face_piece_index.value];
  }
  return rate + point.rate_from_solids;
}

// The viscosity v of a shear point, found from its weight. A shear point has the weight 4 v V (ComputeShearWeight): v
// the volume weighted harmonic mean of the viscosity of the liquid quarters around the edge and V their total volume.
// An edge of the interior has four quarters: V is a cell volume w^3. An edge on a side of the domain, the base or the
// plate has two, and V is w^3 / 2; an edge at a corner has one, w^3 / 4. In a scene of two liquids with the change on
// a cell plane, v is the lower viscosity (1 Pa s), the upper one (`ratio`), or, for an edge on the change, the harmonic
// mean of two quarters of each: 2 ratio / (1 + ratio). So weight / (4 w^3) is v times 1, 1/2 or 1/4, and the nine
// products differ from each other at the ratios 10 and 1000 (at the ratio 1 they are three values and v is 1).
// Returns v, or nothing when `weight` is none of them.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
std::optional<double> FindShearViscosity(double weight, double cell_width, double ratio) {
  const double weight_over_unit = weight / (4.0 * cell_width * cell_width * cell_width);
  for (const double viscosity : {1.0, ratio, 2.0 * ratio / (1.0 + ratio)}) {
    for (const double volume_share : {1.0, 0.5, 0.25}) {
      if (std::abs(weight_over_unit - (viscosity * volume_share)) <= 1e-9 * weight_over_unit) {
        return viscosity;
      }
    }
  }
  return std::nullopt;
}

// Solves one step of the run's scene under `settings`, from the velocity before pressure the run holds, and prints the
// counts under `name` (every scene test prints its outer and inner iteration counts). A null optional, with a test
// failure, when the step fails; else the seconds.
std::optional<double> SolveOneStep(AnalyticRun& run, const ViscositySettings& settings, const std::string& name) {
  const auto start = std::chrono::steady_clock::now();
  const std::expected<std::vector<ViscosityResult>, ViscosityFailure> results =
      testing::RunViscousSceneSteps(*run.fixture, *run.solved, 1, settings, {});
  const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
  if (!results.has_value()) {
    ADD_FAILURE() << name << ": the step failed, error " << static_cast<int>(results.error().error) << " magnitude "
                  << results.error().magnitude << " limit " << results.error().limit;
    return std::nullopt;
  }
  const ViscosityResult& result = results->back();
  std::cout << name << ": " << result.pressure_iteration_count << " outer iterations, " << result.velocity_solve_count
            << " inner solves, " << result.velocity_iteration_count << " inner iterations, " << elapsed.count()
            << " s\n";
  return elapsed.count();
}

// The name of a case in a trace and a printout.
std::string ToCaseName(const std::string& scene_name, int cells_across, double step_duration, double ratio) {
  return scene_name + " n " + std::to_string(cells_across) + " ratio " + std::to_string(static_cast<int>(ratio))
      + " dt " + std::to_string(step_duration);
}

// The x of the edge of an XZ shear point (m): the mean of the x of its X faces, which lie on the planes of the edge. A
// face that is a material unknown has no place and is not read.
double
ComputeEdgeX(const grid::GridTables& tables, const RatePointsSnapshot& snapshot, const DeformationRatePoint& point) {
  double sum_of_x = 0.0;
  int face_count = 0;
  for (std::int32_t entry = 0; entry < point.coefficient_count; ++entry) {
    const FaceCoefficient& coefficient =
        snapshot.coefficients[static_cast<std::size_t>(point.first_coefficient) + static_cast<std::size_t>(entry)];
    if (coefficient.face_piece_index.value >= kFirstMaterialUnknown) {
      continue;
    }
    if (grid::ToAxis(coefficient.face_piece_index) != Axis::kX) {
      continue;
    }
    sum_of_x += grid::ComputeFacePosition(tables, coefficient.face_piece_index).x;
    ++face_count;
  }
  return face_count == 0 ? -1.0 : sum_of_x / static_cast<double>(face_count);
}

// What the extension case measured, in the quantities of `main`.
struct ExtensionMeasurement {
  double normal_rms = 0;  // The larger of the two sides' root mean squares of the normalized normal error.
  double normal_max = 0;  // The largest |normalized normal error|.
  double shear_max = 0;  // The largest |shear stress| / 2 Pa over the points on the planes beside the change.
  double pressure_constant = 0;  // Pa, the mean normal traction that the rebuild's pressure constant adds.
  std::array<std::size_t, 2> normal_count = {0, 0};  // The cells read, by side of the change.
  std::size_t shear_count = 0;
  double seconds = 0;
};

// Runs the extension of `main` at `cells_across` cells across, `step_duration` s and `ratio` for one step from its
// steady field and measures what `main` measures. A null optional, with a test failure, when a piece fails.
std::optional<ExtensionMeasurement> BuildExtensionMeasurement(int cells_across, double step_duration, double ratio) {
  const testing::PlanarExtensionSettings scene_settings = {
      .layout = SceneLayout::kSameSize,
      .n = cells_across,
      .ratio = ratio,
      .dt = step_duration,
  };
  const std::unique_ptr<AnalyticRun> run = BuildRunWithTwoLiquids(scene_settings, ratio);
  if (run == nullptr) {
    return std::nullopt;
  }
  // The field of `main` (cases header: u = (x - 0.5, 0.5 - y, 0)), turned: u = (x - 0.5, 0, 0.5 - z).
  ApplyVelocityBeforePressure(*run, [](Vec3 position, Axis axis) {
    if (axis == Axis::kX) {
      return position.x - main_comparison::kExtensionCentre;
    }
    return axis == Axis::kZ ? main_comparison::kExtensionCentre - position.z : 0.0;
  });
  ViscositySettings settings;
  settings.pressure_acceptance.max_volume_error_rate = 1e-6;
  const std::optional<double> seconds =
      SolveOneStep(*run, settings, ToCaseName("extension", cells_across, step_duration, ratio));
  if (!seconds.has_value()) {
    return std::nullopt;
  }
  const grid::GridTables tables = run->fixture->staggered_grid().tables(RunOn::kCpu);
  const RatePointsSnapshot snapshot = ReadRatePoints(run->fixture->buffers());
  const grid::FaceValues<double>& velocity = *run->solved->arrays.velocity_after_pressure;
  const double cell_width = 1.0 / cells_across;
  ExtensionMeasurement measurement;
  measurement.seconds = *seconds;
  // Step 1: the normal traction 2 mu du/dx - p of the cells whose x index is n / 2 - 1 and n / 2, and the shear stress
  // 2 mu rate of the XZ shear points on the planes one cell width either side of the change.
  std::vector<double> traction_of_cell;
  std::vector<std::size_t> side_of_cell;
  for (const DeformationRatePoint& point : snapshot.points) {
    const double rate = ComputeRateOfPoint(snapshot, point, velocity);
    if (!std::isfinite(rate)) {
      ADD_FAILURE() << "a rate point has the rate " << rate;
      return std::nullopt;
    }
    if (point.kind == RatePointKind::kStretch) {
      const grid::CellPlaceIndex place = grid::FindCellPlace(tables, point.cell);
      const double cell_x = grid::ComputeCellCenter(tables, place).x;
      const bool is_beside_change = std::abs(cell_x - main_comparison::kChangeOfViscosityPosition) < cell_width;
      if (point.first_axis != Axis::kX || !is_beside_change) {
        continue;
      }
      const double viscosity = run->fixture->scene->cell_viscosity[place.value];
      traction_of_cell.push_back((2.0 * viscosity * rate) - run->solved->arrays.pressure->data()[place.value]);
      side_of_cell.push_back(cell_x < main_comparison::kChangeOfViscosityPosition ? 0 : 1);
      continue;
    }
    if (point.first_axis != Axis::kX || point.second_axis != Axis::kZ) {
      continue;
    }
    const double edge_x = ComputeEdgeX(tables, snapshot, point);
    bool is_on_read_plane = false;
    for (const double offset : main_comparison::kExtensionShearEdgeOffsets) {
      const double plane_x = main_comparison::kChangeOfViscosityPosition + (offset * cell_width);
      is_on_read_plane = is_on_read_plane || std::abs(edge_x - plane_x) < 0.25 * cell_width;
    }
    if (!is_on_read_plane) {
      continue;
    }
    const std::optional<double> viscosity = FindShearViscosity(point.point_weight, cell_width, ratio);
    if (!viscosity.has_value()) {
      ADD_FAILURE() << "an XZ shear point has the weight " << point.point_weight << ", none of the expected ones";
      return std::nullopt;
    }
    measurement.shear_max =
        std::max(measurement.shear_max, std::abs(2.0 * *viscosity * rate) / main_comparison::kExtensionTractionScale);
    ++measurement.shear_count;
  }
  // Step 2: remove the constant of the rebuild's pressure (a closed box has none of its own), so the traction has
  // the pressure constant of `main`, where the expected value is kExtensionNormalTraction; then the errors as `main`
  // writes them: (traction - expected) / scale, the root mean square by side, the largest.
  double sum_of_traction = 0.0;
  for (const double traction : traction_of_cell) {
    sum_of_traction += traction;
  }
  if (traction_of_cell.empty()) {
    ADD_FAILURE() << "no cell beside the change";
    return std::nullopt;
  }
  measurement.pressure_constant = sum_of_traction / static_cast<double>(traction_of_cell.size());
  std::array<double, 2> sum_of_squares = {0.0, 0.0};
  for (std::size_t cell = 0; cell < traction_of_cell.size(); ++cell) {
    const double traction_with_main_constant =
        traction_of_cell[cell] - measurement.pressure_constant + main_comparison::kExtensionNormalTraction;
    const double error = (traction_with_main_constant - main_comparison::kExtensionNormalTraction)
        / main_comparison::kExtensionTractionScale;
    sum_of_squares[side_of_cell[cell]] += error * error;
    ++measurement.normal_count[side_of_cell[cell]];
    measurement.normal_max = std::max(measurement.normal_max, std::abs(error));
  }
  for (std::size_t side = 0; side < sum_of_squares.size(); ++side) {
    if (measurement.normal_count[side] == 0) {
      ADD_FAILURE() << "no cell on side " << side << " of the change";
      return std::nullopt;
    }
    measurement.normal_rms = std::max(
        measurement.normal_rms,
        std::sqrt(sum_of_squares[side] / static_cast<double>(measurement.normal_count[side]))
    );
  }
  return measurement;
}

// The planar extension of `main` (ExpectPlanarExtensionTraction) at its twelve cases on the same-size grid: the normal
// traction beside the change is the constant of `main` to 5 % (root mean square, each side) and 10 % (largest) of
// 2 Pa, and the shear traction on the planes one cell either side of the change is 0 to 1 % of 2 Pa, the limits of
// `main`. Main states these limits; none is changed. `main`'s check that the cell constraint error is under 2e-5 has
// no counterpart here: the solve reports a volume error rate as its stop rule, which the test tightens to 1e-6 as
// analytic_scenes.test.cc does for the same scene (the default 2e-5 leaves 0.040 of the 0.05 at n 16, dt 0.0025, ratio
// 10). The pressure constant is the one change from `main`: see kExtensionNormalTraction.
TEST(ViscosityMainComparison, PlanarExtension_TractionMatchesMainAtTwelveCases) {
  double total_seconds = 0.0;
  int case_count = 0;
  for (const int cells_across : main_comparison::kCellsAcross) {
    for (const double step_duration : main_comparison::kStepDurations) {
      for (const double ratio : main_comparison::kViscosityRatios) {
        SCOPED_TRACE(ToCaseName("extension", cells_across, step_duration, ratio));
        const std::optional<ExtensionMeasurement> measurement =
            BuildExtensionMeasurement(cells_across, step_duration, ratio);
        ASSERT_TRUE(measurement.has_value());
        std::cout << "  normal root mean square " << measurement->normal_rms << " (limit "
                  << main_comparison::kExtensionNormalRmsLimit << "), largest " << measurement->normal_max << " (limit "
                  << main_comparison::kExtensionNormalMaxLimit << "), shear largest " << measurement->shear_max
                  << " (limit " << main_comparison::kExtensionShearTractionLimit << "); pressure constant "
                  << measurement->pressure_constant << " Pa (expected 1 + ratio " << 1.0 + ratio << "), cells "
                  << measurement->normal_count[0] << " + " << measurement->normal_count[1] << ", shear points "
                  << measurement->shear_count << "\n";
        const std::size_t cells_per_side = std::size_t{2} * static_cast<std::size_t>(cells_across);
        EXPECT_EQ(measurement->normal_count[0], cells_per_side);
        EXPECT_EQ(measurement->normal_count[1], cells_per_side);
        EXPECT_GT(measurement->shear_count, 0U);
        // The pressure constant removed above is the mean normal traction of the cells read. The box is closed, so the
        // solve gives its pressure the mean 0 Pa; with equal cells the mean of p is 0, and the traction 2 mu du/dx - p
        // is one constant C across the change (no shear), so C is the mean of 2 mu du/dx = 2 mu (du/dx is 1 1/s): the
        // mean of 2 and 2 ratio over the two sides, 1 + ratio Pa. A uniform offset of the traction would pass the
        // errors above, which have the mean removed; this check catches it.
        EXPECT_NEAR(measurement->pressure_constant, 1.0 + ratio, 1e-3 * (1.0 + ratio));
        EXPECT_LE(measurement->normal_rms, main_comparison::kExtensionNormalRmsLimit);
        EXPECT_LE(measurement->normal_max, main_comparison::kExtensionNormalMaxLimit);
        EXPECT_LE(measurement->shear_max, main_comparison::kExtensionShearTractionLimit);
        total_seconds += measurement->seconds;
        ++case_count;
      }
    }
  }
  std::cout << "planar extension against main: " << case_count << " cases, " << total_seconds << " s of solves\n";
  EXPECT_EQ(case_count, 12);
}

// What the Couette case measured, in the quantities of `main`.
struct CouetteMeasurement {
  double normal_max = 0;  // The largest |2 mu dw/dz - p| / 2 Pa over the cells.
  double shear_max = 0;  // The largest |2 mu rate - expected shear| / 2 Pa over the XZ shear points.
  std::size_t normal_count = 0;
  std::size_t shear_count = 0;
  double seconds = 0;
};

// Runs the Couette flow of `main` at `cells_across` cells across, `step_duration` s and `ratio` for one step from its
// steady field and measures what `main` measures. A null optional, with a test failure, when a piece fails.
std::optional<CouetteMeasurement> BuildCouetteMeasurement(int cells_across, double step_duration, double ratio) {
  const std::function<double(double)> profile = [ratio](double height) {
    return main_comparison::ComputeMainCouetteVelocity(height, ratio);
  };
  const testing::ShearChannelSettings scene_settings = {
      .layout = SceneLayout::kSameSize,
      .n = cells_across,
      .ratio = ratio,
      .top_speed = 1.0,
      .dt = step_duration,
      .profile = profile,
      .ends_stick = true,
  };
  const std::unique_ptr<AnalyticRun> run = BuildRunWithTwoLiquids(scene_settings, ratio);
  if (run == nullptr) {
    return std::nullopt;
  }
  ApplyVelocityBeforePressure(*run, [&profile](Vec3 position, Axis axis) {
    return axis == Axis::kX ? profile(position.z) : 0.0;
  });
  const ViscositySettings settings;
  const std::optional<double> seconds =
      SolveOneStep(*run, settings, ToCaseName("couette", cells_across, step_duration, ratio));
  if (!seconds.has_value()) {
    return std::nullopt;
  }
  const grid::GridTables tables = run->fixture->staggered_grid().tables(RunOn::kCpu);
  const RatePointsSnapshot snapshot = ReadRatePoints(run->fixture->buffers());
  const grid::FaceValues<double>& velocity = *run->solved->arrays.velocity_after_pressure;
  const double cell_width = 1.0 / cells_across;
  const double expected_shear = main_comparison::ComputeMainCouetteShear(ratio);
  CouetteMeasurement measurement;
  measurement.seconds = *seconds;
  for (const DeformationRatePoint& point : snapshot.points) {
    const double rate = ComputeRateOfPoint(snapshot, point, velocity);
    if (!std::isfinite(rate)) {
      ADD_FAILURE() << "a rate point has the rate " << rate;
      return std::nullopt;
    }
    if (point.kind == RatePointKind::kStretch) {
      if (point.first_axis != Axis::kZ) {
        continue;
      }
      const grid::CellPlaceIndex place = grid::FindCellPlace(tables, point.cell);
      const double viscosity = run->fixture->scene->cell_viscosity[place.value];
      const double traction_error = ((2.0 * viscosity * rate) - run->solved->arrays.pressure->data()[place.value]
                                     - main_comparison::kCouetteNormalTraction)
          / main_comparison::kCouetteTractionScale;
      measurement.normal_max = std::max(measurement.normal_max, std::abs(traction_error));
      ++measurement.normal_count;
      continue;
    }
    if (point.first_axis != Axis::kX || point.second_axis != Axis::kZ) {
      continue;
    }
    const std::optional<double> viscosity = FindShearViscosity(point.point_weight, cell_width, ratio);
    if (!viscosity.has_value()) {
      ADD_FAILURE() << "an XZ shear point has the weight " << point.point_weight << ", none of the expected ones";
      return std::nullopt;
    }
    measurement.shear_max = std::max(
        measurement.shear_max,
        std::abs((2.0 * *viscosity * rate) - expected_shear) / main_comparison::kCouetteTractionScale
    );
    ++measurement.shear_count;
  }
  return measurement;
}

// The Couette flow of `main` (ExpectMovingWallCouetteTraction) at its twelve cases on the same-size grid: the normal
// traction of every cell is 0 and the shear traction of every XZ shear point is 2 / (1 + 1 / ratio), each within 5 % of
// 2 Pa, the limits of `main`. The scene is analytic_scenes.test.cc's: the liquid sticks at the two x ends (`main` has
// exact inlet and outlet traces, which the scene builders do not offer) and the strip is 2 cells deep (`main`: 1),
// so the counts of the points of `main` (3 n - 1 shear matrix rows, n the cells across) do not carry over and are not
// compared.
TEST(ViscosityMainComparison, MovingWallCouette_TractionMatchesMainAtTwelveCases) {
  double total_seconds = 0.0;
  int case_count = 0;
  for (const int cells_across : main_comparison::kCellsAcross) {
    for (const double step_duration : main_comparison::kStepDurations) {
      for (const double ratio : main_comparison::kViscosityRatios) {
        SCOPED_TRACE(ToCaseName("couette", cells_across, step_duration, ratio));
        const std::optional<CouetteMeasurement> measurement =
            BuildCouetteMeasurement(cells_across, step_duration, ratio);
        ASSERT_TRUE(measurement.has_value());
        std::cout << "  shear " << main_comparison::ComputeMainCouetteShear(ratio) << " Pa at "
                  << measurement->shear_count << " XZ points: largest error / 2 Pa " << measurement->shear_max
                  << " (limit " << main_comparison::kCouetteShearLimit << "), normal at " << measurement->normal_count
                  << " cells: largest " << measurement->normal_max << " (limit " << main_comparison::kCouetteNormalLimit
                  << ")\n";
        EXPECT_EQ(measurement->normal_count, std::size_t{4} * static_cast<std::size_t>(cells_across));
        EXPECT_EQ(measurement->shear_count, std::size_t{6} * static_cast<std::size_t>(cells_across + 1));
        EXPECT_LE(measurement->normal_max, main_comparison::kCouetteNormalLimit);
        EXPECT_LE(measurement->shear_max, main_comparison::kCouetteShearLimit);
        total_seconds += measurement->seconds;
        ++case_count;
      }
    }
  }
  std::cout << "Couette flow against main: " << case_count << " cases, " << total_seconds << " s of solves\n";
  EXPECT_EQ(case_count, 12);
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::viscosity
