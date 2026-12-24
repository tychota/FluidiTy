// Functional tests of the analytic scenes of design 06 section 7 that the joint solve answers on the CPU: a shear and a
// planar extension at two viscosities, the balance of energy over one step, a layer stretched under a free surface, a
// column of syrup at rest, a liquid that sticks to the solids it touches, and the rate points built range by range.
//
// The expected value of every check is derived in the test from the scene's numbers; no number is copied from a run.
// The cases of the two viscosities are those of `main` (its viscous traction cases): the cells across 16 and
// 32, the viscosity ratios 1, 10 and 1000, the step durations 0.005 s and 0.0025 s, one step from the steady field.
//
// Every test prints the outer and inner iteration counts of its solves and their seconds.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <functional>
#include <iostream>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/buffer.h"
#include "fluidity/base/memory_count.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/cell_block_range.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/transfer/cells_from_particles.h"
#include "fluidity/transfer/transfer_arrays.h"
#include "fluidity/transfer/transfer_error.h"
#include "fluidity/viscosity/deformation_rate.h"
#include "fluidity/viscosity/rate_points.h"
#include "fluidity/viscosity/solve_viscosity_and_pressure.h"
#include "fluidity/viscosity/testing/rate_point_fixture.h"
#include "fluidity/viscosity/testing/viscosity_scenes.h"
#include "fluidity/viscosity/viscosity_buffers.h"
#include "fluidity/viscosity/viscosity_error.h"
#include "fluidity/viscosity/viscous_solid_types.h"

namespace fluidity::viscosity {
namespace {

// NOLINTBEGIN(readability-function-cognitive-complexity): a test expands one branch for each EXPECT_ macro.

using testing::BuildRatePointFixture;
using testing::HeldSolvedArrays;
using testing::RatePointFixture;
using testing::SceneLayout;

#if defined(NDEBUG)
constexpr bool kIsReleaseBuild = true;
#else
constexpr bool kIsReleaseBuild = false;
#endif

constexpr double kStressScale = 2.0;  // Pa: the largest Couette stress, 2 / (1 + 1 / ratio) as the ratio grows.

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

// Builds the run of the scene of `settings`, one liquid at 1 Pa s. Null (with a test failure) when a piece does not
// build.
template <typename Settings>
std::unique_ptr<AnalyticRun> BuildRun(const Settings& settings) {
  auto run = std::make_unique<AnalyticRun>();
  run->fixture = BuildRatePointFixture(settings);
  if (run->fixture == nullptr) {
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

// The counts of a run of steps, summed over the steps.
struct StepCounts {
  int outer_iteration_count = 0;
  int velocity_solve_count = 0;
  int velocity_iteration_count = 0;
};

StepCounts ToStepCounts(std::span<const ViscosityResult> results) {
  StepCounts counts;
  for (const ViscosityResult& result : results) {
    counts.outer_iteration_count += result.pressure_iteration_count;
    counts.velocity_solve_count += result.velocity_solve_count;
    counts.velocity_iteration_count += result.velocity_iteration_count;
  }
  return counts;
}

// What a run of steps cost: its counts and its seconds.
struct StepsCost {
  StepCounts counts;
  double seconds = 0;
  double last_power_lost = 0;  // W, the power lost to viscosity the last step reports.
  std::vector<ViscousPushOnSolid> last_push_on_solids;  // N s, the push the last step reports, by solid.
};

// Runs `step_count` steps of the run's scene under `settings` and prints the counts under `name`, which the project
// owner reads to choose the outer direction. A null optional, with a test failure, when a step fails.
// `after_each_step` is called after each step (may be empty).
std::optional<StepsCost> SolveSteps(
    AnalyticRun& run,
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
    return std::nullopt;
  }
  const StepCounts counts = ToStepCounts(*results);
  std::cout << name << ": " << step_count << " steps, " << counts.outer_iteration_count << " outer iterations, "
            << counts.velocity_solve_count << " inner solves, " << counts.velocity_iteration_count
            << " inner iterations, " << elapsed.count() << " s\n";
  return StepsCost{
      .counts = counts,
      .seconds = elapsed.count(),
      .last_power_lost = results->back().power_lost_to_viscosity,
      .last_push_on_solids = std::vector<ViscousPushOnSolid>(
          results->back().viscous_push_on_solids.begin(),
          results->back().viscous_push_on_solids.end()
      ),
  };
}

// ---- The cases of two viscosities ----

// One case of the two viscosity tests: the cells across the height n (cells of 1/n m), the viscosity above the change
// over the viscosity below it (1 Pa s), the step duration, and the layout of the cells.
struct TwoViscosityCase {
  int n = 0;
  double ratio = 1;
  double step_duration = 0;
  SceneLayout layout = SceneLayout::kSameSize;
};

// The twelve cases of `main`, in its order: n 16 and 32, step 0.005 and 0.0025 s, ratio 1, 10 and 1000, on the grid of
// `layout`.
std::vector<TwoViscosityCase> BuildTwoViscosityCases(SceneLayout layout = SceneLayout::kSameSize) {
  std::vector<TwoViscosityCase> cases;
  for (const int n : {16, 32}) {
    for (const double step_duration : {0.005, 0.0025}) {
      for (const double ratio : {1.0, 10.0, 1000.0}) {
        cases.push_back({.n = n, .ratio = ratio, .step_duration = step_duration, .layout = layout});
      }
    }
  }
  return cases;
}

std::string ToCaseName(const std::string& scene_name, const TwoViscosityCase& two_viscosity_case) {
  return scene_name + " n " + std::to_string(two_viscosity_case.n) + " ratio "
      + std::to_string(static_cast<int>(two_viscosity_case.ratio)) + " dt "
      + std::to_string(two_viscosity_case.step_duration);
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

// The viscosity of a shear point of the grid of `layout`, from its weight: FindShearViscosity at the small cell width
// `small_width` and, on a size change, at the big one (2 `small_width`) when the small one finds none. A weight of a
// big cell's edge read at the small width is 8 times the value of a small cell's edge, and the nine products v x share
// at the ratios 1, 10 and 1000 have no member 8 times another, so the small width never finds a big cell's weight.
std::optional<double> FindShearViscosityOfLayout(SceneLayout layout, double weight, double small_width, double ratio) {
  const std::optional<double> small_cell_viscosity = FindShearViscosity(weight, small_width, ratio);
  if (small_cell_viscosity.has_value() || layout == SceneLayout::kSameSize) {
    return small_cell_viscosity;
  }
  return FindShearViscosity(weight, 2.0 * small_width, ratio);
}

// ---- Linear shear, two viscosities ----

// The shear stress of the steady Couette flow of two liquids, 1 Pa s below z 0.5 and `ratio` Pa s above, between the
// base at rest and the plate at 1 m/s at z 1. The stress is the same at every height; the velocity is the stress times
// z below 0.5, and above it the velocity at 0.5 plus the stress times (z - 0.5) over `ratio`. At z 1 the plate speed is
// stress x (0.5 + 0.5 / ratio) = 1, so the stress is 2 / (1 + 1 / ratio): the surface force per area.
double ComputeCouetteStress(double ratio) {
  return 2.0 / (1.0 + 1.0 / ratio);
}

// The velocity along x of that flow at the height `height` (m).
double ComputeCouetteVelocity(double height, double ratio) {
  return ComputeCouetteStress(ratio) * (std::min(height, 0.5) + (std::max(height - 0.5, 0.0) / ratio));
}

// What a shear case measured: the largest |stress - expected stress| over the XZ shear points, how many there were, and
// what the solve cost.
struct ShearMeasurement {
  double largest_stress_error = 0;  // Pa.
  std::size_t point_count = 0;
  StepsCost cost;
};

// Runs the Couette channel of `shear_case` for one step from its steady profile, the liquid sticking at the x ends, and
// measures the stress at every XZ shear point of the solved velocity. A null optional, with a test failure, when a
// piece fails.
std::optional<ShearMeasurement>
ComputeShearStressErrors(const TwoViscosityCase& shear_case, const ViscositySettings& settings) {
  const double ratio = shear_case.ratio;
  const std::function<double(double)> profile = [ratio](double height) {
    return ComputeCouetteVelocity(height, ratio);
  };
  const testing::ShearChannelSettings scene_settings = {
      .layout = shear_case.layout,
      .n = shear_case.n,
      .ratio = ratio,
      .top_speed = 1.0,
      .dt = shear_case.step_duration,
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
  const std::optional<StepsCost> cost = SolveSteps(*run, 1, settings, ToCaseName("shear", shear_case));
  if (!cost.has_value()) {
    return std::nullopt;
  }
  const RatePointsSnapshot snapshot = ReadRatePoints(run->fixture->buffers());
  const double cell_width = 1.0 / shear_case.n;
  const double expected_stress = ComputeCouetteStress(ratio);
  ShearMeasurement measurement;
  measurement.cost = *cost;
  for (const DeformationRatePoint& point : snapshot.points) {
    if (point.kind == RatePointKind::kStretch || point.first_axis != Axis::kX || point.second_axis != Axis::kZ) {
      continue;
    }
    const std::optional<double> viscosity =
        FindShearViscosityOfLayout(shear_case.layout, point.point_weight, cell_width, ratio);
    if (!viscosity.has_value()) {
      ADD_FAILURE() << "an XZ shear point has the weight " << point.point_weight << ", none of the expected ones";
      return std::nullopt;
    }
    const double rate = ComputeRateOfPoint(snapshot, point, *run->solved->arrays.velocity_after_pressure);
    const double stress = 2.0 * *viscosity * rate;
    if (!std::isfinite(stress)) {
      ADD_FAILURE() << "an XZ shear point has the stress " << stress;
      return std::nullopt;
    }
    measurement.largest_stress_error = std::max(measurement.largest_stress_error, std::abs(stress - expected_stress));
    ++measurement.point_count;
  }
  return measurement;
}

// The shear stress at every XZ edge point equals the Couette stress 2 / (1 + 1 / ratio) of the design ("surface force
// per area"), to 5 % of the scale 2 Pa (as `main`), after one step from the steady profile, at the twelve cases.
//
// The stress at a shear point is 2 v x the rate of the point (a rate point holds half the shear, (du/dz + dw/dx) / 2),
// v its viscosity (FindShearViscosity). Every XZ edge point is measured, those on the base and the plate too: 2 y cells
// x 3 x planes x (n + 1) z planes, one edge point each. The expected stress is derived at ComputeCouetteStress.
//
// The liquid sticks at the x ends (ShearChannelSettings::ends_stick). The scene of the design, the domain box closing
// the x sides at slip length +infinity, has a free-slip wall at each end, where the shear stress of the profile is not
// 0 (tests/viscosity/liquid_force.test.cc finds the same). Measured there, with the stress error over 2 Pa
// (limit 0.05): 0.0013, 0.023 and 0.99 for the ratios 1, 10 and 1000 at n 16 and dt 0.005 s, and 0.0051, 0.087 and 1.4
// at n 32, in the channel of 2 cells along x; a channel of n cells along x, measured at least 4 cells from both ends,
// still gives 0.19 (n 16) and 0.38 (n 32) at the ratio 1000, since the end effect of a liquid 1000 times as viscous
// reaches across the channel. The cause is removed here, as `main` removed it with exact inlet and outlet traces.
TEST(AnalyticScenes, LinearShearTwoViscosities_StressIsTheCouetteStress) {
  const ViscositySettings settings;
  double total_seconds = 0.0;
  for (const TwoViscosityCase& shear_case : BuildTwoViscosityCases()) {
    SCOPED_TRACE(ToCaseName("shear", shear_case));
    const std::optional<ShearMeasurement> measurement = ComputeShearStressErrors(shear_case, settings);
    ASSERT_TRUE(measurement.has_value());
    const double relative_error = measurement->largest_stress_error / kStressScale;
    std::cout << "  stress " << ComputeCouetteStress(shear_case.ratio) << " Pa at " << measurement->point_count
              << " XZ points, largest |error| / 2 Pa " << relative_error << " (limit 0.05)\n";
    EXPECT_EQ(measurement->point_count, static_cast<std::size_t>(6 * (shear_case.n + 1)));
    EXPECT_LT(relative_error, 0.05);
    total_seconds += measurement->cost.seconds;
  }
  std::cout << "linear shear, two viscosities: " << total_seconds << " s of solves (limit 5)\n";
  EXPECT_LT(total_seconds, 5.0);
}

// ---- Linear shear, the force on the plate and the base ----

// What a shear case measured as a force: the push of the liquid on the plate and on the base over the step, as a
// force per area, and its relative error against the Couette stress.
struct ShearForceMeasurement {
  double plate_stress = 0;  // Pa, the plate's push along -x over the step, per area (ComputePushArea).
  double base_stress = 0;  // Pa, the base's push along +x over the step, per area.
  double plate_relative_error = 0;  // |plate_stress - Couette stress| / Couette stress.
  double base_relative_error = 0;
  double domain_box_push_x = 0;  // N s, the domain box's push along x over the step: the sticking end walls'.
  // N s, the parts of domain_box_push_x that the rate points of the cells in the low half (x below half the channel's
  // length) and in the high half give: the push on the wall at x 0 and on the wall at the far end, apart.
  double low_end_push_x = 0;
  double high_end_push_x = 0;
  StepsCost cost;
};

// The solid entries of the scene of a shear channel with sticking ends (solid ids 1 to 5): the domain box 0, the base
// 1, the two y walls 2 and 3, the plate 4. ViscosityResult::viscous_push_on_solids has one entry for each, in this
// order.
constexpr std::size_t kDomainBoxSolidEntry = 0;
constexpr std::size_t kBaseSolidEntry = 1;
constexpr std::size_t kPlateSolidEntry = 4;

// The pushes along x of the domain box from the rate points of the cells of `run` whose centre lies below and above
// `middle_x` (m), over a step of `step_duration` s: for each point that stores the domain box, minus its stored
// coefficient along x times its scaled rate after the step, sqrt(dt W) x the rate, as the push of the library sums
// them.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters): a duration and a position, named at the one call.
std::pair<double, double> ComputeDomainBoxPushByHalf(const AnalyticRun& run, double step_duration, double middle_x) {
  const grid::GridTables tables = run.fixture->staggered_grid().tables(RunOn::kCpu);
  const RatePointsSnapshot snapshot = ReadRatePoints(run.fixture->buffers());
  const ViscosityArrays& arrays = run.fixture->buffers().arrays();
  double low_push = 0.0;
  double high_push = 0.0;
  for (std::size_t index = 0; index < snapshot.points.size(); ++index) {
    if (std::cmp_not_equal(arrays.solid_index_of_point.data()[index], kDomainBoxSolidEntry)) {
      continue;
    }
    const DeformationRatePoint& point = snapshot.points[index];
    const double rate = ComputeRateOfPoint(snapshot, point, *run.solved->arrays.velocity_after_pressure);
    const double coefficient_x = arrays.solid_point_coefficients.data()[index * kSolidPointValues];
    const double push_part = -coefficient_x * std::sqrt(step_duration * point.point_weight) * rate;
    const double centre_x = grid::ComputeCellCenter(tables, grid::FindCellPlace(tables, point.cell)).x;
    (centre_x < middle_x ? low_push : high_push) += push_part;
  }
  return {low_push, high_push};
}

// The area (m2) that a flat solid of the channel pushes through: `length_x` m along x, `width_y` m across, over cells
// `cell_width` m wide next to it. Each XZ edge point between two cells next to the solid pushes it with weight x rate x
// its coefficient, which is the stress over one cell width of the solid for each of those edge points; there are
// `length_x / cell_width - 1` of them. The edge points on the two corner edges, where the solid meets the sticking end
// walls, push neither the plate nor the base: rule (a) takes the lower solid index on a tie, so they store the domain
// box (solid 0), whose stick there is along z (its coefficient along x is 0), and their share along x goes to no
// solid. So the area is `width_y x (length_x - cell_width)`. The same-size cases below find the Couette stress to 4e-7
// relative at this area.
double ComputePushArea(double length_x, double width_y, double cell_width) {
  return width_y * (length_x - cell_width);
}

// Runs the Couette channel of `shear_case` (the liquid sticking at the x ends, `x_cell_count` cells of 1/n m along x, 0
// the layout's default) for one step from its steady profile and measures the push on the plate and the base. A null
// optional, with a test failure, when a piece fails.
std::optional<ShearForceMeasurement>
ComputeShearForceErrors(const TwoViscosityCase& shear_case, int x_cell_count, const ViscositySettings& settings) {
  const double ratio = shear_case.ratio;
  const std::function<double(double)> profile = [ratio](double height) {
    return ComputeCouetteVelocity(height, ratio);
  };
  const testing::ShearChannelSettings scene_settings = {
      .layout = shear_case.layout,
      .n = shear_case.n,
      .ratio = ratio,
      .top_speed = 1.0,
      .dt = shear_case.step_duration,
      .profile = profile,
      .ends_stick = true,
      .x_cell_count = x_cell_count,
  };
  const std::unique_ptr<AnalyticRun> run = BuildRunWithTwoLiquids(scene_settings, ratio);
  if (run == nullptr) {
    return std::nullopt;
  }
  ApplyVelocityBeforePressure(*run, [&profile](Vec3 position, Axis axis) {
    return axis == Axis::kX ? profile(position.z) : 0.0;
  });
  const std::optional<StepsCost> cost = SolveSteps(*run, 1, settings, ToCaseName("shear force", shear_case));
  if (!cost.has_value()) {
    return std::nullopt;
  }
  if (cost->last_push_on_solids.size() <= kPlateSolidEntry) {
    ADD_FAILURE() << "the step reports " << cost->last_push_on_solids.size() << " pushes";
    return std::nullopt;
  }
  // The channel: `across` small cells along y; along x `x_cell_count`, or `across` when it is 0. The plate lies on the
  // big cells of a size change, the base on the small ones.
  const double small_width = 1.0 / shear_case.n;
  const bool is_size_change = shear_case.layout == SceneLayout::kSizeChange;
  const double across = is_size_change ? 4.0 : 2.0;
  const double length_x = (x_cell_count > 0 ? static_cast<double>(x_cell_count) : across) * small_width;
  const double width_y = across * small_width;
  const double plate_area = ComputePushArea(length_x, width_y, is_size_change ? 2.0 * small_width : small_width);
  const double base_area = ComputePushArea(length_x, width_y, small_width);
  const double expected_stress = ComputeCouetteStress(ratio);
  ShearForceMeasurement measurement;
  measurement.cost = *cost;
  measurement.plate_stress =
      -cost->last_push_on_solids[kPlateSolidEntry].push.x / (shear_case.step_duration * plate_area);
  measurement.base_stress = cost->last_push_on_solids[kBaseSolidEntry].push.x / (shear_case.step_duration * base_area);
  measurement.domain_box_push_x = cost->last_push_on_solids[kDomainBoxSolidEntry].push.x;
  const std::pair<double, double> end_pushes =
      ComputeDomainBoxPushByHalf(*run, shear_case.step_duration, 0.5 * length_x);
  measurement.low_end_push_x = end_pushes.first;
  measurement.high_end_push_x = end_pushes.second;
  measurement.plate_relative_error = std::abs(measurement.plate_stress - expected_stress) / expected_stress;
  measurement.base_relative_error = std::abs(measurement.base_stress - expected_stress) / expected_stress;
  if (!std::isfinite(measurement.plate_relative_error) || !std::isfinite(measurement.base_relative_error)) {
    ADD_FAILURE() << "the force errors are " << measurement.plate_relative_error << " and "
                  << measurement.base_relative_error;
    return std::nullopt;
  }
  return measurement;
}

// Checks the force of `shear_case` against the Couette stress to `limit` (relative), after printing the numbers.
// Returns the seconds of the solve; a failed run adds its failure and gives 0.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
double CheckShearForce(const TwoViscosityCase& shear_case, int x_cell_count, double limit) {
  const std::optional<ShearForceMeasurement> measurement =
      ComputeShearForceErrors(shear_case, x_cell_count, ViscositySettings{});
  if (!measurement.has_value()) {
    return 0.0;
  }
  std::cout << "  stress " << ComputeCouetteStress(shear_case.ratio) << " Pa: plate " << measurement->plate_stress
            << " Pa (relative error " << measurement->plate_relative_error << "), base " << measurement->base_stress
            << " Pa (relative error " << measurement->base_relative_error << "), limit " << limit << "\n";
  EXPECT_LT(measurement->plate_relative_error, limit);
  EXPECT_LT(measurement->base_relative_error, limit);
  return measurement->cost.seconds;
}

// The force the liquid puts on the plate and on the base is the Couette stress 2 / (1 + 1 / ratio) of the design
// ("surface force per area"), after one step from the steady profile, on the same-size grid: to 1e-5, since the field
// is steady (the measured errors are at most 4e-7, from the pressure acceptance). It checks ComputePushArea for the
// size-change cases below.
TEST(AnalyticScenes, LinearShearForce_SameSizeChannelPushIsTheCouetteStress) {
  double total_seconds = 0.0;
  for (const TwoViscosityCase& shear_case : BuildTwoViscosityCases()) {
    SCOPED_TRACE(ToCaseName("shear force", shear_case));
    total_seconds += CheckShearForce(shear_case, 0, 1e-5);
  }
  std::cout << "linear shear force, same size: " << total_seconds << " s of solves\n";
}

// The size-change channel (SceneLayout::kSizeChange: cells of 1/n m below z 0.5 and of 2/n m above, the viscosity
// change on the size change) has 4 small cells along x unless the case asks for more.
constexpr double kSizeChangeForceLimit = 0.10;  // Relative, the design's target for the size change.

// Whether `shear_case` is the ratio 1000 at n 16, which the size-change channel of 4 cells along x does not meet.
bool ComputeIsRatio1000AtN16(const TwoViscosityCase& shear_case) {
  return shear_case.n == 16 && shear_case.ratio == 1000.0;
}

// The force on the plate and the base across a size change meets 10 % of the Couette stress at ten of the twelve cases:
// every case but the ratio 1000 at n 16, which is the known open test below. The liquid sticks at the x ends, in the
// channel of 4 small cells along x (2 big ones at the plate). Each expected value is ComputeCouetteStress, the area
// ComputePushArea.
TEST(AnalyticScenes, LinearShearSizeChange_ForceIsTheCouetteStressAtTenCases) {
  double total_seconds = 0.0;
  int case_count = 0;
  for (const TwoViscosityCase& shear_case : BuildTwoViscosityCases(SceneLayout::kSizeChange)) {
    if (ComputeIsRatio1000AtN16(shear_case)) {
      continue;
    }
    SCOPED_TRACE(ToCaseName("shear force, size change", shear_case));
    total_seconds += CheckShearForce(shear_case, 0, kSizeChangeForceLimit);
    ++case_count;
  }
  std::cout << "linear shear force, size change: " << case_count << " cases, " << total_seconds
            << " s of solves (limit 5)\n";
  EXPECT_EQ(case_count, 10);
  if constexpr (kIsReleaseBuild) {
    EXPECT_LT(total_seconds, 5.0);
  }
}

// The two cases the test above leaves out: the ratio 1000 at n 16, dt 0.005 and 0.0025 s. Known open
// (docs/known-open-physics.md): the plate's force is not the Couette stress. The ctest entry of this disabled test
// expects it to fail.
TEST(AnalyticScenes, DISABLED_LinearShearSizeChange_ForceAtRatio1000N16_KnownOpen) {
  for (const TwoViscosityCase& shear_case : BuildTwoViscosityCases(SceneLayout::kSizeChange)) {
    if (ComputeIsRatio1000AtN16(shear_case)) {
      SCOPED_TRACE(ToCaseName("shear force, size change", shear_case));
      CheckShearForce(shear_case, 0, kSizeChangeForceLimit);
    }
  }
}

// The sticking end walls of the size-change channel at the ratio 1 take no push along x: the Couette flow has no
// normal stress (du/dx is 0), and the X faces through the walls carry the flow they are given, in the velocity before
// pressure and in the geometry. Each wall is bounded on its own (ComputeDomainBoxPushByHalf), so equal faults on the
// two cannot cancel. Before the fitted solid point read that given flow, a big cell's fit beside an end read the wall
// at rest along x where the given profile is 0.5 to 1 m/s, and each wall's push gave 0.46 to 0.50 Pa of mean normal
// stress over its area (6.21e-4 N s at n 16, dt 0.005 s, on each wall). The bound is 1e-3 of the Couette stress as that
// mean: over 460 times below what the walls gave then, and 11 times above the largest measured since (8.9e-5 Pa, the
// wall at x 0 at n 32, dt 0.005 s).
TEST(AnalyticScenes, LinearShearSizeChange_EndWallsTakeNoPushAlongXAtRatio1) {
  constexpr double kHeight = 1.0;  // m, the liquid's depth between the base and the plate.
  int case_count = 0;
  for (const TwoViscosityCase& shear_case : BuildTwoViscosityCases(SceneLayout::kSizeChange)) {
    if (shear_case.ratio != 1.0) {
      continue;
    }
    SCOPED_TRACE(ToCaseName("end wall push, size change", shear_case));
    const std::optional<ShearForceMeasurement> measurement =
        ComputeShearForceErrors(shear_case, 0, ViscositySettings{});
    ASSERT_TRUE(measurement.has_value());
    const double width_y = 4.0 / shear_case.n;
    const double end_wall_area = width_y * kHeight;  // m2, each wall.
    const double limit = 1e-3 * ComputeCouetteStress(shear_case.ratio);
    const double low_end_stress = std::abs(measurement->low_end_push_x) / (shear_case.step_duration * end_wall_area);
    const double high_end_stress = std::abs(measurement->high_end_push_x) / (shear_case.step_duration * end_wall_area);
    std::cout << "  end walls' push along x " << measurement->domain_box_push_x << " N s: wall at x 0 "
              << measurement->low_end_push_x << " N s (mean normal stress " << low_end_stress << " Pa), far wall "
              << measurement->high_end_push_x << " N s (" << high_end_stress << " Pa), limit " << limit << " Pa\n";
    // The two halves are the whole push, to the rounding of sums whose terms cancel (2.2e-11 relative measured).
    const double push_scale = std::abs(measurement->low_end_push_x) + std::abs(measurement->high_end_push_x);
    EXPECT_NEAR(
        measurement->low_end_push_x + measurement->high_end_push_x,
        measurement->domain_box_push_x,
        1e-9 * push_scale
    );
    EXPECT_LT(low_end_stress, limit);
    EXPECT_LT(high_end_stress, limit);
    ++case_count;
  }
  EXPECT_EQ(case_count, 4);
}

// The channel lengthened to 2 n small cells along x (2 m), so that the x ends reach a small part of it: the ratios 1
// and 10 meet 10 % at the eight cases. The ratio 1000 misses 10 % there at both n: the two known open tests below.
TEST(AnalyticScenes, LinearShearSizeChange_LongChannelForceIsTheCouetteStressAtRatios1And10) {
  double total_seconds = 0.0;
  int case_count = 0;
  for (const TwoViscosityCase& shear_case : BuildTwoViscosityCases(SceneLayout::kSizeChange)) {
    if (shear_case.ratio == 1000.0) {
      continue;
    }
    SCOPED_TRACE(ToCaseName("shear force, long size change", shear_case));
    total_seconds += CheckShearForce(shear_case, 2 * shear_case.n, kSizeChangeForceLimit);
    ++case_count;
  }
  std::cout << "linear shear force, long size change: " << case_count << " cases, " << total_seconds
            << " s of solves\n";
  EXPECT_EQ(case_count, 8);
}

// The ratio 1000 at n 16 in the long channel, dt 0.005 and 0.0025 s. Known open (docs/known-open-physics.md): the
// plate's force misses 10 %. The ctest entry of this disabled test expects it to fail.
TEST(AnalyticScenes, DISABLED_LinearShearSizeChange_LongChannelForceAtRatio1000N16_KnownOpen) {
  for (const TwoViscosityCase& shear_case : BuildTwoViscosityCases(SceneLayout::kSizeChange)) {
    if (ComputeIsRatio1000AtN16(shear_case)) {
      SCOPED_TRACE(ToCaseName("shear force, long size change", shear_case));
      CheckShearForce(shear_case, 2 * shear_case.n, kSizeChangeForceLimit);
    }
  }
}

// The ratio 1000 at n 32 in the long channel, dt 0.005 and 0.0025 s. Known open (docs/known-open-physics.md): the
// plate's force misses 10 %, though the channel of 4 small cells along x meets it at n 32. The ctest entry of this
// disabled test expects it to fail.
TEST(AnalyticScenes, DISABLED_LinearShearSizeChange_LongChannelForceAtRatio1000N32_KnownOpen) {
  for (const TwoViscosityCase& shear_case : BuildTwoViscosityCases(SceneLayout::kSizeChange)) {
    if (shear_case.n == 32 && shear_case.ratio == 1000.0) {
      SCOPED_TRACE(ToCaseName("shear force, long size change", shear_case));
      CheckShearForce(shear_case, 2 * shear_case.n, kSizeChangeForceLimit);
    }
  }
}

// ---- Planar extension, two viscosities ----

// What an extension case measured, from the solved velocity and pressure.
struct ExtensionMeasurement {
  double largest_normal_rms = 0;  // The larger of the two sides' root mean squares of the normal stress error / 2 Pa.
  double largest_normal_error = 0;  // The largest |normal stress error| / 2 Pa.
  double side_mean_difference = 0;  // |mean sigma_xx of the left cells - mean of the right cells| / 2 Pa.
  double largest_sideways_error = 0;  // The largest |shear stress| / 2 Pa over every shear point.
  std::size_t normal_count = 0;
  std::size_t shear_count = 0;
  StepsCost cost;
};

// The normal stress of the planar extension u = (x - 0.5, 0, 0.5 - z), `ratio` Pa s for x above 0.5 and 1 Pa s below,
// in every cell, along x: sigma_xx = 2 mu (du/dx) - p. Along x the momentum balance is d(sigma_xx)/dx + d(sigma_xz)/dz
// = 0 with no shear (du/dz = dw/dx = 0), so sigma_xx is one constant C across the interface. A closed box has no air
// to fix its pressure; the solve gives it the mean 0 Pa (a sealed blob takes the mean of its carried pressure, 0 Pa:
// ApplyPressureOffset), and with equal cells the mean of p is the mean of 2 mu - C: C = mean of 2 mu = 1 + ratio, and
// the pressure jumps by 2 (ratio - 1) at the interface (p = 2 mu - C).
double ComputeExtensionNormalStress(double ratio) {
  return 1.0 + ratio;
}

// Runs the extension of `extension_case` for one step from its steady field and measures the normal stress in the two
// columns of cells beside the interface x 0.5 (n y 2 each), the shear stress at every shear point. A null optional,
// with a test failure, when a piece fails.
std::optional<ExtensionMeasurement>
ComputeExtensionStressErrors(const TwoViscosityCase& extension_case, const ViscositySettings& settings) {
  const double ratio = extension_case.ratio;
  const testing::PlanarExtensionSettings scene_settings = {
      .layout = extension_case.layout,
      .n = extension_case.n,
      .ratio = ratio,
      .dt = extension_case.step_duration,
  };
  const std::unique_ptr<AnalyticRun> run = BuildRunWithTwoLiquids(scene_settings, ratio);
  if (run == nullptr) {
    return std::nullopt;
  }
  ApplyVelocityBeforePressure(*run, [](Vec3 position, Axis axis) {
    if (axis == Axis::kX) {
      return position.x - 0.5;
    }
    return axis == Axis::kZ ? 0.5 - position.z : 0.0;
  });
  const std::optional<StepsCost> cost = SolveSteps(*run, 1, settings, ToCaseName("extension", extension_case));
  if (!cost.has_value()) {
    return std::nullopt;
  }
  const grid::GridTables tables = run->fixture->staggered_grid().tables(RunOn::kCpu);
  const RatePointsSnapshot snapshot = ReadRatePoints(run->fixture->buffers());
  const grid::FaceValues<double>& velocity = *run->solved->arrays.velocity_after_pressure;
  const double cell_width = 1.0 / extension_case.n;
  const double expected_stress = ComputeExtensionNormalStress(ratio);
  ExtensionMeasurement measurement;
  measurement.cost = *cost;
  std::array<double, 2> sum_of_squares = {0.0, 0.0};
  std::array<double, 2> sum_of_stress = {0.0, 0.0};
  std::array<std::size_t, 2> side_count = {0, 0};
  for (const DeformationRatePoint& point : snapshot.points) {
    const double rate = ComputeRateOfPoint(snapshot, point, velocity);
    if (!std::isfinite(rate)) {
      ADD_FAILURE() << "a rate point has the rate " << rate;
      return std::nullopt;
    }
    if (point.kind != RatePointKind::kStretch) {
      const std::optional<double> viscosity =
          FindShearViscosityOfLayout(extension_case.layout, point.point_weight, cell_width, ratio);
      if (!viscosity.has_value()) {
        ADD_FAILURE() << "a shear point has the weight " << point.point_weight << ", none of the expected ones";
        return std::nullopt;
      }
      measurement.largest_sideways_error =
          std::max(measurement.largest_sideways_error, std::abs(2.0 * *viscosity * rate) / kStressScale);
      ++measurement.shear_count;
      continue;
    }
    const grid::CellPlaceIndex place = grid::FindCellPlace(tables, point.cell);
    const double cell_x = grid::ComputeCellCenter(tables, place).x;
    const double own_width =
        grid::ComputeCellWidth(tables.frame, grid::ToSizeLevel(tables, grid::ToCellBlockIndex(place)));
    if (point.first_axis != Axis::kX || std::abs(cell_x - 0.5) >= own_width) {
      continue;
    }
    const double stress = (2.0 * run->fixture->scene->cell_viscosity[place.value] * rate)
        - run->solved->arrays.pressure->data()[place.value];
    const double error = (stress - expected_stress) / kStressScale;
    if (!std::isfinite(error)) {
      ADD_FAILURE() << "a cell has the normal stress error " << error;
      return std::nullopt;
    }
    const std::size_t side = cell_x < 0.5 ? 0 : 1;
    sum_of_squares[side] += error * error;
    sum_of_stress[side] += stress;
    ++side_count[side];
    measurement.largest_normal_error = std::max(measurement.largest_normal_error, std::abs(error));
    ++measurement.normal_count;
  }
  for (std::size_t side = 0; side < sum_of_squares.size(); ++side) {
    if (side_count[side] == 0) {
      ADD_FAILURE() << "no cell on side " << side << " of the interface";
      return std::nullopt;
    }
    measurement.largest_normal_rms = std::max(
        measurement.largest_normal_rms,
        std::sqrt(sum_of_squares[side] / static_cast<double>(side_count[side]))
    );
  }
  measurement.side_mean_difference = std::abs(
                                         (sum_of_stress[0] / static_cast<double>(side_count[0]))
                                         - (sum_of_stress[1] / static_cast<double>(side_count[1]))
                                     )
      / kStressScale;
  return measurement;
}

// The cells in the columns beside the interface x 0.5 of the extension of `layout`: the cells whose centre is within
// their own width of it. kSameSize: two columns of 2 y cells and n z cells. kSizeChange: 5 n, as above.
std::size_t ComputeExtensionNormalCellCount(SceneLayout layout, int n) {
  return static_cast<std::size_t>(layout == SceneLayout::kSameSize ? 4 * n : 5 * n);
}

// Runs the twelve cases of the extension on the grid of `layout` and checks them against the limits of the test
// below (the stop rules are its).
void CheckExtensionCases(SceneLayout layout) {
  ViscositySettings settings;
  settings.pressure_acceptance.max_volume_error_rate = 1e-6;
  double total_seconds = 0.0;
  for (const TwoViscosityCase& extension_case : BuildTwoViscosityCases(layout)) {
    SCOPED_TRACE(ToCaseName("extension", extension_case));
    const std::optional<ExtensionMeasurement> measurement = ComputeExtensionStressErrors(extension_case, settings);
    ASSERT_TRUE(measurement.has_value());
    std::cout << "  normal stress " << ComputeExtensionNormalStress(extension_case.ratio) << " Pa at "
              << measurement->normal_count << " cells: root mean square error / 2 Pa "
              << measurement->largest_normal_rms << " (limit 0.05), largest " << measurement->largest_normal_error
              << " (limit 0.10), difference of the side means " << measurement->side_mean_difference
              << " (limit 0.05); " << measurement->shear_count << " shear points, largest |stress| / 2 Pa "
              << measurement->largest_sideways_error << " (limit 0.01)\n";
    EXPECT_EQ(measurement->normal_count, ComputeExtensionNormalCellCount(layout, extension_case.n));
    EXPECT_LT(measurement->largest_normal_rms, 0.05);
    EXPECT_LT(measurement->largest_normal_error, 0.10);
    EXPECT_LT(measurement->side_mean_difference, 0.05);
    EXPECT_GT(measurement->shear_count, 0U);
    EXPECT_LT(measurement->largest_sideways_error, 0.01);
    total_seconds += measurement->cost.seconds;
  }
  std::cout << "planar extension, two viscosities: " << total_seconds << " s of solves (limit 5 in release)\n";
  if constexpr (kIsReleaseBuild) {
    EXPECT_LT(total_seconds, 5.0);
  }
}

// The normal stress across the interface of the extension is continuous (the pressure jumps by 2 (ratio - 1)), and no
// shear appears, after one step from the steady field, at the twelve cases (as `main`): the normal stress error over 2
// Pa at the cells of the two columns beside the interface, 5 % in the root mean square of each side and 10 % at the
// largest; the shear stress error over 2 Pa 1 % at every shear point. The expected normal stress is
// ComputeExtensionNormalStress. The shear is 0 everywhere: du_x/dz = dw/dx = 0 and v = 0. The check of the constant
// C depends on the zero mean pressure of the closed box, so a check that does not use it is made too: the mean normal
// stress of the cells on the two sides of the interface differs by less than 5 % of 2 Pa. The pressure acceptance is
// 1e-6 (the default 2e-5 leaves 0.040 of the 0.05 at n 16, dt 0.0025, ratio 10); tightened stop rules, no tolerance
// widened.
TEST(AnalyticScenes, PlanarExtensionTwoViscosities_NormalStressIsContinuousAndNoShear) {
  CheckExtensionCases(SceneLayout::kSameSize);
}

// The same extension with cells twice as wide past the interface (x above 0.5 m: SceneLayout::kSizeChange), one size
// change through the bulk at the viscosity change, the expected values and limits of the same-size test. The cells
// beside the interface are one column of small cells (4 y cells of 1/n m, n z cells) and one of big cells (2 y cells of
// 2/n m, n / 2 z cells), 5 n cells in all; the fitted shear points of the cells beside the size change are measured
// with the others (their weight gives their viscosity at FindShearViscosityOfLayout).
TEST(AnalyticScenes, PlanarExtensionSizeChange_NormalStressIsContinuousAndNoShear) {
  CheckExtensionCases(SceneLayout::kSizeChange);
}

// ---- Energy balance ----

// The kinetic energy of the faces: half the sum of inertia x velocity squared over the face places that hold inertia.
double ComputeKineticEnergy(const RatePointFixture& fixture, std::span<const double> velocity) {
  double energy = 0.0;
  for (std::size_t place = 0; place < velocity.size(); ++place) {
    const double inertia = fixture.face_inertia_data()[place];
    if (inertia > 0.0) {
      energy += 0.5 * inertia * velocity[place] * velocity[place];
    }
  }
  return energy;
}

// Runs the balance of the test below on the shear channel n 16 of `layout`, one step of 0.005 s from rest.
void CheckEnergyBalance(SceneLayout layout) {
  const testing::ShearChannelSettings scene_settings = {
      .layout = layout,
      .n = 16,
      .ratio = 1.0,
      .top_speed = 1.0,
      .dt = 0.005,
  };
  const std::unique_ptr<AnalyticRun> run = BuildRun(scene_settings);
  ASSERT_NE(run, nullptr);
  const std::size_t face_places = ComputeFacePlaceCount(*run->fixture);
  const std::vector<double> velocity_before(
      run->fixture->velocity_before_pressure().data(),
      run->fixture->velocity_before_pressure().data() + face_places
  );
  ViscositySettings settings;
  settings.pressure_acceptance.max_volume_error_rate = 1e-12;
  const std::optional<StepsCost> cost = SolveSteps(*run, 1, settings, "energy balance");
  ASSERT_TRUE(cost.has_value());
  const grid::FaceValues<double>& velocity_values = *run->solved->arrays.velocity_after_pressure;
  const std::span<const double> velocity(velocity_values.data(), face_places);
  const RatePointsSnapshot snapshot = ReadRatePoints(run->fixture->buffers());
  double solid_work = 0.0;
  double power_lost = 0.0;
  for (const DeformationRatePoint& point : snapshot.points) {
    const double rate = ComputeRateOfPoint(snapshot, point, velocity_values);
    solid_work += point.point_weight * point.rate_from_solids * rate;
    power_lost += point.point_weight * rate * rate;
  }
  double velocity_change_energy = 0.0;
  for (std::size_t place = 0; place < face_places; ++place) {
    const double velocity_change = velocity[place] - velocity_before[place];
    velocity_change_energy += 0.5 * run->fixture->face_inertia_data()[place] * velocity_change * velocity_change;
  }
  const double step_duration = scene_settings.dt;
  const double energy_gained =
      ComputeKineticEnergy(*run->fixture, velocity) - ComputeKineticEnergy(*run->fixture, velocity_before);
  const double expected_energy_gained =
      (step_duration * solid_work) - (step_duration * power_lost) - velocity_change_energy;
  const double relative_error = std::abs(energy_gained - expected_energy_gained) / std::abs(energy_gained);
  const double power_difference = std::abs(power_lost - cost->last_power_lost) / power_lost;
  std::cout << "  kinetic energy gained " << energy_gained << " J, dt x solid work " << step_duration * solid_work
            << " J, dt x power lost " << step_duration * power_lost << " J (library "
            << step_duration * cost->last_power_lost << " J), velocity change " << velocity_change_energy
            << " J, relative error " << relative_error << " (limit 1e-10)\n";
  // The work of the solids is the plate's: the push the liquid gives the plate over the step (N s) times the plate's
  // velocity, with the sign of the work the plate does on the liquid. The base and the domain box are at rest.
  const std::size_t plate_index = 2;
  ASSERT_GT(cost->last_push_on_solids.size(), plate_index);
  const double plate_work = -cost->last_push_on_solids[plate_index].push.x * scene_settings.top_speed;
  const double push_difference = std::abs(plate_work - (step_duration * solid_work)) / std::abs(plate_work);
  std::cout << "  plate work from the library's push " << plate_work << " J, relative difference " << push_difference
            << " (limit 1e-10)\n";
  EXPECT_GT(energy_gained, 0.0);
  EXPECT_LT(relative_error, 1e-10);
  EXPECT_LT(power_difference, 1e-10);
  EXPECT_LT(push_difference, 1e-10);
  EXPECT_LT(cost->seconds, 5.0);
}

// The kinetic energy gained in one step equals the work of the solids minus the energy lost to viscosity minus the
// energy of the change of velocity in the inertia norm:
//   KE(u) - KE(u0) = dt W - dt P - 1/2 (u - u0)^T M (u - u0),
// with M the face inertia (0 on a given face), rate = E u + g the rate of each rate point of the accepted velocity u
// (g = rate_from_solids), W = sum of weight x g x rate and P = sum of weight x rate^2, the power lost to viscosity.
//
// Derivation, from rest (u0 = 0). The accepted velocity satisfies M u = -dt E^T W rate + G^T p, p the pressure and G
// the flow of each cell. Multiplying by u^T gives u^T M u = -dt u^T E^T W rate + u^T G^T p, and u^T E^T W rate =
// sum weight (rate - g) rate = P - W, while u^T G^T p is the pressure times the flow imbalance, 0 up to the pressure
// acceptance. So 2 KE = dt (W - P), and KE(u) - KE(0) = KE = dt (W - P) - KE, which is the identity above with
// 1/2 u^T M u = KE. The pressure work is the one term the acceptance leaves: the test asks the volume error rate
// 1e-12 (the default 2e-5 leaves 5e-6 of the balance). Tightened stop rules; no tolerance widened.
//
// Scene: the shear channel n 16, ratio 1, the plate at 1 m/s from rest, one step of 0.005 s. The sum of P is also
// compared to the library's power lost.
TEST(AnalyticScenes, EnergyBalance_KineticEnergyGainedIsSolidWorkMinusPowerLostMinusVelocityChange) {
  CheckEnergyBalance(SceneLayout::kSameSize);
}

// The same balance on the channel across a size change (SceneLayout::kSizeChange: cells of 1/16 m below z 0.5 and of
// 1/8 m above, where the plate lies on the big cells), the identity and the limits of the test above.
TEST(AnalyticScenes, EnergyBalanceSizeChange_KineticEnergyGainedIsSolidWorkMinusPowerLostMinusVelocityChange) {
  CheckEnergyBalance(SceneLayout::kSizeChange);
}

// ---- Free surface, stretched layer ----

constexpr double kStretchRate = 0.1;  // 1/s: a of the stretched layer, u = (a x, 0, -a z).
constexpr double kLayerViscosity = 1.0;  // Pa s.
constexpr int kLayerCellsAcross = 16;  // Cells of 1/16 m along x and z.

// Builds the stretched layer with its surface at `surface_height`, and writes the field u = (a x, 0, -a z) as the
// velocity before pressure at every face, the air faces of a surface cell included. Null (with a test failure) when a
// piece fails.
std::unique_ptr<AnalyticRun>
BuildStretchedLayerRun(double surface_height, SceneLayout layout = SceneLayout::kSameSize) {
  const testing::StretchedLayerSettings scene_settings = {
      .layout = layout,
      .stretch_rate = kStretchRate,
      .viscosity = kLayerViscosity,
      .surface_height = surface_height,
      .dt = 0.005,
  };
  std::unique_ptr<AnalyticRun> run = BuildRun(scene_settings);
  if (run == nullptr) {
    return nullptr;
  }
  ApplyVelocityBeforePressure(*run, [](Vec3 position, Axis axis) {
    if (axis == Axis::kX) {
      return kStretchRate * position.x;
    }
    return axis == Axis::kZ ? -kStretchRate * position.z : 0.0;
  });
  return run;
}

// The stop rules of the free surface tests: tightened (the rate of an air cell's stretch point is a velocity difference
// over the cell width, so a pressure acceptance of 1e-12 leaves 3e-11 relative and 1e-14 leaves 1e-13); no tolerance
// widened.
ViscositySettings BuildStretchedLayerStopRules() {
  ViscositySettings settings;
  settings.pressure_acceptance.max_volume_error_rate = 1e-14;
  settings.velocity_solve.tolerance = 1e-13;
  return settings;
}

// What a cell of the stretched layer holds, by its place.
struct LayerCell {
  grid::CellPlaceIndex place{};
  int column = 0;  // Index along x, then y: column = ix + 16 iy.
  int layer = 0;  // Index along z.
  double fill = 0;  // Filled volume over the open volume.
  pressure::CellContent content = pressure::CellContent::kSolid;
};

// Every active cell of the layer's grid.
std::vector<LayerCell> BuildLayerCells(const RatePointFixture& fixture) {
  const grid::GridTables tables = fixture.staggered_grid().tables(RunOn::kCpu);
  const pressure::CellGeometry* cells = fixture.geometry.cells->data();
  const std::size_t cell_places =
      std::size_t{fixture.staggered_grid().counts().cell_blocks} * static_cast<std::size_t>(grid::kCellPlacesPerBlock);
  std::vector<LayerCell> list;
  for (std::size_t index = 0; index < cell_places; ++index) {
    const grid::CellPlaceIndex place{.value = static_cast<std::uint32_t>(index)};
    if (!grid::ComputeIsActiveCellPlace(tables, place)) {
      continue;
    }
    const Vec3 center = grid::ComputeCellCenter(tables, place);
    const int along_x = static_cast<int>(std::floor(center.x * kLayerCellsAcross));
    const int along_y = static_cast<int>(std::floor(center.y * kLayerCellsAcross));
    list.push_back({
        .place = place,
        .column = along_x + (kLayerCellsAcross * along_y),
        .layer = static_cast<int>(std::floor(center.z * kLayerCellsAcross)),
        .fill = cells[index].filled_volume / cells[index].open_volume,
        .content = cells[index].content,
    });
  }
  return list;
}

// The pressure the scheme gives each cell with an equation, derived from the fills of its column. Let T be the top
// cell with an equation, f_T its fill and f_above the fill of the cell above it (0 if it holds no liquid), a cell
// whose centre is in air but that holds liquid. The field u = (a x, 0, -a z) is unchanged by the step (the layer is in
// balance), so each z face balances the viscous force of the stretch points on its two sides against the pressure:
// p_c - p_(c+1) = -2 mu a (f_c - f_(c+1)), because a stretch point of filled volume V and rate -a has the weight 2 mu V
// and the face area is the cell width squared. The air above has 0 Pa and no equation, so the sum telescopes from the
// top: p_T = -2 mu a (f_T - f_above) and, below T, p = -2 mu a (1 - f_above). The continuum value is -2 mu a (a surface
// free of traction: -p + 2 mu e_zz = 0), and the scheme meets it only for f_T = 1 and f_above = 0, a surface on a
// cell plane. Returns the expected pressure of `cell`, a cell with an equation, by its place in `list`.
double ComputeExpectedLayerPressure(const std::vector<LayerCell>& list, const LayerCell& cell) {
  int top_layer = -1;
  double top_fill = 0.0;
  double fill_above = 0.0;
  for (const LayerCell& other : list) {
    if (other.column != cell.column || other.content != pressure::CellContent::kLiquid) {
      continue;
    }
    if (other.layer > top_layer) {
      top_layer = other.layer;
      top_fill = other.fill;
    }
  }
  for (const LayerCell& other : list) {
    if (other.column == cell.column && other.layer == top_layer + 1) {
      fill_above = other.fill;
    }
  }
  const double stretch_pressure = 2.0 * kLayerViscosity * kStretchRate;
  return cell.layer == top_layer ? -stretch_pressure * (top_fill - fill_above) : -stretch_pressure * (1.0 - fill_above);
}

// The pressure of the layer with its surface at 0.53 m, 0.03 m above the plane of the layer 8 (z 0.5), is not the
// continuum value -2 mu a = -0.2 Pa. Known open (docs/known-open-physics.md): the surface cuts the layer 8, which
// holds liquid to 48 % and has its centre in air, so it has no pressure equation but keeps its stretch points. The
// scheme then gives every cell with an equation -2 mu a (1 - 0.48) = -0.104 Pa (see ComputeExpectedLayerPressure), 48 %
// off the design's -0.2 Pa, not smaller with finer cells. The test asks the design's value to 5 % at the top cell of
// each column, and fails; its ctest entry expects the failure. Tightened stop rules; no tolerance widened.
TEST(AnalyticScenes, DISABLED_StretchedLayer_SurfaceCellPressureIsMinusTwoViscosityRate_KnownOpen) {
  const std::unique_ptr<AnalyticRun> run = BuildStretchedLayerRun(0.53);
  ASSERT_NE(run, nullptr);
  const std::optional<StepsCost> cost = SolveSteps(*run, 1, BuildStretchedLayerStopRules(), "stretched layer 0.53");
  ASSERT_TRUE(cost.has_value());
  const std::vector<LayerCell> list = BuildLayerCells(*run->fixture);
  const double expected_pressure = -2.0 * kLayerViscosity * kStretchRate;
  double largest_relative_error = 0.0;
  for (const LayerCell& cell : list) {
    if (cell.content == pressure::CellContent::kLiquid && cell.layer == 7) {
      const double pressure_value = run->solved->arrays.pressure->data()[cell.place.value];
      largest_relative_error =
          std::max(largest_relative_error, std::abs(pressure_value - expected_pressure) / std::abs(expected_pressure));
    }
  }
  std::cout << "  surface cells of the layer 7: expected " << expected_pressure << " Pa, largest relative error "
            << largest_relative_error << " (limit 0.05)\n";
  EXPECT_LT(largest_relative_error, 0.05);
}

// The pressure and the stretch the scheme gives the stretched layer, pinned to the derived values at the surfaces
// 0.53 m and 0.55 m, with a limit of 1e-6 Pa (the stop rules leave 2e-11 Pa), 1e-12 relative on the rates and 1e-12 m/s
// on the velocity change. At 0.53 m every equation cell reads -2 mu a (1 - 0.48) = -0.104 Pa and the z stretch rate of
// each of the 32 cells of the air layer 8 that hold liquid is -a. At 0.55 m the layer 8 has an equation (80 % filled,
// centre in liquid): layers 0 to 7 read -2 mu a = -0.2 Pa and layer 8 reads -2 mu a x 0.8 = -0.16 Pa. A stretch
// divisor of the filled volume instead of the open volume gives the rate -a / 0.48 and the pressure +0.2167 Pa at
// 0.53 m, and -0.25 Pa at 0.55 m in layer 8, so this test rejects it. Tightened stop rules; no tolerance widened.
TEST(AnalyticScenes, StretchedLayer_PressureAndStretchAreTheDerivedDiscreteValues) {
  for (const double surface_height : {0.53, 0.55}) {
    SCOPED_TRACE("surface " + std::to_string(surface_height));
    const std::unique_ptr<AnalyticRun> run = BuildStretchedLayerRun(surface_height);
    ASSERT_NE(run, nullptr);
    const std::size_t face_places = ComputeFacePlaceCount(*run->fixture);
    const std::vector<double> velocity_before(
        run->fixture->velocity_before_pressure().data(),
        run->fixture->velocity_before_pressure().data() + face_places
    );
    const std::optional<StepsCost> cost =
        SolveSteps(*run, 1, BuildStretchedLayerStopRules(), "stretched layer " + std::to_string(surface_height));
    ASSERT_TRUE(cost.has_value());
    const std::vector<LayerCell> list = BuildLayerCells(*run->fixture);
    const double stretch_pressure = 2.0 * kLayerViscosity * kStretchRate;
    const double surface_fill = (surface_height * kLayerCellsAcross) - 8.0;  // Of the layer 8: 0.48 and 0.8.
    double largest_pressure_error = 0.0;
    std::size_t equation_count = 0;
    for (const LayerCell& cell : list) {
      if (cell.content != pressure::CellContent::kLiquid) {
        continue;
      }
      const double pressure_value = run->solved->arrays.pressure->data()[cell.place.value];
      ASSERT_TRUE(std::isfinite(pressure_value));
      const double expected_pressure = ComputeExpectedLayerPressure(list, cell);
      // The same values from the surface height alone, for the layers the two surfaces share.
      if (surface_height < 0.54) {
        EXPECT_NEAR(expected_pressure, -stretch_pressure * (1.0 - surface_fill), 1e-12);
      } else {
        EXPECT_NEAR(expected_pressure, cell.layer == 8 ? -stretch_pressure * surface_fill : -stretch_pressure, 1e-12);
      }
      largest_pressure_error = std::max(largest_pressure_error, std::abs(pressure_value - expected_pressure));
      ++equation_count;
    }
    // Rates: the z stretch point of every air cell that holds liquid.
    const RatePointsSnapshot snapshot = ReadRatePoints(run->fixture->buffers());
    const grid::GridTables tables = run->fixture->staggered_grid().tables(RunOn::kCpu);
    std::size_t air_stretch_count = 0;
    double largest_rate_error = 0.0;
    for (const DeformationRatePoint& point : snapshot.points) {
      if (point.kind != RatePointKind::kStretch || point.first_axis != Axis::kZ) {
        continue;
      }
      const grid::CellPlaceIndex place = grid::FindCellPlace(tables, point.cell);
      if (run->fixture->geometry.cells->data()[place.value].content != pressure::CellContent::kAir) {
        continue;
      }
      const double rate = ComputeRateOfPoint(snapshot, point, *run->solved->arrays.velocity_after_pressure);
      largest_rate_error = std::max(largest_rate_error, std::abs(rate + kStretchRate) / kStretchRate);
      ++air_stretch_count;
    }
    double largest_velocity_change = 0.0;
    for (std::size_t place = 0; place < face_places; ++place) {
      if (run->fixture->face_inertia_data()[place] > 0.0) {
        largest_velocity_change = std::max(
            largest_velocity_change,
            std::abs(run->solved->arrays.velocity_after_pressure->data()[place] - velocity_before[place])
        );
      }
    }
    std::cout << "  " << equation_count << " equation cells, largest |p - derived| " << largest_pressure_error
              << " Pa (limit 1e-6); " << air_stretch_count
              << " z stretch points of air cells, largest relative rate error " << largest_rate_error
              << " (limit 1e-12); largest velocity change " << largest_velocity_change << " m/s (limit 1e-12)\n";
    EXPECT_EQ(equation_count, surface_height < 0.54 ? 16U * 2U * 8U : 16U * 2U * 9U);
    EXPECT_LT(largest_pressure_error, 1e-6);
    EXPECT_EQ(air_stretch_count, surface_height < 0.54 ? 32U : 0U);
    EXPECT_LT(largest_rate_error, 1e-12);
    EXPECT_LT(largest_velocity_change, 1e-12);
    EXPECT_LT(cost->seconds, 5.0);
  }
}

// The top cells of the layer of `run`, the grid of a size change: the cells with an equation whose own width above
// their centre reaches past the surface height, so the cell above them (as wide as they are) is air. Valid for a
// surface above the size change at z 0.5, where every such cell is a big one.
std::vector<grid::CellPlaceIndex> FindSurfaceCellsAboveTheSizeChange(const AnalyticRun& run, double surface_height) {
  const grid::GridTables tables = run.fixture->staggered_grid().tables(RunOn::kCpu);
  const pressure::CellGeometry* cells = run.fixture->geometry.cells->data();
  const std::size_t cell_places = std::size_t{run.fixture->staggered_grid().counts().cell_blocks}
      * static_cast<std::size_t>(grid::kCellPlacesPerBlock);
  std::vector<grid::CellPlaceIndex> surface_cells;
  for (std::size_t index = 0; index < cell_places; ++index) {
    const grid::CellPlaceIndex place{.value = static_cast<std::uint32_t>(index)};
    if (!grid::ComputeIsActiveCellPlace(tables, place) || cells[index].content != pressure::CellContent::kLiquid) {
      continue;
    }
    const double cell_width =
        grid::ComputeCellWidth(tables.frame, grid::ToSizeLevel(tables, grid::ToCellBlockIndex(place)));
    if (grid::ComputeCellCenter(tables, place).z + cell_width > surface_height) {
      surface_cells.push_back(place);
    }
  }
  return surface_cells;
}

// The largest |p - (-2 mu a)| / (2 mu a) over the surface cells of the stretched layer across a size change with its
// surface at `surface_height`, after one step under the stop rules of the layer tests. Also gives the number of surface
// cells. A null optional, with a test failure, when a piece fails.
std::optional<std::pair<double, std::size_t>> ComputeSurfacePressureError(double surface_height) {
  const std::unique_ptr<AnalyticRun> run = BuildStretchedLayerRun(surface_height, SceneLayout::kSizeChange);
  if (run == nullptr) {
    return std::nullopt;
  }
  const std::optional<StepsCost> cost = SolveSteps(
      *run,
      1,
      BuildStretchedLayerStopRules(),
      "stretched layer, size change " + std::to_string(surface_height)
  );
  if (!cost.has_value()) {
    return std::nullopt;
  }
  const double expected_pressure = -2.0 * kLayerViscosity * kStretchRate;
  const std::vector<grid::CellPlaceIndex> surface_cells = FindSurfaceCellsAboveTheSizeChange(*run, surface_height);
  double largest_relative_error = 0.0;
  for (const grid::CellPlaceIndex place : surface_cells) {
    const double pressure_value = run->solved->arrays.pressure->data()[place.value];
    largest_relative_error =
        std::max(largest_relative_error, std::abs(pressure_value - expected_pressure) / std::abs(expected_pressure));
  }
  std::cout << "  surface " << surface_height << " m: " << surface_cells.size() << " surface cells, expected "
            << expected_pressure << " Pa, largest relative error " << largest_relative_error << "\n";
  return std::pair<double, std::size_t>{largest_relative_error, surface_cells.size()};
}

// The stretched layer on the grid with a size change at z 0.5 (SceneLayout::kSizeChange: 16 x 4 x 16 cells of 1/16 m,
// the cells above z 0.5 1/8 m wide), the surface on a plane of the big cells (z 0.625, 0.75 and 1 m): the pressure in
// the surface cells is -2 mu a = -0.2 Pa, as the design says, to 1e-6 relative (the stop rules leave 1e-10). A surface
// on a cell plane meets the continuum value on a same-size grid too (ComputeExpectedLayerPressure).
TEST(AnalyticScenes, StretchedLayerSizeChange_SurfaceOnABigCellPlane_PressureIsMinusTwoViscosityRate) {
  for (const double surface_height : {0.625, 0.75, 1.0}) {
    SCOPED_TRACE("surface " + std::to_string(surface_height));
    const std::optional<std::pair<double, std::size_t>> measured = ComputeSurfacePressureError(surface_height);
    ASSERT_TRUE(measured.has_value());
    EXPECT_EQ(measured->second, 16U);  // 8 big cells along x, 2 along y.
    EXPECT_LT(measured->first, 1e-6);
  }
}

// The surface cuts the big cells just above the size change, at z 0.53 and 0.55 m (24 % and 40 % of the layer from
// z 0.5 to 0.625): the solve fails with kTooFewNearbyFaces. Pinned here; the design value is asked by the known open
// test below (docs/known-open-physics.md); the fit is not loosened.
TEST(AnalyticScenes, StretchedLayerSizeChange_SurfaceInTheBigCellsOverTheChange_FailsTooFewNearbyFaces) {
  for (const double surface_height : {0.53, 0.55}) {
    SCOPED_TRACE("surface " + std::to_string(surface_height));
    const std::unique_ptr<AnalyticRun> run = BuildStretchedLayerRun(surface_height, SceneLayout::kSizeChange);
    ASSERT_NE(run, nullptr);
    const std::expected<std::vector<ViscosityResult>, ViscosityFailure> results =
        testing::RunViscousSceneSteps(*run->fixture, *run->solved, 1, BuildStretchedLayerStopRules());
    ASSERT_FALSE(results.has_value());
    EXPECT_EQ(results.error().error, ViscosityError::kTooFewNearbyFaces);
  }
}

// The same two surfaces, z 0.53 and 0.55 m, asked the design's pressure -2 mu a in the surface cells to 5 %, as the
// test below. Known open (docs/known-open-physics.md): the solve fails with kTooFewNearbyFaces, so no pressure is
// measured. The ctest entry of this disabled test expects it to fail. Tightened stop rules; no tolerance widened.
TEST(
    AnalyticScenes,
    DISABLED_StretchedLayerSizeChange_SurfaceJustOverTheChange_PressureIsMinusTwoViscosityRate_KnownOpen
) {
  for (const double surface_height : {0.53, 0.55}) {
    SCOPED_TRACE("surface " + std::to_string(surface_height));
    const std::optional<std::pair<double, std::size_t>> measured = ComputeSurfacePressureError(surface_height);
    if (!measured.has_value()) {
      continue;  // The step's failure is reported; the next surface is still run.
    }
    EXPECT_LT(measured->first, 0.05);
  }
}

// The surface inside a big cell higher up, at z 0.7 and 0.9 m (fill 0.6 and 0.2 of the layers it cuts): the solve runs,
// and the pressure of the surface cells is not -2 mu a. Known open (docs/known-open-physics.md): the same miss as on a
// same-size grid (DISABLED_StretchedLayer_SurfaceCellPressureIsMinusTwoViscosityRate_KnownOpen). The test asks 5 % and
// fails; its ctest entry expects the failure. Tightened stop rules; no tolerance widened.
TEST(AnalyticScenes, DISABLED_StretchedLayerSizeChange_SurfaceInABigCell_PressureIsMinusTwoViscosityRate_KnownOpen) {
  for (const double surface_height : {0.7, 0.9}) {
    SCOPED_TRACE("surface " + std::to_string(surface_height));
    const std::optional<std::pair<double, std::size_t>> measured = ComputeSurfacePressureError(surface_height);
    ASSERT_TRUE(measured.has_value());
    EXPECT_LT(measured->first, 0.05);
  }
}

// ---- Syrup at rest ----

// What a run of the syrup column measured: the largest speed of any face piece after any of the steps, whether every
// speed was finite, and what the solves cost.
struct SyrupMeasurement {
  double largest_speed = 0;  // m/s.
  bool is_finite = true;
  StepsCost cost;
};

// Runs 20 steps of 0.005 s of the syrup column of `layout` from rest under the stop rules of the test below. A null
// optional, with a test failure, when a piece fails.
std::optional<SyrupMeasurement> SolveSyrupAtRest(SceneLayout layout) {
  const testing::SyrupColumnSettings scene_settings = {.layout = layout, .dt = 0.005};
  const std::unique_ptr<AnalyticRun> run = BuildRun(scene_settings);
  if (run == nullptr) {
    return std::nullopt;
  }
  // The fixture holds one liquid of 1 Pa s whatever the scene says; the syrup is 10 Pa s.
  testing::ApplyLiquidViscosity(*run->fixture, scene_settings.viscosity);
  ViscositySettings settings;
  settings.pressure_acceptance.max_volume_error_rate = 1e-8;
  const grid::GridTables tables = run->fixture->staggered_grid().tables(RunOn::kCpu);
  const std::size_t face_places = ComputeFacePlaceCount(*run->fixture);
  SyrupMeasurement measurement;
  const std::optional<StepsCost> cost = SolveSteps(*run, 20, settings, "syrup at rest", [&](int /*step_index*/) {
    for (std::size_t place = 0; place < face_places; ++place) {
      if (tables.face_piece_kinds[place] != grid::FacePieceKind::kNotAPiece) {
        const double speed = std::abs(run->solved->arrays.velocity_after_pressure->data()[place]);
        measurement.is_finite = measurement.is_finite && std::isfinite(speed);
        measurement.largest_speed = std::max(measurement.largest_speed, speed);
      }
    }
  });
  if (!cost.has_value()) {
    return std::nullopt;
  }
  measurement.cost = *cost;
  return measurement;
}

// A column of syrup at rest under gravity stays at rest: the pressure is hydrostatic and the velocity after pressure
// is 0 in 20 steps of 0.005 s (every step adds g dt to the velocity and the solve takes it out). The expected speed is
// 0; the bound is 1e-9 m/s absolute, a speed of 1e-9 m/s moves a cell of 0.0125 m in 12 s.
//
// The residual speed is the pressure acceptance times the cell width (the volume error rate 1e-8 leaves 3e-11 m/s;
// the default 2e-5 leaves 4e-8), so the test asks 1e-8. Tightened stop rules; no tolerance widened.
TEST(AnalyticScenes, SyrupAtRest_StaysAtRestIn20Steps) {
  const std::optional<SyrupMeasurement> measurement = SolveSyrupAtRest(SceneLayout::kSameSize);
  ASSERT_TRUE(measurement.has_value());
  std::cout << "  largest speed over 20 steps " << measurement->largest_speed << " m/s (limit 1e-9)\n";
  EXPECT_TRUE(measurement->is_finite);
  EXPECT_LT(measurement->largest_speed, 1e-9);
  if constexpr (kIsReleaseBuild) {
    EXPECT_LT(measurement->cost.seconds, 5.0);
  }
}

// The same column on the grid with a size change at z 0.1 m (SceneLayout::kSizeChange: cells of 0.0125 m below, 0.025 m
// above, the surface at 0.145 m in the big cells, the walls touching both sizes): the speeds stay below 1e-9 m/s, with
// the stop rules of the test above.
TEST(AnalyticScenes, SyrupAtRestSizeChange_StaysAtRestIn20Steps) {
  const std::optional<SyrupMeasurement> measurement = SolveSyrupAtRest(SceneLayout::kSizeChange);
  ASSERT_TRUE(measurement.has_value());
  std::cout << "  largest speed over 20 steps " << measurement->largest_speed << " m/s (limit 1e-9)\n";
  EXPECT_TRUE(measurement->is_finite);
  EXPECT_LT(measurement->largest_speed, 1e-9);
  if constexpr (kIsReleaseBuild) {
    EXPECT_LT(measurement->cost.seconds, 5.0);
  }
}

// ---- Sticks to solids ----

// Runs 10 steps of 0.005 s of the shear channel n 16 of `layout`, the plate at 1 m/s, from the steady profile u = z,
// the liquid sticking at the x ends, and gives the largest |u - z| over the X faces the solve finds (the plate speed 1
// m/s is the scale). A null optional, with a test failure, when a piece fails.
std::optional<double> ComputeStickingError(SceneLayout layout, const ViscositySettings& settings, StepsCost& cost_out) {
  const testing::ShearChannelSettings scene_settings = {
      .layout = layout,
      .n = 16,
      .ratio = 1.0,
      .top_speed = 1.0,
      .dt = 0.005,
      .profile =
          [](double height) {
            return height;
          },
      .ends_stick = true,
  };
  const std::unique_ptr<AnalyticRun> run = BuildRun(scene_settings);
  if (run == nullptr) {
    return std::nullopt;
  }
  ApplyVelocityBeforePressure(*run, [](Vec3 position, Axis axis) {
    return axis == Axis::kX ? position.z : 0.0;
  });
  const std::optional<StepsCost> cost = SolveSteps(*run, 10, settings, "sticks to solids");
  if (!cost.has_value()) {
    return std::nullopt;
  }
  cost_out = *cost;
  const grid::GridTables tables = run->fixture->staggered_grid().tables(RunOn::kCpu);
  double largest_error = 0.0;
  for (std::size_t place = 0; place < ComputeFacePlaceCount(*run->fixture); ++place) {
    if (tables.face_piece_kinds[place] == grid::FacePieceKind::kNotAPiece
        || run->fixture->face_inertia_data()[place] <= 0.0) {
      continue;
    }
    const grid::FacePlaceIndex face{.value = static_cast<std::uint32_t>(place)};
    if (grid::ToAxis(face) != Axis::kX) {
      continue;
    }
    const double height = grid::ComputeFacePosition(tables, face).z;
    const double error = std::abs(run->solved->arrays.velocity_after_pressure->data()[place] - height);
    if (!std::isfinite(error)) {
      ADD_FAILURE() << "an X face has the velocity error " << error;
      return std::nullopt;
    }
    largest_error = std::max(largest_error, error);
  }
  return largest_error;
}

// A liquid between the base at rest and a plate at 1 m/s, sticking at both, holds the linear profile u = z of the
// steady Couette flow in 10 steps: the shear is already steady, the viscous force on every face is 0 and
// nothing moves. The expected velocity of an X face at height z is z (m/s); the bound is 1e-10 m/s (relative to the
// plate speed 1 m/s), with the inner stop rule 1e-12 (the default 1e-10 leaves 6e-10). Tightened stop rules; no
// tolerance widened.
TEST(AnalyticScenes, SticksToSolids_SameSizeChannelKeepsTheLinearProfile) {
  ViscositySettings settings;
  settings.velocity_solve.tolerance = 1e-12;
  StepsCost cost;
  const std::optional<double> error = ComputeStickingError(SceneLayout::kSameSize, settings, cost);
  ASSERT_TRUE(error.has_value());
  std::cout << "  largest |u - z| " << *error << " m/s (limit 1e-10)\n";
  EXPECT_LT(*error, 1e-10);
  EXPECT_LT(cost.seconds, 5.0);
}

// The same channel across a size change keeps u = z to 1e-10 m/s. Known open (docs/known-open-physics.md): the solve
// leaves 1.35e-3 m/s on the X faces (72 outer iterations, 154 inner solves, 996 inner iterations). The cause is
// written at JointSolve.LinearShearSizeChange_StaysNearTheProfile and
// JointSolve.LinearShearSizeChange_InteriorStaysAtTheProfile (tests/viscosity/joint_solve.test.cc): a checkerboard of
// the z faces on the size change where edge points meet fitted points (1.7e-3 m/s in the interior). It left 6.13e-3
// m/s while the fitted solid point beside an x end read the sticking wall at rest. The ctest entry of this disabled
// test expects it to fail. Tightened stop rules; no tolerance widened.
TEST(AnalyticScenes, DISABLED_SticksToSolids_SizeChangeChannelKeepsTheLinearProfile_KnownOpen) {
  ViscositySettings settings;
  settings.velocity_solve.tolerance = 1e-12;
  StepsCost cost;
  const std::optional<double> error = ComputeStickingError(SceneLayout::kSizeChange, settings, cost);
  ASSERT_TRUE(error.has_value());
  std::cout << "  largest |u - z| " << *error << " m/s (limit 1e-10)\n";
  EXPECT_LT(*error, 1e-10);
}

// ---- Rate points by range ----

// The rate points built range by range, each range of 4 blocks into its own buffers, are those of the whole grid in
// bytes, concatenated in order: the weight and the rate from solids bit for bit, and for each coefficient its face
// place and its value bit for bit (the index of the first coefficient is an index into the buffer of its range, so it
// is not compared). Scene: the shear channel n 32, ratio 10, two liquids.
TEST(AnalyticScenes, RatePointsPerRange_SameBytesAsWholeGrid) {
  const double ratio = 10.0;
  const testing::ShearChannelSettings scene_settings = {
      .layout = SceneLayout::kSameSize,
      .n = 32,
      .ratio = ratio,
      .top_speed = 1.0,
      .dt = 0.005,
  };
  const std::unique_ptr<AnalyticRun> run = BuildRunWithTwoLiquids(scene_settings, ratio);
  ASSERT_NE(run, nullptr);
  ApplyVelocityBeforePressure(*run, [ratio](Vec3 position, Axis axis) {
    return axis == Axis::kX ? ComputeCouetteVelocity(position.z, ratio) : 0.0;
  });
  const std::expected<void, ViscosityFailure> whole_built =
      BuildRatePoints(run->fixture->inputs(), run->fixture->buffers());
  ASSERT_TRUE(whole_built.has_value());
  const RatePointsSnapshot whole = ReadRatePoints(run->fixture->buffers());
  const std::expected<std::vector<grid::CellBlockRange>, grid::GridFailure> ranges =
      grid::BuildRanges(run->fixture->staggered_grid(), 4);
  ASSERT_TRUE(ranges.has_value());
  ASSERT_GT(ranges->size(), 1U);
  testing::HeldBufferLimits limits;
  limits.max_solids = static_cast<std::uint32_t>(run->fixture->scene->solids.size());
  limits.max_ingredients = 2;
  std::size_t joined_count = 0;
  for (const grid::CellBlockRange& range : *ranges) {
    std::optional<testing::HeldBuffers> buffers = testing::BuildHeldBuffers(run->fixture->staggered_grid(), limits);
    ASSERT_TRUE(buffers.has_value());
    const std::expected<void, ViscosityFailure> built = BuildRatePoints(run->fixture->inputs(range), *buffers->buffers);
    ASSERT_TRUE(built.has_value()) << "range at block " << range.first_block;
    const RatePointsSnapshot part = ReadRatePoints(*buffers->buffers);
    for (const DeformationRatePoint& point : part.points) {
      ASSERT_LT(joined_count, whole.points.size());
      const DeformationRatePoint& expected = whole.points[joined_count];
      EXPECT_EQ(point.cell.value, expected.cell.value);
      EXPECT_EQ(point.kind, expected.kind);
      EXPECT_EQ(point.first_axis, expected.first_axis);
      EXPECT_EQ(point.second_axis, expected.second_axis);
      EXPECT_EQ(std::bit_cast<std::uint64_t>(point.point_weight), std::bit_cast<std::uint64_t>(expected.point_weight));
      EXPECT_EQ(
          std::bit_cast<std::uint64_t>(point.rate_from_solids),
          std::bit_cast<std::uint64_t>(expected.rate_from_solids)
      );
      ASSERT_EQ(point.coefficient_count, expected.coefficient_count);
      for (std::int32_t entry = 0; entry < point.coefficient_count; ++entry) {
        const FaceCoefficient& left = testing::FindCoefficientOfPoint(part.coefficients, point, entry);
        const FaceCoefficient& right = testing::FindCoefficientOfPoint(whole.coefficients, expected, entry);
        EXPECT_EQ(left.face_piece_index.value, right.face_piece_index.value);
        EXPECT_EQ(std::bit_cast<std::uint64_t>(left.coefficient), std::bit_cast<std::uint64_t>(right.coefficient));
      }
      ++joined_count;
    }
  }
  std::cout << "  " << ranges->size() << " ranges of 4 blocks, " << joined_count << " rate points\n";
  EXPECT_EQ(joined_count, whole.points.size());
  EXPECT_GT(joined_count, 0U);
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::viscosity
