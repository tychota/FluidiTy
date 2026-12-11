// The pressure module on a sealed pocket of gas above liquid, solved jointly with the liquid, on the CPU: a column of
// water in a tube pushes a gas pocket that is a spring, and a heated pocket lifts the pressure of the water below it
// in the same solve.
//
// Between steps the loop does the gas's part only: its volume loses dt times the flow that the solve moved into it, and
// its carried pressure and background pressure take the solved pressure. A lagged reference (the gas pressure given to
// the liquid solve as the pressure of tracked gas, updated after the solve with p0 (V_n / V_n+1)^heat_ratio) runs
// beside the coupled solve and shows the growth from step to step that the joint solve removes.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numbers>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_solve.h"
#include "fluidity/pressure/testing/coupling_scene_steps.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

// clang-tidy: a test expands one branch for each EXPECT_ macro, so a loop of checks counts as complex.
// NOLINTBEGIN(readability-function-cognitive-complexity)

// The acceptance limit of every solve here: 1e-12 1/s, so the stop rule leaves a velocity error of 1e-12 1/s x
// w: 2.5e-14 m/s in the column (w = 0.025 m) and 5e-14 m/s in the heated box (w = 0.05 m). The default limit of 2e-5
// 1/s would leave 5e-7 m/s in the column, as large as the oscillations that the scenes follow.
const SolveSettings kSolveSettings = {.max_volume_error_rate = 1e-12};
constexpr double kGravity = kEquationGravity;  // m/s2.
constexpr double kWaterDensity = kEquationDensity;  // kg/m3.
constexpr double kAtmosphere = 101325.0;  // Pa absolute.
constexpr double kHeatRatio = 1.4;  // No unit.

// ---- The box of water under a sealed gas pocket ----

// The box of a scene: its sides and top are solid, its floor is solid or open, the water fills [water_bottom_height,
// water_top_height] and the gas pocket is the rest of the box above the water.
struct GasBoxLayout {
  contact::DomainBox box;  // m: the domain.
  double water_bottom_height = 0;  // m.
  double water_top_height = 0;  // m.
  bool has_floor = false;  // Whether the floor of the box is solid; else open to the air below.
};

// The distance from `position` to the flat rectangle of the box `low_corner`, `high_corner` that has no thickness on
// one axis, m.
double ComputeDistanceToRectangle(Vec3 position, Vec3 low_corner, Vec3 high_corner) {
  const double along_x = std::max({low_corner.x - position.x, 0.0, position.x - high_corner.x});
  const double along_y = std::max({low_corner.y - position.y, 0.0, position.y - high_corner.y});
  const double along_z = std::max({low_corner.z - position.z, 0.0, position.z - high_corner.z});
  return std::sqrt((along_x * along_x) + (along_y * along_y) + (along_z * along_z));
}

// z below the water top and above its bottom: negative in the water.
double ComputeDistanceToWaterSurface(Vec3 position, const void* context) {
  const GasBoxLayout& layout = *static_cast<const GasBoxLayout*>(context);
  return std::max(layout.water_bottom_height - position.z, position.z - layout.water_top_height);
}

// The four side walls and the top of the box, and its floor when it has one: 0 on a wall, positive elsewhere.
double ComputeDistanceToWalls(Vec3 position, const void* context) {
  const GasBoxLayout& layout = *static_cast<const GasBoxLayout*>(context);
  const Vec3 low = layout.box.low_corner;
  const Vec3 high = layout.box.high_corner;
  double distance = ComputeDistanceToRectangle(position, low, {.x = low.x, .y = high.y, .z = high.z});
  distance = std::min(distance, ComputeDistanceToRectangle(position, {.x = high.x, .y = low.y, .z = low.z}, high));
  distance = std::min(distance, ComputeDistanceToRectangle(position, low, {.x = high.x, .y = low.y, .z = high.z}));
  distance = std::min(distance, ComputeDistanceToRectangle(position, {.x = low.x, .y = high.y, .z = low.z}, high));
  distance = std::min(distance, ComputeDistanceToRectangle(position, {.x = low.x, .y = low.y, .z = high.z}, high));
  if (layout.has_floor) {
    distance = std::min(distance, ComputeDistanceToRectangle(position, low, {.x = high.x, .y = high.y, .z = low.z}));
  }
  return distance;
}

// The cell places that the arrays of a scene name, and the arrays themselves: the sealed blob of each gas cell and the
// pressure of the tracked gas that the lagged reference gives.
struct GasCells {
  HeldCellValues<std::uint32_t> blob_of_cell;  // 0 in every gas cell, else kNoBlob.
  HeldCellValues<double> pressure_above_background;  // Pa: 0 in every cell.
  HeldCellValues<double> tracked_pressure;  // Pa above the atmosphere, in every gas cell.
  HeldCellValues<std::uint8_t> holds_tracked_gas;  // 1 in every gas cell.
  std::uint32_t first_cell_place = grid::kNoIndex;  // The lowest cell place of the gas.
  std::vector<std::uint32_t> cell_places;  // Every gas cell, ascending.
  std::vector<std::uint32_t> interface_places;  // The Z face places between the water's top layer and the gas.
};

// A scene with its gas.
struct GasScene {
  GasBoxLayout layout;
  std::unique_ptr<EquationScene> scene;
  std::unique_ptr<GasCells> gas;
};

// Builds the scene of `layout` on a grid of `cell_count` cells of `cell_width` m, and the arrays of its gas: every cell
// above the water top and inside the box is a gas cell of the one blob. Null when a builder failed.
std::unique_ptr<GasScene> BuildGasScene(const GasBoxLayout& layout, double cell_width, grid::CellCoord cell_count) {
  auto result = std::make_unique<GasScene>();
  result->layout = layout;
  auto test_grid = BuildBoxGrid(RunOn::kCpu, {.x = 0.0, .y = 0.0, .z = 0.0}, cell_width, cell_count);
  EXPECT_TRUE(test_grid.has_value());
  if (!test_grid.has_value()) {
    return nullptr;
  }
  auto scene = BuildEquationSceneFromFunctions(
      std::move(*test_grid),
      {
          .distance_to_surface = ComputeDistanceToWaterSurface,
          .surface_context = &result->layout,
          .distance_to_solid = ComputeDistanceToWalls,
          .solid_context = &result->layout,
      },
      {.max_sealed_gas_blobs = 1}
  );
  EXPECT_TRUE(scene.has_value());
  if (!scene.has_value()) {
    return nullptr;
  }
  result->scene = std::move(*scene);
  const grid::StaggeredGrid& staggered_grid = result->scene->test_grid.grid;
  auto blob_of_cell = BuildHeldCellValues<std::uint32_t>(staggered_grid, kNoBlob);
  auto pressure_above_background = BuildHeldCellValues<double>(staggered_grid, 0.0);
  auto tracked_pressure = BuildHeldCellValues<double>(staggered_grid, 0.0);
  auto holds_tracked_gas = BuildHeldCellValues<std::uint8_t>(staggered_grid, std::uint8_t{0});
  if (!blob_of_cell.has_value() || !pressure_above_background.has_value() || !tracked_pressure.has_value()
      || !holds_tracked_gas.has_value()) {
    return nullptr;
  }
  result->gas = std::make_unique<GasCells>();
  GasCells& gas = *result->gas;
  gas.blob_of_cell = std::move(*blob_of_cell);
  gas.pressure_above_background = std::move(*pressure_above_background);
  gas.tracked_pressure = std::move(*tracked_pressure);
  gas.holds_tracked_gas = std::move(*holds_tracked_gas);

  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  const std::size_t cell_place_count = std::size_t{staggered_grid.counts().cell_blocks} * grid::kCellPlacesPerBlock;
  for (std::size_t place = 0; place < cell_place_count; ++place) {
    const grid::CellPlaceIndex cell{static_cast<std::uint32_t>(place)};
    if (!grid::ComputeIsActiveCellPlace(tables, cell)) {
      continue;
    }
    const double centre_height = grid::ComputeCellCenter(tables, cell).z;
    if (centre_height > layout.water_top_height && centre_height < layout.box.high_corner.z) {
      gas.blob_of_cell.values.data()[place] = 0;
      gas.holds_tracked_gas.values.data()[place] = 1;
      gas.first_cell_place = std::min(gas.first_cell_place, cell.value);
      gas.cell_places.push_back(cell.value);
    }
  }
  const std::size_t face_place_count = std::size_t{staggered_grid.counts().cell_blocks} * grid::kFacePlacesPerBlock;
  for (std::size_t place = 0; place < face_place_count; ++place) {
    const grid::FacePlaceIndex face{static_cast<std::uint32_t>(place)};
    if (tables.face_piece_kinds[place] != grid::FacePieceKind::kBetweenCells || grid::ToAxis(face) != Axis::kZ) {
      continue;
    }
    const Vec3 position = grid::ComputeFacePosition(tables, face);
    const bool is_inside_sides = position.x > layout.box.low_corner.x && position.x < layout.box.high_corner.x
        && position.y > layout.box.low_corner.y && position.y < layout.box.high_corner.y;
    if (is_inside_sides && std::abs(position.z - layout.water_top_height) < 1e-9) {
      gas.interface_places.push_back(face.value);
    }
  }
  return result;
}

// ---- One solve ----

// How the gas enters one solve.
enum class GasCoupling : std::uint8_t {
  kSealedBlob,  // The gas is one more unknown of the solve.
  kGivenPressure,  // The gas pressure is the pressure of tracked gas, as given by the caller.
};

// Builds the equations of `gas_scene` and solves them into `outputs`. `blob` is the sealed blob of kSealedBlob. The
// step lasts `step_duration` seconds. Returns the face places that were connections, empty when a stage failed.
std::vector<std::uint32_t> SolveStep(
    GasScene& gas_scene,
    GasCoupling coupling,
    const SealedGasBlob& blob,
    double step_duration,
    SolveOutputs& outputs
) {
  EquationScene& scene = *gas_scene.scene;
  const GasCells& gas = *gas_scene.gas;
  EquationInputs inputs = scene.inputs();
  inputs.geometry.step_duration = step_duration;
  if (coupling == GasCoupling::kSealedBlob) {
    inputs.sealed_gas_blobs = std::span<const SealedGasBlob>(&blob, 1);
    inputs.sealed_gas_blob_of_cell = &gas.blob_of_cell.values;
    inputs.gas_pressure_above_background = &gas.pressure_above_background.values;
  } else {
    inputs.gas_pressure_above_atmosphere = &gas.tracked_pressure.values;
    inputs.holds_tracked_gas = &gas.holds_tracked_gas.values;
  }
  return SolveEquationInputs(scene, inputs, kSolveSettings, outputs).connection_pieces;
}

// ---- The column of water under a gas pocket ----

constexpr double kColumnCellWidth = 0.025;  // m.
constexpr grid::CellCoord kColumnCellCount{.x = 2, .y = 2, .z = 16};
constexpr double kColumnWaterBottomHeight = 0.05;  // m: the water's lower surface, over the open floor.
constexpr double kColumnWaterTopHeight = 0.25;  // m: the water's upper surface, under the gas.

// The numbers of the column scenes, each from the setup above.
struct ColumnSetup {
  double area = 0;  // m2: A = w^2 = the cross-section of the tube.
  double water_mass = 0;  // kg: m = rho A (top - bottom).
  double gas_volume = 0;  // m3: V = A (box height - water top).
  double gas_stiffness = 0;  // N/m: k = heat_ratio p0 A^2 / V.
  double angular_frequency = 0;  // 1/s: omega = sqrt(k / m).
};

ColumnSetup ComputeColumnSetup() {
  ColumnSetup setup;
  const double box_height = kColumnCellCount.z * kColumnCellWidth;  // m: 16 x 0.025 = 0.4.
  // The tube is 2 cells wide: A = (2 x 0.025)^2 = 0.0025 m2.
  const double tube_width = kColumnCellCount.x * kColumnCellWidth;
  setup.area = tube_width * tube_width;
  // m = 1000 kg/m3 x 0.0025 m2 x (0.25 - 0.05) m = 0.5 kg.
  setup.water_mass = kWaterDensity * setup.area * (kColumnWaterTopHeight - kColumnWaterBottomHeight);
  // V = 0.0025 m2 x (0.4 - 0.25) m = 3.75e-4 m3.
  setup.gas_volume = setup.area * (box_height - kColumnWaterTopHeight);
  // k = 1.4 x 101325 Pa x (0.0025 m2)^2 / 3.75e-4 m3 = 2364.3 N/m: the gas pushes back with dp = -heat_ratio p0 dV / V.
  setup.gas_stiffness = kHeatRatio * kAtmosphere * setup.area * setup.area / setup.gas_volume;
  // omega = sqrt(2364.3 / 0.5) = 68.764 1/s.
  setup.angular_frequency = std::sqrt(setup.gas_stiffness / setup.water_mass);
  return setup;
}

GasBoxLayout BuildColumnLayout() {
  const double tube_width = kColumnCellCount.x * kColumnCellWidth;
  return {
      .box =
          {
              .low_corner = {.x = 0.0, .y = 0.0, .z = 0.0},
              .high_corner = {.x = tube_width, .y = tube_width, .z = kColumnCellCount.z * kColumnCellWidth},
          },
      .water_bottom_height = kColumnWaterBottomHeight,
      .water_top_height = kColumnWaterTopHeight,
      .has_floor = false,
  };
}

// What a run of column steps starts from and how long it lasts.
struct ColumnRunSettings {
  double start_velocity = 0;  // m/s along +z, of the whole water column.
  double step_duration = 0;  // s.
  int step_count = 0;
};

// What a run recorded, entry n after n steps (entry 0 is the start).
struct ColumnRun {
  bool ok = false;
  std::vector<double> velocity;  // m/s along +z: the mean over the pieces between the water and the gas.
  std::vector<double> displacement;  // m along +z: (V_start - V) / A, the water's rise.
};

// The mean velocity after pressure over the pieces between the water and the gas, m/s.
double ComputeInterfaceVelocity(const GasCells& gas, const SolveOutputs& outputs) {
  double sum = 0.0;
  for (const std::uint32_t place : gas.interface_places) {
    sum += outputs.velocity.values.data()[place];
  }
  return sum / static_cast<double>(gas.interface_places.size());
}

// Runs `settings.step_count` coupled steps of the column. Each step solves the water and the gas pressure together,
// then the gas gives up dt A u of volume, carries its solved pressure and takes p0 = atmosphere + that pressure.
ColumnRun BuildCoupledColumnRun(const ColumnSetup& setup, const ColumnRunSettings& settings) {
  ColumnRun run;
  std::unique_ptr<GasScene> gas_scene = BuildGasScene(BuildColumnLayout(), kColumnCellWidth, kColumnCellCount);
  if (gas_scene == nullptr) {
    return run;
  }
  const grid::StaggeredGrid& staggered_grid = gas_scene->scene->test_grid.grid;
  std::unique_ptr<SolveOutputs> outputs = BuildSolveOutputs(staggered_grid, {.sealed_gas_blob_count = 1});
  const GasCells& gas = *gas_scene->gas;
  EXPECT_EQ(gas.cell_places.size(), 24U);
  EXPECT_EQ(gas.interface_places.size(), 4U);
  if (outputs == nullptr || gas.cell_places.size() != 24 || gas.interface_places.size() != 4) {
    return run;
  }
  SealedGasBlob blob = {
      .first_cell_index = {.value = gas.first_cell_place},
      .gas_volume = setup.gas_volume,
      .background_pressure = kAtmosphere,
      .heat_ratio = kHeatRatio,
      .pressure_above_atmosphere = 0.0,
      .heat_volume_rate = 0.0,
      .boundary_volume_rate = 0.0,
  };
  std::vector<double> carried_velocity;  // Empty: the first step starts from the start velocity.
  run.velocity.push_back(settings.start_velocity);
  run.displacement.push_back(0.0);
  double gas_volume = setup.gas_volume;  // m3.
  for (int step = 0; step < settings.step_count; ++step) {
    ApplyVelocityBeforePressure(*gas_scene->scene, carried_velocity, {.start_velocity = settings.start_velocity});
    const std::vector<std::uint32_t> connections =
        SolveStep(*gas_scene, GasCoupling::kSealedBlob, blob, settings.step_duration, *outputs);
    if (connections.empty()) {
      return run;
    }
    const double velocity = ComputeInterfaceVelocity(gas, *outputs);
    gas_volume -= settings.step_duration * setup.area * velocity;
    const double gas_pressure = outputs->sealed_gas_pressure[0];
    blob.gas_volume = gas_volume;
    blob.pressure_above_atmosphere = gas_pressure;
    blob.background_pressure = kAtmosphere + gas_pressure;
    carried_velocity = CopyConnectionVelocity(staggered_grid, *outputs, connections);
    run.velocity.push_back(velocity);
    run.displacement.push_back((setup.gas_volume - gas_volume) / setup.area);
  }
  run.ok = true;
  return run;
}

// Runs `settings.step_count` lagged steps of the column. The gas pressure is the pressure of tracked gas that the
// liquid solve takes as given; only after the solve does the gas lose dt A u of volume and take the pressure
// p0 (V_n / V_n+1)^heat_ratio. Only the gas is driven this way: the water is solved with the pressure of the step's
// start.
ColumnRun BuildLaggedColumnRun(const ColumnSetup& setup, const ColumnRunSettings& settings) {
  ColumnRun run;
  std::unique_ptr<GasScene> gas_scene = BuildGasScene(BuildColumnLayout(), kColumnCellWidth, kColumnCellCount);
  if (gas_scene == nullptr) {
    return run;
  }
  const grid::StaggeredGrid& staggered_grid = gas_scene->scene->test_grid.grid;
  std::unique_ptr<SolveOutputs> outputs = BuildSolveOutputs(staggered_grid, {});
  GasCells& gas = *gas_scene->gas;
  if (outputs == nullptr || gas.interface_places.size() != 4) {
    return run;
  }
  const SealedGasBlob no_blob;
  std::vector<double> carried_velocity;
  run.velocity.push_back(settings.start_velocity);
  run.displacement.push_back(0.0);
  double gas_volume = setup.gas_volume;  // m3.
  double gas_pressure = kAtmosphere;  // Pa absolute.
  for (int step = 0; step < settings.step_count; ++step) {
    for (const std::uint32_t place : gas.cell_places) {
      gas.tracked_pressure.values.data()[place] = gas_pressure - kAtmosphere;
    }
    ApplyVelocityBeforePressure(*gas_scene->scene, carried_velocity, {.start_velocity = settings.start_velocity});
    const std::vector<std::uint32_t> connections =
        SolveStep(*gas_scene, GasCoupling::kGivenPressure, no_blob, settings.step_duration, *outputs);
    if (connections.empty()) {
      return run;
    }
    const double velocity = ComputeInterfaceVelocity(gas, *outputs);
    const double next_gas_volume = gas_volume - (settings.step_duration * setup.area * velocity);
    gas_pressure *= std::pow(gas_volume / next_gas_volume, kHeatRatio);
    gas_volume = next_gas_volume;
    carried_velocity = CopyConnectionVelocity(staggered_grid, *outputs, connections);
    run.velocity.push_back(velocity);
    run.displacement.push_back((setup.gas_volume - gas_volume) / setup.area);
  }
  run.ok = true;
  return run;
}

// The energy-like size of the oscillator after step n, m/s: sqrt(u^2 + omega^2 x^2). A backward Euler step of the
// spring multiplies it by 1 / sqrt(1 + (omega dt)^2).
double ComputeOscillatorSize(const ColumnRun& run, const ColumnSetup& setup, std::size_t step) {
  const double scaled_displacement = setup.angular_frequency * run.displacement[step];
  return std::sqrt((run.velocity[step] * run.velocity[step]) + (scaled_displacement * scaled_displacement));
}

// The times, in s, at which the velocity of `run` crosses 0 from above, by linear interpolation between steps.
std::vector<double> FindDownwardCrossingTimes(const std::vector<double>& velocity, double step_duration) {
  std::vector<double> times;
  for (std::size_t step = 0; step + 1 < velocity.size(); ++step) {
    if (velocity[step] > 0.0 && velocity[step + 1] <= 0.0) {
      const double fraction = velocity[step] / (velocity[step] - velocity[step + 1]);
      times.push_back((static_cast<double>(step) + fraction) * step_duration);
    }
  }
  return times;
}

// ---- A heated pocket above water at rest ----

constexpr double kHeatedCellWidth = 0.05;  // m.
constexpr grid::CellCoord kHeatedCellCount{.x = 4, .y = 4, .z = 8};
constexpr double kHeatedWaterTopHeight = 0.2;  // m.
constexpr double kHeatedStepDuration = 0.03;  // s: ten times the step that a lagged scheme allows, 3.0e-3 s.
constexpr double kHeatPowerDensity = 35000.0;  // W/m3, in one cell of the gas.

// ---- The tests ----

TEST(PressureScene, SealedGasAboveColumn_PeriodIsSpringPeriod) {
  const ColumnSetup setup = ComputeColumnSetup();
  const double step_duration = 0.1 / setup.angular_frequency;  // s: omega dt = 0.1, 1.4542e-3 s.
  const double spring_period = 2.0 * std::numbers::pi / setup.angular_frequency;  // s: 0.091373.
  const double phase_per_step = std::atan(setup.angular_frequency * step_duration);  // 1: atan(0.1) = 0.099669.
  // The coupled scheme is backward Euler on the spring: it turns by atan(omega dt) a step, not omega dt.
  const double coupled_period = 2.0 * std::numbers::pi * step_duration / phase_per_step;  // s.
  const double omega_dt = setup.angular_frequency * step_duration;  // 1: 0.1.
  const double factor = 1.0 / std::sqrt(1.0 + (omega_dt * omega_dt));  // 1: 1 / sqrt(1.01) = 0.99504.
  const int step_count = 3142;  // 50 periods of the spring, 49.8 of the coupled period.
  const ColumnRun run =
      BuildCoupledColumnRun(setup, {.start_velocity = 1e-4, .step_duration = step_duration, .step_count = step_count});
  ASSERT_TRUE(run.ok);
  ASSERT_EQ(run.velocity.size(), static_cast<std::size_t>(step_count) + 1);
  // The mean of the first 5 periods is the coupled period, and it is within 0.5 % of the spring's.
  const std::vector<double> crossings = FindDownwardCrossingTimes(run.velocity, step_duration);
  ASSERT_GE(crossings.size(), 6U);
  const double mean_period = (crossings[5] - crossings[0]) / 5.0;
  EXPECT_NEAR(mean_period, coupled_period, 5e-4 * coupled_period);
  EXPECT_NEAR(mean_period, spring_period, 5e-3 * spring_period);
  // The largest |u| of each period, from one downward crossing to the next, never exceeds the one before.
  std::vector<double> largest_in_period;
  for (std::size_t period = 0; period + 1 < crossings.size(); ++period) {
    const auto first = static_cast<std::size_t>(std::ceil(crossings[period] / step_duration));
    const auto last = static_cast<std::size_t>(std::ceil(crossings[period + 1] / step_duration));
    double largest = 0.0;
    for (std::size_t step = first; step < last; ++step) {
      largest = std::max(largest, std::abs(run.velocity[step]));
    }
    largest_in_period.push_back(largest);
  }
  ASSERT_GE(largest_in_period.size(), 40U);
  for (std::size_t period = 1; period < largest_in_period.size(); ++period) {
    EXPECT_LE(largest_in_period[period], largest_in_period[period - 1]) << "period " << period;
  }
  // Each step multiplies the size of the oscillation by 1 / sqrt(1 + (omega dt)^2), to 1e-4. The ratio's error grows
  // with the step count, and the cause is the gas update, not the solve and not round-off. Each step linearizes the
  // adiabat about that step's carried pressure p0 and volume V. The dropped term is of order p0 (dt A u / V)^2 and
  // always has the same sign, so the carried pressure ends about 8e-6 Pa below the adiabat. That moves the spring's
  // centre by about 8.4e-12 m, which is about 5.8e-10 m/s at omega. The size measures from the centre at 0, so the
  // offset stays in the ratio, while the size falls by 0.99504 a step from 1e-4 m/s and meets the offset near step
  // 1000. Measured in the debug build the ratio's error is 3e-7 at step 100, 6e-6 at step 500 and above 1e-4 from about
  // step 1100. So 500 steps (about 8 periods) are checked, with about 17 times room inside the tolerance.
  const std::size_t factor_check_step_count = 500;
  ASSERT_LE(factor_check_step_count, static_cast<std::size_t>(step_count));
  for (std::size_t step = 0; step < factor_check_step_count; ++step) {
    const double ratio = ComputeOscillatorSize(run, setup, step + 1) / ComputeOscillatorSize(run, setup, step);
    EXPECT_NEAR(ratio, factor, 1e-4 * factor) << "step " << step + 1;
  }
}

TEST(PressureScene, SealedGasAboveColumn_StableWhereLagGrows) {
  const ColumnSetup setup = ComputeColumnSetup();
  const double step_duration = 4.0 / setup.angular_frequency;  // s: omega dt = 4, 0.058170 s.
  const double omega_dt = setup.angular_frequency * step_duration;  // 1: 4.
  // The step is about 54 times the limit of a lagged air pocket (1.084e-3 s) and twice that of the lagged spring.
  const double lagged_spring_limit = 2.0 / setup.angular_frequency;  // s: the symplectic Euler limit omega dt < 2.
  EXPECT_GT(step_duration, lagged_spring_limit);
  const double factor = 1.0 / std::sqrt(1.0 + (omega_dt * omega_dt));  // 1: 1 / sqrt(17) = 0.24254.
  const int step_count = 79;
  const ColumnRun run =
      BuildCoupledColumnRun(setup, {.start_velocity = 1e-9, .step_duration = step_duration, .step_count = step_count});
  ASSERT_TRUE(run.ok);
  ASSERT_EQ(run.velocity.size(), static_cast<std::size_t>(step_count) + 1);
  // |u| never grows, until it is below what the stop rule leaves: the volume error limit on each of the 8 water cells
  // of the column, all of it reaching the interface, is 8 x 1e-12 1/s x w = 2e-13 m/s.
  const double velocity_bound = 8.0 * kSolveSettings.max_volume_error_rate * kColumnCellWidth;  // m/s.
  for (std::size_t step = 0; step + 1 < run.velocity.size(); ++step) {
    EXPECT_LE(std::abs(run.velocity[step + 1]), std::max(std::abs(run.velocity[step]), velocity_bound))
        << "step " << step + 1;
  }
  // The size falls by 1 / sqrt(17) a step from 1e-9 m/s, to 1e-4 of that. The stop rule leaves up to velocity_bound,
  // which would allow a ratio error of 8e-4 at step 1 and 4e-3 at step 2, so the bound does not guarantee 1e-4 here.
  // The check on steps 1 and 2 rests on the measurement: the sizes are 2.4e-10 and 5.9e-11 m/s, and their ratios are
  // within 1.4e-6 and 1.0e-6 of the factor, about 70 times inside the tolerance, because the conjugate gradient ends
  // far past its stop rule. Steps 3 and 4 (sizes 1.4e-11 and 3.5e-12 m/s) measure 2.6e-5 and 2.7e-5, so they are not
  // checked.
  for (std::size_t step = 0; step < 2; ++step) {
    const double ratio = ComputeOscillatorSize(run, setup, step + 1) / ComputeOscillatorSize(run, setup, step);
    EXPECT_NEAR(ratio, factor, 1e-4 * factor) << "step " << step + 1;
  }
  // The lagged scheme is the symplectic Euler of the spring: u_n+1 = u_n - h y_n, y_n+1 = y_n + h u_n+1 with h = omega
  // dt = 4, so its matrix has trace 2 - h^2 = -14 and determinant 1, and |u| is multiplied by |t| + sqrt(t^2 - 1) = 7 +
  // sqrt(48) = 13.928 a step in the end, with t = 1 - h^2 / 2 = -7 the half trace.
  const double half_trace = 1.0 - (omega_dt * omega_dt / 2.0);  // 1.
  const double lagged_growth = std::abs(half_trace) + std::sqrt((half_trace * half_trace) - 1.0);  // 1.
  const ColumnRun lagged =
      BuildLaggedColumnRun(setup, {.start_velocity = 1e-9, .step_duration = step_duration, .step_count = 5});
  ASSERT_TRUE(lagged.ok);
  // Step n is lagged.velocity[n] over lagged.velocity[n - 1], as everywhere in this file. Step 1 has no force (the gas
  // is at the atmosphere and the column has not moved), so its ratio is 1. Step 2 is the transient from rest: the gas
  // force on the column enters at full size and the ratio is 1 - h^2 = -15, 7.7 % from the growth, so it is checked
  // against that value alone. The ratio reaches the growth only on steps 3 to 5 (-13.933, -13.928, -13.928).
  // The step 1 tolerance of 1e-6 is tighter than the stop rule guarantees (2e-13 / 1e-9 = 2e-4). It holds because the
  // start velocity already has no volume error, so that solve has nothing to correct.
  const double step_two_ratio = 1.0 - (omega_dt * omega_dt);  // 1: -15.
  EXPECT_NEAR(lagged.velocity[1] / lagged.velocity[0], 1.0, 1e-6);
  EXPECT_NEAR(lagged.velocity[2] / lagged.velocity[1], step_two_ratio, 1e-4 * std::abs(step_two_ratio));
  for (std::size_t step = 3; step <= 5; ++step) {
    EXPECT_NEAR(std::abs(lagged.velocity[step] / lagged.velocity[step - 1]), lagged_growth, 0.01 * lagged_growth)
        << "step " << step;
  }
}

TEST(PressureScene, SealedGasHeatedAboveStillWater_RisesInTheSameSolve) {
  // Heat reaches the gas through one cell of 0.05^3 m3 = 1.25e-4 m3 at 35000 W/m3: 4.375 W into a pocket of 0.008 m3.
  const double cell_volume = kHeatedCellWidth * kHeatedCellWidth * kHeatedCellWidth;  // m3.
  const double heat_power = kHeatPowerDensity * cell_volume;  // W: 4.375.
  const double box_width = kHeatedCellCount.x * kHeatedCellWidth;  // m: 0.2.
  const double box_height = kHeatedCellCount.z * kHeatedCellWidth;  // m: 0.4.
  const double gas_volume = box_width * box_width * (box_height - kHeatedWaterTopHeight);  // m3: 0.008.
  // The volume that heating adds at constant pressure: ((gamma - 1) / gamma) Q / p0 = (0.4 / 1.4) x 4.375 / 101325.
  const double heat_volume_rate = ((kHeatRatio - 1.0) / kHeatRatio) * heat_power / kAtmosphere;  // m3/s.
  // The gas alone would warm at (gamma - 1) Q / V = 0.4 x 546.875 Pa/s, so in the step it gains 6.5625 Pa.
  const double heating_pressure_rate = (kHeatRatio - 1.0) * heat_power / gas_volume;  // Pa/s.
  const double heated_pressure = heating_pressure_rate * kHeatedStepDuration;  // Pa: 6.5625.
  const GasBoxLayout layout = {
      .box =
          {
              .low_corner = {.x = 0.0, .y = 0.0, .z = 0.0},
              .high_corner = {.x = box_width, .y = box_width, .z = box_height},
          },
      .water_bottom_height = -1.0,
      .water_top_height = kHeatedWaterTopHeight,
      .has_floor = true,
  };
  std::unique_ptr<GasScene> gas_scene = BuildGasScene(layout, kHeatedCellWidth, kHeatedCellCount);
  ASSERT_NE(gas_scene, nullptr);
  const grid::StaggeredGrid& staggered_grid = gas_scene->scene->test_grid.grid;
  std::unique_ptr<SolveOutputs> outputs = BuildSolveOutputs(staggered_grid, {.sealed_gas_blob_count = 1});
  ASSERT_NE(outputs, nullptr);
  const GasCells& gas = *gas_scene->gas;
  ASSERT_EQ(gas.cell_places.size(), 64U);
  const SealedGasBlob blob = {
      .first_cell_index = {.value = gas.first_cell_place},
      .gas_volume = gas_volume,
      .background_pressure = kAtmosphere,
      .heat_ratio = kHeatRatio,
      .pressure_above_atmosphere = 0.0,
      .heat_volume_rate = heat_volume_rate,
      .boundary_volume_rate = 0.0,
  };
  ApplyVelocityBeforePressure(*gas_scene->scene, {}, {.gravity_change = -kGravity * kHeatedStepDuration});
  const std::vector<std::uint32_t> connections =
      SolveStep(*gas_scene, GasCoupling::kSealedBlob, blob, kHeatedStepDuration, *outputs);
  ASSERT_FALSE(connections.empty());
  EXPECT_NEAR(outputs->sealed_gas_pressure[0], heated_pressure, 1e-9 * heated_pressure);
  // The water's pressure is the gas's plus the weight above it: p = q + rho g (0.2 - z) at each cell centre.
  const double pressure_bound = kSolveSettings.max_volume_error_rate * kHeatedCellWidth * kWaterDensity
      * kHeatedWaterTopHeight / kHeatedStepDuration;  // Pa.
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  const std::size_t cell_place_count = std::size_t{staggered_grid.counts().cell_blocks} * grid::kCellPlacesPerBlock;
  double largest_pressure_error = 0.0;
  std::size_t water_cell_count = 0;
  for (std::size_t place = 0; place < cell_place_count; ++place) {
    const grid::CellPlaceIndex cell{static_cast<std::uint32_t>(place)};
    if (!grid::ComputeIsActiveCellPlace(tables, cell)) {
      continue;
    }
    const double centre_height = grid::ComputeCellCenter(tables, cell).z;
    if (centre_height >= kHeatedWaterTopHeight) {
      continue;
    }
    const double expected_pressure =
        heated_pressure + (kWaterDensity * kGravity * (kHeatedWaterTopHeight - centre_height));
    largest_pressure_error =
        std::max(largest_pressure_error, std::abs(outputs->pressure.values.data()[place] - expected_pressure));
    ++water_cell_count;
  }
  EXPECT_EQ(water_cell_count, 64U);
  EXPECT_LE(largest_pressure_error, pressure_bound);
  // The water stays at rest at every connection, to the velocity the volume error limit allows.
  const double velocity_bound = kSolveSettings.max_volume_error_rate * kHeatedCellWidth;  // m/s.
  double largest_velocity = 0.0;
  for (const std::uint32_t place : connections) {
    largest_velocity = std::max(largest_velocity, std::abs(outputs->velocity.values.data()[place]));
  }
  EXPECT_LE(largest_velocity, velocity_bound);
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::pressure
