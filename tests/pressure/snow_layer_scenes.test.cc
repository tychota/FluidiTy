// The pressure module on a light blocking material (a snow layer) that liquid rests on or floats, solved jointly with
// the liquid, on the CPU: a layer of 16 face pieces carries a column of water, and a layer on the surface of a bath
// floats at the depth its weight displaces.
//
// The layer's elasticity and weight are a stand-in applied as the force step would: before each solve the layer's
// velocity gains dt (spring force - weight) / mass, and the solve then adds the push of the liquid. A lagged reference
// (the layer as a driven solid whose next velocity takes -dt A p / m) runs beside the coupled solve and shows the
// growth from step to step that the joint solve removes.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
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
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_solve.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

// clang-tidy: a test expands one branch for each EXPECT_ macro, so a loop of checks counts as complex.
// NOLINTBEGIN(readability-function-cognitive-complexity)

const SolveSettings kDefaultSettings;
constexpr double kGravity = kEquationGravity;  // m/s2.
constexpr double kWaterDensity = kEquationDensity;  // kg/m3.

// ---- The arrays and the solve of one step ----

// The arrays one solve writes, with the memory they live in. Held by a unique_ptr, so the pointers in `arrays` stay
// valid.
struct SolveOutputs {
  HeldCellValues<double> pressure;  // Pa.
  HeldFaceValues<double> velocity;  // m/s along +axis.
  std::vector<double> material_velocity;  // m/s along +axis, one per blocking-material face.
  SolvedArrays arrays;
};

std::unique_ptr<SolveOutputs> BuildSolveOutputs(const grid::StaggeredGrid& staggered_grid, std::size_t face_count) {
  auto pressure = BuildHeldCellValues<double>(staggered_grid, 0.0);
  auto velocity = BuildHeldFaceValues<double>(staggered_grid, 0.0);
  if (!pressure.has_value() || !velocity.has_value()) {
    return nullptr;
  }
  auto outputs = std::make_unique<SolveOutputs>();
  outputs->pressure = std::move(*pressure);
  outputs->velocity = std::move(*velocity);
  outputs->material_velocity.assign(face_count, 0.0);
  outputs->arrays = {
      .pressure = &outputs->pressure.values,
      .velocity_after_pressure = &outputs->velocity.values,
      .blocking_material_velocity_after_pressure = std::span<double>(outputs->material_velocity),
  };
  return outputs;
}

std::size_t ComputeFacePlaceCount(const grid::StaggeredGrid& staggered_grid) {
  return std::size_t{staggered_grid.counts().cell_blocks} * grid::kFacePlacesPerBlock;
}

// The cell place whose centre is within 1e-9 m of `centre`, or kNoIndex.
std::uint32_t FindCellPlaceAt(const grid::StaggeredGrid& staggered_grid, Vec3 centre) {
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  const std::size_t cell_place_count = std::size_t{staggered_grid.counts().cell_blocks} * grid::kCellPlacesPerBlock;
  for (std::size_t place = 0; place < cell_place_count; ++place) {
    const grid::CellPlaceIndex cell{static_cast<std::uint32_t>(place)};
    if (!grid::ComputeIsActiveCellPlace(tables, cell)) {
      continue;
    }
    const Vec3 found = grid::ComputeCellCenter(tables, cell);
    if (std::abs(found.x - centre.x) < 1e-9 && std::abs(found.y - centre.y) < 1e-9
        && std::abs(found.z - centre.z) < 1e-9) {
      return cell.value;
    }
  }
  return grid::kNoIndex;
}

// What one solve of a step measured.
struct StepSolution {
  bool solved = false;
  SolveResult result;
  std::vector<std::uint32_t> connection_pieces;  // The face places that were connections of the solve.
};

// Builds the equations of `scene` with `faces` and solves them into `outputs`. The step lasts `step_duration` seconds.
StepSolution SolveStep(
    EquationScene& scene,
    std::span<const BlockingMaterialFace> faces,
    double step_duration,
    SolveOutputs& outputs
) {
  EquationInputs inputs = scene.inputs();
  inputs.geometry.step_duration = step_duration;
  inputs.blocking_material_faces = faces;
  PressureBuffers& buffers = *scene.held.buffers;
  const std::expected<PressureEquations, PressureFailure> equations = BuildPressureEquations(inputs, buffers);
  EXPECT_TRUE(equations.has_value());
  if (!equations.has_value()) {
    return {};
  }
  const std::expected<SolveResult, PressureFailure> result =
      SolvePressure(*equations, kDefaultSettings, nullptr, outputs.arrays, buffers);
  EXPECT_TRUE(result.has_value());
  if (!result.has_value()) {
    return {};
  }
  StepSolution solution = {.solved = true, .result = *result, .connection_pieces = {}};
  const PressureArrays& arrays = ToPressureArrays(buffers);
  for (std::uint32_t index = 0; index < equations->connection_count; ++index) {
    solution.connection_pieces.push_back(arrays.connections.data()[index].face_piece_index.value);
  }
  return solution;
}

// Sets velocity_before_pressure of every face place of `scene` to the carried velocity plus the pull of gravity on the
// Z faces over `step_duration`. `carried_velocity` is empty for a liquid at rest, and else one value per face place.
void ApplyGravityToVelocity(EquationScene& scene, std::span<const double> carried_velocity, double step_duration) {
  const grid::StaggeredGrid& staggered_grid = scene.test_grid.grid;
  const std::size_t face_place_count = ComputeFacePlaceCount(staggered_grid);
  for (std::size_t place = 0; place < face_place_count; ++place) {
    const grid::FacePlaceIndex face{static_cast<std::uint32_t>(place)};
    double velocity = carried_velocity.empty() ? 0.0 : carried_velocity[place];
    if (grid::ToAxis(face) == Axis::kZ) {
      velocity -= kGravity * step_duration;
    }
    scene.arrays.velocity_before_pressure.data()[place] = velocity;
  }
}

// The velocity after pressure at the connections of a solve, to carry to the next step, and 0 at every other face
// place: a piece that was no connection keeps its velocity before pressure, which holds no flow to carry.
std::vector<double> CopyConnectionVelocity(
    const grid::StaggeredGrid& staggered_grid,
    const SolveOutputs& outputs,
    const StepSolution& solution
) {
  std::vector<double> copy(ComputeFacePlaceCount(staggered_grid), 0.0);
  for (const std::uint32_t place : solution.connection_pieces) {
    copy[place] = outputs.velocity.values.data()[place];
  }
  return copy;
}

// ---- Water on a snow layer ----

constexpr double kRestCellWidth = 0.05;  // m.
constexpr grid::CellCoord kRestCellCount{.x = 4, .y = 4, .z = 8};
constexpr double kSnowTopHeight = 0.1;  // m: the layer's top, on the lattice plane 2 cell widths up.
constexpr double kWaterTopHeight = 0.3;  // m: H, the water surface.
constexpr double kRestStepDuration = 0.01;  // s.
constexpr double kSpringStiffness = 475.0;  // N/m, for each face of the layer.
constexpr double kSnowDensity = 300.0;  // kg/m3.
constexpr std::size_t kRestFaceCount = 16;
constexpr int kRestStepCount = 500;

// The context of the scene's two distance functions.
struct RestGeometry {
  contact::DomainBox box;  // The domain sides and floor.
  double snow_top_height = 0;  // m.
  double water_top_height = 0;  // m.
  double snow_velocity = 0;  // m/s along +z, of the snow's top faces: 0 unless the layer is a driven solid.
};

// z - H: negative in the water.
double ComputeDistanceBelowWaterTop(Vec3 position, const void* context) {
  return position.z - static_cast<const RestGeometry*>(context)->water_top_height;
}

// The domain sides and floor, and the snow layer as the half space below its top: negative inside the layer.
double ComputeDistanceToWallsAndSnow(Vec3 position, const void* context) {
  const RestGeometry& layout = *static_cast<const RestGeometry*>(context);
  return std::min(DistanceToOpenTopBox(position, &layout.box), position.z - layout.snow_top_height);
}

// The velocity of the snow's top faces: `snow_velocity` on the Z faces of the layer's top plane inside the domain
// sides.
double ComputeSnowTopVelocity(Vec3 face_position, Axis axis, const void* context) {
  const RestGeometry& layout = *static_cast<const RestGeometry*>(context);
  const bool is_snow_top_face = axis == Axis::kZ && std::abs(face_position.z - layout.snow_top_height) < 1e-9
      && face_position.x > layout.box.low_corner.x && face_position.x < layout.box.high_corner.x
      && face_position.y > layout.box.low_corner.y && face_position.y < layout.box.high_corner.y;
  return is_snow_top_face ? layout.snow_velocity : 0.0;
}

RestGeometry BuildRestGeometry(double snow_velocity) {
  const double width = kRestCellCount.x * kRestCellWidth;
  return {
      .box =
          {
              .low_corner = {.x = 0.0, .y = 0.0, .z = 0.0},
              .high_corner = {.x = width, .y = width, .z = kRestCellCount.z * kRestCellWidth},
          },
      .snow_top_height = kSnowTopHeight,
      .water_top_height = kWaterTopHeight,
      .snow_velocity = snow_velocity,
  };
}

// The scene of 4 x 4 x 8 cells of 0.05 m: water from the layer's top at z 0.1 m to z 0.3 m, over a solid half space
// below z 0.1 m, in domain sides. `layout` must outlive the scene's building only.
std::unique_ptr<EquationScene> BuildRestScene(const RestGeometry& layout) {
  auto test_grid = BuildBoxGrid(RunOn::kCpu, {.x = 0.0, .y = 0.0, .z = 0.0}, kRestCellWidth, kRestCellCount);
  EXPECT_TRUE(test_grid.has_value());
  if (!test_grid.has_value()) {
    return nullptr;
  }
  auto scene = BuildEquationSceneFromFunctions(
      std::move(*test_grid),
      {
          .distance_to_surface = ComputeDistanceBelowWaterTop,
          .surface_context = &layout,
          .distance_to_solid = ComputeDistanceToWallsAndSnow,
          .solid_normal_velocity = ComputeSnowTopVelocity,
          .solid_context = &layout,
      },
      {.max_blocking_material_faces = kRestFaceCount}
  );
  EXPECT_TRUE(scene.has_value());
  return scene.has_value() ? std::move(*scene) : nullptr;
}

// The numbers of the water-on-snow scenes, each from the setup above, and the layer's state.
struct RestSetup {
  double face_area = 0;  // m2: A = w^2.
  double face_mass = 0;  // kg: m_s = 300 w^3.
  double water_depth = 0;  // m: h_w = H - z_top.
  double lowest_cell_depth = 0;  // m: H - the centre height of the lowest water cell.
  double added_mass = 0;  // kg: M = rho A (H - z of the lowest cell centre).
  double lowest_cell_pressure = 0;  // Pa: p_1 = rho g (H - z of the lowest cell centre).
  double equilibrium_extension = 0;  // m: x*.
  double angular_frequency = 0;  // 1/s: omega = sqrt(k / (m_s + M)).
};

RestSetup ComputeRestSetup() {
  RestSetup setup;
  // A = w^2 = 0.05^2 = 0.0025 m2.
  setup.face_area = kRestCellWidth * kRestCellWidth;
  // m_s = 300 kg/m3 x w^3 = 300 x 1.25e-4 = 0.0375 kg.
  setup.face_mass = kSnowDensity * kRestCellWidth * kRestCellWidth * kRestCellWidth;
  // h_w = H - z_top = 0.3 - 0.1 = 0.2 m.
  setup.water_depth = kWaterTopHeight - kSnowTopHeight;
  // The lowest water cell has its centre half a cell width above the layer: z = 0.125 m, so H - z = 0.175 m.
  setup.lowest_cell_depth = kWaterTopHeight - (kSnowTopHeight + (0.5 * kRestCellWidth));
  // M = rho A (H - z) = 1000 x 0.0025 x 0.175 = 0.4375 kg: the liquid column above one face moves with it.
  setup.added_mass = kWaterDensity * setup.face_area * setup.lowest_cell_depth;
  // p_1 = rho g (H - z) = 1000 x 9.81 x 0.175 = 1716.75 Pa.
  setup.lowest_cell_pressure = kWaterDensity * kGravity * setup.lowest_cell_depth;
  // x* = -(A p_1 + m_s g) / k = -(0.0025 x 1716.75 + 0.0375 x 9.81) / 475 N/m: spring force = weight + push.
  setup.equilibrium_extension =
      -((setup.face_area * setup.lowest_cell_pressure) + (setup.face_mass * kGravity)) / kSpringStiffness;
  // omega = sqrt(k / (m_s + M)) = sqrt(475 / 0.475) = 31.6 1/s.
  setup.angular_frequency = std::sqrt(kSpringStiffness / (setup.face_mass + setup.added_mass));
  return setup;
}

// The largest value of `values`, 0 for none.
double FindLargest(const std::vector<double>& values) {
  double largest = 0.0;
  for (const double value : values) {
    largest = std::max(largest, value);
  }
  return largest;
}

// The largest value of `values` at the indexes [first, last).
double FindLargestIn(const std::vector<double>& values, std::size_t first, std::size_t last) {
  double largest = 0.0;
  for (std::size_t index = first; index < last && index < values.size(); ++index) {
    largest = std::max(largest, values[index]);
  }
  return largest;
}

// The mean of `values` at the indexes [first, last).
double ComputeMeanIn(const std::vector<double>& values, std::size_t first, std::size_t last) {
  double sum = 0.0;
  for (std::size_t index = first; index < last; ++index) {
    sum += values[index];
  }
  return sum / static_cast<double>(last - first);
}

// A column of liquid: the cells' width and the column's depth in m, and the step in s.
struct LiquidColumn {
  double cell_width = 0;
  double depth = 0;
  double step_duration = 0;
};

// The largest pressure error, in Pa, that a solve stopped at the volume error limit can leave in the cell at the
// bottom of `depth` metres of liquid in cells of `cell_width` metres: a velocity error of limit x cell width (1/s x
// m) on each piece of the column, each worth rho x pressure distance / dt of pressure.
double ComputePressureBound(const LiquidColumn& column) {
  const double velocity_bound = kDefaultSettings.max_volume_error_rate * column.cell_width;  // m/s.
  return velocity_bound * kWaterDensity * column.depth / column.step_duration;
}

// A range of steps, first to last, counted from 1.
struct StepRange {
  std::size_t first = 0;
  std::size_t last = 0;
};

// The ratio of each velocity difference to the one before: for step n, (u_n+1 - u_n) / (u_n - u_n-1), where
// velocity_history[n] is the velocity after n steps (entry 0 is the start). Steps `steps`, which must have u_n+1 in the
// history.
std::vector<double> ComputeGrowthRatios(const std::vector<double>& velocity_history, StepRange steps) {
  std::vector<double> ratios;
  for (std::size_t step = steps.first; step <= steps.last && step + 1 < velocity_history.size(); ++step) {
    const double difference = velocity_history[step] - velocity_history[step - 1];
    const double next_difference = velocity_history[step + 1] - velocity_history[step];
    ratios.push_back(next_difference / difference);
  }
  return ratios;
}

// What a run of coupled steps recorded, one entry per step.
struct CoupledRun {
  bool ok = false;
  std::vector<double> extension_error;  // m: the largest |x - x*| over the faces.
  std::vector<double> mean_extension;  // m: the mean of x over the faces.
  std::vector<double> face_spread;  // m: the largest |x of a face - x of the first face|.
  std::vector<double> layer_top_pressure;  // Pa: 1.5 p(z 0.125) - 0.5 p(z 0.175).
  // 1: the largest |m_s (u_after - u_before) / (dt A) + p| / p over the faces, p the solved pressure of the cell above.
  std::vector<double> push_relative_error;
  std::vector<double> push_error;  // Pa: the largest |m_s (u_after - u_before) / (dt A) + p_1| over the faces.
};

// What a run of water-on-snow steps starts from and how long it lasts.
struct RestRunSettings {
  double start_offset = 0;  // m: the start's extension minus x*.
  double step_duration = 0;  // s.
  int step_count = 0;
};

// Runs `settings.step_count` coupled steps of the water-on-snow scene from rest at x* + `settings.start_offset`. Each
// step: the layer's velocity before pressure is its velocity after the last solve plus dt (-k x - m_s g) / m_s; the
// solve gives the pressure and the layer's velocity after pressure; then x gains dt times that velocity.
CoupledRun BuildCoupledRestRun(const RestSetup& setup, const RestRunSettings& settings) {
  CoupledRun run;
  const RestGeometry layout = BuildRestGeometry(0.0);
  std::unique_ptr<EquationScene> scene = BuildRestScene(layout);
  if (scene == nullptr) {
    return run;
  }
  const grid::StaggeredGrid& staggered_grid = scene->test_grid.grid;
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  std::vector<BlockingMaterialFace> faces =
      BuildBlockingMaterialFacesForTest(staggered_grid, scene->geometry, setup.face_mass, 0.0);
  EXPECT_EQ(faces.size(), kRestFaceCount);
  std::unique_ptr<SolveOutputs> outputs = BuildSolveOutputs(staggered_grid, faces.size());
  const std::uint32_t lowest_cell = FindCellPlaceAt(staggered_grid, {.x = 0.025, .y = 0.025, .z = 0.125});
  const std::uint32_t second_cell = FindCellPlaceAt(staggered_grid, {.x = 0.025, .y = 0.025, .z = 0.175});
  EXPECT_NE(lowest_cell, grid::kNoIndex);
  EXPECT_NE(second_cell, grid::kNoIndex);
  if (faces.size() != kRestFaceCount || outputs == nullptr || lowest_cell == grid::kNoIndex
      || second_cell == grid::kNoIndex) {
    return run;
  }
  std::vector<double> extension(faces.size(), setup.equilibrium_extension + settings.start_offset);
  std::vector<double> snow_velocity(faces.size(), 0.0);  // m/s along +z, after the last solve.
  std::vector<double> carried_velocity;  // Empty: the liquid starts at rest.
  for (int step = 0; step < settings.step_count; ++step) {
    ApplyGravityToVelocity(*scene, carried_velocity, settings.step_duration);
    std::vector<double> velocity_before(faces.size());
    for (std::size_t face = 0; face < faces.size(); ++face) {
      const double acceleration =
          ((-kSpringStiffness * extension[face]) - (setup.face_mass * kGravity)) / setup.face_mass;
      velocity_before[face] = snow_velocity[face] + (settings.step_duration * acceleration);
      faces[face].velocity_before_pressure = velocity_before[face];
    }
    const StepSolution solution = SolveStep(*scene, faces, settings.step_duration, *outputs);
    if (!solution.solved) {
      return run;
    }
    double push_error = 0.0;
    double push_relative_error = 0.0;
    double extension_error = 0.0;
    double face_spread = 0.0;
    double mean_extension = 0.0;
    for (std::size_t face = 0; face < faces.size(); ++face) {
      const double velocity_after = outputs->material_velocity[face];
      const double push_per_area =
          setup.face_mass * (velocity_after - velocity_before[face]) / (settings.step_duration * setup.face_area);
      const grid::CellPlaceIndex cell_above = grid::FindCellHigh(tables, faces[face].face_piece_index);
      const double solved_pressure = outputs->pressure.values.data()[cell_above.value];
      push_error = std::max(push_error, std::abs(push_per_area + setup.lowest_cell_pressure));
      push_relative_error = std::max(push_relative_error, std::abs(push_per_area + solved_pressure) / solved_pressure);
      snow_velocity[face] = velocity_after;
      extension[face] += settings.step_duration * velocity_after;
      extension_error = std::max(extension_error, std::abs(extension[face] - setup.equilibrium_extension));
      face_spread = std::max(face_spread, std::abs(extension[face] - extension[0]));
      mean_extension += extension[face] / static_cast<double>(faces.size());
    }
    const double lowest_pressure = outputs->pressure.values.data()[lowest_cell];
    const double second_pressure = outputs->pressure.values.data()[second_cell];
    run.extension_error.push_back(extension_error);
    run.mean_extension.push_back(mean_extension);
    run.face_spread.push_back(face_spread);
    run.layer_top_pressure.push_back((1.5 * lowest_pressure) - (0.5 * second_pressure));
    run.push_relative_error.push_back(push_relative_error);
    run.push_error.push_back(push_error);
    carried_velocity = CopyConnectionVelocity(staggered_grid, *outputs, solution);
  }
  run.ok = true;
  return run;
}

// The layer's velocity in m/s before the first lagged step (0) and after each step.
struct LaggedRun {
  bool ok = false;
  std::vector<double> velocity_history;
};

// Runs `settings.step_count` lagged steps from x* + `settings.start_offset` at rest, with steps of
// `settings.step_duration`. The layer is a
// driven solid: the liquid is solved with the layer moving at the velocity of the step's start, and only then the
// layer's velocity takes the spring, the weight and the push -dt A p / m_s of the pressure of the cell above it.
LaggedRun BuildLaggedRestRun(const RestSetup& setup, const RestRunSettings& settings) {
  LaggedRun run;
  run.velocity_history.push_back(0.0);
  double extension = setup.equilibrium_extension + settings.start_offset;
  double snow_velocity = 0.0;
  std::vector<double> carried_velocity;
  for (int step = 0; step < settings.step_count; ++step) {
    const RestGeometry layout = BuildRestGeometry(snow_velocity);
    std::unique_ptr<EquationScene> scene = BuildRestScene(layout);
    if (scene == nullptr) {
      return run;
    }
    const grid::StaggeredGrid& staggered_grid = scene->test_grid.grid;
    std::unique_ptr<SolveOutputs> outputs = BuildSolveOutputs(staggered_grid, 0);
    const std::uint32_t lowest_cell = FindCellPlaceAt(staggered_grid, {.x = 0.025, .y = 0.025, .z = 0.125});
    if (outputs == nullptr || lowest_cell == grid::kNoIndex) {
      return run;
    }
    ApplyGravityToVelocity(*scene, carried_velocity, settings.step_duration);
    const StepSolution solution = SolveStep(*scene, {}, settings.step_duration, *outputs);
    if (!solution.solved) {
      return run;
    }
    carried_velocity = CopyConnectionVelocity(staggered_grid, *outputs, solution);
    const double pressure = outputs->pressure.values.data()[lowest_cell];
    const double acceleration =
        ((-kSpringStiffness * extension) - (setup.face_mass * kGravity) - (setup.face_area * pressure))
        / setup.face_mass;
    snow_velocity += settings.step_duration * acceleration;
    extension += settings.step_duration * snow_velocity;
    run.velocity_history.push_back(snow_velocity);
  }
  run.ok = true;
  return run;
}

// ---- A snow layer floating on a bath ----

constexpr double kBathCellWidth = 0.025;  // m.
constexpr grid::CellCoord kBathCellCount{.x = 16, .y = 2, .z = 12};
constexpr double kBathStepDuration = 0.01;  // s.
constexpr double kLayerDensity = 200.0;  // kg/m3.
constexpr double kLayerThickness = 0.1;  // m: t.
constexpr double kLayerLength = 0.2;  // m: the layer covers x in [0, 0.2].
// m: the depth of the water under the layer (z_b) plus the depth of the free water beside it (h_r). The layer and the
// free surface each cover half of the bath's 0.4 m, so the volume of the water fixes this sum: 2 x 0.1475 m.
constexpr double kBathDepthSum = 0.295;
constexpr std::size_t kLayerFaceCount = 16;  // The layer covers 8 x 2 cells.

// The context of the bath scene's two distance functions.
struct BathGeometry {
  contact::DomainBox box;  // The domain sides and floor.
  double layer_bottom_height = 0;  // m: z_b.
  double free_surface_height = 0;  // m: h_r.
  // m/s along +z of the layer's face of each column, index x + 8 y: empty unless the layer is a driven solid.
  std::span<const double> layer_velocity;
};

// z - h_r: the flat free surface, which passes through the layer; negative below it.
double ComputeDistanceBelowFreeSurface(Vec3 position, const void* context) {
  return position.z - static_cast<const BathGeometry*>(context)->free_surface_height;
}

// The domain sides and floor, and the layer as a box: negative inside it.
double ComputeDistanceToWallsAndLayer(Vec3 position, const void* context) {
  const BathGeometry& layout = *static_cast<const BathGeometry*>(context);
  const double beyond_end = position.x - kLayerLength;
  const double below_layer = layout.layer_bottom_height - position.z;
  const double above_layer = position.z - (layout.layer_bottom_height + kLayerThickness);
  const double to_layer = std::max({beyond_end, below_layer, above_layer});
  return std::min(DistanceToOpenTopBox(position, &layout.box), to_layer);
}

// `layer_velocity` on the layer's own Z faces, 0 elsewhere. The layer's faces are the Z faces over its length whose
// height lies in (z_b - w, z_b + t]: from the top of the cell below the one that holds its bottom up to its top. The
// floor's faces at z = 0 are outside that range and stay at rest.
double ComputeLayerFaceVelocity(Vec3 face_position, Axis axis, const void* context) {
  const BathGeometry& layout = *static_cast<const BathGeometry*>(context);
  const double lowest_layer_face_height = layout.layer_bottom_height - kBathCellWidth;  // m: z_b - w, excluded.
  const double highest_layer_face_height = layout.layer_bottom_height + kLayerThickness;  // m: z_b + t.
  const bool is_layer_face = axis == Axis::kZ && face_position.x > 0.0 && face_position.x < kLayerLength
      && face_position.y > 0.0 && face_position.y < kBathCellCount.y * kBathCellWidth
      && face_position.z > lowest_layer_face_height && face_position.z <= highest_layer_face_height;
  if (!is_layer_face || layout.layer_velocity.empty()) {
    return 0.0;
  }
  const auto column_x = static_cast<std::size_t>(face_position.x / kBathCellWidth);
  const auto column_y = static_cast<std::size_t>(face_position.y / kBathCellWidth);
  return layout.layer_velocity[column_x + (8 * column_y)];
}

BathGeometry
BuildBathGeometry(double layer_bottom_height, double free_surface_height, std::span<const double> layer_velocity) {
  const Vec3 high_corner = {
      .x = kBathCellCount.x * kBathCellWidth,
      .y = kBathCellCount.y * kBathCellWidth,
      .z = kBathCellCount.z * kBathCellWidth,
  };
  return {
      .box = {.low_corner = {.x = 0.0, .y = 0.0, .z = 0.0}, .high_corner = high_corner},
      .layer_bottom_height = layer_bottom_height,
      .free_surface_height = free_surface_height,
      .layer_velocity = layer_velocity,
  };
}

std::unique_ptr<EquationScene> BuildBathScene(const BathGeometry& layout) {
  auto test_grid = BuildBoxGrid(RunOn::kCpu, {.x = 0.0, .y = 0.0, .z = 0.0}, kBathCellWidth, kBathCellCount);
  EXPECT_TRUE(test_grid.has_value());
  if (!test_grid.has_value()) {
    return nullptr;
  }
  auto scene = BuildEquationSceneFromFunctions(
      std::move(*test_grid),
      {
          .distance_to_surface = ComputeDistanceBelowFreeSurface,
          .surface_context = &layout,
          .distance_to_solid = ComputeDistanceToWallsAndLayer,
          .solid_normal_velocity = ComputeLayerFaceVelocity,
          .solid_context = &layout,
      },
      {.max_blocking_material_faces = kLayerFaceCount}
  );
  EXPECT_TRUE(scene.has_value());
  return scene.has_value() ? std::move(*scene) : nullptr;
}

// The numbers of the floating scenes, each from the setup above.
struct BathSetup {
  double face_area = 0;  // m2: A = w^2.
  double face_mass = 0;  // kg: m = rho_s A t.
  double displaced_depth = 0;  // m: m / (rho A) = (rho_s / rho) t.
  double equilibrium_bottom_height = 0;  // m: z_b*.
  double equilibrium_surface_height = 0;  // m: h_r*.
  double bottom_cell_centre_height = 0;  // m: z_c, the centre of the cell that holds the layer's bottom.
};

BathSetup ComputeBathSetup() {
  BathSetup setup;
  // A = w^2 = 0.025^2 = 6.25e-4 m2.
  setup.face_area = kBathCellWidth * kBathCellWidth;
  // m = 200 kg/m3 x A x t = 200 x 6.25e-4 x 0.1 = 0.0125 kg for one face.
  setup.face_mass = kLayerDensity * setup.face_area * kLayerThickness;
  // The layer floats when the pressure under it carries its weight: rho g (h_r - z_b) A = m g, so h_r - z_b = m / (rho
  // A) = (200 / 1000) x 0.1 = 0.02 m, 0.2 t.
  setup.displaced_depth = setup.face_mass / (kWaterDensity * setup.face_area);
  // With z_b + h_r = 0.295 m: z_b* = (0.295 - 0.02) / 2 = 0.1375 m and h_r* = (0.295 + 0.02) / 2 = 0.1575 m.
  setup.equilibrium_bottom_height = 0.5 * (kBathDepthSum - setup.displaced_depth);
  setup.equilibrium_surface_height = 0.5 * (kBathDepthSum + setup.displaced_depth);
  // The layer's bottom lies in the sixth layer of cells (z in [0.125, 0.15]), whose centre is at 0.1375 m.
  setup.bottom_cell_centre_height = 5.5 * kBathCellWidth;
  return setup;
}

// m: the most that one solve stopped at the volume error limit can change z_b + h_r. The limit allows a volume error
// of max_volume_error_rate x the water's volume, over the step, spread over the area of one side of the bath.
double ComputeVolumeLimitHeight() {
  const double bath_width = kBathCellCount.y * kBathCellWidth;  // m.
  const double water_volume = kBathCellCount.x * kBathCellWidth * bath_width * (0.5 * kBathDepthSum);  // m3.
  const double side_area = kLayerLength * bath_width;  // m2.
  return kDefaultSettings.max_volume_error_rate * water_volume * kBathStepDuration / side_area;
}

// What a run of floating steps recorded, per step.
struct FloatingRun {
  bool ok = false;
  std::vector<double> bottom_height;  // m: the mean z_b after the step.
  std::vector<double> surface_height;  // m: h_r after the step.
  std::vector<double> bottom_cell_pressure;  // Pa: the pressure of the cell that holds the layer's bottom.
  std::vector<double> face_spread;  // m: the largest |z_b of a face - the mean z_b| after the step.
};

// What a run of floating steps starts from and how long it lasts. A lagged run takes the free surface from the volume
// sum, so it leaves out `start_surface_height`.
struct BathRunSettings {
  double start_bottom_height = 0;  // m: z_b.
  double start_surface_height = 0;  // m: h_r.
  double step_duration = 0;  // s.
  int step_count = 0;
};

// Runs `settings.step_count` coupled steps of the floating layer from rest at z_b and h_r of `settings`. Each step
// rebuilds the snapshot from the layer's bottom and the free surface, adds gravity to the layer's velocity before
// pressure, solves, then moves the layer by dt times its velocity after pressure and the free surface by dt times the
// mean velocity after pressure of the liquid-to-air pieces over the free water.
FloatingRun BuildCoupledBathRun(const BathSetup& setup, const BathRunSettings& settings) {
  FloatingRun run;
  std::vector<double> layer_bottom(kLayerFaceCount, settings.start_bottom_height);
  std::vector<double> layer_velocity(kLayerFaceCount, 0.0);
  double free_surface = settings.start_surface_height;
  std::vector<double> carried_velocity;
  std::vector<std::uint32_t> surface_pieces;  // The face places on the free surface, found with the first scene.
  for (int step = 0; step < settings.step_count; ++step) {
    // The layer is one body, so the scene's geometry takes one z_b: the mean of the 16 faces. The faces are free to
    // drift apart: the geometry follows only the mean, so the 15 modes of the faces that are not uniform have no
    // restoring force, and each step's solve error (a face velocity error of at most dt A dp / m, about 3.9e-6 m/s)
    // adds up without bound.
    double mean_bottom = 0.0;
    for (const double bottom : layer_bottom) {
      mean_bottom += bottom / static_cast<double>(layer_bottom.size());
    }
    const BathGeometry layout = BuildBathGeometry(mean_bottom, free_surface, {});
    std::unique_ptr<EquationScene> scene = BuildBathScene(layout);
    if (scene == nullptr) {
      return run;
    }
    const grid::StaggeredGrid& staggered_grid = scene->test_grid.grid;
    std::vector<BlockingMaterialFace> faces =
        BuildBlockingMaterialFacesForTest(staggered_grid, scene->geometry, setup.face_mass, 0.0);
    EXPECT_EQ(faces.size(), kLayerFaceCount);
    if (faces.size() != kLayerFaceCount) {
      return run;
    }
    std::unique_ptr<SolveOutputs> outputs = BuildSolveOutputs(staggered_grid, faces.size());
    const std::uint32_t bottom_cell =
        FindCellPlaceAt(staggered_grid, {.x = 0.0125, .y = 0.0125, .z = setup.bottom_cell_centre_height});
    if (outputs == nullptr || bottom_cell == grid::kNoIndex) {
      return run;
    }
    if (surface_pieces.empty()) {
      const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
      for (std::size_t place = 0; place < ComputeFacePlaceCount(staggered_grid); ++place) {
        const grid::FacePlaceIndex face{static_cast<std::uint32_t>(place)};
        if (tables.face_piece_kinds[place] != grid::FacePieceKind::kBetweenCells || grid::ToAxis(face) != Axis::kZ) {
          continue;
        }
        const Vec3 position = grid::ComputeFacePosition(tables, face);
        if (position.x > kLayerLength && std::abs(position.z - (6.0 * kBathCellWidth)) < 1e-9) {
          surface_pieces.push_back(face.value);
        }
      }
      EXPECT_EQ(surface_pieces.size(), kLayerFaceCount);
    }
    ApplyGravityToVelocity(*scene, carried_velocity, settings.step_duration);
    for (std::size_t face = 0; face < faces.size(); ++face) {
      faces[face].velocity_before_pressure = layer_velocity[face] - (kGravity * settings.step_duration);
    }
    const StepSolution solution = SolveStep(*scene, faces, settings.step_duration, *outputs);
    if (!solution.solved) {
      return run;
    }
    double mean_after_bottom = 0.0;
    for (std::size_t face = 0; face < faces.size(); ++face) {
      layer_velocity[face] = outputs->material_velocity[face];
      layer_bottom[face] += settings.step_duration * layer_velocity[face];
      mean_after_bottom += layer_bottom[face] / static_cast<double>(faces.size());
    }
    double largest_spread = 0.0;
    for (const double bottom : layer_bottom) {
      largest_spread = std::max(largest_spread, std::abs(bottom - mean_after_bottom));
    }
    run.face_spread.push_back(largest_spread);
    double surface_velocity = 0.0;
    for (const std::uint32_t piece : surface_pieces) {
      surface_velocity += outputs->velocity.values.data()[piece] / static_cast<double>(surface_pieces.size());
    }
    free_surface += settings.step_duration * surface_velocity;
    run.bottom_height.push_back(mean_after_bottom);
    run.surface_height.push_back(free_surface);
    run.bottom_cell_pressure.push_back(outputs->pressure.values.data()[bottom_cell]);
    carried_velocity = CopyConnectionVelocity(staggered_grid, *outputs, solution);
  }
  run.ok = true;
  return run;
}

// What a run of lagged floating steps recorded.
struct LaggedBathRun {
  bool ok = false;
  std::vector<double> velocity_history;  // m/s: the mean layer velocity before the first step (0) and after each.
};

// Runs `settings.step_count` lagged steps of the floating layer from rest at z_b = `settings.start_bottom_height` with
// the free surface at the height that keeps z_b + h_r = 0.295 m. The layer is driven: each face moves at its velocity
// of the step's start while the liquid is solved, and only then takes the weight and the push dt A p / m of the
// pressure of the cell that holds its bottom.
LaggedBathRun BuildLaggedBathRun(const BathSetup& setup, const BathRunSettings& settings) {
  LaggedBathRun run;
  run.velocity_history.push_back(0.0);
  double layer_bottom = settings.start_bottom_height;
  std::vector<double> layer_velocity(kLayerFaceCount, 0.0);
  std::vector<double> carried_velocity;
  for (int step = 0; step < settings.step_count; ++step) {
    const BathGeometry layout = BuildBathGeometry(layer_bottom, kBathDepthSum - layer_bottom, layer_velocity);
    std::unique_ptr<EquationScene> scene = BuildBathScene(layout);
    if (scene == nullptr) {
      return run;
    }
    const grid::StaggeredGrid& staggered_grid = scene->test_grid.grid;
    std::unique_ptr<SolveOutputs> outputs = BuildSolveOutputs(staggered_grid, 0);
    if (outputs == nullptr) {
      return run;
    }
    ApplyGravityToVelocity(*scene, carried_velocity, settings.step_duration);
    const StepSolution solution = SolveStep(*scene, {}, settings.step_duration, *outputs);
    if (!solution.solved) {
      return run;
    }
    carried_velocity = CopyConnectionVelocity(staggered_grid, *outputs, solution);
    double mean_velocity = 0.0;
    for (std::size_t column = 0; column < kLayerFaceCount; ++column) {
      const std::size_t column_x = column % 8;
      const std::size_t column_y = column / 8;
      const double centre_x = (static_cast<double>(column_x) + 0.5) * kBathCellWidth;
      const double centre_y = (static_cast<double>(column_y) + 0.5) * kBathCellWidth;
      const std::uint32_t cell =
          FindCellPlaceAt(staggered_grid, {.x = centre_x, .y = centre_y, .z = setup.bottom_cell_centre_height});
      if (cell == grid::kNoIndex) {
        return run;
      }
      const double pressure = outputs->pressure.values.data()[cell];
      layer_velocity[column] += settings.step_duration * (-kGravity + (setup.face_area * pressure / setup.face_mass));
      mean_velocity += layer_velocity[column] / static_cast<double>(kLayerFaceCount);
    }
    layer_bottom += settings.step_duration * mean_velocity;
    run.velocity_history.push_back(mean_velocity);
  }
  run.ok = true;
  return run;
}

// ---- The tests ----

constexpr double kRestExtensionTolerance = 1.3e-7;  // m.
constexpr double kPushRelativeTolerance = 1e-9;  // 1.

TEST(PressureScene, WaterOnSnowLayer_InterfaceHoldsAndCarriesTheWeight) {
  const RestSetup setup = ComputeRestSetup();
  // The scheme is the symplectic Euler of a spring of angular frequency omega, stable for omega dt < 2.
  EXPECT_LT(setup.angular_frequency * kRestStepDuration, 2.0);
  const CoupledRun run = BuildCoupledRestRun(
      setup,
      {.start_offset = 0.0, .step_duration = kRestStepDuration, .step_count = kRestStepCount}
  );
  ASSERT_TRUE(run.ok);
  ASSERT_EQ(run.mean_extension.size(), static_cast<std::size_t>(kRestStepCount));
  const double pressure_bound = ComputePressureBound(
      {.cell_width = kRestCellWidth, .depth = setup.water_depth, .step_duration = kRestStepDuration}
  );
  // The layer stays at x*, each face, each step, and its mean does not drift between the first and the last steps.
  EXPECT_LE(FindLargest(run.extension_error), kRestExtensionTolerance);
  EXPECT_LE(FindLargest(run.face_spread), kRestExtensionTolerance);
  EXPECT_NEAR(
      ComputeMeanIn(run.mean_extension, 0, 100),
      ComputeMeanIn(run.mean_extension, 400, 500),
      kRestExtensionTolerance
  );
  // The pressure at the layer top, 1.5 p(z 0.125) - 0.5 p(z 0.175), is rho g h_w: the extrapolation to z 0.1 m.
  const double layer_top_pressure = kWaterDensity * kGravity * setup.water_depth;  // 1000 x 9.81 x 0.2 = 1962 Pa.
  double largest_layer_top_error = 0.0;
  for (const double pressure : run.layer_top_pressure) {
    largest_layer_top_error = std::max(largest_layer_top_error, std::abs(pressure - layer_top_pressure));
  }
  EXPECT_LE(largest_layer_top_error, 2.0 * pressure_bound);
  // The push per area on the layer is the pressure of the cell above it, whatever the solve found, and p_1 within the
  // pressure bound.
  EXPECT_LE(FindLargest(run.push_relative_error), kPushRelativeTolerance);
  EXPECT_LE(FindLargest(run.push_error), pressure_bound);
}

TEST(PressureScene, LightSnowLayer_StableWhereLagGrows) {
  const RestSetup setup = ComputeRestSetup();
  // m_s / M = 0.0375 / 0.4375 = 0.0857: the liquid above a face weighs 11.67 times what the face does.
  const double added_mass_ratio = setup.added_mass / setup.face_mass;
  const double start_offset = 0.1 * kRestCellWidth;
  const CoupledRun run = BuildCoupledRestRun(
      setup,
      {.start_offset = start_offset, .step_duration = kRestStepDuration, .step_count = kRestStepCount}
  );
  ASSERT_TRUE(run.ok);
  ASSERT_EQ(run.extension_error.size(), static_cast<std::size_t>(kRestStepCount));
  // The coupled scheme keeps the start amplitude 0.1 w, to 2 %, in steps 401 to 500.
  EXPECT_LE(FindLargestIn(run.extension_error, 400, 500), 1.02 * start_offset);
  // The lagged scheme multiplies each velocity difference by -M / m_s per step when dt is small, and grows by at least
  // 5 when dt is 0.01 s.
  const LaggedRun small_step = BuildLaggedRestRun(
      setup,
      {.start_offset = start_offset, .step_duration = 0.1 * kRestStepDuration, .step_count = 6}
  );
  const LaggedRun long_step =
      BuildLaggedRestRun(setup, {.start_offset = start_offset, .step_duration = kRestStepDuration, .step_count = 6});
  ASSERT_TRUE(small_step.ok);
  ASSERT_TRUE(long_step.ok);
  const std::vector<double> small_ratios = ComputeGrowthRatios(small_step.velocity_history, {.first = 2, .last = 5});
  const std::vector<double> long_ratios = ComputeGrowthRatios(long_step.velocity_history, {.first = 2, .last = 5});
  ASSERT_EQ(small_ratios.size(), 4U);
  ASSERT_EQ(long_ratios.size(), 4U);
  for (const double ratio : small_ratios) {
    EXPECT_NEAR(ratio, -added_mass_ratio, 0.01 * added_mass_ratio);
  }
  for (const double ratio : long_ratios) {
    EXPECT_LE(ratio, -5.0);
  }
}

TEST(PressureScene, FloatingSnowLayer_FloatsAtDisplacedDepth) {
  const BathSetup setup = ComputeBathSetup();
  const double bound = 1e-6 * kBathCellWidth;  // m.
  const FloatingRun run = BuildCoupledBathRun(
      setup,
      {
          .start_bottom_height = setup.equilibrium_bottom_height,
          .start_surface_height = setup.equilibrium_surface_height,
          .step_duration = kBathStepDuration,
          .step_count = 300,
      }
  );
  ASSERT_TRUE(run.ok);
  ASSERT_EQ(run.bottom_height.size(), 300U);
  // The layer's bottom stays at z_b*, and the free surface above the cell centre z_c stays 0.2 t high.
  const double displaced_depth = kLayerDensity / kWaterDensity * kLayerThickness;  // 0.2 t = 0.02 m.
  const double pressure_bound = ComputePressureBound(
      {.cell_width = kBathCellWidth, .depth = setup.equilibrium_surface_height, .step_duration = kBathStepDuration}
  );
  const double volume_limit_height = ComputeVolumeLimitHeight();
  double largest_bottom_error = 0.0;
  double largest_depth_error = 0.0;
  double largest_pressure_error = 0.0;
  double largest_volume_excess = 0.0;
  for (std::size_t step = 0; step < run.bottom_height.size(); ++step) {
    largest_bottom_error =
        std::max(largest_bottom_error, std::abs(run.bottom_height[step] - setup.equilibrium_bottom_height));
    const double surface_above_centre = run.surface_height[step] - setup.bottom_cell_centre_height;
    largest_depth_error = std::max(largest_depth_error, std::abs(surface_above_centre - displaced_depth));
    const double hydrostatic_pressure = kWaterDensity * kGravity * surface_above_centre;
    largest_pressure_error =
        std::max(largest_pressure_error, std::abs(run.bottom_cell_pressure[step] - hydrostatic_pressure));
    const double depth_sum_error = std::abs(run.bottom_height[step] + run.surface_height[step] - kBathDepthSum);
    largest_volume_excess =
        std::max(largest_volume_excess, depth_sum_error - (static_cast<double>(step + 1) * volume_limit_height));
  }
  EXPECT_LE(largest_bottom_error, bound);
  EXPECT_LE(largest_depth_error, bound);
  EXPECT_LE(largest_pressure_error, pressure_bound);
  EXPECT_LE(largest_volume_excess, 0.0);
  // The faces drift apart by the solve error that nothing restores (see the mean z_b in the run): 1.95e-7 m measured
  // over the 300 steps (8e-6 w), well below what 300 steps of the largest error could add up to (3.9e-6 m/s x 0.01 s x
  // 300 = 1.2e-5 m). The bound of 1e-6 m is 5 times the measured spread and a twelfth of that worst case.
  EXPECT_LE(FindLargest(run.face_spread), 1e-6);  // m.
}

TEST(PressureScene, FloatingSnowLayer_OscillationDoesNotGrowWhereLagGrows) {
  const BathSetup setup = ComputeBathSetup();
  const double start_offset = 0.2 * kBathCellWidth;  // m.
  const FloatingRun run = BuildCoupledBathRun(
      setup,
      {
          .start_bottom_height = setup.equilibrium_bottom_height - start_offset,
          .start_surface_height = setup.equilibrium_surface_height + start_offset,
          .step_duration = kBathStepDuration,
          .step_count = 500,
      }
  );
  ASSERT_TRUE(run.ok);
  ASSERT_EQ(run.bottom_height.size(), 500U);
  std::vector<double> bottom_error;
  bottom_error.reserve(run.bottom_height.size());
  for (const double bottom : run.bottom_height) {
    bottom_error.push_back(std::abs(bottom - setup.equilibrium_bottom_height));
  }
  // The amplitude of the last 100 steps stays within 2 % of the start's, and the layer swings about z_b*.
  EXPECT_LE(FindLargestIn(bottom_error, 400, 500), 1.02 * start_offset);
  EXPECT_NEAR(ComputeMeanIn(run.bottom_height, 200, 500), setup.equilibrium_bottom_height, 0.03 * kBathCellWidth);
  // The lagged scheme at 0.001 s multiplies each velocity difference by about -13 per step (measured -13.33, -13.29,
  // -13.32, -13.23 in steps 2 to 5). The pressure under the layer follows the layer's velocity change with an added
  // mass of about 13 times the layer's: the liquid under it must leave sideways as the layer moves.
  // The ratio does not depend on the start offset, but the travel in step 5 scales with that offset times the squared
  // step, so a small offset keeps the layer within a cell (6e-4 m in step 5).
  const double lagged_start_offset = 0.002 * kBathCellWidth;  // m.
  const LaggedBathRun lagged = BuildLaggedBathRun(
      setup,
      {
          .start_bottom_height = setup.equilibrium_bottom_height - lagged_start_offset,
          .start_surface_height = 0.0,
          .step_duration = 0.001,
          .step_count = 6,
      }
  );
  ASSERT_TRUE(lagged.ok);
  const std::vector<double> ratios = ComputeGrowthRatios(lagged.velocity_history, {.first = 2, .last = 5});
  ASSERT_EQ(ratios.size(), 4U);
  for (const double ratio : ratios) {
    EXPECT_LE(ratio, -5.0);
  }
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::pressure
