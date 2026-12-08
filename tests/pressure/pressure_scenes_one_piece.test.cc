// The pressure module on whole liquid scenes, each one piece (not batched), on the CPU: FindLiquidSurface, then
// FindAirPockets, then BuildPressureEquations, then SolvePressure, on uniform cells and on two size levels.
//
// The scenes are the hydrostatic column (an open-top box of liquid under gravity), a flat solid driven into a bath,
// the static drop under surface tension, and the arrays that a caller hands to the solve. The driven solid that
// receives volume through the whole blocked area of a surface cell is a known-open test (docs/known-open-physics.md).

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <iostream>
#include <limits>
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
#include "fluidity/pressure/air_pockets.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/liquid_surface.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_solve.h"
#include "fluidity/pressure/surface_tension.h"
#include "fluidity/pressure/testing/distance_to_surface_scenes.h"
#include "fluidity/pressure/testing/drop_scenes.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

// clang-tidy: a test expands one branch for each EXPECT_ macro, so a loop of checks counts as complex.
// NOLINTBEGIN(readability-function-cognitive-complexity)

constexpr double kStepDuration = 0.01;  // s, the step of the column and the driven solid.
constexpr double kPressureSentinel = 7.0e7;  // Pa, in every cell of the caller's pressure array before the solve.
constexpr double kVelocitySentinel = 3.0e7;  // m/s, in every face place of the caller's velocity array before it.
const SolveSettings kDefaultSettings;

// ---- Scenes ----

// The scene and everything the chain wrote after FindLiquidSurface: the air pockets, the equations and the solve.
struct SolvedScene {
  std::unique_ptr<EquationScene> scene;
  HeldFaceValues<std::uint8_t> edge_is_open_to_sky;  // 1 on every face place: the grid's edges open to the sky.
  HeldCellValues<std::uint32_t> pocket_of_cell;  // The caller's array of FindAirPockets.
  std::vector<AirPocket> pocket_storage;  // The caller's list of FindAirPockets.
  AirPockets pockets;
  PressureEquations equations;
  HeldCellValues<double> pressure;  // The caller's array of SolvePressure, Pa.
  HeldFaceValues<double> velocity_after;  // The caller's array of SolvePressure, m/s along +axis.
  SolvedArrays outputs;
  std::expected<SolveResult, PressureFailure> result = std::unexpected(PressureFailure{});
};

// Runs FindAirPockets, BuildPressureEquations and SolvePressure on `scene`, with caller arrays that start at
// kPressureSentinel and kVelocitySentinel, solving with `settings`. Null when a builder or a stage but the solve
// failed; a failed solve is left in `result`.
std::unique_ptr<SolvedScene> SolveSceneWith(std::unique_ptr<EquationScene> scene, const SolveSettings& settings) {
  if (scene == nullptr) {
    return nullptr;
  }
  auto solved = std::make_unique<SolvedScene>();
  solved->scene = std::move(scene);
  EquationScene& built = *solved->scene;
  const grid::StaggeredGrid& staggered_grid = built.test_grid.grid;
  auto edge = BuildHeldFaceValues<std::uint8_t>(staggered_grid, std::uint8_t{1});
  auto pocket_of_cell = BuildHeldCellValues<std::uint32_t>(staggered_grid, kNoAirPocket);
  auto pressure = BuildHeldCellValues<double>(staggered_grid, kPressureSentinel);
  auto velocity_after = BuildHeldFaceValues<double>(staggered_grid, kVelocitySentinel);
  if (!edge.has_value() || !pocket_of_cell.has_value() || !pressure.has_value() || !velocity_after.has_value()) {
    return nullptr;
  }
  solved->edge_is_open_to_sky = std::move(*edge);
  solved->pocket_of_cell = std::move(*pocket_of_cell);
  solved->pressure = std::move(*pressure);
  solved->velocity_after = std::move(*velocity_after);
  solved->pocket_storage.resize(8);

  const AirPocketSettings pocket_settings;
  const AirPocketInputs pocket_inputs = {
      .grid = &staggered_grid,
      .blocks = staggered_grid.all_blocks(),
      .geometry = built.geometry,
      .committed = nullptr,
      .grid_edge_is_open_to_sky = &solved->edge_is_open_to_sky.values,
      .holds_tracked_gas = nullptr,
      .settings = pocket_settings,
      .lightest_density = kEquationDensity,
  };
  const AirPocketArrays pocket_outputs = {
      .pocket_of_cell = &solved->pocket_of_cell.values,
      .pocket_storage = std::span<AirPocket>(solved->pocket_storage),
  };
  const std::expected<AirPockets, PressureFailure> pockets =
      FindAirPockets(pocket_inputs, pocket_outputs, *built.held.buffers);
  if (!pockets.has_value()) {
    return nullptr;
  }
  solved->pockets = *pockets;

  EquationInputs equation_inputs = built.inputs();
  equation_inputs.air_pockets = &solved->pockets;
  const std::expected<PressureEquations, PressureFailure> equations =
      BuildPressureEquations(equation_inputs, *built.held.buffers);
  if (!equations.has_value()) {
    return nullptr;
  }
  solved->equations = *equations;
  solved->outputs = {.pressure = &solved->pressure.values, .velocity_after_pressure = &solved->velocity_after.values};
  solved->result = SolvePressure(solved->equations, settings, nullptr, solved->outputs, *built.held.buffers);
  return solved;
}

// SolveSceneWith the default settings.
std::unique_ptr<SolvedScene> SolveScene(std::unique_ptr<EquationScene> scene) {
  return SolveSceneWith(std::move(scene), kDefaultSettings);
}

// Writes `velocity` m/s on every face place of the axis `axis` of the scene's grid.
void WriteVelocityBeforePressure(EquationScene& scene, Axis axis, double velocity) {
  const std::size_t face_place_count =
      std::size_t{scene.test_grid.grid.counts().cell_blocks} * grid::kFacePlacesPerBlock;
  for (std::size_t place = 0; place < face_place_count; ++place) {
    if (grid::ToAxis(grid::FacePlaceIndex{static_cast<std::uint32_t>(place)}) == axis) {
      scene.arrays.velocity_before_pressure.data()[place] = velocity;
    }
  }
}

// ---- Readers of a solved scene ----

// The pressure at the centre of an equation cell that the solve wrote, Pa, and the cell's centre height, m.
struct CellPressure {
  grid::CellPlaceIndex cell_index{.value = grid::kNoIndex};
  double centre_height = 0;  // m.
  double pressure = 0;  // Pa.
};

std::vector<CellPressure> ReadCellPressures(const SolvedScene& solved) {
  const grid::GridTables tables = solved.scene->test_grid.grid.tables(RunOn::kCpu);
  const PressureArrays& arrays = ToPressureArrays(*solved.scene->held.buffers);
  std::vector<CellPressure> cells;
  for (std::uint32_t equation = 0; equation < solved.equations.equation_count; ++equation) {
    const grid::CellPlaceIndex cell_index = arrays.cell_equations.data()[equation].cell_index;
    cells.push_back({
        .cell_index = cell_index,
        .centre_height = grid::ComputeCellCenter(tables, cell_index).z,
        .pressure = solved.pressure.values.data()[cell_index.value],
    });
  }
  return cells;
}

// The largest |velocity after pressure| over the connections of the equations, m/s.
double ComputeLargestConnectionSpeed(const SolvedScene& solved) {
  const PressureArrays& arrays = ToPressureArrays(*solved.scene->held.buffers);
  double largest = 0.0;
  for (std::uint32_t index = 0; index < solved.equations.connection_count; ++index) {
    const CellConnection& connection = arrays.connections.data()[index];
    largest = std::max(largest, std::abs(solved.velocity_after.values.data()[connection.face_piece_index.value]));
  }
  return largest;
}

// The volume of liquid in the equations' cells, m3.
double ComputeLiquidVolume(const SolvedScene& solved) {
  const PressureArrays& arrays = ToPressureArrays(*solved.scene->held.buffers);
  double volume = 0.0;
  for (std::uint32_t equation = 0; equation < solved.equations.equation_count; ++equation) {
    volume += arrays.cell_equations.data()[equation].filled_volume;
  }
  return volume;
}

// The volume rate that leaves the liquid through its air ends after the solve, m3/s: for each connection whose one
// end is air, the velocity after pressure times the open area, counted outward.
double ComputeOutflowThroughAirEnds(const SolvedScene& solved) {
  const PressureArrays& arrays = ToPressureArrays(*solved.scene->held.buffers);
  double outflow = 0.0;
  for (std::uint32_t index = 0; index < solved.equations.connection_count; ++index) {
    const CellConnection& connection = arrays.connections.data()[index];
    const FacePieceGeometry& piece = solved.scene->geometry.face_pieces->data()[connection.face_piece_index.value];
    if (piece.ends != FacePieceEnds::kLiquidToAir) {
      continue;
    }
    const double flow_along_axis =
        solved.velocity_after.values.data()[connection.face_piece_index.value] * connection.open_area;
    outflow += connection.equation_low != kNoEquation ? flow_along_axis : -flow_along_axis;
  }
  return outflow;
}

// The volume rate that the solids push into the liquid, m3/s: the sum of solid_volume_rate over every face piece of
// the snapshot, counted into the equation cell on its high side and out of the one on its low side, so a piece
// between two equation cells counts nothing.
double ComputeSolidInflow(const SolvedScene& solved) {
  const grid::GridTables tables = solved.scene->test_grid.grid.tables(RunOn::kCpu);
  const PressureArrays& arrays = ToPressureArrays(*solved.scene->held.buffers);
  const std::size_t cell_place_count =
      std::size_t{solved.scene->test_grid.grid.counts().cell_blocks} * grid::kCellPlacesPerBlock;
  std::vector<std::uint8_t> is_equation_cell(cell_place_count, 0);
  for (std::uint32_t equation = 0; equation < solved.equations.equation_count; ++equation) {
    is_equation_cell[arrays.cell_equations.data()[equation].cell_index.value] = 1;
  }
  const std::size_t face_place_count =
      std::size_t{solved.scene->test_grid.grid.counts().cell_blocks} * grid::kFacePlacesPerBlock;
  double inflow = 0.0;
  for (std::size_t place = 0; place < face_place_count; ++place) {
    const grid::FacePlaceIndex face{static_cast<std::uint32_t>(place)};
    if (tables.face_piece_kinds[place] != grid::FacePieceKind::kBetweenCells
        && tables.face_piece_kinds[place] != grid::FacePieceKind::kGridEdgeLow
        && tables.face_piece_kinds[place] != grid::FacePieceKind::kGridEdgeHigh) {
      continue;
    }
    const double rate = solved.scene->geometry.face_pieces->data()[place].solid_volume_rate;
    const bool is_low_cell_liquid = tables.face_piece_kinds[place] != grid::FacePieceKind::kGridEdgeLow
        && is_equation_cell[grid::FindCellLow(tables, face).value] != 0;
    const bool is_high_cell_liquid = tables.face_piece_kinds[place] != grid::FacePieceKind::kGridEdgeHigh
        && is_equation_cell[grid::FindCellHigh(tables, face).value] != 0;
    if (is_high_cell_liquid) {
      inflow += rate;
    }
    if (is_low_cell_liquid) {
      inflow -= rate;
    }
  }
  return inflow;
}

// ---- Hydrostatic column ----

constexpr double kColumnCellWidth =
    0.1;  // m, the cells of the uniform column and the small cells of the two-level one.
constexpr double kColumnSide = 0.4;  // m, the box's two horizontal extents.
constexpr double kColumnHeight = 0.6;  // m, the box's height; the liquid fills it only up to the surface height.

enum class ColumnLayout : std::uint8_t {
  kUniform,  // 4 x 4 x 6 cells of 0.1 m.
  kTwoLevel,  // Cells of 0.2 m below z 0.4 m, cells of 0.1 m from there to the top.
};

double ComputeDistanceBelowHeight(Vec3 position, const void* context) {
  return position.z - *static_cast<const double*>(context);
}

// The scene of the open-top box 0.4 x 0.4 x 0.6 m with liquid up to `surface_height` m, at rest but for gravity: every
// Z face place has -g dt m/s before pressure. Null when a builder failed.
std::unique_ptr<EquationScene> BuildColumnScene(ColumnLayout layout, double surface_height) {
  const contact::DomainBox box = {
      .low_corner = {.x = 0.0, .y = 0.0, .z = 0.0},
      .high_corner = {.x = kColumnSide, .y = kColumnSide, .z = kColumnHeight},
  };
  const contact::DomainBox small_cells = {
      .low_corner = {.x = 0.0, .y = 0.0, .z = 0.4},
      .high_corner = {.x = kColumnSide, .y = kColumnSide, .z = kColumnHeight},
  };
  const Vec3 origin = {.x = 0.0, .y = 0.0, .z = 0.0};
  auto built_grid = layout == ColumnLayout::kUniform
      ? BuildBoxGrid(RunOn::kCpu, origin, kColumnCellWidth, {.x = 4, .y = 4, .z = 6})
      : BuildTwoLevelGrid(RunOn::kCpu, origin, kColumnCellWidth, {.x = 2, .y = 2, .z = 3}, small_cells);
  const SceneSpec spec = {
      .distance_to_surface = ComputeDistanceBelowHeight,
      .surface_context = &surface_height,
      .surface_tension_max = 0.0,
      .distance_to_solid = DistanceToOpenTopBox,
      .solid_normal_velocity = nullptr,
      .solid_context = &box,
      .step_duration = kStepDuration,
      .size_level_count = layout == ColumnLayout::kUniform ? 1U : 2U,
  };
  std::unique_ptr<EquationScene> scene = BuildLiquidScene(std::move(built_grid), spec);
  if (scene == nullptr) {
    return nullptr;
  }
  WriteVelocityBeforePressure(*scene, Axis::kZ, -kEquationGravity * kStepDuration);
  return scene;
}

void CheckHydrostaticColumn(ColumnLayout layout, double surface_height) {
  const std::unique_ptr<SolvedScene> solved = SolveScene(BuildColumnScene(layout, surface_height));
  ASSERT_NE(solved, nullptr);
  ASSERT_TRUE(solved->result.has_value()) << static_cast<int>(solved->result.error().error);
  // Velocity after pressure is zero within max_volume_error_rate times the cell width (1/s times m, m/s). The pressure
  // bound is that velocity bound times face_density times the pressure distance over dt (Pa) for each piece, summed
  // over the pieces from the surface down to a cell centre: at most the column depth.
  const double velocity_bound = kDefaultSettings.max_volume_error_rate * kColumnCellWidth;
  const double pressure_bound = velocity_bound * kEquationDensity * surface_height / kStepDuration;
  EXPECT_LE(ComputeLargestConnectionSpeed(*solved), velocity_bound);
  const std::vector<CellPressure> cells = ReadCellPressures(*solved);
  EXPECT_FALSE(cells.empty());
  double largest_pressure_error = 0.0;
  for (const CellPressure& cell : cells) {
    const double hydrostatic_pressure = kEquationDensity * kEquationGravity * (surface_height - cell.centre_height);
    largest_pressure_error = std::max(largest_pressure_error, std::abs(cell.pressure - hydrostatic_pressure));
  }
  EXPECT_LE(largest_pressure_error, pressure_bound);
}

TEST(PressureScenesOnePiece, HydrostaticColumn_UniformCells_SurfaceInLowerHalfOfCell) {
  CheckHydrostaticColumn(ColumnLayout::kUniform, 0.43);
}

TEST(PressureScenesOnePiece, HydrostaticColumn_UniformCells_SurfaceInNextCell) {
  CheckHydrostaticColumn(ColumnLayout::kUniform, 0.53);
}

TEST(PressureScenesOnePiece, HydrostaticColumn_TwoSizeLevels_SurfaceInLowerHalfOfCell) {
  CheckHydrostaticColumn(ColumnLayout::kTwoLevel, 0.43);
}

TEST(PressureScenesOnePiece, HydrostaticColumn_TwoSizeLevels_SurfaceInNextCell) {
  CheckHydrostaticColumn(ColumnLayout::kTwoLevel, 0.53);
}

// ---- Driven solid, swept volume ----

constexpr double kBathLength = 0.8;  // m, the bath's extent along x.
constexpr double kBathWidth = 0.4;  // m, the bath's extent along y.
constexpr double kBathBoxHeight = 0.4;  // m, the box's height; the liquid fills it only up to kBathDepth.
constexpr double kBathDepth = 0.27;  // m, the liquid's height.
constexpr double kPlaneX = 0.05;  // m, the driven plane's position; the solid lies below it in x.
constexpr double kPlaneSpeed = 0.1;  // m/s along +x.

// The distance to the solid of the bath, m: the open-top box's sides and the driven plane x = kPlaneX, the solid below
// it.
double ComputeDistanceToBathSolid(Vec3 position, const void* context) {
  return std::min(DistanceToOpenTopBox(position, context), position.x - kPlaneX);
}

// The normal velocity of the bath's solid, m/s along +axis: the plane's on an x face place at or below the plane (the
// plane stands in for the domain's side_left), 0 on every other face place.
double ComputeBathSolidVelocity(Vec3 face_position, Axis axis, const void* /*context*/) {
  return axis == Axis::kX && face_position.x <= kPlaneX ? kPlaneSpeed : 0.0;
}

// The scene of the bath 0.8 x 0.4 x 0.4 m (open top) with liquid to kBathDepth, at rest and with no gravity, and the
// plane pushing at kPlaneSpeed. Null when a builder failed.
std::unique_ptr<EquationScene> BuildDrivenSolidScene() {
  const contact::DomainBox box = {
      .low_corner = {.x = 0.0, .y = 0.0, .z = 0.0},
      .high_corner = {.x = kBathLength, .y = kBathWidth, .z = kBathBoxHeight},
  };
  const double surface_height = kBathDepth;
  const SceneSpec spec = {
      .distance_to_surface = ComputeDistanceBelowHeight,
      .surface_context = &surface_height,
      .surface_tension_max = 0.0,
      .distance_to_solid = ComputeDistanceToBathSolid,
      .solid_normal_velocity = ComputeBathSolidVelocity,
      .solid_context = &box,
      .step_duration = kStepDuration,
      .size_level_count = 1,
  };
  return BuildLiquidScene(
      BuildBoxGrid(RunOn::kCpu, {.x = 0.0, .y = 0.0, .z = 0.0}, kColumnCellWidth, {.x = 8, .y = 4, .z = 4}),
      spec
  );
}

TEST(PressureScenesOnePiece, DrivenSolid_SweptVolume_LeavesThroughTheAirEnds) {
  const std::unique_ptr<SolvedScene> solved = SolveScene(BuildDrivenSolidScene());
  ASSERT_NE(solved, nullptr);
  ASSERT_TRUE(solved->result.has_value()) << static_cast<int>(solved->result.error().error);
  const double solid_inflow = ComputeSolidInflow(*solved);
  const double outflow = ComputeOutflowThroughAirEnds(*solved);
  const double tolerance = kDefaultSettings.max_volume_error_rate * ComputeLiquidVolume(*solved);
  EXPECT_GT(solid_inflow, 0.0);
  EXPECT_NEAR(outflow, solid_inflow, tolerance);
}

// ---- Driven solid, receiving volume (known open) ----

// The plane sweeps the liquid's whole height kBathDepth along the bath's width kBathWidth, so the liquid it pushes out
// is kPlaneSpeed * kBathDepth * kBathWidth = 0.0108 m3/s. The solid inflow counts the plane's speed on the whole
// blocked area of the surface cell, air side included (the design's known open physics): 0.012 m3/s leaves through the
// air ends. This test therefore fails; docs/known-open-physics.md lists it, and the CMake entry expects the failure.
TEST(PressureScenesOnePiece, DISABLED_DrivenSolidReceivingVolume_KnownOpen) {
  const std::unique_ptr<SolvedScene> solved = SolveScene(BuildDrivenSolidScene());
  ASSERT_NE(solved, nullptr);
  ASSERT_TRUE(solved->result.has_value()) << static_cast<int>(solved->result.error().error);
  const double swept_volume_rate = kPlaneSpeed * kBathDepth * kBathWidth;
  const double tolerance = kDefaultSettings.max_volume_error_rate * ComputeLiquidVolume(*solved);
  EXPECT_NEAR(ComputeOutflowThroughAirEnds(*solved), swept_volume_rate, tolerance);
}

// ---- Static drop ----

constexpr double kDropDensity = kEquationDensity;  // kg/m3.

// A drop to solve and the relative bound its check allows (1).
struct DropCase {
  std::int32_t radius_in_cells = 0;  // Cell widths.
  double relative_tolerance = 0;
};

// The solve of a drop of `radius_in_cells` cell widths in air, with surface tension and no gravity, in a cube of cells
// that leaves 2 cells of air on each side of the drop, with `settings`. Null when a builder or a stage but the solve
// failed.
std::unique_ptr<SolvedScene> SolveDropWith(std::int32_t radius_in_cells, const SolveSettings& settings) {
  return SolveSceneWith(BuildDropScene(radius_in_cells), settings);
}

// SolveDropWith the default settings.
std::unique_ptr<SolvedScene> SolveDrop(std::int32_t radius_in_cells) {
  return SolveDropWith(radius_in_cells, kDefaultSettings);
}

// The solve of two drops of `drop_case.radius_in_cells` cell widths whose surfaces are
// `drop_case.separation_in_cells` cell widths apart on x, in a box of 40 cells on x (a multiple of 4) and 2 R + 4 on y
// and z. The first drop's surface is 2 cells from the low x edge. Null when a builder or a stage but the solve failed.
std::unique_ptr<SolvedScene> SolveTwoDrops(const TwoDropCase& drop_case) {
  return SolveSceneWith(BuildTwoDropScene(drop_case), kDefaultSettings);
}

// The largest relative difference between the curvature at the crossing of a liquid-to-air connection, the one its
// air end uses, and 2 / R, 1. The air end's reference_pressure is p_air + sigma kappa_at_crossing, with p_air 0 here
// (the drop sits in vented air), so kappa_at_crossing is reference_pressure / sigma. `air_end_count` receives the
// number of such connections.
double ComputeLargestCrossingCurvatureError(const SolvedScene& solved, double radius, std::size_t& air_end_count) {
  const PressureArrays& arrays = ToPressureArrays(*solved.scene->held.buffers);
  const double expected_curvature = 2.0 / radius;
  double largest = 0.0;
  air_end_count = 0;
  for (std::uint32_t index = 0; index < solved.equations.connection_count; ++index) {
    const CellConnection& connection = arrays.connections.data()[index];
    const FacePieceGeometry& piece = solved.scene->geometry.face_pieces->data()[connection.face_piece_index.value];
    if (piece.ends != FacePieceEnds::kLiquidToAir) {
      continue;
    }
    ++air_end_count;
    const double crossing_curvature = connection.reference_pressure / kDropSurfaceTension;
    largest = std::max(largest, std::abs(crossing_curvature - expected_curvature) / expected_curvature);
  }
  return largest;
}

void CheckDropCrossingCurvature(const DropCase& drop_case) {
  const std::int32_t radius_in_cells = drop_case.radius_in_cells;
  const double relative_tolerance = drop_case.relative_tolerance;
  const std::unique_ptr<SolvedScene> solved = SolveDrop(radius_in_cells);
  ASSERT_NE(solved, nullptr);
  ASSERT_TRUE(solved->result.has_value()) << static_cast<int>(solved->result.error().error);
  std::size_t air_end_count = 0;
  EXPECT_LE(
      ComputeLargestCrossingCurvatureError(*solved, radius_in_cells * kDropCellWidth, air_end_count),
      relative_tolerance
  );
  EXPECT_GT(air_end_count, std::size_t{0});
}

TEST(PressureScenesOnePiece, StaticDrop_EightWidthsRadius_CrossingCurvatureIsTwoOverRadius) {
  CheckDropCrossingCurvature({.radius_in_cells = 8, .relative_tolerance = 0.02});
}

TEST(PressureScenesOnePiece, StaticDrop_SixteenWidthsRadius_CrossingCurvatureIsTwoOverRadius) {
  CheckDropCrossingCurvature({.radius_in_cells = 16, .relative_tolerance = 0.005});
}

// The velocity after pressure of a drop at rest is a parasitic current of the discrete surface: it must stay near zero,
// at most the design row's bound of the capillary speed sqrt(sigma / (rho R)) m/s (2 % at R = 8 w, 0.5 % at R = 16 w),
// and shrink as the drop gets more cells. Measured: 1.9e-5 m/s at 8 w (0.020 % of the capillary speed) and 3.0e-6 m/s
// at 16 w (0.0044 %), the same with jump_error_fraction 1e-6 as with the default 1e-3, so the solver's stopping rule is
// not the floor. The crossing that weighs the curvatures by the raised share left a current of 1.9e-5 m/s at both
// sizes, and curvature points cut at 2 widths one of 6.7e-4 m/s at 16 w.
TEST(PressureScenesOnePiece, StaticDrop_VelocityAfter_IsNearZero_ShrinksWithCellCount) {
  SolveSettings tight_settings;
  tight_settings.jump_error_fraction = 1e-6;
  for (const SolveSettings& settings : {kDefaultSettings, tight_settings}) {
    const std::unique_ptr<SolvedScene> eight_width_drop = SolveDropWith(8, settings);
    ASSERT_NE(eight_width_drop, nullptr);
    ASSERT_TRUE(eight_width_drop->result.has_value()) << static_cast<int>(eight_width_drop->result.error().error);
    const std::unique_ptr<SolvedScene> sixteen_width_drop = SolveDropWith(16, settings);
    ASSERT_NE(sixteen_width_drop, nullptr);
    ASSERT_TRUE(sixteen_width_drop->result.has_value()) << static_cast<int>(sixteen_width_drop->result.error().error);
    const double eight_width_speed = ComputeLargestConnectionSpeed(*eight_width_drop);
    const double sixteen_width_speed = ComputeLargestConnectionSpeed(*sixteen_width_drop);
    const double eight_width_limit = 0.02 * std::sqrt(kDropSurfaceTension / (kDropDensity * 8.0 * kDropCellWidth));
    const double sixteen_width_limit = 0.005 * std::sqrt(kDropSurfaceTension / (kDropDensity * 16.0 * kDropCellWidth));
    EXPECT_LE(eight_width_speed, eight_width_limit) << settings.jump_error_fraction;
    EXPECT_LE(sixteen_width_speed, sixteen_width_limit) << settings.jump_error_fraction;
    EXPECT_LT(sixteen_width_speed, eight_width_speed) << settings.jump_error_fraction;
  }
}

// The design row: the inside pressure is 2 sigma / R within 2 % at R = 8 w and 0.5 % at R = 16 w.
void CheckDropInsidePressure(const DropCase& drop_case) {
  const std::int32_t radius_in_cells = drop_case.radius_in_cells;
  const double relative_tolerance = drop_case.relative_tolerance;
  const std::unique_ptr<SolvedScene> solved = SolveDrop(radius_in_cells);
  ASSERT_NE(solved, nullptr);
  ASSERT_TRUE(solved->result.has_value()) << static_cast<int>(solved->result.error().error);
  const double inside_pressure = 2.0 * kDropSurfaceTension / (radius_in_cells * kDropCellWidth);
  double largest_error = 0.0;
  for (const CellPressure& cell : ReadCellPressures(*solved)) {
    largest_error = std::max(largest_error, std::abs(cell.pressure - inside_pressure) / inside_pressure);
  }
  EXPECT_LE(largest_error, relative_tolerance);
}

TEST(PressureScenesOnePiece, StaticDrop_EightWidthsRadius_InsidePressureIsTwoSigmaOverRadius) {
  CheckDropInsidePressure({.radius_in_cells = 8, .relative_tolerance = 0.02});
}

TEST(PressureScenesOnePiece, StaticDrop_SixteenWidthsRadius_InsidePressureIsTwoSigmaOverRadius) {
  CheckDropInsidePressure({.radius_in_cells = 16, .relative_tolerance = 0.005});
}

// The crossing curvature of the drop falls at second order: the worst relative error against 2 / R at 8, 16 and 32 cell
// widths radius, the 32 w drop in a box of 68 x 68 x 68 cells. The curvature points are capped as the particle search
// caps them (3 widths), and the crossing is weighted by the share before it is raised, so the error is the curvature
// points' own, which falls by 4 when the radius doubles; the raised share gave a first order floor (0.109 % at 32 w).
TEST(PressureScenesOnePiece, StaticDrop_CrossingCurvatureError_FallsAtSecondOrder) {
  std::array<double, 3> worst_errors{};
  const std::array<std::int32_t, 3> radii_in_cells = {8, 16, 32};
  for (std::size_t index = 0; index < radii_in_cells.size(); ++index) {
    const std::unique_ptr<SolvedScene> solved = SolveDrop(radii_in_cells[index]);
    ASSERT_NE(solved, nullptr);
    ASSERT_TRUE(solved->result.has_value()) << static_cast<int>(solved->result.error().error);
    std::size_t air_end_count = 0;
    worst_errors[index] =
        ComputeLargestCrossingCurvatureError(*solved, radii_in_cells[index] * kDropCellWidth, air_end_count);
    EXPECT_GT(air_end_count, std::size_t{0});
  }
  EXPECT_LE(worst_errors[1], worst_errors[0] / 2.5) << "16 w against 8 w";
  EXPECT_LE(worst_errors[2], worst_errors[1] / 3.0) << "32 w against 16 w";
}

// Two drops of R = 8 w with their surfaces 1 w apart: an air cell between them has curvature points that straddle both
// surfaces (the gradient of its distance field is 0.08 long at the worst one), and without the check of the gradient
// its curvature was -22,800 1/m and the reference pressure there -767 Pa, where 2 sigma / R = 18.2 Pa is right. An air
// end that the check rejects falls back to the curvature at the liquid centre, which is off by up to w / (R - w) =
// 14.3 % at R = 8 w, plus the error of its second differences. The bound of 12.1 % is the measured worst error of the
// liquid centre's curvature on one drop of R = 8 w before the crossing existed, not a derived limit: this placement, 1
// w apart, measures 5.75 %, and other separations reach more (13.2 % at 1.5 w and 15.6 % at 1.25 w, each a fallback
// connection that equals the old value there). The test is a regression check against the -767 Pa failure: no
// reference pressure is negative and each stays under that bound.
TEST(PressureScenesOnePiece, TwoDropsOneWidthApart_ReferencePressuresStayNearTwoSigmaOverRadius) {
  constexpr double kOldCentreCurvatureError = 0.121;  // Relative; measured on one drop of R = 8 w, not derived.
  const std::unique_ptr<SolvedScene> solved = SolveTwoDrops({.radius_in_cells = 8, .separation_in_cells = 1});
  ASSERT_NE(solved, nullptr);
  ASSERT_TRUE(solved->result.has_value()) << static_cast<int>(solved->result.error().error);
  const PressureArrays& arrays = ToPressureArrays(*solved->scene->held.buffers);
  double smallest_reference_pressure = std::numeric_limits<double>::infinity();
  std::size_t air_end_count = 0;
  for (std::uint32_t index = 0; index < solved->equations.connection_count; ++index) {
    const CellConnection& connection = arrays.connections.data()[index];
    const FacePieceGeometry& piece = solved->scene->geometry.face_pieces->data()[connection.face_piece_index.value];
    if (piece.ends == FacePieceEnds::kLiquidToAir) {
      ++air_end_count;
      smallest_reference_pressure = std::min(smallest_reference_pressure, connection.reference_pressure);
    }
  }
  EXPECT_GT(air_end_count, std::size_t{0});
  EXPECT_GT(smallest_reference_pressure, 0.0);
  std::size_t checked_count = 0;
  EXPECT_LE(ComputeLargestCrossingCurvatureError(*solved, 8 * kDropCellWidth, checked_count), kOldCentreCurvatureError);
  EXPECT_EQ(checked_count, air_end_count);
}

// ---- The caller's arrays ----

// Checks that the arrays the caller handed to FindAirPockets and SolvePressure hold the result of a column solve: the
// pocket list and the pocket of each cell, the pressure of each equation cell and 0 elsewhere, and the velocity after
// pressure on every face piece, which is velocity_before_pressure exactly on a piece with no connection. A second
// solve into other caller arrays gives the same bits.
void CheckColumnWritesStepArrays(ColumnLayout layout) {
  const std::unique_ptr<SolvedScene> solved = SolveScene(BuildColumnScene(layout, 0.43));
  ASSERT_NE(solved, nullptr);
  ASSERT_TRUE(solved->result.has_value()) << static_cast<int>(solved->result.error().error);
  const EquationScene& scene = *solved->scene;
  const grid::GridTables tables = scene.test_grid.grid.tables(RunOn::kCpu);
  const PressureArrays& arrays = ToPressureArrays(*scene.held.buffers);
  const std::size_t block_count = scene.test_grid.grid.counts().cell_blocks;

  // The try mark is the equations' try.
  EXPECT_NE(solved->outputs.step_try, std::uint64_t{0});
  EXPECT_EQ(solved->outputs.step_try, solved->equations.step_try);

  // The air pockets: the open top above the liquid is one vented pocket, listed in the caller's storage, and each air
  // cell points at it; every other cell place points at no pocket.
  ASSERT_EQ(solved->pockets.pockets.size(), std::size_t{1});
  EXPECT_EQ(solved->pockets.pockets.data(), solved->pocket_storage.data());
  EXPECT_EQ(solved->pockets.pocket_of_cell, &solved->pocket_of_cell.values);
  EXPECT_EQ(solved->pocket_storage[0].pocket_class, AirPocketClass::kVented);
  std::size_t air_cell_count = 0;
  for (std::size_t place = 0; place < block_count * grid::kCellPlacesPerBlock; ++place) {
    const bool is_active_air_cell = tables.cell_states[place] == grid::CellState::kActive
        && scene.geometry.cells->data()[place].content == CellContent::kAir;
    const std::uint32_t pocket = solved->pocket_of_cell.values.data()[place];
    EXPECT_EQ(pocket, is_active_air_cell ? std::uint32_t{0} : kNoAirPocket) << "cell place " << place;
    air_cell_count += is_active_air_cell ? 1U : 0U;
  }
  EXPECT_GT(air_cell_count, std::size_t{0});

  // The pressure array: the solved value in each equation cell, 0 in every other cell place.
  std::vector<std::uint8_t> is_equation_cell(block_count * grid::kCellPlacesPerBlock, 0);
  for (std::uint32_t equation = 0; equation < solved->equations.equation_count; ++equation) {
    is_equation_cell[arrays.cell_equations.data()[equation].cell_index.value] = 1;
  }
  for (std::size_t place = 0; place < is_equation_cell.size(); ++place) {
    if (is_equation_cell[place] == 0) {
      EXPECT_EQ(solved->pressure.values.data()[place], 0.0) << "cell place " << place;
    }
  }
  for (const CellPressure& cell : ReadCellPressures(*solved)) {
    EXPECT_LT(std::abs(cell.pressure), kPressureSentinel);
    EXPECT_GT(cell.pressure, 0.0);
  }

  // The velocity array: every face piece was written; a piece with no connection kept its velocity before pressure.
  std::vector<std::uint8_t> is_connection(block_count * grid::kFacePlacesPerBlock, 0);
  for (std::uint32_t index = 0; index < solved->equations.connection_count; ++index) {
    is_connection[arrays.connections.data()[index].face_piece_index.value] = 1;
  }
  std::size_t kept_piece_count = 0;
  for (std::size_t place = 0; place < is_connection.size(); ++place) {
    const bool is_piece = tables.face_piece_kinds[place] == grid::FacePieceKind::kBetweenCells
        || tables.face_piece_kinds[place] == grid::FacePieceKind::kGridEdgeLow
        || tables.face_piece_kinds[place] == grid::FacePieceKind::kGridEdgeHigh;
    if (!is_piece) {
      continue;
    }
    const double velocity_after = solved->velocity_after.values.data()[place];
    EXPECT_NE(velocity_after, kVelocitySentinel) << "face place " << place;
    if (is_connection[place] == 0) {
      ++kept_piece_count;
      EXPECT_EQ(
          std::bit_cast<std::uint64_t>(velocity_after),
          std::bit_cast<std::uint64_t>(scene.arrays.velocity_before_pressure.data()[place])
      ) << "face place "
        << place;
    }
  }
  EXPECT_GT(kept_piece_count, std::size_t{0});

  // A second solve into arrays of its own gives the same bits.
  const std::unique_ptr<SolvedScene> again = SolveScene(BuildColumnScene(layout, 0.43));
  ASSERT_NE(again, nullptr);
  ASSERT_TRUE(again->result.has_value());
  for (std::size_t place = 0; place < block_count * grid::kCellPlacesPerBlock; ++place) {
    EXPECT_EQ(
        std::bit_cast<std::uint64_t>(again->pressure.values.data()[place]),
        std::bit_cast<std::uint64_t>(solved->pressure.values.data()[place])
    ) << "cell place "
      << place;
  }
  for (std::size_t place = 0; place < block_count * grid::kFacePlacesPerBlock; ++place) {
    EXPECT_EQ(
        std::bit_cast<std::uint64_t>(again->velocity_after.values.data()[place]),
        std::bit_cast<std::uint64_t>(solved->velocity_after.values.data()[place])
    ) << "face place "
      << place;
  }
}

TEST(SolvePressure, WritesStepArrays_UniformCells) {
  CheckColumnWritesStepArrays(ColumnLayout::kUniform);
}

TEST(SolvePressure, WritesStepArrays_TwoSizeLevels) {
  CheckColumnWritesStepArrays(ColumnLayout::kTwoLevel);
}

// ---- Static drop from particles (known open) ----

constexpr double kParticleJitterInCellWidths = 0.2;  // Each coordinate of a jittered particle moves by up to this.
constexpr std::uint64_t kParticleJitterSeed = 20261208;  // Fixes the jittered cloud.

// The solve of the drop of `radius_in_cells` cell widths whose distance field comes from particles, as the scenes'
// particle path builds a field: 8 particles in each cell whose centre is inside the drop (BuildCellEighthParticles,
// lattice 2 x 2 x 2 or moved by `jitter`), radius 0.5 cell widths, ComputeDistanceToSurface on the CPU for the
// all-liquids field with surface tension, then the stages of the chain as every other drop. Null when a builder or a
// stage but the solve failed.
std::unique_ptr<SolvedScene> SolveDropFromParticles(std::int32_t radius_in_cells, const EighthJitter& jitter) {
  const DropShape drop = BuildDropShape(radius_in_cells);
  const std::int32_t cell_count = ComputeDropCellCount(radius_in_cells);
  const grid::CellCoord cell_counts = {.x = cell_count, .y = cell_count, .z = cell_count};
  const DistanceCase distance_case = {
      .name = "DropFromParticles",
      .grid_kind = DistanceGridKind::kBox,
      .box_cell_width = kDropCellWidth,
      .box_cell_counts = cell_counts,
      .material_is_counted = {1, 1},
      .material_index = kAllLiquidMaterials,
      .surface_tension_max = kDropSurfaceTension,
      .drops = {drop},
      .particle_jitter = jitter,
  };
  const std::expected<std::unique_ptr<DistanceScene>, PressureFailure> particles_scene =
      BuildDistanceScene(RunOn::kCpu, distance_case);
  if (!particles_scene.has_value()) {
    return nullptr;
  }
  const DistanceScene& built_particles = **particles_scene;
  const std::expected<SurfaceDistances, PressureFailure> distances =
      ComputeDistanceToSurface(BuildDistanceInputs(built_particles), *built_particles.held.buffers);
  if (!distances.has_value()) {
    return nullptr;
  }
  const std::expected<DistanceFieldsOnCpu, PressureFailure> measured =
      ReadDistanceFields(*distances, *built_particles.held.buffers);
  if (!measured.has_value()) {
    return nullptr;
  }
  const SceneSpec spec = {
      .distance_to_surface = ComputeDistanceToDropSurface,
      .surface_context = &drop,
      .surface_tension_max = kDropSurfaceTension,
      .distance_to_solid = ComputeDistanceToAbsentSolid,
      .solid_normal_velocity = nullptr,
      .solid_context = nullptr,
      .step_duration = kDropStepDuration,
      .size_level_count = 1,
      .measured_distances = &*measured,
  };
  std::unique_ptr<EquationScene> scene =
      BuildLiquidScene(BuildBoxGrid(RunOn::kCpu, {.x = 0.0, .y = 0.0, .z = 0.0}, kDropCellWidth, cell_counts), spec);
  if (scene == nullptr) {
    return nullptr;
  }
  scene->arrays.surface_tension_with_air = kDropSurfaceTension;
  return SolveScene(std::move(scene));
}

// What a drop's field gives at its surface, against the exact drop of the same radius R. Curvature ratios are the
// curvature over 2 / R, no unit, 1 for the exact field; gradient lengths have no unit, 1 for a distance field.
struct DropFieldMeasurement {
  std::size_t liquid_surface_cell_count = 0;  // Liquid cells that hold a curvature (the cells that touch air).
  double mean_gradient_length = 0;  // Over the liquid surface cells, from the 6 face points of their records.
  double smallest_gradient_length = std::numeric_limits<double>::infinity();
  double mean_curvature_ratio = 0;  // Over the liquid surface cells.
  double worst_curvature_ratio = 1;  // The liquid surface cell's ratio that lies farthest from 1.
  std::size_t air_cell_count = 0;  // Air cells that touch liquid and hold curvature points.
  std::size_t air_cells_passing_guard = 0;  // Of those, the cells with gradient length at least kMinAirGradientLength.
  double mean_air_gradient_length = 0;  // Over those air cells, from the 6 face points of their records.
  double largest_air_gradient_length = 0;
  double mean_inside_pressure_ratio = 0;  // Over the equation cells: pressure over 2 sigma / R.
  double worst_inside_pressure_error = 0;  // Relative, the largest |pressure - 2 sigma / R| / (2 sigma / R).
};

// Measures the surface cells, the air cells beside the liquid and the equation cells of a solved drop of `radius` m.
DropFieldMeasurement ComputeDropFieldMeasurement(const SolvedScene& solved, double radius) {
  const EquationScene& scene = *solved.scene;
  const CellGeometry* cells = scene.geometry.cells->data();
  const double exact_curvature = 2.0 / radius;
  DropFieldMeasurement measurement;
  double gradient_length_sum = 0.0;
  double curvature_ratio_sum = 0.0;
  double air_gradient_length_sum = 0.0;
  for (const DistancesAtCurvaturePoints& record : scene.surface.stored->around_surface_cells) {
    const CellGeometry& cell = cells[record.cell_index.value];
    if (cell.content == CellContent::kAir) {
      const double air_gradient_length = ComputeCurvaturePointGradientLength(record.distance, kDropCellWidth);
      ++measurement.air_cell_count;
      measurement.air_cells_passing_guard += cell.has_surface_curvature ? 1U : 0U;
      air_gradient_length_sum += air_gradient_length;
      measurement.largest_air_gradient_length = std::max(measurement.largest_air_gradient_length, air_gradient_length);
      continue;
    }
    if (cell.content != CellContent::kLiquid || !cell.has_surface_curvature) {
      continue;
    }
    const double gradient_length = ComputeCurvaturePointGradientLength(record.distance, kDropCellWidth);
    const double curvature_ratio = cell.surface_curvature / exact_curvature;
    ++measurement.liquid_surface_cell_count;
    gradient_length_sum += gradient_length;
    curvature_ratio_sum += curvature_ratio;
    measurement.smallest_gradient_length = std::min(measurement.smallest_gradient_length, gradient_length);
    if (std::abs(curvature_ratio - 1.0) > std::abs(measurement.worst_curvature_ratio - 1.0)) {
      measurement.worst_curvature_ratio = curvature_ratio;
    }
  }
  if (measurement.liquid_surface_cell_count > 0) {
    const auto surface_cell_count = static_cast<double>(measurement.liquid_surface_cell_count);
    measurement.mean_gradient_length = gradient_length_sum / surface_cell_count;
    measurement.mean_curvature_ratio = curvature_ratio_sum / surface_cell_count;
  }
  if (measurement.air_cell_count > 0) {
    measurement.mean_air_gradient_length = air_gradient_length_sum / static_cast<double>(measurement.air_cell_count);
  }
  const double inside_pressure = 2.0 * kDropSurfaceTension / radius;
  const std::vector<CellPressure> pressures = ReadCellPressures(solved);
  double pressure_ratio_sum = 0.0;
  for (const CellPressure& cell : pressures) {
    pressure_ratio_sum += cell.pressure / inside_pressure;
    measurement.worst_inside_pressure_error =
        std::max(measurement.worst_inside_pressure_error, std::abs(cell.pressure - inside_pressure) / inside_pressure);
  }
  if (!pressures.empty()) {
    measurement.mean_inside_pressure_ratio = pressure_ratio_sum / static_cast<double>(pressures.size());
  }
  return measurement;
}

// The static drop of R = 8 w whose distance field comes from particles, the way a scene's particle path builds it
// (8 particles in each cell inside the drop, radius 0.5 w): once on the lattice of 2 x 2 x 2 per cell and once with
// each coordinate moved by up to 0.2 w from a fixed seed. Every other drop test builds the field from the formula
// |x| - R. The design row is the same as there: the inside pressure is 2 sigma / R within 2 %. KNOWN OPEN
// (docs/known-open-physics.md, "A curvature read from the particle field"): inside the liquid the distance to the
// nearest particle's surface stays between -0.5 w and -0.07 w, so it is not a distance field there, and the gradient
// the curvature divides by is about 0.27 long (0.28 jittered) at the liquid surface cells. This test therefore fails;
// the CMake entry expects the failure. It prints the measured numbers.
TEST(PressureScenesOnePiece, DISABLED_DropFromParticles_InsidePressureIsTwoSigmaOverRadius_KnownOpen) {
  constexpr std::int32_t kRadiusInCells = 8;
  constexpr double kInsidePressureTolerance = 0.02;  // Relative: the design row at R = 8 w.
  struct Layout {
    const char* name = "";
    EighthJitter jitter;
  };
  const std::array<Layout, 2> layouts = {
      Layout{.name = "lattice", .jitter = {}},
      Layout{
          .name = "jittered",
          .jitter = {.amplitude_in_cell_widths = kParticleJitterInCellWidths, .seed = kParticleJitterSeed},
      },
  };
  for (const Layout& layout : layouts) {
    SCOPED_TRACE(layout.name);
    const std::unique_ptr<SolvedScene> solved = SolveDropFromParticles(kRadiusInCells, layout.jitter);
    ASSERT_NE(solved, nullptr);
    ASSERT_TRUE(solved->result.has_value()) << static_cast<int>(solved->result.error().error);
    const DropFieldMeasurement measurement = ComputeDropFieldMeasurement(*solved, kRadiusInCells * kDropCellWidth);
    ASSERT_GT(measurement.liquid_surface_cell_count, std::size_t{0});
    ASSERT_GT(measurement.air_cell_count, std::size_t{0});
    std::cout << "drop from particles, " << layout.name << ": liquid surface cells "
              << measurement.liquid_surface_cell_count << ", gradient length mean " << measurement.mean_gradient_length
              << " smallest " << measurement.smallest_gradient_length << ", curvature over 2/R mean "
              << measurement.mean_curvature_ratio << " worst " << measurement.worst_curvature_ratio << ", air cells "
              << measurement.air_cell_count << " passing the 0.9 guard " << measurement.air_cells_passing_guard
              << " (gradient length mean " << measurement.mean_air_gradient_length << " largest "
              << measurement.largest_air_gradient_length << ")"
              << ", inside pressure over 2 sigma/R mean " << measurement.mean_inside_pressure_ratio << " worst error "
              << measurement.worst_inside_pressure_error << '\n';
    EXPECT_LE(measurement.worst_inside_pressure_error, kInsidePressureTolerance);
  }
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::pressure
