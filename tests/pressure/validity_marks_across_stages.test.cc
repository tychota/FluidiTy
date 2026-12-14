// The validity marks across the pressure stages, on a box of 8 x 8 x 8 cells: which reader reports what for mark 0,
// another try, another build and another grid version.
//
// The marks are the geometry mark (GeometrySnapshot::step_try and the mark kept beside the arrays), the build number of
// the equations, and SolvedArrays::step_try. A reader that is given a snapshot or equations that are not valid fails
// with kWrongStageOrder, and never with kWrongGridVersion, even when its arrays are of another grid too: the mark is
// checked before the grid version. kWrongGridVersion is for arrays of another grid version or block count only.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <memory>
#include <numbers>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/particles/particles.h"
#include "fluidity/particles/testing/particles_support.h"
#include "fluidity/pressure/air_pockets.h"
#include "fluidity/pressure/coupled_solve_pieces.h"
#include "fluidity/pressure/flow_imbalance.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/pressure/liquid_surface.h"
#include "fluidity/pressure/material_boundary.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_ladder.h"
#include "fluidity/pressure/pressure_solve.h"
#include "fluidity/pressure/solve_pieces_steps.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/pressure/testing/pressure_scenes.h"
#include "fluidity/pressure/volume_correction.h"

namespace fluidity::pressure {
namespace {

// clang-tidy: a test expands one branch for each EXPECT_ macro, so a loop of checks counts as complex.
// NOLINTBEGIN(readability-function-cognitive-complexity)

constexpr double kCellWidth = 2.0;  // m, the cells of the box [0, 16]^3 m.
constexpr double kBoxCentre = 8.0;  // m, the centre of the box on each axis.
constexpr double kSheetPosition = 6.0;  // m, the sheet x + y = 6 m that splits a cell.
constexpr double kSheetHalfThickness = 0.2;  // m.
constexpr double kStepDuration = 0.5;  // s.
constexpr double kDensity = 2.0;  // kg/m3.
constexpr double kPieceVelocity = 0.1875;  // m/s along +x on every interior x piece before pressure.
constexpr std::uint64_t kFirstTry = 9;  // The step_try of the first geometry of the scene.
constexpr std::uint64_t kSecondTry = 10;
constexpr std::uint64_t kThirdTry = 11;
constexpr double kParticleTopZ = 4.0;  // m, the z limit of the cell-eighth particles: the lower half of the box.
constexpr double kCorrectionDuration = 1.0;  // s, VolumeCorrectionSettings::correction_duration.
constexpr double kMaxCorrectionRate = 1e-3;  // 1/s, VolumeCorrectionSettings::max_rate.
constexpr std::uint32_t kPocketSentinel = 0xDEADBEEFU;  // A pocket index that no reader writes.
constexpr double kRateSentinel = -7.0;  // 1/s, a rate that no reader writes.
constexpr double kValueSentinel = -3.0;  // A value of any array that no reader writes.
constexpr double kHugeRadiusInWidths = 1e308;  // The radius times the cell width overflows to +infinity.
const SolveSettings kDefaultSettings;
const AirPocketSettings kPocketSettings;

// The distance to the liquid surface, in m: z - 100, so the whole box holds liquid.
double ComputeDistanceBelowSurface(Vec3 position, const void* /*context*/) {
  return position.z - 100.0;
}

// The distance to the solid outside the box, in m: 8 - max(|x - 8|, |y - 8|, |z - 8|), 0 exactly on the six sides, so
// every piece on the grid's sides is closed.
double ComputeDistanceOutsideBox(Vec3 position, const void* /*context*/) {
  const double largest = std::max(
      {std::abs(position.x - kBoxCentre), std::abs(position.y - kBoxCentre), std::abs(position.z - kBoxCentre)}
  );
  return kBoxCentre - largest;
}

// The distance to a thin diagonal sheet along x + y = 6 m, the same in every z, negative inside the sheet, in m. The
// sheet blocks the corners on that line and leaves two open corners of a cell that it crosses apart.
double ComputeDistanceToSheet(Vec3 position, const void* /*context*/) {
  return (std::abs(position.x + position.y - kSheetPosition) / std::numbers::sqrt2) - kSheetHalfThickness;
}

// What every reader reports for one input, with the name of the reader.
struct ReaderResult {
  std::string_view reader;
  PressureError error = PressureError::kNone;
};
using ReaderErrorList = std::vector<ReaderResult>;

template <typename Value>
PressureError ToError(const std::expected<Value, PressureFailure>& result) {
  return result.has_value() ? PressureError::kNone : result.error().error;
}

// Records the result of one reader in `results`.
void WriteReaderResult(ReaderErrorList& results, std::string_view reader, PressureError error) {
  results.push_back({.reader = reader, .error = error});
}

// Checks that every reader of `results` reported `expected`; the message names the reader and the case.
void CheckEveryReaderReports(const ReaderErrorList& results, PressureError expected, std::string_view situation) {
  for (const ReaderResult& result : results) {
    EXPECT_EQ(result.error, expected) << result.reader << ": " << situation;
  }
}

// Writes `sentinel` at every one of the first `place_count` places of `values`.
template <typename Values, typename Value>
void WriteSentinel(Values& values, std::size_t place_count, Value sentinel) {
  for (std::size_t place = 0; place < place_count; ++place) {
    values.data()[place] = sentinel;
  }
}

// True when each of the first `place_count` places of `values` still holds `sentinel`.
template <typename Values, typename Value>
bool CheckHoldsSentinel(const Values& values, std::size_t place_count, Value sentinel) {
  for (std::size_t place = 0; place < place_count; ++place) {
    if (values.data()[place] != sentinel) {
      return false;
    }
  }
  return true;
}

// Reader arrays of one grid, all held in CPU memory: the outputs and inputs of the readers of the geometry and of the
// pieces of the solve.
struct Arrays {
  HeldCellValues<std::uint32_t> pocket_of_cell;
  HeldCellValues<std::uint32_t> equation_of_cell;
  HeldCellValues<std::uint32_t> blob_of_cell;
  HeldFaceValues<std::uint8_t> edge_is_open_to_sky;
  HeldFaceValues<std::uint8_t> face_was_solved;
  HeldCellValues<std::uint8_t> cell_was_solved;
  HeldCellValues<double> sensed_volume_ratio;
  HeldCellValues<double> target_volume_ratio;
  HeldCellValues<double> added_volume_rate;
  HeldCellValues<double> pressure;
  HeldCellValues<double> volume_error;
  HeldCellValues<double> pressure_change;
  HeldFaceValues<double> velocity;
  HeldFaceValues<double> push;
  HeldFaceValues<double> inertia;
  std::vector<AirPocket> pocket_list = std::vector<AirPocket>(1);
  SolvedArrays solved;  // Points at `pressure` and `velocity`.
  EquationSceneArrays equation_inputs;  // The inputs of BuildPressureEquations.
};

template <typename Held>
bool TakeBuilt(std::optional<Held> built, Held& target) {
  if (!built.has_value()) {
    return false;
  }
  target = std::move(*built);
  return true;
}

// Builds the reader arrays bound to `staggered_grid`; null when a builder failed.
std::unique_ptr<Arrays> BuildArrays(const grid::StaggeredGrid& staggered_grid) {
  auto arrays = std::make_unique<Arrays>();
  const bool are_cell_values_built =
      TakeBuilt(BuildHeldCellValues<std::uint32_t>(staggered_grid, 0U), arrays->pocket_of_cell)
      && TakeBuilt(BuildHeldCellValues<std::uint32_t>(staggered_grid, 0U), arrays->equation_of_cell)
      && TakeBuilt(BuildHeldCellValues<std::uint32_t>(staggered_grid, 0U), arrays->blob_of_cell)
      && TakeBuilt(BuildHeldCellValues<std::uint8_t>(staggered_grid, std::uint8_t{0}), arrays->cell_was_solved)
      && TakeBuilt(BuildHeldCellValues<double>(staggered_grid, 1.0), arrays->sensed_volume_ratio)
      && TakeBuilt(BuildHeldCellValues<double>(staggered_grid, 1.0), arrays->target_volume_ratio)
      && TakeBuilt(BuildHeldCellValues<double>(staggered_grid, 0.0), arrays->added_volume_rate)
      && TakeBuilt(BuildHeldCellValues<double>(staggered_grid, 0.0), arrays->pressure)
      && TakeBuilt(BuildHeldCellValues<double>(staggered_grid, 0.0), arrays->volume_error)
      && TakeBuilt(BuildHeldCellValues<double>(staggered_grid, 0.0), arrays->pressure_change);
  const bool are_face_values_built =
      TakeBuilt(BuildHeldFaceValues<std::uint8_t>(staggered_grid, std::uint8_t{0}), arrays->edge_is_open_to_sky)
      && TakeBuilt(BuildHeldFaceValues<std::uint8_t>(staggered_grid, std::uint8_t{0}), arrays->face_was_solved)
      && TakeBuilt(BuildHeldFaceValues<double>(staggered_grid, 0.0), arrays->velocity)
      && TakeBuilt(BuildHeldFaceValues<double>(staggered_grid, 0.0), arrays->push)
      && TakeBuilt(BuildHeldFaceValues<double>(staggered_grid, 0.0), arrays->inertia);
  auto equation_inputs = BuildEquationSceneArrays(staggered_grid);
  if (!are_cell_values_built || !are_face_values_built || !equation_inputs.has_value()) {
    return nullptr;
  }
  arrays->equation_inputs = std::move(*equation_inputs);
  arrays->solved = {.pressure = &arrays->pressure.values, .velocity_after_pressure = &arrays->velocity.values};
  return arrays;
}

// The box scene: the grid, the equations' scene arrays, the first geometry (try kFirstTry) and the solids of the thin
// sheet, which split a cell.
struct Scene {
  std::unique_ptr<EquationScene> equation_scene;
  SolidArrays sheet;  // The solids of a call of FindLiquidSurface that fails with kCellSplitBySolid.
  LiquidSurfaceInputs surface_inputs;  // Over the whole box, with the box's solids, try kFirstTry.

  [[nodiscard]] const grid::StaggeredGrid& box_grid() const {
    return equation_scene->test_grid.grid;
  }
  [[nodiscard]] PressureBuffers& buffers() const {
    return *equation_scene->held.buffers;
  }
  [[nodiscard]] const GeometrySnapshot& first_geometry() const {
    return equation_scene->geometry;
  }
  [[nodiscard]] EquationSceneArrays& equation_arrays() const {
    return equation_scene->arrays;
  }
  // The geometry mark kept beside the geometry arrays.
  [[nodiscard]] std::uint64_t& geometry_mark() const {
    return ToPressureArrays(buffers()).geometry_step_try;
  }
  // The inputs of BuildPressureEquations for `geometry`, over the arrays of the scene.
  [[nodiscard]] EquationInputs equation_inputs(const GeometrySnapshot& geometry) const {
    return equation_arrays().inputs(box_grid(), geometry);
  }
};

// Builds the box scene of 8 x 8 x 8 cells of 2 m: liquid everywhere, closed on every side, density kDensity, the step
// kStepDuration, and kPieceVelocity m/s on every interior x piece before pressure. Null when a builder failed.
std::unique_ptr<Scene> BuildScene() {
  auto built_grid = BuildBoxGrid(RunOn::kCpu, {.x = 0.0, .y = 0.0, .z = 0.0}, kCellWidth, {.x = 8, .y = 8, .z = 8});
  if (!built_grid.has_value()) {
    return nullptr;
  }
  auto scene = std::make_unique<Scene>();
  scene->equation_scene = std::make_unique<EquationScene>(std::move(*built_grid));
  EquationScene& equation_scene = *scene->equation_scene;
  const grid::StaggeredGrid& staggered_grid = equation_scene.test_grid.grid;
  auto surface = BuildSurfaceFromFunction(staggered_grid, ComputeDistanceBelowSurface, nullptr, 0.0);
  auto solid = BuildSolidFromFunction(staggered_grid, ComputeDistanceOutsideBox, nullptr, nullptr);
  auto sheet = BuildSolidFromFunction(staggered_grid, ComputeDistanceToSheet, nullptr, nullptr);
  const std::uint32_t block_count = staggered_grid.counts().cell_blocks;
  const BufferSizes sizes = {
      .max_cells = block_count * 64,
      .max_face_pieces = block_count * 240,
      .max_corners = block_count * 125,
      .max_air_pockets = 1,
      .max_free_solids = 1,
      .max_free_solid_pushes = 64,
      .max_boundary_materials = 2,
      .size_level_count = 1,
  };
  auto held = BuildHeldPressureBuffers(sizes, RunOn::kCpu);
  auto equation_arrays = BuildEquationSceneArrays(staggered_grid);
  if (!surface.has_value() || !solid.has_value() || !sheet.has_value() || !held.has_value()
      || !equation_arrays.has_value()) {
    return nullptr;
  }
  equation_scene.surface = std::move(*surface);
  equation_scene.solid = std::move(*solid);
  equation_scene.held = std::move(*held);
  equation_scene.arrays = std::move(*equation_arrays);
  scene->sheet = std::move(*sheet);
  scene->surface_inputs = {
      .grid = &staggered_grid,
      .blocks = staggered_grid.all_blocks(),
      .distance_to_surface = equation_scene.surface.distances(),
      .solids = equation_scene.solid.coverage(),
      .step_start_time = 0.0,
      .step_duration = kStepDuration,
      .step_try = kFirstTry,
  };
  const std::expected<GeometrySnapshot, PressureFailure> geometry =
      FindLiquidSurface(scene->surface_inputs, *equation_scene.held.buffers);
  if (!geometry.has_value()) {
    return nullptr;
  }
  equation_scene.geometry = *geometry;
  const std::size_t cell_place_count = std::size_t{block_count} * grid::kCellPlacesPerBlock;
  for (std::size_t place = 0; place < cell_place_count; ++place) {
    equation_scene.arrays.mixture_density.data()[place] = kDensity;
  }
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  const std::size_t face_place_count = std::size_t{block_count} * grid::kFacePlacesPerBlock;
  for (std::size_t place = 0; place < face_place_count; ++place) {
    const grid::FacePlaceIndex face{static_cast<std::uint32_t>(place)};
    const bool is_interior_x_piece =
        tables.face_piece_kinds[place] == grid::FacePieceKind::kBetweenCells && grid::ToAxis(face) == Axis::kX;
    if (is_interior_x_piece) {
      equation_scene.arrays.velocity_before_pressure.data()[place] = kPieceVelocity;
    }
  }
  return scene;
}

// The first face place of an interior x piece, which touches two cells of liquid; the grid has one.
std::size_t FindFirstInteriorXPiece(const Scene& scene) {
  const grid::GridTables tables = scene.box_grid().tables(RunOn::kCpu);
  const std::size_t face_place_count = std::size_t{scene.box_grid().counts().cell_blocks} * grid::kFacePlacesPerBlock;
  for (std::size_t place = 0; place < face_place_count; ++place) {
    const grid::FacePlaceIndex face{static_cast<std::uint32_t>(place)};
    if (tables.face_piece_kinds[place] == grid::FacePieceKind::kBetweenCells && grid::ToAxis(face) == Axis::kX) {
      return place;
    }
  }
  return face_place_count;
}

// A call of FindLiquidSurface with the sheet as the solid, which splits a cell: it fails with kCellSplitBySolid after
// it has written, so the geometry mark is 0 afterwards.
std::expected<GeometrySnapshot, PressureFailure>
FindLiquidSurfaceThatFails(const Scene& scene, std::uint64_t step_try) {
  LiquidSurfaceInputs inputs = scene.surface_inputs;
  inputs.solids = scene.sheet.coverage();
  inputs.step_try = step_try;
  return FindLiquidSurface(inputs, scene.buffers());
}

// A call of FindLiquidSurface over the box's own solids that succeeds with the mark `step_try`.
std::expected<GeometrySnapshot, PressureFailure>
FindLiquidSurfaceThatSucceeds(const Scene& scene, std::uint64_t step_try) {
  LiquidSurfaceInputs inputs = scene.surface_inputs;
  inputs.step_try = step_try;
  return FindLiquidSurface(inputs, scene.buffers());
}

// Gives each reader of the geometry the snapshot `geometry`, with the arrays `arrays` and the scene arrays
// `equation_arrays` as the other inputs and outputs, and reports each failure. The five readers of the stages, in the
// order of the stages: FindAirPockets, BuildPressureEquations, ComputeEquationIndexes, FindMaterialBoundaries and
// ComputeVolumeCorrectionRate.
ReaderErrorList ReadGeometryWithEveryReader(
    const Scene& scene,
    const GeometrySnapshot& geometry,
    Arrays& arrays,
    const EquationSceneArrays& equation_arrays
) {
  const grid::StaggeredGrid& staggered_grid = scene.box_grid();
  PressureBuffers& buffers = scene.buffers();
  ReaderErrorList results;

  const AirPocketInputs pocket_inputs = {
      .grid = &staggered_grid,
      .blocks = staggered_grid.all_blocks(),
      .geometry = geometry,
      .committed = nullptr,
      .grid_edge_is_open_to_sky = &arrays.edge_is_open_to_sky.values,
      .holds_tracked_gas = nullptr,
      .settings = kPocketSettings,
      .lightest_density = kDensity,
  };
  const AirPocketArrays pocket_outputs = {
      .pocket_of_cell = &arrays.pocket_of_cell.values,
      .pocket_storage = std::span<AirPocket>(arrays.pocket_list),
  };
  WriteReaderResult(results, "FindAirPockets", ToError(FindAirPockets(pocket_inputs, pocket_outputs, buffers)));

  const EquationInputs equation_inputs = equation_arrays.inputs(staggered_grid, geometry);
  WriteReaderResult(results, "BuildPressureEquations", ToError(BuildPressureEquations(equation_inputs, buffers)));

  WriteReaderResult(
      results,
      "ComputeEquationIndexes",
      ToError(ComputeEquationIndexes(geometry, staggered_grid.all_blocks(), arrays.equation_of_cell.values))
  );

  const PressureArrays& pressure_arrays = ToPressureArrays(buffers);
  const MaterialBoundaryInputs boundary_inputs = {
      .grid = &staggered_grid,
      .blocks = staggered_grid.all_blocks(),
      .geometry = geometry,
      .low_material =
          {
              .at_centers = &pressure_arrays.centre_distance,
              .around_surface_cells = {},
              .grid_version = staggered_grid.version(),
              .block_count = staggered_grid.counts().cell_blocks,
              .material_index = 0,
          },
      .high_material =
          {
              .at_centers = &pressure_arrays.centre_distance,
              .around_surface_cells = {},
              .grid_version = staggered_grid.version(),
              .block_count = staggered_grid.counts().cell_blocks,
              .material_index = 1,
          },
      .surface_tension = 0.0,
  };
  WriteReaderResult(results, "FindMaterialBoundaries", ToError(FindMaterialBoundaries(boundary_inputs, buffers)));

  const VolumeCorrectionSettings correction_settings = {
      .correction_duration = kCorrectionDuration,
      .max_rate = kMaxCorrectionRate,
  };
  WriteReaderResult(
      results,
      "ComputeVolumeCorrectionRate",
      ToError(ComputeVolumeCorrectionRate(
          staggered_grid,
          geometry,
          arrays.sensed_volume_ratio.values,
          arrays.target_volume_ratio.values,
          correction_settings,
          arrays.added_volume_rate.values,
          buffers
      ))
  );
  return results;
}

// Gives each piece of the solve that takes an array the equations `equations` and the arrays `arrays`, and reports
// each failure. Pieces of both headers (flow_imbalance.h, coupled_solve_pieces.h), ApplyAddedVolumeRate,
// ComputeBlobOfCell, ApplyPressureLadder and SolvePressure.
ReaderErrorList ReadEquationsWithEveryPiece(const Scene& scene, const PressureEquations& equations, Arrays& arrays) {
  PressureBuffers& buffers = scene.buffers();
  ReaderErrorList results;
  WriteReaderResult(results, "ComputeFaceInertia", ToError(ComputeFaceInertia(equations, arrays.inertia.values)));
  WriteReaderResult(
      results,
      "flow_imbalance ComputePressurePush",
      ToError(ComputePressurePush(equations, arrays.pressure.values, arrays.push.values))
  );
  WriteReaderResult(
      results,
      "ApplyPressure",
      ToError(ApplyPressure(equations, arrays.pressure.values, arrays.velocity.values))
  );
  WriteReaderResult(
      results,
      "ComputeFlowImbalance",
      ToError(ComputeFlowImbalance(equations, arrays.velocity.values, arrays.volume_error.values))
  );
  WriteReaderResult(
      results,
      "CheckFlowImbalance",
      ToError(CheckFlowImbalance(equations, arrays.pressure.values, arrays.velocity.values, kDefaultSettings, buffers))
  );
  WriteReaderResult(
      results,
      "coupled ComputePressurePush",
      ToError(ComputePressurePush(equations, arrays.pressure.values, GivenTerms::kLeftOut, arrays.push.values))
  );
  WriteReaderResult(
      results,
      "ComputeVolumeError",
      ToError(ComputeVolumeError(
          equations,
          arrays.pressure.values,
          arrays.velocity.values,
          GivenTerms::kIncluded,
          arrays.volume_error.values
      ))
  );
  WriteReaderResult(
      results,
      "ComputeOwnWeight",
      ToError(ComputeOwnWeight(equations, nullptr, arrays.pressure_change.values))
  );
  WriteReaderResult(results, "ComputeStartPressure", ToError(ComputeStartPressure(equations, arrays.pressure.values)));
  WriteReaderResult(
      results,
      "ComputeWasSolved",
      ToError(ComputeWasSolved(equations, arrays.face_was_solved.values, arrays.cell_was_solved.values))
  );
  WriteReaderResult(
      results,
      "ApplyZeroMeanToSealedBlobs",
      ToError(ApplyZeroMeanToSealedBlobs(equations, arrays.pressure_change.values, buffers))
  );
  WriteReaderResult(
      results,
      "ApplyPressureOffset",
      ToError(ApplyPressureOffset(equations, arrays.pressure.values, buffers))
  );
  WriteReaderResult(results, "ComputeBlobOfCell", ToError(ComputeBlobOfCell(equations, arrays.blob_of_cell.values)));
  WriteReaderResult(
      results,
      "ApplyPressureLadder",
      ToError(ApplyPressureLadder(equations, arrays.volume_error.values, arrays.pressure_change.values, buffers))
  );
  WriteReaderResult(
      results,
      "SolvePressure",
      ToError(SolvePressure(equations, kDefaultSettings, nullptr, arrays.solved, buffers))
  );
  // Last: a call of ApplyAddedVolumeRate that fails after its mark check leaves the equations unusable (mark 0), as a
  // failed build does, so the pieces after it would report kWrongStageOrder.
  PressureEquations equations_copy = equations;
  WriteReaderResult(
      results,
      "ApplyAddedVolumeRate",
      ToError(ApplyAddedVolumeRate(arrays.added_volume_rate.values, equations_copy, buffers))
  );
  return results;
}

// Gives the two readers of the equations that take no array of the grid, BuildPressureLadder and
// ApplyPressureLadderToArrays (raw pointers), the equations `equations`, and reports each failure.
ReaderErrorList
ReadEquationsWithEquationsOnlyPieces(const Scene& scene, const PressureEquations& equations, Arrays& arrays) {
  PressureBuffers& buffers = scene.buffers();
  ReaderErrorList results;
  WriteReaderResult(results, "BuildPressureLadder", ToError(BuildPressureLadder(equations, nullptr, buffers)));
  WriteReaderResult(
      results,
      "ApplyPressureLadderToArrays",
      ToError(ApplyPressureLadderToArrays(
          equations,
          arrays.volume_error.values.data(),
          arrays.pressure_change.values.data(),
          buffers
      ))
  );
  return results;
}

// One test fixture of the equations: the scene, the reader arrays of its grid and the first equations of the geometry
// of try kFirstTry, with the ladder built for them.
struct Fixture {
  std::unique_ptr<Scene> scene;
  std::unique_ptr<Arrays> arrays;
  PressureEquations first_equations;
};

std::unique_ptr<Fixture> BuildFixture() {
  auto fixture = std::make_unique<Fixture>();
  fixture->scene = BuildScene();
  if (fixture->scene == nullptr) {
    return nullptr;
  }
  fixture->arrays = BuildArrays(fixture->scene->box_grid());
  if (fixture->arrays == nullptr) {
    return nullptr;
  }
  const Scene& scene = *fixture->scene;
  const std::expected<PressureEquations, PressureFailure> equations =
      BuildPressureEquations(scene.equation_inputs(scene.first_geometry()), scene.buffers());
  if (!equations.has_value()) {
    return nullptr;
  }
  fixture->first_equations = *equations;
  // The ladder is built for the first equations, so a later pass over them fails only for the equations' mark.
  if (!BuildPressureLadder(*equations, nullptr, scene.buffers()).has_value()) {
    return nullptr;
  }
  return fixture;
}

// ---- The geometry mark ----

// A failed call of FindLiquidSurface, then each reader of the geometry with the old snapshot and with a snapshot of
// try 0. The case of a failed liquid-field ComputeDistanceToSurface follows as
// FailedLiquidFieldDistance_OldSnapshotIsWrongStageOrder.

TEST(FindLiquidSurface, FailedCall_LaterReadersAreWrongStageOrder) {
  const std::unique_ptr<Fixture> fixture = BuildFixture();
  ASSERT_NE(fixture, nullptr);
  const Scene& scene = *fixture->scene;
  Arrays& arrays = *fixture->arrays;
  const GeometrySnapshot old_snapshot = scene.first_geometry();
  ASSERT_EQ(old_snapshot.step_try, kFirstTry);
  ASSERT_EQ(scene.geometry_mark(), kFirstTry);

  // The new call fails after it has written: the mark is 0, so the old snapshot (copied before) is not valid.
  const std::expected<GeometrySnapshot, PressureFailure> failed = FindLiquidSurfaceThatFails(scene, kSecondTry);
  ASSERT_FALSE(failed.has_value());
  EXPECT_EQ(failed.error().error, PressureError::kCellSplitBySolid);
  EXPECT_EQ(scene.geometry_mark(), 0U);

  // Nothing is written to the outputs that the readers of the geometry promise to leave alone when a check fails:
  // FindAirPockets (pocket_of_cell) and ComputeVolumeCorrectionRate (added_volume_rate). ComputeEquationIndexes
  // leaves equation_of_cell unspecified on failure, and BuildPressureEquations sets the build number to 0 by design,
  // so neither is held to it.
  const std::size_t cell_place_count = std::size_t{scene.box_grid().counts().cell_blocks} * grid::kCellPlacesPerBlock;
  WriteSentinel(arrays.pocket_of_cell.values, cell_place_count, kPocketSentinel);
  WriteSentinel(arrays.added_volume_rate.values, cell_place_count, kRateSentinel);
  CheckEveryReaderReports(
      ReadGeometryWithEveryReader(scene, old_snapshot, arrays, scene.equation_arrays()),
      PressureError::kWrongStageOrder,
      "the old snapshot after a failed FindLiquidSurface"
  );
  EXPECT_TRUE(CheckHoldsSentinel(arrays.pocket_of_cell.values, cell_place_count, kPocketSentinel));
  EXPECT_TRUE(CheckHoldsSentinel(arrays.added_volume_rate.values, cell_place_count, kRateSentinel));

  // A snapshot of try 0 is not valid either, whatever the mark.
  GeometrySnapshot snapshot_of_try_zero = old_snapshot;
  snapshot_of_try_zero.step_try = 0;
  CheckEveryReaderReports(
      ReadGeometryWithEveryReader(scene, snapshot_of_try_zero, arrays, scene.equation_arrays()),
      PressureError::kWrongStageOrder,
      "a snapshot of try 0 after a failed FindLiquidSurface"
  );
}

TEST(ValidityMarksAcrossStages, FindLiquidSurfaceOfAnotherTry_OldSnapshotIsWrongStageOrder) {
  const std::unique_ptr<Fixture> fixture = BuildFixture();
  ASSERT_NE(fixture, nullptr);
  const Scene& scene = *fixture->scene;
  Arrays& arrays = *fixture->arrays;
  const GeometrySnapshot old_snapshot = scene.first_geometry();

  // A control: every reader of the geometry accepts the current snapshot on the box scene, with no error at all. An
  // exact result shows a later change in the order of a reader's checks.
  CheckEveryReaderReports(
      ReadGeometryWithEveryReader(scene, old_snapshot, arrays, scene.equation_arrays()),
      PressureError::kNone,
      "the current snapshot"
  );

  // The same grid, written again with another try: the mark is now kSecondTry.
  const std::expected<GeometrySnapshot, PressureFailure> second = FindLiquidSurfaceThatSucceeds(scene, kSecondTry);
  ASSERT_TRUE(second.has_value());
  ASSERT_EQ(scene.geometry_mark(), kSecondTry);

  CheckEveryReaderReports(
      ReadGeometryWithEveryReader(scene, old_snapshot, arrays, scene.equation_arrays()),
      PressureError::kWrongStageOrder,
      "the snapshot of the earlier try"
  );
  GeometrySnapshot snapshot_of_try_zero = *second;
  snapshot_of_try_zero.step_try = 0;
  CheckEveryReaderReports(
      ReadGeometryWithEveryReader(scene, snapshot_of_try_zero, arrays, scene.equation_arrays()),
      PressureError::kWrongStageOrder,
      "a snapshot of try 0 over a valid mark"
  );
  CheckEveryReaderReports(
      ReadGeometryWithEveryReader(scene, *second, arrays, scene.equation_arrays()),
      PressureError::kNone,
      "the snapshot of the later try"
  );
}

TEST(ValidityMarksAcrossStages, FailedLiquidFieldDistance_OldSnapshotIsWrongStageOrder) {
  const std::unique_ptr<Fixture> fixture = BuildFixture();
  ASSERT_NE(fixture, nullptr);
  const Scene& scene = *fixture->scene;
  Arrays& arrays = *fixture->arrays;
  const GeometrySnapshot old_snapshot = scene.first_geometry();

  const std::vector<particles::MaterialParticlesSettings> materials = {
      {.material_id = 1, .ingredient_count = 1, .max_particle_count = particles::kTestMaxParticleCount},
  };
  auto eighths = BuildCellEighthParticles(RunOn::kCpu, scene.box_grid(), kParticleTopZ, materials);
  ASSERT_TRUE(eighths.has_value());
  const std::array<std::uint8_t, 1> material_is_counted = {1};
  const SurfaceDistanceInputs distance_inputs = {
      .grid = &scene.box_grid(),
      .blocks = scene.box_grid().all_blocks(),
      .particles_try = &eighths->particles_try,
      .material_is_counted = material_is_counted,
      .material_index = kAllLiquidMaterials,
      .particle_radius_in_cell_widths = kHugeRadiusInWidths,
      .surface_tension_max = 0.0,
      .solids = SolidCoverage{.distance_to_solid = nullptr, .solid_normal_velocity = nullptr},
  };

  // The radius times the width overflows, so the call fails after its first write and the geometry mark is 0.
  const std::expected<SurfaceDistances, PressureFailure> distances =
      ComputeDistanceToSurface(distance_inputs, scene.buffers());
  ASSERT_FALSE(distances.has_value());
  EXPECT_EQ(distances.error().error, PressureError::kNotFinite);
  EXPECT_EQ(scene.geometry_mark(), 0U);

  CheckEveryReaderReports(
      ReadGeometryWithEveryReader(scene, old_snapshot, arrays, scene.equation_arrays()),
      PressureError::kWrongStageOrder,
      "the old snapshot after a failed liquid-field ComputeDistanceToSurface"
  );

  // Writing the geometry again gives a valid mark: a later reader accepts the new snapshot.
  const std::expected<GeometrySnapshot, PressureFailure> third = FindLiquidSurfaceThatSucceeds(scene, kThirdTry);
  ASSERT_TRUE(third.has_value());
  CheckEveryReaderReports(
      ReadGeometryWithEveryReader(scene, *third, arrays, scene.equation_arrays()),
      PressureError::kNone,
      "the snapshot after the rewrite"
  );
}

TEST(ValidityMarksAcrossStages, FailedCall_IsWrongStageOrderNeverWrongGridVersion) {
  const std::unique_ptr<Fixture> fixture = BuildFixture();
  ASSERT_NE(fixture, nullptr);
  const Scene& scene = *fixture->scene;
  const GeometrySnapshot old_snapshot = scene.first_geometry();
  auto other_test_grid = BuildBoxGrid(RunOn::kCpu, {}, kCellWidth, {.x = 4, .y = 4, .z = 4});
  ASSERT_TRUE(other_test_grid.has_value());
  const std::unique_ptr<Arrays> other_arrays = BuildArrays(other_test_grid->grid);
  ASSERT_NE(other_arrays, nullptr);
  ASSERT_NE(other_test_grid->grid.counts().cell_blocks, scene.box_grid().counts().cell_blocks);

  const std::expected<GeometrySnapshot, PressureFailure> failed = FindLiquidSurfaceThatFails(scene, kSecondTry);
  ASSERT_FALSE(failed.has_value());

  // The snapshot of the failed call is not valid, and the arrays of another grid do not change the answer: the mark is
  // read first.
  CheckEveryReaderReports(
      ReadGeometryWithEveryReader(scene, old_snapshot, *other_arrays, other_arrays->equation_inputs),
      PressureError::kWrongStageOrder,
      "a snapshot of a failed call with arrays of another grid"
  );
}

// ---- The equations' build number ----

TEST(ValidityMarksAcrossStages, StaleEquations_EveryPieceIsWrongStageOrder) {
  const std::unique_ptr<Fixture> fixture = BuildFixture();
  ASSERT_NE(fixture, nullptr);
  const Scene& scene = *fixture->scene;
  Arrays& arrays = *fixture->arrays;
  const PressureEquations first_equations = fixture->first_equations;
  ASSERT_NE(first_equations.build_number, 0U);

  // A second build on the same buffers (another build): the first equations are stale.
  const std::expected<PressureEquations, PressureFailure> second_equations =
      BuildPressureEquations(scene.equation_inputs(scene.first_geometry()), scene.buffers());
  ASSERT_TRUE(second_equations.has_value());
  ASSERT_NE(second_equations->build_number, first_equations.build_number);

  // The pieces write nothing: every output of the solve holds its sentinel afterwards (the geometry, equations and
  // solve readers; SolvePressure writes pressure and velocity).
  const std::size_t cell_place_count = std::size_t{scene.box_grid().counts().cell_blocks} * grid::kCellPlacesPerBlock;
  const std::size_t face_place_count = std::size_t{scene.box_grid().counts().cell_blocks} * grid::kFacePlacesPerBlock;
  WriteSentinel(arrays.pressure.values, cell_place_count, kValueSentinel);
  WriteSentinel(arrays.volume_error.values, cell_place_count, kValueSentinel);
  WriteSentinel(arrays.pressure_change.values, cell_place_count, kValueSentinel);
  WriteSentinel(arrays.velocity.values, face_place_count, kValueSentinel);
  WriteSentinel(arrays.push.values, face_place_count, kValueSentinel);
  WriteSentinel(arrays.inertia.values, face_place_count, kValueSentinel);
  CheckEveryReaderReports(
      ReadEquationsWithEveryPiece(scene, first_equations, arrays),
      PressureError::kWrongStageOrder,
      "equations of an earlier build"
  );
  EXPECT_TRUE(CheckHoldsSentinel(arrays.pressure.values, cell_place_count, kValueSentinel));
  EXPECT_TRUE(CheckHoldsSentinel(arrays.volume_error.values, cell_place_count, kValueSentinel));
  EXPECT_TRUE(CheckHoldsSentinel(arrays.pressure_change.values, cell_place_count, kValueSentinel));
  EXPECT_TRUE(CheckHoldsSentinel(arrays.velocity.values, face_place_count, kValueSentinel));
  EXPECT_TRUE(CheckHoldsSentinel(arrays.push.values, face_place_count, kValueSentinel));
  EXPECT_TRUE(CheckHoldsSentinel(arrays.inertia.values, face_place_count, kValueSentinel));
  // The ladder was built for the first equations, so these two fail for the stale equations alone.
  CheckEveryReaderReports(
      ReadEquationsWithEquationsOnlyPieces(scene, first_equations, arrays),
      PressureError::kWrongStageOrder,
      "equations of an earlier build"
  );
  EXPECT_TRUE(CheckHoldsSentinel(arrays.volume_error.values, cell_place_count, kValueSentinel));
  EXPECT_TRUE(CheckHoldsSentinel(arrays.pressure_change.values, cell_place_count, kValueSentinel));

  // Equations with build number 0 (mark 0) are not valid either. No ladder carries build number 0, so for the two
  // ladder passes this case alone does not isolate the mark; the unit test
  // LadderBuiltForEarlierEquations_IsWrongStageOrder and the stale-equations case above do.
  PressureEquations unmarked_equations = *second_equations;
  unmarked_equations.build_number = 0;
  CheckEveryReaderReports(
      ReadEquationsWithEveryPiece(scene, unmarked_equations, arrays),
      PressureError::kWrongStageOrder,
      "equations with build number 0"
  );
  CheckEveryReaderReports(
      ReadEquationsWithEquationsOnlyPieces(scene, unmarked_equations, arrays),
      PressureError::kWrongStageOrder,
      "equations with build number 0"
  );

  // A control: the current build is accepted by every piece that takes an array of the grid. Each reports no error but
  // CheckFlowImbalance: the interior x pieces carry kPieceVelocity, which no pressure has removed, so its imbalance is
  // above the limit and it reports kNotConverged. ApplyPressureLadder reads the ladder built for the current
  // equations, so the ladder is built first.
  ASSERT_TRUE(BuildPressureLadder(*second_equations, nullptr, scene.buffers()).has_value());
  for (const ReaderResult& result : ReadEquationsWithEveryPiece(scene, *second_equations, arrays)) {
    const PressureError expected =
        result.reader == "CheckFlowImbalance" ? PressureError::kNotConverged : PressureError::kNone;
    EXPECT_EQ(result.error, expected) << result.reader << ": the current build";
  }
}

TEST(ValidityMarksAcrossStages, EquationsAfterAFailedBuild_AreWrongStageOrderNeverWrongGridVersion) {
  const std::unique_ptr<Fixture> fixture = BuildFixture();
  ASSERT_NE(fixture, nullptr);
  const Scene& scene = *fixture->scene;
  Arrays& arrays = *fixture->arrays;
  const PressureEquations first_equations = fixture->first_equations;
  auto other_test_grid = BuildBoxGrid(RunOn::kCpu, {}, kCellWidth, {.x = 4, .y = 4, .z = 4});
  ASSERT_TRUE(other_test_grid.has_value());
  const std::unique_ptr<Arrays> other_arrays = BuildArrays(other_test_grid->grid);
  ASSERT_NE(other_arrays, nullptr);

  // A build that fails after it has written: a velocity that is not finite on an interior piece.
  const std::size_t bad_piece = FindFirstInteriorXPiece(scene);
  ASSERT_LT(bad_piece, std::size_t{scene.box_grid().counts().cell_blocks} * grid::kFacePlacesPerBlock);
  double& velocity = scene.equation_arrays().velocity_before_pressure.data()[bad_piece];
  const double velocity_before = velocity;
  velocity = std::numeric_limits<double>::quiet_NaN();
  const std::expected<PressureEquations, PressureFailure> failed =
      BuildPressureEquations(scene.equation_inputs(scene.first_geometry()), scene.buffers());
  velocity = velocity_before;
  ASSERT_FALSE(failed.has_value());
  EXPECT_EQ(failed.error().error, PressureError::kBadInput);
  EXPECT_EQ(ToPressureArrays(scene.buffers()).equations_build_number, 0U);

  // The equations kept from before the failed build are mark 0 now; arrays of this grid and of another grid give the
  // same answer: kWrongStageOrder.
  CheckEveryReaderReports(
      ReadEquationsWithEveryPiece(scene, first_equations, arrays),
      PressureError::kWrongStageOrder,
      "equations kept across a failed build"
  );
  CheckEveryReaderReports(
      ReadEquationsWithEveryPiece(scene, first_equations, *other_arrays),
      PressureError::kWrongStageOrder,
      "equations kept across a failed build, with arrays of another grid"
  );
  CheckEveryReaderReports(
      ReadEquationsWithEquationsOnlyPieces(scene, first_equations, arrays),
      PressureError::kWrongStageOrder,
      "equations kept across a failed build"
  );
}

// ---- The mark of the solve ----

TEST(SolvePressure, FailedSolve_MarkIsZero) {
  const std::unique_ptr<Fixture> fixture = BuildFixture();
  ASSERT_NE(fixture, nullptr);
  const Scene& scene = *fixture->scene;
  Arrays& arrays = *fixture->arrays;
  const PressureEquations& equations = fixture->first_equations;

  // One iteration against a limit that no iterate meets: the solve fails, and its mark is 0.
  const SolveSettings one_iteration = {.max_iterations = 1, .max_volume_error_rate = 1e-300};
  arrays.solved.step_try = 77;
  const std::expected<SolveResult, PressureFailure> failed =
      SolvePressure(equations, one_iteration, nullptr, arrays.solved, scene.buffers());
  ASSERT_FALSE(failed.has_value());
  EXPECT_EQ(failed.error().error, PressureError::kNotConverged);
  EXPECT_EQ(arrays.solved.step_try, 0U);

  // A solve that succeeds sets the mark to the equations' step_try, last.
  const std::expected<SolveResult, PressureFailure> accepted =
      SolvePressure(equations, kDefaultSettings, nullptr, arrays.solved, scene.buffers());
  ASSERT_TRUE(accepted.has_value());
  EXPECT_EQ(arrays.solved.step_try, equations.step_try);
  EXPECT_EQ(arrays.solved.step_try, kFirstTry);

  // A failed solve after a success resets the mark again.
  const std::expected<SolveResult, PressureFailure> failed_again =
      SolvePressure(equations, one_iteration, nullptr, arrays.solved, scene.buffers());
  ASSERT_FALSE(failed_again.has_value());
  EXPECT_EQ(arrays.solved.step_try, 0U);
}

// ---- The grid version ----

TEST(ValidityMarksAcrossStages, OtherGridVersion_IsWrongGridVersion) {
  const std::unique_ptr<Fixture> fixture = BuildFixture();
  ASSERT_NE(fixture, nullptr);
  const Scene& scene = *fixture->scene;
  auto other_test_grid = BuildBoxGrid(RunOn::kCpu, {}, kCellWidth, {.x = 4, .y = 4, .z = 4});
  ASSERT_TRUE(other_test_grid.has_value());
  const std::unique_ptr<Arrays> other_arrays = BuildArrays(other_test_grid->grid);
  ASSERT_NE(other_arrays, nullptr);
  ASSERT_NE(other_test_grid->grid.counts().cell_blocks, scene.box_grid().counts().cell_blocks);

  // Valid equations (the fixture built the ladder for them) with the arrays of another grid: every piece that takes
  // an array reports kWrongGridVersion.
  const PressureEquations& equations = fixture->first_equations;
  CheckEveryReaderReports(
      ReadEquationsWithEveryPiece(scene, equations, *other_arrays),
      PressureError::kWrongGridVersion,
      "valid equations with arrays of another grid"
  );
  EXPECT_EQ(ToPressureArrays(scene.buffers()).equations_build_number, 0U);  // ApplyAddedVolumeRate left it 0.

  // A valid snapshot with the arrays of another grid: every reader that takes an array reports kWrongGridVersion, and
  // the geometry mark stays. The equations are built again first, so their build number is not 0 when the readers
  // run; BuildPressureEquations sets it to 0 in every call (a build that fails leaves no equations).
  const GeometrySnapshot& snapshot = scene.first_geometry();
  const std::expected<PressureEquations, PressureFailure> rebuilt =
      BuildPressureEquations(scene.equation_inputs(snapshot), scene.buffers());
  ASSERT_TRUE(rebuilt.has_value());
  ASSERT_NE(ToPressureArrays(scene.buffers()).equations_build_number, 0U);
  const ReaderErrorList geometry_errors =
      ReadGeometryWithEveryReader(scene, snapshot, *other_arrays, other_arrays->equation_inputs);
  for (const ReaderResult& result : geometry_errors) {
    if (result.reader == "FindMaterialBoundaries") {
      continue;  // Its fields are the box's own in every call; one of another grid is given below.
    }
    EXPECT_EQ(result.error, PressureError::kWrongGridVersion) << result.reader << ": arrays of another grid";
  }
  EXPECT_EQ(scene.geometry_mark(), kFirstTry);
  // The build with the arrays of another grid failed with kWrongGridVersion and left the build number 0. The unit test
  // BuildPressureEquations.BadInputsAndStaleArrays_FailBeforeTheFirstWrite (pressure_equations.test.cc) pins the same.
  EXPECT_EQ(ToPressureArrays(scene.buffers()).equations_build_number, 0U);

  // FindMaterialBoundaries reads two fields of the grid's version and block count: one of another grid is wrong.
  const grid::StaggeredGrid& staggered_grid = scene.box_grid();
  const PressureArrays& pressure_arrays = ToPressureArrays(scene.buffers());
  const MaterialBoundaryInputs boundary_inputs = {
      .grid = &staggered_grid,
      .blocks = staggered_grid.all_blocks(),
      .geometry = snapshot,
      .low_material =
          {
              .at_centers = &pressure_arrays.centre_distance,
              .around_surface_cells = {},
              .grid_version = staggered_grid.version(),
              .block_count = staggered_grid.counts().cell_blocks,
              .material_index = 0,
          },
      .high_material =
          {
              .at_centers = &pressure_arrays.centre_distance,
              .around_surface_cells = {},
              .grid_version = other_test_grid->grid.version(),
              .block_count = other_test_grid->grid.counts().cell_blocks,
              .material_index = 1,
          },
      .surface_tension = 0.0,
  };
  EXPECT_EQ(ToError(FindMaterialBoundaries(boundary_inputs, scene.buffers())), PressureError::kWrongGridVersion);
}

// The arrays of a grid with the same cells and so the same block count, at version 2: only the version differs, so
// a reader that compares the block count and not the version would accept them.
TEST(ValidityMarksAcrossStages, SameBlockCountOtherVersion_IsWrongGridVersion) {
  const std::unique_ptr<Fixture> fixture = BuildFixture();
  ASSERT_NE(fixture, nullptr);
  const Scene& scene = *fixture->scene;
  std::vector<grid::CellId> cells;
  for (std::int32_t z = 0; z < 8; ++z) {
    for (std::int32_t y = 0; y < 8; ++y) {
      for (std::int32_t x = 0; x < 8; ++x) {
        cells.push_back(grid::ToCellId(grid::SizeLevel{0}, {.x = x, .y = y, .z = z}));
      }
    }
  }
  const grid::GridInputs other_inputs = {
      .frame = {.origin = {.x = 0.0, .y = 0.0, .z = 0.0}, .biggest_cell_width = kCellWidth, .size_level_count = 1},
      .active_cells = cells,
      .version = {.value = 2},
  };
  auto other_test_grid = grid::BuildTestGrid(
      other_inputs,
      {.max_cell_blocks = scene.box_grid().counts().cell_blocks, .run_on = RunOn::kCpu}
  );
  ASSERT_TRUE(other_test_grid.has_value());
  ASSERT_EQ(other_test_grid->grid.version().value, 2U);
  ASSERT_NE(scene.box_grid().version().value, 2U);
  ASSERT_EQ(other_test_grid->grid.counts().cell_blocks, scene.box_grid().counts().cell_blocks);
  const std::unique_ptr<Arrays> other_arrays = BuildArrays(other_test_grid->grid);
  ASSERT_NE(other_arrays, nullptr);

  CheckEveryReaderReports(
      ReadEquationsWithEveryPiece(scene, fixture->first_equations, *other_arrays),
      PressureError::kWrongGridVersion,
      "valid equations with arrays of the same block count at another version"
  );
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::pressure
