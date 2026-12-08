// The pressure module on scenes with a sealed blob of liquid, on the CPU: FindLiquidSurface, then FindAirPockets, then
// BuildPressureEquations, then SolvePressure, each scene one piece (not batched) on a grid of cells of 0.1 m.
//
// The scenes are a full closed box whose six sides move together (the liquid inside has nowhere to go, so the volume
// the sides push in must add up to nothing), and an open body of water beside a full closed chamber at 500 Pa, each of
// them solved with the chamber on the high x side and on the low x side.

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
#include "fluidity/grid/grid_error.h"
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
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

// clang-tidy: a test expands one branch for each EXPECT_ macro, so a loop of checks counts as complex.
// NOLINTBEGIN(readability-function-cognitive-complexity)

constexpr double kStepDuration = 0.01;  // s.
constexpr double kCellWidth = 0.1;  // m, every cell of both scenes.
constexpr double kPressureSentinel = 7.0e7;  // Pa, in every cell of the caller's pressure array before the solve.
constexpr double kVelocitySentinel = 3.0e7;  // m/s, in every face place of the caller's velocity array before it.
const SolveSettings kDefaultSettings;

// ---- Scenes ----

// The functions and numbers that describe one scene, as the builders of pressure_scenes.h take them.
struct SceneSpec {
  SurfaceDistanceFunction distance_to_surface = nullptr;
  const void* surface_context = nullptr;
  SurfaceDistanceFunction distance_to_solid = nullptr;
  SolidNormalVelocityFunction solid_normal_velocity = nullptr;
  const void* solid_context = nullptr;
};

// Builds the grid's scene: both distance fields, the buffers, the liquid geometry of the try (FindLiquidSurface, the
// first stage of the chain) and the input arrays, all at their defaults. Null when a builder or the stage failed.
std::unique_ptr<EquationScene>
BuildLiquidScene(std::expected<grid::TestGrid, grid::GridFailure> built_grid, const SceneSpec& spec) {
  if (!built_grid.has_value()) {
    return nullptr;
  }
  auto scene = std::make_unique<EquationScene>(std::move(*built_grid));
  const grid::StaggeredGrid& staggered_grid = scene->test_grid.grid;
  auto surface = BuildSurfaceFromFunction(staggered_grid, spec.distance_to_surface, spec.surface_context, 0.0);
  auto solid =
      BuildSolidFromFunction(staggered_grid, spec.distance_to_solid, spec.solid_normal_velocity, spec.solid_context);
  const std::uint32_t block_count = staggered_grid.counts().cell_blocks;
  const BufferSizes sizes = {
      .max_cells = block_count * 64,
      .max_face_pieces = block_count * 240,
      .max_corners = block_count * 125,
      .max_air_pockets = 8,
      .max_free_solids = 1,
      .max_free_solid_pushes = 64,
      .size_level_count = 1,
  };
  auto held = BuildHeldPressureBuffers(sizes, RunOn::kCpu);
  auto arrays = BuildEquationSceneArrays(staggered_grid);
  if (!surface.has_value() || !solid.has_value() || !held.has_value() || !arrays.has_value()) {
    return nullptr;
  }
  scene->surface = std::move(*surface);
  scene->solid = std::move(*solid);
  scene->held = std::move(*held);
  scene->arrays = std::move(*arrays);
  const LiquidSurfaceInputs surface_inputs = {
      .grid = &staggered_grid,
      .blocks = staggered_grid.all_blocks(),
      .distance_to_surface = scene->surface.distances(),
      .solids = scene->solid.coverage(),
      .step_start_time = 0.0,
      .step_duration = kStepDuration,
      .surface_tension_max = 0.0,
      .lightest_density = kEquationDensity,
      .step_try = kEquationStepTry,
  };
  const std::expected<GeometrySnapshot, PressureFailure> geometry =
      FindLiquidSurface(surface_inputs, *scene->held.buffers);
  if (!geometry.has_value()) {
    return nullptr;
  }
  scene->geometry = *geometry;
  return scene;
}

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

// True for a face place that holds a face piece: between two cells, or on the grid's low or high edge.
bool ComputeHasFacePiece(const grid::GridTables& tables, std::size_t place) {
  return tables.face_piece_kinds[place] == grid::FacePieceKind::kBetweenCells
      || tables.face_piece_kinds[place] == grid::FacePieceKind::kGridEdgeLow
      || tables.face_piece_kinds[place] == grid::FacePieceKind::kGridEdgeHigh;
}

// The distance, m, from `position` to the rectangle with corners `low_corner` and `high_corner`, which has no
// thickness: one of its extents is 0.
double ComputeDistanceToRectangle(Vec3 position, Vec3 low_corner, Vec3 high_corner) {
  const double excess_x = std::max({low_corner.x - position.x, position.x - high_corner.x, 0.0});
  const double excess_y = std::max({low_corner.y - position.y, position.y - high_corner.y, 0.0});
  const double excess_z = std::max({low_corner.z - position.z, position.z - high_corner.z, 0.0});
  return std::sqrt((excess_x * excess_x) + (excess_y * excess_y) + (excess_z * excess_z));
}

// The distance to the liquid surface of a scene with no surface in it, m: negative everywhere, so every cell is liquid.
double ComputeDistanceInsideLiquid(Vec3 /*position*/, const void* /*context*/) {
  return -1.0;
}

// ---- Sealed container moved as one ----

constexpr std::int32_t kBoxCellCount = 4;  // Cells on each axis of the sealed container.
constexpr double kBoxSide = static_cast<double>(kBoxCellCount) * kCellWidth;  // m, the container's extent on each axis.
constexpr double kBoxSpeed = 0.1;  // m/s along +x, the velocity of all six sides.

// The distance, m, to the six sides of the closed box [0, kBoxSide]^3: the smallest distance to its six rectangles.
double ComputeDistanceToClosedBox(Vec3 position, const void* /*context*/) {
  const double side = kBoxSide;
  return std::min({
      ComputeDistanceToRectangle(position, {.x = 0.0, .y = 0.0, .z = 0.0}, {.x = 0.0, .y = side, .z = side}),
      ComputeDistanceToRectangle(position, {.x = side, .y = 0.0, .z = 0.0}, {.x = side, .y = side, .z = side}),
      ComputeDistanceToRectangle(position, {.x = 0.0, .y = 0.0, .z = 0.0}, {.x = side, .y = 0.0, .z = side}),
      ComputeDistanceToRectangle(position, {.x = 0.0, .y = side, .z = 0.0}, {.x = side, .y = side, .z = side}),
      ComputeDistanceToRectangle(position, {.x = 0.0, .y = 0.0, .z = 0.0}, {.x = side, .y = side, .z = 0.0}),
      ComputeDistanceToRectangle(position, {.x = 0.0, .y = 0.0, .z = side}, {.x = side, .y = side, .z = side}),
  });
}

// The normal velocity of the six sides, m/s along +axis: the sides move at (kBoxSpeed, 0, 0), so an x face place has
// kBoxSpeed and a y or z face place has 0.
double ComputeBoxSolidVelocity(Vec3 /*face_position*/, Axis axis, const void* /*context*/) {
  return axis == Axis::kX ? kBoxSpeed : 0.0;
}

// The scene of the full closed box 4 x 4 x 4 cells of 0.1 m, the liquid at rest relative to the sides: every x face
// place has kBoxSpeed m/s before pressure, and there is no gravity. Null when a builder failed.
std::unique_ptr<EquationScene> BuildSealedBoxScene() {
  const SceneSpec spec = {
      .distance_to_surface = ComputeDistanceInsideLiquid,
      .surface_context = nullptr,
      .distance_to_solid = ComputeDistanceToClosedBox,
      .solid_normal_velocity = ComputeBoxSolidVelocity,
      .solid_context = nullptr,
  };
  std::unique_ptr<EquationScene> scene = BuildLiquidScene(
      BuildBoxGrid(
          RunOn::kCpu,
          {.x = 0.0, .y = 0.0, .z = 0.0},
          kCellWidth,
          {.x = kBoxCellCount, .y = kBoxCellCount, .z = kBoxCellCount}
      ),
      spec
  );
  if (scene == nullptr) {
    return nullptr;
  }
  WriteVelocityBeforePressure(*scene, Axis::kX, kBoxSpeed);
  return scene;
}

// The design row: all six sides driven at one velocity leave the sealed liquid nothing to absorb, so the blob's
// incompatible_volume_rate is 0 to 1e-12 of the terms that cancel (the sum of |solid_volume_rate| over the face
// pieces, m3/s), and the velocity after pressure equals the solid's: kBoxSpeed on every x face piece and 0 on the
// others, within the solve's limit (max_volume_error_rate times the cell width, m/s).
TEST(PressureScenesBlobs, SealedContainerMovedAsOne_IncompatibleRateIsZero_VelocityIsTheSolids) {
  const std::unique_ptr<SolvedScene> solved = SolveScene(BuildSealedBoxScene());
  ASSERT_NE(solved, nullptr);
  ASSERT_TRUE(solved->result.has_value()) << static_cast<int>(solved->result.error().error);
  const grid::GridTables tables = solved->scene->test_grid.grid.tables(RunOn::kCpu);
  const std::size_t face_place_count =
      std::size_t{solved->scene->test_grid.grid.counts().cell_blocks} * grid::kFacePlacesPerBlock;

  double sum_of_absolute_solid_volume_rates = 0.0;
  for (std::size_t place = 0; place < face_place_count; ++place) {
    if (ComputeHasFacePiece(tables, place)) {
      sum_of_absolute_solid_volume_rates +=
          std::abs(solved->scene->geometry.face_pieces->data()[place].solid_volume_rate);
    }
  }
  // The two x sides, each 0.4 m x 0.4 m, move at 0.1 m/s along x: 2 x 0.16 m2 x 0.1 m/s = 0.032 m3/s of terms that
  // cancel. The y and z sides move along their own planes and add nothing.
  EXPECT_NEAR(sum_of_absolute_solid_volume_rates, 2.0 * kBoxSide * kBoxSide * kBoxSpeed, 1e-12);

  ASSERT_EQ(solved->result->blobs.size(), std::size_t{1});
  const PressureBlob& blob = solved->result->blobs[0];
  EXPECT_EQ(blob.blob_class, BlobClass::kSealed);
  EXPECT_LE(std::abs(blob.incompatible_volume_rate), 1e-12 * sum_of_absolute_solid_volume_rates);

  const double velocity_bound = kDefaultSettings.max_volume_error_rate * kCellWidth;
  std::size_t x_piece_count = 0;
  for (std::size_t place = 0; place < face_place_count; ++place) {
    if (!ComputeHasFacePiece(tables, place)) {
      continue;
    }
    const grid::FacePlaceIndex face{static_cast<std::uint32_t>(place)};
    const bool is_x_piece = grid::ToAxis(face) == Axis::kX;
    x_piece_count += is_x_piece ? 1U : 0U;
    EXPECT_NEAR(solved->velocity_after.values.data()[place], is_x_piece ? kBoxSpeed : 0.0, velocity_bound)
        << "face place " << place;
  }
  EXPECT_GT(x_piece_count, std::size_t{0});
}

// ---- Two blobs, one sealed ----

constexpr double kWaterHeight = 0.3;  // m, the open water's surface height.
constexpr double kWallX = 0.4;  // m, the solid wall between the water and the chamber.
constexpr double kChamberPressure = 500.0;  // Pa, the carried pressure of every cell of the chamber.
constexpr std::int32_t kSceneCellCountAlongX = 8;  // Cells along x; y and z have kSceneCellCountAcross.
constexpr std::int32_t kSceneCellCountAcross = 4;  // Cells along y and along z.
constexpr double kSceneLength = static_cast<double>(kSceneCellCountAlongX) * kCellWidth;  // m, extent along x.
constexpr double kSceneHeight = static_cast<double>(kSceneCellCountAcross) * kCellWidth;  // m, extent along y and z.

// Which side of the wall holds the chamber.
enum class ChamberSide : std::uint8_t {
  kHighX,  // The chamber is x > kWallX; the water is x < kWallX.
  kLowX,  // The mirror image: the chamber is x < kWallX; the water is x > kWallX.
};

// True when `position_x` m lies in the chamber. The wall's own plane counts with the chamber, on both sides, so the
// wall's corners read as liquid in both scenes and the one is the mirror image of the other.
bool ComputeIsInChamber(double position_x, ChamberSide chamber_side) {
  return chamber_side == ChamberSide::kHighX ? position_x > kWallX - (0.5 * kCellWidth)
                                             : position_x < kWallX + (0.5 * kCellWidth);
}

// The distance to the liquid surface, m: the water's surface z - kWaterHeight outside the chamber, and -1 (all liquid)
// in it. `context` is a `const ChamberSide*`.
double ComputeDistanceToWaterAndChamber(Vec3 position, const void* context) {
  const ChamberSide chamber_side = *static_cast<const ChamberSide*>(context);
  return ComputeIsInChamber(position.x, chamber_side) ? -1.0 : position.z - kWaterHeight;
}

// The distance, m, to the solids of the scene: the open-top box around the whole grid, the wall at x = kWallX across
// it, and the lid over the chamber at z = kSceneHeight. `context` is a `const ChamberSide*`.
double ComputeDistanceToWallsAndLid(Vec3 position, const void* context) {
  const ChamberSide chamber_side = *static_cast<const ChamberSide*>(context);
  const contact::DomainBox box = {
      .low_corner = {.x = 0.0, .y = 0.0, .z = 0.0},
      .high_corner = {.x = kSceneLength, .y = kSceneHeight, .z = kSceneHeight},
  };
  const double lid_low_x = chamber_side == ChamberSide::kHighX ? kWallX : 0.0;
  const double lid_high_x = chamber_side == ChamberSide::kHighX ? kSceneLength : kWallX;
  return std::min({
      DistanceToOpenTopBox(position, &box),
      ComputeDistanceToRectangle(
          position,
          {.x = kWallX, .y = 0.0, .z = 0.0},
          {.x = kWallX, .y = kSceneHeight, .z = kSceneHeight}
      ),
      ComputeDistanceToRectangle(
          position,
          {.x = lid_low_x, .y = 0.0, .z = kSceneHeight},
          {.x = lid_high_x, .y = kSceneHeight, .z = kSceneHeight}
      ),
  });
}

// The scene of the open water to kWaterHeight beside the full closed chamber, 8 x 4 x 4 cells of 0.1 m, under gravity
// (every z face place has -g dt m/s before pressure), with kChamberPressure carried by every chamber cell. Null when
// a builder failed.
std::unique_ptr<EquationScene> BuildTwoBlobScene(ChamberSide chamber_side) {
  const SceneSpec spec = {
      .distance_to_surface = ComputeDistanceToWaterAndChamber,
      .surface_context = &chamber_side,
      .distance_to_solid = ComputeDistanceToWallsAndLid,
      .solid_normal_velocity = nullptr,
      .solid_context = &chamber_side,
  };
  std::unique_ptr<EquationScene> scene = BuildLiquidScene(
      BuildBoxGrid(
          RunOn::kCpu,
          {.x = 0.0, .y = 0.0, .z = 0.0},
          kCellWidth,
          {.x = kSceneCellCountAlongX, .y = kSceneCellCountAcross, .z = kSceneCellCountAcross}
      ),
      spec
  );
  if (scene == nullptr) {
    return nullptr;
  }
  WriteVelocityBeforePressure(*scene, Axis::kZ, -kEquationGravity * kStepDuration);
  const grid::GridTables tables = scene->test_grid.grid.tables(RunOn::kCpu);
  const std::size_t cell_place_count =
      std::size_t{scene->test_grid.grid.counts().cell_blocks} * grid::kCellPlacesPerBlock;
  for (std::size_t place = 0; place < cell_place_count; ++place) {
    const double centre_x = grid::ComputeCellCenter(tables, grid::CellPlaceIndex{static_cast<std::uint32_t>(place)}).x;
    const bool is_chamber_cell = chamber_side == ChamberSide::kHighX ? centre_x > kWallX : centre_x < kWallX;
    if (is_chamber_cell) {
      scene->arrays.carried_pressure.data()[place] = kChamberPressure;
    }
  }
  return scene;
}

// The pressure at the centre of an equation cell that the solve wrote, Pa, with the cell's centre, m.
struct CellPressure {
  Vec3 centre{};  // m.
  double pressure = 0;  // Pa.
  double carried_pressure = 0;  // Pa.
  double filled_volume = 0;  // m3.
  std::uint32_t blob_index = 0;
};

// Gives one entry per pressure equation of `solved`, in equation order: the cell's centre, its filled volume, its
// carried pressure and blob, and the pressure that the solve wrote to the caller's array at the cell.
std::vector<CellPressure> ReadCellPressures(const SolvedScene& solved) {
  const grid::GridTables tables = solved.scene->test_grid.grid.tables(RunOn::kCpu);
  const PressureArrays& arrays = ToPressureArrays(*solved.scene->held.buffers);
  std::vector<CellPressure> cells;
  for (std::uint32_t equation = 0; equation < solved.equations.equation_count; ++equation) {
    const CellEquation& cell_equation = arrays.cell_equations.data()[equation];
    cells.push_back({
        .centre = grid::ComputeCellCenter(tables, cell_equation.cell_index),
        .pressure = solved.pressure.values.data()[cell_equation.cell_index.value],
        .carried_pressure = cell_equation.carried_pressure,
        .filled_volume = cell_equation.filled_volume,
        .blob_index = cell_equation.blob_index,
    });
  }
  return cells;
}

// The two blobs of a solved two-blob scene: the index of the sealed one and the index of the open one in
// result.blobs, or kNoBlob when a class is missing or repeated.
constexpr std::uint32_t kNoBlob = 0xFFFFFFFFU;
struct BlobIndices {
  std::uint32_t sealed = kNoBlob;
  std::uint32_t open = kNoBlob;
};

BlobIndices FindBlobIndices(const SolvedScene& solved) {
  BlobIndices found;
  std::size_t sealed_count = 0;
  std::size_t open_count = 0;
  for (std::size_t index = 0; index < solved.result->blobs.size(); ++index) {
    const BlobClass blob_class = solved.result->blobs[index].blob_class;
    if (blob_class == BlobClass::kSealed) {
      found.sealed = static_cast<std::uint32_t>(index);
      ++sealed_count;
    } else if (blob_class == BlobClass::kHasReferencePressure) {
      found.open = static_cast<std::uint32_t>(index);
      ++open_count;
    }
  }
  if (sealed_count != 1 || open_count != 1 || solved.result->blobs.size() != 2) {
    return {};
  }
  return found;
}

// The open water is referenced to air: its own pressure follows from the surface (rho g (height - z), Pa, within the
// solve's limit of the velocity times the density and the depth over the step), and the sealed chamber's mean pressure,
// weighted by filled_volume, is its mean carried_pressure kChamberPressure to 1e-9 relative.
void CheckTwoBlobScene(ChamberSide chamber_side) {
  const std::unique_ptr<SolvedScene> solved = SolveScene(BuildTwoBlobScene(chamber_side));
  ASSERT_NE(solved, nullptr);
  ASSERT_TRUE(solved->result.has_value()) << static_cast<int>(solved->result.error().error);
  const BlobIndices blobs = FindBlobIndices(*solved);
  ASSERT_NE(blobs.sealed, kNoBlob);
  ASSERT_NE(blobs.open, kNoBlob);

  double chamber_volume = 0.0;
  double pressure_volume = 0.0;
  double carried_volume = 0.0;
  const double velocity_bound = kDefaultSettings.max_volume_error_rate * kCellWidth;
  const double water_pressure_bound = velocity_bound * kEquationDensity * kWaterHeight / kStepDuration;
  double largest_water_error = 0.0;
  std::size_t water_count = 0;
  for (const CellPressure& cell : ReadCellPressures(*solved)) {
    if (cell.blob_index == blobs.sealed) {
      chamber_volume += cell.filled_volume;
      pressure_volume += cell.filled_volume * cell.pressure;
      carried_volume += cell.filled_volume * cell.carried_pressure;
      continue;
    }
    // The water's cells away from the wall, whose surface is flat at kWaterHeight.
    const double distance_to_wall = std::abs(cell.centre.x - kWallX);
    if (distance_to_wall > 1.5 * kCellWidth) {
      const double hydrostatic_pressure = kEquationDensity * kEquationGravity * (kWaterHeight - cell.centre.z);
      largest_water_error = std::max(largest_water_error, std::abs(cell.pressure - hydrostatic_pressure));
      ++water_count;
    }
  }
  // The chamber is 0.4 x 0.4 x 0.4 m, 0.064 m3, and every cell of it keeps its whole volume, also where two solid
  // planes meet on opposite sides of the cell: the solid has no thickness, so the open part fills the cell.
  EXPECT_NEAR(chamber_volume, 0.4 * 0.4 * 0.4, 1e-12);
  const double mean_pressure = pressure_volume / chamber_volume;
  const double mean_carried_pressure = carried_volume / chamber_volume;
  EXPECT_NEAR(mean_carried_pressure, kChamberPressure, 1e-9 * kChamberPressure);
  EXPECT_NEAR(mean_pressure, mean_carried_pressure, 1e-9 * kChamberPressure) << "mean pressure " << mean_pressure;
  EXPECT_GT(water_count, std::size_t{0});
  EXPECT_LE(largest_water_error, water_pressure_bound);
}

TEST(PressureScenesBlobs, TwoBlobsOneSealed_ChamberOnHighX_OpenWaterToAir_ChamberMeanIsCarriedMean) {
  CheckTwoBlobScene(ChamberSide::kHighX);
}

TEST(PressureScenesBlobs, TwoBlobsOneSealed_ChamberOnLowX_OpenWaterToAir_ChamberMeanIsCarriedMean) {
  CheckTwoBlobScene(ChamberSide::kLowX);
}

// The largest |pressure difference|, Pa, between each equation cell of `high_cells` and the cell of `low_cells` at the
// mirror position x -> kSceneLength - x, and the number of cells of `high_cells` that have such a partner.
struct MirroredDifference {
  double largest_difference = 0;  // Pa.
  std::size_t matched_count = 0;
};

// clang-tidy: the two vectors are the two scenes' cells, named by their side; the swappable-parameters check flags
// them. NOLINTBEGIN(bugprone-easily-swappable-parameters)
MirroredDifference
ComputeMirroredDifference(const std::vector<CellPressure>& high_cells, const std::vector<CellPressure>& low_cells) {
  MirroredDifference result;
  for (const CellPressure& cell : high_cells) {
    for (const CellPressure& mirror_cell : low_cells) {
      const bool is_mirror_position = std::abs(mirror_cell.centre.x - (kSceneLength - cell.centre.x)) < 1e-9
          && std::abs(mirror_cell.centre.y - cell.centre.y) < 1e-9
          && std::abs(mirror_cell.centre.z - cell.centre.z) < 1e-9;
      if (is_mirror_position) {
        result.largest_difference = std::max(result.largest_difference, std::abs(cell.pressure - mirror_cell.pressure));
        ++result.matched_count;
        break;
      }
    }
  }
  return result;
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// The scene mirrored in x gives the same pressure at each position: for every equation cell of the chamber-on-high-x
// scene, the cell at the mirror position x -> kSceneLength - x of the other scene has the same pressure, and the two
// scenes have the same cells. With a stop rule tighter than 1e-9 of the largest pressure (2452.5 Pa, a water cell:
// rho g x 0.25 m) the two solves agree to 1e-9 of it. With the default rule (2e-5 1/s) the two differ by the path of
// the solve, under 1e-12 Pa in this scene (measured 4.5e-13 Pa), which is far inside the pressure that the rule leaves
// open (water_pressure_bound, 0.06 Pa).
TEST(PressureScenesBlobs, TwoBlobsOneSealed_MirroredInX_GivesTheSamePressureByPosition) {
  SolveSettings tight_settings;
  tight_settings.max_volume_error_rate = 1e-13;
  tight_settings.max_iterations = 5000;
  const std::unique_ptr<SolvedScene> high = SolveSceneWith(BuildTwoBlobScene(ChamberSide::kHighX), tight_settings);
  const std::unique_ptr<SolvedScene> low = SolveSceneWith(BuildTwoBlobScene(ChamberSide::kLowX), tight_settings);
  ASSERT_NE(high, nullptr);
  ASSERT_NE(low, nullptr);
  ASSERT_TRUE(high->result.has_value()) << static_cast<int>(high->result.error().error);
  ASSERT_TRUE(low->result.has_value()) << static_cast<int>(low->result.error().error);
  const std::vector<CellPressure> high_cells = ReadCellPressures(*high);
  const std::vector<CellPressure> low_cells = ReadCellPressures(*low);
  ASSERT_EQ(high_cells.size(), low_cells.size());
  double largest_pressure = 0.0;
  for (const CellPressure& cell : high_cells) {
    largest_pressure = std::max(largest_pressure, std::abs(cell.pressure));
  }
  ASSERT_GT(largest_pressure, 0.0);
  const MirroredDifference tight = ComputeMirroredDifference(high_cells, low_cells);
  EXPECT_EQ(tight.matched_count, high_cells.size());
  EXPECT_LE(tight.largest_difference, 1e-9 * largest_pressure) << "largest pressure " << largest_pressure << " Pa";

  const std::unique_ptr<SolvedScene> default_high = SolveScene(BuildTwoBlobScene(ChamberSide::kHighX));
  const std::unique_ptr<SolvedScene> default_low = SolveScene(BuildTwoBlobScene(ChamberSide::kLowX));
  ASSERT_NE(default_high, nullptr);
  ASSERT_NE(default_low, nullptr);
  ASSERT_TRUE(default_high->result.has_value());
  ASSERT_TRUE(default_low->result.has_value());
  const MirroredDifference by_default =
      ComputeMirroredDifference(ReadCellPressures(*default_high), ReadCellPressures(*default_low));
  const double velocity_bound = kDefaultSettings.max_volume_error_rate * kCellWidth;
  const double water_pressure_bound = velocity_bound * kEquationDensity * kWaterHeight / kStepDuration;
  EXPECT_EQ(by_default.matched_count, high_cells.size());
  EXPECT_LE(by_default.largest_difference, water_pressure_bound);
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::pressure
