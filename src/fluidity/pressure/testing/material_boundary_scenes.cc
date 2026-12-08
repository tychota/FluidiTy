#include "fluidity/pressure/testing/material_boundary_scenes.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/failure_mapping.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/liquid_surface.h"
#include "fluidity/pressure/material_boundary.h"
#include "fluidity/pressure/material_boundary_steps.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/surface_tension.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

// No solid anywhere: the distance to the solid is +1 m.
double ComputeDistanceToNoSolid(Vec3 /*position*/, const void* /*context*/) {
  return 1.0;
}

BufferSizes BuildSizesForBlocks(std::uint32_t block_count) {
  return {
      .max_cells = block_count * 64,
      .max_face_pieces = block_count * 240,
      .max_corners = block_count * 125,
      .max_air_pockets = 8,
      .max_free_solids = 3,
      .max_free_solid_pushes = 64,
      .max_boundary_materials = 2,
      .size_level_count = 1,
  };
}

std::unexpected<PressureFailure> BuildFailureOf(const grid::GridFailure& failure) {
  return std::unexpected(ToPressureFailure(failure));
}

std::unexpected<PressureFailure> BuildFailureOf(BufferError error, std::uint64_t bytes) {
  return std::unexpected(ToPressureFailure(error, bytes));
}

// The scene of three fields on a CPU grid: the buffers and the geometry of the try. Null when a builder failed.
std::unique_ptr<BoundaryScene> BuildScene(
    grid::TestGrid test_grid,
    SurfaceArrays all_liquids,
    SurfaceArrays low_material,
    SurfaceArrays high_material,
    SurfaceDistanceFunction distance_to_solid
) {
  auto solids = BuildSolidFromFunction(
      test_grid.grid,
      distance_to_solid == nullptr ? ComputeDistanceToNoSolid : distance_to_solid,
      nullptr,
      nullptr
  );
  auto held = BuildHeldPressureBuffers(BuildSizesForBlocks(test_grid.grid.counts().cell_blocks), RunOn::kCpu);
  if (!solids.has_value() || !held.has_value()) {
    return nullptr;
  }
  auto scene = std::make_unique<BoundaryScene>(std::move(test_grid));
  scene->all_liquids = std::move(all_liquids);
  scene->low_material = std::move(low_material);
  scene->high_material = std::move(high_material);
  scene->solids = std::move(*solids);
  scene->held = std::move(*held);
  const LiquidSurfaceInputs surface_inputs = {
      .grid = &scene->test_grid.grid,
      .blocks = scene->test_grid.grid.all_blocks(),
      .distance_to_surface = scene->all_liquids.distances(),
      .solids = scene->solids.coverage(),
      .step_start_time = 0.0,
      .step_duration = 0.01,
      .step_try = kBoundaryStepTry,
  };
  const std::expected<GeometrySnapshot, PressureFailure> geometry =
      FindLiquidSurface(surface_inputs, *scene->held.buffers);
  if (!geometry.has_value()) {
    return nullptr;
  }
  scene->geometry = *geometry;
  return scene;
}

std::expected<grid::TestGrid, grid::GridFailure> BuildGridOfKind(RunOn run_on, BoundaryGridKind grid_kind) {
  switch (grid_kind) {
    case BoundaryGridKind::kLayeredBox:
      return BuildLayeredBoxGrid(run_on);
    case BoundaryGridKind::kLayeredTwoSizeLevels:
      return BuildLayeredTwoSizeLevelGrid(run_on);
    case BoundaryGridKind::kDropBox:
      return BuildDropBoxGrid(run_on);
    case BoundaryGridKind::kDropTwoSizeLevels:
      return BuildDropTwoSizeLevelGrid(run_on);
    case BoundaryGridKind::kSmallCellBox:
      break;
  }
  return BuildBoxGrid(run_on, {.x = 0.0, .y = 0.0, .z = 0.0}, 0.1, {.x = 4, .y = 4, .z = 4});
}

// The thin solid plate of thickness 0.01 m centred on z = 0.25 m: the distance to its surface, m, negative inside. The
// lattice planes z = 0.25 m lie 0.005 m inside it, so no round-off of a corner position can open a face.
double ComputeDistanceToPlateAt0Point25(Vec3 position, const void* /*context*/) {
  return std::abs(position.z - 0.25) - 0.005;
}

// The layer of solid from z = 0.24 m to 0.31 m, which holds the cells from z = 0.25 m to 0.30 m with 0.01 m to spare on
// each side: the distance to its surface, m, negative inside.
double ComputeDistanceToLayerFrom0Point24To0Point31(Vec3 position, const void* /*context*/) {
  return std::max(0.24 - position.z, position.z - 0.31);
}

// The liquids below z = 0.25 m are air: the all-liquids field is positive there and negative up to the top at 0.6 m.
double ComputeDistanceToLiquidAbove0Point25(Vec3 position, const void* /*context*/) {
  return std::max(0.25 - position.z, position.z - 0.6);
}

// The water's field of the air case: z - 0.2375 m everywhere, so negative in the air cells under the boundary.
double ComputeDistanceToWaterBelow0Point2375(Vec3 position, const void* /*context*/) {
  return position.z - 0.2375;
}

// The oil's field of the air case: negative from z = 0.2375 m up to the top at 0.6 m.
double ComputeDistanceToOilFrom0Point2375To0Point6(Vec3 position, const void* /*context*/) {
  return std::max(0.2375 - position.z, position.z - 0.6);
}

// The CPU scene of a layered case with a blocker.
std::unique_ptr<BoundaryScene> BuildBlockedLayeredScene(grid::TestGrid test_grid, const BoundaryCase& boundary_case) {
  switch (boundary_case.blocker) {
    case BoundaryBlocker::kThinSolidOnTheBoundaryFaces:
      return BuildLayeredScene(
          std::move(test_grid),
          boundary_case.boundary_height,
          boundary_case.top_height,
          ComputeDistanceToPlateAt0Point25
      );
    case BoundaryBlocker::kSolidCellsHoldingWater:
      return BuildLayeredScene(
          std::move(test_grid),
          boundary_case.boundary_height,
          boundary_case.top_height,
          ComputeDistanceToLayerFrom0Point24To0Point31
      );
    case BoundaryBlocker::kAirCellsHoldingWater:
      return BuildSceneFromFunctions(
          std::move(test_grid),
          {
              .distance_to_all_liquids = ComputeDistanceToLiquidAbove0Point25,
              .distance_to_water = ComputeDistanceToWaterBelow0Point2375,
              .distance_to_oil = ComputeDistanceToOilFrom0Point2375To0Point6,
          },
          nullptr
      );
    case BoundaryBlocker::kNone:
      break;
  }
  return BuildLayeredScene(std::move(test_grid), boundary_case.boundary_height, boundary_case.top_height);
}

// The CPU scene of a case, before its corruption.
std::unique_ptr<BoundaryScene> BuildCpuSceneOfCase(const BoundaryCase& boundary_case) {
  std::expected<grid::TestGrid, grid::GridFailure> test_grid = BuildGridOfKind(RunOn::kCpu, boundary_case.grid_kind);
  if (!test_grid.has_value()) {
    return nullptr;
  }
  if (boundary_case.blocker != BoundaryBlocker::kNone) {
    return BuildBlockedLayeredScene(std::move(*test_grid), boundary_case);
  }
  if (boundary_case.shape == BoundaryShape::kSphere) {
    return BuildSphereScene(std::move(*test_grid), boundary_case.sphere);
  }
  return BuildLayeredScene(std::move(*test_grid), boundary_case.boundary_height, boundary_case.top_height);
}

// Sets the low material's centre distance to NaN at every cell place that is 5 modulo 211.
void ApplyNotFiniteCentres(BoundaryScene& scene) {
  double* centres = scene.low_material.stored->at_centers.data();
  const std::size_t cell_count = std::size_t{scene.test_grid.grid.counts().cell_blocks} * grid::kCellPlacesPerBlock;
  for (std::size_t place = 5; place < cell_count; place += 211) {
    centres[place] = std::numeric_limits<double>::quiet_NaN();
  }
}

// Builds a GPU buffer holding `values`, one entry at least.
template <typename Value>
std::expected<Buffer<Value>, PressureFailure> BuildGpuCopy(std::span<const Value> values) {
  auto buffer = BuildBuffer<Value>(RunOn::kGpu, values.empty() ? 1 : values.size());
  if (!buffer.has_value()) {
    return BuildFailureOf(buffer.error(), values.size_bytes());
  }
  if (values.empty()) {
    return std::move(*buffer);
  }
  const std::expected<void, BufferError> written = WriteBuffer<Value>(values, *buffer);
  if (!written.has_value()) {
    return BuildFailureOf(written.error(), values.size_bytes());
  }
  return std::move(*buffer);
}

// Copies the geometry arrays written on the CPU to the buffers on the GPU, binds them to the GPU grid and points the
// scene's snapshot at them.
std::expected<void, PressureFailure> CopyGeometryToGpu(BoundaryScene& scene, PressureArrays& gpu_arrays) {
  const PressureArrays& cpu_arrays = ToPressureArrays(*scene.cpu_held.buffers);
  const grid::StaggeredGrid& gpu_grid = scene.grid();
  const std::size_t cell_count = std::size_t{gpu_grid.counts().cell_blocks} * grid::kCellPlacesPerBlock;
  const std::size_t face_count = std::size_t{gpu_grid.counts().cell_blocks} * grid::kFacePlacesPerBlock;
  if (const std::expected<void, grid::GridFailure> bound = grid::ApplyGridVersion(gpu_arrays.cell_geometry, gpu_grid);
      !bound.has_value()) {
    return BuildFailureOf(bound.error());
  }
  if (const std::expected<void, grid::GridFailure> bound =
          grid::ApplyGridVersion(gpu_arrays.face_piece_geometry, gpu_grid);
      !bound.has_value()) {
    return BuildFailureOf(bound.error());
  }
  std::vector<CellGeometry> cells(cell_count);
  std::vector<FacePieceGeometry> face_pieces(face_count);
  if (const std::expected<void, grid::GridFailure> read =
          grid::ReadValues<CellGeometry>(cpu_arrays.cell_geometry, std::span<CellGeometry>(cells));
      !read.has_value()) {
    return BuildFailureOf(read.error());
  }
  if (const std::expected<void, grid::GridFailure> read = grid::ReadValues<FacePieceGeometry>(
          cpu_arrays.face_piece_geometry,
          std::span<FacePieceGeometry>(face_pieces)
      );
      !read.has_value()) {
    return BuildFailureOf(read.error());
  }
  if (const std::expected<void, grid::GridFailure> written =
          grid::WriteValues<CellGeometry>(std::span<const CellGeometry>(cells), &gpu_arrays.cell_geometry);
      !written.has_value()) {
    return BuildFailureOf(written.error());
  }
  if (const std::expected<void, grid::GridFailure> written = grid::WriteValues<FacePieceGeometry>(
          std::span<const FacePieceGeometry>(face_pieces),
          &gpu_arrays.face_piece_geometry
      );
      !written.has_value()) {
    return BuildFailureOf(written.error());
  }
  gpu_arrays.geometry_step_try = kBoundaryStepTry;
  scene.geometry.cells = &gpu_arrays.cell_geometry;
  scene.geometry.face_pieces = &gpu_arrays.face_piece_geometry;
  scene.geometry.grid_version = gpu_grid.version();
  scene.geometry.arrays_step_try = &gpu_arrays.geometry_step_try;
  return {};
}

// Turns a CPU scene into a GPU scene on `gpu_grid`: copies the two material fields and the geometry to the GPU.
std::expected<void, PressureFailure> ApplyGpuCopies(BoundaryScene& scene, grid::TestGrid gpu_grid) {
  scene.gpu_grid.emplace(std::move(gpu_grid));
  scene.run_on = RunOn::kGpu;
  const SurfaceArrays::Stored& low = *scene.low_material.stored;
  const SurfaceArrays::Stored& high = *scene.high_material.stored;
  const std::size_t cell_count = std::size_t{scene.grid().counts().cell_blocks} * grid::kCellPlacesPerBlock;
  auto low_centres = BuildGpuCopy<double>(std::span<const double>(low.at_centers.data(), cell_count));
  auto high_centres = BuildGpuCopy<double>(std::span<const double>(high.at_centers.data(), cell_count));
  auto low_records = BuildGpuCopy<DistancesAtCurvaturePoints>(
      std::span<const DistancesAtCurvaturePoints>(low.around_surface_cells.data(), low.around_surface_cells.size())
  );
  auto high_records = BuildGpuCopy<DistancesAtCurvaturePoints>(
      std::span<const DistancesAtCurvaturePoints>(high.around_surface_cells.data(), high.around_surface_cells.size())
  );
  if (!low_centres.has_value()) {
    return std::unexpected(low_centres.error());
  }
  if (!high_centres.has_value()) {
    return std::unexpected(high_centres.error());
  }
  if (!low_records.has_value()) {
    return std::unexpected(low_records.error());
  }
  if (!high_records.has_value()) {
    return std::unexpected(high_records.error());
  }
  scene.gpu_low_centre_distances = std::move(*low_centres);
  scene.gpu_high_centre_distances = std::move(*high_centres);
  scene.gpu_low_around_surface_cells = std::move(*low_records);
  scene.gpu_high_around_surface_cells = std::move(*high_records);
  scene.gpu_low_around_surface_cell_count = low.around_surface_cells.size();
  scene.gpu_high_around_surface_cell_count = high.around_surface_cells.size();

  scene.cpu_held = std::move(scene.held);
  auto held = BuildHeldPressureBuffers(BuildSizesForBlocks(scene.grid().counts().cell_blocks), RunOn::kGpu);
  if (!held.has_value()) {
    return std::unexpected(held.error());
  }
  scene.held = std::move(*held);
  return CopyGeometryToGpu(scene, ToPressureArrays(*scene.held.buffers));
}

SurfaceDistances ToDistancesOnGpu(
    const Buffer<double>& centre_distances,
    const Buffer<DistancesAtCurvaturePoints>& around_surface_cells,
    std::size_t around_surface_cell_count,
    const grid::StaggeredGrid& staggered_grid,
    std::uint32_t material_index
) {
  return {
      .at_corners = nullptr,
      .at_centers = &centre_distances,
      .around_surface_cells =
          std::span<const DistancesAtCurvaturePoints>(around_surface_cells.data(), around_surface_cell_count),
      .grid_version = staggered_grid.version(),
      .block_count = staggered_grid.counts().cell_blocks,
      .material_index = material_index,
      .has_curvature_points = true,
  };
}

}  // namespace

double ComputeRadiusAbout(const Sphere& sphere, Vec3 position) {
  const double dx = position.x - sphere.centre.x;
  const double dy = position.y - sphere.centre.y;
  const double dz = position.z - sphere.centre.z;
  return std::sqrt((dx * dx) + (dy * dy) + (dz * dz));
}

double ComputeDistanceInsideLiquid(Vec3 /*position*/, const void* /*context*/) {
  return -1.0;
}

double ComputeDistanceToWaterAroundSphere(Vec3 position, const void* context) {
  const Sphere& sphere = *static_cast<const Sphere*>(context);
  return sphere.radius - ComputeRadiusAbout(sphere, position);
}

double ComputeDistanceToOilSphere(Vec3 position, const void* context) {
  const Sphere& sphere = *static_cast<const Sphere*>(context);
  return ComputeRadiusAbout(sphere, position) - sphere.radius;
}

std::expected<grid::TestGrid, grid::GridFailure> BuildLayeredBoxGrid(RunOn run_on) {
  return BuildBoxGrid(run_on, {.x = 0.0, .y = 0.0, .z = 0.0}, 0.05, {.x = 8, .y = 8, .z = 16});
}

std::expected<grid::TestGrid, grid::GridFailure> BuildLayeredTwoSizeLevelGrid(RunOn run_on) {
  const contact::DomainBox split_box = {
      .low_corner = {.x = 0.0, .y = 0.0, .z = 0.1},
      .high_corner = {.x = kBoxWidth, .y = kBoxWidth, .z = 0.4},
  };
  return BuildTwoLevelGrid(run_on, {.x = 0.0, .y = 0.0, .z = 0.0}, 0.05, {.x = 4, .y = 4, .z = 8}, split_box);
}

std::expected<grid::TestGrid, grid::GridFailure> BuildDropBoxGrid(RunOn run_on) {
  return BuildBoxGrid(run_on, {.x = 0.0, .y = 0.0, .z = 0.0}, 0.0125, {.x = 24, .y = 24, .z = 32});
}

std::expected<grid::TestGrid, grid::GridFailure> BuildDropTwoSizeLevelGrid(RunOn run_on) {
  const contact::DomainBox split_box = {
      .low_corner = {.x = 0.025, .y = 0.025, .z = 0.075},
      .high_corner = {.x = 0.275, .y = 0.275, .z = 0.325},
  };
  return BuildTwoLevelGrid(run_on, {.x = 0.0, .y = 0.0, .z = 0.0}, 0.0125, {.x = 12, .y = 12, .z = 16}, split_box);
}

std::unique_ptr<BoundaryScene> BuildLayeredScene(
    grid::TestGrid test_grid,
    double boundary_height,
    double top_height,
    SurfaceDistanceFunction distance_to_solid
) {
  auto fields = BuildTwoLiquidSurfaces(test_grid.grid, boundary_height, top_height);
  if (!fields.has_value()) {
    return nullptr;
  }
  return BuildScene(
      std::move(test_grid),
      std::move(fields->all_liquids),
      std::move(fields->low_material),
      std::move(fields->high_material),
      distance_to_solid
  );
}

std::unique_ptr<BoundaryScene>
BuildSceneFromFunctions(grid::TestGrid test_grid, const SceneFunctions& functions, const void* context) {
  auto all_liquids = BuildSurfaceFromFunction(test_grid.grid, functions.distance_to_all_liquids, context, 0.0);
  auto water = BuildOneMaterialSurfaceFromFunction(
      test_grid.grid,
      0,
      functions.distance_to_water,
      context,
      kBoundarySurfaceTension
  );
  auto oil = BuildOneMaterialSurfaceFromFunction(
      test_grid.grid,
      1,
      functions.distance_to_oil,
      context,
      kBoundarySurfaceTension
  );
  if (!all_liquids.has_value() || !water.has_value() || !oil.has_value()) {
    return nullptr;
  }
  return BuildScene(
      std::move(test_grid),
      std::move(*all_liquids),
      std::move(*water),
      std::move(*oil),
      functions.distance_to_solid
  );
}

std::unique_ptr<BoundaryScene> BuildSphereScene(grid::TestGrid test_grid, const Sphere& sphere) {
  const SceneFunctions functions = {
      .distance_to_all_liquids = ComputeDistanceInsideLiquid,
      .distance_to_water = ComputeDistanceToWaterAroundSphere,
      .distance_to_oil = ComputeDistanceToOilSphere,
  };
  return BuildSceneFromFunctions(std::move(test_grid), functions, &sphere);
}

std::unique_ptr<BoundaryScene> BuildDropScene(grid::TestGrid test_grid) {
  return BuildSphereScene(std::move(test_grid), kDrop);
}

MaterialBoundaryInputs BoundaryScene::inputs(double surface_tension) const {
  if (run_on == RunOn::kCpu) {
    return {
        .grid = &test_grid.grid,
        .blocks = test_grid.grid.all_blocks(),
        .geometry = geometry,
        .low_material = low_material.distances(),
        .high_material = high_material.distances(),
        .surface_tension = surface_tension,
    };
  }
  const grid::StaggeredGrid& gpu_grid_of_run = grid();
  return {
      .grid = &gpu_grid_of_run,
      .blocks = gpu_grid_of_run.all_blocks(),
      .geometry = geometry,
      .low_material = ToDistancesOnGpu(
          gpu_low_centre_distances,
          gpu_low_around_surface_cells,
          gpu_low_around_surface_cell_count,
          gpu_grid_of_run,
          0
      ),
      .high_material = ToDistancesOnGpu(
          gpu_high_centre_distances,
          gpu_high_around_surface_cells,
          gpu_high_around_surface_cell_count,
          gpu_grid_of_run,
          1
      ),
      .surface_tension = surface_tension,
  };
}

std::expected<std::unique_ptr<BoundaryScene>, PressureFailure>
BuildBoundaryScene(RunOn run_on, const BoundaryCase& boundary_case) {
  std::unique_ptr<BoundaryScene> scene = BuildCpuSceneOfCase(boundary_case);
  if (scene == nullptr) {
    return std::unexpected(PressureFailure{.error = PressureError::kBadInput});
  }
  if (boundary_case.corruption == BoundaryCorruption::kNotFiniteCentres) {
    ApplyNotFiniteCentres(*scene);
  }
  if (run_on == RunOn::kCpu) {
    return scene;
  }
  std::expected<grid::TestGrid, grid::GridFailure> gpu_grid = BuildGridOfKind(run_on, boundary_case.grid_kind);
  if (!gpu_grid.has_value()) {
    return BuildFailureOf(gpu_grid.error());
  }
  if (const std::expected<void, PressureFailure> moved = ApplyGpuCopies(*scene, std::move(*gpu_grid));
      !moved.has_value()) {
    return std::unexpected(moved.error());
  }
  return scene;
}

std::expected<std::vector<MaterialBoundary>, PressureFailure>
ReadBoundaryList(const BoundaryScene& scene, std::size_t entry_count) {
  std::vector<MaterialBoundary> entries(entry_count);
  if (entry_count == 0) {
    return entries;
  }
  const PressureArrays& arrays = ToPressureArrays(*scene.held.buffers);
  const std::expected<void, BufferError> read =
      ReadBuffer<MaterialBoundary>(arrays.material_boundaries, 0, std::span<MaterialBoundary>(entries));
  if (!read.has_value()) {
    return BuildFailureOf(read.error(), entry_count * sizeof(MaterialBoundary));
  }
  return entries;
}

MaterialBoundaryCall BuildBoundaryCall(const BoundaryScene& scene, double surface_tension) {
  const grid::StaggeredGrid& staggered_grid = scene.grid();
  const SurfaceArrays::Stored& low = *scene.low_material.stored;
  const SurfaceArrays::Stored& high = *scene.high_material.stored;
  return {
      .tables = staggered_grid.tables(RunOn::kCpu),
      .blocks = staggered_grid.all_blocks(),
      .face_pieces = ToPressureArrays(*scene.held.buffers).face_piece_geometry.data(),
      .low_material_centre_distance = low.at_centers.data(),
      .high_material_centre_distance = high.at_centers.data(),
      .low_material_points =
          {
              .records = low.around_surface_cells.data(),
              .record_count = low.around_surface_cells.size(),
          },
      .high_material_points =
          {
              .records = high.around_surface_cells.data(),
              .record_count = high.around_surface_cells.size(),
          },
      .surface_tension = surface_tension,
  };
}

std::vector<BoundaryCase> BuildBoundaryCases() {
  std::vector<BoundaryCase> cases;
  cases.push_back({
      .name = "LayeredBoxFlat",
      .has_crossed_pieces_in_several_thread_blocks = true,
  });
  cases.push_back({
      .name = "LayeredTwoSizeLevelsFlat",
      .grid_kind = BoundaryGridKind::kLayeredTwoSizeLevels,
      .has_crossed_pieces_in_several_thread_blocks = true,
  });
  cases.push_back({
      .name = "LayeredTwoSizeLevelsAtASizeStep",
      .grid_kind = BoundaryGridKind::kLayeredTwoSizeLevels,
      .boundary_height = 0.0625,
  });
  cases.push_back({
      .name = "LayeredBoxRaisedShare",
      .boundary_height = 0.2255,
      .has_crossed_pieces_in_several_thread_blocks = true,
  });
  cases.push_back({
      .name = "LayeredBoxNoTension",
      .surface_tension = 0.0,
      .has_crossed_pieces_in_several_thread_blocks = true,
  });
  cases.push_back({
      .name = "LayeredBoxBoundaryBelowTheBox",
      .boundary_height = -1.0,
      .has_no_crossed_piece = true,
  });
  cases.push_back({
      .name = "DropBox",
      .grid_kind = BoundaryGridKind::kDropBox,
      .shape = BoundaryShape::kSphere,
      .sphere = kDrop,
      .has_crossed_pieces_in_several_thread_blocks = true,
  });
  cases.push_back({
      .name = "DropTwoSizeLevels",
      .grid_kind = BoundaryGridKind::kDropTwoSizeLevels,
      .shape = BoundaryShape::kSphere,
      .sphere = kDrop,
      .has_crossed_pieces_in_several_thread_blocks = true,
  });
  cases.push_back({
      .name = "StepSphereTwoSizeLevels",
      .grid_kind = BoundaryGridKind::kLayeredTwoSizeLevels,
      .shape = BoundaryShape::kSphere,
      .sphere = kStepSphere,
      .has_crossed_pieces_in_several_thread_blocks = true,
  });
  cases.push_back({
      .name = "SmallSphereBigCells",
      .grid_kind = BoundaryGridKind::kSmallCellBox,
      .shape = BoundaryShape::kSphere,
      .sphere = kSmallSphere,
  });
  cases.push_back({
      .name = "ThinSolidOnTheBoundaryFaces",
      .blocker = BoundaryBlocker::kThinSolidOnTheBoundaryFaces,
      .has_no_crossed_piece = true,
  });
  cases.push_back({
      .name = "SolidCellsHoldingWater",
      .boundary_height = 0.3125,
      .blocker = BoundaryBlocker::kSolidCellsHoldingWater,
      .has_no_crossed_piece = true,
  });
  cases.push_back({
      .name = "AirCellsHoldingWater",
      .blocker = BoundaryBlocker::kAirCellsHoldingWater,
      .has_no_crossed_piece = true,
  });
  return cases;
}

std::vector<BoundaryCase> BuildFailingBoundaryCases() {
  std::vector<BoundaryCase> cases;
  cases.push_back({
      .name = "LayeredBoxNotFiniteCentres",
      .corruption = BoundaryCorruption::kNotFiniteCentres,
  });
  cases.push_back({
      .name = "DropBoxNotFiniteCentres",
      .grid_kind = BoundaryGridKind::kDropBox,
      .shape = BoundaryShape::kSphere,
      .sphere = kDrop,
      .corruption = BoundaryCorruption::kNotFiniteCentres,
  });
  return cases;
}

}  // namespace fluidity::pressure
