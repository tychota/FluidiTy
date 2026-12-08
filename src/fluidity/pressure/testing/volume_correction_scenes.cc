#include "fluidity/pressure/testing/volume_correction_scenes.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/memory_count.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/failure_mapping.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/testing/air_pockets_scenes.h"
#include "fluidity/pressure/testing/pressure_scenes.h"
#include "fluidity/pressure/volume_correction.h"
#include "fluidity/pressure/volume_correction_steps.h"

namespace fluidity::pressure {
namespace {

// The value of a ratio at a cell that no call reads: below 0, which a call that read it would turn down.
constexpr double kUnreadRatio = -1.0;

bool ComputeIsInBox(grid::CellCoord coord, const CellBox& box) {
  return coord.x >= box.x_low && coord.x <= box.x_high && coord.y >= box.y_low && coord.y <= box.y_high
      && coord.z >= box.z_low && coord.z <= box.z_high;
}

bool ComputeIsInAnyBox(grid::CellCoord coord, const std::vector<CellBox>& boxes) {
  return std::ranges::any_of(boxes, [coord](const CellBox& box) {
    return ComputeIsInBox(coord, box);
  });
}

BufferSizes BuildSizesForBlocks(std::uint32_t block_count) {
  return {
      .max_cells = block_count * 64,
      .max_face_pieces = block_count * 240,
      .max_corners = block_count * 125,
      .max_air_pockets = 8,
      .max_free_solids = 1,
      .max_free_solid_pushes = 64,
      .size_level_count = 1,
  };
}

std::size_t ComputePieceBytes(std::uint32_t room, std::size_t places_per_block, std::size_t value_bytes) {
  return ComputeRunMemoryPieceBytes(std::size_t{room} * places_per_block * value_bytes);
}

// The bytes of the arrays of a scene: the geometry and three arrays of doubles.
std::size_t ComputeSceneBytes(std::uint32_t block_count) {
  return ComputePieceBytes(block_count, grid::kCellPlacesPerBlock, sizeof(CellGeometry))
      + ComputePieceBytes(block_count, grid::kFacePlacesPerBlock, sizeof(FacePieceGeometry))
      + (3 * ComputePieceBytes(block_count, grid::kCellPlacesPerBlock, sizeof(double)));
}

PressureFailure BuildFailureOf(const grid::GridFailure& failure) {
  return ToPressureFailure(failure);
}

PressureFailure BuildFailureOf(BufferError error, std::uint64_t bytes) {
  return ToPressureFailure(error, bytes);
}

CellBox BuildBox(int x_low, int x_high, int y_low, int y_high, int z_low, int z_high) {
  return {.x_low = x_low, .x_high = x_high, .y_low = y_low, .y_high = y_high, .z_low = z_low, .z_high = z_high};
}

// The sensed ratio of the cell at `place` with coordinates `coord`.
double ComputeSensedRatio(VolumeRatios ratios, std::uint32_t place, grid::CellCoord coord) {
  if (ratios == VolumeRatios::kTwoLayers) {
    return coord.z < 2 ? 1.01 : 1.0;
  }
  return 1.0 + ((static_cast<double>((place * 37U) % 1021U) - 510.0) * 2e-5);
}

// The target ratio of the cell at `place`.
double ComputeTargetRatio(VolumeRatios ratios, std::uint32_t place) {
  if (ratios == VolumeRatios::kTwoLayers) {
    return 1.0;
  }
  return 1.0 + (static_cast<double>((place * 11U) % 7U) * 1e-3);
}

// The starting added volume rate of the cell at `place`, in m3/s: a few distinct small values.
double ComputeStartingRate(std::uint32_t place) {
  return static_cast<double>(place % 5U) * 1e-6;
}

bool ComputeIsAtAnyCoord(grid::CellCoord coord, const std::vector<grid::CellCoord>& coords) {
  return std::ranges::any_of(coords, [coord](const grid::CellCoord& other) {
    return other.x == coord.x && other.y == coord.y && other.z == coord.z;
  });
}

// Writes the geometry, the ratios and the starting rates of a case into the scene's arrays, which are on the CPU.
void WriteCase(VolumeScene& scene, const VolumeCase& volume_case) {
  const grid::GridTables tables = scene.test_grid.grid.tables(RunOn::kCpu);
  auto& cells = scene.snapshot_arrays.stored->cells;
  auto& face_pieces = scene.snapshot_arrays.stored->face_pieces;
  const std::uint32_t cell_place_count = tables.block_count * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  scene.starting_added_volume_rate.assign(cell_place_count, 0.0);
  for (std::uint32_t place = 0; place < cell_place_count; ++place) {
    double sensed_ratio = kUnreadRatio;
    double target_ratio = kUnreadRatio;
    scene.starting_added_volume_rate[place] = ComputeStartingRate(place);
    cells.data()[place] = CellGeometry{.content = CellContent::kSolid};
    if (tables.cell_states[place] == grid::CellState::kActive) {
      const grid::CellCoord coord = grid::ToCellCoord(grid::ToCellId(tables, {.value = place}));
      if (ComputeIsInAnyBox(coord, volume_case.liquid_boxes)) {
        cells.data()[place] = {
            .filled_volume = kVolumeCellVolume,
            .open_volume = kVolumeCellVolume,
            .content = CellContent::kLiquid,
        };
        sensed_ratio = ComputeSensedRatio(volume_case.ratios, place, coord);
        target_ratio = ComputeTargetRatio(volume_case.ratios, place);
        if (ComputeIsAtAnyCoord(coord, volume_case.not_finite_sensed_cells)) {
          sensed_ratio = std::numeric_limits<double>::quiet_NaN();
        }
        if (ComputeIsAtAnyCoord(coord, volume_case.not_finite_added_cells)) {
          scene.starting_added_volume_rate[place] = std::numeric_limits<double>::quiet_NaN();
        }
      } else if (ComputeIsInAnyBox(coord, volume_case.air_boxes)) {
        cells.data()[place] = {
            .air_volume = kVolumeCellVolume,
            .open_volume = kVolumeCellVolume,
            .content = CellContent::kAir,
        };
      }
    }
    scene.sensed_volume_ratio.data()[place] = sensed_ratio;
    scene.target_volume_ratio.data()[place] = target_ratio;
  }
  const std::uint32_t face_place_count = tables.block_count * static_cast<std::uint32_t>(grid::kFacePlacesPerBlock);
  const double area = kVolumeCellWidth * kVolumeCellWidth;
  for (std::uint32_t place = 0; place < face_place_count; ++place) {
    face_pieces.data()[place] = FacePieceGeometry{};
    const grid::FacePieceKind kind = tables.face_piece_kinds[place];
    if (kind == grid::FacePieceKind::kNotAPiece) {
      continue;
    }
    const bool is_edge_piece = kind != grid::FacePieceKind::kBetweenCells;
    const bool is_open = !is_edge_piece || volume_case.has_open_edges;
    face_pieces.data()[place] = {.open_area = is_open ? area : 0.0};
  }
  scene.snapshot_arrays.stored->arrays_step_try = kVolumeStepTry;
}

// Copies a CPU array of the scene to its twin on the GPU.
template <typename Value, typename CpuValues, typename GpuValues>
std::expected<void, PressureFailure> CopyToGpu(const CpuValues& on_cpu, GpuValues& on_gpu, std::size_t place_count) {
  std::vector<Value> values(place_count);
  if (const std::expected<void, grid::GridFailure> read = grid::ReadValues<Value>(on_cpu, std::span<Value>(values));
      !read.has_value()) {
    return std::unexpected(BuildFailureOf(read.error()));
  }
  if (const std::expected<void, grid::GridFailure> written =
          grid::WriteValues<Value>(std::span<const Value>(values), &on_gpu);
      !written.has_value()) {
    return std::unexpected(BuildFailureOf(written.error()));
  }
  return {};
}

// The values of every cell place of `values`, copied to the CPU from either processor.
std::expected<std::vector<double>, PressureFailure>
ReadRates(const grid::CellValues<double>& values, std::size_t cell_place_count) {
  std::vector<double> rates(cell_place_count);
  if (const std::expected<void, grid::GridFailure> read = grid::ReadValues<double>(values, std::span<double>(rates));
      !read.has_value()) {
    return std::unexpected(BuildFailureOf(read.error()));
  }
  return rates;
}

std::expected<void, PressureFailure> WriteRates(const std::vector<double>& rates, grid::CellValues<double>& values) {
  if (const std::expected<void, grid::GridFailure> written =
          grid::WriteValues<double>(std::span<const double>(rates), &values);
      !written.has_value()) {
    return std::unexpected(BuildFailureOf(written.error()));
  }
  return {};
}

// A case named `name` on a box grid of `cell_count` cells, with the liquid in `liquid_boxes` and the air in
// `air_boxes`.
VolumeCase BuildCase(
    std::string name,
    grid::CellCoord cell_count,
    std::vector<CellBox> liquid_boxes,
    std::vector<CellBox> air_boxes
) {
  VolumeCase volume_case;
  volume_case.name = std::move(name);
  volume_case.cell_count = cell_count;
  volume_case.liquid_boxes = std::move(liquid_boxes);
  volume_case.air_boxes = std::move(air_boxes);
  return volume_case;
}

}  // namespace

std::vector<VolumeCase> BuildVolumeCases() {
  const grid::CellCoord one_block = {.x = 4, .y = 4, .z = 4};
  const grid::CellCoord two_blocks = {.x = 8, .y = 4, .z = 4};
  const CellBox whole_block = BuildBox(0, 3, 0, 3, 0, 3);
  std::vector<VolumeCase> cases;
  VolumeCase one_cell = BuildCase("OneCellBesideAir", one_block, {BuildBox(1, 1, 1, 1, 1, 1)}, {whole_block});
  one_cell.ratios = VolumeRatios::kTwoLayers;
  cases.push_back(std::move(one_cell));
  cases.push_back(BuildCase("SealedBox", one_block, {whole_block}, {}));
  VolumeCase two_layers = BuildCase("SealedBoxTwoLayers", one_block, {whole_block}, {});
  two_layers.ratios = VolumeRatios::kTwoLayers;
  cases.push_back(std::move(two_layers));
  VolumeCase clamped = BuildCase("SealedBoxClamped", one_block, {whole_block}, {});
  clamped.settings.max_rate = 0.01;
  cases.push_back(std::move(clamped));
  cases.push_back(BuildCase("SealedColumnOfEightBlocks", {.x = 4, .y = 4, .z = 32}, {BuildBox(0, 3, 0, 3, 0, 31)}, {}));
  cases.push_back(
      BuildCase("TwoSealedBoxes", two_blocks, {BuildBox(0, 2, 0, 3, 0, 3), BuildBox(5, 7, 0, 3, 0, 3)}, {})
  );
  cases.push_back(BuildCase(
      "SealedBesideOpenBox",
      two_blocks,
      {BuildBox(0, 2, 0, 2, 0, 2), BuildBox(5, 7, 0, 2, 0, 2)},
      {BuildBox(4, 4, 0, 2, 0, 2)}
  ));
  VolumeCase open_edges = BuildCase("OpenBoxAtTheEdge", one_block, {whole_block}, {});
  open_edges.has_open_edges = true;
  cases.push_back(std::move(open_edges));
  return cases;
}

std::vector<VolumeCase> BuildFailingVolumeCases() {
  const grid::CellCoord two_blocks = {.x = 8, .y = 4, .z = 4};
  const std::vector<CellBox> two_boxes = {BuildBox(0, 2, 0, 3, 0, 3), BuildBox(5, 7, 0, 3, 0, 3)};
  std::vector<VolumeCase> cases;
  VolumeCase sensed = BuildCase("TwoSensedNotFinite", two_blocks, two_boxes, {});
  sensed.not_finite_sensed_cells = {{.x = 6, .y = 2, .z = 1}, {.x = 1, .y = 3, .z = 2}};
  cases.push_back(std::move(sensed));
  VolumeCase added = BuildCase("TwoAddedNotFinite", two_blocks, two_boxes, {});
  added.not_finite_added_cells = {{.x = 7, .y = 0, .z = 3}, {.x = 2, .y = 2, .z = 2}};
  cases.push_back(std::move(added));
  return cases;
}

std::unique_ptr<VolumeScene> BuildVolumeScene(const VolumeCase& volume_case) {
  auto test_grid = BuildBoxGrid(RunOn::kCpu, {}, kVolumeCellWidth, volume_case.cell_count);
  if (!test_grid.has_value()) {
    return nullptr;
  }
  const std::uint32_t block_count = test_grid->grid.counts().cell_blocks;
  std::expected<RunMemory, BufferError> block = BuildRunMemory(RunOn::kCpu, ComputeSceneBytes(block_count));
  if (!block.has_value()) {
    return nullptr;
  }
  auto run_memory = std::make_unique<RunMemory>(std::move(*block));
  auto snapshot = BuildEmptySnapshot(test_grid->grid, kVolumeStepDuration, kVolumeStepTry);
  auto sensed = grid::BuildCellValues<double>(test_grid->grid, *run_memory);
  auto target = grid::BuildCellValues<double>(test_grid->grid, *run_memory);
  auto added = grid::BuildCellValues<double>(test_grid->grid, *run_memory);
  auto held = BuildHeldPressureBuffers(BuildSizesForBlocks(block_count), RunOn::kCpu);
  if (!snapshot.has_value() || !sensed.has_value() || !target.has_value() || !added.has_value() || !held.has_value()) {
    return nullptr;
  }
  auto scene = std::make_unique<VolumeScene>(VolumeScene{
      .test_grid = std::move(*test_grid),
      .run_memory = std::move(run_memory),
      .snapshot_arrays = std::move(*snapshot),
      .sensed_volume_ratio = std::move(*sensed),
      .target_volume_ratio = std::move(*target),
      .added_volume_rate = std::move(*added),
      .held = std::move(*held),
      .settings = volume_case.settings,
      .cell_count = volume_case.cell_count,
      .starting_added_volume_rate = {},
  });
  WriteCase(*scene, volume_case);
  ApplyStartingRates(*scene);
  return scene;
}

std::uint32_t ToVolumeCellPlace(const VolumeScene& scene, grid::CellCoord coord) {
  const grid::GridTables tables = scene.test_grid.grid.tables(RunOn::kCpu);
  return grid::FindCellPlace(tables, grid::ToCellId(grid::SizeLevel{0}, coord)).value;
}

void ApplyStartingRates(VolumeScene& scene) {
  for (std::size_t place = 0; place < scene.starting_added_volume_rate.size(); ++place) {
    scene.added_volume_rate.data()[place] = scene.starting_added_volume_rate[place];
  }
}

std::expected<void, PressureFailure> ComputeVolumeRatesInScene(VolumeScene& scene) {
  return ComputeVolumeCorrectionRate(
      scene.test_grid.grid,
      scene.snapshot_arrays.snapshot(),
      scene.sensed_volume_ratio,
      scene.target_volume_ratio,
      scene.settings,
      scene.added_volume_rate,
      *scene.held.buffers
  );
}

std::expected<std::vector<double>, PressureFailure> ReadAddedRates(const VolumeScene& scene) {
  return ReadRates(scene.added_volume_rate, scene.starting_added_volume_rate.size());
}

VolumeCorrectionCall BuildVolumeCall(const VolumeScene& scene) {
  const grid::StaggeredGrid& staggered_grid = scene.test_grid.grid;
  return {
      .tables = staggered_grid.tables(RunOn::kCpu),
      .cells = scene.snapshot_arrays.stored->cells.data(),
      .face_pieces = scene.snapshot_arrays.stored->face_pieces.data(),
      .sensed_volume_ratio = scene.sensed_volume_ratio.data(),
      .target_volume_ratio = scene.target_volume_ratio.data(),
      .correction_duration = scene.settings.correction_duration,
      .max_rate = scene.settings.max_rate,
      .cell_place_count = staggered_grid.counts().cell_blocks * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock),
      .face_place_count = staggered_grid.counts().cell_blocks * static_cast<std::uint32_t>(grid::kFacePlacesPerBlock),
  };
}

std::expected<std::unique_ptr<VolumeGpuScene>, PressureFailure> BuildVolumeGpuScene(const VolumeScene& scene) {
  auto test_grid = BuildBoxGrid(RunOn::kGpu, {}, kVolumeCellWidth, scene.cell_count);
  if (!test_grid.has_value()) {
    return std::unexpected(BuildFailureOf(test_grid.error()));
  }
  const std::uint32_t block_count = test_grid->grid.counts().cell_blocks;
  std::expected<RunMemory, BufferError> block = BuildRunMemory(RunOn::kGpu, ComputeSceneBytes(block_count));
  if (!block.has_value()) {
    return std::unexpected(BuildFailureOf(block.error(), ComputeSceneBytes(block_count)));
  }
  auto gpu_scene = std::make_unique<VolumeGpuScene>(std::move(*test_grid));
  gpu_scene->run_memory = std::make_unique<RunMemory>(std::move(*block));
  const grid::StaggeredGrid& gpu_grid = gpu_scene->test_grid.grid;
  auto cells = grid::BuildCellValues<CellGeometry>(gpu_grid, *gpu_scene->run_memory);
  auto face_pieces = grid::BuildFaceValues<FacePieceGeometry>(gpu_grid, *gpu_scene->run_memory);
  auto sensed = grid::BuildCellValues<double>(gpu_grid, *gpu_scene->run_memory);
  auto target = grid::BuildCellValues<double>(gpu_grid, *gpu_scene->run_memory);
  auto added = grid::BuildCellValues<double>(gpu_grid, *gpu_scene->run_memory);
  if (!cells.has_value()) {
    return std::unexpected(BuildFailureOf(cells.error()));
  }
  if (!face_pieces.has_value()) {
    return std::unexpected(BuildFailureOf(face_pieces.error()));
  }
  if (!sensed.has_value()) {
    return std::unexpected(BuildFailureOf(sensed.error()));
  }
  if (!target.has_value()) {
    return std::unexpected(BuildFailureOf(target.error()));
  }
  if (!added.has_value()) {
    return std::unexpected(BuildFailureOf(added.error()));
  }
  gpu_scene->arrays = std::make_unique<VolumeGpuScene::Arrays>(VolumeGpuScene::Arrays{
      .cells = std::move(*cells),
      .face_pieces = std::move(*face_pieces),
  });
  gpu_scene->sensed_volume_ratio = std::move(*sensed);
  gpu_scene->target_volume_ratio = std::move(*target);
  gpu_scene->added_volume_rate = std::move(*added);
  auto held = BuildHeldPressureBuffers(BuildSizesForBlocks(block_count), RunOn::kGpu);
  if (!held.has_value()) {
    return std::unexpected(held.error());
  }
  gpu_scene->held = std::move(*held);
  gpu_scene->snapshot = {
      .cells = &gpu_scene->arrays->cells,
      .face_pieces = &gpu_scene->arrays->face_pieces,
      .step_duration = scene.snapshot_arrays.step_duration,
      .grid_version = gpu_grid.version(),
      .step_try = scene.snapshot_arrays.step_try,
      .arrays_step_try = &gpu_scene->arrays->arrays_step_try,
  };
  gpu_scene->settings = scene.settings;
  gpu_scene->starting_added_volume_rate = scene.starting_added_volume_rate;
  const std::size_t cell_count = std::size_t{block_count} * grid::kCellPlacesPerBlock;
  const std::size_t face_count = std::size_t{block_count} * grid::kFacePlacesPerBlock;
  const SnapshotArrays::Stored& stored = *scene.snapshot_arrays.stored;
  if (const auto copied = CopyToGpu<CellGeometry>(stored.cells, gpu_scene->arrays->cells, cell_count);
      !copied.has_value()) {
    return std::unexpected(copied.error());
  }
  if (const auto copied = CopyToGpu<FacePieceGeometry>(stored.face_pieces, gpu_scene->arrays->face_pieces, face_count);
      !copied.has_value()) {
    return std::unexpected(copied.error());
  }
  if (const auto copied = CopyToGpu<double>(scene.sensed_volume_ratio, gpu_scene->sensed_volume_ratio, cell_count);
      !copied.has_value()) {
    return std::unexpected(copied.error());
  }
  if (const auto copied = CopyToGpu<double>(scene.target_volume_ratio, gpu_scene->target_volume_ratio, cell_count);
      !copied.has_value()) {
    return std::unexpected(copied.error());
  }
  gpu_scene->arrays->arrays_step_try = stored.arrays_step_try;
  if (const std::expected<void, PressureFailure> started = ApplyStartingRates(*gpu_scene); !started.has_value()) {
    return std::unexpected(started.error());
  }
  return gpu_scene;
}

std::expected<void, PressureFailure> ApplyStartingRates(VolumeGpuScene& gpu_scene) {
  return WriteRates(gpu_scene.starting_added_volume_rate, gpu_scene.added_volume_rate);
}

std::expected<void, PressureFailure> ComputeVolumeRatesInGpuScene(VolumeGpuScene& gpu_scene) {
  return ComputeVolumeCorrectionRate(
      gpu_scene.test_grid.grid,
      gpu_scene.snapshot,
      gpu_scene.sensed_volume_ratio,
      gpu_scene.target_volume_ratio,
      gpu_scene.settings,
      gpu_scene.added_volume_rate,
      *gpu_scene.held.buffers
  );
}

std::expected<std::vector<double>, PressureFailure> ReadAddedRates(const VolumeGpuScene& gpu_scene) {
  return ReadRates(gpu_scene.added_volume_rate, gpu_scene.starting_added_volume_rate.size());
}

}  // namespace fluidity::pressure
