#include "fluidity/pressure/testing/carried_pressure_scenes.h"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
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
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/carried_pressure.h"
#include "fluidity/pressure/carried_pressure_steps.h"
#include "fluidity/pressure/failure_mapping.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

PressureFailure BuildFailureOf(const grid::GridFailure& failure) {
  return ToPressureFailure(failure);
}

PressureFailure BuildFailureOf(BufferError error, std::uint64_t bytes) {
  return ToPressureFailure(error, bytes);
}

CarriedCase BuildCase(std::string name, grid::CellCoord cell_count, CarriedFields fields, double step_duration) {
  CarriedCase carried_case;
  carried_case.name = std::move(name);
  carried_case.cell_count = cell_count;
  carried_case.fields = fields;
  carried_case.step_duration = step_duration;
  return carried_case;
}

// The grid of a case on `run_on`: a box, or the grid of two size levels whose 2 x 2 x 2 big cells with centres in
// [0.2, 0.6) m on each axis are split into small cells.
std::expected<grid::TestGrid, grid::GridFailure> BuildCaseGrid(RunOn run_on, const CarriedCase& carried_case) {
  const Vec3 origin = {.x = 0, .y = 0, .z = 0};
  if (!carried_case.has_two_size_levels) {
    return BuildBoxGrid(run_on, origin, kCarriedCellWidth, carried_case.cell_count);
  }
  const contact::DomainBox split_box = {
      .low_corner = {.x = 0.2, .y = 0.2, .z = 0.2},
      .high_corner = {.x = 0.6, .y = 0.6, .z = 0.6},
  };
  return BuildTwoLevelGrid(run_on, origin, kCarriedCellWidth, carried_case.cell_count, split_box);
}

// The name of a kind of fields, as it is written in the names of the cases.
const char* ToFieldsName(CarriedFields fields) {
  switch (fields) {
    case CarriedFields::kUniformFlow:
      return "UniformFlow";
    case CarriedFields::kUniformExactFlow:
      return "UniformExactFlow";
    case CarriedFields::kLinearFlow:
      return "LinearFlow";
    case CarriedFields::kUnstructured:
      break;
  }
  return "UnstructuredFields";
}

// The pressure of the unstructured fields at a cell place, in Pa.
double ComputeUnstructuredPressure(std::size_t place) {
  return 100.0 + (0.5 * static_cast<double>((place * 37) % 101));
}

// Whether the unstructured fields give the cell place a committed pressure.
bool ComputeHasUnstructuredPressure(std::size_t place) {
  return place % 7 != 3;
}

// The velocity of the unstructured fields at a face place, in m/s.
double ComputeUnstructuredVelocity(std::size_t place) {
  return 0.3 + (0.01 * static_cast<double>(place % 17)) - (0.05 * static_cast<double>(place % 5));
}

// The bytes of the arrays of a scene: two arrays of doubles and one of bytes by cell place, one of doubles by face
// place.
std::uint64_t ComputeSceneBytes(std::uint32_t block_count) {
  const std::uint64_t cell_places = std::uint64_t{block_count} * grid::kCellPlacesPerBlock;
  const std::uint64_t face_places = std::uint64_t{block_count} * grid::kFacePlacesPerBlock;
  return (2 * ComputeRunMemoryPieceBytes(cell_places * sizeof(double)))
      + ComputeRunMemoryPieceBytes(cell_places * sizeof(std::uint8_t))
      + ComputeRunMemoryPieceBytes(face_places * sizeof(double));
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

// Writes the fields of a case to the CPU vectors of `scene`, by place, from the tables of `cpu_grid`.
void WriteFieldVectors(const grid::StaggeredGrid& cpu_grid, CarriedFields fields, CarriedScene& scene) {
  const grid::GridTables tables = cpu_grid.tables(RunOn::kCpu);
  const std::size_t cell_place_count = std::size_t{tables.block_count} * grid::kCellPlacesPerBlock;
  const std::size_t face_place_count = std::size_t{tables.block_count} * grid::kFacePlacesPerBlock;
  scene.committed_pressure_values.assign(cell_place_count, 0.0);
  scene.has_committed_pressure_values.assign(cell_place_count, 1);
  scene.committed_velocity_values.assign(face_place_count, 0.0);
  for (std::size_t place = 0; place < cell_place_count; ++place) {
    if (fields == CarriedFields::kUnstructured) {
      scene.committed_pressure_values[place] = ComputeUnstructuredPressure(place);
      scene.has_committed_pressure_values[place] = ComputeHasUnstructuredPressure(place) ? 1 : 0;
    } else {
      const Vec3 centre = grid::ComputeCellCenter(tables, {.value = static_cast<std::uint32_t>(place)});
      scene.committed_pressure_values[place] = ComputeScenePressure(fields, centre);
    }
  }
  for (std::size_t place = 0; place < face_place_count; ++place) {
    if (fields == CarriedFields::kUnstructured) {
      scene.committed_velocity_values[place] = ComputeUnstructuredVelocity(place);
    } else {
      const grid::FacePlaceIndex face = {.value = static_cast<std::uint32_t>(place)};
      scene.committed_velocity_values[place] =
          ComputeSceneVelocity(fields, grid::ToAxis(face), grid::ComputeFacePosition(tables, face));
    }
  }
}

}  // namespace

std::vector<CarriedCase> BuildCarriedCases() {
  std::vector<CarriedCase> cases;
  cases.push_back(BuildCase("UniformFlowLinearPressure", {.x = 6, .y = 4, .z = 4}, CarriedFields::kUniformFlow, 0.5));
  cases.push_back(BuildCase("LinearFlowLinearPressure", {.x = 8, .y = 8, .z = 8}, CarriedFields::kLinearFlow, 0.1));
  cases.push_back(
      BuildCase("UnstructuredFieldsOnFourBlocks", {.x = 8, .y = 8, .z = 4}, CarriedFields::kUnstructured, 0.5)
  );
  for (const CarriedFields fields :
       {CarriedFields::kUniformExactFlow, CarriedFields::kLinearFlow, CarriedFields::kUnstructured}) {
    CarriedCase two_size_levels =
        BuildCase(std::string(ToFieldsName(fields)) + "OnTwoSizeLevels", {.x = 4, .y = 4, .z = 4}, fields, 0.5);
    two_size_levels.has_two_size_levels = true;
    cases.push_back(two_size_levels);
  }
  return cases;
}

double ComputeScenePressure(CarriedFields fields, Vec3 position) {
  switch (fields) {
    case CarriedFields::kUniformFlow:
      return (3.0 * position.x) + (2.0 * position.z);
    case CarriedFields::kUniformExactFlow:
      return 5.0;
    case CarriedFields::kLinearFlow:
      return (3.0 * position.x) + (2.0 * position.y) - position.z + 10.0;
    case CarriedFields::kUnstructured:
      break;
  }
  return 0.0;
}

double ComputeSceneVelocity(CarriedFields fields, Axis axis, Vec3 position) {
  switch (fields) {
    case CarriedFields::kUniformFlow:
      return axis == Axis::kX ? 0.1 : 0.0;
    case CarriedFields::kUniformExactFlow:
      return axis == Axis::kX ? 0.125 : 0.0;
    case CarriedFields::kLinearFlow:
      if (axis == Axis::kX) {
        return 0.3 + (0.2 * position.y) + (0.1 * position.z);
      }
      if (axis == Axis::kY) {
        return -0.1 + (0.15 * position.z) + (0.05 * position.x);
      }
      return 0.05 - (0.1 * position.x) + (0.08 * position.y);
    case CarriedFields::kUnstructured:
      break;
  }
  return 0.0;
}

std::expected<std::unique_ptr<CarriedScene>, PressureFailure>
BuildCarriedScene(RunOn run_on, const CarriedCase& carried_case) {
  std::expected<grid::TestGrid, grid::GridFailure> scene_grid = BuildCaseGrid(run_on, carried_case);
  if (!scene_grid.has_value()) {
    return std::unexpected(BuildFailureOf(scene_grid.error()));
  }
  const std::uint32_t block_count = scene_grid->grid.counts().cell_blocks;
  const std::uint64_t memory_bytes = ComputeSceneBytes(block_count);
  std::expected<RunMemory, BufferError> memory = BuildRunMemory(run_on, memory_bytes);
  if (!memory.has_value()) {
    return std::unexpected(BuildFailureOf(memory.error(), memory_bytes));
  }
  auto scene = std::make_unique<CarriedScene>(std::move(*scene_grid));
  scene->run_memory = std::make_unique<RunMemory>(std::move(*memory));
  const grid::StaggeredGrid& staggered_grid = scene->test_grid.grid;
  auto committed_pressure = grid::BuildCellValues<double>(staggered_grid, *scene->run_memory);
  auto has_committed_pressure = grid::BuildCellValues<std::uint8_t>(staggered_grid, *scene->run_memory);
  auto committed_velocity = grid::BuildFaceValues<double>(staggered_grid, *scene->run_memory);
  auto carried_pressure = grid::BuildCellValues<double>(staggered_grid, *scene->run_memory);
  if (!committed_pressure.has_value()) {
    return std::unexpected(BuildFailureOf(committed_pressure.error()));
  }
  if (!has_committed_pressure.has_value()) {
    return std::unexpected(BuildFailureOf(has_committed_pressure.error()));
  }
  if (!committed_velocity.has_value()) {
    return std::unexpected(BuildFailureOf(committed_velocity.error()));
  }
  if (!carried_pressure.has_value()) {
    return std::unexpected(BuildFailureOf(carried_pressure.error()));
  }
  scene->committed_pressure = std::move(*committed_pressure);
  scene->has_committed_pressure = std::move(*has_committed_pressure);
  scene->committed_velocity = std::move(*committed_velocity);
  scene->carried_pressure = std::move(*carried_pressure);
  auto held = BuildHeldPressureBuffers(BuildSizesForBlocks(block_count), run_on);
  if (!held.has_value()) {
    return std::unexpected(held.error());
  }
  scene->held = std::move(*held);
  scene->blocks = staggered_grid.all_blocks();
  scene->step_duration = carried_case.step_duration;
  scene->fallback_pressure = kCarriedFallbackPressure;
  // The fields are worked out from the tables of a CPU grid, which the grid of a GPU scene does not have; the two grids
  // have the same cells.
  if (run_on == RunOn::kCpu) {
    WriteFieldVectors(staggered_grid, carried_case.fields, *scene);
  } else {
    std::expected<grid::TestGrid, grid::GridFailure> cpu_grid = BuildCaseGrid(RunOn::kCpu, carried_case);
    if (!cpu_grid.has_value()) {
      return std::unexpected(BuildFailureOf(cpu_grid.error()));
    }
    WriteFieldVectors(cpu_grid->grid, carried_case.fields, *scene);
  }
  if (const std::expected<void, PressureFailure> written = WriteCarriedFields(*scene); !written.has_value()) {
    return std::unexpected(written.error());
  }
  return scene;
}

std::uint32_t FindCarriedCellPlace(const CarriedScene& scene, grid::SizeLevel size_level, grid::CellCoord coord) {
  const grid::GridTables tables = scene.test_grid.grid.tables(RunOn::kCpu);
  return grid::FindCellPlace(tables, grid::ToCellId(size_level, coord)).value;
}

std::expected<void, PressureFailure> WriteCarriedFields(CarriedScene& scene) {
  const std::expected<void, grid::GridFailure> pressure_written =
      grid::WriteValues<double>(std::span<const double>(scene.committed_pressure_values), &scene.committed_pressure);
  if (!pressure_written.has_value()) {
    return std::unexpected(BuildFailureOf(pressure_written.error()));
  }
  const std::expected<void, grid::GridFailure> marks_written = grid::WriteValues<std::uint8_t>(
      std::span<const std::uint8_t>(scene.has_committed_pressure_values),
      &scene.has_committed_pressure
  );
  if (!marks_written.has_value()) {
    return std::unexpected(BuildFailureOf(marks_written.error()));
  }
  const std::expected<void, grid::GridFailure> velocity_written =
      grid::WriteValues<double>(std::span<const double>(scene.committed_velocity_values), &scene.committed_velocity);
  if (!velocity_written.has_value()) {
    return std::unexpected(BuildFailureOf(velocity_written.error()));
  }
  const std::vector<double> starting_carried(scene.committed_pressure_values.size(), kCarriedStartingPressure);
  const std::expected<void, grid::GridFailure> carried_written =
      grid::WriteValues<double>(std::span<const double>(starting_carried), &scene.carried_pressure);
  if (!carried_written.has_value()) {
    return std::unexpected(BuildFailureOf(carried_written.error()));
  }
  return {};
}

std::expected<void, PressureFailure> ComputeCarriedInScene(CarriedScene& scene, grid::CellBlockRange blocks) {
  return ComputeCarriedPressure(
      scene.test_grid.grid,
      blocks,
      scene.committed_pressure,
      scene.has_committed_pressure,
      scene.committed_velocity,
      scene.step_duration,
      scene.fallback_pressure,
      scene.carried_pressure,
      *scene.held.buffers
  );
}

std::expected<std::vector<double>, PressureFailure> ReadCarriedPressure(const CarriedScene& scene) {
  std::vector<double> pressure(scene.committed_pressure_values.size());
  const std::expected<void, grid::GridFailure> read =
      grid::ReadValues<double>(scene.carried_pressure, std::span<double>(pressure));
  if (!read.has_value()) {
    return std::unexpected(BuildFailureOf(read.error()));
  }
  return pressure;
}

CarriedPressureCall BuildCarriedReplayCall(CarriedScene& scene, grid::CellBlockRange blocks) {
  return {
      .tables = scene.test_grid.grid.tables(RunOn::kCpu),
      .blocks = blocks,
      .committed_pressure = scene.committed_pressure.data(),
      .has_committed_pressure = scene.has_committed_pressure.data(),
      .committed_velocity = scene.committed_velocity.data(),
      .step_duration = scene.step_duration,
      .fallback_pressure = scene.fallback_pressure,
      .carried_pressure = scene.carried_pressure.data(),
  };
}

}  // namespace fluidity::pressure
