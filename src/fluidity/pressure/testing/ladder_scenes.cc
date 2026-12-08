#include "fluidity/pressure/testing/ladder_scenes.h"

#include <algorithm>
#include <cstdint>
#include <expected>
#include <memory>
#include <utility>

#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

constexpr std::uint32_t kCellPlacesInBlock = grid::kCellPlacesPerBlock;
constexpr std::uint32_t kFacePlacesInBlock = grid::kFacePlacesPerBlock;

// The width of the cell at a cell place, m.
double ComputeWidthOfPlace(const grid::GridTables& tables, std::uint32_t place) {
  const grid::CellId cell = grid::ToCellId(tables, grid::CellPlaceIndex{place});
  return grid::ComputeCellWidth(tables.frame, grid::ToSizeLevel(cell));
}

}  // namespace

BufferSizes BuildLadderBufferSizes(std::uint32_t block_count, std::uint32_t max_direct_solve_values) {
  return {
      .max_cells = block_count * 64,
      .max_face_pieces = block_count * 240,
      .max_corners = block_count * 125,
      .max_air_pockets = 8,
      .max_free_solids = 3,
      .max_free_solid_pushes = 64,
      .max_direct_solve_values = max_direct_solve_values,
      .size_level_count = grid::kMaxSizeLevels,
  };
}

std::unique_ptr<LadderScene>
BuildLadderScene(const grid::StaggeredGrid& staggered_grid, const BufferSizes& sizes, const LiquidRule& is_liquid) {
  auto snapshot = BuildEmptySnapshot(staggered_grid, kLadderStepDuration, kLadderStepTry);
  auto arrays = BuildEquationSceneArrays(staggered_grid);
  auto held = BuildHeldPressureBuffers(sizes, RunOn::kCpu);
  if (!snapshot.has_value() || !arrays.has_value() || !held.has_value()) {
    return nullptr;
  }
  auto scene = std::make_unique<LadderScene>();
  scene->grid = &staggered_grid;
  scene->snapshot = std::move(*snapshot);
  scene->arrays = std::move(*arrays);
  scene->held = std::move(*held);
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  const std::uint32_t block_count = staggered_grid.counts().cell_blocks;
  CellGeometry* cells = scene->snapshot.stored->cells.data();
  FacePieceGeometry* face_pieces = scene->snapshot.stored->face_pieces.data();
  for (std::uint32_t place = 0; place < block_count * kCellPlacesInBlock; ++place) {
    if (tables.cell_states[place] != grid::CellState::kActive) {
      continue;
    }
    const double width = ComputeWidthOfPlace(tables, place);
    const double volume = width * width * width;
    const Vec3 centre = grid::ComputeCellCenter(tables, grid::CellPlaceIndex{place});
    const bool has_liquid = is_liquid(grid::ToCellId(tables, grid::CellPlaceIndex{place}), centre);
    if (has_liquid) {
      cells[place] = {.filled_volume = volume, .open_volume = volume, .content = CellContent::kLiquid};
    } else {
      cells[place] = {.air_volume = volume, .open_volume = volume, .content = CellContent::kAir};
    }
  }
  for (std::uint32_t place = 0; place < block_count * kFacePlacesInBlock; ++place) {
    if (tables.face_piece_kinds[place] != grid::FacePieceKind::kBetweenCells) {
      continue;
    }
    const grid::FacePlaceIndex face{place};
    const std::uint32_t low_place = grid::FindCellLow(tables, face).value;
    const std::uint32_t high_place = grid::FindCellHigh(tables, face).value;
    const bool is_low_liquid = cells[low_place].content == CellContent::kLiquid;
    const bool is_high_liquid = cells[high_place].content == CellContent::kLiquid;
    if (!is_low_liquid && !is_high_liquid) {
      continue;
    }
    const double low_width = ComputeWidthOfPlace(tables, low_place);
    const double high_width = ComputeWidthOfPlace(tables, high_place);
    const double piece_width = std::min(low_width, high_width);
    double pressure_distance = 0.5 * (low_width + high_width);
    if (!is_low_liquid || !is_high_liquid) {
      pressure_distance = 0.5 * (is_low_liquid ? low_width : high_width);
    }
    face_pieces[place] = {.open_area = piece_width * piece_width, .pressure_distance = pressure_distance};
  }
  return scene;
}

}  // namespace fluidity::pressure
