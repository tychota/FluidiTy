#include "fluidity/pressure/testing/blob_scenes.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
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
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/testing/drop_scenes.h"
#include "fluidity/pressure/testing/material_boundary_scenes.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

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

// The distance, m, from `position` to the rectangle with corners `low_corner` and `high_corner`, which has no
// thickness: one of its extents is 0.
double ComputeDistanceToRectangle(Vec3 position, Vec3 low_corner, Vec3 high_corner) {
  const double excess_x = std::max({low_corner.x - position.x, position.x - high_corner.x, 0.0});
  const double excess_y = std::max({low_corner.y - position.y, position.y - high_corner.y, 0.0});
  const double excess_z = std::max({low_corner.z - position.z, position.z - high_corner.z, 0.0});
  return std::sqrt((excess_x * excess_x) + (excess_y * excess_y) + (excess_z * excess_z));
}

constexpr std::int32_t kBoxCellCount = 4;  // Cells on each axis of the sealed container.

// The distance, m, to the six sides of the closed box [0, kSealedBoxSide]^3: the smallest distance to its six
// rectangles.
double ComputeDistanceToClosedBox(Vec3 position, const void* /*context*/) {
  const double side = kSealedBoxSide;
  return std::min({
      ComputeDistanceToRectangle(position, {.x = 0.0, .y = 0.0, .z = 0.0}, {.x = 0.0, .y = side, .z = side}),
      ComputeDistanceToRectangle(position, {.x = side, .y = 0.0, .z = 0.0}, {.x = side, .y = side, .z = side}),
      ComputeDistanceToRectangle(position, {.x = 0.0, .y = 0.0, .z = 0.0}, {.x = side, .y = 0.0, .z = side}),
      ComputeDistanceToRectangle(position, {.x = 0.0, .y = side, .z = 0.0}, {.x = side, .y = side, .z = side}),
      ComputeDistanceToRectangle(position, {.x = 0.0, .y = 0.0, .z = 0.0}, {.x = side, .y = side, .z = 0.0}),
      ComputeDistanceToRectangle(position, {.x = 0.0, .y = 0.0, .z = side}, {.x = side, .y = side, .z = side}),
  });
}

// The normal velocity of the six sides, m/s along +axis: the sides move at (kSealedBoxSpeed, 0, 0), so an x face place
// has kSealedBoxSpeed and a y or z face place has 0.
double ComputeBoxSolidVelocity(Vec3 /*face_position*/, Axis axis, const void* /*context*/) {
  return axis == Axis::kX ? kSealedBoxSpeed : 0.0;
}

constexpr std::int32_t kSceneCellCountAlongX = 8;  // Cells along x; y and z have kSceneCellCountAcross.
constexpr std::int32_t kSceneCellCountAcross = 4;  // Cells along y and along z of BuildTwoBlobScene.
constexpr double kSceneWidth = static_cast<double>(kSceneCellCountAcross) * kBlobCellWidth;  // m, extent along y.

// What the two distance functions of the two-blob scenes read: the side of the chamber, the extent along z (the lid's
// height), m, and the water's surface height, m.
struct BlobShape {
  ChamberSide chamber_side = ChamberSide::kHighX;
  double height = 0;  // m.
  double water_height = 0;  // m.
};

// True when `position_x` m lies in the chamber. The wall's own plane counts with the chamber, on both sides, so the
// wall's corners read as liquid in both scenes and the one is the mirror image of the other.
bool ComputeIsInChamber(double position_x, ChamberSide chamber_side) {
  return chamber_side == ChamberSide::kHighX ? position_x > kBlobWallX - (0.5 * kBlobCellWidth)
                                             : position_x < kBlobWallX + (0.5 * kBlobCellWidth);
}

// The distance to the liquid surface, m: the water's surface z - water_height outside the chamber, and -1 (all liquid)
// in it. `context` is a `const BlobShape*`.
double ComputeDistanceToWaterAndChamber(Vec3 position, const void* context) {
  const BlobShape& shape = *static_cast<const BlobShape*>(context);
  return ComputeIsInChamber(position.x, shape.chamber_side) ? -1.0 : position.z - shape.water_height;
}

// The distance, m, to the solids of the scene: the open-top box around the whole grid, the wall at x = kBlobWallX
// across it, and the lid over the chamber at z = height. `context` is a `const BlobShape*`.
double ComputeDistanceToWallsAndLid(Vec3 position, const void* context) {
  const BlobShape& shape = *static_cast<const BlobShape*>(context);
  const contact::DomainBox box = {
      .low_corner = {.x = 0.0, .y = 0.0, .z = 0.0},
      .high_corner = {.x = kBlobSceneLength, .y = kSceneWidth, .z = shape.height},
  };
  const double lid_low_x = shape.chamber_side == ChamberSide::kHighX ? kBlobWallX : 0.0;
  const double lid_high_x = shape.chamber_side == ChamberSide::kHighX ? kBlobSceneLength : kBlobWallX;
  return std::min({
      DistanceToOpenTopBox(position, &box),
      ComputeDistanceToRectangle(
          position,
          {.x = kBlobWallX, .y = 0.0, .z = 0.0},
          {.x = kBlobWallX, .y = kSceneWidth, .z = shape.height}
      ),
      ComputeDistanceToRectangle(
          position,
          {.x = lid_low_x, .y = 0.0, .z = shape.height},
          {.x = lid_high_x, .y = kSceneWidth, .z = shape.height}
      ),
  });
}

// The two-blob scene of `cell_count_z` cells along z with the water's surface at `water_height` m, the chamber's
// carried pressure and gravity as BuildTwoBlobScene says, the buffers in the batched layout when `max_loaded_blocks` is
// above 0. Null when a builder failed.
// clang-tidy: a count of cells, a height and a count of blocks; the names say which.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
std::unique_ptr<EquationScene> BuildTwoBlobSceneOfHeight(
    ChamberSide chamber_side,
    std::int32_t cell_count_z,
    double water_height,
    std::uint32_t max_loaded_blocks
) {
  const double height = static_cast<double>(cell_count_z) * kBlobCellWidth;
  const BlobShape shape = {
      .chamber_side = chamber_side,
      .height = height,
      .water_height = water_height,
  };
  const SceneSpec spec = {
      .distance_to_surface = ComputeDistanceToWaterAndChamber,
      .surface_context = &shape,
      .distance_to_solid = ComputeDistanceToWallsAndLid,
      .solid_normal_velocity = nullptr,
      .solid_context = &shape,
      .step_duration = kBlobStepDuration,
      .max_loaded_blocks = max_loaded_blocks,
  };
  std::unique_ptr<EquationScene> scene = BuildLiquidScene(
      BuildBoxGrid(
          RunOn::kCpu,
          {.x = 0.0, .y = 0.0, .z = 0.0},
          kBlobCellWidth,
          {.x = kSceneCellCountAlongX, .y = kSceneCellCountAcross, .z = cell_count_z}
      ),
      spec
  );
  if (scene == nullptr) {
    return nullptr;
  }
  WriteVelocityBeforePressure(*scene, Axis::kZ, -kEquationGravity * kBlobStepDuration);
  const grid::GridTables tables = scene->test_grid.grid.tables(RunOn::kCpu);
  const std::size_t cell_place_count =
      std::size_t{scene->test_grid.grid.counts().cell_blocks} * grid::kCellPlacesPerBlock;
  for (std::size_t place = 0; place < cell_place_count; ++place) {
    const double centre_x = grid::ComputeCellCenter(tables, grid::CellPlaceIndex{static_cast<std::uint32_t>(place)}).x;
    const bool is_chamber_cell = chamber_side == ChamberSide::kHighX ? centre_x > kBlobWallX : centre_x < kBlobWallX;
    if (is_chamber_cell) {
      scene->arrays.carried_pressure.data()[place] = kBlobChamberPressure;
    }
  }
  return scene;
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// The distance to the liquid surface of the sealed cube, in m: z - 2, so the whole cube holds liquid.
double ComputeDistanceBelowTwo(Vec3 position, const void* /*context*/) {
  return position.z - 2.0;
}

// The distance to the solid outside the cube, in m: 1 - max(|x|, |y|, |z|), 0 exactly on the six walls, negative
// outside and positive inside, so every piece on the grid's sides is closed.
double ComputeDistanceOutsideCube(Vec3 position, const void* /*context*/) {
  const double largest = std::max({std::abs(position.x), std::abs(position.y), std::abs(position.z)});
  return 1.0 - largest;
}

}  // namespace

// The scene of the full closed box 4 x 4 x 4 cells of 0.1 m, the liquid at rest relative to the sides: every x face
// place has kSealedBoxSpeed m/s before pressure, and there is no gravity. Null when a builder failed.
std::unique_ptr<EquationScene> BuildSealedBoxScene() {
  const SceneSpec spec = {
      .distance_to_surface = ComputeDistanceInsideLiquid,
      .surface_context = nullptr,
      .distance_to_solid = ComputeDistanceToClosedBox,
      .solid_normal_velocity = ComputeBoxSolidVelocity,
      .solid_context = nullptr,
      .step_duration = kBlobStepDuration,
  };
  std::unique_ptr<EquationScene> scene = BuildLiquidScene(
      BuildBoxGrid(
          RunOn::kCpu,
          {.x = 0.0, .y = 0.0, .z = 0.0},
          kBlobCellWidth,
          {.x = kBoxCellCount, .y = kBoxCellCount, .z = kBoxCellCount}
      ),
      spec
  );
  if (scene == nullptr) {
    return nullptr;
  }
  WriteVelocityBeforePressure(*scene, Axis::kX, kSealedBoxSpeed);
  return scene;
}

// The scene of the open water to kBlobWaterHeight beside the full closed chamber, 8 x 4 x 4 cells of 0.1 m, under
// gravity (every z face place has -g dt m/s before pressure), with kBlobChamberPressure carried by every chamber cell.
// Null when a builder failed.
std::unique_ptr<EquationScene> BuildTwoBlobScene(ChamberSide chamber_side) {
  return BuildTwoBlobSceneOfHeight(chamber_side, kSceneCellCountAcross, kBlobWaterHeight, 0);
}

std::unique_ptr<EquationScene>
BuildLongTwoBlobScene(ChamberSide chamber_side, std::int32_t cell_count_z, std::uint32_t max_loaded_blocks) {
  const double height = static_cast<double>(cell_count_z) * kBlobCellWidth;
  return BuildTwoBlobSceneOfHeight(chamber_side, cell_count_z, 0.75 * height, max_loaded_blocks);
}

// clang-tidy: a width, a pressure and a count of blocks; the names say which.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
std::unique_ptr<EquationScene>
BuildSealedCubeScene(CubeLayout layout, double cell_width, double carried_pressure, std::uint32_t max_loaded_blocks) {
  const Vec3 origin = {.x = -1.0, .y = -1.0, .z = -1.0};
  const contact::DomainBox split_box = {
      .low_corner = {.x = 0.5, .y = -1.0, .z = -1.0},
      .high_corner = {.x = 1.0, .y = 1.0, .z = 1.0},
  };
  const auto cells_per_axis = static_cast<std::int32_t>(std::lround(2.0 / cell_width));
  auto built_grid = layout == CubeLayout::kUniform
      ? BuildBoxGrid(RunOn::kCpu, origin, cell_width, {.x = cells_per_axis, .y = cells_per_axis, .z = cells_per_axis})
      : BuildTwoLevelGrid(
            RunOn::kCpu,
            origin,
            cell_width,
            {.x = cells_per_axis / 2, .y = cells_per_axis / 2, .z = cells_per_axis / 2},
            split_box
        );
  const SceneSpec spec = {
      .distance_to_surface = ComputeDistanceBelowTwo,
      .surface_context = nullptr,
      .distance_to_solid = ComputeDistanceOutsideCube,
      .solid_normal_velocity = nullptr,
      .solid_context = nullptr,
      .step_duration = kCubeStepDuration,
      .size_level_count = layout == CubeLayout::kUniform ? 1U : 2U,
      .max_loaded_blocks = max_loaded_blocks,
  };
  std::unique_ptr<EquationScene> scene = BuildLiquidScene(std::move(built_grid), spec);
  if (scene == nullptr) {
    return nullptr;
  }
  const grid::StaggeredGrid& staggered_grid = scene->test_grid.grid;
  const std::size_t cell_place_count = std::size_t{staggered_grid.counts().cell_blocks} * grid::kCellPlacesPerBlock;
  for (std::size_t place = 0; place < cell_place_count; ++place) {
    scene->arrays.mixture_density.data()[place] = kCubeDensity;
    scene->arrays.carried_pressure.data()[place] = carried_pressure;
  }
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  const std::size_t face_place_count = std::size_t{staggered_grid.counts().cell_blocks} * grid::kFacePlacesPerBlock;
  for (std::size_t place = 0; place < face_place_count; ++place) {
    const grid::FacePlaceIndex face{static_cast<std::uint32_t>(place)};
    const bool is_interior_x_piece =
        tables.face_piece_kinds[place] == grid::FacePieceKind::kBetweenCells && grid::ToAxis(face) == Axis::kX;
    if (is_interior_x_piece) {
      scene->arrays.velocity_before_pressure.data()[place] = kCubePieceVelocity;
    }
  }
  return scene;
}
// NOLINTEND(bugprone-easily-swappable-parameters)

namespace {

// The pressure of the sealed cube's analytic solution before its mean is taken out: 0.125 + 0.75 x Pa, at the centre
// of cell place `place`.
double ComputeCubeLinearPressure(const grid::GridTables& tables, std::uint32_t place) {
  return 0.125 + (0.75 * grid::ComputeCellCenter(tables, grid::CellPlaceIndex{place}).x);
}

}  // namespace

double ComputeMeanOverEquationCells(
    const EquationScene& scene,
    std::uint32_t equation_count,
    std::span<const double> values_by_cell_place
) {
  const PressureArrays& arrays = ToPressureArrays(*scene.held.buffers);
  double weighted_sum = 0.0;
  double volume = 0.0;
  for (std::uint32_t equation = 0; equation < equation_count; ++equation) {
    const CellEquation& cell = arrays.cell_equations.data()[equation];
    weighted_sum += cell.filled_volume * values_by_cell_place[cell.cell_index.value];
    volume += cell.filled_volume;
  }
  return weighted_sum / volume;
}

double ComputeSealedCubeShapeError(
    const EquationScene& scene,
    std::uint32_t equation_count,
    std::span<const double> pressure_by_cell_place
) {
  const grid::GridTables tables = scene.test_grid.grid.tables(RunOn::kCpu);
  const PressureArrays& arrays = ToPressureArrays(*scene.held.buffers);
  std::vector<double> solved(pressure_by_cell_place.size(), 0.0);
  std::vector<double> exact(pressure_by_cell_place.size(), 0.0);
  for (std::uint32_t equation = 0; equation < equation_count; ++equation) {
    const std::uint32_t place = arrays.cell_equations.data()[equation].cell_index.value;
    solved[place] = pressure_by_cell_place[place];
    exact[place] = ComputeCubeLinearPressure(tables, place);
  }
  const double solved_mean = ComputeMeanOverEquationCells(scene, equation_count, solved);
  const double exact_mean = ComputeMeanOverEquationCells(scene, equation_count, exact);
  double largest_error = 0.0;
  for (std::uint32_t equation = 0; equation < equation_count; ++equation) {
    const std::uint32_t place = arrays.cell_equations.data()[equation].cell_index.value;
    largest_error = std::max(largest_error, std::abs((solved[place] - solved_mean) - (exact[place] - exact_mean)));
  }
  return largest_error;
}

}  // namespace fluidity::pressure
