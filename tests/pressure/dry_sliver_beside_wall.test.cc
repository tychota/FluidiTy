// The dry fluid sliver beside a wall, measured on a bath of particles at rest: the cell that holds a sliver of fluid
// beside a vertical wall off the grid planes reads air, and the liquid cell next to it does not feel hydrostatic
// pressure at depth (docs/known-open-physics.md, "The dry fluid sliver beside a wall").
//
// The scene is an open-top box of 4 x 4 x 12 cells of 1/16 m (a power of two, so every position is exact in a double)
// holding a bath of 8 layers of cells of eight particles each, at rest but for gravity, and a vertical wall that fills
// the cells with x index 3 from a plane inside them: the solid is the half space x >= (3 + f) widths, f = 0.25 or 0.4.
// The wall cell N, x index 3, has its centre in the solid; its sliver of fluid, f widths wide, holds a particle only
// where a particle of the lattice of eight per cell stands strictly in the fluid: at f = 0.25 the particles of the
// lattice that stand 0.25 widths from the face lie on the wall and are left out, so the sliver holds none and N reads
// air; at f = 0.4 they are inside the fluid and N holds liquid particles.
// A liquid cell L is a cell with x index 2, beside N, in one of the 4 lowest layers (at least 4 cells deep). The
// reference is the hydrostatic pressure rho g (surface - z) at the height of L, with the height of the surface read
// from the top layer of the same bath with no wall, so the check does not depend on where the particle field puts its
// surface.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <iostream>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/find_cell_at.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/particles/add_particles.h"
#include "fluidity/particles/group_particles_by_block.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles.h"
#include "fluidity/particles/particles_try.h"
#include "fluidity/particles/testing/particles_support.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/liquid_surface.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/testing/distance_to_surface_scenes.h"
#include "fluidity/pressure/testing/drop_scenes.h"
#include "fluidity/pressure/testing/pressure_scenes.h"
#include "fluidity/pressure/testing/scene_runs.h"

namespace fluidity::pressure {
namespace {

// clang-tidy: a test expands one branch for each EXPECT_ macro, so a loop of checks counts as complex.
// NOLINTBEGIN(readability-function-cognitive-complexity)

constexpr double kCellWidth = 0.0625;  // m, 2^-4.
constexpr std::int32_t kCellsAlongX = 4;
constexpr std::int32_t kCellsAlongY = 4;
constexpr std::int32_t kCellsAlongZ = 12;  // Three cell blocks high.
constexpr std::int32_t kLiquidLayerCount = 8;  // The cells with z index below this hold liquid.
constexpr std::int32_t kWallCellIndex = 3;  // The x index of the wall cells.
constexpr std::int32_t kBesideWallIndex = 2;  // The x index of the liquid cells beside them.
constexpr std::int32_t kFarColumnIndex = 0;  // The x index of the control column.
constexpr std::int32_t kDeepLayerCount = 4;  // The layers of z index 0 to 3 are at least 4 cells deep.
constexpr double kStepDuration = 0.01;  // s.
constexpr double kSurfaceTension = 0.0728;  // N/m.
constexpr double kRelativeTolerance = 0.01;  // The physical result: each cell within 1 % of hydrostatic.
constexpr double kNoWallInCell = 2.0;  // A wall plane 5 widths from the origin, past the grid: the bath with no wall.

// The solid of the scene: the walls and the floor of an open-top box on the grid edges, and the half space x >= wall_x.
struct WallContext {
  contact::DomainBox box;
  double wall_x = 0;  // m, world: the zero of the solid distance.
};

double ComputeDistanceToBoxAndWall(Vec3 position, const void* context) {
  const auto& wall = *static_cast<const WallContext*>(context);
  return std::min(DistanceToOpenTopBox(position, &wall.box), wall.wall_x - position.x);
}

// The distance to the liquid of the formula the scene builder asks for and replaces by the measured one, m.
double ComputeDistanceBelowTop(Vec3 position, const void* /*context*/) {
  return position.z - (static_cast<double>(kLiquidLayerCount) * kCellWidth);
}

WallContext BuildWallContext(double wall_in_cell) {
  return {
      .box =
          {
              .low_corner = {.x = 0.0, .y = 0.0, .z = 0.0},
              .high_corner =
                  {
                      .x = kCellsAlongX * kCellWidth,
                      .y = kCellsAlongY * kCellWidth,
                      .z = kCellsAlongZ * kCellWidth,
                  },
          },
      .wall_x = (static_cast<double>(kWallCellIndex) + wall_in_cell) * kCellWidth,
  };
}

// The eight particles of every active cell whose centre is below the top of the bath, at the centres of the eighths of
// the cell, but those that stand in the solid or on its surface (distance to the wall at or below 0): no particle
// can be in a wall.
std::vector<particles::TestParticle> BuildBathParticles(const grid::GridTables& tables, double wall_x) {
  std::vector<particles::TestParticle> listed;
  const double quarter = kCellWidth / 4;
  const std::uint32_t place_count = tables.block_count * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  for (std::uint32_t place = 0; place < place_count; ++place) {
    const grid::CellPlaceIndex cell = {.value = place};
    if (!grid::ComputeIsActiveCellPlace(tables, cell)) {
      continue;
    }
    const Vec3 centre = grid::ComputeCellCenter(tables, cell);
    if (centre.z >= static_cast<double>(kLiquidLayerCount) * kCellWidth) {
      continue;
    }
    for (std::uint32_t eighth = 0; eighth < 8; ++eighth) {
      const Vec3 position = {
          .x = centre.x + (((eighth & 1U) != 0 ? 1.0 : -1.0) * quarter),
          .y = centre.y + (((eighth & 2U) != 0 ? 1.0 : -1.0) * quarter),
          .z = centre.z + (((eighth & 4U) != 0 ? 1.0 : -1.0) * quarter),
      };
      if (!(wall_x - position.x > 0.0)) {
        continue;
      }
      listed.push_back({
          .position = position,
          .size_level = particles::ParticleSizeLevel{0},
          .mass = 1000.0 * kCellWidth * kCellWidth * kCellWidth / 8.0,
          .rest_volume = kCellWidth * kCellWidth * kCellWidth / 8.0,
      });
    }
  }
  return listed;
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

// The distance fields of the bath's particles, with the wall's solid, read back to the CPU: ComputeDistanceToSurface
// for the all-liquids field with surface tension (the walls are read only by a call with curvature cells). Empty when a
// builder or the call failed.
std::expected<DistanceFieldsOnCpu, PressureFailure> BuildBathDistances(const WallContext& wall) {
  auto test_grid = BuildBoxGrid(RunOn::kCpu, {}, kCellWidth, {.x = kCellsAlongX, .y = kCellsAlongY, .z = kCellsAlongZ});
  if (!test_grid.has_value()) {
    return std::unexpected(PressureFailure{.error = PressureError::kInternalFault});
  }
  const std::vector<particles::TestParticle> listed =
      BuildBathParticles(test_grid->grid.tables(RunOn::kCpu), wall.wall_x);
  const std::vector<particles::MaterialParticlesSettings> materials = {
      {
          .material_id = 1,
          .ingredient_count = 1,
          .max_particle_count = particles::kTestMaxParticleCount,
      },
  };
  auto built = particles::BuildTestParticles(materials, listed.size(), test_grid->grid.max_cell_blocks());
  auto held = BuildHeldPressureBuffers(BuildSizesForBlocks(test_grid->grid.counts().cell_blocks), RunOn::kCpu);
  auto solid = BuildSolidFromFunction(test_grid->grid, ComputeDistanceToBoxAndWall, nullptr, &wall);
  if (!built.has_value() || !held.has_value() || !solid.has_value()) {
    return std::unexpected(PressureFailure{.error = PressureError::kInternalFault});
  }
  auto particles_try = particles::BuildTry(built->particles);
  if (!particles_try.has_value()) {
    return std::unexpected(PressureFailure{.error = PressureError::kInternalFault});
  }
  const particles::NewParticlesArrays arrays = particles::BuildNewParticlesArrays(listed);
  const auto added =
      particles::AddParticles(*particles_try, 0, arrays.ToNewParticles(), particles::AddReason::kFromSource);
  if (!added.has_value() || !particles::GroupParticlesByBlock(*particles_try, test_grid->grid).has_value()) {
    return std::unexpected(PressureFailure{.error = PressureError::kInternalFault});
  }
  const std::array<std::uint8_t, 1> mask = {1};
  const SurfaceDistanceInputs inputs = {
      .grid = &test_grid->grid,
      .blocks = test_grid->grid.all_blocks(),
      .particles_try = &*particles_try,
      .material_is_counted = mask,
      .surface_tension_max = kSurfaceTension,
      .solids = solid->coverage(),
  };
  const std::expected<SurfaceDistances, PressureFailure> distances = ComputeDistanceToSurface(inputs, *held->buffers);
  if (!distances.has_value()) {
    return std::unexpected(distances.error());
  }
  return ReadDistanceFields(*distances, *held->buffers);
}

// The scene of the bath with the wall at `wall_in_cell` widths into the wall cell: the liquid geometry from the
// measured particle field, and -g dt on every z face place (the liquid has fallen for one step). Null when a stage
// failed.
std::unique_ptr<EquationScene> BuildBathScene(const WallContext& wall) {
  const std::expected<DistanceFieldsOnCpu, PressureFailure> measured = BuildBathDistances(wall);
  if (!measured.has_value()) {
    return nullptr;
  }
  const SceneSpec spec = {
      .distance_to_surface = ComputeDistanceBelowTop,
      .surface_context = nullptr,
      .surface_tension_max = kSurfaceTension,
      .distance_to_solid = ComputeDistanceToBoxAndWall,
      .solid_normal_velocity = nullptr,
      .solid_context = &wall,
      .step_duration = kStepDuration,
      .size_level_count = 1,
      .measured_distances = &*measured,
  };
  std::unique_ptr<EquationScene> scene = BuildLiquidScene(
      BuildBoxGrid(RunOn::kCpu, {}, kCellWidth, {.x = kCellsAlongX, .y = kCellsAlongY, .z = kCellsAlongZ}),
      spec
  );
  if (scene == nullptr) {
    return nullptr;
  }
  scene->arrays.surface_tension_with_air = kSurfaceTension;
  const std::size_t face_place_count =
      std::size_t{scene->test_grid.grid.counts().cell_blocks} * grid::kFacePlacesPerBlock;
  for (std::size_t place = 0; place < face_place_count; ++place) {
    if (grid::ToAxis(grid::FacePlaceIndex{static_cast<std::uint32_t>(place)}) == Axis::kZ) {
      scene->arrays.velocity_before_pressure.data()[place] = -kEquationGravity * kStepDuration;
    }
  }
  return scene;
}

// What the bath with one wall gave, against the same bath with no wall.
struct BathMeasure {
  std::size_t wall_cell_count = 0;  // The wall cells below the top layer.
  std::size_t wall_cell_air_count = 0;  // Those that read kAir.
  double worst_relative_error_beside_wall =
      0;  // The largest |p / hydrostatic - 1| over the deep cells beside the wall.
  double lowest_ratio_beside_wall = 0;  // The smallest p / hydrostatic over the deep cells beside the wall.
  double worst_relative_error_far_column = 0;  // The same over the deep cells of the column far from the wall.
  double worst_relative_error_of_bath_without_wall =
      0;  // The same over the cells beside the wall of the bath with none.
  bool is_solved = false;
};

// The indices of a cell of the scene's grid on each axis.
struct CellIndices {
  std::int32_t x = 0;
  std::int32_t y = 0;
  std::int32_t z = 0;
};

// The place of the cell with indices `cell` of the scene's grid.
std::uint32_t FindCellPlaceOf(const grid::GridTables& tables, CellIndices cell) {
  const Vec3 centre = {
      .x = (static_cast<double>(cell.x) + 0.5) * kCellWidth,
      .y = (static_cast<double>(cell.y) + 0.5) * kCellWidth,
      .z = (static_cast<double>(cell.z) + 0.5) * kCellWidth,
  };
  return grid::FindCellAt(tables, centre).value;
}

// A bath built and solved: the scene with the stages before the equations, and the solve read back to the CPU.
struct SolvedBath {
  std::unique_ptr<SceneRun> run;
  SolvedFields fields;
};

// Builds the bath with the wall at `wall_in_cell` widths into the wall cell and solves it. `run` is null when a stage
// failed, and the solve's own failure is then in `fields`.
SolvedBath BuildSolvedBath(double wall_in_cell) {
  SolvedBath bath;
  const WallContext wall = BuildWallContext(wall_in_cell);
  const SceneRunSpec spec = {
      .name = "DryFluidSliverBesideWall",
      .build_scene =
          [&wall] {
            return BuildBathScene(wall);
          },
      .build_grid = {},
      .gas_pressure = std::nullopt,
  };
  bath.run = BuildSceneRun(spec);
  if (bath.run != nullptr) {
    bath.fields = SolveSceneRunOnCpu(*bath.run);
  }
  return bath;
}

// The pressure of the cell with indices `cell` over the hydrostatic pressure rho g (surface - z) at the height of its
// centre, 1. `surface_height` is in m.
double ComputeRatioToHydrostatic(const SolvedBath& bath, double surface_height, CellIndices cell) {
  const grid::GridTables tables = bath.run->scene->test_grid.grid.tables(RunOn::kCpu);
  const double centre_height = (static_cast<double>(cell.z) + 0.5) * kCellWidth;
  const double hydrostatic = kEquationDensity * kEquationGravity * (surface_height - centre_height);
  return bath.fields.pressure[FindCellPlaceOf(tables, cell)] / hydrostatic;
}

// Solves the bath with the wall at `wall_in_cell` widths and the bath with no wall, and measures the first. The height
// of the surface is read from the top layer of the bath with no wall (the height of the centre of its top cell plus its
// pressure over rho g), so the reference does not depend on where the particle field puts its surface, and the walled
// bath is judged against a bath that is hydrostatic by construction.
BathMeasure BuildBathMeasure(double wall_in_cell) {
  BathMeasure measure;
  const SolvedBath without_wall = BuildSolvedBath(kNoWallInCell);
  const SolvedBath with_wall = BuildSolvedBath(wall_in_cell);
  const bool is_solved = without_wall.run != nullptr && with_wall.run != nullptr
      && without_wall.fields.result.has_value() && with_wall.fields.result.has_value();
  if (!is_solved) {
    return measure;
  }
  measure.is_solved = true;
  const grid::GridTables tables = with_wall.run->scene->test_grid.grid.tables(RunOn::kCpu);
  const grid::CellValues<CellGeometry>& cells = *with_wall.run->scene->geometry.cells;
  const double top_height = (static_cast<double>(kLiquidLayerCount) - 0.5) * kCellWidth;
  const std::uint32_t top_place = FindCellPlaceOf(tables, {.x = kFarColumnIndex, .y = 1, .z = kLiquidLayerCount - 1});
  const double surface_height =
      top_height + (without_wall.fields.pressure[top_place] / (kEquationDensity * kEquationGravity));
  measure.lowest_ratio_beside_wall = 1e300;
  for (std::int32_t y = 0; y < kCellsAlongY; ++y) {
    for (std::int32_t z = 0; z < kLiquidLayerCount - 1; ++z) {
      ++measure.wall_cell_count;
      if (cells.data()[FindCellPlaceOf(tables, {.x = kWallCellIndex, .y = y, .z = z})].content == CellContent::kAir) {
        ++measure.wall_cell_air_count;
      }
    }
    for (std::int32_t z = 0; z < kDeepLayerCount; ++z) {
      const double beside_wall =
          ComputeRatioToHydrostatic(with_wall, surface_height, {.x = kBesideWallIndex, .y = y, .z = z});
      const double far_column =
          ComputeRatioToHydrostatic(with_wall, surface_height, {.x = kFarColumnIndex, .y = y, .z = z});
      const double reference =
          ComputeRatioToHydrostatic(without_wall, surface_height, {.x = kBesideWallIndex, .y = y, .z = z});
      measure.worst_relative_error_beside_wall =
          std::max(measure.worst_relative_error_beside_wall, std::abs(beside_wall - 1.0));
      measure.lowest_ratio_beside_wall = std::min(measure.lowest_ratio_beside_wall, beside_wall);
      measure.worst_relative_error_far_column =
          std::max(measure.worst_relative_error_far_column, std::abs(far_column - 1.0));
      measure.worst_relative_error_of_bath_without_wall =
          std::max(measure.worst_relative_error_of_bath_without_wall, std::abs(reference - 1.0));
    }
  }
  return measure;
}

void WriteMeasureToStream(double wall_in_cell, const BathMeasure& measure) {
  std::cout << "dry sliver, wall at " << wall_in_cell << " w into the cell: " << measure.wall_cell_air_count << " of "
            << measure.wall_cell_count
            << " wall cells below the surface read kAir; the deep cells beside the wall hold "
            << measure.lowest_ratio_beside_wall << " of the hydrostatic pressure at the lowest, "
            << 100.0 * measure.worst_relative_error_beside_wall << " % off at the worst; the far column "
            << 100.0 * measure.worst_relative_error_far_column << " % off at the worst; the bath with no wall "
            << 100.0 * measure.worst_relative_error_of_bath_without_wall << " % off at the worst\n";
}

// The measurement: both places, printed. The bath with no wall is hydrostatic within 1 % (the reference is sound); what
// the cells beside the wall do is the known-open test below.
TEST(DrySliverBesideWall, MeasuredAtTwoPlaces_PrintsPressureAndAirCells) {
  for (const double wall_in_cell : {0.25, 0.4}) {
    const BathMeasure measure = BuildBathMeasure(wall_in_cell);
    ASSERT_TRUE(measure.is_solved) << wall_in_cell;
    WriteMeasureToStream(wall_in_cell, measure);
    EXPECT_LT(measure.worst_relative_error_of_bath_without_wall, kRelativeTolerance) << wall_in_cell;
  }
}

// The physical result, which does not hold yet: below the surface no wall cell reads air, and each deep cell beside the
// wall is within 1 % of hydrostatic. docs/known-open-physics.md lists it, and the CMake entry expects the failure.
TEST(DrySliverBesideWall, DISABLED_DeepCellsBesideTheWall_AreHydrostatic_KnownOpen) {
  for (const double wall_in_cell : {0.25, 0.4}) {
    const BathMeasure measure = BuildBathMeasure(wall_in_cell);
    ASSERT_TRUE(measure.is_solved) << wall_in_cell;
    EXPECT_EQ(measure.wall_cell_air_count, 0U) << wall_in_cell;
    EXPECT_LT(measure.worst_relative_error_beside_wall, kRelativeTolerance) << wall_in_cell;
  }
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::pressure
