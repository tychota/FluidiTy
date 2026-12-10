// The fluid sliver beside a wall, measured on a bath of particles at rest: a vertical wall off the grid planes leaves a
// cell beside it with its centre in the solid and a sliver of fluid. The particle field reads no particle in the
// sliver, and the pressure beside the wall at depth is measured against hydrostatic (docs/known-open-physics.md, "The
// pressure beside a thin cell off the grid planes reads about 1 % low").
//
// The same bath under a horizontal lid off the grid planes measures the other side of the closing rule: a thin layer of
// real air between the liquid and a lid reads liquid, as the dry sliver does (docs/known-open-physics.md, "A thin air
// layer under a solid reads liquid"; see the tests of ThinAirLayerUnderLid below).
//
// The scene is an open-top box of 4 x 4 x 12 cells of 1/16 m (a power of two, so every position is exact in a double)
// holding a bath of 8 layers of cells of eight particles each, at rest but for gravity, and a vertical wall that fills
// the cells with x index 3 from a plane inside them: the solid is the half space x >= (3 + f) widths, f = 0.25 or 0.4.
// The wall cell N, x index 3, has its centre in the solid; its sliver of fluid, f widths wide, holds a particle only
// where a particle of the lattice of eight per cell stands strictly in the fluid: at f = 0.25 the particles of the
// lattice that stand 0.25 widths from the face lie on the wall and are left out, so the sliver holds none; at f = 0.4
// they are inside the fluid and N holds liquid particles.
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
#include <functional>
#include <iostream>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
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
#include "fluidity/pressure/surface_tension.h"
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
constexpr double kNoLidHeight = 1e9;  // m: a lid plane far above the grid, the bath with no lid.
constexpr double kLidHeightInWidths =
    8.25;  // The lid's lower face: the liquid's top is at 8 widths, 0.25 widths below.

// The solid of the scene: the walls and the floor of an open-top box on the grid edges, the half space x >= wall_x, and
// the lid, the solid with x >= lid_from_x and z >= lid_height.
struct WallContext {
  contact::DomainBox box;
  double wall_x = 0;  // m, world: the zero of the solid distance.
  double lid_height = kNoLidHeight;  // m, world: the lower face of the lid, off the grid planes.
  double lid_from_x = 0;  // m, world: the lid covers the top from this x on.
};

double ComputeDistanceToBoxAndWall(Vec3 position, const void* context) {
  const auto& wall = *static_cast<const WallContext*>(context);
  const double distance_to_lid = std::max(wall.lid_from_x - position.x, wall.lid_height - position.z);
  return std::min({DistanceToOpenTopBox(position, &wall.box), wall.wall_x - position.x, distance_to_lid});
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

// The solid of the bath under a lid that covers the top from the cells of x index `first_covered_x_index` on (0: the
// whole top), no wall.
WallContext BuildLidContext(std::int32_t first_covered_x_index) {
  WallContext lid = BuildWallContext(kNoWallInCell);
  lid.lid_height = kLidHeightInWidths * kCellWidth;
  lid.lid_from_x = static_cast<double>(first_covered_x_index) * kCellWidth;
  return lid;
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
// for the all-liquids field with surface tension. Empty when a builder or the call failed.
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

// The scene of the bath with the wall `wall`: the liquid geometry from the particle field `measured`, and -g dt on
// every z face place (the liquid has fallen for one step). Null when a stage failed.
std::unique_ptr<EquationScene>
BuildBathSceneFromDistances(const WallContext& wall, const DistanceFieldsOnCpu& measured) {
  const SceneSpec spec = {
      .distance_to_surface = ComputeDistanceBelowTop,
      .surface_context = nullptr,
      .surface_tension_max = kSurfaceTension,
      .distance_to_solid = ComputeDistanceToBoxAndWall,
      .solid_normal_velocity = nullptr,
      .solid_context = &wall,
      .step_duration = kStepDuration,
      .size_level_count = 1,
      .measured_distances = &measured,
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

// The scene of the bath with the wall `wall`, the particle field measured by BuildBathDistances. Null when a stage
// failed.
std::unique_ptr<EquationScene> BuildBathScene(const WallContext& wall) {
  const std::expected<DistanceFieldsOnCpu, PressureFailure> measured = BuildBathDistances(wall);
  if (!measured.has_value()) {
    return nullptr;
  }
  return BuildBathSceneFromDistances(wall, *measured);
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

// Solves the scene that `build_scene` builds. `run` is null when a stage failed, and the solve's own failure is then in
// `fields`.
SolvedBath SolveBath(const std::function<std::unique_ptr<EquationScene>()>& build_scene) {
  SolvedBath bath;
  const SceneRunSpec spec = {
      .name = "DryFluidSliverBesideWall",
      .build_scene = build_scene,
      .build_grid = {},
      .gas_pressure = std::nullopt,
  };
  bath.run = BuildSceneRun(spec);
  if (bath.run != nullptr) {
    bath.fields = SolveSceneRunOnCpu(*bath.run);
  }
  return bath;
}

// Builds the bath with the wall at `wall_in_cell` widths into the wall cell and solves it.
SolvedBath BuildSolvedBath(double wall_in_cell) {
  const WallContext wall = BuildWallContext(wall_in_cell);
  return SolveBath([&wall] {
    return BuildBathScene(wall);
  });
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

// The distance to the surface of the bath's particles at `point`, m, capped at 2 widths: the plain value, before any
// hole is closed.
double ComputePlainDistance(const std::vector<particles::TestParticle>& listed, Vec3 point) {
  double distance = 2.0 * kCellWidth;
  for (const particles::TestParticle& particle : listed) {
    const Vec3 offset = point - particle.position;
    const double length = std::sqrt((offset.x * offset.x) + (offset.y * offset.y) + (offset.z * offset.z));
    distance = std::min(distance, length - (0.5 * kCellWidth));
  }
  return distance;
}

// A cell wholly in a solid whose centre reads liquid, which the closing rule gives it beside the liquid, changes no
// solved quantity. The wall is on a grid plane (x >= 3 widths), so the cells of x index 3 lie wholly in the solid: open
// volume 0, no equation. Their centres are 0.329 widths from the nearest particle, a hole point whose one liquid
// neighbour is the cell beside it, so the rule gives them that neighbour's value, below 0. The scene is built twice
// from one particle field, once as the call gave it and once with those centres back at the plain distance (air), and
// the geometry and the solve are compared: every field of every cell but the centre distance itself, every field of
// every face piece, and the words of the solve, to the bit. None of those cells holds a curvature record.
// This covers the all-liquids field, the one that the solve reads. The one-material record lists (the records of the
// cells near a surface of one material) may differ between the two variants, since ComputeIsNearSurface has no wall
// test and reads the centre sign alone; that is harmless, because a record serves only the face pieces of its own cell
// and a cell wholly in a solid has none open. The test reuses one record list for both variants.
TEST(DrySliverBesideWall, CellsWhollyInTheSolidThatReadLiquid_ChangeNoSolvedQuantity) {
  const WallContext wall = BuildWallContext(0.0);
  const std::expected<DistanceFieldsOnCpu, PressureFailure> measured = BuildBathDistances(wall);
  ASSERT_TRUE(measured.has_value());
  const SolvedBath as_called = SolveBath([&wall, &measured] {
    return BuildBathSceneFromDistances(wall, *measured);
  });
  ASSERT_NE(as_called.run, nullptr);
  ASSERT_TRUE(as_called.fields.result.has_value());
  const grid::GridTables tables = as_called.run->scene->test_grid.grid.tables(RunOn::kCpu);
  const std::vector<particles::TestParticle> listed = BuildBathParticles(tables, wall.wall_x);

  DistanceFieldsOnCpu centres_as_air = *measured;
  std::vector<std::uint32_t> changed_places;
  for (std::int32_t y = 0; y < kCellsAlongY; ++y) {
    for (std::int32_t z = 0; z < kCellsAlongZ; ++z) {
      const std::uint32_t place = FindCellPlaceOf(tables, {.x = kWallCellIndex, .y = y, .z = z});
      const double plain = ComputePlainDistance(listed, grid::ComputeCellCenter(tables, {.value = place}));
      if (measured->at_centers[place] < 0.0 && plain >= 0.0) {
        centres_as_air.at_centers[place] = plain;
        changed_places.push_back(place);
      }
    }
  }
  std::cout << "wall on a grid plane: " << changed_places.size()
            << " cells wholly in the solid read liquid after the closing rule\n";
  EXPECT_GT(changed_places.size(), 0U);
  const SolvedBath as_air = SolveBath([&wall, &centres_as_air] {
    return BuildBathSceneFromDistances(wall, centres_as_air);
  });
  ASSERT_NE(as_air.run, nullptr);
  ASSERT_TRUE(as_air.fields.result.has_value());

  const grid::CellValues<CellGeometry>& liquid_cells = *as_called.run->scene->geometry.cells;
  const grid::CellValues<CellGeometry>& air_cells = *as_air.run->scene->geometry.cells;
  for (const std::uint32_t place : changed_places) {
    EXPECT_LT(liquid_cells.data()[place].distance_to_surface, 0.0) << place;
    EXPECT_GE(air_cells.data()[place].distance_to_surface, 0.0) << place;
    EXPECT_EQ(liquid_cells.data()[place].open_volume, 0.0) << place;
    EXPECT_EQ(liquid_cells.data()[place].content, CellContent::kSolid) << place;
    for (const DistancesAtCurvaturePoints& record : measured->around_surface_cells) {
      EXPECT_NE(record.cell_index.value, place);
    }
  }
  const std::uint32_t cell_place_count = tables.block_count * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  for (std::uint32_t place = 0; place < cell_place_count; ++place) {
    if (!grid::ComputeIsActiveCellPlace(tables, {.value = place})) {
      continue;
    }
    const CellGeometry& with_liquid = liquid_cells.data()[place];
    const CellGeometry& with_air = air_cells.data()[place];
    EXPECT_EQ(with_liquid.filled_volume, with_air.filled_volume) << place;
    EXPECT_EQ(with_liquid.air_volume, with_air.air_volume) << place;
    EXPECT_EQ(with_liquid.open_volume, with_air.open_volume) << place;
    EXPECT_EQ(with_liquid.surface_curvature, with_air.surface_curvature) << place;
    EXPECT_EQ(with_liquid.content, with_air.content) << place;
    EXPECT_EQ(with_liquid.has_surface_curvature, with_air.has_surface_curvature) << place;
    EXPECT_EQ(with_liquid.smoothed_centre_shift, with_air.smoothed_centre_shift) << place;
  }
  const std::size_t face_place_count = std::size_t{tables.block_count} * grid::kFacePlacesPerBlock;
  const grid::FaceValues<FacePieceGeometry>& liquid_faces = *as_called.run->scene->geometry.face_pieces;
  const grid::FaceValues<FacePieceGeometry>& air_faces = *as_air.run->scene->geometry.face_pieces;
  for (std::size_t place = 0; place < face_place_count; ++place) {
    const FacePieceGeometry& with_liquid = liquid_faces.data()[place];
    const FacePieceGeometry& with_air = air_faces.data()[place];
    EXPECT_EQ(with_liquid.open_area, with_air.open_area) << place;
    EXPECT_EQ(with_liquid.air_open_area, with_air.air_open_area) << place;
    EXPECT_EQ(with_liquid.solid_volume_rate, with_air.solid_volume_rate) << place;
    EXPECT_EQ(with_liquid.pressure_distance, with_air.pressure_distance) << place;
    EXPECT_EQ(with_liquid.liquid_share, with_air.liquid_share) << place;
    EXPECT_EQ(with_liquid.ends, with_air.ends) << place;
  }
  EXPECT_EQ(ToSolveWords(as_called.fields), ToSolveWords(as_air.fields));
}

// The measurement: both places, printed. The bath with no wall is hydrostatic within 1 % (the reference is sound).
TEST(DrySliverBesideWall, MeasuredAtTwoPlaces_PrintsPressureAndAirCells) {
  for (const double wall_in_cell : {0.25, 0.4}) {
    const BathMeasure measure = BuildBathMeasure(wall_in_cell);
    ASSERT_TRUE(measure.is_solved) << wall_in_cell;
    WriteMeasureToStream(wall_in_cell, measure);
    EXPECT_LT(measure.worst_relative_error_of_bath_without_wall, kRelativeTolerance) << wall_in_cell;
  }
}

// The closing rule reads the sliver cell as liquid: below the surface no wall cell reads air, at either place. At
// f = 0.25 all 28 read air before the closing rule skipped a neighbour inside a solid for a point inside a solid.
TEST(DrySliverBesideWall, WallCellsBelowTheSurface_ReadNoAir) {
  for (const double wall_in_cell : {0.25, 0.4}) {
    const BathMeasure measure = BuildBathMeasure(wall_in_cell);
    ASSERT_TRUE(measure.is_solved) << wall_in_cell;
    EXPECT_EQ(measure.wall_cell_air_count, 0U) << wall_in_cell;
  }
}

// The regression guard of the pressure beside the wall at depth: each deep cell beside the wall and in the far column
// is within 1.5 % of hydrostatic at both places (measured 1.17 % and 1.12 % at f = 0.25, 1.04 % and 0.98 % at
// f = 0.4). Before the sliver cell read liquid the bath was 99 % off beside the wall at f = 0.25.
TEST(DrySliverBesideWall, DeepCellsBesideTheWall_AreWithinOneAndAHalfPercentOfHydrostatic) {
  constexpr double kGuardTolerance = 0.015;
  for (const double wall_in_cell : {0.25, 0.4}) {
    const BathMeasure measure = BuildBathMeasure(wall_in_cell);
    ASSERT_TRUE(measure.is_solved) << wall_in_cell;
    EXPECT_LT(measure.worst_relative_error_beside_wall, kGuardTolerance) << wall_in_cell;
    EXPECT_LT(measure.worst_relative_error_far_column, kGuardTolerance) << wall_in_cell;
  }
}

// The physical result, which does not hold yet: each deep cell beside the wall is within 1 % of hydrostatic. The whole
// bath is 1.0 to 1.2 % low, the far column as much as the cells beside the wall, whatever the sliver reads
// (docs/known-open-physics.md lists it), and the CMake entry expects the failure.
TEST(DrySliverBesideWall, DISABLED_DeepCellsBesideTheWall_AreWithinOnePercentOfHydrostatic_KnownOpen) {
  for (const double wall_in_cell : {0.25, 0.4}) {
    const BathMeasure measure = BuildBathMeasure(wall_in_cell);
    ASSERT_TRUE(measure.is_solved) << wall_in_cell;
    EXPECT_LT(measure.worst_relative_error_beside_wall, kRelativeTolerance) << wall_in_cell;
  }
}

// What the bath under a lid gave: the cells of the layer above the liquid whose centres lie in the lid (z index
// kLiquidLayerCount, centre 0.5 widths above the liquid's top, 0.25 widths inside the lid), the stages and the solve,
// and the pressure at depth against hydrostatic.
struct LidMeasure {
  std::size_t covered_cell_count = 0;  // The cells of the layer above the liquid with their centres in the lid.
  std::size_t covered_cell_liquid_count = 0;  // Those that read kLiquid.
  bool are_stages_done = false;  // The distance fields, the scene and the air pockets were built.
  PressureError stage_error = PressureError::kNone;  // The failure of the distance fields, when they failed.
  bool is_solved = false;
  PressureError solve_error = PressureError::kNone;  // The failure of the build or of the solve, when it failed.
  int iteration_count = 0;
  std::uint32_t equation_count = 0;
  double worst_relative_error_at_depth = 0;  // The largest |p / hydrostatic - 1| over the cells of the 4 lowest layers.
  double lowest_ratio_at_depth = 0;  // The smallest p / hydrostatic over those cells.
  double highest_ratio_at_depth = 0;  // The largest.
  // The pressure drop between the lowest layer and the fourth layer of a column over rho g times the 3 widths between
  // their centres, 1: the smallest and the largest over the columns. 1 is a hydrostatic slope, whatever the constant.
  double lowest_slope_over_rho_g = 0;
  double highest_slope_over_rho_g = 0;
};

// Builds the bath under the lid of `first_covered_x_index` (BuildLidContext), solves it, and measures it against the
// hydrostatic pressure of the bath with no lid and no wall, as BuildBathMeasure does.
LidMeasure BuildLidMeasure(std::int32_t first_covered_x_index) {
  LidMeasure measure;
  const WallContext lid = BuildLidContext(first_covered_x_index);
  const std::expected<DistanceFieldsOnCpu, PressureFailure> measured = BuildBathDistances(lid);
  if (!measured.has_value()) {
    measure.stage_error = measured.error().error;
    return measure;
  }
  const SolvedBath with_lid = SolveBath([&lid, &measured] {
    return BuildBathSceneFromDistances(lid, *measured);
  });
  const SolvedBath without_lid = BuildSolvedBath(kNoWallInCell);
  measure.are_stages_done = with_lid.run != nullptr;
  if (!measure.are_stages_done || without_lid.run == nullptr || !without_lid.fields.result.has_value()) {
    return measure;
  }
  const grid::GridTables tables = with_lid.run->scene->test_grid.grid.tables(RunOn::kCpu);
  const grid::CellValues<CellGeometry>& cells = *with_lid.run->scene->geometry.cells;
  for (std::int32_t x_index = first_covered_x_index; x_index < kCellsAlongX; ++x_index) {
    for (std::int32_t y_index = 0; y_index < kCellsAlongY; ++y_index) {
      ++measure.covered_cell_count;
      const std::uint32_t place = FindCellPlaceOf(tables, {.x = x_index, .y = y_index, .z = kLiquidLayerCount});
      if (cells.data()[place].content == CellContent::kLiquid) {
        ++measure.covered_cell_liquid_count;
      }
    }
  }
  if (!with_lid.fields.result.has_value()) {
    measure.solve_error =
        with_lid.fields.failure.has_value() ? with_lid.fields.failure->error : PressureError::kInternalFault;
    return measure;
  }
  measure.is_solved = true;
  measure.iteration_count = with_lid.fields.result->iteration_count;
  measure.equation_count = with_lid.fields.equation_count;
  const double top_height = (static_cast<double>(kLiquidLayerCount) - 0.5) * kCellWidth;
  const std::uint32_t top_place = FindCellPlaceOf(tables, {.x = kFarColumnIndex, .y = 1, .z = kLiquidLayerCount - 1});
  const double surface_height =
      top_height + (without_lid.fields.pressure[top_place] / (kEquationDensity * kEquationGravity));
  measure.lowest_ratio_at_depth = 1e300;
  measure.highest_ratio_at_depth = -1e300;
  measure.lowest_slope_over_rho_g = 1e300;
  measure.highest_slope_over_rho_g = -1e300;
  for (std::int32_t x_index = 0; x_index < kCellsAlongX; ++x_index) {
    for (std::int32_t y_index = 0; y_index < kCellsAlongY; ++y_index) {
      for (std::int32_t z_index = 0; z_index < kDeepLayerCount; ++z_index) {
        const double ratio =
            ComputeRatioToHydrostatic(with_lid, surface_height, {.x = x_index, .y = y_index, .z = z_index});
        measure.worst_relative_error_at_depth = std::max(measure.worst_relative_error_at_depth, std::abs(ratio - 1.0));
        measure.lowest_ratio_at_depth = std::min(measure.lowest_ratio_at_depth, ratio);
        measure.highest_ratio_at_depth = std::max(measure.highest_ratio_at_depth, ratio);
      }
      const double lowest_layer_pressure =
          with_lid.fields.pressure[FindCellPlaceOf(tables, {.x = x_index, .y = y_index, .z = 0})];
      const double fourth_layer_pressure =
          with_lid.fields.pressure[FindCellPlaceOf(tables, {.x = x_index, .y = y_index, .z = kDeepLayerCount - 1})];
      const double slope_over_rho_g = (lowest_layer_pressure - fourth_layer_pressure)
          / (kEquationDensity * kEquationGravity * static_cast<double>(kDeepLayerCount - 1) * kCellWidth);
      measure.lowest_slope_over_rho_g = std::min(measure.lowest_slope_over_rho_g, slope_over_rho_g);
      measure.highest_slope_over_rho_g = std::max(measure.highest_slope_over_rho_g, slope_over_rho_g);
    }
  }
  return measure;
}

void WriteLidMeasureToStream(std::string_view name, const LidMeasure& measure) {
  std::cout << "thin air layer under a lid, " << name << ": " << measure.covered_cell_liquid_count << " of "
            << measure.covered_cell_count << " cells of the layer above the liquid, centres in the lid, read kLiquid; "
            << "stages " << (measure.are_stages_done ? "done" : "failed") << " (distance error "
            << static_cast<int>(measure.stage_error) << "), solve " << (measure.is_solved ? "accepted" : "failed")
            << " (error " << static_cast<int>(measure.solve_error) << "), " << measure.iteration_count
            << " iterations, " << measure.equation_count << " equations; pressure at depth over hydrostatic from "
            << measure.lowest_ratio_at_depth << " to " << measure.highest_ratio_at_depth << ", "
            << 100.0 * measure.worst_relative_error_at_depth << " % off at the worst; slope between the lowest and the "
            << "fourth layer over rho g from " << measure.lowest_slope_over_rho_g << " to "
            << measure.highest_slope_over_rho_g << "\n";
}

// The bath at rest with its top 0.25 widths below a horizontal lid off the grid planes (the lid's lower face at 8.25
// widths, the liquid's top at 8 widths, the cell centres of the layer above the liquid, at 8.5 widths, in the lid). The
// particle field cannot tell that thin air layer from a dry sliver of fluid, so the closing rule reads a cell of the
// layer above the liquid, centre in the lid, as liquid when its only non-wall neighbour is the liquid cell below it
// (docs/known-open-physics.md, "A thin air layer under a solid reads liquid"). Measured and printed: how many read
// kLiquid, the stages, the solve, the iteration count and the pressure at depth against hydrostatic.
//
// (a) The lid covers the whole top, no other air. Measured: all 16 cells read kLiquid, the stages and the solve are
// accepted in 9 iterations. With the lid over the whole top the liquid has no air end, so it is a sealed blob
// (kSealed), grounded by design: ApplyPressureOffset (step 16) sets its volume-weighted mean to the mean carried
// pressure (0 Pa here), so the field is hydrostatic in slope with its zero at about 4.04 widths, and the bath at rest
// has the right velocity. Its pressure at depth is 0.12 to 0.47 of the absolute hydrostatic pressure (88 % off) only
// because of that constant; the slope between the lowest and the fourth layer, over rho g, is the measure of the
// solve. An inflow into the blob would fail with kSealedBlobVolumeMismatch.
TEST(ThinAirLayerUnderLid, LidOverTheWholeTop_AllLayerCellsReadLiquid) {
  const LidMeasure measure = BuildLidMeasure(0);
  WriteLidMeasureToStream("lid over the whole top", measure);
  ASSERT_TRUE(measure.are_stages_done);
  ASSERT_TRUE(measure.is_solved);
  EXPECT_EQ(measure.covered_cell_count, 16U);
  EXPECT_EQ(measure.covered_cell_liquid_count, 16U);
  EXPECT_LT(measure.iteration_count, 20);  // Measured 9.
  // The slope of the sealed blob's field is hydrostatic (measured 1.000 to 6 digits); only its constant differs.
  EXPECT_NEAR(measure.lowest_slope_over_rho_g, 1.0, 0.02);
  EXPECT_NEAR(measure.highest_slope_over_rho_g, 1.0, 0.02);
}

// The physical result of (a), which does not hold yet: each cell at depth is within 5 % of the absolute hydrostatic
// pressure, the air at the atmosphere fixing the constant that the sealed blob takes from the carried pressure instead
// (the CMake entry expects the failure, and docs/known-open-physics.md lists it).
TEST(ThinAirLayerUnderLid, DISABLED_LidOverTheWholeTop_PressureAtDepthIsWithinFivePercent_KnownOpen) {
  const LidMeasure measure = BuildLidMeasure(0);
  ASSERT_TRUE(measure.is_solved);
  EXPECT_LT(measure.worst_relative_error_at_depth, 0.05);
}

// (b) The lid covers the half of the top with x index 2 and 3, the other half is open to the sky. Measured: the 4 cells
// of x index 3 read kLiquid and the 4 of x index 2 read kAir (their neighbour at x index 1 is air under the open sky,
// which ends the walk), the solve is accepted in 10 iterations, and the pressure at depth is 0.983 to 0.990 of
// hydrostatic, 1.66 % off at the worst. The guard is 2.5 % and 20 iterations.
TEST(ThinAirLayerUnderLid, LidOverHalfOfTheTop_PressureAtDepthIsBelowTwoPointFivePercent) {
  const LidMeasure measure = BuildLidMeasure(2);
  WriteLidMeasureToStream("lid over half of the top", measure);
  ASSERT_TRUE(measure.are_stages_done);
  ASSERT_TRUE(measure.is_solved);
  EXPECT_EQ(measure.covered_cell_count, 8U);
  EXPECT_EQ(measure.covered_cell_liquid_count, 4U);
  EXPECT_LT(measure.iteration_count, 20);  // Measured 10.
  EXPECT_LT(measure.worst_relative_error_at_depth, 0.025);  // Measured 0.0166.
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::pressure
