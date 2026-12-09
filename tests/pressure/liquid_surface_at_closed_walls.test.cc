// Functional test: the surface stages with a surface tension in boxes of liquid whose walls are closed by a solid.
//
// With a surface tension, FindLiquidSurface reads the curvature of every surface cell from the smoothed particle
// distance of its record (pressure/distance_to_surface_steps.h). A liquid cell beside a wall has the wall, not air,
// across that side: the smoothing mirrors the liquid across the wall (a flat surface reads flat to the wall), and the
// cell is no surface cell for that side, so a deep wall cell has no curvature to read. Here the boxes are filled with
// lattice particles to a height and their walls are sheets of the solid: on the edge of the grid, or inside the grid
// with dry cells beyond, which is the same wall for the smoothing and for the rule.
//
// Which wrong implementation each test rejects: a closed-wall rule only for grid edges treats the dry cell across a
// solid inside the grid as air, so the deep cell beside it is a surface cell with a curvature of noise or no direction
// (kSurfaceDirectionUnclear fails the stage); a rule in one of the two predicates only (the choice of the cells with
// records and the surface cell of FindLiquidSurface) fails with kInternalFault; a smoothing without the mirror reads a
// curvature of about 0.7 / w in the wall column.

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
#include <utility>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/find_cell_at.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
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
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

// clang-tidy: each ASSERT_ and EXPECT_ macro expands to a branch, and the tests check many places in loops.
// NOLINTBEGIN(readability-function-cognitive-complexity)

constexpr double kCellWidth = 0.05;  // m.
constexpr double kSurfaceTension = 0.0728;  // N/m.
constexpr double kLightestDensity = 800.0;  // kg/m3.
constexpr double kStepDuration = 1e-3;  // s, far below the step limit of surface tension at these cells.
constexpr double kCurvatureTolerance = 1e-8;  // 1/w: a flat surface at a wall reads 0 to round-off (model: 4e-14).

double ComputeDistanceToNoSolid(Vec3 /*position*/, const void* /*context*/) {
  return 1.0;
}

// The solid distance (m) of a solid that fills all but the inside of an open-top box at `context` (a `const
// contact::DomainBox*`): 0 on a wall plane, positive in the box and negative in the solid beyond the wall. It is a
// distance to planes, so the linear zero of the solid distance along an axis is the wall exactly, wherever the wall
// lies in a cell.
double ComputeDistanceToSolidBoxWalls(Vec3 position, const void* context) {
  const contact::DomainBox& box = *static_cast<const contact::DomainBox*>(context);
  const double to_low_x_side = position.x - box.low_corner.x;
  const double to_high_x_side = box.high_corner.x - position.x;
  const double to_low_y_side = position.y - box.low_corner.y;
  const double to_high_y_side = box.high_corner.y - position.y;
  const double to_floor = position.z - box.low_corner.z;
  return std::min({to_low_x_side, to_high_x_side, to_low_y_side, to_high_y_side, to_floor});
}

// Which solid a box scene has.
enum class SolidKind : std::uint8_t {
  kSheets,  // Sheets of no thickness on the box's sides and floor (DistanceToOpenTopBox).
  kSolidWalls,  // The solid beyond the box's sides and under its floor (ComputeDistanceToSolidBoxWalls).
};

// A box of liquid: its grid, the lattice particles of its liquid (one material), the buffers and the solid.
struct LiquidBoxScene {
  grid::TestGrid test_grid;
  std::unique_ptr<particles::TestParticles> owner;
  particles::ParticlesTry particles_try;
  PressureBuffersHeld held;
  SolidArrays solid;
};

// The material of the box's liquid, with room for `particle_count` particles.
std::vector<particles::MaterialParticlesSettings> BuildOneLiquid(std::size_t particle_count) {
  return {
      {
          .material_id = 1,
          .ingredient_count = 1,
          .max_particle_count = std::max(particles::kTestMaxParticleCount, particle_count),
      },
  };
}

// The 8 particles of each cell of the grid, at the cell's eighth centres, that `is_liquid_at` keeps (a function of the
// particle's position, m).
std::vector<particles::TestParticle>
BuildLatticeParticles(const grid::GridTables& tables, const std::function<bool(Vec3)>& is_liquid_at) {
  std::vector<particles::TestParticle> listed;
  const std::uint32_t place_count = tables.block_count * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  for (std::uint32_t place = 0; place < place_count; ++place) {
    const grid::CellPlaceIndex cell = {.value = place};
    if (!grid::ComputeIsActiveCellPlace(tables, cell)) {
      continue;
    }
    const Vec3 centre = grid::ComputeCellCenter(tables, cell);
    const grid::SizeLevel size_level = grid::ToSizeLevel(tables, grid::ToCellBlockIndex(cell));
    const double width = grid::ComputeCellWidth(tables.frame, size_level);
    for (std::uint32_t eighth = 0; eighth < 8; ++eighth) {
      const Vec3 position = {
          .x = centre.x + (((eighth & 1U) != 0 ? 0.25 : -0.25) * width),
          .y = centre.y + (((eighth & 2U) != 0 ? 0.25 : -0.25) * width),
          .z = centre.z + (((eighth & 4U) != 0 ? 0.25 : -0.25) * width),
      };
      if (is_liquid_at(position)) {
        listed.push_back({
            .position = position,
            .size_level = particles::ToParticleSizeLevel(size_level),
            .mass = 1.0,
            .rest_volume = width * width * width / 8.0,
        });
      }
    }
  }
  return listed;
}

// Builds the box of `cell_counts` cells of kCellWidth from the origin, with the lattice particles `is_liquid_at` keeps
// and the walls of an open-top box on the four sides and the floor at `walls`, as `solid_kind` says, or no solid when
// `walls` is empty. Null when a build fails.
std::unique_ptr<LiquidBoxScene> BuildLiquidBoxScene(
    const grid::CellCoord& cell_counts,
    const std::optional<contact::DomainBox>& walls,
    const std::function<bool(Vec3)>& is_liquid_at,
    SolidKind solid_kind = SolidKind::kSheets
) {
  auto test_grid = BuildBoxGrid(RunOn::kCpu, {}, kCellWidth, cell_counts);
  EXPECT_TRUE(test_grid.has_value());
  if (!test_grid.has_value()) {
    return nullptr;
  }
  const std::vector<particles::TestParticle> listed =
      BuildLatticeParticles(test_grid->grid.tables(RunOn::kCpu), is_liquid_at);
  auto built = particles::BuildTestParticles(
      BuildOneLiquid(listed.size()),
      std::max<std::size_t>(listed.size(), 1),
      test_grid->grid.max_cell_blocks()
  );
  const std::uint32_t block_count = test_grid->grid.counts().cell_blocks;
  const BufferSizes sizes = {
      .max_cells = block_count * 64,
      .max_face_pieces = block_count * 240,
      .max_corners = block_count * 125,
      .max_air_pockets = 8,
      .max_free_solids = 3,
      .max_free_solid_pushes = 64,
      .max_boundary_materials = 2,
      .size_level_count = 1,
  };
  auto held = BuildHeldPressureBuffers(sizes, RunOn::kCpu);
  const auto distance_to_walls =
      solid_kind == SolidKind::kSheets ? DistanceToOpenTopBox : ComputeDistanceToSolidBoxWalls;
  auto solid = walls.has_value() ? BuildSolidFromFunction(test_grid->grid, distance_to_walls, nullptr, &*walls)
                                 : BuildSolidFromFunction(test_grid->grid, ComputeDistanceToNoSolid, nullptr, nullptr);
  EXPECT_TRUE(built.has_value() && held.has_value() && solid.has_value());
  if (!built.has_value() || !held.has_value() || !solid.has_value()) {
    return nullptr;
  }
  auto owner = std::make_unique<particles::TestParticles>(std::move(*built));
  auto particles_try = particles::BuildTry(owner->particles);
  EXPECT_TRUE(particles_try.has_value());
  if (!particles_try.has_value()) {
    return nullptr;
  }
  const particles::NewParticlesArrays arrays = particles::BuildNewParticlesArrays(listed);
  const auto added =
      particles::AddParticles(*particles_try, 0, arrays.ToNewParticles(), particles::AddReason::kFromSource);
  EXPECT_TRUE(added.has_value());
  EXPECT_TRUE(particles::GroupParticlesByBlock(*particles_try, test_grid->grid).has_value());
  return std::make_unique<LiquidBoxScene>(LiquidBoxScene{
      .test_grid = std::move(*test_grid),
      .owner = std::move(owner),
      .particles_try = std::move(*particles_try),
      .held = std::move(*held),
      .solid = std::move(*solid),
  });
}

// The two stages that a box goes through with a surface tension: the distances with their curvature records, then the
// liquid surface.
struct SurfaceRun {
  bool has_distances = false;
  bool has_geometry = false;
  PressureError error = PressureError::kNone;  // Of the stage that failed.
  SurfaceDistances distances;
  GeometrySnapshot geometry;
};

SurfaceRun BuildSurfaceRun(LiquidBoxScene& scene) {
  SurfaceRun run;
  const grid::StaggeredGrid& staggered_grid = scene.test_grid.grid;
  const std::array<std::uint8_t, 1> counted = {1};
  const SurfaceDistanceInputs distance_inputs = {
      .grid = &staggered_grid,
      .blocks = staggered_grid.all_blocks(),
      .particles_try = &scene.particles_try,
      .material_is_counted = counted,
      .particle_radius_in_cell_widths = 0.5,
      .surface_tension_max = kSurfaceTension,
      .solids = scene.solid.coverage(),
  };
  const std::expected<SurfaceDistances, PressureFailure> distances =
      ComputeDistanceToSurface(distance_inputs, *scene.held.buffers);
  EXPECT_TRUE(distances.has_value());
  if (!distances.has_value()) {
    run.error = distances.error().error;
    return run;
  }
  run.has_distances = true;
  run.distances = *distances;
  const LiquidSurfaceInputs surface_inputs = {
      .grid = &staggered_grid,
      .blocks = staggered_grid.all_blocks(),
      .distance_to_surface = run.distances,
      .solids = scene.solid.coverage(),
      .step_start_time = 0.0,
      .step_duration = kStepDuration,
      .surface_tension_max = kSurfaceTension,
      .lightest_density = kLightestDensity,
      .step_try = 1,
  };
  const std::expected<GeometrySnapshot, PressureFailure> geometry =
      FindLiquidSurface(surface_inputs, *scene.held.buffers);
  EXPECT_TRUE(geometry.has_value()) << "error "
                                    << (geometry.has_value() ? 0 : static_cast<int>(geometry.error().error));
  if (!geometry.has_value()) {
    run.error = geometry.error().error;
    return run;
  }
  run.has_geometry = true;
  run.geometry = *geometry;
  return run;
}

// The cell geometry of the cell that holds `position`, or a default one when none does.
CellGeometry ReadCellAt(const LiquidBoxScene& scene, const SurfaceRun& run, Vec3 position) {
  const grid::CellPlaceIndex cell = grid::FindCellAt(scene.test_grid.grid.tables(RunOn::kCpu), position);
  EXPECT_NE(cell.value, grid::kNoIndex);
  if (cell.value == grid::kNoIndex || !run.has_geometry) {
    return {};
  }
  return run.geometry.cells->data()[cell.value];
}

// Says whether the record list of the run holds a record of the cell that holds `position`.
bool ComputeHasRecordAt(const LiquidBoxScene& scene, const SurfaceRun& run, Vec3 position) {
  const grid::CellPlaceIndex cell = grid::FindCellAt(scene.test_grid.grid.tables(RunOn::kCpu), position);
  return std::ranges::any_of(run.distances.around_surface_cells, [&](const DistancesAtCurvaturePoints& record) {
    return record.cell_index.value == cell.value;
  });
}

// The curvature of the record of the cell that holds `position`, 1/m; NaN when there is none.
double ReadRecordCurvatureAt(const LiquidBoxScene& scene, const SurfaceRun& run, Vec3 position, double cell_width) {
  const grid::CellPlaceIndex cell = grid::FindCellAt(scene.test_grid.grid.tables(RunOn::kCpu), position);
  for (const DistancesAtCurvaturePoints& record : run.distances.around_surface_cells) {
    if (record.cell_index.value != cell.value) {
      continue;
    }
    double curvature = 0.0;
    const PressureError error =
        ComputeSurfaceCurvature(record.centre_distance, record.distance, cell_width, &curvature);
    EXPECT_EQ(error, PressureError::kNone);
    return curvature;
  }
  return std::nan("");
}

// The checks that a box of liquid under a flat surface at 0.4 m (cells 0.025 to 0.375 m of liquid), with its wall
// column of cells at x in [`wall_x`, `wall_x` + 0.05) m, must pass when the wall is closed: the stage succeeds, the
// deep cell of the wall column (z = 0.175 m, 4.5 widths under the surface) has no curvature (it is no surface cell),
// and the top cells of the wall column, of the corner and of the middle read a curvature of 0 (within
// `curvature_bound` times 1/w) and the air cell above them too.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: two positions and a bound; the names say which is which.
void CheckClosedWallBox(
    const LiquidBoxScene& scene,
    const SurfaceRun& run,
    Vec3 wall_cell_low,
    Vec3 middle_cell,
    double curvature_bound
) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  ASSERT_TRUE(run.has_geometry) << "error " << static_cast<int>(run.error);
  const Vec3 deep = {.x = wall_cell_low.x, .y = middle_cell.y, .z = 0.175};
  const Vec3 top = {.x = wall_cell_low.x, .y = middle_cell.y, .z = 0.375};
  const Vec3 air = {.x = wall_cell_low.x, .y = middle_cell.y, .z = 0.425};
  const Vec3 corner_top = {.x = wall_cell_low.x, .y = wall_cell_low.y, .z = 0.375};
  const Vec3 middle_top = {.x = middle_cell.x, .y = middle_cell.y, .z = 0.375};
  EXPECT_EQ(ReadCellAt(scene, run, deep).content, CellContent::kLiquid);
  EXPECT_FALSE(ReadCellAt(scene, run, deep).has_surface_curvature) << "the deep wall cell is no surface cell";
  EXPECT_FALSE(ComputeHasRecordAt(scene, run, deep)) << "and no curvature cell";
  for (const Vec3 position : {top, corner_top, middle_top}) {
    const CellGeometry cell = ReadCellAt(scene, run, position);
    EXPECT_EQ(cell.content, CellContent::kLiquid);
    EXPECT_TRUE(cell.has_surface_curvature) << "the top cell touches the air above it";
    EXPECT_LE(std::abs(cell.surface_curvature * kCellWidth), curvature_bound);
  }
  EXPECT_EQ(ReadCellAt(scene, run, air).content, CellContent::kAir);
  EXPECT_TRUE(ComputeHasRecordAt(scene, run, air));
  EXPECT_LE(std::abs(ReadRecordCurvatureAt(scene, run, air, kCellWidth) * kCellWidth), curvature_bound);
}

// A box whose walls are the grid edge: 16 x 16 x 16 cells (0.8 m), liquid below 0.4 m, sheets on the four sides and
// the floor. The deep wall cell is no surface cell, the stage does not fail (the two predicates agree on every cell: no
// kInternalFault), and the wall column reads the curvature of the flat surface. With the edges open (no solid) the
// deep wall cell is a surface cell.
TEST(LiquidSurfaceAtClosedWalls, BoxOnTheGridEdge_DeepWallCellIsNoSurfaceCell_OpenEdgeIsOne) {
  const contact::DomainBox walls = {
      .low_corner = {.x = 0.0, .y = 0.0, .z = 0.0},
      .high_corner = {.x = 0.8, .y = 0.8, .z = 0.8},
  };
  const auto is_liquid = [](Vec3 position) {
    return position.z < 0.4;
  };
  const std::unique_ptr<LiquidBoxScene> closed = BuildLiquidBoxScene({.x = 16, .y = 16, .z = 16}, walls, is_liquid);
  ASSERT_NE(closed, nullptr);
  const SurfaceRun closed_run = BuildSurfaceRun(*closed);
  CheckClosedWallBox(
      *closed,
      closed_run,
      {.x = 0.025, .y = 0.025, .z = 0.0},
      {.x = 0.425, .y = 0.425, .z = 0.0},
      kCurvatureTolerance
  );

  const std::unique_ptr<LiquidBoxScene> open =
      BuildLiquidBoxScene({.x = 16, .y = 16, .z = 16}, std::nullopt, is_liquid);
  ASSERT_NE(open, nullptr);
  const SurfaceRun open_run = BuildSurfaceRun(*open);
  ASSERT_TRUE(open_run.has_geometry) << "error " << static_cast<int>(open_run.error);
  const CellGeometry deep_at_open_edge = ReadCellAt(*open, open_run, {.x = 0.025, .y = 0.425, .z = 0.175});
  EXPECT_EQ(deep_at_open_edge.content, CellContent::kLiquid);
  EXPECT_TRUE(deep_at_open_edge.has_surface_curvature) << "at an open edge the deep wall cell is a surface cell";
  EXPECT_TRUE(ComputeHasRecordAt(*open, open_run, {.x = 0.025, .y = 0.425, .z = 0.175}));
}

// A box whose walls are a solid inside the grid (Ruling 87): 24 x 24 x 16 cells, sheets 4 cells in from the grid edge
// on the four sides, liquid below 0.4 m in the box and dry cells beyond the sheets. The face piece closed by a sheet
// is a wall for the cell beside it, as a closed grid edge is: the deep wall cell is no surface cell and no curvature
// cell, the stage does not fail with kSurfaceDirectionUnclear or kInternalFault, and the wall column reads the
// curvature of the flat surface (0).
TEST(LiquidSurfaceAtClosedWalls, BoxWithSolidWallsInsideTheGrid_DeepWallCellIsNoSurfaceCell) {
  const contact::DomainBox walls = {
      .low_corner = {.x = 0.2, .y = 0.2, .z = 0.0},
      .high_corner = {.x = 1.0, .y = 1.0, .z = 0.8},
  };
  const auto is_liquid = [](Vec3 position) {
    const bool is_in_box = position.x > 0.2 && position.x < 1.0 && position.y > 0.2 && position.y < 1.0;
    return is_in_box && position.z < 0.4;
  };
  const std::unique_ptr<LiquidBoxScene> box_scene = BuildLiquidBoxScene({.x = 24, .y = 24, .z = 16}, walls, is_liquid);
  ASSERT_NE(box_scene, nullptr);
  const SurfaceRun run = BuildSurfaceRun(*box_scene);
  CheckClosedWallBox(
      *box_scene,
      run,
      {.x = 0.225, .y = 0.225, .z = 0.0},
      {.x = 0.625, .y = 0.625, .z = 0.0},
      kCurvatureTolerance
  );
  // The dry cell beyond the sheet is air for no liquid cell: it is no cell of the box's liquid.
  EXPECT_EQ(ReadCellAt(*box_scene, run, {.x = 0.175, .y = 0.625, .z = 0.175}).content, CellContent::kAir);
}

// A solid wall that begins in the near half or the far half of the cell beside the liquid (the walls of the box are a
// solid beyond them: a solid distance that is 0 on the wall): 24 x 24 x 16 cells, liquid below 0.4 m in the box, the
// box's sides `wall_depth` widths into the cells just outside the liquid cells at 0.2 m and 1.0 m (the wall at 0.25 w:
// the centre of that cell is inside the solid, its face toward the liquid is open; at 0.75 w: the centre is outside,
// the cell holds liquid particles up to the wall). The cell across the wall's face is no air for the liquid beside it,
// so the stage does not fail with kSurfaceDirectionUnclear, the deep wall cell is no surface cell and no curvature
// cell, and the top cells of the wall column read a curvature near 0: not exactly 0, since the lattice of particles
// does not lie symmetric about a wall at a quarter or three quarters of a cell (measured, printed).
TEST(LiquidSurfaceAtClosedWalls, SolidWallInTheNearOrFarHalfOfTheNextCell_NoSurfaceCellAtDepth) {
  constexpr double kCurvatureBound = 0.15;  // 1/w: measured 0.01 to 0.13 (the corner, with two walls, reads most).
  for (const double wall_depth : {0.25, 0.75}) {
    const double wall_offset = wall_depth * kCellWidth;
    const contact::DomainBox walls = {
        .low_corner = {.x = 0.2 - wall_offset, .y = 0.2 - wall_offset, .z = 0.0},
        .high_corner = {.x = 1.0 + wall_offset, .y = 1.0 + wall_offset, .z = 0.8},
    };
    // A particle on a wall plane (the lattice has one there at both depths) is left out, and rounding must not decide.
    constexpr double kOnPlaneTolerance = 1e-9;  // m.
    const auto is_liquid = [&walls](Vec3 position) {
      const bool is_in_box = position.x > walls.low_corner.x + kOnPlaneTolerance
          && position.x < walls.high_corner.x - kOnPlaneTolerance && position.y > walls.low_corner.y + kOnPlaneTolerance
          && position.y < walls.high_corner.y - kOnPlaneTolerance;
      return is_in_box && position.z < 0.4;
    };
    const std::unique_ptr<LiquidBoxScene> box_scene =
        BuildLiquidBoxScene({.x = 24, .y = 24, .z = 16}, walls, is_liquid, SolidKind::kSolidWalls);
    ASSERT_NE(box_scene, nullptr) << wall_depth;
    const SurfaceRun run = BuildSurfaceRun(*box_scene);
    ASSERT_TRUE(run.has_geometry) << "wall at " << wall_depth << " w, error " << static_cast<int>(run.error);
    CheckClosedWallBox(
        *box_scene,
        run,
        {.x = 0.225, .y = 0.225, .z = 0.0},
        {.x = 0.625, .y = 0.625, .z = 0.0},
        kCurvatureBound
    );
    std::cout << "wall at " << wall_depth << " w: curvature x w of the wall column's top cell "
              << ReadCellAt(*box_scene, run, {.x = 0.225, .y = 0.625, .z = 0.375}).surface_curvature * kCellWidth
              << ", of the corner's "
              << ReadCellAt(*box_scene, run, {.x = 0.225, .y = 0.225, .z = 0.375}).surface_curvature * kCellWidth
              << ", of the air cell above the wall column "
              << ReadRecordCurvatureAt(*box_scene, run, {.x = 0.225, .y = 0.625, .z = 0.425}, kCellWidth) * kCellWidth
              << "\n";
    // The deep cells one and two cells in from the wall column are no surface cells either.
    for (const double x : {0.275, 0.325}) {
      EXPECT_FALSE(ReadCellAt(*box_scene, run, {.x = x, .y = 0.625, .z = 0.175}).has_surface_curvature) << x;
    }
  }
}

// The same at a closed grid edge: 16 x 16 x 16 cells, the box's sides `wall_depth` = 0.25 and 0.75 widths into the
// outermost cells (the solid fills the part of those cells beyond the wall). The wall at 0.25 w leaves the centre of
// the outermost cell inside the solid, with its face toward the liquid open and the grid edge beyond it closed by the
// solid; the mirror finds the wall at the solid's zero, not at the edge.
TEST(LiquidSurfaceAtClosedWalls, SolidWallInTheOutermostCellOfTheGrid_NoSurfaceCellAtDepth) {
  constexpr double kCurvatureBound = 0.15;  // 1/w: measured below 0.13 in the box beside the grid's interior.
  constexpr double kOnPlaneTolerance = 1e-9;  // m: a particle on a wall plane is left out.
  for (const double wall_depth : {0.25, 0.75}) {
    const double wall_offset = wall_depth * kCellWidth;
    const contact::DomainBox walls = {
        .low_corner = {.x = 0.05 - wall_offset, .y = 0.05 - wall_offset, .z = 0.0},
        .high_corner = {.x = 0.75 + wall_offset, .y = 0.75 + wall_offset, .z = 0.8},
    };
    const auto is_liquid = [&walls](Vec3 position) {
      const bool is_in_box = position.x > walls.low_corner.x + kOnPlaneTolerance
          && position.x < walls.high_corner.x - kOnPlaneTolerance && position.y > walls.low_corner.y + kOnPlaneTolerance
          && position.y < walls.high_corner.y - kOnPlaneTolerance;
      return is_in_box && position.z < 0.4;
    };
    const std::unique_ptr<LiquidBoxScene> box_scene =
        BuildLiquidBoxScene({.x = 16, .y = 16, .z = 16}, walls, is_liquid, SolidKind::kSolidWalls);
    ASSERT_NE(box_scene, nullptr) << wall_depth;
    const SurfaceRun run = BuildSurfaceRun(*box_scene);
    ASSERT_TRUE(run.has_geometry) << "wall at " << wall_depth << " w, error " << static_cast<int>(run.error);
    CheckClosedWallBox(
        *box_scene,
        run,
        {.x = 0.075, .y = 0.075, .z = 0.0},
        {.x = 0.425, .y = 0.425, .z = 0.0},
        kCurvatureBound
    );
  }
}

// The surface tension on a free surface that is tilted where it meets a wall (the mirror imposes a 90 degree contact
// angle): a box of 16 x 8 x 12 cells under the plane z = 0.4 m + s (x - 0.4 m), s = 0.1 and 0.25, the liquid the
// lattice particles below it, the sheets on the four sides and the floor. The exact curvature is 0. Measured in C++:
// the curvature times w of the highest surface cell of the column (the liquid cell under the surface) in the columns 0,
// 1, 2, 4 and 8 from the wall on the low x side, at y = 0.175 m, is printed. The model of the design (Python, the
// liquid cell chosen by its own rule) gave -0.049, -0.010, +0.015, -0.045, -0.035 for s = 0.1 and -0.129, -0.094,
// -0.021, -0.003, -0.003 for s = 0.25; the figures of the stage can differ from it by the cell chosen. The bound here,
// 0.15 w, is a record of the size of the error of the imposed angle (the unmirrored smoothing reads +0.5 to +0.7 w at
// the wall), not a value to the digit.
TEST(LiquidSurfaceAtClosedWalls, TiltedSurfaceAtAWall_CurvatureStaysBelowTheContactAngleError) {
  const contact::DomainBox walls = {
      .low_corner = {.x = 0.0, .y = 0.0, .z = 0.0},
      .high_corner = {.x = 0.8, .y = 0.4, .z = 0.6},
  };
  constexpr double kPlaneHeightAtTheMiddle = 0.4;  // m, at x = 0.4 m.
  // The curvature times w of the surface cells of the wall columns stays below this bound.
  constexpr double kRecordedBound = 0.15;
  for (const double slope : {0.1, 0.25}) {
    const auto is_liquid = [slope](Vec3 position) {
      return position.z < kPlaneHeightAtTheMiddle + (slope * (position.x - 0.4));
    };
    const std::unique_ptr<LiquidBoxScene> box_scene = BuildLiquidBoxScene({.x = 16, .y = 8, .z = 12}, walls, is_liquid);
    ASSERT_NE(box_scene, nullptr) << slope;
    const SurfaceRun run = BuildSurfaceRun(*box_scene);
    ASSERT_TRUE(run.has_geometry) << slope << " error " << static_cast<int>(run.error);
    const grid::GridTables tables = box_scene->test_grid.grid.tables(RunOn::kCpu);
    std::cout << "tilted surface, slope " << slope
              << ", curvature x w of the surface cell under the surface, columns 0,"
              << " 1, 2, 4, 8:";
    for (const int column : {0, 1, 2, 4, 8}) {
      const double x = (static_cast<double>(column) + 0.5) * kCellWidth;
      constexpr double kY =
          0.175;  // m, column 3 of y: 3.5 widths from the low y wall, so y is mirrored too (flat in y).
      double top_curvature = std::nan("");
      double top_height = -1.0;
      for (const DistancesAtCurvaturePoints& record : run.distances.around_surface_cells) {
        const Vec3 centre = grid::ComputeCellCenter(tables, record.cell_index);
        const CellGeometry cell = run.geometry.cells->data()[record.cell_index.value];
        const bool is_in_column = std::abs(centre.x - x) < 1e-9 && std::abs(centre.y - kY) < 1e-9;
        if (is_in_column && cell.content == CellContent::kLiquid && cell.has_surface_curvature
            && centre.z > top_height) {
          top_height = centre.z;
          top_curvature = cell.surface_curvature;
        }
      }
      ASSERT_FALSE(std::isnan(top_curvature)) << "slope " << slope << " column " << column;
      std::cout << " " << top_curvature * kCellWidth;
      EXPECT_LE(std::abs(top_curvature * kCellWidth), kRecordedBound) << "slope " << slope << " column " << column;
    }
    std::cout << "\n";
  }
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::pressure
