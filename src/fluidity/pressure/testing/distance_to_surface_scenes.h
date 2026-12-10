// Test-only: the scenes of the distance to the liquid surface that its every-thread-order test, its GPU test and its
// no-GPU test share.
//
// Purpose: give every test of the GPU half of ComputeDistanceToSurface the same few grids, with the same particles,
//   buffers and inputs, built on the CPU or on the GPU, and the arrays the replay of a GPU launch needs on the CPU.
//
// Idea: a case names a grid (a box of cells, a box of two size levels or one of the random grids of four size levels),
//   the height below which every cell holds eight particles of material 0, the counted materials, the field asked for
//   and the surface tension. A scene is the grid of that case on one processor with its particles in one open try,
//   grouped, and the buffers the call writes. A GPU scene builds the grid and the particles on the GPU from the same
//   cells as the CPU scene, so the two scenes hold the same particles. ReadDistanceFields copies the fields a call
//   wrote to the CPU, from either processor. BuildReplayCall gives the CPU call of the per-item steps for the replay of
//   a launch, with arrays of its own that start at zero, and the curvature rule worked out here from the case, not by
//   ComputeDistanceToSurface, so a replay checks that function's own set-up too.
//   Example: the case "BoxAllLiquidsWithTension" is a box of 8 x 8 x 8 cells of 0.05 m with particles in every cell
//   whose centre is below 0.2 m: 4 layers of 64 cells, so 256 cells and 2,048 particles; its curvature cells are the
//   liquid cells that touch air or the edge of the grid and the air cells that touch liquid. The cases of
//   BuildDropDistanceCases put the particles in drops instead of below a height, in boxes of cells of 1 mm, so that
//   the points of an air cell beside the one-material drop lie beyond 2 cell widths of the surface, where the cap of
//   the curvature points (3 cell widths) and the cap of the other points (2 cell widths) differ.
//
// Words:
//   case   the choices that make a scene: the grid, the liquid, the counted materials and the field
//   scene  the grid, the particles and the buffers of one case on one processor
// Owns:    DistanceGridKind, DistanceCase, BuildDistanceCases, BuildDropDistanceCases, DistanceScene,
//          BuildDistanceScene, BuildDistanceInputs, DistanceFieldsOnCpu, ReadDistanceFields, ReplayCall,
//          BuildReplayCall, BuildMomentsByScan, ComputeSmoothedDistanceByScan, ReferenceAxisWalls, ReferenceWallBox,
//          FindWallBoxByScan, ComputeMirroredSmoothedDistanceByScan
// Uses:    CPU-only guard (base/cpu_only.h), RunOn, TestGrid, CellEighthParticles, PressureBuffersHeld
//          (pressure/testing/pressure_scenes.h), SurfaceDistanceInputs, SurfaceDistances (pressure/liquid_surface.h),
//          DistanceToSurfaceCall (pressure/distance_to_surface_steps.h), DistancesAtCurvaturePoints
//          (pressure/surface_tension.h), PressureFailure, PressureBuffers
// Implementation uses: BuildBoxGrid, BuildTwoLevelGrid, BuildCellEighthParticles, BuildHeldPressureBuffers
//          (pressure/testing/pressure_scenes.h), FindRandomGridsWithCheckers, BuildTestGrid
//          (grid/testing/grid_support.h), BuildFieldsToRead (particles/particle_fields.h)
// Used by: the tests of the distance to the surface (the library fluidity_pressure_test_support), never the library
//          itself
// Read:    docs/method-paper/fluidity-method.typ <sec-liquid-surface>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/pressure/distance_to_surface_steps.h"
#include "fluidity/pressure/liquid_surface.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/smoothed_distance_math.h"
#include "fluidity/pressure/surface_tension.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {

// Which grid a case is built on.
enum class DistanceGridKind : std::uint8_t {
  // BuildBoxGrid: DistanceCase::box_cell_counts cells (8 x 8 x 8 unless the case says otherwise) of
  // DistanceCase::box_cell_width from the origin, of one size level.
  kBox,
  // BuildTwoLevelGrid: big cells of 0.2 m, 4 x 4 x 4 of them from {-0.4, -0.4, -0.4} m, the 8 with centres at -0.1 and
  // 0.1 m on each axis split into cells of 0.1 m.
  kTwoSizeLevels,
  // BuildTwoLevelGrid: a column of 1 x 1 x 8 big cells of 0.1 m from the origin, in two root blocks (cells 0 to 3
  // and 4 to 7 in z). The big cell 4, z in [0.4, 0.5) m, is split into cells of 0.05 m. With z_limit 0.4 m only the
  // big cells 0 to 3 hold particles, so the nearest particles of the small cells are in the other root block: the
  // case of ParticleBeyondTheDesignNeighbourhood_IsStillFound.
  kSplitBesideParticles,
  kRandom,  // One of the random grids of four size levels (grid::FindRandomGridsWithCheckers), by random_grid_index.
};

// The choices of one scene.
struct DistanceCase {
  std::string name;
  DistanceGridKind grid_kind = DistanceGridKind::kBox;
  std::size_t random_grid_index = 0;  // Which random grid, for kRandom.
  double box_cell_width = 0.05;  // m. The width of the cells of a kBox grid.
  grid::CellCoord box_cell_counts = {.x = 8, .y = 8, .z = 8};  // The cells of a kBox grid on each axis; multiples of 4.
  double z_limit = 0;  // m. Every active cell whose centre is below this holds 8 particles of material 0.
  std::vector<std::uint8_t> material_is_counted;  // One entry for each of the scene's materials.
  std::uint32_t material_index = kAllLiquidMaterials;  // The field asked for.
  double surface_tension_max = 0;  // N/m.
  double particle_radius_in_cell_widths = 0.5;
  // The fewest cells with a negative centre distance, and the fewest curvature records with surface tension, that a
  // test of the case expects: a scene in which nothing is written would match a GPU half that writes nothing.
  std::size_t liquid_cells_at_least = 9;
  // When not empty, z_limit is not read: every active cell whose centre is inside one of these drops holds the 8
  // particles.
  std::vector<DropShape> drops;
  // The jitter of the particles' places (BuildCellEighthParticles); amplitude 0 is the lattice of 2 x 2 x 2 per cell.
  EighthJitter particle_jitter = {};
  // When given, the particles at or above its height go to material 1 (with its density) and the others stay material
  // 0's: z_limit still decides which cells hold particles.
  std::optional<MaterialSplit> material_split = std::nullopt;
  // true: the solid of the scene is the walls of an open-top box on the sides and the floor of a kBox grid, sheets on
  // the grid edge (DistanceToOpenTopBox), the top edge open. false: no solid, every face open.
  bool has_closed_box = false;
};

// The cases of the tests: a box with every liquid counted and with one material, a box with no counted material, two
// size levels with and without surface tension, two random grids of four size levels, one for each field, a
// split cell beside the particles of another root block, a box in the walls of an open-top box (has_closed_box), and a
// box of jittered particles with no surface tension and one with it, both in the walls of an open-top box (the last
// case is the one with it).
std::vector<DistanceCase> BuildDistanceCases();

// The cases of the drops of the curvature at the crossing: a drop of 8 cell widths radius in 20 x 20 x 20 cells of 1 mm
// with every liquid counted, the same drop with one material (the cells near the surface), and two such drops whose
// surfaces are 1 cell width apart in 40 x 20 x 20 cells. All have surface tension. They are large (125 and 250 cell
// blocks), so only the GPU test of the distance runs them.
std::vector<DistanceCase> BuildDropDistanceCases();

// A case built on one processor. Held through a pointer, since the grid, the particles and the buffers point into each
// other and must not move.
struct DistanceScene {
  DistanceCase distance_case;
  std::optional<grid::TestGrid> cpu_grid;  // The grid built on the CPU by the scene; empty for a random grid.
  std::optional<grid::TestGrid> gpu_grid;  // The grid built on the GPU by the scene; empty for a CPU scene.
  const grid::StaggeredGrid* grid = nullptr;  // The grid of the run: on `run_on`.
  const grid::StaggeredGrid* grid_on_cpu = nullptr;  // The same grid built on the CPU.
  // Declared after the grids, which it was built from, so it is destroyed first. Never null in a built scene.
  std::unique_ptr<CellEighthParticles> eighths;
  PressureBuffersHeld held;
  RunOn run_on = RunOn::kCpu;
  // The solid the call is given: the corner distances of the case's solid, built on the CPU, and their copy in the
  // memory of the run when it is a GPU one. Only the corner distances are read by the distance call.
  SolidArrays solid_on_cpu;
  std::unique_ptr<RunMemory> gpu_solid_memory;  // Declared before the values that are pieces of it.
  grid::CornerValues<double> gpu_solid_distances;
};

// Builds the grid of `distance_case` on `run_on`, 8 particles of material 0 in each cell below the height, two liquid
// materials, and buffers for the grid's blocks with two one-material fields.
// Fails: kRunOnCallFailed (a GPU without a GPU, from the grid or the buffers); the failure of the grid, the particles
//   or the buffers, mapped to a PressureFailure; kBadInput when the case's list of counted materials does not hold two
//   entries, or names a random grid that does not exist.
std::expected<std::unique_ptr<DistanceScene>, PressureFailure>
BuildDistanceScene(RunOn run_on, const DistanceCase& distance_case);

// The inputs of ComputeDistanceToSurface for `scene`, over every block of its grid.
SurfaceDistanceInputs BuildDistanceInputs(const DistanceScene& scene);

// The fields a call wrote, on the CPU: every corner place, every cell place of the range's blocks, and the curvature
// records.
struct DistanceFieldsOnCpu {
  std::vector<double> at_corners;  // m, one for each corner place of the grid.
  std::vector<double> at_centers;  // m, one for each cell place of the grid's blocks.
  std::vector<DistancesAtCurvaturePoints> around_surface_cells;  // As SurfaceDistances::around_surface_cells.
};

// Copies the arrays of `distances` to the CPU, from the processor of `buffers`. The records are read from the record
// buffer of the call's field (curvature_point_distances, or the entry of one_material_curvature_point_distances that
// around_surface_cells points into), whose first around_surface_cells.size() entries they are.
// Fails: the failure of a read, mapped to a PressureFailure; kInternalFault when the records point into no buffer of
//   `buffers`.
std::expected<DistanceFieldsOnCpu, PressureFailure>
ReadDistanceFields(const SurfaceDistances& distances, const PressureBuffers& buffers);

// The CPU call of the per-item steps for the replay of a launch, with the arrays it writes.
struct ReplayCall {
  std::vector<particles::ParticleFields> fields;  // One for each material, as the scene's try holds them.
  std::vector<std::uint8_t> is_read;
  std::vector<double> corner_distance;  // Start at 0.
  std::vector<double> centre_distance;  // Start at 0.
  std::vector<CellLiquidMoments> cell_liquid_moments;  // One for each cell place of the grid, start at 0.
  std::vector<double> corner_distance_to_solid;  // One for each corner place of the grid: the scene's solid.
  std::vector<DistancesAtCurvaturePoints> records;  // One for each cell place of the grid, start at 0.
  DistanceToSurfaceCall call;  // Points into the arrays above and into the scene.
};

// Builds the call of the steps for a CPU scene, over every block of its grid: the arrays of the counted materials, the
// mask of the materials the field reads, the largest radius from the width of size level 0, and the curvature rule of
// the case: none without surface tension, the liquid cells beside air and the air cells beside liquid for the
// all-liquids field, else the cells near the surface.
// Requires: the scene is on the CPU.
// Fails: the failure of BuildFieldsToRead, mapped to a PressureFailure.
std::expected<std::unique_ptr<ReplayCall>, PressureFailure> BuildReplayCall(const DistanceScene& scene);

// The liquid of the read particles in every cell place of the grid, from the definition: each particle of each read
// material goes to the cell place grid::FindCellAt gives at its exact position, with the volume (w_p / 2)^3 of its own
// size level and the moment volume x (position - cell centre). The particles are taken in array order, which is the
// order of the run of a cell place in the grouping, so each sum is the very double that the moments pass writes.
// `fields` holds one entry for each material and `is_read` one byte for each material, as DistanceToSurfaceCall; the
// result holds one entry for each cell place of the tables' blocks.
std::vector<CellLiquidMoments> BuildMomentsByScan(
    std::span<const particles::ParticleFields> fields,
    std::span<const std::uint8_t> is_read,
    const grid::GridTables& tables
);

// The smoothed particle distance at `point` (m, world) from the definition: every active cell place of the tables in
// ascending place, against `moments` as BuildMomentsByScan gives them, with the radius `smoothing_radius` (m). The sums
// are taken in place order, not in the order of the walk of ComputeSmoothedDistanceAt, so the two agree to rounding.
double ComputeSmoothedDistanceByScan(
    std::span<const CellLiquidMoments> moments,
    const grid::GridTables& tables,
    Vec3 point,
    double smoothing_radius
);

// The walls of a record on one axis, by the definition: the nearest wall plane below the record's cell centre and the
// nearest above it, each present when it lies within 4.5 widths of the record's cell.
struct ReferenceAxisWalls {
  bool has_low = false;
  bool has_high = false;
  double low = 0;  // m, world. Meaningful when has_low.
  double high = 0;  // m, world. Meaningful when has_high.
};

// The walls of a record on the three axes.
struct ReferenceWallBox {
  std::array<ReferenceAxisWalls, 3> axes;
};

// The wall box of the record of a cell centred at `record_centre` (m, world) with width `record_width` (m), from the
// wall planes the test knows: `wall_planes` holds, for each axis, the coordinates (m, world, any order) of every plane
// of a solid wall that spans the grid on the other two axes. On each axis the nearest plane below the centre and the
// nearest above it are taken when they are within 4.5 record widths (and 1e-9 m) of the centre, and a wall beyond them
// is never seen. It is the rule of the design, written from the planes, not from the solid distance.
ReferenceWallBox
FindWallBoxByScan(const std::array<std::vector<double>, 3>& wall_planes, Vec3 record_centre, double record_width);

// The smoothed particle distance at `point` (m, world) with the liquid mirrored across the walls of `box`, by brute
// force: the point is folded into the box by reflecting it across a wall it lies beyond until it is inside (a loop, not
// a formula); every active cell place of the tables in ascending place whose liquid centroid (from `moments`) lies in
// the box adds its volume times the weight at each of the centroid's images across the walls, the images listed by
// loops over the periods of the reflections of each axis (both walls: m + 2 k L and 2 low - m + 2 k L for every integer
// k that matters; one wall: m and 2 P - m; none: m). A cell whose centroid lies outside the box is skipped. The radius
// is `smoothing_radius` (m). With no wall it is ComputeSmoothedDistanceByScan.
double ComputeMirroredSmoothedDistanceByScan(
    std::span<const CellLiquidMoments> moments,
    const grid::GridTables& tables,
    Vec3 point,
    double smoothing_radius,
    const ReferenceWallBox& box
);

}  // namespace fluidity::pressure
