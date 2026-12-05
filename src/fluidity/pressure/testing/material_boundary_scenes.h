// Test-only: the scenes of FindMaterialBoundaries that its shape test, its every-thread-order test, its GPU test and
// its no-GPU test share.
//
// Purpose: give every test of FindMaterialBoundaries the same few scenes of two liquids, built on the CPU or on the GPU
//   from the same functions of position.
//
// Idea: a scene is a grid, the three distance fields of two liquids that do not mix (both together, the low material,
//   the high material), the geometry of the try that FindLiquidSurface wrote from the all-liquids field, and buffers.
//   A layered case is water below a height and oil above it; a sphere case is a sphere of oil in water. The fields are
//   exact functions of position (BuildSurfaceFromFunction, BuildOneMaterialSurfaceFromFunction), so a test knows the
//   crossed pieces and their shares from the cell centres alone. The geometry is always written on the CPU. A GPU scene
//   builds its grid on the GPU, copies the two material fields' centre distances and curvature records to GPU memory,
//   and copies the geometry arrays into buffers on the GPU, so both processors read the same values. ReadBoundaryList
//   copies the list a call wrote to the CPU from either processor. BuildBoundaryCall gives the CPU call of the per-item
//   steps for the replay of a launch.
//   Example: the case "LayeredBoxFlat" is a box of 8 x 8 x 16 cells of 0.05 m, water below z = 0.2375 m and oil above
//   it: the 64 pieces between the cells with centre z = 0.225 m and 0.275 m are crossed.
//
// Words:
//   case   the choices that make a scene: the grid, the shape of the boundary and what the call is given
//   scene  the grid, the arrays and the buffers of one case on one processor
// Owns:    kBoundarySurfaceTension, kBoundaryStepTry, kBoxWidth, Sphere, kDropRadius, kDropCentre, kDrop, kStepSphere,
//          kSmallSphere, ComputeRadiusAbout, ComputeDistanceInsideLiquid, ComputeDistanceToWaterAroundSphere,
//          ComputeDistanceToOilSphere, SceneFunctions, BoundaryGridKind, BoundaryShape, BoundaryBlocker,
//          BoundaryCorruption, BoundaryCase, BuildBoundaryCases, BuildFailingBoundaryCases, BoundaryScene,
//          BuildBoundaryScene, BuildLayeredScene, BuildSphereScene, BuildDropScene, BuildSceneFromFunctions,
//          BuildLayeredBoxGrid, BuildLayeredTwoSizeLevelGrid, BuildDropBoxGrid, BuildDropTwoSizeLevelGrid,
//          ReadBoundaryList, BuildBoundaryCall
// Uses:    CPU-only guard (base/cpu_only.h), RunOn, TestGrid, SurfaceArrays, SolidArrays, PressureBuffersHeld
//          (pressure/testing/pressure_scenes.h), MaterialBoundaryInputs (pressure/material_boundary.h),
//          MaterialBoundaryCall (pressure/material_boundary_steps.h), MaterialBoundary
//          (pressure/pressure_equation_types.h), GeometrySnapshot (pressure/geometry_snapshot.h),
//          DistancesAtCurvaturePoints (pressure/surface_tension.h), PressureFailure
// Implementation uses: BuildBoxGrid, BuildTwoLevelGrid, BuildSurfaceFromFunction, BuildTwoLiquidSurfaces,
//          BuildOneMaterialSurfaceFromFunction, BuildSolidFromFunction, BuildHeldPressureBuffers
//          (pressure/testing/pressure_scenes.h), FindLiquidSurface (pressure/liquid_surface.h)
// Used by: the tests of FindMaterialBoundaries (the library fluidity_pressure_test_support), never the library itself
// Read:    docs/method-paper/fluidity-method.typ <sec-liquid-surface>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/pressure/liquid_surface.h"
#include "fluidity/pressure/material_boundary.h"
#include "fluidity/pressure/material_boundary_steps.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/surface_tension.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {

inline constexpr double kBoundarySurfaceTension = 0.03;  // N/m, between the two liquids.
inline constexpr std::uint64_t kBoundaryStepTry = 5;  // The step_try of the geometry of every scene.
inline constexpr double kBoxWidth = 0.4;  // m, x and y of the closed box of the layered scenes.

// A sphere of oil in water, whose water field is R - r and whose oil field is r - R: the boundary distance is R - r,
// positive inside the sphere.
struct Sphere {
  Vec3 centre{};  // m.
  double radius = 0;  // m.
};

// The oil drop of the drop grids: R 8 cell widths of 0.0125 m.
inline constexpr double kDropRadius = 0.1;  // m.
inline constexpr Vec3 kDropCentre = {.x = 0.15, .y = 0.15, .z = 0.2};  // m.
inline constexpr Sphere kDrop = {.centre = kDropCentre, .radius = kDropRadius};

// The oil sphere of the size step: it crosses the size steps at z = 0.1 m and z = 0.4 m of the layered grid of two size
// levels, at the bottom and the top of the sphere.
inline constexpr Sphere kStepSphere = {.centre = {.x = 0.2, .y = 0.2, .z = 0.25}, .radius = 0.18};

// The small oil sphere of the least-share test, on cells of 0.1 m.
inline constexpr Sphere kSmallSphere = {.centre = {.x = 0.13, .y = 0.15, .z = 0.15}, .radius = 0.079};

// The distance from `position` to the centre of `sphere`, m.
double ComputeRadiusAbout(const Sphere& sphere, Vec3 position);

// Liquid everywhere: -1 m. The all-liquids field of the sphere scenes.
double ComputeDistanceInsideLiquid(Vec3 position, const void* context);

// The two material fields of a sphere passed as the context (a pointer to a Sphere): the water's R - r and the oil's
// r - R, in m.
double ComputeDistanceToWaterAroundSphere(Vec3 position, const void* context);
double ComputeDistanceToOilSphere(Vec3 position, const void* context);

// The three fields of a scene, each a function of position as BuildSurfaceFromFunction takes it.
struct SceneFunctions {
  SurfaceDistanceFunction distance_to_all_liquids = nullptr;
  SurfaceDistanceFunction distance_to_water = nullptr;  // Material 0.
  SurfaceDistanceFunction distance_to_oil = nullptr;  // Material 1.
  // The distance to the solids, m, negative inside a solid. Null: no solid anywhere (+1 m).
  SurfaceDistanceFunction distance_to_solid = nullptr;
};

// Which grid a case is built on.
enum class BoundaryGridKind : std::uint8_t {
  kLayeredBox,  // BuildLayeredBoxGrid: 8 x 8 x 16 cells of 0.05 m, 1,024 cells.
  // BuildLayeredTwoSizeLevelGrid: 4 x 4 x 8 big cells of 0.1 m, the part [0, 0.4)^2 x [0.1, 0.4) split into cells of
  // 0.05 m: 464 cells.
  kLayeredTwoSizeLevels,
  kDropBox,  // BuildDropBoxGrid: 24 x 24 x 32 cells of 0.0125 m, 18,432 cells.
  kDropTwoSizeLevels,  // BuildDropTwoSizeLevelGrid: 9,304 cells of 0.025 m and 0.0125 m.
  kSmallCellBox,  // 4 x 4 x 4 cells of 0.1 m, 64 cells.
};

// The shape of the boundary.
enum class BoundaryShape : std::uint8_t {
  kLayered,  // Water below BoundaryCase::boundary_height, oil from there to BoundaryCase::top_height.
  kSphere,  // Oil inside BoundaryCase::sphere, water outside.
};

// What a case puts between the liquids besides the boundary, so that a piece whose two cells hold one material each is
// still not a piece between two liquids. Each is a case on the layered box grid of one size level (8 x 8 x 16 cells of
// 0.05 m, cell centres at z = 0.025 m + 0.05 m x k).
enum class BoundaryBlocker : std::uint8_t {
  kNone,
  // A thin solid plate, 0.01 m thick, centred on z = 0.25 m, on the faces between the water cells at z = 0.225 m and
  // the oil cells at z = 0.275 m (the boundary is at z = 0.2375 m): both cells are liquid and every piece is closed
  // (open area 0), so its ends are kLiquidToSolid. Only the ends rule rejects it.
  kThinSolidOnTheBoundaryFaces,
  // A layer of solid cells, z from 0.25 m to 0.30 m (centre 0.275 m; the solid reaches 0.01 m beyond), under the oil
  // cells at z = 0.325 m, with the boundary at z = 0.3125 m: the solid cells are inside the water's field (distance
  // -0.0375 m; the particle fields do not see solids), so their boundary distance has the sign change against the oil
  // cells above, and both hold one material each. Their pieces are kLiquidToSolid.
  kSolidCellsHoldingWater,
  // Air cells under the oil cells: every cell below z = 0.25 m is air for the all-liquids field, yet the water's field
  // is z - 0.2375 m there (-0.0125 m at the cells z = 0.225 m), and the oil above has 0.2375 m - z. The pieces between
  // the air cells at z = 0.225 m and the oil cells at z = 0.275 m are open and kLiquidToAir.
  kAirCellsHoldingWater,
};

// What a failing case does to the scene before the call.
enum class BoundaryCorruption : std::uint8_t {
  kNone,
  // The low material's centre distance is NaN at every cell whose place is 5 modulo 211: every piece between two liquid
  // cells that touches one of them fails with kNotFinite, in many places of the grid.
  kNotFiniteCentres,
};

// The choices of one scene.
struct BoundaryCase {
  std::string name;
  BoundaryGridKind grid_kind = BoundaryGridKind::kLayeredBox;
  BoundaryShape shape = BoundaryShape::kLayered;
  double boundary_height = 0.2375;  // m, world, for kLayered.
  double top_height = 0.6;  // m, world, for kLayered.
  Sphere sphere = kDrop;  // For kSphere.
  double surface_tension = kBoundarySurfaceTension;  // N/m, given to the call. 0 skips the curvature.
  BoundaryCorruption corruption = BoundaryCorruption::kNone;
  // Only on kLayered cases of the layered box grid: the solid or the fields that the blocker adds to the scene.
  BoundaryBlocker blocker = BoundaryBlocker::kNone;
  // The case has no crossed piece: the call succeeds with an empty list.
  bool has_no_crossed_piece = false;
  // The case has crossed pieces in more than one thread block of a launch over the face places of its grid (256
  // threads each): a test requires it, so a compaction that kept the pieces of one thread block, or lost their order
  // across thread blocks, gives another list.
  bool has_crossed_pieces_in_several_thread_blocks = false;
};

// The cases whose call succeeds: layered boxes and spheres on the grids of one size level and of two size levels, with
// and without surface tension, a case whose share is raised, a case without a crossed piece and the three cases of a
// BoundaryBlocker, whose pieces are not between two liquids (no crossed piece).
std::vector<BoundaryCase> BuildBoundaryCases();

// The cases whose call fails (each has the corruption of its name).
std::vector<BoundaryCase> BuildFailingBoundaryCases();

// A case built on one processor. Held through a pointer, since the arrays point into each other and must not move.
struct BoundaryScene {
  explicit BoundaryScene(grid::TestGrid moved_test_grid) : test_grid(std::move(moved_test_grid)) {
  }

  GeometrySnapshot geometry;  // Pointers into `held`; written once the buffers hold the try.
  grid::TestGrid test_grid;  // The grid built on the CPU.
  SurfaceArrays all_liquids;  // Both liquids together.
  SurfaceArrays low_material;  // Material 0, on the CPU.
  SurfaceArrays high_material;  // Material 1, on the CPU.
  SolidArrays solids;
  PressureBuffersHeld held;  // The buffers of the call, on `run_on`.
  RunOn run_on = RunOn::kCpu;
  // A GPU scene only; empty or unused in a CPU scene.
  std::optional<grid::TestGrid> gpu_grid = std::nullopt;  // The grid built on the GPU.
  PressureBuffersHeld cpu_held = PressureBuffersHeld();  // The CPU buffers FindLiquidSurface wrote the geometry in.
  Buffer<double> gpu_low_centre_distances;
  Buffer<double> gpu_high_centre_distances;
  Buffer<DistancesAtCurvaturePoints> gpu_low_around_surface_cells;
  Buffer<DistancesAtCurvaturePoints> gpu_high_around_surface_cells;
  std::size_t gpu_low_around_surface_cell_count =
      0;  // The records of the low material's field that the buffer above holds.
  std::size_t gpu_high_around_surface_cell_count = 0;

  // The grid of the run: on `run_on`.
  [[nodiscard]] const grid::StaggeredGrid& grid() const {
    return gpu_grid.has_value() ? gpu_grid->grid : test_grid.grid;
  }

  // The inputs of FindMaterialBoundaries over every block of the grid, on `run_on`.
  [[nodiscard]] MaterialBoundaryInputs inputs(double surface_tension) const;
};

// Builds the case's scene on `run_on`: the grid, the three fields from functions of position, the solid-free geometry
// of FindLiquidSurface on the CPU, the corruption of the case, and, for the GPU, the copies. The corruption is applied
// before the copies, so both processors read the same field.
// Fails: kRunOnCallFailed (a GPU without a GPU, from the grid, the memory or the buffers); the failure of the grid, the
//   arrays or the buffers, mapped to a PressureFailure.
std::expected<std::unique_ptr<BoundaryScene>, PressureFailure>
BuildBoundaryScene(RunOn run_on, const BoundaryCase& boundary_case);

// CPU scenes of the shape test: the grid is given, the result is null when a builder failed.
// Water below `boundary_height`, oil from there to `top_height`, from exact planes.
// `distance_to_solid` as in SceneFunctions: null for no solid.
std::unique_ptr<BoundaryScene> BuildLayeredScene(
    grid::TestGrid test_grid,
    double boundary_height,
    double top_height,
    SurfaceDistanceFunction distance_to_solid = nullptr
);
// A sphere of oil in water.
std::unique_ptr<BoundaryScene> BuildSphereScene(grid::TestGrid test_grid, const Sphere& sphere);
// The oil drop kDrop in water.
std::unique_ptr<BoundaryScene> BuildDropScene(grid::TestGrid test_grid);
// The scene of `functions` on `test_grid`; `context` is passed to all three. The two material fields carry curvature
// points.
std::unique_ptr<BoundaryScene>
BuildSceneFromFunctions(grid::TestGrid test_grid, const SceneFunctions& functions, const void* context);

// The grids of the cases, on `run_on`.
std::expected<grid::TestGrid, grid::GridFailure> BuildLayeredBoxGrid(RunOn run_on);
std::expected<grid::TestGrid, grid::GridFailure> BuildLayeredTwoSizeLevelGrid(RunOn run_on);
std::expected<grid::TestGrid, grid::GridFailure> BuildDropBoxGrid(RunOn run_on);
std::expected<grid::TestGrid, grid::GridFailure> BuildDropTwoSizeLevelGrid(RunOn run_on);

// Copies the first `entry_count` entries of the boundary list of the scene's buffers to the CPU, from either processor.
// Fails: the failure of the read, mapped to a PressureFailure.
std::expected<std::vector<MaterialBoundary>, PressureFailure>
ReadBoundaryList(const BoundaryScene& scene, std::size_t entry_count);

// The CPU call of the per-item steps over every block of a CPU scene: its arrays are the scene's own, read only.
// Requires: the scene is on the CPU.
MaterialBoundaryCall BuildBoundaryCall(const BoundaryScene& scene, double surface_tension);

}  // namespace fluidity::pressure
