// Test-only: the scenes of FindLiquidSurface that its every-thread-order test, its GPU test and its no-GPU test share.
//
// Purpose: give every test of the GPU half of FindLiquidSurface the same few scenes, built on the CPU or on the GPU
//   from the same functions of position, and the call of the per-item steps that the replay of a launch needs on the
//   CPU.
//
// Idea: a case names a grid (a box of 8 x 8 x 8 cells or two size levels), the shape of the liquid (a plane, a sphere
//   or liquid everywhere), a solid (none, a half space, a slanted plane or a thin diagonal sheet), the solid velocity,
//   whether the call asks for the cell eighths and the open centres, the surface tension and the step duration. A scene
//   writes the distance to the liquid surface, the curvature records and the solid geometry on the CPU from those
//   functions (BuildSurfaceFromFunction, BuildSolidFromFunction), and a GPU scene copies the same bytes to GPU memory,
//   so both processors read the same arrays. ReadSurfaceFields copies the geometry a call wrote to the CPU, from either
//   processor. BuildSurfaceReplay gives the CPU call of the steps with arrays of its own that start at zero. The cases
//   of BuildSurfaceCases succeed; those of BuildFailingSurfaceCases each fail in another pass: a thin sheet that splits
//   cells (pass 1), a solid velocity that is not finite (pass 2), liquid everywhere with surface tension, whose edge
//   cells have no surface direction (pass 5), and a step longer than the limit surface tension allows.
//   Example: the case "BoxSphereHalfSpaceTension" is a box of 8 x 8 x 8 cells of 0.1 m, a liquid sphere of radius
//   0.28 m cut by the solid x < 0.15 m, with surface tension 0.0728 N/m: it has surface cells and a step limit.
//
// Words:
//   case   the choices that make a scene: the grid, the liquid, the solid and what the call asks for
//   scene  the grid, the arrays and the buffers of one case on one processor
// Owns:    SurfaceGridKind, SurfaceShape, SolidShape, SolidVelocity, SurfaceCase, BuildSurfaceCases,
//          BuildFailingSurfaceCases, SurfaceScene, BuildSurfaceScene, BuildSurfaceInputs, SurfaceFieldsOnCpu,
//          ViscousArrays, ReadSurfaceFields, SurfaceReplay, BuildSurfaceReplay
// Uses:    CPU-only guard (base/cpu_only.h), RunOn, TestGrid, SurfaceArrays, SolidArrays, PressureBuffersHeld
//          (pressure/testing/pressure_scenes.h), LiquidSurfaceInputs (pressure/liquid_surface.h), LiquidSurfaceCall
//          (pressure/liquid_surface_steps.h), CellGeometry, FacePieceGeometry (pressure/geometry_types.h),
//          CellEighthGeometry, FacePieceCentre (pressure/viscosity_geometry.h), DistancesAtCurvaturePoints
//          (pressure/surface_tension.h), PressureFailure, PressureBuffers
// Implementation uses: BuildBoxGrid, BuildTwoLevelGrid, BuildSurfaceFromFunction, BuildSolidFromFunction,
//          BuildHeldPressureBuffers (pressure/testing/pressure_scenes.h), BuildRunMemory (base/run_memory.h)
// Used by: the tests of FindLiquidSurface (the library fluidity_pressure_test_support), never the library itself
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
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/liquid_surface.h"
#include "fluidity/pressure/liquid_surface_steps.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/surface_tension.h"
#include "fluidity/pressure/testing/pressure_scenes.h"
#include "fluidity/pressure/viscosity_geometry.h"

namespace fluidity::pressure {

// Which grid a case is built on.
enum class SurfaceGridKind : std::uint8_t {
  kBox,  // BuildBoxGrid: 8 x 8 x 8 cells of 0.1 m from the origin, 8 cell blocks of one size level.
  // BuildTwoLevelGrid: big cells of 0.2 m, 4 x 4 x 4 of them from {-0.4, -0.4, -0.4} m, the 8 with centres at -0.1 and
  // 0.1 m on each axis split into cells of 0.1 m.
  kTwoSizeLevels,
};

// The shape of the liquid: the distance to its surface is negative inside.
enum class SurfaceShape : std::uint8_t {
  kPlane,  // Liquid below the plane z = SurfaceCase::plane_height.
  kSphere,  // Liquid inside the sphere of SurfaceCase::sphere_radius around SurfaceCase::sphere_centre.
  kEverywhereLiquid,  // The distance is -1 m at every point: no air anywhere, the grid edge is the surface.
};

// The solid, whose distance is negative inside it.
enum class SolidShape : std::uint8_t {
  kNone,  // The distance is +1 m at every point.
  kHalfSpace,  // The solid x < 0.15 m.
  kSlanted,  // The solid below a plane through height 0.4 x plane_height at (0.15, 0.25) m, slopes 0.3 along x and -0.2
             // along y.
  kDiagonalSheet,  // A sheet of thickness 0.02 m along x + y = 0.3 m, the same in every z.
};

// The velocity of the solid along +axis at every face place.
enum class SolidVelocity : std::uint8_t {
  kNone,  // 0 m/s everywhere (a null function).
  kSteady,  // 0.3 m/s along x, -0.2 m/s along y, 0.1 m/s along z.
  kNotFiniteBeyondHighX,  // Steady, except NaN at every face whose position has x above 0.55 m.
};

// The choices of one scene.
struct SurfaceCase {
  std::string name;
  SurfaceGridKind grid_kind = SurfaceGridKind::kBox;
  SurfaceShape surface_shape = SurfaceShape::kPlane;
  SolidShape solid_shape = SolidShape::kNone;
  SolidVelocity solid_velocity = SolidVelocity::kNone;
  bool has_viscous_ingredient = false;  // The call asks for the eighths and the open centres; the buffers hold them.
  double surface_tension_max = 0;  // N/m. Above 0 writes the curvature records and asks for the curvature.
  double step_duration = 0.01;  // s.
  double plane_height = 0.137;  // m, world, for kPlane, and the scale of the solid of kSlanted.
  Vec3 sphere_centre = {.x = 0.3, .y = 0.25, .z = 0.2};  // m, world, for kSphere.
  double sphere_radius = 0.28;  // m, for kSphere.
};

// The cases whose call succeeds: planes and spheres on both grids, with and without solid, tension and viscosity.
std::vector<SurfaceCase> BuildSurfaceCases();

// The cases whose call fails, each in another pass (the names say which).
std::vector<SurfaceCase> BuildFailingSurfaceCases();

// A case built on one processor. Held through a pointer, since the arrays point into each other and must not move.
struct SurfaceScene {
  SurfaceCase surface_case;
  std::optional<grid::TestGrid> cpu_grid;  // The grid built on the CPU.
  std::optional<grid::TestGrid> gpu_grid;  // The grid built on the GPU; empty for a CPU scene.
  const grid::StaggeredGrid* grid = nullptr;  // The grid of the run: on `run_on`.
  // The arrays written on the CPU from the functions of the case; a GPU scene copies them to the members below.
  SurfaceArrays surface_on_cpu;
  SolidArrays solids_on_cpu;
  // The GPU copies; unused in a CPU scene.
  Buffer<double> gpu_corner_distances;
  Buffer<double> gpu_centre_distances;
  Buffer<DistancesAtCurvaturePoints> gpu_curvature_records;
  std::unique_ptr<RunMemory> gpu_solid_memory;  // Declared before the values that are pieces of it.
  grid::CornerValues<double> gpu_solid_distances;
  grid::FaceValues<double> gpu_solid_velocities;
  std::size_t record_count = 0;  // The curvature records.
  PressureBuffersHeld held;
  RunOn run_on = RunOn::kCpu;
};

// Builds the grid of `surface_case` on `run_on`, the arrays from its functions, and buffers for the grid's blocks (with
// the viscous arrays when the case asks for them).
// Fails: kRunOnCallFailed (a GPU without a GPU, from the grid, the memory or the buffers); the failure of the grid,
//   the arrays or the buffers, mapped to a PressureFailure.
std::expected<std::unique_ptr<SurfaceScene>, PressureFailure>
BuildSurfaceScene(RunOn run_on, const SurfaceCase& surface_case);

// The inputs of FindLiquidSurface for `scene`, over every block of its grid, with step_try 7.
LiquidSurfaceInputs BuildSurfaceInputs(const SurfaceScene& scene);

// The geometry a call wrote, on the CPU: every cell place and every face place of the grid's blocks.
struct SurfaceFieldsOnCpu {
  std::vector<CellGeometry> cells;
  std::vector<FacePieceGeometry> face_pieces;
  std::vector<CellEighthGeometry> cell_eighths;  // Empty without a viscous ingredient.
  std::vector<FacePieceCentre> face_piece_centres;  // Empty without a viscous ingredient.
};

// Whether ReadSurfaceFields reads the cell eighths and the open centres: only a call with a viscous ingredient binds
// them.
enum class ViscousArrays : std::uint8_t {
  kLeaveOut,
  kRead,
};

// Copies the geometry arrays of `buffers` to the CPU, from the processor of `buffers`, for `block_count` blocks. The
// viscous arrays are read with ViscousArrays::kRead.
// Fails: the failure of a read, mapped to a PressureFailure.
std::expected<SurfaceFieldsOnCpu, PressureFailure>
ReadSurfaceFields(const PressureBuffers& buffers, std::uint32_t block_count, ViscousArrays viscous_arrays);

// The words of the fields as one list: the field words of every cell place, face place, eighth and open centre, in
// that order, so two outputs are equal exactly when their lists are.
std::vector<std::uint64_t> ToFieldWords(const SurfaceFieldsOnCpu& fields);

// The CPU call of the per-item steps for the replay of a launch, with the arrays it writes. All start at zero.
struct SurfaceReplay {
  std::vector<CellGeometry> cells;
  std::vector<FacePieceGeometry> face_pieces;
  std::vector<CellEighthGeometry> cell_eighths;
  std::vector<FacePieceCentre> face_piece_centres;
  LiquidSurfaceCall call;  // Points into the arrays above and into the CPU arrays of the scene.
  CurvatureCall curvature;  // The records of the scene, and the tension and the density of the call.
};

// Builds the call of the steps for a CPU scene over every block of its grid. The viscous arrays are always given, so a
// replay of the eighths and centres can run for any case.
// Requires: the scene is on the CPU.
std::unique_ptr<SurfaceReplay> BuildSurfaceReplay(const SurfaceScene& scene);

}  // namespace fluidity::pressure
