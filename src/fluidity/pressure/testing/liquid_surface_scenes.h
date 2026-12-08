// Test-only: the scenes of FindLiquidSurface that its every-thread-order test, its GPU test and its no-GPU test share.
//
// Purpose: give every test of the GPU half of FindLiquidSurface the same few scenes, built on the CPU or on the GPU
//   from the same functions of position, and the call of the per-item steps that the replay of a launch needs on the
//   CPU.
//
// Idea: a case names a grid (a box of one size level, with its cell width and cells per axis, or two size levels), the
//   shape of the liquid (a plane, a sphere, a crease or liquid everywhere), a solid (none, a half space, a slanted
//   plane, a flat slanted plane, a crease or a thin diagonal sheet), the solid velocity,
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
//   The cases of BuildSurfaceCases include the scenes of the geometry tests (the box of cells of 0.05 m with the flat
//   slanted solid, the creases across a big face of the two size levels) and of the curvature test (the sphere of
//   radius 8 cell widths in 20 x 20 x 20 cells of 1 mm, 125 cell blocks), whose functions of position the tests of
//   those scenes use from here, and cases whose liquid share is raised (BoxPlaneRaisedShares) and whose smallest step
//   limit lies away from the first warp (TwoSizeLevelsSphereNoSolidTension: the only surface cell of warp 0 is a big
//   cell of 0.2 m, whose limit is 2.83 times that of the cells of 0.1 m that hold the minimum).
//
// Words:
//   case   the choices that make a scene: the grid, the liquid, the solid and what the call asks for
//   scene  the grid, the arrays and the buffers of one case on one processor
// Owns:    CreaseField, CreaseFields, ComputeCreaseValue, ToAcrossCoordinates, BuildCreaseFields,
//          ComputeDistanceToCreaseSolid, ComputeDistanceToCreaseSurface, BuildFlatSolidNormal, ComputeFlatSolidOffset,
//          kCurvatureCellWidth, kCurvatureCellsPerAxis, kCurvatureSphereRadius, BuildCurvatureSphereCentre,
//          SurfaceGridKind, SurfaceShape, SolidShape, SolidVelocity, SurfaceCase, BuildSurfaceCases,
//          BuildFailingSurfaceCases, BuildCrossingSurfaceCases, SurfaceScene, BuildSurfaceScene, BuildSurfaceInputs,
//          SurfaceFieldsOnCpu, ViscousArrays, ReadSurfaceFields, SurfaceReplay, BuildSurfaceReplay
// Uses:    CPU-only guard (base/cpu_only.h), RunOn, TestGrid, SurfaceArrays, SolidArrays, PressureBuffersHeld
//          (pressure/testing/pressure_scenes.h), LiquidSurfaceInputs (pressure/liquid_surface.h), LiquidSurfaceCall
//          (pressure/liquid_surface_steps.h), CellGeometry, FacePieceGeometry (pressure/geometry_types.h),
//          CellEighthGeometry, FacePieceCentre (pressure/viscosity_geometry.h), DistancesAtCurvaturePoints
//          (pressure/surface_tension.h), PressureFailure, PressureBuffers
// Implementation uses: BuildBoxGrid, BuildTwoLevelGrid, BuildSurfaceFromFunction, BuildSolidFromFunction,
//          BuildHeldPressureBuffers (pressure/testing/pressure_scenes.h), BuildRunMemory (base/run_memory.h),
//          ComputeDistanceToTwoDropSurfaces, BuildDropShape, BuildTwoDropShapes (pressure/testing/drop_scenes.h)
// Used by: the tests of FindLiquidSurface (the library fluidity_pressure_test_support), never the library itself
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
#include <string>
#include <vector>

#include "fluidity/base/axis.h"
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

// ---- Fields that two test files share. ----

// A field of two coordinates across a face, linear on each of the triangles {0,1,3} and {0,2,3} of the face's four
// corner values: across_first and across_second are the two axes across the face, in x, y, z order, measured from the
// face's low corner in units of its width; the field does not depend on the coordinate along the axis.
struct CreaseField {
  Axis axis = Axis::kX;
  // m, at the face's corners 0 to 3: bit 0 the high first-across side, bit 1 the high second-across side.
  std::array<double, 4> corner_value = {};
  double low_u = 0;  // m, world.
  double low_v = 0;  // m, world.
  double width = 0;  // m, of the big face.
};

// The value of `field` at the point whose two coordinates across the field's axis are across_first and across_second
// (m, world). The unit of the value is the unit of the corner values (m).
double ComputeCreaseValue(const CreaseField& field, double across_first, double across_second);

// The context of the two crease fields of one scene: one for the distance to the solid, one for the surface.
struct CreaseFields {
  CreaseField solid;
  CreaseField surface;
};

// The two crease fields of the faces at 0.2 m of the two size levels of BuildSurfaceCases (the box [-0.2, 0.2)^3 of
// cells of 0.1 m next to big cells of 0.2 m): on `axis`, the big face of the cell beyond it, [-0.2, 0) m across, is
// four pieces of 0.1 m. The solid has corner values {-0.03, 0.05, -0.02, 0.04} m and the surface {-0.03, -0.02, 0.05,
// 0.04} m, so the two fields cut the big face on different diagonals.
CreaseFields BuildCreaseFields(Axis axis);

// across_first and across_second of `position`: its two coordinates across `axis`, in x, y, z order.
void ToAcrossCoordinates(Axis axis, Vec3 position, double& across_first, double& across_second);

// The distance to the solid and to the surface of a CreaseFields passed as the context (a pointer to it).
double ComputeDistanceToCreaseSolid(Vec3 position, const void* context);
double ComputeDistanceToCreaseSurface(Vec3 position, const void* context);

// The unit normal (0.3, -0.5, 0.8) / its length of the flat solid of the geometry tests, and its offset: the solid is
// where dot(normal, point) < offset, and ComputeFlatSolidOffset puts the plane 0.013 m beyond `through` (m, world)
// along the normal.
Vec3 BuildFlatSolidNormal();
double ComputeFlatSolidOffset(Vec3 through);

// The sphere scene of the curvature test: a sphere of radius 8 cell widths, in 20 x 20 x 20 cells of 1 mm (125 cell
// blocks), centred at the lattice corner (10, 10, 10) cell widths plus (0.3, 0.1, 0.2) cell widths, so that no cell
// centre lies on a symmetry plane of the sphere.
inline constexpr double kCurvatureCellWidth = 1e-3;  // m.
inline constexpr std::int32_t kCurvatureCellsPerAxis = 20;
inline constexpr double kCurvatureSphereRadius = 8 * kCurvatureCellWidth;  // m.
Vec3 BuildCurvatureSphereCentre();  // m, world.

// Which grid a case is built on.
enum class SurfaceGridKind : std::uint8_t {
  // BuildBoxGrid: SurfaceCase::cells_per_axis cubed cells of SurfaceCase::cell_width from the origin (8 x 8 x 8 cells
  // of 0.1 m, 8 cell blocks, unless the case says otherwise), of one size level.
  kBox,
  // BuildTwoLevelGrid: big cells of 0.2 m, 4 x 4 x 4 of them from {-0.4, -0.4, -0.4} m, the 8 with centres at -0.1 and
  // 0.1 m on each axis split into cells of 0.1 m.
  kTwoSizeLevels,
};

// The shape of the liquid: the distance to its surface is negative inside.
enum class SurfaceShape : std::uint8_t {
  kPlane,  // Liquid below the plane z = SurfaceCase::plane_height.
  kSphere,  // Liquid inside the sphere of SurfaceCase::sphere_radius around SurfaceCase::sphere_centre.
  // Liquid inside either of two spheres of SurfaceCase::sphere_radius, around SurfaceCase::sphere_centre and
  // SurfaceCase::second_sphere_centre (ComputeDistanceToTwoDropSurfaces).
  kTwoSpheres,
  kEverywhereLiquid,  // The distance is -1 m at every point: no air anywhere, the grid edge is the surface.
  kCrease,  // The surface field of BuildCreaseFields(SurfaceCase::crease_axis).
};

// The solid, whose distance is negative inside it.
enum class SolidShape : std::uint8_t {
  kNone,  // The distance is +1 m at every point.
  kHalfSpace,  // The solid x < 0.15 m.
  kSlanted,  // The solid below a plane through height 0.4 x plane_height at (0.15, 0.25) m, slopes 0.3 along x and -0.2
             // along y.
  kDiagonalSheet,  // A sheet of thickness 0.02 m along x + y = 0.3 m, the same in every z.
  // The flat solid of the geometry tests: below the plane of BuildFlatSolidNormal through the centre of a box (0.2 m
  // in each coordinate, as in a box of 8 cells of 0.05 m) or the origin (two size levels).
  kFlatSlanted,
  kCrease,  // The solid field of BuildCreaseFields(SurfaceCase::crease_axis).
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
  double sphere_radius = 0.28;  // m, for kSphere and kTwoSpheres.
  Vec3 second_sphere_centre = {};  // m, world, for kTwoSpheres.
  double cell_width = 0.1;  // m, of the cells of a kBox grid.
  std::int32_t cells_per_axis = 8;  // Cells of a kBox grid along each axis; a multiple of 4.
  // Cells of a kBox grid along x; 0 means cells_per_axis. A multiple of 4.
  std::int32_t cells_along_x = 0;
  Axis crease_axis = Axis::kX;  // For kCrease.
  // The case has liquid shares that the call raises to the smallest share: the count of lengthened distances is above
  // 0, and a test requires it.
  bool has_raised_shares = false;
  // The case has surface tension and its smallest step limit lies at cell places that no thread of the first warp of
  // the first thread block of pass 5 holds: a test requires it of the CPU steps.
  bool has_smallest_limit_beyond_first_warp = false;
};

// The cases whose call succeeds: planes and spheres on both grids, with and without solid, tension and viscosity.
std::vector<SurfaceCase> BuildSurfaceCases();

// The cases of the curvature at the crossing, which the GPU test of the surface runs beside those above: a drop of 8
// cell widths radius (the static drop of the pressure scenes) and two such drops whose surfaces are 1 cell width apart,
// in boxes of cells of 1 mm with surface tension and no solid. Their curvature points are capped at 3 cell widths by
// the formula builder (kFormulaPointCapInWidths), and air cells beside the liquid hold a curvature. The case of two
// drops also holds air cells between them whose distance field is not clean, which have curvature points and no
// curvature. They are large (125 and 250 cell blocks), so only the GPU test runs them.
std::vector<SurfaceCase> BuildCrossingSurfaceCases();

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
