// Test-only: the scenes that the tests of the viscosity module share, each a grid with its solids and its liquid.
//
// Purpose: give every viscosity test the same few hand-built scenes (a sheared channel, a stretched box, a block of
//   liquid in air, a column of syrup, a closed box, a cube in liquid), each built once from a settings struct and held
//   in one object, so a test starts from the grid, the pressure geometry and the solids and repeats no set-up.
//
// Idea: a ViscousScene is pressure's EquationScene (the grid, the distance to the solids, the pressure buffers, the
//   geometry of one step and the equations' input arrays), built through pressure's testing helpers with the one
//   change that the geometry also holds the cell eighths and face piece centres that viscosity reads. Beside it the
//   scene keeps the solids (contact::Solid, ascending solid_id: the domain box, then the fixed boxes, then the moving
//   solids), one slip length for each, the density and viscosity of every cell, and the pressure equations built from
//   it. The distance to the solids that the geometry sees is the smallest contact::ComputeDistanceToSolid over those
//   same solids (the closed sides of the domain box only), so the geometry and the rate points see one set of solids.
//   Z is up. Solid planes lie on lattice planes, but a plane at 0.04 m with cells of 0.01 m is not a binary fraction:
//   the distance to it differs from 0 by round-off, and pressure's geometry tests the exact 0. SnapSolidDistance turns
//   a distance within kSolidPlaneTolerance cell widths of 0 into exactly 0, in the distance function of every scene,
//   and CheckSolidFacesClosed checks the result for one solid before a test runs on it.
//   A scene holds the pose and the geometry built at the start: a step only changes velocities. Example:
//   BuildViscousScene(ShearChannelSettings{.n = 8}) is a channel of 2 x 2 x 8 cells of 0.125 m, 32 cells, with the
//   domain box (slip length +infinity), a fixed base box below it and a driven plate on top, each slip length 0.
//
// Words:
//   slip length    m, per solid, how far beyond the solid's surface the liquid would reach the solid's velocity
//   given face     a face piece closed by the domain box whose velocity is set by the scene: the same value in the
//                  velocity before pressure and in the geometry's solid normal velocity, so the flow through it is
//                  area x velocity
//   size change    the scene's grid has two size levels: cells of 1/n m and cells of 2/n m, the change at z 0.5
//                  (at x 0.5 in the planar extension)
// Owns:    SceneLayout, ShearChannelSettings, PlanarExtensionSettings, LiquidBlockInAirSettings,
//          SyrupColumnSettings, StretchedLayerSettings, ClosedBoxSettings, CubePlacement, CubeDensities,
//          FloatingCubeSettings, BuildDesignSettlingCubeSettings, CoupledTermsSceneSettings, SpringyLayerSettings,
//          BathLayerSettings, GasColumnSettings, HeatedPocketSettings, DraggedLayerSettings, BoxInLiquidBlockSettings,
//          ShearedPlateSettings, InclinedShearSettings, kInclinedTiltSine, kInclinedTiltCosine, kInclinedPlateSpacing,
//          kInclinedMiddleBoxLength, kInclinedDomainWidthY, kInclinedMiddleBoxEntry, ComputeInclinedShearVelocity,
//          RotatingCylinderSettings, kRotatingCylinderBoxThickness, kRotatingCylinderEntry,
//          kRotatingCylinderFixedBoxCount, SettlingSphereSettings, BuildDesignSettlingSphereSettings,
//          kSettlingSphereEntry, FreeCubeShape, FreeSphereShape, ViscousScene, BuildViscousScene (eighteen overloads),
//          ApplyDraggedLayerEnds, ApplyFreeSolidFlows, SnapSolidDistance, SolidFacesProblem, SolidFacesFailure,
//          CheckSolidFacesClosed
// Uses:    CPU-only guard (base/cpu_only.h), Vec3, Solid, Box, ClosedSides (contact/solid_shapes.h),
//          kSolidPlaneTolerance (viscosity/deformation_rate.h), EquationScene, BlockingMaterialFace,
//          PressureEquations, PressureFailure (pressure/testing/pressure_scenes.h and the pressure headers it
//          includes)
// Implementation uses: BuildBoxGrid, BuildTwoLevelGrid, BuildSurfaceFromFunction, BuildSolidFromFunction,
//          BuildEquationSceneArrays, BuildHeldPressureBuffers (pressure/testing/pressure_scenes.h),
//          FindLiquidSurface (pressure/liquid_surface.h), BuildPressureEquations (pressure/pressure_equations.h),
//          ComputeDistanceToSolid, ToSolid, CheckSolid (contact/solid_shapes.h), the corner and face tables of the
//          grid, math::ComputeAlongAxis (base/axis.h)
// Used by: the tests of the viscosity module (the library fluidity_viscosity_test_support), never the library itself
// Read:    docs/method-paper/fluidity-method.typ <sec-viscosity>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

#include "fluidity/base/mat3.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/pressure/testing/pressure_scenes.h"
#include "fluidity/pressure/testing/snow_layer_scene.h"
#include "fluidity/viscosity/deformation_rate.h"
#include "fluidity/viscosity/viscous_solid_types.h"

namespace fluidity::viscosity::testing {

// How a scene's cells are cut. kSameSize: one size level of cells 1/n m wide. kSizeChange: cells 1/n m wide below z 0.5
// and 2/n m wide above, below x 0.5 and above in the planar extension (n a multiple of 4, so the change lies on a cell
// plane of both sizes).
enum class SceneLayout : std::uint8_t {
  kSameSize,
  kSizeChange,
};

// What closes the top of a shear channel.
enum class ShearPlateKind : std::uint8_t {
  kFlatSolid,  // A contact::FlatSolid at the domain top, z 1 m.
  kDrivenBox,  // A contact::Box from `ShearChannelSettings::plate_bottom_height` up past the domain top.
};

// A channel of liquid between a fixed base and a driven plate, sheared along X.
//
// Grid: kSameSize 2 x 2 x n cells of 1/n m over [0, 2/n]^2 x [0, 1]; kSizeChange the cells of SceneLayout over
//   [0, 4/n]^2 x [0, 1]; `x_cell_count` lengthens x. Liquid: 1000 kg/m3, viscosity 1 Pa s below z 0.5 and `ratio` Pa s
//   above, no gravity.
// Solids, with `ends_stick` false: 1 the domain box, its x and y sides closed, bottom and top open, slip length
//   +infinity; 2 the base, a fixed contact::Box that fills z in [-0.25, 0] and runs past the domain in x and y, slip
//   length `base_slip_length`; 3 the plate, a driven contact::FlatSolid at z 1 (normal -z) that moves +x at
//   `top_speed`, slip length `plate_slip_length`. With `ends_stick` true the numbering is that of the member comment:
//   the domain box closes only its x sides at slip length 0, solids 3 and 4 close the y sides, and the plate is
//   solid 5.
// With `plate` kDrivenBox the plate is a contact::Box in place of the FlatSolid: it fills z from
//   `plate_bottom_height` to 0.25 m above the domain top and runs past the domain in x and y, so its bottom lies
//   off the cell planes when `plate_bottom_height` is not a multiple of the cell width. The liquid then ends 0.125 m
//   inside the plate, so no cell that holds liquid has its surface in it, and the cells above are air.
// Each of `*fixed_boxes` is one more fixed solid after the plate, slip length 0.
// The X faces at both x ends, which the domain box closes, are given at `profile` evaluated at the face's centre height
//   (the velocity before pressure and the geometry's solid normal velocity). With `plate` kDrivenBox, every other X
//   face that reaches above `plate_bottom_height` is given `top_speed` in the geometry's solid normal velocity: the
//   part of it that the plate covers moves with the plate. Every other velocity is 0.
struct ShearChannelSettings {
  SceneLayout layout = SceneLayout::kSameSize;
  int n = 8;  // Cells across the height at the small size; at least 2, and a multiple of 4 for kSizeChange.
  double ratio = 1;  // Upper viscosity over lower viscosity; positive.
  double top_speed = 0;  // m/s along +x, of the plate.
  double dt = pressure::kEquationStepDuration;  // s, the step duration of the geometry and the equations.
  // m/s along +x as a function of the height z (m) of the face's centre. Empty gives 0.
  std::function<double(double height)> profile = nullptr;
  double base_slip_length = 0;  // m.
  double plate_slip_length = 0;  // m.
  // False: the domain box closes the x and y sides at slip length +infinity. True: the domain box closes only its x
  // sides, at slip length 0 (the liquid sticks at the ends, where the X faces are given at `profile`), and the y sides
  // are two fixed boxes of slip length +infinity (solids 3 and 4, past the domain in x and z; the plate is solid 5).
  bool ends_stick = false;
  // Cells of 1/n m along x; 0 keeps the default across count (2, or 4 for kSizeChange). Even for kSizeChange. A longer
  // channel has cells far from both x ends.
  int x_cell_count = 0;
  ShearPlateKind plate = ShearPlateKind::kFlatSolid;
  double plate_bottom_height = 1.0;  // m, the bottom of the plate when `plate` is kDrivenBox; below the domain top.
  // Null, or the fixed boxes of slip length 0 in the liquid, read at the build only. They follow the plate in the
  // solids (solid ids follow the plate's), for a scene that needs a solid off the cell planes. The liquid fills the
  // grid, so a box must leave no pocket that is closed on every side and has a given face (none is given here).
  const std::vector<contact::Box>* fixed_boxes = nullptr;
};

// A box of liquid stretched in X and Z.
//
// Grid: kSameSize n x 2 x n cells of 1/n m over [0, 1] x [0, 2/n] x [0, 1]; kSizeChange cells of 1/n m for x < 0.5 and
//   2/n m for x >= 0.5 over [0, 1] x [0, 4/n] x [0, 1] (n a multiple of 4). Liquid: 1000 kg/m3, viscosity 1 Pa s for
//   x < 0.5 and `ratio` Pa s above, no gravity.
// Solids: 1 the domain box, closed on every side, slip length +infinity. Every face on the box's sides is given at the
//   velocity u = (x - 0.5, 0, 0.5 - z), its normal component, in both arrays.
struct PlanarExtensionSettings {
  SceneLayout layout = SceneLayout::kSameSize;
  int n = 8;  // At least 2.
  double ratio = 1;  // Positive.
  double dt = pressure::kEquationStepDuration;  // s.
};

// A cube of liquid in air, for rigid motion.
//
// Grid: n^3 cells of 1/n m over [0, 1]^3 (kSizeChange: cells of 2/n m for z >= 0.5, the liquid block across the
//   change; n a multiple of 4). Liquid: the cube [2/n, 1 - 2/n]^3 on the lattice of both layouts, 1000 kg/m3,
//   viscosity 1 Pa s, no gravity, air around it.
// Solids: 1 the domain box, closed on every side, 2/n m from the liquid, slip length +infinity; then one free
//   contact::Box for each entry of `solids`, in order, slip length 0, at rest. A box's planes lie on the lattice.
//   A free box has no inertia and no pushes yet: the scene lists no FreeSolidInertia for it and gives it no
//   velocity; a later free-box scene adds them.
struct LiquidBlockInAirSettings {
  SceneLayout layout = SceneLayout::kSameSize;
  int n = 8;  // At least 5, so the liquid has a cell; a multiple of 4 for kSizeChange.
  std::vector<contact::Box> solids;
  double dt = pressure::kEquationStepDuration;  // s.
  // m, the plane of the liquid's bottom, on the lattice of both layouts; 0 keeps 2/n. The liquid's sides and top stay
  // at 2/n and 1 - 2/n.
  double liquid_low_height = 0.0;
};

// A column of syrup under gravity: 0.1 x 0.1 x 0.2 m, cells of `cell_width` (8 x 8 x 16 cells at 0.0125 m), syrup of
// `viscosity` and `density` up to z `surface_height`, the top open. Solids: 1 the domain box, its sides and bottom
// closed, slip length 0. The velocity before pressure is 0; the step loop adds gravity. With `layout` kSizeChange the
// cells above z 0.1 are 2 `cell_width` wide (the cell counts are even), so the size change lies at half the height.
struct SyrupColumnSettings {
  SceneLayout layout = SceneLayout::kSameSize;
  double cell_width = 0.0125;  // m.
  double viscosity = 10;  // Pa s.
  double density = 1400;  // kg/m3.
  double surface_height = 0.145;  // m.
  double gravity = 9.81;  // m/s2, along -z.
  double dt = pressure::kEquationStepDuration;  // s.
};

// n^3 cells of `w` m full of liquid at rest. Solids: 1 the domain box, closed on every side, slip length 0; no other
// solid. No gravity.
// A layer of liquid that is stretched along X and thinned along Z, with a free surface on top.
//
// Grid (`layout` kSameSize): 16 x 2 x 16 cells of 1/16 m over [0, 1] x [0, 1/8] x [0, 1]. Liquid: `density` and
//   `viscosity` up to z `surface_height` (in a layer of partly filled cells when that is not on a cell plane), air
//   above, no gravity.
// Solids: 1 the domain box, closed on every side but the top, slip length +infinity. The X faces on its sides at x 0
//   and x 1 are given at u_x = `stretch_rate` x, in both arrays. Every other velocity before pressure is 0: a test sets
//   the stretched field u = (a x, 0, -a z) in the liquid.
// With `layout` kSizeChange the grid is 16 x 4 x 16 cells of 1/16 m over [0, 1] x [0, 1/4] x [0, 1] and the cells above
//   z 0.5 are 1/8 m wide (8 x 2 x 4 of them over the upper half), so the size change lies at z 0.5 and a surface above
//   it cuts the big cells.
struct StretchedLayerSettings {
  SceneLayout layout = SceneLayout::kSameSize;
  double stretch_rate = 0.1;  // 1/s: a, the rate of u_x = a x.
  double viscosity = 1;  // Pa s.
  double density = 1000;  // kg/m3.
  double surface_height = 0.53;  // m, above 0 and at most 1.
  double dt = pressure::kEquationStepDuration;  // s.
};

struct ClosedBoxSettings {
  int n = 4;
  double w = 0.01;  // m, the cell width.
  double density = 1000;  // kg/m3.
  double viscosity = 1;  // Pa s.
  double dt = pressure::kEquationStepDuration;  // s.
};

// An axis-aligned cube in m, world: its centre and its side.
struct CubePlacement {
  Vec3 centre{};
  double side = 0;
};

// kg/m3.
struct CubeDensities {
  double liquid = 0;
  double cube = 0;
};

// A free cube in a closed box full of liquid.
//
// Grid: cells of `w` m over [0, domain.x] x [0, domain.y] x [0, domain.z] (each extent a whole number of cells).
//   Liquid: `densities.liquid`, `viscosity`, filling the box. Solids: 1 the domain box, closed on every side, slip
//   length 0; 2 the free cube, a contact::Box at rest with its faces on cell planes, slip length 0. The scene holds
//   the pose and geometry built here (the cube's cells are solid, its mass is `densities.cube` times its volume and its
//   inertia is that of a uniform cube). The scene lists the cube's rate point record (origin at its centre, its entry
//   in the solids), its motion before pressure (-g dt on Vz) and the push of every liquid cell beside it, as the
//   springy layer's free box does, and its free_cubes entry: the pieces it closes carry the flow of that motion
//   (ApplyFreeSolidFlows). The cube lies inside the domain; the caller keeps it at least two cells from each
//   side (a channel one cell across between two closed sides closes whole), and CheckSolidFacesClosed checks the faces.
struct FloatingCubeSettings {
  Vec3 domain{};  // m, the extent of the domain box from the origin.
  double w = 0.01;  // m, the cell width.
  CubePlacement cube{};
  CubeDensities densities{};
  double viscosity = 1;  // Pa s.
  double gravity = 9.81;  // m/s2, along -z.
  double dt = pressure::kEquationStepDuration;  // s.
  // True: a shear channel in place of the closed box, as ShearChannelSettings builds it with the domain box closing its
  // x and y sides at slip length +infinity and open at the bottom and top: solids 1 the domain box, 2 a fixed base box
  // below z 0 (slip length 0), 3 a driven flat plate at z = domain.z (normal -z) moving +x at `plate_speed` (slip
  // length 0), 4 the free cube. The X faces at the two x ends are given at `profile` evaluated at the face's height, in
  // both arrays; every other velocity is 0 before the caller sets the liquid's own. False: the closed box above, solids
  // 1 the domain box and 2 the cube.
  bool is_in_shear_channel = false;
  double plate_speed = 0;  // m/s along +x, of the plate; the channel only.
  // m/s along +x as a function of the height z (m) of the face's centre; the channel only. Empty gives 0.
  std::function<double(double height)> profile = nullptr;
  // m. 0: the liquid fills the box. Above 0 (a whole number of cells, below the box's top): the domain box is open at
  // the top and the liquid reaches this height, air above it, so a cube that crosses the height floats half out of the
  // liquid. The closed box only.
  double liquid_height = 0;
  // A second free cube of the same density, the next solid after the first cube (a free solid 1 of the scene, with its
  // own six numbers of motion, its pushes and its flow), on cell planes, at least two cells from every side of the
  // box and from the first cube. Empty: one cube.
  std::optional<CubePlacement> second_cube = std::nullopt;
};

// Two free cubes in a closed box of liquid, for the sums over two solids: a box of 0.10 x 0.08 x 0.08 m of cells of
// 0.01 m (640 cells), cubes 0.02 m across centred at x 0.03 m and x 0.07 m (two cells between them and two cells from
// each side), liquid 1400 kg/m3 and cubes 2800 kg/m3, viscosity 1 Pa s, under gravity.
inline FloatingCubeSettings BuildTwoFreeBoxesSettings() {
  return {
      .domain = {.x = 0.10, .y = 0.08, .z = 0.08},
      .w = 0.01,
      .cube = {.centre = {.x = 0.03, .y = 0.04, .z = 0.04}, .side = 0.02},
      .densities = {.liquid = 1400.0, .cube = 2800.0},
      .viscosity = 1.0,
      .second_cube = CubePlacement{.centre = {.x = 0.07, .y = 0.04, .z = 0.04}, .side = 0.02},
  };
}

// The settling cube of design 06 section 7 at its size: a cube of 0.02 m and `cube_density` kg/m3 in syrup of 1400
// kg/m3 and `viscosity` Pa s, in the closed box 0.12 x 0.12 x 0.2 m of cells of 2.5 mm (184,320 cells, the cube 8 cells
// across), the cube in the middle with its faces on cell planes, steps of 5 ms. The GPU tests run it; a CPU test checks
// the room of its GPU run.
inline FloatingCubeSettings BuildDesignSettlingCubeSettings(double viscosity, double cube_density) {
  return {
      .domain = {.x = 0.12, .y = 0.12, .z = 0.2},
      .w = 0.0025,
      .cube = {.centre = {.x = 0.06, .y = 0.06, .z = 0.1}, .side = 0.02},
      .densities = {.liquid = 1400.0, .cube = cube_density},
      .viscosity = viscosity,
      .dt = 0.005,
  };
}

// A block of liquid in air with a body in its middle, for the momentum balance of rigid motion.
//
// Grid: `cells_across`^3 cells of `w` m over [0, cells_across w]^3. Liquid: the cube of cells [`air_layer_cells`,
//   cells_across - `air_layer_cells`]^3, `density`, `viscosity`, no gravity, air around it. Solids: 1 the domain box,
//   closed on every side, slip length +infinity, `air_layer_cells` cells from the liquid.
// The body is a cube `body.side` m across centred at `body.centre`, its faces on cell planes, at least one cell inside
//   the liquid, moving at `body_velocity` before pressure. With `is_springy` false it is solid 2, a free contact::Box
//   of `body_density` at slip length 0, with the inertia, the rate point record, the pushes of every liquid cell beside
//   it and the flow of its motion through the pieces it closes, as FloatingCubeSettings gives, turning at
//   `body_turn_rate` before pressure. With
//   `is_springy` true no solid is added: the cube is a material that the geometry treats as solid, and each face piece
//   it closes against the liquid (every axis, ascending face place) is a blocking-material face with the near face that
//   stands behind it; the faces share the mass `body_density` x side^3 equally, and each is at the component of
//   `body_velocity` along its axis before pressure.
struct BoxInLiquidBlockSettings {
  int cells_across = 16;  // At least 2 x air_layer_cells + 3.
  double w = 0.01;  // m, the cell width.
  int air_layer_cells = 4;  // At least 1.
  double density = 1000;  // kg/m3, of the liquid.
  double viscosity = 1;  // Pa s.
  CubePlacement body = {.centre = {.x = 0.08, .y = 0.08, .z = 0.08}, .side = 0.02};
  double body_density = 1000;  // kg/m3.
  Vec3 body_velocity = {.x = 0.01, .y = 0, .z = 0};  // m/s.
  // rad/s, about the body's centre: the free box's turn rate before pressure (a springy body has no turn).
  Vec3 body_turn_rate = {.x = 0, .y = 0, .z = 0};
  bool is_springy = false;
  double dt = 0.01;  // s.
};

// A channel of liquid sheared by a plate, with an air layer beyond each y side.
//
// Grid: `cells_along_x` x (`cells_across_y` + 2) x `cells_along_z` cells of `w` m over [0, cells_along_x w] x [0,
//   (cells_across_y + 2) w] x [0, cells_along_z w]. Liquid: `density`, `viscosity`, in y from w to (cells_across_y + 1)
//   w and the whole x and z, no gravity, so one layer of air cells lies beyond each y side. Solids: 1 the domain box,
//   closed at the low x, high x and bottom sides only (the y sides and the top open), slip length 0; 2 the plate, a
//   driven contact::FlatSolid at z = cells_along_z w (normal -z) that moves +x at `plate_speed`, slip length 0. The X
//   faces at both x ends are given at `profile` evaluated at the face's height, in both arrays; every other velocity
//   is 0 before the caller sets the liquid's own. The liquid's free surface at each y side holds no stress.
struct ShearedPlateSettings {
  int cells_along_x = 16;
  int cells_across_y = 16;  // Of liquid.
  int cells_along_z = 8;
  double w = 0.0125;  // m.
  double density = 1000;  // kg/m3.
  double viscosity = 10;  // Pa s.
  double plate_speed = 0.01;  // m/s along +x.
  double dt = 0.01;  // s.
  // m/s along +x as a function of the height z (m) of the face's centre. Empty gives 0.
  std::function<double(double height)> profile = nullptr;
};

// The tilt of the inclined shear scene: sin and cos of 30 degrees, written out so that `n` and `t` are exact to the
// last bit of the two constants.
inline constexpr double kInclinedTiltSine = 0.5;
inline constexpr double kInclinedTiltCosine = 0.86602540378443864676;
// m, the distance between the two plates of the inclined shear scene, along the plates' normal.
inline constexpr double kInclinedPlateSpacing = 0.25;
// m, the length along `t` of the middle box of the upper plate.
inline constexpr double kInclinedMiddleBoxLength = 1.0 / 3.0;
// m, the extent in y of the inclined shear scene's domain.
inline constexpr double kInclinedDomainWidthY = 0.125;
// The middle box's entry in ViscousScene::solids of the inclined shear scene (the domain box, the lower plate, the
// lower end box, then the middle box).
inline constexpr std::size_t kInclinedMiddleBoxEntry = 3;

// A linear shear between two plates tilted by 30 degrees about Y, the upper one driven along its plane.
//
// Grid: 32 x 4 x 32 cells of 1/32 m over [0, 1] x [0, 1/8] x [0, 1]. Liquid: 1000 kg/m3, 1 Pa s, no gravity, in the
//   strip between the two plates only (the planes of the plates' liquid sides bound it), so the liquid has no part
//   behind a plate: the two corners of the domain beyond the plates hold no liquid, as the surface of the liquid lies
//   0.125 m inside each plate.
// Axes: n = (-sin 30, 0, cos 30) points from the lower plate to the upper one, t = (cos 30, 0, sin 30) runs along both.
// Solids, in this order, every slip length 0 but the first:
//   1 the domain box, its x and y sides closed, bottom and top open, slip length +infinity;
//   2 the lower plate, a fixed contact::Box 0.25 m thick whose liquid side is the plane through (0.5, 0, 0.375) with
//     normal n, past the domain along t and in y;
//   3 4 5 the upper plate: three driven contact::Box, each 0.25 m thick, moving at `plate_speed` t, their liquid side
//     the plane `kInclinedPlateSpacing` farther along n. The middle one (4) is `kInclinedMiddleBoxLength` long along t
//     and centred on x 0.5 on that plane; the lower end (3) and the upper end (5) run past the domain along t. Both end
//     boxes meet the middle box on the planes across t, so the solid indexes ascend along t and a seam moves the middle
//     strip rather than shortening it. Every plate runs past the domain in y.
// The X faces of the x sides, which the domain box closes, are given at the linear profile in both arrays (the velocity
//   before pressure and the geometry's solid normal velocity, so each piece's solid volume rate is A x profile), where
//   their centre lies between the plates; the other faces of a plate's surface take the plate's velocity component
//   along their axis, 0 for the lower plate.
struct InclinedShearSettings {
  double dt = 0.005;  // s.
  double plate_speed = 0.5;  // m/s along t, of the upper plate.
};

// The linear profile of the inclined shear at `position` (m, world): plate_speed x t times the distance of the point
// from the lower plate along n over `kInclinedPlateSpacing`, held at 0 below the lower plate and at plate_speed above
// the upper one. m/s, world. Its flow imbalance is 0 where it is not held.
Vec3 ComputeInclinedShearVelocity(const InclinedShearSettings& settings, Vec3 position);

// m, the thickness of each fixed box that closes a side of the rotating cylinder's square.
inline constexpr double kRotatingCylinderBoxThickness = 0.05;
// The fixed boxes of the rotating cylinder scene, solids 2 to 5 of its list (entries 1 to 4).
inline constexpr std::size_t kRotatingCylinderFixedBoxCount = 4;
// The cylinder's entry in ViscousScene::solids of the rotating cylinder scene: the domain box (0), the four fixed boxes
// (1 to 4), then the cylinder.
inline constexpr std::size_t kRotatingCylinderEntry = 5;
// The sphere's entry in ViscousScene::solids of the settling sphere scene: the domain box (0), then the sphere.
inline constexpr std::size_t kSettlingSphereEntry = 1;

// A driven cylinder turning in a square of liquid, the scene of a torque per length (Taylor-Couette flow in a square).
//
// Grid: cells of `cell_width` over [-`outer_half_width`, `outer_half_width`]^2 x [0, `height`], a whole number of cells
//   on each axis. Liquid: 1000 kg/m3, 1 Pa s, no gravity, filling the grid but the cylinder.
// Solids, in this order (ascending solid_id from 1):
//   1 the domain box, closed at the bottom and top only (the x and y sides are open: the fixed boxes close them), slip
//     length +infinity;
//   2 to 5 four fixed boxes of `kRotatingCylinderBoxThickness` m, slip length 0, z in [-0.05, height + 0.05]: two
//     beyond x = +-`outer_half_width` with y in [-outer_half_width - thickness, outer_half_width + thickness] (past the
//     corners), two beyond y = +-`outer_half_width` with x in [-outer_half_width, outer_half_width];
//   6 the cylinder (contact kCylinder, axis z, centred at x 0, y 0, z `height` / 2), radius `inner_radius`, half height
//     `cylinder_half_height`, driven at `angular_speed` about +z, slip length 0.
// Given velocity: every face whose centre lies within one cell width of the cylinder's surface has the cylinder's
//   surface velocity along its axis (omega x r, so an X face reads -omega y, a Y face omega x and a Z face 0) as its
//   solid normal velocity and as its velocity before pressure, r the face's centre; for a face the cylinder blocks in
//   part (an open area above 0, a blocked area above kSolidPlaneTolerance of the area), r is the centroid of the
//   blocked part, (A c - A_open c_open) / A_blocked, with A the face's area, c its centre and c_open the centre of its
//   open part, and the face's solid_volume_rate is A_blocked times that velocity. A turn's velocity is linear in r, so
//   the flow through each blocked part is then exact. A test sets the liquid's own field on the faces that have an
//   open part. Every other velocity is 0.
// The mixed cells: the cylinder's cells in the bottom and top layers also touch the domain box's closed
//   end, and their fitted solid point is the cylinder's (the domain box has slip length +infinity); cells at the
//   square's corners hold only the two fixed boxes, on the cell planes (0.1 m with w 0.005 m lies on them within
//   kSolidPlaneTolerance, the plane-rule case).
struct RotatingCylinderSettings {
  double cell_width = 0.005;  // m.
  double inner_radius = 0.05;  // m, R1: the cylinder's radius.
  double outer_half_width = 0.1;  // m, R2: half the square's side in x and y.
  double height = 0.05;  // m, the extent of the domain in z.
  double cylinder_half_height = 0.06;  // m, enough to run through both ends of the domain.
  double angular_speed = 1.0;  // rad/s about +z, of the cylinder.
  double dt = 0.01;  // s.
};

// A free sphere settling in a closed box of liquid.
//
// Grid: `box_side`^3 over [0, `box_side`]^3 in cells of `cell_width` (a whole number of cells). Liquid:
//   `liquid_density`, `viscosity`, filling the box but the sphere, under `gravity` along -z.
// Solids: 1 the domain box, closed on every side, slip length 0; 2 the free sphere (contact kSphere) of `radius`
//   centred at the middle of the box, `sphere_density`, slip length 0, at rest. Its mass is the density times the
//   volume 4/3 pi r^3 and its inertia 0.4 m r^2 on each axis. The pushes of the equations are the sphere's own: each
//   liquid cell pushes through the closed part of each of its faces that the sphere covers, with force per pressure
//   sum of (face area - open area) times the direction from the cell to the sphere (and the torque of that force about
//   the centre), the area vector of the surface in the cell, so the sum of the pushes over every cell is 0. The
//   motion before pressure is -g dt on Vz, and the pieces the sphere closes carry the flow of that motion
//   (ApplyFreeSolidFlows reads ViscousScene::free_spheres). The sphere keeps the pose it is built at.
struct SettlingSphereSettings {
  double box_side = 0.08;  // m.
  double cell_width = 0.005;  // m.
  double radius = 0.01;  // m.
  double sphere_density = 1100;  // kg/m3.
  double liquid_density = 1000;  // kg/m3.
  double viscosity = 10;  // Pa s.
  double gravity = 9.81;  // m/s2, along -z.
  double dt = 0.004;  // s.
};

// The settling sphere of the design test of 4 mm cells: the box of 0.2 m (50^3 cells), the sphere of radius 0.01 m
// (2.5 cells) at the middle, 1100 kg/m3 in syrup of 1000 kg/m3 and 10 Pa s, steps of 2 ms. The GPU tests run it; a CPU
// test checks the room of its GPU run.
inline SettlingSphereSettings BuildDesignSettlingSphereSettings() {
  SettlingSphereSettings settings;
  settings.box_side = 0.2;
  settings.cell_width = 0.004;
  settings.dt = 0.002;
  return settings;
}

// The eight cells of the dense reference of the coupled terms (viscosity/testing/coupled_terms_reference.h), built as
// the builders of the rebuild see them: a grid of 2 x 2 x 2 cells of 0.1 m, the cell at (x, y, z) numbered x + 2 y + 4
// z.
//
// Grid and geometry: cell 0 holds gas (the sealed gas blob: kAir, a surface at its three inner sides) and the other
//   seven hold liquid. Solids: 1 the domain box, closed on every side but the top, slip length +infinity; 2 the free
//   solid, a contact::Box plate of 0.4 x 0.4 x 0.1 m centred over the four upper cells (its lower side on z = 0.2 m, it
//   overhangs the grid in x and y), slip length 0, at the motion that `solid_velocity` and `solid_angular_velocity`
//   give about `solid_origin` (the box's own origin is its centre, so the linear velocity of the box is V + Omega x
//   (centre - origin)). The plate is thicker than its closed piece, and a free solid a cell thick would close the whole
//   cell: a cell whose eight corners all lie on solids is solid, so a one-cell-thick plane, or a solid cell between
//   liquid cells, cannot be built. Every face piece of the liquid cells is fully open except the four that the plate
//   closes and the face between cells 1 and 3, the near face. The near face is fully blocked: the scene writes its
//   piece closed (open area 0, which also closes the 0.006 m2 that the material does not move) after FindLiquidSurface,
//   with the flow of the blocked part, A_k w_before, as the piece's solid volume rate, because pressure's geometry
//   cannot cut a face between two liquid cells to a share. A face that is only partly blocked would make its two cells
//   crossed (fitted shear points), which the dense reference does not have. BuildRatePoints builds this scene: the near
//   face joins the wet quarters on its two sides around an edge, as a blocking material face does. With
//   `has_near_material_face` false the scene is the open twin: the face between cells 1 and 3 is an ordinary open
//   liquid face with the velocity 0 before pressure, and no material blocks it.
// Equations: the pressure equations of the scene with one sealed gas blob (cell 0, `blob_reference_offset` Pa above
//   its background at its connections), one blocking-material face (the closed face between cells 1 and 3, with the
//   area the material blocks; none in the twin), one free solid (mass, inertia, motion before pressure and the pushes
//   of cells 4 to 7, which touch it), the liquid velocities before pressure `face_velocity_before` and an added volume
//   rate in cell 5. The blocking face's flow A_k w_before is counted once: the piece carries it as its solid volume
//   rate and the face carries the same amount as its coverage volume rate.
//   `solid_origin` is the centre of mass of the solid, which is not the centre of its box: the mass is not uniform on
//   purpose, so a mistake that takes the box centre for the origin shows. `solid_inertia` is in world axes about it.
// Liquid: `density` and `viscosity` in every liquid cell.
struct CoupledTermsSceneSettings {
  double viscosity = 50;  // Pa s.
  double dt = 0.01;  // s.
  double density = 1000;  // kg/m3.
  // m/s along +axis, by face, in the order of the faces 0-1, 0-2, 0-4, 2-3, 1-5, 2-6, 3-7, 4-5, 4-6, 5-7, 6-7 (the
  // blob's three first). The face 1-3 has none: it is closed, or open at 0 m/s in the twin.
  std::array<double, 11> face_velocity_before = {
      0.05,
      0.02,
      -0.03,
      0.01,
      -0.02,
      0.03,
      0.015,
      -0.04,
      0.025,
      -0.015,
      0.035,
  };
  double added_volume_rate_of_cell_5 = 1e-6;  // m3/s.
  // Whether a material fully blocks the face between cells 1 and 3 (the scene of the reference), or the face is an
  // open liquid face (the open twin).
  bool has_near_material_face = true;
  // Whether the plate is a free solid (the equations hold its mass, its pushes and its motion before pressure), or a
  // driven solid at the motion `solid_velocity` and `solid_angular_velocity` give: the liquid at its faces is given at
  // that motion, in the velocity before pressure and in the geometry's solid normal velocity (so each piece's
  // solid_volume_rate is A x the profile), and the equations hold no free solid. The joint solve accepts the driven
  // plate (and, with `has_near_material_face` false, the whole scene).
  bool has_free_solid = true;
  // The blocking-material face between cells 1 and 3, a y face, closed.
  double near_face_blocked_area = 0.004;  // m2, the part of the piece that the material blocks and moves.
  double near_face_mass = 0.12;  // kg.
  double near_face_velocity_before = 0.06;  // m/s along +y.
  // The sealed gas blob in cell 0.
  double gas_volume = 1e-3;  // m3.
  double heat_ratio = 1.4;
  double background_pressure = 101325;  // Pa absolute.
  double blob_pressure_above_atmosphere = 30;  // Pa, the carried value.
  double blob_reference_offset = 5;  // Pa above the background, at the blob's connections.
  double heat_volume_rate = 2e-6;  // m3/s.
  double boundary_volume_rate = 0.5e-6;  // m3/s.
  // The free solid, the plate over cells 4 to 7. The origin is its centre of mass; V and Omega are about it, in world
  // axes.
  double solid_mass = 0.5;  // kg.
  Vec3 solid_origin = {.x = 0.12, .y = 0.08, .z = 0.24};  // m.
  Mat3 solid_inertia = {
      // kg m2, about the origin, world axes.
      .xx = 1.2e-3,
      .xy = 1e-4,
      .xz = -5e-5,
      .yx = 1e-4,
      .yy = 1.0e-3,
      .yz = 8e-5,
      .zx = -5e-5,
      .zy = 8e-5,
      .zz = 0.9e-3,
  };
  Vec3 solid_velocity = {.x = 0.02, .y = -0.01, .z = 0.005};  // m/s, of the origin.
  Vec3 solid_angular_velocity = {.x = 0.1, .y = -0.2, .z = 0.3};  // rad/s.
};

// Water over a springy layer, with an optional free box in the water.
//
// Grid: cells of `cell_width` over [0, 0.2]^2 x [0, 0.4] m (4 x 4 x 8 cells at 0.05 m, pressure's
//   kCoarseSnowLayerGrid, and 8 x 8 x 16 at 0.025 m); liquid of `density` and `viscosity` from the layer's top at
//   z 0.1 m (pressure's kSnowTopHeight) to z 0.3 m (kWaterTopHeight), air above. Solids: 1 the domain box, its four
//   sides and floor closed, slip length 0; with `has_free_box` 2 the free box, a contact::Box of `free_box.side` m
//   centred at `free_box.centre`, its faces on cell planes, slip length 0, `box_density` kg/m3, at rest before
//   gravity. The layer is not a solid of the list: it is the half space below its top, which the geometry treats as
//   solid (the distance of the layer and the box taken together and snapped by the plane rule), and its top faces
//   (one for each column) are the blocking-material faces (pressure's BuildBlockingMaterialFacesForTest, the box's
//   faces left out) and the near faces, one for each, in ascending face place. Each top face is a spring of
//   `spring_stiffness` N/m and carries the face mass of `layer_density` x w^3: its velocity before pressure is dt (-k x
//   - m g) / m, with x the extension x* + `start_offset` of the rest extension x* = -(A p_1 + m g) / k, A = w^2 and p_1
//   the hydrostatic pressure of the lowest water cell. The box's pushes are those of every liquid cell beside it, each
//   through the face between them, its motion before pressure is -g dt on Vz, and its free_cubes entry gives the pieces
//   it closes the flow of that motion (ApplyFreeSolidFlows).
//   The box needs a clearance of at least two cells between it and each wall and the layer: a channel one cell across
//   between two closed sides closes whole, so at 0.05 m, where the box 0.1 m wide centred at (0.1, 0.1, 0.2) leaves
//   one cell on each side, every liquid cell under the box's top plane is solid and the scene does not build.
struct SpringyLayerSettings {
  double cell_width = pressure::kCoarseSnowLayerGrid.cell_width;  // m.
  double dt = 0.01;  // s.
  double density = 1000;  // kg/m3, of the water.
  double viscosity = 1;  // Pa s.
  double gravity = 9.81;  // m/s2, along -z.
  double layer_density = 300;  // kg/m3.
  double spring_stiffness = 475;  // N/m for each top face.
  // m: the extension of the layer's top faces beyond the rest extension x* at the start of the step. The default is
  // 0.1 of a cell width.
  double start_offset = 0.005;
  bool has_free_box = false;
  CubePlacement free_box = {.centre = {.x = 0.1, .y = 0.1, .z = 0.2}, .side = 0.1};
  double box_density = 1000;  // kg/m3.
};

// A light layer floating in a bath.
//
// Grid: 16 x 2 x 12 cells of 0.025 m over [0, 0.4] x [0, 0.05] x [0, 0.3]. Water of `density` and `viscosity` up to the
//   free surface at z `free_surface_height`. Solids: 1 the domain box, its four sides and floor closed, slip length 0.
//   The layer is a box of `layer_density`, 0.1 m thick, over x in [0, 0.2], its bottom at `layer_bottom_height`; as
//   in the layer above it is solid to the geometry and not a solid of the list. Its 16 bottom faces are the
//   blocking-material faces and the near faces, each of mass `layer_density` x w^2 x 0.1 m, at the velocity -g dt
//   before pressure.
struct BathLayerSettings {
  double dt = 0.01;  // s.
  double density = 1000;  // kg/m3, of the water.
  double viscosity = 1;  // Pa s.
  double gravity = 9.81;  // m/s2, along -z.
  double layer_density = 200;  // kg/m3.
  double layer_bottom_height = 0.1375;  // m.
  double free_surface_height = 0.1575;  // m.
};

// A column of water between two open ends, with sealed gas above it.
//
// Grid: 2 x 2 x 16 cells of 0.025 m over [0, 0.05]^2 x [0, 0.4]; water from z 0.05 m (over the open floor) to z 0.25 m,
//   `density` and `viscosity`. Solids: 1 the domain box, its four sides and top closed, slip length 0. The gas is the
//   24 cells above the water, one sealed blob of volume A x 0.15 m (3.75e-4 m3), background pressure the atmosphere,
//   heat ratio 1.4, carried pressure `blob_pressure_above_atmosphere` above the atmosphere and `heat_volume_rate`
//   m3/s of heat.
struct GasColumnSettings {
  double dt = 0.01;  // s.
  double density = 1000;  // kg/m3.
  double viscosity = 0.1;  // Pa s.
  double gravity = 9.81;  // m/s2, along -z.
  double blob_pressure_above_atmosphere = 0;  // Pa.
  double heat_volume_rate = 0;  // m3/s.
};

// The heated pocket of pressure's tests: water to z 0.2 m in a box of 0.2 x 0.2 x 0.4 m (4 x 4 x 8 cells of 0.05 m)
// over a closed floor, the 0.008 m3 of gas above it one sealed blob that takes pressure's BuildHeatedPocket heat.
// Solids: 1 the domain box, closed on every side, slip length 0.
struct HeatedPocketSettings {
  double dt = 0.03;  // s.
  double density = 1000;  // kg/m3.
  double viscosity = 1;  // Pa s.
  double gravity = 9.81;  // m/s2, along -z.
  double blob_pressure_above_atmosphere = 0;  // Pa.
};

// A one-cell layer dragged by the shear of a liquid under a moving plate.
//
// Grid: `cells_along_x` x 2 x 3 cells of w = 0.0025 m (4: [0, 0.01] x [0, 0.005] x [0, 0.0075] m; two cells across y,
//   as a channel of one cell would close whole). Liquid: `density` and `viscosity` in z [w, 3 w] (the upper two layers
//   of cells), no gravity. Solids: 1 the domain box, its x and y sides and its bottom closed, the top open, slip length
//   +infinity; 2 the plate, a driven contact::FlatSolid at z 3 w = 0.0075 m (normal -z) that moves +x at `plate_speed`,
//   slip length 0. The layer is the bottom layer of cells, z [0, w]: solid to the geometry and not a solid of the list,
//   like the springy layer. Its interior X faces (`cells_along_x` - 1 planes x 2 cells across y, at z w / 2) are the
//   near material faces, each of mass `layer_areal_mass` x w^2 (the layer's mass over the footprint w x w of the face)
//   and velocity before pressure 0, with no blocking face: the layer moves along +x, and no flow crosses its faces. The
//   X faces at both x ends, in the layer's cells and in the two layers of liquid, are given, in both arrays
//   (the velocity before pressure and the geometry's solid normal velocity, so each piece's solid volume rate is A x
//   its velocity): 0 until ApplyDraggedLayerEnds gives them a profile.
struct DraggedLayerSettings {
  int cells_along_x = 4;  // At least 2.
  double layer_areal_mass = 50;  // kg/m2: sigma.
  double plate_speed = 1e-3;  // m/s along +x.
  double viscosity = 1;  // Pa s.
  double density = 1000;  // kg/m3.
  double dt = 0.01;  // s.
};

// The shape of a free cube that closes face pieces of the liquid: an axis-aligned cube whose faces lie on cell planes.
struct FreeCubeShape {
  Vec3 centre{};  // m, the cube's centre and the origin of its motion (its centre of mass).
  double half_side = 0;  // m.
  std::uint32_t free_solid_index = 0;  // Its entry in ViscousScene::free_solids and its six numbers of motion.
};

// The shape of a free sphere that closes face pieces of the liquid.
struct FreeSphereShape {
  Vec3 centre{};  // m, the sphere's centre and the origin of its motion.
  double radius = 0;  // m.
  std::uint32_t free_solid_index = 0;  // Its entry in ViscousScene::free_solids and its six numbers of motion.
};

// A built scene. Held by a unique_ptr: the equations and the geometry point into the members, so the object is not
// moved or copied.
struct ViscousScene {
  // The grid, the solid distance and velocity, the pressure buffers, the geometry of the step (with the cell eighths
  // and the face piece centres) and the arrays that the equations read. Declared first, so it is destroyed last.
  std::unique_ptr<pressure::EquationScene> pressure_scene;
  // The equations of the pressure solve built from the scene's inputs, blocking_faces included.
  pressure::PressureEquations equations;
  // The blocking-material faces given to the equations, ascending by face place. Empty except in the coupled terms
  // scene.
  std::vector<pressure::BlockingMaterialFace> blocking_faces;
  // The sealed gas blobs given to the equations, with their blob of each cell and their gas pressure above the
  // background by cell (the equations read the arrays when they are built). Empty and unset except in the coupled
  // terms scene.
  std::vector<pressure::SealedGasBlob> sealed_gas_blobs;
  std::optional<pressure::HeldCellValues<std::uint32_t>> sealed_gas_blob_of_cell;
  std::optional<pressure::HeldCellValues<double>> gas_pressure_above_background;
  // The motion before pressure of each free solid given to the equations, 6 numbers for a solid (V then Omega).
  std::vector<double> free_solid_motion_before_pressure;
  // The near material faces and the free solids as the rate points take them (RatePointInputs::material_faces and
  // free_solids). Empty except in the coupled terms scene.
  std::vector<ViscousMaterialFace> material_faces;
  // The spring of each near material face, N/m (0: none), and its extension in m, one for each entry of
  // `material_faces` (empty without a spring): the scene's start of a step reads the extension, and a step carrying the
  // solved velocity of a near face advances it (ApplyStepStart).
  double material_face_spring_stiffness = 0;
  std::vector<double> material_face_extension;
  std::vector<FreeSolidForViscousSolve> free_solids;
  // The free cubes whose motion before pressure ApplyFreeSolidFlows gives to the geometry, as the solid flow through
  // the face pieces they close: the floating cube scene's cube and the springy layer's free box. The coupled terms
  // scene's plate holds none: its pieces take the flow of its motion from the plate's solid velocity in the geometry.
  std::vector<FreeCubeShape> free_cubes;
  // The free spheres whose motion before pressure ApplyFreeSolidFlows gives to the geometry, as the flow through the
  // closed part of each face piece they cover: the settling sphere scene's sphere.
  std::vector<FreeSphereShape> free_spheres;
  std::vector<contact::Solid> solids;  // Ascending solid_id, from 1.
  std::vector<double> solid_slip_length;  // m, one for each entry of `solids`.
  // Pa s, by cell place: the liquid's in every cell with filled_volume > 0 (a kAir surface cell that holds liquid
  // included), else 0.
  std::vector<double> cell_viscosity;
  double step_duration = 0;  // s.
  double gravity = 0;  // m/s2, along -z.
  double smallest_cell_width = 0;  // m, the w of the plane rule.
};

// Builds a scene of the settings given, with the equations built. A solid that fails contact::CheckSolid, a
// size that the settings do not allow or a count that is not a whole number of cells is kBadInput.
//
// Fails: kBadInput        a setting outside its stated range
//        (others)         the failure of a pressure builder, of the geometry or of the equations
std::expected<std::unique_ptr<ViscousScene>, pressure::PressureFailure> BuildViscousScene(
    const ShearChannelSettings& settings
);
std::expected<std::unique_ptr<ViscousScene>, pressure::PressureFailure> BuildViscousScene(
    const PlanarExtensionSettings& settings
);
std::expected<std::unique_ptr<ViscousScene>, pressure::PressureFailure> BuildViscousScene(
    const LiquidBlockInAirSettings& settings
);
std::expected<std::unique_ptr<ViscousScene>, pressure::PressureFailure> BuildViscousScene(
    const SyrupColumnSettings& settings
);
std::expected<std::unique_ptr<ViscousScene>, pressure::PressureFailure> BuildViscousScene(
    const StretchedLayerSettings& settings
);
std::expected<std::unique_ptr<ViscousScene>, pressure::PressureFailure> BuildViscousScene(
    const ClosedBoxSettings& settings
);
std::expected<std::unique_ptr<ViscousScene>, pressure::PressureFailure> BuildViscousScene(
    const FloatingCubeSettings& settings
);
std::expected<std::unique_ptr<ViscousScene>, pressure::PressureFailure> BuildViscousScene(
    const CoupledTermsSceneSettings& settings
);
std::expected<std::unique_ptr<ViscousScene>, pressure::PressureFailure> BuildViscousScene(
    const SpringyLayerSettings& settings
);
std::expected<std::unique_ptr<ViscousScene>, pressure::PressureFailure> BuildViscousScene(
    const BathLayerSettings& settings
);
std::expected<std::unique_ptr<ViscousScene>, pressure::PressureFailure> BuildViscousScene(
    const GasColumnSettings& settings
);
std::expected<std::unique_ptr<ViscousScene>, pressure::PressureFailure> BuildViscousScene(
    const HeatedPocketSettings& settings
);
std::expected<std::unique_ptr<ViscousScene>, pressure::PressureFailure> BuildViscousScene(
    const DraggedLayerSettings& settings
);
std::expected<std::unique_ptr<ViscousScene>, pressure::PressureFailure> BuildViscousScene(
    const BoxInLiquidBlockSettings& settings
);
std::expected<std::unique_ptr<ViscousScene>, pressure::PressureFailure> BuildViscousScene(
    const ShearedPlateSettings& settings
);
std::expected<std::unique_ptr<ViscousScene>, pressure::PressureFailure> BuildViscousScene(
    const InclinedShearSettings& settings
);
std::expected<std::unique_ptr<ViscousScene>, pressure::PressureFailure> BuildViscousScene(
    const RotatingCylinderSettings& settings
);
std::expected<std::unique_ptr<ViscousScene>, pressure::PressureFailure> BuildViscousScene(
    const SettlingSphereSettings& settings
);

// Gives the X faces at both x ends of a scene built from DraggedLayerSettings the velocity `profile(height)` along +x,
// `height` the z of the face's centre (m), in both arrays: the velocity before pressure and the geometry's solid volume
// rate (A x velocity). The faces of the scene's equations read both, so the call is made before ApplyStepStart builds
// the equations of the step. Every other face is left as it is.
void ApplyDraggedLayerEnds(ViscousScene& scene, const std::function<double(double height)>& profile);

// Gives the geometry the solid flow of every free cube and free sphere of `scene`: each face piece that is closed (open
// area 0) and lies between a cell whose centre is inside the cube and a cell whose centre is outside gets
// `solid_volume_rate` = area x (V + Omega x (r - centre)) . e_axis, with V and Omega the cube's motion before pressure
// (`free_solid_motion_before_pressure`), r the piece's centre and e_axis the piece's axis (m3/s, toward +axis). A
// sphere's flow is the same with the blocked area (area - open area) of each piece whose centre lies within the radius
// plus a cell diagonal (the smallest cell width times the square root of 3) of the centre, closed or partly closed.
//
// Why: pressure's free solid term is the flow of the change of motion over the step, push . (xi - xi_before), so the
//   geometry must carry the flow of xi_before for the cells beside the cube to see the cube's whole motion. With a flow
//   of 0 they see a cube that moves by the change only: at rest before pressure, a cube that sinks at 0.1 m/s leaves
//   the liquid at rest. The stretch points do not read these values: they read the part of a piece that a free solid
//   blocks, whole (the cube's pieces) or in part (the sphere's), at the solid's unknown motion.
// Example: a cube moving at V = (0, 0, -0.1) m/s with no turn, cells of 0.01 m: the piece under the cube and the piece
//   over it each carry 1e-4 x -0.1 = -1e-5 m3/s; the pieces of its x and y sides carry 0.
// Requires: the scene's equations are built after the call (ApplyStepStart rebuilds them), because the equations read
//   the flow imbalance of the geometry when they are built. Every other piece is left as it is.
void ApplyFreeSolidFlows(ViscousScene& scene);

// The plane rule: gives 0 for a distance within kSolidPlaneTolerance x `smallest_cell_width` of 0, else the distance.
//
// Why: a solid plane on a lattice plane of cells that are not a binary fraction (0.04 m with cells of 0.01 m) gives a
//   distance of about 1e-18 m at its lattice points, and pressure's geometry reads an exact 0 as "on the plane".
// Units: m.
// Example: (1e-12, 0.01) gives 0, since 1e-12 <= 1e-9 x 0.01 = 1e-11; (2e-11, 0.01) gives 2e-11.
inline double SnapSolidDistance(double distance, double smallest_cell_width) {
  return std::abs(distance) <= kSolidPlaneTolerance * smallest_cell_width ? 0.0 : distance;
}

// What CheckSolidFacesClosed found wrong.
enum class SolidFacesProblem : std::uint8_t {
  kCellCrossed,  // A cell has corners strictly inside and strictly outside the solid: a plane off the lattice.
  kFaceOpen,  // A face piece whose four corners lie on the solid has an open area above 0.
  kCellNotSolid,  // A cell whose centre is inside the solid has a content other than kSolid.
  kBlockingFaceBesideSolid,  // A blocking-material face has the solid's cell at one end.
  kUnknownSolid,  // `solid_id` is not the id of a solid of the scene.
};

// The first problem of CheckSolidFacesClosed, and where.
struct SolidFacesFailure {
  SolidFacesProblem problem = SolidFacesProblem::kCellCrossed;
  std::uint32_t place = grid::kNoIndex;  // The cell place, or the face place of the problem.
};

// Checks that pressure's geometry of `scene` treats the solid `solid_id` as the plane rule says, before a test runs on
// it: no cell is crossed by the solid (its corners, snapped, are not of both signs strictly), every face piece whose
// four corners lie on the solid is closed (open area 0), every cell whose centre is inside the solid is kSolid, and no
// blocking-material face of the scene has such a cell at an end. The distances are those of the solid alone,
// ComputeDistanceToSolid at its start pose snapped by SnapSolidDistance.
//
// Order: the cells in ascending cell place (a crossed cell before a cell that is not solid, cell by cell), then the
// face pieces in ascending face place, then the blocking faces in order; the first problem is returned.
// Fails: kUnknownSolid (place kNoIndex) when `solid_id` is not the id of a solid of the scene; else the first problem.
std::expected<void, SolidFacesFailure> CheckSolidFacesClosed(const ViscousScene& scene, std::uint32_t solid_id);

}  // namespace fluidity::viscosity::testing
