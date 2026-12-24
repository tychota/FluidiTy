// Test-only: the values that the viscous traction tests of `main` expect, copied and rotated to Z up.
//
// Purpose: give the comparison test one place where every number of `main` is written with the file and the
//   expression it was read from, so a reader repeats each read with `git show main:<path>` and finds the same number.
//
// Idea: `main` checks the traction of its coupled viscosity and pressure solve on two scenes, a planar extension of
//   two liquids (ExpectPlanarExtensionTraction) and a Couette flow of two liquids between a moving plate and a base
//   (ExpectMovingWallCouetteTraction), both in `main:native/tests/mac_viscous_traction_cases.h` at the commit
//   9d5ea0784e53. Both are the cases of `main` on a grid of equal cells. `main` is Y up and the rebuild is Z up, so
//   each vector and each position is turned by the matrix {1,0,0},{0,0,-1},{0,1,0} (design 06, "Foundation quarter
//   turn"): a vector (a, b, c) of `main` is (a, -c, b) here, and a position likewise. Only the second and third
//   components move: the old Y (up) becomes the new Z, and the old Z (depth) becomes the new -Y. The planar extension
//   u = (x - 0.5, 0.5 - y, 0) of `main` is u = (x - 0.5, 0, 0.5 - z) here, the same field as PlanarExtensionSettings
//   states. The Couette flow along x, between the planes y 0 and y 1, is a flow along x between the planes z 0 and z 1.
//   The number of cells along the depth differs (1 in `main`, 2 here), and so does what closes the ends of the
//   Couette strip (exact inlet and outlet traces in `main`, a sticking end in the scene here): the values below are
//   the values of `main`, not of this layout.
//
// Owns:    the constants of namespace main_comparison
// Uses:    nothing
// Used by: tests/viscosity/viscosity_main_comparison.test.cc
// Read:    docs/superpowers/specs/modules/06-viscosity-design.md section 7, "Comparison with `main`"

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <array>

namespace fluidity::viscosity::testing::main_comparison {

// ---- The cases, shared by both scenes ----

// The cells across of the two scenes: `for (const int resolution : {16, 32})` at
// `main:native/tests/mac_viscous_traction_cases.h` lines 101 and 207; the cell width is 1 / cells across.
inline constexpr std::array<int, 2> kCellsAcross = {16, 32};

// The step durations (s): `for (const double step_duration : {0.005, 0.0025})` at the same file, lines 104 and 211.
inline constexpr std::array<double, 2> kStepDurations = {0.005, 0.0025};

// The viscosity above the change over the viscosity below it, which is 1 Pa s:
// `for (const double viscosity_ratio : {1.0, 10.0, 1000.0})` at the same file, lines 106 and 213.
inline constexpr std::array<double, 3> kViscosityRatios = {1.0, 10.0, 1000.0};

// The change of viscosity lies at half the length of the cells across, 0.5 m. Planar extension, line 115 of that
// file: `cell_index.x < resolution / 2 ? 1.0 : viscosity_ratio` (x stays x). Couette, line 224: the same with
// `cell_index.y` (the old y is z here).
inline constexpr double kChangeOfViscosityPosition = 0.5;  // m.

// ---- Planar extension ----

// The centre of the extension field (m) in every coordinate it uses. Line 121 of that file:
// `extension_velocity{world_position->x - 0.5, 0.5 - world_position->y, 0.0}`, so u_x = x - 0.5 and u_old_y = 0.5 - y.
// Turned: u = (x - 0.5, 0, 0.5 - z); the third component of `main` (0) moves to the second, with its sign.
inline constexpr double kExtensionCentre = 0.5;

// The normal traction (Pa) that every cell beside the change must show, with the pressure constant of `main`. Line 158
// of that file: `normalized_error = (traction + 2.0) / 2.0`, so the expected traction is -2. `main` computes the
// traction as `2 mu du/dx - (4 + p)` (lines 156 and 157), so the 4 is a constant that `main` adds to the pressure of
// a closed box. The pressure of a closed box has no physical constant, and the rebuild's solve fixes its mean to 0.
// So the test removes the constant of its own pressure, the mean traction over the cells it measures, and adds back
// -2, which leaves the difference from -2 as `main` writes it. The test prints the mean it removes.
inline constexpr double kExtensionNormalTraction = -2.0;  // Pa, with the pressure constant of `main`.

// The scale that `main` divides a traction error by (Pa): the `/ 2.0` of line 158.
inline constexpr double kExtensionTractionScale = 2.0;

// The cells where `main` reads the normal traction are the two columns beside the change. Line 148 of that file:
// `cell_x != resolution / 2 - 1 && cell_x != resolution / 2` skips every other cell. Here the columns are the same
// ones (x index n / 2 - 1 and n / 2); each has the cells of the depth (2 here) and of the height n.
inline constexpr int kExtensionColumnsBesideChange = 2;

// The shear matrix rows that `main` reads are those whose lowest cell has x index n / 2 - 2 or n / 2: the edges at
// x = 0.5 - w and x = 0.5 + w, one cell to either side of the change. Line 174 of that file:
// the test of `low_x` there skips every other matrix row, and the axes are (x, y), here (x, z). The edge planes, in
// cell widths from the change:
inline constexpr std::array<double, 2> kExtensionShearEdgeOffsets = {-1.0, 1.0};

// The limits of `main`, on the normalized errors: line 192, `EXPECT_LE(normal_rms, 0.05)`; line 193,
// `EXPECT_LE(max_normal_error, 0.10)`; line 194, `EXPECT_LE(max_tangential_error, 0.01)`. The first is the larger of
// the two sides' root mean squares of the normalized normal error, the second the largest |normalized normal error|
// over the cells read, the third the largest |normalized shear traction|. Lines 183 and 184 form that as the weight of
// the matrix row times its shear sum over 4 w^3; the Couette check forms the stress from the same product over 2 V
// (line 319), so the extension's value is the shear stress over 2 Pa: here `2 mu rate` of the point over
// `kExtensionTractionScale`.
inline constexpr double kExtensionNormalRmsLimit = 0.05;
inline constexpr double kExtensionNormalMaxLimit = 0.10;
inline constexpr double kExtensionShearTractionLimit = 0.01;  // Over 2 Pa: the expected shear traction is 0.

// ---- Couette flow between a moving plate and a base ----

// The stress (Pa) of the steady flow of the two liquids, a function of the ratio. Line 220 of that file:
// `const double expected_shear = 2.0 / (1.0 + 1.0 / viscosity_ratio)`.
constexpr double ComputeMainCouetteShear(double viscosity_ratio) {
  return 2.0 / (1.0 + (1.0 / viscosity_ratio));
}

// The velocity along x (m/s) at the height `height` (m) of that flow. Lines 232 and 233 of that file:
// `expected_shear * (std::min(position->y, 0.5) + std::max(position->y - 0.5, 0.0) / viscosity_ratio)`, with the old y
// as the height z here.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters): a height and a ratio, named at the one call.
constexpr double ComputeMainCouetteVelocity(double height, double viscosity_ratio) {
  const double lower_part = height < 0.5 ? height : 0.5;
  const double upper_part = height > 0.5 ? height - 0.5 : 0.0;
  return ComputeMainCouetteShear(viscosity_ratio) * (lower_part + (upper_part / viscosity_ratio));
}

// The scale that `main` divides a Couette traction error by (Pa): `constexpr double kStressScale = 2.0` at line 206 of
// that file.
inline constexpr double kCouetteTractionScale = 2.0;

// The normal traction that every cell must show (Pa). Lines 300 to 305 of that file: the error
// twice the viscosity times the normal rate along the old y (here z), less the cell pressure, over the scale, is taken
// from the expected value 0. A flow along x between planes of constant z has no pressure, so the pressure constant
// of the box does not matter.
inline constexpr double kCouetteNormalTraction = 0.0;

// The limits of `main`, on the errors over the scale: line 324, `EXPECT_LE(max_normal_error, 0.05)`; line 325,
// `EXPECT_LE(max_shear_error, 0.05)`, over line 320: `std::abs(traction - expected_shear) / kStressScale`.
inline constexpr double kCouetteNormalLimit = 0.05;
inline constexpr double kCouetteShearLimit = 0.05;

}  // namespace fluidity::viscosity::testing::main_comparison
