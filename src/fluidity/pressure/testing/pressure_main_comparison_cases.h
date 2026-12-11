// The pressure cases of the old code, with the values the old tests state for each.
//
// Purpose: give the comparison of the pressure formulas and solves with the code they replace one list of cases,
//   each with its inputs and the values the old tests state written out as data, so the comparison needs no code from
//   the old branch.
//
// Idea: the old code (branch main) built the pressure system in `main:native/src/mac_pressure_3d_system.cc`, solved it
//   in `main:native/src/mac_pressure_3d.cc`, and kept the liquid's pressure law in `main:native/src/liquid_eos.cc`, the
//   gas of a pocket in `main:native/src/liquid_cavity.cc` and the curvature in
//   `main:native/include/fluidity/base/liquid_boundary_geometry_math_3d.h` (ComputeGeometry). Its tests call them with
//   the inputs below. Main was not built or run for this list: every value is one that an old test writes, at the file
//   and line named in the case. A value the old tests do not state is not here.
//
//   Axes. The pressure of a graph does not depend on a direction of gravity, and the old fixtures of the two-cell
//   cases and of the explicit graphs have none, so no case is turned: each is built on this code's grid with the same
//   numbers. Where an old face faces the other way, the case says which sign it keeps. The old two-cell outlet lies on
//   the high side of its cell, this code's on the low Y side; the case states the speed leaving the cell, which both
//   codes give with the same value.
//
//   Where each comparison tolerance comes from. The old tests compared a formula with 1e-12 or 1e-15 and a solve with
//   the stopping limit of its solver: 1e-6 for the pressures of the two-cell graphs and 2e-5 for the explicit graphs
//   (and 5e-6 m3/s for their face flows). The comparison keeps 1e-12 relative for formulas and coefficients, and
//   allows twice each old stopping limit for a solve.
//
//   Sign conventions of the old code that differ from this code's, and how a case maps them:
//   - The old flux of a moving solid into a cell, and the old target for the flow out of a cell, enter the cell like
//     this code's solid_volume_rate into the cell and added_volume_rate: positive means the cell gains volume.
//   - The old pressures of a sealed graph are fixed by an anchor cell at pressure 0; this code removes the
//     pressure_offset of the blob, so only pressure differences between cells of one blob are compared.
//
// Cases left out. kLeftOutCases lists each old test of the pressure area that states no value to compare, or states
//   a value this code has no function for, with the reason and the test of this code that covers it.
//
// Owns:    kNotStated, the old stopping limits, LawExpectation, PressureLawCase, BuildPressureLawCases,
// GasPressureCase,
//          BuildGasPressureCases, GasMergeCase, kGasMergeCase, ComputeMergedPressureOfMainTest, CapillaryStepLimitCase,
//          kCapillaryStepLimitCase, CurvatureField, CurvatureCase, CurvatureDistances, BuildCurvatureCases,
//          BuildCurvatureDistances, TwoCellCase, kTwoCellCases, ExplicitGraphCase, kExplicitGraphCases,
//          kExplicitGraphFluxes, the explicit graph constants, SingleCellCase, kSingleCellCases, SnowSolveCase,
//          kSnowSolveCases, LeftOutCase, kLeftOutCases
// Uses:    CPU-only guard (base/cpu_only.h), PressureLawKind (pressure/pressure_law.h), kCurvaturePointCount,
//          ToCurvaturePointOffset (pressure/surface_tension.h)
// Used by: tests/pressure/pressure_main_comparison.test.cc
// Read:    docs/method-paper/fluidity-method.typ <sec-pressure>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <string_view>
#include <vector>

#include "fluidity/grid/grid_ids.h"
#include "fluidity/pressure/pressure_law.h"
#include "fluidity/pressure/surface_tension.h"

namespace fluidity::pressure::main_comparison {

// The value of a field that the old test does not state.
inline constexpr double kNotStated = std::numeric_limits<double>::quiet_NaN();

// The old test file of the snow solves, on branch main.
inline constexpr std::string_view kSnowTestFile = "native/tests/test_m5_planar_coupling_3d.cc";

// The old stopping limits, as the old tests wrote them as the tolerance of a solve. A solve is compared at twice these.
inline constexpr double kOldTwoCellPressureLimit =
    1e-6;  // Pa. `main:native/tests/test_mac_pressure_3d_system.cc` lines 348 and 77.
inline constexpr double kOldExplicitPressureLimit =
    2e-5;  // Pa. `main:native/tests/test_mac_pressure_3d_system.cc` line 395.
inline constexpr double kOldExplicitFlowLimit =
    5e-6;  // m3/s. `main:native/tests/test_mac_pressure_3d_system.cc` line 407.
inline constexpr double kOldConnectedSnowLimit = 2e-6;  // Pa and m/s. Line 352 of the file named by kSnowTestFile.
inline constexpr double kFormulaTolerance = 1e-12;  // Relative, no unit. The comparison of a formula or a coefficient.

// ---- The pressure law of a liquid -------------------------------------------------------------------------------

// What the old test expects of one pressure law call.
enum class LawExpectation : std::uint8_t {
  kValues,  // The call succeeds with the stated volume ratio, density and bulk stiffness (kNotStated: not stated).
  kVolumeRatioAboveOne,  // The call succeeds and the volume ratio is above 1 (a liquid in tension).
  kOutOfRange,  // The call fails: the stiffness reaches 0 (this code's kPressureLawOutOfRange).
};

// One call of the old `main:EvaluateLiquidEosAtPressure3D` in `main:native/tests/test_liquid_eos.cc`. The old rest
// sound speed and rest density are this code's PressureLaw fields of the same names.
struct PressureLawCase {
  int source_line = 0;  // Line of the call in `main:native/tests/test_liquid_eos.cc`.
  std::string_view old_test;
  PressureLawKind kind = PressureLawKind::kSteadyStiffness;
  double rest_density = 0;  // kg/m3.
  double rest_sound_speed = 0;  // m/s.
  double pressure_above_atmosphere = 0;  // Pa.
  LawExpectation outcome = LawExpectation::kValues;
  double expected_volume_ratio = kNotStated;  // No unit.
  double expected_density = kNotStated;  // kg/m3.
  double expected_bulk_stiffness = kNotStated;  // Pa.
};

// The five calls of HenckyAndExactIncompressibleStates (lines 145 to 158) and TaitTangentAndTensileLimit (lines 161 to
// 175) that state a value, in the order of the file. The old kHencky law is this code's kSteadyStiffness and the old
// kTait law its kStiffensUnderPressure. The old sound speed outputs (sqrt(2), 16) are not compared: this code's state
// has no sound speed.
//
// Example: the first case is rest density 1000 kg/m3, rest sound speed 2 m/s (K0 = 4000 Pa) at 4000 ln 2 Pa: volume
// ratio 0.5, density 2000 kg/m3, bulk stiffness 4000 Pa.
inline std::array<PressureLawCase, 5> BuildPressureLawCases() {
  return std::array<PressureLawCase, 5>{
      PressureLawCase{
          .source_line = 146,
          .old_test = "HenckyAndExactIncompressibleStates",
          .kind = PressureLawKind::kSteadyStiffness,
          .rest_density = 1000,
          .rest_sound_speed = 2,
          .pressure_above_atmosphere = 4000 * std::numbers::ln2,
          .outcome = LawExpectation::kValues,
          .expected_volume_ratio = 0.5,
          .expected_density = 2000,
          .expected_bulk_stiffness = 4000,
      },
      PressureLawCase{
          .source_line = 152,
          .old_test = "HenckyAndExactIncompressibleStates",
          .kind = PressureLawKind::kSteadyStiffness,
          .rest_density = 1000,
          .rest_sound_speed = std::numeric_limits<double>::infinity(),
          .pressure_above_atmosphere = 1e30,
          .outcome = LawExpectation::kValues,
          .expected_volume_ratio = 1,
          .expected_density = 1000,
          .expected_bulk_stiffness = std::numeric_limits<double>::infinity(),
      },
      PressureLawCase{
          .source_line = 163,
          .old_test = "TaitTangentAndTensileLimit",
          .kind = PressureLawKind::kStiffensUnderPressure,
          .rest_density = 7,
          .rest_sound_speed = 2,
          .pressure_above_atmosphere = 508,
          .outcome = LawExpectation::kValues,
          .expected_volume_ratio = 0.5,
          .expected_bulk_stiffness = 3584,
      },
      PressureLawCase{
          .source_line = 171,
          .old_test = "TaitTangentAndTensileLimit",
          .kind = PressureLawKind::kStiffensUnderPressure,
          .rest_density = 7,
          .rest_sound_speed = 2,
          .pressure_above_atmosphere = std::nextafter(-4.0, 0.0),
          .outcome = LawExpectation::kVolumeRatioAboveOne,
      },
      PressureLawCase{
          .source_line = 174,
          .old_test = "TaitTangentAndTensileLimit",
          .kind = PressureLawKind::kStiffensUnderPressure,
          .rest_density = 7,
          .rest_sound_speed = 2,
          .pressure_above_atmosphere = -4,
          .outcome = LawExpectation::kOutOfRange,
      },
  };
}

// ---- The gas of a pocket -----------------------------------------------------------------------------------------

// One call of the old `main:EvaluateLiquidCavity3D` in `main:native/tests/test_liquid_cavity.cc` and
// `main:native/tests/liquid_boundary_geometry_3d_cases.h`. The old
// heat ratio is 1.4 in each of them. The old inventory {initial_volume, initial_absolute_pressure} is the rest volume
// and rest pressure of this code's ComputeAirPocketPressure.
struct GasPressureCase {
  int source_line = 0;  // Line of the call in the file named by old_file.
  std::string_view old_file;
  std::string_view old_test;
  double rest_volume = 0;  // m3.
  double rest_pressure = 0;  // Pa, absolute.
  double volume = 0;  // m3. The pocket's volume at the call.
  double atmosphere_pressure = 0;  // Pa, absolute.
  double liquid_density = 0;  // kg/m3.
  double surface_tension = 0;  // N/m.
  double outward_curvature =
      0;  // 1/m. The old `main:exact_outward_interface_curvature`; the pocket's surface is concave.
  double expected_absolute_pressure = kNotStated;  // Pa.
  double expected_boundary_pressure_above_atmosphere =
      kNotStated;  // Pa: absolute minus atmosphere, plus tension times curvature.
  double expected_equivalent_radius = kNotStated;  // m.
  double expected_step_limit = kNotStated;  // s, with the old heat ratio 1.4.
};

// The three calls that state a pressure: `main:FixedInventoryCompressesAndFallsBelowResolution` (lines 477 to 483),
// `main:SubmergedSphereBalancesHydrostaticPressureAndSignedCurvature` (lines 458 to 475) and the capillary jump of
// `main:CavityGasPressureAddsSignedCapillaryJumpOnce` (`main:native/tests/liquid_boundary_geometry_3d_cases.h` lines
// 619 to 664).
//
// Example: the sphere of radius 0.25 m under 9810 Pa of water at 101325 Pa and sigma 0.072 N/m holds
// 101325 + 9810 + 2 x 0.072 / 0.25 Pa; its boundary pressure above the atmosphere is 9810 Pa and its step limit
// 0.5 x 0.25 / sqrt(4.2 x that pressure / 1000) s.
inline std::array<GasPressureCase, 3> BuildGasPressureCases() {
  constexpr double kRadius = 0.25;  // m
  constexpr double kSphereVolume = 4.0 * std::numbers::pi * kRadius * kRadius * kRadius / 3.0;  // m3
  constexpr double kAtmosphere = 101325.0;  // Pa
  constexpr double kHydrostatic = 9810.0;  // Pa
  constexpr double kSurfaceTension = 0.072;  // N/m
  const double sphere_pressure = kAtmosphere + kHydrostatic + 2.0 * kSurfaceTension / kRadius;  // Pa
  const double compressed_pressure = 100000.0 * std::pow(2.0, 1.4);  // Pa
  return std::array<GasPressureCase, 3>{
      GasPressureCase{
          .source_line = 477,
          .old_file = "native/tests/test_liquid_cavity.cc",
          .old_test = "FixedInventoryCompressesAndFallsBelowResolution",
          .rest_volume = 1,
          .rest_pressure = 100000,
          .volume = 0.5,
          .atmosphere_pressure = 100000,
          .liquid_density = 1000,
          .expected_absolute_pressure = compressed_pressure,
          .expected_boundary_pressure_above_atmosphere = compressed_pressure - 100000.0,
      },
      GasPressureCase{
          .source_line = 458,
          .old_file = "native/tests/test_liquid_cavity.cc",
          .old_test = "SubmergedSphereBalancesHydrostaticPressureAndSignedCurvature",
          .rest_volume = kSphereVolume,
          .rest_pressure = sphere_pressure,
          .volume = kSphereVolume,
          .atmosphere_pressure = kAtmosphere,
          .liquid_density = 1000,
          .surface_tension = kSurfaceTension,
          .outward_curvature = -2.0 / kRadius,
          .expected_absolute_pressure = sphere_pressure,
          .expected_boundary_pressure_above_atmosphere = kHydrostatic,
          .expected_equivalent_radius = kRadius,
          .expected_step_limit = 0.5 * kRadius / std::sqrt(4.2 * sphere_pressure / 1000.0),
      },
      GasPressureCase{
          .source_line = 637,
          .old_file = "native/tests/liquid_boundary_geometry_3d_cases.h",
          .old_test = "CavityGasPressureAddsSignedCapillaryJumpOnce",
          .rest_volume = 1,
          .rest_pressure = 100019,
          .volume = 1,
          .atmosphere_pressure = 100000,
          .liquid_density = 1000,
          .surface_tension = 0.5,
          .outward_curvature = -2,
          .expected_boundary_pressure_above_atmosphere = 18,
      },
  };
}

// Two pockets that merge, `main:SplitAndMergePreserveAdditivePolytropicInventory`
// (`main:native/tests/test_liquid_cavity.cc` lines 240 to 267): a pocket of 2 m3 at 120000 Pa and one of 3 m3 at 280000
// Pa merge, then fill 4 m3 at the heat ratio 1.4.
struct GasMergeCase {
  int source_line = 0;
  double first_volume = 0;  // m3
  double first_pressure = 0;  // Pa, absolute.
  double second_volume = 0;  // m3
  double second_pressure = 0;  // Pa, absolute.
  double merged_volume = 0;  // m3. The volume the merged pocket fills.
};

inline constexpr GasMergeCase kGasMergeCase = {
    .source_line = 262,
    .first_volume = 2,
    .first_pressure = 120000,
    .second_volume = 3,
    .second_pressure = 280000,
    .merged_volume = 4,
};

// The old pressure of the merged pocket: ((2 p1^(1/1.4) + 3 p2^(1/1.4)) / 4)^1.4, written as the old test writes it on
// line 264, in Pa absolute.
inline double ComputeMergedPressureOfMainTest(const GasMergeCase& merge) {
  const double first_root = merge.first_volume * std::pow(merge.first_pressure, 1.0 / 1.4);
  const double second_root = merge.second_volume * std::pow(merge.second_pressure, 1.0 / 1.4);
  return std::pow((first_root + second_root) / merge.merged_volume, 1.4);
}

// The capillary step bound of two liquids, SharedLiquidInterfaceUsesSeriesResistanceAndOneJump
// (liquid_boundary_geometry_3d_cases.h lines 598 to 602): densities 1000 and 800 kg/m3, cell width 1 m, sigma
// 0.5 N/m give sqrt(1800 h^3 / (2 pi)) s.
struct CapillaryStepLimitCase {
  int source_line = 0;
  double density_low = 0;  // kg/m3
  double density_high = 0;  // kg/m3
  double cell_width = 0;  // m
  double surface_tension = 0;  // N/m
};

inline constexpr CapillaryStepLimitCase kCapillaryStepLimitCase = {
    .source_line = 600,
    .density_low = 1000,
    .density_high = 800,
    .cell_width = 1,
    .surface_tension = 0.5,
};

// ---- The curvature of the liquid surface ------------------------------------------------------------------------

// Which field of distances a curvature case reads.
enum class CurvatureField : std::uint8_t {
  kPlane,  // The distance x - 0.75 m of a plane, read at the cell with its centre at 0.5 m.
  kCapillaryLift,  // The cell whose distance is -0.01 m with 0.99 m at every point but 1.99 m on the high x side.
  kSphere,  // The distance |position - sphere centre| - radius - 0.01 m of a sphere of radius_in_widths widths.
};

// One call of the old ComputeGeometry in its curvature mode (liquid_boundary_geometry_3d_cases.h).
struct CurvatureCase {
  int source_line = 0;
  std::string_view old_test;
  CurvatureField field = CurvatureField::kPlane;
  double cell_width = 1;  // m.
  double radius_in_widths = 0;  // Only for kSphere.
  std::array<double, 3> direction_to_centre{};  // Unit vector from the cell to the sphere's centre; only for kSphere.
  double expected_curvature = 0;  // 1/m.
  double allowed_error = 0;  // The old test's bound: absolute for kPlane (1e-14), relative for kSphere (0.05).
  // Pa. The old link adds sigma times the curvature to the ambient pressure of the air end; kNotStated: no link.
  double ambient_pressure = kNotStated;
  double surface_tension = 0;  // N/m, with ambient_pressure.
  double expected_link_pressure = kNotStated;  // Pa.
};

// The distances an old curvature call reads, and this code's form of them: the distance at the cell centre and at the
// 18 curvature points in the order of ToCurvaturePointOffset.
struct CurvatureDistances {
  double centre_distance = 0;  // m.
  std::array<double, kCurvaturePointCount> distance{};  // m.
};

// The cases that state a curvature: PlaneAndSphereCenteredCurvature (lines 707 to 736: the plane, and a sphere of 8, 16
// and 32 widths seen in each of three directions) and CapillaryLiftOnceAndCorrectionMismatchControl (lines 745 to
// 754): gradient (0.5, 0, 0) and second derivatives diag(3, 2, 2) of the field give the curvature (2 + 2) / 0.5 = 8
// 1/m, and the old air end holds ambient 3 Pa + 0.072 N/m x 8 1/m = 3.576 Pa.
inline std::vector<CurvatureCase> BuildCurvatureCases() {
  std::vector<CurvatureCase> cases;
  cases.push_back({
      .source_line = 707,
      .old_test = "PlaneAndSphereCenteredCurvature",
      .field = CurvatureField::kPlane,
      .expected_curvature = 0,
      .allowed_error = 1e-14,
  });
  const std::array<std::array<double, 3>, 3> directions{
      std::array<double, 3>{1.0, 0.0, 0.0},
      std::array<double, 3>{0.6, 0.8, 0.0},
      std::array<double, 3>{1.0 / std::numbers::sqrt3, 1.0 / std::numbers::sqrt3, 1.0 / std::numbers::sqrt3},
  };
  for (const double radius_in_widths : {8.0, 16.0, 32.0}) {
    for (const auto& direction : directions) {
      cases.push_back({
          .source_line = 716,
          .old_test = "PlaneAndSphereCenteredCurvature",
          .field = CurvatureField::kSphere,
          .radius_in_widths = radius_in_widths,
          .direction_to_centre = direction,
          .expected_curvature = 2.0 / radius_in_widths,
          .allowed_error = 0.05,
      });
    }
  }
  cases.push_back({
      .source_line = 745,
      .old_test = "CapillaryLiftOnceAndCorrectionMismatchControl",
      .field = CurvatureField::kCapillaryLift,
      .expected_curvature = 8,
      .allowed_error = 1e-12,
      .ambient_pressure = 3,
      .surface_tension = 0.072,
      .expected_link_pressure = 3.576,
  });
  return cases;
}

// Builds the distances of a curvature case at its cell, from the field the old test wrote.
inline CurvatureDistances BuildCurvatureDistances(const CurvatureCase& curvature_case) {
  CurvatureDistances distances;
  const double width = curvature_case.cell_width;  // m
  const auto field_at = [&](double offset_x, double offset_y, double offset_z) {
    // The offsets are in widths from the cell centre.
    switch (curvature_case.field) {
      case CurvatureField::kPlane:
        return (0.5 + offset_x) * width - 0.75 * width;
      case CurvatureField::kSphere: {
        const double radius = curvature_case.radius_in_widths * width;  // m
        const auto& direction = curvature_case.direction_to_centre;
        const double to_x = offset_x * width + radius * direction[0];
        const double to_y = offset_y * width + radius * direction[1];
        const double to_z = offset_z * width + radius * direction[2];
        return std::hypot(to_x, to_y, to_z) - radius - 0.01 * width;
      }
      case CurvatureField::kCapillaryLift:
        return offset_x == 1 && offset_y == 0 && offset_z == 0 ? 1.99 : 0.99;
    }
    return 0.0;
  };
  distances.centre_distance = curvature_case.field == CurvatureField::kCapillaryLift ? -0.01 : field_at(0.0, 0.0, 0.0);
  for (int point = 0; point < kCurvaturePointCount; ++point) {
    const grid::CellCoord offset = ToCurvaturePointOffset(point);
    distances.distance[static_cast<std::size_t>(point)] = field_at(offset.x, offset.y, offset.z);
  }
  return distances;
}

// ---- The two-cell graphs ----------------------------------------------------------------------------------------

// One of the two hand graphs of `main:native/tests/test_mac_pressure_3d_system.cc`: a coarse cell L of 1 m3 and a fine
// cell S of 0.125 m3 joined through one face of 0.25 m2 at a pressure distance of 0.75 m, density 1 kg/m3 and a step of
// 1 s, with an outlet on S. This code's TwoCellFixture 1 and 2 are the same graphs.
struct TwoCellCase {
  int fixture = 0;  // The number BuildTwoCellFixture takes.
  int source_line = 0;  // First line of the stated values in `main:native/tests/test_mac_pressure_3d_system.cc`.
  std::string_view old_test;
  double pressure_in_large = 0;  // Pa.
  double pressure_in_small = 0;  // Pa.
  double large_small_velocity = 0;  // m/s from L to S.
  double outlet_outward_speed = 0;  // m/s out of S through the outlet.
  // m3/s. The old total flux of the solids into the cells: it is this code's flow imbalance before pressure summed over
  // the cells when no velocity before pressure is set. kNotStated: the old test states a different quantity.
  double expected_solid_flow_into_cells_total = kNotStated;
  double expected_added_volume_rate_of_large = kNotStated;  // m3/s. The old `main:integrated_target_flux` of L.
  double expected_solid_flow_through_large_small = kNotStated;  // m3/s along L to S. The old solid flux of that piece.
  double expected_open_area_of_large_small = kNotStated;  // m2. The old blocked area is 0.25 minus this.
};

inline constexpr std::array<TwoCellCase, 2> kTwoCellCases{
    TwoCellCase{
        .fixture = 1,
        .source_line = 337,
        .old_test = "ProjectsExteriorPressureAndSignedWallFlux",
        .pressure_in_large = 1.75,
        .pressure_in_small = 1.375,
        .large_small_velocity = 0.5,
        .outlet_outward_speed = 1.5,
        .expected_solid_flow_into_cells_total = 0.1875,
    },
    TwoCellCase{
        .fixture = 2,
        .source_line = 62,
        .old_test = "BindsPhysicalInputsToCanonicalAdaptiveSubfaces",
        .pressure_in_large = 1.28125,
        .pressure_in_small = 1.09375,
        .large_small_velocity = 0.25,
        .outlet_outward_speed = 0.375,
        .expected_added_volume_rate_of_large = 0.09375,
        .expected_solid_flow_through_large_small = 0.0625,
        .expected_open_area_of_large_small = 0.125,
    },
};

// ---- The explicit graphs ----------------------------------------------------------------------------------------

// Pressures from the independent NumPy fixture, anchored at cell 0, as written in
// `main:native/tests/mac_pressure_explicit_cases.h` lines 82 to 169. Cell k below plane_count is a coarse cell of 1 m3;
// the cells plane_count + f for f = 0 to 7 are the 8 fine cells of 0.125 m3 of one 2 x 2 x 2 block, f = 4 ix + 2 iy +
// iz for the fine cell offsets ix, iy, iz in the block. Coarse cell k touches the face of the block normal to axis
// axes[k] (0 is x), on its low side when reversed is false and its high side when reversed is true.
struct ExplicitGraphCase {
  std::array<std::size_t, 3> axes;
  std::size_t plane_count;
  bool reversed;
  std::array<double, 11> reference_pressure;
};

inline constexpr std::array<ExplicitGraphCase, 4> kExplicitGraphCases{
    ExplicitGraphCase{
        .axes = {0, 1, 2},
        .plane_count = 2,
        .reversed = false,
        .reference_pressure =
            {
                0,
                0,
                0.4898695054945057,
                -0.02111950549450526,
                0.32194368131868156,
                -0.040693681318681146,
                0.3219436813186816,
                -0.040693681318681035,
                0.2312843406593409,
                0.04996565934065957,
            },
    },
    ExplicitGraphCase{
        .axes = {1, 2, 0},
        .plane_count = 2,
        .reversed = true,
        .reference_pressure =
            {
                0,
                0,
                0.39766483516483525,
                0.4203296703296704,
                0.42032967032967045,
                0.06387362637362647,
                0.3523351648351649,
                0.32967032967032983,
                0.3296703296703298,
                -0.06387362637362629,
            },
    },
    ExplicitGraphCase{
        .axes = {0, 1, 2},
        .plane_count = 3,
        .reversed = false,
        .reference_pressure =
            {
                0,
                0.06617647058823546,
                0.13235294117647078,
                0.6034899034240563,
                0.01316944688323106,
                0.21169885864793697,
                -0.07835820895522373,
                0.4102282704126429,
                -0.012181738366988364,
                0.0539947322212469,
                -0.012181738366988406,
            },
    },
    ExplicitGraphCase{
        .axes = {1, 2, 0},
        .plane_count = 3,
        .reversed = true,
        .reference_pressure = {
            0,
            -0.06617647058823489,
            0.0661764705882357,
            0.4533582089552242,
            0.387181738366989,
            0.4533582089552241,
            0.030948200175592924,
            0.5195346795434596,
            0.229477611940299,
            0.4280070237050047,
            -0.16231343283582053,
        },
    },
};

// The graph's own numbers, from `main:MakeExplicitPressureFixture` (`main:native/tests/mac_pressure_explicit_cases.h`
// lines 171 to 214): every face has open area 0.25 m2 and density 1 kg/m3; the step is 1 s; a coarse cell and a fine
// cell are 0.75 m apart and two fine cells 0.5 m. The flow before pressure from a coarse cell to the 4 fine cells of
// its face, in ascending fine cell number, is kExplicitGraphFluxes in m3/s; between two fine cells it is 0.
inline constexpr std::array<double, 4> kExplicitGraphFluxes = {0.375, -0.125, 0.25, -0.25};
inline constexpr double kExplicitGraphFaceArea = 0.25;  // m2
inline constexpr double kExplicitGraphCoarseFineDistance = 0.75;  // m
inline constexpr double kExplicitGraphFineFineDistance = 0.5;  // m
inline constexpr double kExplicitGraphCoarseVolume = 1.0;  // m3
inline constexpr double kExplicitGraphFineVolume = 0.125;  // m3

// What the old tests state for every explicit graph (`main:native/tests/test_mac_pressure_3d_system.cc` lines 428 to
// 458): at the constant pressure 1.3 Pa every coarse cell loses 0.25 m3/s for each m3 it holds (line 444), and the fine
// cells together lose -0.25 m3/s for each coarse cell (line 450); at the reference pressures every cell balances within
// 1e-12 (lines 455 and 456).
inline constexpr double kExplicitGraphConstantPressure = 1.3;  // Pa
inline constexpr double kExplicitGraphCoarseOutflowPerVolume = 0.25;  // 1/s, out of the cell, at the constant pressure.
inline constexpr double kExplicitGraphFineOutflowPerPlane =
    -0.25;  // m3/s, out of the fine cells together, for each coarse cell.
inline constexpr double kExplicitGraphBalanceLimit = 1e-12;  // m3/s and 1/s at the reference pressures.

// ---- The single compressible cell -------------------------------------------------------------------------------

// One liquid cell of 1 m3 that cannot lose volume (all its faces closed), bulk stiffness 2 Pa, a step of 1 s and a
// carried pressure of 4 Pa, to which 0.5 m3/s is added: the cell is compressed to 5 Pa. The old tests write the
// 0.5 as a target for the flow out of the cell (`main:RetainsAnchoredPreviousPressureMean`) or as a flux into the cell
// through an interior moving solid (`main:InteriorMovingWallFluxEntersRhs`); both enter this code's added_volume_rate
// or solid_volume_rate into the cell.
struct SingleCellCase {
  int source_line = 0;  // Line of the expectation on 5 Pa in `main:native/tests/test_mac_pressure_3d.cc`.
  std::string_view old_test;
  bool added_as_solid_flow = false;  // True: through a piece as a solid volume rate; false: as added_volume_rate.
  double expected_pressure = 0;  // Pa.
};

inline constexpr std::array<SingleCellCase, 2> kSingleCellCases{
    SingleCellCase{
        .source_line = 711,
        .old_test = "RetainsAnchoredPreviousPressureMean",
        .added_as_solid_flow = false,
        .expected_pressure = 5,
    },
    SingleCellCase{
        .source_line = 734,
        .old_test = "InteriorMovingWallFluxEntersRhs",
        .added_as_solid_flow = true,
        .expected_pressure = 5,
    },
};

// ---- The planar snow solve --------------------------------------------------------------------------------------

// One call of the old `main:SolvePlanarSnowPressureTrial3D` in the file named by kSnowTestFile against the same scene
// with the snow's face as one blocking-material face. The cells are 1 m wide, the density 1 kg/m3 and the step 0.125 s;
// the liquid has no other flow before pressure and no volume to gain. One open outlet at pressure 0 lies at the other
// end of the chain of cells. The snow's face is the whole 1 m2 face at one end of the chain.
//   cell_count 1: one liquid cell; 2: two liquid cells joined through one open piece.
//   snow_at_low_end: the snow face is at the low x end of the chain and moves up the +x axis (into the liquid) when
//   its velocity is positive; false: the snow is at the high end and the outlet at the low end.
// The old `main:snow_mass` is the face_mass, the old `main:incoming_snow_normal_velocity` the velocity before pressure
// of the face along the +x axis, the old `main:solved_wall_normal_velocity` the material's velocity after pressure
// along the same axis, and the old `main:pressure_impulse_on_snow` the face_mass times the change of that velocity.
struct SnowSolveCase {
  int source_line = 0;  // Line of the call in the file named by kSnowTestFile.
  std::string_view old_test;
  int cell_count = 0;
  bool snow_at_low_end = true;
  double snow_mass = 0;  // kg
  double incoming_velocity = 0;  // m/s along +x.
  double expected_material_velocity = 0;  // m/s along +x.
  double expected_pressure_at_snow_end = 0;  // Pa, in the cell next to the snow.
  double expected_pressure_at_outlet_end = 0;  // Pa, in the cell next to the outlet.
  double expected_impulse_on_snow = 0;  // N s.
  double expected_outlet_speed = 0;  // m/s leaving through the outlet.
  double tolerance = 0;  // The old test's tolerance: in Pa, m/s and N s.
};

inline constexpr std::array<SnowSolveCase, 4> kSnowSolveCases{
    SnowSolveCase{
        .source_line = 296,
        .old_test = "light snow on one cell",
        .cell_count = 1,
        .snow_at_low_end = true,
        .snow_mass = 0.25,
        .incoming_velocity = 10,
        .expected_material_velocity = 2,
        .expected_pressure_at_snow_end = 16,
        .expected_pressure_at_outlet_end = 16,
        .expected_impulse_on_snow = -2,
        .expected_outlet_speed = 2,
        .tolerance = 1e-12,
    },
    SnowSolveCase{
        .source_line = 314,
        .old_test = "snow at the high end of one cell",
        .cell_count = 1,
        .snow_at_low_end = false,
        .snow_mass = 2,
        .incoming_velocity = -3,
        .expected_material_velocity = -2,
        .expected_pressure_at_snow_end = 16,
        .expected_pressure_at_outlet_end = 16,
        .expected_impulse_on_snow = 2,
        .expected_outlet_speed = 2,
        .tolerance = 1e-12,
    },
    SnowSolveCase{
        .source_line = 351,
        .old_test = "snow at the low end of two joined cells",
        .cell_count = 2,
        .snow_at_low_end = true,
        .snow_mass = 2,
        .incoming_velocity = 4,
        .expected_material_velocity = 2,
        .expected_pressure_at_snow_end = 32,
        .expected_pressure_at_outlet_end = 16,
        .expected_impulse_on_snow = -4,
        .expected_outlet_speed = 2,
        .tolerance = kOldConnectedSnowLimit,
    },
    SnowSolveCase{
        .source_line = 406,
        .old_test = "snow at the high end of two joined cells",
        .cell_count = 2,
        .snow_at_low_end = false,
        .snow_mass = 2,
        .incoming_velocity = -4,
        .expected_material_velocity = -2,
        .expected_pressure_at_snow_end = 32,
        .expected_pressure_at_outlet_end = 16,
        .expected_impulse_on_snow = 4,
        .expected_outlet_speed = 2,
        .tolerance = kOldConnectedSnowLimit,
    },
};

// ---- What is left out --------------------------------------------------------------------------------------------

// One old test of the pressure area that is not compared, why, and the test of this code that covers its subject.
struct LeftOutCase {
  std::string_view old_test;  // The old test, with its file and line on main.
  std::string_view reason;
  std::string_view covered_by;  // A test of this code that exists, with the file that holds it.
};

inline constexpr std::array<LeftOutCase, 12> kLeftOutCases{
    LeftOutCase{
        .old_test = "OceanBoundary3D.SatisfiesDispersionAndSecondOrderFiniteDepthProfile and the other three tests of "
                    "the open-sea "
                    "wave (native/tests/test_ocean_boundary_3d.cc lines 10, 53, 89, 179)",
        .reason =
            "The test writes each value as an expression of its own inputs (a dispersion relation, a crest height, a "
            "flux balance) and states no number; evaluating the expression here would be a second implementation.",
        .covered_by =
            "ComputeOpenSeaWave.SmallHeight_IsFirstOrderWave (src/fluidity/pressure/open_sea.test.cc) and "
            "ApplyOpenSeaRelaxation.EveryCase_MatchesTheReference (src/fluidity/pressure/open_sea.relaxation.test.cc)",
    },
    LeftOutCase{
        .old_test = "MacPressure3D.BackwardEulerStandingWaveMatchesAnalyticMode, "
                    "BackwardEulerPressurePulseMatchesModalOracle and "
                    "WaterHammerValveClosureMatchesAcousticOracle (native/tests/test_mac_pressure_3d.cc lines 27, 38, "
                    "49; cases in "
                    "mac_pressure_acoustic_cases.h)",
        .reason = "The oracle is a modal sum the test code computes; no number is written. Main is not run.",
        .covered_by = "SolvePressure.LinearPressureInSealedCube_UniformCells_MatchesTheAnalyticPressure and "
                      "DenseReference.FourCases_MatchStoredAnswers (tests/pressure/pressure_solve_cases.test.cc, "
                      "tests/pressure/dense_reference.test.cc)",
    },
    LeftOutCase{
        .old_test =
            "MacPressure3D.CompliantPistonConvergesToEosCompression (native/tests/test_mac_pressure_3d.cc line 60)",
        .reason =
            "The expected compression is the pressure law evaluated by the test; the law is compared directly above.",
        .covered_by =
            "ComputePressureLawState.StiffensUnderPressure_RoundTrip (src/fluidity/pressure/pressure_law.test.cc)",
    },
    LeftOutCase{
        .old_test = "MacPressure3D.SolvesAllIndependentFixtureCases and "
                    "MacPressureSystem3D.EvaluatesAllIndependentFixtureCases "
                    "(native/tests/test_mac_pressure_3d.cc line 128, test_mac_pressure_3d_system.cc line 532)",
        .reason = "The eight cases are read from the binary fixture uniform_mac_pressure_3d, not written in a test; "
                  "their values "
                  "are not stated in any test source.",
        .covered_by = "DenseReference.FourCases_MatchStoredAnswers (tests/pressure/dense_reference.test.cc)",
    },
    LeftOutCase{
        .old_test = "The coupled viscous projections: MacPressure3D.CoupledViscosity* "
                    "(native/tests/test_mac_pressure_3d.cc lines "
                    "96, "
                    "152, 159, 166, 329, 364, 398, 505, 552) and AdaptiveM4Pressure3D.* "
                    "(test_mac_pressure_3d_system.cc lines 104, "
                    "175)",
        .reason =
            "They solve a strain system with viscosity, which the pressure equations of this module do not hold; their "
            "expected values are analytic expressions of the test's own inputs.",
        .covered_by = "SolvePressure.LiquidCellUnderMaterialFace_ShareMomentum "
                      "(src/fluidity/pressure/pressure_solve.coupled.test.cc) "
                      "for the pressure part; the viscous part belongs to the viscosity module",
    },
    LeftOutCase{
        .old_test = "MacPressureExplicitGraph3D.AdaptiveInterfacePressureJumpChangesPressureWithoutDoubleFlux "
                    "(native/tests/test_mac_pressure_3d_system.cc line 215)",
        .reason =
            "The jump is a pressure jump across a cut subface of a graded graph given as graph inputs; the stated "
            "pressures 1.28125 - jump and 1.09375 follow from the fixture 2 values compared above plus the jump, which "
            "this code takes from MaterialBoundary.",
        .covered_by =
            "TwoLiquidsOverSteps.FlatLayersAtRest_HydrostaticWithJump (tests/pressure/two_liquids_over_steps.test.cc)",
    },
    LeftOutCase{
        .old_test = "The checks of rejected input in MacPressureSystem3D.* and MacPressureExplicitGraph3D.Rejects* "
                    "(native/tests/test_mac_pressure_3d_system.cc lines 476 to 906)",
        .reason =
            "They state error codes of the old API (a subnormal flux, an unsorted face list, a capacity) and no value; "
            "this code's errors are PressureError values of its own functions.",
        .covered_by = "BuildPressureEquations.NonFiniteDensity_IsBadInput and "
                      "BuildPressureEquations.MaterialBoundariesNotSorted_AreBadInput "
                      "(src/fluidity/pressure/pressure_equations.test.cc)",
    },
    LeftOutCase{
        .old_test =
            "LiquidCavity3D.PreparesSampledCavityThroughCompressionAndVenting, "
            "LineageAssignsSplitMergeBirthAndLossDetermin"
            "istically, MeasuresCanonicalOverlapEdgesForSplitAndMerge, SampledGasDomainSeparatesEnclosureFromUnknownAnd"
            "VentedFrontiers, LabelsEnclosedVentedAndUnclassifiedAirComponents, "
            "AirConnectivityDoesNotWrapSignedCoordinates, "
            "PreparedBoundariesUseOnlyResolvedEnclosedInventories (native/tests/test_liquid_cavity.cc lines 13 to 455)",
        .reason =
            "They state which air component is enclosed, vented or unknown, and which lineage a pocket keeps, on a "
            "grid "
            "of points of the old design; the pressures they state are the formula of the gas cases compared above.",
        .covered_by = "FindAirPockets.ClosedBubble_IsEnclosed, FindAirPockets.MergedBubbles_GasAmountsAdd and "
                      "FindAirPockets.SplitBubble_LargerPartKeepsBlobId (src/fluidity/pressure/air_pockets.test.cc)",
    },
    LeftOutCase{
        .old_test =
            "LiquidCavity3D.PreservesSmallGaugeIncrementAndChecksRange and "
            "TaitRestTangentRetainsSubnormalReferenceModulus "
            "(native/tests/test_liquid_cavity.cc line 496, test_liquid_eos.cc line 177) and the small-pressure line of "
            "TaitTangentAndTensileLimit (line 168)",
        .reason = "They state values that only the log1p and expm1 paths keep (1e-24 on a linearized gauge pressure, "
                  "-1e-18 / 28 "
                  "on a log ratio); this code uses the plain formulas on purpose (pressure_law.h, air_pocket_math.h).",
        .covered_by =
            "ComputeAirPocketPressure.HalfVolume_IsTwoToTheHeatRatio (src/fluidity/pressure/air_pocket_math.test.cc)",
    },
    LeftOutCase{
        .old_test = "The sphere curvature of PlaneAndSphereCenteredCurvature is compared at the old bound of 5 percent "
                    "only; its "
                    "second-order error is not stated (native/tests/liquid_boundary_geometry_3d_cases.h line 735)",
        .reason = "The old test states a bound, not a value, for the sphere.",
        .covered_by = "FindLiquidSurface.SphereSurfaceCells_CurvatureNearTwoOverRadius "
                      "(tests/pressure/liquid_surface_curvature.test.cc) "
                      "and PressureScenesOnePiece.StaticDrop_CrossingCurvatureError_FallsAtSecondOrder "
                      "(tests/pressure/pressure_scenes_one_piece.test.cc)",
    },
    LeftOutCase{
        .old_test =
            "MacPressure3D.ShiftsPreviousPressureByEachNeumannPinBeforeIterating, ExhaustsOneIterationWithoutPublishing"
            "OrMutatingInputs and the iteration-limit tests (native/tests/test_mac_pressure_3d.cc lines 683, 741 to "
            "965)",
        .reason = "They state the old solver's gauge handling, iteration budget and arena behaviour (a pin per Neumann "
                  "component, a one-iteration abort); this code removes a blob's mean and has its own stop rule.",
        .covered_by =
            "SolvePressure.ZeroIterationsAllowed_IsNotConverged and SolvePressure.SealedCubeWithLargeCarriedPressure_"
            "KeepsMean (src/fluidity/pressure/pressure_solve.test.cc, tests/pressure/pressure_solve_cases.test.cc)",
    },
    LeftOutCase{
        .old_test = "The snow scene of the design (4 x 8 x 4 cells of 0.05 m, snow mass 0.0375 kg, incoming -0.1 m/s): "
                    "native/tests/snow_liquid_scheduler_cases.h lines 20 to 120",
        .reason =
            "That scene is run through the substep scheduler and its test states no solved velocity, pressure or "
            "impulse "
            "for it; the old tests state the one-face trial's numbers only for the unit cells of kSnowSolveCases.",
        .covered_by =
            "PressureScene.WaterOnSnowLayer_InterfaceHoldsAndCarriesTheWeight and PressureScene.LightSnowLayer_"
            "StableWhereLagGrows (tests/pressure/snow_layer_scenes.test.cc)",
    },
};

}  // namespace fluidity::pressure::main_comparison
