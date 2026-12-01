// The gather and plate cases of the old code's tests, with the values the old tests expect for each.
//
// Purpose: give the comparison of the transfer formulas with the code they replace one list of cases, each with its
//   inputs and the values the old tests expect written out as data, so the comparison needs no code from the old
//   branch.
//
// Idea: the old code (branch main) gathered grid velocities back to particles in `main:native/src/mac_gather_3d.cc`
//   and `main:native/src/liquid_boundary_transfer_3d.cc`. Its tests, `main:native/tests/test_transfers_3d.cc` and
//   `main:native/tests/liquid_boundary_transfer_3d_cases.h`, call them with the inputs below. Every vector and matrix
//   is kept as the old tests write it, in the old Y-up axes, and turned into this code's Z-up axes by ToZUp: v' = R v
//   and M' = R M R^T, where R has the lines {1, 0, 0}, {0, 0, -1}, {0, 1, 0}, so (x, y, z) becomes (x, -z, y).
//   Lengths, dot products and sums stay the same. The turn mirrors one axis, so the old Z faces become the Y faces
//   with the sign of their velocity changed, and the old grid, which lay on the cells 0..7 of each axis, lies here
//   on y between -8 and 0 widths and on z between -4 and 4 widths; the test shifts it to the cells 0..7.
//
//   How the expected values were found: by reading the old tests; main was not built or run for this list. Each
//   value is one the old test asserts, at the place named in the case.
//
//   Where the old code writes each value:
//   - Gather, `main:native/tests/test_transfers_3d.cc`: the geometry at lines 21 to 28 (a unit grid at the origin, and
//     a grid of cell width 2 at {1, -3, 5}), the particle at lines 41 to 48 and 74 to 79, the checks of the linear
//     field at lines 110 to 143 (the test at line 145 calls it for both grids) and of the squared field at lines 205 to
//     244.
//   - Plates, `main:native/tests/liquid_boundary_transfer_3d_cases.h`: the particle and grid at lines 22 to 25, the
//     masked deposit at lines 66 to 108, the pivoted fit at lines 389 to 406 and the nearest source at lines 408 to
//     438.
//
//   Cases the new rules cannot express, and cases left out:
//   - The integer sums of the old deposits (a unit of 2^-30 for mass and for momentum): this code adds doubles. The
//   masked deposit keeps the real values
//     the integers stand for: 9 << 30 units of 2^-30 kg is 9 kg, and 27 << 30 units is 27 kg m/s.
//   - Main's two positions per particle: the old squared-field test (lines 211 to 217) moves the sorted
//     position half a cell from the position the gather reads. This code has one position per particle, so the case
//     runs with it at the position the old gather reads.
//   - The poison values of the old gather (`particle_mass` NaN, `particle_velocity.x` infinite, an infinite entry of
//     the matrix, test lines 132 to 135): this code reads the velocity of a particle for its own motion and checks its
//     mass, so a particle that carries them is a bad input, not a gather. The case runs with finite values and reads
//     only the fields the old test asserts.
//   - The deposit against the stored fixture `uniform_transfer_3d` of the old fixtures (test lines 148 to 197): its 81
//   face values are
//     in a generated data file, not in the test, and are integer sums.
//   - The counts of fallbacks of the old gather (the two counts of particles that took the nearest face, one
//     for each snapshot, lines 432 to 433 of the plate file): this code has one reason per particle; the nearest-source
//     case checks that the reason is not kNone, the own motion 0 and no fitted change carried.
//   - The plate field that is not linear (plate file lines 367 to 388): it expects the values of the squared gather
//   case again.
//   - The 4 / cell_width factor of the old fitted change, true only for a complete spread (design 04, 5.6): not
//     compared, since this code uses the real spread; the complete cases above agree with it.
//
//   Where the new rules read a case differently: the old nearest fallback picks, for one particle, the nearest face
//   whose value is valid. This code fills every face that has no value of its own from its nearest source face (ties
//   to the lowest place), and the particle then reads all its faces. For the case below the two give the same
//   numbers: the faces on x = 1 and x = 2 read the low source, the faces on x = 3 read the high one, so the velocity
//   is 0.125 * 2 + 0.75 * 2 + 0.125 * 8 = 2.75 and the derivative 0.5 * 8 - 0.5 * 2 = 3.
//
//   Example: the first gather case is a particle of 2 kg at {3.75, -0.25, 3.75} cell widths in a grid of unit cells,
//   whose grid velocity is {1, -2, 4} m/s at the particle plus the matrix {{2, 4, -1}, {-5, 1, 5}, {7, -2, 3}} times
//   the offset from it, against the old field {2, 3, -4} m/s: the old test expects the velocity {1, -2, 4} back, the
//   increment {-1, -5, 8}, and the matrix as the fitted and the exact change.
//
// Owns:    ToZUp (three forms), MainGrid, kMainUnitGrid, kMainTranslatedGrid, MainGatherField, MainGatherCase,
//          MainMaskedDepositCase, MainPivotedFitCase, MainNearestSourceCase, BuildMainGatherCases,
//          BuildMainMaskedDepositCase, BuildMainPivotedFitCase, BuildMainNearestSourceCase
// Uses:    Vec3 (base/vec3.h), Mat3 (base/mat3.h), CPU-only guard (base/cpu_only.h)
// Used by: tests/transfer/formulas_main_comparison.test.cc
// Read:    docs/method-paper/fluidity-method.typ <sec-transfer>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <array>
#include <cstdint>
#include <string_view>
#include <vector>

#include "fluidity/base/mat3.h"
#include "fluidity/base/vec3.h"

namespace fluidity::transfer {

// Converts a vector of the old Y-up axes into this code's Z-up axes: (x, y, z) -> (x, -z, y).
//
// Example: the old up {0, 1, 0} becomes {0, 0, 1}; the old {0, 0, 1} becomes {0, -1, 0}.
constexpr Vec3 ToZUp(Vec3 y_up) {
  return {.x = y_up.x, .y = -y_up.z, .z = y_up.y};
}

// Converts a matrix of the old Y-up axes into this code's Z-up axes: M' = R M R^T, entry (a', b') being the old entry
// of the axes that turn into a' and b'. The entries are only moved and negated, so the result is exact.
//
// Example: the old entry yx (line y, column x) becomes zx; the old xz becomes xy with its sign changed.
constexpr Mat3 ToZUp(Mat3 y_up) {
  return {
      .xx = y_up.xx,
      .xy = -y_up.xz,
      .xz = y_up.xy,
      .yx = -y_up.zx,
      .yy = y_up.zz,
      .yz = -y_up.zy,
      .zx = y_up.yx,
      .zy = -y_up.yz,
      .zz = y_up.yy,
  };
}

// Where an old grid lies: its cells are cube boxes of `cell_width` from `world_origin`.
struct MainGrid {
  Vec3 world_origin{};  // m, Y-up. The low corner of the old cell {0, 0, 0}.
  double cell_width = 0;  // m.
};

// The two grids of the old gather tests (test_transfers_3d.cc lines 21 to 28).
inline constexpr MainGrid kMainUnitGrid = {.world_origin = {.x = 0.0, .y = 0.0, .z = 0.0}, .cell_width = 1.0};
inline constexpr MainGrid kMainTranslatedGrid = {.world_origin = {.x = 1.0, .y = -3.0, .z = 5.0}, .cell_width = 2.0};

// The grid velocity field of a gather case, given as its value on each face along the face's own axis.
enum class MainGatherField : std::uint8_t {
  kLinear,  // The particle velocity plus the matrix times (face position - particle position).
  kSquaredDisplacement,  // On each axis, the square of (face position - particle position) along that axis.
};

// One call of the old gather on a particle in the corner of four cell blocks, with the values the old test expects.
struct MainGatherCase {
  int source_line = 0;  // Line of the expected values in test_transfers_3d.cc.
  std::string_view old_test;
  MainGrid grid;
  Vec3 particle_position_in_widths{};  // Cell widths from the grid's origin, Y-up.
  double particle_mass = 0;  // kg.
  Vec3 particle_velocity{};  // m/s, Y-up.
  Mat3 particle_fitted_velocity_change{};  // 1/s, Y-up. The old matrix of fitted slopes.
  MainGatherField field = MainGatherField::kLinear;
  Vec3 old_grid_velocity{};  // m/s, Y-up. The constant field saved before the forces.
  Vec3 expected_new_grid_velocity{};  // m/s, Y-up. The old new grid velocity at the particle.
  Vec3 expected_velocity_increment{};  // m/s, Y-up. The old `grid_velocity_increment`: new minus old at the particle.
  Mat3 expected_fitted_velocity_change{};  // 1/s, Y-up. The old fitted matrix.
  Mat3 expected_exact_velocity_change{};  // 1/s, Y-up. The old exact derivative.
};

// The masked deposit of the old plate file: one particle, the X faces of one lattice plane on the other plate side.
struct MainMaskedDepositCase {
  int source_line = 0;
  std::string_view old_test;
  Vec3 particle_position_in_widths{};  // Cell widths from the grid's origin, Y-up. The grid is one cell block.
  double particle_mass = 0;  // kg.
  Vec3 particle_velocity{};  // m/s, Y-up.
  Mat3 particle_fitted_velocity_change{};  // 1/s, Y-up.
  int other_side_lattice_x = 0;  // The X faces with this lattice x, all y and z, are on the other plate side.
  std::array<int, 3> center_face_lattice{};  // The X face under the particle, old lattice {x, y, z}.
  std::array<int, 3> probe_face_lattice{};  // The X face whose weight, weight change and offset the test asserts.
  double expected_total_mass = 0;  // kg. Over every face the particle reaches.
  double expected_total_momentum = 0;  // kg m/s, along X.
  double expected_center_mass = 0;  // kg.
  double expected_center_momentum = 0;  // kg m/s.
  double expected_center_velocity = 0;  // m/s. momentum / mass of the center face.
  double expected_probe_weight = 0;  // No unit.
  Vec3 expected_probe_weight_change{};  // 1/cell width, Y-up.
  Vec3 expected_probe_offset_from_mean{};  // Cell widths, Y-up.
};

// The old pivoted fit on points that become flat: the heights of the fourth point, and which of them have full rank.
struct MainPivotedFitCase {
  int source_line = 0;
  std::string_view old_test;
  std::vector<double> fourth_point_heights;  // The z offset of the point {1, 1, height} in cell widths, Y-up.
  double full_rank_height = 0;  // The one height with full rank.
  double expected_value_at_target = 0;  // The value at offset 0.
  Vec3 expected_change_per_width{};  // Per cell width, Y-up.
  double change_tolerance = 0;  // The old test's bound for the change.
};

// The old nearest fallback: one particle on a face plane, and only two X faces with a value of their own.
struct MainNearestSourceCase {
  int source_line = 0;
  std::string_view old_test;
  Vec3 particle_position_in_widths{};  // Cell widths from the grid's origin, Y-up. The grid is one cell block.
  double particle_mass = 0;  // kg.
  Vec3 particle_velocity{};  // m/s, Y-up.
  double old_velocity = 0;  // m/s. Every face, before the forces.
  double new_velocity = 0;  // m/s. Every face but the two below.
  std::array<int, 3> low_face_lattice{};  // Old X lattice {x, y, z}; the only face besides the high one with a value.
  std::array<int, 3> high_face_lattice{};
  double low_face_new_velocity = 0;  // m/s.
  double high_face_new_velocity = 0;  // m/s.
  double expected_new_velocity_x = 0;  // m/s.
  double expected_velocity_increment_x = 0;  // m/s.
  double expected_exact_change_xx = 0;  // 1/s.
};

// The field of the linear gather: particle velocity {1, -2, 4} m/s and the matrix lines {2, 4, -1}, {-5, 1, 5},
// {7, -2, 3} (test lines 41 to 48).
inline constexpr Vec3 kMainParticleVelocity = {.x = 1.0, .y = -2.0, .z = 4.0};
inline constexpr Mat3 kMainLinearMatrix = {
    .xx = 2.0,
    .xy = 4.0,
    .xz = -1.0,
    .yx = -5.0,
    .yy = 1.0,
    .yz = 5.0,
    .zx = 7.0,
    .zy = -2.0,
    .zz = 3.0,
};

// Builds the four gather cases: the linear field and the squared field, each on the unit grid and on the translated
// grid. The particle is at {3.75, -0.25, 3.75} cell widths with mass 2 (test line 79).
//
// Example: 4 cases. The squared field on the unit grid expects the velocity 0.25 on each axis and the fitted change
// -0.1875 on each diagonal entry; on the translated grid 1 and -0.375.
inline std::vector<MainGatherCase> BuildMainGatherCases() {
  std::vector<MainGatherCase> cases;
  for (const MainGrid grid : {kMainUnitGrid, kMainTranslatedGrid}) {
    cases.push_back({
        .source_line = 139,
        .old_test = "the corner test, gather check of lines 110 to 143",
        .grid = grid,
        .particle_position_in_widths = {.x = 3.75, .y = -0.25, .z = 3.75},
        .particle_mass = 2.0,
        .particle_velocity = kMainParticleVelocity,
        .particle_fitted_velocity_change = kMainLinearMatrix,
        .field = MainGatherField::kLinear,
        .old_grid_velocity = {.x = 2.0, .y = 3.0, .z = -4.0},
        .expected_new_grid_velocity = kMainParticleVelocity,
        .expected_velocity_increment = {.x = -1.0, .y = -5.0, .z = 8.0},
        .expected_fitted_velocity_change = kMainLinearMatrix,
        .expected_exact_velocity_change = kMainLinearMatrix,
    });
  }
  for (const MainGrid grid : {kMainUnitGrid, kMainTranslatedGrid}) {
    const double velocity = grid.cell_width == 1.0 ? 0.25 : 1.0;
    const double change = grid.cell_width == 1.0 ? -0.1875 : -0.375;
    cases.push_back({
        .source_line = 239,
        .old_test = "QuadraticRowDistinguishesFitAndGradient",
        .grid = grid,
        .particle_position_in_widths = {.x = 3.75, .y = -0.25, .z = 3.75},
        .particle_mass = 2.0,
        .particle_velocity = kMainParticleVelocity,
        .particle_fitted_velocity_change = kMainLinearMatrix,
        .field = MainGatherField::kSquaredDisplacement,
        .old_grid_velocity = {.x = 0.0, .y = 0.0, .z = 0.0},
        .expected_new_grid_velocity = {.x = velocity, .y = velocity, .z = velocity},
        .expected_velocity_increment = {.x = velocity, .y = velocity, .z = velocity},
        .expected_fitted_velocity_change =
            {
                .xx = change,
                .xy = 0.0,
                .xz = 0.0,
                .yx = 0.0,
                .yy = change,
                .yz = 0.0,
                .zx = 0.0,
                .zy = 0.0,
                .zz = change,
            },
        .expected_exact_velocity_change = {},
    });
  }
  return cases;
}

// Builds the masked deposit of the old plate file (lines 66 to 108): a particle of 16 kg at {1.5, 1.5, 1.5} cell
// widths with velocity {3, 4, 5} m/s and the matrix line X {100, 2, 0}, in one cell block of unit cells; the X faces
// of lattice x = 1 are on the other side.
//
// Example: the particle keeps the X faces of lattice x = 2 only, so the face under it gets 16 * 0.75 * 0.75 = 9 kg.
inline MainMaskedDepositCase BuildMainMaskedDepositCase() {
  return {
      .source_line = 100,
      .old_test = "MaskedDepositRecentersMomentumAndQuotientGradient",
      .particle_position_in_widths = {.x = 1.5, .y = 1.5, .z = 1.5},
      .particle_mass = 16.0,
      .particle_velocity = {.x = 3.0, .y = 4.0, .z = 5.0},
      .particle_fitted_velocity_change =
          {.xx = 100.0, .xy = 2.0, .xz = 0.0, .yx = 0.0, .yy = 0.0, .yz = 0.0, .zx = 0.0, .zy = 0.0, .zz = 0.0},
      .other_side_lattice_x = 1,
      .center_face_lattice = {2, 1, 1},
      .probe_face_lattice = {2, 0, 1},
      .expected_total_mass = 16.0,
      .expected_total_momentum = 48.0,
      .expected_center_mass = 9.0,
      .expected_center_momentum = 27.0,
      .expected_center_velocity = 3.0,
      .expected_probe_weight = 0.09375,
      .expected_probe_weight_change = {.x = 0.0, .y = -0.375, .z = 0.0},
      .expected_probe_offset_from_mean = {.x = 0.0, .y = -1.0, .z = 0.0},
  };
}

// Builds the pivoted fit of the old plate file (lines 389 to 406): the points {0, 0, 0}, {1, 0, 0}, {0, 1, 0} and
// {1, 1, height} cell widths on the plane 7 + 2 x + 3 y + 4 z, for the heights 0, 1e-12 and 1e-8. Only the last has
// full rank in the old test.
//
// Example: height 1e-8 gives the fourth value 12 + 4e-8.
inline MainPivotedFitCase BuildMainPivotedFitCase() {
  return {
      .source_line = 401,
      .old_test = "RankRevealingQrRejectsNearDependentNormalizedDirection",
      .fourth_point_heights = {0.0, 1e-12, 1e-8},
      .full_rank_height = 1e-8,
      .expected_value_at_target = 7.0,
      .expected_change_per_width = {.x = 2.0, .y = 3.0, .z = 4.0},
      .change_tolerance = 1e-6,
  };
}

// Builds the nearest fallback of the old plate file (lines 408 to 438): a particle of 16 kg at {2, 1.5, 1.5} cell
// widths in one cell block of unit cells; the old field is 2 m/s on every face, the new field 3 m/s on every face
// except the X faces {1, 1, 1} (2 m/s) and {3, 1, 1} (8 m/s), the only X faces with a value of their own.
//
// Example: the old test expects the velocity 2.75 m/s along X, which is 0.75 m/s above the old 2.
inline MainNearestSourceCase BuildMainNearestSourceCase() {
  return {
      .source_line = 430,
      .old_test = "NearestFallbackBreaksDistanceTiesByOwnedSlotOnlyInNewStage",
      .particle_position_in_widths = {.x = 2.0, .y = 1.5, .z = 1.5},
      .particle_mass = 16.0,
      .particle_velocity = {.x = 3.0, .y = 4.0, .z = 5.0},
      .old_velocity = 2.0,
      .new_velocity = 3.0,
      .low_face_lattice = {1, 1, 1},
      .high_face_lattice = {3, 1, 1},
      .low_face_new_velocity = 2.0,
      .high_face_new_velocity = 8.0,
      .expected_new_velocity_x = 2.75,
      .expected_velocity_increment_x = 0.75,
      .expected_exact_change_xx = 3.0,
  };
}

}  // namespace fluidity::transfer
