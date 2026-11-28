// The split, merge and refill cases of the old code, with what the old tests expect for each.
//
// Purpose: give the comparison of the formulas of split_and_merge_math.h with the code they replace one list of cases,
//   each with its inputs and the values the old tests expect written out as data, so the comparison needs no code from
//   the old branch.
//
// Idea: the old code (branch main) split, merged and refilled liquid particles in
//   `main:native/src/liquid_resampling_3d.cc` (`main:SplitUniformLiquidParticle3D`,
//   `main:MergeUniformLiquidParticles3D`) and in `main:native/src/liquid_band_handoff_3d.cc`
//   (`main:ReseedLiquidCoreCell3D`). Its tests, `main:native/tests/test_liquid_resampling_3d.cc`,
//   `main:native/tests/test_liquid_merge_3d.cc` and `main:native/tests/test_liquid_band_handoff_3d.cc`, call them with
//   the inputs below. Every vector and matrix is kept as the old tests write it, in the old Y-up axes, and turned into
//   this code's Z-up axes by ToZUp: v' = R v and C' = R C R^T, where R has the lines {1, 0, 0}, {0, 0, -1}, {0, 1, 0},
//   so (x, y, z) becomes (x, -z, y). Lengths, dot products and sums stay the same. The children of a split and the
//   particles of a refill are matched by position, not by number, because the bit order of the old numbers is in Y-up
//   axes.
//
//   How the expected values were found: by reading the old tests; main was not built or run for this list. A value is
//   one the old test asserts, or one the old test works out from the inputs it states: for a split, a child's position
//   is the parent's plus or minus sqrt(3) / 2 on each axis and its velocity the parent's plus C * move (lines 82 to 118
//   of the first test file); for a refill, the velocity 2 dx - dy + 3 dz and its two other lines (lines 163 to 168 of
//   the third). Three kinds of value come from the old source instead:
//   - The old merge tests run with the cubic fit, and this code has the quadratic one, which the old code has too
//     (`main:kQuadratic`). The two differ only in the weight of the cross moment on the diagonal entries of the merged
//     fitted velocity change (`main:MergeAffine`, lines 303 to 350 of the first source file: 0.75 for the cubic
//     diagonal entries, 1 for every other entry). The old test asserts xx = -3/8 and yy = -1/8; with the weight 1 the
//     same sum gives xx = -5/8 (cross moment -1, support 3/8) and yy = -1/8 (cross moment 0), worked by hand from the
//     stated inputs. The weighted case (line 152 of the second test file) has xx = -1/8 for the cubic fit and -5/16
//     for the quadratic one the same way (cross moment -3/4, support 7/16).
//   - The old merge gap of the first case: the old test asserts only 0 < gap <= 1/2; for the quadratic fit the old
//     source gives 3/4 - 1/4 = 1/2 (`main:MergeCovarianceLowerBound`, lines 215 to 262), which is the bound.
//   - The old refill positions: the centre and the quarter-cell corners of `main:SeedOffset` (lines 240 to 254 of the
//     second source file); the old test checks the first position and the sum of the next two (lines 188 to 193 of
//     the third test file) and uses the others only to work out the velocity.
//   The pair of an odd count goes to opposite eighths in the number order of the axes. The old pair, turned to Z-up,
//   lies on two other opposite eighths, so the test matches only the centre particle of the 3-particle case by position
//   and checks the pair by the old rule and the old amounts (the old test asserts only the first position, the sum
//   of the other two and the round trip of the inventory). The 8-particle case uses every eighth and matches fully.
//   The old merge of a pair at +-0.5 on every axis and at +-0.55 (lines 174 to 181 of the second test file) is turned
//   down with the quadratic fit in the old test; the matching result here is a merge gap not above kMergeGapFloor.
//   The old turn-down at +-1 on x (line 169) is with the cubic fit and is left out. The old errors about ids, the id
//   counter, the support check, the tag or the side, room for particles and the carrier's density have no counterpart
//   in these formulas and are left out.
//
//   Example: the first merge case is two 1 kg children at x = -0.5 and +0.5 with velocities {2, -1, 0} and {-2, 1, 0}
//   m/s: the old test expects mass 2 and the merged fitted velocity change {{-3/8, 1/8, 0}, {1/4, -1/8, 0}, 0} for the
//   cubic fit (xx = -5/8 for the quadratic one).
//
// Owns:    MainParticle, ToZUp (three forms), MainSplitCase, MainMergeResult, MainMergeCase, MainWeightedMergeCase,
//          MainFractionsCase, MainRefillCase, BuildMainSplitCases, BuildMainMergeCases, BuildMainWeightedMergeCases,
//          BuildMainFractionsCases, BuildMainRefillCases, BuildMainSplitParent, BuildMainCounterstreamingChildren,
//          ComputeMainSplitChildren, ComputeMainRefillParticles
// Uses:    Vec3 (base/vec3.h), Mat3 (base/mat3.h), OneParticle (particles/split_and_merge_math.h), CPU-only guard
//          (base/cpu_only.h)
// Used by: tests/particles/formulas_main_comparison.test.cc
// Read:    docs/method-paper/fluidity-method.typ <sec-particles>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <utility>
#include <vector>

#include "fluidity/base/mat3.h"
#include "fluidity/base/vec3.h"
#include "fluidity/particles/split_and_merge_math.h"

namespace fluidity::particles {

// One old particle, in the old Y-up axes: the fields of the old LiquidParticleState3D that the formulas use.
struct MainParticle {
  std::uint64_t id = 0;  // The old id; this code sorts the children of a merge by it.
  Vec3 position{};  // m, Y-up.
  Vec3 velocity{};  // m/s, Y-up. The old world_velocity.
  Mat3 fitted_velocity_change{};  // 1/s, Y-up. The old `main:velocity_slopes`.
  double mass = 1;  // kg.
  double rest_volume = 1;  // m3. The old reference_volume.
  double volume_ratio = 1;  // No unit.
};

// Converts a vector of the old Y-up axes into this code's Z-up axes: (x, y, z) -> (x, -z, y).
//
// Example: the old up {0, 1, 0} becomes {0, 0, 1}; the old {0, 0, 1} becomes {0, -1, 0}.
constexpr Vec3 ToZUp(Vec3 y_up) {
  return {.x = y_up.x, .y = -y_up.z, .z = y_up.y};
}

// Converts a matrix of the old Y-up axes into this code's Z-up axes: C' = R C R^T, entry (a', b') being the old entry
// of the axes that turn into a' and b'. The entries are only moved and negated, so the result is exact.
//
// Example: the old entry yx (row y, column x) becomes zx; the old xz becomes xy with its sign changed.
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

// Converts an old particle into this code's particle in Z-up axes.
constexpr OneParticle ToZUp(const MainParticle& y_up) {
  return {
      .position = ToZUp(y_up.position),
      .velocity = ToZUp(y_up.velocity),
      .fitted_velocity_change = ToZUp(y_up.fitted_velocity_change),
      .mass = y_up.mass,
      .rest_volume = y_up.rest_volume,
      .volume_ratio = y_up.volume_ratio,
  };
}

// One call of SplitUniformLiquidParticle3D in the old tests.
struct MainSplitCase {
  int source_line = 0;  // Line of the call in the old test file.
  std::string_view old_test;  // The old test that makes the call.
  MainParticle parent{};
  double parent_cell_width = 0;  // m. The old call passes 2.
  double old_child_offset = 0;  // m. What the old test expects on each axis: sqrt(3) / 2 for a parent cell width of 2.
};

// How a merge of the old tests ended, as far as the formulas are concerned.
enum class MainMergeResult : std::uint8_t {
  kMerged,  // A merged particle.
  kRejected,  // The old code did not merge: this code's gap is not above kMergeGapFloor.
};

// One call of MergeUniformLiquidParticles3D in the old tests that checks the whole merged particle or a rejection.
struct MainMergeCase {
  int source_line = 0;  // Line of the call in test_liquid_merge_3d.cc.
  std::string_view old_test;
  std::vector<MainParticle> children;  // In the order of the old call.
  double small_cell_width = 0;  // m. The old call passes 1.
  MainMergeResult old_result = MainMergeResult::kMerged;
  MainParticle old_merged{};  // Only for kMerged. Its id is not used.
  double old_gap_upper_bound = 0;  // No unit. Only for kMerged: the old test asserts 0 < gap <= this.
};

// One call of the old merge that checks some entries of the merged particle, all in Y-up axes. The entries are those
// the old test asserts: the others are not compared.
struct MainWeightedMergeCase {
  int source_line = 0;
  std::string_view old_test;
  std::vector<MainParticle> children;
  double small_cell_width = 0;  // m.
  double old_mass = 0;  // kg.
  double old_position_x = 0;  // m.
  double old_velocity_x = 0;  // m/s.
  double old_velocity_y = 0;  // m/s.
  double old_fitted_change_xx = 0;  // 1/s. Quadratic fit, see the header comment.
  double old_fitted_change_yx = 0;  // 1/s.
  double old_current_volume = 0;  // m3. rest_volume * volume_ratio of the merged particle.
};

// One call of the old merge that checks the ingredient volumes of the merged particle.
struct MainFractionsCase {
  int source_line = 0;
  std::string_view old_test;
  std::array<std::array<double, 2>, 2> child_fractions{};  // [child][ingredient]; ingredients in id order (8, 14).
  std::array<double, 2> child_current_volumes{};  // m3.
  std::array<double, 2> old_ingredient_volumes{};  // m3. What the old test expects for each ingredient.
};

// One call of `main:ReseedLiquidCoreCell3D` in the old tests, with the cell and the destination carrier it passes.
struct MainRefillCase {
  int source_line = 0;
  std::string_view old_test;
  Vec3 cell_lower_corner{};  // m, Y-up.
  double cell_width = 0;  // m.
  double core_mass = 0;  // kg. The owned inventory.
  double core_rest_volume = 0;  // m3.
  double core_current_volume = 0;  // m3.
  Vec3 core_momentum{};  // kg m/s, Y-up.
  double density = 0;  // kg/m3. The carrier's current density.
  double volume_ratio = 0;  // No unit. The carrier's.
  Vec3 cell_velocity{};  // m/s, Y-up. The carrier's cell_center_velocity.
  Mat3 fitted_velocity_change{};  // 1/s, Y-up. The carrier's `main:velocity_slopes`.
  int particle_count = 0;
};

// The parent of the old split tests (first test file, lines 12 to 25).
inline MainParticle BuildMainSplitParent() {
  return {
      .id = 3,
      .position = {.x = -1.0, .y = 0.75, .z = -0.5},
      .velocity = {.x = 2.0, .y = -1.0, .z = 3.0},
      .fitted_velocity_change =
          {.xx = 1.0, .xy = 2.0, .xz = 3.0, .yx = 4.0, .yy = -2.0, .yz = 6.0, .zx = 7.0, .zy = 8.0, .zz = 3.0},
      .mass = 8.0,
      .rest_volume = 4.0,
      .volume_ratio = 1.5,
  };
}

// The two children of the old merge tests (test_liquid_merge_3d.cc lines 14 to 39), in the order of the old file.
inline std::vector<MainParticle> BuildMainCounterstreamingChildren() {
  return {
      {
          .id = 3,
          .position = {.x = -0.5, .y = 0.0, .z = 0.0},
          .velocity = {.x = 2.0, .y = -1.0, .z = 0.0},
          .fitted_velocity_change =
              {.xx = 1.0, .xy = 2.0, .xz = 0.0, .yx = -3.0, .yy = 1.0, .yz = 0.0, .zx = 0.0, .zy = 0.0, .zz = 0.0},
          .mass = 1.0,
          .rest_volume = 1.0,
          .volume_ratio = 2.0,
      },
      {
          .id = 2,
          .position = {.x = 0.5, .y = 0.0, .z = 0.0},
          .velocity = {.x = -2.0, .y = 1.0, .z = 0.0},
          .fitted_velocity_change =
              {.xx = 2.0, .xy = -1.0, .xz = 0.0, .yx = 1.0, .yy = -2.0, .yz = 0.0, .zx = 0.0, .zy = 0.0, .zz = 0.0},
          .mass = 1.0,
          .rest_volume = 3.0,
          .volume_ratio = 3.0,
      },
  };
}

// Builds the split case of the first test file: the call at line 53 (the old test of the invariants), whose
// children's positions and velocities the test works out at lines 82 to 118.
//
// Example: one case; the parent has mass 8, so each child has mass 1.
inline std::vector<MainSplitCase> BuildMainSplitCases() {
  std::vector<MainSplitCase> cases;
  cases.push_back({
      .source_line = 53,
      .old_test = "PreservesInventoriesAndMatchesAnalyticCubicDeficit",
      .parent = BuildMainSplitParent(),
      .parent_cell_width = 2.0,
      .old_child_offset = 0.8660254037844386,
  });
  return cases;
}

// Builds the merge cases that check a whole merged particle or a rejection, in the order of test_liquid_merge_3d.cc:
// the merge of line 63 and the two rejections of the pair on the diagonal at lines 174 to 181.
//
// Example: 3 cases, 1 merged and 2 rejected.
inline std::vector<MainMergeCase> BuildMainMergeCases() {
  std::vector<MainMergeCase> cases;
  cases.push_back({
      .source_line = 63,
      .old_test = "ConservesCounterstreamingMomentsAndDissipatesEnergy",
      .children = BuildMainCounterstreamingChildren(),
      .small_cell_width = 1.0,
      .old_result = MainMergeResult::kMerged,
      .old_merged =
          {
              .id = 10,
              .position = {.x = 0.0, .y = 0.0, .z = 0.0},
              .velocity = {.x = 0.0, .y = 0.0, .z = 0.0},
              .fitted_velocity_change =
                  {
                      .xx = -5.0 / 8.0,
                      .xy = 1.0 / 8.0,
                      .xz = 0.0,
                      .yx = 1.0 / 4.0,
                      .yy = -1.0 / 8.0,
                      .yz = 0.0,
                      .zx = 0.0,
                      .zy = 0.0,
                      .zz = 0.0,
                  },
              .mass = 2.0,
              .rest_volume = 4.0,
              .volume_ratio = 11.0 / 4.0,
          },
      .old_gap_upper_bound = 0.5,
  });
  for (const double coordinate : {0.5, 0.55}) {
    std::vector<MainParticle> children = BuildMainCounterstreamingChildren();
    children[0].position = {.x = -coordinate, .y = -coordinate, .z = -coordinate};
    children[1].position = {.x = coordinate, .y = coordinate, .z = coordinate};
    cases.push_back({
        .source_line = 177,
        .old_test = "RejectsNonpositiveOrUncertainRowCovariance",
        .children = children,
        .small_cell_width = 1.0,
        .old_result = MainMergeResult::kRejected,
    });
  }
  return cases;
}

// Builds the merge case that checks some entries: the merge of line 152 of test_liquid_merge_3d.cc, the second child
// with mass 3.
//
// Example: one case; the merged mass is 4 and the merged x position 0.25.
inline std::vector<MainWeightedMergeCase> BuildMainWeightedMergeCases() {
  std::vector<MainWeightedMergeCase> cases;
  std::vector<MainParticle> children = BuildMainCounterstreamingChildren();
  children[1].mass = 3.0;
  cases.push_back({
      .source_line = 152,
      .old_test = "UsesMassWeightsForCentersAndCrossMoments",
      .children = children,
      .small_cell_width = 1.0,
      .old_mass = 4.0,
      .old_position_x = 0.25,
      .old_velocity_x = -1.0,
      .old_velocity_y = 0.5,
      .old_fitted_change_xx = -5.0 / 16.0,
      .old_fitted_change_yx = 0.375,
      .old_current_volume = 11.0,
  });
  return cases;
}

// Builds the case of the ingredient volumes of the merge of line 105 of test_liquid_merge_3d.cc: the first child has
// the ingredients 8 and 14 in the fractions 1/4 and 3/4 and the current volume 1 * 2; the second has ingredient 8 only
// and the current volume 3 * 3. The old test expects the merged ingredient volumes 9.5 and 1.5 m3.
//
// Example: one case.
inline std::vector<MainFractionsCase> BuildMainFractionsCases() {
  std::vector<MainFractionsCase> cases;
  cases.push_back({
      .source_line = 105,
      .old_test = "ConservesConstituentVolumesAcrossMergeAndSplit",
      .child_fractions = {{{0.25, 0.75}, {1.0, 0.0}}},
      .child_current_volumes = {2.0, 9.0},
      .old_ingredient_volumes = {9.5, 1.5},
  });
  return cases;
}

// Builds the refill cases of the third test file: the cell and carrier of lines 15 to 30 and the owned
// inventory of lines 53 to 59, with 8 particles (line 143) and with 3 (line 188).
//
// Example: 2 cases; the cell centre is {-1, 5, 0} and the cell width 2, so the offsets are +-0.5.
inline std::vector<MainRefillCase> BuildMainRefillCases() {
  std::vector<MainRefillCase> cases;
  for (const auto& [line, count] : {std::pair{143, 8}, std::pair{188, 3}}) {
    cases.push_back({
        .source_line = line,
        .old_test = count == 8 ? "ConservesSignedInventoryAcrossExclusiveOwnershipRoundTrip"
                               : "ReplaysOddSeedCountsAndPreservesIdOnCapacityRefusal",
        .cell_lower_corner = {.x = -2.0, .y = 4.0, .z = -1.0},
        .cell_width = 2.0,
        .core_mass = 8.0,
        .core_rest_volume = 16.0,
        .core_current_volume = 8.0,
        .core_momentum = {.x = 0.0, .y = 10.0, .z = -16.0},
        .density = 1.0,
        .volume_ratio = 0.5,
        .cell_velocity = {.x = 0.0, .y = 1.25, .z = -2.0},
        .fitted_velocity_change =
            {.xx = 2.0, .xy = -1.0, .xz = 3.0, .yx = 0.0, .yy = 2.0, .yz = 0.0, .zx = -1.0, .zy = 0.0, .zz = 1.0},
        .particle_count = count,
    });
  }
  return cases;
}

// Works out the eight children of an old split in Y-up axes as the old test does: child i sits at the parent position
// plus or minus old_child_offset on axis a, plus when bit a of i is set (x is bit 0, y bit 1, z bit 2 of the old Y-up
// axes), and has the velocity of the parent plus the fitted velocity change times that move, an eighth of its mass and
// rest volume, and its volume ratio and fitted velocity change.
inline std::array<MainParticle, 8> ComputeMainSplitChildren(const MainSplitCase& split_case) {
  std::array<MainParticle, 8> children{};
  const MainParticle& parent = split_case.parent;
  const double offset = split_case.old_child_offset;
  for (std::size_t index = 0; index < children.size(); ++index) {
    const Vec3 move = {
        .x = (index & 1U) != 0 ? offset : -offset,
        .y = (index & 2U) != 0 ? offset : -offset,
        .z = (index & 4U) != 0 ? offset : -offset,
    };
    children[index] = {
        .id = 50 + index,
        .position = parent.position + move,
        .velocity = parent.velocity + parent.fitted_velocity_change * move,
        .fitted_velocity_change = parent.fitted_velocity_change,
        .mass = parent.mass / 8.0,
        .rest_volume = parent.rest_volume / 8.0,
        .volume_ratio = parent.volume_ratio,
    };
  }
  return children;
}

// Works out the particles of an old refill in Y-up axes, in the old order: the cell centre first when the count is
// odd, then the pairs of opposite cell eighths, lowest first, +-cell_width / 4 on each axis (x is bit 0, y bit 1, z bit
// 2 of the old Y-up axes). Each has mass = density * V / n, rest volume = V / (n * volume ratio) for the current volume
// V of the core, and the velocity of the cell plus the fitted velocity change times the offset from the cell centre.
inline std::vector<MainParticle> ComputeMainRefillParticles(const MainRefillCase& refill_case) {
  const auto count = static_cast<std::size_t>(refill_case.particle_count);
  const double quarter_width = refill_case.cell_width / 4.0;
  const double particle_current_volume = refill_case.core_current_volume / static_cast<double>(count);
  const Vec3 cell_center = {
      .x = refill_case.cell_lower_corner.x + refill_case.cell_width / 2.0,
      .y = refill_case.cell_lower_corner.y + refill_case.cell_width / 2.0,
      .z = refill_case.cell_lower_corner.z + refill_case.cell_width / 2.0,
  };
  std::vector<MainParticle> particles;
  for (std::size_t particle_index = 0; particle_index < count; ++particle_index) {
    Vec3 offset{};
    std::size_t pair_position = particle_index;
    const bool is_centre_particle = count % 2 != 0 && particle_index == 0;
    if (count % 2 != 0) {
      pair_position = particle_index - 1;
    }
    if (!is_centre_particle) {
      const std::size_t low_eighth = pair_position / 2;
      const std::size_t eighth = pair_position % 2 == 0 ? low_eighth : 7 - low_eighth;
      offset = {
          .x = (eighth & 1U) != 0 ? quarter_width : -quarter_width,
          .y = (eighth & 2U) != 0 ? quarter_width : -quarter_width,
          .z = (eighth & 4U) != 0 ? quarter_width : -quarter_width,
      };
    }
    particles.push_back({
        .id = 30 + particle_index,
        .position = cell_center + offset,
        .velocity = refill_case.cell_velocity + refill_case.fitted_velocity_change * offset,
        .fitted_velocity_change = refill_case.fitted_velocity_change,
        .mass = refill_case.density * particle_current_volume,
        .rest_volume = particle_current_volume / refill_case.volume_ratio,
        .volume_ratio = refill_case.volume_ratio,
    });
  }
  return particles;
}

}  // namespace fluidity::particles
