#include <gtest/gtest.h>

#include <random>
#include <vector>

#include "fluidity/base/mat3.h"
#include "fluidity/base/vec3.h"
#include "fluidity/particles/split_and_merge_math.h"
#include "fluidity/particles/testing/split_and_merge_cases.h"

namespace fluidity::particles {
namespace {

TEST(ComputeMergedParticle, EnergyNeverGrows) {
  // A fixed seed: the test checks the same cases on every run.
  std::mt19937_64 generator(20261114);  // NOLINT(bugprone-random-generator-seed)
  std::uniform_real_distribution<double> unit(-1.0, 1.0);
  std::uniform_int_distribution<int> count_draw(2, 8);
  std::uniform_real_distribution<double> mass_draw(0.25, 4.0);
  const double small_cell_width = 0.5;
  int accepted_case_count = 0;
  int tried_case_count = 0;
  while (accepted_case_count < 1000) {
    ASSERT_LT(++tried_case_count, 1000000) << "too few cases have a gap above the floor";
    const int particle_count = count_draw(generator);
    // Positions spread over up to 1.0 small cell widths each way, so the gap test turns down a share of the draws:
    // 330 of the 1330 draws with this seed, about a quarter.
    const double position_reach = small_cell_width * 1.0;
    std::vector<OneParticle> children;
    for (int index = 0; index < particle_count; ++index) {
      OneParticle child{};
      child.position = {
          .x = unit(generator) * position_reach,
          .y = unit(generator) * position_reach,
          .z = unit(generator) * position_reach,
      };
      child.velocity = {.x = 3 * unit(generator), .y = 3 * unit(generator), .z = 3 * unit(generator)};
      child.fitted_velocity_change = {
          .xx = 2 * unit(generator),
          .xy = 2 * unit(generator),
          .xz = 2 * unit(generator),
          .yx = 2 * unit(generator),
          .yy = 2 * unit(generator),
          .yz = 2 * unit(generator),
          .zx = 2 * unit(generator),
          .zy = 2 * unit(generator),
          .zz = 2 * unit(generator),
      };
      child.mass = mass_draw(generator);
      child.rest_volume = child.mass / 1000.0;
      child.volume_ratio = 1.0;
      children.push_back(child);
    }
    const MergedParticle merged = ComputeMergedParticle(children.data(), particle_count, small_cell_width);
    if (merged.gap <= kMergeGapFloor) {
      continue;
    }
    ++accepted_case_count;
    double children_energy = 0;
    for (const OneParticle& child : children) {
      children_energy += ComputeReferenceEnergy(child, small_cell_width);
    }
    const double merged_energy = ComputeReferenceEnergy(merged.particle, 2.0 * small_cell_width);
    // The energy lost equals the difference worked out from absolute velocities, and it is never negative beyond
    // rounding.
    EXPECT_GE(merged.kinetic_energy_lost, -1e-13 * children_energy) << accepted_case_count;
    EXPECT_NEAR(merged.kinetic_energy_lost, children_energy - merged_energy, 1e-12 * children_energy)
        << accepted_case_count;
  }
}

}  // namespace
}  // namespace fluidity::particles
