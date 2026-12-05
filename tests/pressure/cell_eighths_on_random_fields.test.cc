#include <gtest/gtest.h>

#include <array>

#include "fluidity/particles/testing/particles_support.h"
#include "fluidity/pressure/geometry_clip_math.h"

namespace fluidity::pressure {
namespace {

// Gives the next number of the generator in [-1, 1).
double ComputeNextCornerDistance(particles::SplitMix64& generator) {
  return 2.0 * particles::ComputeNextUnitDouble(generator) - 1.0;
}

// How many eighths of one field hold liquid, and whether the field has any.
struct FieldLiquid {
  bool has_liquid = false;
  int eighth_with_liquid_count = 0;
};

// Draws one random field, checks its eighth volumes against ComputeCellVolumes and gives where it has liquid.
FieldLiquid CheckOneRandomField(particles::SplitMix64& generator) {
  std::array<double, 8> distance_to_surface{};
  std::array<double, 8> distance_to_solid{};
  for (double& distance : distance_to_surface) {
    distance = ComputeNextCornerDistance(generator);
  }
  for (double& distance : distance_to_solid) {
    distance = ComputeNextCornerDistance(generator);
  }
  const double cell_width = 0.5 + particles::ComputeNextUnitDouble(generator);
  const CellVolumes volumes = ComputeCellVolumes(distance_to_surface.data(), distance_to_solid.data(), cell_width);
  std::array<double, 8> eighth_volume{};
  ComputeCellEighthVolumes(distance_to_surface.data(), distance_to_solid.data(), cell_width, eighth_volume.data());
  double eighth_volume_sum = 0.0;
  FieldLiquid liquid;
  for (const double volume : eighth_volume) {
    EXPECT_GE(volume, 0.0);
    eighth_volume_sum += volume;
    liquid.eighth_with_liquid_count += volume > 0.0 ? 1 : 0;
  }
  EXPECT_NEAR(eighth_volume_sum, volumes.filled_volume, 1e-15 * cell_width * cell_width * cell_width);
  liquid.has_liquid = volumes.filled_volume > 0.0;
  return liquid;
}

TEST(ComputeCellEighthVolumes, SumEqualsFilledVolume) {
  // 500 random fields: 8 surface distances and 8 solid distances in [-1, 1) m on a cell of width 0.5 to 1.5 m. The 8
  // eighth volumes are each >= 0 and add to ComputeCellVolumes' filled_volume within 1e-15 of the cell's volume.
  // Counted: fields with liquid and fields where at least 3 eighths hold liquid, so the fields bite.
  particles::SplitMix64 generator{.state = particles::kTestSeed};
  constexpr int kFieldCount = 500;
  int field_with_liquid_count = 0;
  int field_in_many_eighths_count = 0;
  for (int field_index = 0; field_index < kFieldCount; ++field_index) {
    const FieldLiquid liquid = CheckOneRandomField(generator);
    field_with_liquid_count += liquid.has_liquid ? 1 : 0;
    field_in_many_eighths_count += liquid.eighth_with_liquid_count >= 3 ? 1 : 0;
  }
  EXPECT_GT(field_with_liquid_count, 300);
  EXPECT_GT(field_in_many_eighths_count, 150);
}

}  // namespace
}  // namespace fluidity::pressure
