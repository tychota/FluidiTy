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

// How much of a piece is blocked and open, for counting the kinds of set.
struct BlockedAndOpen {
  bool has_blocked_part = false;
  bool has_open_part = false;
};

// Checks the corner areas of one piece against area - open_area and gives which parts the piece has.
BlockedAndOpen CheckOnePiece(const std::array<double, 4>& distance_to_solid, double area) {
  const std::array<double, 4> distance_to_surface = {-1.0, -1.0, -1.0, -1.0};
  std::array<double, 4> corner_area{};
  ComputeBlockedCornerAreas(distance_to_solid.data(), area, corner_area.data());
  const FaceAreas areas = ComputeFaceAreas(distance_to_surface.data(), distance_to_solid.data(), area);
  double corner_area_sum = 0.0;
  for (const double corner_area_value : corner_area) {
    EXPECT_GE(corner_area_value, 0.0);
    corner_area_sum += corner_area_value;
  }
  EXPECT_NEAR(corner_area_sum, area - areas.open_area, 1e-14 * area);
  return {.has_blocked_part = corner_area_sum > 0.0, .has_open_part = areas.open_area > 0.0};
}

// How many pieces had each kind of parts.
struct PartCounts {
  int both = 0;
  int blocked_only = 0;
  int open_only = 0;
};

// Adds the kind of parts of one piece to the counts.
void ApplyToCounts(const BlockedAndOpen& parts, PartCounts& counts) {
  if (parts.has_blocked_part && parts.has_open_part) {
    ++counts.both;
  } else if (parts.has_blocked_part) {
    ++counts.blocked_only;
  } else if (parts.has_open_part) {
    ++counts.open_only;
  }
}

// Draws one random set of corner distances and an area, and checks the piece and its mirror (corners 1, 0, 3, 2),
// whose diagonal 0-3 is the other diagonal of the square.
void CheckOneRandomSet(particles::SplitMix64& generator, PartCounts& counts) {
  std::array<double, 4> distance_to_solid{};
  for (double& distance : distance_to_solid) {
    distance = ComputeNextCornerDistance(generator);
  }
  const double area = 0.001 + particles::ComputeNextUnitDouble(generator);
  const std::array<double, 4> mirrored_distance_to_solid = {
      distance_to_solid[1],
      distance_to_solid[0],
      distance_to_solid[3],
      distance_to_solid[2],
  };
  ApplyToCounts(CheckOnePiece(distance_to_solid, area), counts);
  ApplyToCounts(CheckOnePiece(mirrored_distance_to_solid, area), counts);
}

TEST(ComputeBlockedCornerAreas, SumsToBlockedArea) {
  // 1000 random sets of 4 corner distances in [-1, 1) m, on pieces of random area from 0.001 to 1.001 m2, each also
  // run mirrored so both triangle splits see every sign pattern. The corner areas are >= 0 and add to
  // area - open_area within 1e-14 of the area. Counted: pieces with both parts, with a blocked part only and with an
  // open part only, so the sets bite.
  particles::SplitMix64 generator{.state = particles::kTestSeed};
  PartCounts counts;
  constexpr int kSetCount = 1000;
  for (int set_index = 0; set_index < kSetCount; ++set_index) {
    CheckOneRandomSet(generator, counts);
  }
  EXPECT_GT(counts.both, 100);
  EXPECT_GT(counts.blocked_only, 10);
  EXPECT_GT(counts.open_only, 10);
}

}  // namespace
}  // namespace fluidity::pressure
