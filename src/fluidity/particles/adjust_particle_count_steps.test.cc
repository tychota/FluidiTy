#include "fluidity/particles/adjust_particle_count_steps.h"

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "fluidity/base/mat3.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/split_and_merge_math.h"
#include "fluidity/particles/testing/particles_support.h"

namespace fluidity::particles {
namespace {

constexpr double kCellWidth = 1.0;

// Mass 8, rest volume 2, volume ratio 0.5, at {3.5, 3.5, 3.5} with velocity {1, 2, 3} and the counting matrix.
OneParticle BuildParent() {
  return {
      .position = {.x = 3.5, .y = 3.5, .z = 3.5},
      .velocity = {.x = 1, .y = 2, .z = 3},
      .fitted_velocity_change = {.xx = 1, .xy = 2, .xz = 3, .yx = 4, .yy = 5, .yz = 6, .zx = 7, .zy = 8, .zz = 9},
      .mass = 8,
      .rest_volume = 2,
      .volume_ratio = 0.5,
  };
}

// Every value of a particle, in the order position, velocity, fitted velocity change, mass, rest volume, volume ratio.
std::array<double, 18> ToArray(const OneParticle& particle) {
  const Mat3& change = particle.fitted_velocity_change;
  return {
      particle.position.x,
      particle.position.y,
      particle.position.z,
      particle.velocity.x,
      particle.velocity.y,
      particle.velocity.z,
      change.xx,
      change.xy,
      change.xz,
      change.yx,
      change.yy,
      change.yz,
      change.zx,
      change.zy,
      change.zz,
      particle.mass,
      particle.rest_volume,
      particle.volume_ratio,
  };
}

void CheckSameParticle(const OneParticle& actual, const OneParticle& expected) {
  EXPECT_EQ(ToArray(actual), ToArray(expected));
}

TEST(ComputeSplitGenerations, ParticleBelowCellSizeLevel_ByCellPosition) {
  constexpr int kSmallest = 2;
  // In the smallest cells: as many generations as the cell is smaller.
  EXPECT_EQ(ComputeSplitGenerations(ParticleSizeLevel{0}, grid::SizeLevel{2}, kSmallest), 2);
  EXPECT_EQ(ComputeSplitGenerations(ParticleSizeLevel{1}, grid::SizeLevel{2}, kSmallest), 1);
  // In any other cell: one generation, however far the particle is too large.
  EXPECT_EQ(ComputeSplitGenerations(ParticleSizeLevel{0}, grid::SizeLevel{1}, kSmallest), 1);
  EXPECT_EQ(ComputeSplitGenerations(ParticleSizeLevel{0}, grid::SizeLevel{1}, 3), 1);
  EXPECT_EQ(ComputeSplitGenerations(ParticleSizeLevel{0}, grid::SizeLevel{3}, 3), 3);
  EXPECT_EQ(ComputeSplitGenerations(ParticleSizeLevel{0}, grid::SizeLevel{2}, 3), 1);
}

TEST(ComputeSplitGenerations, ParticleAtOrAboveCellSizeLevel_IsZero) {
  EXPECT_EQ(ComputeSplitGenerations(ParticleSizeLevel{2}, grid::SizeLevel{2}, 2), 0);
  EXPECT_EQ(ComputeSplitGenerations(ParticleSizeLevel{1}, grid::SizeLevel{1}, 2), 0);
  EXPECT_EQ(ComputeSplitGenerations(ParticleSizeLevel{2}, grid::SizeLevel{0}, 2), 0);
}

TEST(ComputeDescendantCount, Generations_IsEightToThePower) {
  EXPECT_EQ(ComputeDescendantCount(0), 1U);
  EXPECT_EQ(ComputeDescendantCount(1), 8U);
  EXPECT_EQ(ComputeDescendantCount(2), 64U);
  EXPECT_EQ(ComputeDescendantCount(15), std::uint64_t{1} << 45U);
}

TEST(ComputeDescendant, OneGeneration_EqualsTheSplitChild) {
  const OneParticle parent = BuildParent();
  for (int child_index = 0; child_index < 8; ++child_index) {
    CheckSameParticle(
        ComputeDescendant(parent, kCellWidth, 1, static_cast<std::uint64_t>(child_index)),
        ComputeSplitChild(parent, ComputeSplitOffset(kCellWidth), child_index)
    );
  }
}

TEST(ComputeDescendant, TwoGenerations_EqualsSplitOfSplit) {
  const OneParticle parent = BuildParent();
  for (std::uint64_t descendant_index = 0; descendant_index < 64; ++descendant_index) {
    // The first generation's child index is the most significant octal digit.
    const auto first_child = static_cast<int>(descendant_index / 8);
    const auto second_child = static_cast<int>(descendant_index % 8);
    const OneParticle child = ComputeSplitChild(parent, ComputeSplitOffset(kCellWidth), first_child);
    const OneParticle grandchild = ComputeSplitChild(child, ComputeSplitOffset(kCellWidth * 0.5), second_child);
    CheckSameParticle(ComputeDescendant(parent, kCellWidth, 2, descendant_index), grandchild);
  }
}

TEST(ComputeDescendant, TwoGenerations_FirstDigitIsTheBiggerStep) {
  // Descendant 7 * 8 + 0 is the low corner of the high corner child: x is above the parent and below its child.
  const OneParticle parent = BuildParent();
  const OneParticle descendant = ComputeDescendant(parent, kCellWidth, 2, 7 * 8 + 0);
  const double offset = ComputeSplitOffset(kCellWidth);
  const double inner_offset = ComputeSplitOffset(kCellWidth * 0.5);
  EXPECT_EQ(descendant.position.x, (parent.position.x + offset) - inner_offset);
  EXPECT_EQ(descendant.position.y, (parent.position.y + offset) - inner_offset);
  EXPECT_EQ(descendant.mass, 8.0 / 64.0);
  EXPECT_EQ(descendant.rest_volume, 2.0 / 64.0);
  EXPECT_EQ(descendant.volume_ratio, 0.5);
}

TEST(ComputeParticleEnergy, MotionPlusFittedPart_IsHalfMassTimesBoth) {
  // m = 2, |v|^2 = 1 + 4 + 4 = 9, width 2 gives spread 1, and the identity has 3 ones in the sum of squares.
  const OneParticle particle = {
      .position = {.x = 0, .y = 0, .z = 0},
      .velocity = {.x = 1, .y = 2, .z = 2},
      .fitted_velocity_change = {.xx = 1, .xy = 0, .xz = 0, .yx = 0, .yy = 1, .yz = 0, .zx = 0, .zy = 0, .zz = 1},
      .mass = 2,
      .rest_volume = 1,
      .volume_ratio = 1,
  };
  EXPECT_EQ(ComputeParticleEnergy(particle, 2.0), 0.5 * 2.0 * (9.0 + 1.0 * 3.0));
}

// The energy, momentum and mass that descendants of generations 1 to 3 keep, for drawn values: the spread of the
// descendants supplies what their own width lacks, so it is true of every parent and not of chosen ones.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ComputeDescendant, DrawnParents_KeepTheirAmounts) {
  SplitMix64 generator{.state = kTestSeed};
  const auto draw = [&generator](double scale) {
    return ((2.0 * ComputeNextUnitDouble(generator)) - 1.0) * scale;
  };
  for (int parent_count = 0; parent_count < 12; ++parent_count) {
    const int generations = 1 + (parent_count % 3);
    const double cell_width = 0.3 + ComputeNextUnitDouble(generator);
    const OneParticle parent = {
        .position = {.x = draw(5), .y = draw(5), .z = draw(5)},
        .velocity = {.x = draw(2), .y = draw(2), .z = draw(2)},
        .fitted_velocity_change =
            {
                .xx = draw(3),
                .xy = draw(3),
                .xz = draw(3),
                .yx = draw(3),
                .yy = draw(3),
                .yz = draw(3),
                .zx = draw(3),
                .zy = draw(3),
                .zz = draw(3),
            },
        .mass = 1.0 + ComputeNextUnitDouble(generator),
        .rest_volume = 0.1 + ComputeNextUnitDouble(generator),
        .volume_ratio = 0.5 + ComputeNextUnitDouble(generator),
    };
    double descendant_width = cell_width;
    for (int generation = 0; generation < generations; ++generation) {
      descendant_width *= 0.5;
    }
    double mass = 0;
    double rest_volume = 0;
    Vec3 momentum{};
    Vec3 first_moment{};
    double energy = 0;
    for (std::uint64_t index = 0; index < ComputeDescendantCount(generations); ++index) {
      const OneParticle descendant = ComputeDescendant(parent, cell_width, generations, index);
      mass += descendant.mass;
      rest_volume += descendant.rest_volume;
      momentum = momentum + descendant.velocity * descendant.mass;
      first_moment = first_moment + descendant.position * descendant.mass;
      energy += ComputeParticleEnergy(descendant, descendant_width);
    }
    const double parent_energy = ComputeParticleEnergy(parent, cell_width);
    EXPECT_NEAR(mass, parent.mass, 1e-13 * parent.mass);
    EXPECT_NEAR(rest_volume, parent.rest_volume, 1e-13 * parent.rest_volume);
    EXPECT_NEAR(momentum.x, parent.mass * parent.velocity.x, 1e-13 * parent.mass * 2);
    EXPECT_NEAR(momentum.y, parent.mass * parent.velocity.y, 1e-13 * parent.mass * 2);
    EXPECT_NEAR(momentum.z, parent.mass * parent.velocity.z, 1e-13 * parent.mass * 2);
    EXPECT_NEAR(first_moment.x, parent.mass * parent.position.x, 1e-13 * parent.mass * 5);
    EXPECT_NEAR(energy, parent_energy, 1e-13 * parent_energy);
  }
}

// A run of particles with the arrays the chunk visit reads.
struct TestRun {
  std::vector<ParticleSizeLevel> size_level;
  std::vector<std::uint8_t> flags;
  std::vector<contact::PlateSide> plate_side;

  // NOLINTNEXTLINE(bugprone-easily-swappable-parameters): a size level, flags and a plate id, as the arrays go.
  void Add(int size_level_value, std::uint8_t flags_value, std::uint32_t plate_id) {
    size_level.push_back(ParticleSizeLevel{static_cast<std::uint8_t>(size_level_value)});
    flags.push_back(flags_value);
    plate_side.push_back({.plate_id = plate_id, .side = contact::SolidSide::kAlongNormal});
  }

  [[nodiscard]] CellRun ToCellRun() const {
    return {
        .size_level = size_level.data(),
        .flags = flags.data(),
        .plate_side = plate_side.data(),
        .particle_count = static_cast<std::uint32_t>(size_level.size()),
    };
  }
};

// Eleven too small particles of one class, in ids order: the first eight are chunk 0, the other three chunk 1.
TEST(ComputeCellChunks, ElevenOfOneClass_AreEightAndThree) {
  TestRun run;
  for (int particle = 0; particle < 11; ++particle) {
    run.Add(1, kCarriesFittedChange, 4);
  }
  std::vector<std::uint32_t> chunk_number(11, 99);
  const std::uint32_t chunk_count = ComputeCellChunks(run.ToCellRun(), grid::SizeLevel{0}, chunk_number.data());
  EXPECT_EQ(chunk_count, 2U);
  EXPECT_EQ(chunk_number, (std::vector<std::uint32_t>{0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1}));
}

// Eleven too small particles of two classes (two plate sides) in one cell: the classes come in the order of their first
// member, each is cut into runs of eight in run order, and the chunks are numbered class by class.
TEST(ComputeCellChunks, ElevenOfTwoClasses_AreNumberedClassByClass) {
  // Run positions 0 to 10 are ids 1 to 11. Plate 7 holds positions 0, 2, 3, 5 to 10 (nine particles); plate 8 holds
  // positions 1 and 4. Plate 7 is first because its first member comes first.
  const std::array<std::uint32_t, 11> plates = {7, 8, 7, 7, 8, 7, 7, 7, 7, 7, 7};
  TestRun run;
  for (const std::uint32_t plate : plates) {
    run.Add(1, kCarriesFittedChange, plate);
  }
  std::vector<std::uint32_t> chunk_number(11, 99);
  const std::uint32_t chunk_count = ComputeCellChunks(run.ToCellRun(), grid::SizeLevel{0}, chunk_number.data());
  EXPECT_EQ(chunk_count, 3U);
  // Plate 7: the first eight of its nine particles are chunk 0, the ninth (position 10) chunk 1. Plate 8: chunk 2.
  EXPECT_EQ(chunk_number, (std::vector<std::uint32_t>{0, 2, 0, 0, 2, 0, 0, 0, 0, 0, 1}));
}

TEST(ComputeCellChunks, DifferentFlagsOrSizeLevels_AreOtherClasses) {
  TestRun run;
  run.Add(1, kCarriesFittedChange, 1);
  run.Add(1, 0, 1);
  run.Add(2, kCarriesFittedChange, 1);
  run.Add(1, kCarriesFittedChange, 1);
  std::vector<std::uint32_t> chunk_number(4, 99);
  const std::uint32_t chunk_count = ComputeCellChunks(run.ToCellRun(), grid::SizeLevel{0}, chunk_number.data());
  EXPECT_EQ(chunk_count, 3U);
  EXPECT_EQ(chunk_number, (std::vector<std::uint32_t>{0, 1, 2, 0}));
}

TEST(ComputeCellChunks, ParticlesAtOrBelowTheCellSizeLevel_AreInNoChunk) {
  TestRun run;
  run.Add(2, kCarriesFittedChange, 1);  // The size level of the cell: matches.
  run.Add(1, kCarriesFittedChange, 1);  // Too large.
  run.Add(3, kCarriesFittedChange, 1);  // Too small.
  std::vector<std::uint32_t> chunk_number(3, 99);
  const std::uint32_t chunk_count = ComputeCellChunks(run.ToCellRun(), grid::SizeLevel{2}, chunk_number.data());
  EXPECT_EQ(chunk_count, 1U);
  EXPECT_EQ(chunk_number, (std::vector<std::uint32_t>{kNoChunk, kNoChunk, 0}));
}

TEST(ComputeCellChunks, NoPlateSideArray_MeansOnePlateSide) {
  TestRun run;
  run.Add(1, 0, 1);
  run.Add(1, 0, 2);  // Another plate side, but the material carries none, so it is ignored.
  CellRun cell_run = run.ToCellRun();
  cell_run.plate_side = nullptr;
  std::vector<std::uint32_t> chunk_number(2, 99);
  EXPECT_EQ(ComputeCellChunks(cell_run, grid::SizeLevel{0}, chunk_number.data()), 1U);
  EXPECT_EQ(chunk_number, (std::vector<std::uint32_t>{0, 0}));
}

TEST(ComputeCellChunks, EmptyRun_HasNoChunk) {
  const CellRun run = {.size_level = nullptr, .flags = nullptr, .plate_side = nullptr, .particle_count = 0};
  EXPECT_EQ(ComputeCellChunks(run, grid::SizeLevel{0}, nullptr), 0U);
}

TEST(ComputeIncreasedWaitPasses, AddsOneAndSaturatesAt255) {
  EXPECT_EQ(ComputeIncreasedWaitPasses(0), 1U);
  EXPECT_EQ(ComputeIncreasedWaitPasses(15), 16U);
  EXPECT_EQ(ComputeIncreasedWaitPasses(254), 255U);
  EXPECT_EQ(ComputeIncreasedWaitPasses(255), 255U);
}

TEST(ComputeIsMergeDue, EightAtOnce_TwoToSevenAtTheMaximum) {
  EXPECT_TRUE(ComputeIsMergeDue(8, 1, 16));
  EXPECT_FALSE(ComputeIsMergeDue(7, 15, 16));
  EXPECT_TRUE(ComputeIsMergeDue(7, 16, 16));
  EXPECT_TRUE(ComputeIsMergeDue(2, 255, 16));
  EXPECT_FALSE(ComputeIsMergeDue(2, 1, 16));
}

// The visit that the GPU thread of a cell runs numbers the particles as ComputeCellChunks does, and calls for the
// chunks in chunk order: here two classes by plate side, a particle of the cell's size level, and a class of ten that
// is cut into eight and two.
TEST(ApplyToEachChunkOfRun, MatchesTheNumbersOfComputeCellChunks) {
  const std::array<std::uint32_t, 16> plates = {7, 8, 7, 7, 9, 7, 7, 7, 7, 7, 7, 7, 8, 7, 7, 7};
  TestRun run;
  for (std::size_t position = 0; position < plates.size(); ++position) {
    run.Add(position == 4 ? 0 : 1, kCarriesFittedChange, plates[position]);
  }
  std::vector<std::uint32_t> expected_numbers(plates.size(), 99);
  const std::uint32_t expected_count = ComputeCellChunks(run.ToCellRun(), grid::SizeLevel{0}, expected_numbers.data());
  std::vector<std::uint32_t> found_numbers(plates.size(), kNoChunk);
  std::vector<std::uint32_t> call_order;
  std::vector<std::uint32_t> member_counts;
  ApplyToEachChunkOfRun(
      run.ToCellRun(),
      grid::SizeLevel{0},
      [&](std::uint32_t chunk_number, const std::uint32_t* member_positions, std::uint32_t member_count) {
        call_order.push_back(chunk_number);
        member_counts.push_back(member_count);
        for (std::uint32_t member = 0; member < member_count; ++member) {
          found_numbers[member_positions[member]] = chunk_number;
        }
      }
  );
  EXPECT_EQ(found_numbers, expected_numbers);
  EXPECT_EQ(call_order.size(), expected_count);
  EXPECT_EQ(call_order, (std::vector<std::uint32_t>{0, 1, 2}));
  // Plate 7 has thirteen too small particles (eight and five), plate 8 has two; the particle of plate 9 is the cell's
  // size.
  EXPECT_EQ(member_counts, (std::vector<std::uint32_t>{8, 5, 2}));
}

}  // namespace
}  // namespace fluidity::particles
