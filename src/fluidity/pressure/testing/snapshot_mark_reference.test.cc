#include "fluidity/pressure/testing/snapshot_mark_reference.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/particles/particles.h"
#include "fluidity/particles/testing/particles_support.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/pressure/liquid_surface.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

constexpr double kSmallCellWidth = 0.05;  // m, the cells of the split block; the others are 0.1 m.
constexpr double kStepDuration = 0.01;  // s.
constexpr double kFirstTryHeight = 1.3;  // m, the cells whose centre is below it hold particles of the first try.
constexpr double kSecondTryHeight = 1.5;  // m, the same for the second try: other particles, a higher liquid.
// The particles of the second try also move off the lattice, by this many cell widths at most (0.1 of 0.25, the most
// allowed), so that the words of every range differ between the tries, the lowest blocks included: with the same
// lattice the cells deep in the liquid would give one set of words for both tries.
constexpr double kSecondTryJitterInCellWidths = 0.1;
constexpr std::uint64_t kSecondTryJitterSeed = 7;
constexpr std::uint64_t kFirstTry = 1;
constexpr std::uint64_t kSecondTry = 2;
constexpr std::uint32_t kRangeCount = 2;
constexpr double kCornerTolerance = 1e-9;  // m, to find a lattice corner by position.

// A cell whose corners 1 to 6 are solid and whose corners 0 and 7 are open: two wet corners that no open edge joins.
struct SplitCell {
  Vec3 low_corner{};  // m, world.
  double width = 0;  // m.
};

double ComputeDistanceToNoSolid(Vec3 /*position*/, const void* /*context*/) {
  return 1.0;
}

bool ComputeIsNear(Vec3 position, Vec3 corner) {
  return std::abs(position.x - corner.x) < kCornerTolerance && std::abs(position.y - corner.y) < kCornerTolerance
      && std::abs(position.z - corner.z) < kCornerTolerance;
}

// The distance to a solid that holds every corner of the cell but its corners 0 and 7: -1 m there, +1 m elsewhere.
double ComputeDistanceToSplittingSolid(Vec3 position, const void* context) {
  const SplitCell& cell = *static_cast<const SplitCell*>(context);
  const Vec3 high_corner = {
      .x = cell.low_corner.x + cell.width,
      .y = cell.low_corner.y + cell.width,
      .z = cell.low_corner.z + cell.width,
  };
  const bool is_in_cell = position.x > cell.low_corner.x - kCornerTolerance
      && position.x < high_corner.x + kCornerTolerance && position.y > cell.low_corner.y - kCornerTolerance
      && position.y < high_corner.y + kCornerTolerance && position.z > cell.low_corner.z - kCornerTolerance
      && position.z < high_corner.z + kCornerTolerance;
  const bool is_open_corner = ComputeIsNear(position, cell.low_corner) || ComputeIsNear(position, high_corner);
  return is_in_cell && !is_open_corner ? -1.0 : 1.0;
}

// The grid, the particles of two tries, the solids and the two ranges of one scene. Built in place: the particles
// point into the grid.
struct Fixture {
  std::unique_ptr<grid::TestGrid> test_grid;
  std::unique_ptr<CellEighthParticles> first_particles;
  std::unique_ptr<CellEighthParticles> second_particles;
  std::unique_ptr<SolidArrays> plain_solid;
  // [range]: a solid that splits the first active cell of the range's first block, so FindLiquidSurface of that range
  // fails with kCellSplitBySolid.
  std::array<std::unique_ptr<SolidArrays>, kRangeCount> splitting_solid;
  std::array<grid::CellBlockRange, kRangeCount> ranges{};
  std::uint32_t block_count = 0;
};

std::vector<particles::MaterialParticlesSettings> BuildLiquids() {
  std::vector<particles::MaterialParticlesSettings> materials;
  materials.reserve(2);
  for (std::size_t material = 0; material < 2; ++material) {
    materials.push_back({
        .material_id = material + 1,
        .ingredient_count = 1,
        .max_particle_count = particles::kTestMaxParticleCount,
    });
  }
  return materials;
}

// Finds the cell that the splitting solid of a range holds: the first active cell place of the range's first block.
std::optional<SplitCell> FindSplitCell(const grid::StaggeredGrid& staggered_grid, grid::CellBlockRange range) {
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  const std::uint32_t first_place = range.first_block * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  for (std::uint32_t place = first_place; place < first_place + grid::kCellPlacesPerBlock; ++place) {
    const grid::CellPlaceIndex cell = {.value = place};
    if (!grid::ComputeIsActiveCellPlace(tables, cell)) {
      continue;
    }
    const double width = grid::ComputeCellWidth(tables.frame, grid::ToSizeLevel(tables, grid::ToCellBlockIndex(cell)));
    const Vec3 centre = grid::ComputeCellCenter(tables, cell);
    return SplitCell{
        .low_corner = {.x = centre.x - (width / 2), .y = centre.y - (width / 2), .z = centre.z - (width / 2)},
        .width = width,
    };
  }
  return std::nullopt;
}

// Builds the column of 1 x 1 x 16 cells of 0.1 m, in 4 layers of blocks over each other, whose first cell is split into
// 8 cells of 0.05 m: 5 blocks in two size levels. The two ranges cut its blocks in two.
std::unique_ptr<Fixture> BuildFixture() {
  auto fixture = std::make_unique<Fixture>();
  const contact::DomainBox split_box = {
      .low_corner = {.x = 0.0, .y = 0.0, .z = 0.0},
      .high_corner = {.x = 0.1, .y = 0.1, .z = 0.1},
  };
  auto test_grid = BuildTwoLevelGrid(RunOn::kCpu, {}, kSmallCellWidth, {.x = 1, .y = 1, .z = 16}, split_box);
  if (!test_grid.has_value()) {
    return nullptr;
  }
  fixture->test_grid = std::make_unique<grid::TestGrid>(std::move(*test_grid));
  const grid::StaggeredGrid& staggered_grid = fixture->test_grid->grid;
  fixture->block_count = staggered_grid.counts().cell_blocks;
  const std::uint32_t first_count = fixture->block_count / 2;
  fixture->ranges = {
      grid::CellBlockRange{.first_block = 0, .block_count = first_count},
      grid::CellBlockRange{.first_block = first_count, .block_count = fixture->block_count - first_count},
  };
  const std::vector<particles::MaterialParticlesSettings> materials = BuildLiquids();
  auto first = BuildCellEighthParticles(RunOn::kCpu, staggered_grid, kFirstTryHeight, materials);
  const EighthJitter second_jitter = {
      .amplitude_in_cell_widths = kSecondTryJitterInCellWidths,
      .seed = kSecondTryJitterSeed,
  };
  auto second =
      BuildCellEighthParticles(RunOn::kCpu, staggered_grid, kSecondTryHeight, materials, nullptr, {}, second_jitter);
  auto plain = BuildSolidFromFunction(staggered_grid, ComputeDistanceToNoSolid, nullptr, nullptr);
  if (!first.has_value() || !second.has_value() || !plain.has_value()) {
    return nullptr;
  }
  fixture->first_particles = std::make_unique<CellEighthParticles>(std::move(*first));
  fixture->second_particles = std::make_unique<CellEighthParticles>(std::move(*second));
  fixture->plain_solid = std::make_unique<SolidArrays>(std::move(*plain));
  for (std::size_t range_index = 0; range_index < kRangeCount; ++range_index) {
    const std::optional<SplitCell> split_cell = FindSplitCell(staggered_grid, fixture->ranges[range_index]);
    if (!split_cell.has_value()) {
      return nullptr;
    }
    auto splitting = BuildSolidFromFunction(staggered_grid, ComputeDistanceToSplittingSolid, nullptr, &*split_cell);
    if (!splitting.has_value()) {
      return nullptr;
    }
    fixture->splitting_solid[range_index] = std::make_unique<SolidArrays>(std::move(*splitting));
  }
  return fixture;
}

std::unique_ptr<PressureBuffersHeld> BuildBuffers(const Fixture& fixture) {
  const std::uint32_t block_count = fixture.block_count;
  const BufferSizes sizes = {
      .max_cells = block_count * 64,
      .max_face_pieces = block_count * 240,
      .max_corners = block_count * 125,
      .max_air_pockets = 8,
      .max_free_solids = 3,
      .max_free_solid_pushes = 64,
      .max_boundary_materials = 2,
      .size_level_count = 2,
  };
  auto held = BuildHeldPressureBuffers(sizes, RunOn::kCpu);
  if (!held.has_value()) {
    return nullptr;
  }
  return std::make_unique<PressureBuffersHeld>(std::move(*held));
}

const CellEighthParticles& FindParticlesOfTry(const Fixture& fixture, std::uint64_t step_try) {
  return step_try == kFirstTry ? *fixture.first_particles : *fixture.second_particles;
}

// What one range call gave: its error (PressureError::kNone when both calls succeeded) and, on success, the maxima of
// its snapshot.
struct RangeResult {
  PressureError error = PressureError::kNone;
  SnapshotMaxima maxima;
};

// Runs ComputeDistanceToSurface and FindLiquidSurface of a try over `range`, with `solid`, into `buffers`. Gives the
// error of the first call that failed, PressureError::kNone when both succeeded.
RangeResult ComputeRange(
    const Fixture& fixture,
    PressureBuffers& buffers,
    std::uint64_t step_try,
    const SolidArrays& solid,
    grid::CellBlockRange range
) {
  const grid::StaggeredGrid& staggered_grid = fixture.test_grid->grid;
  const std::array<std::uint8_t, 2> mask = {1, 1};
  const SurfaceDistanceInputs distance_inputs = {
      .grid = &staggered_grid,
      .blocks = range,
      .particles_try = &FindParticlesOfTry(fixture, step_try).particles_try,
      .material_is_counted = mask,
      .solids = solid.coverage(),
  };
  const std::expected<SurfaceDistances, PressureFailure> distances = ComputeDistanceToSurface(distance_inputs, buffers);
  if (!distances.has_value()) {
    return {.error = distances.error().error, .maxima = {}};
  }
  const LiquidSurfaceInputs surface_inputs = {
      .grid = &staggered_grid,
      .blocks = range,
      .distance_to_surface = *distances,
      .solids = solid.coverage(),
      .step_start_time = 0.0,
      .step_duration = kStepDuration,
      .step_try = step_try,
  };
  const std::expected<GeometrySnapshot, PressureFailure> snapshot = FindLiquidSurface(surface_inputs, buffers);
  if (!snapshot.has_value()) {
    return {.error = snapshot.error().error, .maxima = {}};
  }
  return {
      .error = PressureError::kNone,
      .maxima = {
          .lengthened_distance_count = snapshot->lengthened_distance_count,
          .surface_tension_step_limit = snapshot->surface_tension_step_limit,
      },
  };
}

// The two tries run over the whole grid, one after the other, in buffers of their own.
std::vector<WholeGridTry> BuildWholeGridTries(const Fixture& fixture) {
  std::vector<WholeGridTry> whole_grid_tries;
  for (const std::uint64_t step_try : {kFirstTry, kSecondTry}) {
    const std::unique_ptr<PressureBuffersHeld> held = BuildBuffers(fixture);
    EXPECT_NE(held, nullptr);
    if (held == nullptr) {
      return {};
    }
    const RangeResult result =
        ComputeRange(fixture, *held->buffers, step_try, *fixture.plain_solid, fixture.test_grid->grid.all_blocks());
    EXPECT_EQ(result.error, PressureError::kNone);
    const auto words = ReadPassOneWords(*held->buffers, fixture.block_count);
    EXPECT_TRUE(words.has_value());
    if (!words.has_value()) {
      return {};
    }
    whole_grid_tries.push_back({.step_try = step_try, .words = *words, .maxima = result.maxima});
  }
  return whole_grid_tries;
}

// The words of the blocks of `range` in the words of ReadPassOneWords of a grid of `block_count` blocks with no array
// past the four first: the corner distances, the centre distances, the cell geometries, the face piece geometries.
std::vector<std::uint64_t>
BuildWordsOfRange(std::span<const std::uint64_t> words, std::uint32_t block_count, grid::CellBlockRange range) {
  constexpr std::array<std::size_t, 4> kSectionWordsPerBlock = {125, 64, 512, 1440};
  std::vector<std::uint64_t> slice;
  std::size_t section_start = 0;
  for (const std::size_t per_block : kSectionWordsPerBlock) {
    const std::size_t first = section_start + std::size_t{range.first_block} * per_block;
    for (std::size_t index = first; index < first + std::size_t{range.block_count} * per_block; ++index) {
      slice.push_back(words[index]);
    }
    section_start += std::size_t{block_count} * per_block;
  }
  return slice;
}

// One pass of a scene: a try, and the range whose call fails, if any.
struct PassPlan {
  std::uint64_t step_try = 0;
  std::optional<std::uint32_t> failing_range;
};

PassPlan BuildPlan(std::uint64_t step_try, std::optional<std::uint32_t> failing_range = std::nullopt) {
  return {.step_try = step_try, .failing_range = failing_range};
}

PassObservation BuildObservation(
    std::uint64_t step_try,
    std::uint32_t range_count,
    std::optional<std::uint32_t> failed_range_index,
    std::uint64_t whole_mark,
    std::vector<std::uint64_t> whole_words,
    SnapshotMaxima whole_maxima = {}
) {
  return {
      .step_try = step_try,
      .range_count = range_count,
      .failed_range_index = failed_range_index,
      .whole_mark = whole_mark,
      .whole_words = std::move(whole_words),
      .whole_maxima = whole_maxima,
  };
}

// The maxima the whole buffers carry: those of each range written so far, the counts added and the limit the least.
// A range not written yet adds nothing.
struct WholeMaxima {
  std::array<std::optional<SnapshotMaxima>, kRangeCount> of_range;

  [[nodiscard]] SnapshotMaxima Combine() const {
    SnapshotMaxima total;
    for (const std::optional<SnapshotMaxima>& maxima : of_range) {
      if (maxima.has_value()) {
        total.lengthened_distance_count += maxima->lengthened_distance_count;
        total.surface_tension_step_limit =
            std::min(total.surface_tension_step_limit, maxima->surface_tension_step_limit);
      }
    }
    return total;
  }
};

// Runs one range of a pass as production does: into piece buffers, with the blocks reaching the whole buffers only when
// the range succeeds, so a range that fails leaves the whole buffers as they were. A succeeding range writes the whole
// buffers directly: the same call gives the bytes a copy of the piece would. A failing range is run with its splitting
// solid into scratch buffers and must fail with kCellSplitBySolid; every other call must succeed.
RangeResult ComputeRangeOfPass(
    const Fixture& fixture,
    PressureBuffers& whole_buffers,
    const PassPlan& plan,
    std::uint32_t range_index
) {
  const bool is_failing = plan.failing_range == range_index;
  std::unique_ptr<PressureBuffersHeld> scratch;
  if (is_failing) {
    scratch = BuildBuffers(fixture);
    EXPECT_NE(scratch, nullptr);
    if (scratch == nullptr) {
      return {.error = PressureError::kInternalFault, .maxima = {}};
    }
  }
  const SolidArrays& solid = is_failing ? *fixture.splitting_solid[range_index] : *fixture.plain_solid;
  PressureBuffers& target = is_failing ? *scratch->buffers : whole_buffers;
  const RangeResult result = ComputeRange(fixture, target, plan.step_try, solid, fixture.ranges[range_index]);
  EXPECT_EQ(result.error, is_failing ? PressureError::kCellSplitBySolid : PressureError::kNone)
      << "range " << range_index;
  return result;
}

// Runs the calls of one pass over the two ranges and keeps `mark` as `rule` says. The pass stops at the first failed
// call. Gives the range whose call failed, if any.
std::optional<std::uint32_t> WritePassCalls(
    const Fixture& fixture,
    PressureBuffers& whole_buffers,
    WholeMaxima& whole_maxima,
    MarkRule rule,
    const PassPlan& plan,
    std::uint64_t& mark
) {
  for (std::uint32_t range_index = 0; range_index < kRangeCount; ++range_index) {
    const RangeResult result = ComputeRangeOfPass(fixture, whole_buffers, plan, range_index);
    const bool is_success = result.error == PressureError::kNone;
    if (is_success) {
      whole_maxima.of_range[range_index] = result.maxima;
    }
    const RangeCall call = {
        .step_try = plan.step_try,
        .range_index = range_index,
        .end = is_success ? RangeCallEnd::kSucceeded : RangeCallEnd::kFailed,
    };
    mark = ComputeMarkAfterCall(rule, mark, call);
    if (!is_success) {
      return range_index;
    }
  }
  return std::nullopt;
}

// Runs the passes of `plans` in order into one set of whole buffers and reads the mark and the words after each.
std::vector<PassObservation>
BuildPassObservations(const Fixture& fixture, MarkRule rule, std::span<const PassPlan> plans) {
  std::vector<PassObservation> passes;
  const std::unique_ptr<PressureBuffersHeld> held = BuildBuffers(fixture);
  EXPECT_NE(held, nullptr);
  if (held == nullptr) {
    return passes;
  }
  std::uint64_t mark = 0;
  WholeMaxima whole_maxima;
  for (const PassPlan& plan : plans) {
    const std::optional<std::uint32_t> failed_range =
        WritePassCalls(fixture, *held->buffers, whole_maxima, rule, plan, mark);
    const auto words = ReadPassOneWords(*held->buffers, fixture.block_count);
    EXPECT_TRUE(words.has_value());
    if (!words.has_value()) {
      return {};
    }
    passes.push_back(BuildObservation(plan.step_try, kRangeCount, failed_range, mark, *words, whole_maxima.Combine()));
  }
  return passes;
}

std::vector<std::uint64_t> ToMarks(std::span<const PassObservation> passes) {
  std::vector<std::uint64_t> marks;
  marks.reserve(passes.size());
  for (const PassObservation& pass : passes) {
    marks.push_back(pass.whole_mark);
  }
  return marks;
}

bool ComputeHasText(const std::string& text, const std::string& part) {
  return text.contains(part);
}

// ---- The fixture itself. ----

// Expects the words of each range to differ between the two tries, so a range of one try beside a range of the other is
// no try. The four first arrays come first in the words; the arrays that have places follow them and are not sliced.
void CheckRangesDiffer(const Fixture& fixture, std::span<const WholeGridTry> tries) {
  ASSERT_GE(tries[0].words.size(), std::size_t{fixture.block_count} * (125 + 64 + 64 * 8 + 240 * 6));
  for (std::size_t range_index = 0; range_index < kRangeCount; ++range_index) {
    const std::vector<std::uint64_t> first_words =
        BuildWordsOfRange(tries[0].words, fixture.block_count, fixture.ranges[range_index]);
    const std::vector<std::uint64_t> second_words =
        BuildWordsOfRange(tries[1].words, fixture.block_count, fixture.ranges[range_index]);
    EXPECT_NE(first_words, second_words) << "range " << range_index;
  }
}

TEST(SnapshotMarkFixture, FourLayersOfBlocksInTwoRanges_TwoTriesHoldOtherWords) {
  const std::unique_ptr<Fixture> fixture = BuildFixture();
  ASSERT_NE(fixture, nullptr);
  EXPECT_EQ(fixture->block_count, 5U);  // 4 blocks of cells of 0.1 m over each other and the block of the split cell.
  EXPECT_EQ(CountBlocksInLargestLayer(fixture->test_grid->grid), 2U);  // The layer of the split cell holds two.
  ASSERT_EQ(fixture->ranges[0].first_block + fixture->ranges[0].block_count, fixture->ranges[1].first_block);
  const std::vector<WholeGridTry> tries = BuildWholeGridTries(*fixture);
  ASSERT_EQ(tries.size(), 2U);
  EXPECT_NE(tries[0].words, tries[1].words);
  CheckRangesDiffer(*fixture, tries);
  EXPECT_EQ(
      FindTriesHeldByWholeBuffers(tries, tries[0].words, tries[0].maxima),
      (std::vector<std::uint64_t>{kFirstTry})
  );
  EXPECT_EQ(
      FindTriesHeldByWholeBuffers(tries, tries[1].words, tries[1].maxima),
      (std::vector<std::uint64_t>{kSecondTry})
  );
}

// ---- The rule of copying: the mark follows the effect in every case. ----

// Checks the marks of `plans` under the rule and the effect: the marks equal `expected_marks`, and the checker finds no
// difference.
void CheckRuleMatchesEffect(std::span<const PassPlan> plans, const std::vector<std::uint64_t>& expected_marks) {
  const std::unique_ptr<Fixture> fixture = BuildFixture();
  ASSERT_NE(fixture, nullptr);
  const std::vector<WholeGridTry> tries = BuildWholeGridTries(*fixture);
  ASSERT_EQ(tries.size(), 2U);
  const std::vector<PassObservation> passes = BuildPassObservations(*fixture, MarkRule::kCopyPieceMark, plans);
  ASSERT_EQ(passes.size(), plans.size());
  EXPECT_EQ(ToMarks(passes), expected_marks);
  const std::optional<std::string> difference = FindFirstMarkDifference(tries, passes);
  EXPECT_FALSE(difference.has_value()) << difference.value_or("");
}

TEST(SnapshotMarkRule, TwoTriesBothSucceed_MarkIsEachTry) {
  const std::array<PassPlan, 2> plans = {BuildPlan(kFirstTry), BuildPlan(kSecondTry)};
  const std::unique_ptr<Fixture> fixture = BuildFixture();
  ASSERT_NE(fixture, nullptr);
  const std::vector<WholeGridTry> tries = BuildWholeGridTries(*fixture);
  ASSERT_EQ(tries.size(), 2U);
  const std::vector<PassObservation> passes = BuildPassObservations(*fixture, MarkRule::kCopyPieceMark, plans);
  ASSERT_EQ(passes.size(), 2U);
  EXPECT_EQ(ToMarks(passes), (std::vector<std::uint64_t>{kFirstTry, kSecondTry}));
  // The ranges of a pass write what one run over the whole grid writes, to the bit.
  EXPECT_EQ(passes[0].whole_words, tries[0].words);
  EXPECT_EQ(passes[1].whole_words, tries[1].words);
  const std::optional<std::string> difference = FindFirstMarkDifference(tries, passes);
  EXPECT_FALSE(difference.has_value()) << difference.value_or("");
}

TEST(SnapshotMarkRule, SecondTryFailsInRangeZero_MarkIsZero) {
  const std::array<PassPlan, 2> plans = {
      BuildPlan(kFirstTry),
      BuildPlan(kSecondTry, 0),
  };
  CheckRuleMatchesEffect(plans, {kFirstTry, 0});
}

TEST(SnapshotMarkRule, SecondTryFailsInRangeOne_MarkIsZero) {
  const std::array<PassPlan, 2> plans = {
      BuildPlan(kFirstTry),
      BuildPlan(kSecondTry, 1),
  };
  CheckRuleMatchesEffect(plans, {kFirstTry, 0});
}

TEST(SnapshotMarkRule, FirstTryFailsInRangeOneThenSecondTrySucceeds_MarkIsZeroThenTheSecondTry) {
  const std::array<PassPlan, 2> plans = {
      BuildPlan(kFirstTry, 1),
      BuildPlan(kSecondTry),
  };
  CheckRuleMatchesEffect(plans, {0, kSecondTry});
}

TEST(SnapshotMarkRule, FirstTryFailsInRangeZero_MarkStaysZero) {
  const std::array<PassPlan, 1> plans = {BuildPlan(kFirstTry, 0)};
  CheckRuleMatchesEffect(plans, {0});
}

// ---- The wrong rules, each named. ----

TEST(SnapshotMarkCheck, MarkOnFirstSuccess_FailureInRangeOneLeavesTheSecondTry_IsNamed) {
  const std::unique_ptr<Fixture> fixture = BuildFixture();
  ASSERT_NE(fixture, nullptr);
  const std::vector<WholeGridTry> tries = BuildWholeGridTries(*fixture);
  const std::array<PassPlan, 2> plans = {
      BuildPlan(kFirstTry),
      BuildPlan(kSecondTry, 1),
  };
  const std::vector<PassObservation> passes = BuildPassObservations(*fixture, MarkRule::kMarkOnFirstSuccess, plans);
  ASSERT_EQ(passes.size(), 2U);
  EXPECT_EQ(ToMarks(passes), (std::vector<std::uint64_t>{kFirstTry, kSecondTry}));

  const std::optional<std::string> difference = FindFirstMarkDifference(tries, passes);

  ASSERT_TRUE(difference.has_value());
  EXPECT_TRUE(ComputeHasText(*difference, "pass 1 (try 2, 2 ranges, range 1 failed)")) << *difference;
  EXPECT_TRUE(ComputeHasText(*difference, "the mark is 2")) << *difference;
  EXPECT_TRUE(ComputeHasText(*difference, "the whole buffers hold no try")) << *difference;
  EXPECT_TRUE(ComputeHasText(*difference, "mark on the first success")) << *difference;
}

TEST(SnapshotMarkCheck, MarkKeptOnFailure_FailureInRangeZeroLeavesTheFirstTry_IsNamed) {
  const std::unique_ptr<Fixture> fixture = BuildFixture();
  ASSERT_NE(fixture, nullptr);
  const std::vector<WholeGridTry> tries = BuildWholeGridTries(*fixture);
  const std::array<PassPlan, 2> plans = {
      BuildPlan(kFirstTry),
      BuildPlan(kSecondTry, 0),
  };
  const std::vector<PassObservation> passes = BuildPassObservations(*fixture, MarkRule::kKeepMarkOnFailure, plans);
  ASSERT_EQ(passes.size(), 2U);
  EXPECT_EQ(ToMarks(passes), (std::vector<std::uint64_t>{kFirstTry, kFirstTry}));

  const std::optional<std::string> difference = FindFirstMarkDifference(tries, passes);

  ASSERT_TRUE(difference.has_value());
  EXPECT_TRUE(ComputeHasText(*difference, "pass 1 (try 2, 2 ranges, range 0 failed)")) << *difference;
  EXPECT_TRUE(ComputeHasText(*difference, "the mark is 1")) << *difference;
  EXPECT_TRUE(ComputeHasText(*difference, "mark kept on failure")) << *difference;
}

TEST(SnapshotMarkCheck, MarkNeverSet_WholeHoldsTheTry_IsNamed) {
  const std::unique_ptr<Fixture> fixture = BuildFixture();
  ASSERT_NE(fixture, nullptr);
  const std::vector<WholeGridTry> tries = BuildWholeGridTries(*fixture);
  const std::array<PassPlan, 1> plans = {BuildPlan(kFirstTry)};
  const std::vector<PassObservation> passes = BuildPassObservations(*fixture, MarkRule::kNeverMark, plans);
  ASSERT_EQ(passes.size(), 1U);

  const std::optional<std::string> difference = FindFirstMarkDifference(tries, passes);

  ASSERT_TRUE(difference.has_value());
  EXPECT_TRUE(ComputeHasText(*difference, "pass 0 (try 1, 2 ranges, no range failed)")) << *difference;
  EXPECT_TRUE(ComputeHasText(*difference, "the whole buffers hold try 1")) << *difference;
  EXPECT_TRUE(ComputeHasText(*difference, "mark never set")) << *difference;
}

TEST(SnapshotMarkCheck, MarkRightButArraysOfNoTry_NamesTheArrays) {
  const std::unique_ptr<Fixture> fixture = BuildFixture();
  ASSERT_NE(fixture, nullptr);
  const std::vector<WholeGridTry> tries = BuildWholeGridTries(*fixture);
  const std::array<PassPlan, 1> plans = {BuildPlan(kFirstTry)};
  std::vector<PassObservation> passes = BuildPassObservations(*fixture, MarkRule::kCopyPieceMark, plans);
  ASSERT_EQ(passes.size(), 1U);
  ASSERT_FALSE(passes[0].whole_words.empty());
  passes[0].whole_words.back() ^= 1U;  // One bit of the last face piece.

  const std::optional<std::string> difference = FindFirstMarkDifference(tries, passes);

  ASSERT_TRUE(difference.has_value());
  EXPECT_TRUE(ComputeHasText(*difference, "the whole buffers hold no try")) << *difference;
  EXPECT_TRUE(ComputeHasText(*difference, "copy the piece mark on success, so the arrays are what is wrong"))
      << *difference;
}

// ---- The rules and the effect, on their own. ----

TEST(ComputeMarkAfterCall, EachRuleOnEachCall_GivesItsMark) {
  // [rule][call]: mark before 7, try 3, then (range index 0, success), (0, failure), (1, success), (1, failure).
  const std::array<RangeCall, 4> calls = {
      RangeCall{.step_try = 3, .range_index = 0, .end = RangeCallEnd::kSucceeded},
      RangeCall{.step_try = 3, .range_index = 0, .end = RangeCallEnd::kFailed},
      RangeCall{.step_try = 3, .range_index = 1, .end = RangeCallEnd::kSucceeded},
      RangeCall{.step_try = 3, .range_index = 1, .end = RangeCallEnd::kFailed},
  };
  const std::array<std::array<std::uint64_t, 4>, 4> expected = {
      std::array<std::uint64_t, 4>{3, 0, 3, 0},  // kCopyPieceMark
      std::array<std::uint64_t, 4>{3, 0, 7, 7},  // kMarkOnFirstSuccess: cleared at call 0, kept after.
      std::array<std::uint64_t, 4>{3, 7, 3, 7},  // kKeepMarkOnFailure
      std::array<std::uint64_t, 4>{0, 0, 0, 0},  // kNeverMark
  };
  const std::array<MarkRule, 4> rules = {
      MarkRule::kCopyPieceMark,
      MarkRule::kMarkOnFirstSuccess,
      MarkRule::kKeepMarkOnFailure,
      MarkRule::kNeverMark,
  };
  for (std::size_t rule_index = 0; rule_index < rules.size(); ++rule_index) {
    for (std::size_t call_index = 0; call_index < calls.size(); ++call_index) {
      EXPECT_EQ(ComputeMarkAfterCall(rules[rule_index], 7, calls[call_index]), expected[rule_index][call_index])
          << ToMarkRuleName(rules[rule_index]) << " call " << call_index;
    }
  }
}

TEST(ComputeMarksOfRule, PassWithFailure_StopsAtTheFailedCall) {
  const std::array<PassObservation, 3> passes = {
      BuildObservation(1, 3, std::nullopt, 0, {}),
      BuildObservation(2, 3, 2, 0, {}),
      BuildObservation(3, 3, 0, 0, {}),
  };
  EXPECT_EQ(ComputeMarksOfRule(MarkRule::kCopyPieceMark, passes), (std::vector<std::uint64_t>{1, 0, 0}));
  // Range 0 of pass 1 gives 2 and range 1 keeps it; the failure of range 2 leaves it. Pass 2 clears at its first call.
  EXPECT_EQ(ComputeMarksOfRule(MarkRule::kMarkOnFirstSuccess, passes), (std::vector<std::uint64_t>{1, 2, 0}));
  EXPECT_EQ(ComputeMarksOfRule(MarkRule::kKeepMarkOnFailure, passes), (std::vector<std::uint64_t>{1, 2, 2}));
  EXPECT_EQ(ComputeMarksOfRule(MarkRule::kNeverMark, passes), (std::vector<std::uint64_t>{0, 0, 0}));
}

TEST(FindTriesHeldByWholeBuffers, EqualWordsOfTwoTries_HoldsBoth) {
  const std::array<WholeGridTry, 3> tries = {
      WholeGridTry{.step_try = 1, .words = {1, 2, 3}, .maxima = {}},
      WholeGridTry{.step_try = 2, .words = {1, 2, 4}, .maxima = {}},
      WholeGridTry{.step_try = 3, .words = {1, 2, 3}, .maxima = {}},
  };
  EXPECT_EQ(
      FindTriesHeldByWholeBuffers(tries, std::array<std::uint64_t, 3>{1, 2, 3}, SnapshotMaxima{}),
      (std::vector<std::uint64_t>{1, 3})
  );
  EXPECT_EQ(
      FindTriesHeldByWholeBuffers(tries, std::array<std::uint64_t, 3>{1, 2, 4}, SnapshotMaxima{}),
      (std::vector<std::uint64_t>{2})
  );
}

TEST(FindTriesHeldByWholeBuffers, MixtureOfTwoTries_HoldsNone) {
  const std::array<WholeGridTry, 2> tries = {
      WholeGridTry{.step_try = 1, .words = {1, 2, 3}, .maxima = {}},
      WholeGridTry{.step_try = 2, .words = {1, 2, 4}, .maxima = {}},
  };
  EXPECT_TRUE(FindTriesHeldByWholeBuffers(tries, std::array<std::uint64_t, 3>{1, 2, 5}, SnapshotMaxima{}).empty());
}

std::optional<std::string> FindDifferenceOfOnePass(std::span<const WholeGridTry> tries, const PassObservation& pass) {
  return FindFirstMarkDifference(tries, std::array<PassObservation, 1>{pass});
}

TEST(FindFirstMarkDifference, TwoTriesWithEqualWords_OnlyTheTryOfThePassIsRight) {
  const std::array<WholeGridTry, 2> tries = {
      WholeGridTry{.step_try = 1, .words = {5, 6}, .maxima = {}},
      WholeGridTry{.step_try = 2, .words = {5, 6}, .maxima = {}},
  };

  EXPECT_FALSE(FindDifferenceOfOnePass(tries, BuildObservation(2, 1, std::nullopt, 2, {5, 6})).has_value());
  // Both tries are held, but the pass ran try 2: the mark of the other try, 0 and a third mark are wrong.
  const std::optional<std::string> other =
      FindDifferenceOfOnePass(tries, BuildObservation(2, 1, std::nullopt, 1, {5, 6}));
  const std::optional<std::string> zero =
      FindDifferenceOfOnePass(tries, BuildObservation(2, 1, std::nullopt, 0, {5, 6}));
  const std::optional<std::string> third =
      FindDifferenceOfOnePass(tries, BuildObservation(2, 1, std::nullopt, 3, {5, 6}));

  ASSERT_TRUE(other.has_value());
  EXPECT_TRUE(ComputeHasText(*other, "the whole buffers hold try 1 2")) << *other;
  ASSERT_TRUE(zero.has_value());
  EXPECT_TRUE(ComputeHasText(*zero, "the whole buffers hold try 1 2")) << *zero;
  EXPECT_TRUE(ComputeHasText(*zero, "mark never set")) << *zero;
  EXPECT_TRUE(third.has_value());
}

// ---- The three parts of the definition, on their own. ----

TEST(FindFirstMarkDifference, MarkNotZeroOfATryNotHeld_IsWrong) {
  const std::array<WholeGridTry, 2> tries = {
      WholeGridTry{.step_try = 1, .words = {5, 6}, .maxima = {}},
      WholeGridTry{.step_try = 2, .words = {5, 7}, .maxima = {}},
  };

  // A failed range with words of try 1 and the mark of try 2: part (a) before part (c).
  const std::optional<std::string> difference = FindDifferenceOfOnePass(tries, BuildObservation(3, 2, 1, 2, {5, 6}));

  ASSERT_TRUE(difference.has_value());
  EXPECT_TRUE(ComputeHasText(*difference, "a mark that is not 0 must be a try the whole buffers hold")) << *difference;
}

TEST(FindFirstMarkDifference, FailedRangeLeavesAMarkOfAHeldTry_IsWrong) {
  const std::array<WholeGridTry, 2> tries = {
      WholeGridTry{.step_try = 1, .words = {5, 6}, .maxima = {}},
      WholeGridTry{.step_try = 2, .words = {5, 7}, .maxima = {}},
  };

  const std::array<PassObservation, 2> passes = {
      BuildObservation(1, 2, std::nullopt, 1, {5, 6}),
      BuildObservation(2, 2, 0, 1, {5, 6}),
  };

  const std::optional<std::string> difference = FindFirstMarkDifference(tries, passes);

  ASSERT_TRUE(difference.has_value());
  EXPECT_TRUE(ComputeHasText(*difference, "after a failed range the mark must be 0")) << *difference;
  EXPECT_TRUE(ComputeHasText(*difference, "mark kept on failure")) << *difference;
}

TEST(FindFirstMarkDifference, FailedRangeWithMarkZero_IsRightWhateverTheWords) {
  const std::array<WholeGridTry, 2> tries = {
      WholeGridTry{.step_try = 1, .words = {5, 6}, .maxima = {}},
      WholeGridTry{.step_try = 2, .words = {5, 7}, .maxima = {}},
  };

  // The words of try 1 (the pass failed before it wrote anything), of a mixture, and none (never written).
  EXPECT_FALSE(FindDifferenceOfOnePass(tries, BuildObservation(2, 2, 0, 0, {5, 6})).has_value());
  EXPECT_FALSE(FindDifferenceOfOnePass(tries, BuildObservation(2, 2, 1, 0, {9, 9})).has_value());
  EXPECT_FALSE(FindDifferenceOfOnePass(tries, BuildObservation(2, 2, 0, 0, {})).has_value());
}

TEST(FindFirstMarkDifference, PassSucceededButWholeBuffersNeverWritten_IsWrong) {
  const std::array<WholeGridTry, 1> tries = {WholeGridTry{.step_try = 1, .words = {5, 6}, .maxima = {}}};

  // A writer that copies nothing and never marks: no words, mark 0.
  const std::optional<std::string> never_marks =
      FindDifferenceOfOnePass(tries, BuildObservation(1, 2, std::nullopt, 0, {}));
  // A writer that copies nothing and marks the try: the mark names a try no buffer holds.
  const std::optional<std::string> marks = FindDifferenceOfOnePass(tries, BuildObservation(1, 2, std::nullopt, 1, {}));

  ASSERT_TRUE(never_marks.has_value());
  EXPECT_TRUE(ComputeHasText(*never_marks, "the whole buffers hold no try (no call has written them)")) << *never_marks;
  EXPECT_TRUE(ComputeHasText(*never_marks, "after a pass that succeeded the whole buffers must hold its try"))
      << *never_marks;
  ASSERT_TRUE(marks.has_value());
  EXPECT_TRUE(ComputeHasText(*marks, "a mark that is not 0 must be a try the whole buffers hold")) << *marks;
}

TEST(FindFirstMarkDifference, PassSucceededWithOldTry_IsWrong) {
  const std::array<WholeGridTry, 2> tries = {
      WholeGridTry{.step_try = 1, .words = {5, 6}, .maxima = {}},
      WholeGridTry{.step_try = 2, .words = {5, 7}, .maxima = {}},
  };
  const std::array<PassObservation, 2> passes = {
      BuildObservation(1, 2, std::nullopt, 1, {5, 6}),
      // A writer that copies nothing and keeps the old words and the old mark after a pass of try 2 that succeeded.
      BuildObservation(2, 2, std::nullopt, 1, {5, 6}),
  };

  const std::optional<std::string> difference = FindFirstMarkDifference(tries, passes);

  ASSERT_TRUE(difference.has_value());
  EXPECT_TRUE(ComputeHasText(*difference, "pass 1 (try 2, 2 ranges, no range failed)")) << *difference;
  EXPECT_TRUE(ComputeHasText(*difference, "after a pass that succeeded")) << *difference;
}

TEST(FindFirstMarkDifference, MaximaOfAnotherTry_HoldNoTry) {
  const std::array<WholeGridTry, 1> tries = {
      WholeGridTry{
          .step_try = 1,
          .words = {5, 6},
          .maxima = {.lengthened_distance_count = 3, .surface_tension_step_limit = 0.5},
      },
  };

  const SnapshotMaxima same = {.lengthened_distance_count = 3, .surface_tension_step_limit = 0.5};
  const SnapshotMaxima other_count = {.lengthened_distance_count = 2, .surface_tension_step_limit = 0.5};
  const SnapshotMaxima other_limit = {.lengthened_distance_count = 3, .surface_tension_step_limit = 0.25};

  EXPECT_FALSE(FindDifferenceOfOnePass(tries, BuildObservation(1, 1, std::nullopt, 1, {5, 6}, same)).has_value());
  EXPECT_TRUE(FindDifferenceOfOnePass(tries, BuildObservation(1, 1, std::nullopt, 1, {5, 6}, other_count)).has_value());
  EXPECT_TRUE(FindDifferenceOfOnePass(tries, BuildObservation(1, 1, std::nullopt, 1, {5, 6}, other_limit)).has_value());
  EXPECT_TRUE(FindTriesHeldByWholeBuffers(tries, std::array<std::uint64_t, 2>{5, 6}, other_limit).empty());
}

TEST(ReadPassOneWords, BuffersNoCallHasWritten_HoldNoTry) {
  const std::unique_ptr<Fixture> fixture = BuildFixture();
  ASSERT_NE(fixture, nullptr);
  const std::vector<WholeGridTry> tries = BuildWholeGridTries(*fixture);
  ASSERT_EQ(tries.size(), 2U);
  const std::unique_ptr<PressureBuffersHeld> held = BuildBuffers(*fixture);
  ASSERT_NE(held, nullptr);

  const auto words = ReadPassOneWords(*held->buffers, fixture->block_count);

  ASSERT_TRUE(words.has_value());
  EXPECT_TRUE(words->empty());
  EXPECT_TRUE(FindTriesHeldByWholeBuffers(tries, *words, SnapshotMaxima{}).empty());
  // A mark of 0 is right after a failed range, and wrong after a pass that succeeded.
  EXPECT_FALSE(FindDifferenceOfOnePass(tries, BuildObservation(1, 2, 0, 0, *words)).has_value());
  EXPECT_TRUE(FindDifferenceOfOnePass(tries, BuildObservation(1, 2, std::nullopt, 0, *words)).has_value());
}

TEST(FindFirstMarkDifference, MarkOfNoRule_SaysSo) {
  const std::array<WholeGridTry, 1> tries = {WholeGridTry{.step_try = 1, .words = {5}, .maxima = {}}};

  const std::optional<std::string> difference =
      FindDifferenceOfOnePass(tries, BuildObservation(1, 1, std::nullopt, 9, {5}));

  ASSERT_TRUE(difference.has_value());
  EXPECT_TRUE(ComputeHasText(*difference, "The marks follow no rule of the reference.")) << *difference;
}

TEST(FindFirstMarkDifference, TriesWithBadStepOrWordCounts_AreBadInput) {
  const PassObservation good = BuildObservation(1, 2, std::nullopt, 1, {5, 6});
  const std::array<WholeGridTry, 1> try_zero = {WholeGridTry{.step_try = 0, .words = {5, 6}, .maxima = {}}};
  const std::array<WholeGridTry, 1> no_words = {WholeGridTry{.step_try = 1, .words = {}, .maxima = {}}};
  const std::array<WholeGridTry, 2> uneven = {
      WholeGridTry{.step_try = 1, .words = {5, 6}, .maxima = {}},
      WholeGridTry{.step_try = 2, .words = {5}, .maxima = {}},
  };

  EXPECT_EQ(FindDifferenceOfOnePass({}, good).value_or(""), "bad input to the reference: no whole-grid try");
  EXPECT_EQ(
      FindDifferenceOfOnePass(no_words, good).value_or(""),
      "bad input to the reference: whole-grid try 0 has no words"
  );
  EXPECT_EQ(
      FindDifferenceOfOnePass(try_zero, good).value_or(""),
      "bad input to the reference: whole-grid try 0 has step_try 0"
  );
  EXPECT_EQ(
      FindDifferenceOfOnePass(uneven, good).value_or(""),
      "bad input to the reference: whole-grid try 1 has 1 words, try 0 has 2"
  );
}

TEST(FindFirstMarkDifference, PassesWithBadFields_AreBadInput) {
  const std::array<WholeGridTry, 1> tries = {WholeGridTry{.step_try = 1, .words = {5, 6}, .maxima = {}}};

  EXPECT_FALSE(FindDifferenceOfOnePass(tries, BuildObservation(1, 2, std::nullopt, 1, {5, 6})).has_value());
  EXPECT_EQ(
      FindDifferenceOfOnePass(tries, BuildObservation(0, 2, std::nullopt, 1, {5, 6})).value_or(""),
      "bad input to the reference: pass 0 has step_try 0"
  );
  EXPECT_EQ(
      FindDifferenceOfOnePass(tries, BuildObservation(1, 0, std::nullopt, 1, {5, 6})).value_or(""),
      "bad input to the reference: pass 0 has no range"
  );
  EXPECT_EQ(
      FindDifferenceOfOnePass(tries, BuildObservation(1, 2, 2, 1, {5, 6})).value_or(""),
      "bad input to the reference: pass 0 fails range 2 of 2"
  );
  EXPECT_EQ(
      FindDifferenceOfOnePass(tries, BuildObservation(1, 2, std::nullopt, 1, {5})).value_or(""),
      "bad input to the reference: pass 0 has 1 words, the whole-grid tries have 2"
  );
}

}  // namespace
}  // namespace fluidity::pressure
