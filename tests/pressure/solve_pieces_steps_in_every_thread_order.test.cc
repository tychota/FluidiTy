// Functional test: the per-item steps of the solve pieces, run as the GPU runs them, give what the CPU gives.
//
// The GPU half of each solve piece (pressure/solve_pieces_gpu.h) is a few launches over the per-item steps of
// pressure/solve_pieces_steps.h: one thread for each connection (face inertia, push, the velocity after the
// pressure) or one thread for each equation cell (the flow imbalance, the volume error and the own weight, each a
// gather over the cell's connections in ascending face place, so no thread writes the two ends of a connection), then
// the stop rule's terms, the squares of the right sides and the weighted values and means of the blobs. A failing item
// offers its failure key to a status record with an integer minimum; a second launch lets the item whose key is the
// smallest write the failure. This test replays every launch on the CPU, thread by thread, in launch order and in
// reverse, with the GPU's own number of threads and with fewer threads that each take several items, and compares what
// the replay writes, to the bit, and the failure it finds with what the CPU piece gives on the same scene.
//
// The replay builds its own arrays and calls the shared steps that the CPU functions do not call for the gathers (the
// CPU adds each connection to its two ends in one loop over the connections), so a gather that visits the pieces of a
// cell in another order, drops a connection, or adds one twice gives other bits here. The means of the sealed blobs are
// replayed whole: the run partial of each blob in each cell block sums filled_volume x value straight from the input
// (ComputeWeightedRunPartialOfBlobAt, no array of weighted values and no solve vector), and a tree sums a blob's
// partials (ComputeTotalOfBlobAt), compared to the CPU's own layout (ApplyGroupTotalsOfBlobs through the public
// pieces). The totals over the cell blocks between the launches are the CPU's own (ComputeBlockPartial and
// ComputeTotalOfBlocks), so the replay checks the steps, and the GPU test checks the launches. A GPU half that drops or
// wrongly indexes its own copy of a pointer does not show here; only the GPU test checks that.
//
// Which wrong GPU half each test rejects: a gather that adds the connections of a cell in descending face place gives
// other bits in the cells with three or more connections of unequal terms; a thread that writes the other end of its
// connection gives other bits in the reverse order; a failure that is the first to finish instead of the smallest key
// gives another failure in the reverse order; a key that does not order by pass, then place, gives the failure of a
// cell before that of a connection; a connection that fails in a gather and is written by both of its end cells has two
// writers for one key.

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/thread_replay.h"
#include "fluidity/pressure/block_sums.h"
#include "fluidity/pressure/block_sums_steps.h"
#include "fluidity/pressure/coupled_pieces_steps.h"
#include "fluidity/pressure/coupled_solve_pieces.h"
#include "fluidity/pressure/flow_imbalance.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_equations_steps.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_solve.h"
#include "fluidity/pressure/pressure_solve_internal.h"
#include "fluidity/pressure/pressure_status_record.h"
#include "fluidity/pressure/solve_pieces_steps.h"
#include "fluidity/pressure/testing/box_scenes.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

// clang-tidy: a test expands one branch for each EXPECT_ macro, so a loop of checks counts as complex.
// NOLINTBEGIN(readability-function-cognitive-complexity)

// The threads of a replay: the GPU's own number (0), and 7, so that each thread takes several items.
constexpr std::size_t kSmallThreadCount = 7;
constexpr double kSentinel = 7777.0;  // Written before a call, so a place the call forgets to write shows.
constexpr double kStiffness = 1e6;  // Pa, a bulk stiffness that gives every cell a squeeze allowance above 0.

std::vector<grid::ReplayLaunch> BuildLaunches() {
  std::vector<grid::ReplayLaunch> launches;
  for (const grid::LaunchOrder order : grid::kLaunchOrders) {
    launches.push_back({.order = order, .thread_count = 0});
    launches.push_back({.order = order, .thread_count = kSmallThreadCount});
  }
  return launches;
}

std::string ToLaunchName(grid::ReplayLaunch launch) {
  const std::string order = launch.order == grid::LaunchOrder::kForward ? "forward" : "reverse";
  return order + ", " + std::to_string(launch.thread_count) + " threads";
}

// A scene and the equations built from it.
struct SceneEquations {
  std::unique_ptr<EquationScene> scene;
  PressureEquations equations;
};

// Builds the mixed-size scene with a stiffness and a carried pressure pattern, then its equations.
std::optional<SceneEquations> BuildMixedEquations() {
  std::expected<std::unique_ptr<EquationScene>, PressureFailure> scene =
      BuildMixedSizeScene(RunOn::kCpu, {.x = 4, .y = 4, .z = 4}, 0.0);
  if (!scene.has_value()) {
    return std::nullopt;
  }
  SceneEquations built;
  built.scene = std::move(*scene);
  const std::size_t place_count =
      std::size_t{built.scene->test_grid.grid.counts().cell_blocks} * grid::kCellPlacesPerBlock;
  for (std::size_t place = 0; place < place_count; ++place) {
    built.scene->arrays.bulk_stiffness.data()[place] = kStiffness;
    built.scene->arrays.carried_pressure.data()[place] = 1.0 + static_cast<double>(place);
  }
  const std::size_t face_count =
      std::size_t{built.scene->test_grid.grid.counts().cell_blocks} * grid::kFacePlacesPerBlock;
  for (std::size_t place = 0; place < face_count; ++place) {
    built.scene->arrays.velocity_before_pressure.data()[place] = 0.05 * std::cos(static_cast<double>(place));
  }
  const std::expected<PressureEquations, PressureFailure> equations =
      BuildPressureEquations(built.scene->inputs(), *built.scene->held.buffers);
  if (!equations.has_value()) {
    return std::nullopt;
  }
  built.equations = *equations;
  return built;
}

std::size_t ComputeCellPlaceCount(const grid::StaggeredGrid& staggered_grid) {
  return std::size_t{staggered_grid.counts().cell_blocks} * grid::kCellPlacesPerBlock;
}

std::size_t ComputeFacePlaceCount(const grid::StaggeredGrid& staggered_grid) {
  return std::size_t{staggered_grid.counts().cell_blocks} * grid::kFacePlacesPerBlock;
}

double ToPatternPressure(std::size_t place) {
  return 100.0 + (7.0 * static_cast<double>(place % 5)) + (0.001 * static_cast<double>(place));
}

double ToPatternVelocity(std::size_t place) {
  return 0.1 * std::sin(static_cast<double>(place) + 1.0);
}

double ToPatternScale(std::size_t place) {
  return 0.25 + (0.75 * static_cast<double>(place % 4) / 3.0);
}

// The words of `count` values, for a bit-for-bit comparison.
std::vector<std::uint64_t> ToWords(const double* values, std::size_t count) {
  std::vector<std::uint64_t> words;
  words.reserve(count);
  for (std::size_t place = 0; place < count; ++place) {
    words.push_back(std::bit_cast<std::uint64_t>(values[place]));
  }
  return words;
}

// What one launch found: nothing, or the failure of the item with the smallest key.
using LaunchFailure = std::optional<PressureFailure>;

// Runs the launch of `item_count` items whose items are `body(item)`, each giving an OfferedFailure, as the GPU half
// does: every thread offers its item's key with a minimum, then a second run lets the item whose key is the smallest
// and that is the writer of its failure write it. Returns the failure, or nothing when no item failed. When
// `writer_count` is not null it receives how many items wrote the failure: the GPU half has one writer for each key.
template <typename Body>
LaunchFailure ComputeFailureOfLaunch(
    std::size_t item_count,
    grid::ReplayLaunch launch,
    Body body,
    std::size_t* writer_count = nullptr
) {
  std::uint64_t first_key = kNoFailureKey;
  grid::ApplyEveryThreadOfLaunch(item_count, launch, [&](std::size_t item) {
    first_key = std::min(first_key, body(static_cast<std::uint32_t>(item)).failure_key);
    return true;
  });
  if (writer_count != nullptr) {
    *writer_count = 0;
  }
  if (first_key == kNoFailureKey) {
    return std::nullopt;
  }
  PressureFailure failure = {.error = PressureError::kInternalFault};
  if (first_key != kInternalFaultFailureKey) {
    grid::ApplyEveryThreadOfLaunch(item_count, launch, [&](std::size_t item) {
      const OfferedFailure outcome = body(static_cast<std::uint32_t>(item));
      if (outcome.failure_key == first_key && outcome.is_failure_writer) {
        failure = outcome.failure;
        if (writer_count != nullptr) {
          ++*writer_count;
        }
      }
      return true;
    });
  }
  return failure;
}

void CheckSameFailure(const std::string& where, const PressureFailure& expected, const LaunchFailure& actual) {
  ASSERT_TRUE(actual.has_value()) << where;
  EXPECT_EQ(actual->error, expected.error) << where;
  EXPECT_EQ(actual->cell_index.value, expected.cell_index.value) << where;
  EXPECT_EQ(actual->face_piece_index.value, expected.face_piece_index.value) << where;
  EXPECT_EQ(std::bit_cast<std::uint64_t>(actual->magnitude), std::bit_cast<std::uint64_t>(expected.magnitude)) << where;
}

// The arrays of one piece call: the pattern pressure and velocity at every place the call reads, with a held copy for
// the CPU function and plain vectors for the replay.
struct Patterns {
  std::vector<double> pressure;
  std::vector<double> velocity;
  std::vector<double> scale;
};

Patterns BuildPatterns(const SceneEquations& built) {
  const grid::StaggeredGrid& staggered_grid = built.scene->test_grid.grid;
  Patterns patterns;
  for (std::size_t place = 0; place < ComputeCellPlaceCount(staggered_grid); ++place) {
    patterns.pressure.push_back(ToPatternPressure(place));
  }
  // The velocity is the one before pressure with a change at the connections only, as SolvePressure leaves it.
  for (std::size_t place = 0; place < ComputeFacePlaceCount(staggered_grid); ++place) {
    patterns.velocity.push_back(built.scene->arrays.velocity_before_pressure.data()[place]);
    patterns.scale.push_back(ToPatternScale(place));
  }
  const EquationArrays& record = *built.equations.arrays;
  for (std::uint32_t index = 0; index < record.connection_count; ++index) {
    const std::size_t place = record.connections[index].face_piece_index.value;
    patterns.velocity[place] += ToPatternVelocity(place);
  }
  return patterns;
}

void CopyToCells(const std::vector<double>& values, grid::CellValues<double>& cells) {
  for (std::size_t place = 0; place < values.size(); ++place) {
    cells.data()[place] = values[place];
  }
}

void CopyToFaces(const std::vector<double>& values, grid::FaceValues<double>& faces) {
  for (std::size_t place = 0; place < values.size(); ++place) {
    faces.data()[place] = values[place];
  }
}

TEST(ComputeFaceInertia, ReplayedInEveryThreadOrder_GivesTheCpuBits) {
  const std::optional<SceneEquations> built = BuildMixedEquations();
  ASSERT_TRUE(built.has_value());
  const grid::StaggeredGrid& staggered_grid = built->scene->test_grid.grid;
  const EquationArrays& record = *built->equations.arrays;
  auto cpu = BuildHeldFaceValues<double>(staggered_grid, kSentinel);
  ASSERT_TRUE(cpu.has_value());
  ASSERT_TRUE(ComputeFaceInertia(built->equations, cpu->values).has_value());
  const std::size_t face_count = ComputeFacePlaceCount(staggered_grid);
  ASSERT_GT(record.connection_count, 0U);
  for (const grid::ReplayLaunch launch : BuildLaunches()) {
    std::vector<double> replay(face_count, 0.0);
    const LaunchFailure failure = ComputeFailureOfLaunch(record.connection_count, launch, [&](std::uint32_t item) {
      return ApplyFaceInertiaAt(record, built->equations.step_duration, item, replay.data());
    });
    EXPECT_FALSE(failure.has_value()) << ToLaunchName(launch);
    EXPECT_EQ(ToWords(replay.data(), face_count), ToWords(cpu->values.data(), face_count)) << ToLaunchName(launch);
  }
}

TEST(ComputePressurePush, ReplayedInEveryThreadOrder_GivesTheCpuBits) {
  const std::optional<SceneEquations> built = BuildMixedEquations();
  ASSERT_TRUE(built.has_value());
  const grid::StaggeredGrid& staggered_grid = built->scene->test_grid.grid;
  const EquationArrays& record = *built->equations.arrays;
  const Patterns patterns = BuildPatterns(*built);
  auto pressure = BuildHeldCellValues<double>(staggered_grid, 0.0);
  ASSERT_TRUE(pressure.has_value());
  CopyToCells(patterns.pressure, pressure->values);
  const std::size_t face_count = ComputeFacePlaceCount(staggered_grid);
  for (const GivenTerms given_terms : {GivenTerms::kIncluded, GivenTerms::kLeftOut}) {
    auto cpu = BuildHeldFaceValues<double>(staggered_grid, kSentinel);
    ASSERT_TRUE(cpu.has_value());
    ASSERT_TRUE(ComputePressurePush(built->equations, pressure->values, given_terms, cpu->values).has_value());
    for (const grid::ReplayLaunch launch : BuildLaunches()) {
      std::vector<double> replay(face_count, 0.0);
      const LaunchFailure failure = ComputeFailureOfLaunch(record.connection_count, launch, [&](std::uint32_t item) {
        return ApplyPushOfConnectionAt(
            record,
            patterns.pressure.data(),
            nullptr,
            given_terms,
            built->equations.step_duration,
            item,
            replay.data()
        );
      });
      EXPECT_FALSE(failure.has_value()) << ToLaunchName(launch);
      EXPECT_EQ(ToWords(replay.data(), face_count), ToWords(cpu->values.data(), face_count)) << ToLaunchName(launch);
    }
  }
}

TEST(ApplyPressure, ReplayedInEveryThreadOrder_GivesTheCpuBits) {
  const std::optional<SceneEquations> built = BuildMixedEquations();
  ASSERT_TRUE(built.has_value());
  const grid::StaggeredGrid& staggered_grid = built->scene->test_grid.grid;
  const EquationArrays& record = *built->equations.arrays;
  const Patterns patterns = BuildPatterns(*built);
  auto pressure = BuildHeldCellValues<double>(staggered_grid, 0.0);
  auto cpu = BuildHeldFaceValues<double>(staggered_grid, 0.0);
  ASSERT_TRUE(pressure.has_value() && cpu.has_value());
  CopyToCells(patterns.pressure, pressure->values);
  CopyToFaces(patterns.velocity, cpu->values);
  ASSERT_TRUE(ApplyPressure(built->equations, pressure->values, cpu->values).has_value());
  const std::size_t face_count = ComputeFacePlaceCount(staggered_grid);
  for (const grid::ReplayLaunch launch : BuildLaunches()) {
    std::vector<double> replay = patterns.velocity;
    const LaunchFailure failure = ComputeFailureOfLaunch(record.connection_count, launch, [&](std::uint32_t item) {
      return ApplyPressureAt(record, patterns.pressure.data(), built->equations.step_duration, item, replay.data());
    });
    EXPECT_FALSE(failure.has_value()) << ToLaunchName(launch);
    EXPECT_EQ(ToWords(replay.data(), face_count), ToWords(cpu->values.data(), face_count)) << ToLaunchName(launch);
  }
}

TEST(ApplyPressure, TwoVelocitiesNotFinite_ReportTheLowestFacePlaceInEveryThreadOrder) {
  const std::optional<SceneEquations> built = BuildMixedEquations();
  ASSERT_TRUE(built.has_value());
  const grid::StaggeredGrid& staggered_grid = built->scene->test_grid.grid;
  const EquationArrays& record = *built->equations.arrays;
  Patterns patterns = BuildPatterns(*built);
  ASSERT_GT(record.connection_count, 10U);
  // Two bad velocities: the later one is NaN, the earlier one infinity. The lowest face place fails first.
  const std::size_t early_place = record.connections[3].face_piece_index.value;
  const std::size_t late_place = record.connections[9].face_piece_index.value;
  patterns.velocity[late_place] = std::numeric_limits<double>::quiet_NaN();
  patterns.velocity[early_place] = std::numeric_limits<double>::infinity();
  auto pressure = BuildHeldCellValues<double>(staggered_grid, 0.0);
  auto cpu = BuildHeldFaceValues<double>(staggered_grid, 0.0);
  ASSERT_TRUE(pressure.has_value() && cpu.has_value());
  CopyToCells(patterns.pressure, pressure->values);
  CopyToFaces(patterns.velocity, cpu->values);
  const std::expected<void, PressureFailure> called = ApplyPressure(built->equations, pressure->values, cpu->values);
  ASSERT_FALSE(called.has_value());
  EXPECT_EQ(called.error().face_piece_index.value, early_place);
  for (const grid::ReplayLaunch launch : BuildLaunches()) {
    std::vector<double> replay = patterns.velocity;
    const LaunchFailure failure = ComputeFailureOfLaunch(record.connection_count, launch, [&](std::uint32_t item) {
      return ApplyPressureAt(record, patterns.pressure.data(), built->equations.step_duration, item, replay.data());
    });
    CheckSameFailure(ToLaunchName(launch), called.error(), failure);
  }
}

TEST(ComputeFlowImbalance, ReplayedInEveryThreadOrder_GivesTheCpuBits) {
  const std::optional<SceneEquations> built = BuildMixedEquations();
  ASSERT_TRUE(built.has_value());
  const grid::StaggeredGrid& staggered_grid = built->scene->test_grid.grid;
  const EquationArrays& record = *built->equations.arrays;
  const Patterns patterns = BuildPatterns(*built);
  auto velocity = BuildHeldFaceValues<double>(staggered_grid, 0.0);
  auto cpu = BuildHeldCellValues<double>(staggered_grid, kSentinel);
  ASSERT_TRUE(velocity.has_value() && cpu.has_value());
  CopyToFaces(patterns.velocity, velocity->values);
  ASSERT_TRUE(ComputeFlowImbalance(built->equations, velocity->values, cpu->values).has_value());
  const std::size_t cell_count = ComputeCellPlaceCount(staggered_grid);
  for (const grid::ReplayLaunch launch : BuildLaunches()) {
    std::vector<double> replay(cell_count, 0.0);
    const LaunchFailure failure = ComputeFailureOfLaunch(record.equation_count, launch, [&](std::uint32_t item) {
      return ApplyFlowImbalanceAt(record, patterns.velocity.data(), item, replay.data());
    });
    EXPECT_FALSE(failure.has_value()) << ToLaunchName(launch);
    EXPECT_EQ(ToWords(replay.data(), cell_count), ToWords(cpu->values.data(), cell_count)) << ToLaunchName(launch);
  }
}

TEST(ComputeVolumeError, ReplayedInEveryThreadOrder_GivesTheCpuBits) {
  const std::optional<SceneEquations> built = BuildMixedEquations();
  ASSERT_TRUE(built.has_value());
  const grid::StaggeredGrid& staggered_grid = built->scene->test_grid.grid;
  const EquationArrays& record = *built->equations.arrays;
  const Patterns patterns = BuildPatterns(*built);
  auto pressure = BuildHeldCellValues<double>(staggered_grid, 0.0);
  auto velocity = BuildHeldFaceValues<double>(staggered_grid, 0.0);
  ASSERT_TRUE(pressure.has_value() && velocity.has_value());
  CopyToCells(patterns.pressure, pressure->values);
  CopyToFaces(patterns.velocity, velocity->values);
  const std::size_t cell_count = ComputeCellPlaceCount(staggered_grid);
  for (const GivenTerms given_terms : {GivenTerms::kIncluded, GivenTerms::kLeftOut}) {
    auto cpu = BuildHeldCellValues<double>(staggered_grid, kSentinel);
    ASSERT_TRUE(cpu.has_value());
    ASSERT_TRUE(
        ComputeVolumeError(built->equations, pressure->values, velocity->values, given_terms, cpu->values).has_value()
    );
    for (const grid::ReplayLaunch launch : BuildLaunches()) {
      std::vector<double> replay(cell_count, 0.0);
      const LaunchFailure failure = ComputeFailureOfLaunch(record.equation_count, launch, [&](std::uint32_t item) {
        return ApplyVolumeErrorAt(
            record,
            patterns.pressure.data(),
            patterns.velocity.data(),
            given_terms,
            item,
            replay.data()
        );
      });
      EXPECT_FALSE(failure.has_value()) << ToLaunchName(launch);
      EXPECT_EQ(ToWords(replay.data(), cell_count), ToWords(cpu->values.data(), cell_count)) << ToLaunchName(launch);
    }
  }
}

TEST(ComputeVolumeError, ABadVelocityAndABadPressure_ReportTheConnectionFirstInEveryThreadOrder) {
  const std::optional<SceneEquations> built = BuildMixedEquations();
  ASSERT_TRUE(built.has_value());
  const grid::StaggeredGrid& staggered_grid = built->scene->test_grid.grid;
  const EquationArrays& record = *built->equations.arrays;
  Patterns patterns = BuildPatterns(*built);
  ASSERT_GT(record.equation_count, 4U);
  // A pressure that is not finite in the first cell (a cell failure, pass 2) and a velocity that is not finite at a
  // connection of a later cell (a connection failure, pass 1): the connection comes first, as on the CPU.
  patterns.pressure[record.cell_equations[0].cell_index.value] = std::numeric_limits<double>::infinity();
  const std::size_t bad_place = record.connections[record.connection_count - 1].face_piece_index.value;
  patterns.velocity[bad_place] = std::numeric_limits<double>::quiet_NaN();
  auto pressure = BuildHeldCellValues<double>(staggered_grid, 0.0);
  auto velocity = BuildHeldFaceValues<double>(staggered_grid, 0.0);
  auto cpu = BuildHeldCellValues<double>(staggered_grid, kSentinel);
  ASSERT_TRUE(pressure.has_value() && velocity.has_value() && cpu.has_value());
  CopyToCells(patterns.pressure, pressure->values);
  CopyToFaces(patterns.velocity, velocity->values);
  const std::expected<void, PressureFailure> called =
      ComputeVolumeError(built->equations, pressure->values, velocity->values, GivenTerms::kIncluded, cpu->values);
  ASSERT_FALSE(called.has_value());
  EXPECT_EQ(called.error().error, PressureError::kBadInput);
  EXPECT_EQ(called.error().face_piece_index.value, bad_place);
  const std::size_t cell_count = ComputeCellPlaceCount(staggered_grid);
  for (const grid::ReplayLaunch launch : BuildLaunches()) {
    std::vector<double> replay(cell_count, 0.0);
    const LaunchFailure failure = ComputeFailureOfLaunch(record.equation_count, launch, [&](std::uint32_t item) {
      return ApplyVolumeErrorAt(
          record,
          patterns.pressure.data(),
          patterns.velocity.data(),
          GivenTerms::kIncluded,
          item,
          replay.data()
      );
    });
    CheckSameFailure(ToLaunchName(launch), called.error(), failure);
  }
  // Without the bad velocity the failure is the cell's, at the first cell.
  patterns.velocity[bad_place] = built->scene->arrays.velocity_before_pressure.data()[bad_place];
  CopyToFaces(patterns.velocity, velocity->values);
  const std::expected<void, PressureFailure> cell_called =
      ComputeVolumeError(built->equations, pressure->values, velocity->values, GivenTerms::kIncluded, cpu->values);
  ASSERT_FALSE(cell_called.has_value());
  EXPECT_EQ(cell_called.error().cell_index.value, record.cell_equations[0].cell_index.value);
  for (const grid::ReplayLaunch launch : BuildLaunches()) {
    std::vector<double> replay(cell_count, 0.0);
    const LaunchFailure failure = ComputeFailureOfLaunch(record.equation_count, launch, [&](std::uint32_t item) {
      return ApplyVolumeErrorAt(
          record,
          patterns.pressure.data(),
          patterns.velocity.data(),
          GivenTerms::kIncluded,
          item,
          replay.data()
      );
    });
    CheckSameFailure(ToLaunchName(launch), cell_called.error(), failure);
  }
}

TEST(ComputeOwnWeight, ReplayedInEveryThreadOrder_GivesTheCpuBits) {
  const std::optional<SceneEquations> built = BuildMixedEquations();
  ASSERT_TRUE(built.has_value());
  const grid::StaggeredGrid& staggered_grid = built->scene->test_grid.grid;
  const EquationArrays& record = *built->equations.arrays;
  const Patterns patterns = BuildPatterns(*built);
  auto scale = BuildHeldFaceValues<double>(staggered_grid, 1.0);
  ASSERT_TRUE(scale.has_value());
  CopyToFaces(patterns.scale, scale->values);
  const std::size_t cell_count = ComputeCellPlaceCount(staggered_grid);
  for (const bool is_scale_given : {false, true}) {
    auto cpu = BuildHeldCellValues<double>(staggered_grid, kSentinel);
    ASSERT_TRUE(cpu.has_value());
    ASSERT_TRUE(ComputeOwnWeight(built->equations, is_scale_given ? &scale->values : nullptr, cpu->values).has_value());
    for (const grid::ReplayLaunch launch : BuildLaunches()) {
      std::vector<double> replay(cell_count, 0.0);
      const LaunchFailure failure = ComputeFailureOfLaunch(record.equation_count, launch, [&](std::uint32_t item) {
        return ApplyOwnWeightAt(record, is_scale_given ? patterns.scale.data() : nullptr, item, replay.data());
      });
      EXPECT_FALSE(failure.has_value()) << ToLaunchName(launch);
      EXPECT_EQ(ToWords(replay.data(), cell_count), ToWords(cpu->values.data(), cell_count)) << ToLaunchName(launch);
    }
  }
}

TEST(ComputeOwnWeight, ANegativeScale_ReportsTheLowestConnectionInEveryThreadOrder) {
  const std::optional<SceneEquations> built = BuildMixedEquations();
  ASSERT_TRUE(built.has_value());
  const grid::StaggeredGrid& staggered_grid = built->scene->test_grid.grid;
  const EquationArrays& record = *built->equations.arrays;
  Patterns patterns = BuildPatterns(*built);
  const std::size_t early_place = record.connections[5].face_piece_index.value;
  const std::size_t late_place = record.connections[40].face_piece_index.value;
  patterns.scale[late_place] = -1.0;
  patterns.scale[early_place] = -2.0;
  auto scale = BuildHeldFaceValues<double>(staggered_grid, 1.0);
  auto cpu = BuildHeldCellValues<double>(staggered_grid, kSentinel);
  ASSERT_TRUE(scale.has_value() && cpu.has_value());
  CopyToFaces(patterns.scale, scale->values);
  const std::expected<void, PressureFailure> called = ComputeOwnWeight(built->equations, &scale->values, cpu->values);
  ASSERT_FALSE(called.has_value());
  EXPECT_EQ(called.error().face_piece_index.value, early_place);
  const std::size_t cell_count = ComputeCellPlaceCount(staggered_grid);
  for (const grid::ReplayLaunch launch : BuildLaunches()) {
    std::vector<double> replay(cell_count, 0.0);
    const LaunchFailure failure = ComputeFailureOfLaunch(record.equation_count, launch, [&](std::uint32_t item) {
      return ApplyOwnWeightAt(record, patterns.scale.data(), item, replay.data());
    });
    CheckSameFailure(ToLaunchName(launch), called.error(), failure);
  }
}

TEST(ComputeStartPressure, ReplayedInEveryThreadOrder_GivesTheCpuBits) {
  const std::optional<SceneEquations> built = BuildMixedEquations();
  ASSERT_TRUE(built.has_value());
  const grid::StaggeredGrid& staggered_grid = built->scene->test_grid.grid;
  const EquationArrays& record = *built->equations.arrays;
  auto cpu = BuildHeldCellValues<double>(staggered_grid, kSentinel);
  ASSERT_TRUE(cpu.has_value());
  ASSERT_TRUE(ComputeStartPressure(built->equations, cpu->values).has_value());
  const std::size_t cell_count = ComputeCellPlaceCount(staggered_grid);
  for (const grid::ReplayLaunch launch : BuildLaunches()) {
    std::vector<double> replay(cell_count, 0.0);
    grid::ApplyEveryThreadOfLaunch(record.equation_count, launch, [&](std::size_t item) {
      ApplyStartPressureAt(record, static_cast<std::uint32_t>(item), replay.data());
      return true;
    });
    EXPECT_EQ(ToWords(replay.data(), cell_count), ToWords(cpu->values.data(), cell_count)) << ToLaunchName(launch);
  }
}

TEST(ComputeWasSolved, ReplayedInEveryThreadOrder_GivesTheCpuMarks) {
  const std::optional<SceneEquations> built = BuildMixedEquations();
  ASSERT_TRUE(built.has_value());
  const grid::StaggeredGrid& staggered_grid = built->scene->test_grid.grid;
  const EquationArrays& record = *built->equations.arrays;
  auto was_solved = BuildHeldFaceValues<std::uint8_t>(staggered_grid, std::uint8_t{9});
  auto cell_was_solved = BuildHeldCellValues<std::uint8_t>(staggered_grid, std::uint8_t{9});
  ASSERT_TRUE(was_solved.has_value() && cell_was_solved.has_value());
  ASSERT_TRUE(ComputeWasSolved(built->equations, was_solved->values, cell_was_solved->values).has_value());
  const std::size_t face_count = ComputeFacePlaceCount(staggered_grid);
  const std::size_t cell_count = ComputeCellPlaceCount(staggered_grid);
  for (const grid::ReplayLaunch launch : BuildLaunches()) {
    std::vector<std::uint8_t> face_marks(face_count, 0);
    std::vector<std::uint8_t> cell_marks(cell_count, 0);
    grid::ApplyEveryThreadOfLaunch(record.connection_count, launch, [&](std::size_t item) {
      ApplyWasSolvedOfConnectionAt(record, static_cast<std::uint32_t>(item), face_marks.data());
      return true;
    });
    grid::ApplyEveryThreadOfLaunch(record.equation_count, launch, [&](std::size_t item) {
      ApplyWasSolvedOfEquationAt(record, static_cast<std::uint32_t>(item), cell_marks.data());
      return true;
    });
    for (std::size_t place = 0; place < face_count; ++place) {
      EXPECT_EQ(face_marks[place], was_solved->values.data()[place]) << ToLaunchName(launch) << " face " << place;
    }
    for (std::size_t place = 0; place < cell_count; ++place) {
      EXPECT_EQ(cell_marks[place], cell_was_solved->values.data()[place]) << ToLaunchName(launch) << " cell " << place;
    }
  }
}

// The sums between the launches of the stop rule use the steps' own ComputeBlockPartial and the tree of the CPU totals.
double ComputeTotalOfValues(const SceneEquations& built, const std::vector<double>& values, PressureBuffers& buffers) {
  PressureArrays& arrays = ToPressureArrays(buffers);
  const std::uint32_t block_count = built.equations.arrays->cell_block_count;
  for (std::uint32_t block = 0; block < block_count; ++block) {
    arrays.block_partials.data()[block] = ComputeBlockPartial(values.data(), grid::kCellPlacesPerBlock, block);
  }
  if (!arrays.sum_buffers.has_value()) {
    ADD_FAILURE() << "the buffers hold no sum buffers";
    return 0.0;
  }
  const std::expected<double, PressureFailure> total =
      ComputeTotalOfBlocks(arrays.block_partials, block_count, *arrays.sum_buffers);
  EXPECT_TRUE(total.has_value());
  return total.has_value() ? *total : 0.0;
}

// The volume rate that the free solids take out of each cell for the patterned pressure (m3/s by cell place), as the
// check forms it: the push sums and the responses are per-block sums in a fixed order, not steps of a launch, so the
// replay takes them from the same call and replays the steps around them.
std::vector<double> BuildFreeSolidOutflow(const SceneEquations& built, const Patterns& patterns) {
  std::vector<double> outflow(patterns.pressure.size(), 0.0);
  const std::expected<void, PressureFailure> done =
      ApplyFreeSolidOutflowRates(built.equations, patterns.pressure.data(), outflow.data(), *built.scene->held.buffers);
  EXPECT_TRUE(done.has_value());
  return outflow;
}

// Takes the free solids' volume rate out of the volume error of every equation cell, as the check does after step 1.
void ApplyFreeSolidOutflow(
    const EquationArrays& record,
    const std::vector<double>& outflow,
    std::vector<double>& volume_error
) {
  for (std::uint32_t equation = 0; equation < record.equation_count; ++equation) {
    const std::uint32_t cell_place = record.cell_equations[equation].cell_index.value;
    volume_error[cell_place] = volume_error[cell_place] - outflow[cell_place];
  }
}

TEST(CheckFlowImbalance, ReplayedInEveryThreadOrder_GivesTheCpuReport) {
  const std::optional<SceneEquations> built = BuildMixedEquations();
  ASSERT_TRUE(built.has_value());
  const grid::StaggeredGrid& staggered_grid = built->scene->test_grid.grid;
  const EquationArrays& record = *built->equations.arrays;
  const Patterns patterns = BuildPatterns(*built);
  auto pressure = BuildHeldCellValues<double>(staggered_grid, 0.0);
  auto velocity = BuildHeldFaceValues<double>(staggered_grid, 0.0);
  ASSERT_TRUE(pressure.has_value() && velocity.has_value());
  CopyToCells(patterns.pressure, pressure->values);
  CopyToFaces(patterns.velocity, velocity->values);
  // A limit no cell is above, so the CPU gives a report, and a norm limit of 0 is not asked for.
  const SolveSettings settings = {.max_iterations = 256, .max_volume_error_rate = 1e30};
  const std::expected<FlowImbalanceReport, PressureFailure> cpu =
      CheckFlowImbalance(built->equations, pressure->values, velocity->values, settings, *built->scene->held.buffers);
  ASSERT_TRUE(cpu.has_value());
  const std::size_t cell_count = ComputeCellPlaceCount(staggered_grid);
  const double step_duration = built->equations.step_duration;
  const std::vector<double> outflow = BuildFreeSolidOutflow(*built, patterns);
  for (const grid::ReplayLaunch launch : BuildLaunches()) {
    std::vector<double> volume_error(cell_count, 0.0);
    std::vector<double> rates(cell_count, 0.0);
    std::vector<double> absolute_error(cell_count, 0.0);
    std::vector<double> squared_error(cell_count, 0.0);
    std::uint32_t is_any_above_limit = 0;
    EXPECT_FALSE(ComputeFailureOfLaunch(record.equation_count, launch, [&](std::uint32_t item) {
                   return ApplyVolumeErrorAt(
                       record,
                       patterns.pressure.data(),
                       patterns.velocity.data(),
                       GivenTerms::kIncluded,
                       item,
                       volume_error.data()
                   );
                 }).has_value());
    ApplyFreeSolidOutflow(record, outflow, volume_error);
    EXPECT_FALSE(
        ComputeFailureOfLaunch(record.equation_count, launch, [&](std::uint32_t item) {
          return ApplyErrorTermsAt(
              record,
              volume_error.data(),
              settings.max_volume_error_rate,
              item,
              {.rate = rates.data(), .absolute_error = absolute_error.data(), .squared_error = squared_error.data()},
              &is_any_above_limit
          );
        }).has_value()
    );
    EXPECT_EQ(is_any_above_limit, 0U) << ToLaunchName(launch);
    // The largest rate: one maximum for each cell block, then the largest of the maxima; the worst cell is the lowest
    // cell place among the cells that hold it.
    double largest_rate = 0.0;
    for (std::uint32_t block = 0; block < record.cell_block_count; ++block) {
      largest_rate = std::max(largest_rate, ComputeLargestOfBlock(rates.data(), grid::kCellPlacesPerBlock, block));
    }
    std::uint32_t worst_cell_place = grid::kNoIndex;
    grid::ApplyEveryThreadOfLaunch(record.equation_count, launch, [&](std::size_t item) {
      worst_cell_place = std::min(
          worst_cell_place,
          ComputeWorstCandidateAt(record, rates.data(), largest_rate, static_cast<std::uint32_t>(item))
      );
      return true;
    });
    PressureBuffers& buffers = *built->scene->held.buffers;
    EXPECT_EQ(largest_rate, cpu->max_volume_error_rate) << ToLaunchName(launch);
    EXPECT_EQ(worst_cell_place, cpu->worst_cell_index.value) << ToLaunchName(launch);
    EXPECT_EQ(
        std::bit_cast<std::uint64_t>(step_duration * ComputeTotalOfValues(*built, volume_error, buffers)),
        std::bit_cast<std::uint64_t>(cpu->net_volume_change)
    ) << ToLaunchName(launch);
    EXPECT_EQ(
        std::bit_cast<std::uint64_t>(step_duration * ComputeTotalOfValues(*built, absolute_error, buffers)),
        std::bit_cast<std::uint64_t>(cpu->total_volume_change)
    ) << ToLaunchName(launch);
    EXPECT_EQ(
        std::bit_cast<std::uint64_t>(std::sqrt(ComputeTotalOfValues(*built, squared_error, buffers))),
        std::bit_cast<std::uint64_t>(cpu->equation_error_norm)
    ) << ToLaunchName(launch);
  }
}

TEST(CheckFlowImbalance, CellsAboveTheLimit_ReplayFindsTheCpuWorstCell) {
  const std::optional<SceneEquations> built = BuildMixedEquations();
  ASSERT_TRUE(built.has_value());
  const grid::StaggeredGrid& staggered_grid = built->scene->test_grid.grid;
  const EquationArrays& record = *built->equations.arrays;
  const Patterns patterns = BuildPatterns(*built);
  auto pressure = BuildHeldCellValues<double>(staggered_grid, 0.0);
  auto velocity = BuildHeldFaceValues<double>(staggered_grid, 0.0);
  ASSERT_TRUE(pressure.has_value() && velocity.has_value());
  CopyToCells(patterns.pressure, pressure->values);
  CopyToFaces(patterns.velocity, velocity->values);
  const SolveSettings settings;
  const std::expected<FlowImbalanceReport, PressureFailure> cpu =
      CheckFlowImbalance(built->equations, pressure->values, velocity->values, settings, *built->scene->held.buffers);
  ASSERT_FALSE(cpu.has_value());
  ASSERT_EQ(cpu.error().error, PressureError::kNotConverged);
  const std::size_t cell_count = ComputeCellPlaceCount(staggered_grid);
  const std::vector<double> outflow = BuildFreeSolidOutflow(*built, patterns);
  for (const grid::ReplayLaunch launch : BuildLaunches()) {
    std::vector<double> volume_error(cell_count, 0.0);
    std::vector<double> rates(cell_count, 0.0);
    std::vector<double> absolute_error(cell_count, 0.0);
    std::vector<double> squared_error(cell_count, 0.0);
    std::uint32_t is_any_above_limit = 0;
    EXPECT_FALSE(ComputeFailureOfLaunch(record.equation_count, launch, [&](std::uint32_t item) {
                   return ApplyVolumeErrorAt(
                       record,
                       patterns.pressure.data(),
                       patterns.velocity.data(),
                       GivenTerms::kIncluded,
                       item,
                       volume_error.data()
                   );
                 }).has_value());
    ApplyFreeSolidOutflow(record, outflow, volume_error);
    EXPECT_FALSE(
        ComputeFailureOfLaunch(record.equation_count, launch, [&](std::uint32_t item) {
          return ApplyErrorTermsAt(
              record,
              volume_error.data(),
              settings.max_volume_error_rate,
              item,
              {.rate = rates.data(), .absolute_error = absolute_error.data(), .squared_error = squared_error.data()},
              &is_any_above_limit
          );
        }).has_value()
    );
    EXPECT_EQ(is_any_above_limit, 1U) << ToLaunchName(launch);
    double largest_rate = 0.0;
    for (std::uint32_t block = 0; block < record.cell_block_count; ++block) {
      largest_rate = std::max(largest_rate, ComputeLargestOfBlock(rates.data(), grid::kCellPlacesPerBlock, block));
    }
    std::uint32_t worst_cell_place = grid::kNoIndex;
    grid::ApplyEveryThreadOfLaunch(record.equation_count, launch, [&](std::size_t item) {
      worst_cell_place = std::min(
          worst_cell_place,
          ComputeWorstCandidateAt(record, rates.data(), largest_rate, static_cast<std::uint32_t>(item))
      );
      return true;
    });
    EXPECT_EQ(worst_cell_place, cpu.error().cell_index.value) << ToLaunchName(launch);
    EXPECT_EQ(largest_rate, cpu.error().magnitude) << ToLaunchName(launch);
  }
}

TEST(CheckFlowImbalance, RightSideNorm_ReplayedInEveryThreadOrder_GivesTheCpuNormLimit) {
  // A jump on every connection makes the surface tension term count non-zero, so the check also limits the norm of the
  // volume errors by a fraction of the norm of the right sides. The replay's squares of the right sides, summed through
  // the cell blocks, give the same limit as the CPU: a norm above it fails, and the failure's limit is the CPU's.
  const std::optional<SceneEquations> built = BuildMixedEquations();
  ASSERT_TRUE(built.has_value());
  const grid::StaggeredGrid& staggered_grid = built->scene->test_grid.grid;
  const EquationArrays& record = *built->equations.arrays;
  PressureArrays& arrays = ToPressureArrays(*built->scene->held.buffers);
  for (std::uint32_t index = 0; index < record.connection_count; ++index) {
    arrays.connections.data()[index].pressure_jump = 0.5 + (0.01 * static_cast<double>(index % 7));
  }
  arrays.equation_arrays.surface_tension_term_count = record.connection_count;
  const Patterns patterns = BuildPatterns(*built);
  auto pressure = BuildHeldCellValues<double>(staggered_grid, 0.0);
  auto velocity = BuildHeldFaceValues<double>(staggered_grid, 0.0);
  ASSERT_TRUE(pressure.has_value() && velocity.has_value());
  CopyToCells(patterns.pressure, pressure->values);
  CopyToFaces(patterns.velocity, velocity->values);
  // Every cell below its rate limit, so only the norm limit can fail; a fraction of 0 makes any norm fail.
  const SolveSettings settings = {.max_volume_error_rate = 1e30, .jump_error_fraction = 0.0};
  const std::expected<FlowImbalanceReport, PressureFailure> cpu =
      CheckFlowImbalance(built->equations, pressure->values, velocity->values, settings, *built->scene->held.buffers);
  ASSERT_FALSE(cpu.has_value());
  ASSERT_EQ(cpu.error().error, PressureError::kNotConverged);
  EXPECT_EQ(cpu.error().limit, 0.0);
  const SolveSettings loose = {.max_volume_error_rate = 1e30, .jump_error_fraction = 1e30};
  const std::expected<FlowImbalanceReport, PressureFailure> cpu_loose =
      CheckFlowImbalance(built->equations, pressure->values, velocity->values, loose, *built->scene->held.buffers);
  ASSERT_TRUE(cpu_loose.has_value());
  const std::size_t cell_count = ComputeCellPlaceCount(staggered_grid);
  for (const grid::ReplayLaunch launch : BuildLaunches()) {
    std::vector<double> squares(cell_count, 0.0);
    EXPECT_FALSE(ComputeFailureOfLaunch(record.equation_count, launch, [&](std::uint32_t item) {
                   return ApplyRightSideSquareAt(record, item, squares.data());
                 }).has_value());
    const double right_side_norm = std::sqrt(ComputeTotalOfValues(*built, squares, *built->scene->held.buffers));
    EXPECT_GT(right_side_norm, 0.0) << ToLaunchName(launch);
    // The CPU's limit with a fraction of 1e-3 is the fraction times this norm: the same bits.
    const double replay_limit = 1e-3 * right_side_norm;
    const SolveSettings fraction = {.max_volume_error_rate = 1e30, .jump_error_fraction = 1e-3};
    const std::expected<FlowImbalanceReport, PressureFailure> cpu_fraction =
        CheckFlowImbalance(built->equations, pressure->values, velocity->values, fraction, *built->scene->held.buffers);
    if (!cpu_fraction.has_value()) {
      EXPECT_EQ(std::bit_cast<std::uint64_t>(cpu_fraction.error().limit), std::bit_cast<std::uint64_t>(replay_limit))
          << ToLaunchName(launch);
    } else {
      EXPECT_LE(cpu_fraction->equation_error_norm, replay_limit) << ToLaunchName(launch);
    }
  }
}

// ---- The means of the blobs ----

// What the means of the blobs gave through the replay: the failure, or the mean of each blob (by blob; the entries of
// the blobs that are not kSealed mean nothing).
struct ReplayedMeans {
  std::vector<double> means;
  LaunchFailure failure;
};

// The means of the blobs through the replay: the failures of the values through CheckWeightedValueAt, one
// partial for each run of a blob's equations in one cell block through ComputeWeightedRunPartialOfBlobAt (the
// filled_volume x value of each equation read from the input, no array of weighted values), a tree over each blob's
// runs through ComputeTotalOfBlobAt, and the means through ApplyMeanOfBlobAt. The equations are listed by blob with a
// stable sort, as the grouping of the GPU half lists them.
ReplayedMeans ComputeMeansOfSealedBlobsInReplay(
    const EquationArrays& record,
    std::span<const PressureBlob> blobs,
    const std::vector<double>& values,
    ValueSource value_source,
    grid::ReplayLaunch launch
) {
  const auto blob_count = static_cast<std::uint32_t>(blobs.size());
  ReplayedMeans result;
  result.failure = ComputeFailureOfLaunch(record.equation_count, launch, [&](std::uint32_t item) {
    return CheckWeightedValueAt(record, blobs.data(), values.data(), value_source, item);
  });
  if (result.failure.has_value()) {
    return result;
  }
  std::vector<std::uint32_t> order_by_blob(record.equation_count, 0);
  for (std::uint32_t equation = 0; equation < record.equation_count; ++equation) {
    order_by_blob[equation] = equation;
  }
  std::ranges::stable_sort(order_by_blob, [&](std::uint32_t first, std::uint32_t second) {
    return record.cell_equations[first].blob_index < record.cell_equations[second].blob_index;
  });
  // The rank of each run (the runs before its start position) and the first position of each blob.
  std::vector<std::uint32_t> run_rank(record.equation_count + 1, 0);
  std::vector<std::uint32_t> first_position_of_blob(blob_count + 1, record.equation_count);
  for (std::uint32_t position = 0; position < record.equation_count; ++position) {
    const bool is_run_start = ComputeIsBlobRunStartAt(record.cell_equations, order_by_blob.data(), position);
    run_rank[position + 1] = run_rank[position] + (is_run_start ? 1U : 0U);
  }
  for (std::uint32_t position = record.equation_count; position > 0; --position) {
    first_position_of_blob[record.cell_equations[order_by_blob[position - 1]].blob_index] = position - 1;
  }
  std::vector<double> run_partials(run_rank[record.equation_count], 0.0);
  grid::ApplyEveryThreadOfLaunch(record.equation_count, launch, [&](std::size_t item) {
    const auto position = static_cast<std::uint32_t>(item);
    if (ComputeIsBlobRunStartAt(record.cell_equations, order_by_blob.data(), position)) {
      run_partials[run_rank[position]] = ComputeWeightedRunPartialOfBlobAt(
          record,
          blobs.data(),
          values.data(),
          value_source,
          order_by_blob.data(),
          record.equation_count,
          position
      );
    }
    return true;
  });
  result.means = std::vector<double>(blob_count, 0.0);
  grid::ApplyEveryThreadOfLaunch(blob_count, launch, [&](std::size_t item) {
    const auto blob = static_cast<std::uint32_t>(item);
    result.means[blob] = ComputeTotalOfBlobAt(
        run_partials.data(),
        run_rank[first_position_of_blob[blob]],
        run_rank[first_position_of_blob[blob + 1]]
    );
    return true;
  });
  result.failure = ComputeFailureOfLaunch(blob_count, launch, [&](std::uint32_t item) {
    return ApplyMeanOfBlobAt(blobs.data(), item, result.means.data());
  });
  return result;
}

// The values of the blob scenes: a different value in every equation cell, kSentinel elsewhere.
std::vector<double> BuildBlobValues(const EquationArrays& record, std::size_t cell_count) {
  std::vector<double> values(cell_count, kSentinel);
  for (std::uint32_t index = 0; index < record.equation_count; ++index) {
    values[record.cell_equations[index].cell_index.value] = 10.0 + (3.0 * static_cast<double>(index % 5));
  }
  return values;
}

TEST(ApplyZeroMeanToSealedBlobs, ReplayedInEveryThreadOrder_GivesTheCpuBits) {
  ThreeBodies bodies = BuildThreeBodies();
  ASSERT_NE(bodies.scene, nullptr);
  BoxScene& scene = *bodies.scene;
  const std::expected<PressureEquations, PressureFailure> built =
      BuildPressureEquations(scene.inputs(), *scene.held.buffers);
  ASSERT_TRUE(built.has_value());
  const EquationArrays& record = *built->arrays;
  const std::size_t cell_count = std::size_t{scene.block_count} * grid::kCellPlacesPerBlock;
  const std::vector<double> values = BuildBlobValues(record, cell_count);
  auto cpu = BuildHeldCellValues<double>(scene.test_grid.grid, 0.0);
  ASSERT_TRUE(cpu.has_value());
  CopyToCells(values, cpu->values);
  ASSERT_TRUE(ApplyZeroMeanToSealedBlobs(*built, cpu->values, *scene.held.buffers).has_value());
  for (const grid::ReplayLaunch launch : BuildLaunches()) {
    const ReplayedMeans means =
        ComputeMeansOfSealedBlobsInReplay(record, built->blobs, values, ValueSource::kGivenValues, launch);
    ASSERT_FALSE(means.failure.has_value()) << ToLaunchName(launch);
    std::vector<double> replay = values;
    grid::ApplyEveryThreadOfLaunch(record.equation_count, launch, [&](std::size_t item) {
      ApplyMeanRemovalAt(
          record,
          built->blobs.data(),
          means.means.data(),
          static_cast<std::uint32_t>(item),
          replay.data()
      );
      return true;
    });
    EXPECT_EQ(ToWords(replay.data(), cell_count), ToWords(cpu->values.data(), cell_count)) << ToLaunchName(launch);
  }
}

TEST(ApplyPressureOffset, ReplayedInEveryThreadOrder_GivesTheCpuBits) {
  ThreeBodies bodies = BuildThreeBodies();
  ASSERT_NE(bodies.scene, nullptr);
  BoxScene& scene = *bodies.scene;
  for (const grid::CellCoord coord : bodies.sealed) {
    scene.arrays.carried_pressure.data()[scene.PlaceOf(coord)] = 100.0 + static_cast<double>(coord.x);
  }
  const std::expected<PressureEquations, PressureFailure> built =
      BuildPressureEquations(scene.inputs(), *scene.held.buffers);
  ASSERT_TRUE(built.has_value());
  const EquationArrays& record = *built->arrays;
  const auto blob_count = static_cast<std::uint32_t>(built->blobs.size());
  const std::size_t cell_count = std::size_t{scene.block_count} * grid::kCellPlacesPerBlock;
  const std::vector<double> values = BuildBlobValues(record, cell_count);
  auto cpu = BuildHeldCellValues<double>(scene.test_grid.grid, 0.0);
  ASSERT_TRUE(cpu.has_value());
  CopyToCells(values, cpu->values);
  ASSERT_TRUE(ApplyPressureOffset(*built, cpu->values, *scene.held.buffers).has_value());
  std::vector<double> cpu_offsets;
  cpu_offsets.reserve(blob_count);
  for (std::uint32_t blob = 0; blob < blob_count; ++blob) {
    cpu_offsets.push_back(ToPressureArrays(*scene.held.buffers).blobs.data()[blob].pressure_offset);
  }
  for (const grid::ReplayLaunch launch : BuildLaunches()) {
    const ReplayedMeans pressure_means =
        ComputeMeansOfSealedBlobsInReplay(record, built->blobs, values, ValueSource::kGivenValues, launch);
    ASSERT_FALSE(pressure_means.failure.has_value()) << ToLaunchName(launch);
    const ReplayedMeans carried_means =
        ComputeMeansOfSealedBlobsInReplay(record, built->blobs, values, ValueSource::kCarriedPressure, launch);
    ASSERT_FALSE(carried_means.failure.has_value()) << ToLaunchName(launch);
    std::vector<double> shifts = pressure_means.means;
    const LaunchFailure failure = ComputeFailureOfLaunch(blob_count, launch, [&](std::uint32_t item) {
      return ApplyOffsetOfBlobAt(built->blobs.data(), item, carried_means.means.data(), shifts.data());
    });
    ASSERT_FALSE(failure.has_value()) << ToLaunchName(launch);
    std::vector<double> replay = values;
    grid::ApplyEveryThreadOfLaunch(record.equation_count, launch, [&](std::size_t item) {
      ApplyOffsetAt(record, built->blobs.data(), shifts.data(), static_cast<std::uint32_t>(item), replay.data());
      return true;
    });
    std::vector<PressureBlob> offset_blobs(blob_count);
    for (std::uint32_t blob = 0; blob < blob_count; ++blob) {
      offset_blobs[blob] = built->blobs[blob];
    }
    grid::ApplyEveryThreadOfLaunch(blob_count, launch, [&](std::size_t item) {
      WriteOffsetOfBlobAt(offset_blobs.data(), shifts.data(), static_cast<std::uint32_t>(item));
      return true;
    });
    EXPECT_EQ(ToWords(replay.data(), cell_count), ToWords(cpu->values.data(), cell_count)) << ToLaunchName(launch);
    for (std::uint32_t blob = 0; blob < blob_count; ++blob) {
      EXPECT_EQ(offset_blobs[blob].pressure_offset, cpu_offsets[blob]) << ToLaunchName(launch) << " blob " << blob;
    }
  }
}

TEST(ApplyZeroMeanToSealedBlobs, ASealedValueNotFinite_ReportsTheLowestCellInEveryThreadOrder) {
  ThreeBodies bodies = BuildThreeBodies();
  ASSERT_NE(bodies.scene, nullptr);
  BoxScene& scene = *bodies.scene;
  const std::expected<PressureEquations, PressureFailure> built =
      BuildPressureEquations(scene.inputs(), *scene.held.buffers);
  ASSERT_TRUE(built.has_value());
  const EquationArrays& record = *built->arrays;
  const std::size_t cell_count = std::size_t{scene.block_count} * grid::kCellPlacesPerBlock;
  std::vector<double> values = BuildBlobValues(record, cell_count);
  // Two sealed cells with a value that is not finite: the lower cell place fails first.
  const std::uint32_t early_place = scene.PlaceOf(bodies.sealed[0]);
  const std::uint32_t late_place = scene.PlaceOf(bodies.sealed[2]);
  values[std::max(early_place, late_place)] = std::numeric_limits<double>::quiet_NaN();
  values[std::min(early_place, late_place)] = std::numeric_limits<double>::infinity();
  auto cpu = BuildHeldCellValues<double>(scene.test_grid.grid, 0.0);
  ASSERT_TRUE(cpu.has_value());
  CopyToCells(values, cpu->values);
  const std::expected<void, PressureFailure> called =
      ApplyZeroMeanToSealedBlobs(*built, cpu->values, *scene.held.buffers);
  ASSERT_FALSE(called.has_value());
  EXPECT_EQ(called.error().error, PressureError::kBadInput);
  EXPECT_EQ(called.error().cell_index.value, std::min(early_place, late_place));
  for (const grid::ReplayLaunch launch : BuildLaunches()) {
    const ReplayedMeans means =
        ComputeMeansOfSealedBlobsInReplay(record, built->blobs, values, ValueSource::kGivenValues, launch);
    CheckSameFailure(ToLaunchName(launch), called.error(), means.failure);
  }
}

TEST(ApplyZeroMeanToSealedBlobs, ABlobOfTwoCellBlocks_ReplayedInEveryThreadOrder_GivesTheCpuBits) {
  // A closed box of 8 x 4 x 4 cells of liquid is one sealed blob across two cell blocks, so its total is a tree over
  // two run partials: a replay that adds the runs in another order, or drops one, gives other bits.
  std::unique_ptr<BoxScene> box = BuildBoxScene({.x = 8, .y = 4, .z = 4});
  ASSERT_NE(box, nullptr);
  box->MakeAllLiquid();
  box->OpenPieces();
  const std::expected<PressureEquations, PressureFailure> built =
      BuildPressureEquations(box->inputs(), *box->held.buffers);
  ASSERT_TRUE(built.has_value());
  ASSERT_EQ(box->block_count, 2U);
  ASSERT_EQ(built->blobs.size(), 1U);
  ASSERT_EQ(built->blobs[0].blob_class, BlobClass::kSealed);
  const EquationArrays& record = *built->arrays;
  const std::size_t cell_count = std::size_t{box->block_count} * grid::kCellPlacesPerBlock;
  std::vector<double> values(cell_count, kSentinel);
  for (std::uint32_t index = 0; index < record.equation_count; ++index) {
    values[record.cell_equations[index].cell_index.value] = 1.0 / (3.0 + static_cast<double>(index % 11));
  }
  auto cpu = BuildHeldCellValues<double>(box->test_grid.grid, 0.0);
  ASSERT_TRUE(cpu.has_value());
  CopyToCells(values, cpu->values);
  ASSERT_TRUE(ApplyZeroMeanToSealedBlobs(*built, cpu->values, *box->held.buffers).has_value());
  for (const grid::ReplayLaunch launch : BuildLaunches()) {
    const ReplayedMeans means =
        ComputeMeansOfSealedBlobsInReplay(record, built->blobs, values, ValueSource::kGivenValues, launch);
    ASSERT_FALSE(means.failure.has_value()) << ToLaunchName(launch);
    std::vector<double> replay = values;
    grid::ApplyEveryThreadOfLaunch(record.equation_count, launch, [&](std::size_t item) {
      ApplyMeanRemovalAt(
          record,
          built->blobs.data(),
          means.means.data(),
          static_cast<std::uint32_t>(item),
          replay.data()
      );
      return true;
    });
    EXPECT_EQ(ToWords(replay.data(), cell_count), ToWords(cpu->values.data(), cell_count)) << ToLaunchName(launch);
  }
}

// The face place of the first connection that joins two equation cells, or kNoIndex.
std::uint32_t FindFacePlaceOfInnerConnection(const EquationArrays& record) {
  for (std::uint32_t index = 0; index < record.connection_count; ++index) {
    const CellConnection& connection = record.connections[index];
    if (connection.equation_low != kNoEquation && connection.equation_high != kNoEquation) {
      return connection.face_piece_index.value;
    }
  }
  return grid::kNoIndex;
}

TEST(SolvePieces, AConnectionFailingInAGather_IsWrittenByOneEndInEveryThreadOrder) {
  // A velocity that is not finite at a connection between two equation cells fails the gather of both of its cells,
  // which both hold its key. Only the low end's thread writes the failure, so each key has one writer, whichever order
  // the threads run in.
  const std::optional<SceneEquations> built = BuildMixedEquations();
  ASSERT_TRUE(built.has_value());
  const EquationArrays& record = *built->equations.arrays;
  Patterns patterns = BuildPatterns(*built);
  const std::uint32_t bad_place = FindFacePlaceOfInnerConnection(record);
  ASSERT_NE(bad_place, grid::kNoIndex);
  patterns.velocity[bad_place] = std::numeric_limits<double>::quiet_NaN();
  const std::size_t cell_count = ComputeCellPlaceCount(built->scene->test_grid.grid);
  for (const grid::ReplayLaunch launch : BuildLaunches()) {
    std::vector<double> replay(cell_count, 0.0);
    std::size_t flow_writers = 0;
    const LaunchFailure flow_failure = ComputeFailureOfLaunch(
        record.equation_count,
        launch,
        [&](std::uint32_t item) {
          return ApplyFlowImbalanceAt(record, patterns.velocity.data(), item, replay.data());
        },
        &flow_writers
    );
    ASSERT_TRUE(flow_failure.has_value()) << ToLaunchName(launch);
    EXPECT_EQ(flow_failure->face_piece_index.value, bad_place) << ToLaunchName(launch);
    EXPECT_EQ(flow_writers, 1U) << ToLaunchName(launch);
    std::size_t error_writers = 0;
    const LaunchFailure error_failure = ComputeFailureOfLaunch(
        record.equation_count,
        launch,
        [&](std::uint32_t item) {
          return ApplyVolumeErrorAt(
              record,
              patterns.pressure.data(),
              patterns.velocity.data(),
              GivenTerms::kIncluded,
              item,
              replay.data()
          );
        },
        &error_writers
    );
    ASSERT_TRUE(error_failure.has_value()) << ToLaunchName(launch);
    EXPECT_EQ(error_failure->face_piece_index.value, bad_place) << ToLaunchName(launch);
    EXPECT_EQ(error_writers, 1U) << ToLaunchName(launch);
  }
  // The same for a scale that is not finite, which fails the own weight of both cells.
  Patterns scaled = BuildPatterns(*built);
  scaled.scale[bad_place] = std::numeric_limits<double>::quiet_NaN();
  for (const grid::ReplayLaunch launch : BuildLaunches()) {
    std::vector<double> replay(cell_count, 0.0);
    std::size_t weight_writers = 0;
    const LaunchFailure weight_failure = ComputeFailureOfLaunch(
        record.equation_count,
        launch,
        [&](std::uint32_t item) {
          return ApplyOwnWeightAt(record, scaled.scale.data(), item, replay.data());
        },
        &weight_writers
    );
    ASSERT_TRUE(weight_failure.has_value()) << ToLaunchName(launch);
    EXPECT_EQ(weight_failure->face_piece_index.value, bad_place) << ToLaunchName(launch);
    EXPECT_EQ(weight_writers, 1U) << ToLaunchName(launch);
  }
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::pressure
