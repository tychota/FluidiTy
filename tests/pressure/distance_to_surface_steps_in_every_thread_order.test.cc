// Functional test: the per-item steps of the distance to the liquid surface, run as the GPU runs them, give what the
// CPU gives.
//
// The GPU half of ComputeDistanceToSurface is a chain of thin loops over the shared steps
// (pressure/distance_to_surface_steps.h): the check of size levels, the corner places, the cell places, the choice of
// curvature cells, the grouping that puts them in cell order, and the curvature points. Each item reads and writes only
// its own entries, and the first failure is the smallest failure key. This test replays that chain on the CPU, thread
// by thread, in launch order and in reverse, with the GPU's own number of threads and with fewer threads that each take
// several items. It compares the distances and the failure it finds with what ComputeDistanceToSurface gives on the CPU
// for the same scene, for every scene of pressure/testing/distance_to_surface_scenes.h, for a range of some blocks, and
// with a bad size level or a particle that is not finite. A bit-for-bit comparison of every corner place, every cell
// place and every curvature record is the comparison of words.
//
// After a failed launch the replay also runs the launch that reads the failure (the Find...IfKeyMatches steps) and
// takes the failure from the one thread that holds the smallest key. The replay builds its own call, with the rule of
// the curvature cells and the mask of the read materials worked out from the case, so a wrong set-up in
// ComputeDistanceToSurface shows here; the indexing is the shared step that the CPU function also runs, so a GPU half
// that drops or wrongly indexes its own copy of a pointer does not show here; only the GPU test checks that.
//
// Which wrong GPU half each test rejects: a thread that writes an entry other than its own, or an item written twice,
// gives other words in one of the orders; a failure that is the first to finish instead of the smallest key gives
// another failure in the reverse order; a key that does not order by pass, place and detail gives another failure; a
// write launch that matches the wrong key gives no failure, another one, or two writers. A key that no item holds gives
// no writer, and the state keeps kInternalFault (the private form of that fault, which the GPU half also gives).

#include <gtest/gtest.h>

#include <algorithm>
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

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/stable_order.h"
#include "fluidity/base/testing/base_support.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/cell_corners.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/testing/thread_replay.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles_try.h"
#include "fluidity/pressure/distance_to_surface_steps.h"
#include "fluidity/pressure/liquid_surface.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_status_record.h"
#include "fluidity/pressure/surface_tension.h"
#include "fluidity/pressure/testing/distance_to_surface_scenes.h"
#include "fluidity/pressure/testing/one_piece_scenes.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

// The threads of a replay: the GPU's own number (0), and 7, so that each thread takes several items.
constexpr std::size_t kSmallThreadCount = 7;

// A size level that is not below grid::kMaxSizeLevels, and a larger one.
constexpr int kBadSizeLevel = 16;
constexpr int kWorseSizeLevel = 20;

// What one call gave: the failure, or the words of every corner place, every cell place and every curvature record.
struct DistanceCallResult {
  std::optional<PressureFailure> failure;
  std::vector<std::uint64_t> words;
  std::size_t record_count = 0;
};

// The words of a record: the cell place, then the bits of its centre distance and of its 18 distances.
void ApplyRecordToWords(const DistancesAtCurvaturePoints& record, std::vector<std::uint64_t>& words) {
  words.push_back(record.cell_index.value);
  words.push_back(ToBits(record.centre_distance));
  for (const double distance : record.distance) {
    words.push_back(ToBits(distance));
  }
}

// The words of the fields: the bits of every corner place, then of every cell place, then the words of each record.
std::vector<std::uint64_t> ToWords(const DistanceFieldsOnCpu& fields) {
  std::vector<std::uint64_t> words = ToBits(fields.at_corners);
  for (const std::uint64_t word : ToBits(fields.at_centers)) {
    words.push_back(word);
  }
  for (const DistancesAtCurvaturePoints& record : fields.around_surface_cells) {
    ApplyRecordToWords(record, words);
  }
  return words;
}

// The outcome of ComputeDistanceToSurface on `scene` over `blocks`.
DistanceCallResult ApplyOnCpu(DistanceScene& scene, grid::CellBlockRange blocks) {
  SurfaceDistanceInputs inputs = BuildDistanceInputs(scene);
  inputs.blocks = blocks;
  const std::expected<SurfaceDistances, PressureFailure> distances =
      ComputeDistanceToSurface(inputs, *scene.held.buffers);
  if (!distances.has_value()) {
    return {.failure = distances.error(), .words = {}, .record_count = 0};
  }
  const std::expected<DistanceFieldsOnCpu, PressureFailure> fields =
      ReadDistanceFields(*distances, *scene.held.buffers);
  EXPECT_TRUE(fields.has_value());
  if (!fields.has_value()) {
    return {};
  }
  return {
      .failure = std::nullopt,
      .words = ToWords(*fields),
      .record_count = fields->around_surface_cells.size(),
  };
}

// What the launch that reads a failure left in the state, and how many threads wrote to it.
struct FailureRead {
  PressureFailure failure_in_state;
  std::size_t writer_count = 0;
};

// The particles of each read material, as the size level check launches one thread for each.
std::size_t ComputeParticleCount(const ReplayCall& replay, std::size_t material) {
  return replay.is_read[material] != 0 ? replay.fields[material].particle_count : 0;
}

// Reads the failure of the size level check with the smallest key `first_key`, as the GPU half does: one launch for
// each material, in which the thread that holds the key writes its failure.
FailureRead ReadSizeLevelFailureInReplay(const ReplayCall& replay, grid::ReplayLaunch launch, std::uint64_t first_key) {
  FailureRead read = {.failure_in_state = {.error = PressureError::kInternalFault}, .writer_count = 0};
  for (std::size_t material = 0; material < replay.fields.size(); ++material) {
    grid::ApplyEveryThreadOfLaunch(ComputeParticleCount(replay, material), launch, [&](std::size_t particle) {
      const PressureFailure failure = FindParticleSizeLevelFailureIfKeyMatches(
          replay.fields.data(),
          static_cast<std::uint32_t>(material),
          particle,
          first_key
      );
      if (failure.error != PressureError::kNone) {
        read.failure_in_state = failure;
        ++read.writer_count;
      }
      return true;
    });
  }
  return read;
}

// The first cell place and the number of cell places of the range of the call.
std::size_t ComputeFirstCellPlace(const DistanceToSurfaceCall& call) {
  return std::size_t{call.blocks.first_block} * grid::kCellPlacesPerBlock;
}

std::size_t ComputeCellItemCount(const DistanceToSurfaceCall& call) {
  return std::size_t{call.blocks.block_count} * grid::kCellPlacesPerBlock;
}

std::size_t ComputeCornerItemCount(const DistanceToSurfaceCall& call) {
  return std::size_t{call.tables.block_count} * grid::kCornerPlacesPerBlock;
}

// The cell places of the whole grid, which the moments pass fills.
std::size_t ComputeMomentsItemCount(const DistanceToSurfaceCall& call) {
  return std::size_t{call.tables.block_count} * grid::kCellPlacesPerBlock;
}

// Reads the failure of the passes with the smallest key `first_key`, as the GPU half does: the one launch of the key's
// pass, in which the thread that holds the key writes its failure. A key of another pass runs no launch.
FailureRead
ReadDistanceFailureInReplay(const DistanceToSurfaceCall& call, grid::ReplayLaunch launch, std::uint64_t first_key) {
  FailureRead read = {.failure_in_state = {.error = PressureError::kInternalFault}, .writer_count = 0};
  const auto write_if_failed = [&](const PressureFailure& failure) {
    if (failure.error != PressureError::kNone) {
      read.failure_in_state = failure;
      ++read.writer_count;
    }
    return true;
  };
  const std::uint64_t pass = first_key >> 56U;
  if (pass == kPassCellMoments) {
    grid::ApplyEveryThreadOfLaunch(ComputeMomentsItemCount(call), launch, [&](std::size_t cell_place) {
      return write_if_failed(FindCellMomentsFailureIfKeyMatches(call, cell_place, first_key));
    });
  } else if (pass == kPassCorners) {
    grid::ApplyEveryThreadOfLaunch(ComputeCornerItemCount(call), launch, [&](std::size_t corner_place) {
      return write_if_failed(FindCornerFailureIfKeyMatches(call, corner_place, first_key));
    });
  } else if (pass == kPassCentres) {
    grid::ApplyEveryThreadOfLaunch(ComputeCellItemCount(call), launch, [&](std::size_t item) {
      return write_if_failed(FindCentreFailureIfKeyMatches(call, ComputeFirstCellPlace(call) + item, first_key));
    });
  } else if (pass == kPassCurvaturePoints) {
    grid::ApplyEveryThreadOfLaunch(ComputeCellItemCount(call), launch, [&](std::size_t item) {
      return write_if_failed(FindCurvatureFailureIfKeyMatches(call, ComputeFirstCellPlace(call) + item, first_key));
    });
  }
  return read;
}

// The check of size levels as the GPU runs it: the smallest key over the particles of the read materials, in material
// order, or kNoFailureKey.
std::uint64_t ComputeSizeLevelKeyInReplay(const ReplayCall& replay, grid::ReplayLaunch launch) {
  std::uint64_t first_key = kNoFailureKey;
  for (std::size_t material = 0; material < replay.fields.size(); ++material) {
    grid::ApplyEveryThreadOfLaunch(ComputeParticleCount(replay, material), launch, [&](std::size_t particle) {
      first_key = std::min(
          first_key,
          ApplyParticleSizeLevelCheckAt(replay.fields.data(), static_cast<std::uint32_t>(material), particle)
      );
      return true;
    });
  }
  return first_key;
}

// The curvature cells of the replay's call as the GPU half lists them: the choice writes a destination for each cell of
// the range, BuildGroupsByDestination lists the curvature cells first. Returns the key of the smallest failed choice
// and, in `record_count` and `cell_in_range_of_record`, the grouping.
struct ReplayGrouping {
  std::uint64_t first_key = kNoFailureKey;
  std::size_t record_count = 0;
  std::vector<std::uint32_t> cell_in_range_of_record;
};

ReplayGrouping
BuildCurvatureGroupingInReplay(DistanceScene& scene, const DistanceToSurfaceCall& call, grid::ReplayLaunch launch) {
  const std::size_t cell_count = ComputeCellItemCount(call);
  std::vector<std::uint32_t> destination(cell_count);
  ReplayGrouping grouping;
  grid::ApplyEveryThreadOfLaunch(cell_count, launch, [&](std::size_t item) {
    grouping.first_key = std::min(
        grouping.first_key,
        ApplyCurvatureChoiceAt(call, ComputeFirstCellPlace(call) + item, &destination[item])
    );
    return true;
  });
  const Buffer<std::uint32_t> destination_buffer = BuildBufferHolding(RunOn::kCpu, destination);
  Buffer<std::uint32_t> first_of_group = BuildBufferHolding(RunOn::kCpu, std::vector<std::uint32_t>(3));
  Buffer<std::uint32_t> item_order = BuildBufferHolding(RunOn::kCpu, std::vector<std::uint32_t>(cell_count));
  std::optional<OrderBuffers>& order_buffers = ToPressureArrays(*scene.held.buffers).order_buffers;
  EXPECT_TRUE(order_buffers.has_value());
  if (!order_buffers.has_value()) {
    return grouping;
  }
  const std::expected<void, BufferError> grouped = BuildGroupsByDestination(
      destination_buffer,
      cell_count,
      kCurvatureDestinationCount,
      first_of_group,
      item_order,
      *order_buffers
  );
  EXPECT_TRUE(grouped.has_value());
  if (!grouped.has_value()) {
    return grouping;
  }
  grouping.record_count = first_of_group.data()[1];
  grouping.cell_in_range_of_record.resize(grouping.record_count);
  for (std::size_t record = 0; record < grouping.record_count; ++record) {
    grouping.cell_in_range_of_record[record] = item_order.data()[record];
  }
  return grouping;
}

// The size level check of the replay: the failure it finds, read by the second launch, or nothing.
std::optional<DistanceCallResult> FindSizeLevelFailureInReplay(const ReplayCall& replay, grid::ReplayLaunch launch) {
  const std::uint64_t size_level_key = ComputeSizeLevelKeyInReplay(replay, launch);
  if (size_level_key == kNoFailureKey) {
    return std::nullopt;
  }
  const FailureRead read = ReadSizeLevelFailureInReplay(replay, launch, size_level_key);
  EXPECT_EQ(read.writer_count, 1U);
  return DistanceCallResult{.failure = read.failure_in_state, .words = {}, .record_count = 0};
}

// The moments pass of the replay: the failure it finds, read by the second launch, or nothing.
std::optional<DistanceCallResult> FindMomentsFailureInReplay(const ReplayCall& replay, grid::ReplayLaunch launch) {
  const DistanceToSurfaceCall& call = replay.call;
  std::uint64_t first_key = kNoFailureKey;
  grid::ApplyEveryThreadOfLaunch(ComputeMomentsItemCount(call), launch, [&](std::size_t cell_place) {
    first_key = std::min(first_key, ApplyCellMomentsPassAt(call, cell_place));
    return true;
  });
  if (first_key == kNoFailureKey) {
    return std::nullopt;
  }
  const FailureRead read = ReadDistanceFailureInReplay(call, launch, first_key);
  EXPECT_EQ(read.writer_count, 1U);
  return DistanceCallResult{.failure = read.failure_in_state, .words = {}, .record_count = 0};
}

// Passes 1 and 2 of the replay: the failure they find, read by the second launch, or nothing.
std::optional<DistanceCallResult>
FindCornerOrCentreFailureInReplay(const ReplayCall& replay, grid::ReplayLaunch launch) {
  const DistanceToSurfaceCall& call = replay.call;
  std::uint64_t first_key = kNoFailureKey;
  grid::ApplyEveryThreadOfLaunch(ComputeCornerItemCount(call), launch, [&](std::size_t corner_place) {
    first_key = std::min(first_key, ApplyCornerPassAt(call, corner_place));
    return true;
  });
  grid::ApplyEveryThreadOfLaunch(ComputeCellItemCount(call), launch, [&](std::size_t item) {
    first_key = std::min(first_key, ApplyCentrePassAt(call, ComputeFirstCellPlace(call) + item));
    return true;
  });
  if (first_key == kNoFailureKey) {
    return std::nullopt;
  }
  const FailureRead read = ReadDistanceFailureInReplay(call, launch, first_key);
  EXPECT_EQ(read.writer_count, 1U);
  return DistanceCallResult{.failure = read.failure_in_state, .words = {}, .record_count = 0};
}

// Pass 3 of the replay: the choice, the grouping and the points. Writes the records to replay.records and the count of
// curvature cells to *record_count; returns the failure the pass finds, read by the second launch, or nothing.
std::optional<DistanceCallResult> FindCurvatureFailureInReplay(
    DistanceScene& scene,
    ReplayCall& replay,
    grid::ReplayLaunch launch,
    std::size_t* record_count
) {
  const DistanceToSurfaceCall& call = replay.call;
  const ReplayGrouping grouping = BuildCurvatureGroupingInReplay(scene, call, launch);
  std::uint64_t first_key = grouping.first_key;
  *record_count = grouping.record_count;
  grid::ApplyEveryThreadOfLaunch(
      grouping.record_count * static_cast<std::size_t>(kCurvatureValueCount),
      launch,
      [&](std::size_t item) {
        first_key = std::min(
            first_key,
            ApplyCurvatureValueAt(call, grouping.cell_in_range_of_record.data(), replay.records.data(), item)
        );
        return true;
      }
  );
  if (first_key == kNoFailureKey) {
    return std::nullopt;
  }
  const FailureRead read = ReadDistanceFailureInReplay(call, launch, first_key);
  EXPECT_EQ(read.writer_count, 1U);
  return DistanceCallResult{.failure = read.failure_in_state, .words = {}, .record_count = 0};
}

// The fields the replay wrote, as the words of the fields of a successful call.
DistanceCallResult BuildFieldsOfReplay(const ReplayCall& replay, std::size_t record_count) {
  DistanceFieldsOnCpu fields;
  fields.at_corners = replay.corner_distance;
  fields.at_centers = replay.centre_distance;
  fields.around_surface_cells.resize(record_count);
  for (std::size_t record = 0; record < record_count; ++record) {
    fields.around_surface_cells[record] = replay.records[record];
  }
  return {.failure = std::nullopt, .words = ToWords(fields), .record_count = record_count};
}

// Runs the launches over every thread of `launch`, as the GPU half does, then reads the outcome.
DistanceCallResult ApplyInReplay(DistanceScene& scene, grid::CellBlockRange blocks, grid::ReplayLaunch launch) {
  std::expected<std::unique_ptr<ReplayCall>, PressureFailure> built = BuildReplayCall(scene);
  EXPECT_TRUE(built.has_value());
  if (!built.has_value()) {
    return {};
  }
  ReplayCall& replay = **built;
  replay.call.blocks = blocks;
  if (const std::optional<DistanceCallResult> failed = FindSizeLevelFailureInReplay(replay, launch); failed) {
    return *failed;
  }
  if (replay.call.curvature_rule != CurvatureRule::kNone) {
    if (const std::optional<DistanceCallResult> failed = FindMomentsFailureInReplay(replay, launch); failed) {
      return *failed;
    }
  }
  if (const std::optional<DistanceCallResult> failed = FindCornerOrCentreFailureInReplay(replay, launch); failed) {
    return *failed;
  }
  std::size_t record_count = 0;
  if (replay.call.curvature_rule != CurvatureRule::kNone) {
    if (const std::optional<DistanceCallResult> failed =
            FindCurvatureFailureInReplay(scene, replay, launch, &record_count);
        failed) {
      return *failed;
    }
  }
  return BuildFieldsOfReplay(replay, record_count);
}

// Checks that the replay of `launch` equals `expected`: the failure by its field words, or the words of the fields.
void CheckReplayEqualsCpu(
    const std::string& label,
    DistanceScene& scene,
    grid::CellBlockRange blocks,
    const DistanceCallResult& expected,
    grid::ReplayLaunch launch
) {
  const DistanceCallResult replayed = ApplyInReplay(scene, blocks, launch);
  const std::string where = label + (launch.order == grid::LaunchOrder::kForward ? ", forward" : ", reverse") + ", "
      + std::to_string(launch.thread_count) + " threads";
  ASSERT_EQ(replayed.failure.has_value(), expected.failure.has_value()) << where;
  if (replayed.failure.has_value() && expected.failure.has_value()) {
    EXPECT_EQ(ToFieldWords(*replayed.failure), ToFieldWords(*expected.failure)) << where;
    return;
  }
  EXPECT_EQ(replayed.record_count, expected.record_count) << where;
  EXPECT_TRUE(replayed.words == expected.words) << where;
}

void CheckEveryThreadOrder(
    const std::string& label,
    DistanceScene& replay_scene,
    grid::CellBlockRange blocks,
    const DistanceCallResult& expected
) {
  for (const grid::LaunchOrder order : grid::kLaunchOrders) {
    for (const std::size_t thread_count : {std::size_t{0}, kSmallThreadCount}) {
      CheckReplayEqualsCpu(label, replay_scene, blocks, expected, {.order = order, .thread_count = thread_count});
    }
  }
}

std::unique_ptr<DistanceScene> BuildCpuScene(const DistanceCase& distance_case) {
  std::expected<std::unique_ptr<DistanceScene>, PressureFailure> scene = BuildDistanceScene(RunOn::kCpu, distance_case);
  EXPECT_TRUE(scene.has_value()) << distance_case.name;
  return scene.has_value() ? std::move(*scene) : nullptr;
}

// The words of a successful outcome are not all one value: some distance is below 0 (inside the liquid) and, when the
// case has surface tension and a liquid, there is a curvature record. A replay that wrote nothing would equal an
// outcome of zeros.
bool CheckOutcomeIsNotEmpty(const DistanceCase& distance_case, const DistanceCallResult& outcome) {
  const bool has_liquid = distance_case.material_is_counted[0] != 0;
  const bool has_curvature_cells = distance_case.surface_tension_max > 0 && has_liquid;
  const bool is_curvature_found = !has_curvature_cells || outcome.record_count > 0;
  const bool has_nonzero_word = std::ranges::any_of(outcome.words, [](std::uint64_t word) {
    return word != 0;
  });
  return has_nonzero_word && is_curvature_found;
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(DistanceToSurfaceSteps, InEveryThreadOrder_MatchTheCpu) {
  for (const DistanceCase& distance_case : BuildDistanceCases()) {
    const std::unique_ptr<DistanceScene> cpu_scene = BuildCpuScene(distance_case);
    const std::unique_ptr<DistanceScene> replay_scene = BuildCpuScene(distance_case);
    ASSERT_NE(cpu_scene, nullptr) << distance_case.name;
    ASSERT_NE(replay_scene, nullptr) << distance_case.name;
    const DistanceCallResult expected = ApplyOnCpu(*cpu_scene, cpu_scene->grid->all_blocks());
    ASSERT_FALSE(expected.failure.has_value()) << distance_case.name;
    ASSERT_TRUE(CheckOutcomeIsNotEmpty(distance_case, expected)) << distance_case.name;
    CheckEveryThreadOrder(distance_case.name, *replay_scene, replay_scene->grid->all_blocks(), expected);
  }
}

// The jittered case holds points that the plain distance reads as air and the six-neighbour rule closes: the
// comparison of the replay and of the GPU with the CPU is then a comparison of closed points. The distances of the call
// are the plain ones except at those points, where they are below 0 and the plain one is not.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(DistanceToSurfaceSteps, JitteredCase_ClosesPointsOfTwoPasses) {
  const DistanceCase distance_case = BuildDistanceCases().back();
  ASSERT_EQ(distance_case.name, "BoxAllLiquidsWithTensionJittered");
  const std::unique_ptr<DistanceScene> scene = BuildCpuScene(distance_case);
  ASSERT_NE(scene, nullptr);
  std::expected<std::unique_ptr<ReplayCall>, PressureFailure> built = BuildReplayCall(*scene);
  ASSERT_TRUE(built.has_value());
  const DistanceToSurfaceCall& call = (*built)->call;
  const auto distances = ComputeDistanceToSurface(BuildDistanceInputs(*scene), *scene->held.buffers);
  ASSERT_TRUE(distances.has_value());
  const std::expected<DistanceFieldsOnCpu, PressureFailure> fields =
      ReadDistanceFields(*distances, *scene->held.buffers);
  ASSERT_TRUE(fields.has_value());

  std::size_t closed_centre_count = 0;
  for (std::uint64_t place = 0; place < ComputeCellItemCount(call); ++place) {
    const grid::CellPlaceIndex cell = {.value = static_cast<std::uint32_t>(place)};
    if (!grid::ComputeIsActiveCellPlace(call.tables, cell)) {
      continue;
    }
    const double cap = ComputeDistanceCap(call.tables, grid::ToCellBlockIndex(cell).value);
    const DistanceResult plain = ComputeDistanceAtPoint(call, grid::ComputeCellCenter(call.tables, cell), cap);
    ASSERT_EQ(plain.error, PressureError::kNone);
    const double kept = fields->at_centers[place];
    if (kept != plain.distance) {
      EXPECT_LT(kept, 0.0) << "cell place " << place;
      EXPECT_GE(plain.distance, 0.0) << "cell place " << place;
      ++closed_centre_count;
    }
  }
  std::size_t closed_corner_count = 0;
  for (std::uint64_t place = 0; place < ComputeCornerItemCount(call); ++place) {
    const Vec3 position = grid::ComputeCornerPosition(call.tables, {.value = static_cast<std::uint32_t>(place)});
    const double cap = ComputeDistanceCap(call.tables, FindStoringBlock(call.tables, place));
    const DistanceResult plain = ComputeDistanceAtPoint(call, position, cap);
    ASSERT_EQ(plain.error, PressureError::kNone);
    const double kept = fields->at_corners[place];
    if (kept != plain.distance) {
      EXPECT_LT(kept, 0.0) << "corner place " << place;
      EXPECT_GE(plain.distance, 0.0) << "corner place " << place;
      ++closed_corner_count;
    }
  }
  EXPECT_GT(closed_centre_count, 0U);
  EXPECT_GT(closed_corner_count, 0U);
}

// Holes beside the walls. A cell whose outward neighbour on some axis lies beyond a closed edge of the grid has no
// particles there, so that neighbour reads air although nothing is air: no particle can be in a wall. The rule
// of ComputeClosedDistanceAtPoint skips such a wall neighbour, so a hole in the layer of cells along a wall or the
// floor is closed, where the pressure is largest. The jittered box of 32 x 32 x 16 cells (0.2 widths,
// kParticleJitterSeed) in the walls of an open-top box (has_closed_box) records how many centres of that layer still
// read air, and that no centre away from the walls, the floor and the top does. The top layer holds the dents of the
// free surface and is not counted.
// Before the rule skipped walls: 4 of the 2,760 cells of the layer stayed open at this seed. The expected count was 1.7
// (2,760 cells x 6.0e-4); the model's five seeds gave 2, 0, 2, 2, 0.
constexpr std::size_t kOpenWallHoleCount = 0;
// The walls are read only by a call with curvature cells, which needs a surface tension above 0 (the solid distance is
// given to the passes with them).
constexpr double kWaterSurfaceTension = 0.0728;  // N/m.

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(DistanceToSurfaceSteps, JitteredBoxOf32By32By16_HolesBesideTheClosedWallsAndFloor_AreClosed) {
  constexpr std::int32_t kCellsAlongX = 32;
  constexpr std::int32_t kCellsAlongY = 32;
  constexpr std::int32_t kCellsAlongZ = 16;
  const DistanceCase distance_case = {
      .name = "BoxOf32By32By16Jittered",
      .grid_kind = DistanceGridKind::kBox,
      .box_cell_counts = {.x = kCellsAlongX, .y = kCellsAlongY, .z = kCellsAlongZ},
      .z_limit = 1.0,
      .material_is_counted = {1, 1},
      .material_index = kAllLiquidMaterials,
      .surface_tension_max = kWaterSurfaceTension,
      .drops = {},
      .particle_jitter = {.amplitude_in_cell_widths = kParticleJitterInCellWidths, .seed = kParticleJitterSeed},
      .has_closed_box = true,
  };
  const std::unique_ptr<DistanceScene> scene = BuildCpuScene(distance_case);
  ASSERT_NE(scene, nullptr);
  const auto distances = ComputeDistanceToSurface(BuildDistanceInputs(*scene), *scene->held.buffers);
  ASSERT_TRUE(distances.has_value());
  const std::expected<DistanceFieldsOnCpu, PressureFailure> fields =
      ReadDistanceFields(*distances, *scene->held.buffers);
  ASSERT_TRUE(fields.has_value());
  const grid::GridTables tables = scene->grid->tables(RunOn::kCpu);

  std::size_t active_cell_count = 0;
  std::size_t open_wall_hole_count = 0;
  std::size_t open_interior_hole_count = 0;
  const std::uint32_t place_count = tables.block_count * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  for (std::uint32_t place = 0; place < place_count; ++place) {
    const grid::CellPlaceIndex cell = {.value = place};
    if (!grid::ComputeIsActiveCellPlace(tables, cell)) {
      continue;
    }
    ++active_cell_count;
    const Vec3 centre = grid::ComputeCellCenter(tables, cell);
    const auto cell_x = static_cast<std::int32_t>(std::floor(centre.x / distance_case.box_cell_width));
    const auto cell_y = static_cast<std::int32_t>(std::floor(centre.y / distance_case.box_cell_width));
    const auto cell_z = static_cast<std::int32_t>(std::floor(centre.z / distance_case.box_cell_width));
    const bool is_top_layer = cell_z == kCellsAlongZ - 1;
    const bool is_beside_edge =
        cell_x == 0 || cell_x == kCellsAlongX - 1 || cell_y == 0 || cell_y == kCellsAlongY - 1 || cell_z == 0;
    const bool is_hole = fields->at_centers[place] >= 0.0;
    if (is_top_layer || !is_hole) {
      continue;
    }
    if (is_beside_edge) {
      ++open_wall_hole_count;
    } else {
      ++open_interior_hole_count;
    }
  }

  EXPECT_EQ(active_cell_count, static_cast<std::size_t>(kCellsAlongX * kCellsAlongY * kCellsAlongZ));
  EXPECT_EQ(open_interior_hole_count, 0U);
  EXPECT_EQ(open_wall_hole_count, kOpenWallHoleCount);
}

// A range of some blocks: the passes over cell places write only the range, and the choice reads the cells beside it.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(DistanceToSurfaceSteps, RangeOfSomeBlocks_InEveryThreadOrder_MatchTheCpu) {
  for (const DistanceCase& distance_case : BuildDistanceCases()) {
    const std::unique_ptr<DistanceScene> cpu_scene = BuildCpuScene(distance_case);
    const std::unique_ptr<DistanceScene> replay_scene = BuildCpuScene(distance_case);
    ASSERT_NE(cpu_scene, nullptr) << distance_case.name;
    ASSERT_NE(replay_scene, nullptr) << distance_case.name;
    const std::uint32_t block_count = cpu_scene->grid->counts().cell_blocks;
    ASSERT_GE(block_count, 3U) << distance_case.name;
    const grid::CellBlockRange blocks = {.first_block = 1, .block_count = block_count / 2};
    const DistanceCallResult expected = ApplyOnCpu(*cpu_scene, blocks);
    ASSERT_FALSE(expected.failure.has_value()) << distance_case.name;
    CheckEveryThreadOrder(distance_case.name + " range", *replay_scene, blocks, expected);
  }
}

// Sets the size level of particle `particle` of material 0 of `scene` to `size_level_value`, in the try's own memory,
// which the read form only promises not to change: the test makes an input a call cannot be given otherwise.
void ApplySizeLevelToParticle(DistanceScene& scene, std::size_t particle, int size_level_value) {
  const auto fields = particles::BuildFieldsToRead(scene.eighths->particles_try, 0, scene.grid->all_blocks());
  ASSERT_TRUE(fields.has_value());
  ASSERT_GT(fields->particle_count, particle);
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast): see above.
  auto* size_levels = const_cast<particles::ParticleSizeLevel*>(fields->size_level);
  size_levels[particle] = static_cast<particles::ParticleSizeLevel>(size_level_value);
}

// Sets the x coordinate of the position of particle `particle` of material 0 of `scene` to `x_coordinate`, as
// ApplySizeLevelToParticle does. The other two coordinates stay, so the grouping check, which a NaN move does not
// trip, still accepts the particle.
void ApplyXToParticle(DistanceScene& scene, std::size_t particle, double x_coordinate) {
  const auto fields = particles::BuildFieldsToRead(scene.eighths->particles_try, 0, scene.grid->all_blocks());
  ASSERT_TRUE(fields.has_value());
  ASSERT_GT(fields->particle_count, particle);
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast): see ApplySizeLevelToParticle.
  auto* positions = const_cast<Vec3*>(fields->position);
  positions[particle].x = x_coordinate;
}

std::size_t ComputeParticleCountOfMaterialZero(const DistanceScene& scene) {
  const auto fields = particles::BuildFieldsToRead(scene.eighths->particles_try, 0, scene.grid->all_blocks());
  EXPECT_TRUE(fields.has_value());
  return fields.has_value() ? fields->particle_count : 0;
}

// Two bad size levels: the call reports the first in particle order and its value, whichever thread finishes last, and
// before any pass, so the answer does not depend on the blocks the walk reads.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(DistanceToSurfaceSteps, TwoBadSizeLevels_ReportTheFirstParticleInEveryThreadOrder) {
  const std::vector<DistanceCase> cases = BuildDistanceCases();
  for (const DistanceCase& distance_case : {cases.front(), cases[3]}) {
    const std::unique_ptr<DistanceScene> cpu_scene = BuildCpuScene(distance_case);
    const std::unique_ptr<DistanceScene> replay_scene = BuildCpuScene(distance_case);
    ASSERT_NE(cpu_scene, nullptr) << distance_case.name;
    ASSERT_NE(replay_scene, nullptr) << distance_case.name;
    const std::size_t particle_count = ComputeParticleCountOfMaterialZero(*cpu_scene);
    ASSERT_GT(particle_count, 10U) << distance_case.name;
    for (DistanceScene* scene : {cpu_scene.get(), replay_scene.get()}) {
      ApplySizeLevelToParticle(*scene, particle_count / 3, kBadSizeLevel);
      ApplySizeLevelToParticle(*scene, (2 * particle_count) / 3, kWorseSizeLevel);
    }
    const DistanceCallResult expected = ApplyOnCpu(*cpu_scene, cpu_scene->grid->all_blocks());
    ASSERT_TRUE(expected.failure.has_value()) << distance_case.name;
    EXPECT_EQ(expected.failure->error, PressureError::kBadInput) << distance_case.name;
    EXPECT_EQ(expected.failure->magnitude, static_cast<double>(kBadSizeLevel)) << distance_case.name;
    CheckEveryThreadOrder(distance_case.name, *replay_scene, replay_scene->grid->all_blocks(), expected);
  }
}

// Two particles that are not finite (NaN, which the grouping check does not take for a move): the call reports the
// CPU's failure, the one of the lowest cell place of the moments pass that holds one of them when the case has
// curvature cells, else of the lowest corner place that reads one of them.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(DistanceToSurfaceSteps, TwoParticlesNotFinite_ReportTheCpuFailureInEveryThreadOrder) {
  const std::vector<DistanceCase> cases = BuildDistanceCases();
  for (const DistanceCase& distance_case : {cases.front(), cases[3], cases[5]}) {
    const std::unique_ptr<DistanceScene> cpu_scene = BuildCpuScene(distance_case);
    const std::unique_ptr<DistanceScene> replay_scene = BuildCpuScene(distance_case);
    ASSERT_NE(cpu_scene, nullptr) << distance_case.name;
    ASSERT_NE(replay_scene, nullptr) << distance_case.name;
    const std::size_t particle_count = ComputeParticleCountOfMaterialZero(*cpu_scene);
    ASSERT_GT(particle_count, 10U) << distance_case.name;
    const double not_a_number = std::numeric_limits<double>::quiet_NaN();
    for (DistanceScene* scene : {cpu_scene.get(), replay_scene.get()}) {
      ApplyXToParticle(*scene, particle_count / 3, not_a_number);
      ApplyXToParticle(*scene, (2 * particle_count) / 3, not_a_number);
    }
    const DistanceCallResult expected = ApplyOnCpu(*cpu_scene, cpu_scene->grid->all_blocks());
    ASSERT_TRUE(expected.failure.has_value()) << distance_case.name;
    EXPECT_EQ(expected.failure->error, PressureError::kNotFinite) << distance_case.name;
    CheckEveryThreadOrder(distance_case.name, *replay_scene, replay_scene->grid->all_blocks(), expected);
  }
}

// A key that no item holds is a state no input produces: the launch that reads the failure has no writer and the state
// keeps kInternalFault, in every thread order, for the keys of every pass and of the size level check.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(DistanceToSurfaceSteps, KeyNoItemHolds_GivesInternalFaultWithNoWriter) {
  const std::vector<DistanceCase> cases = BuildDistanceCases();
  const std::unique_ptr<DistanceScene> scene = BuildCpuScene(cases.front());
  ASSERT_NE(scene, nullptr);
  std::expected<std::unique_ptr<ReplayCall>, PressureFailure> built = BuildReplayCall(*scene);
  ASSERT_TRUE(built.has_value());
  const ReplayCall& replay = **built;
  const std::uint64_t corner_count = ComputeCornerItemCount(replay.call);
  const std::uint64_t cell_count = ComputeCellItemCount(replay.call);
  const std::vector<std::uint64_t> keys_past_the_last_item = {
      ComputeDistanceFailureKey(kPassCellMoments, ComputeMomentsItemCount(replay.call), 0),
      ComputeDistanceFailureKey(kPassCorners, corner_count, 0),
      ComputeDistanceFailureKey(kPassCentres, cell_count, 0),
      ComputeDistanceFailureKey(kPassCurvaturePoints, cell_count, 0),
  };
  for (const grid::LaunchOrder order : grid::kLaunchOrders) {
    for (const std::size_t thread_count : {std::size_t{0}, kSmallThreadCount}) {
      const grid::ReplayLaunch launch = {.order = order, .thread_count = thread_count};
      for (const std::uint64_t key : keys_past_the_last_item) {
        const FailureRead read = ReadDistanceFailureInReplay(replay.call, launch, key);
        EXPECT_EQ(read.writer_count, 0U);
        EXPECT_EQ(read.failure_in_state.error, PressureError::kInternalFault);
      }
      const FailureRead size_level_read =
          ReadSizeLevelFailureInReplay(replay, launch, ComputeParticleSizeLevelKey(0, 0xFFFFFFFFULL - 1));
      EXPECT_EQ(size_level_read.writer_count, 0U);
      EXPECT_EQ(size_level_read.failure_in_state.error, PressureError::kInternalFault);
      // No bad size level exists, so no thread matches the key kNoFailureKey either.
      const FailureRead none_read = ReadSizeLevelFailureInReplay(replay, launch, kNoFailureKey);
      EXPECT_EQ(none_read.writer_count, 0U);
    }
  }
}

}  // namespace
}  // namespace fluidity::pressure
