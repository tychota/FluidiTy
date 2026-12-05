// Functional test: the per-item steps of FindMaterialBoundaries, run as the GPU runs them, give what the CPU gives.
//
// The GPU half of FindMaterialBoundaries is one launch that decides every face place of the range (the choice, with
// the destination of its piece), the listing of the face places by destination that puts the crossed pieces first, each
// group in ascending face place (BuildGroupsByDestination, tested in base), and one launch over the crossed pieces that
// writes each entry at its position in that listing (pressure/material_boundary_steps.h). This test replays the two
// launches on the CPU, thread by thread, in launch order and in reverse, with the GPU's own number of threads and with
// fewer threads that each take several items, and lists the face places by destination as the grouping does (the items
// of destination 0 in ascending index, then the others). It compares the list of entries and the failure it finds with
// what FindMaterialBoundaries gives on the CPU for the same scene, for every scene of
// pressure/testing/material_boundary_scenes.h, for a range of some blocks, and for the cases that fail.
//
// After a failed launch the replay also runs the launch that reads the failure
// (FindMaterialBoundaryFailureIfKeyMatches) and takes the failure from the one thread that holds the smallest key. The
// replay builds its own call from the arrays of the scene, so a wrong set-up in FindMaterialBoundaries shows here only
// when the CPU half sets up the same call as the replay does; the indexing is the shared step that the CPU function
// also runs, so a GPU half that drops or wrongly indexes its own copy of a pointer does not show here; only the GPU
// test checks that.
//
// Which wrong GPU half each test rejects: a thread that writes a destination or an entry other than its own, or an
// item written twice, gives other words in one of the orders; a failure that is the first to finish instead of the
// smallest key gives another failure in the reverse order; a key that does not order by face place gives another
// failure; a write launch that matches the wrong key gives no failure, another one, or two writers. The listing by
// destination is this test's own (BuildListByDestination), so a wrong compaction in the GPU half, a list that is not in
// ascending face place or one that keeps the crossed pieces of one thread block, shows only in
// material_boundary_on_gpu.test.cc. The check that the scenes have crossed pieces in several thread blocks only guards
// the scenes, for that test, which shares them.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/base/run_on_call.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/testing/thread_replay.h"
#include "fluidity/pressure/material_boundary.h"
#include "fluidity/pressure/material_boundary_steps.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_status_record.h"
#include "fluidity/pressure/testing/material_boundary_scenes.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

// The threads of a replay: the GPU's own number (0), and 7, so that each thread takes several items.
constexpr std::size_t kSmallThreadCount = 7;

// A destination that no step writes: a replay that leaves an item unwritten shows it.
constexpr std::uint32_t kUnwrittenDestination = 7;

// What one call gave: the failure, or the list of entries.
struct BoundaryCallResult {
  std::optional<PressureFailure> failure;
  std::vector<MaterialBoundary> entries;
};

std::unique_ptr<BoundaryScene> BuildCpuScene(const BoundaryCase& boundary_case) {
  std::expected<std::unique_ptr<BoundaryScene>, PressureFailure> scene = BuildBoundaryScene(RunOn::kCpu, boundary_case);
  EXPECT_TRUE(scene.has_value()) << boundary_case.name;
  return scene.has_value() ? std::move(*scene) : nullptr;
}

// The outcome of FindMaterialBoundaries on `scene` over `blocks`.
BoundaryCallResult ApplyOnCpu(BoundaryScene& scene, const BoundaryCase& boundary_case, grid::CellBlockRange blocks) {
  MaterialBoundaryInputs inputs = scene.inputs(boundary_case.surface_tension);
  inputs.blocks = blocks;
  const std::expected<std::span<const MaterialBoundary>, PressureFailure> boundaries =
      FindMaterialBoundaries(inputs, *scene.held.buffers);
  BoundaryCallResult result;
  if (!boundaries.has_value()) {
    result.failure = boundaries.error();
    return result;
  }
  result.entries.resize(boundaries->size());
  for (std::size_t entry = 0; entry < boundaries->size(); ++entry) {
    result.entries[entry] = (*boundaries)[entry];
  }
  return result;
}

std::size_t ComputeFirstFacePlace(const MaterialBoundaryCall& call) {
  return std::size_t{call.blocks.first_block} * grid::kFacePlacesPerBlock;
}

std::size_t ComputeFaceItemCount(const MaterialBoundaryCall& call) {
  return std::size_t{call.blocks.block_count} * grid::kFacePlacesPerBlock;
}

// What the launch that reads a failure left in the state, and how many threads wrote to it.
struct FailureRead {
  PressureFailure failure_in_state{.error = PressureError::kInternalFault};
  std::size_t writer_count = 0;
};

// Reads the failure with the smallest key `first_key`, as the GPU half does: one launch over the face places of the
// range, in which the thread that holds the key writes its failure.
FailureRead ReadFailureInReplay(const MaterialBoundaryCall& call, grid::ReplayLaunch launch, std::uint64_t first_key) {
  FailureRead read;
  grid::ApplyEveryThreadOfLaunch(ComputeFaceItemCount(call), launch, [&](std::size_t item) {
    const PressureFailure failure = FindMaterialBoundaryFailureIfKeyMatches(
        call,
        static_cast<std::uint32_t>(ComputeFirstFacePlace(call) + item),
        first_key
    );
    if (failure.error != PressureError::kNone) {
      read.failure_in_state = failure;
      ++read.writer_count;
    }
    return true;
  });
  return read;
}

// The face places of the range listed by destination, as BuildGroupsByDestination lists them: the items of destination
// 0 in ascending index, then those of destination 1. Offsets from the first face place of the range.
std::vector<std::uint32_t>
BuildListByDestination(const std::vector<std::uint32_t>& destinations, std::size_t* crossed_count) {
  std::vector<std::uint32_t> order;
  for (const std::uint32_t wanted : {kCrossedPieceDestination, kOtherPieceDestination}) {
    for (std::size_t item = 0; item < destinations.size(); ++item) {
      if (destinations[item] == wanted) {
        order.push_back(static_cast<std::uint32_t>(item));
      }
    }
    if (wanted == kCrossedPieceDestination) {
      *crossed_count = order.size();
    }
  }
  return order;
}

// Runs the two launches over every thread of `launch`, as the GPU half does, then reads the outcome.
BoundaryCallResult ApplyInReplay(
    const BoundaryScene& scene,
    const BoundaryCase& boundary_case,
    grid::CellBlockRange blocks,
    grid::ReplayLaunch launch
) {
  MaterialBoundaryCall call = BuildBoundaryCall(scene, boundary_case.surface_tension);
  call.blocks = blocks;
  const std::size_t first_place = ComputeFirstFacePlace(call);
  const std::size_t item_count = ComputeFaceItemCount(call);
  std::vector<std::uint32_t> destinations(item_count, kUnwrittenDestination);
  std::uint64_t first_key = kNoFailureKey;
  grid::ApplyEveryThreadOfLaunch(item_count, launch, [&](std::size_t item) {
    first_key = std::min(
        first_key,
        ApplyCrossedPieceChoiceAt(call, static_cast<std::uint32_t>(first_place + item), &destinations[item])
    );
    return true;
  });
  BoundaryCallResult result;
  if (first_key != kNoFailureKey) {
    const FailureRead read = ReadFailureInReplay(call, launch, first_key);
    EXPECT_EQ(read.writer_count, 1U) << boundary_case.name;
    result.failure = read.failure_in_state;
    return result;
  }
  EXPECT_EQ(std::ranges::count(destinations, kUnwrittenDestination), 0) << boundary_case.name;
  std::size_t crossed_count = 0;
  const std::vector<std::uint32_t> order = BuildListByDestination(destinations, &crossed_count);
  result.entries.resize(crossed_count);
  grid::ApplyEveryThreadOfLaunch(crossed_count, launch, [&](std::size_t item) {
    const std::uint64_t failure_key =
        ApplyCrossedPieceEntryAt(call, static_cast<std::uint32_t>(first_place + order[item]), &result.entries[item]);
    EXPECT_EQ(failure_key, kNoFailureKey) << boundary_case.name;
    return true;
  });
  return result;
}

// Checks that the replay of `launch` equals `expected`: the failure by its field words, or the entries by theirs.
void CheckReplayEqualsCpu(
    const BoundaryScene& scene,
    const BoundaryCase& boundary_case,
    grid::CellBlockRange blocks,
    const BoundaryCallResult& expected,
    grid::ReplayLaunch launch
) {
  const BoundaryCallResult replayed = ApplyInReplay(scene, boundary_case, blocks, launch);
  const std::string where = boundary_case.name
      + (launch.order == grid::LaunchOrder::kForward ? ", forward" : ", reverse") + ", "
      + std::to_string(launch.thread_count) + " threads";
  ASSERT_EQ(replayed.failure.has_value(), expected.failure.has_value()) << where;
  if (replayed.failure.has_value() && expected.failure.has_value()) {
    EXPECT_EQ(ToFieldWords(*replayed.failure), ToFieldWords(*expected.failure)) << where;
    return;
  }
  ASSERT_EQ(replayed.entries.size(), expected.entries.size()) << where;
  EXPECT_TRUE(
      ToFieldWords(std::span<const MaterialBoundary>(replayed.entries))
      == ToFieldWords(std::span<const MaterialBoundary>(expected.entries))
  ) << where;
}

void CheckEveryThreadOrder(
    const BoundaryScene& scene,
    const BoundaryCase& boundary_case,
    grid::CellBlockRange blocks,
    const BoundaryCallResult& expected
) {
  for (const grid::LaunchOrder order : grid::kLaunchOrders) {
    for (const std::size_t thread_count : {std::size_t{0}, kSmallThreadCount}) {
      CheckReplayEqualsCpu(scene, boundary_case, blocks, expected, {.order = order, .thread_count = thread_count});
    }
  }
}

// The thread blocks of a launch over the face places of the grid that hold a crossed piece.
std::size_t
ComputeThreadBlockCountOfCrossedPieces(const BoundaryScene& scene, const std::vector<MaterialBoundary>& list) {
  const std::size_t face_count = std::size_t{scene.grid().counts().cell_blocks} * grid::kFacePlacesPerBlock;
  const std::size_t thread_block_size = ComputeLaunchSize(face_count).thread_block_size;
  std::set<std::size_t> thread_blocks;
  for (const MaterialBoundary& boundary : list) {
    thread_blocks.insert(boundary.face_piece_index.value / thread_block_size);
  }
  return thread_blocks.size();
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(MaterialBoundarySteps, InEveryThreadOrder_MatchTheCpu) {
  for (const BoundaryCase& boundary_case : BuildBoundaryCases()) {
    const std::unique_ptr<BoundaryScene> scene = BuildCpuScene(boundary_case);
    ASSERT_NE(scene, nullptr) << boundary_case.name;
    const BoundaryCallResult expected = ApplyOnCpu(*scene, boundary_case, scene->grid().all_blocks());
    ASSERT_FALSE(expected.failure.has_value()) << boundary_case.name;
    // A scene in which nothing is crossed would match any half that writes nothing.
    EXPECT_EQ(expected.entries.empty(), boundary_case.has_no_crossed_piece) << boundary_case.name;
    for (std::size_t entry = 1; entry < expected.entries.size(); ++entry) {
      EXPECT_LT(expected.entries[entry - 1].face_piece_index.value, expected.entries[entry].face_piece_index.value)
          << boundary_case.name;
    }
    if (boundary_case.has_crossed_pieces_in_several_thread_blocks) {
      EXPECT_GT(ComputeThreadBlockCountOfCrossedPieces(*scene, expected.entries), 1U) << boundary_case.name;
    }
    CheckEveryThreadOrder(*scene, boundary_case, scene->grid().all_blocks(), expected);
  }
}

// A range of some blocks: the face places of its blocks are the items, and a piece whose cell lies in a block outside
// the range fails with kBadInput when it is crossed and the call has a surface tension; the replay gives the CPU's
// outcome, list or failure.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(MaterialBoundarySteps, RangeOfSomeBlocks_InEveryThreadOrder_MatchTheCpu) {
  for (const BoundaryCase& boundary_case : BuildBoundaryCases()) {
    const std::unique_ptr<BoundaryScene> scene = BuildCpuScene(boundary_case);
    ASSERT_NE(scene, nullptr) << boundary_case.name;
    const std::uint32_t block_count = scene->grid().counts().cell_blocks;
    if (block_count < 3) {
      continue;  // The box of 4 x 4 x 4 cells is one cell block: it has no range of some blocks.
    }
    const grid::CellBlockRange blocks = {.first_block = 1, .block_count = block_count / 2};
    const BoundaryCallResult expected = ApplyOnCpu(*scene, boundary_case, blocks);
    CheckEveryThreadOrder(*scene, boundary_case, blocks, expected);
  }
}

// The cases that fail, with many failing items spread over the grid: the replay reports the CPU's failure, the first
// failing face place, whichever thread finishes last.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(MaterialBoundarySteps, FailingCases_ReportTheCpuFailureInEveryThreadOrder) {
  const std::vector<BoundaryCase> cases = BuildFailingBoundaryCases();
  ASSERT_FALSE(cases.empty());
  for (const BoundaryCase& boundary_case : cases) {
    const std::unique_ptr<BoundaryScene> scene = BuildCpuScene(boundary_case);
    ASSERT_NE(scene, nullptr) << boundary_case.name;
    const BoundaryCallResult expected = ApplyOnCpu(*scene, boundary_case, scene->grid().all_blocks());
    ASSERT_TRUE(expected.failure.has_value()) << boundary_case.name;
    EXPECT_EQ(expected.failure->error, PressureError::kNotFinite) << boundary_case.name;
    // Many pieces fail: the failure names the first of them, not any other.
    const MaterialBoundaryCall call = BuildBoundaryCall(*scene, boundary_case.surface_tension);
    std::size_t failing_count = 0;
    for (std::uint32_t place = 0; place < ComputeFaceItemCount(call); ++place) {
      std::uint32_t destination = 0;
      const std::uint64_t key = ApplyCrossedPieceChoiceAt(call, place, &destination);
      if (key != kNoFailureKey) {
        EXPECT_EQ(key, ComputeMaterialBoundaryFailureKey(place));
        EXPECT_EQ(destination, kOtherPieceDestination);
        EXPECT_GE(place, expected.failure->face_piece_index.value) << boundary_case.name;
        ++failing_count;
      }
    }
    EXPECT_GT(failing_count, 1U) << boundary_case.name;
    CheckEveryThreadOrder(*scene, boundary_case, scene->grid().all_blocks(), expected);
  }
}

// A key that no item holds is a state no input produces: the launch that reads the failure has no writer and the state
// keeps kInternalFault, in every thread order, for the first place past the last item.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(MaterialBoundarySteps, KeyNoItemHolds_GivesInternalFaultWithNoWriter) {
  const std::vector<BoundaryCase> cases = BuildBoundaryCases();
  const std::unique_ptr<BoundaryScene> scene = BuildCpuScene(cases.front());
  ASSERT_NE(scene, nullptr);
  const MaterialBoundaryCall call = BuildBoundaryCall(*scene, cases.front().surface_tension);
  const std::uint64_t key_past_the_last_item = ComputeMaterialBoundaryFailureKey(ComputeFaceItemCount(call));
  for (const grid::LaunchOrder order : grid::kLaunchOrders) {
    for (const std::size_t thread_count : {std::size_t{0}, kSmallThreadCount}) {
      const FailureRead read =
          ReadFailureInReplay(call, {.order = order, .thread_count = thread_count}, key_past_the_last_item);
      EXPECT_EQ(read.writer_count, 0U);
      EXPECT_EQ(read.failure_in_state.error, PressureError::kInternalFault);
    }
  }
}

// The entry step of a piece that is not crossed is a state no call produces: it offers kInternalFaultFailureKey and
// leaves the entry as it was.
TEST(MaterialBoundarySteps, EntryOfAPieceThatIsNotCrossed_OffersTheFaultKey) {
  const std::vector<BoundaryCase> cases = BuildBoundaryCases();
  const std::unique_ptr<BoundaryScene> scene = BuildCpuScene(cases.front());
  ASSERT_NE(scene, nullptr);
  const MaterialBoundaryCall call = BuildBoundaryCall(*scene, cases.front().surface_tension);
  std::uint32_t not_crossed_place = 0;
  while (not_crossed_place < ComputeFaceItemCount(call)) {
    std::uint32_t destination = kUnwrittenDestination;
    static_cast<void>(ApplyCrossedPieceChoiceAt(call, not_crossed_place, &destination));
    if (destination == kOtherPieceDestination) {
      break;
    }
    ++not_crossed_place;
  }
  ASSERT_LT(not_crossed_place, ComputeFaceItemCount(call));
  MaterialBoundary entry = {.face_piece_index = {.value = 123}, .low_share = 0.5};
  EXPECT_EQ(ApplyCrossedPieceEntryAt(call, not_crossed_place, &entry), kInternalFaultFailureKey);
  EXPECT_EQ(entry.face_piece_index.value, 123U);
  EXPECT_EQ(entry.low_share, 0.5);
}

}  // namespace
}  // namespace fluidity::pressure
