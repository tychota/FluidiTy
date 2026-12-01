#include "fluidity/transfer/failure_mapping.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>

#include "fluidity/base/axis.h"
#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/transfer/transfer_error.h"

namespace fluidity::transfer {
namespace {

struct ParticlesMapping {
  particles::ParticlesError source;
  TransferError expected;
};

struct GridMapping {
  grid::GridError source;
  TransferError expected;
};

struct BufferMapping {
  BufferError source;
  TransferError expected;
};

struct RunOnMapping {
  RunOnError source;
  TransferError expected;
};

// One hand-written table for each source type: every enumerator but kNone, with its row of design section 3.
constexpr std::array kParticlesTable = {
    ParticlesMapping{
        .source = particles::ParticlesError::kBadInput,
        .expected = TransferError::kBadInput,
    },
    ParticlesMapping{
        .source = particles::ParticlesError::kWrongFields,
        .expected = TransferError::kInternalFault,
    },
    ParticlesMapping{
        .source = particles::ParticlesError::kTooManyParticles,
        .expected = TransferError::kInternalFault,
    },
    ParticlesMapping{
        .source = particles::ParticlesError::kIdsExhausted,
        .expected = TransferError::kInternalFault,
    },
    ParticlesMapping{
        .source = particles::ParticlesError::kOutsideGrid,
        .expected = TransferError::kInternalFault,
    },
    ParticlesMapping{
        .source = particles::ParticlesError::kGroupingStale,
        .expected = TransferError::kParticlesNotGrouped,
    },
    ParticlesMapping{
        .source = particles::ParticlesError::kMovedTooFarSinceGrouped,
        .expected = TransferError::kParticlesNotGrouped,
    },
    ParticlesMapping{
        .source = particles::ParticlesError::kArrayPartlyWritten,
        .expected = TransferError::kInternalFault,
    },
    ParticlesMapping{
        .source = particles::ParticlesError::kTryInProgress,
        .expected = TransferError::kInternalFault,
    },
    ParticlesMapping{
        .source = particles::ParticlesError::kRunOnCallFailed,
        .expected = TransferError::kRunOnCallFailed,
    },
    ParticlesMapping{
        .source = particles::ParticlesError::kInternalFault,
        .expected = TransferError::kInternalFault,
    },
    ParticlesMapping{
        .source = particles::ParticlesError::kOutOfMemory,
        .expected = TransferError::kInternalFault,
    },
};

constexpr std::array kGridTable = {
    GridMapping{
        .source = grid::GridError::kBadInput,
        .expected = TransferError::kBadInput,
    },
    GridMapping{
        .source = grid::GridError::kCoordOutOfRange,
        .expected = TransferError::kInternalFault,
    },
    GridMapping{
        .source = grid::GridError::kCellsOverlap,
        .expected = TransferError::kInternalFault,
    },
    GridMapping{
        .source = grid::GridError::kSiblingCellMissing,
        .expected = TransferError::kInternalFault,
    },
    GridMapping{
        .source = grid::GridError::kSizeStepRuleBroken,
        .expected = TransferError::kInternalFault,
    },
    GridMapping{
        .source = grid::GridError::kTooManyCellBlocks,
        .expected = TransferError::kBadInput,
    },
    // A grid call that fails to run is a failed run, not a fault: this rejects sending it to kInternalFault.
    GridMapping{
        .source = grid::GridError::kRunOnCallFailed,
        .expected = TransferError::kRunOnCallFailed,
    },
    GridMapping{
        .source = grid::GridError::kWrongGridVersion,
        .expected = TransferError::kWrongGridVersion,
    },
    GridMapping{
        .source = grid::GridError::kPositionOutsideGrid,
        .expected = TransferError::kInternalFault,
    },
    GridMapping{
        .source = grid::GridError::kInternalFault,
        .expected = TransferError::kInternalFault,
    },
    GridMapping{
        .source = grid::GridError::kOutOfMemory,
        .expected = TransferError::kOutOfMemory,
    },
};

constexpr std::array kBufferTable = {
    BufferMapping{
        .source = BufferError::kOutOfMemory,
        .expected = TransferError::kOutOfMemory,
    },
    BufferMapping{
        .source = BufferError::kRunOnCallFailed,
        .expected = TransferError::kRunOnCallFailed,
    },
    // A size mismatch is a fault in transfer's builders: this rejects sending it to kBadInput.
    BufferMapping{
        .source = BufferError::kSizeMismatch,
        .expected = TransferError::kInternalFault,
    },
    // A run memory too small is a planning error that runs the run out of memory: this rejects kRunOnCallFailed.
    BufferMapping{
        .source = BufferError::kRunMemoryTooSmall,
        .expected = TransferError::kOutOfMemory,
    },
};

constexpr std::array kRunOnTable = {
    RunOnMapping{
        .source = RunOnError::kGpuNotBuilt,
        .expected = TransferError::kRunOnCallFailed,
    },
    RunOnMapping{
        .source = RunOnError::kNoGpuFound,
        .expected = TransferError::kRunOnCallFailed,
    },
    RunOnMapping{
        .source = RunOnError::kGpuCallFailed,
        .expected = TransferError::kRunOnCallFailed,
    },
    RunOnMapping{
        .source = RunOnError::kGpuMathDiffers,
        .expected = TransferError::kRunOnCallFailed,
    },
};

bool ComputeParticlesEntryMaps(const ParticlesMapping& entry) {
  const particles::ParticlesFailure source = {
      .error = entry.source,
      .material_index = 3,
      .particle_id = 42,
      .magnitude = 2.5,
  };
  const TransferFailure failure = ToTransferFailure(source);
  return failure.error == entry.expected && failure.particle_id == 42U && failure.magnitude == 2.5
      && failure.face.value == grid::kNoIndex && failure.axis == Axis::kX;
}

// The magnitude is kept for kOutOfMemory only; the cells are dropped.
bool ComputeGridEntryMaps(const GridMapping& entry) {
  const grid::GridFailure source = {.error = entry.source, .cell = {7}, .other_cell = {9}, .magnitude = 4096};
  const TransferFailure failure = ToTransferFailure(source);
  const double expected_magnitude = entry.expected == TransferError::kOutOfMemory ? 4096.0 : 0.0;
  return failure.error == entry.expected && failure.magnitude == expected_magnitude && failure.particle_id == 0U
      && failure.face.value == grid::kNoIndex;
}

bool ComputeBufferEntryMaps(const BufferMapping& entry) {
  const TransferFailure failure = ToTransferFailure(entry.source, 8192);
  const double expected_magnitude = entry.expected == TransferError::kOutOfMemory ? 8192.0 : 0.0;
  return failure.error == entry.expected && failure.magnitude == expected_magnitude;
}

bool ComputeRunOnEntryMaps(const RunOnMapping& entry) {
  const TransferFailure failure = ToTransferFailure(entry.source);
  return failure.error == entry.expected && failure.magnitude == 0.0;
}

// A table has one entry for each enumerator after kNone, and kNone is 0, so the size is the last enumerator's value.
// An enumerator inserted before the named last one makes these fail until its entry is written. One appended after
// it does not: whoever appends one also renames the last enumerator here.
static_assert(kParticlesTable.size() == static_cast<std::size_t>(particles::ParticlesError::kOutOfMemory));
static_assert(kGridTable.size() == static_cast<std::size_t>(grid::GridError::kOutOfMemory));
static_assert(kBufferTable.size() == static_cast<std::size_t>(BufferError::kRunMemoryTooSmall));
static_assert(kRunOnTable.size() == static_cast<std::size_t>(RunOnError::kGpuMathDiffers));

constexpr int kNoFailingEntry = -1;

// Returns the numeric source value of the first entry that does not map as expected, or kNoFailingEntry.
template <typename Table, typename EntryMaps>
int FindFirstFailingEntry(const Table& table, EntryMaps entry_maps) {
  const auto failing = std::ranges::find_if(table, [&](const auto& entry) {
    return !entry_maps(entry);
  });
  return failing == table.end() ? kNoFailingEntry : static_cast<int>(failing->source);
}

TEST(ToTransferFailure, EveryOtherModuleError_MapsAsSection3) {
  EXPECT_EQ(FindFirstFailingEntry(kParticlesTable, ComputeParticlesEntryMaps), kNoFailingEntry);
  EXPECT_EQ(FindFirstFailingEntry(kGridTable, ComputeGridEntryMaps), kNoFailingEntry);
  EXPECT_EQ(FindFirstFailingEntry(kBufferTable, ComputeBufferEntryMaps), kNoFailingEntry);
  EXPECT_EQ(FindFirstFailingEntry(kRunOnTable, ComputeRunOnEntryMaps), kNoFailingEntry);
}

TEST(ToTransferFailure, ValueOutsideEveryEnumerator_IsInternalFault) {
  EXPECT_EQ(
      ToTransferFailure(particles::ParticlesFailure{.error = static_cast<particles::ParticlesError>(200)}).error,
      TransferError::kInternalFault
  );
  EXPECT_EQ(
      ToTransferFailure(grid::GridFailure{.error = static_cast<grid::GridError>(200)}).error,
      TransferError::kInternalFault
  );
  EXPECT_EQ(ToTransferFailure(static_cast<BufferError>(200), 16).error, TransferError::kInternalFault);
  EXPECT_EQ(ToTransferFailure(static_cast<RunOnError>(200)).error, TransferError::kInternalFault);
}

#if defined(NDEBUG)
TEST(ToTransferFailure, NoneIsPassed_StopsInADebugBuild) {
  GTEST_SKIP() << "release build: assert compiles to nothing";
}

TEST(ToTransferFailure, NoneIsPassed_IsInternalFaultInAReleaseBuild) {
  EXPECT_EQ(ToTransferFailure(particles::ParticlesFailure{}).error, TransferError::kInternalFault);
  EXPECT_EQ(ToTransferFailure(grid::GridFailure{}).error, TransferError::kInternalFault);
  EXPECT_EQ(ToTransferFailure(BufferError::kNone, 0).error, TransferError::kInternalFault);
  EXPECT_EQ(ToTransferFailure(RunOnError::kNone).error, TransferError::kInternalFault);
}
#else
TEST(ToTransferFailure, ParticlesNoneIsPassed_StopsInADebugBuild) {
  EXPECT_DEATH(ToTransferFailure(particles::ParticlesFailure{}), "kNone");
}

TEST(ToTransferFailure, GridNoneIsPassed_StopsInADebugBuild) {
  EXPECT_DEATH(ToTransferFailure(grid::GridFailure{}), "kNone");
}

TEST(ToTransferFailure, BufferNoneIsPassed_StopsInADebugBuild) {
  EXPECT_DEATH(ToTransferFailure(BufferError::kNone, 0), "kNone");
}

TEST(ToTransferFailure, RunOnNoneIsPassed_StopsInADebugBuild) {
  EXPECT_DEATH(ToTransferFailure(RunOnError::kNone), "kNone");
}
#endif

}  // namespace
}  // namespace fluidity::transfer
