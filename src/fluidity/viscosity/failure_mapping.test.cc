#include "fluidity/viscosity/failure_mapping.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/viscosity/viscosity_error.h"

namespace fluidity::viscosity {
namespace {

struct GridMapping {
  grid::GridError source;
  ViscosityError expected;
};

struct BufferMapping {
  BufferError source;
  ViscosityError expected;
};

struct RunOnMapping {
  RunOnError source;
  ViscosityError expected;
};

// One hand-written table for each source type: every enumerator but kNone, with the mapping the operator part uses.
constexpr std::array kGridTable = {
    GridMapping{.source = grid::GridError::kBadInput, .expected = ViscosityError::kBadInput},
    GridMapping{.source = grid::GridError::kCoordOutOfRange, .expected = ViscosityError::kInternalFault},
    GridMapping{.source = grid::GridError::kCellsOverlap, .expected = ViscosityError::kInternalFault},
    GridMapping{.source = grid::GridError::kSiblingCellMissing, .expected = ViscosityError::kInternalFault},
    GridMapping{.source = grid::GridError::kSizeStepRuleBroken, .expected = ViscosityError::kInternalFault},
    GridMapping{.source = grid::GridError::kTooManyCellBlocks, .expected = ViscosityError::kBadInput},
    // A grid call that fails to run is a failed run, not a fault: this rejects sending it to kInternalFault.
    GridMapping{.source = grid::GridError::kRunOnCallFailed, .expected = ViscosityError::kRunOnCallFailed},
    // CheckGridVersion fails with this value, so a stale grid version stays kWrongGridVersion.
    GridMapping{.source = grid::GridError::kWrongGridVersion, .expected = ViscosityError::kWrongGridVersion},
    GridMapping{.source = grid::GridError::kPositionOutsideGrid, .expected = ViscosityError::kInternalFault},
    GridMapping{.source = grid::GridError::kInternalFault, .expected = ViscosityError::kInternalFault},
    GridMapping{.source = grid::GridError::kOutOfMemory, .expected = ViscosityError::kOutOfMemory},
};

constexpr std::array kBufferTable = {
    BufferMapping{.source = BufferError::kOutOfMemory, .expected = ViscosityError::kOutOfMemory},
    BufferMapping{.source = BufferError::kRunOnCallFailed, .expected = ViscosityError::kRunOnCallFailed},
    // Viscosity's builders size every buffer themselves: this rejects sending a size mismatch to kBadInput.
    BufferMapping{.source = BufferError::kSizeMismatch, .expected = ViscosityError::kInternalFault},
    // A run memory too small is out of memory, not a buffer that is too small: this rejects kBuffersTooSmall.
    BufferMapping{.source = BufferError::kRunMemoryTooSmall, .expected = ViscosityError::kOutOfMemory},
};

constexpr std::array kRunOnTable = {
    RunOnMapping{.source = RunOnError::kGpuNotBuilt, .expected = ViscosityError::kRunOnCallFailed},
    RunOnMapping{.source = RunOnError::kNoGpuFound, .expected = ViscosityError::kRunOnCallFailed},
    RunOnMapping{.source = RunOnError::kGpuCallFailed, .expected = ViscosityError::kRunOnCallFailed},
    RunOnMapping{.source = RunOnError::kGpuMathDiffers, .expected = ViscosityError::kRunOnCallFailed},
};

// The magnitude is kept for kOutOfMemory only; the cells are dropped, the indexes and the limit stay at their defaults.
bool ComputeGridEntryMaps(const GridMapping& entry) {
  const grid::GridFailure source = {.error = entry.source, .cell = {7}, .other_cell = {9}, .magnitude = 4096};
  const ViscosityFailure failure = ToViscosityFailure(source);
  const double expected_magnitude = entry.expected == ViscosityError::kOutOfMemory ? 4096.0 : 0.0;
  return failure.error == entry.expected && failure.magnitude == expected_magnitude && failure.limit == 0.0
      && failure.cell_index.value == grid::kNoIndex && failure.face_piece_index.value == grid::kNoIndex;
}

bool ComputeBufferEntryMaps(const BufferMapping& entry) {
  const ViscosityFailure failure = ToViscosityFailure(entry.source, 8192);
  const double expected_magnitude = entry.expected == ViscosityError::kOutOfMemory ? 8192.0 : 0.0;
  return failure.error == entry.expected && failure.magnitude == expected_magnitude && failure.limit == 0.0
      && failure.cell_index.value == grid::kNoIndex && failure.face_piece_index.value == grid::kNoIndex;
}

bool ComputeRunOnEntryMaps(const RunOnMapping& entry) {
  const ViscosityFailure failure = ToViscosityFailure(entry.source);
  return failure.error == entry.expected && failure.magnitude == 0.0;
}

// A table has one entry for each enumerator after kNone, and kNone is 0, so the size is the last enumerator's value.
// An enumerator inserted before the named last one makes these fail until its entry is written.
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

TEST(ToViscosityFailure, EveryMappedValue_MapsAsTheTable) {
  EXPECT_EQ(FindFirstFailingEntry(kGridTable, ComputeGridEntryMaps), kNoFailingEntry);
  EXPECT_EQ(FindFirstFailingEntry(kBufferTable, ComputeBufferEntryMaps), kNoFailingEntry);
  EXPECT_EQ(FindFirstFailingEntry(kRunOnTable, ComputeRunOnEntryMaps), kNoFailingEntry);
}

TEST(ToViscosityFailure, ValueOutsideEveryEnumerator_IsInternalFault) {
  EXPECT_EQ(
      ToViscosityFailure(grid::GridFailure{.error = static_cast<grid::GridError>(200)}).error,
      ViscosityError::kInternalFault
  );
  EXPECT_EQ(ToViscosityFailure(static_cast<BufferError>(200), 16).error, ViscosityError::kInternalFault);
  EXPECT_EQ(ToViscosityFailure(static_cast<RunOnError>(200)).error, ViscosityError::kInternalFault);
}

#if defined(NDEBUG)
TEST(ToViscosityFailure, NoneIsPassed_StopsInADebugBuild) {
  GTEST_SKIP() << "release build: assert compiles to nothing";
}

TEST(ToViscosityFailure, NoneIsPassed_IsInternalFaultInAReleaseBuild) {
  EXPECT_EQ(ToViscosityFailure(grid::GridFailure{}).error, ViscosityError::kInternalFault);
  EXPECT_EQ(ToViscosityFailure(BufferError::kNone, 0).error, ViscosityError::kInternalFault);
  EXPECT_EQ(ToViscosityFailure(RunOnError::kNone).error, ViscosityError::kInternalFault);
}
#else
TEST(ToViscosityFailure, GridNoneIsPassed_StopsInADebugBuild) {
  EXPECT_DEATH(ToViscosityFailure(grid::GridFailure{}), "kNone");
}

TEST(ToViscosityFailure, BufferNoneIsPassed_StopsInADebugBuild) {
  EXPECT_DEATH(ToViscosityFailure(BufferError::kNone, 0), "kNone");
}

TEST(ToViscosityFailure, RunOnNoneIsPassed_StopsInADebugBuild) {
  EXPECT_DEATH(ToViscosityFailure(RunOnError::kNone), "kNone");
}
#endif

}  // namespace
}  // namespace fluidity::viscosity
