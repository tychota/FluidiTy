#include "fluidity/pressure/failure_mapping.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/pressure/pressure_error.h"

namespace fluidity::pressure {
namespace {

struct ParticlesMapping {
  particles::ParticlesError source;
  PressureError expected;
};

struct GridMapping {
  grid::GridError source;
  PressureError expected;
};

struct BufferMapping {
  BufferError source;
  PressureError expected;
};

struct RunOnMapping {
  RunOnError source;
  PressureError expected;
};

// One hand-written table for each source type: every enumerator but kNone, with the mapping of design section 3.
constexpr std::array kParticlesTable = {
    ParticlesMapping{.source = particles::ParticlesError::kBadInput, .expected = PressureError::kBadInput},
    ParticlesMapping{.source = particles::ParticlesError::kWrongFields, .expected = PressureError::kInternalFault},
    ParticlesMapping{
        .source = particles::ParticlesError::kTooManyParticles,
        .expected = PressureError::kInternalFault,
    },
    ParticlesMapping{.source = particles::ParticlesError::kIdsExhausted, .expected = PressureError::kInternalFault},
    ParticlesMapping{.source = particles::ParticlesError::kOutsideGrid, .expected = PressureError::kInternalFault},
    // Both ways of being not grouped become kParticlesNotGrouped.
    ParticlesMapping{
        .source = particles::ParticlesError::kGroupingStale,
        .expected = PressureError::kParticlesNotGrouped,
    },
    ParticlesMapping{
        .source = particles::ParticlesError::kMovedTooFarSinceGrouped,
        .expected = PressureError::kParticlesNotGrouped,
    },
    ParticlesMapping{
        .source = particles::ParticlesError::kArrayPartlyWritten,
        .expected = PressureError::kInternalFault,
    },
    ParticlesMapping{.source = particles::ParticlesError::kTryInProgress, .expected = PressureError::kInternalFault},
    ParticlesMapping{
        .source = particles::ParticlesError::kRunOnCallFailed,
        .expected = PressureError::kRunOnCallFailed,
    },
    ParticlesMapping{.source = particles::ParticlesError::kInternalFault, .expected = PressureError::kInternalFault},
    ParticlesMapping{.source = particles::ParticlesError::kOutOfMemory, .expected = PressureError::kInternalFault},
};

constexpr std::array kGridTable = {
    GridMapping{.source = grid::GridError::kBadInput, .expected = PressureError::kBadInput},
    GridMapping{.source = grid::GridError::kCoordOutOfRange, .expected = PressureError::kInternalFault},
    GridMapping{.source = grid::GridError::kCellsOverlap, .expected = PressureError::kInternalFault},
    GridMapping{.source = grid::GridError::kSiblingCellMissing, .expected = PressureError::kInternalFault},
    GridMapping{.source = grid::GridError::kSizeStepRuleBroken, .expected = PressureError::kInternalFault},
    GridMapping{.source = grid::GridError::kTooManyCellBlocks, .expected = PressureError::kBadInput},
    // A grid call that fails to run is a failed run, not a fault: this rejects sending it to kInternalFault.
    GridMapping{.source = grid::GridError::kRunOnCallFailed, .expected = PressureError::kRunOnCallFailed},
    // CheckGridVersion fails with this value, so a stale grid version stays kWrongGridVersion.
    GridMapping{.source = grid::GridError::kWrongGridVersion, .expected = PressureError::kWrongGridVersion},
    GridMapping{.source = grid::GridError::kPositionOutsideGrid, .expected = PressureError::kInternalFault},
    GridMapping{.source = grid::GridError::kInternalFault, .expected = PressureError::kInternalFault},
    GridMapping{.source = grid::GridError::kOutOfMemory, .expected = PressureError::kOutOfMemory},
};

constexpr std::array kBufferTable = {
    BufferMapping{.source = BufferError::kOutOfMemory, .expected = PressureError::kOutOfMemory},
    BufferMapping{.source = BufferError::kRunOnCallFailed, .expected = PressureError::kRunOnCallFailed},
    // Pressure's builders size every buffer from BufferSizes: this rejects sending a size mismatch to kBadInput.
    BufferMapping{.source = BufferError::kSizeMismatch, .expected = PressureError::kInternalFault},
    BufferMapping{.source = BufferError::kRunMemoryTooSmall, .expected = PressureError::kOutOfMemory},
};

constexpr std::array kRunOnTable = {
    RunOnMapping{.source = RunOnError::kGpuNotBuilt, .expected = PressureError::kRunOnCallFailed},
    RunOnMapping{.source = RunOnError::kNoGpuFound, .expected = PressureError::kRunOnCallFailed},
    RunOnMapping{.source = RunOnError::kGpuCallFailed, .expected = PressureError::kRunOnCallFailed},
    RunOnMapping{.source = RunOnError::kGpuMathDiffers, .expected = PressureError::kRunOnCallFailed},
};

// The magnitude is kept; the indexes and the limit stay at their defaults.
bool ComputeParticlesEntryMaps(const ParticlesMapping& entry) {
  const particles::ParticlesFailure source = {
      .error = entry.source,
      .material_index = 3,
      .particle_id = 42,
      .magnitude = 2.5,
  };
  const PressureFailure failure = ToPressureFailure(source);
  return failure.error == entry.expected && failure.magnitude == 2.5 && failure.limit == 0.0
      && failure.cell_index.value == grid::kNoIndex && failure.face_piece_index.value == grid::kNoIndex;
}

// The magnitude is kept for kOutOfMemory only; the cells are dropped.
bool ComputeGridEntryMaps(const GridMapping& entry) {
  const grid::GridFailure source = {.error = entry.source, .cell = {7}, .other_cell = {9}, .magnitude = 4096};
  const PressureFailure failure = ToPressureFailure(source);
  const double expected_magnitude = entry.expected == PressureError::kOutOfMemory ? 4096.0 : 0.0;
  return failure.error == entry.expected && failure.magnitude == expected_magnitude && failure.limit == 0.0
      && failure.cell_index.value == grid::kNoIndex && failure.face_piece_index.value == grid::kNoIndex;
}

bool ComputeBufferEntryMaps(const BufferMapping& entry) {
  const PressureFailure failure = ToPressureFailure(entry.source, 8192);
  const double expected_magnitude = entry.expected == PressureError::kOutOfMemory ? 8192.0 : 0.0;
  return failure.error == entry.expected && failure.magnitude == expected_magnitude;
}

bool ComputeRunOnEntryMaps(const RunOnMapping& entry) {
  const PressureFailure failure = ToPressureFailure(entry.source);
  return failure.error == entry.expected && failure.magnitude == 0.0;
}

// A table has one entry for each enumerator after kNone, and kNone is 0, so the size is the last enumerator's value.
// An enumerator inserted before the named last one makes these fail until its entry is written.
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

TEST(ToPressureFailure, EveryMappedValue_MapsAsSection3) {
  EXPECT_EQ(FindFirstFailingEntry(kParticlesTable, ComputeParticlesEntryMaps), kNoFailingEntry);
  EXPECT_EQ(FindFirstFailingEntry(kGridTable, ComputeGridEntryMaps), kNoFailingEntry);
  EXPECT_EQ(FindFirstFailingEntry(kBufferTable, ComputeBufferEntryMaps), kNoFailingEntry);
  EXPECT_EQ(FindFirstFailingEntry(kRunOnTable, ComputeRunOnEntryMaps), kNoFailingEntry);
}

TEST(ToPressureFailure, ValueOutsideEveryEnumerator_IsInternalFault) {
  EXPECT_EQ(
      ToPressureFailure(particles::ParticlesFailure{.error = static_cast<particles::ParticlesError>(200)}).error,
      PressureError::kInternalFault
  );
  EXPECT_EQ(
      ToPressureFailure(grid::GridFailure{.error = static_cast<grid::GridError>(200)}).error,
      PressureError::kInternalFault
  );
  EXPECT_EQ(ToPressureFailure(static_cast<BufferError>(200), 16).error, PressureError::kInternalFault);
  EXPECT_EQ(ToPressureFailure(static_cast<RunOnError>(200)).error, PressureError::kInternalFault);
}

#if defined(NDEBUG)
TEST(ToPressureFailure, NoneIsPassed_StopsInADebugBuild) {
  GTEST_SKIP() << "release build: assert compiles to nothing";
}

TEST(ToPressureFailure, NoneIsPassed_IsInternalFaultInAReleaseBuild) {
  EXPECT_EQ(ToPressureFailure(particles::ParticlesFailure{}).error, PressureError::kInternalFault);
  EXPECT_EQ(ToPressureFailure(grid::GridFailure{}).error, PressureError::kInternalFault);
  EXPECT_EQ(ToPressureFailure(BufferError::kNone, 0).error, PressureError::kInternalFault);
  EXPECT_EQ(ToPressureFailure(RunOnError::kNone).error, PressureError::kInternalFault);
}
#else
TEST(ToPressureFailure, ParticlesNoneIsPassed_StopsInADebugBuild) {
  EXPECT_DEATH(ToPressureFailure(particles::ParticlesFailure{}), "kNone");
}

TEST(ToPressureFailure, GridNoneIsPassed_StopsInADebugBuild) {
  EXPECT_DEATH(ToPressureFailure(grid::GridFailure{}), "kNone");
}

TEST(ToPressureFailure, BufferNoneIsPassed_StopsInADebugBuild) {
  EXPECT_DEATH(ToPressureFailure(BufferError::kNone, 0), "kNone");
}

TEST(ToPressureFailure, RunOnNoneIsPassed_StopsInADebugBuild) {
  EXPECT_DEATH(ToPressureFailure(RunOnError::kNone), "kNone");
}
#endif

}  // namespace
}  // namespace fluidity::pressure
