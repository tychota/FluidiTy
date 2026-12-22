#include "fluidity/viscosity/pressure_failure_mapping.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>

#include "fluidity/grid/grid_ids.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/viscosity/viscosity_error.h"

namespace fluidity::viscosity {
namespace {

struct PressureMapping {
  pressure::PressureError source;
  ViscosityError expected;
};

// One hand-written entry for each PressureError after kNone, with the mapping of the table of the design.
constexpr std::array kPressureTable = {
    PressureMapping{.source = pressure::PressureError::kBadInput, .expected = ViscosityError::kBadInput},
    PressureMapping{
        .source = pressure::PressureError::kWrongGridVersion,
        .expected = ViscosityError::kWrongGridVersion,
    },
    PressureMapping{
        .source = pressure::PressureError::kWrongStageOrder,
        .expected = ViscosityError::kWrongStageOrder,
    },
    PressureMapping{
        .source = pressure::PressureError::kParticlesNotGrouped,
        .expected = ViscosityError::kInternalFault,
    },
    PressureMapping{
        .source = pressure::PressureError::kSurfaceDirectionUnclear,
        .expected = ViscosityError::kInternalFault,
    },
    PressureMapping{
        .source = pressure::PressureError::kCellSplitBySolid,
        .expected = ViscosityError::kInternalFault,
    },
    PressureMapping{
        .source = pressure::PressureError::kStepTooLongForSurfaceTension,
        .expected = ViscosityError::kInternalFault,
    },
    PressureMapping{
        .source = pressure::PressureError::kStepTooLongForAirPocket,
        .expected = ViscosityError::kInternalFault,
    },
    PressureMapping{
        .source = pressure::PressureError::kAirPocketFateUnknown,
        .expected = ViscosityError::kInternalFault,
    },
    PressureMapping{
        .source = pressure::PressureError::kPressureLawOutOfRange,
        .expected = ViscosityError::kInternalFault,
    },
    PressureMapping{
        .source = pressure::PressureError::kSealedBlobVolumeMismatch,
        .expected = ViscosityError::kInternalFault,
    },
    PressureMapping{
        .source = pressure::PressureError::kEquationsNotPositive,
        .expected = ViscosityError::kInternalFault,
    },
    // The outer loop stopped: this rejects mapping it to kInternalFault or to kVelocitySolveDidNotConverge.
    PressureMapping{
        .source = pressure::PressureError::kNotConverged,
        .expected = ViscosityError::kPressureSolveDidNotConverge,
    },
    PressureMapping{.source = pressure::PressureError::kNotFinite, .expected = ViscosityError::kNotFinite},
    PressureMapping{.source = pressure::PressureError::kCancelled, .expected = ViscosityError::kCancelled},
    PressureMapping{
        .source = pressure::PressureError::kRunOnCallFailed,
        .expected = ViscosityError::kRunOnCallFailed,
    },
    PressureMapping{.source = pressure::PressureError::kInternalFault, .expected = ViscosityError::kInternalFault},
    PressureMapping{.source = pressure::PressureError::kOutOfMemory, .expected = ViscosityError::kOutOfMemory},
};

// The table has one entry for each enumerator after kNone, and kNone is 0, so the size is the last enumerator's value.
// An enumerator inserted before the named last one makes this fail until its entry is written.
static_assert(kPressureTable.size() == static_cast<std::size_t>(pressure::PressureError::kOutOfMemory));

constexpr int kNoFailingEntry = -1;

// Whether the failure of `entry` maps to its expected error with the cell, the face piece, the magnitude and the limit
// carried over unchanged.
bool ComputeEntryMaps(const PressureMapping& entry) {
  const pressure::PressureFailure source = {
      .error = entry.source,
      .cell_index = {.value = 7},
      .face_piece_index = {.value = 9},
      .magnitude = 4096.5,
      .limit = 0.25,
  };
  const ViscosityFailure failure = ToViscosityFailure(source);
  return failure.error == entry.expected && failure.cell_index.value == 7 && failure.face_piece_index.value == 9
      && failure.magnitude == 4096.5 && failure.limit == 0.25;
}

// Returns the numeric source value of the first entry that does not map as expected, or kNoFailingEntry.
int FindFirstFailingEntry() {
  const auto* const failing = std::ranges::find_if(kPressureTable, [](const PressureMapping& entry) {
    return !ComputeEntryMaps(entry);
  });
  return failing == kPressureTable.end() ? kNoFailingEntry : static_cast<int>(failing->source);
}

TEST(ToViscosityFailure, EveryPressureValue_MapsAsTheTableAndCarriesIndexesMagnitudeAndLimit) {
  EXPECT_EQ(FindFirstFailingEntry(), kNoFailingEntry);
}

TEST(ToViscosityFailure, PressureFailureWithoutIndexes_KeepsNoIndex) {
  const ViscosityFailure failure =
      ToViscosityFailure(pressure::PressureFailure{.error = pressure::PressureError::kBadInput});
  EXPECT_EQ(failure.cell_index.value, grid::kNoIndex);
  EXPECT_EQ(failure.face_piece_index.value, grid::kNoIndex);
  EXPECT_EQ(failure.magnitude, 0.0);
  EXPECT_EQ(failure.limit, 0.0);
}

TEST(ToViscosityFailure, PressureValueOutsideEveryEnumerator_IsInternalFault) {
  EXPECT_EQ(
      ToViscosityFailure(pressure::PressureFailure{.error = static_cast<pressure::PressureError>(200)}).error,
      ViscosityError::kInternalFault
  );
}

#if defined(NDEBUG)
TEST(ToViscosityFailure, PressureNoneIsPassed_StopsInADebugBuild) {
  GTEST_SKIP() << "release build: assert compiles to nothing";
}

TEST(ToViscosityFailure, PressureNoneIsPassed_IsInternalFaultInAReleaseBuild) {
  EXPECT_EQ(ToViscosityFailure(pressure::PressureFailure{}).error, ViscosityError::kInternalFault);
}
#else
TEST(ToViscosityFailure, PressureNoneIsPassed_StopsInADebugBuild) {
  EXPECT_DEATH(ToViscosityFailure(pressure::PressureFailure{}), "kNone");
}
#endif

}  // namespace
}  // namespace fluidity::viscosity
