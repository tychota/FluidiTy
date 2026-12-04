#include "fluidity/pressure/pressure_error_message.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <set>
#include <string_view>
#include <type_traits>

#include "fluidity/grid/grid_ids.h"
#include "fluidity/pressure/pressure_error.h"

namespace fluidity::pressure {
namespace {

struct ErrorNameEntry {
  PressureError error;
  std::string_view name;
};

// The enumerator spelling without the k, in lower snake case, typed by hand: the test checks the table, not a formula.
constexpr std::array kErrorNames = {
    ErrorNameEntry{.error = PressureError::kNone, .name = "none"},
    ErrorNameEntry{.error = PressureError::kBadInput, .name = "bad_input"},
    ErrorNameEntry{.error = PressureError::kWrongGridVersion, .name = "wrong_grid_version"},
    ErrorNameEntry{.error = PressureError::kWrongStageOrder, .name = "wrong_stage_order"},
    ErrorNameEntry{.error = PressureError::kParticlesNotGrouped, .name = "particles_not_grouped"},
    ErrorNameEntry{.error = PressureError::kSurfaceDirectionUnclear, .name = "surface_direction_unclear"},
    ErrorNameEntry{.error = PressureError::kCellSplitBySolid, .name = "cell_split_by_solid"},
    ErrorNameEntry{
        .error = PressureError::kStepTooLongForSurfaceTension,
        .name = "step_too_long_for_surface_tension",
    },
    ErrorNameEntry{.error = PressureError::kStepTooLongForAirPocket, .name = "step_too_long_for_air_pocket"},
    ErrorNameEntry{.error = PressureError::kAirPocketFateUnknown, .name = "air_pocket_fate_unknown"},
    ErrorNameEntry{.error = PressureError::kPressureLawOutOfRange, .name = "pressure_law_out_of_range"},
    ErrorNameEntry{
        .error = PressureError::kSealedBlobVolumeMismatch,
        .name = "sealed_blob_volume_mismatch",
    },
    ErrorNameEntry{.error = PressureError::kEquationsNotPositive, .name = "equations_not_positive"},
    ErrorNameEntry{.error = PressureError::kNotConverged, .name = "not_converged"},
    ErrorNameEntry{.error = PressureError::kNotFinite, .name = "not_finite"},
    ErrorNameEntry{.error = PressureError::kCancelled, .name = "cancelled"},
    ErrorNameEntry{.error = PressureError::kRunOnCallFailed, .name = "run_on_call_failed"},
    ErrorNameEntry{.error = PressureError::kInternalFault, .name = "internal_fault"},
    ErrorNameEntry{.error = PressureError::kOutOfMemory, .name = "out_of_memory"},
};

// The table holds one entry for each value up to kOutOfMemory, the last value.
static_assert(static_cast<std::size_t>(PressureError::kOutOfMemory) + 1 == kErrorNames.size());
static_assert(kErrorNames.size() == 19);
static_assert(static_cast<int>(PressureError::kInternalFault) == 17);
static_assert(static_cast<int>(PressureError::kOutOfMemory) == 18);

bool ComputeIsLowerSnakeCase(std::string_view name) {
  return std::ranges::all_of(name, [](char character) {
    return (character >= 'a' && character <= 'z') || character == '_';
  });
}

bool ComputeTableFollowsEnumeratorOrder() {
  std::uint8_t expected_value = 0;
  for (const ErrorNameEntry& entry : kErrorNames) {
    if (static_cast<std::uint8_t>(entry.error) != expected_value) {
      return false;
    }
    ++expected_value;
  }
  return true;
}

TEST(ToName, EveryError_IsItsEnumeratorInLowerSnakeCase) {
  EXPECT_TRUE(ComputeTableFollowsEnumeratorOrder());
  for (const ErrorNameEntry& entry : kErrorNames) {
    EXPECT_EQ(ToName(entry.error), entry.name);
    EXPECT_TRUE(ComputeIsLowerSnakeCase(entry.name)) << entry.name;
  }
}

TEST(ToName, ValueAfterTheLast_IsUnknown) {
  for (int number = static_cast<int>(PressureError::kOutOfMemory) + 1; number <= 255; ++number) {
    EXPECT_EQ(ToName(static_cast<PressureError>(number)), "unknown") << number;
  }
}

TEST(ToMessage, EveryError_IsDistinctAndNotEmpty) {
  std::set<std::string_view> messages;
  for (const ErrorNameEntry& entry : kErrorNames) {
    EXPECT_FALSE(ToMessage(entry.error).empty()) << entry.name;
    messages.insert(ToMessage(entry.error));
  }
  EXPECT_EQ(messages.size(), 19U);
  const std::string_view unknown_message = ToMessage(static_cast<PressureError>(255));
  EXPECT_FALSE(unknown_message.empty());
  EXPECT_FALSE(messages.contains(unknown_message));
}

TEST(ToMessage, InternalFault_AsksForTheScene) {
  const std::string_view message = ToMessage(PressureError::kInternalFault);
  EXPECT_TRUE(message.contains("fault in FluidiTy"));
  EXPECT_TRUE(message.contains("report it and send the scene"));
}

TEST(PressureFailure, Layout_IsThirtyTwoBytesInDeclaredOrder) {
  EXPECT_EQ(sizeof(PressureFailure), 32U);
  EXPECT_EQ(offsetof(PressureFailure, error), 0U);
  EXPECT_EQ(offsetof(PressureFailure, cell_index), 4U);
  EXPECT_EQ(offsetof(PressureFailure, face_piece_index), 8U);
  EXPECT_EQ(offsetof(PressureFailure, magnitude), 16U);
  EXPECT_EQ(offsetof(PressureFailure, limit), 24U);
  EXPECT_TRUE(std::is_trivially_copyable_v<PressureFailure>);
}

TEST(PressureFailure, Default_HasNoIndexes) {
  const PressureFailure failure;
  EXPECT_EQ(failure.error, PressureError::kNone);
  EXPECT_EQ(failure.cell_index.value, grid::kNoIndex);
  EXPECT_EQ(failure.face_piece_index.value, grid::kNoIndex);
  EXPECT_EQ(failure.magnitude, 0.0);
  EXPECT_EQ(failure.limit, 0.0);
}

}  // namespace
}  // namespace fluidity::pressure
