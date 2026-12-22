#include "fluidity/viscosity/viscosity_error_message.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <set>
#include <string_view>
#include <type_traits>

#include "fluidity/grid/grid_ids.h"
#include "fluidity/viscosity/viscosity_error.h"

namespace fluidity::viscosity {
namespace {

struct ErrorNameEntry {
  ViscosityError error;
  std::string_view name;
};

// The enumerator spelling without the k, in lower snake case, typed by hand: the test checks the table, not a formula.
constexpr std::array kErrorNames = {
    ErrorNameEntry{.error = ViscosityError::kNone, .name = "none"},
    ErrorNameEntry{.error = ViscosityError::kBadInput, .name = "bad_input"},
    ErrorNameEntry{.error = ViscosityError::kWrongGridVersion, .name = "wrong_grid_version"},
    ErrorNameEntry{.error = ViscosityError::kWrongStageOrder, .name = "wrong_stage_order"},
    ErrorNameEntry{.error = ViscosityError::kTooFewNearbyFaces, .name = "too_few_nearby_faces"},
    ErrorNameEntry{.error = ViscosityError::kLiquidAtEdgeNotConnected, .name = "liquid_at_edge_not_connected"},
    ErrorNameEntry{.error = ViscosityError::kNoFacePairForShear, .name = "no_face_pair_for_shear"},
    ErrorNameEntry{.error = ViscosityError::kNotFinite, .name = "not_finite"},
    ErrorNameEntry{
        .error = ViscosityError::kVelocitySolveDidNotConverge,
        .name = "velocity_solve_did_not_converge",
    },
    ErrorNameEntry{
        .error = ViscosityError::kPressureSolveDidNotConverge,
        .name = "pressure_solve_did_not_converge",
    },
    ErrorNameEntry{.error = ViscosityError::kBuffersTooSmall, .name = "buffers_too_small"},
    ErrorNameEntry{.error = ViscosityError::kRunOnCallFailed, .name = "run_on_call_failed"},
    ErrorNameEntry{.error = ViscosityError::kCancelled, .name = "cancelled"},
    ErrorNameEntry{
        .error = ViscosityError::kSolidThroughCellsNotSupported,
        .name = "solid_through_cells_not_supported",
    },
    ErrorNameEntry{.error = ViscosityError::kInclinedSolidNotSupported, .name = "inclined_solid_not_supported"},
    ErrorNameEntry{.error = ViscosityError::kSizeChangeNotSupported, .name = "size_change_not_supported"},
    ErrorNameEntry{.error = ViscosityError::kThinSolidNotSupported, .name = "thin_solid_not_supported"},
    ErrorNameEntry{
        .error = ViscosityError::kSolveInBatchesNotSupported,
        .name = "solve_in_batches_not_supported",
    },
    ErrorNameEntry{.error = ViscosityError::kInternalFault, .name = "internal_fault"},
    ErrorNameEntry{.error = ViscosityError::kOutOfMemory, .name = "out_of_memory"},
};

// The table holds one entry for each value up to kOutOfMemory, the last value.
static_assert(static_cast<std::size_t>(ViscosityError::kOutOfMemory) + 1 == kErrorNames.size());
static_assert(kErrorNames.size() == 20);
static_assert(static_cast<int>(ViscosityError::kInternalFault) == 18);
static_assert(static_cast<int>(ViscosityError::kOutOfMemory) == 19);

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
  for (int number = static_cast<int>(ViscosityError::kOutOfMemory) + 1; number <= 255; ++number) {
    EXPECT_EQ(ToName(static_cast<ViscosityError>(number)), "unknown") << number;
  }
}

TEST(ToMessage, EveryError_IsDistinctAndNotEmpty) {
  std::set<std::string_view> messages;
  for (const ErrorNameEntry& entry : kErrorNames) {
    EXPECT_FALSE(ToMessage(entry.error).empty()) << entry.name;
    messages.insert(ToMessage(entry.error));
  }
  EXPECT_EQ(messages.size(), 20U);
  const std::string_view unknown_message = ToMessage(static_cast<ViscosityError>(255));
  EXPECT_FALSE(unknown_message.empty());
  EXPECT_FALSE(messages.contains(unknown_message));
}

TEST(ToMessage, InternalFault_AsksForTheScene) {
  const std::string_view message = ToMessage(ViscosityError::kInternalFault);
  EXPECT_TRUE(message.contains("fault in FluidiTy"));
  EXPECT_TRUE(message.contains("report it and send the scene"));
}

TEST(ViscosityFailure, Layout_IsThirtyTwoBytesInDeclaredOrder) {
  EXPECT_EQ(sizeof(ViscosityFailure), 32U);
  EXPECT_EQ(offsetof(ViscosityFailure, error), 0U);
  EXPECT_EQ(offsetof(ViscosityFailure, cell_index), 4U);
  EXPECT_EQ(offsetof(ViscosityFailure, face_piece_index), 8U);
  EXPECT_EQ(offsetof(ViscosityFailure, magnitude), 16U);
  EXPECT_EQ(offsetof(ViscosityFailure, limit), 24U);
  EXPECT_TRUE(std::is_trivially_copyable_v<ViscosityFailure>);
}

TEST(ViscosityFailure, Default_HasNoIndexes) {
  const ViscosityFailure failure;
  EXPECT_EQ(failure.error, ViscosityError::kNone);
  EXPECT_EQ(failure.cell_index.value, grid::kNoIndex);
  EXPECT_EQ(failure.face_piece_index.value, grid::kNoIndex);
  EXPECT_EQ(failure.magnitude, 0.0);
  EXPECT_EQ(failure.limit, 0.0);
}

}  // namespace
}  // namespace fluidity::viscosity
