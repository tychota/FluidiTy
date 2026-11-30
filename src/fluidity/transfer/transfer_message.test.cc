#include "fluidity/transfer/transfer_message.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <set>
#include <string_view>
#include <type_traits>

#include "fluidity/base/axis.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/transfer/transfer_error.h"

namespace fluidity::transfer {
namespace {

struct ErrorNameEntry {
  TransferError error;
  std::string_view name;
  std::string_view message_phrase;  // A phrase only this error's message contains: a swap of two messages fails.
};

// The enumerator spelling without the k, in snake case, typed by hand: the test checks the table, not a formula.
constexpr std::array kErrorNames = {
    ErrorNameEntry{.error = TransferError::kNone, .name = "none", .message_phrase = "no transfer error"},
    ErrorNameEntry{.error = TransferError::kBadInput, .name = "bad_input", .message_phrase = "not finite"},
    ErrorNameEntry{
        .error = TransferError::kWrongGridVersion,
        .name = "wrong_grid_version",
        .message_phrase = "another grid version",
    },
    ErrorNameEntry{
        .error = TransferError::kParticlesNotGrouped,
        .name = "particles_not_grouped",
        .message_phrase = "not grouped for the grid",
    },
    ErrorNameEntry{
        .error = TransferError::kNoFaceOnSameSide,
        .name = "no_face_on_same_side",
        .message_phrase = "on the particle's side",
    },
    ErrorNameEntry{
        .error = TransferError::kTooManySidesAtFace,
        .name = "too_many_sides_at_face",
        .message_phrase = "more than two sides",
    },
    ErrorNameEntry{
        .error = TransferError::kFaceCannotBeFilled,
        .name = "face_cannot_be_filled",
        .message_phrase = "no source face",
    },
    ErrorNameEntry{
        .error = TransferError::kWrongStageOrder,
        .name = "wrong_stage_order",
        .message_phrase = "wrong time",
    },
    ErrorNameEntry{
        .error = TransferError::kWrongMaterialSet,
        .name = "wrong_material_set",
        .message_phrase = "another material set",
    },
    ErrorNameEntry{.error = TransferError::kNotFinite, .name = "not_finite", .message_phrase = "overflowed"},
    ErrorNameEntry{
        .error = TransferError::kRunOnCallFailed,
        .name = "run_on_call_failed",
        .message_phrase = "cannot run here",
    },
    ErrorNameEntry{
        .error = TransferError::kInternalFault,
        .name = "internal_fault",
        .message_phrase = "fault in FluidiTy, not in the scene",
    },
    ErrorNameEntry{
        .error = TransferError::kOutOfMemory,
        .name = "out_of_memory",
        .message_phrase = "not enough memory",
    },
};

// The table holds one entry for each value up to kOutOfMemory, the last value.
static_assert(static_cast<std::size_t>(TransferError::kOutOfMemory) + 1 == kErrorNames.size());
static_assert(kErrorNames.size() == 13);

bool ComputeIsLowerSnakeCase(std::string_view name) {
  return std::ranges::all_of(name, [](char character) {
    return (character >= 'a' && character <= 'z') || character == '_';
  });
}

bool ComputeHasNameAndMessage(const ErrorNameEntry& entry) {
  return ToName(entry.error) == entry.name && ComputeIsLowerSnakeCase(entry.name) && !ToMessage(entry.error).empty()
      && ToMessage(entry.error).contains(entry.message_phrase);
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

std::set<std::string_view> ToNames() {
  std::set<std::string_view> names;
  for (const ErrorNameEntry& entry : kErrorNames) {
    names.insert(ToName(entry.error));
  }
  return names;
}

std::set<std::string_view> ToMessages() {
  std::set<std::string_view> messages;
  for (const ErrorNameEntry& entry : kErrorNames) {
    messages.insert(ToMessage(entry.error));
  }
  return messages;
}

TEST(TransferError, EveryValue_HasNameAndMessage) {
  EXPECT_TRUE(ComputeTableFollowsEnumeratorOrder());
  EXPECT_TRUE(std::ranges::all_of(kErrorNames, ComputeHasNameAndMessage));
  EXPECT_EQ(ToNames().size(), 13U);
  const std::set<std::string_view> messages = ToMessages();
  EXPECT_EQ(messages.size(), 13U);
  EXPECT_FALSE(messages.contains(ToMessage(static_cast<TransferError>(255))));
  EXPECT_FALSE(ToMessage(static_cast<TransferError>(255)).empty());
}

TEST(TransferError, OutOfMemory_IsValueTwelveAndWrongMaterialSetHasItsCode) {
  EXPECT_EQ(static_cast<int>(TransferError::kOutOfMemory), 12);
  EXPECT_EQ(static_cast<int>(TransferError::kInternalFault), 11);
  EXPECT_EQ(ToName(TransferError::kWrongMaterialSet), "wrong_material_set");
  // No byte after kOutOfMemory has a name.
  for (int number = static_cast<int>(TransferError::kOutOfMemory) + 1; number <= 255; ++number) {
    EXPECT_EQ(ToName(static_cast<TransferError>(number)), "unknown") << number;
  }
}

TEST(ToMessage, InternalFault_AsksForTheScene) {
  const std::string_view message = ToMessage(TransferError::kInternalFault);
  EXPECT_TRUE(message.contains("fault in FluidiTy"));
  EXPECT_TRUE(message.contains("report it and send the scene"));
}

TEST(ToMessage, NoMessage_PromisesAnEnergyOrAFixedShare) {
  for (const ErrorNameEntry& entry : kErrorNames) {
    EXPECT_FALSE(ToMessage(entry.error).contains("energy")) << entry.name;
    EXPECT_FALSE(ToMessage(entry.error).contains("0.99")) << entry.name;
  }
}

TEST(TransferFailure, Layout_IsThirtyTwoBytesInDeclaredOrder) {
  EXPECT_EQ(sizeof(TransferFailure), 32U);
  EXPECT_EQ(offsetof(TransferFailure, error), 0U);
  EXPECT_EQ(offsetof(TransferFailure, particle_id), 8U);
  EXPECT_EQ(offsetof(TransferFailure, face), 16U);
  EXPECT_EQ(offsetof(TransferFailure, axis), 20U);
  EXPECT_EQ(offsetof(TransferFailure, magnitude), 24U);
  EXPECT_TRUE(std::is_trivially_copyable_v<TransferFailure>);
}

TEST(TransferFailure, Default_IsNoneWithNoParticleAndNoFace) {
  const TransferFailure failure;
  EXPECT_EQ(failure.error, TransferError::kNone);
  EXPECT_EQ(failure.particle_id, 0U);
  EXPECT_EQ(failure.face.value, grid::kNoIndex);
  EXPECT_EQ(failure.axis, Axis::kX);
  EXPECT_EQ(failure.magnitude, 0.0);
}

}  // namespace
}  // namespace fluidity::transfer
