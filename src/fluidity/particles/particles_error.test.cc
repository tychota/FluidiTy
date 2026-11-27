#include "fluidity/particles/particles_error.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <set>
#include <string_view>
#include <type_traits>

#include "fluidity/base/buffer.h"
#include "fluidity/particles/particles_error_message.h"

namespace fluidity::particles {
namespace {

struct ErrorNameEntry {
  ParticlesError error;
  std::string_view name;
  std::string_view message_phrase;  // A phrase only this error's message contains: a swap of two messages fails.
};

// The enumerator spelling without the k, in snake case, typed by hand: the test checks the table, not a formula.
constexpr std::array kErrorNames = {
    ErrorNameEntry{.error = ParticlesError::kNone, .name = "none", .message_phrase = "no particles error"},
    ErrorNameEntry{.error = ParticlesError::kBadInput, .name = "bad_input", .message_phrase = "not finite"},
    ErrorNameEntry{
        .error = ParticlesError::kWrongFields,
        .name = "wrong_fields",
        .message_phrase = "not carried by this material",
    },
    ErrorNameEntry{
        .error = ParticlesError::kTooManyParticles,
        .name = "too_many_particles",
        .message_phrase = "more particles than its limit",
    },
    ErrorNameEntry{
        .error = ParticlesError::kIdsExhausted,
        .name = "ids_exhausted",
        .message_phrase = "ids have run out",
    },
    ErrorNameEntry{
        .error = ParticlesError::kOutsideGrid,
        .name = "outside_grid",
        .message_phrase = "in no active cell",
    },
    ErrorNameEntry{
        .error = ParticlesError::kGroupingStale,
        .name = "grouping_stale",
        .message_phrase = "since the particles were grouped",
    },
    ErrorNameEntry{
        .error = ParticlesError::kMovedTooFarSinceGrouped,
        .name = "moved_too_far_since_grouped",
        .message_phrase = "farther from its place when grouped",
    },
    ErrorNameEntry{
        .error = ParticlesError::kArrayPartlyWritten,
        .name = "array_partly_written",
        .message_phrase = "some cell blocks only",
    },
    ErrorNameEntry{
        .error = ParticlesError::kTryInProgress,
        .name = "try_in_progress",
        .message_phrase = "already alive",
    },
    ErrorNameEntry{
        .error = ParticlesError::kRunOnCallFailed,
        .name = "run_on_call_failed",
        .message_phrase = "cannot run here",
    },
    ErrorNameEntry{
        .error = ParticlesError::kInternalFault,
        .name = "internal_fault",
        .message_phrase = "fault in FluidiTy, not in the scene",
    },
    ErrorNameEntry{
        .error = ParticlesError::kOutOfMemory,
        .name = "out_of_memory",
        .message_phrase = "not enough memory",
    },
};

// The table holds one entry for each value up to kOutOfMemory, the last value.
static_assert(static_cast<std::size_t>(ParticlesError::kOutOfMemory) + 1 == kErrorNames.size());
static_assert(kErrorNames.size() == 13);

TEST(ParticlesError, OutOfMemory_IsTheLastValue) {
  EXPECT_EQ(static_cast<int>(ParticlesError::kOutOfMemory), 12);
  EXPECT_EQ(static_cast<int>(ParticlesError::kInternalFault), 11);
  // No byte after kOutOfMemory has a name.
  for (int number = static_cast<int>(ParticlesError::kOutOfMemory) + 1; number <= 255; ++number) {
    EXPECT_EQ(ToName(static_cast<ParticlesError>(number)), "unknown") << number;
  }
}

bool ComputeIsLowerSnakeCase(std::string_view name) {
  return std::ranges::all_of(name, [](char character) {
    return (character >= 'a' && character <= 'z') || character == '_';
  });
}

TEST(ToName, EveryError_LowerSnakeCase) {
  std::set<std::string_view> names;
  std::uint8_t expected_value = 0;
  for (const ErrorNameEntry& entry : kErrorNames) {
    // The table follows the enumerator order.
    EXPECT_EQ(static_cast<std::uint8_t>(entry.error), expected_value);
    EXPECT_EQ(ToName(entry.error), entry.name);
    EXPECT_TRUE(ComputeIsLowerSnakeCase(entry.name)) << entry.name;
    names.insert(ToName(entry.error));
    ++expected_value;
  }
  EXPECT_EQ(names.size(), kErrorNames.size());
}

bool ComputeHasItsOwnPhrase(const ErrorNameEntry& entry) {
  return ToMessage(entry.error).contains(entry.message_phrase);
}

TEST(ToMessage, EveryError_HasItsOwnText) {
  std::set<std::string_view> messages;
  for (const ErrorNameEntry& entry : kErrorNames) {
    EXPECT_FALSE(ToMessage(entry.error).empty()) << entry.name;
    EXPECT_TRUE(ComputeHasItsOwnPhrase(entry)) << entry.name;
    messages.insert(ToMessage(entry.error));
  }
  EXPECT_EQ(messages.size(), kErrorNames.size());
  const std::string_view unknown_message = ToMessage(static_cast<ParticlesError>(255));
  EXPECT_FALSE(unknown_message.empty());
  EXPECT_FALSE(messages.contains(unknown_message));
}

TEST(ToMessage, InternalFault_AsksForTheScene) {
  const std::string_view message = ToMessage(ParticlesError::kInternalFault);
  EXPECT_TRUE(message.contains("fault in FluidiTy"));
  EXPECT_TRUE(message.contains("report it and send the scene"));
}

struct MappingEntry {
  BufferError buffer_error;
  ParticlesError error;
  double magnitude;
};

bool ComputeMapsAsStated(const MappingEntry& entry, std::uint64_t bytes_asked) {
  const ParticlesFailure failure = ToParticlesFailure(entry.buffer_error, bytes_asked);
  return failure.error == entry.error && failure.magnitude == entry.magnitude && failure.material_index == 0
      && failure.particle_id == 0;
}

TEST(ToParticlesFailure, EachBufferError_MapsAsStated) {
  // The bytes asked are 4096 in every call.
  EXPECT_TRUE(ComputeMapsAsStated({BufferError::kOutOfMemory, ParticlesError::kOutOfMemory, 4096.0}, 4096));
  EXPECT_TRUE(ComputeMapsAsStated({BufferError::kRunMemoryTooSmall, ParticlesError::kOutOfMemory, 4096.0}, 4096));
  EXPECT_TRUE(ComputeMapsAsStated({BufferError::kRunOnCallFailed, ParticlesError::kRunOnCallFailed, 0.0}, 4096));
  EXPECT_TRUE(ComputeMapsAsStated({BufferError::kSizeMismatch, ParticlesError::kInternalFault, 0.0}, 4096));
  EXPECT_TRUE(ComputeMapsAsStated({BufferError::kNone, ParticlesError::kInternalFault, 0.0}, 4096));
  EXPECT_TRUE(ComputeMapsAsStated({static_cast<BufferError>(200), ParticlesError::kInternalFault, 0.0}, 4096));
}

TEST(ParticlesFailure, FieldOrder_IsErrorMaterialIdMagnitude) {
  EXPECT_EQ(offsetof(ParticlesFailure, error), 0U);
  EXPECT_EQ(offsetof(ParticlesFailure, material_index), 4U);
  EXPECT_EQ(offsetof(ParticlesFailure, particle_id), 8U);
  EXPECT_EQ(offsetof(ParticlesFailure, magnitude), 16U);
  EXPECT_EQ(sizeof(ParticlesFailure), 24U);
  EXPECT_TRUE(std::is_trivially_copyable_v<ParticlesFailure>);
}

TEST(ParticlesFailure, Default_IsNoneWithNoParticle) {
  const ParticlesFailure failure;
  EXPECT_EQ(failure.error, ParticlesError::kNone);
  EXPECT_EQ(failure.particle_id, 0U);
  EXPECT_EQ(failure.magnitude, 0.0);
}

TEST(ExtraFields, Default_AsksForNothing) {
  const ExtraFields extra_fields;
  EXPECT_FALSE(extra_fields.has_springy_deformation);
  EXPECT_FALSE(extra_fields.has_permanent_volume_change);
  EXPECT_FALSE(extra_fields.has_plate_side);
  EXPECT_EQ(static_cast<int>(CountRule::kMayBeSplitAndMerged), 0);
}

}  // namespace
}  // namespace fluidity::particles
