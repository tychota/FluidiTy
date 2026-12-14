#include "fluidity/pressure/solve_batches_steps.h"

#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace fluidity::pressure {
namespace {

// A whole array of 5 blocks of 64 values of 8 bytes, byte i = (i * 13) mod 251, so no two neighbour values are equal.
std::vector<std::uint8_t> BuildWholeBytes() {
  std::vector<std::uint8_t> bytes(std::size_t{5} * 64 * 8, 0);
  for (std::size_t index = 0; index < bytes.size(); ++index) {
    bytes[index] = static_cast<std::uint8_t>((index * 13) % 251);
  }
  return bytes;
}

// Piece map [1, 2, 4]: loaded value 130 is value 2 of loaded block 2, so it takes the 8 bytes of value 4 * 64 + 2 = 258
// of the whole array, which start at byte 2064.
TEST(CopyLoadedValueBytesAt, ValueOfThirdLoadedBlock_TakesTheValueOfWholeBlockFour) {
  const std::vector<std::uint8_t> whole_bytes = BuildWholeBytes();
  const std::array<std::uint32_t, 3> piece_map = {1, 2, 4};
  std::vector<std::uint8_t> loaded_bytes(std::size_t{3} * 64 * 8, 0xEE);
  CopyLoadedValueBytesAt(whole_bytes.data(), piece_map.data(), 64, 8, 130, loaded_bytes.data());
  for (std::size_t byte = 0; byte < 8; ++byte) {
    EXPECT_EQ(
        loaded_bytes[(std::size_t{130} * 8) + byte],
        static_cast<std::uint8_t>(((std::size_t{258} * 8) + byte) * 13 % 251)
    );
  }
}

// One value writes only its own bytes: the bytes before and after it keep their fill.
TEST(CopyLoadedValueBytesAt, OneValue_WritesOnlyItsOwnBytes) {
  const std::vector<std::uint8_t> whole_bytes = BuildWholeBytes();
  const std::array<std::uint32_t, 3> piece_map = {1, 2, 4};
  std::vector<std::uint8_t> loaded_bytes(std::size_t{3} * 64 * 8, 0xEE);
  CopyLoadedValueBytesAt(whole_bytes.data(), piece_map.data(), 64, 8, 130, loaded_bytes.data());
  std::size_t written = 0;
  for (std::size_t byte = 0; byte < loaded_bytes.size(); ++byte) {
    if (loaded_bytes[byte] != 0xEE) {
      EXPECT_GE(byte, 130U * 8);
      EXPECT_LT(byte, 131U * 8);
      ++written;
    }
  }
  // The 8 bytes of whole value 258 are (2064 + k) * 13 mod 251; none of them is 0xEE = 238.
  EXPECT_EQ(written, 8U);
}

// One value per block, map [3, 0]: loaded value 1 is the single value of whole block 0, byte 0 of the whole array.
TEST(CopyLoadedValueBytesAt, OneByteValuePerBlock_TakesTheWholeBlockTheMapNames) {
  const std::array<std::uint8_t, 4> whole_bytes = {10, 20, 30, 40};
  const std::array<std::uint32_t, 2> piece_map = {3, 0};
  std::array<std::uint8_t, 2> loaded_bytes = {0, 0};
  CopyLoadedValueBytesAt(whole_bytes.data(), piece_map.data(), 1, 1, 0, loaded_bytes.data());
  CopyLoadedValueBytesAt(whole_bytes.data(), piece_map.data(), 1, 1, 1, loaded_bytes.data());
  EXPECT_EQ(loaded_bytes[0], 40U);
  EXPECT_EQ(loaded_bytes[1], 10U);
}

// 1e16 + 1 rounds to 1e16 (the spacing of doubles at 1e16 is 2), then 1e16 - 1e16 is 0, then 0 + 1 is 1.
TEST(ComputeGroupPartialAt, LargeThenSmallThenOpposite_IsOne) {
  const std::array<double, 4> values = {1e16, 1.0, -1e16, 1.0};
  const std::array<std::uint32_t, 4> member_place = {0, 1, 2, 3};
  const std::array<std::uint32_t, 2> first_entry_of_partial = {0, 4};
  EXPECT_EQ(ComputeGroupPartialAt(values.data(), member_place.data(), first_entry_of_partial.data(), 0), 1.0);
}

// The same members in the order 0, 2, 1, 3: 1e16 - 1e16 is 0, then 1 and 1 add to 2. The list's order is the sum's
// order.
TEST(ComputeGroupPartialAt, MembersInAnotherOrder_GiveAnotherSum) {
  const std::array<double, 4> values = {1e16, 1.0, -1e16, 1.0};
  const std::array<std::uint32_t, 4> member_place = {0, 2, 1, 3};
  const std::array<std::uint32_t, 2> first_entry_of_partial = {0, 4};
  EXPECT_EQ(ComputeGroupPartialAt(values.data(), member_place.data(), first_entry_of_partial.data(), 0), 2.0);
}

// Entries {0, 2, 2, 5}: partial 0 adds members 0 and 1, partial 1 has none and is +0.0, partial 2 adds members 2 to 4.
TEST(ComputeGroupPartialAt, PartialsOfThreeGroups_AddTheirOwnMembers) {
  const std::array<double, 5> values = {0.5, 0.25, 4.0, 8.0, 16.0};
  const std::array<std::uint32_t, 5> member_place = {0, 1, 2, 3, 4};
  const std::array<std::uint32_t, 4> first_entry_of_partial = {0, 2, 2, 5};
  EXPECT_EQ(ComputeGroupPartialAt(values.data(), member_place.data(), first_entry_of_partial.data(), 0), 0.75);
  EXPECT_EQ(
      std::bit_cast<std::uint64_t>(
          ComputeGroupPartialAt(values.data(), member_place.data(), first_entry_of_partial.data(), 1)
      ),
      std::bit_cast<std::uint64_t>(0.0)
  );
  EXPECT_EQ(ComputeGroupPartialAt(values.data(), member_place.data(), first_entry_of_partial.data(), 2), 28.0);
}

}  // namespace
}  // namespace fluidity::pressure
