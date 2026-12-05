#include "fluidity/pressure/pressure_status_record.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>

namespace fluidity::pressure {
namespace {

constexpr std::uint64_t kTwoToThe56 = std::uint64_t{1} << 56U;

TEST(PressureStatusRecord, Size_Is16Bytes) {
  EXPECT_EQ(sizeof(PressureStatusRecord), 16U);
  EXPECT_EQ(offsetof(PressureStatusRecord, failure_key), 0U);
  EXPECT_EQ(offsetof(PressureStatusRecord, count), 8U);
  const PressureStatusRecord record;
  EXPECT_EQ(record.failure_key, kNoFailureKey);
  EXPECT_EQ(record.count, 0U);
}

TEST(ToPressureFailureKey, PlaceAboveTwoToThe24_KeepsItsOrder) {
  // Pass 3, cell place 2^24 + 5, one detail per place.
  const std::uint64_t cell_key = ToPressureFailureKey(3, (std::uint64_t{1} << 24U) + 5, 0, 1);
  EXPECT_EQ(cell_key, (3 * kTwoToThe56) + (std::uint64_t{1} << 24U) + 5);

  // Face place 2^30, detail 7 of 18: 18 * 2^30 + 7 needs 35 bits, more than a 32-bit place times details holds.
  const std::uint64_t face_key = ToPressureFailureKey(1, std::uint64_t{1} << 30U, 7, 18);
  EXPECT_EQ(face_key, kTwoToThe56 + (18 * (std::uint64_t{1} << 30U)) + 7);

  // A place above 32 bits keeps its low bits too.
  const std::uint64_t wide_key = ToPressureFailureKey(2, (std::uint64_t{1} << 40U) + 9, 0, 1);
  EXPECT_EQ(wide_key, (2 * kTwoToThe56) + (std::uint64_t{1} << 40U) + 9);

  // Order: the next detail, the next place and the next pass each give a larger key.
  EXPECT_LT(ToPressureFailureKey(1, 5, 3, 18), ToPressureFailureKey(1, 5, 4, 18));
  EXPECT_LT(ToPressureFailureKey(1, 5, 17, 18), ToPressureFailureKey(1, 6, 0, 18));
  EXPECT_LT(ToPressureFailureKey(1, (std::uint64_t{1} << 40U), 17, 18), ToPressureFailureKey(2, 0, 0, 18));
  // Places that differ only above bit 31 differ in their keys.
  EXPECT_NE(ToPressureFailureKey(1, 7, 0, 1), ToPressureFailureKey(1, 7 + (std::uint64_t{1} << 32U), 0, 1));
}

TEST(ToPressureFailureKey, ItemAtTwoToThe56_IsInternalFaultKey) {
  EXPECT_EQ(ToPressureFailureKey(1, kTwoToThe56, 0, 1), kInternalFaultFailureKey);
  EXPECT_EQ(ToPressureFailureKey(1, ~std::uint64_t{0}, 0, 1), kInternalFaultFailureKey);
  // The last item that fits is still a real key, the first one that does not fit is not.
  EXPECT_EQ(ToPressureFailureKey(1, kTwoToThe56 - 1, 0, 1), (2 * kTwoToThe56) - 1);
  // With 18 details, 18 * place + 17 is below 2^56 for the largest place (2^56 - 18) / 18, not for the next.
  const std::uint64_t largest_place = (kTwoToThe56 - 1 - 17) / 18;
  EXPECT_EQ(ToPressureFailureKey(1, largest_place, 17, 18), kTwoToThe56 + (18 * largest_place) + 17);
  EXPECT_EQ(ToPressureFailureKey(1, largest_place + 1, 17, 18), kInternalFaultFailureKey);
}

TEST(ToPressureFailureKey, DetailNotBelowDetailsPerPlace_IsInternalFaultKey) {
  EXPECT_EQ(ToPressureFailureKey(1, 4, 18, 18), kInternalFaultFailureKey);
  EXPECT_EQ(ToPressureFailureKey(1, 4, 19, 18), kInternalFaultFailureKey);
  EXPECT_EQ(ToPressureFailureKey(1, 4, 0, 0), kInternalFaultFailureKey);
  EXPECT_NE(ToPressureFailureKey(1, 4, 17, 18), kInternalFaultFailureKey);
}

TEST(ToPressureFailureKey, ItemProductOverflows_IsInternalFaultKey) {
  // 16 * (2^60 + 1) wraps to 16 in 64 bits: an unchecked product would give item 16 and key 2^56 + 16.
  EXPECT_EQ(ToPressureFailureKey(1, (std::uint64_t{1} << 60U) + 1, 0, 16), kInternalFaultFailureKey);
  EXPECT_EQ(kInternalFaultFailureKey, ~std::uint64_t{0} - 1);
  // Another place whose item wraps to a small value: 2 * (2^63 + 3) + 1 wraps to 7.
  EXPECT_EQ(ToPressureFailureKey(2, (std::uint64_t{1} << 63U) + 3, 1, 2), kInternalFaultFailureKey);
}

TEST(ToPressureFailureKey, PassAt255_IsInternalFaultKey) {
  EXPECT_EQ(ToPressureFailureKey(255, 0, 0, 1), kInternalFaultFailureKey);
  EXPECT_EQ(ToPressureFailureKey(256, 0, 0, 1), kInternalFaultFailureKey);
  EXPECT_EQ(ToPressureFailureKey(0xFFFFFFFFU, 0, 0, 1), kInternalFaultFailureKey);
  // Pass 254 with the largest item is still below the internal fault key.
  EXPECT_EQ(ToPressureFailureKey(254, kTwoToThe56 - 1, 0, 1), (254 * kTwoToThe56) + kTwoToThe56 - 1);
  EXPECT_LT(ToPressureFailureKey(254, kTwoToThe56 - 1, 0, 1), kInternalFaultFailureKey);
}

}  // namespace
}  // namespace fluidity::pressure
