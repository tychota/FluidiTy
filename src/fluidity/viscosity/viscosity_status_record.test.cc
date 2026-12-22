#include "fluidity/viscosity/viscosity_status_record.h"

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>

#include "fluidity/pressure/pressure_status_record.h"
#include "fluidity/viscosity/viscosity_error.h"

namespace fluidity::viscosity {
namespace {

constexpr std::uint64_t kTwoToThe56 = std::uint64_t{1} << 56U;

TEST(ViscosityStatusRecord, Default_Is40BytesWithNoFailureOffered) {
  EXPECT_EQ(sizeof(ViscosityStatusRecord), 40U);
  EXPECT_EQ(offsetof(ViscosityStatusRecord, failure_key), 0U);
  EXPECT_EQ(offsetof(ViscosityStatusRecord, failure), 8U);
  const ViscosityStatusRecord record;
  EXPECT_EQ(record.failure_key, kNoFailureKey);
  EXPECT_EQ(record.failure.error, ViscosityError::kNone);
}

TEST(ViscosityStatusRecord, NoFailureKeyAndFault_AreThePressureOnes) {
  EXPECT_EQ(kNoFailureKey, ~std::uint64_t{0});
  EXPECT_EQ(kInternalFaultFailureKey, ~std::uint64_t{0} - 1);
  EXPECT_EQ(kNoFailureKey, pressure::kNoFailureKey);
  EXPECT_EQ(kInternalFaultFailureKey, pressure::kInternalFaultFailureKey);
}

TEST(ToViscosityFailureKey, PassThenPlaceThenDetail_KeepsTheOrder) {
  // Pass 2, place 100, detail 1 of 2: 2 x 2^56 + 2 x 100 + 1.
  EXPECT_EQ(ToViscosityFailureKey(2, 100, 1, 2), (2 * kTwoToThe56) + 201);
  EXPECT_LT(ToViscosityFailureKey(2, 100, 0, 2), ToViscosityFailureKey(2, 100, 1, 2));
  EXPECT_LT(ToViscosityFailureKey(2, 100, 1, 2), ToViscosityFailureKey(2, 101, 0, 2));
  EXPECT_LT(ToViscosityFailureKey(2, (std::uint64_t{1} << 40U), 1, 2), ToViscosityFailureKey(3, 0, 0, 1));
}

// Computes the number of combinations of pass, place and detail for which the two keys differ.
int ComputeDifferingKeyCount() {
  const std::array<std::uint64_t, 11> places = {
      0,
      1,
      5,
      100,
      std::uint64_t{1} << 24U,
      (std::uint64_t{1} << 40U) + 9,
      kTwoToThe56 - 1,
      kTwoToThe56,
      (std::uint64_t{1} << 60U) + 1,
      (std::uint64_t{1} << 63U) + 3,
      ~std::uint64_t{0},
  };
  int differing_count = 0;
  for (const std::uint32_t pass : {0U, 1U, 2U, 5U, 254U, 255U, 256U}) {
    for (const std::uint64_t place : places) {
      for (const std::uint32_t details_per_place : {0U, 1U, 2U, 16U, 18U}) {
        for (const std::uint32_t detail : {0U, 1U, 15U, 17U, 18U}) {
          const bool is_same = ToViscosityFailureKey(pass, place, detail, details_per_place)
              == pressure::ToPressureFailureKey(pass, place, detail, details_per_place);
          differing_count += is_same ? 0 : 1;
        }
      }
    }
  }
  return differing_count;
}

TEST(ToViscosityFailureKey, EveryPassPlaceAndDetail_IsTheKeyPressureBuilds) {
  // The viscosity folder keeps its own copy of the key (it may not include a pressure solve header), so a test holds
  // the two together: the limits, the order and the key that does not fit.
  EXPECT_EQ(kFailureKeyItemLimit, pressure::kFailureKeyItemLimit);
  EXPECT_EQ(kFailureKeyPassLimit, pressure::kFailureKeyPassLimit);
  EXPECT_EQ(ComputeDifferingKeyCount(), 0);
}

TEST(ToViscosityFailureKey, KeyThatDoesNotFit_IsInternalFaultKey) {
  EXPECT_EQ(ToViscosityFailureKey(1, kTwoToThe56, 0, 1), kInternalFaultFailureKey);
  EXPECT_EQ(ToViscosityFailureKey(1, 4, 2, 2), kInternalFaultFailureKey);
  EXPECT_EQ(ToViscosityFailureKey(255, 0, 0, 1), kInternalFaultFailureKey);
}

}  // namespace
}  // namespace fluidity::viscosity
