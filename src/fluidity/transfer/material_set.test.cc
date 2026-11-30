#include "fluidity/transfer/material_set.h"

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>

#include "fluidity/transfer/transfer_error.h"

namespace fluidity::transfer {
namespace {

TEST(ToMaterialSetKey, LiquidAndGas_KeyIsLowestCountedAndCount) {
  const std::array<std::uint8_t, 4> material_is_counted = {0, 1, 1, 0};
  const std::expected<MaterialSetKey, TransferFailure> key = ToMaterialSetKey(material_is_counted, 4);
  ASSERT_TRUE(key.has_value());
  EXPECT_EQ(key->lowest_material_index, 1U);
  EXPECT_EQ(key->counted_material_count, 2U);
  EXPECT_TRUE(*key == (MaterialSetKey{.lowest_material_index = 1, .counted_material_count = 2}));
  EXPECT_FALSE(*key == (MaterialSetKey{.lowest_material_index = 2, .counted_material_count = 2}));
  EXPECT_FALSE(*key == (MaterialSetKey{.lowest_material_index = 1, .counted_material_count = 1}));
}

TEST(ToMaterialSetKey, LengthNotMaterialCount_IsBadInput) {
  const std::array<std::uint8_t, 3> material_is_counted = {1, 0, 0};
  const std::expected<MaterialSetKey, TransferFailure> key = ToMaterialSetKey(material_is_counted, 4);
  ASSERT_FALSE(key.has_value());
  EXPECT_EQ(key.error().error, TransferError::kBadInput);
  EXPECT_EQ(key.error().magnitude, 3.0);
}

TEST(ToMaterialSetKey, EntryTwo_IsBadInput) {
  const std::array<std::uint8_t, 3> material_is_counted = {1, 2, 0};
  const std::expected<MaterialSetKey, TransferFailure> key = ToMaterialSetKey(material_is_counted, 3);
  ASSERT_FALSE(key.has_value());
  EXPECT_EQ(key.error().error, TransferError::kBadInput);
  EXPECT_EQ(key.error().magnitude, 1.0);
}

TEST(ToMaterialSetKey, AllZero_IsBadInput) {
  const std::array<std::uint8_t, 3> material_is_counted = {0, 0, 0};
  const std::expected<MaterialSetKey, TransferFailure> key = ToMaterialSetKey(material_is_counted, 3);
  ASSERT_FALSE(key.has_value());
  EXPECT_EQ(key.error().error, TransferError::kBadInput);
  EXPECT_EQ(key.error().magnitude, 0.0);
}

TEST(CheckMaterialSets, DisjointAndComplete_Succeeds) {
  const std::array<std::uint8_t, 3> liquid_set = {1, 1, 0};
  const std::array<std::uint8_t, 3> gas_set = {0, 0, 1};
  const std::array<std::span<const std::uint8_t>, 2> material_sets = {liquid_set, gas_set};
  EXPECT_TRUE(CheckMaterialSets(material_sets, 3).has_value());
}

TEST(CheckMaterialSets, MaterialInTwoSets_IsBadInputForLowest) {
  // Materials 1 and 2 are each counted twice or less; material 1 is the lowest at fault.
  const std::array<std::uint8_t, 3> first_set = {1, 1, 0};
  const std::array<std::uint8_t, 3> second_set = {0, 1, 1};
  const std::array<std::span<const std::uint8_t>, 2> material_sets = {first_set, second_set};
  const std::expected<void, TransferFailure> result = CheckMaterialSets(material_sets, 3);
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().error, TransferError::kBadInput);
  EXPECT_EQ(result.error().magnitude, 1.0);
}

TEST(CheckMaterialSets, MaterialInNoSet_IsBadInputForLowest) {
  // Materials 1 and 3 are in no set; material 1 is the lowest at fault.
  const std::array<std::uint8_t, 4> first_set = {1, 0, 0, 0};
  const std::array<std::uint8_t, 4> second_set = {0, 0, 1, 0};
  const std::array<std::span<const std::uint8_t>, 2> material_sets = {first_set, second_set};
  const std::expected<void, TransferFailure> result = CheckMaterialSets(material_sets, 4);
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().error, TransferError::kBadInput);
  EXPECT_EQ(result.error().magnitude, 1.0);
}

TEST(CheckMaterialSets, ListOfWrongLength_IsBadInputWithTheLength) {
  const std::array<std::uint8_t, 3> first_set = {1, 1, 1};
  const std::array<std::uint8_t, 2> second_set = {0, 0};
  const std::array<std::span<const std::uint8_t>, 2> material_sets = {first_set, second_set};
  const std::expected<void, TransferFailure> result = CheckMaterialSets(material_sets, 3);
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().error, TransferError::kBadInput);
  EXPECT_EQ(result.error().magnitude, 2.0);
}

TEST(CheckMaterialSets, ListCountingNothing_IsBadInput) {
  const std::array<std::uint8_t, 2> full_set = {1, 1};
  const std::array<std::uint8_t, 2> empty_set = {0, 0};
  const std::array<std::span<const std::uint8_t>, 2> material_sets = {full_set, empty_set};
  const std::expected<void, TransferFailure> result = CheckMaterialSets(material_sets, 2);
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().error, TransferError::kBadInput);
}

TEST(CheckMaterialSets, EntryTwo_IsBadInputForItsMaterial) {
  const std::array<std::uint8_t, 3> only_set = {1, 1, 2};
  const std::array<std::span<const std::uint8_t>, 1> material_sets = {only_set};
  const std::expected<void, TransferFailure> result = CheckMaterialSets(material_sets, 3);
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().magnitude, 2.0);
}

}  // namespace
}  // namespace fluidity::transfer
