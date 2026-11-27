#include "fluidity/particles/particle_fields.h"

#include <gtest/gtest.h>

#include <cstdint>

#include "fluidity/base/run_on.h"
#include "fluidity/grid/grid_ids.h"

namespace fluidity::particles {
namespace {

TEST(ToSizeLevel, RoundTrip_EveryLevel) {
  for (int level = 0; level < grid::kMaxSizeLevels; ++level) {
    const auto cell_size_level = static_cast<grid::SizeLevel>(level);
    const ParticleSizeLevel size_level = ToParticleSizeLevel(cell_size_level);
    EXPECT_EQ(static_cast<int>(size_level), level);
    EXPECT_EQ(ToSizeLevel(size_level), cell_size_level);
  }
}

TEST(ComputeSmallerSizeLevel, LevelOne_IsLevelTwo) {
  EXPECT_EQ(ComputeSmallerSizeLevel(ParticleSizeLevel{1}), ParticleSizeLevel{2});
}

TEST(ComputeBiggerSizeLevel, LevelOne_IsLevelZero) {
  EXPECT_EQ(ComputeBiggerSizeLevel(ParticleSizeLevel{1}), ParticleSizeLevel{0});
}

TEST(Field, Values_AreTheStatedBits) {
  EXPECT_EQ(static_cast<std::uint16_t>(Field::kPosition), 1U);
  EXPECT_EQ(static_cast<std::uint16_t>(Field::kVelocityForNextStep), 2U);
  EXPECT_EQ(static_cast<std::uint16_t>(Field::kVelocityForThisStep), 4U);
  EXPECT_EQ(static_cast<std::uint16_t>(Field::kFittedVelocityChange), 8U);
  EXPECT_EQ(static_cast<std::uint16_t>(Field::kVolumeRatio), 16U);
  EXPECT_EQ(static_cast<std::uint16_t>(Field::kFlags), 32U);
  EXPECT_EQ(static_cast<std::uint16_t>(Field::kSpringyDeformation), 64U);
  EXPECT_EQ(static_cast<std::uint16_t>(Field::kPermanentVolumeChange), 128U);
  EXPECT_EQ(static_cast<std::uint16_t>(Field::kPlateSide), 256U);
  EXPECT_EQ(static_cast<std::uint16_t>(Field::kMass), 512U);
  EXPECT_EQ(static_cast<std::uint16_t>(Field::kMergeWaitPasses), 1024U);
}

TEST(Flags, Bits_AreOneThenTwo) {
  EXPECT_EQ(kCarriesFittedChange, 1U);
  EXPECT_EQ(kHasOwnMotion, 2U);
  EXPECT_EQ(kMaxIngredientCount, 8U);
}

TEST(ToFieldList, ThreeFields_OrsTheirBits) {
  const FieldList list = ToFieldList({Field::kPosition, Field::kFlags, Field::kMergeWaitPasses});
  EXPECT_EQ(list.bits, 1U + 32U + 1024U);
  EXPECT_EQ(ToFieldList({}).bits, 0U);
}

TEST(HasField, ListOfTwo_FindsOnlyThoseTwo) {
  const FieldList list = ToFieldList({Field::kVolumeRatio, Field::kPlateSide});
  EXPECT_TRUE(HasField(list, Field::kVolumeRatio));
  EXPECT_TRUE(HasField(list, Field::kPlateSide));
  EXPECT_FALSE(HasField(list, Field::kPosition));
  EXPECT_FALSE(HasField(list, Field::kMass));
  EXPECT_FALSE(HasField(FieldList{}, Field::kPosition));
}

TEST(ParticleFields, Default_CarriesNothing) {
  const ParticleFields fields;
  EXPECT_EQ(fields.particle_count, 0U);
  EXPECT_EQ(fields.run_on, RunOn::kCpu);
  EXPECT_EQ(fields.id, nullptr);
  EXPECT_EQ(fields.size_level, nullptr);
  EXPECT_EQ(fields.ingredient_count, 1U);
}

}  // namespace
}  // namespace fluidity::particles
