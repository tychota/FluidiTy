#include "fluidity/pressure/pressure_equation_types.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <type_traits>

#include "fluidity/grid/grid_ids.h"

namespace fluidity::pressure {
namespace {

TEST(PressureEquationTypes, Sizes_AreMeasuredAndWritten) {
  // The numbers are the ones written in the header's comment.
  EXPECT_EQ(sizeof(CellEquation), 56U);
  EXPECT_EQ(sizeof(CellConnection), 80U);
  EXPECT_EQ(sizeof(PressureBlob), 32U);
  EXPECT_EQ(sizeof(FreeSolidPush), 56U);
  EXPECT_EQ(sizeof(FreeSolidInertia), 80U);
  EXPECT_EQ(sizeof(MaterialBoundary), 32U);
  EXPECT_EQ(sizeof(BlockingMaterialFace), 40U);
  EXPECT_EQ(sizeof(SealedGasBlob), 56U);
}

TEST(PressureEquationTypes, Types_AreCopiedByBytes) {
  EXPECT_TRUE(std::is_trivially_copyable_v<CellEquation>);
  EXPECT_TRUE(std::is_trivially_copyable_v<CellConnection>);
  EXPECT_TRUE(std::is_trivially_copyable_v<PressureBlob>);
  EXPECT_TRUE(std::is_trivially_copyable_v<FreeSolidPush>);
  EXPECT_TRUE(std::is_trivially_copyable_v<FreeSolidInertia>);
  EXPECT_TRUE(std::is_trivially_copyable_v<MaterialBoundary>);
  EXPECT_TRUE(std::is_trivially_copyable_v<BlockingMaterialFace>);
  EXPECT_TRUE(std::is_trivially_copyable_v<SealedGasBlob>);
}

TEST(PressureEquationTypes, NoEquation_IsAllOnes) {
  EXPECT_EQ(kNoEquation, 0xFFFFFFFFU);
  EXPECT_EQ(kNoBlob, 0xFFFFFFFFU);
}

TEST(PressureEquationTypes, Defaults_NameNoCell) {
  const CellEquation equation;
  EXPECT_EQ(equation.cell_index.value, grid::kNoIndex);
  EXPECT_EQ(equation.added_volume_rate, 0.0);
  const CellConnection connection;
  EXPECT_EQ(connection.face_piece_index.value, grid::kNoIndex);
  EXPECT_EQ(connection.equation_low, kNoEquation);
  EXPECT_EQ(connection.equation_high, kNoEquation);
  const PressureBlob blob;
  EXPECT_EQ(blob.first_cell_index.value, grid::kNoIndex);
  EXPECT_EQ(blob.blob_class, BlobClass::kSealed);
  const SealedGasBlob gas_blob;
  EXPECT_EQ(gas_blob.heat_ratio, 1.4);
}

TEST(PressureEquationTypes, EnumNumbers_AreFixed) {
  EXPECT_EQ(static_cast<std::uint8_t>(BlobClass::kHasReferencePressure), 0U);
  EXPECT_EQ(static_cast<std::uint8_t>(BlobClass::kCanBeSqueezed), 1U);
  EXPECT_EQ(static_cast<std::uint8_t>(BlobClass::kSealed), 2U);
  EXPECT_EQ(static_cast<std::uint8_t>(SealedBlobCheck::kWhenBuilt), 0U);
  EXPECT_EQ(static_cast<std::uint8_t>(SealedBlobCheck::kWhenRatesApplied), 1U);
}

}  // namespace
}  // namespace fluidity::pressure
