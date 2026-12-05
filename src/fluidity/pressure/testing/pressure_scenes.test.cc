#include "fluidity/pressure/testing/pressure_scenes.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/particles_try.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_error.h"

namespace fluidity::pressure {
namespace {

constexpr double kExactTolerance = 1e-12;  // m, kg or m3. Values here are sums of a few exact binary fractions.

// One liquid material with one ingredient and no extra array.
std::vector<particles::MaterialParticlesSettings> BuildOneLiquid() {
  return {{.material_id = 1, .ingredient_count = 1}};
}

// The fields of the particles of material 0 over every block of `staggered_grid`, read from the open try.
particles::ParticleFields ReadAllFields(const CellEighthParticles& eighths, const grid::StaggeredGrid& staggered_grid) {
  const std::expected<particles::ParticleFields, particles::ParticlesFailure> fields =
      particles::BuildFieldsToRead(eighths.particles_try, 0, staggered_grid.all_blocks());
  EXPECT_TRUE(fields.has_value());
  return fields.has_value() ? *fields : particles::ParticleFields{};
}

// The particles of `fields` whose own size level is `size_level`.
std::size_t
ComputeParticleCountOfSizeLevel(const particles::ParticleFields& fields, particles::ParticleSizeLevel size_level) {
  const std::span<const particles::ParticleSizeLevel> levels(fields.size_level, fields.particle_count);
  return static_cast<std::size_t>(std::ranges::count(levels, size_level));
}

// Checks that grouped order is add order: the id at index i is i + 1.
void CheckIdsFollowAddOrder(const particles::ParticleFields& fields) {
  for (std::size_t index = 0; index < fields.particle_count; ++index) {
    EXPECT_EQ(fields.id[index], index + 1);
  }
}

TEST(BuildBoxGrid, NegativeOrigin_HoldsTheCellsOfOneBlock) {
  const auto built = BuildBoxGrid(RunOn::kCpu, {.x = -1.0, .y = -1.0, .z = -1.0}, 0.5, {.x = 4, .y = 4, .z = 4});
  ASSERT_TRUE(built.has_value());
  EXPECT_EQ(built->grid.counts().cell_blocks, 1U);
  EXPECT_EQ(built->grid.counts().active_cells, 64U);
  EXPECT_EQ(built->grid.counts().active_cells_per_size_level[0], 64U);
}

TEST(BuildBoxGrid, ACountBelowOne_FailsWithBadInput) {
  const auto built = BuildBoxGrid(RunOn::kCpu, {}, 0.5, {.x = 4, .y = 0, .z = 4});
  ASSERT_FALSE(built.has_value());
  EXPECT_EQ(built.error().error, grid::GridError::kBadInput);
}

TEST(BuildTwoLevelGrid, SplitBox_GivesBothLevels) {
  const contact::DomainBox split_box = {
      .low_corner = {.x = -0.2, .y = -0.2, .z = -0.2},
      .high_corner = {.x = 0.2, .y = 0.2, .z = 0.2},
  };
  const auto built =
      BuildTwoLevelGrid(RunOn::kCpu, {.x = -0.4, .y = -0.4, .z = -0.4}, 0.1, {.x = 4, .y = 4, .z = 4}, split_box);
  ASSERT_TRUE(built.has_value());
  // 64 big cells, 8 of them (centres at -0.1 and 0.1 m on each axis) split into 8 small cells.
  EXPECT_EQ(built->grid.counts().active_cells_per_size_level[0], 56U);
  EXPECT_EQ(built->grid.counts().active_cells_per_size_level[1], 64U);
  EXPECT_EQ(built->grid.counts().active_cells, 120U);
}

TEST(BuildTwoLevelGrid, ABoxThatHoldsNoCentre_SplitsNothing) {
  const contact::DomainBox far_box = {
      .low_corner = {.x = 10.0, .y = 10.0, .z = 10.0},
      .high_corner = {.x = 11.0, .y = 11.0, .z = 11.0},
  };
  const auto built = BuildTwoLevelGrid(RunOn::kCpu, {}, 0.1, {.x = 2, .y = 2, .z = 2}, far_box);
  ASSERT_TRUE(built.has_value());
  EXPECT_EQ(built->grid.counts().active_cells_per_size_level[0], 8U);
  EXPECT_EQ(built->grid.counts().active_cells_per_size_level[1], 0U);
}

TEST(BuildTallBoxGrid, EightByEightBySixtyFour_Has64Blocks) {
  const auto built = BuildTallBoxGrid(RunOn::kCpu, 0.1, {.x = 8, .y = 8, .z = 64});
  ASSERT_TRUE(built.has_value());
  EXPECT_EQ(built->grid.counts().cell_blocks, 64U);
  EXPECT_EQ(CountBlocksInLargestLayer(built->grid), 4U);
}

TEST(CountBlocksInLargestLayer, OneBlock_IsOne) {
  const auto built = BuildBoxGrid(RunOn::kCpu, {}, 1.0, {.x = 4, .y = 4, .z = 4});
  ASSERT_TRUE(built.has_value());
  EXPECT_EQ(CountBlocksInLargestLayer(built->grid), 1U);
}

TEST(BuildCellEighthParticles, EightPerCell) {
  const auto built_grid = BuildBoxGrid(RunOn::kCpu, {}, 0.5, {.x = 4, .y = 4, .z = 4});
  ASSERT_TRUE(built_grid.has_value());
  const auto materials = BuildOneLiquid();
  // The cells with centre z 0.25 and 0.75 m are below 1.0 m: 2 layers of 16 cells.
  const auto eighths = BuildCellEighthParticles(RunOn::kCpu, built_grid->grid, 1.0, materials);
  ASSERT_TRUE(eighths.has_value());
  EXPECT_EQ(eighths->particle_count, 256U);
  const particles::ParticleFields fields = ReadAllFields(*eighths, built_grid->grid);
  ASSERT_EQ(fields.particle_count, 256U);
  // One block, and the cells are added in the order of their places, so grouped order is add order: id i + 1 is
  // particle e = i % 8 of cell i / 8.
  CheckIdsFollowAddOrder(fields);
  // Cell 0 has its centre at {0.25, 0.25, 0.25} m; its eighth e = 5 (bits 0 and 2) is at plus on x and z.
  EXPECT_NEAR(fields.position[5].x, 0.375, kExactTolerance);
  EXPECT_NEAR(fields.position[5].y, 0.125, kExactTolerance);
  EXPECT_NEAR(fields.position[5].z, 0.375, kExactTolerance);
  EXPECT_NEAR(fields.mass[0], 1000.0 * 0.5 * 0.5 * 0.5 / 8, kExactTolerance);
  EXPECT_NEAR(fields.rest_volume[0], 0.5 * 0.5 * 0.5 / 8, kExactTolerance);
  EXPECT_EQ(fields.size_level[0], particles::ParticleSizeLevel{0});
}

TEST(BuildCellEighthParticles, TwoSizeLevels_ParticlesTakeTheSizeLevelOfTheirCell) {
  const contact::DomainBox split_box = {
      .low_corner = {.x = -0.2, .y = -0.2, .z = -0.2},
      .high_corner = {.x = 0.2, .y = 0.2, .z = 0.2},
  };
  const auto built_grid =
      BuildTwoLevelGrid(RunOn::kCpu, {.x = -0.4, .y = -0.4, .z = -0.4}, 0.1, {.x = 4, .y = 4, .z = 4}, split_box);
  ASSERT_TRUE(built_grid.has_value());
  const auto materials = BuildOneLiquid();
  // Below z = 0: the big layers with centre -0.3 m (16 cells) and -0.1 m (12 big cells, 4 split into 32 small cells).
  const auto eighths = BuildCellEighthParticles(RunOn::kCpu, built_grid->grid, 0.0, materials);
  ASSERT_TRUE(eighths.has_value());
  EXPECT_EQ(eighths->particle_count, 8U * (16U + 12U + 32U));
  const particles::ParticleFields fields = ReadAllFields(*eighths, built_grid->grid);
  ASSERT_EQ(fields.particle_count, eighths->particle_count);
  EXPECT_EQ(ComputeParticleCountOfSizeLevel(fields, particles::ParticleSizeLevel{1}), 8U * 32U);
  CheckIdsFollowAddOrder(fields);
}

TEST(BuildCellEighthParticles, NoMaterial_FailsWithBadInput) {
  const auto built_grid = BuildBoxGrid(RunOn::kCpu, {}, 0.5, {.x = 4, .y = 4, .z = 4});
  ASSERT_TRUE(built_grid.has_value());
  const auto eighths = BuildCellEighthParticles(RunOn::kCpu, built_grid->grid, 1.0, {});
  ASSERT_FALSE(eighths.has_value());
  EXPECT_EQ(eighths.error().error, particles::ParticlesError::kBadInput);
}

// 10 cell blocks: 640 cells, 2,400 face pieces, 1,250 corners.
BufferSizes BuildTenBlockSizes() {
  return {
      .max_cells = 640,
      .max_face_pieces = 2400,
      .max_corners = 1250,
      .max_air_pockets = 8,
      .max_free_solids = 3,
      .max_boundary_materials = 2,
  };
}

TEST(BuildHeldPressureBuffers, OnCpu_OneBlockHoldsEveryPiece) {
  const BufferSizes sizes = BuildTenBlockSizes();
  const auto held = BuildHeldPressureBuffers(sizes, RunOn::kCpu);
  ASSERT_TRUE(held.has_value());
  EXPECT_EQ(held->cpu_run_memory, nullptr);
  ASSERT_NE(held->run_memory, nullptr);
  ASSERT_NE(held->buffers, nullptr);
  EXPECT_EQ(held->buffers->max_cells(), 640U);
  EXPECT_EQ(held->run_memory->handed_out_bytes(), ComputeBufferBytes(sizes, RunOn::kCpu));
  EXPECT_EQ(held->run_memory->unused_bytes(), 0U);
}

TEST(BuildHeldPressureBuffers, SizesOfNoBlockCount_FailWithBadInput) {
  BufferSizes sizes = BuildTenBlockSizes();
  sizes.max_cells = 641;
  const auto held = BuildHeldPressureBuffers(sizes, RunOn::kCpu);
  ASSERT_FALSE(held.has_value());
  EXPECT_EQ(held.error().error, PressureError::kBadInput);
}

// A value whose bytes are all `fill`; the caller then sets its fields.
template <typename Value>
Value BuildValueWithPaddingFilled(unsigned char fill) {
  std::array<unsigned char, sizeof(Value)> bytes{};
  bytes.fill(fill);
  return std::bit_cast<Value>(bytes);
}

// The bytes of `value`, padding included.
template <typename Value>
std::vector<std::byte> ToBytes(const Value& value) {
  std::vector<std::byte> bytes;
  for (const std::byte byte : std::as_bytes(std::span<const Value, 1>(&value, 1))) {
    bytes.push_back(byte);
  }
  return bytes;
}

CellGeometry BuildCellGeometryWithPadding(unsigned char fill) {
  auto value = BuildValueWithPaddingFilled<CellGeometry>(fill);
  value.distance_to_surface = -0.25;
  value.filled_volume = 0.5;
  value.air_volume = 0.125;
  value.open_volume = 0.75;
  value.surface_curvature = 2.0;
  value.content = CellContent::kAir;
  return value;
}

FacePieceGeometry BuildFacePieceGeometryWithPadding(unsigned char fill) {
  auto value = BuildValueWithPaddingFilled<FacePieceGeometry>(fill);
  value.open_area = 0.01;
  value.air_open_area = 0.005;
  value.solid_volume_rate = -0.5;
  value.pressure_distance = 0.1;
  value.liquid_share = 0.5;
  value.ends = FacePieceEnds::kLiquidToAir;
  return value;
}

TEST(ToFieldWords, PaddingDiffers_FieldsEqual) {
  const CellGeometry zero_padding = BuildCellGeometryWithPadding(0x00);
  const CellGeometry full_padding = BuildCellGeometryWithPadding(0xFF);
  ASSERT_NE(ToBytes(zero_padding), ToBytes(full_padding));
  EXPECT_EQ(ToFieldWords(zero_padding), ToFieldWords(full_padding));
  EXPECT_EQ(ToFieldWords(zero_padding).size(), 6U);

  const FacePieceGeometry zero_piece = BuildFacePieceGeometryWithPadding(0x00);
  const FacePieceGeometry full_piece = BuildFacePieceGeometryWithPadding(0xFF);
  ASSERT_NE(ToBytes(zero_piece), ToBytes(full_piece));
  EXPECT_EQ(ToFieldWords(zero_piece), ToFieldWords(full_piece));
}

TEST(ToFieldWords, OneFieldDiffers_WordsDiffer) {
  CellGeometry first = BuildCellGeometryWithPadding(0x00);
  CellGeometry second = first;
  second.content = CellContent::kLiquid;
  EXPECT_NE(ToFieldWords(first), ToFieldWords(second));
  second = first;
  second.surface_curvature = -0.0;
  first.surface_curvature = 0.0;
  EXPECT_NE(ToFieldWords(first), ToFieldWords(second)) << "a double is compared to the bit, so -0 differs from 0";
}

TEST(ToFieldWords, EquationTypes_GiveTheirWordCount) {
  EXPECT_EQ(ToFieldWords(PressureFailure{}).size(), 5U);
  EXPECT_EQ(ToFieldWords(CellEquation{}).size(), 8U);
  EXPECT_EQ(ToFieldWords(CellConnection{}).size(), 11U);
  EXPECT_EQ(ToFieldWords(PressureBlob{}).size(), 5U);
  EXPECT_EQ(ToFieldWords(FreeSolidPush{}).size(), 8U);
  EXPECT_EQ(ToFieldWords(FreeSolidInertia{}).size(), 10U);
  EXPECT_EQ(ToFieldWords(MaterialBoundary{}).size(), 4U);
  EXPECT_EQ(ToFieldWords(BlockingMaterialFace{}).size(), 6U);
  EXPECT_EQ(ToFieldWords(SealedGasBlob{}).size(), 7U);
}

TEST(ToFieldWords, ASpan_ConcatenatesTheWordsOfEachValue) {
  std::vector<CellEquation> equations(3);
  equations[1].blob_index = 7;
  equations[2].filled_volume = 1.5;
  const std::vector<std::uint64_t> words = ToFieldWords(std::span<const CellEquation>(equations));
  ASSERT_EQ(words.size(), 24U);
  std::vector<std::uint64_t> expected = ToFieldWords(equations[0]);
  for (std::size_t index = 1; index < equations.size(); ++index) {
    for (const std::uint64_t word : ToFieldWords(equations[index])) {
      expected.push_back(word);
    }
  }
  EXPECT_EQ(words, expected);
}

TEST(ToFieldWords, PressureFailure_ListsEveryField) {
  const PressureFailure failure = {
      .error = PressureError::kBadInput,
      .cell_index = {.value = 5},
      .face_piece_index = {.value = 9},
      .magnitude = 2.0,
      .limit = 3.0,
  };
  const std::vector<std::uint64_t> words = ToFieldWords(failure);
  ASSERT_EQ(words.size(), 5U);
  EXPECT_EQ(words[0], static_cast<std::uint64_t>(PressureError::kBadInput));
  EXPECT_EQ(words[1], 5U);
  EXPECT_EQ(words[2], 9U);
}

}  // namespace
}  // namespace fluidity::pressure
