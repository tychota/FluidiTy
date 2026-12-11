#include "fluidity/pressure/testing/pressure_scenes.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/cell_block_range.h"
#include "fluidity/grid/cell_corners.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_piece.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_piece_support.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/particles_try.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/liquid_surface.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/surface_tension.h"
#include "fluidity/pressure/testing/corner_places_reference.h"
#include "fluidity/pressure/testing/curvature_cells_reference.h"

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

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(BuildLayeredCellEighthParticles, Split_ParticlesBelowTheHeightAreMaterial0TheRestMaterial1) {
  const auto built_grid = BuildBoxGrid(RunOn::kCpu, {}, 0.5, {.x = 4, .y = 4, .z = 4});
  ASSERT_TRUE(built_grid.has_value());
  const std::vector<particles::MaterialParticlesSettings> materials = {
      {.material_id = 1, .ingredient_count = 1},
      {.material_id = 2, .ingredient_count = 1},
  };
  // The cells with centre z 0.25 and 0.75 m hold 256 particles at z 0.125, 0.375, 0.625 and 0.875 m. The split at 0.5 m
  // puts those of the lower cell layer (128) in material 0 and the other 128 in material 1.
  const MaterialSplit split = {.upper_from_height = 0.5, .upper_density = 800.0};
  const auto eighths = BuildLayeredCellEighthParticles(built_grid->grid, 1.0, materials, split);
  ASSERT_TRUE(eighths.has_value());
  EXPECT_EQ(eighths->particle_count, 256U);
  const auto lower = particles::BuildFieldsToRead(eighths->particles_try, 0, built_grid->grid.all_blocks());
  const auto upper = particles::BuildFieldsToRead(eighths->particles_try, 1, built_grid->grid.all_blocks());
  ASSERT_TRUE(lower.has_value());
  ASSERT_TRUE(upper.has_value());
  EXPECT_EQ(lower->particle_count, 128U);
  EXPECT_EQ(upper->particle_count, 128U);
  for (std::size_t index = 0; index < lower->particle_count; ++index) {
    EXPECT_LT(lower->position[index].z, 0.5);
    EXPECT_NEAR(lower->mass[index], 1000.0 * lower->rest_volume[index], kExactTolerance);
  }
  for (std::size_t index = 0; index < upper->particle_count; ++index) {
    EXPECT_GE(upper->position[index].z, 0.5);
    EXPECT_NEAR(upper->mass[index], 800.0 * upper->rest_volume[index], kExactTolerance);
  }
}

TEST(BuildLayeredCellEighthParticles, SplitWithOneMaterial_FailsWithBadInput) {
  const auto built_grid = BuildBoxGrid(RunOn::kCpu, {}, 0.5, {.x = 4, .y = 4, .z = 4});
  ASSERT_TRUE(built_grid.has_value());
  const auto materials = BuildOneLiquid();
  const MaterialSplit split = {.upper_from_height = 0.5, .upper_density = 800.0};
  const auto eighths = BuildLayeredCellEighthParticles(built_grid->grid, 1.0, materials, split);
  ASSERT_FALSE(eighths.has_value());
  EXPECT_EQ(eighths.error().error, particles::ParticlesError::kBadInput);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(BuildCellEighthParticles, Jitter_StaysWithinTheAmplitude_SameSeedSameCloud) {
  const auto built_grid = BuildBoxGrid(RunOn::kCpu, {}, 0.5, {.x = 4, .y = 4, .z = 4});
  ASSERT_TRUE(built_grid.has_value());
  const auto materials = BuildOneLiquid();
  const auto lattice = BuildCellEighthParticles(RunOn::kCpu, built_grid->grid, 1.0, materials);
  const EighthJitter jitter = {.amplitude_in_cell_widths = 0.2, .seed = 7};
  const auto first = BuildCellEighthParticles(RunOn::kCpu, built_grid->grid, 1.0, materials, nullptr, {}, jitter);
  const auto second = BuildCellEighthParticles(RunOn::kCpu, built_grid->grid, 1.0, materials, nullptr, {}, jitter);
  const auto other_seed = BuildCellEighthParticles(
      RunOn::kCpu,
      built_grid->grid,
      1.0,
      materials,
      nullptr,
      {},
      {.amplitude_in_cell_widths = 0.2, .seed = 8}
  );
  ASSERT_TRUE(lattice.has_value());
  ASSERT_TRUE(first.has_value());
  ASSERT_TRUE(second.has_value());
  ASSERT_TRUE(other_seed.has_value());
  const particles::ParticleFields lattice_fields = ReadAllFields(*lattice, built_grid->grid);
  const particles::ParticleFields first_fields = ReadAllFields(*first, built_grid->grid);
  const particles::ParticleFields second_fields = ReadAllFields(*second, built_grid->grid);
  const particles::ParticleFields other_fields = ReadAllFields(*other_seed, built_grid->grid);
  ASSERT_EQ(first_fields.particle_count, 256U);
  // The amplitude is 0.2 x 0.5 m = 0.1 m on each coordinate; one block, so grouped order is add order.
  constexpr double kAmplitude = 0.1;  // m.
  double largest_move = 0.0;
  bool differs_from_other_seed = false;
  for (std::size_t particle = 0; particle < first_fields.particle_count; ++particle) {
    const Vec3 move = {
        .x = first_fields.position[particle].x - lattice_fields.position[particle].x,
        .y = first_fields.position[particle].y - lattice_fields.position[particle].y,
        .z = first_fields.position[particle].z - lattice_fields.position[particle].z,
    };
    largest_move = std::max({largest_move, std::abs(move.x), std::abs(move.y), std::abs(move.z)});
    EXPECT_EQ(first_fields.position[particle].x, second_fields.position[particle].x);
    EXPECT_EQ(first_fields.position[particle].y, second_fields.position[particle].y);
    EXPECT_EQ(first_fields.position[particle].z, second_fields.position[particle].z);
    differs_from_other_seed =
        differs_from_other_seed || first_fields.position[particle].x != other_fields.position[particle].x;
  }
  EXPECT_LE(largest_move, kAmplitude + kExactTolerance);
  EXPECT_GT(largest_move, 0.5 * kAmplitude);
  EXPECT_TRUE(differs_from_other_seed);
}

TEST(BuildCellEighthParticles, JitterAboveAQuarterWidth_FailsWithBadInput) {
  const auto built_grid = BuildBoxGrid(RunOn::kCpu, {}, 0.5, {.x = 4, .y = 4, .z = 4});
  ASSERT_TRUE(built_grid.has_value());
  const auto materials = BuildOneLiquid();
  const auto eighths = BuildCellEighthParticles(
      RunOn::kCpu,
      built_grid->grid,
      1.0,
      materials,
      nullptr,
      {},
      {.amplitude_in_cell_widths = 0.3, .seed = 1}
  );
  ASSERT_FALSE(eighths.has_value());
  EXPECT_EQ(eighths.error().error, particles::ParticlesError::kBadInput);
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
      .max_free_solid_pushes = 64,
      .max_boundary_materials = 2,
      .size_level_count = 1,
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
  value.has_surface_curvature = true;
  value.smoothed_centre_shift = 0.25;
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
  EXPECT_EQ(ToFieldWords(zero_padding).size(), 8U);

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
  second = first;
  second.has_surface_curvature = !first.has_surface_curvature;
  EXPECT_NE(ToFieldWords(first), ToFieldWords(second));
  second = first;
  second.smoothed_centre_shift = first.smoothed_centre_shift + 1e-9;
  EXPECT_NE(ToFieldWords(first), ToFieldWords(second)) << "only the smoothed centre shift differs";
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

constexpr double kPlaneHeight = 0.23;  // m, world: the plane z = 0.23.

// The distance to the plane z = 0.23, in m: positive above it, negative below it.
double ComputeDistanceToPlane(Vec3 position, const void* /*context*/) {
  return position.z - kPlaneHeight;
}

bool ComputeIsSameBits(double first, double second) {
  return std::bit_cast<std::uint64_t>(first) == std::bit_cast<std::uint64_t>(second);
}

// 4 x 4 x 4 big cells of 0.2 m from the origin, whose centre cell {1,1,1} is split in 8 cells of 0.1 m: block 0 is the
// size-level-0 block of 63 big cells and block 1 the size-level-1 block of the 8 small cells.
std::expected<grid::TestGrid, grid::GridFailure> BuildSplitCenterGrid() {
  const contact::DomainBox split_box = {
      .low_corner = {.x = 0.2, .y = 0.2, .z = 0.2},
      .high_corner = {.x = 0.4, .y = 0.4, .z = 0.4},
  };
  return BuildTwoLevelGrid(RunOn::kCpu, {.x = 0.0, .y = 0.0, .z = 0.0}, 0.1, {.x = 4, .y = 4, .z = 4}, split_box);
}

// A piece with the memory it lives in, declared first so that it is destroyed last. Never moved.
struct HeldPiece {
  HeldPiece() = default;
  HeldPiece(const HeldPiece&) = delete;
  HeldPiece& operator=(const HeldPiece&) = delete;
  HeldPiece(HeldPiece&&) = delete;
  HeldPiece& operator=(HeldPiece&&) = delete;
  ~HeldPiece() = default;

  std::optional<grid::PieceBuffersRoom> room;
  std::optional<grid::GridPiece> piece;
};

// The piece of every block of `whole`, which has no border blocks.
std::unique_ptr<HeldPiece> BuildPieceOfEveryBlock(const grid::StaggeredGrid& whole) {
  auto held = std::make_unique<HeldPiece>();
  const grid::CellBlockRange range = whole.all_blocks();
  const std::expected<grid::RangeWithBorder, grid::GridFailure> range_with_border =
      grid::BuildRangeWithBorder(whole, range);
  EXPECT_TRUE(range_with_border.has_value());
  if (!range_with_border.has_value()) {
    return held;
  }
  std::optional<grid::PieceBuffersRoom> room = grid::BuildPieceBuffersRoom(whole.counts().cell_blocks);
  EXPECT_TRUE(room.has_value());
  if (!room.has_value()) {
    return held;
  }
  held->room.emplace(std::move(*room));
  std::expected<grid::GridPiece, grid::GridFailure> built =
      grid::BuildGridPiece(whole, range, range_with_border->border_blocks, held->room->buffers);
  EXPECT_TRUE(built.has_value());
  if (built.has_value()) {
    held->piece.emplace(std::move(*built));
  }
  return held;
}

// The number of cell places among the first `place_count` whose stored distance is not the plane's at the cell centre.
std::size_t ComputeCountOfCentresOffThePlane(
    const SurfaceDistances& distances,
    const grid::GridTables& tables,
    std::size_t place_count
) {
  std::size_t off_count = 0;
  for (std::size_t place = 0; place < place_count; ++place) {
    const Vec3 centre = grid::ComputeCellCenter(tables, grid::CellPlaceIndex{static_cast<std::uint32_t>(place)});
    const double expected_distance = ComputeDistanceToPlane(centre, nullptr);
    off_count += ComputeIsSameBits(distances.at_centers->data()[place], expected_distance) ? 0U : 1U;
  }
  return off_count;
}

TEST(BuildSurfaceFromFunction, PlaneAtCorners_IsExact) {
  const std::expected<grid::TestGrid, grid::GridFailure> built = BuildSplitCenterGrid();
  ASSERT_TRUE(built.has_value());
  const std::expected<SurfaceArrays, grid::GridFailure> surface =
      BuildSurfaceFromFunction(built->grid, ComputeDistanceToPlane, nullptr, 0.0);
  ASSERT_TRUE(surface.has_value());
  const SurfaceDistances distances = surface->distances();
  ASSERT_NE(distances.at_corners, nullptr);
  ASSERT_NE(distances.at_centers, nullptr);
  EXPECT_EQ(distances.block_count, 2U);
  EXPECT_EQ(distances.grid_version.value, built->grid.version().value);
  EXPECT_TRUE(distances.around_surface_cells.empty());
  // Corner {0.2, 0.2, 0.4} m is lattice point (2, 2, 4) of block 1: 0.4 - 0.23 m, to the bit.
  const std::size_t place_of_point = 237;  // 125 + ((4 * 5) + 2) * 5 + 2.
  EXPECT_TRUE(ComputeIsSameBits(distances.at_corners->data()[place_of_point], 0.4 - kPlaneHeight));
  // Cell place 0 is the big cell {0,0,0}, centre {0.1, 0.1, 0.1} m.
  EXPECT_TRUE(ComputeIsSameBits(distances.at_centers->data()[0], 0.1 - kPlaneHeight));
  const grid::GridTables tables = built->grid.tables(RunOn::kCpu);
  EXPECT_EQ(ComputeCountOfCentresOffThePlane(distances, tables, std::size_t{2} * grid::kCellPlacesPerBlock), 0U);
}

TEST(BuildSurfaceFromFunction, EveryLatticePlaceWritten) {
  const std::expected<grid::TestGrid, grid::GridFailure> built = BuildSplitCenterGrid();
  ASSERT_TRUE(built.has_value());
  const std::expected<SurfaceArrays, grid::GridFailure> surface =
      BuildSurfaceFromFunction(built->grid, ComputeDistanceToPlane, nullptr, 0.0);
  ASSERT_TRUE(surface.has_value());
  const std::unique_ptr<HeldPiece> held = BuildPieceOfEveryBlock(built->grid);
  ASSERT_TRUE(held->piece.has_value());
  const std::vector<double> expected = BuildExpectedCornerValues(built->grid, [](Vec3 position) {
    return ComputeDistanceToPlane(position, nullptr);
  });
  const SurfaceDistances distances = surface->distances();
  const std::span<const double> actual(distances.at_corners->data(), expected.size());
  const std::optional<std::string> difference = FindFirstCornerDifference(expected, actual, *held->piece, built->grid);
  EXPECT_FALSE(difference.has_value()) << difference.value_or("");
}

// The number of entries that are out of order with the one before, whose cell is neither liquid (centre below the
// plane) nor air within a cell width above the plane (the air that touches liquid), or that hold a distance other than
// the plane's at its curvature point, for cells `cell_width` wide.
std::size_t ComputeCountOfWrongCurvatureEntries(
    std::span<const DistancesAtCurvaturePoints> entries,
    const grid::GridTables& tables,
    double cell_width
) {
  std::size_t wrong_count = 0;
  for (std::size_t entry_number = 0; entry_number < entries.size(); ++entry_number) {
    const DistancesAtCurvaturePoints& entry = entries[entry_number];
    const bool is_in_order = entry_number == 0 || entries[entry_number - 1].cell_index.value < entry.cell_index.value;
    const Vec3 centre = grid::ComputeCellCenter(tables, entry.cell_index);
    bool is_every_point_right = true;
    for (int point = 0; point < kCurvaturePointCount; ++point) {
      const grid::CellCoord offset = ToCurvaturePointOffset(point);
      const double expected_distance = (centre.z + (static_cast<double>(offset.z) * cell_width)) - kPlaneHeight;
      is_every_point_right = is_every_point_right && ComputeIsSameBits(entry.distance[point], expected_distance);
    }
    const bool is_beside_the_surface = centre.z < kPlaneHeight + cell_width;
    wrong_count += is_in_order && is_beside_the_surface && is_every_point_right ? 0U : 1U;
  }
  return wrong_count;
}

TEST(BuildSurfaceFromFunction, SurfaceTension_GivesPointsToLiquidCellsBesideAirAndAirCellsBesideLiquid) {
  // 8 x 8 x 8 cells of 0.25 m with the low corner at z = -0.97 m, so the cell centres are at z = -0.845 + 0.25 k m.
  const std::expected<grid::TestGrid, grid::GridFailure> built =
      BuildBoxGrid(RunOn::kCpu, {.x = 0.0, .y = 0.0, .z = -0.97}, 0.25, {.x = 8, .y = 8, .z = 8});
  ASSERT_TRUE(built.has_value());
  const std::expected<SurfaceArrays, grid::GridFailure> surface =
      BuildSurfaceFromFunction(built->grid, ComputeDistanceToPlane, nullptr, 0.07);
  ASSERT_TRUE(surface.has_value());
  const SurfaceDistances distances = surface->distances();
  // The centres of layers k = 0..4 are below the plane (0.155 m for k = 4), those of k = 5..7 above it. Layers 0 and 4
  // hold 64 curvature cells each (the grid's bottom edge, air above); layers 1..3 hold the 28 cells of the sides.
  // Layer 5 is the air just above the liquid: its 64 cells touch liquid, so they have points too. Layers 6 and 7 touch
  // none.
  EXPECT_EQ(distances.around_surface_cells.size(), 64U + 64U + (3U * 28U) + 64U);
  const grid::GridTables tables = built->grid.tables(RunOn::kCpu);
  EXPECT_EQ(ComputeCountOfWrongCurvatureEntries(distances.around_surface_cells, tables, 0.25), 0U);
}

struct SphereContext {
  Vec3 centre{};  // m, world.
  double radius = 0;  // m.
};

// The distance to a sphere, in m: negative inside it.
double ComputeDistanceToSphere(Vec3 position, const void* context) {
  const SphereContext& sphere = *static_cast<const SphereContext*>(context);
  return math::Length(position - sphere.centre) - sphere.radius;
}

// The active cells of BuildSplitCenterGrid: the 63 big cells of 0.2 m and the 8 cells of 0.1 m of the split cell.
std::vector<grid::CellId> BuildSplitCenterCells() {
  const grid::CellId split_cell = grid::ToCellId(grid::SizeLevel{0}, {.x = 1, .y = 1, .z = 1});
  std::vector<grid::CellId> cells;
  for (int coord_z = 0; coord_z < 4; ++coord_z) {
    for (int coord_y = 0; coord_y < 4; ++coord_y) {
      for (int coord_x = 0; coord_x < 4; ++coord_x) {
        const grid::CellId big_cell = grid::ToCellId(grid::SizeLevel{0}, {.x = coord_x, .y = coord_y, .z = coord_z});
        if (big_cell.value != split_cell.value) {
          cells.push_back(big_cell);
        }
      }
    }
  }
  for (int eighth = 0; eighth < 8; ++eighth) {
    cells.push_back(grid::ComputeSmallCell(split_cell, eighth));
  }
  return cells;
}

TEST(BuildSurfaceFromFunction, SizeStep_GivesTheCurvatureCellsOfTheReference) {
  // A sphere of 0.25 m around the centre of the split cell crosses the size step.
  const std::expected<grid::TestGrid, grid::GridFailure> built = BuildSplitCenterGrid();
  ASSERT_TRUE(built.has_value());
  const SphereContext sphere = {.centre = {.x = 0.3, .y = 0.3, .z = 0.3}, .radius = 0.25};
  const std::expected<SurfaceArrays, grid::GridFailure> surface =
      BuildSurfaceFromFunction(built->grid, ComputeDistanceToSphere, &sphere, 0.07);
  ASSERT_TRUE(surface.has_value());
  const SurfaceDistances distances = surface->distances();
  ASSERT_FALSE(distances.around_surface_cells.empty());
  const grid::GridTables tables = built->grid.tables(RunOn::kCpu);
  std::vector<grid::CellId> listed_cells;
  for (const DistancesAtCurvaturePoints& entry : distances.around_surface_cells) {
    listed_cells.push_back(grid::ToCellId(tables, entry.cell_index));
  }
  const std::vector<grid::CellId> active_cells = BuildSplitCenterCells();
  const std::optional<std::string> difference = FindFirstCurvatureCellDifference(
      CurvatureCellRule::kLiquidBesideAir,
      tables.frame,
      active_cells,
      [&sphere](Vec3 position) {
        return ComputeDistanceToSphere(position, &sphere);
      },
      listed_cells
  );
  EXPECT_FALSE(difference.has_value()) << difference.value_or("");
}

TEST(BuildSurfaceFromFunction, NoDistanceFunction_FailsWithBadInput) {
  const std::expected<grid::TestGrid, grid::GridFailure> built = BuildSplitCenterGrid();
  ASSERT_TRUE(built.has_value());
  const std::expected<SurfaceArrays, grid::GridFailure> surface =
      BuildSurfaceFromFunction(built->grid, nullptr, nullptr, 0.0);
  ASSERT_FALSE(surface.has_value());
  EXPECT_EQ(surface.error().error, grid::GridError::kBadInput);
}

// The number of records whose cell centre is 0.1 m or more from the plane (2 cell widths of 0.05 m), or whose first
// curvature point (offset (0, -1, -1) of the cell width 0.05 m) is not the plane's distance there to the bit.
std::size_t ComputeCountOfWrongNearSurfaceRecords(
    std::span<const DistancesAtCurvaturePoints> records,
    const grid::GridTables& tables
) {
  std::size_t wrong_count = 0;
  for (const DistancesAtCurvaturePoints& record : records) {
    const Vec3 centre = grid::ComputeCellCenter(tables, record.cell_index);
    const bool is_near = std::abs(ComputeDistanceToPlane(centre, nullptr)) < 0.1;
    const double expected_first_point =
        ComputeDistanceToPlane({.x = centre.x, .y = centre.y - 0.05, .z = centre.z - 0.05}, nullptr);
    const bool is_first_point_right = ComputeIsSameBits(record.distance[0], expected_first_point);
    wrong_count += is_near && is_first_point_right ? 0U : 1U;
  }
  return wrong_count;
}

TEST(BuildOneMaterialSurfaceFromFunction, SurfaceTension_GivesPointsToCellsNearTheSurfaceOnBothSides) {
  // 8 x 8 x 8 cells of 0.05 m: the centres are at z = 0.025 + 0.05 k m, so the distances to the plane z = 0.23 are
  // -0.205, -0.155, -0.105, -0.055, -0.005, 0.045, 0.095 and 0.145 m. Those of layers 3 to 6 are below 2 cell widths =
  // 0.1 m in magnitude: 4 layers of 64 cells, on both sides of the zero. The rule for the all-liquids field would give
  // only the 64 liquid cells of layer 4 beside air.
  const std::expected<grid::TestGrid, grid::GridFailure> built =
      BuildBoxGrid(RunOn::kCpu, {.x = 0.0, .y = 0.0, .z = 0.0}, 0.05, {.x = 8, .y = 8, .z = 8});
  ASSERT_TRUE(built.has_value());
  const std::expected<SurfaceArrays, grid::GridFailure> surface =
      BuildOneMaterialSurfaceFromFunction(built->grid, 3, ComputeDistanceToPlane, nullptr, 0.07);
  ASSERT_TRUE(surface.has_value());
  const SurfaceDistances distances = surface->distances();
  EXPECT_EQ(distances.material_index, 3U);
  EXPECT_TRUE(distances.has_curvature_points);
  EXPECT_EQ(distances.around_surface_cells.size(), 4U * 64U);
  EXPECT_EQ(ComputeCountOfWrongNearSurfaceRecords(distances.around_surface_cells, built->grid.tables(RunOn::kCpu)), 0U);
}

TEST(BuildOneMaterialSurfaceFromFunction, NoSurfaceTension_HasNoPoints) {
  const std::expected<grid::TestGrid, grid::GridFailure> built = BuildSplitCenterGrid();
  ASSERT_TRUE(built.has_value());
  const std::expected<SurfaceArrays, grid::GridFailure> surface =
      BuildOneMaterialSurfaceFromFunction(built->grid, 0, ComputeDistanceToPlane, nullptr, 0.0);
  ASSERT_TRUE(surface.has_value());
  EXPECT_EQ(surface->distances().material_index, 0U);
  EXPECT_FALSE(surface->distances().has_curvature_points);
  EXPECT_TRUE(surface->distances().around_surface_cells.empty());
}

TEST(BuildOneMaterialSurfaceFromFunction, AllLiquidsIndex_FailsWithBadInput) {
  const std::expected<grid::TestGrid, grid::GridFailure> built = BuildSplitCenterGrid();
  ASSERT_TRUE(built.has_value());
  const std::expected<SurfaceArrays, grid::GridFailure> surface =
      BuildOneMaterialSurfaceFromFunction(built->grid, kAllLiquidMaterials, ComputeDistanceToPlane, nullptr, 0.0);
  ASSERT_FALSE(surface.has_value());
  EXPECT_EQ(surface.error().error, grid::GridError::kBadInput);
}

TEST(BuildSurfaceFromFunction, AllLiquidsField_CarriesTheAllLiquidsIndex) {
  const std::expected<grid::TestGrid, grid::GridFailure> built = BuildSplitCenterGrid();
  ASSERT_TRUE(built.has_value());
  const std::expected<SurfaceArrays, grid::GridFailure> surface =
      BuildSurfaceFromFunction(built->grid, ComputeDistanceToPlane, nullptr, 0.0);
  ASSERT_TRUE(surface.has_value());
  EXPECT_EQ(surface->distances().material_index, kAllLiquidMaterials);
}

TEST(BuildTwoLiquidSurfaces, WaterBelowOilBelowAir_GiveTheThreeFields) {
  // 4 x 4 x 4 cells of 0.1 m, water below z = 0.18 m and oil from there to z = 0.4 m. At the centre z = 0.15 m the
  // water's distance is -0.03 m, the oil's +0.03 m (0.18 - 0.15) and both liquids' -0.25 m (0.15 - 0.4); at z = 0.25 m
  // they are +0.07 m, -0.07 m (the larger of 0.18 - 0.25 and 0.25 - 0.4) and -0.15 m.
  const std::expected<grid::TestGrid, grid::GridFailure> built =
      BuildBoxGrid(RunOn::kCpu, {.x = 0.0, .y = 0.0, .z = 0.0}, 0.1, {.x = 4, .y = 4, .z = 4});
  ASSERT_TRUE(built.has_value());
  const std::expected<TwoLiquidSurfaces, grid::GridFailure> surfaces = BuildTwoLiquidSurfaces(built->grid, 0.18, 0.4);
  ASSERT_TRUE(surfaces.has_value());
  const SurfaceDistances all_liquids = surfaces->all_liquids.distances();
  const SurfaceDistances water = surfaces->low_material.distances();
  const SurfaceDistances oil = surfaces->high_material.distances();
  EXPECT_EQ(all_liquids.material_index, kAllLiquidMaterials);
  EXPECT_EQ(water.material_index, 0U);
  EXPECT_EQ(oil.material_index, 1U);
  EXPECT_FALSE(all_liquids.has_curvature_points);
  EXPECT_TRUE(water.has_curvature_points);
  EXPECT_TRUE(oil.has_curvature_points);
  // The cell {1, 2, 1} has centre z = 0.15 m, its place is ((1 * 4) + 2) * 4 + 1 = 25; the cell {1, 2, 2} has z = 0.25
  // m.
  const std::size_t layer_one_place = 25;
  const std::size_t layer_two_place = 41;
  EXPECT_NEAR(water.at_centers->data()[layer_one_place], -0.03, kExactTolerance);
  EXPECT_NEAR(oil.at_centers->data()[layer_one_place], 0.03, kExactTolerance);
  EXPECT_NEAR(all_liquids.at_centers->data()[layer_one_place], -0.25, kExactTolerance);
  EXPECT_NEAR(water.at_centers->data()[layer_two_place], 0.07, kExactTolerance);
  EXPECT_NEAR(oil.at_centers->data()[layer_two_place], -0.07, kExactTolerance);
  EXPECT_NEAR(all_liquids.at_centers->data()[layer_two_place], -0.15, kExactTolerance);
  // The boundary distance of the two, (water - oil) / 2, is z - 0.18 m: -0.03 m and +0.07 m.
  EXPECT_NEAR(
      (water.at_centers->data()[layer_one_place] - oil.at_centers->data()[layer_one_place]) / 2.0,
      -0.03,
      kExactTolerance
  );
  EXPECT_NEAR(
      (water.at_centers->data()[layer_two_place] - oil.at_centers->data()[layer_two_place]) / 2.0,
      0.07,
      kExactTolerance
  );
  // Both material fields hold points for the cells within 0.2 m of their zero: every cell of the box here.
  EXPECT_EQ(water.around_surface_cells.size(), 64U);
  EXPECT_EQ(oil.around_surface_cells.size(), 64U);
}

TEST(BuildTwoLiquidSurfaces, BoundaryAtOrAboveTheTop_FailsWithBadInput) {
  const std::expected<grid::TestGrid, grid::GridFailure> built =
      BuildBoxGrid(RunOn::kCpu, {.x = 0.0, .y = 0.0, .z = 0.0}, 0.1, {.x = 4, .y = 4, .z = 4});
  ASSERT_TRUE(built.has_value());
  const std::expected<TwoLiquidSurfaces, grid::GridFailure> same_heights =
      BuildTwoLiquidSurfaces(built->grid, 0.4, 0.4);
  ASSERT_FALSE(same_heights.has_value());
  EXPECT_EQ(same_heights.error().error, grid::GridError::kBadInput);
}

TEST(OpenTopBox, WallsAreZero) {
  const contact::DomainBox box = {
      .low_corner = {.x = 0.0, .y = 0.0, .z = 0.0},
      .high_corner = {.x = 1.0, .y = 1.0, .z = 1.0},
  };
  EXPECT_EQ(DistanceToOpenTopBox({.x = 0.5, .y = 0.5, .z = 0.0}, &box), 0.0);
  EXPECT_EQ(DistanceToOpenTopBox({.x = 0.0, .y = 0.5, .z = 0.5}, &box), 0.0);
  EXPECT_EQ(DistanceToOpenTopBox({.x = 1.0, .y = 0.25, .z = 1.0}, &box), 0.0);
  EXPECT_EQ(DistanceToOpenTopBox({.x = 0.5, .y = 0.5, .z = 0.5}, &box), 0.5);
  EXPECT_EQ(DistanceToOpenTopBox({.x = -1.0, .y = 0.5, .z = 0.5}, &box), 1.0);
  // Above the open top: the nearest wall is the rim of a side wall, 0.5 m across and 1 m up.
  EXPECT_DOUBLE_EQ(DistanceToOpenTopBox({.x = 0.5, .y = 0.5, .z = 2.0}, &box), std::sqrt(1.25));
}

double ComputeNormalVelocityOfFacePlace(Vec3 face_position, Axis axis, const void* /*context*/) {
  return face_position.x + (2.0 * face_position.y) + (4.0 * face_position.z) + static_cast<double>(axis);
}

// The number of the first `place_count` face places whose stored velocity is not the function's at the place.
std::size_t ComputeCountOfFacePlacesOffTheFunction(
    const SolidCoverage& coverage,
    const grid::GridTables& tables,
    std::size_t place_count
) {
  std::size_t off_count = 0;
  for (std::size_t place = 0; place < place_count; ++place) {
    const grid::FacePlaceIndex face{static_cast<std::uint32_t>(place)};
    const double expected_velocity =
        ComputeNormalVelocityOfFacePlace(grid::ComputeFacePosition(tables, face), grid::ToAxis(face), nullptr);
    off_count += ComputeIsSameBits(coverage.solid_normal_velocity->data()[place], expected_velocity) ? 0U : 1U;
  }
  return off_count;
}

// The first corner place of the solid distance of `solid` that differs from DistanceToOpenTopBox of `box`, as text;
// empty when every lattice place of every block agrees. A failure to build the piece is a failure of the calling test.
std::optional<std::string> FindFirstSolidCornerDifference(
    const grid::StaggeredGrid& whole,
    const SolidCoverage& coverage,
    const contact::DomainBox& box
) {
  const std::unique_ptr<HeldPiece> held = BuildPieceOfEveryBlock(whole);
  if (!held->piece.has_value()) {
    return "no piece";
  }
  const std::vector<double> expected = BuildExpectedCornerValues(whole, [&box](Vec3 position) {
    return DistanceToOpenTopBox(position, &box);
  });
  const std::span<const double> actual(coverage.distance_to_solid->data(), expected.size());
  return FindFirstCornerDifference(expected, actual, *held->piece, whole);
}

TEST(BuildSolidFromFunction, EveryPlaceWritten) {
  const std::expected<grid::TestGrid, grid::GridFailure> built = BuildSplitCenterGrid();
  ASSERT_TRUE(built.has_value());
  const contact::DomainBox box = {
      .low_corner = {.x = 0.05, .y = 0.05, .z = 0.05},
      .high_corner = {.x = 0.75, .y = 0.75, .z = 0.75},
  };
  const std::expected<SolidArrays, grid::GridFailure> solid =
      BuildSolidFromFunction(built->grid, DistanceToOpenTopBox, ComputeNormalVelocityOfFacePlace, &box);
  ASSERT_TRUE(solid.has_value());
  const SolidCoverage coverage = solid->coverage();
  ASSERT_NE(coverage.distance_to_solid, nullptr);
  ASSERT_NE(coverage.solid_normal_velocity, nullptr);
  const std::optional<std::string> difference = FindFirstSolidCornerDifference(built->grid, coverage, box);
  EXPECT_FALSE(difference.has_value()) << difference.value_or("");
  EXPECT_EQ(coverage.distance_to_solid->block_count(), 2U);
  EXPECT_EQ(coverage.solid_normal_velocity->block_count(), 2U);
  const grid::GridTables tables = built->grid.tables(RunOn::kCpu);
  EXPECT_EQ(ComputeCountOfFacePlacesOffTheFunction(coverage, tables, std::size_t{2} * grid::kFacePlacesPerBlock), 0U);
}

TEST(BuildSolidFromFunction, NoVelocityFunction_GivesZeroEverywhere) {
  const std::expected<grid::TestGrid, grid::GridFailure> built = BuildSplitCenterGrid();
  ASSERT_TRUE(built.has_value());
  const std::expected<SolidArrays, grid::GridFailure> solid =
      BuildSolidFromFunction(built->grid, ComputeDistanceToPlane, nullptr, nullptr);
  ASSERT_TRUE(solid.has_value());
  const SolidCoverage coverage = solid->coverage();
  for (std::uint32_t face = 0; face < 2 * grid::kFacePlacesPerBlock; ++face) {
    EXPECT_EQ(coverage.solid_normal_velocity->data()[face], 0.0);
  }
}

// The number of the first `place_count` cell places of `snapshot` that are not solid, plus the face places that have
// open area.
std::size_t ComputeCountOfPlacesThatAreNotClosed(const GeometrySnapshot& snapshot, std::size_t block_count) {
  std::size_t open_count = 0;
  for (std::size_t place = 0; place < block_count * grid::kCellPlacesPerBlock; ++place) {
    open_count += snapshot.cells->data()[place].content == CellContent::kSolid ? 0U : 1U;
  }
  for (std::size_t place = 0; place < block_count * grid::kFacePlacesPerBlock; ++place) {
    open_count += snapshot.face_pieces->data()[place].open_area == 0.0 ? 0U : 1U;
  }
  return open_count;
}

TEST(BuildEmptySnapshot, EveryCellIsSolid) {
  const std::expected<grid::TestGrid, grid::GridFailure> built = BuildSplitCenterGrid();
  ASSERT_TRUE(built.has_value());
  const std::expected<SnapshotArrays, grid::GridFailure> arrays = BuildEmptySnapshot(built->grid, 0.01, 7);
  ASSERT_TRUE(arrays.has_value());
  const GeometrySnapshot snapshot = arrays->snapshot();
  EXPECT_EQ(snapshot.step_try, 7U);
  ASSERT_NE(snapshot.arrays_step_try, nullptr);
  EXPECT_EQ(*snapshot.arrays_step_try, 7U);
  EXPECT_EQ(snapshot.step_duration, 0.01);
  EXPECT_EQ(snapshot.grid_version.value, built->grid.version().value);
  EXPECT_EQ(snapshot.lengthened_distance_count, 0U);
  EXPECT_TRUE(std::isinf(snapshot.surface_tension_step_limit));
  EXPECT_EQ(snapshot.cell_eighths, nullptr);
  EXPECT_EQ(snapshot.face_piece_centres, nullptr);
  ASSERT_NE(snapshot.cells, nullptr);
  ASSERT_NE(snapshot.face_pieces, nullptr);
  EXPECT_EQ(ComputeCountOfPlacesThatAreNotClosed(snapshot, 2), 0U);
}

TEST(BuildSurfaceFromFunction, AMovedObject_KeepsItsRecordValid) {
  const std::expected<grid::TestGrid, grid::GridFailure> built = BuildSplitCenterGrid();
  ASSERT_TRUE(built.has_value());
  const SphereContext sphere = {.centre = {.x = 0.3, .y = 0.3, .z = 0.3}, .radius = 0.25};
  std::expected<SurfaceArrays, grid::GridFailure> surface =
      BuildSurfaceFromFunction(built->grid, ComputeDistanceToSphere, &sphere, 0.07);
  ASSERT_TRUE(surface.has_value());
  const SurfaceDistances before_move = surface->distances();
  const SurfaceArrays moved_to = std::move(*surface);
  const SurfaceDistances after_move = moved_to.distances();
  EXPECT_EQ(before_move.at_corners, after_move.at_corners);
  EXPECT_EQ(before_move.at_centers, after_move.at_centers);
  EXPECT_EQ(before_move.around_surface_cells.data(), after_move.around_surface_cells.data());
  EXPECT_EQ(before_move.around_surface_cells.size(), after_move.around_surface_cells.size());
  const Vec3 first_corner = grid::ComputeCornerPosition(built->grid.tables(RunOn::kCpu), grid::CornerPlaceIndex{0});
  EXPECT_TRUE(ComputeIsSameBits(before_move.at_corners->data()[0], ComputeDistanceToSphere(first_corner, &sphere)));
}

TEST(BuildSolidFromFunction, AMovedObject_KeepsItsRecordValid) {
  const std::expected<grid::TestGrid, grid::GridFailure> built = BuildSplitCenterGrid();
  ASSERT_TRUE(built.has_value());
  std::expected<SolidArrays, grid::GridFailure> solid =
      BuildSolidFromFunction(built->grid, ComputeDistanceToPlane, ComputeNormalVelocityOfFacePlace, nullptr);
  ASSERT_TRUE(solid.has_value());
  const SolidCoverage before_move = solid->coverage();
  const SolidArrays moved_to = std::move(*solid);
  const SolidCoverage after_move = moved_to.coverage();
  EXPECT_EQ(before_move.distance_to_solid, after_move.distance_to_solid);
  EXPECT_EQ(before_move.solid_normal_velocity, after_move.solid_normal_velocity);
  EXPECT_TRUE(ComputeIsSameBits(before_move.distance_to_solid->data()[0], 0.0 - kPlaneHeight));
}

TEST(BuildEmptySnapshot, AMovedObject_KeepsItsSnapshotValid) {
  const std::expected<grid::TestGrid, grid::GridFailure> built = BuildSplitCenterGrid();
  ASSERT_TRUE(built.has_value());
  std::expected<SnapshotArrays, grid::GridFailure> arrays = BuildEmptySnapshot(built->grid, 0.01, 7);
  ASSERT_TRUE(arrays.has_value());
  const GeometrySnapshot before_move = arrays->snapshot();
  const SnapshotArrays moved_to = std::move(*arrays);
  const GeometrySnapshot after_move = moved_to.snapshot();
  EXPECT_EQ(before_move.cells, after_move.cells);
  EXPECT_EQ(before_move.face_pieces, after_move.face_pieces);
  EXPECT_EQ(before_move.arrays_step_try, after_move.arrays_step_try);
  ASSERT_NE(before_move.arrays_step_try, nullptr);
  EXPECT_EQ(*before_move.arrays_step_try, 7U);
  EXPECT_EQ(ComputeCountOfPlacesThatAreNotClosed(before_move, 2), 0U);
}

TEST(BuildEmptySnapshot, StepTryZero_FailsWithBadInput) {
  const std::expected<grid::TestGrid, grid::GridFailure> built = BuildSplitCenterGrid();
  ASSERT_TRUE(built.has_value());
  const std::expected<SnapshotArrays, grid::GridFailure> arrays = BuildEmptySnapshot(built->grid, 0.01, 0);
  ASSERT_FALSE(arrays.has_value());
  EXPECT_EQ(arrays.error().error, grid::GridError::kBadInput);
}

TEST(BuildOneCellScene, TheOneCellScene_HasOneEquation) {
  const auto scene = BuildOneCellScene(RunOn::kCpu);
  ASSERT_TRUE(scene.has_value());
  EXPECT_EQ((*scene)->test_grid.grid.counts().cell_blocks, 1U);
  EXPECT_EQ((*scene)->test_grid.grid.counts().active_cells_per_size_level[0], 1U);
  const auto equations = BuildPressureEquations((*scene)->inputs(), *(*scene)->held.buffers);
  ASSERT_TRUE(equations.has_value());
  EXPECT_EQ(equations->equation_count, 1U);
  EXPECT_EQ(equations->connection_count, 6U);
  EXPECT_EQ(BuildOneCellScene(RunOn::kGpu).error().error, PressureError::kRunOnCallFailed);
}

// clang-tidy: a test expands one branch for each EXPECT_ macro, so a loop of checks counts as complex.
// NOLINTBEGIN(readability-function-cognitive-complexity)
TEST(BuildMixedSizeScene, TheMixedSizeScene_HasTheMeasuredNumbers) {
  const auto scene = BuildMixedSizeScene(RunOn::kCpu, {.x = 4, .y = 4, .z = 4}, 0.0);
  ASSERT_TRUE(scene.has_value());
  const grid::StaggeredGrid& staggered_grid = (*scene)->test_grid.grid;
  EXPECT_EQ(staggered_grid.counts().cell_blocks, 2U);
  EXPECT_EQ(staggered_grid.counts().active_cells_per_size_level[0], 56U);
  EXPECT_EQ(staggered_grid.counts().active_cells_per_size_level[1], 64U);
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  const CellGeometry* cells = (*scene)->geometry.cells->data();
  std::size_t liquid_count = 0;
  std::size_t air_count = 0;
  std::size_t solid_count = 0;
  std::size_t solid_cut_count = 0;
  std::size_t surface_count = 0;
  for (std::uint32_t place = 0; place < tables.block_count * 64; ++place) {
    if (tables.cell_states[place] != grid::CellState::kActive) {
      continue;
    }
    const double cell_width = grid::ComputeCellWidth(
        tables.frame,
        grid::ToSizeLevel(tables, grid::ToCellBlockIndex(grid::CellPlaceIndex{place}))
    );
    const double cell_volume = cell_width * cell_width * cell_width;
    if (cells[place].content == CellContent::kLiquid) {
      ++liquid_count;
      solid_cut_count += cells[place].open_volume < cell_volume * (1.0 - 1e-9) ? 1 : 0;
      surface_count += cells[place].air_volume > 0.0 ? 1 : 0;
    }
    air_count += cells[place].content == CellContent::kAir ? 1 : 0;
    solid_count += cells[place].content == CellContent::kSolid ? 1 : 0;
  }
  EXPECT_EQ(liquid_count, 92U);
  EXPECT_EQ(air_count, 28U);
  EXPECT_EQ(solid_count, 0U);
  EXPECT_EQ(solid_cut_count, 12U);
  EXPECT_EQ(surface_count, 16U);
  EXPECT_EQ((*scene)->geometry.step_duration, kEquationStepDuration);
  EXPECT_EQ((*scene)->geometry.step_try, kEquationStepTry);

  // The free solid and its 3 hand pushes, on the first cells that the solid cuts.
  ASSERT_EQ((*scene)->arrays.free_solids.size(), 1U);
  EXPECT_EQ((*scene)->arrays.free_solids[0].mass, 0.5);
  const std::vector<FreeSolidPush>& pushes = (*scene)->arrays.free_solid_pushes;
  ASSERT_EQ(pushes.size(), 3U);
  EXPECT_EQ(pushes[0].equation_index, 0U);
  EXPECT_EQ(pushes[1].equation_index, 1U);
  EXPECT_EQ(pushes[2].equation_index, 4U);
  for (std::uint32_t index = 0; index < 3; ++index) {
    EXPECT_EQ(pushes[index].solid_index, 0U);
    EXPECT_EQ(pushes[index].force_per_pressure.x, 0.01 * (index + 1));
    EXPECT_EQ(pushes[index].torque_per_pressure.y, 0.001 * (index + 1));
  }
}

TEST(BuildMixedSizeScene, ATallerSceneWithAHeightOffset_SplitsMoreBigCells) {
  // Big cells {4,4,6}, h = 0.1: the big cells with centres in [0.2, 0.4)^2 x [0.2, 0.5) split: 2 x 2 x 3 of the 96.
  const auto scene = BuildMixedSizeScene(RunOn::kCpu, {.x = 4, .y = 4, .z = 6}, 0.1);
  ASSERT_TRUE(scene.has_value());
  const grid::StaggeredGrid& staggered_grid = (*scene)->test_grid.grid;
  EXPECT_EQ(staggered_grid.counts().active_cells_per_size_level[0], 84U);
  EXPECT_EQ(staggered_grid.counts().active_cells_per_size_level[1], 96U);
}

TEST(BuildMixedSizeScene, BadArguments_AreRejected) {
  EXPECT_EQ(BuildMixedSizeScene(RunOn::kCpu, {.x = 0, .y = 4, .z = 4}, 0.0).error().error, PressureError::kBadInput);
  EXPECT_EQ(
      BuildMixedSizeScene(RunOn::kCpu, {.x = 4, .y = 4, .z = 4}, std::numeric_limits<double>::quiet_NaN())
          .error()
          .error,
      PressureError::kBadInput
  );
  EXPECT_EQ(
      BuildMixedSizeScene(RunOn::kGpu, {.x = 4, .y = 4, .z = 4}, 0.0).error().error,
      PressureError::kRunOnCallFailed
  );
  EXPECT_EQ(BuildHydrostaticColumn(RunOn::kCpu, 0).error().error, PressureError::kBadInput);
  EXPECT_EQ(BuildHydrostaticColumn(RunOn::kGpu, 4).error().error, PressureError::kRunOnCallFailed);
}

TEST(BuildHydrostaticColumn, FourLayers_AreOneBlockOfLiquidWithFallingVelocity) {
  const auto scene = BuildHydrostaticColumn(RunOn::kCpu, 4);
  ASSERT_TRUE(scene.has_value());
  const grid::StaggeredGrid& staggered_grid = (*scene)->test_grid.grid;
  EXPECT_EQ(staggered_grid.counts().cell_blocks, 1U);
  EXPECT_EQ(staggered_grid.counts().active_cells, 64U);
  const CellGeometry* cells = (*scene)->geometry.cells->data();
  for (std::size_t place = 0; place < 64; ++place) {
    EXPECT_EQ(cells[place].content, CellContent::kLiquid);
  }
  const auto& velocity = (*scene)->arrays.velocity_before_pressure;
  for (std::uint32_t place = 0; place < grid::kFacePlacesPerBlock; ++place) {
    const double expected =
        grid::ToAxis(grid::FacePlaceIndex{place}) == Axis::kZ ? -kEquationGravity * kEquationStepDuration : 0.0;
    EXPECT_EQ(velocity.data()[place], expected);
  }
  // A column of 3 layers has its own height: 0.15 m.
  const auto three = BuildHydrostaticColumn(RunOn::kCpu, 3);
  ASSERT_TRUE(three.has_value());
  EXPECT_EQ((*three)->test_grid.grid.counts().active_cells, 48U);
}

TEST(BuildEquationSceneArrays, FreshArrays_HoldTheListedValuesAndWireTheInputs) {
  const auto built_grid = BuildBoxGrid(RunOn::kCpu, {}, 0.1, {.x = 4, .y = 4, .z = 4});
  ASSERT_TRUE(built_grid.has_value());
  auto arrays = BuildEquationSceneArrays(built_grid->grid);
  ASSERT_TRUE(arrays.has_value());
  for (std::size_t place = 0; place < 64; ++place) {
    EXPECT_EQ(arrays->mixture_density.data()[place], kEquationDensity);
    EXPECT_EQ(arrays->bulk_stiffness.data()[place], std::numeric_limits<double>::infinity());
    EXPECT_EQ(arrays->carried_pressure.data()[place], 0.0);
    EXPECT_EQ(arrays->added_volume_rate.data()[place], 0.0);
  }
  for (std::size_t place = 0; place < 240; ++place) {
    EXPECT_EQ(arrays->velocity_before_pressure.data()[place], 0.0);
  }
  EXPECT_EQ(arrays->velocity_before_pressure.grid_version().value, built_grid->grid.version().value);
  EXPECT_EQ(arrays->mixture_density.block_count(), 1U);
  arrays->material_boundaries.push_back({.face_piece_index = {.value = 5}, .low_share = 0.5});
  arrays->lightest_density = 321.0;
  arrays->surface_tension_with_air = 0.07;
  const auto snapshot = BuildEmptySnapshot(built_grid->grid, 1e-3, 3);
  ASSERT_TRUE(snapshot.has_value());
  const EquationInputs inputs = arrays->inputs(built_grid->grid, snapshot->snapshot());
  EXPECT_EQ(inputs.grid, &built_grid->grid);
  EXPECT_EQ(inputs.blocks.block_count, 1U);
  EXPECT_EQ(inputs.geometry.step_try, 3U);
  EXPECT_EQ(inputs.velocity_before_pressure, &arrays->velocity_before_pressure);
  EXPECT_EQ(inputs.mixture_density, &arrays->mixture_density);
  EXPECT_EQ(inputs.bulk_stiffness, &arrays->bulk_stiffness);
  EXPECT_EQ(inputs.carried_pressure, &arrays->carried_pressure);
  EXPECT_EQ(inputs.added_volume_rate, &arrays->added_volume_rate);
  EXPECT_EQ(inputs.material_boundaries.size(), 1U);
  EXPECT_EQ(inputs.lightest_density, 321.0);
  EXPECT_EQ(inputs.surface_tension_with_air, 0.07);
  EXPECT_EQ(inputs.air_pockets, nullptr);
  EXPECT_EQ(inputs.gas_pressure_above_atmosphere, nullptr);
  EXPECT_TRUE(inputs.blocking_material_faces.empty());
  EXPECT_TRUE(inputs.sealed_gas_blobs.empty());
}

TEST(BuildTurnedBoxInertia, IsTheBoxOfTheFreeSolidTests) {
  const FreeSolidInertia box = BuildTurnedBoxInertia();
  EXPECT_EQ(box.mass, 0.5);
  EXPECT_EQ(box.inertia_at_start.xz, 0.0);
  EXPECT_EQ(box.inertia_at_start.zz, 1.2e-3);
  EXPECT_NEAR(box.inertia_at_start.xy, box.inertia_at_start.yx, 1e-18);
  // The trace is turned by no rotation: 8.3333e-4 + 1.0e-3 + 1.2e-3.
  const double trace = box.inertia_at_start.xx + box.inertia_at_start.yy + box.inertia_at_start.zz;
  EXPECT_NEAR(trace, 8.3333e-4 + 1.0e-3 + 1.2e-3, 1e-15);
}

// ---- A material layer in the solid field ----

// The context of the layer scene: water to `water_top_height` over a solid half space below `layer_top_height`, all in
// m, and the velocity of the layer's top faces in m/s along +z.
struct LayerContext {
  double water_top_height = 0;
  double layer_top_height = 0;
  double layer_velocity = 0;
};

double ComputeDistanceBelowWaterOfLayerScene(Vec3 position, const void* context) {
  return position.z - static_cast<const LayerContext*>(context)->water_top_height;
}

double ComputeDistanceToLayerHalfSpace(Vec3 position, const void* context) {
  return position.z - static_cast<const LayerContext*>(context)->layer_top_height;
}

double ComputeLayerTopFaceVelocity(Vec3 face_position, Axis axis, const void* context) {
  const LayerContext& layer = *static_cast<const LayerContext*>(context);
  const bool is_top_face = axis == Axis::kZ && std::abs(face_position.z - layer.layer_top_height) < 1e-9;
  return is_top_face ? layer.layer_velocity : 0.0;
}

// A grid of 2 x 2 x 4 cells of 0.05 m: water from z 0.1 m to 0.2 m over a solid half space below z 0.1 m.
std::unique_ptr<EquationScene> BuildLayerScene(const LayerContext& layer, double layer_velocity_scale) {
  auto test_grid = BuildBoxGrid(RunOn::kCpu, {.x = 0.0, .y = 0.0, .z = 0.0}, 0.05, {.x = 2, .y = 2, .z = 4});
  EXPECT_TRUE(test_grid.has_value());
  if (!test_grid.has_value()) {
    return nullptr;
  }
  auto scene = BuildEquationSceneFromFunctions(
      std::move(*test_grid),
      {
          .distance_to_surface = ComputeDistanceBelowWaterOfLayerScene,
          .surface_context = &layer,
          .distance_to_solid = ComputeDistanceToLayerHalfSpace,
          .solid_normal_velocity = layer_velocity_scale > 0.0 ? ComputeLayerTopFaceVelocity : nullptr,
          .solid_context = &layer,
      },
      {.max_blocking_material_faces = 4}
  );
  EXPECT_TRUE(scene.has_value());
  return scene.has_value() ? std::move(*scene) : nullptr;
}

TEST(BuildBlockingMaterialFacesForTest, LiquidOverSolidLayer_ListsOneFaceForEachColumn) {
  const LayerContext layer = {.water_top_height = 0.2, .layer_top_height = 0.1, .layer_velocity = 0.0};
  const std::unique_ptr<EquationScene> scene = BuildLayerScene(layer, 0.0);
  ASSERT_NE(scene, nullptr);
  const grid::StaggeredGrid& staggered_grid = scene->test_grid.grid;
  const std::vector<BlockingMaterialFace> faces =
      BuildBlockingMaterialFacesForTest(staggered_grid, scene->geometry, 0.0375, -0.25);
  ASSERT_EQ(faces.size(), 4U);
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  std::uint32_t previous_piece = 0;
  for (std::size_t index = 0; index < faces.size(); ++index) {
    const BlockingMaterialFace& face = faces[index];
    if (index > 0) {
      EXPECT_GT(face.face_piece_index.value, previous_piece);
    }
    previous_piece = face.face_piece_index.value;
    EXPECT_EQ(grid::ToAxis(face.face_piece_index), Axis::kZ);
    EXPECT_EQ(face.material_set, 0U);
    EXPECT_EQ(face.blocked_area, 0.05 * 0.05);
    EXPECT_EQ(face.face_mass, 0.0375);
    EXPECT_EQ(face.velocity_before_pressure, -0.25);
    EXPECT_EQ(face.coverage_volume_rate, 0.0);
    // The liquid is on the high end and the solid on the low end of the piece.
    const grid::CellPlaceIndex low = grid::FindCellLow(tables, face.face_piece_index);
    const grid::CellPlaceIndex high = grid::FindCellHigh(tables, face.face_piece_index);
    EXPECT_EQ(scene->geometry.cells->data()[low.value].content, CellContent::kSolid);
    EXPECT_EQ(scene->geometry.cells->data()[high.value].content, CellContent::kLiquid);
    EXPECT_EQ(scene->geometry.face_pieces->data()[face.face_piece_index.value].open_area, 0.0);
  }
}

// The distance to a solid half space above `layer_top_height`, used here as the layer's bottom plane, in m: negative
// above it.
double ComputeDistanceAboveLayerBottom(Vec3 position, const void* context) {
  return static_cast<const LayerContext*>(context)->layer_top_height - position.z;
}

TEST(BuildBlockingMaterialFacesForTest, LiquidUnderSolidLayer_ListsOneFaceForEachColumn) {
  // A grid of 2 x 2 x 4 cells of 0.05 m: water below z 0.1 m under a solid half space above z 0.1 m. Here
  // `layer_top_height` is the height of the layer's bottom plane, in m.
  const LayerContext layer = {.water_top_height = 0.1, .layer_top_height = 0.1, .layer_velocity = 0.0};
  auto test_grid = BuildBoxGrid(RunOn::kCpu, {.x = 0.0, .y = 0.0, .z = 0.0}, 0.05, {.x = 2, .y = 2, .z = 4});
  ASSERT_TRUE(test_grid.has_value());
  auto scene = BuildEquationSceneFromFunctions(
      std::move(*test_grid),
      {
          .distance_to_surface = ComputeDistanceBelowWaterOfLayerScene,
          .surface_context = &layer,
          .distance_to_solid = ComputeDistanceAboveLayerBottom,
          .solid_normal_velocity = nullptr,
          .solid_context = &layer,
      },
      {.max_blocking_material_faces = 4}
  );
  ASSERT_TRUE(scene.has_value());
  const grid::StaggeredGrid& staggered_grid = (*scene)->test_grid.grid;
  const std::vector<BlockingMaterialFace> faces =
      BuildBlockingMaterialFacesForTest(staggered_grid, (*scene)->geometry, 0.0375, 0.5);
  ASSERT_EQ(faces.size(), 4U);
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  for (const BlockingMaterialFace& face : faces) {
    EXPECT_EQ(grid::ToAxis(face.face_piece_index), Axis::kZ);
    EXPECT_EQ(face.blocked_area, 0.05 * 0.05);
    EXPECT_EQ(face.velocity_before_pressure, 0.5);
    // The liquid is on the low end and the solid on the high end of the piece.
    const grid::CellPlaceIndex low = grid::FindCellLow(tables, face.face_piece_index);
    const grid::CellPlaceIndex high = grid::FindCellHigh(tables, face.face_piece_index);
    EXPECT_EQ((*scene)->geometry.cells->data()[low.value].content, CellContent::kLiquid);
    EXPECT_EQ((*scene)->geometry.cells->data()[high.value].content, CellContent::kSolid);
    EXPECT_EQ((*scene)->geometry.face_pieces->data()[face.face_piece_index.value].open_area, 0.0);
  }
}

TEST(BuildBlockingMaterialFacesForTest, SceneWithNoLayer_ListsNoFace) {
  // The hydrostatic column has liquid beside walls only: its closed pieces lie on the grid's edge or are sideways.
  auto scene = BuildHydrostaticColumn(RunOn::kCpu, 2);
  ASSERT_TRUE(scene.has_value());
  EXPECT_TRUE(BuildBlockingMaterialFacesForTest((*scene)->test_grid.grid, (*scene)->geometry, 1.0, 0.0).empty());
}

TEST(BuildEquationSceneFromFunctions, SolidVelocity_BecomesTheSolidVolumeRateOfTheLayerPieces) {
  const LayerContext layer = {.water_top_height = 0.2, .layer_top_height = 0.1, .layer_velocity = 0.5};
  const std::unique_ptr<EquationScene> scene = BuildLayerScene(layer, 1.0);
  ASSERT_NE(scene, nullptr);
  const std::vector<BlockingMaterialFace> faces =
      BuildBlockingMaterialFacesForTest(scene->test_grid.grid, scene->geometry, 1.0, 0.0);
  ASSERT_EQ(faces.size(), 4U);
  for (const BlockingMaterialFace& face : faces) {
    // A solid face of 0.0025 m2 moving at 0.5 m/s pushes 0.00125 m3/s along +z.
    EXPECT_NEAR(scene->geometry.face_pieces->data()[face.face_piece_index.value].solid_volume_rate, 0.00125, 1e-15);
  }
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::pressure
