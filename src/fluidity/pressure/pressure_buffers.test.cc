#include "fluidity/pressure/pressure_buffers.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <string_view>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/check_can_run_on.h"
#include "fluidity/base/memory_count.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_memory_estimate.h"
#include "fluidity/pressure/solve_batches.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

// 10 cell blocks: 640 cells, 2,400 face pieces, 1,250 corners.
BufferSizes BuildTenBlockSizes(bool has_viscous_ingredient) {
  return {
      .max_cells = 640,
      .max_face_pieces = 2400,
      .max_corners = 1250,
      .max_air_pockets = 8,
      .max_free_solids = 3,
      .max_free_solid_pushes = 20,
      .max_boundary_materials = 2,
      .has_viscous_ingredient = has_viscous_ingredient,
      .size_level_count = grid::kMaxSizeLevels,
  };
}

MemoryCounts BuildTenBlockCounts() {
  return {.cell_blocks = 10, .cell_places = 640, .face_places = 2400, .corner_places = 1250, .particles = 0};
}

// The bytes of `buffer`, not rounded.
template <BufferValue Value>
std::uint64_t ComputeBufferByteCount(const Buffer<Value>& buffer) {
  return std::uint64_t{buffer.size()} * sizeof(Value);
}

// The bytes of every copy in `buffers`, not rounded.
template <BufferValue Value>
std::uint64_t ComputeBufferByteCount(const std::vector<Buffer<Value>>& buffers) {
  std::uint64_t byte_count = 0;
  for (const Buffer<Value>& buffer : buffers) {
    byte_count += ComputeBufferByteCount(buffer);
  }
  return byte_count;
}

// The bytes of every array of `arrays`, one per entry of the memory estimate and in its order, the two viscous arrays
// only when `has_viscous_ingredient` and the five GPU-only ladder arrays and the two GPU-only solve records only when
// `run_on` is the GPU. The sum and order buffers are their held bytes.
std::vector<std::uint64_t> BuildArrayBytes(const PressureArrays& arrays, bool has_viscous_ingredient, RunOn run_on) {
  std::vector<std::uint64_t> bytes = {
      ComputeBufferByteCount(arrays.corner_distance_to_liquid),
      ComputeBufferByteCount(arrays.corner_distance_to_solid),
      ComputeBufferByteCount(arrays.one_material_corner_distances),
      ComputeBufferByteCount(arrays.one_material_centre_distances),
      ComputeBufferByteCount(arrays.one_material_curvature_point_distances),
      ComputeBufferByteCount(arrays.one_material_cell_liquid_moments),
      ComputeBufferByteCount(arrays.cell_geometry.buffer()),
      ComputeBufferByteCount(arrays.centre_distance),
      ComputeBufferByteCount(arrays.curvature_point_distances),
      ComputeBufferByteCount(arrays.cell_liquid_moments),
      ComputeBufferByteCount(arrays.curvature_cell_destinations),
      ComputeBufferByteCount(arrays.curvature_cell_order),
      ComputeBufferByteCount(arrays.curvature_group_starts),
      ComputeBufferByteCount(arrays.face_piece_geometry.buffer()),
  };
  if (has_viscous_ingredient) {
    bytes.push_back(ComputeBufferByteCount(arrays.cell_eighths.buffer()));
    bytes.push_back(ComputeBufferByteCount(arrays.face_piece_centres.buffer()));
  }
  bytes.push_back(ComputeBufferByteCount(arrays.material_boundaries));
  bytes.push_back(ComputeBufferByteCount(arrays.crossed_piece_destinations));
  bytes.push_back(ComputeBufferByteCount(arrays.crossed_piece_order));
  bytes.push_back(ComputeBufferByteCount(arrays.crossed_group_starts));
  bytes.push_back(ComputeBufferByteCount(arrays.cell_equations));
  bytes.push_back(ComputeBufferByteCount(arrays.equation_of_cell));
  bytes.push_back(ComputeBufferByteCount(arrays.first_equation_of_block));
  bytes.push_back(ComputeBufferByteCount(arrays.connections));
  bytes.push_back(ComputeBufferByteCount(arrays.connection_offsets));
  bytes.push_back(ComputeBufferByteCount(arrays.connection_pairs));
  bytes.push_back(ComputeBufferByteCount(arrays.connection_flags));
  bytes.push_back(ComputeBufferByteCount(arrays.equation_blob_destinations));
  bytes.push_back(ComputeBufferByteCount(arrays.equation_blob_order));
  bytes.push_back(ComputeBufferByteCount(arrays.ladder_own_weights));
  bytes.push_back(ComputeBufferByteCount(arrays.ladder_connection_weights));
  bytes.push_back(ComputeBufferByteCount(arrays.ladder_connection_ends));
  bytes.push_back(ComputeBufferByteCount(arrays.ladder_member_lists));
  bytes.push_back(ComputeBufferByteCount(arrays.ladder_coarse_cell_of_cell));
  bytes.push_back(ComputeBufferByteCount(arrays.ladder_blob_ends));
  bytes.push_back(ComputeBufferByteCount(arrays.ladder_terminal_cells));
  bytes.push_back(ComputeBufferByteCount(arrays.ladder_corrections));
  bytes.push_back(ComputeBufferByteCount(arrays.ladder_errors));
  if (run_on == RunOn::kGpu) {
    bytes.push_back(ComputeBufferByteCount(arrays.ladder_high_end_lists));
    bytes.push_back(ComputeBufferByteCount(arrays.ladder_high_end_starts));
    bytes.push_back(ComputeBufferByteCount(arrays.ladder_scan));
    bytes.push_back(ComputeBufferByteCount(arrays.ladder_rung_table));
    bytes.push_back(ComputeBufferByteCount(arrays.ladder_launch_state));
  }
  bytes.push_back(ComputeBufferByteCount(arrays.direct_solve_factors));
  bytes.push_back(ComputeBufferByteCount(arrays.solve_vectors));
  bytes.push_back(ComputeBufferByteCount(arrays.blob_labels));
  bytes.push_back(ComputeBufferByteCount(arrays.blobs));
  bytes.push_back(ComputeBufferByteCount(arrays.block_partials));
  bytes.push_back(ComputeBufferByteCount(arrays.first_partial_of_group));
  bytes.push_back(ComputeBufferByteCount(arrays.group_totals));
  bytes.push_back(ComputeBufferByteCount(arrays.air_pocket_keys));
  bytes.push_back(ComputeBufferByteCount(arrays.air_pocket_order));
  bytes.push_back(ComputeBufferByteCount(arrays.air_pocket_fields));
  bytes.push_back(ComputeBufferByteCount(arrays.air_pocket_old_fields));
  bytes.push_back(ComputeBufferByteCount(arrays.guided_inverse_masses));
  bytes.push_back(ComputeBufferByteCount(arrays.free_solid_push_sums));
  bytes.push_back(ComputeBufferByteCount(arrays.progress_record));
  // The coupling arrays: in the estimate only for a limit that is not 0, so an array that has items stands for it.
  if (arrays.blocking_material_faces.size() != 0) {
    bytes.push_back(ComputeBufferByteCount(arrays.blocking_material_faces));
    bytes.push_back(ComputeBufferByteCount(arrays.blocking_material_face_coefficients));
    bytes.push_back(ComputeBufferByteCount(arrays.blocking_material_list_end_equations));
    bytes.push_back(ComputeBufferByteCount(arrays.blocking_material_list_end_flows));
    bytes.push_back(ComputeBufferByteCount(arrays.blocking_material_ladder_pair_ends));
    bytes.push_back(ComputeBufferByteCount(arrays.blocking_material_ladder_pair_weights));
  }
  if (arrays.sealed_gas_blobs.size() != 0) {
    bytes.push_back(ComputeBufferByteCount(arrays.sealed_gas_blobs));
    bytes.push_back(ComputeBufferByteCount(arrays.sealed_gas_divisors));
    bytes.push_back(ComputeBufferByteCount(arrays.sealed_gas_right_sides));
    bytes.push_back(ComputeBufferByteCount(arrays.sealed_gas_blob_sums));
    bytes.push_back(ComputeBufferByteCount(arrays.blob_of_connection));
  }
  if (run_on == RunOn::kGpu) {
    bytes.push_back(ComputeBufferByteCount(arrays.solve_scalars));
    bytes.push_back(ComputeBufferByteCount(arrays.solve_launch_state));
  }
  bytes.push_back(arrays.sum_buffers.has_value() ? arrays.sum_buffers->byte_count() : 0);
  bytes.push_back(arrays.order_buffers.has_value() ? arrays.order_buffers->byte_count() : 0);
  return bytes;
}

// The unrounded bytes of each entry of the estimate at ten blocks: count x bytes_each x copies.
std::vector<std::uint64_t> BuildEntryBytes(const std::vector<MemoryEstimateEntry>& estimate) {
  std::vector<std::uint64_t> bytes;
  for (const MemoryEstimateEntry& entry : estimate) {
    const std::vector<MemoryEstimateEntry> one_entry = {entry};
    bytes.push_back(ComputeMemoryBytes(one_entry, BuildTenBlockCounts()));
  }
  return bytes;
}

// A CPU block of `byte_count` bytes. A failure to build it fails the test and gives an unusable block, so the caller
// stops with ASSERT_TRUE(block.has_value()).
std::expected<RunMemory, BufferError> BuildCpuBlock(std::uint64_t byte_count) {
  return BuildRunMemory(RunOn::kCpu, static_cast<std::size_t>(byte_count));
}

// Checks that every entry of the estimate has its buffer, with the entry's bytes, in the entry's order.
void CheckEveryEntryHasItsBuffer(const PressureArrays& arrays, const BufferSizes& sizes) {
  const std::vector<MemoryEstimateEntry> estimate = BuildPressureMemoryEstimate(sizes, RunOn::kCpu);
  const std::vector<std::uint64_t> entry_bytes = BuildEntryBytes(estimate);
  const std::vector<std::uint64_t> array_bytes = BuildArrayBytes(arrays, sizes.has_viscous_ingredient, RunOn::kCpu);
  ASSERT_EQ(array_bytes.size(), estimate.size());
  for (std::size_t entry_index = 0; entry_index < estimate.size(); ++entry_index) {
    EXPECT_EQ(array_bytes[entry_index], entry_bytes[entry_index]) << estimate[entry_index].name;
  }
}

// One count of the hand list below: what an array holds and what the hand count says.
struct CountCheck {
  std::string_view name;
  std::uint64_t actual;
  std::uint64_t expected;
};

CountCheck BuildCountCheck(std::string_view name, std::uint64_t actual, std::uint64_t expected) {
  return {.name = name, .actual = actual, .expected = expected};
}

void CheckCounts(const std::vector<CountCheck>& checks) {
  for (const CountCheck& check : checks) {
    EXPECT_EQ(check.actual, check.expected) << check.name;
  }
}

// Hand counts at 640 cells, 2,400 face pieces, 1,250 corners, 2 boundary materials, 3 free solids: the geometry
// and equation arrays.
void CheckGeometryAndEquationCounts(const PressureArrays& arrays, bool has_viscous_ingredient) {
  CheckCounts({
      BuildCountCheck("corner distance to liquid", arrays.corner_distance_to_liquid.size(), 1250),
      BuildCountCheck("one-material corner distance copies", arrays.one_material_corner_distances.size(), 2),
      BuildCountCheck("last one-material corner distance", arrays.one_material_corner_distances[1].size(), 1250),
      BuildCountCheck("one-material centre distance copies", arrays.one_material_centre_distances.size(), 2),
      BuildCountCheck("last one-material centre distance", arrays.one_material_centre_distances[1].size(), 640),
      BuildCountCheck("one-material curvature record copies", arrays.one_material_curvature_point_distances.size(), 2),
      BuildCountCheck(
          "last one-material curvature records",
          arrays.one_material_curvature_point_distances[1].size(),
          640
      ),
      BuildCountCheck("one-material cell liquid moment copies", arrays.one_material_cell_liquid_moments.size(), 2),
      BuildCountCheck("last one-material cell liquid moments", arrays.one_material_cell_liquid_moments[1].size(), 640),
      BuildCountCheck("cell liquid moments", arrays.cell_liquid_moments.size(), 640),
      BuildCountCheck("cell geometry", arrays.cell_geometry.buffer().size(), 640),
      BuildCountCheck("curvature cell destinations", arrays.curvature_cell_destinations.size(), 640),
      BuildCountCheck("curvature cell order", arrays.curvature_cell_order.size(), 640),
      BuildCountCheck("curvature group starts", arrays.curvature_group_starts.size(), 3),
      BuildCountCheck("face piece geometry", arrays.face_piece_geometry.buffer().size(), 2400),
      BuildCountCheck("cell eighths", arrays.cell_eighths.buffer().size(), has_viscous_ingredient ? 640U : 0U),
      BuildCountCheck(
          "face piece centres",
          arrays.face_piece_centres.buffer().size(),
          has_viscous_ingredient ? 2400U : 0U
      ),
      BuildCountCheck("crossed piece destinations", arrays.crossed_piece_destinations.size(), 2400),
      BuildCountCheck("crossed piece order", arrays.crossed_piece_order.size(), 2400),
      BuildCountCheck("crossed group starts", arrays.crossed_group_starts.size(), 3),
      BuildCountCheck("first equation of block", arrays.first_equation_of_block.size(), 10),
      BuildCountCheck("connection offsets", arrays.connection_offsets.size(), 641),
      BuildCountCheck("connection pairs", arrays.connection_pairs.size(), 4800),
      BuildCountCheck("connection flags", arrays.connection_flags.size(), 2400),
      BuildCountCheck("equation blob destinations", arrays.equation_blob_destinations.size(), 640),
      BuildCountCheck("equation blob order", arrays.equation_blob_order.size(), 640),
  });
}

// The same hand counts for the ladder, the solve, the sums and the free solids.
void CheckLadderAndSolveCounts(const PressureArrays& arrays) {
  CheckCounts({
      BuildCountCheck("ladder own weights", arrays.ladder_own_weights.size(), 9850),
      BuildCountCheck("ladder connection weights", arrays.ladder_connection_weights.size(), 39150),
      BuildCountCheck("ladder connection ends", arrays.ladder_connection_ends.size(), 39150),
      BuildCountCheck("ladder member lists", arrays.ladder_member_lists.size(), 10490),
      BuildCountCheck("ladder coarse cell of cell", arrays.ladder_coarse_cell_of_cell.size(), 10490),
      BuildCountCheck("ladder blob ends", arrays.ladder_blob_ends.size(), 640),
      BuildCountCheck("ladder terminal cells", arrays.ladder_terminal_cells.size(), 640),
      BuildCountCheck("ladder corrections", arrays.ladder_corrections.size(), 10490),
      BuildCountCheck("ladder errors", arrays.ladder_errors.size(), 10490),
      // The GPU half's arrays are not built on the CPU.
      BuildCountCheck("ladder high end lists", arrays.ladder_high_end_lists.size(), 0),
      BuildCountCheck("ladder high end starts", arrays.ladder_high_end_starts.size(), 0),
      BuildCountCheck("ladder scan", arrays.ladder_scan.size(), 0),
      BuildCountCheck("ladder rung table", arrays.ladder_rung_table.size(), 0),
      BuildCountCheck("ladder launch state", arrays.ladder_launch_state.size(), 0),
      BuildCountCheck("direct-solve factors", arrays.direct_solve_factors.size(), 20480),
      BuildCountCheck("solve vector copies", arrays.solve_vectors.size(), kSolveVectorCount),
      BuildCountCheck("last solve vector", arrays.solve_vectors[kSolveVectorCount - 1].size(), 640),
      BuildCountCheck("block partials", arrays.block_partials.size(), 640),
      BuildCountCheck("first partial of group", arrays.first_partial_of_group.size(), 641),
      BuildCountCheck("group totals", arrays.group_totals.size(), 640),
      BuildCountCheck("air pocket fields", arrays.air_pocket_fields.size(), 8),
      BuildCountCheck("air pocket old fields", arrays.air_pocket_old_fields.size(), 8),
      BuildCountCheck("guided inverse masses", arrays.guided_inverse_masses.size(), 3),
      BuildCountCheck("free solid push sums", arrays.free_solid_push_sums.size(), 3),
      BuildCountCheck("progress record", arrays.progress_record.size(), 1),
      BuildCountCheck("solve scalars", arrays.solve_scalars.size(), 0),
      BuildCountCheck("solve launch state", arrays.solve_launch_state.size(), 0),
  });
}

// The working buffers of base: no sum bytes on the CPU, 4 * 2,400 + 8,192 order bytes.
void CheckWorkingBuffers(const PressureArrays& arrays) {
  ASSERT_TRUE(arrays.sum_buffers.has_value());
  ASSERT_TRUE(arrays.order_buffers.has_value());
  EXPECT_EQ(arrays.sum_buffers->byte_count(), 0U);
  EXPECT_EQ(arrays.sum_buffers->max_count(), 10U);
  EXPECT_EQ(arrays.order_buffers->byte_count(), (4U * 2400U) + 8192U);
  EXPECT_EQ(arrays.order_buffers->max_count(), 2400U);
}

// The marks start at 0, and the pieces come zeroed: the last item of the longest arrays reads 0.
void CheckMarksAndZeroedPieces(const PressureArrays& arrays) {
  EXPECT_EQ(arrays.geometry_step_try, 0U);
  EXPECT_EQ(arrays.equations_build_number, 0U);
  EXPECT_EQ(arrays.first_partial_of_group.data()[640], 0U);
  EXPECT_EQ(arrays.ladder_connection_weights.data()[39149], 0.0);
  EXPECT_EQ(arrays.group_totals.data()[639], 0.0);
}

// Builds the ten-block buffers on the CPU and checks them against the entries and the hand counts.
void CheckBuffersOnCpu(bool has_viscous_ingredient) {
  const BufferSizes sizes = BuildTenBlockSizes(has_viscous_ingredient);
  std::expected<RunMemory, BufferError> block = BuildCpuBlock(ComputeBufferBytes(sizes, RunOn::kCpu));
  ASSERT_TRUE(block.has_value());
  const std::expected<std::unique_ptr<PressureBuffers>, PressureFailure> built =
      BuildPressureBuffers(sizes, RunOn::kCpu, *block, *block);
  ASSERT_TRUE(built.has_value());
  EXPECT_EQ((*built)->run_on(), RunOn::kCpu);
  EXPECT_EQ((*built)->max_cells(), 640U);
  const PressureArrays& arrays = ToPressureArrays(**built);
  CheckEveryEntryHasItsBuffer(arrays, sizes);
  CheckGeometryAndEquationCounts(arrays, has_viscous_ingredient);
  CheckLadderAndSolveCounts(arrays);
  CheckWorkingBuffers(arrays);
  CheckMarksAndZeroedPieces(arrays);

  // One live piece for each array that holds bytes, and one more for each copy past the first of the five entries
  // with copies: 2 one-material corner distances, 2 one-material centre distances, 2 one-material curvature record
  // buffers, 2 one-material cell liquid moment buffers and the 7 solve vectors.
  std::size_t piece_count = 0;
  for (const std::uint64_t bytes : BuildArrayBytes(arrays, has_viscous_ingredient, RunOn::kCpu)) {
    piece_count += bytes > 0 ? 1 : 0;
  }
  constexpr std::size_t kExtraCopies = (2 - 1) + (2 - 1) + (2 - 1) + (2 - 1) + (kSolveVectorCount - 1);
  EXPECT_EQ(block->live_piece_count(), piece_count + kExtraCopies);
}

TEST(BuildPressureBuffers, OnCpu_WorkingBuffersMatchEntries) {
  CheckBuffersOnCpu(false);
  CheckBuffersOnCpu(true);
}

TEST(BuildPressureBuffers, BadLimits_AreBadInput) {
  const std::vector<BufferSizes> bad_sizes = [] {
    BufferSizes cells_off = BuildTenBlockSizes(false);
    cells_off.max_cells = 641;
    BufferSizes face_pieces_off = BuildTenBlockSizes(false);
    face_pieces_off.max_face_pieces = 2401;
    BufferSizes corners_off = BuildTenBlockSizes(false);
    corners_off.max_corners = 1249;
    // 9 blocks of cells with the face pieces and corners of 10.
    BufferSizes blocks_differ = BuildTenBlockSizes(false);
    blocks_differ.max_cells = 576;
    // The ladder is sized for the grid's size levels: 0 and more than the most are not size level counts.
    BufferSizes no_size_levels = BuildTenBlockSizes(false);
    no_size_levels.size_level_count = 0;
    BufferSizes too_many_size_levels = BuildTenBlockSizes(false);
    too_many_size_levels.size_level_count = static_cast<std::uint32_t>(grid::kMaxSizeLevels) + 1U;
    return std::vector<BufferSizes>{
        cells_off,
        face_pieces_off,
        corners_off,
        blocks_differ,
        no_size_levels,
        too_many_size_levels,
    };
  }();
  for (const BufferSizes& sizes : bad_sizes) {
    std::expected<RunMemory, BufferError> block = BuildCpuBlock(1U << 20U);
    ASSERT_TRUE(block.has_value());
    const std::expected<std::unique_ptr<PressureBuffers>, PressureFailure> built =
        BuildPressureBuffers(sizes, RunOn::kCpu, *block, *block);
    ASSERT_FALSE(built.has_value());
    EXPECT_EQ(built.error().error, PressureError::kBadInput);
    EXPECT_EQ(block->handed_out_bytes(), 0U);
  }
}

TEST(BuildPressureBuffers, GpuWithoutAGpu_IsRunOnCallFailedBeforeBadInput) {
  if (CheckCanRunOn(RunOn::kGpu).has_value()) {
    GTEST_SKIP() << "this machine has a GPU";
  }
  // The sizes are bad as well, so the error also tells which check comes first.
  BufferSizes sizes = BuildTenBlockSizes(false);
  sizes.max_cells = 641;
  std::expected<RunMemory, BufferError> block = BuildCpuBlock(1U << 20U);
  ASSERT_TRUE(block.has_value());
  const std::expected<std::unique_ptr<PressureBuffers>, PressureFailure> built =
      BuildPressureBuffers(sizes, RunOn::kGpu, *block, *block);
  ASSERT_FALSE(built.has_value());
  EXPECT_EQ(built.error().error, PressureError::kRunOnCallFailed);
  EXPECT_EQ(block->handed_out_bytes(), 0U);
}

// The CPU block of a CPU run is the same object, passed twice.
void CheckOneBlockHandsOutTheEstimate(const BufferSizes& sizes, std::uint64_t run_on_bytes) {
  std::expected<RunMemory, BufferError> one_block = BuildCpuBlock(run_on_bytes);
  ASSERT_TRUE(one_block.has_value());
  ASSERT_TRUE(BuildPressureBuffers(sizes, RunOn::kCpu, *one_block, *one_block).has_value());
  EXPECT_EQ(one_block->handed_out_bytes(), run_on_bytes);
  EXPECT_EQ(one_block->unused_bytes(), 0U);
}

// Two blocks: the CPU block takes nothing in one piece.
void CheckTwoBlocksHandOutTheEstimate(const BufferSizes& sizes, std::uint64_t run_on_bytes) {
  std::expected<RunMemory, BufferError> run_block = BuildCpuBlock(run_on_bytes);
  std::expected<RunMemory, BufferError> cpu_block = BuildCpuBlock(256);
  ASSERT_TRUE(run_block.has_value());
  ASSERT_TRUE(cpu_block.has_value());
  ASSERT_TRUE(BuildPressureBuffers(sizes, RunOn::kCpu, *run_block, *cpu_block).has_value());
  EXPECT_EQ(run_block->handed_out_bytes(), run_on_bytes);
  EXPECT_EQ(run_block->unused_bytes(), 0U);
  EXPECT_EQ(cpu_block->handed_out_bytes(), 0U);
}

// One piece: every entry is kRunOn, so one block of the estimate's bytes ends full, whether it is passed once for
// both memories (a CPU run) or beside an almost empty CPU block, which takes nothing.
void CheckHandedOutBytesAreTheEstimate(bool has_viscous_ingredient) {
  const BufferSizes sizes = BuildTenBlockSizes(has_viscous_ingredient);
  const std::vector<MemoryEstimateEntry> estimate = BuildPressureMemoryEstimate(sizes, RunOn::kCpu);
  const std::uint64_t run_on_bytes = ComputeRunMemoryBytes(estimate, BuildTenBlockCounts(), MemoryWhere::kRunOn);
  ASSERT_GT(run_on_bytes, 0U);
  ASSERT_EQ(ComputeRunMemoryBytes(estimate, BuildTenBlockCounts(), MemoryWhere::kCpu), 0U);
  ASSERT_EQ(ComputeBufferBytes(sizes, RunOn::kCpu), run_on_bytes);
  CheckOneBlockHandsOutTheEstimate(sizes, run_on_bytes);
  CheckTwoBlocksHandOutTheEstimate(sizes, run_on_bytes);
}

// With no boundary materials and no free solids, five entries (the three one-material entries have no copy, the two
// free-solid entries no item) take no piece.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each EXPECT_ macro expands to a branch.
void CheckEmptyEntriesTakeNoPiece() {
  BufferSizes sizes = BuildTenBlockSizes(false);
  sizes.max_boundary_materials = 0;
  sizes.max_free_solids = 0;
  const std::uint64_t bytes = ComputeBufferBytes(sizes, RunOn::kCpu);
  std::expected<RunMemory, BufferError> block = BuildCpuBlock(bytes);
  ASSERT_TRUE(block.has_value());
  const std::expected<std::unique_ptr<PressureBuffers>, PressureFailure> built =
      BuildPressureBuffers(sizes, RunOn::kCpu, *block, *block);
  ASSERT_TRUE(built.has_value());
  EXPECT_EQ(block->handed_out_bytes(), bytes);
  const PressureArrays& arrays = ToPressureArrays(**built);
  EXPECT_TRUE(arrays.one_material_corner_distances.empty());
  EXPECT_TRUE(arrays.one_material_curvature_point_distances.empty());
  EXPECT_TRUE(arrays.one_material_cell_liquid_moments.empty());
  EXPECT_EQ(arrays.guided_inverse_masses.size(), 0U);
}

TEST(BuildPressureBuffers, PushLimit_IsKeptWithTheArraysAndCostsNothingOnTheCpu) {
  BufferSizes sizes = BuildTenBlockSizes(false);
  sizes.max_free_solid_pushes = 17;
  const std::uint64_t bytes = ComputeBufferBytes(sizes, RunOn::kCpu);
  std::expected<RunMemory, BufferError> block = BuildCpuBlock(bytes);
  ASSERT_TRUE(block.has_value());
  const std::expected<std::unique_ptr<PressureBuffers>, PressureFailure> built =
      BuildPressureBuffers(sizes, RunOn::kCpu, *block, *block);
  ASSERT_TRUE(built.has_value());
  const PressureArrays& arrays = ToPressureArrays(**built);
  EXPECT_EQ(arrays.max_free_solid_pushes, 17U);
  // The free solids' arrays of the solve are in the GPU estimate only.
  EXPECT_EQ(arrays.free_solid_pushes.size(), 0U);
  EXPECT_EQ(arrays.free_solid_term_record.size(), 0U);
  BufferSizes more = sizes;
  more.max_free_solid_pushes = 1000;
  EXPECT_EQ(ComputeBufferBytes(more, RunOn::kCpu), bytes);
}

TEST(BuildPressureBuffers, CouplingLimits_BuildTheirArrays_HandOutTheEstimate) {
  BufferSizes sizes = BuildTenBlockSizes(false);
  sizes.max_blocking_material_faces = 100;
  sizes.max_sealed_gas_blobs = 4;
  std::expected<RunMemory, BufferError> block = BuildCpuBlock(ComputeBufferBytes(sizes, RunOn::kCpu));
  ASSERT_TRUE(block.has_value());
  const std::expected<std::unique_ptr<PressureBuffers>, PressureFailure> built =
      BuildPressureBuffers(sizes, RunOn::kCpu, *block, *block);
  ASSERT_TRUE(built.has_value());
  const PressureArrays& arrays = ToPressureArrays(**built);
  EXPECT_EQ(arrays.blocking_material_faces.size(), 100U);
  EXPECT_EQ(arrays.blocking_material_list_end_equations.size(), 2U);
  EXPECT_EQ(arrays.blocking_material_list_end_flows.size(), 2U);
  EXPECT_EQ(arrays.blocking_material_ladder_pair_ends.size(), 2U);
  EXPECT_EQ(arrays.blocking_material_ladder_pair_weights.size(), 100U);
  EXPECT_EQ(arrays.sealed_gas_divisors.size(), 4U);
  EXPECT_EQ(arrays.sealed_gas_blobs.size(), 4U);
  EXPECT_EQ(arrays.blob_of_connection.size(), 2400U);
  CheckEveryEntryHasItsBuffer(arrays, sizes);
  // The arrays of the batched labels exist only in the batched layout.
  EXPECT_EQ(arrays.final_labels.size(), 0U);
  EXPECT_EQ(arrays.label_joins.size(), 0U);
  EXPECT_EQ(block->handed_out_bytes(), ComputeBufferBytes(sizes, RunOn::kCpu));
  EXPECT_EQ(block->unused_bytes(), 0U);
}

// The ten-block sizes with every flag on and a loaded piece of 4 blocks: the batched layout.
BufferSizes BuildBatchedTenBlockSizes() {
  BufferSizes sizes = BuildTenBlockSizes(true);
  sizes.max_blocking_material_faces = 100;
  sizes.max_sealed_gas_blobs = 4;
  sizes.max_loaded_blocks = 4;
  return sizes;
}

// The batched layout in one CPU block of exactly the bytes of both kinds of entries, passed as both blocks (a CPU run):
// the block ends full, and the streamed arrays exist twice, at the limits and at the loaded piece's size.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each EXPECT_ macro expands to a branch.
void CheckBatchedHandsOutTheEstimate() {
  const BufferSizes sizes = BuildBatchedTenBlockSizes();
  const std::vector<MemoryEstimateEntry> estimate = BuildPressureMemoryEstimate(sizes, RunOn::kCpu);
  const MemoryCounts counts = BuildTenBlockCounts();
  const std::uint64_t run_on_bytes = ComputeRunMemoryBytes(estimate, counts, MemoryWhere::kRunOn);
  const std::uint64_t cpu_bytes = ComputeRunMemoryBytes(estimate, counts, MemoryWhere::kCpu);
  ASSERT_GT(run_on_bytes, 0U);
  ASSERT_GT(cpu_bytes, 0U);
  std::expected<RunMemory, BufferError> block = BuildCpuBlock(run_on_bytes + cpu_bytes);
  ASSERT_TRUE(block.has_value());
  const std::expected<std::unique_ptr<PressureBuffers>, PressureFailure> built =
      BuildPressureBuffers(sizes, RunOn::kCpu, *block, *block);
  ASSERT_TRUE(built.has_value());
  EXPECT_EQ(block->handed_out_bytes(), block->reserved_bytes());
  EXPECT_EQ(block->handed_out_bytes(), ComputeBufferBytes(sizes, RunOn::kCpu));

  const PressureArrays& arrays = ToPressureArrays(**built);
  EXPECT_EQ(arrays.cell_equations.size(), 640U);
  EXPECT_EQ(arrays.connections.size(), 2400U);
  EXPECT_EQ(arrays.cell_geometry.buffer().size(), 640U);
  EXPECT_EQ(arrays.direct_solve_factors.size(), 4U * 640U);
  PressureArrays* const loaded = FindLoadedPressureArrays(**built);
  ASSERT_NE(loaded, nullptr);
  EXPECT_EQ(loaded->cell_equations.size(), 256U);
  EXPECT_EQ(loaded->equation_of_cell.size(), 256U);
  EXPECT_EQ(loaded->connections.size(), 960U);
  EXPECT_EQ(loaded->blob_of_connection.size(), 960U);
  ASSERT_EQ(loaded->solve_vectors.size(), kSolveVectorCount);
  EXPECT_EQ(loaded->solve_vectors.front().size(), 256U);
  EXPECT_EQ(loaded->one_material_cell_liquid_moments.size(), 2U);
  // The label working buffer and the connection lists are streamed: whole at the limits, loaded-sized in the twins.
  EXPECT_EQ(arrays.blob_labels.size(), 640U);
  EXPECT_EQ(loaded->blob_labels.size(), 256U);
  EXPECT_EQ(arrays.connection_offsets.size(), 641U);
  EXPECT_EQ(loaded->connection_offsets.size(), (4U * 64U) + 1U);
  EXPECT_EQ(arrays.connection_pairs.size(), 2U * 2400U);
  EXPECT_EQ(loaded->connection_pairs.size(), 2U * 4U * 240U);
  // The arrays of the batched labels are whole, in CPU memory, and have no loaded twin: the final labels hold one label
  // for each cell place and the joins one entry for each of the 4 * 64 cell places of the loaded piece.
  EXPECT_EQ(arrays.final_labels.size(), 640U);
  EXPECT_EQ(arrays.label_joins.size(), 4U * 64U);
  EXPECT_EQ(arrays.final_labels.run_on(), RunOn::kCpu);
  EXPECT_EQ(arrays.label_joins.run_on(), RunOn::kCpu);
  EXPECT_EQ(loaded->final_labels.size(), 0U);
  EXPECT_EQ(loaded->label_joins.size(), 0U);
  // The arrays kept whole have no loaded twin.
  EXPECT_EQ(loaded->cell_geometry.buffer().size(), 0U);
  EXPECT_EQ(loaded->blobs.size(), 0U);
  EXPECT_EQ(arrays.blobs.size(), 640U);
  EXPECT_EQ(loaded->ladder_own_weights.size(), 0U);
  EXPECT_EQ(loaded->order_buffers.has_value(), false);
  ASSERT_NE(FindSolveBatches(**built), nullptr);
  EXPECT_EQ(FindSolveBatches(**built)->max_loaded_blocks(), 4U);
  EXPECT_EQ(FindSolveBatches(**built)->max_cell_blocks(), 10U);
}

TEST(BuildPressureBuffers, IntoRunMemory_HandsOutExactlyTheEstimate) {
  CheckHandedOutBytesAreTheEstimate(false);
  CheckHandedOutBytesAreTheEstimate(true);
  CheckEmptyEntriesTakeNoPiece();
  CheckBatchedHandsOutTheEstimate();
}

TEST(BuildPressureBuffers, LoadedBlocksAboveMaxBlocks_IsBadInput) {
  BufferSizes sizes = BuildBatchedTenBlockSizes();
  sizes.max_loaded_blocks = 11;
  std::expected<RunMemory, BufferError> block = BuildCpuBlock(1U << 24U);
  ASSERT_TRUE(block.has_value());
  const std::expected<std::unique_ptr<PressureBuffers>, PressureFailure> built =
      BuildPressureBuffers(sizes, RunOn::kCpu, *block, *block);
  ASSERT_FALSE(built.has_value());
  EXPECT_EQ(built.error().error, PressureError::kBadInput);
  EXPECT_EQ(block->handed_out_bytes(), 0U);

  // As many loaded blocks as blocks is the most there is.
  sizes.max_loaded_blocks = 10;
  EXPECT_TRUE(BuildPressureBuffers(sizes, RunOn::kCpu, *block, *block).has_value());
}

TEST(BuildPressureBuffers, BatchedBuffers_ReportZeroAfterReset) {
  const BufferSizes sizes = BuildBatchedTenBlockSizes();
  std::expected<RunMemory, BufferError> block = BuildCpuBlock(ComputeBufferBytes(sizes, RunOn::kCpu));
  ASSERT_TRUE(block.has_value());
  std::expected<std::unique_ptr<PressureBuffers>, PressureFailure> built =
      BuildPressureBuffers(sizes, RunOn::kCpu, *block, *block);
  ASSERT_TRUE(built.has_value());
  EXPECT_EQ(ReadSolveCopyReport(**built)->batch_loads, 0U);

  // A column of 5 blocks, one in each layer: a range of one block loads 3.
  const std::expected<grid::TestGrid, grid::GridFailure> column =
      BuildTallBoxGrid(RunOn::kCpu, 0.1, {.x = 4, .y = 4, .z = 20});
  ASSERT_TRUE(column.has_value());
  SolveBatches* const batches = FindMutableSolveBatches(**built);
  ASSERT_NE(batches, nullptr);
  ASSERT_TRUE(ApplySolveBatches(column->grid, *batches).has_value());
  ASSERT_TRUE(LoadSolveBatch(nullptr, 0, *batches).has_value());
  const SolveCopyReport* const report = ReadSolveCopyReport(**built);
  ASSERT_NE(report, nullptr);
  EXPECT_EQ(report->batch_loads, 1U);
  EXPECT_EQ(report->sweep_count, 1U);
  EXPECT_GT(report->bytes_from_processor, 0U);

  ResetSolveCopyReport(**built);
  EXPECT_EQ(report->batch_loads, 0U);
  EXPECT_EQ(report->sweep_count, 0U);
  EXPECT_EQ(report->bytes_to_processor, 0U);
  EXPECT_EQ(report->bytes_from_processor, 0U);
  EXPECT_EQ(report->bytes_within_processor, 0U);
  EXPECT_EQ(report->copy_elapsed_seconds, 0.0);
}

TEST(BuildPressureBuffers, OnePieceBuffers_DoesNothing) {
  const BufferSizes sizes = BuildTenBlockSizes(false);
  std::expected<RunMemory, BufferError> block = BuildCpuBlock(ComputeBufferBytes(sizes, RunOn::kCpu));
  ASSERT_TRUE(block.has_value());
  std::expected<std::unique_ptr<PressureBuffers>, PressureFailure> built =
      BuildPressureBuffers(sizes, RunOn::kCpu, *block, *block);
  ASSERT_TRUE(built.has_value());
  EXPECT_EQ(FindSolveBatches(**built), nullptr);
  EXPECT_EQ(ReadSolveCopyReport(**built), nullptr);
  EXPECT_EQ(FindMutableSolveBatches(**built), nullptr);
  EXPECT_EQ(FindLoadedPressureArrays(**built), nullptr);
  ResetSolveCopyReport(**built);
  EXPECT_EQ(ReadSolveCopyReport(**built), nullptr);
}

TEST(BuildPressureBuffers, RunMemoryOneByteShort_IsOutOfMemory) {
  const BufferSizes sizes = BuildTenBlockSizes(false);
  const std::uint64_t bytes = ComputeBufferBytes(sizes, RunOn::kCpu);
  std::expected<RunMemory, BufferError> block = BuildCpuBlock(bytes - 1);
  ASSERT_TRUE(block.has_value());
  const std::expected<std::unique_ptr<PressureBuffers>, PressureFailure> built =
      BuildPressureBuffers(sizes, RunOn::kCpu, *block, *block);
  ASSERT_FALSE(built.has_value());
  EXPECT_EQ(built.error().error, PressureError::kOutOfMemory);
  // The last piece does not fit: the order buffers, 4 * 2,400 + 8,192 bytes asked. Earlier pieces stay counted.
  EXPECT_EQ(built.error().magnitude, 17792.0);
  EXPECT_EQ(block->handed_out_bytes(), bytes - 17920U);

  // A block that holds no piece fails at the first: 1,250 corner distances of 8 bytes.
  std::expected<RunMemory, BufferError> small_block = BuildCpuBlock(256);
  ASSERT_TRUE(small_block.has_value());
  const std::expected<std::unique_ptr<PressureBuffers>, PressureFailure> first_failed =
      BuildPressureBuffers(sizes, RunOn::kCpu, *small_block, *small_block);
  ASSERT_FALSE(first_failed.has_value());
  EXPECT_EQ(first_failed.error().error, PressureError::kOutOfMemory);
  EXPECT_EQ(first_failed.error().magnitude, 10000.0);
}

// The estimate of the ten-block sizes, changed by `change`, built into a block that holds the unchanged estimate.
PressureError
BuildFromChangedEstimateOf(const BufferSizes& sizes, void (*change)(std::vector<MemoryEstimateEntry>& estimate)) {
  std::vector<MemoryEstimateEntry> estimate = BuildPressureMemoryEstimate(sizes, RunOn::kCpu);
  change(estimate);
  std::expected<RunMemory, BufferError> block = BuildCpuBlock(ComputeBufferBytes(sizes, RunOn::kCpu));
  EXPECT_TRUE(block.has_value());
  if (!block.has_value()) {
    return PressureError::kNone;
  }
  const std::expected<std::unique_ptr<PressureBuffers>, PressureFailure> built =
      BuildPressureBuffersFromEstimate(sizes, RunOn::kCpu, *block, *block, estimate);
  return built.has_value() ? PressureError::kNone : built.error().error;
}

PressureError BuildFromChangedEstimate(void (*change)(std::vector<MemoryEstimateEntry>& estimate)) {
  return BuildFromChangedEstimateOf(BuildTenBlockSizes(false), change);
}

// The index of the entry named `name`, or the size of the estimate when there is none.
std::size_t FindEntryIndex(const std::vector<MemoryEstimateEntry>& estimate, std::string_view name) {
  for (std::size_t index = 0; index < estimate.size(); ++index) {
    if (estimate[index].name == name) {
      return index;
    }
  }
  ADD_FAILURE() << "no entry named " << name;
  return estimate.size();
}

// One change of the estimate that the builder must not accept, and what the change is.
using EstimateChange = void (*)(std::vector<MemoryEstimateEntry>& estimate);

void ApplyWrongBytesEach(std::vector<MemoryEstimateEntry>& estimate) {
  estimate[FindEntryIndex(estimate, "pressure: cell geometry")].bytes_each -= 1;
}

void ApplyExtraEntry(std::vector<MemoryEstimateEntry>& estimate) {
  estimate.push_back(estimate.front());
}

// An entry of no copies takes no bytes, so only the walk's end check can see it.
void ApplyExtraEntryOfNoBytes(std::vector<MemoryEstimateEntry>& estimate) {
  MemoryEstimateEntry extra_entry = estimate.front();
  extra_entry.copies = 0;
  estimate.push_back(extra_entry);
}

void ApplyMissingEntry(std::vector<MemoryEstimateEntry>& estimate) {
  const std::size_t index = FindEntryIndex(estimate, "pressure: block partials");
  estimate.erase(estimate.begin() + static_cast<std::ptrdiff_t>(index));
}

void ApplyMissingLastEntry(std::vector<MemoryEstimateEntry>& estimate) {
  estimate.pop_back();
}

void ApplySwappedEntries(std::vector<MemoryEstimateEntry>& estimate) {
  std::swap(
      estimate[FindEntryIndex(estimate, "pressure: group totals")],
      estimate[FindEntryIndex(estimate, "pressure: block partials")]
  );
}

void ApplyDriverStackEntry(std::vector<MemoryEstimateEntry>& estimate) {
  estimate[FindEntryIndex(estimate, "pressure: blobs")].where = MemoryWhere::kDriverStack;
}

void ApplyWrongOrderBufferBytes(std::vector<MemoryEstimateEntry>& estimate) {
  estimate[FindEntryIndex(estimate, "pressure: order buffers")].given_count += 1;
}

void ApplyTwoCopies(std::vector<MemoryEstimateEntry>& estimate) {
  estimate[FindEntryIndex(estimate, "pressure: group totals")].copies = 2;
}

void ApplyNoChange(std::vector<MemoryEstimateEntry>& /*estimate*/) {
}

// The index of the loaded twin of the entry named `name` in a batched estimate: the second entry of that name.
std::size_t FindTwinIndex(const std::vector<MemoryEstimateEntry>& estimate, std::string_view name) {
  const std::size_t limit_index = FindEntryIndex(estimate, name);
  for (std::size_t index = limit_index + 1; index < estimate.size(); ++index) {
    if (estimate[index].name == name) {
      return index;
    }
  }
  ADD_FAILURE() << "no twin of " << name;
  return estimate.size();
}

void ApplyExtraTwin(std::vector<MemoryEstimateEntry>& estimate) {
  estimate.push_back(estimate[FindTwinIndex(estimate, "pressure: blob labels")]);
}

void ApplyWrongTwinBytesEach(std::vector<MemoryEstimateEntry>& estimate) {
  estimate[FindTwinIndex(estimate, "pressure: connection pairs")].bytes_each -= 1;
}

void ApplyMissingSolveBatchesEntry(std::vector<MemoryEstimateEntry>& estimate) {
  estimate.pop_back();
}

void ApplyMissingLimitCopy(std::vector<MemoryEstimateEntry>& estimate) {
  estimate.erase(
      estimate.begin() + static_cast<std::ptrdiff_t>(FindEntryIndex(estimate, "pressure: connection offsets"))
  );
}

TEST(BuildPressureBuffers, PrivateForm_SizeMismatch_IsInternalFault) {
  // The unchanged estimate builds.
  EXPECT_EQ(BuildFromChangedEstimate(ApplyNoChange), PressureError::kNone);

  // Each change disagrees with the builder: a size of the stored element, an entry left over, an entry missing (in the
  // middle and at the end), two entries in the wrong order, an entry in neither block, a working-buffer entry whose
  // bytes are not base's, and an entry with two copies where the builder makes one buffer.
  const std::vector<EstimateChange> changes = {
      ApplyWrongBytesEach,
      ApplyExtraEntry,
      ApplyExtraEntryOfNoBytes,
      ApplyMissingEntry,
      ApplyMissingLastEntry,
      ApplySwappedEntries,
      ApplyDriverStackEntry,
      ApplyWrongOrderBufferBytes,
      ApplyTwoCopies,
  };
  for (const EstimateChange change : changes) {
    EXPECT_EQ(BuildFromChangedEstimate(change), PressureError::kInternalFault);
  }
}

// The batched layout's estimate, changed by `change`: a twin too many, a twin of the wrong item bytes, the last entry
// of the solve batches left out, and a streamed entry's limit copy left out. The batched walk checks the entries after
// the twins against the solve batches' own list, so each is a fault and none builds. A twin left out is not a fault the
// walk can see: a twin whose name is not next is read as an entry that is not streamed, so it has no twin.
TEST(BuildPressureBuffers, PrivateForm_BatchedEstimateMismatch_IsInternalFault) {
  const BufferSizes sizes = BuildBatchedTenBlockSizes();
  EXPECT_EQ(BuildFromChangedEstimateOf(sizes, ApplyNoChange), PressureError::kNone);
  const std::vector<EstimateChange> changes = {
      ApplyExtraTwin,
      ApplyWrongTwinBytesEach,
      ApplyMissingSolveBatchesEntry,
      ApplyMissingLimitCopy,
  };
  for (const EstimateChange change : changes) {
    EXPECT_EQ(BuildFromChangedEstimateOf(sizes, change), PressureError::kInternalFault);
  }
}

}  // namespace
}  // namespace fluidity::pressure
