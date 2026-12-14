// Functional test: the per-thread steps of the GPU copies of the solve batches, run as the GPU runs them, give what the
// CPU gives.
//
// The GPU half of a batched GPU run has two thin loops over shared steps (pressure/solve_batches_steps.h): the gather
// of one loaded value through the piece map (CopyLoadedValueBytesAt), which the GPU runs for a whole array that stays
// on the GPU, and the partial of one group inside one block (ComputeGroupPartialAt). This test replays each loop on the
// CPU, thread by thread, in launch order and in reverse, with the GPU's own number of threads (0) and with 7 threads
// that each take several items. It runs on the 64-block grid BuildTallBoxGrid(RunOn::kCpu, 0.1, {8, 8, 64}) cut into 4
// batches of 16 blocks, and compares each replayed gather, byte for byte, with the loaded array that WriteBatchValues
// writes on the CPU for the same batch (for the values of 1, 4 and 8 bytes) and with a gather written in this test that
// copies bytes by the piece map and no step of the header (for every value, the 80-byte CellConnection too, whose
// padding bytes the typed CPU copy need not keep), for every kind of place (64, 240, 125 and 1 values per block). The
// replayed partials are compared with a plain left-to-right sum written in this test, bit for
// bit, over member lists that are not in ascending place order.
//
// Which wrong GPU half each test rejects: a thread that reads the whole block of its own loaded block index instead of
// the one the piece map names (the identity map) gives other bytes in every batch but the first; a thread that copies
// fewer bytes than the value has, or the bytes of a neighbour value, gives other bytes in the 4, 8 and 80 byte kinds; a
// partial that adds its members in ascending place instead of the list's order, or that adds the members of the next
// partial, gives other bits.

#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/memory_count.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/grid/border_block_steps.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_piece.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/grid/testing/thread_replay.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/solve_batches.h"
#include "fluidity/pressure/solve_batches_steps.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

// The grid: 64 blocks, 4 in each of 16 layers. A loaded piece of 24 blocks holds a range of 16 blocks with the layer
// below and the layer above, so the cut has 4 batches.
constexpr std::uint32_t kBlockCount = 64;
constexpr std::uint32_t kMaxLoadedBlocks = 24;
constexpr std::uint32_t kBatchCount = 4;
constexpr std::array kOneWidth = {grid::BorderWidth::kTouchingCells};

// The threads of a replay: the GPU's own number (0), and 7, so that each thread takes several items.
constexpr std::size_t kSmallThreadCount = 7;

// The values per block of the four kinds of place the copies take: cell places, face places, corner places, blocks.
constexpr std::array<std::uint32_t, 4> kValuesPerBlockKinds = {64, 240, 125, 1};

// The four replays: both orders at the GPU's own thread count and at 7 threads.
constexpr std::array<grid::ReplayLaunch, 4> kLaunches = {
    grid::ReplayLaunch{.order = grid::LaunchOrder::kForward, .thread_count = 0},
    grid::ReplayLaunch{.order = grid::LaunchOrder::kReverse, .thread_count = 0},
    grid::ReplayLaunch{.order = grid::LaunchOrder::kForward, .thread_count = kSmallThreadCount},
    grid::ReplayLaunch{.order = grid::LaunchOrder::kReverse, .thread_count = kSmallThreadCount},
};

// The bytes of one RunMemory that holds the whole estimate: both kinds of memory, summed.
std::size_t ComputeBothKindsBytes(const std::vector<MemoryEstimateEntry>& estimate) {
  const MemoryCounts no_counts{};
  return ComputeRunMemoryBytes(estimate, no_counts, MemoryWhere::kRunOn)
      + ComputeRunMemoryBytes(estimate, no_counts, MemoryWhere::kCpu);
}

// The grid, the memory and the batches cut for it, as the copies test builds them.
struct CutScene {
  grid::TestGrid grid;
  RunMemory run_memory;
  std::unique_ptr<SolveBatches> batches;
};

std::unique_ptr<CutScene> BuildCutSceneOnce() {
  std::expected<grid::TestGrid, grid::GridFailure> tall_box =
      BuildTallBoxGrid(RunOn::kCpu, 0.1, {.x = 8, .y = 8, .z = 64});
  EXPECT_TRUE(tall_box.has_value());
  EXPECT_EQ(tall_box->grid.counts().cell_blocks, kBlockCount);
  const std::vector<MemoryEstimateEntry> estimate =
      BuildSolveBatchesMemoryEstimate(RunOn::kCpu, kBlockCount, kMaxLoadedBlocks);
  std::expected<RunMemory, BufferError> run_memory = BuildRunMemory(RunOn::kCpu, ComputeBothKindsBytes(estimate));
  EXPECT_TRUE(run_memory.has_value());
  auto scene = std::make_unique<CutScene>(
      CutScene{.grid = std::move(*tall_box), .run_memory = std::move(*run_memory), .batches = nullptr}
  );
  std::expected<SolveBatches, PressureFailure> built =
      BuildSolveBatches(RunOn::kCpu, kBlockCount, kMaxLoadedBlocks, kOneWidth, scene->run_memory, scene->run_memory);
  EXPECT_TRUE(built.has_value());
  scene->batches = std::make_unique<SolveBatches>(std::move(*built));
  EXPECT_TRUE(ApplySolveBatches(scene->grid.grid, *scene->batches).has_value());
  EXPECT_EQ(scene->batches->batch_count(), kBatchCount);
  return scene;
}

// The cut, built the first time a test asks and kept for the program: one cut costs about 0.5 s in the debug build.
CutScene& BuildSharedCutScene() {
  static const std::unique_ptr<CutScene> scene = BuildCutSceneOnce();
  return *scene;
}

// A whole array of `value_count` values whose bytes differ from block to block, by a fixed rule: byte i of the array is
// bits 20 to 27 of i * 2654435761 (a multiplicative hash). A pattern with a period of 256 bytes would make the blocks
// of 64 doubles identical, and then no wrong piece map would show. Typed as `Value` so the CPU copies it as that type.
template <BufferValue Value>
Buffer<Value> BuildPatternedValues(std::size_t value_count) {
  std::expected<Buffer<Value>, BufferError> built = BuildBuffer<Value>(RunOn::kCpu, value_count);
  EXPECT_TRUE(built.has_value());
  Buffer<Value> values = std::move(*built);
  auto* bytes = reinterpret_cast<std::uint8_t*>(values.data());
  for (std::size_t byte = 0; byte < value_count * sizeof(Value); ++byte) {
    bytes[byte] = static_cast<std::uint8_t>((byte * 2654435761ULL) >> 20U);
  }
  return values;
}

// The bytes of the first `value_count` values of `values`.
template <BufferValue Value>
std::vector<std::uint8_t> ReadBytes(const Buffer<Value>& values, std::size_t value_count) {
  std::vector<std::uint8_t> bytes(value_count * sizeof(Value), 0);
  if (value_count > 0) {
    std::memcpy(bytes.data(), values.data(), bytes.size());
  }
  return bytes;
}

// The piece map of the loaded batch as plain block indexes.
std::vector<std::uint32_t> ReadPieceMap(const grid::GridPiece& piece) {
  std::vector<std::uint32_t> piece_map;
  for (const grid::CellBlockIndex block : piece.block_in_whole_grid()) {
    piece_map.push_back(block.value);
  }
  return piece_map;
}

// What the gather launch writes, as the GPU half runs it: one thread for each loaded value, replayed over every thread
// of `launch`. The loaded bytes start as 0xAA, so a value that no thread writes stays visible.
template <BufferValue Value>
std::vector<std::uint8_t> ApplyGatherInReplay(
    const Buffer<Value>& whole,
    const std::vector<std::uint32_t>& piece_map,
    std::uint32_t values_per_block,
    grid::ReplayLaunch launch
) {
  const std::size_t loaded_value_count = piece_map.size() * values_per_block;
  std::vector<std::uint8_t> loaded_bytes(loaded_value_count * sizeof(Value), 0xAA);
  const auto* whole_bytes = reinterpret_cast<const std::uint8_t*>(whole.data());
  grid::ApplyEveryThreadOfLaunch(loaded_value_count, launch, [&](std::size_t loaded_value) {
    CopyLoadedValueBytesAt(
        whole_bytes,
        piece_map.data(),
        values_per_block,
        sizeof(Value),
        loaded_value,
        loaded_bytes.data()
    );
    return true;
  });
  return loaded_bytes;
}

// The loaded bytes by the rule of the header's example and nothing else: byte i of loaded value v of loaded block b is
// byte i of value v of whole block piece_map[b]. Written as a loop over blocks, so it shares no step with the replay.
template <BufferValue Value>
std::vector<std::uint8_t> ComputeBytesByBlock(
    const Buffer<Value>& whole,
    const std::vector<std::uint32_t>& piece_map,
    std::uint32_t values_per_block
) {
  const std::size_t block_bytes = std::size_t{values_per_block} * sizeof(Value);
  const auto* whole_bytes = reinterpret_cast<const std::uint8_t*>(whole.data());
  std::vector<std::uint8_t> loaded_bytes(piece_map.size() * block_bytes, 0);
  for (std::size_t loaded_block = 0; loaded_block < piece_map.size(); ++loaded_block) {
    std::memcpy(
        loaded_bytes.data() + (loaded_block * block_bytes),
        whole_bytes + (std::size_t{piece_map[loaded_block]} * block_bytes),
        block_bytes
    );
  }
  return loaded_bytes;
}

// Loads every batch, and for every launch compares the replayed gather of a patterned whole array of `Value` with the
// gather by block and, for a value without padding, with what WriteBatchValues writes on the CPU.
template <BufferValue Value>
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
void CheckGatherInEveryThreadOrder(std::uint32_t values_per_block) {
  CutScene& scene = BuildSharedCutScene();
  const Buffer<Value> whole = BuildPatternedValues<Value>(std::size_t{kBlockCount} * values_per_block);
  for (std::uint32_t batch = 0; batch < kBatchCount; ++batch) {
    ASSERT_TRUE(LoadSolveBatch(nullptr, batch, *scene.batches).has_value());
    const grid::GridPiece& piece = scene.batches->loaded_piece();
    std::expected<Buffer<Value>, BufferError> built =
        BuildBuffer<Value>(RunOn::kCpu, std::size_t{kMaxLoadedBlocks} * values_per_block);
    ASSERT_TRUE(built.has_value());
    Buffer<Value> loaded = std::move(*built);
    ASSERT_TRUE(WriteBatchValues(whole, values_per_block, *scene.batches, loaded).has_value());
    const std::vector<std::uint32_t> piece_map = ReadPieceMap(piece);
    ASSERT_EQ(piece_map.size(), piece.grid().counts().cell_blocks);
    const std::vector<std::uint8_t> expected_bytes = ComputeBytesByBlock(whole, piece_map, values_per_block);
    if constexpr (std::is_arithmetic_v<Value>) {
      EXPECT_TRUE(ReadBytes(loaded, piece_map.size() * values_per_block) == expected_bytes)
          << "batch " << batch << ", " << values_per_block << " values per block, " << sizeof(Value) << " bytes";
    }
    for (const grid::ReplayLaunch launch : kLaunches) {
      EXPECT_TRUE(ApplyGatherInReplay(whole, piece_map, values_per_block, launch) == expected_bytes)
          << "batch " << batch << ", " << values_per_block << " values per block, " << sizeof(Value)
          << " bytes per value, threads " << launch.thread_count;
    }
  }
}

TEST(CopyLoadedValueBytesAt, DoublesInEveryThreadOrder_EqualTheCpuGather) {
  for (const std::uint32_t values_per_block : kValuesPerBlockKinds) {
    CheckGatherInEveryThreadOrder<double>(values_per_block);
  }
}

TEST(CopyLoadedValueBytesAt, OneByteValuesInEveryThreadOrder_EqualTheCpuGather) {
  for (const std::uint32_t values_per_block : kValuesPerBlockKinds) {
    CheckGatherInEveryThreadOrder<std::uint8_t>(values_per_block);
  }
}

TEST(CopyLoadedValueBytesAt, FourByteValuesInEveryThreadOrder_EqualTheCpuGather) {
  for (const std::uint32_t values_per_block : kValuesPerBlockKinds) {
    CheckGatherInEveryThreadOrder<std::uint32_t>(values_per_block);
  }
}

// An 80-byte value is the largest that streams (a CellConnection): 240 of them are the face places of one block.
TEST(CopyLoadedValueBytesAt, EightyByteValuesInEveryThreadOrder_EqualTheGatherByBlock) {
  static_assert(sizeof(CellConnection) == 80);
  CheckGatherInEveryThreadOrder<CellConnection>(240);
  CheckGatherInEveryThreadOrder<CellConnection>(64);
}

// The mutant that the tests above must catch: a gather that takes the whole block of the loaded block's own index
// instead of the one the piece map names gives other bytes in every batch whose piece does not start at block 0.
TEST(CopyLoadedValueBytesAt, IdentityMapInsteadOfThePieceMap_GivesOtherBytes) {
  CutScene& scene = BuildSharedCutScene();
  const Buffer<double> whole = BuildPatternedValues<double>(std::size_t{kBlockCount} * 64);
  ASSERT_TRUE(LoadSolveBatch(nullptr, 2, *scene.batches).has_value());
  const std::vector<std::uint32_t> piece_map = ReadPieceMap(scene.batches->loaded_piece());
  std::vector<std::uint32_t> identity_map(piece_map.size(), 0);
  for (std::uint32_t loaded_block = 0; loaded_block < identity_map.size(); ++loaded_block) {
    identity_map[loaded_block] = loaded_block;
  }
  EXPECT_FALSE(
      ApplyGatherInReplay(whole, identity_map, 64, kLaunches[0])
      == ApplyGatherInReplay(whole, piece_map, 64, kLaunches[0])
  );
}

// The partial of every group-in-block, with the members of partial p in the list's order: partial p has
// 1 + (p * 5) % 9 members (1 to 9), the places of block p % 64 taken at stride 7 from place p % 11 (the order is not
// ascending once it wraps the block), and the values alternate between a large and a small magnitude so that the order
// of the additions shows in the bits.
struct GroupPartialCase {
  std::vector<double> values;
  std::vector<std::uint32_t> member_place;
  std::vector<std::uint32_t> first_entry_of_partial;
};

GroupPartialCase BuildGroupPartialCase() {
  constexpr std::uint32_t kPartialCount = 64;
  constexpr std::uint32_t kPlacesInBlock = 64;
  GroupPartialCase built;
  built.values = std::vector<double>(std::size_t{kPartialCount} * kPlacesInBlock, 0.0);
  for (std::size_t place = 0; place < built.values.size(); ++place) {
    const double sign = place % 2 == 0 ? 1.0 : -1.0;
    const double magnitude = place % 3 == 0 ? 1e16 : (1.0 + (static_cast<double>(place % 5) * 0.125));
    built.values[place] = sign * magnitude;
  }
  built.first_entry_of_partial.push_back(0);
  for (std::uint32_t partial = 0; partial < kPartialCount; ++partial) {
    const std::uint32_t member_count = 1 + ((partial * 5) % 9);
    for (std::uint32_t member = 0; member < member_count; ++member) {
      const std::uint32_t place_in_block = ((partial % 11) + (member * 7)) % kPlacesInBlock;
      built.member_place.push_back((partial * kPlacesInBlock) + place_in_block);
    }
    built.first_entry_of_partial.push_back(static_cast<std::uint32_t>(built.member_place.size()));
  }
  return built;
}

// The partial as the CPU sums it: left to right over the members in the list's order, one running sum from +0.0.
double ComputeSumInListOrder(const GroupPartialCase& partial_case, std::uint32_t partial) {
  double sum = 0.0;
  for (std::uint32_t entry = partial_case.first_entry_of_partial[partial];
       entry < partial_case.first_entry_of_partial[partial + 1];
       ++entry) {
    sum += partial_case.values[partial_case.member_place[entry]];
  }
  return sum;
}

TEST(ComputeGroupPartialAt, InEveryThreadOrder_EqualsTheLeftToRightSum) {
  const GroupPartialCase partial_case = BuildGroupPartialCase();
  const auto partial_count = static_cast<std::uint32_t>(partial_case.first_entry_of_partial.size() - 1);
  std::vector<std::uint64_t> expected_bits;
  expected_bits.reserve(partial_count);
  for (std::uint32_t partial = 0; partial < partial_count; ++partial) {
    expected_bits.push_back(std::bit_cast<std::uint64_t>(ComputeSumInListOrder(partial_case, partial)));
  }
  // The members differ in magnitude by 1e16, so a partial whose members are added in another order has other bits for
  // some partial: the case is not one where every order agrees.
  std::size_t partials_that_depend_on_order = 0;
  for (std::uint32_t partial = 0; partial < partial_count; ++partial) {
    double reversed_sum = 0.0;
    for (std::uint32_t entry = partial_case.first_entry_of_partial[partial + 1];
         entry > partial_case.first_entry_of_partial[partial];
         --entry) {
      reversed_sum += partial_case.values[partial_case.member_place[entry - 1]];
    }
    partials_that_depend_on_order += std::bit_cast<std::uint64_t>(reversed_sum) != expected_bits[partial] ? 1 : 0;
  }
  EXPECT_GT(partials_that_depend_on_order, 0U);
  for (const grid::ReplayLaunch launch : kLaunches) {
    std::vector<double> partials(partial_count, -1.0);
    grid::ApplyEveryThreadOfLaunch(partial_count, launch, [&](std::size_t partial) {
      partials[partial] = ComputeGroupPartialAt(
          partial_case.values.data(),
          partial_case.member_place.data(),
          partial_case.first_entry_of_partial.data(),
          static_cast<std::uint32_t>(partial)
      );
      return true;
    });
    for (std::uint32_t partial = 0; partial < partial_count; ++partial) {
      EXPECT_EQ(std::bit_cast<std::uint64_t>(partials[partial]), expected_bits[partial])
          << "partial " << partial << ", threads " << launch.thread_count;
    }
  }
}

}  // namespace
}  // namespace fluidity::pressure
