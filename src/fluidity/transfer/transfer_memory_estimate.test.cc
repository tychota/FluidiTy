#include "fluidity/transfer/transfer_memory_estimate.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <expected>
#include <string_view>
#include <vector>

#include "fluidity/base/memory_count.h"
#include "fluidity/base/run_on.h"
#include "fluidity/transfer/transfer_error.h"
#include "fluidity/transfer/transfer_status_record.h"

namespace fluidity::transfer {
namespace {

// One cell block: 64 cell places, 240 face places, 125 corner places, and `particles` particles.
MemoryCounts BuildCounts(std::uint64_t particles) {
  return {.cell_blocks = 1, .cell_places = 64, .face_places = 240, .corner_places = 125, .particles = particles};
}

// The bytes of the entries counted per face place or cell place whose name starts with `name_start`, unrounded.
std::uint64_t ComputeGridBytes(
    const std::vector<MemoryEstimateEntry>& estimate,
    std::string_view name_start,
    const MemoryCounts& counts
) {
  std::vector<MemoryEstimateEntry> chosen;
  for (const MemoryEstimateEntry& entry : estimate) {
    const bool per_place = entry.counted_per == CountedPer::kFacePlace || entry.counted_per == CountedPer::kCellPlace;
    if (per_place && entry.name.starts_with(name_start)) {
      chosen.push_back(entry);
    }
  }
  return ComputeMemoryBytes(chosen, counts);
}

// The bytes of every entry counted per face place or cell place, unrounded.
std::uint64_t ComputeGridBytes(const std::vector<MemoryEstimateEntry>& estimate, const MemoryCounts& counts) {
  return ComputeGridBytes(estimate, "", counts);
}

TEST(BuildTransferMemoryEstimate, OneSetWithSolve_PerBlockIs59856Plus512PerIngredient) {
  const MemoryCounts counts = BuildCounts(0);
  const std::vector<MemoryEstimateEntry> three_ingredients = BuildTransferMemoryEstimate(3, 1, 1, 0);
  EXPECT_EQ(ComputeGridBytes(three_ingredients, counts), 59856U + (3U * 512U));
  EXPECT_EQ(ComputeGridBytes(three_ingredients, counts), 61392U);
  const std::vector<MemoryEstimateEntry> one_ingredient = BuildTransferMemoryEstimate(1, 1, 1, 0);
  EXPECT_EQ(ComputeGridBytes(one_ingredient, counts), 59856U + 512U);

  // The packed sizes (52 and 86 bytes per face) are not the ones the arrays store.
  EXPECT_EQ(ComputeGridBytes(three_ingredients, "transfer: grid from particles", counts), 61U * 240U);
  EXPECT_EQ(ComputeGridBytes(three_ingredients, "transfer: snapshot before forces", counts), 67U * 240U);
  EXPECT_EQ(ComputeGridBytes(three_ingredients, "transfer: snapshot after pressure", counts), 115U * 240U);
  EXPECT_EQ(ComputeGridBytes(three_ingredients, "transfer: cells from particles", counts), (24U + (8U * 3U)) * 64U);
}

TEST(BuildTransferMemoryEstimate, SetWithoutSolve_LeavesOutFilledFromSolved) {
  const MemoryCounts counts = BuildCounts(0);
  const std::vector<MemoryEstimateEntry> estimate = BuildTransferMemoryEstimate(3, 1, 2, 1);
  // Two sets of (61 + 67 + 67) bytes per face and the 48 bytes of filled from solved for the one set with a solve.
  const std::uint64_t face_bytes = (std::uint64_t{2} * (61 + 67 + 67) * 240) + (std::uint64_t{48} * 240);
  const std::uint64_t cell_bytes = std::uint64_t{2} * (24 + (8 * 3)) * 64;
  EXPECT_EQ(ComputeGridBytes(estimate, counts), face_bytes + cell_bytes);

  bool found_filled_from_solved = false;
  for (const MemoryEstimateEntry& entry : estimate) {
    if (entry.name == "transfer: snapshot after pressure: filled from solved") {
      found_filled_from_solved = true;
      EXPECT_EQ(entry.copies, 1U);
    }
  }
  EXPECT_TRUE(found_filled_from_solved);

  // With every set solved, filled from solved has one copy for each set.
  const std::vector<MemoryEstimateEntry> all_solved = BuildTransferMemoryEstimate(3, 1, 2, 0);
  EXPECT_EQ(ComputeGridBytes(all_solved, counts), (std::uint64_t{2} * (61 + 67 + 115) * 240) + cell_bytes);
}

TEST(BuildTransferMemoryEstimate, NearbyFaceSumsBuffers_Is168BytesPerParticle) {
  const std::vector<MemoryEstimateEntry> estimate = BuildTransferMemoryEstimate(3, 5, 2, 1);
  ASSERT_GE(estimate.size(), 3U);
  EXPECT_EQ(estimate[0].name, "transfer: working buffers: nearby face sums");
  EXPECT_EQ(estimate[0].counted_per, CountedPer::kParticle);
  EXPECT_EQ(estimate[0].bytes_each, 168U);
  EXPECT_EQ(estimate[0].copies, 1U);
  EXPECT_EQ(ComputeMemoryBytes(std::vector<MemoryEstimateEntry>{estimate[0]}, BuildCounts(1000)), 168000U);

  // The offsets hold one 8 byte entry per material, and the record is the 72 byte record.
  EXPECT_EQ(estimate[1].name, "transfer: working buffers: material offsets");
  EXPECT_EQ(estimate[1].counted_per, CountedPer::kGivenCount);
  EXPECT_EQ(estimate[1].given_count, 5U);
  EXPECT_EQ(estimate[1].bytes_each, 8U);
  EXPECT_EQ(estimate[2].name, "transfer: working buffers: status record");
  EXPECT_EQ(estimate[2].given_count, 1U);
  EXPECT_EQ(estimate[2].bytes_each, 72U);
  EXPECT_EQ(sizeof(TransferStatusRecord), 72U);
}

// One expected entry: what each array of the estimate is counted per and how big it is.
struct ExpectedEntry {
  std::string_view name;
  CountedPer counted_per;
  std::uint32_t bytes_each;
  std::uint32_t copies;
};

ExpectedEntry
BuildExpectedEntry(std::string_view name, CountedPer counted_per, std::uint32_t bytes_each, std::uint32_t copies) {
  return {.name = name, .counted_per = counted_per, .bytes_each = bytes_each, .copies = copies};
}

void CheckEntryIs(const MemoryEstimateEntry& entry, const ExpectedEntry& expected) {
  EXPECT_EQ(entry.name, expected.name);
  EXPECT_EQ(entry.counted_per, expected.counted_per) << expected.name;
  EXPECT_EQ(entry.bytes_each, expected.bytes_each) << expected.name;
  EXPECT_EQ(entry.copies, expected.copies) << expected.name;
}

// The estimate lists one entry per array, never merged, in the order the builders take them. The unit tests above sum
// unrounded bytes, which a merged entry would not change, so this one pins every name and figure.
// Called with 3 ingredients, 5 materials, 2 sets of which 1 has no solve.
TEST(BuildTransferMemoryEstimate, OneEntryPerArray_InTheOrderOfTheBuilders) {
  constexpr CountedPer kFace = CountedPer::kFacePlace;
  constexpr CountedPer kCell = CountedPer::kCellPlace;
  const std::vector<ExpectedEntry> expected = {
      BuildExpectedEntry("transfer: working buffers: nearby face sums", CountedPer::kParticle, 168, 1),
      BuildExpectedEntry("transfer: working buffers: material offsets", CountedPer::kGivenCount, 8, 1),
      BuildExpectedEntry("transfer: working buffers: status record", CountedPer::kGivenCount, 72, 1),
      BuildExpectedEntry("transfer: grid from particles: mass", kFace, 8, 2),
      BuildExpectedEntry("transfer: grid from particles: momentum", kFace, 8, 2),
      BuildExpectedEntry("transfer: grid from particles: force", kFace, 8, 2),
      BuildExpectedEntry("transfer: grid from particles: weight sum", kFace, 8, 2),
      BuildExpectedEntry("transfer: grid from particles: velocity", kFace, 8, 2),
      BuildExpectedEntry("transfer: grid from particles: value kind", kFace, 1, 2),
      BuildExpectedEntry("transfer: grid from particles: sides reaching", kFace, 20, 2),
      BuildExpectedEntry("transfer: snapshot before forces: velocity", kFace, 8, 2),
      BuildExpectedEntry("transfer: snapshot before forces: value kind", kFace, 1, 2),
      BuildExpectedEntry("transfer: snapshot before forces: is source", kFace, 1, 2),
      BuildExpectedEntry("transfer: snapshot before forces: side", kFace, 8, 2),
      BuildExpectedEntry("transfer: snapshot before forces: outside solid", kFace, 1, 2),
      BuildExpectedEntry("transfer: snapshot before forces: filled", kFace, 48, 2),
      BuildExpectedEntry("transfer: snapshot after pressure: velocity", kFace, 8, 2),
      BuildExpectedEntry("transfer: snapshot after pressure: value kind", kFace, 1, 2),
      BuildExpectedEntry("transfer: snapshot after pressure: is source", kFace, 1, 2),
      BuildExpectedEntry("transfer: snapshot after pressure: side", kFace, 8, 2),
      BuildExpectedEntry("transfer: snapshot after pressure: outside solid", kFace, 1, 2),
      BuildExpectedEntry("transfer: snapshot after pressure: filled", kFace, 48, 2),
      BuildExpectedEntry("transfer: snapshot after pressure: filled from solved", kFace, 48, 1),
      BuildExpectedEntry("transfer: cells from particles: mass", kCell, 8, 2),
      BuildExpectedEntry("transfer: cells from particles: rest volume", kCell, 8, 2),
      BuildExpectedEntry("transfer: cells from particles: current volume", kCell, 8, 2),
      BuildExpectedEntry("transfer: cells from particles: ingredient volume", kCell, 24, 2),
  };
  const std::vector<MemoryEstimateEntry> estimate = BuildTransferMemoryEstimate(3, 5, 2, 1);
  ASSERT_EQ(estimate.size(), expected.size());
  for (std::size_t index = 0; index < expected.size(); ++index) {
    CheckEntryIs(estimate[index], expected[index]);
  }
  EXPECT_EQ(estimate[1].given_count, 5U);
  EXPECT_EQ(estimate[2].given_count, 1U);
}

TEST(BuildTransferMemoryEstimate, EveryEntry_IsInTheRunsMemoryForTheWholeRun) {
  for (const MemoryEstimateEntry& entry : BuildTransferMemoryEstimate(2, 3, 2, 1)) {
    EXPECT_EQ(entry.where, MemoryWhere::kRunOn) << entry.name;
    EXPECT_EQ(entry.kept_for, KeptFor::kWholeRun) << entry.name;
    EXPECT_TRUE(entry.name.starts_with("transfer: ")) << entry.name;
  }
}

TEST(BuildTransferStackEstimate, OnCpu_CountsNothingInTheDriverStack) {
  const std::expected<MemoryEstimateEntry, TransferFailure> entry = BuildTransferStackEstimate(RunOn::kCpu);
  ASSERT_TRUE(entry.has_value());
  EXPECT_EQ(entry->name, "transfer: GPU stack of the transfer stages");
  EXPECT_EQ(entry->where, MemoryWhere::kDriverStack);
  EXPECT_EQ(entry->kept_for, KeptFor::kWholeRun);
  EXPECT_EQ(ComputeMemoryBytes(std::vector<MemoryEstimateEntry>{*entry}, BuildCounts(1000)), 0U);
}

}  // namespace
}  // namespace fluidity::transfer
