#include "fluidity/transfer/material_set.h"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>

#include "fluidity/transfer/transfer_error.h"

namespace fluidity::transfer {
namespace {

std::unexpected<TransferFailure> ToBadInput(std::size_t magnitude) {
  return std::unexpected(
      TransferFailure{.error = TransferError::kBadInput, .magnitude = static_cast<double>(magnitude)}
  );
}

}  // namespace

std::expected<MaterialSetKey, TransferFailure>
ToMaterialSetKey(std::span<const std::uint8_t> material_is_counted, std::size_t material_count) {
  if (material_is_counted.size() != material_count) {
    return ToBadInput(material_is_counted.size());
  }
  std::size_t lowest_counted_index = 0;
  std::size_t counted_count = 0;
  for (std::size_t material_index = 0; material_index < material_count; ++material_index) {
    const std::uint8_t entry = material_is_counted[material_index];
    if (entry > 1) {
      return ToBadInput(material_index);
    }
    if (entry == 1) {
      if (counted_count == 0) {
        lowest_counted_index = material_index;
      }
      ++counted_count;
    }
  }
  if (counted_count == 0) {
    return ToBadInput(0);
  }
  return MaterialSetKey{
      .lowest_material_index = static_cast<std::uint32_t>(lowest_counted_index),
      .counted_material_count = static_cast<std::uint32_t>(counted_count),
  };
}

std::expected<void, TransferFailure>
CheckMaterialSets(std::span<const std::span<const std::uint8_t>> material_sets, std::size_t material_count) {
  for (const std::span<const std::uint8_t> material_set : material_sets) {
    if (material_set.size() != material_count) {
      return ToBadInput(material_set.size());
    }
  }
  // One pass in ascending material_index, so the first material at fault is the lowest.
  for (std::size_t material_index = 0; material_index < material_count; ++material_index) {
    std::size_t set_count_of_material = 0;
    for (const std::span<const std::uint8_t> material_set : material_sets) {
      const std::uint8_t entry = material_set[material_index];
      if (entry > 1) {
        return ToBadInput(material_index);
      }
      set_count_of_material += entry;
    }
    if (set_count_of_material != 1) {
      return ToBadInput(material_index);
    }
  }
  // Every material is counted once, so a list that counts none is the only fault left.
  for (const std::span<const std::uint8_t> material_set : material_sets) {
    const std::expected<MaterialSetKey, TransferFailure> key = ToMaterialSetKey(material_set, material_count);
    if (!key.has_value()) {
      return std::unexpected(key.error());
    }
  }
  return {};
}

}  // namespace fluidity::transfer
