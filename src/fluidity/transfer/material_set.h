// The material sets of a scene, and the key that names one.
//
// Purpose: check the lists that say which materials form a set, and boil one list down to a key that every output of a
//   transfer stage records, so the next stage can tell whether it was given the same set.
//
// Idea: a material set is the materials that share one grid velocity. A stage is given the set as
//   material_is_counted: one entry per material_index of the particles, each 0 or 1, at least one 1. The sets of a
//   scene are disjoint and together hold every material, so the lowest counted material_index and the number of
//   counted materials name a set uniquely. Anything else is kBadInput, with the material_index at fault in the
//   failure's magnitude.
//
// Words:
//   material set  the materials that share one grid velocity
//   counted material  a material whose entry in material_is_counted is 1
// Owns:    MaterialSetKey, ToMaterialSetKey, CheckMaterialSets
// Uses:    CPU-only guard (base/cpu_only.h), TransferFailure (transfer/transfer_error.h)
// Used by: every transfer stage, and the capability check of the step
// Read:    docs/method-paper/fluidity-method.typ <sec-transfer>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>

#include "fluidity/transfer/transfer_error.h"

namespace fluidity::transfer {

// Recorded by every output of a stage; the next stage compares it with the key of its own material_is_counted.
struct MaterialSetKey {
  // The lowest counted material_index. It is unique because the sets are disjoint.
  std::uint32_t lowest_material_index;
  std::uint32_t counted_material_count;
  friend bool operator==(const MaterialSetKey&, const MaterialSetKey&) = default;
};

// Computes the key of one set. material_is_counted holds one entry per material_index, so its length must be
// material_count.
//
// Fails with kBadInput and one of: the length of material_is_counted as magnitude, when it is not material_count; the
// lowest material_index whose entry is not 0 or 1, as magnitude; or magnitude 0, when no entry is 1. The length is
// checked first, then the entries in ascending order. Outputs nothing on failure.
std::expected<MaterialSetKey, TransferFailure>
ToMaterialSetKey(std::span<const std::uint8_t> material_is_counted, std::size_t material_count);

// Checks the sets of a scene once, as a capability check. Every list must have length material_count, hold only 0 and
// 1, and count each material in exactly one list, and every list must count at least one material.
//
// Fails with kBadInput. For a list of the wrong length, magnitude is that length. Otherwise magnitude is the first
// material_index, in ascending order, that is counted in no list or in two lists, or whose entry is not 0 or 1; if
// every material is counted once but a list counts none, magnitude is 0.
std::expected<void, TransferFailure>
CheckMaterialSets(std::span<const std::span<const std::uint8_t>> material_sets, std::size_t material_count);

}  // namespace fluidity::transfer
