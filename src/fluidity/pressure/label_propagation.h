// The two steps that give every set of joined items the smallest index of its members as its label, on either
// processor.
//
// Purpose: give the CPU loop and the GPU launches of the air pocket search, and later the blob search, one pair of
//   functions that decide a label, so both processors reach the same labels.
//
// Idea: items (cells) are joined in pairs: two air cells that share an open face piece, say. A label starts as the
//   item's own index. Taking the smallest label among the joined neighbours carries a small index one item at a time
//   across a set; pointer jumping (an item takes the label of the item its label names) carries it across many items
//   in one step. Both steps only lower a label, and a label is always the index of a member of the item's own set.
//   Threads that run at once must store a label with an atomic minimum, so that a lower label is never overwritten by
//   a higher one that another thread computed from an older read: a plain store can let the higher label land last,
//   and then a label rises within a pass and the number of passes is no longer bounded by the number of items. The
//   store is a parameter of ApplySmallestLabel for that reason (PlainLabelLowering for one thread at a time,
//   atomicMin on the device).
//   When a pass over every item changes nothing, no two joined items differ, so a set has one label, and that label
//   is the index of a member that still holds its own index: the smallest member. The result does not depend on the
//   order in which the items are visited, nor on whether threads see each other's writes early or late. Example: on
//   the chain 0 - 1 - 2 - 3, visiting the items in the order 0, 1, 2, 3 gives {0, 0, 0, 0} in one pass over the
//   neighbours. Visiting 3, 2, 1, 0 gives {0, 0, 1, 2}, then {0, 0, 0, 1}, then {0, 0, 0, 0}: three passes, the same
//   labels.
//   A label that follows the order in which a search came to the items (a breadth-first count, say) is not the
//   smallest index: it changes with the starting item.
//
// Words:
//   label        the index of the member that stands for a set; the smallest index of the set once the passes end
//   joined       two items that the caller decided belong to one set
//   pointer jump an item takes the label of the item its label names
// Owns:    ApplySmallestLabel, PlainLabelLowering, ApplyPointerJump
// Uses:    FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h)
// Used by: FindAirPockets (pressure/air_pockets_cpu.cc), its GPU half, and the blob search
// Read:    docs/method-paper/fluidity-method.typ <sec-air-pockets>

#pragma once

#include <cassert>
#include <cstdint>

#include "fluidity/base/cpu_and_gpu.h"

namespace fluidity::pressure {

// The store of a label for one thread at a time: lowers labels[item] to `label` when `label` is smaller. Returns true
// when it lowered. The device's twin is an atomic minimum (atomicMin returns the old label; lowered means old > label),
// which is the store that threads running at once must use.
struct PlainLabelLowering {
  std::uint32_t* labels;

  FLUIDITY_CPU_AND_GPU bool operator()(std::uint32_t item, std::uint32_t label) const {
    if (label < labels[item]) {
      labels[item] = label;
      return true;
    }
    return false;
  }
};

// Lowers the label of `item` to the smallest label among itself and the items joined to it, through `lower_label`
// (called as lower_label(item, smallest_label), returns true when it lowered the stored label). Returns true when the
// label changed.
//
// Method: reads labels[item] and labels[joined_items[i]] for i below joined_count, and stores through `lower_label`
//   once, only when a joined label is smaller than the label it read. A joined label that is larger or equal changes
//   nothing.
// Example: labels {0, 5, 2}, item 1 joined to {0, 2}: labels[1] becomes 0 and the call returns true. Item 0 joined to
//   {1} leaves labels[0] at 0 and returns false.
// Requires: labels, item and every joined item are indexes of one array; joined_items may be null when joined_count is
//   0. Threads that run at once pass a `lower_label` that is an atomic minimum; with it a label only ever falls, so a
//   stale read costs a later pass, never a wrong label and never a rising label.
template <typename LowerLabel>
FLUIDITY_CPU_AND_GPU inline bool ApplySmallestLabel(
    const std::uint32_t* labels,
    std::uint32_t item,
    const std::uint32_t* joined_items,
    std::uint32_t joined_count,
    LowerLabel lower_label
) {
  assert(labels != nullptr);
  assert(joined_items != nullptr || joined_count == 0);
  const std::uint32_t own_label = labels[item];
  std::uint32_t smallest_label = own_label;
  for (std::uint32_t entry = 0; entry < joined_count; ++entry) {
    const std::uint32_t joined_label = labels[joined_items[entry]];
    // clang-tidy: std::min is not written for GPU code in this code base, so the comparison stays a plain test.
    // NOLINTNEXTLINE(readability-use-std-min-max)
    if (joined_label < smallest_label) {
      smallest_label = joined_label;
    }
  }
  if (smallest_label == own_label) {
    return false;
  }
  return lower_label(item, smallest_label);
}

// ApplySmallestLabel for one thread at a time: the store is PlainLabelLowering on `labels`.
FLUIDITY_CPU_AND_GPU inline bool ApplySmallestLabel(
    std::uint32_t* labels,
    std::uint32_t item,
    const std::uint32_t* joined_items,
    std::uint32_t joined_count
) {
  return ApplySmallestLabel(labels, item, joined_items, joined_count, PlainLabelLowering{.labels = labels});
}

// Gives `item` the label of the item its label names: labels[item] = labels[labels[item]]. Returns true when the
// label changed.
//
// Example: labels {0, 0, 1, 2}: item 3 names item 2, whose label is 1, so labels[3] becomes 1 (true); a second jump
//   gives 0 (true) and a third changes nothing (false).
// Requires: labels[item] is an index of the array. The label named is never above labels[item] when every label is the
//   index of a member of the item's set with a label not above its own index, which the two steps keep.
FLUIDITY_CPU_AND_GPU inline bool ApplyPointerJump(std::uint32_t* labels, std::uint32_t item) {
  assert(labels != nullptr);
  const std::uint32_t own_label = labels[item];
  const std::uint32_t jumped_label = labels[own_label];
  if (jumped_label == own_label) {
    return false;
  }
  labels[item] = jumped_label;
  return true;
}

}  // namespace fluidity::pressure
