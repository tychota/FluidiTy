// The record that a pressure call on the GPU reports its status in, and the key that orders its failures.
//
// Purpose: declare the one record that GPU code writes during a pressure call and the CPU reads back, and the one
//   function that turns a failing item into a number, so the failure reported does not depend on the thread order.
//
// Idea: many threads of a call may find a failure. Each offers one integer, its failure key, and the GPU keeps the
//   smallest (an atomic minimum). A minimum can only lower a value, so "no failure" is the largest number: a record
//   that holds kNoFailureKey takes the first offer at once. The key is (pass << 56) | item. The pass is the number of
//   the item kind, in the order the CPU half checks the kinds; the item is the place of the cell, corner or face
//   piece times the number of details of a place, plus the detail. Ordering the keys therefore orders the failures as
//   the CPU half finds them: first the pass, then the place, then the detail. A key that cannot keep that order, a
//   pass at 255 or above or an item that does not fit 56 bits, is kInternalFaultFailureKey, the largest key but one.
//   The record also carries the integer count of the call. The CPU reads it back with one copy, so the layout is
//   checked here, and by a GPU compile test.
//
// Words:
//   failure key     the number (pass, item) whose smallest value names the first failure of a call
//   pass            the number of one item kind of a call, from 1 (the kPass constants of each _steps.h)
//   details per place  how many items one place has: 1 unless a cell has several, as its 18 curvature points
//   status record   the count and the first failure key that a call writes for the CPU to read
// Owns:    kNoFailureKey, kInternalFaultFailureKey, kFailureKeyItemLimit, kFailureKeyPassLimit, PressureStatusRecord,
//          ToPressureFailureKey
// Uses:    FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h)
// Used by: every pressure call on the GPU, and the buffers of the pressure module (pressure/pressure_buffers.h)
// Read:    docs/method-paper/fluidity-method.typ <sec-pressure>

#pragma once

#include <cstddef>
#include <cstdint>

#include "fluidity/base/cpu_and_gpu.h"

namespace fluidity::pressure {

// The failure key of a call that has not failed: the largest 64-bit number, so every real key is smaller.
inline constexpr std::uint64_t kNoFailureKey = ~std::uint64_t{0};

// The key of an item that cannot be ordered: the largest key but one. It loses against every real key and wins only
// against "no failure". A call that finds it reports kInternalFault.
inline constexpr std::uint64_t kInternalFaultFailureKey = kNoFailureKey - 1;

// An item number below this limit fits the 56 low bits of a failure key.
inline constexpr std::uint64_t kFailureKeyItemLimit = std::uint64_t{1} << 56U;

// A pass number must be below this limit: pass 255 with the largest item would reach kInternalFaultFailureKey.
inline constexpr std::uint32_t kFailureKeyPassLimit = 255;

// What a pressure call tells the CPU after it ran. The GPU writes it and the CPU reads it back byte for byte, so both
// compilers must lay it out alike: failure_key at 0, count at 8. A builder stores kNoFailureKey in failure_key (the
// default here), so a call may keep the first failure with a minimum.
struct PressureStatusRecord {
  std::uint64_t failure_key = kNoFailureKey;  // The smallest failure key offered, or kNoFailureKey when none.
  std::uint64_t count = 0;  // The integer count of the call, for example the lengthened distances.
};
static_assert(sizeof(PressureStatusRecord) == 16, "the CPU and the GPU read one layout of PressureStatusRecord");
static_assert(offsetof(PressureStatusRecord, failure_key) == 0, "one layout of PressureStatusRecord");
static_assert(offsetof(PressureStatusRecord, count) == 8, "one layout of PressureStatusRecord");

// Gives the failure key of detail `detail` of place `place` in pass `pass`: (pass << 56) | item with
// item = place * details_per_place + detail.
//
// `place` is the index of the item's cell, corner or face place, 64 bits wide. `details_per_place` is 1 unless a
// place has several items, and `detail` counts from 0 below it. `pass` is a key number from 1, below
// kFailureKeyPassLimit.
// Returns kInternalFaultFailureKey when pass is at or above kFailureKeyPassLimit, when detail is not below
// details_per_place (a details_per_place of 0 included), or when item is at or above kFailureKeyItemLimit. The
// product is checked without overflow: a place above (kFailureKeyItemLimit - 1 - detail) / details_per_place gives
// the internal fault key, so a product that wraps around 2^64 is never taken for a small item.
// Example: pass 3, place 2^24 + 5, detail 1 of 18 is 3 * 2^56 + 18 * (2^24 + 5) + 1; with 1 detail per place and
//   detail 0, place 2^24 + 5 gives 3 * 2^56 + 2^24 + 5.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: detail and details_per_place are both counts below 2^32; the design fixes the order (pass, place, detail,
// details_per_place) and the names say which is which.
FLUIDITY_CPU_AND_GPU constexpr std::uint64_t ToPressureFailureKey(
    std::uint32_t pass,
    std::uint64_t place,
    std::uint32_t detail,
    std::uint32_t details_per_place
) noexcept {
  const bool pass_is_below_limit = pass < kFailureKeyPassLimit;
  const bool detail_is_below_count = detail < details_per_place;
  if (!pass_is_below_limit || !detail_is_below_count) {
    return kInternalFaultFailureKey;
  }
  // item = place * details_per_place + detail is below the limit exactly when place is at most this largest place.
  const std::uint64_t largest_place = (kFailureKeyItemLimit - 1 - detail) / details_per_place;
  if (place > largest_place) {
    return kInternalFaultFailureKey;
  }
  const std::uint64_t item = (place * details_per_place) + detail;
  return (std::uint64_t{pass} << 56U) | item;
}
// NOLINTEND(bugprone-easily-swappable-parameters)

}  // namespace fluidity::pressure
