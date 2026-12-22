// The record that a viscosity call on the GPU reports its status in, and the key that orders its failures.
//
// Purpose: declare the one record that GPU code writes during a viscosity call and the CPU reads back, and the one
//   function that turns a failing item into a number, so the failure reported does not depend on the thread order.
//
// Idea: many threads of a call may find a failure. Each offers one integer, its failure key, and the GPU keeps the
//   smallest (an atomic minimum). "No failure" is the largest number, so a record that holds kNoFailureKey takes the
//   first offer at once. The key is (pass << 56) | item, built as pressure's key is (pressure/pressure_status_record.h,
//   which the viscosity folder may not include: its test compares the two): the pass is the number of the item kind, in
//   the order the CPU half checks the kinds; the item is the place of the cell or point times the details of a place,
//   plus the detail. Ordering the keys orders the failures as the CPU half finds them. The record also holds the
//   failure itself, which a second launch writes from the smallest key, so the CPU reads one record with one copy. The
//   layout is checked here, and by a GPU compile test.
//
// Words:
//   failure key   the number (pass, item) whose smallest value names the first failure of a call
//   status record the smallest failure key offered and the failure written from it
// Owns:    kNoFailureKey, kInternalFaultFailureKey, ViscosityStatusRecord, ToViscosityFailureKey
// Uses:    FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h), ViscosityFailure (viscosity/viscosity_error.h)
// Used by: the buffers of the viscosity module (viscosity/viscosity_buffers.h) and every viscosity call on the GPU
// Read:    docs/method-paper/fluidity-method.typ <sec-viscosity>

#pragma once

#include <cstddef>
#include <cstdint>

#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/viscosity/viscosity_error.h"

namespace fluidity::viscosity {

// The failure key of a call that has not failed: the largest 64-bit number, so every real key is smaller.
inline constexpr std::uint64_t kNoFailureKey = ~std::uint64_t{0};

// The key of an item that cannot be ordered: the largest key but one. A call that finds it reports kInternalFault.
inline constexpr std::uint64_t kInternalFaultFailureKey = kNoFailureKey - 1;

// An item number below this limit fits the 56 low bits of a failure key.
inline constexpr std::uint64_t kFailureKeyItemLimit = std::uint64_t{1} << 56U;

// A pass number must be below this limit: pass 255 with the largest item would reach kInternalFaultFailureKey.
inline constexpr std::uint32_t kFailureKeyPassLimit = 255;

// A record the GPU writes during a viscosity call and the CPU reads back: the smallest failure key offered, which
// orders the failures of a call so that the one reported does not depend on the thread order, and the failure that a
// second launch writes from that key. 40 bytes: failure_key at 0, failure at 8.
struct ViscosityStatusRecord {
  std::uint64_t failure_key = kNoFailureKey;  // The smallest key offered, or kNoFailureKey when none.
  ViscosityFailure failure;  // Written once from the smallest key; error kNone before.
};
static_assert(sizeof(ViscosityStatusRecord) == 40, "the CPU and the GPU read one layout of ViscosityStatusRecord");
static_assert(offsetof(ViscosityStatusRecord, failure_key) == 0, "one layout of ViscosityStatusRecord");
static_assert(offsetof(ViscosityStatusRecord, failure) == 8, "one layout of ViscosityStatusRecord");

// Gives the failure key of detail `detail` of place `place` in pass `pass`: (pass << 56) | item with
// item = place * details_per_place + detail.
//
// A pass at or above kFailureKeyPassLimit, a detail not below details_per_place (0 included) or an item at or above
// kFailureKeyItemLimit gives kInternalFaultFailureKey. The product is checked without overflow: a place above
// (kFailureKeyItemLimit - 1 - detail) / details_per_place gives the internal fault key, so a product that wraps around
// 2^64 is never taken for a small item.
// Example: pass 2, place 100, detail 1 of 2 is 2 * 2^56 + 201.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: detail and details_per_place are both counts below 2^32; the names say which is which.
FLUIDITY_CPU_AND_GPU constexpr std::uint64_t ToViscosityFailureKey(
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

}  // namespace fluidity::viscosity
