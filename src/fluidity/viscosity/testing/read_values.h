// Test-only: read the first values of a buffer, and a double as its bits, for the GPU tests of the viscosity module.
//
// Purpose: give the GPU tests one way to copy what a call wrote into CPU memory. The arrays of ViscosityBuffers are
//   taken at their limits (max_rate_point_count, max_coefficient_count), and a call fills only the first values of
//   them, so a read must copy a slice and not the whole buffer.
//
// Idea: ReadValues copies the first `count` values with the slice form of ReadBuffer, which accepts any count up to
//   the buffer's size, on either processor. The whole-buffer form fails with kSizeMismatch for a shorter span.
//   Example: a buffer of 9 rate points whose build wrote 4: ReadValues(points, 4) holds those 4.
//
// Owns:    ReadValues, ToWord
// Uses:    CPU-only guard (base/cpu_only.h), Buffer, ReadBuffer (base/buffer.h), GoogleTest
// Used by: the GPU tests of the rate points and of the repeat run, never the library itself
// Read:    docs/method-paper/fluidity-method.typ <sec-run-on>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <gtest/gtest.h>

#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "fluidity/base/buffer.h"

namespace fluidity::viscosity::testing {

// Copies the first `count` values of `buffer` (on either processor) into a new vector. Fails the calling test, and
// leaves the values at their default, when `count` is above buffer.size() or the copy fails. A count of 0 reads
// nothing and gives an empty vector.
template <BufferValue Value>
std::vector<Value> ReadValues(const Buffer<Value>& buffer, std::size_t count) {
  std::vector<Value> on_cpu(count);
  if (count > 0) {
    EXPECT_TRUE(ReadBuffer<Value>(buffer, 0, std::span<Value>(on_cpu)).has_value());
  }
  return on_cpu;
}

// The 64 bits of `value`, so two doubles compare bit for bit with ==.
inline std::uint64_t ToWord(double value) {
  return std::bit_cast<std::uint64_t>(value);
}

}  // namespace fluidity::viscosity::testing
