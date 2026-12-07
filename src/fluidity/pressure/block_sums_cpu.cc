#include <cassert>
#include <cstddef>
#include <cstdint>
#include <expected>

#include "fluidity/base/buffer.h"
#include "fluidity/base/ordered_sums.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/tree_sum.h"
#include "fluidity/pressure/block_sums.h"
#include "fluidity/pressure/block_sums_steps.h"
#include "fluidity/pressure/failure_mapping.h"
#include "fluidity/pressure/pressure_error.h"

namespace fluidity::pressure {
namespace {

std::unexpected<PressureFailure> BadInput() {
  return std::unexpected(PressureFailure{.error = PressureError::kBadInput});
}

}  // namespace

// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: see the declaration in block_sums.h.
std::expected<void, PressureFailure> ComputeBlockPartials(
    const Buffer<double>& values,
    std::uint32_t values_per_block,
    std::uint32_t block_count,
    Buffer<double>& block_partials
) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  assert(values.run_on() == RunOn::kCpu && block_partials.run_on() == RunOn::kCpu);
  const std::uint64_t value_count = static_cast<std::uint64_t>(values_per_block) * block_count;
  const bool is_values_big_enough = values.size() >= value_count;
  const bool is_output_big_enough = block_partials.size() >= block_count;
  const bool is_one_buffer = static_cast<const void*>(&values) == static_cast<const void*>(&block_partials);
  if (!is_values_big_enough || !is_output_big_enough || is_one_buffer) {
    return BadInput();
  }
  // Every check is done: from here nothing fails, so block_partials is written whole or not at all.
  for (std::uint32_t block = 0; block < block_count; ++block) {
    block_partials.data()[block] = ComputeBlockPartial(values.data(), values_per_block, block);
  }
  return {};
}

std::expected<double, PressureFailure>
ComputeTotalOfBlocks(const Buffer<double>& block_partials, std::uint32_t block_count, SumBuffers& sum_buffers) {
  assert(block_partials.run_on() == sum_buffers.run_on());
  if (block_count > block_partials.size() || block_count > sum_buffers.max_count()) {
    return BadInput();
  }
  const std::expected<double, BufferError> total = ComputeTreeSum(block_partials, block_count, sum_buffers);
  if (!total.has_value()) {
    // The sizes are checked above, so only a failed processor call remains; no bytes were asked.
    return std::unexpected(ToPressureFailure(total.error(), 0));
  }
  return *total;
}

std::expected<void, PressureFailure> ComputeGroupTotals(
    const Buffer<double>& group_block_partials,
    const Buffer<std::uint32_t>& first_partial_of_group,
    std::uint32_t group_count,
    Buffer<double>& group_totals
) {
  assert(group_block_partials.run_on() == RunOn::kCpu && first_partial_of_group.run_on() == RunOn::kCpu);
  assert(group_totals.run_on() == RunOn::kCpu);
  const std::uint64_t first_count = static_cast<std::uint64_t>(group_count) + 1;
  const bool is_one_buffer = static_cast<const void*>(&group_block_partials) == static_cast<const void*>(&group_totals);
  if (first_partial_of_group.size() < first_count || group_totals.size() < group_count || is_one_buffer) {
    return BadInput();
  }
  const std::uint32_t* first_partial = first_partial_of_group.data();
  bool is_ascending = true;
  for (std::uint32_t group = 0; group < group_count; ++group) {
    is_ascending = is_ascending && first_partial[group] <= first_partial[group + 1];
  }
  if (!is_ascending || first_partial[group_count] > group_block_partials.size()) {
    return BadInput();
  }
  // Every check is done: from here nothing fails, so group_totals is written whole or not at all.
  for (std::uint32_t group = 0; group < group_count; ++group) {
    const std::size_t partial_count = first_partial[group + 1] - first_partial[group];
    group_totals.data()[group] = math::TreeSum(group_block_partials.data() + first_partial[group], partial_count);
  }
  return {};
}

}  // namespace fluidity::pressure
