// Joins labels across solve batches on the CPU: the union-find behind JoinLabelsAcrossBatches
// (pressure/solve_batches.h).

#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/solve_batches.h"

namespace fluidity::pressure {
namespace {

PressureFailure ToBadInput(double magnitude, double limit) {
  return PressureFailure{.error = PressureError::kBadInput, .magnitude = magnitude, .limit = limit};
}

// Finds the root of `label`: the label reached by following final_label until a label points at itself. Every entry is
// at most its index, so each step lowers the label or stops. Halves the path as it climbs: each label visited is
// pointed at the label that its next label points at, which is still in its group and not above it.
std::uint32_t FindRoot(std::uint32_t* final_label, std::uint32_t label) {
  std::uint32_t current = label;
  while (final_label[current] != current) {
    const std::uint32_t next_label = final_label[current];
    const std::uint32_t next_next_label = final_label[next_label];
    final_label[current] = next_next_label;
    current = next_next_label;
  }
  return current;
}

}  // namespace

std::expected<void, PressureFailure> ResetFinalLabels(Buffer<std::uint32_t>& final_label) {
  if (final_label.run_on() != RunOn::kCpu) {
    return std::unexpected(ToBadInput(0, 0));
  }
  std::uint32_t* labels = final_label.data();
  for (std::size_t label = 0; label < final_label.size(); ++label) {
    labels[label] = static_cast<std::uint32_t>(label);
  }
  return {};
}

std::expected<void, PressureFailure>
JoinLabelsAcrossBatches(std::span<const LabelJoin> joins, Buffer<std::uint32_t>& final_label) {
  if (final_label.run_on() != RunOn::kCpu) {
    return std::unexpected(ToBadInput(0, 0));
  }
  const std::size_t label_count = final_label.size();
  std::uint32_t* labels = final_label.data();
  // An entry above its index could make a search loop; the check is one pass, the same cost as the final pass.
  for (std::size_t label = 0; label < label_count; ++label) {
    if (labels[label] > label) {
      return std::unexpected(ToBadInput(labels[label], static_cast<double>(label)));
    }
  }
  for (const LabelJoin& join : joins) {
    if (join.first >= label_count) {
      return std::unexpected(ToBadInput(join.first, static_cast<double>(label_count)));
    }
    if (join.second >= label_count) {
      return std::unexpected(ToBadInput(join.second, static_cast<double>(label_count)));
    }
  }
  for (const LabelJoin& join : joins) {
    const std::uint32_t first_root = FindRoot(labels, join.first);
    const std::uint32_t second_root = FindRoot(labels, join.second);
    if (first_root < second_root) {
      labels[second_root] = first_root;
    } else if (second_root < first_root) {
      labels[first_root] = second_root;
    }
  }
  // Ascending: final_label[next_label] with next_label below label is already the smallest label of the group.
  for (std::size_t label = 0; label < label_count; ++label) {
    labels[label] = labels[labels[label]];
  }
  return {};
}

}  // namespace fluidity::pressure
