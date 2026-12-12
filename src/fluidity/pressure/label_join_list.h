// The joins of a batched pass, collected in the loaded joins array and sent to the final labels in parts.
//
// Purpose: give the batched blob labels of the equations and of the volume correction one place that collects pairs of
//   cell places that lie in one blob and sends them to JoinLabelsAcrossBatches, so that no pass needs room for every
//   pair at once.
//
// Idea: the labels of a blob are the smallest cell place of its cells, and JoinLabelsAcrossBatches gives every group of
//   joined places that label whatever the order or the split of the joins (pressure/solve_batches.h). A pass therefore
//   adds a pair for each connection it meets, in any order, and the list sends them when its array is full and once
//   more at the end. Example: an array of 448 joins and 1,000 pairs make three calls, of 448, 448 and 104 joins, and
//   the final labels are those of one call of 1,000.
//
// Owns:    LabelJoinList
// Uses:    CPU-only guard (base/cpu_only.h), Buffer (base/buffer.h), LabelJoin, JoinLabelsAcrossBatches
//          (pressure/solve_batches.h), PressureFailure (pressure/pressure_error.h)
// Used by: pressure/pressure_equations_cpu.cc and pressure/volume_correction_cpu.cc in the batched layout
// Read:    docs/method-paper/fluidity-method.typ <sec-solve-in-batches>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>

#include "fluidity/base/buffer.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/solve_batches.h"

namespace fluidity::pressure {

// Collects joins in `waiting_joins` and sends them to `final_labels`. The final labels must be reset (ResetFinalLabels)
// before the first Add. Not copyable; the two buffers outlive it.
class LabelJoinList {
 public:
  // `waiting_joins` holds the joins that wait, `final_labels` the groups of labels (one entry for each cell place).
  LabelJoinList(Buffer<LabelJoin>& waiting_joins, Buffer<std::uint32_t>& final_labels)
      : waiting_joins_(&waiting_joins), final_labels_(&final_labels) {
  }
  LabelJoinList(const LabelJoinList&) = delete;
  LabelJoinList& operator=(const LabelJoinList&) = delete;

  // Adds one join of the cell places `first_label` and `second_label` (both below final_labels.size()), and sends the
  // waiting joins first when the array is full.
  // Fails: kBadInput when the array holds no join; the failures of JoinLabelsAcrossBatches when it sends.
  [[nodiscard]] std::expected<void, PressureFailure> Add(std::uint32_t first_label, std::uint32_t second_label) {
    if (waiting_joins_->size() == 0) {
      return std::unexpected(PressureFailure{.error = PressureError::kBadInput});
    }
    if (waiting_count_ == waiting_joins_->size()) {
      if (const std::expected<void, PressureFailure> sent = Flush(); !sent.has_value()) {
        return sent;
      }
    }
    waiting_joins_->data()[waiting_count_] = {.first = first_label, .second = second_label};
    ++waiting_count_;
    return {};
  }

  // Sends the joins that wait and empties the list. Call it after the last Add.
  // Fails: the failures of JoinLabelsAcrossBatches.
  [[nodiscard]] std::expected<void, PressureFailure> Flush() {
    const std::span<const LabelJoin> waiting(waiting_joins_->data(), waiting_count_);
    waiting_count_ = 0;
    return JoinLabelsAcrossBatches(waiting, *final_labels_);
  }

 private:
  Buffer<LabelJoin>* waiting_joins_;
  Buffer<std::uint32_t>* final_labels_;
  std::size_t waiting_count_ = 0;
};

}  // namespace fluidity::pressure
