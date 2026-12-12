#include "fluidity/pressure/testing/snapshot_mark_reference.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/pressure/failure_mapping.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

constexpr std::size_t kCornerPlacesPerBlock = grid::kCornerPlacesPerBlock;
constexpr std::size_t kCellPlacesPerBlock = grid::kCellPlacesPerBlock;
constexpr std::size_t kFacePlacesPerBlock = grid::kFacePlacesPerBlock;

// The rules a difference may be named after, wrong ones first; the rule itself is told apart in the message.
constexpr std::array<MarkRule, 3> kWrongRules = {
    MarkRule::kMarkOnFirstSuccess,
    MarkRule::kKeepMarkOnFailure,
    MarkRule::kNeverMark,
};

// Appends the bit patterns of the first `place_count` doubles of `array`, which may be on either processor.
std::expected<void, PressureFailure>
ReadDoubleWords(const Buffer<double>& array, std::size_t place_count, std::vector<std::uint64_t>& words) {
  if (array.size() < place_count) {
    return std::unexpected(PressureFailure{.error = PressureError::kBadInput});
  }
  std::vector<double> values(place_count);
  const std::expected<void, BufferError> read = ReadBuffer<double>(array, 0, std::span<double>(values));
  if (!read.has_value()) {
    return std::unexpected(ToPressureFailure(read.error(), place_count * sizeof(double)));
  }
  for (const double value : values) {
    words.push_back(std::bit_cast<std::uint64_t>(value));
  }
  return {};
}

// Gives the first index at which two lists of words differ; the common length when one is a prefix of the other.
std::size_t FindFirstDifferentWord(std::span<const std::uint64_t> first, std::span<const std::uint64_t> second) {
  const std::size_t common = std::min(first.size(), second.size());
  for (std::size_t index = 0; index < common; ++index) {
    if (first[index] != second[index]) {
      return index;
    }
  }
  return common;
}

// Finds the first bad input as text; empty when the passes can be checked.
std::optional<std::string>
FindFirstBadInput(std::span<const WholeGridTry> whole_grid_tries, std::span<const PassObservation> passes) {
  std::ostringstream text;
  if (whole_grid_tries.empty()) {
    return "bad input to the reference: no whole-grid try";
  }
  for (std::size_t index = 0; index < whole_grid_tries.size(); ++index) {
    if (whole_grid_tries[index].step_try == 0) {
      text << "bad input to the reference: whole-grid try " << index << " has step_try 0";
      return text.str();
    }
    if (whole_grid_tries[index].words.size() != whole_grid_tries[0].words.size()) {
      text << "bad input to the reference: whole-grid try " << index << " has " << whole_grid_tries[index].words.size()
           << " words, try 0 has " << whole_grid_tries[0].words.size();
      return text.str();
    }
  }
  for (std::size_t index = 0; index < passes.size(); ++index) {
    const PassObservation& pass = passes[index];
    if (pass.step_try == 0) {
      text << "bad input to the reference: pass " << index << " has step_try 0";
      return text.str();
    }
    if (pass.range_count == 0) {
      text << "bad input to the reference: pass " << index << " has no range";
      return text.str();
    }
    if (pass.failed_range_index.has_value() && *pass.failed_range_index >= pass.range_count) {
      text << "bad input to the reference: pass " << index << " fails range " << *pass.failed_range_index << " of "
           << pass.range_count;
      return text.str();
    }
    if (pass.whole_words.size() != whole_grid_tries[0].words.size()) {
      text << "bad input to the reference: pass " << index << " has " << pass.whole_words.size()
           << " words, the whole-grid tries have " << whole_grid_tries[0].words.size();
      return text.str();
    }
  }
  return std::nullopt;
}

// Says whether the replay of `rule` over the first `pass_count` passes gives the marks that were seen.
bool ComputeIsReplayEqualToSeen(MarkRule rule, std::span<const PassObservation> passes, std::size_t pass_count) {
  const std::span<const PassObservation> first_passes = passes.first(pass_count);
  const std::vector<std::uint64_t> replayed = ComputeMarksOfRule(rule, first_passes);
  for (std::size_t index = 0; index < pass_count; ++index) {
    if (replayed[index] != first_passes[index].whole_mark) {
      return false;
    }
  }
  return true;
}

// Says what the pass left and what the mark should have been.
std::string ToPassMessage(
    std::size_t pass_index,
    const PassObservation& pass,
    std::span<const WholeGridTry> whole_grid_tries,
    std::span<const std::uint64_t> tries_held
) {
  std::ostringstream text;
  text << "pass " << pass_index << " (try " << pass.step_try << ", " << pass.range_count << " ranges, ";
  if (pass.failed_range_index.has_value()) {
    text << "range " << pass.failed_range_index.value_or(0) << " failed";
  } else {
    text << "no range failed";
  }
  text << "): the mark is " << pass.whole_mark << " but ";
  if (tries_held.empty()) {
    text << "the whole buffers hold no try (first different word:";
    for (const WholeGridTry& whole_grid_try : whole_grid_tries) {
      text << " try " << whole_grid_try.step_try << " at "
           << FindFirstDifferentWord(whole_grid_try.words, pass.whole_words) << ";";
    }
    text << "), so the mark must be 0. ";
    return text.str();
  }
  text << "the whole buffers hold try";
  for (const std::uint64_t held : tries_held) {
    text << " " << held;
  }
  text << ", so the mark must be one of those tries. ";
  return text.str();
}

// Names the rule whose replay over the first `pass_count` passes gives every mark seen. The rule itself comes first: it
// puts the fault in the arrays.
std::string ToRuleMessage(std::span<const PassObservation> passes, std::size_t pass_count) {
  if (ComputeIsReplayEqualToSeen(MarkRule::kCopyPieceMark, passes, pass_count)) {
    return std::string("The marks follow the rule: ") + ToMarkRuleName(MarkRule::kCopyPieceMark)
        + ", so the arrays are what is wrong.";
  }
  for (const MarkRule rule : kWrongRules) {
    if (ComputeIsReplayEqualToSeen(rule, passes, pass_count)) {
      return std::string("The marks follow the rule: ") + ToMarkRuleName(rule) + ".";
    }
  }
  return "The marks follow no rule of the reference.";
}

}  // namespace

const char* ToMarkRuleName(MarkRule rule) {
  switch (rule) {
    case MarkRule::kCopyPieceMark:
      return "copy the piece mark on success";
    case MarkRule::kMarkOnFirstSuccess:
      return "mark on the first success";
    case MarkRule::kKeepMarkOnFailure:
      return "mark kept on failure";
    case MarkRule::kNeverMark:
      return "mark never set";
  }
  return "unknown rule";
}

std::uint64_t ComputeMarkAfterCall(MarkRule rule, std::uint64_t mark_before_call, const RangeCall& call) {
  const bool call_succeeded = call.end == RangeCallEnd::kSucceeded;
  switch (rule) {
    case MarkRule::kCopyPieceMark:
      return call_succeeded ? call.step_try : 0;
    case MarkRule::kMarkOnFirstSuccess: {
      const std::uint64_t mark_in_pass = call.range_index == 0 ? 0 : mark_before_call;
      if (call_succeeded && mark_in_pass == 0) {
        return call.step_try;
      }
      return mark_in_pass;
    }
    case MarkRule::kKeepMarkOnFailure:
      return call_succeeded ? call.step_try : mark_before_call;
    case MarkRule::kNeverMark:
      return 0;
  }
  return 0;
}

std::vector<std::uint64_t> ComputeMarksOfRule(MarkRule rule, std::span<const PassObservation> passes) {
  std::vector<std::uint64_t> marks;
  marks.reserve(passes.size());
  std::uint64_t mark = 0;
  for (const PassObservation& pass : passes) {
    // Without a failure the index lies past every call, so no call is the failed one.
    const std::uint32_t failed_index = pass.failed_range_index.value_or(pass.range_count);
    const std::uint32_t call_count = pass.failed_range_index.has_value() ? failed_index + 1 : pass.range_count;
    for (std::uint32_t range_index = 0; range_index < call_count; ++range_index) {
      const RangeCall call = {
          .step_try = pass.step_try,
          .range_index = range_index,
          .end = range_index == failed_index ? RangeCallEnd::kFailed : RangeCallEnd::kSucceeded,
      };
      mark = ComputeMarkAfterCall(rule, mark, call);
    }
    marks.push_back(mark);
  }
  return marks;
}

std::expected<std::vector<std::uint64_t>, PressureFailure>
ReadPassOneWords(const PressureBuffers& buffers, std::uint32_t block_count) {
  const PressureArrays& arrays = ToPressureArrays(buffers);
  std::vector<std::uint64_t> words;
  if (const std::expected<void, PressureFailure> corners =
          ReadDoubleWords(arrays.corner_distance_to_liquid, std::size_t{block_count} * kCornerPlacesPerBlock, words);
      !corners.has_value()) {
    return std::unexpected(corners.error());
  }
  if (const std::expected<void, PressureFailure> centres =
          ReadDoubleWords(arrays.centre_distance, std::size_t{block_count} * kCellPlacesPerBlock, words);
      !centres.has_value()) {
    return std::unexpected(centres.error());
  }
  std::vector<CellGeometry> cells(std::size_t{block_count} * kCellPlacesPerBlock);
  if (const std::expected<void, grid::GridFailure> read = grid::ReadValues(arrays.cell_geometry, std::span(cells));
      !read.has_value()) {
    return std::unexpected(ToPressureFailure(read.error()));
  }
  for (const std::uint64_t word : ToFieldWords(std::span<const CellGeometry>(cells))) {
    words.push_back(word);
  }
  std::vector<FacePieceGeometry> face_pieces(std::size_t{block_count} * kFacePlacesPerBlock);
  if (const std::expected<void, grid::GridFailure> read =
          grid::ReadValues(arrays.face_piece_geometry, std::span(face_pieces));
      !read.has_value()) {
    return std::unexpected(ToPressureFailure(read.error()));
  }
  for (const std::uint64_t word : ToFieldWords(std::span<const FacePieceGeometry>(face_pieces))) {
    words.push_back(word);
  }
  return words;
}

std::vector<std::uint64_t> FindTriesHeldByWholeBuffers(
    std::span<const WholeGridTry> whole_grid_tries,
    std::span<const std::uint64_t> whole_words
) {
  std::vector<std::uint64_t> tries_held;
  for (const WholeGridTry& whole_grid_try : whole_grid_tries) {
    if (std::ranges::equal(whole_grid_try.words, whole_words)) {
      tries_held.push_back(whole_grid_try.step_try);
    }
  }
  return tries_held;
}

std::optional<std::string>
FindFirstMarkDifference(std::span<const WholeGridTry> whole_grid_tries, std::span<const PassObservation> passes) {
  if (const std::optional<std::string> bad_input = FindFirstBadInput(whole_grid_tries, passes); bad_input.has_value()) {
    return bad_input;
  }
  for (std::size_t pass_index = 0; pass_index < passes.size(); ++pass_index) {
    const PassObservation& pass = passes[pass_index];
    const std::vector<std::uint64_t> tries_held = FindTriesHeldByWholeBuffers(whole_grid_tries, pass.whole_words);
    const bool is_mark_held = std::ranges::find(tries_held, pass.whole_mark) != tries_held.end();
    const bool is_mark_right = tries_held.empty() ? pass.whole_mark == 0 : is_mark_held;
    if (!is_mark_right) {
      return ToPassMessage(pass_index, pass, whole_grid_tries, tries_held) + ToRuleMessage(passes, pass_index + 1);
    }
  }
  return std::nullopt;
}

}  // namespace fluidity::pressure
