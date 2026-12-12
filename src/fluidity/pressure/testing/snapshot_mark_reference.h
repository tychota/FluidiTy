// Test-only: when the whole liquid geometry holds one try after the batched first pass, and the check of a mark rule.
//
// Purpose: state what the whole geometry buffers hold once the ranges of a first pass have written them, and find the
//   first pass whose geometry mark says something else.
//
// Idea: in the batched modes the first pass of a try writes the whole buffers one range of blocks at a time. The whole
//   buffers hold try t exactly when every array of that pass (the corner distance to the liquid, the centre distance,
//   the cell geometry and the face piece geometry), read over the whole grid, equals by field words the same arrays
//   after one whole-grid ComputeDistanceToSurface and FindLiquidSurface of try t. Field words are the bytes of each
//   field (ToFieldWords of testing/pressure_scenes.h; a double to the bit), not a tolerance. That is the effect, and it
//   is the one a reader of the one-piece buffers relies on. The geometry mark is the number kept beside the arrays:
//   a reader trusts it, so it must be the try when the arrays hold that try and 0 when they hold none.
//   The rule of the mark: each range call sets the mark to 0 first; when the call succeeds it copies the mark of the
//   piece, which is the try (every range of one pass carries one try); when it fails the mark stays 0 and the pass
//   stops, so no later range runs. The step reads the whole geometry only after the last range, so the marks that
//   count are those at the end of a pass: after the last range, or after the range that failed.
//   The check runs a list of passes and compares the mark left at the end of each with the effect. A difference is
//   named by replaying the rules the reference knows (MarkRule) over the same calls: the first one that gives every
//   mark seen so far is named in the message.
//   Example: try 1 passes both of its 2 ranges and the mark is 1. Try 2 then runs range 0 and it succeeds, range 1
//   fails. The whole buffers hold range 0 of try 2 and a part of range 1, so they hold no try and the mark must be 0.
//   A rule that sets the mark after the first range that succeeds leaves 2 and is named "mark on the first success".
//   The arrays are those of a call without surface tension and without a viscous ingredient: the curvature records and
//   the cell eighths are not read here.
//
// Words:
//   pass          the calls of one try over the ranges of the grid, in range order, up to the first that fails
//   whole buffers the buffers bound to the whole grid, which the ranges write
//   field words   the bytes of each field of a value, as 64-bit words, with padding skipped
//   mark          the number kept beside the arrays: the try they hold, 0 when they hold none
// Owns:    WholeGridTry, PassObservation, MarkRule, RangeCallEnd, RangeCall, ToMarkRuleName, ComputeMarkAfterCall,
// ComputeMarksOfRule, ReadPassOneWords,
//          FindTriesHeldByWholeBuffers, FindFirstMarkDifference
// Uses:    CPU-only guard (base/cpu_only.h), PressureBuffers (pressure/pressure_buffers.h), PressureFailure
//          (pressure/pressure_error.h)
// Implementation uses: ToPressureArrays (pressure/pressure_buffers_access.h), ToFieldWords
//          (pressure/testing/pressure_scenes.h), ToPressureFailure (pressure/failure_mapping.h)
// Used by: the tests of the batched first pass
// Read:    docs/method-paper/fluidity-method.typ <sec-liquid-surface>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_error.h"

namespace fluidity::pressure {

// The arrays of one try written by one whole-grid ComputeDistanceToSurface and FindLiquidSurface, as ReadPassOneWords
// reads them.
struct WholeGridTry {
  std::uint64_t step_try = 0;  // Not 0.
  std::vector<std::uint64_t> words;  // ReadPassOneWords after the whole-grid run of this try.
};

// What a pass left behind, read after its last call.
struct PassObservation {
  std::uint64_t step_try = 0;  // The try of every call of the pass. Not 0.
  std::uint32_t range_count = 0;  // The ranges the pass was to run, 1 or more.
  // The range whose call failed, an index below range_count: no range after it ran. Empty when every call succeeded.
  std::optional<std::uint32_t> failed_range_index;
  std::uint64_t whole_mark = 0;  // The geometry mark of the whole buffers after the last call.
  std::vector<std::uint64_t> whole_words;  // ReadPassOneWords of the whole buffers after the last call.
};

// The rules of the mark that the reference can replay.
enum class MarkRule : std::uint8_t {
  // The rule: the mark is set to 0 before each call; a success copies the try; a failure leaves 0.
  kCopyPieceMark,
  // Wrong: the mark is set to 0 at the first call of a pass and takes the try after the first call that succeeds; a
  // later failure leaves that try.
  kMarkOnFirstSuccess,
  // Wrong: the mark is not cleared before a call; a success sets the try and a failure leaves the mark as it was.
  kKeepMarkOnFailure,
  // Wrong: the mark is never set.
  kNeverMark,
};

// How one range call ended.
enum class RangeCallEnd : std::uint8_t {
  kSucceeded,
  kFailed,
};

// Gives the words that name a rule in a message: "copy the piece mark on success", "mark on the first success",
// "mark kept on failure", "mark never set".
const char* ToMarkRuleName(MarkRule rule);

// One range call of a pass.
struct RangeCall {
  std::uint64_t step_try = 0;  // The try of the pass.
  std::uint32_t range_index = 0;  // The position of the call in its pass, 0 for the first.
  RangeCallEnd end = RangeCallEnd::kSucceeded;
};

// Gives the mark a rule leaves after one call. Requires: nothing; every argument is accepted.
std::uint64_t ComputeMarkAfterCall(MarkRule rule, std::uint64_t mark_before_call, const RangeCall& call);

// Gives the mark at the end of each pass when `rule` handles every call of `passes` in order, starting from mark 0. A
// pass runs its calls up to and including the failed one, or all range_count of them when none failed. Only
// step_try, range_count and failed_range_index of each pass are read.
std::vector<std::uint64_t> ComputeMarksOfRule(MarkRule rule, std::span<const PassObservation> passes);

// Reads the words of the arrays of the first pass over the whole grid: the corner distance to the liquid
// (block_count x 125 doubles), the centre distance (block_count x 64 doubles), then the field words of every cell
// geometry (block_count x 64) and of every face piece geometry (block_count x 240), each in place order. The buffers
// may be on either processor. Requires: `buffers` was written by FindLiquidSurface for a grid of `block_count` blocks.
// Fails: kBadInput          the cell or face piece geometry is bound to a grid of another block count
//        kWrongGridVersion  those arrays are bound to no grid
//        kRunOnCallFailed   a copy from the GPU failed
// On failure nothing is returned.
std::expected<std::vector<std::uint64_t>, PressureFailure>
ReadPassOneWords(const PressureBuffers& buffers, std::uint32_t block_count);

// Gives the tries that the whole buffers hold: those whose words equal `whole_words`, in the order of
// `whole_grid_tries`. Empty when the words are those of no try, which is also the state of a mixture of two tries or of
// a failed range. Two tries with equal words are both held.
std::vector<std::uint64_t>
FindTriesHeldByWholeBuffers(std::span<const WholeGridTry> whole_grid_tries, std::span<const std::uint64_t> whole_words);

// Finds the first pass whose whole mark is not the one the effect gives; empty when every pass is right.
//
// Method: the inputs are checked first, in this order, and the first bad one is returned. Then each pass in order:
//   the tries held are those of FindTriesHeldByWholeBuffers. The mark is right when it is one of the tries held, or 0
//   when no try is held. A mark of 0 while a try is held is wrong, since a reader then rejects the geometry it could
//   use.
// Message: a bad input starts with "bad input to the reference" and names the cause: no whole-grid try, a try or a pass
//   whose step_try is 0, a range count of 0, a failed range index at or past the range count, tries whose word counts
//   differ, or a pass whose word count differs from theirs. A difference gives "pass P" (from 0) with its try, its
//   range count, whether a range failed and which, the mark seen, and the effect: "the whole buffers hold try T" (all
//   tries held, when more than one), or "the whole buffers hold no try" with the first word at which the pass differs
//   from each try. It ends with "the marks follow the rule: <name>" for the first wrong rule of MarkRule whose replay
//   over passes 0 to P gives every mark seen, or "the marks follow the rule: copy the piece mark on success" when the
//   marks are those of the rule and so the arrays are what is wrong, or "the marks follow no rule of the reference".
// Requires: nothing beyond the inputs above, which are checked.
std::optional<std::string>
FindFirstMarkDifference(std::span<const WholeGridTry> whole_grid_tries, std::span<const PassObservation> passes);

}  // namespace fluidity::pressure
