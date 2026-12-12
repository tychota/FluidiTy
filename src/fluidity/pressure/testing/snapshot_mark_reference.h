// Test-only: when the whole liquid geometry holds one try after the batched first pass, and the check of a mark rule.
//
// Purpose: state what the whole geometry buffers hold once the ranges of a first pass have written them, and find the
//   first pass whose geometry mark says something else.
//
// Idea: in the batched modes the first pass of a try writes the whole buffers one range of blocks at a time. In
//   production each range runs into piece buffers and its blocks are copied into the whole buffers only when it
//   succeeds, so a range that fails leaves the whole buffers as they were. The whole buffers hold try t exactly when
//   every pass-1 array, read over the whole grid, and the snapshot maxima equal by field words the same after one
//   whole-grid ComputeDistanceToSurface and FindLiquidSurface of try t. Field words are the bytes of each field
//   (a double to the bit), not a tolerance. That is the effect, and it is the one a reader of the one-piece buffers
//   relies on. The geometry mark is the number kept beside the arrays; a reader trusts it. It is 0 when the whole
//   buffers hold no try or when it must not be used. The definition the check enforces, at the end of each pass (the
//   step reads the whole geometry only after the last range, or after the range that failed):
//     (a) a mark other than 0 names a try that the whole buffers hold;
//     (b) a pass with no failed range holds its own try (every word equal to a whole-grid run of that try) and
//         carries its mark: a writer that copies nothing or never marks fails here;
//     (c) a pass with a failed range has mark 0, whatever the words.
//   A mark of 0 while a try is held is allowed after a failed range (a failure leaves 0), so it is not
//   wrong by itself; (b) is what catches a pass that succeeded and left 0.
//   The check runs a list of passes and compares the mark left at the end of each. A difference is named by replaying
//   the rules the reference knows (MarkRule) over the same calls: the first one that gives every mark seen so far is
//   named in the message.
//   Example: try 1 passes both of its 2 ranges and the mark is 1. Try 2 then runs range 0 and it succeeds, range 1
//   fails. The whole buffers hold range 0 of try 2 and range 1 of try 1, so they hold no try and the mark must be 0.
//   A rule that sets the mark after the first range that succeeds leaves 2 and is named "mark on the first success".
//   Coverage, item by item. Read by ReadPassOneWords, in this order: corner_distance_to_liquid and centre_distance
//   (doubles), cell_geometry and face_piece_geometry (grid values); then, each when it is bound, face_piece_centres and
//   cell_eighths; then cell_liquid_moments and curvature_point_distances, the curvature records of every one-material
//   copy, the cell liquid moments of every copy, and last the corner distances and the centre distances of every
//   copy. The snapshot maxima lengthened_distance_count and surface_tension_step_limit are not words of
//   ReadPassOneWords: they are the SnapshotMaxima member of WholeGridTry and PassObservation (a test reads them from
//   the whole buffers' arrays), compared exactly (the limit to the bit). A whole buffer combines them over the ranges
//   of one pass as a whole-grid call gives them: the counts are summed and the limit is the least. Not read here:
//   corner_distance_to_solid, because no pass-1 call writes it (the solids module gives the solid distances); and the
//   curvature cell lists (curvature_cell_destinations, curvature_cell_order, curvature_group_starts), which order the
//   cells of one call and are covered by the tests of ComputeDistanceToSurface. A range that succeeds, written straight
//   into the whole buffers as the tests of this file do, runs over the whole grid it is given, and
//   ComputeDistanceToSurface writes the corner distances of every block of that grid: so it also writes the corner
//   places of the other range, and not only a few places of its border. After such a range the corner words may already
//   be those of the new try while the other arrays are mixed. No conclusion of the check changes: a pass with a failed
//   range has mark 0 whatever the words, and a pass that succeeded wrote every array. Production copies the blocks of
//   the range only (WriteSnapshotRange), so its corner places of another range are those of the pass before until that
//   range runs.
//
// Words:
//   pass          the calls of one try over the ranges of the grid, in range order, up to the first that fails
//   whole buffers the buffers bound to the whole grid, which the ranges write
//   field words   the bytes of each field of a value, as 64-bit words, with padding skipped
//   mark          the number kept beside the arrays: the try they hold, 0 when they hold none
// Owns:    SnapshotMaxima, WholeGridTry, PassObservation, MarkRule, RangeCallEnd, RangeCall, ToMarkRuleName,
//          ComputeMarkAfterCall, ComputeMarksOfRule, ReadPassOneWords, FindTriesHeldByWholeBuffers,
//          FindFirstMarkDifference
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
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_error.h"

namespace fluidity::pressure {

// The snapshot maxima of a pass-1 write. The ranges of one pass combine them as a whole-grid call gives them:
// lengthened_distance_count is the sum over the ranges and surface_tension_step_limit the least. Both are
// compared exactly. Without surface tension the limit is +infinity.
struct SnapshotMaxima {
  std::uint32_t lengthened_distance_count = 0;  // Liquid-to-air pieces whose liquid_share was raised to 0.05.
  double surface_tension_step_limit = std::numeric_limits<double>::infinity();  // s.
};

// The arrays of one try written by one whole-grid ComputeDistanceToSurface and FindLiquidSurface, as ReadPassOneWords
// reads them.
struct WholeGridTry {
  std::uint64_t step_try = 0;  // Not 0.
  std::vector<std::uint64_t> words;  // ReadPassOneWords after the whole-grid run of this try. Not empty.
  SnapshotMaxima maxima;  // The snapshot of that run.
};

// What a pass left behind, read after its last call.
struct PassObservation {
  std::uint64_t step_try = 0;  // The try of every call of the pass. Not 0.
  std::uint32_t range_count = 0;  // The ranges the pass was to run, 1 or more.
  // The range whose call failed, an index below range_count: no range after it ran. Empty when every call succeeded.
  std::optional<std::uint32_t> failed_range_index;
  std::uint64_t whole_mark = 0;  // The geometry mark of the whole buffers after the last call.
  // ReadPassOneWords of the whole buffers after the last call. Empty when no call has written them (they are bound to
  // no grid): they then hold no try.
  std::vector<std::uint64_t> whole_words;
  SnapshotMaxima whole_maxima;  // The snapshot maxima the whole buffers carry after the last call.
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

// Gives the mark a rule leaves after one call. Requires: nothing; every argument is accepted (a try of 0 gives a mark
// of 0 on success, which no reader trusts).
std::uint64_t ComputeMarkAfterCall(MarkRule rule, std::uint64_t mark_before_call, const RangeCall& call);

// Gives the mark at the end of each pass when `rule` handles every call of `passes` in order, starting from mark 0. A
// pass runs its calls up to and including the failed one, or all range_count of them when none failed. Only
// step_try, range_count and failed_range_index of each pass are read.
std::vector<std::uint64_t> ComputeMarksOfRule(MarkRule rule, std::span<const PassObservation> passes);

// Reads the words of the arrays of the first pass over the whole grid: the corner distance to the liquid
// (block_count x 125 doubles), the centre distance (block_count x 64), then the field words of every cell geometry
// (block_count x 64) and of every face piece geometry (block_count x 240), each in place order; then, each only when it
// has places, the face piece centres (block_count x 240, 3 words), the cell eighths (block_count x 64, 12 words), the
// cell liquid moments (block_count x 64, 4 words), the curvature records (block_count x 64, 20 words: the cell place,
// the centre distance and the 18 distances at the curvature points), then, over the one-material copies in order, the
// curvature records of every copy, the cell liquid moments of every copy, the corner distances of every copy and the
// centre distances of every copy. The buffers may be on either processor.
// Returns an empty list when the cell geometry and the face piece geometry are both bound to no grid: no call has
// written the buffers, so they hold no try.
// Requires: `buffers` was written by FindLiquidSurface for a grid of `block_count` blocks, or never written.
// Fails: kBadInput          the cell or face piece geometry is bound to a grid of another block count, or an array that
//                           has places has fewer than block_count x its places per block
//        kWrongGridVersion  only one of the cell geometry and the face piece geometry is bound
//        kRunOnCallFailed   a copy from the GPU failed
// On failure nothing is returned.
std::expected<std::vector<std::uint64_t>, PressureFailure>
ReadPassOneWords(const PressureBuffers& buffers, std::uint32_t block_count);

// Gives the tries that the whole buffers hold: those whose words and maxima equal `whole_words` and `whole_maxima`
// (the limit to the bit), in the order of `whole_grid_tries`. Empty when the words are those of no try, which is also
// the state of a mixture of two tries, of a failed range, or of buffers no call has written (no words). Two tries with
// equal words and maxima are both held.
std::vector<std::uint64_t> FindTriesHeldByWholeBuffers(
    std::span<const WholeGridTry> whole_grid_tries,
    std::span<const std::uint64_t> whole_words,
    const SnapshotMaxima& whole_maxima
);

// Finds the first pass whose whole mark is not the one the effect gives; empty when every pass is right.
//
// Method: the inputs are checked first, in this order, and the first bad one is returned. Then each pass in order,
//   with the tries held of FindTriesHeldByWholeBuffers, the definition in the Idea above: (a) a mark that is not 0 must
//   be one of the tries held; (c) after a failed range the mark must be 0; (b) with no failed range the try of the pass
//   must be held and be the mark.
// Message: a bad input starts with "bad input to the reference" and names the cause: no whole-grid try, a try or a pass
//   whose step_try is 0, a try with no words, a range count of 0, a failed range index at or past the range count,
//   tries whose word counts differ, or a pass with words whose count differs from theirs. A difference gives "pass P"
//   (from 0) with its try, its range count, whether a range failed and which, the mark seen, and the effect: "the whole
//   buffers hold try T" (all tries held, when more than one), or "the whole buffers hold no try" with the first word at
//   which the pass differs from each try; then what the mark must be. It ends with "the marks follow the rule: <name>"
//   for the first wrong rule of MarkRule whose replay over passes 0 to P gives every mark seen, or "the marks follow
//   the rule: copy the piece mark on success" when the marks are those of the rule and so the arrays are what is
//   wrong, or "the marks follow no rule of the reference".
// Requires: nothing beyond the inputs above, which are checked.
std::optional<std::string>
FindFirstMarkDifference(std::span<const WholeGridTry> whole_grid_tries, std::span<const PassObservation> passes);

}  // namespace fluidity::pressure
