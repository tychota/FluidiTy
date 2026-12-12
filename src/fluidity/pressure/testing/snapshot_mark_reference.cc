#include "fluidity/pressure/testing/snapshot_mark_reference.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/pressure/failure_mapping.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/smoothed_distance_math.h"
#include "fluidity/pressure/surface_tension.h"
#include "fluidity/pressure/testing/pressure_scenes.h"
#include "fluidity/pressure/viscosity_geometry.h"

namespace fluidity::pressure {
namespace {

constexpr std::size_t kCornerPlacesPerBlock = grid::kCornerPlacesPerBlock;
constexpr std::size_t kCellPlacesPerBlock = grid::kCellPlacesPerBlock;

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

// Appends the words of each of the first `place_count` records of `array`, which may be on either processor, as
// `append_words` gives them. An array with no place adds nothing; one with places but fewer than `place_count` is a bad
// input.
template <typename Value>
std::expected<void, PressureFailure> ReadValueWords(
    const Buffer<Value>& array,
    std::size_t place_count,
    const std::function<void(const Value&, std::vector<std::uint64_t>&)>& append_words,
    std::vector<std::uint64_t>& words
) {
  if (array.size() == 0) {
    return {};
  }
  if (array.size() < place_count) {
    return std::unexpected(PressureFailure{.error = PressureError::kBadInput});
  }
  std::vector<Value> records(place_count);
  const std::expected<void, BufferError> read = ReadBuffer<Value>(array, 0, std::span<Value>(records));
  if (!read.has_value()) {
    return std::unexpected(ToPressureFailure(read.error(), place_count * sizeof(Value)));
  }
  for (const Value& record : records) {
    append_words(record, words);
  }
  return {};
}

std::uint64_t ToWord(double value) {
  return std::bit_cast<std::uint64_t>(value);
}

void ApplyVec3Words(const Vec3& value, std::vector<std::uint64_t>& words) {
  words.push_back(ToWord(value.x));
  words.push_back(ToWord(value.y));
  words.push_back(ToWord(value.z));
}

// The padding after the cell place of a curvature record is skipped.
void ApplyCurvatureWords(const DistancesAtCurvaturePoints& record, std::vector<std::uint64_t>& words) {
  words.push_back(record.cell_index.value);
  words.push_back(ToWord(record.centre_distance));
  for (const double distance : record.distance) {
    words.push_back(ToWord(distance));
  }
}

void ApplyLiquidMomentsWords(const CellLiquidMoments& record, std::vector<std::uint64_t>& words) {
  words.push_back(ToWord(record.liquid_volume));
  ApplyVec3Words(record.liquid_moment, words);
}

void ApplyCellEighthWords(const CellEighthGeometry& record, std::vector<std::uint64_t>& words) {
  for (const double volume : record.filled_volume_in_cell_eighth) {
    words.push_back(ToWord(volume));
  }
  ApplyVec3Words(record.liquid_covered_solid_centre, words);
  words.push_back(ToWord(record.liquid_covered_area));
}

void ApplyFacePieceCentreWords(const FacePieceCentre& record, std::vector<std::uint64_t>& words) {
  ApplyVec3Words(record.liquid_covered_open_centre, words);
}

bool ComputeAreMaximaEqual(const SnapshotMaxima& first, const SnapshotMaxima& second) {
  return first.lengthened_distance_count == second.lengthened_distance_count
      && ToWord(first.surface_tension_step_limit) == ToWord(second.surface_tension_step_limit);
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
    if (whole_grid_tries[index].words.empty()) {
      text << "bad input to the reference: whole-grid try " << index << " has no words";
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
    if (!pass.whole_words.empty() && pass.whole_words.size() != whole_grid_tries[0].words.size()) {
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

// Says what the pass left, in words: the tries the whole buffers hold, or that they hold none.
std::string ToHeldMessage(
    const PassObservation& pass,
    std::span<const WholeGridTry> whole_grid_tries,
    std::span<const std::uint64_t> tries_held
) {
  std::ostringstream text;
  if (tries_held.empty()) {
    if (pass.whole_words.empty()) {
      text << "the whole buffers hold no try (no call has written them)";
      return text.str();
    }
    text << "the whole buffers hold no try (first different word:";
    for (const WholeGridTry& whole_grid_try : whole_grid_tries) {
      text << " try " << whole_grid_try.step_try << " at "
           << FindFirstDifferentWord(whole_grid_try.words, pass.whole_words) << ";";
    }
    text << ")";
    return text.str();
  }
  text << "the whole buffers hold try";
  for (const std::uint64_t held : tries_held) {
    text << " " << held;
  }
  return text.str();
}

// Says what the pass left and what the mark should have been.
std::string ToPassMessage(
    std::size_t pass_index,
    const PassObservation& pass,
    std::span<const WholeGridTry> whole_grid_tries,
    std::span<const std::uint64_t> tries_held,
    const char* requirement
) {
  std::ostringstream text;
  text << "pass " << pass_index << " (try " << pass.step_try << ", " << pass.range_count << " ranges, ";
  if (pass.failed_range_index.has_value()) {
    text << "range " << *pass.failed_range_index << " failed";
  } else {
    text << "no range failed";
  }
  text << "): the mark is " << pass.whole_mark << " and " << ToHeldMessage(pass, whole_grid_tries, tries_held) << ", "
       << requirement << " ";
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

namespace {

// Appends the words of a grid value array bound to `block_count` blocks, as `append_words` gives each place.
template <typename Value, int kPlacesPerBlock>
std::expected<void, PressureFailure> ReadGridValueWords(
    const grid::GridValues<Value, kPlacesPerBlock>& values,
    std::uint32_t block_count,
    const std::function<void(const Value&, std::vector<std::uint64_t>&)>& append_words,
    std::vector<std::uint64_t>& words
) {
  std::vector<Value> places(std::size_t{block_count} * kPlacesPerBlock);
  if (const std::expected<void, grid::GridFailure> read = grid::ReadValues(values, std::span(places));
      !read.has_value()) {
    return std::unexpected(ToPressureFailure(read.error()));
  }
  for (const Value& place : places) {
    append_words(place, words);
  }
  return {};
}

void ApplyCellGeometryWords(const CellGeometry& value, std::vector<std::uint64_t>& words) {
  for (const std::uint64_t word : ToFieldWords(value)) {
    words.push_back(word);
  }
}

void ApplyFacePieceGeometryWords(const FacePieceGeometry& value, std::vector<std::uint64_t>& words) {
  for (const std::uint64_t word : ToFieldWords(value)) {
    words.push_back(word);
  }
}

// The two distance arrays and the two geometry arrays that every call writes.
std::expected<void, PressureFailure>
ReadMainWords(const PressureArrays& arrays, std::uint32_t block_count, std::vector<std::uint64_t>& words) {
  const std::size_t cell_place_count = std::size_t{block_count} * kCellPlacesPerBlock;
  const std::size_t corner_place_count = std::size_t{block_count} * kCornerPlacesPerBlock;
  if (const std::expected<void, PressureFailure> corners =
          ReadDoubleWords(arrays.corner_distance_to_liquid, corner_place_count, words);
      !corners.has_value()) {
    return corners;
  }
  if (const std::expected<void, PressureFailure> centres =
          ReadDoubleWords(arrays.centre_distance, cell_place_count, words);
      !centres.has_value()) {
    return centres;
  }
  if (const std::expected<void, PressureFailure> cells = ReadGridValueWords<CellGeometry, grid::kCellPlacesPerBlock>(
          arrays.cell_geometry,
          block_count,
          ApplyCellGeometryWords,
          words
      );
      !cells.has_value()) {
    return cells;
  }
  return ReadGridValueWords<FacePieceGeometry, grid::kFacePlacesPerBlock>(
      arrays.face_piece_geometry,
      block_count,
      ApplyFacePieceGeometryWords,
      words
  );
}

// The viscous arrays, each when it is bound to a grid.
std::expected<void, PressureFailure>
ReadViscousWords(const PressureArrays& arrays, std::uint32_t block_count, std::vector<std::uint64_t>& words) {
  if (arrays.face_piece_centres.grid_version().value != 0) {
    if (const std::expected<void, PressureFailure> centres =
            ReadGridValueWords<FacePieceCentre, grid::kFacePlacesPerBlock>(
                arrays.face_piece_centres,
                block_count,
                ApplyFacePieceCentreWords,
                words
            );
        !centres.has_value()) {
      return centres;
    }
  }
  if (arrays.cell_eighths.grid_version().value == 0) {
    return {};
  }
  return ReadGridValueWords<CellEighthGeometry, grid::kCellPlacesPerBlock>(
      arrays.cell_eighths,
      block_count,
      ApplyCellEighthWords,
      words
  );
}

// The liquid moments and curvature records of the call, then of each one-material copy, each array when it has places.
std::expected<void, PressureFailure>
ReadMomentWords(const PressureArrays& arrays, std::uint32_t block_count, std::vector<std::uint64_t>& words) {
  const std::size_t cell_place_count = std::size_t{block_count} * kCellPlacesPerBlock;
  const std::array<std::expected<void, PressureFailure>, 2> own_arrays = {
      ReadValueWords<CellLiquidMoments>(arrays.cell_liquid_moments, cell_place_count, ApplyLiquidMomentsWords, words),
      ReadValueWords<DistancesAtCurvaturePoints>(
          arrays.curvature_point_distances,
          cell_place_count,
          ApplyCurvatureWords,
          words
      ),
  };
  for (const std::expected<void, PressureFailure>& own : own_arrays) {
    if (!own.has_value()) {
      return own;
    }
  }
  for (const Buffer<DistancesAtCurvaturePoints>& copy : arrays.one_material_curvature_point_distances) {
    if (const std::expected<void, PressureFailure> read =
            ReadValueWords<DistancesAtCurvaturePoints>(copy, cell_place_count, ApplyCurvatureWords, words);
        !read.has_value()) {
      return read;
    }
  }
  for (const Buffer<CellLiquidMoments>& copy : arrays.one_material_cell_liquid_moments) {
    if (const std::expected<void, PressureFailure> read =
            ReadValueWords<CellLiquidMoments>(copy, cell_place_count, ApplyLiquidMomentsWords, words);
        !read.has_value()) {
      return read;
    }
  }
  return {};
}

// The distances of each one-material copy, each array when it has places.
std::expected<void, PressureFailure>
ReadCopyDistanceWords(const PressureArrays& arrays, std::uint32_t block_count, std::vector<std::uint64_t>& words) {
  const std::size_t cell_place_count = std::size_t{block_count} * kCellPlacesPerBlock;
  const std::size_t corner_place_count = std::size_t{block_count} * kCornerPlacesPerBlock;
  for (const Buffer<double>& copy : arrays.one_material_corner_distances) {
    if (copy.size() == 0) {
      continue;
    }
    if (const std::expected<void, PressureFailure> read = ReadDoubleWords(copy, corner_place_count, words);
        !read.has_value()) {
      return read;
    }
  }
  for (const Buffer<double>& copy : arrays.one_material_centre_distances) {
    if (copy.size() == 0) {
      continue;
    }
    if (const std::expected<void, PressureFailure> read = ReadDoubleWords(copy, cell_place_count, words);
        !read.has_value()) {
      return read;
    }
  }
  return {};
}

}  // namespace

std::expected<std::vector<std::uint64_t>, PressureFailure>
ReadPassOneWords(const PressureBuffers& buffers, std::uint32_t block_count) {
  const PressureArrays& arrays = ToPressureArrays(buffers);
  std::vector<std::uint64_t> words;
  const bool is_cell_geometry_unbound = arrays.cell_geometry.grid_version().value == 0;
  const bool is_face_piece_geometry_unbound = arrays.face_piece_geometry.grid_version().value == 0;
  if (is_cell_geometry_unbound && is_face_piece_geometry_unbound) {
    return words;
  }
  for (const auto read_words : {ReadMainWords, ReadViscousWords, ReadMomentWords, ReadCopyDistanceWords}) {
    if (const std::expected<void, PressureFailure> read = read_words(arrays, block_count, words); !read.has_value()) {
      return std::unexpected(read.error());
    }
  }
  return words;
}

std::vector<std::uint64_t> FindTriesHeldByWholeBuffers(
    std::span<const WholeGridTry> whole_grid_tries,
    std::span<const std::uint64_t> whole_words,
    const SnapshotMaxima& whole_maxima
) {
  std::vector<std::uint64_t> tries_held;
  if (whole_words.empty()) {
    return tries_held;
  }
  for (const WholeGridTry& whole_grid_try : whole_grid_tries) {
    if (std::ranges::equal(whole_grid_try.words, whole_words)
        && ComputeAreMaximaEqual(whole_grid_try.maxima, whole_maxima)) {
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
    const std::vector<std::uint64_t> tries_held =
        FindTriesHeldByWholeBuffers(whole_grid_tries, pass.whole_words, pass.whole_maxima);
    const bool is_mark_zero = pass.whole_mark == 0;
    const bool is_mark_held = std::ranges::find(tries_held, pass.whole_mark) != tries_held.end();
    const bool is_own_try_held = std::ranges::find(tries_held, pass.step_try) != tries_held.end();
    const char* requirement = nullptr;
    if (!is_mark_zero && !is_mark_held) {
      requirement = "so a mark that is not 0 must be a try the whole buffers hold.";
    } else if (pass.failed_range_index.has_value() && !is_mark_zero) {
      requirement = "so after a failed range the mark must be 0.";
    } else if (!pass.failed_range_index.has_value() && (!is_own_try_held || pass.whole_mark != pass.step_try)) {
      requirement = "so after a pass that succeeded the whole buffers must hold its try and the mark must be that try.";
    }
    if (requirement != nullptr) {
      return ToPassMessage(pass_index, pass, whole_grid_tries, tries_held, requirement)
          + ToRuleMessage(passes, pass_index + 1);
    }
  }
  return std::nullopt;
}

}  // namespace fluidity::pressure
