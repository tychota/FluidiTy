#include "fluidity/particles/testing/count_rule_reference.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <map>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "fluidity/grid/find_cell_at.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles_error.h"

namespace fluidity::particles {
namespace {

constexpr std::size_t kFullChunkSize = 8;

// Passes after which a chunk of two to seven merges: the first member's count, once this pass has added one.
constexpr int kMergeWaitPassLimit = 16;

// A too small particle with its place in the flat sort.
struct SmallEntry {
  std::uint32_t cell_place;
  std::uint64_t class_first_id;  // The least id of the particle's class in its cell.
  std::uint64_t id;
  int merge_wait_passes;
};

// The class of a too small particle: its cell and its plate side, flags and size level.
using ClassKey = std::tuple<std::uint32_t, std::uint32_t, int, std::uint8_t, std::uint8_t>;

ClassKey ToClassKey(std::uint32_t cell_place, const CountRuleParticle& particle) {
  return {
      cell_place,
      particle.plate_side.plate_id,
      static_cast<int>(particle.plate_side.side),
      particle.flags,
      static_cast<std::uint8_t>(particle.size_level),
  };
}

ChunkFate ToChunkFate(std::span<const SmallEntry> chunk) {
  const std::size_t member_count = chunk.size();
  const int first_member_merge_wait_passes = chunk.front().merge_wait_passes;
  if (member_count == kFullChunkSize) {
    return ChunkFate::kMergesNow;
  }
  if (member_count == 1) {
    return ChunkFate::kLone;
  }
  return first_member_merge_wait_passes + 1 >= kMergeWaitPassLimit ? ChunkFate::kMergesNow : ChunkFate::kWaits;
}

std::string ToText(std::uint64_t value) {
  return std::to_string(value);
}

std::string ToText(const std::vector<std::uint64_t>& ids) {
  std::string text = "{";
  for (std::size_t entry = 0; entry < ids.size(); ++entry) {
    text += (entry == 0 ? "" : ",") + ToText(ids[entry]);
  }
  return text + "}";
}

std::string ToText(ChunkFate fate) {
  switch (fate) {
    case ChunkFate::kMergesNow:
      return "merges now";
    case ChunkFate::kWaits:
      return "waits";
    case ChunkFate::kLone:
      return "lone";
  }
  return "unknown";
}

std::string ToCountText(std::size_t count, const std::string& noun) {
  return count == 1 ? "1 " + noun : ToText(count) + " " + noun + "s";
}

// Returns a sentence when one answer lists a different number of generations than split ids, or of fates than chunks.
// Such an answer cannot be compared entry by entry.
std::string FindMismatchedLists(const std::string& which, const CountRuleExpectation& answer) {
  if (answer.generations.size() != answer.split_ids.size()) {
    return which + " answer has " + ToCountText(answer.generations.size(), "generation entry") + " for "
        + ToCountText(answer.split_ids.size(), "split id");
  }
  if (answer.fates.size() != answer.chunks.size()) {
    return which + " answer has " + ToCountText(answer.fates.size(), "fate") + " for "
        + ToCountText(answer.chunks.size(), "chunk");
  }
  return {};
}

}  // namespace

CountRuleExpectation BuildCountRuleReference(
    const grid::GridTables& tables,
    std::span<const CountRuleParticle> particles,
    CountRule count_rule
) {
  CountRuleExpectation expectation;
  if (count_rule == CountRule::kKeepsItsCount) {
    return expectation;
  }
  const int smallest_size_level = static_cast<int>(tables.frame.size_level_count) - 1;

  // The cell of every particle, the too large ones as (cell place, id, generations), the too small ones as entries.
  std::vector<std::tuple<std::uint32_t, std::uint64_t, int>> large_entries;
  std::vector<SmallEntry> small_entries;
  std::map<ClassKey, std::uint64_t> first_id_of_class;
  std::vector<std::pair<std::size_t, std::uint32_t>> small_particles;  // (index in `particles`, cell place)
  for (std::size_t index = 0; index < particles.size(); ++index) {
    const CountRuleParticle& particle = particles[index];
    const grid::CellPlaceIndex cell = grid::FindCellAt(tables, particle.position);
    assert(cell.value != grid::kNoIndex);
    const int cell_size_level = static_cast<int>(grid::ToSizeLevel(tables, grid::ToCellBlockIndex(cell)));
    const int particle_size_level = static_cast<int>(ToSizeLevel(particle.size_level));
    if (particle_size_level < cell_size_level) {
      const int generations = cell_size_level == smallest_size_level ? cell_size_level - particle_size_level : 1;
      large_entries.emplace_back(cell.value, particle.id, generations);
    } else if (particle_size_level > cell_size_level) {
      small_particles.emplace_back(index, cell.value);
      const ClassKey key = ToClassKey(cell.value, particle);
      const auto found = first_id_of_class.find(key);
      if (found == first_id_of_class.end()) {
        first_id_of_class.emplace(key, particle.id);
      } else {
        found->second = std::min(found->second, particle.id);
      }
    }
  }

  std::ranges::sort(large_entries);
  for (const auto& [cell_place, id, generations] : large_entries) {
    expectation.split_ids.push_back(id);
    expectation.generations.push_back(generations);
  }

  for (const auto& [index, cell_place] : small_particles) {
    const CountRuleParticle& particle = particles[index];
    small_entries.push_back({
        .cell_place = cell_place,
        .class_first_id = first_id_of_class.at(ToClassKey(cell_place, particle)),
        .id = particle.id,
        .merge_wait_passes = particle.merge_wait_passes,
    });
  }
  std::ranges::sort(small_entries, [](const SmallEntry& left, const SmallEntry& right) {
    return std::tie(left.cell_place, left.class_first_id, left.id)
        < std::tie(right.cell_place, right.class_first_id, right.id);
  });

  // Cut each class, which is a run of entries with one (cell place, class first id), into chunks of eight.
  std::size_t class_begin = 0;
  while (class_begin < small_entries.size()) {
    std::size_t class_end = class_begin;
    while (class_end < small_entries.size()
           && small_entries[class_end].cell_place == small_entries[class_begin].cell_place
           && small_entries[class_end].class_first_id == small_entries[class_begin].class_first_id) {
      ++class_end;
    }
    for (std::size_t chunk_begin = class_begin; chunk_begin < class_end; chunk_begin += kFullChunkSize) {
      const std::size_t chunk_end = std::min(chunk_begin + kFullChunkSize, class_end);
      std::vector<std::uint64_t> chunk;
      for (std::size_t entry = chunk_begin; entry < chunk_end; ++entry) {
        chunk.push_back(small_entries[entry].id);
      }
      expectation.chunks.push_back(std::move(chunk));
      expectation.fates.push_back(
          ToChunkFate(std::span<const SmallEntry>(small_entries).subspan(chunk_begin, chunk_end - chunk_begin))
      );
    }
    class_begin = class_end;
  }
  return expectation;
}

std::string FindFirstCountRuleDifference(const CountRuleExpectation& expected, const CountRuleExpectation& actual) {
  if (const std::string mismatch = FindMismatchedLists("the expected", expected); !mismatch.empty()) {
    return mismatch;
  }
  if (const std::string mismatch = FindMismatchedLists("the actual", actual); !mismatch.empty()) {
    return mismatch;
  }
  for (const std::uint64_t id : expected.split_ids) {
    if (std::ranges::find(actual.split_ids, id) == actual.split_ids.end()) {
      return "the split of particle " + ToText(id) + " is missing";
    }
  }
  for (const std::uint64_t id : actual.split_ids) {
    if (std::ranges::find(expected.split_ids, id) == expected.split_ids.end()) {
      return "particle " + ToText(id) + " is split, but it is not too large";
    }
  }
  const std::size_t shared_split_count = std::min(actual.split_ids.size(), expected.split_ids.size());
  for (std::size_t entry = 0; entry < shared_split_count; ++entry) {
    if (actual.split_ids[entry] != expected.split_ids[entry]) {
      return "split id " + ToText(entry) + " is " + ToText(actual.split_ids[entry]) + ", expected "
          + ToText(expected.split_ids[entry]) + " (cell place, then id)";
    }
  }
  if (actual.split_ids.size() != expected.split_ids.size()) {
    return "the actual answer has " + ToCountText(actual.split_ids.size(), "split id") + ", expected "
        + ToText(expected.split_ids.size());
  }
  // The split ids are now equal, so the generations have one entry per split id in both answers.
  for (std::size_t entry = 0; entry < expected.generations.size(); ++entry) {
    if (actual.generations[entry] != expected.generations[entry]) {
      return "particle " + ToText(expected.split_ids[entry]) + " is split in "
          + ToCountText(static_cast<std::size_t>(actual.generations[entry]), "generation") + ", expected "
          + ToText(static_cast<std::uint64_t>(expected.generations[entry]));
    }
  }
  const std::size_t shared_chunk_count = std::min(actual.chunks.size(), expected.chunks.size());
  for (std::size_t chunk = 0; chunk < shared_chunk_count; ++chunk) {
    if (actual.chunks[chunk] != expected.chunks[chunk]) {
      return "chunk " + ToText(chunk) + " is " + ToText(actual.chunks[chunk]) + ", expected "
          + ToText(expected.chunks[chunk]);
    }
  }
  if (actual.chunks.size() != expected.chunks.size()) {
    return "the actual answer has " + ToCountText(actual.chunks.size(), "chunk") + ", expected "
        + ToText(expected.chunks.size());
  }
  // The chunks are now equal, so the fates have one entry per chunk in both answers.
  for (std::size_t chunk = 0; chunk < expected.fates.size(); ++chunk) {
    if (actual.fates[chunk] != expected.fates[chunk]) {
      return "chunk " + ToText(chunk) + " " + ToText(expected.chunks[chunk]) + " has fate '"
          + ToText(actual.fates[chunk]) + "', expected '" + ToText(expected.fates[chunk]) + "'";
    }
  }
  return {};
}

}  // namespace fluidity::particles
