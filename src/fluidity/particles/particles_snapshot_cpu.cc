#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/particles/group_particles_by_block_steps.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/particles_error_message.h"
#include "fluidity/particles/particles_snapshot.h"
#include "fluidity/particles/particles_storage.h"

namespace fluidity::particles {
namespace {

ParticlesFailure ToFailure(ParticlesError error, std::size_t material_index, double magnitude) {
  return {.error = error, .material_index = static_cast<std::uint32_t>(material_index), .magnitude = magnitude};
}

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters): a material index and a byte count, as the call sites name them.
ParticlesFailure ToBufferFailure(BufferError error, std::size_t material_index, std::uint64_t bytes_asked) {
  ParticlesFailure failure = ToParticlesFailure(error, bytes_asked);
  failure.material_index = static_cast<std::uint32_t>(material_index);
  return failure;
}

// Reads the first `value_count` committed values of `pair` into `values`. An array the material does not carry has an
// empty committed buffer and is left empty.
template <BufferValue Value>
std::expected<void, ParticlesFailure> ReadArray(
    const ArrayPair<Value>& pair,
    std::size_t value_count,
    std::size_t material_index,
    std::vector<Value>& values
) {
  if (pair.committed.size() == 0) {
    return {};
  }
  std::vector<Value> read(value_count);
  if (value_count != 0) {
    const std::expected<void, BufferError> copied = ReadBuffer(pair.committed, 0, std::span<Value>(read));
    if (!copied.has_value()) {
      return std::unexpected(ToBufferFailure(copied.error(), material_index, value_count * sizeof(Value)));
    }
  }
  values = std::move(read);
  return {};
}

// Reads one array when `is_asked`, as ReadArray does, and does nothing otherwise.
template <BufferValue Value>
std::expected<void, ParticlesFailure> ReadAskedArray(
    bool is_asked,
    const ArrayPair<Value>& pair,
    std::size_t value_count,
    std::size_t material_index,
    std::vector<Value>& values
) {
  if (!is_asked) {
    return {};
  }
  return ReadArray(pair, value_count, material_index, values);
}

// Reads the arrays of one material that `fields` asks for, and the constant ones.
std::expected<void, ParticlesFailure> ReadMaterial(
    const MaterialStorage& arrays,
    const MaterialParticlesSettings& settings,
    std::size_t particle_count,
    std::size_t material_index,
    SnapshotFields fields,
    ParticlesSnapshot::Material& material
) {
  const auto is_asked = [&fields](Field field) {
    return fields.all || HasField(fields.fields, field);
  };
  material.material_id = settings.material_id;
  material.ingredient_count = settings.ingredient_count;
  material.particle_count = particle_count;
  const std::size_t fraction_count = particle_count * settings.ingredient_count;
  const std::array<std::expected<void, ParticlesFailure>, 15> results = {
      ReadArray(arrays.id, particle_count, material_index, material.id),
      ReadArray(arrays.rest_volume, particle_count, material_index, material.rest_volume),
      ReadArray(arrays.size_level, particle_count, material_index, material.size_level),
      ReadArray(arrays.ingredient_fractions, fraction_count, material_index, material.ingredient_fractions),
      ReadAskedArray(is_asked(Field::kMass), arrays.mass, particle_count, material_index, material.mass),
      ReadAskedArray(is_asked(Field::kPosition), arrays.position, particle_count, material_index, material.position),
      ReadAskedArray(
          is_asked(Field::kVelocityForNextStep),
          arrays.velocity_for_next_step,
          particle_count,
          material_index,
          material.velocity_for_next_step
      ),
      ReadAskedArray(
          is_asked(Field::kFittedVelocityChange),
          arrays.fitted_velocity_change,
          particle_count,
          material_index,
          material.fitted_velocity_change
      ),
      ReadAskedArray(
          is_asked(Field::kVolumeRatio),
          arrays.volume_ratio,
          particle_count,
          material_index,
          material.volume_ratio
      ),
      ReadAskedArray(is_asked(Field::kFlags), arrays.flags, particle_count, material_index, material.flags),
      ReadAskedArray(
          is_asked(Field::kSpringyDeformation),
          arrays.springy_deformation,
          particle_count,
          material_index,
          material.springy_deformation
      ),
      ReadAskedArray(
          is_asked(Field::kPermanentVolumeChange),
          arrays.permanent_volume_change,
          particle_count,
          material_index,
          material.permanent_volume_change
      ),
      ReadAskedArray(
          is_asked(Field::kPlateSide),
          arrays.plate_side,
          particle_count,
          material_index,
          material.plate_side
      ),
      ReadAskedArray(
          is_asked(Field::kMergeWaitPasses),
          arrays.merge_wait_passes,
          particle_count,
          material_index,
          material.merge_wait_passes
      ),
      ReadAskedArray(
          fields.all,
          arrays.position_when_grouped,
          particle_count,
          material_index,
          material.position_when_grouped
      ),
  };
  for (const std::expected<void, ParticlesFailure>& result : results) {
    if (!result.has_value()) {
      return result;
    }
  }
  return {};
}

// How many values of an array a material carries: `per_particle` for each particle, or none when the material does not
// carry the array.
std::size_t ComputeExpectedSize(bool is_carried, std::size_t particle_count, std::size_t per_particle) {
  return is_carried ? particle_count * per_particle : 0;
}

// NOLINTBEGIN(bugprone-easily-swappable-parameters): a found size and an expected size, as the call sites name them.
// Says whether an array of `found_size` values is what the material should give: all of its values, or none when it
// does not carry the array. A carried array that is empty or an array that is not carried but given is kWrongFields,
// any other size kBadInput.
std::expected<void, ParticlesFailure>
CheckArraySize(std::size_t found_size, std::size_t expected_size, std::size_t material_index) {
  if (found_size == expected_size) {
    return {};
  }
  const bool is_missing_or_unexpected = found_size == 0 || expected_size == 0;
  const ParticlesError error = is_missing_or_unexpected ? ParticlesError::kWrongFields : ParticlesError::kBadInput;
  return std::unexpected(ToFailure(error, material_index, static_cast<double>(found_size)));
}

// NOLINTEND(bugprone-easily-swappable-parameters)

// Checks the sizes of every array of one material of a full snapshot against what the settings carry.
std::expected<void, ParticlesFailure> CheckMaterialArrays(
    const MaterialParticlesSettings& settings,
    const ParticlesSnapshot::Material& material,
    std::size_t material_index
) {
  const std::size_t count = material.particle_count;
  const bool may_be_split_and_merged = settings.count_rule == CountRule::kMayBeSplitAndMerged;
  const bool has_fractions = settings.ingredient_count > 1;
  const ExtraFields& extra = settings.extra_fields;
  const std::array<std::expected<void, ParticlesFailure>, 15> results = {
      CheckArraySize(material.id.size(), count, material_index),
      CheckArraySize(material.rest_volume.size(), count, material_index),
      CheckArraySize(material.size_level.size(), count, material_index),
      CheckArraySize(
          material.ingredient_fractions.size(),
          ComputeExpectedSize(has_fractions, count, settings.ingredient_count),
          material_index
      ),
      CheckArraySize(material.mass.size(), count, material_index),
      CheckArraySize(material.position.size(), count, material_index),
      CheckArraySize(material.velocity_for_next_step.size(), count, material_index),
      CheckArraySize(material.fitted_velocity_change.size(), count, material_index),
      CheckArraySize(material.volume_ratio.size(), count, material_index),
      CheckArraySize(material.flags.size(), count, material_index),
      CheckArraySize(
          material.springy_deformation.size(),
          ComputeExpectedSize(extra.has_springy_deformation, count, 1),
          material_index
      ),
      CheckArraySize(
          material.permanent_volume_change.size(),
          ComputeExpectedSize(extra.has_permanent_volume_change, count, 1),
          material_index
      ),
      CheckArraySize(material.plate_side.size(), ComputeExpectedSize(extra.has_plate_side, count, 1), material_index),
      CheckArraySize(
          material.merge_wait_passes.size(),
          ComputeExpectedSize(may_be_split_and_merged, count, 1),
          material_index
      ),
      CheckArraySize(material.position_when_grouped.size(), count, material_index),
  };
  for (const std::expected<void, ParticlesFailure>& result : results) {
    if (!result.has_value()) {
      return result;
    }
  }
  return {};
}

// Checks a full snapshot against the settings: its form, then each material's identity, count and array sizes.
std::expected<void, ParticlesFailure>
CheckSnapshotAgainstSettings(const ParticlesSettings& settings, const ParticlesSnapshot& snapshot) {
  if (!snapshot.is_full || snapshot.materials.size() != settings.materials.size()) {
    return std::unexpected(
        ParticlesFailure{
            .error = ParticlesError::kBadInput,
            .magnitude = static_cast<double>(snapshot.materials.size()),
        }
    );
  }
  for (std::size_t material_index = 0; material_index < settings.materials.size(); ++material_index) {
    const MaterialParticlesSettings& material_settings = settings.materials[material_index];
    const ParticlesSnapshot::Material& material = snapshot.materials[material_index];
    if (material.material_id != material_settings.material_id
        || material.ingredient_count != material_settings.ingredient_count) {
      return std::unexpected(ToFailure(ParticlesError::kWrongFields, material_index, 0));
    }
    if (material.particle_count > material_settings.max_particle_count) {
      return std::unexpected(
          ToFailure(ParticlesError::kTooManyParticles, material_index, static_cast<double>(material.particle_count))
      );
    }
    if (const std::expected<void, ParticlesFailure> sizes =
            CheckMaterialArrays(material_settings, material, material_index);
        !sizes.has_value()) {
      return sizes;
    }
  }
  return {};
}

// Finds the cell place of every position_when_grouped, the stored order's key, and checks that (cell place, id) ascends
// through the material. Writes the cell places to `places`, one for each particle.
//
// A particle with the same cell place as the one before it must have the larger id: the rule of grouping (cell place,
// then ascending id), written here from the rule, not taken from a test's reference.
std::expected<void, ParticlesFailure> CheckStoredOrder(
    const grid::GridTables& tables,
    const ParticlesSnapshot::Material& material,
    std::size_t material_index,
    std::vector<std::uint64_t>& places
) {
  places.assign(material.particle_count, 0);
  for (std::size_t index = 0; index < material.particle_count; ++index) {
    const std::uint64_t place = ComputeGroupingKey(tables, material.position_when_grouped[index], 0);
    places[index] = place;
    const auto fail = [&] {
      return std::unexpected(
          ParticlesFailure{
              .error = ParticlesError::kGroupingStale,
              .material_index = static_cast<std::uint32_t>(material_index),
              .particle_id = material.id[index],
              .magnitude = static_cast<double>(index),
          }
      );
    };
    if (place == kOutsideGridGroupingKey) {
      return fail();
    }
    if (index == 0) {
      continue;
    }
    const bool is_place_ahead = place > places[index - 1];
    const bool is_same_place_with_larger_id = place == places[index - 1] && material.id[index] > material.id[index - 1];
    if (!is_place_ahead && !is_same_place_with_larger_id) {
      return fail();
    }
  }
  return {};
}

// Writes group_begin and cell_begin for `block_count` blocks from the ascending cell places of the particles.
//
// The begin of a block is the index of its first particle, or of the next block's when it has none. The begin of a cell
// place, counted from its block's begin, is the index of its first particle or of the next place's. Counts first, then
// running sums, so no entry depends on a walk that skips empty places.
void BuildTables(
    std::span<const std::uint64_t> places,
    std::uint32_t block_count,
    std::vector<std::uint64_t>& group_begin,
    std::vector<std::uint32_t>& cell_begin
) {
  constexpr std::size_t kPlaces = grid::kCellPlacesPerBlock;
  std::vector<std::uint64_t> particles_in_place(std::size_t{block_count} * kPlaces, 0);
  for (const std::uint64_t place : places) {
    particles_in_place[place] += 1;
  }
  group_begin.assign(std::size_t{block_count} + 1, 0);
  cell_begin.assign(std::size_t{block_count} * kPlaces, 0);
  for (std::size_t block = 0; block < block_count; ++block) {
    std::uint64_t particles_before_place = 0;
    for (std::size_t place = 0; place < kPlaces; ++place) {
      cell_begin[(block * kPlaces) + place] = static_cast<std::uint32_t>(particles_before_place);
      particles_before_place += particles_in_place[(block * kPlaces) + place];
    }
    group_begin[block + 1] = group_begin[block] + particles_before_place;
  }
}

// Writes `values` into the first values.size() entries of a committed buffer. Nothing for an empty array.
template <BufferValue Value>
std::expected<void, ParticlesFailure>
WriteArray(const std::vector<Value>& values, ArrayPair<Value>& pair, std::size_t material_index) {
  if (values.empty()) {
    return {};
  }
  const std::expected<void, BufferError> written = WriteBuffer(std::span<const Value>(values), pair.committed, 0);
  if (!written.has_value()) {
    return std::unexpected(ToBufferFailure(written.error(), material_index, values.size() * sizeof(Value)));
  }
  return {};
}

std::expected<void, ParticlesFailure> WriteMaterial(
    const ParticlesSnapshot::Material& material,
    std::size_t material_index,
    std::span<const std::uint64_t> places,
    std::uint32_t block_count,
    MaterialStorage& arrays
) {
  const std::array<std::expected<void, ParticlesFailure>, 15> results = {
      WriteArray(material.id, arrays.id, material_index),
      WriteArray(material.rest_volume, arrays.rest_volume, material_index),
      WriteArray(material.size_level, arrays.size_level, material_index),
      WriteArray(material.ingredient_fractions, arrays.ingredient_fractions, material_index),
      WriteArray(material.mass, arrays.mass, material_index),
      WriteArray(material.position, arrays.position, material_index),
      WriteArray(material.velocity_for_next_step, arrays.velocity_for_next_step, material_index),
      WriteArray(material.fitted_velocity_change, arrays.fitted_velocity_change, material_index),
      WriteArray(material.volume_ratio, arrays.volume_ratio, material_index),
      WriteArray(material.flags, arrays.flags, material_index),
      WriteArray(material.springy_deformation, arrays.springy_deformation, material_index),
      WriteArray(material.permanent_volume_change, arrays.permanent_volume_change, material_index),
      WriteArray(material.plate_side, arrays.plate_side, material_index),
      WriteArray(material.merge_wait_passes, arrays.merge_wait_passes, material_index),
      WriteArray(material.position_when_grouped, arrays.position_when_grouped, material_index),
  };
  for (const std::expected<void, ParticlesFailure>& result : results) {
    if (!result.has_value()) {
      return result;
    }
  }
  if (block_count == 0) {
    return {};
  }
  std::vector<std::uint64_t> group_begin;
  std::vector<std::uint32_t> cell_begin;
  BuildTables(places, block_count, group_begin, cell_begin);
  if (const std::expected<void, ParticlesFailure> written = WriteArray(group_begin, arrays.group_begin, material_index);
      !written.has_value()) {
    return written;
  }
  return WriteArray(cell_begin, arrays.cell_begin, material_index);
}

}  // namespace

std::expected<ParticlesSnapshot, ParticlesFailure> ReadSnapshot(const Particles& particles, SnapshotFields fields) {
  const ParticlesStorage& storage = ToStorage(particles);
  if (storage.try_in_progress) {
    return std::unexpected(ParticlesFailure{.error = ParticlesError::kTryInProgress});
  }
  if (!fields.all && HasField(fields.fields, Field::kVelocityForThisStep)) {
    return std::unexpected(ParticlesFailure{.error = ParticlesError::kWrongFields});
  }
  ParticlesSnapshot snapshot;
  snapshot.time = storage.time;
  snapshot.state_version = storage.state_version;
  snapshot.next_particle_id = storage.next_particle_id;
  snapshot.is_full = fields.all;
  snapshot.materials.resize(storage.materials.size());
  for (std::size_t material_index = 0; material_index < storage.materials.size(); ++material_index) {
    if (const std::expected<void, ParticlesFailure> read = ReadMaterial(
            storage.arrays[material_index],
            storage.materials[material_index],
            storage.particle_counts[material_index],
            material_index,
            fields,
            snapshot.materials[material_index]
        );
        !read.has_value()) {
      return std::unexpected(read.error());
    }
  }
  return snapshot;
}

std::expected<Particles, ParticlesFailure> BuildParticlesFromSnapshot(
    const ParticlesSettings& settings,
    const ParticlesSnapshot& snapshot,
    const grid::StaggeredGrid& grid,
    RunMemory& run_memory
) {
  // Steps: 1 the snapshot against the settings and the grid  2 the stored order  3 the arrays  4 the numbers
  if (grid.run_on() != RunOn::kCpu) {
    return std::unexpected(ParticlesFailure{.error = ParticlesError::kBadInput});
  }
  // The settings come first: a limit of 0 is bad input whatever the snapshot holds.
  if (const std::expected<void, ParticlesFailure> settings_checked = CheckParticlesSettings(settings);
      !settings_checked.has_value()) {
    return std::unexpected(settings_checked.error());
  }
  if (const std::expected<void, ParticlesFailure> checked = CheckSnapshotAgainstSettings(settings, snapshot);
      !checked.has_value()) {
    return std::unexpected(checked.error());
  }
  // The grid must fit the tables before BuildParticles takes any piece of the run memory, so that a retry can still
  // build.
  const std::uint32_t block_count = grid.counts().cell_blocks;
  if (block_count > settings.max_cell_blocks) {
    return std::unexpected(
        ParticlesFailure{.error = ParticlesError::kTooManyParticles, .magnitude = static_cast<double>(block_count)}
    );
  }

  // Step 2: every material is checked before any piece is taken.
  const grid::GridTables tables = grid.tables(RunOn::kCpu);
  std::vector<std::vector<std::uint64_t>> places(snapshot.materials.size());
  for (std::size_t material_index = 0; material_index < snapshot.materials.size(); ++material_index) {
    if (const std::expected<void, ParticlesFailure> ordered =
            CheckStoredOrder(tables, snapshot.materials[material_index], material_index, places[material_index]);
        !ordered.has_value()) {
      return std::unexpected(ordered.error());
    }
  }

  // Step 3.
  std::expected<Particles, ParticlesFailure> built = BuildParticles(settings, run_memory);
  if (!built.has_value()) {
    return built;
  }
  ParticlesStorage& storage = ToStorage(*built);
  for (std::size_t material_index = 0; material_index < snapshot.materials.size(); ++material_index) {
    if (const std::expected<void, ParticlesFailure> written = WriteMaterial(
            snapshot.materials[material_index],
            material_index,
            places[material_index],
            block_count,
            storage.arrays[material_index]
        );
        !written.has_value()) {
      return std::unexpected(written.error());
    }
    storage.particle_counts[material_index] = snapshot.materials[material_index].particle_count;
  }

  // Step 4: the numbers, once every array is written.
  storage.time = snapshot.time;
  storage.state_version = snapshot.state_version;
  storage.next_particle_id = snapshot.next_particle_id;
  storage.grouping_version = 1;
  storage.grid_version = grid.version();
  storage.grouped_block_count = block_count;
  return built;
}

}  // namespace fluidity::particles
