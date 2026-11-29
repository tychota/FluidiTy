#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <span>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/mat3.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/particles/add_particles.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/particles_error_message.h"
#include "fluidity/particles/particles_storage.h"
#include "fluidity/particles/particles_try.h"

namespace fluidity::particles {
namespace {

ParticlesFailure ToFailure(ParticlesError error, std::size_t material_index, double magnitude) {
  return {.error = error, .material_index = static_cast<std::uint32_t>(material_index), .magnitude = magnitude};
}

bool IsFinite(double value) {
  return std::isfinite(value);
}

bool IsFinite(Vec3 value) {
  return IsFinite(value.x) && IsFinite(value.y) && IsFinite(value.z);
}

bool IsFinite(const Mat3& value) {
  return IsFinite(value.xx) && IsFinite(value.xy) && IsFinite(value.xz) && IsFinite(value.yx) && IsFinite(value.yy)
      && IsFinite(value.yz) && IsFinite(value.zx) && IsFinite(value.zy) && IsFinite(value.zz);
}

// The first entry of `values` that is not finite, or an empty answer.
template <typename Value>
const Value* FindFirstNotFinite(std::span<const Value> values) {
  for (const Value& value : values) {
    if (!IsFinite(value)) {
      return &value;
    }
  }
  return nullptr;
}

// The value to put in a failure's magnitude for a vector or matrix that is not finite: its first entry that is not.
double ToMagnitude(Vec3 value) {
  if (!IsFinite(value.x)) {
    return value.x;
  }
  return IsFinite(value.y) ? value.z : value.y;
}

double ToMagnitude(const Mat3& value) {
  const std::array<double, 9> entries =
      {value.xx, value.xy, value.xz, value.yx, value.yy, value.yz, value.zx, value.zy, value.zz};
  for (const double entry : entries) {
    if (!IsFinite(entry)) {
      return entry;
    }
  }
  return 0;
}

// Says whether the material carries each array beyond the common ones.
struct CarriedArrays {
  bool has_fractions = false;
  bool has_springy_deformation = false;
  bool has_permanent_volume_change = false;
  bool has_plate_side = false;
  bool has_merge_wait_passes = false;
};

// The checks of step 2: an array the material carries must be given, and one it does not carry must not be.
// Returns kWrongFields for the first array that breaks this, or kNone.
ParticlesError FindWrongField(const NewParticles& new_particles, const CarriedArrays& carried) {
  const auto is_wrong = [](bool is_carried, std::size_t given_count) {
    return is_carried != (given_count != 0);
  };
  if (is_wrong(carried.has_fractions, new_particles.ingredient_fractions.size())
      || is_wrong(carried.has_springy_deformation, new_particles.springy_deformation.size())
      || is_wrong(carried.has_permanent_volume_change, new_particles.permanent_volume_change.size())
      || is_wrong(carried.has_plate_side, new_particles.plate_side.size())) {
    return ParticlesError::kWrongFields;
  }
  return ParticlesError::kNone;
}

// Returns the length of the first span that is not `count` long (or empty where that is allowed), or no value.
// Returns 0 together with false when every length is right.
struct WrongLength {
  bool is_wrong = false;
  std::size_t length = 0;
};

WrongLength FindWrongLength(
    const NewParticles& new_particles,
    const CarriedArrays& carried,
    std::size_t count,
    std::size_t ingredient_count
) {
  const auto must_be = [](std::size_t length, std::size_t expected) -> WrongLength {
    return {.is_wrong = length != expected, .length = length};
  };
  const auto may_be_empty = [count](std::size_t length) -> WrongLength {
    return {.is_wrong = length != 0 && length != count, .length = length};
  };
  const std::array<WrongLength, 10> lengths = {
      must_be(new_particles.velocity.size(), count),
      must_be(new_particles.mass.size(), count),
      must_be(new_particles.rest_volume.size(), count),
      must_be(new_particles.size_level.size(), count),
      may_be_empty(new_particles.fitted_velocity_change.size()),
      may_be_empty(new_particles.volume_ratio.size()),
      must_be(new_particles.ingredient_fractions.size(), carried.has_fractions ? count * ingredient_count : 0),
      must_be(new_particles.springy_deformation.size(), carried.has_springy_deformation ? count : 0),
      must_be(new_particles.permanent_volume_change.size(), carried.has_permanent_volume_change ? count : 0),
      must_be(new_particles.plate_side.size(), carried.has_plate_side ? count : 0),
  };
  for (const WrongLength& length : lengths) {
    if (length.is_wrong) {
      return length;
    }
  }
  return {};
}

ParticlesFailure ToBadInput(std::size_t material_index, double value) {
  return ToFailure(ParticlesError::kBadInput, material_index, value);
}

// The failure for the first value of `values` that is not finite and positive, or no failure.
std::expected<void, ParticlesFailure> CheckPositive(std::span<const double> values, std::size_t material_index) {
  for (const double value : values) {
    // A NaN is not finite, so it is reported with the values that are not positive.
    if (!IsFinite(value) || value <= 0) {
      return std::unexpected(ToBadInput(material_index, value));
    }
  }
  return {};
}

// The ingredient fractions of every particle must be finite, at least 0, and sum to 1 within kFractionSumTolerance.
std::expected<void, ParticlesFailure> CheckFractions(
    std::span<const double> ingredient_fractions,
    const MaterialParticlesSettings& settings,
    std::size_t material_index
) {
  const std::size_t ingredient_count = settings.ingredient_count;
  for (std::size_t first = 0; first + ingredient_count <= ingredient_fractions.size(); first += ingredient_count) {
    double fraction_sum = 0;
    for (const double fraction : ingredient_fractions.subspan(first, ingredient_count)) {
      if (!IsFinite(fraction) || fraction < 0) {
        return std::unexpected(ToBadInput(material_index, fraction));
      }
      fraction_sum += fraction;
    }
    // Every fraction is finite, so the sum is a number, and a sum too big to be a number fails here as well.
    if (std::abs(fraction_sum - 1.0) > kFractionSumTolerance) {
      return std::unexpected(ToBadInput(material_index, fraction_sum));
    }
  }
  return {};
}

// Checks every value of step 3 and returns the failure of the first that breaks a rule, in the order of the spans and,
// inside a span, of the particles. The failure has material_index set and particle_id 0, since no id exists yet.
std::expected<void, ParticlesFailure>
CheckValues(const NewParticles& new_particles, const MaterialParticlesSettings& settings, std::size_t material_index) {
  if (const Vec3* position = FindFirstNotFinite(new_particles.position); position != nullptr) {
    return std::unexpected(ToBadInput(material_index, ToMagnitude(*position)));
  }
  if (const Vec3* velocity = FindFirstNotFinite(new_particles.velocity); velocity != nullptr) {
    return std::unexpected(ToBadInput(material_index, ToMagnitude(*velocity)));
  }
  if (const Mat3* fitted = FindFirstNotFinite(new_particles.fitted_velocity_change); fitted != nullptr) {
    return std::unexpected(ToBadInput(material_index, ToMagnitude(*fitted)));
  }
  for (const std::span<const double> values :
       {new_particles.mass, new_particles.rest_volume, new_particles.volume_ratio}) {
    if (const std::expected<void, ParticlesFailure> checked = CheckPositive(values, material_index);
        !checked.has_value()) {
      return checked;
    }
  }
  for (const ParticleSizeLevel size_level : new_particles.size_level) {
    if (static_cast<int>(size_level) >= grid::kMaxSizeLevels) {
      return std::unexpected(ToBadInput(material_index, static_cast<double>(size_level)));
    }
  }
  if (settings.ingredient_count > 1) {
    const std::expected<void, ParticlesFailure> checked =
        CheckFractions(new_particles.ingredient_fractions, settings, material_index);
    if (!checked.has_value()) {
      return checked;
    }
  }
  if (const Mat3* springy = FindFirstNotFinite(new_particles.springy_deformation); springy != nullptr) {
    return std::unexpected(ToBadInput(material_index, ToMagnitude(*springy)));
  }
  if (const double* change = FindFirstNotFinite(new_particles.permanent_volume_change); change != nullptr) {
    return std::unexpected(ToBadInput(material_index, *change));
  }
  return {};
}

// Sums the amounts of the new particles in input order.
ParticleAmounts ComputeAddedAmounts(const NewParticles& new_particles) {
  ParticleAmounts added;
  for (std::size_t particle = 0; particle < new_particles.position.size(); ++particle) {
    const double mass = new_particles.mass[particle];
    const double rest_volume = new_particles.rest_volume[particle];
    const double volume_ratio = new_particles.volume_ratio.empty() ? 1.0 : new_particles.volume_ratio[particle];
    const Vec3 velocity = new_particles.velocity[particle];
    added.mass += mass;
    added.rest_volume += rest_volume;
    added.current_volume += volume_ratio * rest_volume;
    added.momentum.x += mass * velocity.x;
    added.momentum.y += mass * velocity.y;
    added.momentum.z += mass * velocity.z;
  }
  return added;
}

// Counts the slice writes that leave CPU memory and their bytes.
struct CopyCounter {
  bool is_outside_cpu_memory = false;
  std::uint32_t copy_count = 0;
  std::uint64_t bytes_copied = 0;
};

// Writes `values` at the item `first_item` of a waiting list buffer, and counts the copy when the buffer is on the GPU.
template <BufferValue Value>
std::expected<void, ParticlesFailure> WriteToWaitingList(
    std::span<const Value> values,
    std::size_t first_item,
    Buffer<Value>& buffer,
    std::size_t material_index,
    CopyCounter& counter
) {
  if (values.empty()) {
    return {};
  }
  const std::expected<void, BufferError> written = WriteBuffer(values, buffer, first_item);
  if (!written.has_value()) {
    ParticlesFailure failure = ToParticlesFailure(written.error(), values.size_bytes());
    failure.material_index = static_cast<std::uint32_t>(material_index);
    return std::unexpected(failure);
  }
  if (counter.is_outside_cpu_memory) {
    counter.copy_count += 1;
    counter.bytes_copied += values.size_bytes();
  }
  return {};
}

}  // namespace

std::expected<AddParticlesResult, ParticlesFailure> AddParticles(
    ParticlesTry& particles_try,
    std::size_t material_index,
    const NewParticles& new_particles,
    AddReason /*reason: it only labels the amounts the caller reports, so nothing here reads it*/
) {
  // Steps: 1 the material  2 the spans  3 the values  4 the room  5 the ids  6 write the waiting list
  ParticlesTryState& state = ParticlesTryAccess::State(particles_try);
  ParticlesStorage& storage = ToStorage(ParticlesTryAccess::Owner(particles_try));

  // Step 1: a material index that names no material is the caller's mistake.
  if (material_index >= storage.materials.size()) {
    return std::unexpected(ToFailure(ParticlesError::kBadInput, material_index, static_cast<double>(material_index)));
  }
  const MaterialParticlesSettings& settings = storage.materials[material_index];
  MaterialStorage& arrays = storage.arrays[material_index];
  MaterialTryState& material_state = state.materials[material_index];
  const std::size_t count = new_particles.position.size();
  const std::size_t ingredient_count = settings.ingredient_count;
  const CarriedArrays carried = {
      .has_fractions = ingredient_count > 1,
      .has_springy_deformation = settings.extra_fields.has_springy_deformation,
      .has_permanent_volume_change = settings.extra_fields.has_permanent_volume_change,
      .has_plate_side = settings.extra_fields.has_plate_side,
      .has_merge_wait_passes = settings.count_rule == CountRule::kMayBeSplitAndMerged,
  };

  // Step 2: with no particle to add, no array can be missing, so the carried arrays are only looked at for a call that
  // adds some. A wrong array is reported before a wrong length, since a missing array also has the wrong length.
  if (count != 0 && FindWrongField(new_particles, carried) != ParticlesError::kNone) {
    return std::unexpected(ToFailure(ParticlesError::kWrongFields, material_index, 0));
  }
  const WrongLength wrong_length = FindWrongLength(new_particles, carried, count, ingredient_count);
  if (wrong_length.is_wrong) {
    return std::unexpected(
        ToFailure(ParticlesError::kBadInput, material_index, static_cast<double>(wrong_length.length))
    );
  }

  // Step 3.
  if (const std::expected<void, ParticlesFailure> checked = CheckValues(new_particles, settings, material_index);
      !checked.has_value()) {
    return std::unexpected(checked.error());
  }

  // Step 4: the waiting list holds max_added_per_try particles, and the material max_particle_count in all.
  const std::size_t waiting_after = material_state.waiting_count + count;
  if (waiting_after > storage.max_added_per_try) {
    return std::unexpected(ToFailure(
        ParticlesError::kTooManyParticles,
        material_index,
        static_cast<double>(waiting_after - storage.max_added_per_try)
    ));
  }
  const std::size_t material_after = material_state.particle_count + waiting_after;
  if (material_after > settings.max_particle_count) {
    return std::unexpected(ToFailure(
        ParticlesError::kTooManyParticles,
        material_index,
        static_cast<double>(material_after - settings.max_particle_count)
    ));
  }

  // Step 5: the next id must stay a number, so the ids first_id .. first_id + count - 1 must leave room for it.
  const std::uint64_t first_id = state.next_particle_id;
  if (count > std::numeric_limits<std::uint64_t>::max() - first_id) {
    return std::unexpected(ToFailure(ParticlesError::kIdsExhausted, material_index, static_cast<double>(first_id)));
  }

  // Step 6: stage the values the caller left out, then write each array of the waiting list at its first free item.
  // Nothing in the try changes until every write has worked, so a failed write leaves no id given.
  CopyCounter counter = {.is_outside_cpu_memory = storage.run_on == RunOn::kGpu};
  const std::size_t first_item = material_state.waiting_count;
  std::vector<std::uint64_t> ids(count);
  for (std::size_t particle = 0; particle < count; ++particle) {
    ids[particle] = first_id + particle;
  }
  const std::vector<Mat3> no_change(new_particles.fitted_velocity_change.empty() ? count : 0, Mat3{});
  const std::vector<double> no_ratio(new_particles.volume_ratio.empty() ? count : 0, 1.0);
  const std::uint8_t flags_value = new_particles.fitted_velocity_change.empty() ? 0 : kCarriesFittedChange;
  const std::vector<std::uint8_t> flags(count, flags_value);
  const std::vector<std::uint8_t> merge_wait_passes(carried.has_merge_wait_passes ? count : 0, 0);
  const std::span<const Mat3> fitted_values = new_particles.fitted_velocity_change.empty()
      ? std::span<const Mat3>(no_change)
      : new_particles.fitted_velocity_change;
  const std::span<const double> ratio_values =
      new_particles.volume_ratio.empty() ? std::span<const double>(no_ratio) : new_particles.volume_ratio;

  WaitingList& waiting_list = arrays.waiting_list;
  const std::size_t first_fraction = first_item * ingredient_count;
  const std::array<std::expected<void, ParticlesFailure>, 14> written = {
      WriteToWaitingList(std::span<const std::uint64_t>(ids), first_item, waiting_list.id, material_index, counter),
      WriteToWaitingList(new_particles.position, first_item, waiting_list.position, material_index, counter),
      WriteToWaitingList(
          new_particles.velocity,
          first_item,
          waiting_list.velocity_for_next_step,
          material_index,
          counter
      ),
      WriteToWaitingList(fitted_values, first_item, waiting_list.fitted_velocity_change, material_index, counter),
      WriteToWaitingList(new_particles.mass, first_item, waiting_list.mass, material_index, counter),
      WriteToWaitingList(new_particles.rest_volume, first_item, waiting_list.rest_volume, material_index, counter),
      WriteToWaitingList(ratio_values, first_item, waiting_list.volume_ratio, material_index, counter),
      WriteToWaitingList(std::span<const std::uint8_t>(flags), first_item, waiting_list.flags, material_index, counter),
      WriteToWaitingList(new_particles.size_level, first_item, waiting_list.size_level, material_index, counter),
      carried.has_merge_wait_passes ? WriteToWaitingList(
                                          std::span<const std::uint8_t>(merge_wait_passes),
                                          first_item,
                                          waiting_list.merge_wait_passes,
                                          material_index,
                                          counter
                                      )
                                    : std::expected<void, ParticlesFailure>{},
      carried.has_fractions ? WriteToWaitingList(
                                  new_particles.ingredient_fractions,
                                  first_fraction,
                                  waiting_list.ingredient_fractions,
                                  material_index,
                                  counter
                              )
                            : std::expected<void, ParticlesFailure>{},
      carried.has_springy_deformation ? WriteToWaitingList(
                                            new_particles.springy_deformation,
                                            first_item,
                                            waiting_list.springy_deformation,
                                            material_index,
                                            counter
                                        )
                                      : std::expected<void, ParticlesFailure>{},
      carried.has_permanent_volume_change ? WriteToWaitingList(
                                                new_particles.permanent_volume_change,
                                                first_item,
                                                waiting_list.permanent_volume_change,
                                                material_index,
                                                counter
                                            )
                                          : std::expected<void, ParticlesFailure>{},
      carried.has_plate_side
          ? WriteToWaitingList(new_particles.plate_side, first_item, waiting_list.plate_side, material_index, counter)
          : std::expected<void, ParticlesFailure>{},
  };
  for (const std::expected<void, ParticlesFailure>& result : written) {
    if (!result.has_value()) {
      return std::unexpected(result.error());
    }
  }

  material_state.waiting_count = waiting_after;
  state.next_particle_id = first_id + count;
  return AddParticlesResult{
      .first_id = first_id,
      .added = ComputeAddedAmounts(new_particles),
      .copy_count = counter.copy_count,
      .bytes_copied = counter.bytes_copied,
  };
}

}  // namespace fluidity::particles
