#include <cassert>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particle_memory_estimate.h"
#include "fluidity/particles/particles.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/particles_storage.h"
#include "fluidity/particles/particles_try.h"

namespace fluidity::particles {
namespace {

// Swaps the two buffers of an array, so the try's buffer becomes the committed one.
template <BufferValue Value>
void SwapBuffers(ArrayPair<Value>& pair) {
  std::swap(pair.committed, pair.for_try);
}

// Swaps the two buffers of every array whose bit is set in `changed_arrays`. velocity_for_this_step has one buffer and
// is never committed, so its bit is left alone.
void SwapChangedArrays(MaterialStorage& material, std::uint32_t changed_arrays) {
  const auto swap_if_changed = [changed_arrays]<BufferValue Value>(ParticlesArray array, ArrayPair<Value>& pair) {
    if ((changed_arrays & ToArrayBit(array)) != 0) {
      SwapBuffers(pair);
    }
  };
  swap_if_changed(ParticlesArray::kId, material.id);
  swap_if_changed(ParticlesArray::kPosition, material.position);
  swap_if_changed(ParticlesArray::kPositionWhenGrouped, material.position_when_grouped);
  swap_if_changed(ParticlesArray::kVelocityForNextStep, material.velocity_for_next_step);
  swap_if_changed(ParticlesArray::kFittedVelocityChange, material.fitted_velocity_change);
  swap_if_changed(ParticlesArray::kMass, material.mass);
  swap_if_changed(ParticlesArray::kRestVolume, material.rest_volume);
  swap_if_changed(ParticlesArray::kVolumeRatio, material.volume_ratio);
  swap_if_changed(ParticlesArray::kFlags, material.flags);
  swap_if_changed(ParticlesArray::kSizeLevel, material.size_level);
  swap_if_changed(ParticlesArray::kMergeWaitPasses, material.merge_wait_passes);
  swap_if_changed(ParticlesArray::kIngredientFractions, material.ingredient_fractions);
  swap_if_changed(ParticlesArray::kSpringyDeformation, material.springy_deformation);
  swap_if_changed(ParticlesArray::kPermanentVolumeChange, material.permanent_volume_change);
  swap_if_changed(ParticlesArray::kPlateSide, material.plate_side);
  swap_if_changed(ParticlesArray::kGroupBegin, material.group_begin);
  swap_if_changed(ParticlesArray::kCellBegin, material.cell_begin);
}

// Sets every removal mark of the try back to 0, so the next try finds the buffer as BuildParticles made it. Marks are
// kept for the particles of the try's arrays only.
void ClearRemovalMarks(ParticlesStorage& storage, const ParticlesTryState& state) {
  for (std::size_t index = 0; index < state.materials.size(); ++index) {
    const MaterialTryState& material_state = state.materials[index];
    if (material_state.removal_mark_count == 0) {
      continue;
    }
    const std::vector<std::uint8_t> zero_marks(material_state.particle_count, 0);
    // The try ends whatever this write does. A mark that stays set would need a failed copy to the GPU, and marks are
    // only set for particles in CPU memory.
    const std::expected<void, BufferError> cleared =
        WriteBuffer(std::span<const std::uint8_t>(zero_marks), storage.arrays[index].removal_marks, 0);
    static_cast<void>(cleared);
  }
}

// Ends the try without a commit: no mark stays set, and a new try may start.
void EndTry(Particles& particles, const ParticlesTryState& state) {
  ParticlesStorage& storage = ToStorage(particles);
  ClearRemovalMarks(storage, state);
  storage.try_in_progress = false;
}

}  // namespace

ParticlesTry::ParticlesTry(Particles& particles, std::unique_ptr<ParticlesTryState> state)
    : particles_(&particles), state_(std::move(state)) {
}

ParticlesTry::ParticlesTry(ParticlesTry&& other) noexcept
    : particles_(std::exchange(other.particles_, nullptr)), state_(std::move(other.state_)) {
}

ParticlesTry& ParticlesTry::operator=(ParticlesTry&& other) noexcept {
  if (this != &other) {
    Drop();
    particles_ = std::exchange(other.particles_, nullptr);
    state_ = std::move(other.state_);
  }
  return *this;
}

ParticlesTry::~ParticlesTry() {
  Drop();
}

void ParticlesTry::Drop() {
  if (particles_ != nullptr && state_ != nullptr) {
    EndTry(*particles_, *state_);
  }
  particles_ = nullptr;
  state_.reset();
}

std::size_t ParticlesTry::particle_count(std::size_t material_index) const {
  assert(state_ != nullptr && material_index < state_->materials.size());
  return state_->materials[material_index].particle_count;
}

std::size_t ParticlesTry::waiting_count() const {
  assert(state_ != nullptr);
  std::size_t total = 0;
  for (const MaterialTryState& material : state_->materials) {
    total += material.waiting_count;
  }
  return total;
}

ParticlesTry ParticlesTryAccess::Make(Particles& particles, std::unique_ptr<ParticlesTryState> state) {
  return {particles, std::move(state)};
}

Particles& ParticlesTryAccess::Owner(const ParticlesTry& particles_try) {
  assert(particles_try.particles_ != nullptr);
  return *particles_try.particles_;
}

ParticlesTryState& ParticlesTryAccess::State(ParticlesTry& particles_try) {
  assert(particles_try.state_ != nullptr);
  return *particles_try.state_;
}

const ParticlesTryState& ParticlesTryAccess::State(const ParticlesTry& particles_try) {
  assert(particles_try.state_ != nullptr);
  return *particles_try.state_;
}

void ParticlesTryAccess::Drop(ParticlesTry& particles_try) {
  particles_try.Drop();
}

std::unique_ptr<ParticlesTryState> ParticlesTryAccess::Take(ParticlesTry& particles_try) {
  particles_try.particles_ = nullptr;
  return std::move(particles_try.state_);
}

std::expected<ParticlesTry, ParticlesFailure> BuildTry(Particles& particles) {
  ParticlesStorage& storage = ToStorage(particles);
  if (storage.try_in_progress) {
    return std::unexpected(ParticlesFailure{.error = ParticlesError::kTryInProgress});
  }
  auto state = std::make_unique<ParticlesTryState>();
  state->materials.resize(storage.materials.size());
  for (std::size_t index = 0; index < storage.materials.size(); ++index) {
    state->materials[index].particle_count = storage.particle_counts[index];
  }
  state->next_particle_id = storage.next_particle_id;
  state->block_count = storage.grouped_block_count;
  state->grid_version = storage.grid_version;
  state->has_grouped = false;
  storage.try_in_progress = true;
  return ParticlesTryAccess::Make(particles, std::move(state));
}

std::expected<ParticleFields, ParticlesFailure>
BuildFieldsToRead(const ParticlesTry& particles_try, std::size_t material_index, grid::CellBlockRange cell_blocks) {
  const ParticlesTryState& state = ParticlesTryAccess::State(particles_try);
  const ParticlesStorage& storage = ToStorage(ParticlesTryAccess::Owner(particles_try));
  if (material_index >= storage.materials.size()) {
    return std::unexpected(ParticlesFailure{.error = ParticlesError::kBadInput});
  }
  return BuildFieldsFromBuffers(
      storage,
      material_index,
      cell_blocks,
      state.block_count,
      state.materials[material_index].changed_arrays
  );
}

std::expected<void, ParticlesFailure>
CommitTry(Particles& particles, ParticlesTry&& particles_try, double committed_time) {
  // Steps: 1 take the try  2 check that nothing waits and no mark is set  3 make the try's buffers the committed ones
  // Step 1: the try is used up from here, whatever the result, so a failed commit leaves no try alive.
  const std::unique_ptr<ParticlesTryState> state = ParticlesTryAccess::Take(particles_try);
  if (state == nullptr) {
    // A try that was moved from holds nothing to commit; a caller that passes one is at fault.
    return std::unexpected(ParticlesFailure{.error = ParticlesError::kInternalFault});
  }
  ParticlesStorage& storage = ToStorage(particles);

  // Step 2: a waiting particle has no index and a removal mark names a particle that is still in the arrays, so
  // neither may be committed. The grouping of the same try brings the one in and drops the other.
  for (std::size_t index = 0; index < state->materials.size(); ++index) {
    const MaterialTryState& material_state = state->materials[index];
    const std::size_t unfinished_count = material_state.waiting_count + material_state.removal_mark_count;
    if (unfinished_count != 0) {
      EndTry(particles, *state);
      return std::unexpected(
          ParticlesFailure{
              .error = ParticlesError::kGroupingStale,
              .material_index = static_cast<std::uint32_t>(index),
              .magnitude = static_cast<double>(unfinished_count),
          }
      );
    }
  }

  // Step 3: swapping buffers copies no array. A try that grouped carries the grouping it made.
  for (std::size_t index = 0; index < state->materials.size(); ++index) {
    SwapChangedArrays(storage.arrays[index], state->materials[index].changed_arrays);
    storage.particle_counts[index] = state->materials[index].particle_count;
  }
  if (state->has_grouped) {
    storage.grouping_version += 1;
    storage.grid_version = state->grid_version;
    storage.grouped_block_count = state->block_count;
  }
  storage.next_particle_id = state->next_particle_id;
  storage.time = committed_time;
  storage.state_version += 1;
  storage.try_in_progress = false;
  return {};
}

void RejectTry(Particles& particles, ParticlesTry&& particles_try) {
  const std::unique_ptr<ParticlesTryState> state = ParticlesTryAccess::Take(particles_try);
  if (state != nullptr) {
    EndTry(particles, *state);
  }
}

// NOLINTBEGIN(bugprone-easily-swappable-parameters): a material index and a particle index, as the callers name
// them.
std::expected<void, ParticlesFailure> ApplyRemovalMarkForTest(
    ParticlesTry& particles_try,
    std::size_t material_index,
    std::size_t particle_index,
    std::uint8_t removal_mark
) {
  ParticlesTryState& state = ParticlesTryAccess::State(particles_try);
  ParticlesStorage& storage = ToStorage(ParticlesTryAccess::Owner(particles_try));
  const bool is_known = material_index < state.materials.size() && storage.run_on == RunOn::kCpu;
  if (!is_known || particle_index >= state.materials[material_index].particle_count) {
    return std::unexpected(ParticlesFailure{.error = ParticlesError::kBadInput});
  }
  MaterialTryState& material_state = state.materials[material_index];
  std::uint8_t& stored_mark = storage.arrays[material_index].removal_marks.data()[particle_index];
  if (stored_mark == 0 && removal_mark != 0) {
    material_state.removal_mark_count += 1;
  } else if (stored_mark != 0 && removal_mark == 0) {
    material_state.removal_mark_count -= 1;
  }
  stored_mark = removal_mark;
  return {};
}
// NOLINTEND(bugprone-easily-swappable-parameters)

}  // namespace fluidity::particles
