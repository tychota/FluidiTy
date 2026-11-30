#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/check_can_run_on.h"
#include "fluidity/base/memory_count.h"
#include "fluidity/base/ordered_sums.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/stable_order.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/particles/material_arrays.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particle_memory_estimate.h"
#include "fluidity/particles/particles.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/particles_error_message.h"
#include "fluidity/particles/particles_storage.h"

namespace fluidity::particles {
namespace {

constexpr std::uint64_t kLargestOrderItemCount = std::numeric_limits<std::uint32_t>::max();

ParticlesFailure ToFault(std::uint32_t material_index) {
  return {.error = ParticlesError::kInternalFault, .material_index = material_index};
}

// Converts a buffer failure of the piece of `step` to a particles failure of its material, magnitude the bytes asked.
ParticlesFailure ToPieceFailure(BufferError error, const ParticlesArrayPlan& step, std::uint64_t bytes_asked) {
  ParticlesFailure failure = ToParticlesFailure(error, bytes_asked);
  failure.material_index = step.material_index;
  return failure;
}

// Takes one memory piece of step.item_count values for `buffer`. The entry of the step must count exactly these bytes.
template <BufferValue Value>
std::expected<void, ParticlesFailure>
TakePiece(const ParticlesArrayPlan& step, RunOn run_on, RunMemory& run_memory, Buffer<Value>& buffer) {
  const std::uint64_t entry_bytes = step.entry.given_count * step.entry.bytes_each;
  const std::uint64_t piece_bytes = step.item_count * sizeof(Value);
  if (entry_bytes != piece_bytes) {
    return std::unexpected(ToFault(step.material_index));
  }
  std::expected<Buffer<Value>, BufferError> built = BuildBuffer<Value>(run_on, step.item_count, run_memory);
  if (!built.has_value()) {
    return std::unexpected(ToPieceFailure(built.error(), step, piece_bytes));
  }
  buffer = std::move(*built);
  return {};
}

// An array of one buffer.
template <BufferValue Value>
std::expected<void, ParticlesFailure>
TakeSingle(const ParticlesArrayPlan& step, RunOn run_on, RunMemory& run_memory, Buffer<Value>& buffer) {
  if (step.entry.copies != 1) {
    return std::unexpected(ToFault(step.material_index));
  }
  return TakePiece(step, run_on, run_memory, buffer);
}

// An array of a committed buffer and a try buffer, taken in this order.
template <BufferValue Value>
std::expected<void, ParticlesFailure>
TakePair(const ParticlesArrayPlan& step, RunOn run_on, RunMemory& run_memory, ArrayPair<Value>& pair) {
  if (step.entry.copies != 2) {
    return std::unexpected(ToFault(step.material_index));
  }
  if (const std::expected<void, ParticlesFailure> taken = TakePiece(step, run_on, run_memory, pair.committed);
      !taken.has_value()) {
    return taken;
  }
  return TakePiece(step, run_on, run_memory, pair.for_try);
}

std::expected<void, ParticlesFailure>
TakeWaitingListPiece(const ParticlesArrayPlan& step, RunOn run_on, RunMemory& run_memory, WaitingList& waiting_list) {
  switch (step.array) {
    case ParticlesArray::kId:
      return TakeSingle(step, run_on, run_memory, waiting_list.id);
    case ParticlesArray::kPosition:
      return TakeSingle(step, run_on, run_memory, waiting_list.position);
    case ParticlesArray::kVelocityForNextStep:
      return TakeSingle(step, run_on, run_memory, waiting_list.velocity_for_next_step);
    case ParticlesArray::kFittedVelocityChange:
      return TakeSingle(step, run_on, run_memory, waiting_list.fitted_velocity_change);
    case ParticlesArray::kMass:
      return TakeSingle(step, run_on, run_memory, waiting_list.mass);
    case ParticlesArray::kRestVolume:
      return TakeSingle(step, run_on, run_memory, waiting_list.rest_volume);
    case ParticlesArray::kVolumeRatio:
      return TakeSingle(step, run_on, run_memory, waiting_list.volume_ratio);
    case ParticlesArray::kFlags:
      return TakeSingle(step, run_on, run_memory, waiting_list.flags);
    case ParticlesArray::kSizeLevel:
      return TakeSingle(step, run_on, run_memory, waiting_list.size_level);
    case ParticlesArray::kMergeWaitPasses:
      return TakeSingle(step, run_on, run_memory, waiting_list.merge_wait_passes);
    case ParticlesArray::kIngredientFractions:
      return TakeSingle(step, run_on, run_memory, waiting_list.ingredient_fractions);
    case ParticlesArray::kSpringyDeformation:
      return TakeSingle(step, run_on, run_memory, waiting_list.springy_deformation);
    case ParticlesArray::kPermanentVolumeChange:
      return TakeSingle(step, run_on, run_memory, waiting_list.permanent_volume_change);
    case ParticlesArray::kPlateSide:
      return TakeSingle(step, run_on, run_memory, waiting_list.plate_side);
    default:
      break;
  }
  return std::unexpected(ToFault(step.material_index));
}

std::expected<void, ParticlesFailure>
TakeMaterialPiece(const ParticlesArrayPlan& step, RunOn run_on, RunMemory& run_memory, MaterialStorage& material) {
  if (step.is_waiting_list) {
    return TakeWaitingListPiece(step, run_on, run_memory, material.waiting_list);
  }
  switch (step.array) {
    case ParticlesArray::kId:
      return TakePair(step, run_on, run_memory, material.id);
    case ParticlesArray::kPosition:
      return TakePair(step, run_on, run_memory, material.position);
    case ParticlesArray::kPositionWhenGrouped:
      return TakePair(step, run_on, run_memory, material.position_when_grouped);
    case ParticlesArray::kVelocityForNextStep:
      return TakePair(step, run_on, run_memory, material.velocity_for_next_step);
    case ParticlesArray::kFittedVelocityChange:
      return TakePair(step, run_on, run_memory, material.fitted_velocity_change);
    case ParticlesArray::kMass:
      return TakePair(step, run_on, run_memory, material.mass);
    case ParticlesArray::kRestVolume:
      return TakePair(step, run_on, run_memory, material.rest_volume);
    case ParticlesArray::kVolumeRatio:
      return TakePair(step, run_on, run_memory, material.volume_ratio);
    case ParticlesArray::kFlags:
      return TakePair(step, run_on, run_memory, material.flags);
    case ParticlesArray::kSizeLevel:
      return TakePair(step, run_on, run_memory, material.size_level);
    case ParticlesArray::kMergeWaitPasses:
      return TakePair(step, run_on, run_memory, material.merge_wait_passes);
    case ParticlesArray::kIngredientFractions:
      return TakePair(step, run_on, run_memory, material.ingredient_fractions);
    case ParticlesArray::kSpringyDeformation:
      return TakePair(step, run_on, run_memory, material.springy_deformation);
    case ParticlesArray::kPermanentVolumeChange:
      return TakePair(step, run_on, run_memory, material.permanent_volume_change);
    case ParticlesArray::kPlateSide:
      return TakePair(step, run_on, run_memory, material.plate_side);
    case ParticlesArray::kGroupBegin:
      return TakePair(step, run_on, run_memory, material.group_begin);
    case ParticlesArray::kCellBegin:
      return TakePair(step, run_on, run_memory, material.cell_begin);
    case ParticlesArray::kVelocityForThisStep:
      return TakeSingle(step, run_on, run_memory, material.velocity_for_this_step);
    case ParticlesArray::kRemovalMarks:
      return TakeSingle(step, run_on, run_memory, material.removal_marks);
    case ParticlesArray::kWrittenMarks:
      return TakeSingle(step, run_on, run_memory, material.written_marks);
    case ParticlesArray::kLoadedBlockOrigin:
      return TakeSingle(step, run_on, run_memory, material.loaded_block_origin);
    case ParticlesArray::kGroupingKeys:
      return TakeSingle(step, run_on, run_memory, material.grouping_keys);
    case ParticlesArray::kFirstOrder:
      return TakeSingle(step, run_on, run_memory, material.first_order);
    case ParticlesArray::kSecondOrder:
      return TakeSingle(step, run_on, run_memory, material.second_order);
    case ParticlesArray::kRegroupWorkingArray:
      return TakeSingle(step, run_on, run_memory, material.regroup_working_array);
    case ParticlesArray::kCountRuleCounts:
      return TakeSingle(step, run_on, run_memory, material.count_rule_counts);
    case ParticlesArray::kCountRuleCellCounts:
      return TakeSingle(step, run_on, run_memory, material.count_rule_cell_counts);
    default:
      break;
  }
  return std::unexpected(ToFault(step.material_index));
}

std::expected<void, ParticlesFailure>
TakeOrderBuffers(const ParticlesArrayPlan& step, RunOn run_on, RunMemory& run_memory, ParticlesStorage& storage) {
  const OrderBuffersSize size = ComputeOrderBuffersSize(run_on);
  const std::uint64_t bytes = (std::uint64_t{size.bytes_per_item} * step.item_count) + size.fixed_bytes;
  if (step.entry.copies != 1 || step.entry.bytes_each != 1 || step.entry.given_count != bytes) {
    return std::unexpected(ToFault(0));
  }
  std::expected<OrderBuffers, BufferError> built =
      BuildOrderBuffers(run_on, static_cast<std::size_t>(step.item_count), run_memory);
  if (!built.has_value()) {
    return std::unexpected(ToPieceFailure(built.error(), step, bytes));
  }
  storage.order_buffers = std::move(*built);
  return {};
}

std::expected<void, ParticlesFailure>
TakeSumBuffers(const ParticlesArrayPlan& step, RunOn run_on, RunMemory& run_memory, ParticlesStorage& storage) {
  const SumBuffersSize size = ComputeSumBuffersSize(run_on);
  const std::uint64_t bytes = (std::uint64_t{size.bytes_per_item} * step.item_count) + size.fixed_bytes;
  if (step.entry.copies != 1 || step.entry.bytes_each != 1 || step.entry.given_count != bytes) {
    return std::unexpected(ToFault(0));
  }
  std::expected<SumBuffers, BufferError> built =
      BuildSumBuffers(run_on, static_cast<std::size_t>(step.item_count), run_memory);
  if (!built.has_value()) {
    return std::unexpected(ToPieceFailure(built.error(), step, bytes));
  }
  storage.sum_buffers = std::move(*built);
  return {};
}

// Takes the memory piece or pieces of one step of the plan into `storage`.
std::expected<void, ParticlesFailure>
TakeStep(const ParticlesArrayPlan& step, RunOn run_on, RunMemory& run_memory, ParticlesStorage& storage) {
  switch (step.array) {
    case ParticlesArray::kOrderBuffers:
      return TakeOrderBuffers(step, run_on, run_memory, storage);
    case ParticlesArray::kSumBuffers:
      return TakeSumBuffers(step, run_on, run_memory, storage);
    case ParticlesArray::kLowestFailingId:
      return TakeSingle(step, run_on, run_memory, storage.lowest_failing_id);
    case ParticlesArray::kRunOnFailure:
      return TakeSingle(step, run_on, run_memory, storage.run_on_failure);
    case ParticlesArray::kCountRuleStatuses:
      return TakeSingle(step, run_on, run_memory, storage.count_rule_statuses);
    case ParticlesArray::kCountRuleBlockItems:
      return TakeSingle(step, run_on, run_memory, storage.count_rule_block_items);
    case ParticlesArray::kCountRuleEnergyChange:
      return TakeSingle(step, run_on, run_memory, storage.count_rule_energy_change);
    case ParticlesArray::kCountRuleEnergyLost:
      return TakeSingle(step, run_on, run_memory, storage.count_rule_energy_lost);
    default:
      break;
  }
  if (step.material_index >= storage.arrays.size()) {
    return std::unexpected(ToFault(step.material_index));
  }
  return TakeMaterialPiece(step, run_on, run_memory, storage.arrays[step.material_index]);
}

}  // namespace

std::expected<void, ParticlesFailure> CheckParticlesSettings(const ParticlesSettings& settings) {
  if (settings.max_cell_blocks == 0) {
    return std::unexpected(ParticlesFailure{.error = ParticlesError::kBadInput});
  }
  for (std::size_t index = 0; index < settings.materials.size(); ++index) {
    const MaterialParticlesSettings& material = settings.materials[index];
    const auto material_index = static_cast<std::uint32_t>(index);
    if (material.material_id == 0) {
      return std::unexpected(ParticlesFailure{.error = ParticlesError::kBadInput, .material_index = material_index});
    }
    for (std::size_t earlier = 0; earlier < index; ++earlier) {
      if (settings.materials[earlier].material_id == material.material_id) {
        return std::unexpected(
            ParticlesFailure{
                .error = ParticlesError::kBadInput,
                .material_index = material_index,
                .magnitude = static_cast<double>(material.material_id),
            }
        );
      }
    }
    if (material.max_particle_count == 0) {
      return std::unexpected(
          ParticlesFailure{
              .error = ParticlesError::kBadInput,
              .material_index = material_index,
              .magnitude = static_cast<double>(material.max_particle_count),
          }
      );
    }
    if (material.ingredient_count == 0 || material.ingredient_count > kMaxIngredientCount) {
      return std::unexpected(
          ParticlesFailure{
              .error = ParticlesError::kBadInput,
              .material_index = material_index,
              .magnitude = static_cast<double>(material.ingredient_count),
          }
      );
    }
  }
  return {};
}

namespace {

// Builds the storage of `settings`, taking one piece for each copy of each step of `plan`.
std::expected<std::unique_ptr<ParticlesStorage>, ParticlesFailure>
BuildStorage(const ParticlesSettings& settings, const std::vector<ParticlesArrayPlan>& plan, RunMemory& run_memory) {
  auto storage = std::make_unique<ParticlesStorage>();
  storage->materials.resize(settings.materials.size());
  for (std::size_t material = 0; material < settings.materials.size(); ++material) {
    storage->materials[material] = settings.materials[material];
  }
  storage->particle_counts.assign(settings.materials.size(), 0);
  storage->max_added_per_try = settings.max_added_per_try;
  storage->max_cell_blocks = settings.max_cell_blocks;
  storage->run_on = settings.run_on;
  storage->cpu_memory = settings.cpu_memory;
  storage->arrays.resize(settings.materials.size());
  for (const ParticlesArrayPlan& step : plan) {
    if (const std::expected<void, ParticlesFailure> taken = TakeStep(step, settings.run_on, run_memory, *storage);
        !taken.has_value()) {
      return std::unexpected(taken.error());
    }
  }
  return storage;
}

// Compares the estimate with the plan: the same entries, in the same order.
bool ComputeEntriesMatchPlan(
    std::span<const MemoryEstimateEntry> estimate,
    const std::vector<ParticlesArrayPlan>& plan
) {
  if (estimate.size() != plan.size()) {
    return false;
  }
  for (std::size_t index = 0; index < plan.size(); ++index) {
    const MemoryEstimateEntry& given = estimate[index];
    const MemoryEstimateEntry& planned = plan[index].entry;
    const bool same = given.name == planned.name && given.counted_per == planned.counted_per
        && given.given_count == planned.given_count && given.bytes_each == planned.bytes_each
        && given.copies == planned.copies && given.kept_for == planned.kept_for && given.where == planned.where;
    if (!same) {
      return false;
    }
  }
  return true;
}

// Checks that the order buffers' items fit in 32-bit indexes.
std::expected<void, ParticlesFailure> CheckOrderItemCount(const std::vector<ParticlesArrayPlan>& plan) {
  for (const ParticlesArrayPlan& step : plan) {
    if (step.array == ParticlesArray::kOrderBuffers && step.item_count > kLargestOrderItemCount) {
      return std::unexpected(
          ParticlesFailure{.error = ParticlesError::kBadInput, .magnitude = static_cast<double>(step.item_count)}
      );
    }
  }
  return {};
}

// Copies the first `count` committed values of `from` into `to`, which has at least as many values.
// NOLINTBEGIN(bugprone-easily-swappable-parameters): a count and a material index, as the call sites name them.
template <BufferValue Value>
std::expected<void, ParticlesFailure>
CopyCommitted(const ArrayPair<Value>& from, ArrayPair<Value>& to, std::size_t count, std::uint32_t material_index) {
  // An array the material does not carry has no values in either buffer, whatever the count.
  if (count == 0 || from.committed.size() == 0) {
    return {};
  }
  const std::expected<void, BufferError> copied = CopyBuffer(from.committed, 0, count, to.committed, 0);
  if (!copied.has_value()) {
    ParticlesFailure failure = ToParticlesFailure(copied.error(), count * sizeof(Value));
    failure.material_index = material_index;
    return std::unexpected(failure);
  }
  return {};
}

std::expected<void, ParticlesFailure> CopyCommittedMaterial(
    const MaterialStorage& from,
    MaterialStorage& to,
    std::size_t particle_count,
    std::size_t ingredient_count,
    std::uint32_t grouped_block_count,
    std::uint32_t material_index
) {
  const std::size_t fraction_count = particle_count * ingredient_count;
  const std::size_t group_begin_count = grouped_block_count == 0 ? 0 : std::size_t{grouped_block_count} + 1;
  const std::size_t cell_begin_count = std::size_t{grouped_block_count} * grid::kCellPlacesPerBlock;
  const std::array<std::expected<void, ParticlesFailure>, 17> results = {
      CopyCommitted(from.id, to.id, particle_count, material_index),
      CopyCommitted(from.position, to.position, particle_count, material_index),
      CopyCommitted(from.position_when_grouped, to.position_when_grouped, particle_count, material_index),
      CopyCommitted(from.velocity_for_next_step, to.velocity_for_next_step, particle_count, material_index),
      CopyCommitted(from.fitted_velocity_change, to.fitted_velocity_change, particle_count, material_index),
      CopyCommitted(from.mass, to.mass, particle_count, material_index),
      CopyCommitted(from.rest_volume, to.rest_volume, particle_count, material_index),
      CopyCommitted(from.volume_ratio, to.volume_ratio, particle_count, material_index),
      CopyCommitted(from.flags, to.flags, particle_count, material_index),
      CopyCommitted(from.size_level, to.size_level, particle_count, material_index),
      CopyCommitted(from.merge_wait_passes, to.merge_wait_passes, particle_count, material_index),
      CopyCommitted(from.ingredient_fractions, to.ingredient_fractions, fraction_count, material_index),
      CopyCommitted(from.springy_deformation, to.springy_deformation, particle_count, material_index),
      CopyCommitted(from.permanent_volume_change, to.permanent_volume_change, particle_count, material_index),
      CopyCommitted(from.plate_side, to.plate_side, particle_count, material_index),
      CopyCommitted(from.group_begin, to.group_begin, group_begin_count, material_index),
      CopyCommitted(from.cell_begin, to.cell_begin, cell_begin_count, material_index),
  };
  for (const std::expected<void, ParticlesFailure>& result : results) {
    if (!result.has_value()) {
      return result;
    }
  }
  return {};
}

// NOLINTEND(bugprone-easily-swappable-parameters)

template <BufferValue Value>
std::uint64_t ComputeBytes(const Buffer<Value>& buffer) {
  return std::uint64_t{buffer.size()} * sizeof(Value);
}

template <BufferValue Value>
std::uint64_t ComputeBytes(const ArrayPair<Value>& pair) {
  return ComputeBytes(pair.committed) + ComputeBytes(pair.for_try);
}

std::uint64_t ComputeBytes(const WaitingList& waiting_list) {
  return ComputeBytes(waiting_list.id) + ComputeBytes(waiting_list.position)
      + ComputeBytes(waiting_list.velocity_for_next_step) + ComputeBytes(waiting_list.fitted_velocity_change)
      + ComputeBytes(waiting_list.mass) + ComputeBytes(waiting_list.rest_volume)
      + ComputeBytes(waiting_list.volume_ratio) + ComputeBytes(waiting_list.flags)
      + ComputeBytes(waiting_list.size_level) + ComputeBytes(waiting_list.merge_wait_passes)
      + ComputeBytes(waiting_list.ingredient_fractions) + ComputeBytes(waiting_list.springy_deformation)
      + ComputeBytes(waiting_list.permanent_volume_change) + ComputeBytes(waiting_list.plate_side);
}

std::uint64_t ComputeBytes(const MaterialStorage& material) {
  return ComputeBytes(material.id) + ComputeBytes(material.position) + ComputeBytes(material.position_when_grouped)
      + ComputeBytes(material.velocity_for_next_step) + ComputeBytes(material.fitted_velocity_change)
      + ComputeBytes(material.mass) + ComputeBytes(material.rest_volume) + ComputeBytes(material.volume_ratio)
      + ComputeBytes(material.flags) + ComputeBytes(material.size_level) + ComputeBytes(material.merge_wait_passes)
      + ComputeBytes(material.ingredient_fractions) + ComputeBytes(material.springy_deformation)
      + ComputeBytes(material.permanent_volume_change) + ComputeBytes(material.plate_side)
      + ComputeBytes(material.group_begin) + ComputeBytes(material.cell_begin)
      + ComputeBytes(material.velocity_for_this_step) + ComputeBytes(material.removal_marks)
      + ComputeBytes(material.written_marks) + ComputeBytes(material.loaded_block_origin)
      + ComputeBytes(material.grouping_keys) + ComputeBytes(material.first_order) + ComputeBytes(material.second_order)
      + ComputeBytes(material.regroup_working_array) + ComputeBytes(material.count_rule_counts)
      + ComputeBytes(material.count_rule_cell_counts) + ComputeBytes(material.waiting_list);
}

template <BufferValue Value>
ArrayPointers<Value> ToPointers(ArrayPair<Value>& pair) {
  return {.committed = pair.committed.data(), .for_try = pair.for_try.data()};
}

// The pointer of a carried array's newest buffer: its try buffer when `is_changed`, else its committed buffer.
template <BufferValue Value>
const Value* ToNewestPointer(const ArrayPair<Value>& pair, bool is_changed) {
  return is_changed ? pair.for_try.data() : pair.committed.data();
}

}  // namespace

Particles::Particles(std::unique_ptr<ParticlesStorage> storage) : storage_(std::move(storage)) {
}

Particles::Particles(Particles&& other) noexcept = default;
Particles& Particles::operator=(Particles&& other) noexcept = default;
Particles::~Particles() = default;

double Particles::time() const {
  return storage_->time;
}

std::uint64_t Particles::state_version() const {
  return storage_->state_version;
}

std::uint64_t Particles::grouping_version() const {
  return storage_->grouping_version;
}

grid::GridVersion Particles::grid_version() const {
  return storage_->grid_version;
}

std::uint64_t Particles::next_particle_id() const {
  return storage_->next_particle_id;
}

RunOn Particles::run_on() const {
  return storage_->run_on;
}

std::size_t Particles::material_count() const {
  return storage_->materials.size();
}

const MaterialParticlesSettings& Particles::material(std::size_t material_index) const {
  assert(material_index < storage_->materials.size());
  return storage_->materials[material_index];
}

std::size_t Particles::particle_count(std::size_t material_index) const {
  assert(material_index < storage_->particle_counts.size());
  return storage_->particle_counts[material_index];
}

Particles ParticlesAccess::Make(std::unique_ptr<ParticlesStorage> storage) {
  return Particles(std::move(storage));
}

ParticlesStorage& ParticlesAccess::Storage(Particles& particles) {
  return *particles.storage_;
}

const ParticlesStorage& ParticlesAccess::Storage(const Particles& particles) {
  return *particles.storage_;
}

std::unique_ptr<ParticlesStorage>
ParticlesAccess::Replace(Particles& particles, std::unique_ptr<ParticlesStorage> storage) {
  return std::exchange(particles.storage_, std::move(storage));
}

MaterialArrays ToMaterialArrays(Particles& particles, std::size_t material_index) {
  assert(material_index < ToStorage(particles).arrays.size());
  MaterialStorage& material = ToStorage(particles).arrays[material_index];
  return {
      .id = ToPointers(material.id),
      .position = ToPointers(material.position),
      .position_when_grouped = ToPointers(material.position_when_grouped),
      .velocity_for_next_step = ToPointers(material.velocity_for_next_step),
      .fitted_velocity_change = ToPointers(material.fitted_velocity_change),
      .mass = ToPointers(material.mass),
      .rest_volume = ToPointers(material.rest_volume),
      .volume_ratio = ToPointers(material.volume_ratio),
      .flags = ToPointers(material.flags),
      .size_level = ToPointers(material.size_level),
      .merge_wait_passes = ToPointers(material.merge_wait_passes),
      .ingredient_fractions = ToPointers(material.ingredient_fractions),
      .springy_deformation = ToPointers(material.springy_deformation),
      .permanent_volume_change = ToPointers(material.permanent_volume_change),
      .plate_side = ToPointers(material.plate_side),
      .group_begin = ToPointers(material.group_begin),
      .cell_begin = ToPointers(material.cell_begin),
      .velocity_for_this_step = material.velocity_for_this_step.data(),
  };
}

std::expected<Particles, ParticlesFailure> BuildParticlesFromEntries(
    const ParticlesSettings& settings,
    std::span<const MemoryEstimateEntry> estimate,
    RunMemory& run_memory
) {
  // Steps: 1 the processor  2 the settings  3 the plan against the estimate  4 one memory piece for each copy of each
  // entry, in the order of the estimate  5 the stack of the count rule's GPU functions
  // Step 1: a processor that cannot run is reported before the block is touched, so a GPU asked for in a build without
  // GPU code fails here whatever block was passed.
  if (!CheckCanRunOn(settings.run_on).has_value()) {
    return std::unexpected(ParticlesFailure{.error = ParticlesError::kRunOnCallFailed});
  }
  assert(settings.run_on == run_memory.run_on());

  // Step 2.
  if (const std::expected<void, ParticlesFailure> checked = CheckParticlesSettings(settings); !checked.has_value()) {
    return std::unexpected(checked.error());
  }
  const std::vector<ParticlesArrayPlan> plan = BuildParticlesArrayPlan(settings);
  if (const std::expected<void, ParticlesFailure> checked = CheckOrderItemCount(plan); !checked.has_value()) {
    return std::unexpected(checked.error());
  }

  // Step 3: an estimate and a walk that disagree are a fault in FluidiTy, found before any piece is taken.
  if (!ComputeEntriesMatchPlan(estimate, plan)) {
    return std::unexpected(ToFault(0));
  }

  // Step 4: on failure the pieces already taken stay in the block; the buffers built so far are destroyed here.
  std::expected<std::unique_ptr<ParticlesStorage>, ParticlesFailure> storage = BuildStorage(settings, plan, run_memory);
  if (!storage.has_value()) {
    return std::unexpected(storage.error());
  }
  // Step 5: taken at setup, so a GPU too full for it fails before the first pass.
  if (const std::expected<void, ParticlesFailure> reserved = ApplyCountRuleStack(settings); !reserved.has_value()) {
    return std::unexpected(reserved.error());
  }
  return ParticlesAccess::Make(std::move(*storage));
}

std::expected<Particles, ParticlesFailure> BuildParticles(const ParticlesSettings& settings, RunMemory& run_memory) {
  const std::vector<MemoryEstimateEntry> estimate = BuildParticlesMemoryEstimate(settings);
  return BuildParticlesFromEntries(settings, estimate, run_memory);
}

std::expected<void, ParticlesFailure> ApplyParticleLimits(
    Particles& particles,
    std::span<const std::size_t> max_particle_counts,
    std::uint32_t max_cell_blocks,
    RunMemory& run_memory
) {
  ParticlesStorage& old_storage = ToStorage(particles);
  const RunOn run_on = old_storage.run_on;
  if (!CheckCanRunOn(run_on).has_value()) {
    return std::unexpected(ParticlesFailure{.error = ParticlesError::kRunOnCallFailed});
  }
  assert(run_on == run_memory.run_on());
  if (old_storage.try_in_progress) {
    return std::unexpected(ParticlesFailure{.error = ParticlesError::kTryInProgress});
  }
  if (max_particle_counts.size() != old_storage.materials.size()) {
    ParticlesFailure failure = {.error = ParticlesError::kBadInput};
    failure.magnitude = static_cast<double>(max_particle_counts.size());
    return std::unexpected(failure);
  }
  std::vector<MaterialParticlesSettings> materials = old_storage.materials;
  for (std::size_t index = 0; index < materials.size(); ++index) {
    if (max_particle_counts[index] < old_storage.particle_counts[index]) {
      return std::unexpected(
          ParticlesFailure{
              .error = ParticlesError::kBadInput,
              .material_index = static_cast<std::uint32_t>(index),
              .magnitude = static_cast<double>(old_storage.particle_counts[index]),
          }
      );
    }
    materials[index].max_particle_count = max_particle_counts[index];
  }
  if (max_cell_blocks < old_storage.max_cell_blocks) {
    ParticlesFailure failure = {.error = ParticlesError::kBadInput};
    failure.magnitude = static_cast<double>(old_storage.max_cell_blocks);
    return std::unexpected(failure);
  }

  const ParticlesSettings settings = {
      .materials = materials,
      .max_added_per_try = old_storage.max_added_per_try,
      .max_cell_blocks = max_cell_blocks,
      .run_on = run_on,
      .cpu_memory = old_storage.cpu_memory,
  };
  if (const std::expected<void, ParticlesFailure> checked = CheckParticlesSettings(settings); !checked.has_value()) {
    return std::unexpected(checked.error());
  }
  const std::vector<ParticlesArrayPlan> plan = BuildParticlesArrayPlan(settings);
  if (const std::expected<void, ParticlesFailure> checked = CheckOrderItemCount(plan); !checked.has_value()) {
    return std::unexpected(checked.error());
  }

  // The whole new set of arrays is built and filled before the old one is replaced, so a failure changes nothing.
  std::expected<std::unique_ptr<ParticlesStorage>, ParticlesFailure> built = BuildStorage(settings, plan, run_memory);
  if (!built.has_value()) {
    return std::unexpected(built.error());
  }
  ParticlesStorage& new_storage = **built;
  for (std::size_t index = 0; index < materials.size(); ++index) {
    const std::expected<void, ParticlesFailure> copied = CopyCommittedMaterial(
        old_storage.arrays[index],
        new_storage.arrays[index],
        old_storage.particle_counts[index],
        materials[index].ingredient_count,
        old_storage.grouped_block_count,
        static_cast<std::uint32_t>(index)
    );
    if (!copied.has_value()) {
      return copied;
    }
  }
  new_storage.particle_counts = old_storage.particle_counts;
  new_storage.time = old_storage.time;
  new_storage.state_version = old_storage.state_version;
  new_storage.grouping_version = old_storage.grouping_version;
  new_storage.grid_version = old_storage.grid_version;
  new_storage.next_particle_id = old_storage.next_particle_id;
  new_storage.grouped_block_count = old_storage.grouped_block_count;
  new_storage.try_in_progress = false;
  // The old arrays free nothing: they are pieces of a block the step frees whole.
  ParticlesAccess::Replace(particles, std::move(*built));
  return {};
}

// NOLINTBEGIN(bugprone-easily-swappable-parameters): a block count and a bit set, as the callers name them.
std::expected<ParticleFields, ParticlesFailure> BuildFieldsFromBuffers(
    const ParticlesStorage& storage,
    std::size_t material_index,
    grid::CellBlockRange cell_blocks,
    std::uint32_t block_total,
    std::uint32_t changed_arrays
) {
  assert(material_index < storage.materials.size());
  const auto failure_index = static_cast<std::uint32_t>(material_index);
  const bool is_inside =
      cell_blocks.first_block <= block_total && cell_blocks.block_count <= block_total - cell_blocks.first_block;
  const bool is_empty_without_reason = cell_blocks.block_count == 0 && block_total != 0;
  if (!is_inside || is_empty_without_reason) {
    return std::unexpected(
        ParticlesFailure{
            .error = ParticlesError::kBadInput,
            .material_index = failure_index,
            .magnitude = static_cast<double>(cell_blocks.block_count),
        }
    );
  }
  const MaterialStorage& arrays = storage.arrays[material_index];
  const auto is_changed = [changed_arrays](ParticlesArray array) {
    return (changed_arrays & ToArrayBit(array)) != 0;
  };

  std::size_t particle_count = 0;
  if (block_total != 0) {
    const ArrayPair<std::uint64_t>& group_begin_pair = arrays.group_begin;
    const Buffer<std::uint64_t>& group_begin_buffer =
        is_changed(ParticlesArray::kGroupBegin) ? group_begin_pair.for_try : group_begin_pair.committed;
    std::uint64_t first_entry = 0;
    std::uint64_t end_entry = 0;
    const std::expected<void, BufferError> first_read =
        ReadBuffer(group_begin_buffer, cell_blocks.first_block, std::span<std::uint64_t>(&first_entry, 1));
    const std::expected<void, BufferError> end_read = ReadBuffer(
        group_begin_buffer,
        std::size_t{cell_blocks.first_block} + cell_blocks.block_count,
        std::span<std::uint64_t>(&end_entry, 1)
    );
    if (!first_read.has_value() || !end_read.has_value()) {
      const BufferError error = first_read.has_value() ? end_read.error() : first_read.error();
      ParticlesFailure failure = ToParticlesFailure(error, sizeof(std::uint64_t));
      failure.material_index = failure_index;
      return std::unexpected(failure);
    }
    particle_count = static_cast<std::size_t>(end_entry - first_entry);
  }

  ParticleFields fields;
  fields.cell_blocks = cell_blocks;
  fields.run_on = storage.run_on;
  fields.particle_count = particle_count;
  fields.id = ToNewestPointer(arrays.id, is_changed(ParticlesArray::kId));
  fields.position = ToNewestPointer(arrays.position, is_changed(ParticlesArray::kPosition));
  fields.position_when_grouped =
      ToNewestPointer(arrays.position_when_grouped, is_changed(ParticlesArray::kPositionWhenGrouped));
  fields.velocity.for_next_step =
      ToNewestPointer(arrays.velocity_for_next_step, is_changed(ParticlesArray::kVelocityForNextStep));
  fields.velocity.for_this_step =
      is_changed(ParticlesArray::kVelocityForThisStep) ? arrays.velocity_for_this_step.data() : nullptr;
  fields.fitted_velocity_change =
      ToNewestPointer(arrays.fitted_velocity_change, is_changed(ParticlesArray::kFittedVelocityChange));
  fields.mass = ToNewestPointer(arrays.mass, is_changed(ParticlesArray::kMass));
  fields.rest_volume = ToNewestPointer(arrays.rest_volume, is_changed(ParticlesArray::kRestVolume));
  fields.volume_ratio = ToNewestPointer(arrays.volume_ratio, is_changed(ParticlesArray::kVolumeRatio));
  fields.flags = ToNewestPointer(arrays.flags, is_changed(ParticlesArray::kFlags));
  fields.size_level = ToNewestPointer(arrays.size_level, is_changed(ParticlesArray::kSizeLevel));
  fields.merge_wait_passes = ToNewestPointer(arrays.merge_wait_passes, is_changed(ParticlesArray::kMergeWaitPasses));
  fields.ingredient_count = storage.materials[material_index].ingredient_count;
  fields.ingredient_fractions =
      ToNewestPointer(arrays.ingredient_fractions, is_changed(ParticlesArray::kIngredientFractions));
  fields.springy_deformation =
      ToNewestPointer(arrays.springy_deformation, is_changed(ParticlesArray::kSpringyDeformation));
  fields.permanent_volume_change =
      ToNewestPointer(arrays.permanent_volume_change, is_changed(ParticlesArray::kPermanentVolumeChange));
  fields.plate_side = ToNewestPointer(arrays.plate_side, is_changed(ParticlesArray::kPlateSide));
  const std::uint64_t* group_begin = ToNewestPointer(arrays.group_begin, is_changed(ParticlesArray::kGroupBegin));
  const std::uint32_t* cell_begin = ToNewestPointer(arrays.cell_begin, is_changed(ParticlesArray::kCellBegin));
  fields.group_begin = group_begin == nullptr ? nullptr : group_begin + cell_blocks.first_block;
  fields.cell_begin =
      cell_begin == nullptr ? nullptr : cell_begin + (std::size_t{cell_blocks.first_block} * grid::kCellPlacesPerBlock);
  return fields;
}
// NOLINTEND(bugprone-easily-swappable-parameters)

std::expected<ParticleFields, ParticlesFailure>
BuildFieldsToRead(const Particles& particles, std::size_t material_index, grid::CellBlockRange cell_blocks) {
  const ParticlesStorage& storage = ToStorage(particles);
  if (material_index >= storage.materials.size()) {
    return std::unexpected(ParticlesFailure{.error = ParticlesError::kBadInput});
  }
  return BuildFieldsFromBuffers(storage, material_index, cell_blocks, storage.grouped_block_count, 0);
}

std::uint64_t ComputeAllocatedBytes(const Particles& particles) {
  const ParticlesStorage& storage = ToStorage(particles);
  std::uint64_t bytes = 0;
  for (const MaterialStorage& material : storage.arrays) {
    bytes += ComputeBytes(material);
  }
  if (storage.order_buffers.has_value()) {
    bytes += storage.order_buffers->byte_count();
  }
  if (storage.sum_buffers.has_value()) {
    bytes += storage.sum_buffers->byte_count();
  }
  return bytes + ComputeBytes(storage.lowest_failing_id) + ComputeBytes(storage.run_on_failure)
      + ComputeBytes(storage.count_rule_statuses) + ComputeBytes(storage.count_rule_block_items)
      + ComputeBytes(storage.count_rule_energy_change) + ComputeBytes(storage.count_rule_energy_lost);
}

void ApplyNextParticleIdForTest(Particles& particles, std::uint64_t next_particle_id) {
  ToStorage(particles).next_particle_id = next_particle_id;
}

std::expected<void, ParticlesFailure>
ApplyCommittedIdForTest(Particles& particles, std::size_t material_index, std::span<const std::uint64_t> ids) {
  ParticlesStorage& storage = ToStorage(particles);
  if (material_index >= storage.materials.size() || ids.size() > storage.materials[material_index].max_particle_count) {
    return std::unexpected(ParticlesFailure{.error = ParticlesError::kBadInput});
  }
  if (!ids.empty()) {
    const std::expected<void, BufferError> written = WriteBuffer(ids, storage.arrays[material_index].id.committed, 0);
    if (!written.has_value()) {
      return std::unexpected(ToParticlesFailure(written.error(), ids.size_bytes()));
    }
  }
  storage.particle_counts[material_index] = ids.size();
  return {};
}

std::expected<void, ParticlesFailure> ApplyMergeWaitPassesForTest(
    Particles& particles,
    std::size_t material_index,
    std::span<const std::uint8_t> merge_wait_passes
) {
  ParticlesStorage& storage = ToStorage(particles);
  if (material_index >= storage.materials.size()
      || storage.materials[material_index].count_rule != CountRule::kMayBeSplitAndMerged
      || merge_wait_passes.size() > storage.particle_counts[material_index]) {
    return std::unexpected(ParticlesFailure{.error = ParticlesError::kBadInput});
  }
  if (!merge_wait_passes.empty()) {
    const std::expected<void, BufferError> written =
        WriteBuffer(merge_wait_passes, storage.arrays[material_index].merge_wait_passes.committed, 0);
    if (!written.has_value()) {
      return std::unexpected(ToParticlesFailure(written.error(), merge_wait_passes.size_bytes()));
    }
  }
  return {};
}

void ApplyCommittedStateForTest(Particles& particles, const CommittedStateForTest& state) {
  ParticlesStorage& storage = ToStorage(particles);
  storage.time = state.time;
  storage.state_version = state.state_version;
  storage.grouping_version = state.grouping_version;
  storage.grid_version = state.grid_version;
  storage.grouped_block_count = state.grouped_block_count;
}

}  // namespace fluidity::particles
