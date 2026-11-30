#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particle_memory_estimate.h"
#include "fluidity/particles/particles.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/particles_error_message.h"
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

// An array a stage may change, as its Field in a FieldList and its bit in changed_arrays.
struct FieldArray {
  Field field;
  ParticlesArray array;
};

// Every array that has a written mark. The arrays a grouping alone writes (id, position_when_grouped, rest_volume,
// size_level, ingredient_fractions, group_begin, cell_begin) have none: a grouping writes them in full.
constexpr std::array<FieldArray, 11> kFieldArrays = {
    {
        {.field = Field::kPosition, .array = ParticlesArray::kPosition},
        {.field = Field::kVelocityForNextStep, .array = ParticlesArray::kVelocityForNextStep},
        {.field = Field::kVelocityForThisStep, .array = ParticlesArray::kVelocityForThisStep},
        {.field = Field::kFittedVelocityChange, .array = ParticlesArray::kFittedVelocityChange},
        {.field = Field::kVolumeRatio, .array = ParticlesArray::kVolumeRatio},
        {.field = Field::kFlags, .array = ParticlesArray::kFlags},
        {.field = Field::kSpringyDeformation, .array = ParticlesArray::kSpringyDeformation},
        {.field = Field::kPermanentVolumeChange, .array = ParticlesArray::kPermanentVolumeChange},
        {.field = Field::kPlateSide, .array = ParticlesArray::kPlateSide},
        {.field = Field::kMass, .array = ParticlesArray::kMass},
        {.field = Field::kMergeWaitPasses, .array = ParticlesArray::kMergeWaitPasses},
    },
};

// The bits of every Field but velocity_for_this_step, which is never committed.
constexpr std::uint16_t kCommittedFieldBits = 0xFFFFU ^ static_cast<std::uint16_t>(Field::kVelocityForThisStep);

// The Fields BuildFieldsToChange accepts: the ones a stage changes. kMass and kMergeWaitPasses are left out.
constexpr FieldList kChangeableFields = ToFieldList({
    Field::kPosition,
    Field::kVelocityForNextStep,
    Field::kVelocityForThisStep,
    Field::kFittedVelocityChange,
    Field::kVolumeRatio,
    Field::kFlags,
    Field::kSpringyDeformation,
    Field::kPermanentVolumeChange,
    Field::kPlateSide,
});

// The arrays with a Field that a try commits and that `changed_arrays` holds. velocity_for_this_step is never
// committed, so it is not among them.
FieldList ToCommittedFields(std::uint32_t changed_arrays) {
  std::uint16_t bits = 0;
  for (const FieldArray& entry : kFieldArrays) {
    const bool is_changed = (changed_arrays & ToArrayBit(entry.array)) != 0;
    if (is_changed && entry.field != Field::kVelocityForThisStep) {
      bits = static_cast<std::uint16_t>(bits | static_cast<std::uint16_t>(entry.field));
    }
  }
  return {.bits = bits};
}

// The Fields of the arrays the material carries, velocity_for_this_step included: an array has a buffer when the
// material carries it.
FieldList ToCarriedFields(const MaterialStorage& arrays) {
  const std::array<std::pair<Field, bool>, 11> carried = {
      {
          {Field::kPosition, arrays.position.for_try.size() != 0},
          {Field::kVelocityForNextStep, arrays.velocity_for_next_step.for_try.size() != 0},
          {Field::kVelocityForThisStep, arrays.velocity_for_this_step.size() != 0},
          {Field::kFittedVelocityChange, arrays.fitted_velocity_change.for_try.size() != 0},
          {Field::kVolumeRatio, arrays.volume_ratio.for_try.size() != 0},
          {Field::kFlags, arrays.flags.for_try.size() != 0},
          {Field::kSpringyDeformation, arrays.springy_deformation.for_try.size() != 0},
          {Field::kPermanentVolumeChange, arrays.permanent_volume_change.for_try.size() != 0},
          {Field::kPlateSide, arrays.plate_side.for_try.size() != 0},
          {Field::kMass, arrays.mass.for_try.size() != 0},
          {Field::kMergeWaitPasses, arrays.merge_wait_passes.for_try.size() != 0},
      },
  };
  std::uint16_t bits = 0;
  for (const auto& [field, is_carried] : carried) {
    if (is_carried) {
      bits = static_cast<std::uint16_t>(bits | static_cast<std::uint16_t>(field));
    }
  }
  return {.bits = bits};
}

// NOLINTBEGIN(bugprone-easily-swappable-parameters): a first block and a block count, as the callers name them.

// The written marks of `block_count` cell blocks from `first_block`. Empty for no block.
// Requires: the blocks are inside the marks buffer, which holds max_cell_blocks entries.
std::expected<std::vector<FieldList>, BufferError>
ReadWrittenMarks(const MaterialStorage& arrays, std::uint32_t first_block, std::uint32_t block_count) {
  std::vector<FieldList> marks(block_count);
  if (block_count == 0) {
    return marks;
  }
  const std::expected<void, BufferError> read =
      ReadBuffer(arrays.written_marks, first_block, std::span<FieldList>(marks));
  if (!read.has_value()) {
    return std::unexpected(read.error());
  }
  return marks;
}

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters): the bytes asked and the material, as ToFailure names them.
ParticlesFailure ToFailureOfMaterial(BufferError error, std::uint64_t bytes_asked, std::size_t material_index) {
  ParticlesFailure failure = ToParticlesFailure(error, bytes_asked);
  failure.material_index = static_cast<std::uint32_t>(material_index);
  return failure;
}

// How many of the blocks of a range have the mark of `field`.
std::size_t CountWritten(std::span<const FieldList> marks, Field field) {
  return static_cast<std::size_t>(std::ranges::count_if(marks, [field](FieldList mark) {
    return HasField(mark, field);
  }));
}

// What a change of one range needs of the try's grouping: the written marks of the blocks and where each block's
// particles start.
struct RangeOfBlocks {
  std::uint32_t first_block = 0;
  std::vector<FieldList> marks;  // One for each block of the range.
  std::vector<std::uint64_t> group_begin;  // One more than marks: the first particle of each block, then the end.
};

// Reads the particle ranges of the try's grouping. Requires: the range lies inside the grouping, `block_count` > 0.
std::expected<std::vector<std::uint64_t>, BufferError>
ReadGroupBegin(const MaterialStorage& arrays, bool is_changed, std::uint32_t first_block, std::uint32_t block_count) {
  const Buffer<std::uint64_t>& buffer = is_changed ? arrays.group_begin.for_try : arrays.group_begin.committed;
  std::vector<std::uint64_t> group_begin(std::size_t{block_count} + 1);
  const std::expected<void, BufferError> read = ReadBuffer(buffer, first_block, std::span<std::uint64_t>(group_begin));
  if (!read.has_value()) {
    return std::unexpected(read.error());
  }
  return group_begin;
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// Copies the committed values of the particles of every run of blocks that lack the mark of `field` into the try
// buffer, one slice copy for each run. The blocks that have the mark keep what the try wrote there.
template <BufferValue Value>
std::expected<void, BufferError> CopyUnwrittenBlocks(ArrayPair<Value>& pair, Field field, const RangeOfBlocks& range) {
  std::size_t block = 0;
  while (block < range.marks.size()) {
    if (HasField(range.marks[block], field)) {
      block += 1;
      continue;
    }
    const std::size_t run_first = block;
    while (block < range.marks.size() && !HasField(range.marks[block], field)) {
      block += 1;
    }
    const auto first_particle = static_cast<std::size_t>(range.group_begin[run_first]);
    const auto particle_count = static_cast<std::size_t>(range.group_begin[block] - range.group_begin[run_first]);
    if (const std::expected<void, BufferError> copied =
            CopyBuffer(pair.committed, first_particle, particle_count, pair.for_try, first_particle);
        !copied.has_value()) {
      return copied;
    }
  }
  return {};
}

// The read and write buffers of one array for a range, by <proc-commit-try>: none of the blocks written gives the
// committed buffer to read, some written first fills the try buffer for the others, and then both are the try buffer.
// The write pointer is always the try buffer.
template <BufferValue Value>
std::expected<ArrayToChange<Value>, BufferError>
ChooseBuffers(ArrayPair<Value>& pair, Field field, const RangeOfBlocks& range) {
  const std::size_t written_count = CountWritten(range.marks, field);
  if (written_count == 0) {
    return ArrayToChange<Value>{.read = pair.committed.data(), .write = pair.for_try.data()};
  }
  if (written_count < range.marks.size()) {
    if (const std::expected<void, BufferError> copied = CopyUnwrittenBlocks(pair, field, range); !copied.has_value()) {
      return std::unexpected(copied.error());
    }
  }
  return ArrayToChange<Value>{.read = pair.for_try.data(), .write = pair.for_try.data()};
}

// The one buffer of velocity_for_this_step: no committed values to copy, so its read is null unless every block of the
// range was written.
ArrayToChange<Vec3> ChooseThisStepBuffer(Buffer<Vec3>& buffer, const RangeOfBlocks& range) {
  const bool is_all_written =
      !range.marks.empty() && CountWritten(range.marks, Field::kVelocityForThisStep) == range.marks.size();
  return {.read = is_all_written ? buffer.data() : nullptr, .write = buffer.data()};
}

// Sets the Field mark of every block of the range, in the buffer, and the array's bit in the try's record.
std::expected<void, BufferError> ApplyRangeWritten(
    MaterialStorage& arrays,
    MaterialTryState& material_state,
    const RangeOfBlocks& range,
    FieldList fields
) {
  std::vector<FieldList> marks = range.marks;
  for (FieldList& mark : marks) {
    mark.bits = static_cast<std::uint16_t>(mark.bits | fields.bits);
  }
  if (const std::expected<void, BufferError> written =
          WriteBuffer(std::span<const FieldList>(marks), arrays.written_marks, range.first_block);
      !written.has_value()) {
    return written;
  }
  material_state.has_written_marks = true;
  for (const FieldArray& entry : kFieldArrays) {
    if (HasField(fields, entry.field)) {
      material_state.changed_arrays |= ToArrayBit(entry.array);
    }
  }
  return {};
}

// Sets the marks of the material back to zero, so the next try finds the buffer as BuildParticles made it. A mark that
// stays set would need a failed copy to the GPU: the try ends whatever this write does.
void ClearWrittenMarks(ParticlesStorage& storage, const ParticlesTryState& state) {
  for (std::size_t index = 0; index < state.materials.size(); ++index) {
    if (!state.materials[index].has_written_marks) {
      continue;
    }
    Buffer<FieldList>& marks = storage.arrays[index].written_marks;
    const std::vector<FieldList> zero_marks(marks.size());
    const std::expected<void, BufferError> cleared = WriteBuffer(std::span<const FieldList>(zero_marks), marks);
    static_cast<void>(cleared);
  }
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
    // The try ends whatever this write does. Only a failed copy to the GPU can leave a mark set.
    const std::expected<void, BufferError> cleared =
        WriteBuffer(std::span<const std::uint8_t>(zero_marks), storage.arrays[index].removal_marks, 0);
    static_cast<void>(cleared);
  }
}

// Ends the try without a commit: no mark stays set, and a new try may start.
void EndTry(Particles& particles, const ParticlesTryState& state) {
  ParticlesStorage& storage = ToStorage(particles);
  ClearRemovalMarks(storage, state);
  ClearWrittenMarks(storage, state);
  storage.try_in_progress = false;
}

// What BuildChange gives: the arrays of ParticleFieldsToChange, and merge_wait_passes, which BuildFieldsToChange does
// not accept.
struct ChangeResult {
  ParticleFieldsToChange fields_to_change;
  ArrayToChange<std::uint8_t> merge_wait_passes;
};

// The first Field of `fields`, in bit order, that is not in `allowed` or that the material does not carry; none when
// `fields` holds only allowed carried ones. A bit that is no Field is not allowed.
std::optional<std::uint16_t> FindWrongField(const MaterialStorage& arrays, FieldList fields, FieldList allowed) {
  const FieldList carried = ToCarriedFields(arrays);
  constexpr std::uint32_t kAfterLastBit = 0x10000U;
  for (std::uint32_t bit = 1; bit < kAfterLastBit; bit *= 2) {
    const bool is_named = (std::uint32_t{fields.bits} & bit) != 0;
    const bool is_usable = (std::uint32_t{allowed.bits} & std::uint32_t{carried.bits} & bit) != 0;
    if (is_named && !is_usable) {
      return static_cast<std::uint16_t>(bit);
    }
  }
  return std::nullopt;
}

// BuildFieldsToChange for any array with a Field in `allowed`. Steps: 1 check the material and the range  2 check the
// fields  3 read the written marks and the first particle of each block  4 choose the buffers of each array  5 mark
// the range written.
std::expected<ChangeResult, ParticlesFailure> BuildChange(
    ParticlesTry& particles_try,
    std::size_t material_index,
    grid::CellBlockRange cell_blocks,
    FieldList fields,
    FieldList allowed
) {
  ParticlesTryState& state = ParticlesTryAccess::State(particles_try);
  ParticlesStorage& storage = ToStorage(ParticlesTryAccess::Owner(particles_try));
  // Step 1: the same material and range checks as a read, and the particle count of the range.
  if (material_index >= storage.materials.size()) {
    return std::unexpected(ParticlesFailure{.error = ParticlesError::kBadInput});
  }
  MaterialTryState& material_state = state.materials[material_index];
  MaterialStorage& arrays = storage.arrays[material_index];
  const std::expected<ParticleFields, ParticlesFailure> range_fields =
      BuildFieldsFromBuffers(storage, material_index, cell_blocks, state.block_count, material_state.changed_arrays);
  if (!range_fields.has_value()) {
    return std::unexpected(range_fields.error());
  }

  // Step 2.
  if (const std::optional<std::uint16_t> wrong_field = FindWrongField(arrays, fields, allowed);
      wrong_field.has_value()) {
    return std::unexpected(
        ParticlesFailure{
            .error = ParticlesError::kWrongFields,
            .material_index = static_cast<std::uint32_t>(material_index),
            .magnitude = static_cast<double>(*wrong_field),
        }
    );
  }

  // Step 3: no block when the grouping has none, and then there is nothing to read or to mark.
  RangeOfBlocks range{.first_block = cell_blocks.first_block, .marks = {}, .group_begin = {0}};
  if (cell_blocks.block_count != 0) {
    std::expected<std::vector<FieldList>, BufferError> marks =
        ReadWrittenMarks(arrays, cell_blocks.first_block, cell_blocks.block_count);
    if (!marks.has_value()) {
      return std::unexpected(ToFailureOfMaterial(marks.error(), 0, material_index));
    }
    const bool is_group_begin_changed = (material_state.changed_arrays & ToArrayBit(ParticlesArray::kGroupBegin)) != 0;
    std::expected<std::vector<std::uint64_t>, BufferError> group_begin =
        ReadGroupBegin(arrays, is_group_begin_changed, cell_blocks.first_block, cell_blocks.block_count);
    if (!group_begin.has_value()) {
      return std::unexpected(ToFailureOfMaterial(group_begin.error(), 0, material_index));
    }
    range.marks = std::move(*marks);
    range.group_begin = std::move(*group_begin);
  }

  // Step 4: the first failure stops the rest.
  ChangeResult result;
  result.fields_to_change = {
      .cell_blocks = cell_blocks,
      .run_on = range_fields->run_on,
      .particle_count = range_fields->particle_count,
  };
  std::optional<ParticlesFailure> failure;
  const auto choose = [&]<BufferValue Value>(Field field, ArrayPair<Value>& pair, ArrayToChange<Value>& chosen_arrays) {
    if (failure.has_value() || !HasField(fields, field)) {
      return;
    }
    const std::expected<ArrayToChange<Value>, BufferError> chosen = ChooseBuffers(pair, field, range);
    if (!chosen.has_value()) {
      failure = ToFailureOfMaterial(chosen.error(), 0, material_index);
      return;
    }
    chosen_arrays = *chosen;
  };
  ParticleFieldsToChange& to_change = result.fields_to_change;
  choose(Field::kPosition, arrays.position, to_change.position);
  choose(Field::kVelocityForNextStep, arrays.velocity_for_next_step, to_change.velocity.for_next_step);
  choose(Field::kFittedVelocityChange, arrays.fitted_velocity_change, to_change.fitted_velocity_change);
  choose(Field::kVolumeRatio, arrays.volume_ratio, to_change.volume_ratio);
  choose(Field::kFlags, arrays.flags, to_change.flags);
  choose(Field::kSpringyDeformation, arrays.springy_deformation, to_change.springy_deformation);
  choose(Field::kPermanentVolumeChange, arrays.permanent_volume_change, to_change.permanent_volume_change);
  choose(Field::kPlateSide, arrays.plate_side, to_change.plate_side);
  choose(Field::kMergeWaitPasses, arrays.merge_wait_passes, result.merge_wait_passes);
  if (failure.has_value()) {
    return std::unexpected(*failure);
  }
  if (HasField(fields, Field::kVelocityForThisStep)) {
    to_change.velocity.for_this_step = ChooseThisStepBuffer(arrays.velocity_for_this_step, range);
  }

  // Step 5: the marks are set only now, so a failed call marks nothing. An empty range has no block to mark and leaves
  // the arrays unchanged.
  if (cell_blocks.block_count != 0) {
    if (const std::expected<void, BufferError> marked = ApplyRangeWritten(arrays, material_state, range, fields);
        !marked.has_value()) {
      return std::unexpected(ToFailureOfMaterial(marked.error(), 0, material_index));
    }
  }
  return result;
}

}  // namespace

std::expected<void, BufferError> CopyCommittedValuesOfUnwrittenBlocks(
    MaterialStorage& arrays,
    std::uint32_t changed_arrays,
    FieldList fields,
    grid::CellBlockRange cell_blocks
) {
  const FieldList committed_changed = ToCommittedFields(changed_arrays);
  const FieldList to_fill = {.bits = static_cast<std::uint16_t>(fields.bits & committed_changed.bits)};
  if (to_fill.bits == 0 || cell_blocks.block_count == 0) {
    return {};
  }
  std::expected<std::vector<FieldList>, BufferError> marks =
      ReadWrittenMarks(arrays, cell_blocks.first_block, cell_blocks.block_count);
  if (!marks.has_value()) {
    return std::unexpected(marks.error());
  }
  const bool is_group_begin_changed = (changed_arrays & ToArrayBit(ParticlesArray::kGroupBegin)) != 0;
  std::expected<std::vector<std::uint64_t>, BufferError> group_begin =
      ReadGroupBegin(arrays, is_group_begin_changed, cell_blocks.first_block, cell_blocks.block_count);
  if (!group_begin.has_value()) {
    return std::unexpected(group_begin.error());
  }
  const RangeOfBlocks range{
      .first_block = cell_blocks.first_block,
      .marks = std::move(*marks),
      .group_begin = std::move(*group_begin),
  };
  // The first failure stops the rest.
  std::expected<void, BufferError> result;
  const auto fill = [&]<BufferValue Value>(Field field, ArrayPair<Value>& pair) {
    if (!result.has_value() || !HasField(to_fill, field)) {
      return;
    }
    const std::size_t written_count = CountWritten(range.marks, field);
    if (written_count != 0 && written_count < range.marks.size()) {
      result = CopyUnwrittenBlocks(pair, field, range);
    }
  };
  fill(Field::kPosition, arrays.position);
  fill(Field::kVelocityForNextStep, arrays.velocity_for_next_step);
  fill(Field::kFittedVelocityChange, arrays.fitted_velocity_change);
  fill(Field::kVolumeRatio, arrays.volume_ratio);
  fill(Field::kFlags, arrays.flags);
  fill(Field::kSpringyDeformation, arrays.springy_deformation);
  fill(Field::kPermanentVolumeChange, arrays.permanent_volume_change);
  fill(Field::kPlateSide, arrays.plate_side);
  fill(Field::kMass, arrays.mass);
  fill(Field::kMergeWaitPasses, arrays.merge_wait_passes);
  return result;
}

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

std::size_t ParticlesTry::material_count() const {
  assert(state_ != nullptr);
  return state_->materials.size();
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
  // The fill below changes no newest value, so this read may do it through the storage the try belongs to.
  ParticlesStorage& storage = ToStorage(ParticlesTryAccess::Owner(particles_try));
  if (material_index >= storage.materials.size()) {
    return std::unexpected(ParticlesFailure{.error = ParticlesError::kBadInput});
  }
  const MaterialTryState& material_state = state.materials[material_index];
  // The first build checks the range, so the marks below are read for blocks that exist.
  std::expected<ParticleFields, ParticlesFailure> fields =
      BuildFieldsFromBuffers(storage, material_index, cell_blocks, state.block_count, material_state.changed_arrays);
  if (!fields.has_value() || !material_state.has_written_marks) {
    return fields;
  }
  // An array the try changed is read from its try buffer when every block of the range was written, and from its
  // committed buffer when none was. A mixture has newest values in both: the committed values of the unwritten blocks
  // are copied into the try buffer first, and then the try buffer holds the newest value of every block.
  const FieldList carried_fields = ToCarriedFields(storage.arrays[material_index]);
  if (const std::expected<void, BufferError> filled = CopyCommittedValuesOfUnwrittenBlocks(
          storage.arrays[material_index],
          material_state.changed_arrays,
          carried_fields,
          cell_blocks
      );
      !filled.has_value()) {
    return std::unexpected(ToFailureOfMaterial(filled.error(), 0, material_index));
  }
  const std::expected<std::vector<FieldList>, BufferError> marks =
      ReadWrittenMarks(storage.arrays[material_index], cell_blocks.first_block, cell_blocks.block_count);
  if (!marks.has_value()) {
    return std::unexpected(ToFailureOfMaterial(marks.error(), 0, material_index));
  }
  std::uint32_t read_arrays = material_state.changed_arrays;
  for (const FieldArray& entry : kFieldArrays) {
    const std::uint32_t array_bit = ToArrayBit(entry.array);
    if ((read_arrays & array_bit) == 0) {
      continue;
    }
    const std::size_t written_count = CountWritten(*marks, entry.field);
    const bool is_partly_written = written_count != 0 && written_count != marks->size();
    const bool is_read_from_try_buffer =
        written_count == marks->size() || (is_partly_written && entry.field != Field::kVelocityForThisStep);
    if (!is_read_from_try_buffer) {
      read_arrays &= ~array_bit;
    }
  }
  if (read_arrays == material_state.changed_arrays) {
    return fields;
  }
  return BuildFieldsFromBuffers(storage, material_index, cell_blocks, state.block_count, read_arrays);
}

std::expected<ParticleFieldsToChange, ParticlesFailure> BuildFieldsToChange(
    ParticlesTry& particles_try,
    std::size_t material_index,
    grid::CellBlockRange cell_blocks,
    FieldList fields
) {
  std::expected<ChangeResult, ParticlesFailure> built =
      BuildChange(particles_try, material_index, cell_blocks, fields, kChangeableFields);
  if (!built.has_value()) {
    return std::unexpected(built.error());
  }
  return built->fields_to_change;
}

std::expected<ArrayToChange<std::uint8_t>, ParticlesFailure> BuildMergeWaitPassesToChange(
    ParticlesTry& particles_try,
    std::size_t material_index,
    grid::CellBlockRange cell_blocks
) {
  const FieldList merge_wait_passes = ToFieldList({Field::kMergeWaitPasses});
  std::expected<ChangeResult, ParticlesFailure> built =
      BuildChange(particles_try, material_index, cell_blocks, merge_wait_passes, merge_wait_passes);
  if (!built.has_value()) {
    return std::unexpected(built.error());
  }
  return built->merge_wait_passes;
}

std::expected<std::uint32_t, BufferError>
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters): a bit set and a block count, as the callers name them.
FindFirstPartlyWrittenBlock(const MaterialStorage& arrays, std::uint32_t changed_arrays, std::uint32_t block_count) {
  const FieldList required = ToCommittedFields(changed_arrays);
  if (required.bits == 0 || block_count == 0) {
    return block_count;
  }
  const std::expected<std::vector<FieldList>, BufferError> marks = ReadWrittenMarks(arrays, 0, block_count);
  if (!marks.has_value()) {
    return std::unexpected(marks.error());
  }
  for (std::uint32_t block = 0; block < block_count; ++block) {
    if (((*marks)[block].bits & required.bits) != required.bits) {
      return block;
    }
  }
  return block_count;
}

std::expected<void, BufferError>
ApplyGroupingWrittenMarks(MaterialStorage& arrays, MaterialTryState& material_state, std::uint32_t block_count) {
  assert(block_count <= arrays.written_marks.size());
  FieldList written = ToCarriedFields(arrays);
  written.bits = static_cast<std::uint16_t>(written.bits & kCommittedFieldBits);
  std::vector<FieldList> marks(arrays.written_marks.size());
  std::fill_n(marks.begin(), block_count, written);
  // Set before the write: ending the try clears the buffer, so a write that fails part way leaves nothing behind.
  material_state.has_written_marks = true;
  // The values of velocity_for_this_step were made for the order the grouping just replaced.
  material_state.changed_arrays &= ~ToArrayBit(ParticlesArray::kVelocityForThisStep);
  if (marks.empty()) {
    return {};
  }
  return WriteBuffer(std::span<const FieldList>(marks), arrays.written_marks, 0);
}

std::expected<void, ParticlesFailure>
CommitTry(Particles& particles, ParticlesTry&& particles_try, double committed_time) {
  // Steps: 1 take the try  2 check that nothing waits and no removal mark is set  3 check that no changed array is
  // partly written  4 make the try's buffers the committed ones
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

  // Step 3: an array a stage changed for some cell blocks only has newest values in both buffers, so it cannot be
  // committed. The first block that lacks a mark of a changed array is reported.
  for (std::size_t index = 0; index < state->materials.size(); ++index) {
    const std::expected<std::uint32_t, BufferError> first_block =
        FindFirstPartlyWrittenBlock(storage.arrays[index], state->materials[index].changed_arrays, state->block_count);
    if (!first_block.has_value()) {
      EndTry(particles, *state);
      return std::unexpected(ToFailureOfMaterial(first_block.error(), 0, index));
    }
    if (*first_block < state->block_count) {
      EndTry(particles, *state);
      return std::unexpected(
          ParticlesFailure{
              .error = ParticlesError::kArrayPartlyWritten,
              .material_index = static_cast<std::uint32_t>(index),
              .magnitude = static_cast<double>(*first_block),
          }
      );
    }
  }

  // Step 4: swapping buffers copies no array. A try that grouped carries the grouping it made.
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
  ClearWrittenMarks(storage, *state);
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
