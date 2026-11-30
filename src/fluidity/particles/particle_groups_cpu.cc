#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_piece.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particle_groups.h"
#include "fluidity/particles/particle_memory_estimate.h"
#include "fluidity/particles/particles.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/particles_error_message.h"
#include "fluidity/particles/particles_storage.h"
#include "fluidity/particles/particles_try.h"

namespace fluidity::particles {
namespace {

constexpr std::size_t kPlacesPerBlock = grid::kCellPlacesPerBlock;

// An array a stage may change, as its Field in a FieldList and as its bit in changed_arrays.
struct FieldArray {
  Field field;
  ParticlesArray array;
};

// The arrays ReadParticleGroups copies back: the ones a stage changes (BuildFieldsToChange can name them).
constexpr std::array<FieldArray, 9> kReadBackArrays = {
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
    },
};

ParticlesFailure ToMaterialFailure(ParticlesError error, std::size_t material_index, double magnitude) {
  return {
      .error = error,
      .material_index = static_cast<std::uint32_t>(material_index),
      .magnitude = magnitude,
  };
}

// The failure of a buffer function that copies values of one material. The bytes asked matter only for an allocation,
// which no copy makes, so they are 0.
ParticlesFailure ToCopyFailure(BufferError error, std::size_t material_index) {
  ParticlesFailure failure = ToParticlesFailure(error, 0);
  failure.material_index = static_cast<std::uint32_t>(material_index);
  return failure;
}

// The arrays a material has buffers for, as ToArrayBit bits: an array the material does not carry has no buffer.
std::uint32_t ToCarriedArrayBits(const MaterialStorage& arrays) {
  std::uint32_t carried = 0;
  const auto add_if_carried = [&carried]<BufferValue Value>(ParticlesArray array, const ArrayPair<Value>& pair) {
    if (pair.for_try.size() != 0) {
      carried |= ToArrayBit(array);
    }
  };
  add_if_carried(ParticlesArray::kId, arrays.id);
  add_if_carried(ParticlesArray::kPosition, arrays.position);
  add_if_carried(ParticlesArray::kPositionWhenGrouped, arrays.position_when_grouped);
  add_if_carried(ParticlesArray::kVelocityForNextStep, arrays.velocity_for_next_step);
  add_if_carried(ParticlesArray::kFittedVelocityChange, arrays.fitted_velocity_change);
  add_if_carried(ParticlesArray::kMass, arrays.mass);
  add_if_carried(ParticlesArray::kRestVolume, arrays.rest_volume);
  add_if_carried(ParticlesArray::kVolumeRatio, arrays.volume_ratio);
  add_if_carried(ParticlesArray::kFlags, arrays.flags);
  add_if_carried(ParticlesArray::kSizeLevel, arrays.size_level);
  add_if_carried(ParticlesArray::kMergeWaitPasses, arrays.merge_wait_passes);
  add_if_carried(ParticlesArray::kIngredientFractions, arrays.ingredient_fractions);
  add_if_carried(ParticlesArray::kSpringyDeformation, arrays.springy_deformation);
  add_if_carried(ParticlesArray::kPermanentVolumeChange, arrays.permanent_volume_change);
  add_if_carried(ParticlesArray::kPlateSide, arrays.plate_side);
  add_if_carried(ParticlesArray::kGroupBegin, arrays.group_begin);
  add_if_carried(ParticlesArray::kCellBegin, arrays.cell_begin);
  if (arrays.velocity_for_this_step.size() != 0) {
    carried |= ToArrayBit(ParticlesArray::kVelocityForThisStep);
  }
  return carried;
}

// The newest group_begin of a material of the whole try: its try buffer when a grouping or a read wrote it.
const std::uint64_t* FindNewestGroupBegin(const MaterialStorage& arrays, const MaterialTryState& material_state) {
  const bool is_changed = (material_state.changed_arrays & ToArrayBit(ParticlesArray::kGroupBegin)) != 0;
  return is_changed ? arrays.group_begin.for_try.data() : arrays.group_begin.committed.data();
}

// Checks what the two functions need of the two tries: different tries, of different Particles, and a whole try in CPU
// memory, where its buffers can be read and written with spans.
std::expected<void, ParticlesFailure> CheckTries(const ParticlesTry& loaded, const ParticlesTry& whole) {
  const bool is_same_try = &loaded == &whole;
  const bool is_same_particles = &ParticlesTryAccess::Owner(loaded) == &ParticlesTryAccess::Owner(whole);
  const bool is_whole_on_cpu = ToStorage(ParticlesTryAccess::Owner(whole)).run_on == RunOn::kCpu;
  if (is_same_try || is_same_particles || !is_whole_on_cpu) {
    return std::unexpected(ParticlesFailure{.error = ParticlesError::kBadInput});
  }
  return {};
}

// Checks that the two Particles have the same materials, with the same ingredient counts and carried arrays, so that
// every array of one has its partner in the other.
std::expected<void, ParticlesFailure>
CheckSameArrays(const ParticlesStorage& loaded_storage, const ParticlesStorage& whole_storage) {
  if (loaded_storage.materials.size() != whole_storage.materials.size()) {
    return std::unexpected(
        ToMaterialFailure(ParticlesError::kWrongFields, 0, static_cast<double>(loaded_storage.materials.size()))
    );
  }
  for (std::size_t material_index = 0; material_index < loaded_storage.materials.size(); ++material_index) {
    const bool is_same_ingredient_count = loaded_storage.materials[material_index].ingredient_count
        == whole_storage.materials[material_index].ingredient_count;
    const bool is_same_carried = ToCarriedArrayBits(loaded_storage.arrays[material_index])
        == ToCarriedArrayBits(whole_storage.arrays[material_index]);
    if (!is_same_ingredient_count || !is_same_carried) {
      return std::unexpected(ToMaterialFailure(ParticlesError::kWrongFields, material_index, 0));
    }
  }
  return {};
}

// Checks that the grouping of the whole try can be copied: nothing waits, no removal mark is set, and it was made for
// the grid version of the piece.
std::expected<void, ParticlesFailure>
CheckWholeIsGrouped(const ParticlesTryState& whole_state, grid::GridVersion piece_version) {
  for (std::size_t material_index = 0; material_index < whole_state.materials.size(); ++material_index) {
    const MaterialTryState& material_state = whole_state.materials[material_index];
    const std::size_t unfinished_count = material_state.waiting_count + material_state.removal_mark_count;
    if (unfinished_count != 0) {
      return std::unexpected(
          ToMaterialFailure(ParticlesError::kGroupingStale, material_index, static_cast<double>(unfinished_count))
      );
    }
  }
  if (whole_state.grid_version.value != piece_version.value) {
    return std::unexpected(ParticlesFailure{.error = ParticlesError::kGroupingStale});
  }
  return {};
}

// The piece map as a host table, and what reading it cost.
struct PieceMap {
  std::vector<grid::CellBlockIndex> block_in_whole_grid;
  WriteParticleGroupsResult copies;
};

// Reads the piece map: from the span of a piece on the CPU, with one counted copy from the GPU otherwise.
std::expected<PieceMap, ParticlesFailure> ReadPieceMap(const grid::GridPiece& piece) {
  const std::uint32_t block_count = piece.grid().counts().cell_blocks;
  PieceMap map;
  map.block_in_whole_grid.resize(block_count);
  if (block_count == 0) {
    return map;
  }
  if (piece.grid().run_on() == RunOn::kCpu) {
    const std::span<const grid::CellBlockIndex> piece_map = piece.block_in_whole_grid();
    if (piece_map.size() < block_count) {
      return std::unexpected(ParticlesFailure{.error = ParticlesError::kInternalFault});
    }
    std::copy_n(piece_map.begin(), block_count, map.block_in_whole_grid.begin());
    return map;
  }
  const std::expected<void, BufferError> read =
      ReadBuffer(piece.block_in_whole_grid_buffer(), 0, std::span<grid::CellBlockIndex>(map.block_in_whole_grid));
  if (!read.has_value()) {
    return std::unexpected(ToCopyFailure(read.error(), 0));
  }
  map.copies = {
      .copy_count = 1,
      .bytes_copied = std::uint64_t{block_count} * sizeof(grid::CellBlockIndex),
  };
  return map;
}

// Checks that every block the piece map names is a block of the whole try's grouping.
std::expected<void, ParticlesFailure>
CheckMapIsInsideWhole(std::span<const grid::CellBlockIndex> block_in_whole_grid, std::uint32_t whole_block_count) {
  for (const grid::CellBlockIndex block : block_in_whole_grid) {
    if (block.value >= whole_block_count) {
      return std::unexpected(
          ParticlesFailure{.error = ParticlesError::kGroupingStale, .magnitude = static_cast<double>(block.value)}
      );
    }
  }
  return {};
}

// A run of piece blocks whose whole-grid blocks follow one another, so that their particles are one run in the whole
// try's arrays.
struct BlockRun {
  std::uint32_t first_piece_block = 0;
  std::uint32_t block_count = 0;
  std::uint32_t first_whole_block = 0;
};

// Cuts the piece into runs, in piece order. A piece map that ascends gives one run for a range and one for each stretch
// of border blocks that follow one another.
std::vector<BlockRun> BuildRuns(std::span<const grid::CellBlockIndex> block_in_whole_grid) {
  std::vector<BlockRun> runs;
  for (std::size_t piece_block = 0; piece_block < block_in_whole_grid.size(); ++piece_block) {
    const std::uint32_t whole_block = block_in_whole_grid[piece_block].value;
    if (!runs.empty() && runs.back().first_whole_block + runs.back().block_count == whole_block) {
      runs.back().block_count += 1;
      continue;
    }
    runs.push_back({
        .first_piece_block = static_cast<std::uint32_t>(piece_block),
        .block_count = 1,
        .first_whole_block = whole_block,
    });
  }
  return runs;
}

// Keeps the first failure of a series of copies.
void ApplyFailure(std::optional<BufferError>& failure, const std::expected<void, BufferError>& done) {
  if (!failure.has_value() && !done.has_value()) {
    failure = done.error();
  }
}

// The group_begin of the loaded try for each material: the running sum of the block counts of the whole try along the
// piece map, one more entry than blocks. Fails with kTooManyParticles for a material that `loaded` cannot hold.
// NOLINTBEGIN(bugprone-easily-swappable-parameters): the loaded and the whole storage, as the callers name them.
std::expected<std::vector<std::vector<std::uint64_t>>, ParticlesFailure> ComputeLoadedGroupBegins(
    const ParticlesStorage& loaded_storage,
    const ParticlesStorage& whole_storage,
    const ParticlesTryState& whole_state,
    std::span<const grid::CellBlockIndex> block_in_whole_grid
) {
  std::vector<std::vector<std::uint64_t>> group_begins;
  for (std::size_t material_index = 0; material_index < whole_state.materials.size(); ++material_index) {
    const std::uint64_t* whole_group_begin =
        FindNewestGroupBegin(whole_storage.arrays[material_index], whole_state.materials[material_index]);
    std::vector<std::uint64_t> group_begin(block_in_whole_grid.size() + 1);
    for (std::size_t piece_block = 0; piece_block < block_in_whole_grid.size(); ++piece_block) {
      const std::uint32_t whole_block = block_in_whole_grid[piece_block].value;
      const std::uint64_t particle_count = whole_group_begin[whole_block + 1] - whole_group_begin[whole_block];
      group_begin[piece_block + 1] = group_begin[piece_block] + particle_count;
    }
    const std::uint64_t total = group_begin.back();
    if (total > loaded_storage.materials[material_index].max_particle_count) {
      return std::unexpected(
          ToMaterialFailure(ParticlesError::kTooManyParticles, material_index, static_cast<double>(total))
      );
    }
    group_begins.push_back(std::move(group_begin));
  }
  return group_begins;
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// Where the newest values of one array of the whole try are, for each block of the piece: 1 for the try buffer, 0 for
// the committed buffer.
using BufferChoice = std::span<const std::uint8_t>;

// One array of the whole try and its partner of the loaded try.
template <BufferValue Value>
struct ArrayCopy {
  const Value* committed;  // Null: a block that is not in the try buffer has no value to copy.
  const Value* for_try;
  std::size_t values_per_particle;
  Buffer<Value>& loaded_array;
};

// What copying the particles of one material needs: the piece cut into runs, where each run's particles sit in the
// whole try, and where they go in the loaded try.
struct MaterialRuns {
  std::span<const BlockRun> runs;
  const std::uint64_t* whole_group_begin;
  std::span<const std::uint64_t> loaded_group_begin;
};

// Copies the particles of every run of piece blocks, with one WriteBuffer for each stretch of blocks whose whole-grid
// blocks follow one another and whose newest values are in one buffer, as `choice` says.
template <BufferValue Value>
std::expected<void, BufferError>
CopyParticlesOfArray(const MaterialRuns& material, BufferChoice choice, const ArrayCopy<Value>& array) {
  for (const BlockRun& run : material.runs) {
    std::uint32_t offset = 0;
    while (offset < run.block_count) {
      const std::uint32_t piece_block = run.first_piece_block + offset;
      const std::uint8_t is_try_buffer = choice[piece_block];
      std::uint32_t end = offset + 1;
      while (end < run.block_count && choice[run.first_piece_block + end] == is_try_buffer) {
        end += 1;
      }
      const std::uint64_t whole_first = material.whole_group_begin[run.first_whole_block + offset];
      const std::uint64_t whole_end = material.whole_group_begin[run.first_whole_block + end];
      const std::size_t particle_count = whole_end - whole_first;
      const Value* source = is_try_buffer != 0 ? array.for_try : array.committed;
      offset = end;
      if (source == nullptr || particle_count == 0) {
        continue;
      }
      const std::size_t values_per_particle = array.values_per_particle;
      const std::span<const Value> values(
          source + (whole_first * values_per_particle),
          particle_count * values_per_particle
      );
      const std::size_t loaded_first = material.loaded_group_begin[piece_block] * values_per_particle;
      if (const std::expected<void, BufferError> written = WriteBuffer(values, array.loaded_array, loaded_first);
          !written.has_value()) {
        return written;
      }
    }
  }
  return {};
}

// Copies the cell_begin entries of every run: 64 for each block, unchanged, since they count from the start of their
// block's group.
std::expected<void, BufferError> CopyCellBegin(
    std::span<const BlockRun> runs,
    const Buffer<std::uint32_t>& whole_cell_begin,
    Buffer<std::uint32_t>& loaded_cell_begin
) {
  for (const BlockRun& run : runs) {
    const std::span<const std::uint32_t> entries(
        whole_cell_begin.data() + (std::size_t{run.first_whole_block} * kPlacesPerBlock),
        std::size_t{run.block_count} * kPlacesPerBlock
    );
    if (const std::expected<void, BufferError> written =
            WriteBuffer(entries, loaded_cell_begin, std::size_t{run.first_piece_block} * kPlacesPerBlock);
        !written.has_value()) {
      return written;
    }
  }
  return {};
}

// For each block of the piece, whether the whole try's newest value of the array of `field` is in its try buffer: the
// array is changed in the try and the block has the written mark of the field.
std::vector<std::uint8_t> FindBlocksInTryBuffer(
    const MaterialStorage& whole_arrays,
    bool is_array_changed,
    Field field,
    std::span<const grid::CellBlockIndex> block_in_whole_grid
) {
  std::vector<std::uint8_t> choice(block_in_whole_grid.size(), 0);
  if (!is_array_changed) {
    return choice;
  }
  const FieldList* marks = whole_arrays.written_marks.data();
  for (std::size_t piece_block = 0; piece_block < block_in_whole_grid.size(); ++piece_block) {
    const bool is_written = HasField(marks[block_in_whole_grid[piece_block].value], field);
    choice[piece_block] = is_written ? 1 : 0;
  }
  return choice;
}

// What every material of one load shares.
struct LoadPlan {
  std::span<const grid::CellBlockIndex> block_in_whole_grid;
  std::vector<BlockRun> runs;
  std::vector<std::uint8_t> all_committed;  // One 0 for each piece block.
  std::vector<std::uint8_t> all_try_buffer;  // One 1 for each piece block.
};

// The arrays of one material in the two tries.
struct MaterialPair {
  std::size_t material_index;
  std::uint32_t ingredient_count;
  const MaterialStorage& whole_arrays;
  const MaterialTryState& whole_state;
  MaterialStorage& loaded_arrays;
  std::span<const std::uint64_t> loaded_group_begin;
  BufferChoice this_step_choice;  // For each piece block, whether `whole` wrote velocity.for_this_step there.
};

// Copies every array of one material from the whole try into the loaded try, but group_begin and the written marks.
std::expected<void, BufferError> CopyMaterialArrays(const LoadPlan& plan, const MaterialPair& pair) {
  const MaterialStorage& whole = pair.whole_arrays;
  MaterialStorage& loaded = pair.loaded_arrays;
  const MaterialRuns material = {
      .runs = plan.runs,
      .whole_group_begin = FindNewestGroupBegin(whole, pair.whole_state),
      .loaded_group_begin = pair.loaded_group_begin,
  };
  const std::uint32_t whole_changed = pair.whole_state.changed_arrays;
  const auto is_changed = [whole_changed](ParticlesArray array) {
    return (whole_changed & ToArrayBit(array)) != 0;
  };
  std::optional<BufferError> failure;
  // An array that only a grouping writes is, as a whole, in the try buffer or in the committed one.
  const auto copy_whole_array = [&]<BufferValue Value>(
                                    ParticlesArray array,
                                    const ArrayPair<Value>& whole_pair,
                                    ArrayPair<Value>& loaded_pair,
                                    std::size_t values_per_particle
                                ) {
    if (failure.has_value() || loaded_pair.for_try.size() == 0) {
      return;
    }
    const BufferChoice choice =
        is_changed(array) ? BufferChoice(plan.all_try_buffer) : BufferChoice(plan.all_committed);
    ApplyFailure(
        failure,
        CopyParticlesOfArray<Value>(
            material,
            choice,
            {
                .committed = whole_pair.committed.data(),
                .for_try = whole_pair.for_try.data(),
                .values_per_particle = values_per_particle,
                .loaded_array = loaded_pair.for_try,
            }
        )
    );
  };
  // An array a stage writes has one written mark for each block, so each block has its own newest buffer.
  const auto copy_marked_array = [&]<BufferValue Value>(
                                     Field field,
                                     ParticlesArray array,
                                     const ArrayPair<Value>& whole_pair,
                                     ArrayPair<Value>& loaded_pair
                                 ) {
    if (failure.has_value() || loaded_pair.for_try.size() == 0) {
      return;
    }
    const std::vector<std::uint8_t> choice =
        FindBlocksInTryBuffer(whole, is_changed(array), field, plan.block_in_whole_grid);
    ApplyFailure(
        failure,
        CopyParticlesOfArray<Value>(
            material,
            choice,
            {
                .committed = whole_pair.committed.data(),
                .for_try = whole_pair.for_try.data(),
                .values_per_particle = 1,
                .loaded_array = loaded_pair.for_try,
            }
        )
    );
  };
  copy_whole_array(ParticlesArray::kId, whole.id, loaded.id, 1);
  copy_whole_array(ParticlesArray::kPositionWhenGrouped, whole.position_when_grouped, loaded.position_when_grouped, 1);
  copy_whole_array(ParticlesArray::kRestVolume, whole.rest_volume, loaded.rest_volume, 1);
  copy_whole_array(ParticlesArray::kSizeLevel, whole.size_level, loaded.size_level, 1);
  copy_whole_array(
      ParticlesArray::kIngredientFractions,
      whole.ingredient_fractions,
      loaded.ingredient_fractions,
      pair.ingredient_count
  );
  copy_marked_array(Field::kPosition, ParticlesArray::kPosition, whole.position, loaded.position);
  copy_marked_array(
      Field::kVelocityForNextStep,
      ParticlesArray::kVelocityForNextStep,
      whole.velocity_for_next_step,
      loaded.velocity_for_next_step
  );
  copy_marked_array(
      Field::kFittedVelocityChange,
      ParticlesArray::kFittedVelocityChange,
      whole.fitted_velocity_change,
      loaded.fitted_velocity_change
  );
  copy_marked_array(Field::kMass, ParticlesArray::kMass, whole.mass, loaded.mass);
  copy_marked_array(Field::kVolumeRatio, ParticlesArray::kVolumeRatio, whole.volume_ratio, loaded.volume_ratio);
  copy_marked_array(Field::kFlags, ParticlesArray::kFlags, whole.flags, loaded.flags);
  copy_marked_array(
      Field::kMergeWaitPasses,
      ParticlesArray::kMergeWaitPasses,
      whole.merge_wait_passes,
      loaded.merge_wait_passes
  );
  copy_marked_array(
      Field::kSpringyDeformation,
      ParticlesArray::kSpringyDeformation,
      whole.springy_deformation,
      loaded.springy_deformation
  );
  copy_marked_array(
      Field::kPermanentVolumeChange,
      ParticlesArray::kPermanentVolumeChange,
      whole.permanent_volume_change,
      loaded.permanent_volume_change
  );
  copy_marked_array(Field::kPlateSide, ParticlesArray::kPlateSide, whole.plate_side, loaded.plate_side);
  if (!failure.has_value()) {
    ApplyFailure(
        failure,
        CopyCellBegin(
            plan.runs,
            is_changed(ParticlesArray::kCellBegin) ? whole.cell_begin.for_try : whole.cell_begin.committed,
            loaded.cell_begin.for_try
        )
    );
  }
  // velocity.for_this_step has one buffer and no committed values: only the blocks `whole` wrote are copied.
  if (!failure.has_value() && loaded.velocity_for_this_step.size() != 0) {
    ApplyFailure(
        failure,
        CopyParticlesOfArray<Vec3>(
            material,
            pair.this_step_choice,
            {
                .committed = nullptr,
                .for_try = whole.velocity_for_this_step.data(),
                .values_per_particle = 1,
                .loaded_array = loaded.velocity_for_this_step,
            }
        )
    );
  }
  if (failure.has_value()) {
    return std::unexpected(*failure);
  }
  return {};
}

// Sets the written marks of the loaded blocks that received velocity.for_this_step, and the array's bit in the try's
// record, after ApplyGroupingWrittenMarks, which leaves that array unwritten.
std::expected<void, BufferError> ApplyThisStepWritten(
    MaterialStorage& loaded_arrays,
    MaterialTryState& loaded_material_state,
    BufferChoice this_step_choice
) {
  const bool has_block = std::ranges::any_of(this_step_choice, [](std::uint8_t is_copied) {
    return is_copied != 0;
  });
  if (!has_block) {
    return {};
  }
  std::vector<FieldList> marks(this_step_choice.size());
  if (const std::expected<void, BufferError> read =
          ReadBuffer(loaded_arrays.written_marks, 0, std::span<FieldList>(marks));
      !read.has_value()) {
    return read;
  }
  for (std::size_t piece_block = 0; piece_block < marks.size(); ++piece_block) {
    if (this_step_choice[piece_block] != 0) {
      marks[piece_block].bits =
          static_cast<std::uint16_t>(marks[piece_block].bits | static_cast<std::uint16_t>(Field::kVelocityForThisStep));
    }
  }
  loaded_material_state.changed_arrays |= ToArrayBit(ParticlesArray::kVelocityForThisStep);
  return WriteBuffer(std::span<const FieldList>(marks), loaded_arrays.written_marks, 0);
}

// Gives one material of the loaded try its particles, tables and marks, as a grouping of the piece would leave them.
// Steps: 1 the arrays  2 group_begin  3 the old removal marks  4 the try's record  5 the written marks
std::expected<void, ParticlesFailure>
LoadMaterial(const LoadPlan& plan, const MaterialPair& pair, MaterialTryState& loaded_material_state) {
  MaterialStorage& loaded = pair.loaded_arrays;
  const std::size_t material_index = pair.material_index;
  const auto block_count = static_cast<std::uint32_t>(plan.block_in_whole_grid.size());

  // Step 1.
  if (const std::expected<void, BufferError> copied = CopyMaterialArrays(plan, pair); !copied.has_value()) {
    return std::unexpected(ToCopyFailure(copied.error(), material_index));
  }
  // Step 2: the running sum of the block counts.
  if (const std::expected<void, BufferError> written =
          WriteBuffer(pair.loaded_group_begin, loaded.group_begin.for_try, 0);
      !written.has_value()) {
    return std::unexpected(ToCopyFailure(written.error(), material_index));
  }
  // Step 3: the removal marks named particles of the old arrays, and none is left in the new ones.
  if (loaded_material_state.removal_mark_count != 0) {
    const std::vector<std::uint8_t> zero_marks(loaded_material_state.particle_count, 0);
    if (const std::expected<void, BufferError> cleared =
            WriteBuffer(std::span<const std::uint8_t>(zero_marks), loaded.removal_marks, 0);
        !cleared.has_value()) {
      return std::unexpected(ToCopyFailure(cleared.error(), material_index));
    }
  }
  // Step 4: every array the material carries, but velocity.for_this_step, now has its newest values in its try buffer.
  loaded_material_state.particle_count = pair.loaded_group_begin.back();
  loaded_material_state.waiting_count = 0;
  loaded_material_state.removal_mark_count = 0;
  loaded_material_state.changed_arrays = ToCarriedArrayBits(loaded) & ~ToArrayBit(ParticlesArray::kVelocityForThisStep);
  // Step 5: a loaded array is written for every loaded block, so the first change of a range reads and writes the try
  // buffer.
  if (const std::expected<void, BufferError> marked =
          ApplyGroupingWrittenMarks(loaded, loaded_material_state, block_count);
      !marked.has_value()) {
    return std::unexpected(ToCopyFailure(marked.error(), material_index));
  }
  if (const std::expected<void, BufferError> this_step_marked =
          ApplyThisStepWritten(loaded, loaded_material_state, pair.this_step_choice);
      !this_step_marked.has_value()) {
    return std::unexpected(ToCopyFailure(this_step_marked.error(), material_index));
  }
  return {};
}

// The first Field of `fields`, in bit order, that ReadParticleGroups cannot copy back or that the material does not
// carry; none when every named Field can be copied.
std::optional<std::uint16_t> FindWrongReadBackField(const MaterialStorage& loaded_arrays, FieldList fields) {
  const std::uint32_t carried = ToCarriedArrayBits(loaded_arrays);
  constexpr std::uint32_t kAfterLastBit = 0x10000U;
  for (std::uint32_t bit = 1; bit < kAfterLastBit; bit *= 2) {
    if ((std::uint32_t{fields.bits} & bit) == 0) {
      continue;
    }
    bool is_usable = false;
    for (const FieldArray& entry : kReadBackArrays) {
      if (static_cast<std::uint32_t>(entry.field) == bit) {
        is_usable = (carried & ToArrayBit(entry.array)) != 0;
      }
    }
    if (!is_usable) {
      return static_cast<std::uint16_t>(bit);
    }
  }
  return std::nullopt;
}

// Checks that `loaded` has no waiting particle and no removal mark: nothing was added to it since WriteParticleGroups.
std::expected<void, ParticlesFailure> CheckLoadedHasNoNewParticles(const ParticlesTryState& loaded_state) {
  for (std::size_t material_index = 0; material_index < loaded_state.materials.size(); ++material_index) {
    const MaterialTryState& material_state = loaded_state.materials[material_index];
    const std::size_t unfinished_count = material_state.waiting_count + material_state.removal_mark_count;
    if (unfinished_count != 0) {
      return std::unexpected(
          ToMaterialFailure(ParticlesError::kGroupingStale, material_index, static_cast<double>(unfinished_count))
      );
    }
  }
  return {};
}

// Where the particles of the range sit in the two tries: the same count, from these first particles.
struct RangeCopy {
  std::uint64_t loaded_first = 0;
  std::uint64_t whole_first = 0;
  std::uint64_t particle_count = 0;
};

// Finds, for one material, where the range's particles sit in the two tries, and checks that every block of the range
// holds as many in the whole try as in the loaded one.
std::expected<RangeCopy, ParticlesFailure> FindRangeCopy(
    const MaterialStorage& loaded_arrays,
    const LoadedGridPiece& loaded_grid_piece,
    const std::uint64_t* whole_group_begin,
    std::size_t material_index
) {
  const std::uint32_t block_count = loaded_grid_piece.range_in_piece.block_count;
  std::vector<std::uint64_t> loaded_group_begin(std::size_t{block_count} + 1);
  if (const std::expected<void, BufferError> read = ReadBuffer(
          loaded_arrays.group_begin.for_try,
          loaded_grid_piece.range_in_piece.first_block,
          std::span<std::uint64_t>(loaded_group_begin)
      );
      !read.has_value()) {
    return std::unexpected(ToCopyFailure(read.error(), material_index));
  }
  const std::uint64_t* whole_range_begin = whole_group_begin + loaded_grid_piece.range_in_whole_grid.first_block;
  for (std::uint32_t block = 0; block < block_count; ++block) {
    const std::uint64_t loaded_count = loaded_group_begin[block + 1] - loaded_group_begin[block];
    const std::uint64_t whole_count = whole_range_begin[block + 1] - whole_range_begin[block];
    if (loaded_count != whole_count) {
      return std::unexpected(
          ToMaterialFailure(ParticlesError::kGroupingStale, material_index, static_cast<double>(block))
      );
    }
  }
  return RangeCopy{
      .loaded_first = loaded_group_begin.front(),
      .whole_first = whole_range_begin[0],
      .particle_count = loaded_group_begin.back() - loaded_group_begin.front(),
  };
}

// Copies the arrays of `fields` of one material from the loaded try's range into the whole try's try buffers.
std::expected<void, BufferError> CopyRangeBack(
    const MaterialStorage& loaded_arrays,
    MaterialStorage& whole_arrays,
    FieldList fields,
    const RangeCopy& copy
) {
  std::optional<BufferError> failure;
  const auto read_back =
      [&]<BufferValue Value>(Field field, const Buffer<Value>& loaded_buffer, Buffer<Value>& whole_buffer) {
        if (failure.has_value() || !HasField(fields, field)) {
          return;
        }
        const std::span<Value> destination(whole_buffer.data() + copy.whole_first, copy.particle_count);
        ApplyFailure(failure, ReadBuffer(loaded_buffer, copy.loaded_first, destination));
      };
  read_back(Field::kPosition, loaded_arrays.position.for_try, whole_arrays.position.for_try);
  read_back(
      Field::kVelocityForNextStep,
      loaded_arrays.velocity_for_next_step.for_try,
      whole_arrays.velocity_for_next_step.for_try
  );
  read_back(Field::kVelocityForThisStep, loaded_arrays.velocity_for_this_step, whole_arrays.velocity_for_this_step);
  read_back(
      Field::kFittedVelocityChange,
      loaded_arrays.fitted_velocity_change.for_try,
      whole_arrays.fitted_velocity_change.for_try
  );
  read_back(Field::kVolumeRatio, loaded_arrays.volume_ratio.for_try, whole_arrays.volume_ratio.for_try);
  read_back(Field::kFlags, loaded_arrays.flags.for_try, whole_arrays.flags.for_try);
  read_back(
      Field::kSpringyDeformation,
      loaded_arrays.springy_deformation.for_try,
      whole_arrays.springy_deformation.for_try
  );
  read_back(
      Field::kPermanentVolumeChange,
      loaded_arrays.permanent_volume_change.for_try,
      whole_arrays.permanent_volume_change.for_try
  );
  read_back(Field::kPlateSide, loaded_arrays.plate_side.for_try, whole_arrays.plate_side.for_try);
  if (failure.has_value()) {
    return std::unexpected(*failure);
  }
  return {};
}

// Marks the blocks of the range written for `fields` in the whole try, and the arrays' bits in its record.
std::expected<void, BufferError> ApplyRangeWrittenInWhole(
    MaterialStorage& whole_arrays,
    MaterialTryState& whole_material_state,
    grid::CellBlockRange range,
    FieldList fields
) {
  std::vector<FieldList> marks(range.block_count);
  if (const std::expected<void, BufferError> read =
          ReadBuffer(whole_arrays.written_marks, range.first_block, std::span<FieldList>(marks));
      !read.has_value()) {
    return read;
  }
  for (FieldList& mark : marks) {
    mark.bits = static_cast<std::uint16_t>(mark.bits | fields.bits);
  }
  if (const std::expected<void, BufferError> written =
          WriteBuffer(std::span<const FieldList>(marks), whole_arrays.written_marks, range.first_block);
      !written.has_value()) {
    return written;
  }
  whole_material_state.has_written_marks = true;
  for (const FieldArray& entry : kReadBackArrays) {
    if (HasField(fields, entry.field)) {
      whole_material_state.changed_arrays |= ToArrayBit(entry.array);
    }
  }
  return {};
}

}  // namespace

std::expected<WriteParticleGroupsResult, ParticlesFailure>
WriteParticleGroups(ParticlesTry& loaded, const grid::GridPiece& piece, const ParticlesTry& whole) {
  // Steps: 1 the two tries  2 the piece map  3 the groups of the loaded try  4 each material  5 the record of the
  // piece
  if (const std::expected<void, ParticlesFailure> checked = CheckTries(loaded, whole); !checked.has_value()) {
    return std::unexpected(checked.error());
  }
  ParticlesTryState& loaded_state = ParticlesTryAccess::State(loaded);
  const ParticlesTryState& whole_state = ParticlesTryAccess::State(whole);
  ParticlesStorage& loaded_storage = ToStorage(ParticlesTryAccess::Owner(loaded));
  const ParticlesStorage& whole_storage = ToStorage(ParticlesTryAccess::Owner(whole));

  // A loaded try never removes, and a call that fails leaves it with no usable grouping.
  loaded_state.is_loaded_try = true;
  loaded_state.loaded_piece.reset();

  // Step 1: the same arrays in both, a grouping of the whole try that is for the piece's grid, and room.
  if (const std::expected<void, ParticlesFailure> same = CheckSameArrays(loaded_storage, whole_storage);
      !same.has_value()) {
    return std::unexpected(same.error());
  }
  if (const std::expected<void, ParticlesFailure> grouped = CheckWholeIsGrouped(whole_state, piece.grid().version());
      !grouped.has_value()) {
    return std::unexpected(grouped.error());
  }
  const std::uint32_t block_count = piece.grid().counts().cell_blocks;
  if (block_count > loaded_storage.max_cell_blocks) {
    return std::unexpected(
        ParticlesFailure{.error = ParticlesError::kTooManyParticles, .magnitude = static_cast<double>(block_count)}
    );
  }

  // Step 2.
  std::expected<PieceMap, ParticlesFailure> map = ReadPieceMap(piece);
  if (!map.has_value()) {
    return std::unexpected(map.error());
  }
  if (const std::expected<void, ParticlesFailure> inside =
          CheckMapIsInsideWhole(map->block_in_whole_grid, whole_state.block_count);
      !inside.has_value()) {
    return std::unexpected(inside.error());
  }

  // Step 3: before any array is written, so a piece that does not fit leaves the arrays of the loaded try as they were.
  const std::expected<std::vector<std::vector<std::uint64_t>>, ParticlesFailure> group_begins =
      ComputeLoadedGroupBegins(loaded_storage, whole_storage, whole_state, map->block_in_whole_grid);
  if (!group_begins.has_value()) {
    return std::unexpected(group_begins.error());
  }

  // Step 4.
  const LoadPlan plan = {
      .block_in_whole_grid = map->block_in_whole_grid,
      .runs = BuildRuns(map->block_in_whole_grid),
      .all_committed = std::vector<std::uint8_t>(block_count, 0),
      .all_try_buffer = std::vector<std::uint8_t>(block_count, 1),
  };
  for (std::size_t material_index = 0; material_index < whole_state.materials.size(); ++material_index) {
    const MaterialStorage& whole_arrays = whole_storage.arrays[material_index];
    const MaterialTryState& whole_material_state = whole_state.materials[material_index];
    const bool is_this_step_changed =
        (whole_material_state.changed_arrays & ToArrayBit(ParticlesArray::kVelocityForThisStep)) != 0;
    const std::vector<std::uint8_t> this_step_choice = FindBlocksInTryBuffer(
        whole_arrays,
        is_this_step_changed,
        Field::kVelocityForThisStep,
        map->block_in_whole_grid
    );
    const MaterialPair material_pair = {
        .material_index = material_index,
        .ingredient_count = whole_storage.materials[material_index].ingredient_count,
        .whole_arrays = whole_arrays,
        .whole_state = whole_material_state,
        .loaded_arrays = loaded_storage.arrays[material_index],
        .loaded_group_begin = (*group_begins)[material_index],
        .this_step_choice = this_step_choice,
    };
    if (const std::expected<void, ParticlesFailure> loaded_material =
            LoadMaterial(plan, material_pair, loaded_state.materials[material_index]);
        !loaded_material.has_value()) {
      return std::unexpected(loaded_material.error());
    }
  }

  // Step 5: the grid the groups belong to, and the piece for ReadParticleGroups.
  loaded_state.block_count = block_count;
  loaded_state.grid_version = piece.grid().version();
  loaded_state.has_grouped = true;
  loaded_state.is_block_adjusted.assign(block_count, 0);
  loaded_state.loaded_piece = LoadedGridPiece{
      .block_in_whole_grid = std::move(map->block_in_whole_grid),
      .range_in_piece = piece.range(),
      .range_in_whole_grid = piece.range_in_whole_grid(),
      .whole_state = &whole_state,
      .whole_grouping_count = whole_state.grouping_count,
  };
  return map->copies;
}

std::expected<void, ParticlesFailure>
ReadParticleGroups(const ParticlesTry& loaded, grid::CellBlockRange range, FieldList fields, ParticlesTry& whole) {
  // Steps: 1 the two tries  2 what the loaded try holds  3 the range and the fields  4 the particles of the range in
  // both tries  5 the copies  6 the written marks
  if (const std::expected<void, ParticlesFailure> checked = CheckTries(loaded, whole); !checked.has_value()) {
    return std::unexpected(checked.error());
  }
  const ParticlesTryState& loaded_state = ParticlesTryAccess::State(loaded);
  ParticlesTryState& whole_state = ParticlesTryAccess::State(whole);
  const ParticlesStorage& loaded_storage = ToStorage(ParticlesTryAccess::Owner(loaded));
  ParticlesStorage& whole_storage = ToStorage(ParticlesTryAccess::Owner(whole));

  // Step 2: a loaded try that was added to, regrouped or not written has no groups to copy back.
  if (!loaded_state.loaded_piece.has_value()) {
    return std::unexpected(ParticlesFailure{.error = ParticlesError::kGroupingStale});
  }
  const LoadedGridPiece& loaded_grid_piece = *loaded_state.loaded_piece;
  if (const std::expected<void, ParticlesFailure> unchanged = CheckLoadedHasNoNewParticles(loaded_state);
      !unchanged.has_value()) {
    return std::unexpected(unchanged.error());
  }

  // Step 3: the range of the last piece, and arrays that every material carries and no stage leaves unchanged.
  const bool is_loaded_range = range.first_block == loaded_grid_piece.range_in_whole_grid.first_block
      && range.block_count == loaded_grid_piece.range_in_whole_grid.block_count;
  if (!is_loaded_range) {
    return std::unexpected(
        ParticlesFailure{.error = ParticlesError::kBadInput, .magnitude = static_cast<double>(range.first_block)}
    );
  }
  if (const std::expected<void, ParticlesFailure> same = CheckSameArrays(loaded_storage, whole_storage);
      !same.has_value()) {
    return std::unexpected(same.error());
  }
  for (std::size_t material_index = 0; material_index < loaded_storage.materials.size(); ++material_index) {
    if (const std::optional<std::uint16_t> wrong_field =
            FindWrongReadBackField(loaded_storage.arrays[material_index], fields);
        wrong_field.has_value()) {
      return std::unexpected(
          ToMaterialFailure(ParticlesError::kWrongFields, material_index, static_cast<double>(*wrong_field))
      );
    }
  }

  // Step 4: the whole try is the one that was loaded from, with the blocks of the range holding the loaded particles.
  if (const std::expected<void, ParticlesFailure> grouped = CheckWholeIsGrouped(whole_state, loaded_state.grid_version);
      !grouped.has_value()) {
    return std::unexpected(grouped.error());
  }
  const bool is_loaded_from_this_grouping = loaded_grid_piece.whole_state == &whole_state
      && loaded_grid_piece.whole_grouping_count == whole_state.grouping_count;
  if (!is_loaded_from_this_grouping) {
    return std::unexpected(ParticlesFailure{.error = ParticlesError::kGroupingStale});
  }
  const std::uint64_t range_end = std::uint64_t{range.first_block} + range.block_count;
  if (range_end > whole_state.block_count) {
    return std::unexpected(
        ParticlesFailure{.error = ParticlesError::kGroupingStale, .magnitude = static_cast<double>(range_end)}
    );
  }
  if (range.block_count == 0) {
    return {};
  }
  std::vector<RangeCopy> copies;
  for (std::size_t material_index = 0; material_index < whole_state.materials.size(); ++material_index) {
    const std::uint64_t* whole_group_begin =
        FindNewestGroupBegin(whole_storage.arrays[material_index], whole_state.materials[material_index]);
    const std::expected<RangeCopy, ParticlesFailure> found =
        FindRangeCopy(loaded_storage.arrays[material_index], loaded_grid_piece, whole_group_begin, material_index);
    if (!found.has_value()) {
      return std::unexpected(found.error());
    }
    copies.push_back(*found);
  }

  // Step 5.
  for (std::size_t material_index = 0; material_index < copies.size(); ++material_index) {
    if (const std::expected<void, BufferError> copied = CopyRangeBack(
            loaded_storage.arrays[material_index],
            whole_storage.arrays[material_index],
            fields,
            copies[material_index]
        );
        !copied.has_value()) {
      return std::unexpected(ToCopyFailure(copied.error(), material_index));
    }
  }

  // Step 6: the marks come last, so a failed copy marks nothing: a block with no mark is read from the committed
  // buffer.
  if (fields.bits == 0) {
    return {};
  }
  for (std::size_t material_index = 0; material_index < copies.size(); ++material_index) {
    if (const std::expected<void, BufferError> marked = ApplyRangeWrittenInWhole(
            whole_storage.arrays[material_index],
            whole_state.materials[material_index],
            range,
            fields
        );
        !marked.has_value()) {
      return std::unexpected(ToCopyFailure(marked.error(), material_index));
    }
  }
  return {};
}

}  // namespace fluidity::particles
