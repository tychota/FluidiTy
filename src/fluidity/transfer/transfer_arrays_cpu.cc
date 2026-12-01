#include <cassert>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <utility>

#include "fluidity/base/buffer.h"
#include "fluidity/base/check_can_run_on.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/transfer/cells_from_particles.h"
#include "fluidity/transfer/failure_mapping.h"
#include "fluidity/transfer/grid_from_particles.h"
#include "fluidity/transfer/grid_snapshot.h"
#include "fluidity/transfer/on_processor_views.h"
#include "fluidity/transfer/solids_at_faces.h"
#include "fluidity/transfer/transfer_arrays.h"
#include "fluidity/transfer/transfer_error.h"

namespace fluidity::transfer {
namespace {

// The processor, the room and the block that every array of one builder shares.
struct ArrayBuilder {
  RunOn run_on;
  std::uint32_t max_cell_blocks;
  RunMemory& run_memory;

  // Takes one piece of run_memory for `array` and moves the built values into it. On failure `array` is unchanged.
  template <typename Value>
  std::expected<void, TransferFailure> Build(grid::FaceValues<Value>& array) const {
    std::expected<grid::FaceValues<Value>, grid::GridFailure> built =
        grid::BuildFaceValues<Value>(run_on, max_cell_blocks, run_memory);
    if (!built.has_value()) {
      return std::unexpected(ToTransferFailure(built.error()));
    }
    array = std::move(*built);
    return {};
  }

  // As above, for an array with one value per cell place.
  template <typename Value>
  std::expected<void, TransferFailure> Build(grid::CellValues<Value>& array) const {
    std::expected<grid::CellValues<Value>, grid::GridFailure> built =
        grid::BuildCellValues<Value>(run_on, max_cell_blocks, run_memory);
    if (!built.has_value()) {
      return std::unexpected(ToTransferFailure(built.error()));
    }
    array = std::move(*built);
    return {};
  }
};

// Builds each array in the order given and stops at the first failure, so the pieces of run_memory are taken in the
// order the members are declared.
template <typename... Arrays>
std::expected<void, TransferFailure> BuildInOrder(const ArrayBuilder& builder, Arrays&... arrays) {
  std::expected<void, TransferFailure> status;
  const bool all_built = ((status = builder.Build(arrays)).has_value() && ...);
  if (!all_built) {
    return status;
  }
  return {};
}

// Reports a processor that cannot run before any piece of run_memory is taken. Asserts the block is on that processor.
std::expected<void, TransferFailure> CheckBuilderProcessor(RunOn run_on, [[maybe_unused]] const RunMemory& run_memory) {
  const std::expected<void, RunOnError> can_run = CheckCanRunOn(run_on);
  if (!can_run.has_value()) {
    return std::unexpected(ToTransferFailure(can_run.error()));
  }
  // Requires: one processor for the arrays and the block.
  assert(run_on == run_memory.run_on());
  return {};
}

}  // namespace

std::expected<SolidsAtFaces, TransferFailure>
BuildSolidsAtFaces(RunOn run_on, std::uint32_t max_cell_blocks, RunMemory& run_memory) {
  const std::expected<void, TransferFailure> processor = CheckBuilderProcessor(run_on, run_memory);
  if (!processor.has_value()) {
    return std::unexpected(processor.error());
  }
  SolidsAtFaces solids_at_faces;
  const ArrayBuilder builder{.run_on = run_on, .max_cell_blocks = max_cell_blocks, .run_memory = run_memory};
  const std::expected<void, TransferFailure> built =
      BuildInOrder(builder, solids_at_faces.outside_solid, solids_at_faces.side, solids_at_faces.solid_velocity);
  if (!built.has_value()) {
    return std::unexpected(built.error());
  }
  return solids_at_faces;
}

std::expected<GridFromParticles, TransferFailure>
BuildGridFromParticles(RunOn run_on, std::uint32_t max_cell_blocks, RunMemory& run_memory) {
  const std::expected<void, TransferFailure> processor = CheckBuilderProcessor(run_on, run_memory);
  if (!processor.has_value()) {
    return std::unexpected(processor.error());
  }
  GridFromParticles grid_from_particles;
  const ArrayBuilder builder{.run_on = run_on, .max_cell_blocks = max_cell_blocks, .run_memory = run_memory};
  const std::expected<void, TransferFailure> built = BuildInOrder(
      builder,
      grid_from_particles.mass,
      grid_from_particles.momentum,
      grid_from_particles.force,
      grid_from_particles.weight_sum,
      grid_from_particles.velocity,
      grid_from_particles.value_kind,
      grid_from_particles.sides_reaching
  );
  if (!built.has_value()) {
    return std::unexpected(built.error());
  }
  return grid_from_particles;
}

std::expected<GridSnapshot, TransferFailure> BuildGridSnapshot(
    RunOn run_on,
    std::uint32_t max_cell_blocks,
    GridTime time,
    FilledFromSolved filled_from_solved,
    RunMemory& run_memory
) {
  const std::expected<void, TransferFailure> processor = CheckBuilderProcessor(run_on, run_memory);
  if (!processor.has_value()) {
    return std::unexpected(processor.error());
  }
  // Values filled from solved source faces exist after pressure only.
  if (time == GridTime::kBeforeForces && filled_from_solved == FilledFromSolved::kKept) {
    return std::unexpected(TransferFailure{.error = TransferError::kBadInput});
  }
  GridSnapshot snapshot;
  snapshot.time = time;
  const ArrayBuilder builder{.run_on = run_on, .max_cell_blocks = max_cell_blocks, .run_memory = run_memory};
  std::expected<void, TransferFailure> built = BuildInOrder(
      builder,
      snapshot.velocity,
      snapshot.value_kind,
      snapshot.is_source,
      snapshot.side,
      snapshot.outside_solid,
      snapshot.filled
  );
  if (built.has_value() && filled_from_solved == FilledFromSolved::kKept) {
    built = builder.Build(snapshot.filled_from_solved);
  }
  if (!built.has_value()) {
    return std::unexpected(built.error());
  }
  return snapshot;
}

std::expected<CellsFromParticles, TransferFailure> BuildCellsFromParticles(
    RunOn run_on,
    std::uint32_t max_cell_blocks,
    std::uint32_t ingredient_count,
    RunMemory& run_memory
) {
  // Step 1: the processor, then a count of ingredients that gives the last array a size.
  const std::expected<void, TransferFailure> processor = CheckBuilderProcessor(run_on, run_memory);
  if (!processor.has_value()) {
    return std::unexpected(processor.error());
  }
  if (ingredient_count == 0) {
    return std::unexpected(TransferFailure{.error = TransferError::kBadInput});
  }

  // Step 2: the three arrays with one value per cell place.
  CellsFromParticles cells_from_particles;
  cells_from_particles.ingredient_count = ingredient_count;
  const ArrayBuilder builder{.run_on = run_on, .max_cell_blocks = max_cell_blocks, .run_memory = run_memory};
  const std::expected<void, TransferFailure> built = BuildInOrder(
      builder,
      cells_from_particles.mass,
      cells_from_particles.rest_volume,
      cells_from_particles.current_volume
  );
  if (!built.has_value()) {
    return std::unexpected(built.error());
  }

  // Step 3: one volume per ingredient and cell place. The three arrays above passed the room check, so the room is at
  // most kMaxCellBlocksLimit (below 2^25) blocks, and this count, below 2^25 x 64 x 2^32 = 2^63, does not wrap a
  // 64-bit integer.
  const std::uint64_t volume_count =
      std::uint64_t{max_cell_blocks} * grid::kCellPlacesPerBlock * std::uint64_t{ingredient_count};
  std::expected<Buffer<double>, BufferError> volumes =
      BuildBuffer<double>(run_on, static_cast<std::size_t>(volume_count), run_memory);
  if (!volumes.has_value()) {
    // The bytes asked are volume_count x 8, held at the largest 64-bit number when the product would wrap.
    constexpr std::uint64_t kLargestByteCount = std::numeric_limits<std::uint64_t>::max();
    const bool bytes_wrap = volume_count > kLargestByteCount / sizeof(double);
    const std::uint64_t bytes_asked = bytes_wrap ? kLargestByteCount : volume_count * sizeof(double);
    return std::unexpected(ToTransferFailure(volumes.error(), bytes_asked));
  }
  cells_from_particles.ingredient_volume = std::move(*volumes);
  return cells_from_particles;
}

SolidsAtFacesOnProcessor ToSolidsAtFacesOnProcessor(const SolidsAtFaces& solids_at_faces) {
  assert(solids_at_faces.outside_solid.run_on() == solids_at_faces.side.run_on());
  assert(solids_at_faces.outside_solid.run_on() == solids_at_faces.solid_velocity.run_on());
  return {
      .outside_solid = solids_at_faces.outside_solid.data(),
      .side = solids_at_faces.side.data(),
      .solid_velocity = solids_at_faces.solid_velocity.data(),
      .time = solids_at_faces.time,
  };
}

GridSnapshotOnProcessor ToGridSnapshotOnProcessor(const GridSnapshot& snapshot) {
  assert(snapshot.velocity.run_on() == snapshot.value_kind.run_on());
  assert(snapshot.velocity.run_on() == snapshot.is_source.run_on());
  assert(snapshot.velocity.run_on() == snapshot.side.run_on());
  assert(snapshot.velocity.run_on() == snapshot.outside_solid.run_on());
  assert(snapshot.velocity.run_on() == snapshot.filled.run_on());
  // An empty filled_from_solved is always on the CPU with a null data(), so its run_on() is not compared; a kept one
  // is.
  assert(
      snapshot.filled_from_solved.data() == nullptr
      || snapshot.filled_from_solved.run_on() == snapshot.velocity.run_on()
  );
  return {
      .velocity = snapshot.velocity.data(),
      .value_kind = snapshot.value_kind.data(),
      .is_source = snapshot.is_source.data(),
      .side = snapshot.side.data(),
      .outside_solid = snapshot.outside_solid.data(),
      .filled = snapshot.filled.data(),
      .filled_from_solved = snapshot.filled_from_solved.data(),
  };
}

}  // namespace fluidity::transfer
