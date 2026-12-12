#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/check_can_run_on.h"
#include "fluidity/base/memory_count.h"
#include "fluidity/base/ordered_sums.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/stable_order.h"
#include "fluidity/grid/border_block_steps.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/pressure/failure_mapping.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_memory_estimate.h"
#include "fluidity/pressure/solve_batches.h"

#if defined(FLUIDITY_HAS_GPU)
#include "fluidity/base/run_on_call.h"
#include "fluidity/pressure/pressure_stack_gpu.h"
#endif

namespace fluidity::pressure {
namespace {

// Cell places, face pieces and corners of one cell block, as BufferSizes states them.
constexpr std::uint64_t kCellPlacesInBlock = 64;
constexpr std::uint64_t kFacePiecesInBlock = 240;
constexpr std::uint64_t kCornersInBlock = 125;

// The batched layout cuts the grid into blocks, and the grid builds at most kMaxCellBlocksLimit of them. The check of
// the block shape (max_face_pieces, a 32-bit count, equals 240 per block) already keeps the blocks at or below
// 2^32 / 240, so the limit cannot be passed and BuildPressureBuffers needs no run-time check of it.
static_assert(
    (std::uint64_t{std::numeric_limits<std::uint32_t>::max()} / kFacePiecesInBlock) <= grid::kMaxCellBlocksLimit,
    "a 32-bit max_face_pieces never holds more blocks than the grid can cut"
);

PressureFailure BuildInternalFault() {
  return {.error = PressureError::kInternalFault};
}

// The product of two counts, or the largest 64-bit number when it does not fit: the bytes asked of a piece, which no
// block can hold when it wraps.
std::uint64_t MultiplySaturating(std::uint64_t left, std::uint64_t right) {
  if (left != 0 && right > std::numeric_limits<std::uint64_t>::max() / left) {
    return std::numeric_limits<std::uint64_t>::max();
  }
  return left * right;
}

// The counts of places of a run at the limits of `sizes`, with max_cells a multiple of 64.
MemoryCounts BuildCounts(const BufferSizes& sizes) {
  const std::uint64_t block_count = std::uint64_t{sizes.max_cells} / kCellPlacesInBlock;
  return {
      .cell_blocks = block_count,
      .cell_places = block_count * kCellPlacesInBlock,
      .face_places = block_count * kFacePiecesInBlock,
      .corner_places = block_count * kCornersInBlock,
      .particles = 0,
  };
}

// The counts of places of the loaded piece of the batched layout: `sizes.max_loaded_blocks` blocks.
MemoryCounts BuildLoadedCounts(const BufferSizes& sizes) {
  const std::uint64_t block_count = sizes.max_loaded_blocks;
  return {
      .cell_blocks = block_count,
      .cell_places = block_count * kCellPlacesInBlock,
      .face_places = block_count * kFacePiecesInBlock,
      .corner_places = block_count * kCornersInBlock,
      .particles = 0,
  };
}

// The items of `entry` for one copy: the count its `counted_per` names.
std::uint64_t ComputeItemCount(const MemoryEstimateEntry& entry, const MemoryCounts& counts) {
  switch (entry.counted_per) {
    case CountedPer::kCellBlock:
      return counts.cell_blocks;
    case CountedPer::kCellPlace:
      return counts.cell_places;
    case CountedPer::kFacePlace:
      return counts.face_places;
    case CountedPer::kCornerPlace:
      return counts.corner_places;
    case CountedPer::kParticle:
      return counts.particles;
    case CountedPer::kGivenCount:
      break;
  }
  return entry.given_count;
}

// The processor of the run and the two blocks the pieces come from. In a CPU run the two blocks are one object.
struct RunBlocks {
  RunOn run_on;
  RunMemory& run_memory;  // The block of the run's processor, for entries with MemoryWhere::kRunOn.
  RunMemory& cpu_run_memory;  // The block of CPU memory, for entries with MemoryWhere::kCpu.
};

// What base's working buffers hold: the most values or items they serve and the bytes they take (the item count of
// the estimate's entry, whose bytes_each is 1).
struct WorkingBufferLimit {
  std::size_t max_count;
  std::uint64_t byte_count;
};

// What an EntryWalk takes: every array of the estimate in order, or only the twins of the batched layout.
enum class WalkKind : std::uint8_t {
  kEveryEntry,
  // The loaded piece's entries: the walk goes over the estimate's entries after the arrays at the limits, which list
  // the streamed entries again in the order of BuildArrays. A Take whose name is not the next entry's takes nothing:
  // the entry is not streamed, so it has no twin.
  kLoadedTwinsOnly,
};

// Walks the entries of a memory estimate in order and builds one buffer for each, from the block the entry's `where`
// names. Every Take function checks the entry it reads against the array it builds, so an estimate that disagrees with
// the builder is kInternalFault, never a buffer of the wrong size.
class EntryWalk {
 public:
  EntryWalk(
      std::span<const MemoryEstimateEntry> estimate,
      const MemoryCounts& counts,
      const RunBlocks& blocks,
      WalkKind kind
  )
      : estimate_(estimate), counts_(counts), blocks_(blocks), kind_(kind) {
  }

  // Whether every entry was taken.
  [[nodiscard]] bool is_at_end() const {
    return next_entry_ == estimate_.size();
  }

  // The entries taken so far.
  [[nodiscard]] std::size_t taken_count() const {
    return next_entry_;
  }

  // One buffer from the next entry, which must have one copy.
  template <BufferValue Value>
  std::expected<void, PressureFailure> TakeBuffer(std::string_view name, Buffer<Value>& buffer) {
    if (IsNotNext(name)) {
      return {};
    }
    const std::expected<const MemoryEstimateEntry*, PressureFailure> entry = ReadEntry(name, sizeof(Value));
    if (!entry.has_value()) {
      return std::unexpected(entry.error());
    }
    if ((*entry)->copies != 1) {
      return std::unexpected(BuildInternalFault());
    }
    return BuildCopy(**entry, buffer);
  }

  // The cell values from the next entry, which has one copy of one value per cell place: the entry's piece, made by
  // grid::BuildCellValues, bound to no grid.
  template <BufferValue Value>
  std::expected<void, PressureFailure> TakeCellValues(std::string_view name, grid::CellValues<Value>& values) {
    if (IsNotNext(name)) {
      return {};
    }
    const std::expected<const MemoryEstimateEntry*, PressureFailure> entry = ReadGridValuesEntry(name, sizeof(Value));
    if (!entry.has_value()) {
      return std::unexpected(entry.error());
    }
    if (ComputeItemCount(**entry, counts_) != counts_.cell_places) {
      return std::unexpected(BuildInternalFault());
    }
    std::expected<grid::CellValues<Value>, grid::GridFailure> built =
        grid::BuildCellValues<Value>(ProcessorOf(**entry), BlockCount(), BlockOf(**entry));
    if (!built.has_value()) {
      return std::unexpected(ToPressureFailure(built.error()));
    }
    values = std::move(*built);
    return {};
  }

  // As TakeCellValues, for the next entry of one value per face place.
  template <BufferValue Value>
  std::expected<void, PressureFailure> TakeFaceValues(std::string_view name, grid::FaceValues<Value>& values) {
    if (IsNotNext(name)) {
      return {};
    }
    const std::expected<const MemoryEstimateEntry*, PressureFailure> entry = ReadGridValuesEntry(name, sizeof(Value));
    if (!entry.has_value()) {
      return std::unexpected(entry.error());
    }
    if (ComputeItemCount(**entry, counts_) != counts_.face_places) {
      return std::unexpected(BuildInternalFault());
    }
    std::expected<grid::FaceValues<Value>, grid::GridFailure> built =
        grid::BuildFaceValues<Value>(ProcessorOf(**entry), BlockCount(), BlockOf(**entry));
    if (!built.has_value()) {
      return std::unexpected(ToPressureFailure(built.error()));
    }
    values = std::move(*built);
    return {};
  }

  // One buffer for each copy of the next entry, which may have none.
  template <BufferValue Value>
  std::expected<void, PressureFailure> TakeBuffers(std::string_view name, std::vector<Buffer<Value>>& buffers) {
    if (IsNotNext(name)) {
      return {};
    }
    const std::expected<const MemoryEstimateEntry*, PressureFailure> entry = ReadEntry(name, sizeof(Value));
    if (!entry.has_value()) {
      return std::unexpected(entry.error());
    }
    buffers.reserve((*entry)->copies);
    for (std::uint32_t copy = 0; copy < (*entry)->copies; ++copy) {
      Buffer<Value> buffer;
      const std::expected<void, PressureFailure> built = BuildCopy(**entry, buffer);
      if (!built.has_value()) {
        return built;
      }
      buffers.push_back(std::move(buffer));
    }
    return {};
  }

  // The sum buffers from the next entry, which has one copy and states `limit.byte_count` items of 1 byte.
  std::expected<void, PressureFailure>
  TakeSumBuffers(std::string_view name, const WorkingBufferLimit& limit, std::optional<SumBuffers>& buffers) {
    if (IsNotNext(name)) {
      return {};
    }
    const std::expected<const MemoryEstimateEntry*, PressureFailure> entry = ReadEntry(name, 1);
    if (!entry.has_value()) {
      return std::unexpected(entry.error());
    }
    if ((*entry)->copies != 1 || (*entry)->given_count != limit.byte_count) {
      return std::unexpected(BuildInternalFault());
    }
    std::expected<SumBuffers, BufferError> built =
        BuildSumBuffers(ProcessorOf(**entry), limit.max_count, BlockOf(**entry));
    if (!built.has_value()) {
      return std::unexpected(ToPressureFailure(built.error(), limit.byte_count));
    }
    buffers.emplace(std::move(*built));
    return {};
  }

  // The order buffers from the next entry, as the sum buffers.
  std::expected<void, PressureFailure>
  TakeOrderBuffers(std::string_view name, const WorkingBufferLimit& limit, std::optional<OrderBuffers>& buffers) {
    if (IsNotNext(name)) {
      return {};
    }
    const std::expected<const MemoryEstimateEntry*, PressureFailure> entry = ReadEntry(name, 1);
    if (!entry.has_value()) {
      return std::unexpected(entry.error());
    }
    if ((*entry)->copies != 1 || (*entry)->given_count != limit.byte_count) {
      return std::unexpected(BuildInternalFault());
    }
    std::expected<OrderBuffers, BufferError> built =
        BuildOrderBuffers(ProcessorOf(**entry), limit.max_count, BlockOf(**entry));
    if (!built.has_value()) {
      return std::unexpected(ToPressureFailure(built.error(), limit.byte_count));
    }
    buffers.emplace(std::move(*built));
    return {};
  }

 private:
  // Whether a Take of `name` takes nothing: only a walk of the loaded twins skips, when the next entry has another name
  // or there is none.
  [[nodiscard]] bool IsNotNext(std::string_view name) const {
    if (kind_ != WalkKind::kLoadedTwinsOnly) {
      return false;
    }
    return next_entry_ >= estimate_.size() || estimate_[next_entry_].name != name;
  }

  // The next entry, when its name and the bytes of one item are the ones the caller builds. A block for a driver stack
  // is not a piece of either block, so it is a fault too.
  std::expected<const MemoryEstimateEntry*, PressureFailure> ReadEntry(std::string_view name, std::size_t item_bytes) {
    if (next_entry_ >= estimate_.size()) {
      return std::unexpected(BuildInternalFault());
    }
    const MemoryEstimateEntry& entry = estimate_[next_entry_];
    ++next_entry_;
    const bool is_the_entry_asked_for = entry.name == name && entry.bytes_each == item_bytes;
    const bool is_in_a_block = entry.where == MemoryWhere::kRunOn || entry.where == MemoryWhere::kCpu;
    if (!is_the_entry_asked_for || !is_in_a_block) {
      return std::unexpected(BuildInternalFault());
    }
    return &entry;
  }

  // The next entry for grid values: as ReadEntry, and the entry has one copy.
  std::expected<const MemoryEstimateEntry*, PressureFailure>
  ReadGridValuesEntry(std::string_view name, std::size_t item_bytes) {
    const std::expected<const MemoryEstimateEntry*, PressureFailure> entry = ReadEntry(name, item_bytes);
    if (entry.has_value() && (*entry)->copies != 1) {
      return std::unexpected(BuildInternalFault());
    }
    return entry;
  }

  // The cell blocks the grid values are built for, as the counts of the run give them.
  [[nodiscard]] std::uint32_t BlockCount() const {
    return static_cast<std::uint32_t>(counts_.cell_blocks);
  }

  [[nodiscard]] RunMemory& BlockOf(const MemoryEstimateEntry& entry) const {
    return entry.where == MemoryWhere::kCpu ? blocks_.cpu_run_memory : blocks_.run_memory;
  }

  [[nodiscard]] RunOn ProcessorOf(const MemoryEstimateEntry& entry) const {
    return entry.where == MemoryWhere::kCpu ? RunOn::kCpu : blocks_.run_on;
  }

  // One copy of `entry` as a piece of its block.
  template <BufferValue Value>
  std::expected<void, PressureFailure> BuildCopy(const MemoryEstimateEntry& entry, Buffer<Value>& buffer) {
    const std::uint64_t item_count = ComputeItemCount(entry, counts_);
    std::expected<Buffer<Value>, BufferError> built =
        BuildBuffer<Value>(ProcessorOf(entry), item_count, BlockOf(entry));
    if (!built.has_value()) {
      return std::unexpected(ToPressureFailure(built.error(), MultiplySaturating(item_count, entry.bytes_each)));
    }
    buffer = std::move(*built);
    return {};
  }

  std::span<const MemoryEstimateEntry> estimate_;
  MemoryCounts counts_;
  RunBlocks blocks_;
  WalkKind kind_;
  std::size_t next_entry_ = 0;
};

// The bytes of the sum buffers of `run_on` for `max_count` values, and of the order buffers: what the estimate's two
// working-buffer entries state as their item counts (bytes_each 1).
std::uint64_t ComputeSumBufferBytes(RunOn run_on, std::uint64_t max_count) {
  const SumBuffersSize size = ComputeSumBuffersSize(run_on);
  return (std::uint64_t{size.bytes_per_item} * max_count) + size.fixed_bytes;
}

std::uint64_t ComputeOrderBufferBytes(RunOn run_on, std::uint64_t max_count) {
  const OrderBuffersSize size = ComputeOrderBuffersSize(run_on);
  return (std::uint64_t{size.bytes_per_item} * max_count) + size.fixed_bytes;
}

// Builds every array in the order of the memory estimate, one Take per entry. The two viscous entries exist only with
// has_viscous_ingredient. The first failure stops the walk.
std::expected<void, PressureFailure> BuildArrays(
    const BufferSizes& sizes,
    RunOn run_on,
    const MemoryCounts& counts,
    EntryWalk& walk,
    PressureArrays& arrays
) {
  std::expected<void, PressureFailure> built = {};
  // Runs `take_next` while no earlier entry failed.
  const auto then = [&built](auto take_next) {
    if (built.has_value()) {
      built = take_next();
    }
  };

  // Entries 1: corner distances, then the one-material copies.
  then([&] {
    return walk.TakeBuffer("pressure: corner distance to liquid", arrays.corner_distance_to_liquid);
  });
  then([&] {
    return walk.TakeBuffer("pressure: corner distance to solid", arrays.corner_distance_to_solid);
  });
  then([&] {
    return walk.TakeBuffers("pressure: one-material corner distance", arrays.one_material_corner_distances);
  });
  then([&] {
    return walk.TakeBuffers("pressure: one-material centre distance", arrays.one_material_centre_distances);
  });
  then([&] {
    return walk.TakeBuffers(
        "pressure: one-material distances at curvature points",
        arrays.one_material_curvature_point_distances
    );
  });
  then([&] {
    return walk.TakeBuffers("pressure: one-material cell liquid moments", arrays.one_material_cell_liquid_moments);
  });

  // Entries 2: the clipped geometry.
  then([&] {
    return walk.TakeCellValues("pressure: cell geometry", arrays.cell_geometry);
  });
  then([&] {
    return walk.TakeBuffer("pressure: centre distance", arrays.centre_distance);
  });
  then([&] {
    return walk.TakeBuffer("pressure: distances at curvature points", arrays.curvature_point_distances);
  });
  then([&] {
    return walk.TakeBuffer("pressure: cell liquid moments", arrays.cell_liquid_moments);
  });
  then([&] {
    return walk.TakeBuffer("pressure: curvature cell destinations", arrays.curvature_cell_destinations);
  });
  then([&] {
    return walk.TakeBuffer("pressure: curvature cell order", arrays.curvature_cell_order);
  });
  then([&] {
    return walk.TakeBuffer("pressure: curvature group starts", arrays.curvature_group_starts);
  });
  then([&] {
    return walk.TakeFaceValues("pressure: face piece geometry", arrays.face_piece_geometry);
  });

  // Entries 3: the viscous scenes' two arrays, in the estimate only with the ingredient.
  if (sizes.has_viscous_ingredient) {
    then([&] {
      return walk.TakeCellValues("pressure: cell eighths", arrays.cell_eighths);
    });
    then([&] {
      return walk.TakeFaceValues("pressure: face piece centres", arrays.face_piece_centres);
    });
  }

  // Entries 4: material boundaries, equations and connections.
  then([&] {
    return walk.TakeBuffer("pressure: material boundaries", arrays.material_boundaries);
  });
  then([&] {
    return walk.TakeBuffer("pressure: crossed piece destinations", arrays.crossed_piece_destinations);
  });
  then([&] {
    return walk.TakeBuffer("pressure: crossed piece order", arrays.crossed_piece_order);
  });
  then([&] {
    return walk.TakeBuffer("pressure: crossed group starts", arrays.crossed_group_starts);
  });
  then([&] {
    return walk.TakeBuffer("pressure: cell equations", arrays.cell_equations);
  });
  then([&] {
    return walk.TakeBuffer("pressure: equation of cell", arrays.equation_of_cell);
  });
  then([&] {
    return walk.TakeBuffer("pressure: first equation of block", arrays.first_equation_of_block);
  });
  then([&] {
    return walk.TakeBuffer("pressure: connections", arrays.connections);
  });
  then([&] {
    return walk.TakeBuffer("pressure: connection offsets", arrays.connection_offsets);
  });
  then([&] {
    return walk.TakeBuffer("pressure: connection pairs", arrays.connection_pairs);
  });
  then([&] {
    return walk.TakeBuffer("pressure: connection flags", arrays.connection_flags);
  });
  then([&] {
    return walk.TakeBuffer("pressure: equation blob destinations", arrays.equation_blob_destinations);
  });
  then([&] {
    return walk.TakeBuffer("pressure: equation blob order", arrays.equation_blob_order);
  });

  // Entries 5: the ladder.
  then([&] {
    return walk.TakeBuffer("pressure: ladder own weights", arrays.ladder_own_weights);
  });
  then([&] {
    return walk.TakeBuffer("pressure: ladder connection weights", arrays.ladder_connection_weights);
  });
  then([&] {
    return walk.TakeBuffer("pressure: ladder connection ends", arrays.ladder_connection_ends);
  });
  then([&] {
    return walk.TakeBuffer("pressure: ladder member lists", arrays.ladder_member_lists);
  });
  then([&] {
    return walk.TakeBuffer("pressure: ladder coarse cell of cell", arrays.ladder_coarse_cell_of_cell);
  });
  then([&] {
    return walk.TakeBuffer("pressure: ladder blob ends", arrays.ladder_blob_ends);
  });
  then([&] {
    return walk.TakeBuffer("pressure: ladder terminal cells", arrays.ladder_terminal_cells);
  });
  then([&] {
    return walk.TakeBuffer("pressure: ladder corrections", arrays.ladder_corrections);
  });
  then([&] {
    return walk.TakeBuffer("pressure: ladder errors", arrays.ladder_errors);
  });
  // The ladder's GPU half: in the estimate only on the GPU.
  if (run_on == RunOn::kGpu) {
    then([&] {
      return walk.TakeBuffer("pressure: ladder high end lists", arrays.ladder_high_end_lists);
    });
    then([&] {
      return walk.TakeBuffer("pressure: ladder high end starts", arrays.ladder_high_end_starts);
    });
    then([&] {
      return walk.TakeBuffer("pressure: ladder scan", arrays.ladder_scan);
    });
    then([&] {
      return walk.TakeBuffer("pressure: ladder rung table", arrays.ladder_rung_table);
    });
    then([&] {
      return walk.TakeBuffer("pressure: ladder launch state", arrays.ladder_launch_state);
    });
  }

  // Entries 6: the solve, the blobs, the sums, the air pockets, the free solids and the progress record.
  then([&] {
    return walk.TakeBuffer("pressure: direct-solve factors", arrays.direct_solve_factors);
  });
  then([&] {
    return walk.TakeBuffers("pressure: solve vectors", arrays.solve_vectors);
  });
  then([&] {
    return walk.TakeBuffer("pressure: blob labels", arrays.blob_labels);
  });
  then([&] {
    return walk.TakeBuffer("pressure: blobs", arrays.blobs);
  });
  then([&] {
    return walk.TakeBuffer("pressure: block partials", arrays.block_partials);
  });
  then([&] {
    return walk.TakeBuffer("pressure: first partial of group", arrays.first_partial_of_group);
  });
  then([&] {
    return walk.TakeBuffer("pressure: group totals", arrays.group_totals);
  });
  then([&] {
    return walk.TakeBuffer("pressure: air pocket keys", arrays.air_pocket_keys);
  });
  then([&] {
    return walk.TakeBuffer("pressure: air pocket order", arrays.air_pocket_order);
  });
  then([&] {
    return walk.TakeBuffer("pressure: air pocket fields", arrays.air_pocket_fields);
  });
  then([&] {
    return walk.TakeBuffer("pressure: air pocket old fields", arrays.air_pocket_old_fields);
  });
  then([&] {
    return walk.TakeBuffer("pressure: free solids: guided inverse mass", arrays.guided_inverse_masses);
  });
  then([&] {
    return walk.TakeBuffer("pressure: free solids: push sums", arrays.free_solid_push_sums);
  });
  then([&] {
    return walk.TakeBuffer("pressure: progress record", arrays.progress_record);
  });
  // The blocking-material faces and the sealed gas blobs: in the estimate only with a limit that is not 0.
  const bool has_material_faces = sizes.max_blocking_material_faces != 0;
  if (has_material_faces) {
    then([&] {
      return walk.TakeBuffer("pressure: blocking material faces", arrays.blocking_material_faces);
    });
    then([&] {
      return walk.TakeBuffer(
          "pressure: blocking material face coefficients",
          arrays.blocking_material_face_coefficients
      );
    });
    then([&] {
      return walk.TakeBuffers(
          "pressure: blocking material list end equations",
          arrays.blocking_material_list_end_equations
      );
    });
    then([&] {
      return walk.TakeBuffers("pressure: blocking material list end flows", arrays.blocking_material_list_end_flows);
    });
    then([&] {
      return walk.TakeBuffers(
          "pressure: blocking material ladder pair ends",
          arrays.blocking_material_ladder_pair_ends
      );
    });
    then([&] {
      return walk.TakeBuffer(
          "pressure: blocking material ladder pair weights",
          arrays.blocking_material_ladder_pair_weights
      );
    });
    if (run_on == RunOn::kGpu) {
      then([&] {
        return walk.TakeBuffer(
            "pressure: blocking material velocity scratch",
            arrays.blocking_material_velocity_scratch
        );
      });
    }
  }
  const bool has_sealed_gas = sizes.max_sealed_gas_blobs != 0;
  if (has_sealed_gas) {
    then([&] {
      return walk.TakeBuffer("pressure: sealed gas blobs", arrays.sealed_gas_blobs);
    });
    then([&] {
      return walk.TakeBuffer("pressure: sealed gas divisors", arrays.sealed_gas_divisors);
    });
    then([&] {
      return walk.TakeBuffer("pressure: sealed gas right sides", arrays.sealed_gas_right_sides);
    });
    then([&] {
      return walk.TakeBuffer("pressure: sealed gas blob sums", arrays.sealed_gas_blob_sums);
    });
    then([&] {
      return walk.TakeBuffer("pressure: blob of connection", arrays.blob_of_connection);
    });
  }
  // The scalars of the solve loop and the state of the pieces' launches: in the estimate only on the GPU.
  if (run_on == RunOn::kGpu) {
    then([&] {
      return walk.TakeBuffer("pressure: solve scalars", arrays.solve_scalars);
    });
    then([&] {
      return walk.TakeBuffer("pressure: solve launch state", arrays.solve_launch_state);
    });
    then([&] {
      return walk.TakeBuffer("pressure: free solids: pushes", arrays.free_solid_pushes);
    });
    then([&] {
      return walk.TakeBuffer("pressure: free solids: push starts", arrays.free_solid_push_starts);
    });
    then([&] {
      return walk.TakeBuffer("pressure: free solids: push order", arrays.free_solid_push_order);
    });
    then([&] {
      return walk.TakeBuffer("pressure: free solids: group first push", arrays.free_solid_group_first_push);
    });
    then([&] {
      return walk.TakeBuffer("pressure: free solids: first group", arrays.free_solid_first_group);
    });
    then([&] {
      return walk.TakeBuffer("pressure: free solids: group partials", arrays.free_solid_group_partials);
    });
    then([&] {
      return walk.TakeBuffer("pressure: free solids: velocity changes", arrays.free_solid_velocity_changes);
    });
    then([&] {
      return walk.TakeBuffer("pressure: free solids: motion before pressure", arrays.free_solid_motion_before_pressure);
    });
    then([&] {
      return walk.TakeBuffer("pressure: free solids: term record", arrays.free_solid_term_record);
    });
  }

  // Entries 7: the working buffers of base, for one value per cell block and one item per face piece.
  const WorkingBufferLimit sum_limit = {
      .max_count = counts.cell_blocks,
      .byte_count = ComputeSumBufferBytes(run_on, counts.cell_blocks),
  };
  const std::uint64_t order_item_count = ComputeOrderItemCount(sizes);
  const WorkingBufferLimit order_limit = {
      .max_count = order_item_count,
      .byte_count = ComputeOrderBufferBytes(run_on, order_item_count),
  };
  then([&] {
    return walk.TakeSumBuffers("pressure: sum buffers", sum_limit, arrays.sum_buffers);
  });
  then([&] {
    return walk.TakeOrderBuffers("pressure: order buffers", order_limit, arrays.order_buffers);
  });
  // Entries 8: the final labels and the joins of the batched labels, in the estimate only in the batched layout, in CPU
  // memory.
  if (sizes.max_loaded_blocks > 0) {
    then([&] {
      return walk.TakeBuffer("pressure: final labels", arrays.final_labels);
    });
    then([&] {
      return walk.TakeBuffer("pressure: label joins", arrays.label_joins);
    });
  }
  // One record count for the all-liquids records and one for each one-material buffer of curvature records.
  arrays.curvature_record_counts.resize(std::size_t{1} + arrays.one_material_curvature_point_distances.size());
  return built;
}

// The bytes `block` handed out since it handed out `bytes_before`.
std::uint64_t ComputeBytesHandedOut(const RunMemory& block, std::size_t bytes_before) {
  return block.handed_out_bytes() - bytes_before;
}

// The loaded piece and the solve batches of the batched layout.
struct BatchedParts {
  std::unique_ptr<PressureArrays> loaded_arrays;
  std::unique_ptr<SolveBatches> batches;
};

// Builds the batched layout's second half from `rest_of_estimate`, the entries after the arrays at the limits: the
// loaded arrays from the twins of the streamed entries (at the loaded piece's counts, one buffer each,
// MemoryWhere::kRunOn), then the SolveBatches, which takes its own pieces of the two blocks. The entries that follow
// the twins must be exactly BuildSolveBatchesMemoryEstimate's, else kInternalFault.
std::expected<BatchedParts, PressureFailure> BuildBatchedParts(
    const BufferSizes& sizes,
    std::span<const MemoryEstimateEntry> rest_of_estimate,
    const RunBlocks& blocks
) {
  BatchedParts parts;
  parts.loaded_arrays = std::make_unique<PressureArrays>();
  const MemoryCounts loaded_counts = BuildLoadedCounts(sizes);
  EntryWalk twin_walk(rest_of_estimate, loaded_counts, blocks, WalkKind::kLoadedTwinsOnly);
  const std::expected<void, PressureFailure> built =
      BuildArrays(sizes, blocks.run_on, loaded_counts, twin_walk, *parts.loaded_arrays);
  if (!built.has_value()) {
    return std::unexpected(built.error());
  }
  const std::uint32_t block_count = sizes.max_cells / static_cast<std::uint32_t>(kCellPlacesInBlock);
  const std::size_t batches_entry_count =
      BuildSolveBatchesMemoryEstimate(blocks.run_on, block_count, sizes.max_loaded_blocks).size();
  if (rest_of_estimate.size() - twin_walk.taken_count() != batches_entry_count) {
    return std::unexpected(BuildInternalFault());
  }
  constexpr std::array kStackedWidths = {grid::BorderWidth::kTouchingCells};
  std::expected<SolveBatches, PressureFailure> batches = BuildSolveBatches(
      blocks.run_on,
      block_count,
      sizes.max_loaded_blocks,
      kStackedWidths,
      blocks.run_memory,
      blocks.cpu_run_memory
  );
  if (!batches.has_value()) {
    return std::unexpected(batches.error());
  }
  parts.batches = std::make_unique<SolveBatches>(std::move(*batches));
  return parts;
}

#if defined(FLUIDITY_HAS_GPU)
// Reserves the per-thread stack that the pressure GPU functions need (BuildPressureStackEstimate), taken from the
// driver now so that a GPU too full for it fails at setup. kOutOfMemory reports the bytes the driver would hold: the
// stack of every thread the GPU can run at once.
std::expected<void, PressureFailure> ReserveGpuStack() {
  const std::expected<MemoryEstimateEntry, PressureFailure> stack_entry = BuildPressureStackEstimate(RunOn::kGpu);
  if (!stack_entry.has_value()) {
    return std::unexpected(stack_entry.error());
  }
  const RunOnCallStatus reserved = ReservePressureStackOnGpu(stack_entry->bytes_each);
  if (reserved == RunOnCallStatus::kOutOfMemory) {
    const double stack_bytes =
        static_cast<double>(stack_entry->bytes_each) * static_cast<double>(stack_entry->given_count);
    return std::unexpected(PressureFailure{.error = PressureError::kOutOfMemory, .magnitude = stack_bytes});
  }
  if (reserved != RunOnCallStatus::kDone) {
    return std::unexpected(PressureFailure{.error = PressureError::kRunOnCallFailed});
  }
  return {};
}
#endif

}  // namespace

PressureBuffers::PressureBuffers(RunOn run_on, std::uint32_t max_cells)
    : run_on_(run_on), max_cells_(max_cells), arrays_(std::make_unique<PressureArrays>()) {
}

PressureBuffers::~PressureBuffers() = default;

const SolveBatches* FindSolveBatches(const PressureBuffers& buffers) {
  return buffers.batches_.get();
}

const SolveCopyReport* ReadSolveCopyReport(const PressureBuffers& buffers) {
  const SolveBatches* batches = FindSolveBatches(buffers);
  if (batches == nullptr) {
    return nullptr;
  }
  return &ReadSolveCopyReport(*batches);
}

void ResetSolveCopyReport(PressureBuffers& buffers) {
  SolveBatches* batches = FindMutableSolveBatches(buffers);
  if (batches != nullptr) {
    ResetSolveCopyReport(*batches);
  }
}

std::expected<std::unique_ptr<PressureBuffers>, PressureFailure> BuildPressureBuffersFromEstimate(
    const BufferSizes& sizes,
    RunOn run_on,
    RunMemory& run_memory,
    RunMemory& cpu_run_memory,
    std::span<const MemoryEstimateEntry> estimate
) {
  const MemoryCounts counts = BuildCounts(sizes);
  const bool one_block_for_both = &run_memory == &cpu_run_memory;
  const std::size_t run_on_bytes_before = run_memory.handed_out_bytes();
  const std::size_t cpu_bytes_before = cpu_run_memory.handed_out_bytes();

  // Step 1: one buffer for each entry, in the estimate's order.
  std::unique_ptr<PressureBuffers> buffers(new PressureBuffers(run_on, sizes.max_cells));
  const RunBlocks blocks = {.run_on = run_on, .run_memory = run_memory, .cpu_run_memory = cpu_run_memory};
  EntryWalk walk(estimate, counts, blocks, WalkKind::kEveryEntry);
  const std::expected<void, PressureFailure> built = BuildArrays(sizes, run_on, counts, walk, *buffers->arrays_);
  if (!built.has_value()) {
    return std::unexpected(built.error());
  }
  buffers->arrays_->max_free_solid_pushes = sizes.max_free_solid_pushes;

  // Step 1b, batched layout only: the twins of the streamed entries into the loaded arrays, then the solve batches,
  // whose entries are the rest of the estimate.
  const bool is_batched = sizes.max_loaded_blocks > 0;
  if (is_batched) {
    std::expected<BatchedParts, PressureFailure> batched =
        BuildBatchedParts(sizes, estimate.subspan(walk.taken_count()), blocks);
    if (!batched.has_value()) {
      return std::unexpected(batched.error());
    }
    buffers->loaded_arrays_ = std::move(batched->loaded_arrays);
    buffers->batches_ = std::move(batched->batches);
  }

  // Step 2: every entry was used, and each block handed out what the estimate says for its `where`. The two sums are
  // added when one block serves both, as in a CPU run.
  const std::uint64_t run_on_estimate_bytes = ComputeRunMemoryBytes(estimate, counts, MemoryWhere::kRunOn);
  const std::uint64_t cpu_estimate_bytes = ComputeRunMemoryBytes(estimate, counts, MemoryWhere::kCpu);
  bool bytes_match = false;
  if (one_block_for_both) {
    const bool sums_fit = run_on_estimate_bytes <= std::numeric_limits<std::uint64_t>::max() - cpu_estimate_bytes;
    bytes_match = sums_fit
        && ComputeBytesHandedOut(run_memory, run_on_bytes_before) == run_on_estimate_bytes + cpu_estimate_bytes;
  } else {
    bytes_match = ComputeBytesHandedOut(run_memory, run_on_bytes_before) == run_on_estimate_bytes
        && ComputeBytesHandedOut(cpu_run_memory, cpu_bytes_before) == cpu_estimate_bytes;
  }
  const bool has_every_entry_been_used = is_batched || walk.is_at_end();
  if (!has_every_entry_been_used || !bytes_match) {
    return std::unexpected(BuildInternalFault());
  }
  return buffers;
}

std::expected<std::unique_ptr<PressureBuffers>, PressureFailure>
BuildPressureBuffers(const BufferSizes& sizes, RunOn run_on, RunMemory& run_memory, RunMemory& cpu_run_memory) {
  // Step 1: the processor, then the three limits that fix the arrays' counts.
  const std::expected<void, RunOnError> can_run = CheckCanRunOn(run_on);
  if (!can_run.has_value()) {
    return std::unexpected(ToPressureFailure(can_run.error()));
  }
  // Requires: one processor for the buffers and the block, and CPU memory for the second block.
  assert(run_on == run_memory.run_on());
  assert(cpu_run_memory.run_on() == RunOn::kCpu);
  const std::uint64_t block_count = std::uint64_t{sizes.max_cells} / kCellPlacesInBlock;
  const bool cells_fill_blocks = std::uint64_t{sizes.max_cells} % kCellPlacesInBlock == 0;
  const bool face_pieces_fit_blocks = std::uint64_t{sizes.max_face_pieces} == block_count * kFacePiecesInBlock;
  const bool corners_fit_blocks = std::uint64_t{sizes.max_corners} == block_count * kCornersInBlock;
  const bool is_block_shape_right = cells_fill_blocks && face_pieces_fit_blocks && corners_fit_blocks;
  const bool is_loaded_piece_within_grid = sizes.max_loaded_blocks <= block_count;
  if (!is_block_shape_right || !is_loaded_piece_within_grid) {
    return std::unexpected(PressureFailure{.error = PressureError::kBadInput});
  }
  const bool is_size_level_count_right = CheckSizeLevelCount(sizes).has_value();
  if (!is_size_level_count_right) {
    return std::unexpected(PressureFailure{.error = PressureError::kBadInput});
  }

  // Step 2: on the GPU, the stack of the pressure functions, before any piece is taken.
#if defined(FLUIDITY_HAS_GPU)
  if (run_on == RunOn::kGpu) {
    const std::expected<void, PressureFailure> stack_reserved = ReserveGpuStack();
    if (!stack_reserved.has_value()) {
      return std::unexpected(stack_reserved.error());
    }
  }
#endif

  // Step 3: the estimate of these limits, then the walk.
  const std::vector<MemoryEstimateEntry> estimate = BuildPressureMemoryEstimate(sizes, run_on);
  return BuildPressureBuffersFromEstimate(sizes, run_on, run_memory, cpu_run_memory, estimate);
}

}  // namespace fluidity::pressure
