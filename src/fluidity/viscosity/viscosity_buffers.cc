#include "fluidity/viscosity/viscosity_buffers.h"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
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
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/touching_cells.h"
#include "fluidity/viscosity/deformation_rate.h"
#include "fluidity/viscosity/failure_mapping.h"
#include "fluidity/viscosity/velocity_solve_device_steps.h"
#include "fluidity/viscosity/viscosity_error.h"
#include "fluidity/viscosity/viscosity_memory_estimate.h"
#include "fluidity/viscosity/viscosity_status_record.h"
#include "fluidity/viscosity/viscous_solid_types.h"

#if defined(FLUIDITY_HAS_GPU)
#include "fluidity/base/run_on_call.h"
#include "fluidity/viscosity/viscosity_stack_gpu.h"
#endif

namespace fluidity::viscosity {
namespace {

// The processor of the buffers and the two blocks their pieces come from.
struct RunBlocks {
  RunOn run_on;
  RunMemory& run_memory;
  RunMemory& cpu_run_memory;
};

// Hands out the pieces of the two blocks in the order of the estimate. The first failure is kept and every later
// request returns an empty array without taking a piece, so the builder checks once, at the end of its steps.
//
// Requires: every request names an array of the estimate, in its order.
class PieceTaker {
 public:
  explicit PieceTaker(const RunBlocks& blocks)
      : run_on_(blocks.run_on), run_memory_(blocks.run_memory), cpu_run_memory_(blocks.cpu_run_memory) {
  }

  [[nodiscard]] const std::optional<ViscosityFailure>& failure() const {
    return failure_;
  }

  // An array of `count` values on the run's processor.
  template <BufferValue Value>
  Buffer<Value> TakeBuffer(std::uint64_t count) {
    return TakeBufferFrom<Value>(run_on_, count, run_memory_);
  }

  // `kCount` arrays of `count` values each, on the run's processor, each its own piece.
  template <BufferValue Value, int kCount>
  std::vector<Buffer<Value>> TakeManyBuffers(std::uint64_t count) {
    std::vector<Buffer<Value>> taken;
    taken.reserve(static_cast<std::size_t>(kCount));
    for (int index = 0; index < kCount; ++index) {
      taken.push_back(TakeBuffer<Value>(count));
    }
    return taken;
  }

  // An array of `count` values in CPU memory.
  template <BufferValue Value>
  Buffer<Value> TakeCpuBuffer(std::uint64_t count) {
    return TakeBufferFrom<Value>(RunOn::kCpu, count, cpu_run_memory_);
  }

  // Cell, face or other grid values for `block_count` cell blocks, on the run's processor.
  template <typename Values, typename Build>
  Values TakeValues(std::uint32_t block_count, Build build) {
    if (failure_.has_value()) {
      return Values{};
    }
    std::expected<Values, grid::GridFailure> built = build(run_on_, block_count, run_memory_);
    if (!built.has_value()) {
      failure_ = ToViscosityFailure(built.error());
      return Values{};
    }
    return std::move(*built);
  }

  // `kCount` arrays of grid values, each its own piece.
  template <typename Values, int kCount, typename Build>
  std::vector<Values> TakeManyValues(std::uint32_t block_count, Build build) {
    std::vector<Values> taken;
    taken.reserve(static_cast<std::size_t>(kCount));
    for (int index = 0; index < kCount; ++index) {
      taken.push_back(TakeValues<Values>(block_count, build));
    }
    return taken;
  }

  std::optional<SumBuffers> TakeSumBuffers(std::size_t max_count) {
    if (failure_.has_value()) {
      return std::nullopt;
    }
    const SumBuffersSize size = ComputeSumBuffersSize(run_on_);
    std::expected<SumBuffers, BufferError> built = BuildSumBuffers(run_on_, max_count, run_memory_);
    if (!built.has_value()) {
      failure_ = ToViscosityFailure(built.error(), (std::uint64_t{size.bytes_per_item} * max_count) + size.fixed_bytes);
      return std::nullopt;
    }
    return std::move(*built);
  }

  std::optional<OrderBuffers> TakeOrderBuffers(std::size_t max_count) {
    if (failure_.has_value()) {
      return std::nullopt;
    }
    const OrderBuffersSize size = ComputeOrderBuffersSize(run_on_);
    std::expected<OrderBuffers, BufferError> built = BuildOrderBuffers(run_on_, max_count, run_memory_);
    if (!built.has_value()) {
      failure_ = ToViscosityFailure(built.error(), (std::uint64_t{size.bytes_per_item} * max_count) + size.fixed_bytes);
      return std::nullopt;
    }
    return std::move(*built);
  }

 private:
  template <BufferValue Value>
  Buffer<Value> TakeBufferFrom(RunOn run_on, std::uint64_t count, RunMemory& memory) {
    if (failure_.has_value()) {
      return Buffer<Value>{};
    }
    std::expected<Buffer<Value>, BufferError> built =
        BuildBuffer<Value>(run_on, static_cast<std::size_t>(count), memory);
    if (!built.has_value()) {
      failure_ = ToViscosityFailure(built.error(), count * sizeof(Value));
      return Buffer<Value>{};
    }
    return std::move(*built);
  }

  RunOn run_on_;
  RunMemory& run_memory_;
  RunMemory& cpu_run_memory_;
  std::optional<ViscosityFailure> failure_;
};

// The bytes a block handed out since `before`.
std::uint64_t ComputeBytesHandedOut(const RunMemory& memory, std::size_t before) {
  return memory.handed_out_bytes() - before;
}

#if defined(FLUIDITY_HAS_GPU)
// Reserves the per-thread stack that the viscosity GPU functions need (BuildViscosityStackEstimate), taken from the
// driver now so that a GPU too full for it fails at setup. kOutOfMemory reports the bytes the driver would hold: the
// stack of every thread the GPU can run at once.
std::expected<void, ViscosityFailure> ReserveGpuStack() {
  const std::expected<MemoryEstimateEntry, ViscosityFailure> stack_entry = BuildViscosityStackEstimate(RunOn::kGpu);
  if (!stack_entry.has_value()) {
    return std::unexpected(stack_entry.error());
  }
  const RunOnCallStatus reserved = ReserveViscosityStackOnGpu(stack_entry->bytes_each);
  if (reserved == RunOnCallStatus::kOutOfMemory) {
    const double stack_bytes =
        static_cast<double>(stack_entry->bytes_each) * static_cast<double>(stack_entry->given_count);
    return std::unexpected(ViscosityFailure{.error = ViscosityError::kOutOfMemory, .magnitude = stack_bytes});
  }
  if (reserved != RunOnCallStatus::kDone) {
    return std::unexpected(ViscosityFailure{.error = ViscosityError::kRunOnCallFailed});
  }
  return {};
}
#endif

}  // namespace

std::uint64_t ComputeViscosityBufferBytes(const ViscosityBufferSettings& settings) {
  const std::vector<MemoryEstimateEntry> estimate = BuildViscosityMemoryEstimate(settings);
  const MemoryCounts no_counts = {};
  const std::uint64_t run_on_bytes = ComputeRunMemoryBytes(estimate, no_counts, MemoryWhere::kRunOn);
  const std::uint64_t cpu_bytes = ComputeRunMemoryBytes(estimate, no_counts, MemoryWhere::kCpu);
  if (run_on_bytes > std::numeric_limits<std::uint64_t>::max() - cpu_bytes) {
    return std::numeric_limits<std::uint64_t>::max();
  }
  return run_on_bytes + cpu_bytes;
}

std::expected<ViscosityBuffers, ViscosityFailure>
BuildViscosityBuffers(const ViscosityBufferSettings& settings, RunMemory& run_memory, RunMemory& cpu_run_memory) {
  // Step 1: the checks that take nothing: the layout, the counts, the processor.
  if (settings.max_loaded_blocks > 0) {
    return std::unexpected(ViscosityFailure{.error = ViscosityError::kSolveInBatchesNotSupported});
  }
  const std::expected<void, ViscosityFailure> counts_are_right = CheckViscosityBufferCounts(settings);
  if (!counts_are_right.has_value()) {
    return std::unexpected(counts_are_right.error());
  }
  const std::expected<void, RunOnError> can_run = CheckCanRunOn(settings.run_on);
  if (!can_run.has_value()) {
    return std::unexpected(ToViscosityFailure(can_run.error()));
  }
  // Requires: one processor for the buffers and the first block, and CPU memory for the second block.
  assert(settings.run_on == run_memory.run_on());
  assert(cpu_run_memory.run_on() == RunOn::kCpu);

  // Step 2: on the GPU, the stack of the viscosity functions, before any piece is taken.
#if defined(FLUIDITY_HAS_GPU)
  if (settings.run_on == RunOn::kGpu) {
    const std::expected<void, ViscosityFailure> stack_reserved = ReserveGpuStack();
    if (!stack_reserved.has_value()) {
      return std::unexpected(stack_reserved.error());
    }
  }
#endif

  // Step 3: the estimate of these limits, then the build that checks itself against it.
  const std::vector<MemoryEstimateEntry> estimate = BuildViscosityMemoryEstimate(settings);
  return BuildViscosityBuffersFromEstimate(settings, run_memory, cpu_run_memory, estimate);
}

std::expected<ViscosityBuffers, ViscosityFailure> BuildViscosityBuffersFromEstimate(
    const ViscosityBufferSettings& settings,
    RunMemory& run_memory,
    RunMemory& cpu_run_memory,
    std::span<const MemoryEstimateEntry> estimate
) {
  // Requires, as the public form: one processor for the buffers and the first block, CPU memory for the second.
  assert(settings.run_on == run_memory.run_on());
  assert(cpu_run_memory.run_on() == RunOn::kCpu);
  const bool one_block_for_both = &run_memory == &cpu_run_memory;
  const std::size_t run_on_bytes_before = run_memory.handed_out_bytes();
  const std::size_t cpu_bytes_before = cpu_run_memory.handed_out_bytes();

  // Step 1: one piece for each array, in the order of the estimate. Counts are as the estimate states them.
  const auto cells = static_cast<std::uint64_t>(settings.max_cell_count);
  const auto faces = static_cast<std::uint64_t>(settings.max_face_count);
  const auto points = static_cast<std::uint64_t>(settings.max_rate_point_count);
  const auto coefficients = static_cast<std::uint64_t>(settings.max_coefficient_count);
  const auto block_count = static_cast<std::uint32_t>(cells / grid::kCellPlacesPerBlock);
  const bool is_gpu_run = settings.run_on == RunOn::kGpu;
  const auto build_cell_values = [](RunOn run_on, std::uint32_t blocks, RunMemory& memory) {
    return grid::BuildCellValues<double>(run_on, blocks, memory);
  };
  const auto build_face_values = [](RunOn run_on, std::uint32_t blocks, RunMemory& memory) {
    return grid::BuildFaceValues<double>(run_on, blocks, memory);
  };

  ViscosityBuffers buffers(settings);
  ViscosityArrays& arrays = buffers.arrays_;
  PieceTaker taker(RunBlocks{.run_on = settings.run_on, .run_memory = run_memory, .cpu_run_memory = cpu_run_memory});
  using CellDoubles = grid::CellValues<double>;
  using FaceDoubles = grid::FaceValues<double>;
  arrays.cell_viscosity = taker.TakeValues<CellDoubles>(block_count, build_cell_values);
  arrays.pressure_candidate = taker.TakeValues<CellDoubles>(block_count, build_cell_values);
  arrays.imbalance = taker.TakeValues<CellDoubles>(block_count, build_cell_values);
  arrays.pressure_diagonal = taker.TakeValues<CellDoubles>(block_count, build_cell_values);
  arrays.kept_directions = taker.TakeManyValues<CellDoubles, kKeptDirectionCount>(block_count, build_cell_values);
  arrays.kept_responses = taker.TakeManyValues<CellDoubles, kKeptDirectionCount>(block_count, build_cell_values);
  arrays.points = taker.TakeBuffer<DeformationRatePoint>(points);
  arrays.coefficients = taker.TakeBuffer<FaceCoefficient>(coefficients);
  arrays.point_uses = taker.TakeBuffer<RatePointUse>(coefficients);
  arrays.first_use_of_face = taker.TakeBuffer<std::uint32_t>(faces + settings.max_material_faces + 1);
  arrays.grouping_destination = taker.TakeBuffer<std::uint32_t>(coefficients);
  arrays.grouping_item_order = taker.TakeBuffer<std::uint32_t>(coefficients);
  arrays.point_rate = taker.TakeBuffer<double>(points);
  arrays.first_point_of_block = taker.TakeBuffer<std::uint32_t>(std::uint64_t{block_count} + 1);
  arrays.power_partials = taker.TakeBuffer<double>(block_count);
  arrays.face_inertia = taker.TakeValues<FaceDoubles>(block_count, build_face_values);
  arrays.velocity_diagonal = taker.TakeValues<FaceDoubles>(block_count, build_face_values);
  arrays.base_momentum = taker.TakeValues<FaceDoubles>(block_count, build_face_values);
  arrays.momentum = taker.TakeValues<FaceDoubles>(block_count, build_face_values);
  arrays.candidate_velocity = taker.TakeValues<FaceDoubles>(block_count, build_face_values);
  arrays.error = taker.TakeValues<FaceDoubles>(block_count, build_face_values);
  arrays.scaled_error = taker.TakeValues<FaceDoubles>(block_count, build_face_values);
  arrays.direction = taker.TakeValues<FaceDoubles>(block_count, build_face_values);
  arrays.operator_output = taker.TakeValues<FaceDoubles>(block_count, build_face_values);
  arrays.sealed_gas_blob_vectors = taker.TakeManyBuffers<double, kSealedGasBlobVectors>(settings.max_sealed_gas_blobs);
  arrays.material_face_vectors =
      taker.TakeBuffer<double>(std::uint64_t{settings.max_material_faces} * kMaterialFaceVectors);
  arrays.material_face_words = taker.TakeBuffer<MaterialFaceWords>(settings.max_material_faces);
  arrays.material_face_velocity_before_pressure = taker.TakeBuffer<double>(settings.max_material_faces);
  arrays.material_face_blocking_index = taker.TakeBuffer<std::uint32_t>(settings.max_material_faces);
  arrays.free_solid_vectors = taker.TakeBuffer<double>(std::uint64_t{settings.max_free_solids} * kFreeSolidVectors);
  arrays.free_solid_blocks = taker.TakeBuffer<double>(std::uint64_t{settings.max_free_solids} * kFreeSolidBlockLength);
  arrays.free_solid_factors = taker.TakeBuffer<double>(std::uint64_t{settings.max_free_solids} * kFreeSolidBlockLength);
  arrays.free_solid_motion_before_pressure =
      taker.TakeBuffer<double>(std::uint64_t{settings.max_free_solids} * kFreeSolidMotionValues);
  arrays.free_solid_entries = taker.TakeBuffer<std::int32_t>(settings.max_free_solids);
  arrays.material_face_momentum = taker.TakeBuffer<double>(settings.max_material_faces);
  arrays.material_face_velocity = taker.TakeBuffer<double>(settings.max_material_faces);
  arrays.blocking_material_velocity = taker.TakeBuffer<double>(settings.max_material_faces);
  arrays.blocking_material_push = taker.TakeBuffer<double>(settings.max_material_faces);
  arrays.free_solid_momentum =
      taker.TakeBuffer<double>(std::uint64_t{settings.max_free_solids} * kFreeSolidMotionValues);
  arrays.free_solid_motion = taker.TakeBuffer<double>(std::uint64_t{settings.max_free_solids} * kFreeSolidMotionValues);
  arrays.free_solid_push = taker.TakeBuffer<double>(std::uint64_t{settings.max_free_solids} * kFreeSolidMotionValues);
  arrays.solid_index_of_point = taker.TakeBuffer<std::int32_t>(points);
  arrays.solid_point_coefficients = taker.TakeBuffer<double>(points * kSolidPointValues);
  arrays.solid_push_partials = taker.TakeBuffer<double>(std::uint64_t{block_count} * settings.max_solids * kPushValues);
  arrays.push_on_solids = taker.TakeBuffer<double>(std::uint64_t{settings.max_solids} * kPushValues);
  arrays.push_on_solids_cpu = taker.TakeCpuBuffer<ViscousPushOnSolid>(settings.max_solids);
  arrays.push_numbers_cpu = taker.TakeCpuBuffer<double>(std::uint64_t{settings.max_solids} * kPushValues);
  arrays.blocking_face_marks_cpu = taker.TakeCpuBuffer<std::uint8_t>(settings.max_material_faces);
  if (is_gpu_run) {
    arrays.first_point_of_cell = taker.TakeBuffer<std::uint32_t>(cells + 1);
    arrays.first_coefficient_of_cell = taker.TakeBuffer<std::uint32_t>(cells + 1);
    arrays.input_solids = taker.TakeBuffer<contact::Solid>(settings.max_solids);
    arrays.input_solid_slip_length = taker.TakeBuffer<double>(settings.max_solids);
    arrays.input_ingredient_viscosity = taker.TakeBuffer<double>(settings.max_ingredients);
    arrays.input_material_faces = taker.TakeBuffer<ViscousMaterialFace>(settings.max_material_faces);
    arrays.input_free_solids = taker.TakeBuffer<FreeSolidForViscousSolve>(settings.max_free_solids);
    arrays.failure_scratch =
        taker.TakeBuffer<FaceCoefficient>(std::uint64_t{grid::kMaxCellFacePieces} + settings.max_material_faces);
    arrays.status_record = taker.TakeBuffer<ViscosityStatusRecord>(1);
    arrays.solve_control = taker.TakeBuffer<InnerSolveControl>(1);
  }
  arrays.sum_buffers = taker.TakeSumBuffers(block_count);
  arrays.order_buffers = taker.TakeOrderBuffers(coefficients > faces ? coefficients : faces);
  if (taker.failure().has_value()) {
    return std::unexpected(*taker.failure());
  }

  // Step 2: the status record starts with no failure offered. The pieces come zeroed, and a key of 0 would read as a
  // failure, so the record is written with kNoFailureKey.
  if (is_gpu_run) {
    const ViscosityStatusRecord no_failure = {};
    const std::expected<void, BufferError> written = WriteBuffer<ViscosityStatusRecord>(
        std::span<const ViscosityStatusRecord>(&no_failure, 1),
        arrays.status_record
    );
    if (!written.has_value()) {
      return std::unexpected(ToViscosityFailure(written.error(), sizeof(ViscosityStatusRecord)));
    }
    // The control record starts as the defaults say, key included.
    const InnerSolveControl start_control = {};
    const std::expected<void, BufferError> control_written =
        WriteBuffer<InnerSolveControl>(std::span<const InnerSolveControl>(&start_control, 1), arrays.solve_control);
    if (!control_written.has_value()) {
      return std::unexpected(ToViscosityFailure(control_written.error(), sizeof(InnerSolveControl)));
    }
  }

  // Step 3: every array of the estimate was built, and each block handed out what the estimate says for its `where`.
  // The two sums are added when one block serves both, as in a CPU run.
  const MemoryCounts no_counts = {};
  const std::uint64_t run_on_estimate_bytes = ComputeRunMemoryBytes(estimate, no_counts, MemoryWhere::kRunOn);
  const std::uint64_t cpu_estimate_bytes = ComputeRunMemoryBytes(estimate, no_counts, MemoryWhere::kCpu);
  bool bytes_match = false;
  if (one_block_for_both) {
    bytes_match = run_on_estimate_bytes <= std::numeric_limits<std::uint64_t>::max() - cpu_estimate_bytes
        && ComputeBytesHandedOut(run_memory, run_on_bytes_before) == run_on_estimate_bytes + cpu_estimate_bytes;
  } else {
    bytes_match = ComputeBytesHandedOut(run_memory, run_on_bytes_before) == run_on_estimate_bytes
        && ComputeBytesHandedOut(cpu_run_memory, cpu_bytes_before) == cpu_estimate_bytes;
  }
  if (!bytes_match) {
    return std::unexpected(ViscosityFailure{.error = ViscosityError::kInternalFault});
  }
  return buffers;
}

}  // namespace fluidity::viscosity
