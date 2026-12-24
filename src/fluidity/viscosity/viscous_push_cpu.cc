#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <utility>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/viscosity/viscosity_buffers.h"
#include "fluidity/viscosity/viscosity_error.h"
#include "fluidity/viscosity/viscosity_pass_steps.h"
#include "fluidity/viscosity/viscosity_status_record.h"
#include "fluidity/viscosity/viscous_push.h"
#include "fluidity/viscosity/viscous_push_steps.h"
#include "fluidity/viscosity/viscous_solid_types.h"

#if defined(FLUIDITY_HAS_GPU)

#include "fluidity/base/run_on_call.h"
#include "fluidity/viscosity/failure_mapping.h"
#include "fluidity/viscosity/rate_points_gpu.h"
#include "fluidity/viscosity/viscous_push_gpu.h"
#endif

namespace fluidity::viscosity {

static_assert(kPushValues == kPushValuesOfSolid, "the buffers' push arrays hold the numbers the steps write");
static_assert(sizeof(ViscousPushOnSolid) == kPushValuesOfSolid * sizeof(double), "one push entry is six doubles");

namespace {

ViscosityFailure BuildFailure(ViscosityError error) {
  return {.error = error};
}

// Whether `value_count` values are as the rate points need them: `count` entries of `values_per_entry` each.
bool IsRecordSpanRight(std::size_t value_count, std::int32_t count, std::size_t values_per_entry) {
  return value_count == static_cast<std::size_t>(count) * values_per_entry;
}

// The values of a Buffer as a span, empty for a null Buffer.
std::span<const double> ToConstValues(const Buffer<double>* array) {
  return array == nullptr ? std::span<const double>() : std::span<const double>(array->data(), array->size());
}

// The call of the steps over the arrays of `buffers`, the caller's `velocity` and the records' values. The point rate
// and momentum arrays are not read or written by the push.
ViscosityPassCall BuildPushCall(
    const ViscosityBuffers& buffers,
    const double* velocity,
    std::span<const double> material_face_velocity,
    std::span<const double> free_solid_motion
) {
  const ViscosityArrays& arrays = buffers.arrays();
  ViscosityPassCall call;
  call.points = arrays.points.data();
  call.coefficients = arrays.coefficients.data();
  call.first_point_of_block = arrays.first_point_of_block.data();
  call.velocity = velocity;
  call.material_face_velocity = material_face_velocity.empty() ? nullptr : material_face_velocity.data();
  call.free_solid_motion = free_solid_motion.empty() ? nullptr : free_solid_motion.data();
  call.solid_index_of_point = arrays.solid_index_of_point.data();
  call.solid_point_coefficients = arrays.solid_point_coefficients.data();
  call.free_solid_entries = arrays.free_solid_entries.data();
  call.free_solid_count = static_cast<std::uint32_t>(buffers.free_solid_count());
  call.step_duration = buffers.rate_point_step_duration();
  call.point_count = static_cast<std::uint32_t>(buffers.rate_point_count());
  call.block_count = arrays.cell_viscosity.block_count();
  return call;
}

// Whether `velocity` is bound to the grid version and block count that the rate points were built for.
bool IsBoundToRatePoints(const grid::FaceValues<double>& velocity, const ViscosityArrays& arrays) {
  return velocity.grid_version().value == arrays.cell_viscosity.grid_version().value
      && velocity.block_count() == arrays.cell_viscosity.block_count();
}

// Whether some rate point stores a solid index at or above `solid_count`.
bool IsStoredSolidOutOfRange(const ViscosityBuffers& buffers, std::size_t solid_count) {
  const std::int32_t* solid_index_of_point = buffers.arrays().solid_index_of_point.data();
  for (std::int32_t point = 0; point < buffers.rate_point_count(); ++point) {
    const std::int32_t stored_solid = solid_index_of_point[point];
    if (stored_solid >= 0 && std::cmp_greater_equal(stored_solid, solid_count)) {
      return true;
    }
  }
  return false;
}

#if defined(FLUIDITY_HAS_GPU)

// For this file only: the failure of a GPU call that did not end as kDone. A launch asks for no memory.
ViscosityFailure ToGpuFailure(RunOnCallStatus status) {
  return ToViscosityFailure(ToBufferError(status), 0);
}

// For this file only: reads the status record of the buffers. The copy waits for the GPU, so it also reports an error
// of the launches before it.
std::expected<ViscosityStatusRecord, ViscosityFailure> ReadStatusRecord(const ViscosityArrays& arrays) {
  ViscosityStatusRecord on_cpu;
  const std::expected<void, BufferError> read =
      ReadBuffer<ViscosityStatusRecord>(arrays.status_record, std::span(&on_cpu, 1));
  if (!read.has_value()) {
    return std::unexpected(ToViscosityFailure(read.error(), sizeof(ViscosityStatusRecord)));
  }
  return on_cpu;
}

// For this file only: the push on the GPU. The status record is reset, one launch adds the partials of the blocks and
// one takes the tree sums, then the one read of the record gives the failure of the smallest key (the first rate that
// is not finite before any value, as on the CPU). On success the numbers are copied to `push_on_solids`, which is CPU
// memory: the one copy waits for the GPU. Gives the failure, else the push is written. `call` is built from the
// buffers' GPU arrays and `velocity` and the record spans are GPU memory.
std::expected<void, ViscosityFailure> ComputePushOnGpu(
    ViscosityBuffers& buffers,
    const ViscosityPassCall& call,
    std::span<ViscousPushOnSolid> push_on_solids
) {
  ViscosityArrays& arrays = buffers.arrays();
  ViscosityStatusRecord* record = arrays.status_record.data();
  double* partials = arrays.solid_push_partials.data();
  double* push_values = arrays.push_on_solids.data();
  const auto solid_count = static_cast<std::uint32_t>(push_on_solids.size());
  if (const RunOnCallStatus reset = ResetRatePointStatusOnGpu(record); reset != RunOnCallStatus::kDone) {
    return std::unexpected(ToGpuFailure(reset));
  }
  if (const RunOnCallStatus launched = ApplyPushBlocksOnGpu(call, partials, record);
      launched != RunOnCallStatus::kDone) {
    return std::unexpected(ToGpuFailure(launched));
  }
  if (const RunOnCallStatus launched = ApplyPushValuesOnGpu(call, partials, push_values, solid_count, record);
      launched != RunOnCallStatus::kDone) {
    return std::unexpected(ToGpuFailure(launched));
  }
  const std::expected<ViscosityStatusRecord, ViscosityFailure> found = ReadStatusRecord(arrays);
  if (!found.has_value()) {
    return std::unexpected(found.error());
  }
  if (found->failure_key == kInternalFaultFailureKey) {
    return std::unexpected(BuildFailure(ViscosityError::kInternalFault));
  }
  if (found->failure_key != kNoFailureKey) {
    const RunOnCallStatus written = WritePushFailureOnGpu(call, partials, found->failure_key, record);
    if (written != RunOnCallStatus::kDone) {
      return std::unexpected(ToGpuFailure(written));
    }
    const std::expected<ViscosityStatusRecord, ViscosityFailure> again = ReadStatusRecord(arrays);
    if (!again.has_value()) {
      return std::unexpected(again.error());
    }
    return std::unexpected(again->failure);
  }
  // Step 4: the numbers to the CPU numbers array of the buffers (taken at the build, so nothing is allocated here),
  // six for each solid, force then torque.
  const std::span<double> numbers(arrays.push_numbers_cpu.data(), std::size_t{solid_count} * kPushValuesOfSolid);
  if (!numbers.empty()) {
    const std::expected<void, BufferError> read = ReadBuffer<double>(arrays.push_on_solids, numbers);
    if (!read.has_value()) {
      return std::unexpected(ToViscosityFailure(read.error(), numbers.size() * sizeof(double)));
    }
  }
  for (std::uint32_t solid = 0; solid < solid_count; ++solid) {
    const double* values = numbers.data() + (std::size_t{solid} * kPushValuesOfSolid);
    push_on_solids[solid] = {
        .push = {.x = values[0], .y = values[1], .z = values[2]},
        .turning_push = {.x = values[3], .y = values[4], .z = values[5]},
    };
  }
  return {};
}

#endif  // defined(FLUIDITY_HAS_GPU)

}  // namespace

std::expected<void, ViscosityFailure> ComputeViscousPushOnSolidsOnValues(
    ViscosityBuffers& buffers,
    const grid::FaceValues<double>& velocity,
    std::span<const double> material_face_velocity,
    std::span<const double> free_solid_motion,
    std::span<ViscousPushOnSolid> push_on_solids
) {
  // Step 1: the checks, in the order of Fails.
  const bool is_record_wrong = !IsRecordSpanRight(material_face_velocity.size(), buffers.material_face_count(), 1)
      || !IsRecordSpanRight(free_solid_motion.size(), buffers.free_solid_count(), kFreeSolidMotionValues);
  const bool is_output_too_long = push_on_solids.size() > buffers.settings().max_solids;
  if (is_record_wrong || is_output_too_long) {
    return std::unexpected(BuildFailure(ViscosityError::kBadInput));
  }
#if defined(FLUIDITY_HAS_GPU)
  constexpr bool kIsGpuCompiledIn = true;
#else
  constexpr bool kIsGpuCompiledIn = false;
#endif
  const bool is_processor_available = buffers.run_on() == RunOn::kCpu || kIsGpuCompiledIn;
  if (buffers.run_on() != velocity.run_on() || !is_processor_available) {
    return std::unexpected(BuildFailure(ViscosityError::kRunOnCallFailed));
  }
  if (buffers.rate_point_step_try() == 0) {
    return std::unexpected(BuildFailure(ViscosityError::kWrongStageOrder));
  }
  ViscosityArrays& arrays = buffers.arrays();
  if (!IsBoundToRatePoints(velocity, arrays)) {
    return std::unexpected(BuildFailure(ViscosityError::kWrongGridVersion));
  }
  // The stored solids are host memory only on the CPU, so the host checks them against the span here. On the GPU the
  // rate point build has checked them against settings().max_solids, and the first launch makes the same check against
  // the span (ApplyPushBlockAt, kPassPushSolid) before it writes a number: the failure is the same kBadInput.
  if (buffers.run_on() == RunOn::kCpu && IsStoredSolidOutOfRange(buffers, push_on_solids.size())) {
    return std::unexpected(BuildFailure(ViscosityError::kBadInput));
  }

  // Step 2: the partials of each cell block, in block order, so the first rate that is not finite is the first in
  // point order. A block's partials start at +0.0 (ApplyPushBlockAt).
  ViscosityPassCall call = BuildPushCall(buffers, velocity.data(), material_face_velocity, free_solid_motion);
  const auto solid_stride = static_cast<std::uint32_t>(buffers.settings().max_solids);
  call.solid_stride = solid_stride;
  call.push_solid_count = static_cast<std::int32_t>(push_on_solids.size());
#if defined(FLUIDITY_HAS_GPU)
  if (buffers.run_on() == RunOn::kGpu) {
    return ComputePushOnGpu(buffers, call, push_on_solids);
  }
#endif
  const std::size_t block_length = std::size_t{solid_stride} * kPushValuesOfSolid;
  double* partials = arrays.solid_push_partials.data();
  for (std::uint32_t block = 0; block < call.block_count; ++block) {
    const std::uint64_t failure_key = ApplyPushBlockAt(call, block, partials + (std::size_t{block} * block_length));
    if (failure_key != kNoFailureKey) {
      return std::unexpected(FindPushFailureOfKey(call, partials, failure_key));
    }
  }

  // Step 3: each solid's six numbers, minus the tree sum of the partials in block order.
  for (std::uint32_t solid = 0; solid < push_on_solids.size(); ++solid) {
    double numbers[kPushValuesOfSolid]{};  // NOLINT(modernize-avoid-c-arrays): the steps take a pointer.
    for (std::uint32_t value = 0; value < kPushValuesOfSolid; ++value) {
      numbers[value] = ComputeSolidPushValue(partials, call.block_count, solid_stride, solid, value);
      if (!math::IsFinite(numbers[value])) {
        ViscosityFailure failure = BuildFailure(ViscosityError::kNotFinite);
        failure.magnitude = numbers[value];
        return std::unexpected(failure);
      }
    }
    push_on_solids[solid] = {
        .push = {.x = numbers[0], .y = numbers[1], .z = numbers[2]},
        .turning_push = {.x = numbers[3], .y = numbers[4], .z = numbers[5]},
    };
  }
  return {};
}

std::expected<void, ViscosityFailure> ComputeViscousPushOnSolids(
    ViscosityBuffers& buffers,
    const grid::FaceValues<double>& velocity,
    const Buffer<double>* material_face_velocity,
    const Buffer<double>* free_solid_motion,
    Buffer<ViscousPushOnSolid>& push_on_solids
) {
  // A null Buffer is right only where the rate points hold none: the spans cannot tell a null Buffer from an empty one.
  const bool is_material_wrong = (material_face_velocity == nullptr) != (buffers.material_face_count() == 0);
  const bool is_free_wrong = (free_solid_motion == nullptr) != (buffers.free_solid_count() == 0);
  if (is_material_wrong || is_free_wrong) {
    return std::unexpected(BuildFailure(ViscosityError::kBadInput));
  }
  return ComputeViscousPushOnSolidsOnValues(
      buffers,
      velocity,
      ToConstValues(material_face_velocity),
      ToConstValues(free_solid_motion),
      std::span<ViscousPushOnSolid>(push_on_solids.data(), push_on_solids.size())
  );
}

}  // namespace fluidity::viscosity
