#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>

#include "fluidity/base/buffer.h"
#include "fluidity/base/ordered_sums.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/viscosity/failure_mapping.h"
#include "fluidity/viscosity/viscosity_buffers.h"
#include "fluidity/viscosity/viscosity_error.h"
#include "fluidity/viscosity/viscosity_pass_steps.h"
#include "fluidity/viscosity/viscosity_passes.h"

#if defined(FLUIDITY_HAS_GPU)
#include "fluidity/base/run_on_call.h"
#include "fluidity/viscosity/rate_points_gpu.h"
#include "fluidity/viscosity/viscosity_passes_gpu.h"
#include "fluidity/viscosity/viscosity_status_record.h"
#endif

namespace fluidity::viscosity {
namespace {

// A failure of kind `error` with nothing to point at.
ViscosityFailure BuildFailure(ViscosityError error) {
  return {.error = error};
}

// Whether `values` is bound to the grid version and block count that the rate points were built for. The rate points
// bind the buffers' cell_viscosity array to their grid, so that array says which grid it is.
bool IsBoundToRatePoints(const grid::FaceValues<double>& values, const ViscosityArrays& arrays) {
  return values.grid_version().value == arrays.cell_viscosity.grid_version().value
      && values.block_count() == arrays.cell_viscosity.block_count();
}

// The first problem with where the arrays live, the mark of the rate points or the grid the arrays are bound to, in
// that order, else kNone. Every array lives on the processor of the buffers, the CPU or the GPU; a build without GPU
// code holds no GPU array. `face_arrays` are the face arrays that the pass reads or writes beside the buffers' own.
ViscosityFailure CheckBuffersAndFaceArrays(
    const ViscosityBuffers& buffers,
    std::span<const grid::FaceValues<double>* const> face_arrays
) {
  bool is_every_array_on_one_processor = true;
  for (const grid::FaceValues<double>* face_array : face_arrays) {
    is_every_array_on_one_processor = is_every_array_on_one_processor && face_array->run_on() == buffers.run_on();
  }
#if !defined(FLUIDITY_HAS_GPU)
  is_every_array_on_one_processor = is_every_array_on_one_processor && buffers.run_on() == RunOn::kCpu;
#endif
  if (!is_every_array_on_one_processor) {
    return BuildFailure(ViscosityError::kRunOnCallFailed);
  }
  if (buffers.rate_point_step_try() == 0) {
    return BuildFailure(ViscosityError::kWrongStageOrder);
  }
  for (const grid::FaceValues<double>* face_array : face_arrays) {
    if (!IsBoundToRatePoints(*face_array, buffers.arrays())) {
      return BuildFailure(ViscosityError::kWrongGridVersion);
    }
  }
  return {};
}

// The call of the passes over the arrays of `buffers` and the caller's `velocity` and `momentum` (null for the power
// lost, which writes none).
ViscosityPassCall BuildPassCall(ViscosityBuffers& buffers, const double* velocity, double* momentum) {
  ViscosityArrays& arrays = buffers.arrays();
  const std::uint32_t block_count = arrays.cell_viscosity.block_count();
  ViscosityPassCall call;
  call.points = arrays.points.data();
  call.coefficients = arrays.coefficients.data();
  call.point_uses = arrays.point_uses.data();
  call.first_use_of_face = arrays.first_use_of_face.data();
  call.first_point_of_block = arrays.first_point_of_block.data();
  call.face_inertia = arrays.face_inertia.data();
  call.velocity = velocity;
  call.point_rate = arrays.point_rate.data();
  call.momentum = momentum;
  call.block_power = arrays.power_partials.data();
  call.step_duration = buffers.rate_point_step_duration();
  call.point_count = static_cast<std::uint32_t>(buffers.rate_point_count());
  call.face_place_count = block_count * static_cast<std::uint32_t>(grid::kFacePlacesPerBlock);
  call.block_count = block_count;
  return call;
}

// The point pass on the CPU (step 2 of ComputeScaledPointRates): writes the scaled rate of every written rate point
// into point_rate, in point order, and stops at the first one that is not finite.
ViscosityFailure ApplyPointRatesOnCpu(const ViscosityPassCall& call) {
  for (std::uint32_t point_index = 0; point_index < call.point_count; ++point_index) {
    if (!ApplyPointRateAt(call, point_index)) {
      return BuildPointNotFiniteFailure(call, point_index, call.point_rate[point_index]);
    }
  }
  return {};
}

// The face pass on the CPU (step 3 of ComputeMomentumFromVelocity): writes the momentum of every face place of the
// bound grid, in ascending face place, from the point rates that the point pass wrote, and stops at the first that is
// not finite.
ViscosityFailure ApplyFaceMomentumOnCpu(const ViscosityPassCall& call) {
  for (std::uint32_t face_place = 0; face_place < call.face_place_count; ++face_place) {
    if (!ApplyFaceMomentumAt(call, face_place)) {
      return BuildFaceNotFiniteFailure(face_place, call.momentum[face_place]);
    }
  }
  return {};
}

#if defined(FLUIDITY_HAS_GPU)

// For this file only: the failure of a GPU call that did not end as kDone. A launch asks for no memory, so no bytes are
// asked.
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

// For this file only: reads the status record and gives the failure the launches found, or an empty failure when no
// item offered a key. The smallest key is the CPU's first failure, since the key orders by pass, then place: a rate
// comes before a momentum. The key kInternalFaultFailureKey is the fault; a key that no item holds leaves the fault the
// record's writer found.
ViscosityFailure FindFailureOfLaunches(const ViscosityPassCall& call, ViscosityArrays& arrays) {
  const std::expected<ViscosityStatusRecord, ViscosityFailure> found = ReadStatusRecord(arrays);
  if (!found.has_value()) {
    return found.error();
  }
  const std::uint64_t failure_key = found->failure_key;
  if (failure_key == kNoFailureKey) {
    return {};
  }
  if (failure_key == kInternalFaultFailureKey) {
    return BuildFailure(ViscosityError::kInternalFault);
  }
  const RunOnCallStatus written = WritePassFailureOnGpu(call, failure_key, arrays.status_record.data());
  if (written != RunOnCallStatus::kDone) {
    return ToGpuFailure(written);
  }
  const std::expected<ViscosityStatusRecord, ViscosityFailure> again = ReadStatusRecord(arrays);
  if (!again.has_value()) {
    return again.error();
  }
  return again->failure;
}

// For this file only: the point pass, and the face pass when `is_face_pass_wanted`, on the GPU, then the failure the
// launches found. The status record is reset first; both passes run before the one read of the record, because the
// smallest key is a rate when a rate failed, as on the CPU, where the face pass does not run after a failed rate.
ViscosityFailure ApplyPassesOnGpu(ViscosityBuffers& buffers, const ViscosityPassCall& call, bool is_face_pass_wanted) {
  ViscosityArrays& arrays = buffers.arrays();
  ViscosityStatusRecord* record = arrays.status_record.data();
  if (const RunOnCallStatus reset = ResetRatePointStatusOnGpu(record); reset != RunOnCallStatus::kDone) {
    return ToGpuFailure(reset);
  }
  if (const RunOnCallStatus launched = ApplyPointRatesOnGpu(call, record); launched != RunOnCallStatus::kDone) {
    return ToGpuFailure(launched);
  }
  if (is_face_pass_wanted) {
    if (const RunOnCallStatus launched = ApplyFaceMomentumOnGpu(call, record); launched != RunOnCallStatus::kDone) {
      return ToGpuFailure(launched);
    }
  }
  return FindFailureOfLaunches(call, arrays);
}

#endif  // defined(FLUIDITY_HAS_GPU)

// The passes on the processor of the buffers: the point pass, and the face pass when `is_face_pass_wanted`. Gives the
// failure of the first item that is not finite, else kNone.
// The GPU branch resets the buffers' status record, so the buffers are not const.
ViscosityFailure
// NOLINTNEXTLINE(misc-const-correctness)
ApplyPasses([[maybe_unused]] ViscosityBuffers& buffers, const ViscosityPassCall& call, bool is_face_pass_wanted) {
#if defined(FLUIDITY_HAS_GPU)
  if (buffers.run_on() == RunOn::kGpu) {
    return ApplyPassesOnGpu(buffers, call, is_face_pass_wanted);
  }
#endif
  ViscosityFailure problem = ApplyPointRatesOnCpu(call);
  if (problem.error != ViscosityError::kNone || !is_face_pass_wanted) {
    return problem;
  }
  return ApplyFaceMomentumOnCpu(call);
}

// Writes the power partial of every cell block (step 2 of ComputePowerLostToViscosity) on the processor of the
// buffers. The CPU writes them in block order; on the GPU one thread writes each. Gives the failure of a launch, else
// kNone.
ViscosityFailure ApplyPowerPartials([[maybe_unused]] RunOn run_on, const ViscosityPassCall& call) {
#if defined(FLUIDITY_HAS_GPU)
  if (run_on == RunOn::kGpu) {
    const RunOnCallStatus launched = ApplyPowerPartialsOnGpu(call);
    return launched == RunOnCallStatus::kDone ? ViscosityFailure{} : ToGpuFailure(launched);
  }
#endif
  for (std::uint32_t block = 0; block < call.block_count; ++block) {
    ApplyPowerPartialAt(call, block);
  }
  return {};
}

}  // namespace

std::expected<void, ViscosityFailure> ComputeScaledPointRates(
    ViscosityBuffers& buffers,
    const grid::FaceValues<double>& velocity,
    const Buffer<double>* material_face_velocity,
    const Buffer<double>* free_solid_motion
) {
  // Step 1: the checks, in the order of Fails. The rate points hold no material face and no free solid yet.
  if (material_face_velocity != nullptr || free_solid_motion != nullptr) {
    return std::unexpected(BuildFailure(ViscosityError::kBadInput));
  }
  const std::array<const grid::FaceValues<double>*, 1> face_arrays = {&velocity};
  ViscosityFailure problem = CheckBuffersAndFaceArrays(buffers, face_arrays);
  if (problem.error != ViscosityError::kNone) {
    return std::unexpected(problem);
  }

  // Step 2: the point pass.
  const ViscosityPassCall call = BuildPassCall(buffers, velocity.data(), nullptr);
  problem = ApplyPasses(buffers, call, false);
  if (problem.error != ViscosityError::kNone) {
    return std::unexpected(problem);
  }
  return {};
}

// clang-tidy: the two momentum outputs are written by a later form of the pass; until then they are only null-checked.
// NOLINTBEGIN(misc-const-correctness)
std::expected<void, ViscosityFailure> ComputeMomentumFromVelocity(
    ViscosityBuffers& buffers,
    const grid::FaceValues<double>& velocity,
    const Buffer<double>* material_face_velocity,
    const Buffer<double>* free_solid_motion,
    grid::FaceValues<double>& momentum,
    Buffer<double>* material_face_momentum,
    Buffer<double>* free_solid_momentum
) {
  // NOLINTEND(misc-const-correctness)
  // Step 1: the checks, in the order of Fails. The output is one array of its own: the face pass reads the velocity
  // and the face inertia after the point pass, so neither may be overwritten.
  const bool is_material_or_solid_given = material_face_velocity != nullptr || free_solid_motion != nullptr
      || material_face_momentum != nullptr || free_solid_momentum != nullptr;
  // Two unbound arrays both hold null: that is a grid version problem, found by the checks below, not an alias.
  const bool is_momentum_aliased = momentum.data() != nullptr
      && (momentum.data() == velocity.data() || momentum.data() == buffers.arrays().face_inertia.data());
  if (is_material_or_solid_given || is_momentum_aliased) {
    return std::unexpected(BuildFailure(ViscosityError::kBadInput));
  }
  const std::array<const grid::FaceValues<double>*, 3> face_arrays = {
      &velocity,
      &momentum,
      &buffers.arrays().face_inertia,
  };
  ViscosityFailure problem = CheckBuffersAndFaceArrays(buffers, face_arrays);
  if (problem.error != ViscosityError::kNone) {
    return std::unexpected(problem);
  }

  // Steps 2 and 3: the point pass, then the face pass.
  const ViscosityPassCall call = BuildPassCall(buffers, velocity.data(), momentum.data());
  problem = ApplyPasses(buffers, call, true);
  if (problem.error != ViscosityError::kNone) {
    return std::unexpected(problem);
  }
  return {};
}

std::expected<double, ViscosityFailure> ComputePowerLostToViscosity(
    ViscosityBuffers& buffers,
    const grid::FaceValues<double>& velocity,
    std::span<const double> material_face_velocity,
    std::span<const double> free_solid_motion
) {
  // Step 1: the checks, in the order of Fails.
  if (!material_face_velocity.empty() || !free_solid_motion.empty()) {
    return std::unexpected(BuildFailure(ViscosityError::kBadInput));
  }
  const std::array<const grid::FaceValues<double>*, 1> face_arrays = {&velocity};
  ViscosityFailure problem = CheckBuffersAndFaceArrays(buffers, face_arrays);
  if (problem.error != ViscosityError::kNone) {
    return std::unexpected(problem);
  }
  ViscosityArrays& arrays = buffers.arrays();
  if (!arrays.sum_buffers.has_value()) {
    return std::unexpected(BuildFailure(ViscosityError::kInternalFault));
  }

  // Step 2: the partial of every cell block, into power_partials.
  const ViscosityPassCall call = BuildPassCall(buffers, velocity.data(), nullptr);
  problem = ApplyPowerPartials(buffers.run_on(), call);
  if (problem.error != ViscosityError::kNone) {
    return std::unexpected(problem);
  }

  // Step 3: the partials added in the fixed tree, in block order, on the processor of the buffers. Powers are not
  // negative, so a partial that is not finite makes the total not finite.
  const std::expected<double, BufferError> total_power =
      ComputeTreeSum(arrays.power_partials, call.block_count, *arrays.sum_buffers);
  if (!total_power.has_value()) {
    return std::unexpected(ToViscosityFailure(total_power.error(), 0));
  }
  if (!math::IsFinite(*total_power)) {
    return std::unexpected(ViscosityFailure{.error = ViscosityError::kNotFinite, .magnitude = *total_power});
  }
  return *total_power;
}

}  // namespace fluidity::viscosity
