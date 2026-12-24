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
#include "fluidity/viscosity/viscosity_pass_call.h"
#include "fluidity/viscosity/viscosity_pass_steps.h"
#include "fluidity/viscosity/viscosity_passes.h"

#if defined(FLUIDITY_HAS_GPU)
#include "fluidity/base/run_on_call.h"
#include "fluidity/viscosity/rate_points_gpu.h"
#include "fluidity/viscosity/viscosity_passes_gpu.h"
#include "fluidity/viscosity/viscosity_status_record.h"
#include "fluidity/viscosity/viscous_solid_types.h"
#endif

namespace fluidity::viscosity {

// viscosity_pass_steps.h reads six coefficients R and six motion values at these numbers, as it cannot include the
// buffers' header.
static_assert(kSolidPointValues == 6, "the pass steps read six coefficients R for each point");
static_assert(kFreeSolidMotionValues == 6, "the pass steps read six motion values for each free solid");
static_assert(kFreeSolidBlockLength == 36, "the pass steps read a 6 x 6 mass block for each free solid");

// Gathers the plain pointers of the passes' call (declared in viscosity/viscosity_pass_call.h).
ViscosityPassCall
BuildPassCall(ViscosityBuffers& buffers, const double* velocity, double* momentum, const RecordValues& records) {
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
  call.material_face_velocity = records.material_face_velocity;
  call.free_solid_motion = records.free_solid_motion;
  call.solid_index_of_point = arrays.solid_index_of_point.data();
  call.solid_point_coefficients = arrays.solid_point_coefficients.data();
  call.free_solid_blocks = arrays.free_solid_blocks.data();
  call.free_solid_entries = arrays.free_solid_entries.data();
  call.free_solid_count = static_cast<std::uint32_t>(buffers.free_solid_count());
  call.material_face_words = arrays.material_face_words.data();
  call.material_face_count = static_cast<std::uint32_t>(buffers.material_face_count());
  call.material_face_momentum = records.material_face_momentum;
  call.free_solid_momentum = records.free_solid_momentum;
  call.solid_partials = arrays.solid_push_partials.data();
  call.solid_stride = buffers.settings().max_solids;
  call.point_rate = arrays.point_rate.data();
  call.momentum = momentum;
  call.block_power = arrays.power_partials.data();
  call.step_duration = buffers.rate_point_step_duration();
  call.point_count = static_cast<std::uint32_t>(buffers.rate_point_count());
  call.face_place_count = block_count * static_cast<std::uint32_t>(grid::kFacePlacesPerBlock);
  call.block_count = block_count;
  return call;
}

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

// Whether an array of the caller is as the rate points need it: null when they hold `count` of none, else `count`
// values of the array's own. `values_per_entry` is 1 for a material face and 6 for a free solid.
bool IsRecordArrayRight(const Buffer<double>* array, std::int32_t count, std::size_t values_per_entry) {
  if (count == 0) {
    return array == nullptr;
  }
  return array != nullptr && array->size() == static_cast<std::size_t>(count) * values_per_entry;
}

// The failure kBadInput when the material face velocity or the free solid motion is not what the rate points of
// `buffers` hold (IsRecordArrayRight), else none.
ViscosityFailure CheckRecordArrays(
    const ViscosityBuffers& buffers,
    const Buffer<double>* material_face_array,
    const Buffer<double>* free_solid_array
) {
  const bool is_material_right = IsRecordArrayRight(material_face_array, buffers.material_face_count(), 1);
  const bool is_free_right = IsRecordArrayRight(free_solid_array, buffers.free_solid_count(), 6);
  return (is_material_right && is_free_right) ? ViscosityFailure{} : BuildFailure(ViscosityError::kBadInput);
}

// The values the power lost reads for the material faces or the free solids: the caller's `given` when it is not
// empty, else the buffers' `before_pressure` values when the rate points hold records of that kind (`has_records`),
// else null.
const double*
ChooseRecordValues(std::span<const double> given, const Buffer<double>& before_pressure, bool has_records) {
  if (!given.empty()) {
    return given.data();
  }
  return has_records ? before_pressure.data() : nullptr;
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
ViscosityFailure ApplyPassesOnGpu(
    ViscosityBuffers& buffers,
    const ViscosityPassCall& call,
    bool is_face_pass_wanted,
    bool are_records_wanted
) {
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
  if (are_records_wanted) {
    if (const RunOnCallStatus launched = ApplySolidPartialsOnGpu(call); launched != RunOnCallStatus::kDone) {
      return ToGpuFailure(launched);
    }
    if (const RunOnCallStatus launched = ApplyRecordMomentumOnGpu(call, record); launched != RunOnCallStatus::kDone) {
      return ToGpuFailure(launched);
    }
  }
  return FindFailureOfLaunches(call, arrays);
}

#endif  // defined(FLUIDITY_HAS_GPU)

// The passes on the processor of the buffers: the point pass, and the face pass when `is_face_pass_wanted`; on the GPU
// also the momentum of the near faces and the free solids when `are_records_wanted` (the CPU runs those after this
// call, in ComputeMomentumFromVelocityOnValues). Gives the failure of the first item that is not finite, else kNone.
// The GPU branch resets the buffers' status record, so the buffers are not const.
ViscosityFailure ApplyPasses(
    // NOLINTNEXTLINE(misc-const-correctness)
    [[maybe_unused]] ViscosityBuffers& buffers,
    const ViscosityPassCall& call,
    bool is_face_pass_wanted,
    [[maybe_unused]] bool are_records_wanted
) {
#if defined(FLUIDITY_HAS_GPU)
  if (buffers.run_on() == RunOn::kGpu) {
    return ApplyPassesOnGpu(buffers, call, is_face_pass_wanted, are_records_wanted);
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
  // Step 1: the checks, in the order of Fails.
  if (CheckRecordArrays(buffers, material_face_velocity, free_solid_motion).error != ViscosityError::kNone) {
    return std::unexpected(BuildFailure(ViscosityError::kBadInput));
  }
  const std::array<const grid::FaceValues<double>*, 1> face_arrays = {&velocity};
  ViscosityFailure problem = CheckBuffersAndFaceArrays(buffers, face_arrays);
  if (problem.error != ViscosityError::kNone) {
    return std::unexpected(problem);
  }

  // Step 2: the point pass.
  const RecordValues records = {
      .material_face_velocity = material_face_velocity == nullptr ? nullptr : material_face_velocity->data(),
      .free_solid_motion = free_solid_motion == nullptr ? nullptr : free_solid_motion->data(),
  };
  const ViscosityPassCall call = BuildPassCall(buffers, velocity.data(), nullptr, records);
  problem = ApplyPasses(buffers, call, false, false);
  if (problem.error != ViscosityError::kNone) {
    return std::unexpected(problem);
  }
  return {};
}

namespace {

// The face pass of the material faces (step 3 of ComputeMomentumFromVelocity): ApplyMaterialFaceMomentumAt for each
// near face in index order, into call.material_face_momentum. Gives the failure of the first momentum that is not
// finite (the smallest ComputeMaterialFaceMomentumFailureKey: the lowest face index), else none.
ViscosityFailure ApplyMaterialFaceMomentum(const ViscosityPassCall& call) {
  for (std::uint32_t face = 0; face < call.material_face_count; ++face) {
    if (!ApplyMaterialFaceMomentumAt(call, face)) {
      ViscosityFailure failure = BuildFailure(ViscosityError::kNotFinite);
      failure.face_piece_index = {.value = FindFacePlaceOfMaterialFace(call.material_face_words[face].first_word)};
      failure.magnitude = call.material_face_momentum[face];
      return failure;
    }
  }
  return {};
}

// The face pass of the free solids: ComputeFreeSolidMomentum for each matrix row of each free solid, the free solids in
// order and the matrix rows ascending (so the first momentum that is not finite is the one of the smallest
// ComputeFreeSolidMomentumFailureKey). Gives that failure, its magnitude the momentum (a free solid has no place to
// name), else none.
ViscosityFailure
ApplyFreeSolidMomentum(const ViscosityBuffers& buffers, const ViscosityPassCall& call, double* free_solid_momentum) {
  for (std::int32_t free_solid = 0; free_solid < buffers.free_solid_count(); ++free_solid) {
    for (int matrix_row = 0; matrix_row < 6; ++matrix_row) {
      const double value = ComputeFreeSolidMomentum(call, static_cast<std::uint32_t>(free_solid), matrix_row);
      free_solid_momentum[(static_cast<std::size_t>(free_solid) * 6) + static_cast<std::size_t>(matrix_row)] = value;
      if (!math::IsFinite(value)) {
        ViscosityFailure failure = BuildFailure(ViscosityError::kNotFinite);
        failure.magnitude = value;
        return failure;
      }
    }
  }
  return {};
}

// The values of a Buffer as a span, empty for a null Buffer.
std::span<const double> ToConstValues(const Buffer<double>* array) {
  return array == nullptr ? std::span<const double>() : std::span<const double>(array->data(), array->size());
}
std::span<double> ToValues(Buffer<double>* array) {
  return array == nullptr ? std::span<double>() : std::span<double>(array->data(), array->size());
}

// Whether `value_count` values are as the rate points need them: none when they hold `count` of none, else exactly
// `count` x `values_per_entry`.
bool IsRecordSpanRight(std::size_t value_count, std::int32_t count, std::size_t values_per_entry) {
  return value_count == static_cast<std::size_t>(count) * values_per_entry;
}

}  // namespace

std::expected<void, ViscosityFailure> ComputeMomentumFromVelocityOnValues(
    ViscosityBuffers& buffers,
    const grid::FaceValues<double>& velocity,
    std::span<const double> material_face_velocity,
    std::span<const double> free_solid_motion,
    grid::FaceValues<double>& momentum,
    std::span<double> material_face_momentum,
    std::span<double> free_solid_momentum
) {
  // Step 1: the checks, in the order of Fails. The output is one array of its own: the face pass reads the velocity
  // and the face inertia after the point pass, so neither may be overwritten.
  const std::int32_t material_count = buffers.material_face_count();
  const std::int32_t free_count = buffers.free_solid_count();
  const bool is_record_input_wrong = !IsRecordSpanRight(material_face_velocity.size(), material_count, 1)
      || !IsRecordSpanRight(free_solid_motion.size(), free_count, 6);
  const bool is_record_output_wrong = !IsRecordSpanRight(material_face_momentum.size(), material_count, 1)
      || !IsRecordSpanRight(free_solid_momentum.size(), free_count, 6);
  // A material or solid output that shares memory with its input would be read after it was written.
  const bool is_record_output_aliased =
      (!material_face_momentum.empty() && material_face_momentum.data() == material_face_velocity.data())
      || (!free_solid_momentum.empty() && free_solid_momentum.data() == free_solid_motion.data());
  // Two unbound arrays both hold null: that is a grid version problem, found by the checks below, not an alias.
  const bool is_momentum_aliased = momentum.data() != nullptr
      && (momentum.data() == velocity.data() || momentum.data() == buffers.arrays().face_inertia.data());
  if (is_record_input_wrong || is_record_output_wrong || is_record_output_aliased || is_momentum_aliased) {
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

  // Steps 2 and 3: the point pass, then the face pass, then the material faces and the free solids.
  const RecordValues records = {
      .material_face_velocity = material_face_velocity.empty() ? nullptr : material_face_velocity.data(),
      .free_solid_motion = free_solid_motion.empty() ? nullptr : free_solid_motion.data(),
      .material_face_momentum = material_face_momentum.empty() ? nullptr : material_face_momentum.data(),
      .free_solid_momentum = free_solid_momentum.empty() ? nullptr : free_solid_momentum.data(),
  };
  const ViscosityPassCall call = BuildPassCall(buffers, velocity.data(), momentum.data(), records);
  const bool has_records = !material_face_momentum.empty() || !free_solid_momentum.empty();
  problem = ApplyPasses(buffers, call, true, has_records);
  if (problem.error != ViscosityError::kNone) {
    return std::unexpected(problem);
  }
  if (buffers.run_on() == RunOn::kGpu) {
    return {};
  }
  if (!material_face_momentum.empty()) {
    problem = ApplyMaterialFaceMomentum(call);
    if (problem.error != ViscosityError::kNone) {
      return std::unexpected(problem);
    }
  }
  if (!free_solid_momentum.empty()) {
    problem = ApplyFreeSolidMomentum(buffers, call, free_solid_momentum.data());
    if (problem.error != ViscosityError::kNone) {
      return std::unexpected(problem);
    }
  }
  return {};
}

std::expected<void, ViscosityFailure> ComputeMomentumFromVelocity(
    ViscosityBuffers& buffers,
    const grid::FaceValues<double>& velocity,
    const Buffer<double>* material_face_velocity,
    const Buffer<double>* free_solid_motion,
    grid::FaceValues<double>& momentum,
    Buffer<double>* material_face_momentum,
    Buffer<double>* free_solid_momentum
) {
  // A null Buffer is right only where the rate points hold none: the spans below cannot tell a null Buffer from an
  // empty one.
  const bool is_record_input_wrong =
      CheckRecordArrays(buffers, material_face_velocity, free_solid_motion).error != ViscosityError::kNone;
  const bool is_record_output_wrong =
      CheckRecordArrays(buffers, material_face_momentum, free_solid_momentum).error != ViscosityError::kNone;
  if (is_record_input_wrong || is_record_output_wrong) {
    return std::unexpected(BuildFailure(ViscosityError::kBadInput));
  }
  return ComputeMomentumFromVelocityOnValues(
      buffers,
      velocity,
      ToConstValues(material_face_velocity),
      ToConstValues(free_solid_motion),
      momentum,
      ToValues(material_face_momentum),
      ToValues(free_solid_momentum)
  );
}

std::expected<double, ViscosityFailure> ComputePowerLostToViscosity(
    ViscosityBuffers& buffers,
    const grid::FaceValues<double>& velocity,
    std::span<const double> material_face_velocity,
    std::span<const double> free_solid_motion
) {
  // Step 1: the checks, in the order of Fails. An empty span is right: the values before pressure that the rate points
  // hold stand for it.
  const bool is_material_right = material_face_velocity.empty()
      || material_face_velocity.size() == static_cast<std::size_t>(buffers.material_face_count());
  const bool is_free_right =
      free_solid_motion.empty() || free_solid_motion.size() == 6 * static_cast<std::size_t>(buffers.free_solid_count());
  if (!is_material_right || !is_free_right) {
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

  // Step 2: the partial of every cell block, into power_partials. An empty span with records in the rate points reads
  // the buffers' values before pressure.
  const RecordValues records = {
      .material_face_velocity = ChooseRecordValues(
          material_face_velocity,
          arrays.material_face_velocity_before_pressure,
          buffers.material_face_count() > 0
      ),
      .free_solid_motion = ChooseRecordValues(
          free_solid_motion,
          arrays.free_solid_motion_before_pressure,
          buffers.free_solid_count() > 0
      ),
  };
  const ViscosityPassCall call = BuildPassCall(buffers, velocity.data(), nullptr, records);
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
