// The GPU half of SolvePressure, private to pressure/: the functions declared in pressure/pressure_solve_gpu.h.
//
// Thin grid-stride loops over the per-item steps of pressure/pressure_solve_steps.h, which a CPU test replays over
// every thread of a launch in launch order and in reverse. Each thread reads and writes only what its item names: the
// entry of its equation, push group, solid, connection or cell block. The responses of the pushes to a cell are a
// gather over the cell's pushes in ascending push index, so no thread writes another's entry. Between threads there are
// integer atomics only: the minimum of the failure key in the progress record, and plain stores of the flag that a cell
// is above its limit, which every storing thread sets to the same 1. The default stream runs the launches in order, so
// every launch reads what the launches before it wrote. Launches go through base/gpu_launch.cuh; no launch waits, so
// the CPU half reads the progress record only when it needs to.
//
// The finished flag: every launch of the loop calls IsStopped first and returns at once when the solve has ended. A
// launch with write_key set does not: it recomputes the items of its stage from the state the ended solve left, which
// no launch of the loop changed, and writes the failure of the item that holds the key.
//
// Failures: every item loop that can fail calls ReportOffer with the item's outcome. With write_key = kNoFailureKey it
// offers the item's key with an integer minimum; with a key set it copies the failure of the item whose key it is.
//
// Rounding: every value is summed in the order of the steps, the CPU's code compiled for the GPU with --fmad=false (no
// fused multiply-add), as the CPU builds forbid contraction, so the values are the CPU's to the bit unless a value is
// NaN.
//
// Stack: the frame of each GPU function is in pressure/pressure_solve_gpu.h, measured by ptxas.
// Read: docs/method-paper/fluidity-method.typ <sec-pressure-solve>

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>

#include "fluidity/base/gpu_launch.cuh"
#include "fluidity/base/run_on_call.h"
#include "fluidity/base/tree_sum_layers.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/pressure/block_sums_steps.h"
#include "fluidity/pressure/coupled_solve_steps.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations_steps.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_solve_gpu.h"
#include "fluidity/pressure/pressure_solve_steps.h"
#include "fluidity/pressure/pressure_status_record.h"
#include "fluidity/pressure/solve_pieces_steps.h"

namespace fluidity::pressure {
namespace {

// Whether the solve has ended, so that a launch of the loop returns at once. A launch that writes a failure never
// stops.
__device__ bool IsStopped(const PressureSolveGpuCall& call) {
  return call.write_key == kNoFailureKey && call.progress->end != SolveEnd::kRunning;
}

// Reports the outcome of one item: nothing for a success; for a failure, offers its key with an integer atomic minimum
// (write_key is kNoFailureKey), or copies its failure when its key is the one to write and it is the writer of its key.
__device__ void ReportOffer(const PressureSolveGpuCall& call, const OfferedFailure& outcome) {
  if (outcome.failure_key == kNoFailureKey) {
    return;
  }
  if (call.write_key == kNoFailureKey) {
    atomicMin(ToAtomicUint64(&call.progress->failure_key), outcome.failure_key);
  } else if (outcome.failure_key == call.write_key && outcome.is_failure_writer) {
    call.progress->failure = outcome.failure;
  }
}

// Ends the solve with the failure of a scalar step. One thread of one launch calls it.
__device__ void EndWithFailure(const PressureSolveGpuCall& call, const ScalarStep& step) {
  call.progress->failure = PressureFailure{.error = step.error, .magnitude = step.magnitude};
  call.progress->failure_key = kNoFailureKey;
  call.progress->end = SolveEnd::kFailed;
}

// Starts `function` over `count` items; no launch for no item.
template <typename... Parameters>
RunOnCallStatus
LaunchOver(std::uint64_t count, void (*function)(Parameters...), std::type_identity_t<Parameters>... arguments) {
  if (count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunction(function, ComputeLaunchSize(count), arguments...);
}

// Starts `function` on one thread.
template <typename... Parameters>
RunOnCallStatus LaunchOne(void (*function)(Parameters...), std::type_identity_t<Parameters>... arguments) {
  return ApplyGpuFunction(function, kOneThread, arguments...);
}

__global__ void ResetProgress(ProgressRecord* progress, SolveScalars* scalars) {
  *progress = ProgressRecord{};
  *scalars = SolveScalars{};
}

__global__ void ResetRecord(ProgressRecord* progress) {
  *progress = ProgressRecord{};
}

__global__ void ClearRzBefore(const PressureSolveGpuCall call) {
  call.scalars->has_rz_before = 0;
}

__global__ void FillValues(const PressureSolveGpuCall call, double* values, std::uint32_t count, double fill) {
  if (IsStopped(call)) {
    return;
  }
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < count; item += stride.item_step) {
    values[item] = fill;
  }
}

__global__ void CopyValues(const PressureSolveGpuCall call, const double* from, std::uint32_t count, double* to) {
  if (IsStopped(call)) {
    return;
  }
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < count; item += stride.item_step) {
    to[item] = from[item];
  }
}

__global__ void WriteStartPressures(const PressureSolveGpuCall call) {
  if (IsStopped(call)) {
    return;
  }
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.arrays.equation_count; item += stride.item_step) {
    ApplyStartPressureAt(call.arrays, static_cast<std::uint32_t>(item), call.pressure);
  }
}

__global__ void CheckInputPressures(const PressureSolveGpuCall call, const double* values) {
  if (IsStopped(call)) {
    return;
  }
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.arrays.equation_count; item += stride.item_step) {
    ReportOffer(call, CheckInputPressureAt(call.arrays, values, static_cast<std::uint32_t>(item)));
  }
}

__global__ void WriteLocalProducts(const PressureSolveGpuCall call) {
  if (IsStopped(call)) {
    return;
  }
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.arrays.equation_count; item += stride.item_step) {
    ReportOffer(
        call,
        ApplyLocalProductAt(call.arrays, call.operator_input, static_cast<std::uint32_t>(item), call.product)
    );
  }
}

__global__ void WriteMaterialFaceTerms(const PressureSolveGpuCall call) {
  if (IsStopped(call)) {
    return;
  }
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.arrays.equation_count; item += stride.item_step) {
    ReportOffer(
        call,
        ApplyMaterialFaceTermsAt(call.arrays, call.operator_input, static_cast<std::uint32_t>(item), call.product)
    );
  }
}

__global__ void WriteSealedGasRatios(const PressureSolveGpuCall call) {
  if (IsStopped(call)) {
    return;
  }
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.arrays.sealed_gas_blob_count; item += stride.item_step) {
    ApplySealedGasRatioAt(
        call.arrays,
        call.operator_input,
        static_cast<std::uint32_t>(item),
        call.gas_sums,
        call.gas_ratios
    );
  }
}

__global__ void WriteSealedGasTerms(const PressureSolveGpuCall call) {
  if (IsStopped(call)) {
    return;
  }
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.arrays.equation_count; item += stride.item_step) {
    ReportOffer(
        call,
        ApplySealedGasTermAt(call.arrays, call.gas_ratios, static_cast<std::uint32_t>(item), call.product)
    );
  }
}

// One thread: the part of d . A d that the sealed gas blobs take away, in ascending blob. It is kept in the scalars'
// dot_total, which no other step reads between the operator and the step length.
__global__ void WriteGasDot(const PressureSolveGpuCall call) {
  if (IsStopped(call)) {
    return;
  }
  const double gas_dot = ComputeGasDotOfBlobs(call.arrays.sealed_gas_blob_count, call.gas_sums, call.gas_ratios);
  if (!math::IsFinite(gas_dot)) {
    EndWithFailure(call, ScalarStep{.error = PressureError::kNotFinite, .magnitude = gas_dot});
    return;
  }
  call.scalars->dot_total = gas_dot;
}

__global__ void WriteSealedGasPressures(const PressureSolveGpuCall call) {
  if (IsStopped(call)) {
    return;
  }
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.arrays.sealed_gas_blob_count; item += stride.item_step) {
    ReportOffer(
        call,
        ApplySealedGasPressureAt(call.arrays, call.pressure, static_cast<std::uint32_t>(item), call.gas_pressures)
    );
  }
}

__global__ void WriteMaterialVelocities(const PressureSolveGpuCall call, const double* pressure, double* velocities) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.arrays.material_face_count; item += stride.item_step) {
    ApplyMaterialVelocityAt(call.arrays, pressure, static_cast<std::uint32_t>(item), velocities);
  }
}

__global__ void WritePushGroupPartials(const PressureSolveGpuCall call, const double* direction) {
  if (IsStopped(call)) {
    return;
  }
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.solids.group_count; item += stride.item_step) {
    ApplyPushGroupPartialAt(call.arrays, call.solids, direction, static_cast<std::uint32_t>(item));
  }
}

__global__ void WritePushSums(const PressureSolveGpuCall call) {
  if (IsStopped(call)) {
    return;
  }
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.arrays.free_solid_count; item += stride.item_step) {
    ApplyPushSumOfSolidAt(call.arrays, call.solids, static_cast<std::uint32_t>(item));
  }
}

__global__ void WriteSolidChanges(const PressureSolveGpuCall call) {
  if (IsStopped(call)) {
    return;
  }
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.arrays.free_solid_count; item += stride.item_step) {
    ApplySolidChangeAt(call.arrays, call.solids, call.step_duration, static_cast<std::uint32_t>(item));
  }
}

__global__ void WritePushResponses(const PressureSolveGpuCall call, double* values) {
  if (IsStopped(call)) {
    return;
  }
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.arrays.equation_count; item += stride.item_step) {
    ReportOffer(call, ApplyPushResponsesAt(call.arrays, call.solids, static_cast<std::uint32_t>(item), values));
  }
}

// One thread: the part of d . A d that the free solids bring, in ascending solid.
__global__ void WriteSolidDot(const PressureSolveGpuCall call) {
  if (IsStopped(call)) {
    return;
  }
  call.scalars->solid_dot = ComputeDotOfFreeSolids(call.arrays, call.step_duration);
}

__global__ void WriteProducts(const PressureSolveGpuCall call, const double* left, const double* right) {
  if (IsStopped(call)) {
    return;
  }
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.arrays.equation_count; item += stride.item_step) {
    const std::uint32_t cell_place = call.arrays.cell_equations[item].cell_index.value;
    call.products[cell_place] = left[cell_place] * right[cell_place];
  }
}

__global__ void WriteBlockPartialsOfProducts(const PressureSolveGpuCall call) {
  if (IsStopped(call)) {
    return;
  }
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.block_count; item += stride.item_step) {
    call.block_partials[item] = ComputeBlockPartial(
        call.products,
        static_cast<std::uint32_t>(grid::kCellPlacesPerBlock),
        static_cast<std::uint32_t>(item)
    );
  }
}

// One layer of the tree: pair_sums[pair] = the pair sum of the sides, as base's layers add them.
__global__ void CombineOneLayer(
    const PressureSolveGpuCall call,
    const double* sides,
    std::size_t side_count,
    double* pair_sums,
    std::size_t pair_count
) {
  if (IsStopped(call)) {
    return;
  }
  const GridStride stride = ComputeGridStride();
  for (std::size_t pair = stride.first_item; pair < pair_count; pair += stride.item_step) {
    pair_sums[pair] = ComputeLayerPairSum(LayerSides{.values = sides, .count = side_count}, pair);
  }
}

__global__ void StoreTotal(const PressureSolveGpuCall call, const double* total, double* destination) {
  if (IsStopped(call)) {
    return;
  }
  *destination = *total;
}

__global__ void WriteTrueErrors(const PressureSolveGpuCall call) {
  if (IsStopped(call)) {
    return;
  }
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.arrays.equation_count; item += stride.item_step) {
    ReportOffer(
        call,
        ApplyTrueErrorAt(call.arrays, call.blobs, call.product, static_cast<std::uint32_t>(item), call.error)
    );
  }
}

__global__ void WriteRightSides(const PressureSolveGpuCall call, double* values) {
  if (IsStopped(call)) {
    return;
  }
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.arrays.equation_count; item += stride.item_step) {
    ReportOffer(call, ApplyRightSideAt(call.arrays, static_cast<std::uint32_t>(item), values));
  }
}

__global__ void CheckRunningErrors(const PressureSolveGpuCall call) {
  if (IsStopped(call)) {
    return;
  }
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.arrays.equation_count; item += stride.item_step) {
    ReportOffer(
        call,
        CheckRunningErrorAt(
            call.arrays,
            call.error,
            call.max_volume_error_rate,
            static_cast<std::uint32_t>(item),
            &call.scalars->is_any_above_limit
        )
    );
  }
}

__global__ void DecideVerdict(const PressureSolveGpuCall call) {
  if (IsStopped(call)) {
    return;
  }
  const SolveEnd end = ComputeEndOfRunningError(
      call.progress->iteration,
      call.max_iterations,
      call.scalars->is_any_above_limit,
      call.has_surface_tension_term,
      call.scalars->dot_total,
      call.jump_error_fraction,
      call.scalars->right_side_norm
  );
  call.progress->end = end;
  call.scalars->is_any_above_limit = 0;
}

__global__ void TakeRz(const PressureSolveGpuCall call) {
  if (IsStopped(call)) {
    return;
  }
  const double rz = call.scalars->dot_total;
  const ScalarStep step = ComputeCarryRatioOfRz(rz, call.scalars->has_rz_before, call.scalars->rz_before);
  if (step.error != PressureError::kNone) {
    EndWithFailure(call, step);
    return;
  }
  call.progress->rz = rz;
  call.scalars->carry_ratio = step.value;
}

__global__ void WriteDirections(const PressureSolveGpuCall call) {
  if (IsStopped(call)) {
    return;
  }
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.arrays.equation_count; item += stride.item_step) {
    ApplyDirectionAt(
        call.arrays,
        call.correction,
        call.scalars->carry_ratio,
        call.scalars->has_rz_before,
        static_cast<std::uint32_t>(item),
        call.direction
    );
  }
}

__global__ void TakeDq(const PressureSolveGpuCall call) {
  if (IsStopped(call)) {
    return;
  }
  const double gas_dot = call.arrays.sealed_gas_blob_count > 0 ? call.scalars->dot_total : 0.0;
  const ScalarStep step =
      ComputeStepLengthOfDq(call.scalars->local_dot, call.scalars->solid_dot, call.progress->rz, gas_dot);
  if (step.error != PressureError::kNone) {
    EndWithFailure(call, step);
    return;
  }
  call.progress->dq = step.dot;
  call.scalars->step_length = step.value;
}

__global__ void TakeOperatorDot(const PressureSolveGpuCall call) {
  if (IsStopped(call)) {
    return;
  }
  const double gas_dot = call.arrays.sealed_gas_blob_count > 0 ? call.scalars->dot_total : 0.0;
  const ScalarStep step = ComputeOperatorDot(call.scalars->local_dot, call.scalars->solid_dot, gas_dot);
  if (step.error != PressureError::kNone) {
    EndWithFailure(call, step);
  }
}

__global__ void WriteSteps(const PressureSolveGpuCall call) {
  if (IsStopped(call)) {
    return;
  }
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.arrays.equation_count; item += stride.item_step) {
    ApplyStepAt(
        call.arrays,
        call.scalars->step_length,
        call.direction,
        call.product,
        static_cast<std::uint32_t>(item),
        call.pressure,
        call.error
    );
  }
}

__global__ void FinishIteration(const PressureSolveGpuCall call) {
  if (IsStopped(call)) {
    return;
  }
  call.scalars->rz_before = call.progress->rz;
  call.scalars->has_rz_before = 1;
  call.progress->iteration = call.progress->iteration + 1;
}

__global__ void TakeNorm(const PressureSolveGpuCall call) {
  if (IsStopped(call)) {
    return;
  }
  call.scalars->right_side_norm = math::Sqrt(call.scalars->dot_total);
}

__global__ void WriteCorrections(const PressureSolveGpuCall call) {
  if (IsStopped(call)) {
    return;
  }
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.arrays.connection_count; item += stride.item_step) {
    ReportOffer(
        call,
        ApplyCorrectionWithGasAt(
            call.arrays,
            call.pressure,
            call.velocity_before_pressure,
            call.gas_pressures,
            static_cast<std::uint32_t>(item),
            call.velocity_after_pressure
        )
    );
  }
}

__global__ void Settle(const PressureSolveGpuCall call) {
  if (IsStopped(call)) {
    return;
  }
  if (call.progress->failure_key != kNoFailureKey) {
    call.progress->end = SolveEnd::kFailed;
  }
}

}  // namespace

RunOnCallStatus ResetProgressOnGpu(ProgressRecord* progress, SolveScalars* scalars) {
  return LaunchOne(ResetProgress, progress, scalars);
}

RunOnCallStatus ResetRecordOnGpu(ProgressRecord* progress) {
  return LaunchOne(ResetRecord, progress);
}

RunOnCallStatus ClearRzBeforeOnGpu(const PressureSolveGpuCall& call) {
  return LaunchOne(ClearRzBefore, call);
}

RunOnCallStatus FillValuesOnGpu(const PressureSolveGpuCall& call, double* values, std::uint32_t count, double fill) {
  return LaunchOver(count, FillValues, call, values, count, fill);
}

RunOnCallStatus CopyValuesOnGpu(const PressureSolveGpuCall& call, const double* from, std::uint32_t count, double* to) {
  return LaunchOver(count, CopyValues, call, from, count, to);
}

RunOnCallStatus CheckInputPressuresOnGpu(const PressureSolveGpuCall& call, const double* values) {
  return LaunchOver(call.arrays.equation_count, CheckInputPressures, call, values);
}

RunOnCallStatus ApplyStartPressureOnGpu(const PressureSolveGpuCall& call) {
  return LaunchOver(call.arrays.equation_count, WriteStartPressures, call);
}

RunOnCallStatus ApplyFreeSolidPushSumsOnGpu(const PressureSolveGpuCall& call, const double* direction) {
  if (const RunOnCallStatus status = LaunchOver(call.solids.group_count, WritePushGroupPartials, call, direction);
      status != RunOnCallStatus::kDone) {
    return status;
  }
  if (const RunOnCallStatus status = LaunchOver(call.arrays.free_solid_count, WritePushSums, call);
      status != RunOnCallStatus::kDone) {
    return status;
  }
  return LaunchOver(call.arrays.free_solid_count, WriteSolidChanges, call);
}

RunOnCallStatus ApplyFreeSolidResponsesOnGpu(const PressureSolveGpuCall& call, double* values) {
  if (call.solids.push_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return LaunchOver(call.arrays.equation_count, WritePushResponses, call, values);
}

RunOnCallStatus SettleOnGpu(const PressureSolveGpuCall& call) {
  return LaunchOne(Settle, call);
}

RunOnCallStatus
ApplyDotProductOnGpu(const PressureSolveGpuCall& call, const double* left, const double* right, double* destination) {
  // Steps: 1 the products, zero at the places without an equation  2 one partial for each cell block  3 the layers of
  //   the tree, as base adds them  4 the total.
  if (const RunOnCallStatus status = FillValuesOnGpu(call, call.products, call.cell_place_count, 0.0);
      status != RunOnCallStatus::kDone) {
    return status;
  }
  if (const RunOnCallStatus status = LaunchOver(call.arrays.equation_count, WriteProducts, call, left, right);
      status != RunOnCallStatus::kDone) {
    return status;
  }
  if (const RunOnCallStatus status = LaunchOver(call.block_count, WriteBlockPartialsOfProducts, call);
      status != RunOnCallStatus::kDone) {
    return status;
  }
  const double* sides = call.block_partials;
  std::size_t side_count = call.block_count;
  std::size_t layer = 1;
  while (side_count > 1) {
    const std::size_t pair_count = ComputePairCount(side_count);
    double* const pair_sums = call.layer_values + ComputeLayerArrayOffset(call.block_count, layer);
    if (const RunOnCallStatus status =
            LaunchOver(pair_count, CombineOneLayer, call, sides, side_count, pair_sums, pair_count);
        status != RunOnCallStatus::kDone) {
      return status;
    }
    sides = pair_sums;
    side_count = pair_count;
    ++layer;
  }
  return LaunchOne(StoreTotal, call, sides, destination);
}

RunOnCallStatus ApplyOperatorOnGpu(const PressureSolveGpuCall& call) {
  // Steps: 1 the product starts at 0  2 the push sums of the free solids  3 the product of each cell without the
  //   solids' term  4 settle  5 d . q_local  6 the response of the pushes added to each cell  7 settle  8 the solids'
  //   part of d . A d.
  if (const RunOnCallStatus status = FillValuesOnGpu(call, call.product, call.cell_place_count, 0.0);
      status != RunOnCallStatus::kDone) {
    return status;
  }
  if (const RunOnCallStatus status = ApplyFreeSolidPushSumsOnGpu(call, call.operator_input);
      status != RunOnCallStatus::kDone) {
    return status;
  }
  if (const RunOnCallStatus status = LaunchOver(call.arrays.equation_count, WriteLocalProducts, call);
      status != RunOnCallStatus::kDone) {
    return status;
  }
  if (const RunOnCallStatus status = SettleOnGpu(call); status != RunOnCallStatus::kDone) {
    return status;
  }
  if (const RunOnCallStatus status = ApplyMaterialFaceTermsOnGpu(call); status != RunOnCallStatus::kDone) {
    return status;
  }
  if (const RunOnCallStatus status =
          ApplyDotProductOnGpu(call, call.operator_input, call.product, &call.scalars->local_dot);
      status != RunOnCallStatus::kDone) {
    return status;
  }
  if (const RunOnCallStatus status = ApplySealedGasTermsOnGpu(call); status != RunOnCallStatus::kDone) {
    return status;
  }
  if (const RunOnCallStatus status = ApplyFreeSolidResponsesOnGpu(call, call.product);
      status != RunOnCallStatus::kDone) {
    return status;
  }
  if (const RunOnCallStatus status = SettleOnGpu(call); status != RunOnCallStatus::kDone) {
    return status;
  }
  return LaunchOne(WriteSolidDot, call);
}

RunOnCallStatus ApplyMaterialFaceTermsOnGpu(const PressureSolveGpuCall& call) {
  if (call.arrays.material_face_count == 0) {
    return RunOnCallStatus::kDone;
  }
  if (const RunOnCallStatus status = LaunchOver(call.arrays.equation_count, WriteMaterialFaceTerms, call);
      status != RunOnCallStatus::kDone) {
    return status;
  }
  return SettleOnGpu(call);
}

RunOnCallStatus ApplySealedGasTermsOnGpu(const PressureSolveGpuCall& call) {
  if (call.arrays.sealed_gas_blob_count == 0) {
    return RunOnCallStatus::kDone;
  }
  if (const RunOnCallStatus status = LaunchOver(call.arrays.sealed_gas_blob_count, WriteSealedGasRatios, call);
      status != RunOnCallStatus::kDone) {
    return status;
  }
  if (const RunOnCallStatus status = LaunchOver(call.arrays.equation_count, WriteSealedGasTerms, call);
      status != RunOnCallStatus::kDone) {
    return status;
  }
  if (const RunOnCallStatus status = SettleOnGpu(call); status != RunOnCallStatus::kDone) {
    return status;
  }
  return LaunchOne(WriteGasDot, call);
}

RunOnCallStatus ApplySealedGasPressuresOnGpu(const PressureSolveGpuCall& call) {
  if (call.arrays.sealed_gas_blob_count == 0) {
    return RunOnCallStatus::kDone;
  }
  if (const RunOnCallStatus status = LaunchOver(call.arrays.sealed_gas_blob_count, WriteSealedGasPressures, call);
      status != RunOnCallStatus::kDone) {
    return status;
  }
  return SettleOnGpu(call);
}

RunOnCallStatus ApplyMaterialVelocitiesOnGpu(const PressureSolveGpuCall& call, double* velocities) {
  return LaunchOver(call.arrays.material_face_count, WriteMaterialVelocities, call, call.pressure, velocities);
}

RunOnCallStatus ApplyTrueErrorOnGpu(const PressureSolveGpuCall& call) {
  return LaunchOver(call.arrays.equation_count, WriteTrueErrors, call);
}

RunOnCallStatus ApplyRightSidesOnGpu(const PressureSolveGpuCall& call, double* values) {
  return LaunchOver(call.arrays.equation_count, WriteRightSides, call, values);
}

RunOnCallStatus CheckRunningErrorOnGpu(const PressureSolveGpuCall& call) {
  return LaunchOver(call.arrays.equation_count, CheckRunningErrors, call);
}

RunOnCallStatus ApplyVerdictOnGpu(const PressureSolveGpuCall& call) {
  return LaunchOne(DecideVerdict, call);
}

RunOnCallStatus ApplyRzOnGpu(const PressureSolveGpuCall& call) {
  return LaunchOne(TakeRz, call);
}

RunOnCallStatus ApplyDirectionOnGpu(const PressureSolveGpuCall& call) {
  return LaunchOver(call.arrays.equation_count, WriteDirections, call);
}

RunOnCallStatus ApplyDqOnGpu(const PressureSolveGpuCall& call) {
  return LaunchOne(TakeDq, call);
}

RunOnCallStatus ApplyOperatorDotOnGpu(const PressureSolveGpuCall& call) {
  return LaunchOne(TakeOperatorDot, call);
}

RunOnCallStatus ApplyStepOnGpu(const PressureSolveGpuCall& call) {
  return LaunchOver(call.arrays.equation_count, WriteSteps, call);
}

RunOnCallStatus FinishIterationOnGpu(const PressureSolveGpuCall& call) {
  return LaunchOne(FinishIteration, call);
}

RunOnCallStatus ApplyNormOnGpu(const PressureSolveGpuCall& call) {
  return LaunchOne(TakeNorm, call);
}

RunOnCallStatus ApplyCorrectionsOnGpu(const PressureSolveGpuCall& call) {
  return LaunchOver(call.arrays.connection_count, WriteCorrections, call);
}

RunOnCallStatus ReadPressureSolveStackOnGpu(std::uint64_t* largest_bytes) {
  const std::array<cudaError_t, 36> errors = {
      ApplyLargerStack(ResetProgress, largest_bytes),
      ApplyLargerStack(ResetRecord, largest_bytes),
      ApplyLargerStack(ClearRzBefore, largest_bytes),
      ApplyLargerStack(FillValues, largest_bytes),
      ApplyLargerStack(CopyValues, largest_bytes),
      ApplyLargerStack(WriteStartPressures, largest_bytes),
      ApplyLargerStack(CheckInputPressures, largest_bytes),
      ApplyLargerStack(WriteLocalProducts, largest_bytes),
      ApplyLargerStack(WritePushGroupPartials, largest_bytes),
      ApplyLargerStack(WritePushSums, largest_bytes),
      ApplyLargerStack(WriteSolidChanges, largest_bytes),
      ApplyLargerStack(WritePushResponses, largest_bytes),
      ApplyLargerStack(WriteSolidDot, largest_bytes),
      ApplyLargerStack(WriteProducts, largest_bytes),
      ApplyLargerStack(WriteBlockPartialsOfProducts, largest_bytes),
      ApplyLargerStack(CombineOneLayer, largest_bytes),
      ApplyLargerStack(StoreTotal, largest_bytes),
      ApplyLargerStack(WriteTrueErrors, largest_bytes),
      ApplyLargerStack(WriteRightSides, largest_bytes),
      ApplyLargerStack(CheckRunningErrors, largest_bytes),
      ApplyLargerStack(DecideVerdict, largest_bytes),
      ApplyLargerStack(TakeRz, largest_bytes),
      ApplyLargerStack(WriteDirections, largest_bytes),
      ApplyLargerStack(TakeDq, largest_bytes),
      ApplyLargerStack(TakeOperatorDot, largest_bytes),
      ApplyLargerStack(WriteSteps, largest_bytes),
      ApplyLargerStack(FinishIteration, largest_bytes),
      ApplyLargerStack(TakeNorm, largest_bytes),
      ApplyLargerStack(WriteCorrections, largest_bytes),
      ApplyLargerStack(Settle, largest_bytes),
      ApplyLargerStack(WriteMaterialFaceTerms, largest_bytes),
      ApplyLargerStack(WriteSealedGasRatios, largest_bytes),
      ApplyLargerStack(WriteSealedGasTerms, largest_bytes),
      ApplyLargerStack(WriteGasDot, largest_bytes),
      ApplyLargerStack(WriteSealedGasPressures, largest_bytes),
      ApplyLargerStack(WriteMaterialVelocities, largest_bytes),
  };
  for (const cudaError_t error : errors) {
    if (error != cudaSuccess) {
      return ToRunOnCallStatus(error);
    }
  }
  return RunOnCallStatus::kDone;
}

}  // namespace fluidity::pressure
