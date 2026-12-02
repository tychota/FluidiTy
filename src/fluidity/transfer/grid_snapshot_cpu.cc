#include <array>
#include <cstdint>
#include <expected>
#include <span>
#include <vector>

#include "fluidity/base/check_can_run_on.h"
#include "fluidity/base/run_on.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/transfer/failure_mapping.h"
#include "fluidity/transfer/grid_from_particles.h"
#include "fluidity/transfer/grid_snapshot.h"
#include "fluidity/transfer/grid_snapshot_steps.h"
#include "fluidity/transfer/material_set.h"
#include "fluidity/transfer/solids_at_faces.h"
#include "fluidity/transfer/transfer_arrays.h"
#include "fluidity/transfer/transfer_buffers.h"
#include "fluidity/transfer/transfer_error.h"
#include "fluidity/transfer/transfer_settings.h"

#if defined(FLUIDITY_HAS_GPU)
#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on_call.h"
#include "fluidity/transfer/grid_snapshot_gpu.h"
#endif

namespace fluidity::transfer {
namespace {

// For this file only: a bad-input failure with `magnitude` and no particle or face.
TransferFailure BuildBadInput(double magnitude) {
  return {.error = TransferError::kBadInput, .magnitude = magnitude};
}

// For this file only: checks that `values` is bound to the grid of the call, by version and by block count.
template <typename Values>
std::expected<void, TransferFailure> CheckBoundToGrid(const grid::StaggeredGrid& staggered_grid, const Values& values) {
  const std::expected<void, grid::GridFailure> version_checked =
      grid::CheckGridVersion(staggered_grid, values.grid_version());
  if (!version_checked.has_value()) {
    return std::unexpected(ToTransferFailure(version_checked.error()));
  }
  if (values.block_count() != staggered_grid.counts().cell_blocks) {
    return std::unexpected(TransferFailure{.error = TransferError::kWrongGridVersion});
  }
  return {};
}

// For this file only: what one stage reads and writes beside SaveGridInputs and the snapshot.
struct StageCall {
  GridTime time;  // The time the stage saves.
  // The face velocity the snapshot copies. Null before the forces, where the face values of SaveGridInputs are read.
  const grid::FaceValues<double>* velocity_after_pressure;
  // Null before the forces and when no solve wrote the set's faces.
  const grid::FaceValues<std::uint8_t>* was_solved;
};

// For this file only: checks the grid version of every array the call reads or writes, in the order the arrays are
// declared: the face values, the solids, the snapshot, then the arrays of an after-pressure call.
std::expected<void, TransferFailure>
CheckArrayVersions(const SaveGridInputs& inputs, const GridSnapshot& snapshot, const StageCall& call) {
  const grid::StaggeredGrid& staggered_grid = inputs.grid;
  const std::expected<void, grid::GridFailure> face_values_version_checked =
      grid::CheckGridVersion(staggered_grid, inputs.grid_from_particles.grid_version);
  if (!face_values_version_checked.has_value()) {
    return std::unexpected(ToTransferFailure(face_values_version_checked.error()));
  }
  const std::expected<void, grid::GridFailure> solids_version_checked =
      grid::CheckGridVersion(staggered_grid, inputs.solids.grid_version);
  if (!solids_version_checked.has_value()) {
    return std::unexpected(ToTransferFailure(solids_version_checked.error()));
  }
  const std::array<std::expected<void, TransferFailure>, 12> checks = {
      CheckBoundToGrid(staggered_grid, inputs.grid_from_particles.velocity),
      CheckBoundToGrid(staggered_grid, inputs.grid_from_particles.value_kind),
      CheckBoundToGrid(staggered_grid, inputs.grid_from_particles.sides_reaching),
      CheckBoundToGrid(staggered_grid, inputs.solids.outside_solid),
      CheckBoundToGrid(staggered_grid, inputs.solids.side),
      CheckBoundToGrid(staggered_grid, inputs.solids.solid_velocity),
      CheckBoundToGrid(staggered_grid, snapshot.velocity),
      CheckBoundToGrid(staggered_grid, snapshot.value_kind),
      CheckBoundToGrid(staggered_grid, snapshot.is_source),
      CheckBoundToGrid(staggered_grid, snapshot.side),
      CheckBoundToGrid(staggered_grid, snapshot.outside_solid),
      CheckBoundToGrid(staggered_grid, snapshot.filled),
  };
  for (const std::expected<void, TransferFailure>& check : checks) {
    if (!check.has_value()) {
      return check;
    }
  }
  if (call.velocity_after_pressure != nullptr) {
    const std::expected<void, TransferFailure> velocity_checked =
        CheckBoundToGrid(staggered_grid, *call.velocity_after_pressure);
    if (!velocity_checked.has_value()) {
      return velocity_checked;
    }
  }
  if (call.was_solved != nullptr) {
    const std::expected<void, TransferFailure> solved_checked = CheckBoundToGrid(staggered_grid, *call.was_solved);
    if (!solved_checked.has_value()) {
      return solved_checked;
    }
  }
  if (snapshot.filled_from_solved.max_cell_blocks() != 0) {
    return CheckBoundToGrid(staggered_grid, snapshot.filled_from_solved);
  }
  return {};
}

// For this file only: checks that an after-pressure call has room for what it writes and does not read what it writes.
// The failures are kBadInput with magnitude -1 (no room for filled_from_solved), -2 (`velocity_after_pressure` is the
// snapshot's own velocity) or -3 (`was_solved` is the snapshot's own is_source or outside_solid). The mask and range
// checks never give a negative magnitude, so the three tell which input is at fault.
std::expected<void, TransferFailure> CheckAfterPressureArrays(const GridSnapshot& snapshot, const StageCall& call) {
  if (call.was_solved != nullptr && snapshot.filled_from_solved.max_cell_blocks() == 0) {
    return std::unexpected(BuildBadInput(-1.0));
  }
  const bool is_velocity_aliased = call.velocity_after_pressure->data() == snapshot.velocity.data();
  if (is_velocity_aliased) {
    return std::unexpected(BuildBadInput(-2.0));
  }
  if (call.was_solved != nullptr) {
    const std::uint8_t* const solved_flags = call.was_solved->data();
    const bool is_solved_aliased =
        solved_flags == snapshot.is_source.data() || solved_flags == snapshot.outside_solid.data();
    if (is_solved_aliased) {
      return std::unexpected(BuildBadInput(-3.0));
    }
  }
  return {};
}

// For this file only: step 1. Checks the inputs in the order the header lists. Returns the set's key.
std::expected<MaterialSetKey, TransferFailure>
CheckCallInputs(const SaveGridInputs& inputs, const GridSnapshot& snapshot, const StageCall& call) {
  const std::expected<MaterialSetKey, TransferFailure> set_key =
      ToMaterialSetKey(inputs.material_is_counted, inputs.material_is_counted.size());
  if (!set_key.has_value()) {
    return set_key;
  }
  const std::uint64_t range_end = std::uint64_t{inputs.blocks.first_block} + inputs.blocks.block_count;
  if (range_end > inputs.grid.counts().cell_blocks) {
    return std::unexpected(BuildBadInput(static_cast<double>(range_end)));
  }
  if (snapshot.time != call.time) {
    // A before-forces output handed to the after-pressure stage is an order fault; the reverse is a bad input.
    if (call.time == GridTime::kAfterPressure) {
      return std::unexpected(TransferFailure{.error = TransferError::kWrongStageOrder});
    }
    return std::unexpected(BuildBadInput(static_cast<double>(snapshot.time)));
  }
  if (inputs.grid_from_particles.step_try == 0) {
    return std::unexpected(TransferFailure{.error = TransferError::kWrongStageOrder});
  }
  if (inputs.grid_from_particles.material_set != *set_key) {
    return std::unexpected(
        TransferFailure{
            .error = TransferError::kWrongMaterialSet,
            .magnitude = static_cast<double>(inputs.grid_from_particles.material_set.lowest_material_index),
        }
    );
  }
  if (call.time == GridTime::kAfterPressure) {
    const std::expected<void, TransferFailure> arrays_checked = CheckAfterPressureArrays(snapshot, call);
    if (!arrays_checked.has_value()) {
      return std::unexpected(arrays_checked.error());
    }
  }
  const std::expected<void, TransferFailure> versions_checked = CheckArrayVersions(inputs, snapshot, call);
  if (!versions_checked.has_value()) {
    return std::unexpected(versions_checked.error());
  }
  return *set_key;
}

// For this file only: checks that every array of the call is on the processor of the grid, and that the processor can
// run. The empty filled_from_solved of a snapshot built without one is on the CPU whatever the processor, so it counts
// only when it has room; a call that has none for its solved flags fails later, with its own bad-input magnitude.
// Returns the processor.
std::expected<RunOn, TransferFailure> CheckProcessors(
    const SaveGridInputs& inputs,
    const GridSnapshot& snapshot,
    const TransferBuffers& transfer_buffers,
    const StageCall& call
) {
  const RunOn run_on = inputs.grid.run_on();
  std::vector<RunOn> array_processors = {
      transfer_buffers.run_on(),
      inputs.grid_from_particles.velocity.run_on(),
      inputs.grid_from_particles.value_kind.run_on(),
      inputs.grid_from_particles.sides_reaching.run_on(),
      inputs.solids.outside_solid.run_on(),
      inputs.solids.side.run_on(),
      inputs.solids.solid_velocity.run_on(),
      snapshot.velocity.run_on(),
      snapshot.value_kind.run_on(),
      snapshot.is_source.run_on(),
      snapshot.side.run_on(),
      snapshot.outside_solid.run_on(),
      snapshot.filled.run_on(),
  };
  if (call.velocity_after_pressure != nullptr) {
    array_processors.push_back(call.velocity_after_pressure->run_on());
  }
  if (call.was_solved != nullptr) {
    array_processors.push_back(call.was_solved->run_on());
  }
  if (snapshot.filled_from_solved.max_cell_blocks() != 0) {
    array_processors.push_back(snapshot.filled_from_solved.run_on());
  }
  for (const RunOn array_processor : array_processors) {
    if (array_processor != run_on) {
      return std::unexpected(TransferFailure{.error = TransferError::kRunOnCallFailed});
    }
  }
  if (!CheckCanRunOn(run_on).has_value()) {
    return std::unexpected(TransferFailure{.error = TransferError::kRunOnCallFailed});
  }
  return run_on;
}

// For this file only: the call of the per-item steps, on the processor of `inputs.grid`: the arrays are those of the
// grid, the face values, the solids and the snapshot. `own_velocity` is the velocity the snapshot saves and
// `was_solved` is null before the forces and when no solve wrote the set's faces. The snapshot's filled_from_solved is
// given whenever it has room, so a null `was_solved` still clears its entries (ApplyFillAt).
GridSnapshotCall BuildStepsCall(
    const SaveGridInputs& inputs,
    RunOn run_on,
    const double* own_velocity,
    const std::uint8_t* was_solved,
    GridSnapshot& snapshot
) {
  return {
      .tables = inputs.grid.tables(run_on),
      .blocks = inputs.blocks,
      .face_values =
          {
              .velocity = own_velocity,
              .value_kind = inputs.grid_from_particles.value_kind.data(),
              .sides_reaching = inputs.grid_from_particles.sides_reaching.data(),
              .was_solved = was_solved,
          },
      .solids = ToSolidsAtFacesOnProcessor(inputs.solids),
      .outputs = {
          .velocity = snapshot.velocity.data(),
          .value_kind = snapshot.value_kind.data(),
          .is_source = snapshot.is_source.data(),
          .side = snapshot.side.data(),
          .outside_solid = snapshot.outside_solid.data(),
          .filled = snapshot.filled.data(),
          .filled_from_solved = snapshot.filled_from_solved.data(),
      },
  };
}

// For this file only: step 2 on the CPU. Saves the values of every face place of every block of the grid, because a
// fill reads the border.
void ApplyFaceCopiesOnCpu(const GridSnapshotCall& call) {
  const std::uint64_t place_count = std::uint64_t{call.tables.block_count} * grid::kFacePlacesPerBlock;
  for (std::uint64_t place = 0; place < place_count; ++place) {
    ApplyFaceCopyAt(call, place);
  }
}

// For this file only: steps 3 and 4 on the CPU. Gives each side of each face piece of the range its entries of
// `filled`, and when it has room its entries of `filled_from_solved`, in ascending face place order and
// inside a place by side. Reports the first failure in that order, the lowest failure key of the GPU: a face that
// cannot be filled from every source face (step 3), or a filled value that is not finite (either step).
std::expected<void, TransferFailure> ApplyFillsOnCpu(const GridSnapshotCall& call) {
  const std::uint64_t item_count = std::uint64_t{call.blocks.block_count}
      * static_cast<std::uint64_t>(grid::kFacePlacesPerBlock) * static_cast<std::uint64_t>(kMaxSidesAtFace);
  for (std::uint64_t item = 0; item < item_count; ++item) {
    const TransferFailure failure = ApplyFillAt(call, item);
    if (failure.error != TransferError::kNone) {
      return std::unexpected(failure);
    }
  }
  return {};
}

#if defined(FLUIDITY_HAS_GPU)
// For this file only: steps 2 to 4 on the GPU.
std::expected<void, TransferFailure> ApplyStepsOnGpu(const GridSnapshotCall& call, TransferBuffers& transfer_buffers) {
  TransferFailure failure;
  const RunOnCallStatus status = GridSnapshotOnGpu(call, transfer_buffers.status_record().data(), &failure);
  if (status != RunOnCallStatus::kDone) {
    return std::unexpected(ToTransferFailure(ToBufferError(status), 0));
  }
  if (failure.error != TransferError::kNone) {
    return std::unexpected(failure);
  }
  return {};
}
#endif

// For this file only: steps 2 to 4 on the processor `run_on`: the copy pass and then the fill pass.
std::expected<void, TransferFailure>
// NOLINTNEXTLINE(misc-const-correctness): the GPU half writes the status record of the buffers.
ApplyStepsOnProcessor(const GridSnapshotCall& call, RunOn run_on, TransferBuffers& transfer_buffers) {
  if (run_on == RunOn::kGpu) {
#if defined(FLUIDITY_HAS_GPU)
    return ApplyStepsOnGpu(call, transfer_buffers);
#else
    // Without GPU code CheckCanRunOn never accepts the GPU, so no caller reaches this.
    static_cast<void>(transfer_buffers);
    return std::unexpected(TransferFailure{.error = TransferError::kRunOnCallFailed});
#endif
  }
  ApplyFaceCopiesOnCpu(call);
  return ApplyFillsOnCpu(call);
}

}  // namespace

std::expected<void, TransferFailure>
// NOLINTNEXTLINE(misc-const-correctness): every stage of the module takes its working buffers mutably.
SaveGridBeforeForces(const SaveGridInputs& inputs, GridSnapshot& before_forces, TransferBuffers& transfer_buffers) {
  // A failed call leaves the output invalid, so a later stage reports kWrongStageOrder.
  before_forces.step_try = 0;
  const StageCall call = {.time = GridTime::kBeforeForces, .velocity_after_pressure = nullptr, .was_solved = nullptr};
  const std::expected<RunOn, TransferFailure> run_on = CheckProcessors(inputs, before_forces, transfer_buffers, call);
  if (!run_on.has_value()) {
    return std::unexpected(run_on.error());
  }

  // Step 1: check the inputs, in the order of the failures the header lists.
  const std::expected<MaterialSetKey, TransferFailure> set_key = CheckCallInputs(inputs, before_forces, call);
  if (!set_key.has_value()) {
    return std::unexpected(set_key.error());
  }

  // Steps 2 and 3: the face values, the sides and the source flags of every block, because a fill reads the border,
  // then the entries of each face of the range.
  const GridSnapshotCall steps_call =
      BuildStepsCall(inputs, *run_on, inputs.grid_from_particles.velocity.data(), nullptr, before_forces);
  const std::expected<void, TransferFailure> steps_applied =
      ApplyStepsOnProcessor(steps_call, *run_on, transfer_buffers);
  if (!steps_applied.has_value()) {
    return steps_applied;
  }

  // The output becomes valid only now: its key, its version and its try make it valid.
  before_forces.material_set = *set_key;
  before_forces.grid_version = inputs.grid.version();
  before_forces.step_try = inputs.grid_from_particles.step_try;
  return {};
}

std::expected<void, TransferFailure> SaveGridAfterPressure(
    const SaveGridInputs& inputs,
    const grid::FaceValues<double>& velocity_after_pressure,
    const grid::FaceValues<std::uint8_t>* was_solved,
    GridSnapshot& after_pressure,
    // NOLINTNEXTLINE(misc-const-correctness): every stage takes its working buffers mutably.
    TransferBuffers& transfer_buffers
) {
  // A failed call leaves the output invalid, so a later stage reports kWrongStageOrder.
  after_pressure.step_try = 0;
  const StageCall call = {
      .time = GridTime::kAfterPressure,
      .velocity_after_pressure = &velocity_after_pressure,
      .was_solved = was_solved,
  };
  const std::expected<RunOn, TransferFailure> run_on = CheckProcessors(inputs, after_pressure, transfer_buffers, call);
  if (!run_on.has_value()) {
    return std::unexpected(run_on.error());
  }

  // Step 1: check the inputs, in the order of the failures the header lists.
  const std::expected<MaterialSetKey, TransferFailure> set_key = CheckCallInputs(inputs, after_pressure, call);
  if (!set_key.has_value()) {
    return std::unexpected(set_key.error());
  }
  const std::uint8_t* const solved_flags = was_solved == nullptr ? nullptr : was_solved->data();

  // Steps 2 to 4: the solved velocities, the sides and the source flags of every block, because a fill reads the
  // border, then the entries of each face of the range, from every source face and from solved source faces only.
  const GridSnapshotCall steps_call =
      BuildStepsCall(inputs, *run_on, velocity_after_pressure.data(), solved_flags, after_pressure);
  const std::expected<void, TransferFailure> steps_applied =
      ApplyStepsOnProcessor(steps_call, *run_on, transfer_buffers);
  if (!steps_applied.has_value()) {
    return steps_applied;
  }

  // The output becomes valid only now: its key, its version and its try make it valid.
  after_pressure.material_set = *set_key;
  after_pressure.grid_version = inputs.grid.version();
  after_pressure.step_try = inputs.grid_from_particles.step_try;
  return {};
}

}  // namespace fluidity::transfer
