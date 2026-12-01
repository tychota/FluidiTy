#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>

#include "fluidity/base/run_on.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/transfer/face_value_types.h"
#include "fluidity/transfer/failure_mapping.h"
#include "fluidity/transfer/fill_face.h"
#include "fluidity/transfer/filled_velocity.h"
#include "fluidity/transfer/grid_from_particles.h"
#include "fluidity/transfer/grid_snapshot.h"
#include "fluidity/transfer/material_set.h"
#include "fluidity/transfer/on_processor_views.h"
#include "fluidity/transfer/solids_at_faces.h"
#include "fluidity/transfer/transfer_arrays.h"
#include "fluidity/transfer/transfer_buffers.h"
#include "fluidity/transfer/transfer_error.h"
#include "fluidity/transfer/transfer_settings.h"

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

// For this file only: step 2. Copies the face values and the solids' answers into the snapshot for every block of the
// grid, and marks the source faces. A place that holds no face piece gets the fixed empty values. A face that a solve
// wrote (`was_solved` 1) and that has no value kind is recorded as kFromSolve; `was_solved` is null before the forces.
void ApplyFaceCopies(
    const SaveGridInputs& inputs,
    const double* own_velocity,
    const std::uint8_t* was_solved,
    const grid::GridTables& tables,
    GridSnapshot& snapshot
) {
  const std::uint64_t place_count = std::uint64_t{tables.block_count} * grid::kFacePlacesPerBlock;
  const FaceValueKind* const own_kind = inputs.grid_from_particles.value_kind.data();
  const std::uint8_t* const own_outside_solid = inputs.solids.outside_solid.data();
  const contact::PlateSide* const own_side = inputs.solids.side.data();
  for (std::uint64_t place = 0; place < place_count; ++place) {
    if (tables.face_piece_kinds[place] == grid::FacePieceKind::kNotAPiece) {
      snapshot.velocity.data()[place] = 0.0;
      snapshot.value_kind.data()[place] = FaceValueKind::kNoValue;
      snapshot.is_source.data()[place] = 0;
      snapshot.side.data()[place] = contact::PlateSide{};
      snapshot.outside_solid.data()[place] = 1;
      continue;
    }
    const bool is_solved_without_kind =
        was_solved != nullptr && was_solved[place] != 0 && own_kind[place] == FaceValueKind::kNoValue;
    const FaceValueKind saved_kind = is_solved_without_kind ? FaceValueKind::kFromSolve : own_kind[place];
    const bool is_trusted = saved_kind == FaceValueKind::kFromParticles || saved_kind == FaceValueKind::kFromSolve;
    snapshot.velocity.data()[place] = own_velocity[place];
    snapshot.value_kind.data()[place] = saved_kind;
    snapshot.is_source.data()[place] = is_trusted ? 1 : 0;
    snapshot.side.data()[place] = own_side[place];
    snapshot.outside_solid.data()[place] = own_outside_solid[place];
  }
}

// For this file only: the entry of `filled_from_solved` for one side at one face. A solved source face of the side is
// read directly; any other face is filled from the solved source faces only, and a face with none and no solid is
// kNoSolvedSource, not an error.
FilledVelocity ComputeSolvedOnlyEntry(
    const grid::GridTables& tables,
    const GridSnapshotOnProcessor& snapshot_arrays,
    const SolidsAtFacesOnProcessor& solids,
    const std::uint8_t* was_solved,
    const FilledVelocityInputs& wanted,
    TransferError* error
) {
  *error = TransferError::kNone;
  if (ComputeIsSourceOnSide(snapshot_arrays, was_solved, wanted.side, wanted.face.value)) {
    return {.side = wanted.side, .velocity = snapshot_arrays.velocity[wanted.face.value], .kind = FillKind::kNotNeeded};
  }
  return ComputeFill(tables, snapshot_arrays, solids, wanted.face, wanted.side, was_solved, error);
}

// For this file only: steps 3 and 4. Gives each face piece of the range its entries of `filled`, in ascending place
// order, and with `was_solved` not null its entries of `filled_from_solved`. Steps 3 and 4 alternate face by face and
// side by side. Reports the first failure in that order: a face that cannot be filled from every source face
// (step 3), or a filled value that is not finite (either step).
std::expected<void, TransferFailure> ApplyFills(
    const SaveGridInputs& inputs,
    const grid::GridTables& tables,
    const SolidsAtFacesOnProcessor& solids,
    const std::uint8_t* was_solved,
    GridSnapshot& snapshot
) {
  const GridSnapshotOnProcessor snapshot_arrays = ToGridSnapshotOnProcessor(snapshot);
  const SidesAtFace* const sides_reaching = inputs.grid_from_particles.sides_reaching.data();
  const auto places_per_block = static_cast<std::uint64_t>(grid::kFacePlacesPerBlock);
  const std::uint64_t first_place = std::uint64_t{inputs.blocks.first_block} * places_per_block;
  const std::uint64_t end_place = first_place + std::uint64_t{inputs.blocks.block_count} * places_per_block;
  for (std::uint64_t place = first_place; place < end_place; ++place) {
    FilledVelocitiesAtFace face_entries{};
    FilledVelocitiesAtFace solved_only_entries{};
    const grid::FacePlaceIndex face = {.value = static_cast<std::uint32_t>(place)};
    if (tables.face_piece_kinds[place] != grid::FacePieceKind::kNotAPiece) {
      const SidesAtFace& reaching_sides = sides_reaching[place];
      if (static_cast<int>(reaching_sides.count) > kMaxSidesAtFace) {
        // ParticlesToGrid never writes a third side: it fails kTooManySidesAtFace first.
        return std::unexpected(
            TransferFailure{
                .error = TransferError::kInternalFault,
                .face = face,
                .axis = grid::ToAxis(face),
                .magnitude = static_cast<double>(reaching_sides.count),
            }
        );
      }
      for (std::uint8_t side_entry = 0; side_entry < reaching_sides.count; ++side_entry) {
        TransferError error = TransferError::kNone;
        const FilledVelocity filled_velocity = ComputeFilledVelocity(
            tables,
            snapshot_arrays,
            solids,
            {.face = face, .side = reaching_sides.side[side_entry]},
            &error
        );
        if (error != TransferError::kNone) {
          return std::unexpected(TransferFailure{.error = error, .face = face, .axis = grid::ToAxis(face)});
        }
        face_entries.at_side[side_entry] = filled_velocity;
        if (was_solved != nullptr) {
          const FilledVelocity solved_only_velocity = ComputeSolvedOnlyEntry(
              tables,
              snapshot_arrays,
              solids,
              was_solved,
              {.face = face, .side = reaching_sides.side[side_entry]},
              &error
          );
          if (error != TransferError::kNone) {
            return std::unexpected(TransferFailure{.error = error, .face = face, .axis = grid::ToAxis(face)});
          }
          solved_only_entries.at_side[side_entry] = solved_only_velocity;
        }
      }
    }
    snapshot.filled.data()[place] = face_entries;
    if (was_solved != nullptr) {
      snapshot.filled_from_solved.data()[place] = solved_only_entries;
    }
  }
  return {};
}

}  // namespace

std::expected<void, TransferFailure>
// NOLINTNEXTLINE(misc-const-correctness): every stage of the module takes its working buffers mutably (design 04, 3).
SaveGridBeforeForces(const SaveGridInputs& inputs, GridSnapshot& before_forces, TransferBuffers& transfer_buffers) {
  // A failed call leaves the output invalid, so a later stage reports kWrongStageOrder.
  before_forces.step_try = 0;
  if (inputs.grid.run_on() != RunOn::kCpu || transfer_buffers.run_on() != RunOn::kCpu) {
    return std::unexpected(TransferFailure{.error = TransferError::kRunOnCallFailed});
  }

  // Step 1: check the inputs, in the order of the failures the header lists.
  const StageCall call = {.time = GridTime::kBeforeForces, .velocity_after_pressure = nullptr, .was_solved = nullptr};
  const std::expected<MaterialSetKey, TransferFailure> set_key = CheckCallInputs(inputs, before_forces, call);
  if (!set_key.has_value()) {
    return std::unexpected(set_key.error());
  }
  const grid::GridTables tables = inputs.grid.tables(RunOn::kCpu);

  // Step 2: the face values, the sides and the source flags, for every block, because a fill reads the border.
  ApplyFaceCopies(inputs, inputs.grid_from_particles.velocity.data(), nullptr, tables, before_forces);

  // Step 3: the entries of each face of the range.
  const SolidsAtFacesOnProcessor solids = ToSolidsAtFacesOnProcessor(inputs.solids);
  const std::expected<void, TransferFailure> fills_applied = ApplyFills(inputs, tables, solids, nullptr, before_forces);
  if (!fills_applied.has_value()) {
    return fills_applied;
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
    // NOLINTNEXTLINE(misc-const-correctness): every stage takes its working buffers mutably (design 04, 3).
    TransferBuffers& transfer_buffers
) {
  // A failed call leaves the output invalid, so a later stage reports kWrongStageOrder.
  after_pressure.step_try = 0;
  if (inputs.grid.run_on() != RunOn::kCpu || transfer_buffers.run_on() != RunOn::kCpu) {
    return std::unexpected(TransferFailure{.error = TransferError::kRunOnCallFailed});
  }

  // Step 1: check the inputs, in the order of the failures the header lists.
  const StageCall call = {
      .time = GridTime::kAfterPressure,
      .velocity_after_pressure = &velocity_after_pressure,
      .was_solved = was_solved,
  };
  const std::expected<MaterialSetKey, TransferFailure> set_key = CheckCallInputs(inputs, after_pressure, call);
  if (!set_key.has_value()) {
    return std::unexpected(set_key.error());
  }
  const grid::GridTables tables = inputs.grid.tables(RunOn::kCpu);
  const std::uint8_t* const solved_flags = was_solved == nullptr ? nullptr : was_solved->data();

  // Step 2: the solved velocities, the sides and the source flags, for every block, because a fill reads the border.
  ApplyFaceCopies(inputs, velocity_after_pressure.data(), solved_flags, tables, after_pressure);

  // Steps 3 and 4: the entries of each face of the range, from every source face and from solved source faces only.
  const SolidsAtFacesOnProcessor solids = ToSolidsAtFacesOnProcessor(inputs.solids);
  const std::expected<void, TransferFailure> fills_applied =
      ApplyFills(inputs, tables, solids, solved_flags, after_pressure);
  if (!fills_applied.has_value()) {
    return fills_applied;
  }

  // The output becomes valid only now: its key, its version and its try make it valid.
  after_pressure.material_set = *set_key;
  after_pressure.grid_version = inputs.grid.version();
  after_pressure.step_try = inputs.grid_from_particles.step_try;
  return {};
}

}  // namespace fluidity::transfer
