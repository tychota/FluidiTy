#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>

#include "fluidity/base/buffer.h"
#include "fluidity/base/mat3.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/stable_order.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/transfer/cells_from_particles.h"
#include "fluidity/viscosity/deformation_rate.h"
#include "fluidity/viscosity/failure_mapping.h"
#include "fluidity/viscosity/rate_point_build_steps.h"
#include "fluidity/viscosity/rate_point_steps.h"
#include "fluidity/viscosity/rate_points.h"
#include "fluidity/viscosity/viscosity_buffers.h"
#include "fluidity/viscosity/viscosity_error.h"
#include "fluidity/viscosity/viscous_solid_types.h"

#if defined(FLUIDITY_HAS_GPU)
#include "fluidity/base/run_on_call.h"
#include "fluidity/viscosity/rate_points_gpu.h"
#include "fluidity/viscosity/viscosity_status_record.h"
#endif

namespace fluidity::viscosity {
namespace {

// A failure of kind `error` with nothing to point at.
ViscosityFailure BuildFailure(ViscosityError error) {
  return {.error = error};
}

// Whether a grid value array is bound to the grid's version and block count.
template <typename Values>
bool IsBoundToGrid(const Values& values, const grid::StaggeredGrid& grid) {
  return values.grid_version().value == grid.version().value && values.block_count() == grid.counts().cell_blocks;
}

// Whether the geometry's arrays and the pointer to their step try, which BuildRatePoints reads, are all set.
bool HasGeometryArrays(const pressure::GeometrySnapshot& geometry) {
  return geometry.cells != nullptr && geometry.face_pieces != nullptr && geometry.cell_eighths != nullptr
      && geometry.face_piece_centres != nullptr && geometry.arrays_step_try != nullptr;
}

// Whether every array BuildRatePoints reads or writes lives on `run_on`, the processor of the buffers.
bool IsEveryArrayOnProcessor(
    RunOn run_on,
    const RatePointInputs& inputs,
    const transfer::CellsFromParticles& amounts,
    const ViscosityBuffers& buffers
) {
  const pressure::GeometrySnapshot& geometry = *inputs.geometry;
  return buffers.run_on() == run_on && inputs.grid->run_on() == run_on && geometry.cells->run_on() == run_on
      && geometry.face_pieces->run_on() == run_on && geometry.cell_eighths->run_on() == run_on
      && geometry.face_piece_centres->run_on() == run_on && amounts.current_volume.run_on() == run_on
      && amounts.ingredient_volume.run_on() == run_on
      && (inputs.face_inertia == nullptr || inputs.face_inertia->run_on() == run_on)
      && inputs.velocity_before_pressure->run_on() == run_on;
}

// Whether the ingredient viscosities are one finite, non-negative value per ingredient of the amounts.
bool AreIngredientViscositiesUsable(const RatePointInputs& inputs, const transfer::CellsFromParticles& amounts) {
  if (inputs.ingredient_viscosity.size() != amounts.ingredient_count) {
    return false;
  }
  return std::ranges::all_of(inputs.ingredient_viscosity, [](double viscosity) {
    return std::isfinite(viscosity) && viscosity >= 0.0;
  });
}

// Whether the slip lengths are empty, or one value for each solid with none negative or NaN.
bool AreSlipLengthsUsable(const RatePointInputs& inputs) {
  if (inputs.solid_slip_length.empty()) {
    return true;
  }
  if (inputs.solid_slip_length.size() != inputs.solids.size()) {
    return false;
  }
  return std::ranges::all_of(inputs.solid_slip_length, [](double slip_length) {
    return !std::isnan(slip_length) && slip_length >= 0.0;
  });
}

// The first problem with the material faces, else kNone: a face place outside the grid, a face mass that is not
// finite and above 0, a velocity that is not finite, a blocking_face_index that is neither kNoBlockingFace nor below
// the number of faces, a face with a blocking_face_index whose blocked_area is not finite and above 0 or whose
// coverage_volume_rate is not finite (the stretch points read both), or a face that does not come strictly after the
// one before it by (face place, material_set). The blocking faces of the equations are at most as many as the material
// faces that point at them, so an index at or above the number of faces points at none: this is the weak bound, and
// the joint solve holds the index to the number of blocking faces of its own list (CheckBlockingFacesHaveOneSource).
// The failure names the face place and, as the magnitude, the offending value.
ViscosityFailure CheckMaterialFaces(const RatePointInputs& inputs) {
  const std::uint64_t face_place_count =
      std::uint64_t{inputs.grid->counts().cell_blocks} * static_cast<std::uint64_t>(grid::kFacePlacesPerBlock);
  const std::span<const ViscousMaterialFace> faces = inputs.material_faces;
  for (std::size_t index = 0; index < faces.size(); ++index) {
    const ViscousMaterialFace& face = faces[index];
    const bool has_blocking_face = face.blocking_face_index != kNoBlockingFace;
    const bool is_blocking_face_listed = !has_blocking_face || face.blocking_face_index < faces.size();
    const bool is_blocked_area_usable = std::isfinite(face.blocked_area) && face.blocked_area > 0.0;
    double offending_value = 0.0;
    bool is_bad = true;
    if (face.face_piece_index.value >= face_place_count) {
      offending_value = static_cast<double>(face.face_piece_index.value);
    } else if (!std::isfinite(face.face_mass) || face.face_mass <= 0.0) {
      offending_value = face.face_mass;
    } else if (!std::isfinite(face.velocity_before_pressure)) {
      offending_value = face.velocity_before_pressure;
    } else if (!is_blocking_face_listed) {
      offending_value = static_cast<double>(face.blocking_face_index);
    } else if (has_blocking_face && !is_blocked_area_usable) {
      offending_value = face.blocked_area;
    } else if (has_blocking_face && !std::isfinite(face.coverage_volume_rate)) {
      offending_value = face.coverage_volume_rate;
    } else {
      is_bad = false;
    }
    if (!is_bad && index > 0) {
      const ViscousMaterialFace& previous = faces[index - 1];
      const bool is_after_previous = previous.face_piece_index.value < face.face_piece_index.value
          || (previous.face_piece_index.value == face.face_piece_index.value
              && previous.material_set < face.material_set);
      if (!is_after_previous) {
        is_bad = true;
        offending_value = static_cast<double>(face.face_piece_index.value);
      }
    }
    if (is_bad) {
      ViscosityFailure failure = BuildFailure(ViscosityError::kBadInput);
      failure.face_piece_index = face.face_piece_index;
      failure.magnitude = offending_value;
      return failure;
    }
  }
  return {};
}

// The first problem with a free solid's own values, else kNone: a mass that is not finite and above 0, an inertia or
// an origin that is not finite, or a solid_entry that is not an index of the solids. The failure's magnitude is the
// mass or the solid_entry; for an inertia or an origin that is not finite it is 0.
ViscosityFailure CheckFreeSolidValues(const FreeSolidForViscousSolve& solid, std::size_t solid_count) {
  const Mat3& inertia = solid.inertia_at_start;
  const Vec3& origin = solid.origin_at_start;
  ViscosityFailure failure = BuildFailure(ViscosityError::kBadInput);
  if (!std::isfinite(solid.mass) || solid.mass <= 0.0) {
    failure.magnitude = solid.mass;
    return failure;
  }
  const bool is_inertia_finite = std::isfinite(inertia.xx) && std::isfinite(inertia.xy) && std::isfinite(inertia.xz)
      && std::isfinite(inertia.yx) && std::isfinite(inertia.yy) && std::isfinite(inertia.yz)
      && std::isfinite(inertia.zx) && std::isfinite(inertia.zy) && std::isfinite(inertia.zz);
  const bool is_origin_finite = std::isfinite(origin.x) && std::isfinite(origin.y) && std::isfinite(origin.z);
  if (!is_inertia_finite || !is_origin_finite) {
    return failure;
  }
  if (solid.solid_entry >= solid_count) {
    failure.magnitude = static_cast<double>(solid.solid_entry);
    return failure;
  }
  return {};
}

// The first problem with the free solids and their motion before pressure, else kNone. Each solid passes
// CheckFreeSolidValues, names a contact solid that no earlier free solid names, and has slip length 0 when slip lengths
// are given (it sticks); the motion is 6 finite values for each solid. The failure's magnitude is the offending value
// when it is a number (the mass, the solid_entry, the slip length, the motion value), else the motion's size.
ViscosityFailure CheckFreeSolids(const RatePointInputs& inputs) {
  const std::size_t solid_count = inputs.solids.size();
  const std::span<const FreeSolidForViscousSolve> free_solids = inputs.free_solids;
  if (inputs.free_solid_motion_before_pressure.size() != 6 * free_solids.size()) {
    ViscosityFailure failure = BuildFailure(ViscosityError::kBadInput);
    failure.magnitude = static_cast<double>(inputs.free_solid_motion_before_pressure.size());
    return failure;
  }
  for (std::size_t index = 0; index < free_solids.size(); ++index) {
    const FreeSolidForViscousSolve& solid = free_solids[index];
    const ViscosityFailure value_failure = CheckFreeSolidValues(solid, solid_count);
    if (value_failure.error != ViscosityError::kNone) {
      return value_failure;
    }
    // Free solids are few, so comparing each with the ones before it costs nothing.
    for (std::size_t earlier = 0; earlier < index; ++earlier) {
      if (free_solids[earlier].solid_entry == solid.solid_entry) {
        ViscosityFailure failure = BuildFailure(ViscosityError::kBadInput);
        failure.magnitude = static_cast<double>(solid.solid_entry);
        return failure;
      }
    }
    if (!inputs.solid_slip_length.empty() && inputs.solid_slip_length[solid.solid_entry] != 0.0) {
      ViscosityFailure failure = BuildFailure(ViscosityError::kBadInput);
      failure.magnitude = inputs.solid_slip_length[solid.solid_entry];
      return failure;
    }
  }
  for (const double motion : inputs.free_solid_motion_before_pressure) {
    if (!std::isfinite(motion)) {
      ViscosityFailure failure = BuildFailure(ViscosityError::kBadInput);
      failure.magnitude = motion;
      return failure;
    }
  }
  return {};
}

// Writes the near faces and the free solids of `inputs` into the buffers' arrays, which the passes read (CPU buffers):
// for each material face its words (MaterialFaceWords), its velocity before pressure and its blocking face; for each
// free solid its mass block, [m I3, 0; 0, I] by matrix row (kFreeSolidBlockLength numbers), its motion before pressure
// and its solid_entry. The records are the steps the GPU build runs, ApplyMaterialFaceRecordAt and
// ApplyFreeSolidRecordAt.
void ApplyRecordsToBuffers(const RatePointInputs& inputs, ViscosityArrays& arrays) {
  static_assert(kFreeSolidBlockLength == kFreeSolidBlockEntryCount, "the steps write the buffers' block length");
  RatePointBuildCall call;
  call.inputs.records = {
      .material_faces = inputs.material_faces.data(),
      .material_face_count = static_cast<int>(inputs.material_faces.size()),
      .free_solids = inputs.free_solids.data(),
      .free_solid_count = static_cast<int>(inputs.free_solids.size()),
      .free_solid_motion_before_pressure = inputs.free_solid_motion_before_pressure.data(),
  };
  call.material_face_words = arrays.material_face_words.data();
  call.material_face_velocity_before_pressure = arrays.material_face_velocity_before_pressure.data();
  call.material_face_blocking_index = arrays.material_face_blocking_index.data();
  call.free_solid_blocks = arrays.free_solid_blocks.data();
  call.free_solid_entries = arrays.free_solid_entries.data();
  for (std::size_t index = 0; index < inputs.material_faces.size(); ++index) {
    ApplyMaterialFaceRecordAt(call, static_cast<std::uint32_t>(index));
  }
  for (std::size_t index = 0; index < inputs.free_solids.size(); ++index) {
    ApplyFreeSolidRecordAt(call, static_cast<std::uint32_t>(index));
  }
  constexpr auto kMotionValues = static_cast<std::size_t>(kFreeSolidMotionValues);
  for (std::size_t value = 0; value < inputs.free_solids.size() * kMotionValues; ++value) {
    arrays.free_solid_motion_before_pressure.data()[value] = inputs.free_solid_motion_before_pressure[value];
  }
}

// Whether the range lies inside the grid's blocks.
bool IsRangeInsideGrid(const RatePointInputs& inputs) {
  const std::uint64_t end_block =
      std::uint64_t{inputs.block_range.first_block} + std::uint64_t{inputs.block_range.block_count};
  return end_block <= inputs.grid->counts().cell_blocks;
}

// The first problem with the inputs that makes no sense of a value (null pointers, sizes, ranges, a step duration),
// else kNone. Reads no pointer of `inputs` or of the geometry before it has checked that pointer.
ViscosityFailure CheckValues(const RatePointInputs& inputs) {
  if (inputs.grid == nullptr || inputs.geometry == nullptr || !HasGeometryArrays(*inputs.geometry)) {
    return BuildFailure(ViscosityError::kBadInput);
  }
  if (inputs.velocity_before_pressure == nullptr) {
    return BuildFailure(ViscosityError::kBadInput);
  }
  if (inputs.cells_from_particles.size() != 1 || inputs.cells_from_particles[0] == nullptr) {
    return BuildFailure(ViscosityError::kBadInput);
  }
  if (!AreIngredientViscositiesUsable(inputs, *inputs.cells_from_particles[0]) || !AreSlipLengthsUsable(inputs)) {
    return BuildFailure(ViscosityError::kBadInput);
  }
  const ViscosityFailure free_solid_failure = CheckFreeSolids(inputs);
  if (free_solid_failure.error != ViscosityError::kNone) {
    return free_solid_failure;
  }
  if (!(inputs.step_duration > 0.0) || !std::isfinite(inputs.step_duration) || !IsRangeInsideGrid(inputs)) {
    return BuildFailure(ViscosityError::kBadInput);
  }
  const transfer::CellsFromParticles& amounts = *inputs.cells_from_particles[0];
  const std::uint64_t cell_place_count =
      std::uint64_t{inputs.grid->counts().cell_blocks} * static_cast<std::uint64_t>(grid::kCellPlacesPerBlock);
  if (amounts.ingredient_volume.size() < cell_place_count * amounts.ingredient_count) {
    return BuildFailure(ViscosityError::kBadInput);
  }
  return CheckMaterialFaces(inputs);
}

// The first problem with where the inputs live and which grid they were built for, else kNone.
ViscosityFailure CheckPlacesAndVersions(
    const RatePointInputs& inputs,
    const transfer::CellsFromParticles& amounts,
    const ViscosityBuffers& buffers
) {
  if (!IsEveryArrayOnProcessor(buffers.run_on(), inputs, amounts, buffers)) {
    return BuildFailure(ViscosityError::kRunOnCallFailed);
  }
  const grid::StaggeredGrid& grid = *inputs.grid;
  const pressure::GeometrySnapshot& geometry = *inputs.geometry;
  const bool is_geometry_of_grid = geometry.grid_version.value == grid.version().value
      && IsBoundToGrid(*geometry.cells, grid) && IsBoundToGrid(*geometry.face_pieces, grid)
      && IsBoundToGrid(*geometry.cell_eighths, grid) && IsBoundToGrid(*geometry.face_piece_centres, grid);
  const bool is_amounts_of_grid =
      amounts.grid_version.value == grid.version().value && IsBoundToGrid(amounts.current_volume, grid);
  const bool is_inertia_of_grid = inputs.face_inertia == nullptr || IsBoundToGrid(*inputs.face_inertia, grid);
  const bool is_velocity_of_grid = IsBoundToGrid(*inputs.velocity_before_pressure, grid);
  if (!is_geometry_of_grid || !is_amounts_of_grid || !is_inertia_of_grid || !is_velocity_of_grid) {
    return BuildFailure(ViscosityError::kWrongGridVersion);
  }
  return {};
}

// The first problem with the marks of the geometry and of the cell amounts, else kNone.
ViscosityFailure CheckMarks(const pressure::GeometrySnapshot& geometry, const transfer::CellsFromParticles& amounts) {
  const bool is_geometry_current = geometry.step_try != 0 && *geometry.arrays_step_try == geometry.step_try;
  const bool is_amounts_current = amounts.step_try != 0 && amounts.step_try == geometry.step_try;
  if (!is_geometry_current || !is_amounts_current) {
    return BuildFailure(ViscosityError::kWrongStageOrder);
  }
  return {};
}

// The first problem with the buffers being too small for the grid, else kNone.
ViscosityFailure CheckRoom(const RatePointInputs& inputs, const ViscosityBuffers& buffers) {
  const std::uint64_t cell_place_count =
      std::uint64_t{inputs.grid->counts().cell_blocks} * static_cast<std::uint64_t>(grid::kCellPlacesPerBlock);
  const std::uint64_t held_cell_places =
      std::uint64_t{buffers.arrays().cell_viscosity.max_cell_blocks()} * grid::kCellPlacesPerBlock;
  if (held_cell_places < cell_place_count) {
    return BuildBuffersTooSmall(cell_place_count, held_cell_places, {.value = grid::kNoIndex});
  }
  const std::uint64_t face_place_count =
      std::uint64_t{inputs.grid->counts().cell_blocks} * static_cast<std::uint64_t>(grid::kFacePlacesPerBlock);
  const std::uint64_t held_list_entries = buffers.arrays().first_use_of_face.size();
  const std::uint64_t needed_list_entries = face_place_count + inputs.material_faces.size() + 1;
  if (held_list_entries < needed_list_entries) {
    return BuildBuffersTooSmall(needed_list_entries, held_list_entries, {.value = grid::kNoIndex});
  }
  // The limits of the buffers' settings hold on both processors; on the GPU the copies of the spans are as large (and
  // the slip lengths, which are none or one for each solid, are as many as the solids).
  const ViscosityBufferSettings& settings = buffers.settings();
  if (inputs.solids.size() > settings.max_solids) {
    return BuildBuffersTooSmall(inputs.solids.size(), settings.max_solids, {.value = grid::kNoIndex});
  }
  if (inputs.material_faces.size() > settings.max_material_faces) {
    return BuildBuffersTooSmall(inputs.material_faces.size(), settings.max_material_faces, {.value = grid::kNoIndex});
  }
  if (inputs.free_solids.size() > settings.max_free_solids) {
    return BuildBuffersTooSmall(inputs.free_solids.size(), settings.max_free_solids, {.value = grid::kNoIndex});
  }
  if (inputs.ingredient_viscosity.size() > settings.max_ingredients) {
    return BuildBuffersTooSmall(
        inputs.ingredient_viscosity.size(),
        settings.max_ingredients,
        {.value = grid::kNoIndex}
    );
  }
  return {};
}

// The first and one past the last cell place of the blocks of the range.
struct PlaceRange {
  std::uint32_t first_place = 0;
  std::uint32_t end_place = 0;
};

PlaceRange FindPlaceRange(const RatePointInputs& inputs) {
  const std::uint32_t first_place =
      inputs.block_range.first_block * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  const std::uint32_t end_place =
      first_place + (inputs.block_range.block_count * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock));
  return {.first_place = first_place, .end_place = end_place};
}

// The arrays of `inputs` that a build reads and that the caller's spans hold: on the CPU the spans' own memory, on the
// GPU the GPU copies the GPU half makes of them. A null slip length array means every solid has slip length 0.
struct SpanArrays {
  const contact::Solid* solids = nullptr;
  const double* solid_slip_length = nullptr;
  const double* ingredient_viscosity = nullptr;
};

// The arrays the build reads from the spans of `inputs`, on the CPU.
SpanArrays ToCpuSpanArrays(const RatePointInputs& inputs) {
  return {
      .solids = inputs.solids.data(),
      .solid_slip_length = inputs.solid_slip_length.empty() ? nullptr : inputs.solid_slip_length.data(),
      .ingredient_viscosity = inputs.ingredient_viscosity.data(),
  };
}

// The arrays the viscosity of a cell is computed from.
CellAmountsOnProcessor ToCellAmounts(const SpanArrays& span_arrays, const transfer::CellsFromParticles& amounts) {
  return {
      .current_volume = amounts.current_volume.data(),
      .ingredient_volume = amounts.ingredient_volume.data(),
      .ingredient_viscosity = span_arrays.ingredient_viscosity,
      .ingredient_count = static_cast<int>(amounts.ingredient_count),
  };
}

// Writes cell_viscosity for every place of the blocks of the range (step 3). Gives the failure of the first cell that
// has one. The border cells around the range are not written: the edge shear points compute their viscosity from the
// same amounts (FindEdgeCellViscosity).
ViscosityFailure ApplyCellViscosity(
    const RatePointInputs& inputs,
    const transfer::CellsFromParticles& amounts,
    ViscosityBuffers& buffers
) {
  const grid::GridTables tables = inputs.grid->tables(RunOn::kCpu);
  const pressure::CellGeometry* cell_geometries = inputs.geometry->cells->data();
  const CellAmountsOnProcessor cell_amounts = ToCellAmounts(ToCpuSpanArrays(inputs), amounts);
  double* cell_viscosity = buffers.arrays().cell_viscosity.data();
  const PlaceRange places = FindPlaceRange(inputs);
  for (std::uint32_t place = places.first_place; place < places.end_place; ++place) {
    const grid::CellPlaceIndex cell{.value = place};
    const bool has_liquid =
        tables.cell_states[place] == grid::CellState::kActive && cell_geometries[place].filled_volume > 0.0;
    if (!has_liquid) {
      cell_viscosity[place] = 0.0;
      continue;
    }
    const CellViscosityResult result = ComputeCellViscosity(tables, cell, cell_amounts);
    if (result.item.error != ViscosityError::kNone) {
      return ToItemFailure(result.item, cell);
    }
    cell_viscosity[place] = result.viscosity;
  }
  return {};
}

// How many rate points and coefficients the passes wrote so far.
struct WrittenCounts {
  std::int32_t point_count = 0;
  std::int32_t coefficient_count = 0;
};

// What the edge shear steps read on `run_on`: the geometry, the cell viscosity of the range, the cell amounts for the
// border cells, the face inertia, the solids of `span_arrays` and the velocity before pressure.
EdgeShearInputs ToEdgeShearInputs(
    RunOn run_on,
    const RatePointInputs& inputs,
    const transfer::CellsFromParticles& amounts,
    const ViscosityBuffers& buffers,
    const SpanArrays& span_arrays,
    const SolidRecordInputs& records
) {
  const PlaceRange places = FindPlaceRange(inputs);
  return {
      .tables = inputs.grid->tables(run_on),
      .geometry = pressure::ToGeometrySnapshotOnProcessor(*inputs.geometry),
      .cell_viscosity = buffers.arrays().cell_viscosity.data(),
      .amounts = ToCellAmounts(span_arrays, amounts),
      .first_place = places.first_place,
      .end_place = places.end_place,
      .face_inertia = inputs.face_inertia == nullptr ? nullptr : inputs.face_inertia->data(),
      .solids = span_arrays.solids,
      .solid_slip_length = span_arrays.solid_slip_length,
      .solid_count = static_cast<int>(inputs.solids.size()),
      .velocity_before_pressure = inputs.velocity_before_pressure->data(),
      .records = records,
  };
}

// The near faces and free solids of `inputs` as the CPU steps read them: the spans' own memory.
SolidRecordInputs ToCpuSolidRecords(const RatePointInputs& inputs) {
  return {
      .material_faces = inputs.material_faces.data(),
      .material_face_count = static_cast<int>(inputs.material_faces.size()),
      .free_solids = inputs.free_solids.data(),
      .free_solid_count = static_cast<int>(inputs.free_solids.size()),
      .free_solid_motion_before_pressure = inputs.free_solid_motion_before_pressure.data(),
  };
}

// Writes the points built by one cell after its stretch points: `built` holds `point_count` entries, each with a
// `point` and its `coefficients`; the coefficients go to the next free places of the coefficient array.
template <typename BuiltPoint>
void WriteCellPoints(const BuiltPoint* built, int point_count, ViscosityArrays& arrays, WrittenCounts& written) {
  auto next_point = static_cast<std::uint32_t>(written.point_count);
  WriteBuiltPoints(
      built,
      point_count,
      arrays.points.data(),
      arrays.coefficients.data(),
      next_point,
      written.coefficient_count,
      arrays.solid_index_of_point.data(),
      arrays.solid_point_coefficients.data()
  );
  written.point_count = static_cast<std::int32_t>(next_point);
}

// What the item kinds that fail without ending step 4 held: the first failure of the edge shear points and of the
// fitted points, each by the smallest cell.
struct HeldFailures {
  ViscosityFailure shear;
  ViscosityFailure fitted;
};

// Keeps the first failure `item` of a kind of item in `held_failure` (the earlier cell's stays) and drops the points of
// that kind from `cell_points`, which then count none.
template <typename CellPoints>
void HoldFirstFailure(
    const RatePointItemResult& item,
    grid::CellPlaceIndex cell,
    ViscosityFailure& held_failure,
    CellPoints& cell_points
) {
  if (item.error == ViscosityError::kNone) {
    return;
  }
  if (held_failure.error == ViscosityError::kNone) {
    held_failure = ToItemFailure(item, cell);
  }
  cell_points.point_count = 0;
  cell_points.coefficient_count = 0;
}

// What one cell adds to the points and the coefficients written so far.
struct CellPointCounts {
  std::uint64_t point_count = 0;
  std::uint64_t coefficient_count = 0;
};

// The failure when the points and coefficients of `cell`, `added`, do not fit after the `written` ones in the arrays
// of `point_room` and `coefficient_room` entries, else none.
ViscosityFailure CheckPointRoom(
    const WrittenCounts& written,
    const CellPointCounts& added,
    const ViscosityArrays& arrays,
    grid::CellPlaceIndex cell
) {
  const std::uint64_t points_needed =
      std::uint64_t{static_cast<std::uint32_t>(written.point_count)} + added.point_count;
  if (points_needed > arrays.points.size()) {
    return BuildBuffersTooSmall(points_needed, arrays.points.size(), cell);
  }
  const std::uint64_t coefficients_needed =
      std::uint64_t{static_cast<std::uint32_t>(written.coefficient_count)} + added.coefficient_count;
  if (coefficients_needed > arrays.coefficients.size()) {
    return BuildBuffersTooSmall(coefficients_needed, arrays.coefficients.size(), cell);
  }
  return {};
}

// Writes the three stretch points of the active cell at `cell` with liquid after the points written so far, and gives
// the faces of those points that have no face inertia their value. Gives the failure of the item, else none.
ViscosityFailure ApplyStretchPointsOfCell(
    const EdgeShearInputs& step_inputs,
    grid::CellPlaceIndex cell,
    ViscosityArrays& arrays,
    WrittenCounts& written
) {
  DeformationRatePoint* stretch_points = arrays.points.data() + written.point_count;
  std::array<PointSolid, 3> stretch_solids{};
  const StretchPointOutputs outputs = {
      .points = stretch_points,
      .coefficients = arrays.coefficients.data(),
      .first_coefficient = written.coefficient_count,
      .solids = stretch_solids.data(),
  };
  RatePointItemResult item =
      BuildStretchPointsOfCell(step_inputs, cell, arrays.cell_viscosity.data()[cell.value], outputs);
  if (item.error == ViscosityError::kNone) {
    item = ApplyGivenStretchFaces(step_inputs, stretch_points, arrays.coefficients.data());
  }
  if (item.error != ViscosityError::kNone) {
    return ToItemFailure(item, cell);
  }
  for (std::size_t stretch = 0; stretch < stretch_solids.size(); ++stretch) {
    const std::size_t point_index = static_cast<std::size_t>(written.point_count) + stretch;
    arrays.solid_index_of_point.data()[point_index] = stretch_solids[stretch].solid_index;
    for (int value = 0; value < kSolidCoefficientCount; ++value) {
      arrays.solid_point_coefficients.data()[(point_index * kSolidCoefficientCount) + value] =
          stretch_solids[stretch].coefficients[value];
    }
  }
  written.point_count += 3;
  written.coefficient_count += ComputeStretchCoefficientCount(step_inputs, cell);
  return {};
}

// Writes the points of every active cell of the blocks of the range (step 4), each cell's run in this order: its three
// stretch points (when it holds liquid, with its given faces), the edge shear points it builds, then its fitted shear
// points. Items are reported by kind and then by cell: a stretch failure ends the pass at once; the first edge shear
// failure and the first fitted failure are held in `held` and reported by the caller, in that order, once the pass is
// done. A cell whose points do not fit ends the pass at once with kBuffersTooSmall, which comes before a failure held
// from an earlier cell. A cell whose shear or fitted points fail counts none of that kind. `written` gets the counts.
ViscosityFailure ApplyPoints(
    const RatePointInputs& inputs,
    const transfer::CellsFromParticles& amounts,
    ViscosityBuffers& buffers,
    WrittenCounts& written,
    HeldFailures& held
) {
  const EdgeShearInputs step_inputs =
      ToEdgeShearInputs(RunOn::kCpu, inputs, amounts, buffers, ToCpuSpanArrays(inputs), ToCpuSolidRecords(inputs));
  ViscosityArrays& arrays = buffers.arrays();
  const PlaceRange places = FindPlaceRange(inputs);
  CellShearPoints cell_shear_points;
  CellFittedPoints cell_fitted_points;
  // The first point of each block: no point before the range, the running count at the start of each block of the
  // range, and the total from the end of the range on (written after the loop).
  const std::uint32_t first_block = inputs.block_range.first_block;
  for (std::uint32_t block = 0; block <= first_block; ++block) {
    arrays.first_point_of_block.data()[block] = 0;
  }
  for (std::uint32_t place = places.first_place; place < places.end_place; ++place) {
    if (place % static_cast<std::uint32_t>(grid::kCellPlacesPerBlock) == 0) {
      arrays.first_point_of_block.data()[place / static_cast<std::uint32_t>(grid::kCellPlacesPerBlock)] =
          static_cast<std::uint32_t>(written.point_count);
    }
    if (step_inputs.tables.cell_states[place] != grid::CellState::kActive) {
      continue;
    }
    const grid::CellPlaceIndex cell{.value = place};
    const bool has_liquid = step_inputs.geometry.cells[place].filled_volume > 0.0;
    HoldFirstFailure(BuildShearPointsOfCell(step_inputs, cell, cell_shear_points), cell, held.shear, cell_shear_points);
    HoldFirstFailure(
        BuildFittedPointsOfCell(step_inputs, cell, cell_fitted_points),
        cell,
        held.fitted,
        cell_fitted_points
    );
    const CellPointCounts added = {
        .point_count = static_cast<std::uint64_t>(has_liquid ? 3 : 0)
            + static_cast<std::uint64_t>(cell_shear_points.point_count)
            + static_cast<std::uint64_t>(cell_fitted_points.point_count),
        .coefficient_count =
            static_cast<std::uint64_t>(has_liquid ? ComputeStretchCoefficientCount(step_inputs, cell) : 0)
            + static_cast<std::uint64_t>(cell_shear_points.coefficient_count)
            + static_cast<std::uint64_t>(cell_fitted_points.coefficient_count),
    };
    const ViscosityFailure room_failure = CheckPointRoom(written, added, arrays, cell);
    if (room_failure.error != ViscosityError::kNone) {
      return room_failure;
    }
    if (has_liquid) {
      const ViscosityFailure stretch_failure = ApplyStretchPointsOfCell(step_inputs, cell, arrays, written);
      if (stretch_failure.error != ViscosityError::kNone) {
        return stretch_failure;
      }
    }
    WriteCellPoints(cell_shear_points.points, cell_shear_points.point_count, arrays, written);
    WriteCellPoints(cell_fitted_points.points, cell_fitted_points.point_count, arrays, written);
  }
  const std::uint32_t end_block = first_block + inputs.block_range.block_count;
  for (std::uint32_t block = end_block; block <= inputs.grid->counts().cell_blocks; ++block) {
    arrays.first_point_of_block.data()[block] = static_cast<std::uint32_t>(written.point_count);
  }
  return {};
}

// Scales the stored coefficients of every written rate point by sqrt(step_duration x point_weight) (step 5). Gives the
// failure of the first point whose scaled coefficient is not finite, blamed on the point's cell.
ViscosityFailure
ApplyCoefficientScales(const RatePointInputs& inputs, ViscosityBuffers& buffers, const WrittenCounts& written) {
  const grid::GridTables tables = inputs.grid->tables(RunOn::kCpu);
  ViscosityArrays& arrays = buffers.arrays();
  // The step the GPU build runs for each point: it scales the point's coefficients and its stored solid coefficients R
  // by the same factor, so the CPU calls it rather than repeating the loops.
  RatePointBuildCall call;
  call.step_duration = inputs.step_duration;
  call.points = arrays.points.data();
  call.coefficients = arrays.coefficients.data();
  call.solid_point_coefficients = arrays.solid_point_coefficients.data();
  for (std::int32_t point_number = 0; point_number < written.point_count; ++point_number) {
    const RatePointItemResult item = ApplyCoefficientScaleAt(call, static_cast<std::uint32_t>(point_number));
    if (item.error != ViscosityError::kNone) {
      return ToItemFailure(item, grid::FindCellPlace(tables, arrays.points.data()[point_number].cell));
    }
  }
  return {};
}

// Builds the list of rate points by face (step 4): for each face place of the grid, its uses in ascending rate point
// index. Gives the failure of the grouping, which cannot happen with the room the buffers were built for.
ViscosityFailure
ApplyListByFace(const RatePointInputs& inputs, ViscosityBuffers& buffers, const WrittenCounts& written) {
  ViscosityArrays& arrays = buffers.arrays();
  if (!arrays.order_buffers.has_value()) {
    return BuildFailure(ViscosityError::kInternalFault);
  }
  const auto item_count = static_cast<std::size_t>(written.coefficient_count);
  const auto face_place_count = static_cast<std::uint32_t>(
      std::uint64_t{inputs.grid->counts().cell_blocks} * static_cast<std::uint64_t>(grid::kFacePlacesPerBlock)
  );
  const auto destination_count = static_cast<std::uint32_t>(face_place_count + inputs.material_faces.size());
  for (std::size_t coefficient = 0; coefficient < item_count; ++coefficient) {
    const std::uint32_t named = arrays.coefficients.data()[coefficient].face_piece_index.value;
    // A material unknown (kFirstMaterialUnknown + m) is destination face_place_count + m, after the face places.
    arrays.grouping_destination.data()[coefficient] =
        named >= kFirstMaterialUnknown ? face_place_count + (named - kFirstMaterialUnknown) : named;
  }
  const std::expected<void, BufferError> grouped = BuildGroupsByDestination(
      arrays.grouping_destination,
      item_count,
      destination_count,
      arrays.first_use_of_face,
      arrays.grouping_item_order,
      *arrays.order_buffers
  );
  if (!grouped.has_value()) {
    return BuildFailure(ViscosityError::kInternalFault);
  }
  for (std::size_t use = 0; use < item_count; ++use) {
    const std::uint32_t coefficient_index = arrays.grouping_item_order.data()[use];
    const std::uint32_t point_index = FindPointOfCoefficient(
        arrays.points.data(),
        static_cast<std::uint32_t>(written.point_count),
        static_cast<std::int32_t>(coefficient_index)
    );
    arrays.point_uses.data()[use] = {
        .point_index = point_index,
        .coefficient = arrays.coefficients.data()[coefficient_index].coefficient,
    };
  }
  return {};
}

// Writes cell_viscosity and the points of the blocks of the range on the CPU, then the list by face (steps 3 to 5, the
// CPU form). Gives the counts written, or the first failure in the order of Fails.
std::expected<WrittenCounts, ViscosityFailure> BuildPointsOnCpu(
    const RatePointInputs& inputs,
    const transfer::CellsFromParticles& amounts,
    ViscosityBuffers& buffers
) {
  // Step 3: the viscosity of every cell of the range, all cells before any stretch point.
  ViscosityFailure problem = ApplyCellViscosity(inputs, amounts, buffers);
  if (problem.error != ViscosityError::kNone) {
    return std::unexpected(problem);
  }

  // Step 4: the points of every cell in order, stretch, edge shear and fitted. The failures come by item kind: a
  // stretch failure or too little room at once, then the first edge shear failure, then the first fitted failure.
  WrittenCounts written;
  HeldFailures held;
  problem = ApplyPoints(inputs, amounts, buffers, written, held);
  if (problem.error != ViscosityError::kNone) {
    return std::unexpected(problem);
  }
  if (held.shear.error != ViscosityError::kNone) {
    return std::unexpected(held.shear);
  }
  if (held.fitted.error != ViscosityError::kNone) {
    return std::unexpected(held.fitted);
  }

  // Step 5: every stored coefficient is scaled by sqrt(step duration x weight), and the list by face is built from the
  // scaled values, so both lists hold the same numbers.
  problem = ApplyCoefficientScales(inputs, buffers, written);
  if (problem.error != ViscosityError::kNone) {
    return std::unexpected(problem);
  }
  problem = ApplyListByFace(inputs, buffers, written);
  if (problem.error != ViscosityError::kNone) {
    return std::unexpected(problem);
  }
  return written;
}

#if defined(FLUIDITY_HAS_GPU)

// For this file only: the failure of a GPU call that did not end as kDone. A launch asks for no memory, so no bytes are
// asked.
ViscosityFailure ToGpuFailure(RunOnCallStatus status) {
  return ToViscosityFailure(ToBufferError(status), 0);
}

// For this file only: writes `values` to the first entries of the buffers' GPU array `array`, whose room the caller
// has checked (CheckRoom). The copy asks for no memory; the failure names the bytes copied when it fails.
template <BufferValue Value>
ViscosityFailure WriteInputToGpu(std::span<const Value> values, Buffer<Value>& array) {
  if (values.empty()) {
    return {};
  }
  const std::expected<void, BufferError> written = WriteBuffer<Value>(values, array, 0);
  if (!written.has_value()) {
    return ToViscosityFailure(written.error(), values.size_bytes());
  }
  return {};
}

// For this file only: writes the solids, their slip lengths, the ingredient viscosities, the near faces, the free
// solids and their motion before pressure of `inputs` to the buffers' GPU arrays, which the steps read.
ViscosityFailure WriteInputsToGpu(const RatePointInputs& inputs, ViscosityArrays& arrays) {
  ViscosityFailure problem = WriteInputToGpu<contact::Solid>(inputs.solids, arrays.input_solids);
  if (problem.error != ViscosityError::kNone) {
    return problem;
  }
  problem = WriteInputToGpu<double>(inputs.solid_slip_length, arrays.input_solid_slip_length);
  if (problem.error != ViscosityError::kNone) {
    return problem;
  }
  problem = WriteInputToGpu<ViscousMaterialFace>(inputs.material_faces, arrays.input_material_faces);
  if (problem.error != ViscosityError::kNone) {
    return problem;
  }
  problem = WriteInputToGpu<FreeSolidForViscousSolve>(inputs.free_solids, arrays.input_free_solids);
  if (problem.error != ViscosityError::kNone) {
    return problem;
  }
  problem = WriteInputToGpu<double>(inputs.free_solid_motion_before_pressure, arrays.free_solid_motion_before_pressure);
  if (problem.error != ViscosityError::kNone) {
    return problem;
  }
  return WriteInputToGpu<double>(inputs.ingredient_viscosity, arrays.input_ingredient_viscosity);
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
// item offered a key. The smallest key is the CPU build's first failure, since the key orders by pass, then place. The
// key kInternalFaultFailureKey is the fault; a key that no item holds leaves the fault the record's writer found.
ViscosityFailure
FindFailureOfLaunches(const RatePointBuildCall& call, std::uint32_t point_count, ViscosityArrays& arrays) {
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
  const RunOnCallStatus written =
      WriteRatePointFailureOnGpu(call, point_count, failure_key, arrays.status_record.data());
  if (written != RunOnCallStatus::kDone) {
    return ToGpuFailure(written);
  }
  const std::expected<ViscosityStatusRecord, ViscosityFailure> again = ReadStatusRecord(arrays);
  if (!again.has_value()) {
    return again.error();
  }
  if (again->failure.error == ViscosityError::kNone) {
    return BuildFailure(ViscosityError::kInternalFault);
  }
  return again->failure;
}

// For this file only: the array that ApplyPrefixSum scans. `count` entries are summed, and `values` holds count + 1;
// `held_count` is the number of entries of the array the scan is for, which the failure names.
struct PrefixSumTarget {
  Buffer<std::uint32_t>& values;
  std::size_t count;
  std::size_t held_count;
};

// For this file only: the exclusive prefix sum, in place, over the first `target.count` entries of `target.values`
// (which holds count + 1), as the failure of the call when it fails. The sizes the scan checks hold here (CheckRoom,
// and the order buffers hold at least as many entries as the grid has face places), so its kSizeMismatch means a total
// above 2^32 - 1: more points or coefficients than any buffer holds, which the CPU form reports as kBuffersTooSmall
// too. Its magnitude is 2^32, the least total that overflows, and its limit the `held_count` entries of the array the
// scan is for.
ViscosityFailure ApplyPrefixSum(const PrefixSumTarget& target, OrderBuffers& order_buffers) {
  Buffer<std::uint32_t>& values = target.values;
  const std::expected<void, BufferError> summed =
      ComputeExclusivePrefixSum(values, target.count, values, order_buffers);
  if (summed.has_value()) {
    return {};
  }
  if (summed.error() == BufferError::kSizeMismatch) {
    return BuildBuffersTooSmall(std::uint64_t{1} << 32U, target.held_count, {.value = grid::kNoIndex});
  }
  return ToViscosityFailure(summed.error(), 0);
}

// For this file only: reads entry `index` of a GPU buffer of 32-bit values.
std::expected<std::uint32_t, ViscosityFailure> ReadGpuValue(const Buffer<std::uint32_t>& values, std::size_t index) {
  std::uint32_t on_cpu = 0;
  const std::expected<void, BufferError> read = ReadBuffer<std::uint32_t>(values, index, std::span(&on_cpu, 1));
  if (!read.has_value()) {
    return std::unexpected(ToViscosityFailure(read.error(), sizeof(std::uint32_t)));
  }
  return on_cpu;
}

// For this file only: the call of the launches, over the arrays of the buffers, including their copies of the spans.
RatePointBuildCall
ToGpuCall(const RatePointInputs& inputs, const transfer::CellsFromParticles& amounts, ViscosityBuffers& buffers) {
  ViscosityArrays& arrays = buffers.arrays();
  const SpanArrays span_arrays = {
      .solids = arrays.input_solids.data(),
      .solid_slip_length = inputs.solid_slip_length.empty() ? nullptr : arrays.input_solid_slip_length.data(),
      .ingredient_viscosity = arrays.input_ingredient_viscosity.data(),
  };
  RatePointBuildCall call;
  const SolidRecordInputs records = {
      .material_faces = inputs.material_faces.empty() ? nullptr : arrays.input_material_faces.data(),
      .material_face_count = static_cast<int>(inputs.material_faces.size()),
      .free_solids = inputs.free_solids.empty() ? nullptr : arrays.input_free_solids.data(),
      .free_solid_count = static_cast<int>(inputs.free_solids.size()),
      .free_solid_motion_before_pressure =
          inputs.free_solids.empty() ? nullptr : arrays.free_solid_motion_before_pressure.data(),
  };
  call.inputs = ToEdgeShearInputs(RunOn::kGpu, inputs, amounts, buffers, span_arrays, records);
  call.cell_viscosity = arrays.cell_viscosity.data();
  call.step_duration = inputs.step_duration;
  call.points = arrays.points.data();
  call.max_point_count = static_cast<std::uint32_t>(arrays.points.size());
  call.coefficients = arrays.coefficients.data();
  call.max_coefficient_count = static_cast<std::uint32_t>(arrays.coefficients.size());
  call.point_uses = arrays.point_uses.data();
  call.grouping_destination = arrays.grouping_destination.data();
  call.grouping_item_order = arrays.grouping_item_order.data();
  call.first_point_of_cell = arrays.first_point_of_cell.data();
  call.first_coefficient_of_cell = arrays.first_coefficient_of_cell.data();
  call.first_point_of_block = arrays.first_point_of_block.data();
  call.solid_index_of_point = arrays.solid_index_of_point.data();
  call.solid_point_coefficients = arrays.solid_point_coefficients.data();
  call.material_face_words = arrays.material_face_words.data();
  call.material_face_velocity_before_pressure = arrays.material_face_velocity_before_pressure.data();
  call.material_face_blocking_index = arrays.material_face_blocking_index.data();
  call.free_solid_blocks = arrays.free_solid_blocks.data();
  call.free_solid_entries = arrays.free_solid_entries.data();
  call.failure_scratch = arrays.failure_scratch.data();
  call.failure_scratch_count = static_cast<std::uint32_t>(arrays.failure_scratch.size());
  return call;
}

// For this file only: steps 3 to 5 of BuildRatePoints on the GPU. One thread for each cell place builds the viscosity,
// counts its points (the count pass), a scan gives every cell its first point and first coefficient, and a second
// launch writes them (the write pass); one thread for each rate point scales its coefficients; base's grouping builds
// the list by face. The failure of the first launch that found one is the smallest key of the status record, read
// after each stage, so it is the failure of the CPU form (the passes of viscosity/rate_point_build_steps.h are in the
// CPU's order).
std::expected<WrittenCounts, ViscosityFailure> BuildPointsOnGpu(
    const RatePointInputs& inputs,
    const transfer::CellsFromParticles& amounts,
    ViscosityBuffers& buffers
) {
  ViscosityArrays& arrays = buffers.arrays();
  if (!arrays.order_buffers.has_value()) {
    return std::unexpected(BuildFailure(ViscosityError::kInternalFault));
  }
  // Step 1: the spans go into the buffers' GPU arrays (no allocation), then the call and the status record.
  ViscosityFailure problem = WriteInputsToGpu(inputs, arrays);
  if (problem.error != ViscosityError::kNone) {
    return std::unexpected(problem);
  }
  const RatePointBuildCall call = ToGpuCall(inputs, amounts, buffers);
  ViscosityStatusRecord* record = arrays.status_record.data();
  if (const RunOnCallStatus reset = ResetRatePointStatusOnGpu(record); reset != RunOnCallStatus::kDone) {
    return std::unexpected(ToGpuFailure(reset));
  }

  // The records of the near faces and the free solids, which the points and the later stages read.
  if (const RunOnCallStatus launched =
          WriteMaterialFaceRecordsOnGpu(call, static_cast<std::uint32_t>(inputs.material_faces.size()));
      launched != RunOnCallStatus::kDone) {
    return std::unexpected(ToGpuFailure(launched));
  }
  if (const RunOnCallStatus launched =
          WriteFreeSolidRecordsOnGpu(call, static_cast<std::uint32_t>(inputs.free_solids.size()));
      launched != RunOnCallStatus::kDone) {
    return std::unexpected(ToGpuFailure(launched));
  }

  // Step 2: the viscosity of every cell of the range (step 3 of BuildRatePoints), then the count pass.
  if (const RunOnCallStatus launched = ApplyCellViscosityOnGpu(call, record); launched != RunOnCallStatus::kDone) {
    return std::unexpected(ToGpuFailure(launched));
  }
  if (const RunOnCallStatus launched = CountPointsOnGpu(call, record); launched != RunOnCallStatus::kDone) {
    return std::unexpected(ToGpuFailure(launched));
  }

  // Step 3: the scan, the totals, the write pass and the first point of each block. The totals are read at the end of
  // the scan; the failures of the passes so far are the smallest key, read once the write pass has run, because a cell
  // that fails the room check writes nothing and a stretch failure is found there.
  const std::size_t range_cell_count = ComputeRangeCellCount(call);
  problem = ApplyPrefixSum(
      {.values = arrays.first_point_of_cell, .count = range_cell_count, .held_count = arrays.points.size()},
      *arrays.order_buffers
  );
  if (problem.error != ViscosityError::kNone) {
    return std::unexpected(problem);
  }
  problem = ApplyPrefixSum(
      {
          .values = arrays.first_coefficient_of_cell,
          .count = range_cell_count,
          .held_count = arrays.coefficients.size(),
      },
      *arrays.order_buffers
  );
  if (problem.error != ViscosityError::kNone) {
    return std::unexpected(problem);
  }
  if (const RunOnCallStatus launched = WritePointsOnGpu(call, record); launched != RunOnCallStatus::kDone) {
    return std::unexpected(ToGpuFailure(launched));
  }
  const std::uint32_t grid_block_count = inputs.grid->counts().cell_blocks;
  if (const RunOnCallStatus launched = WriteFirstPointOfBlockOnGpu(call, grid_block_count);
      launched != RunOnCallStatus::kDone) {
    return std::unexpected(ToGpuFailure(launched));
  }
  const std::expected<std::uint32_t, ViscosityFailure> point_total =
      ReadGpuValue(arrays.first_point_of_cell, range_cell_count);
  const std::expected<std::uint32_t, ViscosityFailure> coefficient_total =
      ReadGpuValue(arrays.first_coefficient_of_cell, range_cell_count);
  if (!point_total.has_value()) {
    return std::unexpected(point_total.error());
  }
  if (!coefficient_total.has_value()) {
    return std::unexpected(coefficient_total.error());
  }
  problem = FindFailureOfLaunches(call, *point_total, arrays);
  if (problem.error != ViscosityError::kNone) {
    return std::unexpected(problem);
  }

  // Step 4: the scale of every coefficient, then the list by face (step 5 of BuildRatePoints). A failure of the scale
  // is read before the grouping.
  if (const RunOnCallStatus launched = ScaleCoefficientsOnGpu(call, *point_total, record);
      launched != RunOnCallStatus::kDone) {
    return std::unexpected(ToGpuFailure(launched));
  }
  problem = FindFailureOfLaunches(call, *point_total, arrays);
  if (problem.error != ViscosityError::kNone) {
    return std::unexpected(problem);
  }
  if (const RunOnCallStatus launched = WriteGroupingDestinationOnGpu(call, *coefficient_total);
      launched != RunOnCallStatus::kDone) {
    return std::unexpected(ToGpuFailure(launched));
  }
  // A material unknown is destination face_place_count + m, after the face places (ApplyGroupingDestinationAt).
  const auto destination_count = static_cast<std::uint32_t>(
      (std::uint64_t{grid_block_count} * static_cast<std::uint64_t>(grid::kFacePlacesPerBlock))
      + inputs.material_faces.size()
  );
  const std::expected<void, BufferError> grouped = BuildGroupsByDestination(
      arrays.grouping_destination,
      *coefficient_total,
      destination_count,
      arrays.first_use_of_face,
      arrays.grouping_item_order,
      *arrays.order_buffers
  );
  if (!grouped.has_value()) {
    return std::unexpected(BuildFailure(ViscosityError::kInternalFault));
  }
  if (const RunOnCallStatus launched = WritePointUsesOnGpu(call, *point_total, *coefficient_total);
      launched != RunOnCallStatus::kDone) {
    return std::unexpected(ToGpuFailure(launched));
  }
  // The read waits for the launches, so a failure of the last ones is found here.
  problem = FindFailureOfLaunches(call, *point_total, arrays);
  if (problem.error != ViscosityError::kNone) {
    return std::unexpected(problem);
  }
  return WrittenCounts{
      .point_count = static_cast<std::int32_t>(*point_total),
      .coefficient_count = static_cast<std::int32_t>(*coefficient_total),
  };
}

#else

// For this file only: a build without GPU code holds no buffers on the GPU, so this is not reached with real inputs.
std::expected<WrittenCounts, ViscosityFailure> BuildPointsOnGpu(
    const RatePointInputs& /*inputs*/,
    const transfer::CellsFromParticles& /*amounts*/,
    ViscosityBuffers& /*buffers*/
) {
  return std::unexpected(BuildFailure(ViscosityError::kRunOnCallFailed));
}

#endif  // defined(FLUIDITY_HAS_GPU)

}  // namespace

#if defined(FLUIDITY_HAS_GPU)
ViscosityFailure ApplyRatePointPrefixSumForTest(
    Buffer<std::uint32_t>& values,
    std::size_t count,
    std::size_t held_count,
    ViscosityBuffers& buffers
) {
  ViscosityArrays& arrays = buffers.arrays();
  if (!arrays.order_buffers.has_value()) {
    return BuildFailure(ViscosityError::kInternalFault);
  }
  return ApplyPrefixSum({.values = values, .count = count, .held_count = held_count}, *arrays.order_buffers);
}
#endif  // defined(FLUIDITY_HAS_GPU)

std::expected<void, ViscosityFailure> BuildRatePoints(const RatePointInputs& inputs, ViscosityBuffers& buffers) {
  // Steps: 1 clear the mark and the counts  2 check the inputs  3 bind the viscosity and write the cell viscosity
  //        4 the points of every cell  5 scale the coefficients, then the list of points by face, record the counts,
  //        the step duration and the mark  (3 to 5 on the processor of the buffers)

  // Step 1: the mark says "not valid" from the start, so every failure below leaves it 0. No array byte changes.
  buffers.set_rate_point_step_try(0);
  buffers.set_rate_point_counts(0, 0);
  buffers.set_rate_point_step_duration(0.0);
  buffers.set_record_counts(0, 0);

  // Step 2: the checks come in the order of the Fails list; each leaves the arrays as they were.
  ViscosityFailure problem = CheckValues(inputs);
  if (problem.error != ViscosityError::kNone) {
    return std::unexpected(problem);
  }
  const transfer::CellsFromParticles& amounts = *inputs.cells_from_particles[0];
  problem = CheckPlacesAndVersions(inputs, amounts, buffers);
  if (problem.error != ViscosityError::kNone) {
    return std::unexpected(problem);
  }
  problem = CheckMarks(*inputs.geometry, amounts);
  if (problem.error != ViscosityError::kNone) {
    return std::unexpected(problem);
  }
  problem = CheckRoom(inputs, buffers);
  if (problem.error != ViscosityError::kNone) {
    return std::unexpected(problem);
  }

  // Step 3: from here the arrays change; the mark stays 0 until the last step.
  const std::expected<void, grid::GridFailure> bound =
      grid::ApplyGridVersion(buffers.arrays().cell_viscosity, *inputs.grid);
  if (!bound.has_value()) {
    return std::unexpected(ToViscosityFailure(bound.error()));
  }

  if (buffers.run_on() == RunOn::kCpu) {
    ApplyRecordsToBuffers(inputs, buffers.arrays());
  }

  // Steps 3 to 5 on the buffers' processor.
  const std::expected<WrittenCounts, ViscosityFailure> written = buffers.run_on() == RunOn::kGpu
      ? BuildPointsOnGpu(inputs, amounts, buffers)
      : BuildPointsOnCpu(inputs, amounts, buffers);
  if (!written.has_value()) {
    return std::unexpected(written.error());
  }

  // The counts, the step duration and the mark come last: the points are valid for the geometry's try.
  buffers.set_rate_point_counts(written->point_count, written->coefficient_count);
  buffers.set_rate_point_step_duration(inputs.step_duration);
  buffers.set_record_counts(
      static_cast<std::int32_t>(inputs.material_faces.size()),
      static_cast<std::int32_t>(inputs.free_solids.size())
  );
  buffers.set_rate_point_step_try(inputs.geometry->step_try);
  return {};
}

RatePointsSnapshot ReadRatePoints(const ViscosityBuffers& buffers) {
  RatePointsSnapshot snapshot;
  if (buffers.run_on() != RunOn::kCpu || buffers.rate_point_step_try() == 0) {
    return snapshot;
  }
  const ViscosityArrays& arrays = buffers.arrays();
  const auto point_count = static_cast<std::size_t>(buffers.rate_point_count());
  const auto coefficient_count = static_cast<std::size_t>(buffers.rate_coefficient_count());
  snapshot.points.resize(point_count);
  for (std::size_t point = 0; point < point_count; ++point) {
    snapshot.points[point] = arrays.points.data()[point];
  }
  // The stored coefficients are scaled by sqrt(step duration x weight): the snapshot divides the scale out, and reads
  // 0 for a point whose scale is 0.
  snapshot.coefficients.resize(coefficient_count);
  const double step_duration = buffers.rate_point_step_duration();
  for (std::size_t point = 0; point < point_count; ++point) {
    const DeformationRatePoint& rate_point = snapshot.points[point];
    const double scale = std::sqrt(step_duration * rate_point.point_weight);
    for (std::int32_t entry = 0; entry < rate_point.coefficient_count; ++entry) {
      const auto index = static_cast<std::size_t>(rate_point.first_coefficient) + static_cast<std::size_t>(entry);
      FaceCoefficient plain = arrays.coefficients.data()[index];
      plain.coefficient = scale > 0.0 ? plain.coefficient / scale : 0.0;
      snapshot.coefficients[index] = plain;
    }
  }
  const std::size_t face_place_count =
      std::size_t{arrays.cell_viscosity.block_count()} * static_cast<std::size_t>(grid::kFacePlacesPerBlock);
  snapshot.first_use_of_face.resize(face_place_count + 1);
  for (std::size_t face = 0; face <= face_place_count; ++face) {
    snapshot.first_use_of_face[face] = arrays.first_use_of_face.data()[face];
  }
  snapshot.point_uses.resize(coefficient_count);
  for (std::size_t use = 0; use < coefficient_count; ++use) {
    const RatePointUse& stored_use = arrays.point_uses.data()[use];
    const DeformationRatePoint& rate_point = snapshot.points[stored_use.point_index];
    const double scale = std::sqrt(step_duration * rate_point.point_weight);
    snapshot.point_uses[use] = {
        .point_index = stored_use.point_index,
        .coefficient = scale > 0.0 ? stored_use.coefficient / scale : 0.0,
    };
  }
  const std::size_t block_count = arrays.cell_viscosity.block_count();
  snapshot.first_point_of_block.resize(block_count + 1);
  for (std::size_t block = 0; block <= block_count; ++block) {
    snapshot.first_point_of_block[block] = arrays.first_point_of_block.data()[block];
  }
  const std::size_t cell_place_count = block_count * static_cast<std::size_t>(grid::kCellPlacesPerBlock);
  snapshot.cell_viscosity.resize(cell_place_count);
  for (std::size_t place = 0; place < cell_place_count; ++place) {
    snapshot.cell_viscosity[place] = arrays.cell_viscosity.data()[place];
  }
  return snapshot;
}

}  // namespace fluidity::viscosity
