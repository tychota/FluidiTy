// The per-item steps of the rate point build on the GPU: one cell place, one cell block, one rate point or one
// coefficient at a time, shared by the GPU functions and by the CPU test that runs them in every thread order.
//
// Purpose: give each thread of the GPU half of BuildRatePoints one function for its item, and give a CPU test the very
//   same functions, so both processors write the same bytes and find the same first failure.
//
// Idea: the CPU build walks the cells of the range in order and writes the points of each after the points of the cell
//   before. The GPU build cannot walk, so it counts first, scans, then writes. One thread for each cell place of the
//   range builds that cell's edge shear and fitted shear points (BuildShearPointsOfCell, BuildFittedPointsOfCell, the
//   code of the CPU build) and stores how many rate points and coefficients the cell holds, three stretch points and
//   their coefficients included; base's exclusive prefix sum turns the counts into the first rate point and the first
//   coefficient of each cell; a second launch builds the cell again and writes its points and coefficients at those
//   places, in the order the CPU writes them (stretch points, edge shear points, fitted shear points). The build is
//   deterministic, so the second build finds what the first counted. The cell blocks' first points are the scan's
//   entries at the block starts. Then one thread for each rate point scales its coefficients, one for each coefficient
//   gives the face it names to the grouping (BuildGroupsByDestination of base, run between the launches), and one for
//   each use in the list by face finds the rate point that holds the coefficient the grouping put there. No two threads
//   write one value and nothing is summed between threads.
//   A failing item offers its failure key (pass, then item) to the status record of the buffers, and one thread, given
//   the smallest key, finds the failure of that item again and writes it. The passes are in the order the CPU build
//   reports them: the cell viscosity of every cell, then a cell's room or stretch points, then the first edge shear
//   failure, then the first fitted failure, then a scaled coefficient. A cell whose edge shear or fitted points fail
//   counts none of that kind, as on the CPU. A cell whose points do not fit the arrays writes nothing and offers the
//   room failure; the first such cell, by place, is the one the CPU build stops at.
//   Example: a range of 2 cell blocks where cell 5 holds 3 + 4 points and every other cell holds none: cell 5's
//   entry is 0 and entry 6 is 7 after the scan, so cell 5 writes its points at 0 to 6, and block 1's first point is 7.
//
// Words:
//   item          one cell place of the range, counted from 0, or one cell block, rate point or coefficient
//   count pass    the launch in which each cell stores how many points and coefficients it holds
//   write pass    the launch in which each cell writes them
//   failure key   the number (pass, item) whose smallest value names the first failure
//   (viscosity/viscosity_status_record.h)
// Owns:    kPassCellViscosity, kPassCellPoints, kPassEdgeShear, kPassFittedShear, kPassCoefficientScale,
//          kCellPointsDetailCount, kCellPointsRoomDetail, kCellPointsStretchDetail, RatePointBuildCall,
//          ComputeRangeCellCount, ToItemFailure, BuildBuffersTooSmall, ApplyCellViscosityAt,
//          ComputeCellViscosityFailureKey, CellBuildFailures, BuildShearAndFittedOfCell, ApplyPointCountsOfCellAt,
//          ComputeEdgeShearFailureKey, ComputeFittedShearFailureKey, CellPointsResult, WriteBuiltPoints,
//          WritePointsOfCellAt, ComputeCellPointsFailureKey, ApplyFirstPointOfBlockAt, ApplyCoefficientScaleAt,
//          ComputeCoefficientScaleFailureKey, ApplyGroupingDestinationAt, FindPointOfCoefficient, ApplyPointUseAt,
//          FindRatePointFailureOfKey
// Uses:    FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h), the id types and kCellPlacesPerBlock (grid/grid_ids.h),
//          GridTables, FindCellPlace, ComputeIsActiveCellPlace (grid/grid_tables.h), kMaxCellFacePieces
//          (grid/touching_cells.h), DeformationRatePoint, FaceCoefficient, RatePointUse (viscosity/deformation_rate.h),
//          EdgeShearInputs, CellShearPoints, CellFittedPoints, RatePointItemResult and the per-cell builders
//          (viscosity/rate_point_steps.h), ViscosityFailure (viscosity/viscosity_error.h), kFailureKeyItemLimit
//          ToViscosityFailureKey
//          (viscosity/viscosity_status_record.h)
// Used by: the GPU half of the rate point build (viscosity/rate_points_gpu.cu) and the test of the steps in every
// thread
//          order
// Read:    docs/method-paper/fluidity-method.typ <sec-viscosity-rate-points>

#pragma once

#include <cstddef>
#include <cstdint>

#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/base/mat3.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/touching_cells.h"
#include "fluidity/viscosity/deformation_rate.h"
#include "fluidity/viscosity/rate_point_steps.h"
#include "fluidity/viscosity/viscosity_error.h"
#include "fluidity/viscosity/viscosity_status_record.h"
#include "fluidity/viscosity/viscous_solid_types.h"

namespace fluidity::viscosity {

// The pass numbers of the failure keys, in the order the CPU build reports its failures.
inline constexpr std::uint32_t kPassCellViscosity = 1;  // The viscosity of a cell, item = its cell place.
inline constexpr std::uint32_t kPassCellPoints = 2;  // Room for a cell's points or its stretch points, 2 details.
inline constexpr std::uint32_t kPassEdgeShear = 3;  // The edge shear points of a cell.
inline constexpr std::uint32_t kPassFittedShear = 4;  // The fitted shear points of a cell.
inline constexpr std::uint32_t kPassCoefficientScale =
    5;  // The scale of a rate point's coefficients, item = the point.

// The details of kPassCellPoints: a cell's room failure comes before its stretch failure.
inline constexpr std::uint32_t kCellPointsDetailCount = 2;
inline constexpr std::uint32_t kCellPointsRoomDetail = 0;
inline constexpr std::uint32_t kCellPointsStretchDetail = 1;

// What the launches of the build read and write: plain pointers to the arrays on one processor, the step inputs and
// the room of the arrays. A call is made by the CPU half after it has checked the inputs; the steps check nothing.
struct RatePointBuildCall {
  // The geometry (through GeometrySnapshotOnProcessor), the tables, the cell amounts, the face inertia, the solids and
  // the velocity before pressure. inputs.cell_viscosity is the array below; the range of cell places is
  // [inputs.first_place, inputs.end_place), whole cell blocks.
  EdgeShearInputs inputs{};
  double* cell_viscosity = nullptr;  // Pa s, by cell place of the grid; written for the range.
  double step_duration = 0;  // s.
  DeformationRatePoint* points = nullptr;
  std::uint32_t max_point_count = 0;  // Entries of `points`.
  FaceCoefficient* coefficients = nullptr;
  std::uint32_t max_coefficient_count = 0;  // Entries of `coefficients`.
  RatePointUse* point_uses = nullptr;  // As many entries as `coefficients`.
  std::uint32_t* grouping_destination = nullptr;  // As many entries as `coefficients`.
  const std::uint32_t* grouping_item_order = nullptr;  // As many entries as `coefficients`.
  // Cells of the range + 1 entries each: the counts of the count pass, then their exclusive prefix sums in place.
  std::uint32_t* first_point_of_cell = nullptr;
  std::uint32_t* first_coefficient_of_cell = nullptr;
  std::uint32_t* first_point_of_block = nullptr;  // Cell blocks of the grid + 1 entries.
  // The solid stored beside each rate point: max_point_count entries of the solid index (-1: none) and
  // kSolidCoefficientCount coefficients R each, plain. Null: not written.
  std::int32_t* solid_index_of_point = nullptr;
  double* solid_point_coefficients = nullptr;
  // The records the later stages read, written by ApplyMaterialFaceRecordAt and ApplyFreeSolidRecordAt from
  // inputs.records: one entry for each near face and a block of kFreeSolidBlockEntryCount numbers and one entry for
  // each free solid. Null: not written.
  MaterialFaceWords* material_face_words = nullptr;
  double* material_face_velocity_before_pressure = nullptr;
  std::uint32_t* material_face_blocking_index = nullptr;
  double* free_solid_blocks = nullptr;
  std::int32_t* free_solid_entries = nullptr;
  // Room for the coefficients of one cell's stretch points, for the step that finds a stretch failure again: at least
  // kMaxCellFacePieces plus the number of near faces (a piece holds one entry for each blocking set that holds it).
  // Null: the step uses a local array of kMaxCellFacePieces entries, enough for a call without near faces.
  FaceCoefficient* failure_scratch = nullptr;
  std::uint32_t failure_scratch_count = 0;
};

// A launch passes its call by value: the arguments of a __global__ function stay under 4 KB.
static_assert(sizeof(RatePointBuildCall) < 4096, "a rate point launch passes its call by value");

// The number of cell places of the call's range.
FLUIDITY_CPU_AND_GPU inline std::uint32_t ComputeRangeCellCount(const RatePointBuildCall& call) {
  return call.inputs.end_place - call.inputs.first_place;
}

// The failure of an item of `cell`: the item's error and values, the cell it read and the face piece it blames. The
// cell is the item's own unless the item names a border cell.
FLUIDITY_CPU_AND_GPU inline ViscosityFailure ToItemFailure(const RatePointItemResult& item, grid::CellPlaceIndex cell) {
  grid::CellPlaceIndex failing_cell = cell;
  if (item.cell_place != grid::kNoIndex) {
    failing_cell.value = item.cell_place;
  }
  ViscosityFailure failure;
  failure.error = item.error;
  failure.cell_index = failing_cell;
  failure.face_piece_index.value = item.face_place;
  failure.magnitude = item.magnitude;
  return failure;
}

// The failure for an array of `held` entries that must hold `needed`, at `cell`.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: the count needed and the count held are the two numbers of one failure; the call sites name them.
FLUIDITY_CPU_AND_GPU inline ViscosityFailure
BuildBuffersTooSmall(std::uint64_t needed, std::uint64_t held, grid::CellPlaceIndex cell) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  ViscosityFailure failure;
  failure.error = ViscosityError::kBuffersTooSmall;
  failure.cell_index = cell;
  failure.magnitude = static_cast<double>(needed);
  failure.limit = static_cast<double>(held);
  return failure;
}

// Writes cell_viscosity of the cell place that item `item` of the range names: 0 for a cell without liquid, else the
// mixture of its ingredients (ComputeCellViscosity). Returns the failure of the item, or an empty result; on a failure
// nothing is written.
FLUIDITY_CPU_AND_GPU inline RatePointItemResult
ApplyCellViscosityAt(const RatePointBuildCall& call, std::uint32_t item) {
  const std::uint32_t place = call.inputs.first_place + item;
  const bool is_active = call.inputs.tables.cell_states[place] == grid::CellState::kActive;
  const bool has_liquid = is_active && call.inputs.geometry.cells[place].filled_volume > 0.0;
  if (!has_liquid) {
    call.cell_viscosity[place] = 0.0;
    return {};
  }
  const grid::CellPlaceIndex cell{.value = place};
  const CellViscosityResult result = ComputeCellViscosity(call.inputs.tables, cell, call.inputs.amounts);
  if (result.item.error != ViscosityError::kNone) {
    return result.item;
  }
  call.cell_viscosity[place] = result.viscosity;
  return {};
}

// The failure key of the cell viscosity of item `item`: the pass kPassCellViscosity and the cell place of the grid.
FLUIDITY_CPU_AND_GPU inline std::uint64_t
ComputeCellViscosityFailureKey(const RatePointBuildCall& call, std::uint32_t item) {
  return ToViscosityFailureKey(kPassCellViscosity, std::uint64_t{call.inputs.first_place} + item, 0, 1);
}

// What the edge shear and the fitted points of one cell found. error kNone: that kind built.
struct CellBuildFailures {
  RatePointItemResult shear{};
  RatePointItemResult fitted{};
};

// Builds the edge shear points and the fitted shear points of the active cell at `cell` (BuildShearPointsOfCell and
// BuildFittedPointsOfCell). A kind that failed holds no point: its counts are 0, as the CPU build drops it.
FLUIDITY_CPU_AND_GPU inline CellBuildFailures BuildShearAndFittedOfCell(
    const EdgeShearInputs& inputs,
    grid::CellPlaceIndex cell,
    CellShearPoints& shear_points,
    CellFittedPoints& fitted_points
) {
  CellBuildFailures failures;
  failures.shear = BuildShearPointsOfCell(inputs, cell, shear_points);
  if (failures.shear.error != ViscosityError::kNone) {
    shear_points.point_count = 0;
    shear_points.coefficient_count = 0;
  }
  failures.fitted = BuildFittedPointsOfCell(inputs, cell, fitted_points);
  if (failures.fitted.error != ViscosityError::kNone) {
    fitted_points.point_count = 0;
    fitted_points.coefficient_count = 0;
  }
  return failures;
}

// The count pass for item `item`: stores in first_point_of_cell[item] and first_coefficient_of_cell[item] how many rate
// points and coefficients the cell holds (0 for a cell that is not active), and returns what its edge shear and fitted
// points found, which the caller offers as failures.
FLUIDITY_CPU_AND_GPU inline CellBuildFailures
ApplyPointCountsOfCellAt(const RatePointBuildCall& call, std::uint32_t item) {
  call.first_point_of_cell[item] = 0;
  call.first_coefficient_of_cell[item] = 0;
  const std::uint32_t place = call.inputs.first_place + item;
  if (call.inputs.tables.cell_states[place] != grid::CellState::kActive) {
    return {};
  }
  const grid::CellPlaceIndex cell{.value = place};
  CellShearPoints shear_points;
  CellFittedPoints fitted_points;
  const CellBuildFailures failures = BuildShearAndFittedOfCell(call.inputs, cell, shear_points, fitted_points);
  std::int32_t point_count = shear_points.point_count + fitted_points.point_count;
  std::int32_t coefficient_count = shear_points.coefficient_count + fitted_points.coefficient_count;
  if (call.inputs.geometry.cells[place].filled_volume > 0.0) {
    point_count += 3;
    coefficient_count += ComputeStretchCoefficientCount(call.inputs, cell);
  }
  call.first_point_of_cell[item] = static_cast<std::uint32_t>(point_count);
  call.first_coefficient_of_cell[item] = static_cast<std::uint32_t>(coefficient_count);
  return failures;
}

// The failure key of the edge shear points of item `item`.
FLUIDITY_CPU_AND_GPU inline std::uint64_t
ComputeEdgeShearFailureKey(const RatePointBuildCall& call, std::uint32_t item) {
  return ToViscosityFailureKey(kPassEdgeShear, std::uint64_t{call.inputs.first_place} + item, 0, 1);
}

// The failure key of the fitted shear points of item `item`.
FLUIDITY_CPU_AND_GPU inline std::uint64_t
ComputeFittedShearFailureKey(const RatePointBuildCall& call, std::uint32_t item) {
  return ToViscosityFailureKey(kPassFittedShear, std::uint64_t{call.inputs.first_place} + item, 0, 1);
}

// The failure key of the room or the stretch points of item `item`: `detail` is kCellPointsRoomDetail or
// kCellPointsStretchDetail.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: the item and the detail are different quantities that the call sites name.
FLUIDITY_CPU_AND_GPU inline std::uint64_t
ComputeCellPointsFailureKey(const RatePointBuildCall& call, std::uint32_t item, std::uint32_t detail) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  return ToViscosityFailureKey(
      kPassCellPoints,
      std::uint64_t{call.inputs.first_place} + item,
      detail,
      kCellPointsDetailCount
  );
}

// Writes the points of `built` (`point_count` entries, each with a `point` and its `coefficients`) at the next free
// place of `points`, and their coefficients at the next free places of `coefficients`; each point's first_coefficient
// is set to its place. Advances `next_point` and `next_coefficient`. When `solid_index_of_point` is not null, writes
// beside each point its solid index and, in `solid_point_coefficients`, its six coefficients R (a point with no solid
// holds -1 and zeros).
template <typename BuiltPoint>
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: two running places (next point and next coefficient) that the call sites name.
FLUIDITY_CPU_AND_GPU inline void WriteBuiltPoints(
    const BuiltPoint* built,
    int point_count,
    DeformationRatePoint* points,
    FaceCoefficient* coefficients,
    std::uint32_t& next_point,
    std::int32_t& next_coefficient,
    std::int32_t* solid_index_of_point = nullptr,
    double* solid_point_coefficients = nullptr
) {
  for (int point_number = 0; point_number < point_count; ++point_number) {
    DeformationRatePoint point = built[point_number].point;
    point.first_coefficient = next_coefficient;
    points[next_point] = point;
    if (solid_index_of_point != nullptr) {
      solid_index_of_point[next_point] = built[point_number].solid.solid_index;
      for (int value = 0; value < kSolidCoefficientCount; ++value) {
        solid_point_coefficients[(static_cast<std::uint64_t>(next_point) * kSolidCoefficientCount) + value] =
            built[point_number].solid.coefficients[value];
      }
    }
    for (int entry = 0; entry < point.coefficient_count; ++entry) {
      coefficients[next_coefficient + entry] = built[point_number].coefficients[entry];
    }
    ++next_point;
    next_coefficient += point.coefficient_count;
  }
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// What the write pass found for one cell: an item with the error, and which detail of kPassCellPoints it is.
struct CellPointsResult {
  RatePointItemResult item{};
  std::uint32_t detail = kCellPointsStretchDetail;
};

// The write pass for item `item`: writes the cell's stretch points, then its edge shear points, then its fitted points
// at the places the count pass and the scan gave it. A cell that is not active, or that holds nothing, writes nothing.
// A cell whose points would end past the room of the points or of the coefficients writes nothing and reports
// kBuffersTooSmall with detail kCellPointsRoomDetail; a stretch point that fails reports its item with detail
// kCellPointsStretchDetail, and the cell's later points are not written.
FLUIDITY_CPU_AND_GPU inline CellPointsResult WritePointsOfCellAt(const RatePointBuildCall& call, std::uint32_t item) {
  CellPointsResult outcome;
  const std::uint32_t place = call.inputs.first_place + item;
  if (call.inputs.tables.cell_states[place] != grid::CellState::kActive) {
    return outcome;
  }
  // Step 1: the room. The scan's entry after this cell is where its points end.
  if (call.first_point_of_cell[item + 1] > call.max_point_count
      || call.first_coefficient_of_cell[item + 1] > call.max_coefficient_count) {
    outcome.item.error = ViscosityError::kBuffersTooSmall;
    outcome.detail = kCellPointsRoomDetail;
    return outcome;
  }
  // Step 2: the cell's edge shear and fitted points, as the count pass built them. Their failures were offered there.
  const grid::CellPlaceIndex cell{.value = place};
  CellShearPoints shear_points;
  CellFittedPoints fitted_points;
  static_cast<void>(BuildShearAndFittedOfCell(call.inputs, cell, shear_points, fitted_points));
  std::uint32_t next_point = call.first_point_of_cell[item];
  auto next_coefficient = static_cast<std::int32_t>(call.first_coefficient_of_cell[item]);
  // Step 3: the three stretch points, with the given faces.
  if (call.inputs.geometry.cells[place].filled_volume > 0.0) {
    PointSolid stretch_solids[3] = {};  // NOLINT(modernize-avoid-c-arrays)
    StretchPointOutputs outputs{};
    outputs.points = call.points + next_point;
    outputs.coefficients = call.coefficients;
    outputs.first_coefficient = next_coefficient;
    outputs.solids = stretch_solids;
    RatePointItemResult built = BuildStretchPointsOfCell(call.inputs, cell, call.cell_viscosity[place], outputs);
    if (built.error == ViscosityError::kNone) {
      built = ApplyGivenStretchFaces(call.inputs, outputs.points, call.coefficients);
    }
    if (built.error != ViscosityError::kNone) {
      outcome.item = built;
      outcome.detail = kCellPointsStretchDetail;
      return outcome;
    }
    if (call.solid_index_of_point != nullptr) {
      for (std::uint32_t stretch = 0; stretch < 3; ++stretch) {
        call.solid_index_of_point[next_point + stretch] = stretch_solids[stretch].solid_index;
        for (int value = 0; value < kSolidCoefficientCount; ++value) {
          call.solid_point_coefficients[(std::uint64_t{next_point + stretch} * kSolidCoefficientCount) + value] =
              stretch_solids[stretch].coefficients[value];
        }
      }
    }
    next_point += 3;
    next_coefficient += ComputeStretchCoefficientCount(call.inputs, cell);
  }
  // Step 4: the edge shear points, then the fitted points.
  WriteBuiltPoints(
      shear_points.points,
      shear_points.point_count,
      call.points,
      call.coefficients,
      next_point,
      next_coefficient,
      call.solid_index_of_point,
      call.solid_point_coefficients
  );
  WriteBuiltPoints(
      fitted_points.points,
      fitted_points.point_count,
      call.points,
      call.coefficients,
      next_point,
      next_coefficient,
      call.solid_index_of_point,
      call.solid_point_coefficients
  );
  return outcome;
}

// Writes first_point_of_block[block] for a block of the grid: 0 up to the first block of the range, the scan's entry of
// the block's first cell for each block of the range, and the total from the end of the range on. Requires the scan.
FLUIDITY_CPU_AND_GPU inline void ApplyFirstPointOfBlockAt(const RatePointBuildCall& call, std::uint32_t block) {
  const auto places_per_block = static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  const std::uint32_t first_block = call.inputs.first_place / places_per_block;
  const std::uint32_t range_block_count = ComputeRangeCellCount(call) / places_per_block;
  std::uint32_t block_in_range = 0;
  if (block > first_block) {
    block_in_range = block - first_block;
  }
  // Device code takes no std::min.
  if (block_in_range > range_block_count) {  // NOLINT(readability-use-std-min-max)
    block_in_range = range_block_count;
  }
  call.first_point_of_block[block] = call.first_point_of_cell[std::size_t{block_in_range} * places_per_block];
}

// Scales the stored coefficients of rate point `point_index` by sqrt(step duration x weight) (ApplyCoefficientScale).
// Returns the failure of the point, or an empty result; on a failure none of its coefficients is written.
//
// When call.solid_point_coefficients is set, the point's six stored coefficients R carry the same scale, written after
// the check passed, as the CPU build scales them.
FLUIDITY_CPU_AND_GPU inline RatePointItemResult
ApplyCoefficientScaleAt(const RatePointBuildCall& call, std::uint32_t point_index) {
  const DeformationRatePoint& point = call.points[point_index];
  const RatePointItemResult scaled = ApplyCoefficientScale(point, call.coefficients, call.step_duration);
  if (scaled.error != ViscosityError::kNone || call.solid_point_coefficients == nullptr) {
    return scaled;
  }
  const double scale = math::Sqrt(call.step_duration * point.point_weight);
  double* solid_coefficients = call.solid_point_coefficients + (std::uint64_t{point_index} * kSolidCoefficientCount);
  for (int value = 0; value < kSolidCoefficientCount; ++value) {
    solid_coefficients[value] *= scale;
  }
  return scaled;
}

// The failure key of the scale of rate point `point_index`: the pass kPassCoefficientScale and the point's index.
FLUIDITY_CPU_AND_GPU inline std::uint64_t ComputeCoefficientScaleFailureKey(std::uint32_t point_index) {
  return ToViscosityFailureKey(kPassCoefficientScale, point_index, 0, 1);
}

// Gives the grouping the destination of coefficient `coefficient`: the face place it names, or, for a material unknown
// (kFirstMaterialUnknown + m), the destination face_place_count + m, after the face places.
FLUIDITY_CPU_AND_GPU inline void ApplyGroupingDestinationAt(const RatePointBuildCall& call, std::uint32_t coefficient) {
  const std::uint32_t named = call.coefficients[coefficient].face_piece_index.value;
  const std::uint32_t face_place_count =
      call.inputs.tables.block_count * static_cast<std::uint32_t>(grid::kFacePlacesPerBlock);
  call.grouping_destination[coefficient] =
      named >= kFirstMaterialUnknown ? face_place_count + (named - kFirstMaterialUnknown) : named;
}

// The numbers of the 6 x 6 mass block of one free solid.
inline constexpr int kFreeSolidBlockEntryCount = 36;

// Writes the record of near face `face` of call.inputs.records: its words (the face place and the material set, then
// the bits of the face mass), its velocity before pressure and its blocking face.
FLUIDITY_CPU_AND_GPU inline void ApplyMaterialFaceRecordAt(const RatePointBuildCall& call, std::uint32_t face) {
  const ViscousMaterialFace& near_face = call.inputs.records.material_faces[face];
  call.material_face_words[face] = {
      .first_word = std::uint64_t{near_face.face_piece_index.value} | (std::uint64_t{near_face.material_set} << 32U),
      .second_word = ComputeWordOfMass(near_face.face_mass),
  };
  call.material_face_velocity_before_pressure[face] = near_face.velocity_before_pressure;
  call.material_face_blocking_index[face] = near_face.blocking_face_index;
}

// Writes the record of free solid `free_solid` of call.inputs.records: its 6 x 6 mass block, [m I3, 0; 0, I] by
// matrix row, and its solid_entry.
FLUIDITY_CPU_AND_GPU inline void ApplyFreeSolidRecordAt(const RatePointBuildCall& call, std::uint32_t free_solid) {
  const FreeSolidForViscousSolve& solid = call.inputs.records.free_solids[free_solid];
  double* block = call.free_solid_blocks + (std::uint64_t{free_solid} * kFreeSolidBlockEntryCount);
  for (int entry = 0; entry < kFreeSolidBlockEntryCount; ++entry) {
    block[entry] = 0.0;
  }
  const Mat3 inertia = solid.inertia_at_start;
  // The inertia fills the lower right 3 x 3 block, which starts at entry 21 of the 36.
  double* const turning = block + 21;
  turning[0] = inertia.xx;
  turning[1] = inertia.xy;
  turning[2] = inertia.xz;
  turning[6] = inertia.yx;
  turning[7] = inertia.yy;
  turning[8] = inertia.yz;
  turning[12] = inertia.zx;
  turning[13] = inertia.zy;
  turning[14] = inertia.zz;
  block[0] = solid.mass;
  block[7] = solid.mass;
  block[14] = solid.mass;
  call.free_solid_entries[free_solid] = static_cast<std::int32_t>(solid.solid_entry);
}

// The index of the rate point that holds coefficient `coefficient_index`: the last point whose first coefficient is at
// or below it (a point with no coefficient shares its first_coefficient with the next one, so the last is the owner).
// Requires: `point_count` is above 0 and the points' first_coefficient is non-decreasing.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: a count of points and an index of coefficients; the names and the call sites say which is which.
FLUIDITY_CPU_AND_GPU inline std::uint32_t
FindPointOfCoefficient(const DeformationRatePoint* points, std::uint32_t point_count, std::int32_t coefficient_index) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  std::uint32_t low = 0;
  std::uint32_t high = point_count;  // The answer is in [low, high).
  while (high - low > 1) {
    const std::uint32_t middle = low + ((high - low) / 2);
    if (points[middle].first_coefficient <= coefficient_index) {
      low = middle;
    } else {
      high = middle;
    }
  }
  return low;
}

// Writes use `use` of the list by face: the rate point that holds the coefficient the grouping put at `use`, and that
// coefficient's stored value. Requires the grouping, the scale and `point_count` above 0.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: the point count and the use index are different quantities that the call sites name.
FLUIDITY_CPU_AND_GPU inline void
ApplyPointUseAt(const RatePointBuildCall& call, std::uint32_t point_count, std::uint32_t use) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  const std::uint32_t coefficient_index = call.grouping_item_order[use];
  const std::uint32_t point_index =
      FindPointOfCoefficient(call.points, point_count, static_cast<std::int32_t>(coefficient_index));
  call.point_uses[use].point_index = point_index;
  call.point_uses[use].coefficient = call.coefficients[coefficient_index].coefficient;
}

// Finds again the failure of the item whose failure key is `failure_key`, for the thread that writes it. `point_count`
// is the number of rate points the scan counted. Reads the arrays the passes left and writes none of them, except that
// a scale key whose point now scales cleanly (the fault case, kInternalFault) leaves that point scaled. A pass does
// change an array before it fails: the write pass has written a cell's stretch points when the step that folds in the
// given stretch faces fails. So the stretch failure is found again from scratch copies of the points, never from the
// cell's own places, which hold the half-written points. The scale failure is found again in place, because
// ApplyCoefficientScale checks every scaled value of a point before it writes any, so a failing point is still
// unscaled. The other passes read only arrays they did not write. Returns kInternalFault for a key that no item holds
// (a state no input produces).
// NOLINTBEGIN(bugprone-easily-swappable-parameters,readability-function-cognitive-complexity)
// clang-tidy: the point count and the key are different quantities that the call sites name; the function decodes the
// pass once and then checks each kind in turn.
FLUIDITY_CPU_AND_GPU inline ViscosityFailure
FindRatePointFailureOfKey(const RatePointBuildCall& call, std::uint32_t point_count, std::uint64_t failure_key) {
  ViscosityFailure fault;
  fault.error = ViscosityError::kInternalFault;
  const auto pass = static_cast<std::uint32_t>(failure_key >> 56U);
  const std::uint64_t key_item = failure_key & (kFailureKeyItemLimit - 1);
  if (pass == kPassCoefficientScale) {
    if (key_item >= point_count) {
      return fault;
    }
    const auto point_index = static_cast<std::uint32_t>(key_item);
    const RatePointItemResult scaled = ApplyCoefficientScaleAt(call, point_index);
    if (scaled.error == ViscosityError::kNone) {
      return fault;
    }
    return ToItemFailure(scaled, grid::FindCellPlace(call.inputs.tables, call.points[point_index].cell));
  }
  // The other passes name a cell place; kPassCellPoints has two details for each.
  const std::uint64_t cell_place = pass == kPassCellPoints ? key_item / kCellPointsDetailCount : key_item;
  const std::uint64_t detail = pass == kPassCellPoints ? key_item % kCellPointsDetailCount : 0;
  const bool is_pass_of_cell = pass >= kPassCellViscosity && pass <= kPassFittedShear;
  if (!is_pass_of_cell || cell_place < call.inputs.first_place || cell_place >= call.inputs.end_place) {
    return fault;
  }
  const auto item = static_cast<std::uint32_t>(cell_place - call.inputs.first_place);
  const auto place = static_cast<std::uint32_t>(cell_place);
  const grid::CellPlaceIndex cell{.value = place};
  const bool is_active = call.inputs.tables.cell_states[place] == grid::CellState::kActive;
  if (!is_active) {
    return fault;
  }
  const bool has_liquid = call.inputs.geometry.cells[place].filled_volume > 0.0;
  if (pass == kPassCellViscosity) {
    if (!has_liquid) {
      return fault;
    }
    const CellViscosityResult result = ComputeCellViscosity(call.inputs.tables, cell, call.inputs.amounts);
    if (result.item.error == ViscosityError::kNone) {
      return fault;
    }
    return ToItemFailure(result.item, cell);
  }
  if (pass == kPassCellPoints && detail == kCellPointsRoomDetail) {
    const std::uint32_t end_point = call.first_point_of_cell[item + 1];
    const std::uint32_t end_coefficient = call.first_coefficient_of_cell[item + 1];
    if (end_point > call.max_point_count) {
      return BuildBuffersTooSmall(end_point, call.max_point_count, cell);
    }
    if (end_coefficient > call.max_coefficient_count) {
      return BuildBuffersTooSmall(end_coefficient, call.max_coefficient_count, cell);
    }
    return fault;
  }
  if (pass == kPassCellPoints) {
    // The stretch points again, into scratch: the cell's own places are not touched.
    if (!has_liquid) {
      return fault;
    }
    DeformationRatePoint scratch_points[3] = {};  // NOLINT(modernize-avoid-c-arrays)
    FaceCoefficient local_coefficients[grid::kMaxCellFacePieces] = {};  // NOLINT(modernize-avoid-c-arrays)
    PointSolid scratch_solids[3] = {};  // NOLINT(modernize-avoid-c-arrays)
    // The coefficients go to the call's scratch, which holds a cell's stretch coefficients with near faces; without
    // one the local array holds a cell's face pieces.
    FaceCoefficient* scratch_coefficients = call.failure_scratch != nullptr ? call.failure_scratch : local_coefficients;
    const auto scratch_count = static_cast<std::int32_t>(
        call.failure_scratch != nullptr ? call.failure_scratch_count : std::uint32_t{grid::kMaxCellFacePieces}
    );
    if (ComputeStretchCoefficientCount(call.inputs, cell) > scratch_count) {
      return fault;
    }
    StretchPointOutputs outputs{};
    outputs.points = scratch_points;
    outputs.coefficients = scratch_coefficients;
    outputs.first_coefficient = 0;
    outputs.solids = scratch_solids;
    RatePointItemResult built = BuildStretchPointsOfCell(call.inputs, cell, call.cell_viscosity[place], outputs);
    if (built.error == ViscosityError::kNone) {
      built = ApplyGivenStretchFaces(call.inputs, scratch_points, scratch_coefficients);
    }
    if (built.error == ViscosityError::kNone) {
      return fault;
    }
    return ToItemFailure(built, cell);
  }
  CellShearPoints shear_points;
  CellFittedPoints fitted_points;
  const CellBuildFailures failures = BuildShearAndFittedOfCell(call.inputs, cell, shear_points, fitted_points);
  const RatePointItemResult& kind_failure = pass == kPassEdgeShear ? failures.shear : failures.fitted;
  if (kind_failure.error == ViscosityError::kNone) {
    return fault;
  }
  return ToItemFailure(kind_failure, cell);
}
// NOLINTEND(bugprone-easily-swappable-parameters,readability-function-cognitive-complexity)

}  // namespace fluidity::viscosity
