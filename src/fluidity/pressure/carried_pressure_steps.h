// The per-cell step of the carried pressure: the same function runs in the CPU loop and in the GPU threads.
//
// Purpose: give each thread of the GPU half of ComputeCarriedPressure one function for its item (one cell place of the
//   range), and give the CPU loop and a CPU test of every thread order the very same function, so both processors write
//   the same pressures and find the same first failure.
//
// Idea: the committed pressure is moved along the committed flow for one step. For an active cell the function finds
//   the velocity u at the cell centre, goes back to the point x_back = x_centre - step_duration u, and reads the
//   committed pressure there by trilinear interpolation between the centres of the 8 cells of the cell's own size level
//   around that point. A cell has no face piece at its centre, so its velocity on one axis is the mean of the values of
//   its low and its high side, and the value of a side is the mean of the values of its face pieces weighted by their
//   areas (a side beside smaller cells has 4 face pieces, otherwise 1). Interpolation is by weights: a corner cell
//   counts only when it is active and has a committed pressure, and the weights of the corners that count are divided
//   by their sum, so a back point near the edge of the committed values reads the nearest ones. When no corner counts,
//   or the back point lies where no cell id can name a cell, the cell keeps its own committed pressure, or the fallback
//   pressure when it has none. The forward point, x_centre + step_duration u, is not used: the pressure that reaches a
//   cell comes from upstream. Each item writes only its own cell place, so the result does not depend on the order of
//   the threads. The first failure is the smallest failure key: the pass in the top 8 bits and, in the low 56 bits, the
//   cell place, which is the order in which the CPU loop meets them.
//   Example: cells 0.1 m wide, pressure 3 x Pa/m, u = 0.1 m/s along +X and step_duration 0.5 s: x_back = x - 0.05 m,
//   half a cell back, so the weights are 0.5 and 0.5 on the cell and the one below it, and the carried pressure is
//   3 (x - 0.05) Pa.
//
// Words:
//   committed pressure   the pressure of the last committed step, in Pa, by cell place; it exists where
//                        has_committed_pressure is 1
//   centre velocity      the velocity of a cell at its centre, m/s, the mean of its low and high side on each axis
//   back point           the cell centre moved against the centre velocity for one step, m
//   corner               one of the 8 cells of the cell's own size level whose centres enclose the back point
//   carried item         one cell place of the range: item i is the cell place first_block x 64 + i
// Owns:    kPassCarriedCells, kMaxBackOffsetInCells, CarriedPressureCall, AxisVelocity, ComputeAxisVelocity,
//          CentreVelocity, ComputeCentreVelocity,
//          CommittedPressureAtCell, ReadCommittedPressureAt, AxisBackPoint, ComputeAxisBackPoint,
//          CarriedPressureOfCell, ComputeCarriedPressureOfCell, ComputeCarriedFailureKey, ApplyCarriedPressureAt,
//          FindCarriedFailureIfKeyMatches
// Uses:    FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h), Axis (base/axis.h), math::Abs, math::Floor, math::IsFinite
//          (base/scalar_math.h), Vec3 (base/vec3.h), GridTables, FindCellLow, FindCellHigh, FindCellPlace,
//          ComputeFaceArea, ComputeCellWidth, ComputeIsActiveCellPlace, ToAxis, ToCellId, ToSizeLevel
//          (grid/grid_tables.h), ToCellCoord (grid/grid_ids.h),
//          CellFacePieces, FindFacePieces (grid/touching_cells.h), the id types, ComputeIsCoordInRange and
//          kCellPlacesPerBlock (grid/grid_ids.h), PressureError, PressureFailure (pressure/pressure_error.h),
//          ToPressureFailureKey (pressure/pressure_status_record.h)
// Used by: the CPU half of the carried pressure (pressure/carried_pressure_cpu.cc), its GPU half
//          (pressure/carried_pressure_gpu.cu) and the tests of the step in every thread order
// Read:    docs/method-paper/fluidity-method.typ <sec-pressure>

#pragma once

#include <cstdint>

#include "fluidity/base/axis.h"
#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/touching_cells.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_status_record.h"

namespace fluidity::pressure {

// The pass of the carried items, as the failure key names it: one item kind, the cell.
inline constexpr std::uint32_t kPassCarriedCells = 1;

// The farthest back point, in cells of the cell's own width, that is turned into a cell coordinate: 2^20, above the
// 2^18 cells an id can name on one side, so a larger offset is where no cell id can name a cell.
inline constexpr double kMaxBackOffsetInCells = 1048576.0;

// Everything the per-item functions read and write, valid on the processor the functions run on. Every array is
// indexed by the place of the whole grid.
struct CarriedPressureCall {
  grid::GridTables tables{};
  grid::CellBlockRange blocks{};  // The range: the active cells of these blocks get a carried pressure.
  const double* committed_pressure = nullptr;  // Pa, by cell place. Read where has_committed_pressure is 1.
  const std::uint8_t* has_committed_pressure = nullptr;  // By cell place: 1 when the cell has a committed pressure.
  const double* committed_velocity = nullptr;  // m/s, by face place, along the axis of the face piece.
  double step_duration = 0;  // s, finite and not negative.
  double fallback_pressure = 0;  // Pa, finite: the value of a cell that has neither a back point value nor its own.
  double* carried_pressure = nullptr;  // Pa, by cell place. Written for each active cell of `blocks`.
};

// The velocity of a cell at its centre on one axis, or the failure of the face piece that held a value that is not
// finite.
struct AxisVelocity {
  double velocity = 0;  // m/s. 0 when the cell has no face piece of the axis on either side.
  PressureFailure failure{};  // error kBadInput, with the cell and the face piece, when a read value is not finite.
};

// Computes the velocity of the active cell at `cell_place` at its centre on `axis`, reading call.committed_velocity.
//
// Method: the value of a side is the sum of area x value over the cell's face pieces on that side of the axis, in
//   ascending face place, divided by the sum of their areas (ComputeFaceArea, m2). A face piece is on the cell's low
//   side when the cell is its cell_high, otherwise on the high side. The velocity on the axis is the mean of the two
//   sides, or the value of the one side that has face pieces, or 0 when neither has. Equal values give that value
//   back to within the rounding of the products and sums, and exactly when each product area x value is exact, as for
//   a value that is a power of two.
// Units: m/s.
// Example: the big cell of the two-size grid, whose +X side is beside 4 small cells, with 0.25 m/s on every face piece
//   has 0.25 m/s on the X axis.
// Requires: `cell_place` is an active cell place of call.tables; `pieces` is FindFacePieces of it;
// call.committed_velocity
//   has a value for every face place of the blocks that hold the cell's face pieces.
// Fails: kBadInput  a face piece's value that is not finite (cell_index the cell, face_piece_index the lowest such
//                   face piece of the axis, magnitude the value)
FLUIDITY_CPU_AND_GPU inline AxisVelocity ComputeAxisVelocity(
    const CarriedPressureCall& call,
    const grid::CellFacePieces& pieces,
    std::uint32_t cell_place,
    Axis axis
) noexcept {
  double low_area_sum = 0;  // m2
  double low_area_velocity_sum = 0;  // m3/s
  double high_area_sum = 0;  // m2
  double high_area_velocity_sum = 0;  // m3/s
  for (int piece = 0; piece < pieces.count; ++piece) {
    const grid::FacePlaceIndex face_place = pieces.faces[piece];
    if (grid::ToAxis(face_place) != axis) {
      continue;
    }
    const double piece_velocity = call.committed_velocity[face_place.value];
    if (!math::IsFinite(piece_velocity)) {
      return {
          .failure = {
              .error = PressureError::kBadInput,
              .cell_index = {.value = cell_place},
              .face_piece_index = face_place,
              .magnitude = piece_velocity,
          },
      };
    }
    const double piece_area = grid::ComputeFaceArea(call.tables, face_place);
    const bool is_low_side = grid::FindCellHigh(call.tables, face_place).value == cell_place;
    if (is_low_side) {
      low_area_sum += piece_area;
      low_area_velocity_sum += piece_area * piece_velocity;
    } else {
      high_area_sum += piece_area;
      high_area_velocity_sum += piece_area * piece_velocity;
    }
  }
  const bool has_low_side = low_area_sum > 0;
  const bool has_high_side = high_area_sum > 0;
  const double low_velocity = has_low_side ? low_area_velocity_sum / low_area_sum : 0.0;
  const double high_velocity = has_high_side ? high_area_velocity_sum / high_area_sum : 0.0;
  if (has_low_side && has_high_side) {
    return {.velocity = 0.5 * (low_velocity + high_velocity)};
  }
  return {.velocity = has_low_side ? low_velocity : high_velocity};
}

// The velocity of a cell at its centre, or the failure of the face piece that held a value that is not finite.
struct CentreVelocity {
  Vec3 velocity{};  // m/s, world axes.
  PressureFailure failure{};  // As AxisVelocity.
};

// Computes the velocity of the active cell at `cell_place` at its centre: ComputeAxisVelocity on X, Y and Z. The
// failure is that of the first axis that fails. Units: m/s. Requires: as ComputeAxisVelocity.
FLUIDITY_CPU_AND_GPU inline CentreVelocity
ComputeCentreVelocity(const CarriedPressureCall& call, std::uint32_t cell_place) noexcept {
  const grid::CellFacePieces pieces = grid::FindFacePieces(call.tables, {.value = cell_place});
  const AxisVelocity x_velocity = ComputeAxisVelocity(call, pieces, cell_place, Axis::kX);
  if (x_velocity.failure.error != PressureError::kNone) {
    return {.failure = x_velocity.failure};
  }
  const AxisVelocity y_velocity = ComputeAxisVelocity(call, pieces, cell_place, Axis::kY);
  if (y_velocity.failure.error != PressureError::kNone) {
    return {.failure = y_velocity.failure};
  }
  const AxisVelocity z_velocity = ComputeAxisVelocity(call, pieces, cell_place, Axis::kZ);
  if (z_velocity.failure.error != PressureError::kNone) {
    return {.failure = z_velocity.failure};
  }
  return {.velocity = {.x = x_velocity.velocity, .y = y_velocity.velocity, .z = z_velocity.velocity}};
}

// The committed pressure of one cell, when it has one, or the failure of an input that is not usable.
struct CommittedPressureAtCell {
  bool is_present = false;  // The cell has a committed pressure.
  double pressure = 0;  // Pa. Valid when is_present.
  PressureFailure failure{};  // error kBadInput, with the cell, when the cell's mark or value is not usable.
};

// Reads the committed pressure of the cell at `read_place`: absent when its mark is 0, its value when the mark is 1.
// Fails: kBadInput  a mark other than 0 and 1 (magnitude the mark), or a value that is not finite where the mark is 1
//                   (magnitude the value); cell_index is `read_place`
FLUIDITY_CPU_AND_GPU inline CommittedPressureAtCell
ReadCommittedPressureAt(const CarriedPressureCall& call, std::uint32_t read_place) noexcept {
  const std::uint8_t mark = call.has_committed_pressure[read_place];
  if (mark > 1) {
    const PressureFailure bad_mark = {
        .error = PressureError::kBadInput,
        .cell_index = {.value = read_place},
        .magnitude = static_cast<double>(mark),
    };
    return {.failure = bad_mark};
  }
  if (mark == 0) {
    return {};
  }
  const double committed_value = call.committed_pressure[read_place];
  if (!math::IsFinite(committed_value)) {
    const PressureFailure bad_value = {
        .error = PressureError::kBadInput,
        .cell_index = {.value = read_place},
        .magnitude = committed_value,
    };
    return {.failure = bad_value};
  }
  return {.is_present = true, .pressure = committed_value};
}

// The back point on one axis, in cells of the cell's own size level: the coordinate of the lower corner and the share
// of the way from the lower to the upper corner centre.
struct AxisBackPoint {
  bool is_nameable = false;  // The lower corner coordinate fits what a cell id can name; else the other fields mean 0.
  std::int32_t lower_corner_coord = 0;  // Cell coordinate of the lower of the two corners on this axis.
  double fraction = 0;  // In [0, 1]: 0 at the lower corner's centre, 1 at the upper's.
};

// Computes the back point on one axis from the cell's coordinate and its travel_distance.
//
// Method: the back point is the cell centre moved by -travel_distance, so measured from the cell centres it lies at
//   coord - travel_distance / cell_width cells. The floor of that offset is added to the coordinate and the rest is the
//   fraction, so a large coordinate is never mixed with the small fraction. An offset that is not finite or whose size
//   is above kMaxBackOffsetInCells has no nameable corner.
// Units: travel_distance and cell_width in m.
// Example: coord 5, travel_distance 0.05 m, cell_width 0.1 m: offset -0.5, floor -1, lower corner 4, fraction 0.5.
//   travel_distance 0 gives the lower corner 5 and fraction 0.
// Requires: cell_width above 0.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: travel_distance and cell_width are both lengths in m; the names say which is which.
FLUIDITY_CPU_AND_GPU inline AxisBackPoint
ComputeAxisBackPoint(std::int32_t coord, double travel_distance, double cell_width) noexcept {
  const double offset_in_cells = -travel_distance / cell_width;
  const double lower_offset = math::Floor(offset_in_cells);
  const bool is_offset_nameable = math::IsFinite(lower_offset) && math::Abs(lower_offset) <= kMaxBackOffsetInCells;
  if (!is_offset_nameable) {
    return {};
  }
  return {
      .is_nameable = true,
      .lower_corner_coord = coord + static_cast<std::int32_t>(lower_offset),
      .fraction = offset_in_cells - lower_offset,
  };
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// The carried pressure of one cell, or the failure of the input that stopped it.
struct CarriedPressureOfCell {
  double pressure = 0;  // Pa. Valid when failure.error is kNone.
  PressureFailure failure{};
};

// Computes the carried pressure of the active cell at `cell_place`, reading the call's arrays and writing nothing.
//
// Method:
//   Step 1: the cell's own committed pressure (ReadCommittedPressureAt).
//   Step 2: the centre velocity (ComputeCentreVelocity) and, on each axis, the back point
//     (ComputeAxisBackPoint) with travel_distance step_duration x velocity in m. The cell's coordinate and width come
//     from its id and size level.
//   Step 3: the 8 corners, x fastest then y then z: the cell of the same size level at the coordinate (lower or upper)
//     of each axis. A corner whose weight, the product (x weight x y weight) x z weight with weights 1 - fraction for
//     a lower coordinate and fraction for an upper one, is 0 is not read. A corner counts when its coordinate can be
//     named, it is an active cell (a cell that is absent, split or inside a bigger cell does not count) and it has a
//     committed pressure. The sums of weight x pressure and of weight run over the corners that count, in corner order.
//   Step 4: the result is the sum of weight x pressure divided by the sum of weights; with no weight, the cell's own
//     committed pressure, or fallback_pressure when it has none. A back point that no cell id can name on some axis
//     gives the fallback in the same way.
// Units: Pa.
// Example: see the file header. Uniform pressure p on every cell gives p to within the rounding of dividing a sum of
//   weights x p by the sum of weights.
// Requires: `cell_place` is an active cell place of call.tables.
// Fails: kBadInput  in the order the reads are made (own cell, face pieces of the axes x, y, z, corners): a mark other
//                   than 0 and 1, a pressure that is not finite where the mark is 1 (cell_index the cell it belongs
//                   to, which may be a corner), or a face velocity that is not finite (face_piece_index the face piece)
FLUIDITY_CPU_AND_GPU inline CarriedPressureOfCell
ComputeCarriedPressureOfCell(const CarriedPressureCall& call, std::uint32_t cell_place) noexcept {
  // Step 1.
  const CommittedPressureAtCell own_cell = ReadCommittedPressureAt(call, cell_place);
  if (own_cell.failure.error != PressureError::kNone) {
    return {.failure = own_cell.failure};
  }
  const double own_or_fallback_pressure = own_cell.is_present ? own_cell.pressure : call.fallback_pressure;
  // Step 2.
  const CentreVelocity centre = ComputeCentreVelocity(call, cell_place);
  if (centre.failure.error != PressureError::kNone) {
    return {.failure = centre.failure};
  }
  const grid::CellId cell_id = grid::ToCellId(call.tables, {.value = cell_place});
  const grid::SizeLevel size_level = grid::ToSizeLevel(cell_id);
  const grid::CellCoord cell_coord = grid::ToCellCoord(cell_id);
  const double cell_width = grid::ComputeCellWidth(call.tables.frame, size_level);
  const AxisBackPoint back_x = ComputeAxisBackPoint(cell_coord.x, call.step_duration * centre.velocity.x, cell_width);
  const AxisBackPoint back_y = ComputeAxisBackPoint(cell_coord.y, call.step_duration * centre.velocity.y, cell_width);
  const AxisBackPoint back_z = ComputeAxisBackPoint(cell_coord.z, call.step_duration * centre.velocity.z, cell_width);
  if (!back_x.is_nameable || !back_y.is_nameable || !back_z.is_nameable) {
    return {.pressure = own_or_fallback_pressure};
  }
  // Step 3.
  double weighted_pressure_sum = 0;  // Pa
  double weight_sum = 0;
  for (std::uint32_t corner = 0; corner < 8; ++corner) {
    const auto upper_x = static_cast<std::int32_t>(corner & 1U);
    const auto upper_y = static_cast<std::int32_t>((corner >> 1U) & 1U);
    const auto upper_z = static_cast<std::int32_t>((corner >> 2U) & 1U);
    const double weight_x = upper_x != 0 ? back_x.fraction : 1.0 - back_x.fraction;
    const double weight_y = upper_y != 0 ? back_y.fraction : 1.0 - back_y.fraction;
    const double weight_z = upper_z != 0 ? back_z.fraction : 1.0 - back_z.fraction;
    const double corner_weight = (weight_x * weight_y) * weight_z;
    if (!(corner_weight > 0)) {
      continue;
    }
    const grid::CellCoord corner_coord = {
        .x = back_x.lower_corner_coord + upper_x,
        .y = back_y.lower_corner_coord + upper_y,
        .z = back_z.lower_corner_coord + upper_z,
    };
    if (!grid::ComputeIsCoordInRange(corner_coord)) {
      continue;
    }
    const grid::CellPlaceIndex corner_place =
        grid::FindCellPlace(call.tables, grid::ToCellId(size_level, corner_coord));
    if (!grid::ComputeIsActiveCellPlace(call.tables, corner_place)) {
      continue;
    }
    const CommittedPressureAtCell corner_cell = ReadCommittedPressureAt(call, corner_place.value);
    if (corner_cell.failure.error != PressureError::kNone) {
      return {.failure = corner_cell.failure};
    }
    if (corner_cell.is_present) {
      weighted_pressure_sum += corner_weight * corner_cell.pressure;
      weight_sum += corner_weight;
    }
  }
  // Step 4.
  if (!(weight_sum > 0)) {
    return {.pressure = own_or_fallback_pressure};
  }
  return {.pressure = weighted_pressure_sum / weight_sum};
}

// The failure key of the carried item `item_in_range`: the pass kPassCarriedCells and the cell place of the whole grid,
// so the keys of two ranges of one grid order alike. A place that does not fit the 56 bits gives
// kInternalFaultFailureKey.
FLUIDITY_CPU_AND_GPU inline std::uint64_t
ComputeCarriedFailureKey(const CarriedPressureCall& call, std::uint64_t item_in_range) noexcept {
  const std::uint64_t first_place =
      std::uint64_t{call.blocks.first_block} * static_cast<std::uint64_t>(grid::kCellPlacesPerBlock);
  return ToPressureFailureKey(kPassCarriedCells, first_place + item_in_range, 0, 1);
}

// The carried pressure of one item: computes the cell that `item_in_range` names (item 0 is the first place of the
// first block of call.blocks) and writes it to call.carried_pressure. A place that is not an active cell is skipped,
// and on a failure nothing is written. Returns the failure of the item, or an empty failure (error kNone).
FLUIDITY_CPU_AND_GPU inline PressureFailure
ApplyCarriedPressureAt(const CarriedPressureCall& call, std::uint64_t item_in_range) noexcept {
  const std::uint64_t place =
      (std::uint64_t{call.blocks.first_block} * static_cast<std::uint64_t>(grid::kCellPlacesPerBlock)) + item_in_range;
  const auto cell_place = static_cast<std::uint32_t>(place);
  if (!grid::ComputeIsActiveCellPlace(call.tables, {.value = cell_place})) {
    return {};
  }
  const CarriedPressureOfCell carried = ComputeCarriedPressureOfCell(call, cell_place);
  if (carried.failure.error != PressureError::kNone) {
    return carried.failure;
  }
  call.carried_pressure[cell_place] = carried.pressure;
  return {};
}

// The failure of the item `item_in_range` when its failure key is `failure_key`, else an empty failure. It writes
// nothing, so a launch that reads the failure after the carrying pass writes no pressure twice: a failing cell was not
// written, and computing it again fails the same way.
FLUIDITY_CPU_AND_GPU inline PressureFailure FindCarriedFailureIfKeyMatches(
    const CarriedPressureCall& call,
    std::uint64_t item_in_range,
    std::uint64_t failure_key
) noexcept {
  if (ComputeCarriedFailureKey(call, item_in_range) != failure_key) {
    return {};
  }
  const std::uint64_t place =
      (std::uint64_t{call.blocks.first_block} * static_cast<std::uint64_t>(grid::kCellPlacesPerBlock)) + item_in_range;
  const auto cell_place = static_cast<std::uint32_t>(place);
  if (!grid::ComputeIsActiveCellPlace(call.tables, {.value = cell_place})) {
    return {};
  }
  return ComputeCarriedPressureOfCell(call, cell_place).failure;
}

}  // namespace fluidity::pressure
