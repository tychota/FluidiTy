// The per-cell items of the rate point builder: the viscosity of a cell and its stretch points.
//
// Purpose: give the CPU builder, and later the GPU builder, the same code for one cell, so both write the same bits.
//
// Idea: a cell's viscosity is the volume-weighted mean over the ingredients of the liquid in it. A cell that holds
//   liquid by its geometry but no particle takes the value of a touching cell that has particles, the one with the
//   lowest CellId. A stretch point measures how fast the liquid of a cell stretches along one axis. The cell's liquid
//   leaves through its high side and enters through its low side, so the stretch rate is the outflow minus the inflow
//   divided by the cell's open volume: each face piece adds `sign x open_area / open_volume` times its velocity, with
//   sign +1 on the high side and -1 on the low side. The part of the flow that a moving solid pushes through a blocked
//   piece is known, so it goes into `rate_from_solids` as `sign x solid_volume_rate / open_volume`. Pressure counts
//   the same face pieces with the same values, so in a cell with an equation the three stretch rates of the cell add
//   up to minus its flow imbalance over its open volume. The divisor is the open volume, the part of the cell outside
//   every solid, so a cell cut by the liquid surface keeps the exact derivative; the weight uses the filled volume,
//   the liquid that the point stands for.
//
// Words:
//   open volume    the part of a cell outside every solid, in m3 (pressure/geometry_types.h)
//   filled volume  the part of a cell that is liquid and outside every solid, in m3
//   item           the work for one cell: its viscosity, or its three stretch points
//
// Owns:    RatePointItemResult, CellViscosityResult, ComputeViscosityOfIngredients, ComputeCellViscosity,
//          ComputeStretchCoefficientCount, StretchPieceValues, ComputeStretchPieceValues, StretchPointOutputs,
//          BuildStretchPointsOfCell
// Uses:    Axis (base/axis.h), FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h), math::IsFinite (base/scalar_math.h),
//          GridTables, FindCellLow, ToCellId, ToAxis (grid/grid_tables.h), FindFacePieces, FindTouchingCells
//          (grid/touching_cells.h), the id types (grid/grid_ids.h), CellGeometry, FacePieceGeometry
//          (pressure/geometry_types.h), DeformationRatePoint, FaceCoefficient, RatePointKind, ComputeStretchWeight,
//          ComputeMixtureViscosity (viscosity/deformation_rate.h), ViscosityError (viscosity/viscosity_error.h)
// Used by: the rate point builder (viscosity/rate_points_cpu.cc) and the tests of the steps
// Read:    docs/method-paper/fluidity-method.typ <sec-viscosity-rate-points>

#pragma once

#include <cstdint>

#include "fluidity/base/axis.h"
#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/touching_cells.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/viscosity/deformation_rate.h"
#include "fluidity/viscosity/viscosity_error.h"

namespace fluidity::viscosity {

// What one item found: the error, the face piece that caused it when one did, and the offending value. error is kNone
// when the item succeeded.
struct RatePointItemResult {
  ViscosityError error = ViscosityError::kNone;
  std::uint32_t face_place =
      grid::kNoIndex;  // The face place of the failing piece; kNoIndex when no piece is to blame.
  double magnitude = 0;  // The offending value, in the unit of the quantity.
};

// The viscosity of one cell and what the item found.
struct CellViscosityResult {
  double viscosity = 0;  // Pa s. 0 on failure.
  RatePointItemResult item{};
};

// Computes the viscosity of the liquid of one cell from the volume of each ingredient in it (Pa s).
//
// Method: ComputeMixtureViscosity over the ingredient volumes. Only their ratios count, which are the ingredient
//   fractions ingredient_volume / current_volume whenever the ingredients add up to the current volume.
// Fails: kBadInput   an ingredient volume is negative or not finite (magnitude the volume)
//        kNotFinite  the mixture is not finite (magnitude the mixture)
// Requires: ingredient_viscosity holds ingredient_count finite values that are not negative; ingredient_volume holds
//   ingredient_count values.
FLUIDITY_CPU_AND_GPU inline CellViscosityResult ComputeViscosityOfIngredients(
    const double* ingredient_volume,
    const double* ingredient_viscosity,
    int ingredient_count
) {
  for (int ingredient = 0; ingredient < ingredient_count; ++ingredient) {
    const double volume = ingredient_volume[ingredient];
    if (!math::IsFinite(volume) || volume < 0.0) {
      return {.item = {.error = ViscosityError::kBadInput, .magnitude = volume}};
    }
  }
  const double mixture = ComputeMixtureViscosity(ingredient_volume, ingredient_viscosity, ingredient_count);
  if (!math::IsFinite(mixture)) {
    return {.item = {.error = ViscosityError::kNotFinite, .magnitude = mixture}};
  }
  return {.viscosity = mixture};
}

// The arrays the viscosity of a cell is read from.
struct CellAmountsOnProcessor {
  const double* current_volume;  // m3, by cell place.
  const double* ingredient_volume;  // m3, cell place x ingredient_count + ingredient index.
  const double* ingredient_viscosity;  // Pa s, by ingredient index.
  int ingredient_count;
};

// Computes the viscosity of the liquid of the active cell at `cell` (Pa s).
//
// Method: a cell with current_volume above 0 takes the mixture of its own ingredients. A cell with none takes the
//   mixture of the touching cell that has current_volume above 0 and the lowest CellId (a touching cell shares a side,
//   an edge or a corner, FindTouchingCells); without such a cell it is 0. The neighbour's value is its own mixture,
//   never a value it took from another cell, so the result does not depend on the order of the cells.
// Units: Pa s.
// Example: a cell with no particle between two cells with particles, of viscosity 2 and 5 Pa s and the lower CellId
//   2: the cell has 2 Pa s.
// Fails: as ComputeViscosityOfIngredients, for the cell or for the neighbour it reads.
// Requires: `cell` is an active place of `tables`, and the arrays cover it and its touching cells.
FLUIDITY_CPU_AND_GPU inline CellViscosityResult
ComputeCellViscosity(const grid::GridTables& tables, grid::CellPlaceIndex cell, const CellAmountsOnProcessor& amounts) {
  const auto ingredient_count = static_cast<std::uint64_t>(amounts.ingredient_count);
  if (amounts.current_volume[cell.value] > 0.0) {
    return ComputeViscosityOfIngredients(
        amounts.ingredient_volume + (std::uint64_t{cell.value} * ingredient_count),
        amounts.ingredient_viscosity,
        amounts.ingredient_count
    );
  }
  const grid::TouchingCells touching = grid::FindTouchingCells(tables, cell);
  grid::CellPlaceIndex lowest_cell{.value = grid::kNoIndex};
  std::uint64_t lowest_id = 0;
  for (int touching_number = 0; touching_number < touching.count; ++touching_number) {
    const grid::CellPlaceIndex touching_cell = touching.cells[touching_number];
    if (!(amounts.current_volume[touching_cell.value] > 0.0)) {
      continue;
    }
    const std::uint64_t touching_id = grid::ToCellId(tables, touching_cell).value;
    if (lowest_cell.value == grid::kNoIndex || touching_id < lowest_id) {
      lowest_cell = touching_cell;
      lowest_id = touching_id;
    }
  }
  if (lowest_cell.value == grid::kNoIndex) {
    return {};
  }
  return ComputeViscosityOfIngredients(
      amounts.ingredient_volume + (std::uint64_t{lowest_cell.value} * ingredient_count),
      amounts.ingredient_viscosity,
      amounts.ingredient_count
  );
}

// Counts the coefficients the three stretch points of the active cell at `cell` hold: its face pieces with an open
// area above 0, on every side (a piece with no open area is blocked and adds no coefficient).
//
// Example: a cell with all six sides open as one piece each: 6. The same cell with its high x side blocked: 5.
// Requires: `cell` is an active place of `tables`; `face_pieces` covers the cell's face places.
FLUIDITY_CPU_AND_GPU inline std::int32_t ComputeStretchCoefficientCount(
    const grid::GridTables& tables,
    const pressure::FacePieceGeometry* face_pieces,
    grid::CellPlaceIndex cell
) {
  const grid::CellFacePieces pieces = grid::FindFacePieces(tables, cell);
  std::int32_t coefficient_count = 0;
  for (int piece = 0; piece < pieces.count; ++piece) {
    if (face_pieces[pieces.faces[piece].value].open_area > 0.0) {
      ++coefficient_count;
    }
  }
  return coefficient_count;
}

// Where BuildStretchPointsOfCell writes: three points, one per axis in x, y, z order, and the coefficients of all
// three one after the other from first_coefficient.
struct StretchPointOutputs {
  DeformationRatePoint* points;  // 3 entries.
  FaceCoefficient* coefficients;  // The whole coefficient array; the cell's start at first_coefficient.
  std::int32_t first_coefficient;  // Index into `coefficients` of the first coefficient of the x point.
};

// What one face piece adds to a stretch point.
struct StretchPieceValues {
  double coefficient = 0;  // 1/m: sign x open_area / open_volume.
  double solid_rate = 0;  // 1/s: sign x solid_volume_rate / open_volume.
  RatePointItemResult item{};
};

// Computes what the face piece `face` of the active cell at `cell` adds to the stretch point of its axis: the sign is
// +1 when the cell is the piece's low end (the piece is on the cell's high side) and -1 otherwise.
// Fails: kBadInput   the piece has a negative open area (magnitude the area, face_place the piece)
//        kNotFinite  the coefficient or the solid rate is not finite (face_place the piece)
FLUIDITY_CPU_AND_GPU inline StretchPieceValues ComputeStretchPieceValues(
    const grid::GridTables& tables,
    grid::CellPlaceIndex cell,
    grid::FacePlaceIndex face,
    const pressure::FacePieceGeometry& piece_geometry,
    double open_volume
) {
  if (piece_geometry.open_area < 0.0) {
    const RatePointItemResult bad_area = {
        .error = ViscosityError::kBadInput,
        .face_place = face.value,
        .magnitude = piece_geometry.open_area,
    };
    return {.item = bad_area};
  }
  const bool is_high_side = grid::FindCellLow(tables, face).value == cell.value;
  const double side_sign = is_high_side ? 1.0 : -1.0;
  const double coefficient = side_sign * piece_geometry.open_area / open_volume;
  const double solid_rate = side_sign * piece_geometry.solid_volume_rate / open_volume;
  if (!math::IsFinite(coefficient)) {
    return {.item = {.error = ViscosityError::kNotFinite, .face_place = face.value, .magnitude = coefficient}};
  }
  if (!math::IsFinite(solid_rate)) {
    return {.item = {.error = ViscosityError::kNotFinite, .face_place = face.value, .magnitude = solid_rate}};
  }
  return {.coefficient = coefficient, .solid_rate = solid_rate};
}

// Writes the three stretch points of the active cell at `cell`.
//
// Method: for each axis, in x, y, z order, the face pieces of the cell on that axis in ascending face place. A piece
//   on the high side has sign +1, one on the low side -1 (the cell is the piece's low end on the high side). A piece
//   with open area above 0 adds the coefficient sign x open_area / open_volume. Every piece, blocked or not, adds
//   sign x solid_volume_rate / open_volume to rate_from_solids, the value pressure's flow imbalance adds for the
//   same piece. The weight is ComputeStretchWeight(viscosity, filled_volume).
// Units: coefficients in 1/m, rate_from_solids in 1/s, the weight in kg m2/s.
// Example: a cell of 0.1 m with open volume 1e-3 m3 whose x sides are open over 1e-2 m2 each: the coefficients of
//   the x point are -10 (low face) and +10 (high face), and a still liquid between two solids that move at 0.1 m/s
//   along +x through both sides (solid_volume_rate 1e-3 m3/s on each) has rate_from_solids +1 - 1 = 0.
// Fails: kBadInput   open_volume is not above 0 or not finite, or a piece has a negative open area (magnitude the
//                    value; face_place the piece for an area)
//        kNotFinite  a coefficient, a solid rate or the weight is not finite (face_place the piece for the first two)
// Requires: `cell` is an active place of `tables`; `cell_geometry` is its geometry with filled_volume above 0;
//   `face_pieces` covers its face places; viscosity (Pa s) is finite and not negative; `outputs` has room for 3 points
//   and ComputeStretchCoefficientCount(...) coefficients from first_coefficient.
FLUIDITY_CPU_AND_GPU inline RatePointItemResult BuildStretchPointsOfCell(
    const grid::GridTables& tables,
    const pressure::CellGeometry& cell_geometry,
    const pressure::FacePieceGeometry* face_pieces,
    grid::CellPlaceIndex cell,
    double viscosity,
    const StretchPointOutputs& outputs
) {
  const double open_volume = cell_geometry.open_volume;
  if (!math::IsFinite(open_volume) || !(open_volume > 0.0)) {
    return {.error = ViscosityError::kBadInput, .magnitude = open_volume};
  }
  const double point_weight = ComputeStretchWeight(viscosity, cell_geometry.filled_volume);
  if (!math::IsFinite(point_weight)) {
    return {.error = ViscosityError::kNotFinite, .magnitude = point_weight};
  }
  const grid::CellFacePieces pieces = grid::FindFacePieces(tables, cell);
  std::int32_t next_coefficient = outputs.first_coefficient;
  for (int axis_number = 0; axis_number < 3; ++axis_number) {
    const auto axis = static_cast<Axis>(axis_number);
    const std::int32_t first_coefficient = next_coefficient;
    double rate_from_solids = 0.0;
    for (int piece = 0; piece < pieces.count; ++piece) {
      const grid::FacePlaceIndex face = pieces.faces[piece];
      if (grid::ToAxis(face) != axis) {
        continue;
      }
      const pressure::FacePieceGeometry piece_geometry = face_pieces[face.value];
      const StretchPieceValues values = ComputeStretchPieceValues(tables, cell, face, piece_geometry, open_volume);
      if (values.item.error != ViscosityError::kNone) {
        return values.item;
      }
      const double coefficient = values.coefficient;
      const double solid_rate = values.solid_rate;
      rate_from_solids += solid_rate;
      if (piece_geometry.open_area > 0.0) {
        outputs.coefficients[next_coefficient] = {.face_piece_index = face, .coefficient = coefficient};
        ++next_coefficient;
      }
    }
    if (!math::IsFinite(rate_from_solids)) {
      return {.error = ViscosityError::kNotFinite, .magnitude = rate_from_solids};
    }
    outputs.points[axis_number] = {
        .kind = RatePointKind::kStretch,
        .first_axis = axis,
        .second_axis = axis,
        .cell = grid::ToCellId(tables, cell),
        .first_coefficient = first_coefficient,
        .coefficient_count = next_coefficient - first_coefficient,
        .point_weight = point_weight,
        .rate_from_solids = rate_from_solids,
    };
  }
  return {};
}

}  // namespace fluidity::viscosity
