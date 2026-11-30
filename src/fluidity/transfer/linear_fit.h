// The least-squares line through the source faces of a fill, and the streamed form that computes it.
//
// Purpose: fit `value ~ constant + change . offset` over any number of source faces in fixed memory, and say whether
//   the sources pin the fit down.
//
// Idea: a face with no particle of its own is filled from the faces near it. Each source gives one equation
//   `constant + change . offset = value`, with the offset in cell widths. Radius 3 has 125 sources and radius 4 has
//   343, so the equations are not kept. Each source is rotated into a 4x4 triangle and a right side of 4 numbers by
//   Givens rotations, column by column. The triangle holds what a QR of all the equations would hold, so the fit
//   needs 20 doubles whatever the number of sources.
//   Whether the sources pin the fit down comes from a QR of that triangle that moves the column with the most left to
//   explain to the front at each step. In exact arithmetic its pivots are the pivots of the same QR of all the
//   equations, because both have the same columns' lengths and angles. A pivot at or below kFillPivotTolerance
//   times the first (largest) pivot means the offsets lie, within that ratio, on a plane, on a line or at a point, or
//   are fewer than four distinct places: the fit is not used. The ratio keeps the test the same under a uniform scale
//   of the whole system. The values never enter a pivot, so they do not affect the test; the offsets alone do, and
//   scaling them alone changes the ratio.
//
// Words:
//   offset   the source face's centre minus the filled face's centre, in cell widths of the filled face's cell
//   pivot    the diagonal entry a column ends with in a QR: how much of that column the earlier columns do not
//            already explain
//   rank     the number of columns the offsets pin down: 4 is full rank, fewer is rank loss
// Owns:    LinearFitAccumulator, LinearFit, ApplyFitSource, SolveLinearFit
// Uses:    Vec3 (base/vec3.h), math::Sqrt and math::Abs (base/scalar_math.h), FLUIDITY_CPU_AND_GPU
//          (base/cpu_and_gpu.h), kFillPivotTolerance (transfer/transfer_settings.h)
// Used by: the fill of a face (transfer/fill_face.h)
// Read:    docs/method-paper/fluidity-method.typ <sec-transfer>
//          Golub and Van Loan, Matrix Computations, QR with column pivoting

#pragma once

#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/base/vec3.h"
#include "fluidity/transfer/transfer_settings.h"

namespace fluidity::transfer {

// The 4x4 triangle and the pivoted system are plain C arrays inside structs, not std::array: the CUDA compiler does
// not index a std::array, and these headers are shared with GPU code.
// NOLINTBEGIN(modernize-avoid-c-arrays)

// The running state of a fit: the equations seen so far, reduced to a 4x4 triangle and its right side. A new
// accumulator holds zeros, which is the state before any source. Columns are the constant and the offset along X, Y
// and Z, in that order.
struct LinearFitAccumulator {
  // Entry [equation line][column], zero below the diagonal. The constant column has no unit; X, Y and Z are in cell
  // widths.
  double upper_triangle[4][4] = {};
  // One entry per equation line of the triangle, in the unit of the values.
  double right_side[4] = {};
};

// The fitted line at the filled face.
struct LinearFit {
  double value;  // The constant: the fitted value at offset 0, in the unit of the sources' values. 0 on rank loss.
  Vec3 change;  // The fitted change per cell width along X, Y and Z, in the unit of the values. Zero on rank loss.
  bool has_full_rank;  // False when the offsets do not pin the fit down. Then value and change are 0.
};

// Adds the equation `constant + change . offset = value` of one source to the accumulator.
//
// Method: rotates the equation [1, offset | value] into the triangle by one Givens rotation per column, from the
//   constant to Z. A column whose entry in the equation is exactly zero needs no rotation. The result depends on the
//   order of the calls, in the last bits only.
// Units: the offset is in cell widths and the value in the unit of the quantity fitted.
// Failure: none reported. A non-finite offset makes the triangle non-finite, and the solve then reports rank loss.
//   The rank depends on the offsets only: the value never enters a pivot. A non-finite value gives a non-finite
//   fitted value with full rank, so the caller checks its values before any fit.
FLUIDITY_CPU_AND_GPU inline void
ApplyFitSource(LinearFitAccumulator& accumulator, Vec3 offset_in_cell_widths, double value) {
  double equation_row[4] = {1.0, offset_in_cell_widths.x, offset_in_cell_widths.y, offset_in_cell_widths.z};
  double equation_right_side = value;
  for (int column = 0; column < 4; ++column) {
    const double row_entry = equation_row[column];
    if (row_entry == 0.0) {
      continue;
    }
    const double triangle_entry = accumulator.upper_triangle[column][column];
    const double rotation_length = math::Sqrt(triangle_entry * triangle_entry + row_entry * row_entry);
    const double cosine = triangle_entry / rotation_length;
    const double sine = row_entry / rotation_length;
    for (int later_column = column; later_column < 4; ++later_column) {
      const double triangle_part = accumulator.upper_triangle[column][later_column];
      const double row_part = equation_row[later_column];
      accumulator.upper_triangle[column][later_column] = cosine * triangle_part + sine * row_part;
      equation_row[later_column] = cosine * row_part - sine * triangle_part;
    }
    const double triangle_right_part = accumulator.right_side[column];
    accumulator.right_side[column] = cosine * triangle_right_part + sine * equation_right_side;
    equation_right_side = cosine * equation_right_side - sine * triangle_right_part;
  }
}

namespace detail {

// The triangle and its right side while the columns are moved to their pivots, and which unknown each column holds.
struct PivotedSystem {
  // Four equation lines of four triangle entries (the constant with no unit, X, Y, Z in cell widths), then the right
  // side, in the unit of the values.
  double entries[4][5];
  int unknown_of_column[4];  // 0 for the constant, 1 for X, 2 for Y, 3 for Z.
};

// Copies the accumulator into a system whose columns are in the order constant, X, Y, Z.
FLUIDITY_CPU_AND_GPU inline PivotedSystem BuildPivotedSystem(const LinearFitAccumulator& accumulator) {
  PivotedSystem system = {.entries = {}, .unknown_of_column = {0, 1, 2, 3}};
  for (int equation_index = 0; equation_index < 4; ++equation_index) {
    for (int column = 0; column < 4; ++column) {
      system.entries[equation_index][column] = accumulator.upper_triangle[equation_index][column];
    }
    system.entries[equation_index][4] = accumulator.right_side[equation_index];
  }
  return system;
}

// Finds, among the columns `step` to 3, the one with the largest squared length over the equation lines `step` to 3.
// Ties go to the lower column. A NaN length never wins, so a system of NaN keeps column `step`.
FLUIDITY_CPU_AND_GPU inline int FindLongestColumn(const PivotedSystem& system, int step) {
  int longest_column = step;
  double longest_squared_length = -1.0;
  for (int column = step; column < 4; ++column) {
    double squared_length = 0.0;
    for (int equation_index = step; equation_index < 4; ++equation_index) {
      squared_length += system.entries[equation_index][column] * system.entries[equation_index][column];
    }
    if (squared_length > longest_squared_length) {
      longest_squared_length = squared_length;
      longest_column = column;
    }
  }
  return longest_column;
}

// Swaps two columns of the system, with the unknowns they hold.
FLUIDITY_CPU_AND_GPU inline void ApplyColumnSwap(PivotedSystem& system, int first_column, int second_column) {
  for (auto& equation_line : system.entries) {
    const double swapped_entry = equation_line[first_column];
    equation_line[first_column] = equation_line[second_column];
    equation_line[second_column] = swapped_entry;
  }
  const int swapped_unknown = system.unknown_of_column[first_column];
  system.unknown_of_column[first_column] = system.unknown_of_column[second_column];
  system.unknown_of_column[second_column] = swapped_unknown;
}

// Zeroes the entries below the diagonal in column `step` by one Givens rotation with each later equation line.
FLUIDITY_CPU_AND_GPU inline void ApplyEliminationBelowPivot(PivotedSystem& system, int step) {
  for (int equation_index = step + 1; equation_index < 4; ++equation_index) {
    const double lower_entry = system.entries[equation_index][step];
    if (lower_entry == 0.0) {
      continue;
    }
    const double pivot_entry = system.entries[step][step];
    const double rotation_length = math::Sqrt(pivot_entry * pivot_entry + lower_entry * lower_entry);
    const double cosine = pivot_entry / rotation_length;
    const double sine = lower_entry / rotation_length;
    for (int column = step; column < 5; ++column) {
      const double pivot_line_part = system.entries[step][column];
      const double lower_line_part = system.entries[equation_index][column];
      system.entries[step][column] = cosine * pivot_line_part + sine * lower_line_part;
      system.entries[equation_index][column] = cosine * lower_line_part - sine * pivot_line_part;
    }
  }
}

// Solves the triangular system from its last line up and puts each unknown back in its own place.
FLUIDITY_CPU_AND_GPU inline LinearFit SolveByBackSubstitution(const PivotedSystem& system) {
  double unknown_value[4] = {0.0, 0.0, 0.0, 0.0};
  for (int equation_index = 3; equation_index >= 0; --equation_index) {
    double remaining = system.entries[equation_index][4];
    for (int column = equation_index + 1; column < 4; ++column) {
      remaining -= system.entries[equation_index][column] * unknown_value[system.unknown_of_column[column]];
    }
    unknown_value[system.unknown_of_column[equation_index]] =
        remaining / system.entries[equation_index][equation_index];
  }
  return {
      .value = unknown_value[0],
      .change = Vec3{.x = unknown_value[1], .y = unknown_value[2], .z = unknown_value[3]},
      .has_full_rank = true,
  };
}

}  // namespace detail

// Solves the fit from the accumulated triangle, and says whether the sources pinned it down.
//
// Method: for each step moves the column with the largest remaining length (the first among equals) to the front,
//   zeroes the entries below its diagonal by Givens rotations and records the pivot. The first pivot is the largest.
//   Full rank needs every pivot to be above kFillPivotTolerance times the first one. Back substitution then gives
//   the value and the change.
// Failure: has_full_rank is false for an empty accumulator, for offsets on a plane or a line within the ratio, and
//   for non-finite offsets. value and change are then 0. The rank depends on the offsets only, so a non-finite value
//   in the right side gives full rank and a non-finite value and change.
FLUIDITY_CPU_AND_GPU inline LinearFit SolveLinearFit(const LinearFitAccumulator& accumulator) {
  detail::PivotedSystem system = detail::BuildPivotedSystem(accumulator);
  double largest_pivot = 0.0;
  bool has_full_rank = true;
  for (int step = 0; step < 4; ++step) {
    const int longest_column = detail::FindLongestColumn(system, step);
    if (longest_column != step) {
      detail::ApplyColumnSwap(system, step, longest_column);
    }
    detail::ApplyEliminationBelowPivot(system, step);
    const double pivot = math::Abs(system.entries[step][step]);
    if (step == 0) {
      largest_pivot = pivot;
    }
    // Written so that a NaN pivot is not large enough.
    const bool pivot_is_large_enough = pivot > kFillPivotTolerance * largest_pivot;
    has_full_rank = has_full_rank && pivot_is_large_enough;
  }
  if (!has_full_rank) {
    return {.value = 0.0, .change = Vec3{.x = 0.0, .y = 0.0, .z = 0.0}, .has_full_rank = false};
  }
  return detail::SolveByBackSubstitution(system);
}

// Fits the sources in the order given: the same as ApplyFitSource for each source on a new accumulator, then
// SolveLinearFit. There is no cap on `source_count`. For tests and for callers that already hold the sources.
//
// Preconditions: `offsets_in_cell_widths` and `values` each hold `source_count` entries; `source_count` is 0 or more.
FLUIDITY_CPU_AND_GPU inline LinearFit
SolveLinearFit(const Vec3* offsets_in_cell_widths, const double* values, int source_count) {
  LinearFitAccumulator accumulator;
  for (int source = 0; source < source_count; ++source) {
    ApplyFitSource(accumulator, offsets_in_cell_widths[source], values[source]);
  }
  return SolveLinearFit(accumulator);
}

// NOLINTEND(modernize-avoid-c-arrays)

}  // namespace fluidity::transfer
