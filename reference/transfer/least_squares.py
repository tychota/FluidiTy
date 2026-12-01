"""Exact least-squares reference for the two fits of the transfer module (Z-up).

Purpose: give the streamed QR of a fill (transfer/linear_fit.h) and the Cholesky spread solve of a particle's fitted
  change (transfer/velocity_fit.h) an answer that shares no code with them. The normal equations are solved with
  `fractions.Fraction` on the double inputs. A fill rounds nothing until its answer is converted to a double once. A
  spread first centres its offsets and values on their weighted means in doubles, with the same operations in the
  same order as the C++ test, then solves the centred system exactly (the centring costs at most 3.1e-16 U).
  No NumPy, no LAPACK, no hand written QR or Cholesky.

Why exact: for data a small distance off a plane no double method is a reference (NumPy is 5e-5 U off the exact
  answer there). The cases below are lattice sets as the grid builds them, where the exact answer is well defined and
  both C++ fits are expected within 1e-9 U of it.

Words:
  offset          a source face's centre minus the filled face's centre (the fill), or minus the particle (the spread),
                  in cell widths
  fill fit        the plane `value + change . offset` through the sources of a fill
  fitted change   the plane `change . offset` through weighted sources, no constant; offsets and values are centred
                  on their weighted means first (A114)
  pivot share     the smallest pivot of the exact Cholesky factorisation of the spread, over the spread's trace
  U               the largest |value| of a case

Cases file: one case per line, `kind count offsets... weights... values... expected...`, every number float.hex.
  offsets are x, y, z per source. expected is 7 numbers: the fill value, the fill change (3), the fitted change (3).
  A fill the reference finds flat writes `nan` for its 4 numbers; a spread whose pivot share is below
  NO_INVERSE_PIVOT_SHARE writes `nan` for its 3 numbers (the grid gives it no inverse).
"""

import math
import random
from fractions import Fraction
from pathlib import Path

SEED = 20261114
NON_LINEAR_COUNT = 16
SPREAD_COUNT = 12
FILL_COUNT = 12
MANY_SOURCE_COUNT = 6
ACCEPTED_PIVOT_SHARE = 2e-12
NO_INVERSE_PIVOT_SHARE = 5e-13
NO_INVERSE_INDEX = 5
NEAR_FLOOR_INDEX = 7
PLATE_PIVOT_SHARE = 1e-8


def _solve(matrix, right_side):
    """Solves matrix x = right_side over Fractions; returns None when the matrix is singular."""
    size = len(right_side)
    rows = [[Fraction(entry) for entry in matrix[i]] + [Fraction(right_side[i])] for i in range(size)]
    for column in range(size):
        pivot_row = next((i for i in range(column, size) if rows[i][column] != 0), None)
        if pivot_row is None:
            return None
        rows[column], rows[pivot_row] = rows[pivot_row], rows[column]
        for i in range(size):
            if i != column:
                factor = rows[i][column] / rows[column][column]
                rows[i] = [rows[i][k] - factor * rows[column][k] for k in range(size + 1)]
    return [rows[i][size] / rows[i][i] for i in range(size)]


def fill_fit(offsets, values):
    """Returns (value, change) of the least-squares plane through the sources, or None when it is flat."""
    equations = [[Fraction(1)] + [Fraction(c) for c in offset] for offset in offsets]
    normal = [[sum(row[i] * row[j] for row in equations) for j in range(4)] for i in range(4)]
    right_side = [sum(row[i] * Fraction(value) for row, value in zip(equations, values)) for i in range(4)]
    solution = _solve(normal, right_side)
    if solution is None:
        return None
    return float(solution[0]), tuple(float(c) for c in solution[1:])


def fitted_change(weights, centred_offsets, values):
    """Returns the weighted least-squares change `change . offset`, or None when the spread is singular."""
    w = [Fraction(weight) for weight in weights]
    r = [[Fraction(c) for c in offset] for offset in centred_offsets]
    spread = [[sum(w[n] * r[n][i] * r[n][j] for n in range(len(w))) for j in range(3)] for i in range(3)]
    right_side = [sum(w[n] * Fraction(values[n]) * r[n][i] for n in range(len(w))) for i in range(3)]
    solution = _solve(spread, right_side)
    return None if solution is None else tuple(float(c) for c in solution)


def pivot_share(weights, centred_offsets):
    """Returns the smallest exact Cholesky pivot of the spread over its trace (0 when singular)."""
    w = [Fraction(weight) for weight in weights]
    r = [[Fraction(c) for c in offset] for offset in centred_offsets]
    s = [[sum(w[n] * r[n][i] * r[n][j] for n in range(len(w))) for j in range(3)] for i in range(3)]
    trace = s[0][0] + s[1][1] + s[2][2]
    pivots = []
    for column in range(3):
        pivot = s[column][column]
        if pivot <= 0:
            return 0.0
        pivots.append(pivot)
        for i in range(column + 1, 3):
            factor = s[i][column] / pivot
            for j in range(column + 1, i + 1):
                s[i][j] -= factor * s[j][column]
                s[j][i] = s[i][j]
    return float(min(pivots) / trace)


def centre(weights, offsets, values):
    """Returns (centred offsets, centred values) with the same double operations, in order, as the C++ test."""
    weight_sum = 0.0
    for weight in weights:
        weight_sum += weight
    scale = 1.0 / weight_sum
    mean = []
    for axis in range(3):
        total = 0.0
        for weight, offset in zip(weights, offsets):
            total += weight * offset[axis]
        mean.append(total * scale)
    value_total = 0.0
    for weight, value in zip(weights, values):
        value_total += weight * value
    value_mean = value_total * scale
    centred_offsets = [tuple(offset[axis] - mean[axis] for axis in range(3)) for offset in offsets]
    return centred_offsets, [value - value_mean for value in values]


def _field(rng_terms, point):
    constant, gradient, amplitude = rng_terms
    x, y, z = point
    linear = constant + gradient[0] * x + gradient[1] * y + gradient[2] * z
    return linear + amplitude * math.sin(2.0 * x) * math.cos(y)


def _random_field(rng):
    return rng.uniform(-3.0, 3.0), [rng.uniform(-2.0, 2.0) for _ in range(3)], 0.2


def _curve(distance):
    distance = abs(distance)
    if distance < 0.5:
        return 0.75 - distance * distance
    if distance < 1.5:
        return 0.5 * (1.5 - distance) * (1.5 - distance)
    return 0.0


def _lattice(counts, spacing):
    axes = [[(i - (n - 1) / 2.0) * spacing for i in range(n)] for n in counts]
    return [(x, y, z) for x in axes[0] for y in axes[1] for z in axes[2]]


def _non_linear_case(rng, index):
    while True:
        counts = [rng.randint(4, 7) if index < MANY_SOURCE_COUNT else rng.randint(2, 4) for _ in range(3)]
        count = counts[0] * counts[1] * counts[2]
        if (index < MANY_SOURCE_COUNT and count >= 65) or (index >= MANY_SOURCE_COUNT and count >= 8):
            break
    offsets = _lattice(counts, 0.5)
    weights = [rng.uniform(0.1, 1.0) for _ in offsets]
    values = [math.sin(3.0 * x) + y * y - z for x, y, z in offsets]
    return "non_linear", offsets, weights, values


def _nearby_faces(has_size_step):
    """Face positions of one axis near a cell: integer x, half-integer y and z. At a size step the particle's cell is
    [-1, 0] in x, the 1 m cells of [0, 1] touch it, and beyond them the cells of half the width fill
    [1, 2] x [-1, 1] x [-1, 1]. The pieces at x = 1 are the far faces of the touching cells: 16 pieces of a quarter of
    the area at quarter positions inside |y|, |z| < 1, and pieces of area 1 at half-integer y and z outside it. The
    faces at x = 1.5 belong to cells that do not touch the particle's cell and are not listed. Returns (position, area
    factor) pairs; the grid's own list for the two size step particles, checked at this commit, has the same 39
    offsets and weights."""
    faces = []
    coarse = [j + 0.5 for j in range(-3, 3)]
    for x in range(-1, 3):
        if has_size_step and x >= 1:
            continue
        faces += [((float(x), y, z), 1.0) for y in coarse for z in coarse]
    if has_size_step:
        fine = [-0.75, -0.25, 0.25, 0.75]
        faces += [((1.0, y, z), 0.25) for y in fine for z in fine]
        faces += [((1.0, y, z), 1.0) for y in coarse for z in coarse if max(abs(y), abs(z)) > 1.0]
    return faces


def _spread_case(rng, index):
    """Faces of one axis around a particle 1e-3 to 2e-7 cells from a cell edge, weights as the grid gives them."""
    has_size_step = index >= SPREAD_COUNT - 2
    has_plate = index % 2 == 1 or has_size_step
    nearby_faces = _nearby_faces(has_size_step)
    while True:
        # The case NO_INVERSE_INDEX sits so close to the edge that the grid gives its spread no inverse.
        if index == NO_INVERSE_INDEX:
            exponent_range = (-6.7, -6.2)
        elif index == NEAR_FLOOR_INDEX:
            exponent_range = (-6.2, -5.7)
        else:
            exponent_range = (-6.0, -5.0) if index % 4 == 3 else (-6.0, -3.0)
        edge_distance = 10 ** rng.uniform(*exponent_range)
        # At a size step the half-width layer x = 1 is the far one: it gets the particle's thin side.
        particle_side = -1.0 if has_size_step else rng.choice([1.0, -1.0])
        particle = (
            particle_side * (0.5 - edge_distance),
            rng.uniform(-0.5, 0.5),
            rng.uniform(-0.5, 0.5),
        )
        # A plate facing the layer x = 1 (or -1) at a small slant drops the far faces and leaves the cell's own layer
        # and the thin layer: the spread is then nearly flat along x.
        facing = 1.0 if particle[0] > 0.0 else -1.0
        normal = [facing, rng.gauss(0.0, 0.3), rng.gauss(0.0, 0.3)]
        length = math.sqrt(sum(c * c for c in normal))
        normal = [c / length for c in normal]
        plate_distance = rng.uniform(0.05, 0.4)
        offsets, weights = [], []
        for position, area_factor in nearby_faces:
            offset = tuple(position[a] - particle[a] for a in range(3))
            weight = _curve(offset[0]) * _curve(offset[1]) * _curve(offset[2]) * area_factor
            if weight <= 0.0:
                continue
            if has_plate and sum(n * c for n, c in zip(normal, offset)) > plate_distance:
                continue
            offsets.append(offset)
            weights.append(weight)
        if len(offsets) < 6:
            continue
        field = _random_field(rng)
        values = [_field(field, tuple(o[a] + particle[a] for a in range(3))) for o in offsets]
        centred_offsets, _ = centre(weights, offsets, values)
        share = pivot_share(weights, centred_offsets)
        if has_plate and share >= PLATE_PIVOT_SHARE:
            continue
        if index == NEAR_FLOOR_INDEX and not 2e-12 <= share <= 4e-12:
            continue
        if index == NO_INVERSE_INDEX and not 3e-13 <= share < NO_INVERSE_PIVOT_SHARE:
            continue
        if share > ACCEPTED_PIVOT_SHARE or share < NO_INVERSE_PIVOT_SHARE:
            return "spread", offsets, weights, values


def _fill_case(rng, index):
    """Lattice sources on one plane, plus one source a cell off it (full rank) or none (flat: rank loss)."""
    counts = [rng.randint(3, 7), rng.randint(3, 7)]
    normal_axis = rng.randrange(3)
    in_plane = _lattice(counts + [1], 1.0)
    offsets = []
    for x, y, _ in in_plane:
        offset = [x, y]
        offset.insert(normal_axis, 0.0)
        offsets.append(tuple(offset))
    if index < FILL_COUNT // 2:
        off_plane = list(rng.choice(in_plane)[:2])
        off_plane.insert(normal_axis, 1.0)
        offsets.append(tuple(off_plane))
    weights = [rng.uniform(0.1, 1.0) for _ in offsets]
    field = _random_field(rng)
    values = [_field(field, offset) for offset in offsets]
    return ("fill_full_rank" if index < FILL_COUNT // 2 else "fill_flat"), offsets, weights, values


def _expected_numbers(offsets, weights, values):
    fill = fill_fit(offsets, values)
    fill_numbers = [math.nan] * 4 if fill is None else [fill[0], *fill[1]]
    centred_offsets, centred_values = centre(weights, offsets, values)
    share = pivot_share(weights, centred_offsets)
    change = fitted_change(weights, centred_offsets, centred_values) if share > ACCEPTED_PIVOT_SHARE else None
    return fill_numbers + ([math.nan] * 3 if change is None else list(change))


def write_cases(path):
    """Writes the 40 cases to `path`: 16 non-linear, 12 spread stencils, 12 fills."""
    rng = random.Random(SEED)
    cases = [_non_linear_case(rng, i) for i in range(NON_LINEAR_COUNT)]
    cases += [_spread_case(rng, i) for i in range(SPREAD_COUNT)]
    cases += [_fill_case(rng, i) for i in range(FILL_COUNT)]
    lines = []
    for kind, offsets, weights, values in cases:
        numbers = [c for offset in offsets for c in offset] + weights + values
        numbers += _expected_numbers(offsets, weights, values)
        lines.append(" ".join([kind, str(len(values)), *(float(n).hex() for n in numbers)]))
    Path(path).write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    write_cases(Path(__file__).resolve().parents[2] / "tests" / "transfer" / "data" / "least_squares_cases.txt")
