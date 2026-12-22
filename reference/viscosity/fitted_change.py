"""Exact reference for the choice of four fit positions and the linear fit through them (Z-up).

Purpose: give viscosity/fitted_change.h (ComputeFittedChange and ComputeFittedChangeFrom) an answer that shares no
  code with it. The choice follows main:native/src/liquid_adaptive_step_3d.cc:98-173 step by step, and the fit is
  solved with `fractions.Fraction` on the double inputs: nothing is rounded until a coefficient is converted to a
  double once, at the end.

Words:
  position        a face piece, or the cell's solid point, that the fit reads: (face place index, offset, sort key)
  offset          a position minus the cell centre, in cell widths
  sort key        cell widths squared: |offset|^2 for a face; for the solid point the squared offset of its surface
                  point before a slip length moves it (so the moved offset does not decide the choice)
  base            the candidate with the smallest (sort key, face place index); the solid point has place index
                  4294967295 (grid::kNoIndex) and so comes after every face of its key
  first           the first candidate in that order whose squared distance from the base is at least 1e-4
  second          the first whose squared cross product with the first's offset (both from the base) is at least 1e-4
  third           the first whose triple product with those two offsets is at least 1e-4 in magnitude
  coefficient     d(face velocity)/d(axis) per face, in 1/m: the offsets are in cell widths and divided by the width

Cases file: one case per line, every real number float.hex.
  `count cell_width` then per position `face_place_index offset_x offset_y offset_z sort_key`, then either
  `too_few` or `ok pick_base pick_first pick_second pick_third` (indices into the line's positions) followed by 12
  coefficients, axis 0 to 2, each over base, first, second, third (the base's is minus the other three's sum).
"""

import random
from fractions import Fraction
from pathlib import Path

INDEPENDENCE = Fraction(1, 10000)
NO_FACE = 4294967295
SEED = 20261221
SURPLUS_COUNT = 40


def _sub(a, b):
    return [a[i] - b[i] for i in range(3)]


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def _smallest(positions, passes):
    """Returns the index of the passing position with the smallest (sort key, face place index), or None."""
    best = None
    for index, (face, _, key) in enumerate(positions):
        if not passes(index):
            continue
        if best is None or (Fraction(key), face) < (Fraction(positions[best][2]), positions[best][0]):
            best = index
    return best


def choose(positions):
    """Returns the input indices of the base, first, second and third positions, or None when no four exist."""
    exact = [[Fraction(c) for c in offset] for _, offset, _ in positions]
    base = _smallest(positions, lambda i: True)
    if base is None:
        return None
    from_base = [_sub(offset, exact[base]) for offset in exact]
    first = _smallest(positions, lambda i: _dot(from_base[i], from_base[i]) >= INDEPENDENCE)
    if first is None:
        return None
    second = _smallest(
        positions,
        lambda i: _dot(_cross(from_base[first], from_base[i]), _cross(from_base[first], from_base[i])) >= INDEPENDENCE,
    )
    if second is None:
        return None
    normal = _cross(from_base[first], from_base[second])
    third = _smallest(positions, lambda i: abs(_dot(normal, from_base[i])) >= INDEPENDENCE)
    if third is None:
        return None
    return base, first, second, third


def fit(positions, picks, cell_width):
    """Returns the exact coefficients [axis][pick] (Fractions, 1/m) of the linear change through the four picks."""
    base, first, second, third = picks
    exact = [[Fraction(c) for c in offset] for _, offset, _ in positions]
    d1, d2, d3 = (_sub(exact[i], exact[base]) for i in (first, second, third))
    normal = _cross(d1, d2)
    determinant = _dot(normal, d3)
    columns = [_cross(d2, d3), _cross(d3, d1), normal]
    result = []
    for axis in range(3):
        terms = [columns[column][axis] / determinant / Fraction(cell_width) for column in range(3)]
        result.append([-sum(terms), *terms])
    return result


def solve(positions, cell_width):
    """Returns (picks, coefficients) or None."""
    picks = choose(positions)
    if picks is None:
        return None
    return picks, fit(positions, picks, cell_width)


def _face(index, offset):
    key = sum(Fraction(c) * Fraction(c) for c in offset)
    return index, tuple(float(c) for c in offset), float(key)


def _near_dependent_cases():
    """Six cases: each test of the choice at 0.99e-4 (rejected) and 1.01e-4 (taken), with a far fall-back."""
    cases = []
    for share in (0.99e-4, 1.01e-4):
        small = share**0.5
        # Distance test: the second nearest face is `small` from the base along x.
        cases.append(
            (
                1.0,
                [
                    _face(10, (0.0, 0.0, 0.0)),
                    _face(11, (small, 0.0, 0.0)),
                    _face(12, (0.0, 1.0, 0.0)),
                    _face(13, (1.0, 0.0, 0.0)),
                    _face(14, (0.0, 0.0, 1.0)),
                    _face(15, (1.0, 1.0, 1.0)),
                ],
            )
        )
        # Cross product test: after the first at (1, 0, 0), a candidate `small` off the x axis
        # that sorts before the fall-backs.
        cases.append(
            (
                0.25,
                [
                    _face(20, (0.0, 0.0, 0.0)),
                    _face(21, (1.0, 0.0, 0.0)),
                    _face(22, (1.0, small, 0.0)),
                    _face(23, (0.5, 0.0, 1.0)),
                    _face(24, (1.0, 1.0, 0.0)),
                    _face(25, (0.0, 0.0, 1.5)),
                ],
            )
        )
        # Triple product test: after (1, 0, 0) and (0, 1, 0), a candidate `share` off their plane (the triple
        # product is not squared: its magnitude is the share).
        cases.append(
            (
                0.01,
                [
                    _face(30, (0.0, 0.0, 0.0)),
                    _face(31, (1.0, 0.0, 0.0)),
                    _face(32, (0.0, 1.0, 0.0)),
                    _face(33, (1.0, 1.0, share)),
                    _face(34, (0.0, 0.0, 1.5)),
                    _face(35, (-1.5, -1.5, -1.5)),
                ],
            )
        )
    return cases


def _solid_point_cases():
    """Three cases with a solid point whose slip length moved it one cell width from its surface point."""
    cases = []
    # The surface point is 0.4 from the centre (key 0.16) and is moved to 1.4; it is the base, by its key; sorted by 1.4 it would be last.
    cases.append(
        (
            1.0,
            [
                _face(5, (0.0, 0.5, 0.0)),
                _face(6, (0.5, 0.0, 0.0)),
                (NO_FACE, (1.4, 0.0, 0.0), 0.16),
                _face(7, (0.0, 0.0, 0.5)),
                _face(8, (-1.0, 0.0, 0.0)),
            ],
        )
    )
    # The surface point is the base (key 0.04); its moved offset is 1 cell width further along -y.
    cases.append(
        (
            0.5,
            [
                _face(40, (0.5, 0.0, 0.0)),
                (NO_FACE, (0.0, -1.2, 0.0), 0.04),
                _face(41, (0.0, 0.5, 0.0)),
                _face(42, (0.0, 0.0, 0.5)),
                _face(43, (-0.5, 0.0, 0.0)),
            ],
        )
    )
    # A key equal to a face's key: the face comes first, and with four faces of its key before it the solid point is
    # not among the four; this pins the tie order.
    cases.append(
        (
            2.0,
            [
                _face(52, (0.5, 0.0, 0.0)),
                (NO_FACE, (0.0, 1.5, 0.0), 0.25),
                _face(51, (0.0, 0.5, 0.0)),
                _face(50, (0.0, 0.0, 0.5)),
                _face(53, (-0.5, 0.0, 0.0)),
                _face(54, (0.0, -1.5, 0.0)),
            ],
        )
    )
    return cases


def _hand_cases():
    cases = []
    # No solid point (a slip length of infinity): the exact fit through four faces only.
    cases.append(
        (
            0.125,
            [
                _face(3, (0.25, 0.0, 0.0)),
                _face(1, (0.0, 0.25, 0.0)),
                _face(2, (0.0, 0.0, 0.25)),
                _face(0, (-0.25, -0.25, 0.0)),
            ],
        )
    )
    cases.append(
        (
            1.0,
            [
                _face(9, (0.5, 0.5, 0.0)),
                _face(8, (-0.5, 0.5, 0.0)),
                _face(7, (0.5, -0.5, 0.5)),
                _face(6, (0.0, 0.0, -1.0)),
                _face(5, (1.5, 1.5, 1.5)),
            ],
        )
    )
    # Ties in distance: the lower face place index decides, whatever the order of the list.
    cases.append(
        (
            1.0,
            [
                _face(31, (0.5, 0.0, 0.0)),
                _face(30, (-0.5, 0.0, 0.0)),
                _face(29, (0.0, 0.5, 0.0)),
                _face(33, (0.0, -0.5, 0.0)),
                _face(32, (0.0, 0.0, 0.5)),
                _face(34, (0.0, 0.0, -0.5)),
            ],
        )
    )
    cases.append(
        (
            0.25,
            [
                _face(90, (0.75, 0.0, 0.0)),
                _face(60, (0.0, 0.75, 0.0)),
                _face(70, (0.0, 0.0, 0.75)),
                _face(80, (0.0, 0.0, -0.75)),
                _face(50, (-0.75, 0.0, 0.0)),
                _face(40, (0.0, -0.75, 0.0)),
            ],
        )
    )
    # The smallest key among those that pass is not the first passing in list order.
    cases.append(
        (
            1.0,
            [
                _face(70, (1.0, 1.0, 1.0)),
                _face(71, (1.0, 0.0, 0.0)),
                _face(72, (0.0, 1.0, 0.0)),
                _face(73, (0.0, 0.0, 0.5)),
                _face(74, (0.5, 0.0, 0.0)),
                _face(75, (0.0, 0.5, 0.0)),
                _face(76, (0.0, 0.0, 0.0)),
            ],
        )
    )
    # Three independent positions only, a fourth in their plane, two coincident faces: too few.
    cases.append((1.0, []))
    cases.append((1.0, [_face(1, (0.0, 0.0, 0.0)), _face(2, (1.0, 0.0, 0.0)), _face(3, (0.0, 1.0, 0.0))]))
    cases.append(
        (
            1.0,
            [
                _face(1, (0.0, 0.0, 0.0)),
                _face(2, (1.0, 0.0, 0.0)),
                _face(3, (0.0, 1.0, 0.0)),
                _face(4, (1.0, 1.0, 0.0)),
                _face(5, (-1.0, 0.5, 0.0)),
            ],
        )
    )
    cases.append(
        (
            0.5,
            [
                _face(1, (0.0, 0.0, 0.0)),
                _face(2, (1.0, 0.0, 0.0)),
                _face(3, (-1.0, 0.0, 0.0)),
                _face(4, (0.5, 0.0, 0.0)),
                _face(5, (1.5, 0.0, 0.0)),
            ],
        )
    )
    cases.append(
        (
            1.0,
            [
                _face(1, (0.0, 0.0, 0.0)),
                _face(2, (0.001, 0.0, 0.0)),
                _face(3, (0.0, 0.001, 0.0)),
                _face(4, (0.0, 0.0, 0.001)),
            ],
        )
    )
    return cases


def _random_case(rng, index):
    """A shuffled list of 5 to 24 faces on the eighth-width lattice of the window, in a random cell width."""
    lattice = [i / 8.0 for i in range(-11, 13)]
    count = rng.randint(5, 24)
    seen = set()
    positions = []
    face_indices = rng.sample(range(0, 480), count + 1)
    while len(positions) < count:
        offset = (rng.choice(lattice), rng.choice(lattice), rng.choice(lattice))
        if offset in seen:
            continue
        seen.add(offset)
        positions.append(_face(face_indices[len(positions)], offset))
    if index % 3 == 0:
        surface = rng.choice(lattice[8:16])
        moved = surface + rng.choice([-1.0, 1.0])
        positions.append((NO_FACE, (moved, rng.choice(lattice), rng.choice(lattice)), surface * surface))
    rng.shuffle(positions)
    return rng.choice([1.0, 0.5, 0.125, 0.01, 2.5, 1.0 / 3.0]), positions


def all_cases():
    """The 40 cases: 5 too few, 2 without a solid point, 3 with a moved solid point, 2 ties, 1 list order, 6
    nearly dependent, 21 random."""
    rng = random.Random(SEED)
    cases = _hand_cases() + _solid_point_cases() + _near_dependent_cases()
    index = 0
    while len(cases) < SURPLUS_COUNT:
        cases.append(_random_case(rng, index))
        index += 1
    return cases


def write_cases(path):
    """Writes the 40 cases to `path`."""
    lines = []
    for cell_width, positions in all_cases():
        numbers = [float(cell_width).hex()]
        for face, offset, key in positions:
            numbers += [str(face), *(float(c).hex() for c in offset), float(key).hex()]
        answer = solve(positions, cell_width)
        if answer is None:
            numbers.append("too_few")
        else:
            picks, coefficients = answer
            numbers += ["ok", *(str(p) for p in picks)]
            numbers += [float(c).hex() for axis in coefficients for c in axis]
        lines.append(" ".join([str(len(positions)), *numbers]))
    Path(path).write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    write_cases(Path(__file__).resolve().parents[2] / "tests" / "viscosity" / "data" / "fitted_change_cases.txt")
