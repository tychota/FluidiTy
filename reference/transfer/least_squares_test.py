import random
from pathlib import Path

import least_squares

CASES_FILE = Path(__file__).resolve().parents[2] / "tests" / "transfer" / "data" / "least_squares_cases.txt"


def test_cases_file_is_current(tmp_path):
    regenerated = tmp_path / "least_squares_cases.txt"
    least_squares.write_cases(regenerated)
    assert regenerated.read_text() == CASES_FILE.read_text()


def test_fill_fit_reproduces_linear_data():
    rng = random.Random(7)
    offsets = [tuple(rng.uniform(-2.0, 2.0) for _ in range(3)) for _ in range(30)]
    values = [3.0 + 1.5 * x - 2.0 * y + 0.25 * z for x, y, z in offsets]
    value, change = least_squares.fill_fit(offsets, values)
    assert abs(value - 3.0) < 1e-12
    assert all(abs(a - b) < 1e-12 for a, b in zip(change, (1.5, -2.0, 0.25)))


def test_fitted_change_reproduces_linear_data():
    rng = random.Random(8)
    offsets = [tuple(rng.uniform(-1.0, 1.0) for _ in range(3)) for _ in range(25)]
    weights = [rng.uniform(0.1, 1.0) for _ in offsets]
    values = [-1.0 * x + 0.5 * y + 4.0 * z for x, y, z in offsets]
    change = least_squares.fitted_change(weights, offsets, values)
    assert all(abs(a - b) < 1e-12 for a, b in zip(change, (-1.0, 0.5, 4.0)))


def test_flat_lattice_set_loses_rank():
    offsets = [(float(i), float(j), 0.0) for i in range(4) for j in range(3)]
    assert least_squares.fill_fit(offsets, [1.0] * len(offsets)) is None
    assert least_squares.fill_fit([*offsets, (1.0, 1.0, 1.0)], [1.0] * (len(offsets) + 1)) is not None

