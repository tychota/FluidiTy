import random
from fractions import Fraction
from pathlib import Path

import fitted_change

CASES_FILE = Path(__file__).resolve().parents[2] / "tests" / "viscosity" / "data" / "fitted_change_cases.txt"


def _face(index, offset):
    return fitted_change._face(index, offset)


def test_cases_file_is_current(tmp_path):
    regenerated = tmp_path / "fitted_change_cases.txt"
    fitted_change.write_cases(regenerated)
    assert regenerated.read_text() == CASES_FILE.read_text()


def test_there_are_40_cases_and_every_kind_is_among_them():
    cases = fitted_change.all_cases()
    assert len(cases) == 40
    answers = [fitted_change.solve(positions, width) for width, positions in cases]
    assert sum(answer is None for answer in answers) == 5
    assert any(any(face == fitted_change.NO_FACE for face, _, _ in positions) for _, positions in cases)


def test_a_linear_field_is_reproduced_exactly_at_every_case():
    rng = random.Random(3)
    for width, positions in fitted_change.all_cases():
        answer = fitted_change.solve(positions, width)
        if answer is None:
            continue
        picks, coefficients = answer
        gradient = [Fraction(rng.randint(-9, 9), rng.randint(1, 7)) for _ in range(3)]
        constant = Fraction(rng.randint(-9, 9), 3)

        def field(index):
            offset = positions[index][1]
            return constant + sum(gradient[a] * Fraction(offset[a]) for a in range(3))

        for axis in range(3):
            fitted = sum(c * field(p) for c, p in zip(coefficients[axis], picks))
            assert fitted == gradient[axis] / Fraction(width)


def test_tie_in_distance_goes_to_the_lower_face_place_index():
    positions = [_face(31, (0.5, 0.0, 0.0)), _face(30, (-0.5, 0.0, 0.0)), _face(29, (0.0, 0.5, 0.0)),
                 _face(33, (0.0, 0.0, 0.5)), _face(32, (0.0, 0.0, -0.5)), _face(28, (0.0, -0.5, 0.0))]
    picks = fitted_change.choose(positions)
    assert [positions[p][0] for p in picks] == [28, 29, 30, 32]


def test_the_solid_point_sorts_by_its_surface_key_after_faces_of_the_same_key():
    positions = [(fitted_change.NO_FACE, (0.0, 1.5, 0.0), 0.25), _face(9, (0.5, 0.0, 0.0)), _face(8, (0.0, 0.5, 0.0)),
                 _face(7, (0.0, 0.0, 0.5)), _face(6, (-1.0, 0.0, 0.0))]
    picks = fitted_change.choose(positions)
    assert picks == (3, 2, 1, 0)


def test_each_threshold_rejects_below_and_takes_above():
    cases = fitted_change.all_cases()
    expected = {13: (0, 2, 3, 4), 14: (0, 1, 3, 2), 15: (0, 1, 2, 4), 16: (0, 1, 2, 4), 17: (0, 1, 2, 3),
                18: (0, 1, 2, 3)}
    for index, picks in expected.items():
        width, positions = cases[index]
        assert fitted_change.choose(positions) == picks


def test_three_independent_positions_are_too_few():
    positions = [_face(1, (0.0, 0.0, 0.0)), _face(2, (1.0, 0.0, 0.0)), _face(3, (0.0, 1.0, 0.0)),
                 _face(4, (1.0, 1.0, 0.0))]
    assert fitted_change.choose(positions) is None


def test_the_cell_width_scales_every_coefficient_and_changes_no_pick():
    width, positions = fitted_change.all_cases()[22]
    picks, small = fitted_change.solve(positions, 1.0)
    picks_scaled, scaled = fitted_change.solve(positions, 0.25)
    assert picks == picks_scaled
    assert all(b == 4 * a for row_a, row_b in zip(small, scaled) for a, b in zip(row_a, row_b))
