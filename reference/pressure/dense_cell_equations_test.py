from fractions import Fraction
from pathlib import Path

import dense_cell_equations as dense

CASES_FILE = Path(__file__).resolve().parents[2] / "tests" / "pressure" / "data" / "dense_cell_equations_cases.txt"


def _squeeze_allowance(case, cell):
    if cell.bulk_stiffness == float("inf"):
        return Fraction(0)
    return Fraction(cell.filled_volume) / (Fraction(cell.bulk_stiffness) * Fraction(case.step_duration))


def _flow_after_pressure(case, solution, index):
    """Flow along +axis through listed piece `index`, from the velocity after pressure: open area times velocity plus
    the solid's volume rate."""
    piece = case.pieces[index]
    return Fraction(piece.open_area) * solution.piece_velocities[index] + Fraction(piece.solid_volume_rate)


def _gas_squeeze_allowance(case, blob):
    return Fraction(blob.gas_volume) / (
        Fraction(blob.heat_ratio) * Fraction(blob.background_pressure) * Fraction(case.step_duration)
    )


def _volume_errors(case, solution):
    """Returns (volume error of each liquid cell by cell index, volume error of each gas blob), both in m3/s, from the
    velocities after pressure only: inflow minus outflow, plus the added rate, minus the squeeze."""
    errors = {}
    for index, cell in enumerate(case.cells):
        if cell.kind == dense.LIQUID:
            pressure_change = solution.pressures[index] - Fraction(cell.carried_pressure)
            errors[index] = Fraction(cell.added_volume_rate) - _squeeze_allowance(case, cell) * pressure_change
    gas_errors = []
    for blob_index, blob in enumerate(case.gas_blobs):
        pressure_change = solution.gas_pressures[blob_index] - Fraction(blob.pressure_above_atmosphere)
        gas_errors.append(
            Fraction(blob.heat_volume_rate)
            + Fraction(blob.boundary_volume_rate)
            - _gas_squeeze_allowance(case, blob) * pressure_change
        )
    for index, piece in enumerate(case.pieces):
        flow = _flow_after_pressure(case, solution, index)
        for end, sign in ((piece.low, -1), (piece.high, 1)):
            if end == dense.EDGE:
                continue
            cell = case.cells[end]
            if cell.kind == dense.LIQUID:
                errors[end] += sign * flow
            elif piece.open_area > 0:
                gas_errors[cell.gas_blob] += sign * flow
    for index, face in enumerate(case.material_faces):
        piece = case.pieces[face.piece]
        flow = Fraction(face.blocked_area) * solution.face_velocities[index] - Fraction(face.coverage_volume_rate)
        for end, sign in ((piece.low, -1), (piece.high, 1)):
            if end != dense.EDGE and case.cells[end].kind == dense.LIQUID:
                errors[end] += sign * flow
    return errors, gas_errors


def test_cases_file_is_current(tmp_path):
    regenerated = tmp_path / "dense_cell_equations_cases.txt"
    dense.write_cases(regenerated)
    assert regenerated.read_text() == CASES_FILE.read_text()


def test_solution_satisfies_every_equation():
    cases = dense.build_cases()
    assert len(cases) == 4
    for case in cases:
        solution = dense.solve_case(case)
        errors, gas_errors = _volume_errors(case, solution)
        assert all(error == 0 for error in errors.values())
        assert all(error == 0 for error in gas_errors)


def _is_two_ended(case, face):
    piece = case.pieces[face.piece]
    return piece.low != dense.EDGE and piece.high != dense.EDGE and all(
        case.cells[end].kind == dense.LIQUID for end in (piece.low, piece.high)
    )


def test_each_case_holds_the_features_of_the_plan():
    cases = dense.build_cases()
    for case in cases:
        assert {cell.size_level for cell in case.cells} == {0, 1}
        assert 20 <= len(case.cells) <= 45
        assert any(0 < cell.filled_volume < dense.cell_volume(case, cell) for cell in case.cells)
        assert case.boundaries
        assert any(cell.bulk_stiffness != float("inf") for cell in case.cells)
        assert any(piece.solid_volume_rate != 0 for piece in case.pieces)
        assert dense.SEALED in dense.solve_case(case).blob_classes
    last = cases[3]
    two_ended = [face for face in last.material_faces if _is_two_ended(last, face)]
    assert len(two_ended) == 2
    assert len(last.material_faces) - len(two_ended) == 3
    assert len(last.gas_blobs) == 1
    touched_liquid_cells = {
        end
        for piece in last.pieces
        for end, other in ((piece.low, piece.high), (piece.high, piece.low))
        if end != dense.EDGE and other != dense.EDGE and last.cells[other].kind == dense.GAS and piece.open_area > 0
    }
    assert len(touched_liquid_cells) == 4


def test_sealed_blob_keeps_the_carried_mean_and_is_not_the_least_norm_solution():
    sealed_blob_count = 0
    for case in dense.build_cases():
        solution = dense.solve_case(case)
        for blob, blob_class in enumerate(solution.blob_classes):
            if blob_class != dense.SEALED:
                continue
            sealed_blob_count += 1
            cells = solution.blob_cells[blob]
            volumes = [Fraction(case.cells[c].filled_volume) for c in cells]
            solved_mean = sum(v * solution.pressures[c] for v, c in zip(volumes, cells)) / sum(volumes)
            carried = [Fraction(case.cells[c].carried_pressure) for c in cells]
            carried_mean = sum(v * p for v, p in zip(volumes, carried)) / sum(volumes)
            assert solved_mean == carried_mean
            assert carried_mean != 0
            # The least-norm answer of a singular system has plain mean 0; this one does not.
            assert sum(solution.pressures[c] for c in cells) != 0
    assert sealed_blob_count >= 4


def test_gas_blob_is_one_more_unknown_that_the_cell_equations_see():
    case = dense.build_cases()[3]
    solution = dense.solve_case(case)
    assert len(solution.gas_pressures) == 1
    assert _gas_squeeze_allowance(case, case.gas_blobs[0]) > 0
    assert solution.gas_pressures[0] != Fraction(case.gas_blobs[0].pressure_above_atmosphere)
