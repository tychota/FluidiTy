"""Exact dense reference for the pressure equations of a small hand case (Z-up).

Purpose: give the pressure solve (pressure/pressure_solve.h) an answer that shares no code with it, for cases of tens of
  cells where a size step, partly filled cells, a jump between two liquids, squeeze allowance, a driven solid, a sealed
  liquid blob, blocking-material faces and a sealed gas blob meet and no closed form exists. The equations are built
  here from a plain list of cells and face pieces, with the formulas of design 05 (steps 13 to 16 and C2), and solved
  by elimination on `fractions.Fraction`: each double is read exactly, nothing rounds until an answer becomes a double
  once, at the end. No NumPy, no SciPy, no port of the C++.

Words:
  liquid cell    a cell that has an equation: one unknown, its pressure (Pa)
  gas cell       an air cell of a sealed gas blob; it has no equation, the blob has one: one more unknown, p_j (Pa above
                 the atmosphere), as one more equation and unknown, never eliminated
  piece          a face piece with a low end and a high end, each a cell or the grid's edge (EDGE)
  connection     a piece with open_area > 0 and a liquid cell at one end at least
  blob           a connected set of liquid cells (steps 16 and C2); SEALED when no end of it is a reference end, no
                 cell of it can be squeezed and it touches no gas blob: its pressure is fixed only up to a constant,
                 which the mean rule of step 16 fixes after the solve: the filled-volume-weighted mean of its pressure
                 equals that of its carried pressure
  reference end  the grid's edge at a connection, or an unsolved end of a material face: its pressure is given

Cases file: one case per line, every number float.hex, counts and indexes decimal. In order: the word dense_case; the
  grid (small cell width, big cell counts x y z, split box low corner x y z, high corner x y z); the step duration and
  the surface tension with air; the counts of cells, pieces, boundaries, material faces and gas blobs; the cells
  (size level, coordinate x y z, kind, filled volume, mixture density, bulk stiffness, carried pressure, added volume
  rate, surface curvature, gas pressure above the background, gas blob); the pieces (axis, low cell, high cell, open
  area, solid volume rate, pressure distance, velocity before pressure); the boundaries (piece, low share, surface
  tension, surface curvature); the material faces (piece, blocked area, face mass, velocity before pressure, coverage
  volume rate); the gas blobs (gas volume, background pressure, heat ratio, carried pressure, heat volume rate,
  boundary volume rate); then the answers: a pressure for each cell (nan for a gas cell), a velocity after pressure for
  each piece, one for each material face, a pressure for each gas blob.
"""

import itertools
import random
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

SEED = 20261204
LIQUID = 0
GAS = 1
EDGE = -1
INFINITY = float("inf")
HAS_REFERENCE = 0
CAN_BE_SQUEEZED = 1
SEALED = 2


@dataclass
class Cell:
    size_level: int
    coord: tuple
    kind: int
    filled_volume: float = 0.0  # m3
    density: float = 0.0  # kg/m3
    bulk_stiffness: float = INFINITY  # Pa
    carried_pressure: float = 0.0  # Pa
    added_volume_rate: float = 0.0  # m3/s
    surface_curvature: float = 0.0  # 1/m
    gas_pressure_above_background: float = 0.0  # Pa, gas cells only
    gas_blob: int = -1


@dataclass
class Piece:
    axis: int
    low: int
    high: int
    open_area: float = 0.0  # m2
    solid_volume_rate: float = 0.0  # m3/s along +axis
    pressure_distance: float = 0.0  # m
    velocity_before_pressure: float = 0.0  # m/s along +axis


@dataclass
class Boundary:
    piece: int
    low_share: float
    surface_tension: float  # N/m
    surface_curvature: float  # 1/m


@dataclass
class MaterialFace:
    piece: int
    blocked_area: float  # m2
    face_mass: float  # kg
    velocity_before_pressure: float  # m/s along +axis
    coverage_volume_rate: float  # m3/s along +axis


@dataclass
class GasBlob:
    gas_volume: float  # m3
    background_pressure: float  # Pa absolute
    heat_ratio: float
    pressure_above_atmosphere: float  # Pa, carried
    heat_volume_rate: float  # m3/s
    boundary_volume_rate: float  # m3/s


@dataclass
class Case:
    small_cell_width: float
    big_cell_count: tuple
    split_low_corner: tuple
    split_high_corner: tuple
    step_duration: float
    surface_tension_with_air: float
    cells: list = field(default_factory=list)
    pieces: list = field(default_factory=list)
    boundaries: list = field(default_factory=list)
    material_faces: list = field(default_factory=list)
    gas_blobs: list = field(default_factory=list)


@dataclass
class Solution:
    pressures: list  # Fraction by cell, None for a gas cell
    gas_pressures: list  # Fraction by gas blob
    piece_velocities: list  # Fraction by piece, after pressure
    face_velocities: list  # Fraction by material face, after pressure
    blob_classes: list  # HAS_REFERENCE, CAN_BE_SQUEEZED or SEALED by blob
    blob_cells: list  # the liquid cells of each blob, by cell index


def cell_width(case, cell):
    return case.small_cell_width * (2 if cell.size_level == 0 else 1)


def cell_volume(case, cell):
    """Volume of a cell in m3."""
    width = cell_width(case, cell)
    return width * width * width


def _solve(matrix, right_side):
    """Solves matrix x = right_side by elimination over Fractions; returns None when the matrix is singular."""
    size = len(right_side)
    lines = [list(matrix[i]) + [right_side[i]] for i in range(size)]
    for column in range(size):
        pivot = next((i for i in range(column, size) if lines[i][column] != 0), None)
        if pivot is None:
            return None
        lines[column], lines[pivot] = lines[pivot], lines[column]
        for i in range(size):
            if i != column and lines[i][column] != 0:
                factor = lines[i][column] / lines[column][column]
                lines[i] = [lines[i][k] - factor * lines[column][k] for k in range(size + 1)]
    return [lines[i][size] / lines[i][i] for i in range(size)]


class _Equations:
    """The dense equations of a case: one unknown for each liquid cell, then one for each gas blob."""

    def __init__(self, case):
        self.case = case
        self.dt = Fraction(case.step_duration)
        self.liquid = [i for i, cell in enumerate(case.cells) if cell.kind == LIQUID]
        self.unknown_of_cell = {cell: n for n, cell in enumerate(self.liquid)}
        self.gas_unknown = [len(self.liquid) + j for j in range(len(case.gas_blobs))]
        size = len(self.liquid) + len(case.gas_blobs)
        self.matrix = [[Fraction(0)] * size for _ in range(size)]
        self.right_side = [Fraction(0)] * size
        self.joins = []  # pairs of unknowns in one blob
        self.reference_unknowns = set()  # liquid unknowns with a reference end
        # piece -> (density, pressure distance, jump, reference pressure of an end that is not a liquid cell)
        self.connections = {}
        self._add_cells()
        self._add_pieces()
        self._add_material_faces()
        self._add_gas_blobs()

    def end_unknown(self, end):
        """The unknown of a piece end: a liquid cell's, or None for the grid's edge and for a gas cell."""
        return None if end == EDGE else self.unknown_of_cell.get(end)

    def _add_cells(self):
        for cell_index, n in self.unknown_of_cell.items():
            cell = self.case.cells[cell_index]
            squeeze = self.squeeze_allowance(cell)
            self.matrix[n][n] += squeeze
            self.right_side[n] += Fraction(cell.added_volume_rate) + squeeze * Fraction(cell.carried_pressure)

    def squeeze_allowance(self, cell):
        if cell.bulk_stiffness == INFINITY:
            return Fraction(0)
        return Fraction(cell.filled_volume) / (Fraction(cell.bulk_stiffness) * self.dt)

    def gas_squeeze_allowance(self, blob):
        return Fraction(blob.gas_volume) / (Fraction(blob.heat_ratio) * Fraction(blob.background_pressure) * self.dt)

    def _add_pieces(self):
        case = self.case
        boundaries = {b.piece: b for b in case.boundaries}
        sigma_air = Fraction(case.surface_tension_with_air)
        for index, piece in enumerate(case.pieces):
            low, high = self.end_unknown(piece.low), self.end_unknown(piece.high)
            if low is None and high is None:
                continue
            open_flow = Fraction(piece.open_area) * Fraction(piece.velocity_before_pressure)
            flow = open_flow + Fraction(piece.solid_volume_rate)
            for unknown, sign in ((low, 1), (high, -1)):
                if unknown is not None:
                    self.right_side[unknown] -= sign * flow
            if not piece.open_area > 0:
                continue
            area, distance = Fraction(piece.open_area), Fraction(piece.pressure_distance)
            if low is not None and high is not None:
                self._add_connection_between_liquids(index, piece, boundaries.get(index), area, distance, low, high)
            else:
                liquid_cell = piece.low if low is not None else piece.high
                other = piece.high if low is not None else piece.low
                self._add_connection_to_end(index, piece, liquid_cell, other, sigma_air, area, distance)

    def _add_connection_between_liquids(self, index, piece, boundary, area, distance, low, high):
        cells = self.case.cells
        if boundary is None:
            share_low = Fraction(cell_width(self.case, cells[piece.low])) / 2
            share_high = Fraction(cell_width(self.case, cells[piece.high])) / 2
            jump = Fraction(0)
        else:
            share_low = Fraction(boundary.low_share) * distance
            share_high = (1 - Fraction(boundary.low_share)) * distance
            jump = -Fraction(boundary.surface_tension) * Fraction(boundary.surface_curvature)
        rho_low, rho_high = Fraction(cells[piece.low].density), Fraction(cells[piece.high].density)
        density = (rho_low * share_low + rho_high * share_high) / (share_low + share_high)
        weight = area * self.dt / (density * distance)
        self.connections[index] = (density, distance, jump, None)
        self.matrix[low][low] += weight
        self.matrix[high][high] += weight
        self.matrix[low][high] -= weight
        self.matrix[high][low] -= weight
        self.right_side[low] -= weight * jump
        self.right_side[high] += weight * jump
        self.joins.append((low, high))

    def _add_connection_to_end(self, index, piece, liquid_cell, other, sigma_air, area, distance):
        cells = self.case.cells
        liquid = cells[liquid_cell]
        unknown = self.unknown_of_cell[liquid_cell]
        density = Fraction(liquid.density)
        reference = sigma_air * Fraction(liquid.surface_curvature)
        weight = area * self.dt / (density * distance)
        self.matrix[unknown][unknown] += weight
        if other != EDGE and cells[other].kind == GAS:
            gas_cell = cells[other]
            reference += Fraction(gas_cell.gas_pressure_above_background)
            column = self.gas_unknown[gas_cell.gas_blob]
            self.matrix[unknown][column] -= weight
            self.matrix[column][unknown] -= weight
            self.matrix[column][column] += weight
            self.right_side[column] -= weight * reference
            self.joins.append((unknown, column))
        else:
            self.reference_unknowns.add(unknown)
        self.right_side[unknown] += weight * reference
        self.connections[index] = (density, distance, Fraction(0), reference)

    def _add_material_faces(self):
        for face in self.case.material_faces:
            piece = self.case.pieces[face.piece]
            ends = [self.end_unknown(piece.low), self.end_unknown(piece.high)]
            weight = self.dt * Fraction(face.blocked_area) ** 2 / Fraction(face.face_mass)
            flow = Fraction(face.blocked_area) * Fraction(face.velocity_before_pressure) - Fraction(
                face.coverage_volume_rate
            )
            for unknown, sign in zip(ends, (1, -1)):
                if unknown is not None:
                    self.matrix[unknown][unknown] += weight
                    self.right_side[unknown] -= sign * flow
            if None not in ends:
                self.matrix[ends[0]][ends[1]] -= weight
                self.matrix[ends[1]][ends[0]] -= weight
                self.joins.append(tuple(ends))
            else:
                self.reference_unknowns.add(ends[0] if ends[0] is not None else ends[1])

    def _add_gas_blobs(self):
        for blob_index, blob in enumerate(self.case.gas_blobs):
            column = self.gas_unknown[blob_index]
            squeeze = self.gas_squeeze_allowance(blob)
            self.matrix[column][column] += squeeze
            self.right_side[column] += (
                Fraction(blob.heat_volume_rate)
                + Fraction(blob.boundary_volume_rate)
                + squeeze * Fraction(blob.pressure_above_atmosphere)
            )
        for index, piece in enumerate(self.case.pieces):
            for end, other, sign in ((piece.low, piece.high, -1), (piece.high, piece.low, 1)):
                if end != EDGE and self.case.cells[end].kind == GAS and index in self.connections:
                    flow = Fraction(piece.open_area) * Fraction(piece.velocity_before_pressure) + Fraction(
                        piece.solid_volume_rate
                    )
                    self.right_side[self.gas_unknown[self.case.cells[end].gas_blob]] += sign * flow

    def blobs(self):
        """Returns the unknowns of each blob, in order of the smallest unknown, by joining the unknowns that touch."""
        root_of = list(range(len(self.right_side)))

        def find(x):
            while root_of[x] != x:
                root_of[x] = root_of[root_of[x]]
                x = root_of[x]
            return x

        for a, b in self.joins:
            root_of[max(find(a), find(b))] = min(find(a), find(b))
        groups = {}
        for unknown in range(len(root_of)):
            groups.setdefault(find(unknown), []).append(unknown)
        return [groups[root] for root in sorted(groups)]


def _blob_list(case, equations):
    """Returns (unknowns, liquid cells, class) of each blob, in order of the smallest unknown."""
    liquid_count = len(equations.liquid)
    blobs = []
    for unknowns in equations.blobs():
        cells = [equations.liquid[n] for n in unknowns if n < liquid_count]
        has_gas = any(n >= liquid_count for n in unknowns)
        has_reference = any(n in equations.reference_unknowns for n in unknowns)
        can_be_squeezed = has_gas or any(equations.squeeze_allowance(case.cells[c]) > 0 for c in cells)
        blob_class = HAS_REFERENCE if has_reference else CAN_BE_SQUEEZED if can_be_squeezed else SEALED
        blobs.append((unknowns, cells, blob_class))
    return blobs


def solve_case(case):
    """Solves a case exactly and returns a Solution; the mean rule of step 16 is applied after the solve."""
    equations = _Equations(case)
    unknown_values = [Fraction(0)] * len(equations.right_side)
    blobs = _blob_list(case, equations)
    for unknowns, cells, blob_class in blobs:
        # A sealed blob is singular: its pressure is known up to a constant. Ground its first cell at 0 and drop that
        # cell's equation, which the others imply because the blob's right side adds up to 0.
        kept = unknowns[1:] if blob_class == SEALED else unknowns
        matrix = [[equations.matrix[i][j] for j in kept] for i in kept]
        solved = _solve(matrix, [equations.right_side[i] for i in kept])
        if solved is None:
            raise ValueError("the equations of a blob are singular")
        for unknown, value in zip(kept, solved):
            unknown_values[unknown] = value
        if blob_class == SEALED:
            dropped = unknowns[0]
            coefficients = equations.matrix[dropped]
            left_side = sum(coefficients[j] * unknown_values[j] for j in unknowns)
            if left_side != equations.right_side[dropped]:
                raise ValueError("a sealed blob has a right side that does not add up to 0")
            volumes = [Fraction(case.cells[c].filled_volume) for c in cells]
            carried = [Fraction(case.cells[c].carried_pressure) for c in cells]
            solved_sum = sum(v * unknown_values[equations.unknown_of_cell[c]] for v, c in zip(volumes, cells))
            shift = sum(v * p for v, p in zip(volumes, carried)) / sum(volumes) - solved_sum / sum(volumes)
            for unknown in unknowns:
                unknown_values[unknown] += shift
    pressures = [
        None if cell.kind == GAS else unknown_values[equations.unknown_of_cell[i]] for i, cell in enumerate(case.cells)
    ]
    gas_pressures = [unknown_values[column] for column in equations.gas_unknown]
    return Solution(
        pressures=pressures,
        gas_pressures=gas_pressures,
        piece_velocities=_piece_velocities(case, equations, pressures, gas_pressures),
        face_velocities=_face_velocities(case, pressures),
        blob_classes=[blob_class for _, _, blob_class in blobs],
        blob_cells=[cells for _, cells, _ in blobs],
    )


def _piece_velocities(case, equations, pressures, gas_pressures):
    """Velocity of each piece after pressure (step 21): a connection is corrected, another piece keeps its own."""
    velocities = []
    for index, piece in enumerate(case.pieces):
        velocity = Fraction(piece.velocity_before_pressure)
        if index in equations.connections:
            density, distance, jump, reference = equations.connections[index]
            ends = []
            for end in (piece.low, piece.high):
                if end != EDGE and case.cells[end].kind == LIQUID:
                    ends.append(pressures[end])
                elif end != EDGE:
                    ends.append(gas_pressures[case.cells[end].gas_blob] + reference)
                else:
                    ends.append(reference)
            velocity += Fraction(case.step_duration) / (density * distance) * (ends[0] - ends[1] + jump)
        velocities.append(velocity)
    return velocities


def _face_velocities(case, pressures):
    """Velocity of each material face after pressure: an unsolved end passes pressure 0."""
    velocities = []
    for face in case.material_faces:
        piece = case.pieces[face.piece]
        ends = [
            pressures[end] if end != EDGE and case.cells[end].kind == LIQUID else Fraction(0)
            for end in (piece.low, piece.high)
        ]
        factor = Fraction(case.step_duration) * Fraction(face.blocked_area) / Fraction(face.face_mass)
        velocities.append(Fraction(face.velocity_before_pressure) + factor * (ends[0] - ends[1]))
    return velocities


# ---- The four cases ----


def _grid_cells(small_width, big_counts, low, high):
    """The cells of the two-size grid: a big cell whose centre lies in the box [low, high) is 8 small cells.
    Returns (size level, coordinate) pairs; a coordinate counts cells of its own size level."""
    big_width = 2 * small_width
    cells = []
    for bz in range(big_counts[2]):
        for by in range(big_counts[1]):
            for bx in range(big_counts[0]):
                centre = [(b + 0.5) * big_width for b in (bx, by, bz)]
                if all(low[a] <= centre[a] < high[a] for a in range(3)):
                    for dz, dy, dx in itertools.product((0, 1), repeat=3):
                        cells.append((1, (2 * bx + dx, 2 * by + dy, 2 * bz + dz)))
                else:
                    cells.append((0, (bx, by, bz)))
    return cells


def _touching_pieces(cells):
    """Every face piece between two cells or between a cell and the grid's edge, as (axis, low, high) with EDGE for the
    edge. A side that faces smaller cells is one piece for each of them; any other side is one piece."""
    owner = {}
    for index, (size_level, coord) in enumerate(cells):
        span = 2 if size_level == 0 else 1
        for dx in range(span):
            for dy in range(span):
                for dz in range(span):
                    owner[(coord[0] * span + dx, coord[1] * span + dy, coord[2] * span + dz)] = index
    pieces = set()
    for index, (size_level, coord) in enumerate(cells):
        span = 2 if size_level == 0 else 1
        base = [c * span for c in coord]
        for axis in range(3):
            first, second = [a for a in range(3) if a != axis]
            for side in (0, 1):
                beyond = base[axis] - 1 if side == 0 else base[axis] + span
                for a in range(span):
                    for b in range(span):
                        position = [0, 0, 0]
                        position[axis], position[first], position[second] = beyond, base[first] + a, base[second] + b
                        other = owner.get(tuple(position), EDGE)
                        pieces.add((axis, other, index) if side == 0 else (axis, index, other))
    return sorted(pieces)


class _CaseBuilder:
    """Draws the numbers of one case from a seeded generator, on dyadic grids so that the exact answer of a sealed blob
    adds up to exactly 0; the densities and stiffnesses are whole numbers of kg/m3 and Pa."""

    def __init__(self, seed, small_width, big_counts, low, high, region_of, outlet):
        self.rng = random.Random(seed)
        self.region_of = region_of
        self.outlet = outlet  # (axis, side): the open region meets the atmosphere at that side of the grid
        self.case = Case(small_width, big_counts, low, high, 1e-3, 0.5)
        self.grid = _grid_cells(small_width, big_counts, low, high)
        self.regions = []
        for size_level, coord in self.grid:
            span = 2 if size_level == 0 else 1
            self.regions.append(region_of(size_level, coord, [c * span + span / 2 for c in coord]))

    def dyadic(self, numerator_range, exponent):
        return self.rng.randint(*numerator_range) / 2**exponent

    def pick(self, items, count):
        """`count` different items, in a random order."""
        shuffled = list(items)
        self.rng.shuffle(shuffled)
        return shuffled[:count]

    def build_cells(self):
        for (size_level, coord), region in zip(self.grid, self.regions):
            cell = Cell(size_level, coord, GAS if region == "gas" else LIQUID)
            self.case.cells.append(cell)
            if cell.kind == GAS:
                cell.gas_blob = 0
                cell.gas_pressure_above_background = 12.0
                continue
            volume = cell_volume(self.case, cell)
            cell.filled_volume = volume * self.rng.choice([1, 1, 15 / 16, 7 / 8, 3 / 4, 5 / 8])
            cell.density = self.rng.choice([1000.0, 1000.0, 900.0, 1100.0, 800.0])
            cell.carried_pressure = self.rng.randint(100, 900) / 4
            cell.added_volume_rate = self.dyadic((-8, 8), 14)
            cell.surface_curvature = self.dyadic((-16, 16), 1)
            squeeze_chance = {"squeeze": 0.7, "open": 0.25, "gaswet": 0.25}.get(region, 0.0)
            can_squeeze = self.rng.random() < squeeze_chance
            if can_squeeze:
                cell.bulk_stiffness = self.rng.choice([2e5, 5e5, 1e6])
        squeezable = [c for c, r in zip(self.case.cells, self.regions) if r == "squeeze"]
        if squeezable and all(c.bulk_stiffness == INFINITY for c in squeezable):
            squeezable[0].bulk_stiffness = 5e5

    def _region_of_end(self, end):
        return None if end == EDGE else self.regions[end]

    def build_pieces(self):
        cells = self.case.cells
        for axis, low, high in _touching_pieces(self.grid):
            regions = (self._region_of_end(low), self._region_of_end(high))
            ends = [e for e in (low, high) if e != EDGE]
            width = max(cell_width(self.case, cells[e]) for e in ends)
            small = min(cell_width(self.case, cells[e]) for e in ends)
            area = (small if len(ends) == 2 else width) ** 2
            nominal = sum(cell_width(self.case, cells[e]) for e in ends) / 2 if len(ends) == 2 else width / 2
            piece = Piece(axis, low, high, pressure_distance=nominal)
            if "gas" in regions:
                liquid_region = regions[0] if regions[1] == "gas" else regions[1]
                if liquid_region != "gaswet":
                    continue
                piece.open_area = area * self.rng.choice([1, 7 / 8, 3 / 4])
                piece.pressure_distance = nominal * self.rng.choice([1, 3 / 4])
                piece.velocity_before_pressure = self.dyadic((-6, 6), 6)
            elif len(ends) == 2 and regions[0] == regions[1]:
                piece.open_area = area * self.rng.choice([1, 7 / 8, 3 / 4, 5 / 8, 1 / 2])
                piece.velocity_before_pressure = self.dyadic((-6, 6), 6)
                if self.rng.random() < 0.2:
                    piece.solid_volume_rate = self.dyadic((-16, 16), 12)
            elif len(ends) == 1 and self._is_outlet(axis, low, high, regions):
                piece.open_area = area * self.rng.choice([1, 3 / 4, 5 / 8])
                piece.pressure_distance = nominal * self.rng.choice([1, 3 / 4])
                piece.velocity_before_pressure = self.dyadic((-6, 6), 6)
            else:
                if self.rng.random() < 0.5:
                    continue
                piece.solid_volume_rate = self.dyadic((1, 16), 12) * self.rng.choice([-1, 1])
            self.case.pieces.append(piece)

    def _is_outlet(self, axis, low, high, regions):
        region = regions[0] if regions[0] is not None else regions[1]
        side = 0 if low == EDGE else 1
        return region == "open" and (axis, side) == self.outlet

    def build_boundaries(self, count):
        cells = self.case.cells
        candidates = [
            i
            for i, p in enumerate(self.case.pieces)
            if p.open_area > 0
            and p.low != EDGE
            and p.high != EDGE
            and cells[p.low].kind == cells[p.high].kind == LIQUID
            and self.regions[p.low] == self.regions[p.high] != "sealed"
        ]
        for index in sorted(self.pick(candidates, count)):
            self.case.boundaries.append(
                Boundary(
                    index,
                    self.rng.choice([1 / 4, 3 / 8, 1 / 2, 5 / 8]),
                    self.rng.choice([1 / 2, 1.0]),
                    self.rng.choice([-4, -2, -1, 1, 2, 4]),
                )
            )

    def make_sealed_blobs_add_up(self):
        """Changes the added volume rate of one cell of each sealed blob so that the blob's right side is exactly 0."""
        equations = _Equations(self.case)
        for unknowns, cells, blob_class in _blob_list(self.case, equations):
            if blob_class != SEALED:
                continue
            total = sum(equations.right_side[n] for n in unknowns)
            cell = self.case.cells[cells[0]]
            corrected = Fraction(cell.added_volume_rate) - total
            assert Fraction(float(corrected)) == corrected
            cell.added_volume_rate = float(corrected)


def _case_a(seed):
    def region_of(size_level, coord, centre):
        return "open" if centre[0] < 6 else "squeeze" if centre[0] < 7 else "sealed"

    builder = _CaseBuilder(seed, 1 / 8, (4, 2, 1), (0.5, 0.0, 0.0), (1.0, 0.5, 0.25), region_of, (0, 0))
    return _finish(builder, boundary_count=3)


def _case_b(seed):
    def region_of(size_level, coord, centre):
        return "open" if centre[1] < 2 else "squeeze" if centre[2] < 2 else "sealed"

    builder = _CaseBuilder(seed, 1 / 16, (3, 2, 2), (0.125, 0.0, 0.0), (0.25, 0.25, 0.25), region_of, (1, 0))
    return _finish(builder, boundary_count=4)


def _case_c(seed):
    def region_of(size_level, coord, centre):
        return "sealed" if centre[2] < 2 else "squeeze" if centre[2] < 5 else "open"

    builder = _CaseBuilder(seed, 1 / 8, (2, 2, 3), (0.0, 0.0, 0.25), (0.5, 0.25, 0.5), region_of, (2, 1))
    return _finish(builder, boundary_count=3)


def _case_d(seed):
    """The case with two two-ended and three one-ended material faces and a sealed gas blob under a big air cell, which
    touches four small liquid cells of the layer below."""

    def region_of(size_level, coord, centre):
        if size_level == 1:
            near = coord[0] in (2, 3)
            return ("gaswet" if coord[1] < 2 else "open") if near else "squeeze" if coord[1] < 2 else "sealed"
        return {(1, 0, 1): "gas", (1, 1, 1): "open", (2, 0, 1): "squeeze", (2, 1, 1): "sealed"}.get(
            coord, "open" if coord[0] == 0 else "sealed"
        )

    builder = _CaseBuilder(seed, 1 / 8, (3, 2, 2), (0.25, 0.0, 0.0), (0.75, 0.5, 0.25), region_of, (0, 0))
    builder.case.gas_blobs.append(GasBlob(2**-12, 101325.0, 1.4, 25.0, 3 / 2**20, -5 / 2**20))
    return _finish(builder, boundary_count=3, material_faces=True)


def _add_material_faces(builder):
    """Two faces with both ends liquid (an open piece of the open region, a closed piece of the squeeze region) and
    three with one end (two outlet pieces, a closed piece at the grid's edge beside the squeeze region)."""
    case, regions, cells = builder.case, builder.regions, builder.case.cells
    boundary_pieces = {b.piece for b in case.boundaries}

    def regions_of(piece):
        return [regions[e] for e in (piece.low, piece.high) if e != EDGE]

    def liquid_pairs(region, is_open):
        return [
            i
            for i, p in enumerate(case.pieces)
            if len(regions_of(p)) == 2 and set(regions_of(p)) == {region} and (p.open_area > 0) == is_open
        ]

    outlet_pieces = [i for i, p in enumerate(case.pieces) if EDGE in (p.low, p.high) and p.open_area > 0]
    chosen_open = builder.rng.choice(liquid_pairs("open", True))
    chosen_closed = builder.rng.choice([i for i in liquid_pairs("squeeze", True) if i not in boundary_pieces])
    case.pieces[chosen_closed].open_area = 0.0
    case.pieces[chosen_closed].velocity_before_pressure = 0.0
    case.pieces[chosen_closed].solid_volume_rate = 0.0
    # The squeeze region's cells on the grid's high x side: the closed piece at the edge beside one of them.
    edge_cells = [
        i
        for i, (size_level, coord) in enumerate(builder.grid)
        if regions[i] == "squeeze" and size_level == 1 and coord[0] == 5
    ]
    edge_cell = builder.rng.choice(edge_cells)
    existing = [i for i, p in enumerate(case.pieces) if (p.axis, p.low, p.high) == (0, edge_cell, EDGE)]
    if existing:
        chosen_edge = existing[0]
        case.pieces[chosen_edge].solid_volume_rate = 0.0
    else:
        case.pieces.append(Piece(0, edge_cell, EDGE, pressure_distance=cell_width(case, cells[edge_cell]) / 2))
        chosen_edge = len(case.pieces) - 1
    ordered = [chosen_open, chosen_closed, chosen_edge, *builder.pick(outlet_pieces, 2)]
    for position, index in enumerate(ordered):
        piece = case.pieces[index]
        area = min(cell_width(case, cells[e]) for e in (piece.low, piece.high) if e != EDGE) ** 2
        coverage = builder.dyadic((-16, 16), 12) if position == 0 else 0.0
        case.material_faces.append(
            MaterialFace(
                index,
                area * builder.rng.choice([1, 3 / 4, 1 / 2]),
                builder.rng.choice([1 / 2, 1.0, 2.0, 4.0]),
                builder.dyadic((-6, 6), 6),
                coverage,
            )
        )


def _finish(builder, boundary_count, material_faces=False):
    builder.build_cells()
    builder.build_pieces()
    builder.build_boundaries(boundary_count)
    if material_faces:
        _add_material_faces(builder)
    builder.make_sealed_blobs_add_up()
    return builder.case


def build_cases():
    """The four cases, from fixed seeds."""
    return [_case_a(SEED), _case_b(SEED + 1), _case_c(SEED + 2), _case_d(SEED + 3)]


def _line_of(case):
    solution = solve_case(case)
    words = ["dense_case", case.small_cell_width.hex(), *map(str, case.big_cell_count)]
    words += [float(x).hex() for x in (*case.split_low_corner, *case.split_high_corner)]
    words += [float(case.step_duration).hex(), float(case.surface_tension_with_air).hex()]
    words += [str(len(x)) for x in (case.cells, case.pieces, case.boundaries, case.material_faces, case.gas_blobs)]
    for cell in case.cells:
        words += [str(cell.size_level), *map(str, cell.coord), str(cell.kind)]
        words += [
            float(x).hex()
            for x in (
                cell.filled_volume,
                cell.density,
                cell.bulk_stiffness,
                cell.carried_pressure,
                cell.added_volume_rate,
                cell.surface_curvature,
                cell.gas_pressure_above_background,
            )
        ]
        words.append(str(cell.gas_blob))
    for piece in case.pieces:
        words += [str(piece.axis), str(piece.low), str(piece.high)]
        words += [
            float(x).hex()
            for x in (piece.open_area, piece.solid_volume_rate, piece.pressure_distance, piece.velocity_before_pressure)
        ]
    for boundary in case.boundaries:
        numbers = (boundary.low_share, boundary.surface_tension, boundary.surface_curvature)
        words += [str(boundary.piece), *(float(x).hex() for x in numbers)]
    for face in case.material_faces:
        numbers = (face.blocked_area, face.face_mass, face.velocity_before_pressure, face.coverage_volume_rate)
        words += [str(face.piece), *(float(x).hex() for x in numbers)]
    for blob in case.gas_blobs:
        words += [
            float(x).hex()
            for x in (
                blob.gas_volume,
                blob.background_pressure,
                blob.heat_ratio,
                blob.pressure_above_atmosphere,
                blob.heat_volume_rate,
                blob.boundary_volume_rate,
            )
        ]
    answers = [float("nan") if p is None else float(p) for p in solution.pressures]
    answers += [float(v) for v in solution.piece_velocities]
    answers += [float(v) for v in solution.face_velocities]
    answers += [float(p) for p in solution.gas_pressures]
    return " ".join(words + [a.hex() for a in answers])


def write_cases(path):
    """Writes the four cases and their exact answers to `path`, one line each."""
    Path(path).write_text("\n".join(_line_of(case) for case in build_cases()) + "\n")


if __name__ == "__main__":
    write_cases(Path(__file__).resolve().parents[2] / "tests" / "pressure" / "data" / "dense_cell_equations_cases.txt")
