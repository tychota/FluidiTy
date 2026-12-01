# Revisions of the transfer plan

- 2026-11-30: rewritten whole after the pre-flight of 2026-11-30 (particles as built; rulings 1 to 11 of the transfer
  ledger; design commit 9f7deb54). Every task changed, and Task 0 (`ParticlesTry::material_count()`) is new; the plan of
  2026-11-14 is in the history of this branch.
- 2026-11-30 (review fix 1): Task 28 now compares formulas with the values `main`'s own tests expect and builds nothing
  (C1, particles Task 7 form; design 7 "Comparison with the proof of concept" to change: ledger line). After-pressure
  fills cover every face and side and record `kNoSolvedSource` instead of failing (Ruling 12: Tasks 5, 19, 20, 22, 23).
  New Task 4a (`GridValues() = default`, Ruling 14) and Task 13a (the gate runs `reference/`, Ruling 13); Task 4 folded
  into Task 3, Task 27 into Task 26 (numbers kept). The fill fit streams every source into a Givens QR with no cap on the
  sources (Ruling 16: Tasks 13, 14); the grid's spread inverse replaces a second Cholesky (Tasks 13, 22). `sizeof`
  memory figures are the authority (Ruling 15: Task 6). `transfer_arrays.h` declares the builders (Task 5); scene
  materials name their kinds and Task 10 records the `TwoCountedMaterials` scene (Tasks 7, 10, 17). Each stage task
  lists its `kInternalFault` test and its input checks.

## As built during the build (2026-12-01)

- Task 7: `BuildSizeStepGrid` has 10 cell blocks (the split level-0 cells at x 4..7 need a level-0 block with no
  active cell); 9 hold active cells. The test keeps its name. `BuildRanges(grid, 3)` gives 3, 3, 3, 1.
- Task 7: faces farther than twice their cell width from every solid get no side from `ApplySolidsAtFaces`; tests
  that need a side there (Tasks 12, 16) use `ApplySolidsAtFacesByFunction`. `BuildGridFromParticlesByFunction`
  takes the `MaterialSetKey`; `ParticleSpec::rest_volume` is resolved at build time.
- Task 14: Ruling 18 (owner): exact rational reference on lattice sets; no NumPy.
- Rulings 17 (no `std::array` in shared device headers) and the shared `transfer_status_record.h` (Task 6).
- Task 10: the size-step particle is at x 0.84 (at 0.85 the plane x 1.0 is exactly 1.5 widths away, so no hand list
  is possible); Task 22's `ExactChange` case at x 0.85 should check the same before it is written.
- Task 10 (as built): `BuildFaceVisitReference` takes the face sides (`FaceSidesAtPlaces`, no default; no solid is
  passed explicitly); `FaceVisit` holds `is_same_side`; the ordered sum adds same-side particles only, weight over the
  same-side mask, each contribution grouped as design 04 writes it, `(m_p * n_f) * velocity_term`. Task 12 passes the
  sides read from the same `SolidsAtFaces` the stage receives, groups its sum the same way, and asserts some sums are
  not 0.
- Task 15 (as built): offsets compared within 1e-12 cell widths; no own-face skip (a solved face is its own source in
  5.5); `FillSourcesExpectation` says whether an empty list is allowed.

- Ruling 21 (coordinator, owner told, 2026-12-01), for the step/batches plan (module 10/11): the `kStages` layer row
  checks that the layer after stage 4's in `kStages` order is at least `kTouchingCells` (design 11 5.8, section 7).
