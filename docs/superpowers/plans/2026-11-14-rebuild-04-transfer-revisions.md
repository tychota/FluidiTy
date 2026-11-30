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
