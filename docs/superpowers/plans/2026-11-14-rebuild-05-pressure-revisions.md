# Revisions of the pressure plan

- 2026-12-04: rewritten whole after the pre-flight of 2026-12-04 (`2026-11-14-rebuild-05-pressure-preflight.md`, 55
  findings; Rulings 1 to 20 of the pressure ledger; design commit bbd2ddef plus the design edits of Rulings 11 to 20,
  recorded as design decision 31). Every task changed: paths under `src/fluidity/pressure/` and `tests/pressure/`, the
  fields Kind, Review, Needs, Touches and Brief, unit and functional tiers, `kInternalFault` and validity marks in every
  stage, definition tasks before the rules that define a set. The plan of 2026-11-14 (63 tasks and 47a, 3,319 lines) is
  in the history of this branch. The sharp boundary between two liquids is built without the exclusion stage (old Tasks
  20, 40 to 42), and guided free solids (old 47a) and grid-only cells (old 63) moved to "For later modules".

  Task numbers, old -> new (new tasks: 0, 19, 20, 46, 47, 66, 67, 68):

  | Old | New | Old | New | Old | New |
  |---|---|---|---|---|---|
  | 1 | 1, 4 | 22 | 31 | 43 | 3, 4 |
  | 2 | 2, 4 | 23 | 32, 33 (types: 12) | 44 | 12 (types), 53 |
  | 3 | 5 | 24 | 34 | 45 | 54 |
  | 4 | 6 | 25 | 35 | 46 | 55 |
  | 5 | 7, 8 | 26 | 36 | 47 | 56, 57, 58 |
  | 6 | 9 | 27 | 37 | 47a | For later modules |
  | 7, 8 | 10 | 28 | 38 (block sums: 15) | 48 | 59, 60 |
  | 9 | 11 | 29 | 39 | 49 | 61 |
  | 10 | 13 (hyperbolic functions: 0) | 30 | 40 | 50 | 62 |
  | 11 | 14 | 31 | 41 | 51 | 63 |
  | 12 | 16, 17 | 32 | 42 | 52 | 64 |
  | 13 | 18, 22 (equation arrays: 32) | 33 | 43 | 53 | 65 |
  | 14 | 21 (sets: 19, 20) | 34 | 44 | 54 | 3, 4 |
  | 15 | 23 | 35 | 45 | 55 | 69, 70 |
  | 16 | 24 | 36 | 48 | 56 | 71, 72, 73 |
  | 17 | 25 | 37 | 49 | 57 | 74, 75 |
  | 18 | 26 | 38 | 50 | 58 | 76 |
  | 19 | 27 | 39 | 52 | 59 | 77, 78 |
  | 20 | 28, 29 (type: 12) | 40 | 28, 51 | 60 | 79, 80, 81 |
  | 21 | 30 | 41 | 29, 23 | 61 | 82 |
  | | | 42 | folded into 2, 28, 50 | 62 | 83 |
  | | | | | 63 | For later modules |
- 2026-12-04: fix round 1 after the plan review (Important I1 to I8, Minor M1 to M9; Rulings 21 to 26, recorded as
  design decision 32). Tasks changed: every task (one checkbox per task, the heading is the commit subject, numbered
  review questions, `Needs:` as numbers), and in substance 1, 2, 5 to 18, 21, 23, 24, 28, 30, 32, 33, 36, 38 to
  42, 44, 47, 49, 50, 52, 53, 55, 58, 61, 65, 66, 68, 69, 71, 72, 75 to 78, 81, 82 (Tasks 7 and 71: their decisions
  moved into design 3). The open-sea pair moves after the test
  scenes, and the batched scenes come before the GPU task that runs them; plan cut from 1,014 to 900 lines (Ruling 24).

  Task numbers, old -> new (all others keep their number):

  | Old | New |
  |---|---|
  | 13 | 17 |
  | 14 | 18 |
  | 15 | 13 |
  | 16 | 14 |
  | 17 | 15 |
  | 18 | 16 |
  | 81 | 82 |
  | 82 | 81 (the snow layer and sealed gas batched rows move to 78) |
- 2026-12-04: fix round 2 after plan review 2 (Important N1 to N3, Minor m1 to m8). Global "Errors" and "GPU": the
  failure key's first field is a `kPass<Items>` key number per item kind (design 3 `pressure_status_record.h`, below
  255), never a design step label. Tasks changed in substance: 10 (expected values), 13 (Needs 2), 15 (overflow and
  pass tests), 23, 27, 29 (key numbers), 28 (the oil drop's own grids), 32 (`BuildMixedSizeScene` takes a size and a
  height offset), 41 (the random grids' liquid), 51 and 74 (the drop grid), 75 (the 8-layer mixed-size scene), 77 (Task
  39's geometry on the tall grid), 80 (Needs 29, material boundaries batched on the GPU), 82 (Task 78's rows); wording
  in 17 and the opening sections to stay at 900 lines. No task renumbered.
