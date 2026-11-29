# Resume card: particles, building (written 2026-11-29, end of the second build session)

For a fresh coordinator session. Read this, then `how-to-run-a-module.md` and `dispatch-template.md` beside it,
then the ledger (its "Tasks" part and the "Session 1, after the resume card" lines hold every hand-back).

## Where things are

- Code: worktree `../FluidiTy-rebuild`, branch `rebuild`. Pushed `e5401a14` = Tasks 1 to 18 with all fix batches. CI
  there is red only on the three Windows jobs: MSVC C4456 in tests/particles/count_rule_against_reference.test.cc:335,
  fixed inside Task 19's commit (lands next; push after a full gate and read CI).
- `../FluidiTy-proof`, branch `task-19`: Task 19 = `e0257566` + fix 1 running (`task-19-fix1-brief.md`, Rulings 17-19);
  then Opus re-review; cherry-pick onto rebuild, copy notes.
- `../FluidiTy-fix`: free (no built Lean project: agents there run `--only` steps, never the proof step).
- Estimate page: https://claude.ai/artifact/5jWA3R12E9aNFbaG7EZeE5 (33.6% overall, 25.6% code).

## State of the tasks

| Task | State |
|---|---|
| 1 to 18 | closed, on rebuild, pushed |
| 19 merge half | `e0257566` on task-19; fix 1 running; Opus re-review next |
| 20 to 24 | open; no brief yet (20 = count on the GPU, needs 19) |

## What to do first

1. Read `task-19-fix1-report.md`; dispatch the Opus re-review; approved: cherry-pick, full gate, push, read CI
   (Windows must be green).
2. Write the Task 20 brief (GPU count pass: copy Rulings 16-19 into it) and dispatch; then Tasks 21 to 24.

## Rulings since the last card (details in the ledger)

- 11 (owner): `max_particle_count = 0` is kBadInput. m8: a limit below the current count reports the current count.
- 12 (coordinator, in Task 10): `GroupedParticles::lowest_outside_grid_id` (0 none).
- 13 (owner, option D): a try adds and removes particles only before it groups. Open-side removal moved from step
  stage 16 to stage 1 of the next step; `CommitTry` fails kGroupingStale when anything waits or a mark is set;
  `RemoveParticles` on a loaded try is kBadInput and `ReadParticleGroups` carries no mark; gas `FindMarkerChanges`
  ignores markers outside the committed grid. Designs 03, 09, 10 and plan Tasks 11, 13, 22 updated (planning commit
  796d4705); paper and its figure 24 updated (on rebuild). Decision page: https://claude.ai/artifact/TfwdH8NQavgQmwebUtasoT
- 14 (coordinator, keeps design 3.3): a read of a partly written array (grouping, CheckGrouping, a try's
  BuildFieldsToRead) copies the committed values of unwritten blocks into the try buffer without marking them; only
  CommitTry reports kArrayPartlyWritten.
- 15 (coordinator, follows design 6.3): CheckParticles, kOutsideGrid and kMovedTooFarSinceGrouped name the lowest
  failing id over all materials.
- 16 (owner): AdjustParticleCount is kGroupingStale unless grouped in this same try for this grid; cell resize
  groups before its count pass (planning f37902e9).
- 17 (coordinator): the try keeps a per-block byte "adjusted since the last grouping"; a count pass over an
  adjusted block is kGroupingStale. 18: ids go block by block, then material inside a block. 19: across range cuts,
  arrays, ids and counts match by bytes, the result's energies within the float tolerance.
- `HasField` stays in the allowed names (owner). Task 11 added `CommitTry`, `RejectTry` (design 11.6 names).
- Decided (design silent): order buffer items = max(max_particle_count + max_added_per_try, 64 x max_cell_blocks + 1);
  sum buffer items = max(max_particle_count, max_cell_blocks). Add to design 5.11 item 8 at the audit.
- Design sections to change at the as-built audit: 6.4 (1100-1101), 5.11 item 8 (copies 1 for count rule counts;
  the two item rules above; order/sum entries given_count = bytes), 5.6 (831, 834, 855-856), 5.5 line 787 ("28 pair
  products": the glossary now says "far above the rounding of the outer products and sums that form the gap"); plan
  line 271 (room 144).

## Notes for later tasks

- Task 12: a grouping writes every array in full, so it sets every block's written marks for those arrays; check
  order in CommitTry: kGroupingStale, then kArrayPartlyWritten.
- Task 16: remove grouping's kRunOnCallFailed for GPU particles (Task 11 left it).
- Task 22: it touches `remove_particles_cpu.cc` for the loaded-try kBadInput.
- kOutsideGrid names the lowest id of the first failing material (documented; owner note if it matters).

## Lessons from these sessions

- MSVC C4456-C4459 (local hiding a local, parameter, member or namespace name) reached CI twice; tell every agent,
  and consider adding clang's -Wshadow checks to the gate (owner to decide).

- MSVC (CI windows CUDA job) treats warning C4459 (a local hiding a namespace-scope name) as an error; the local gate
  does not see it: never reuse a namespace constant's name for a local.
- Build-file conflicts on cherry-pick (both CMakeLists) are routine: keep both sides.

- A source line in the paper that starts with `=`, `-`, `+` or `N.` becomes a heading or list item; every paper
  review renders the PDF and looks.
- Two agents cannot gate in one worktree; a second building job gets its own worktree and lands by cherry-pick.
- A fresh worktree's proof step compiles Mathlib from scratch (hours): reuse `../FluidiTy-proof` or the rebuild worktree.
- Padded structs (`contact::PlateSide`) must be compared by field, never memcmp: it fails on Linux only.
- The machine's load (CrowdStrike, Lean builds, colima) makes unit tests cross 200 ms; rerun when quiet.
- The harness moves a gate run over ~3 minutes to the background; agents then read its output file.
- The gate's message step checks `@{upstream}..HEAD`; without an upstream it checks HEAD only. `rebuild` now has one.

## Rules that are easy to get wrong

- The repository is public: no trailer, no tool or model name, no process word (brief, review, reviewer, fixup,
  subagent, agent) in a commit message. The session link goes only into local git notes through
  `tools/add_session_note.py`; never push `refs/notes`.
- No pull request. Read CI after each push. GPU commits end with `GPU: compiled, not run`.
- At most two building jobs. A fresh agent for each fix round.
- Sonnet for implementers and mechanical reviews; Opus for definition, numerics, device and integration reviews.
  Name the model at every dispatch.
