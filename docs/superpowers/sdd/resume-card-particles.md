# Resume card: particles, building (written 2026-11-29, end of the second build session)

For a fresh coordinator session. Read this, then `how-to-run-a-module.md` and `dispatch-template.md` beside it,
then the ledger (its "Tasks" part and the "Session 1, after the resume card" lines hold every hand-back).

## Where things are

- Code: worktree `../FluidiTy-rebuild`, branch `rebuild` (upstream `origin/rebuild`). Pushed `e4ff8fb3` (Tasks 1 to 17
  and fix batch 2; CI red only on cuda-compile windows: MSVC C4459, fixed in c2a2f2a1). Local head `e260ca31` = fix
  batch 3 (c2a2f2a1 Task 16 fix + C4459, e260ca31 Task 15 Minors), Opus review running: `fix-batch-3-review.md`.
- `../FluidiTy-fix`, branch `task-18`: Task 18 = `04d4b4c9` + fix running (`task-18-fix1-brief.md`, Ruling 16). This
  worktree has no built Lean project: agents there run `--only` steps, never the proof step or `--speed commit`.
- `../FluidiTy-proof`: free (last branch task-15, landed). Warm builds and Lean project.
- Planning: this checkout, branch `rebuild-planning`; ledger and reports in `../FluidiTy-rebuild/.superpowers/sdd/2026-11-14-rebuild-03-particles/`.
- Estimate page (functional analysis): https://claude.ai/artifact/5jWA3R12E9aNFbaG7EZeE5 (33.6% overall, 25.6% code).

## State of the tasks

| Task | State |
|---|---|
| 1 to 17 | closed, on rebuild (16's fix in review as fix batch 3) |
| 18 split half | `04d4b4c9` on task-18; fix 1 running (Ruling 16); then Opus re-review; lands by cherry-pick |
| 19 to 24 | open; no brief yet (Task 19 merge half needs Task 18) |

## What to do first

1. Read `fix-batch-3-review.md`; approved: run the full gate on rebuild, push, read CI (windows job must be green).
2. Read `task-18-fix1-report.md`; dispatch the Opus re-review; on approval cherry-pick both Task 18 commits onto
   rebuild (expect CMakeLists conflicts: keep both sides) and copy notes.
3. Write the Task 19 brief (merge half) and dispatch in `../FluidiTy-proof`.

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
