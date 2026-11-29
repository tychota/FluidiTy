# Resume card: particles, building (written 2026-11-29, end of the second build session)

For a fresh coordinator session. Read this, then `how-to-run-a-module.md` and `dispatch-template.md` beside it,
then the ledger (its "Tasks" part and the "Session 1, after the resume card" lines hold every hand-back).

## Where things are

- Code: worktree `../FluidiTy-rebuild`, branch `rebuild`, upstream `origin/rebuild`. Pushed head `3abd110e`, CI green
  (all 9 jobs). Tasks 1 to 10 are on it (Tasks 11 and 12 are landed on top, not pushed: head `a0e8b06b`). The history from Task 8 on was reworded and force-pushed on 2026-11-29
  (owner's choice): hashes in the ledger before that line are the old ones (map: `old-commits.txt`,
  `new-commits.txt` in the ledger folder).
- Other worktrees: `../FluidiTy-proof` (branch `task-11`: Task 11 = `de71d45e` + fix `30a6b960`, Opus re-review
  running or done: `task-11-fix1-review.md`; its builds and Lean project are warm, use it for the next task),
  `../FluidiTy-fix` (branch `paper-commit-rule`, landed; it has no built Lean project: never run the proof step or
  the commit speed there, it compiles Mathlib from scratch). Never build or check out `main`.
- Planning: this checkout, branch `rebuild-planning`. Plan: `docs/superpowers/plans/2026-11-14-rebuild-03-particles.md`.
  Design: `docs/superpowers/specs/modules/03-particles-design.md` (briefs attach sections, never all).
- Ledger, briefs, reports, reviews (not in git): `../FluidiTy-rebuild/.superpowers/sdd/2026-11-14-rebuild-03-particles/`.
- Gate: `uv run python tools/check_commit.py --speed quick|commit|full` in the worktree. Docker (colima) runs now, so
  the cuda step runs; `--only <step>` runs one step.

## State of the tasks

| Task | State |
|---|---|
| 1 to 10 | closed, on rebuild and pushed |
| 11 try, add, group (CPU) | closed; on rebuild (`b5051f6a`, `1e0d2ad0`), not pushed |
| 12 change arrays, commit | closed; on rebuild (`1edd2510`, `a0e8b06b`), not pushed |
| 13 to 24 | open; no brief yet |

## What to do first

1. Run the full gate on rebuild (`a0e8b06b`) in `../FluidiTy-rebuild`, push `rebuild` (never refs/notes), read CI once.
2. Write the Task 13 brief (plan text, the design sections it names, Global Constraints, consumes checked against
   the code; note Ruling 13's test `CommitTry, RemovedNotGrouped_IsGroupingStale`) and dispatch it (Sonnet) in
   `../FluidiTy-proof` on a new branch from the rebuild head. Its review is Sonnet (mechanical).
3. Then Task 14 onward in plan order.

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
