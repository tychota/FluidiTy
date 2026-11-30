# Resume card: transfer (written 2026-11-30, end of the pre-flight session)

For a fresh coordinator session. Read this, then `how-to-run-a-module.md` and `dispatch-template.md` beside it,
then the ledger `../FluidiTy-rebuild/.superpowers/sdd/2026-11-30-rebuild-04-transfer/progress.md` (its "Rulings"
part and its last lines hold every hand-back of this session).

## Where things are

- Plan: `docs/superpowers/plans/2026-11-14-rebuild-04-transfer.md`, rewritten whole (planning commit cf9519e1;
  revisions file beside it). Tasks 0 to 29, 4a, 13a; 4 folded into 3, 27 into 26; Task L1 moved to the cell-resize
  plan group. 1,080 lines (over rule 10's 900, accepted: 31 entries with fixed inputs). Coverage table at its end.
- Design 04 (and 02, 03, 07, 08, 10, 11, 12, shared-interface, changes-to-apply) settled: planning commits 27008ca4,
  9f7deb54, a98c74fb, all pushed to `rebuild-planning`.
- `rebuild` pushed at f3e1e455 (fix batch 1 landed: -Wshadow and -Wshadow-field-in-constructor, `_HAS_EXCEPTIONS=0`,
  loaded_block_origin removed, particles Minors and tests). Full gate PASS. CI for f3e1e455: read once and report.
- BASE for tasks: f3e1e455.

## Open tasks

- Task 0 (`ParticlesTry::material_count()`): CLOSED. Opus APPROVED; landed as 86d1d7b4 on rebuild (not pushed;
  the next push carries it); design 03 3.3 line in planning commit c890c8f0. Two Minors parked (docstring wording at
  particles_try.h:70-71; after-commit test could commit grouped particles). New BASE: 86d1d7b4.
- Next with no dependency: Task 1 (paper text, numerics, Opus review), Task 4a (definition, Opus review; grid
  `GridValues() = default` and public `ComputeCholeskyInverse`), Task 13a (mechanical, Sonnet review; gate runs
  `reference/` tests with subfolders). Then Task 3 (needs 1), Task 2 (needs 1), Task 5 (needs 3, 4a).
- At most two building jobs. Touches must be disjoint to run in parallel (1 and 4a, 1 and 13a are disjoint).

## Rulings of this module (details in the ledger)

1-4 (owner, round 1): border rule (refined by 9); `_HAS_EXCEPTIONS=0` + -Wshadow (done); add
`ParticlesTry::material_count()` (Task 0); keep the mass check, stage failure tests from a non-finite velocity.
5 kInternalFault in TransferError and one failure mapping. 6 transfer's own scene helpers. 7 null plate side = no
plate, null fractions = 1, "identical" = every field equal without padding. 8 wording.
9 (coordinator, refines 1): a pass writes back a particle field only if every writing stage sets it idempotently and
every border reader comes after every writer; stage table lists fields written, idempotent marks, fields read in
border; `CheckParticleWriteBack` in design 11 (parts a, b, c). 10 (narrows 4): non-finite velocity only; pass 1
checks positions finite. 11 (coordinator): stage 4's ComputeInternalForces runs on range + touching border; pass 1
stacks five layers (slab T + 10).
12-14 (owner, round 2): fill every face, `FillKind::kNoSolvedSource` (4); gate runs the Python reference; grid gets
`GridValues() = default`. 15 sizeof is the memory authority (61, 67, 115 B per face). 16 no fit cap: running Givens
QR over every source.

## Owner items open

- The session link for git notes: none recorded this session (local CLI session f42f5f69-...). Commits without a note:
  rebuild 02115830, a244c147..f3e1e455 (8), ec610d3d when landed; planning 27008ca4, 9f7deb54, a98c74fb, cf9519e1.
  Ask once; add notes with `tools/add_session_note.py` (models: claude-opus-5-5, claude-sonnet-5-5).
- Told, not asked (owner may overturn): Rulings 9, 10, 11, 15, 16; kSolidVelocity kept where a solid is at a face
  with no solved source.

## Parked for the module end (fewer than 25)

check_commit.py:75 help line 128 columns, P11-M-b (sort-pass kInternalFault needs an injected failure), P23-M4 (scene helper dedup), P20-M2 (serial id scan),
P23 GPU scene gaps, P3-M8, P3-M9, P3-n-1 (paper), P8-m2, P9-m-n3 per-material counts, cmake comment at
fluidity_targets.cmake:17 omits the Clang flag, group_particles_by_block_cpu.cc:618-633 read-after-write without an id
test. Dated records left with old figures: tradeoff-particles.md, plan-decisions.md (T + 8, 3.2 m²).

## Lessons from this session

- Every design fix round found real defects (five rounds on designs 04/10/11, three on the plan): keep the review
  bar; keep later reviews narrow to the round's changes.
- A question to the owner must state today's facts exactly: question (a) said "no stage reads a border value an
  earlier range wrote", which design 11's pass 1 contradicts (plate side write-back).
- The machine's load (CleanMyMac, sysmond) reached 600 and timed out gtest discovery: rerun when quiet, not a code
  failure. Ask the owner to quit CleanMyMac during gates.
- The machine slept once and killed an Opus review mid-way: reviews now write their file early.
- A push that only adds commits is a plain `git push`; `--force-with-lease` is refused by the harness.
- Agents with gates over ~3 minutes are moved to the background by the harness; they wait on the output file.
- Worktrees: FluidiTy-rebuild (rebuild), FluidiTy-proof (Lean, branch transfer-task-00), FluidiTy-fix (no Lean,
  branch transfer-fix-batch-1, landed; reuse with a new branch from rebuild).

## Rules that are easy to get wrong

- Public repository: no trailer, tool, model or process word in a commit message; notes only via
  `tools/add_session_note.py`; never push `refs/notes`. GPU commits end with `GPU: compiled, not run`.
- Never build or check out `main`; read it with `git show main:<path>` (Task 28 uses main's test values).
- No pull request. Read CI once per push. At most two building jobs. A fresh agent for each fix round.
- Sonnet implementers and mechanical reviews; Opus for definition, numerics, device and integration reviews.
