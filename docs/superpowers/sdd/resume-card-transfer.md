# Resume card: transfer (written 2026-11-30, end of the pre-flight session)

For a fresh coordinator session. Read this, then `how-to-run-a-module.md` and `dispatch-template.md` beside it,
then the ledger `../FluidiTy-rebuild/.superpowers/sdd/2026-11-30-rebuild-04-transfer/progress.md` (its "Rulings"
part and its last lines hold every hand-back of this session).

## Where things are (updated 2026-11-30, late)

- Plan: `docs/superpowers/plans/2026-11-14-rebuild-04-transfer.md` (Task 6 Touches amended). Design 04 updated for
  Ruling 17 and as-built Tasks 5, 6, 13 (planning fb50436c, 07ad739b, 560b3bc4).
- `rebuild` pushed at b6e6be74 (Tasks 0, 13a, 4a, 1, 3, 2, 5, 13, 6). CI for b6e6be74: read once.
  Landed, not pushed: Task 9 (0537d5b0). BASE for new tasks: the rebuild head.
- Closed: Tasks 0, 1, 2, 3, 4a, 5, 6, 9, 13, 13a.
- Running at writing: Task 7 (FluidiTy-proof, transfer-task-07), Task 14 (FluidiTy-fix, transfer-task-14).
- Next: Task 8, 11 (need 7); 10 (7, 8); 15 (7, 8); 16 (6, 7, ...). Every transfer task adds lines to
  `transfer/CMakeLists.txt`: treated as add-only, merged at landing (rule 8 reading, told to the owner).
- Fix batch 2 (parked Minors): Task 3's failure_mapping.test.cc:211-225 (names the table), :42-175 (no per-enumerator
  static_assert), :229 (no release kNone test), material_set.test.cc:63-64 comment.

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
QR over every source. 17 (coordinator): no std::array and no runtime-indexed namespace-scope array in a shared
header read on the device; C arrays; FilledVelocitiesAtFace; kFillRadiusTries + ComputeFillRadiusInCells.

## Owner items open

- The session link for git notes: none recorded this session (local CLI session f42f5f69-...). Commits without a note:
  rebuild 02115830, a244c147..f3e1e455 (8), ec610d3d when landed; planning 27008ca4, 9f7deb54, a98c74fb, cf9519e1.
  Ask once; add notes with `tools/add_session_note.py` (models: claude-opus-5-5, claude-sonnet-5-5).
- Told, not asked (owner may overturn): Rulings 9, 10, 11, 15, 16, 17; kNoFailureKey ~0 in the status record; kSolidVelocity kept where a solid is at a face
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
