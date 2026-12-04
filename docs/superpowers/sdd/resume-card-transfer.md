# Resume card: transfer (written 2026-11-30, end of the pre-flight session)

For a fresh coordinator session. Read this, then `how-to-run-a-module.md` and `dispatch-template.md` beside it,
then the ledger `../FluidiTy-rebuild/.superpowers/sdd/2026-11-30-rebuild-04-transfer/progress.md` (its "Rulings"
part and its last lines hold every hand-back of this session).

## Where things are (2026-12-04: MODULE CLOSED)

- `rebuild` pushed at f2cda2be; full gate PASS; CI run 47222640970 green (9 jobs). Every task closed (0-33; 4 and 27
  folded), final review done, design 04 as built, method paper and docs/gpu-runs.md current.
- Owner round of 2026-12-02 settled: Rulings 23 (fill search around the filled face, grid
  BuildFaceSearchAroundPoint), 24 (no stale solved-only fill; side matched among recorded sides), helper fold, gtest
  listing timeout 60 s; Rulings 17-22 accepted. Session notes on every commit (local refs/notes/claude-session).
- Left for later modules: contact's third copy of ComputeAlongAxis (contact/solid_contact_steps.h); search cost at a
  missing block (up to 270 lookups); the GPU processor-check tests need a GPU machine; the first GPU run checklist is in
  docs/gpu-runs.md (transfer section).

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
header read on the device; C arrays; FilledVelocitiesAtFace; kFillRadiusTries + ComputeFillRadiusInCells (as built). 18 (owner): exact rational reference on lattice sets
(Task 14), no NumPy. 19 (coordinator): outside_solid never null (kInternalFault); a mass finite and > 0 (amended after Task 12). 20
(coordinator): momentum conservation wins over exact linear faces where mu != 0 (Task 16). 21
(coordinator): particle sums in the piece, two touching layers out; sum failures only for the range (A112 reworded). 22
(coordinator): grid quarter-width face centres public for fills.

## Owner items open

- None for transfer.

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
