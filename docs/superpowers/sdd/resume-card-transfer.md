# Resume card: transfer (written 2026-11-30, end of the pre-flight session)

For a fresh coordinator session. Read this, then `how-to-run-a-module.md` and `dispatch-template.md` beside it,
then the ledger `../FluidiTy-rebuild/.superpowers/sdd/2026-11-30-rebuild-04-transfer/progress.md` (its "Rulings"
part and its last lines hold every hand-back of this session).

## Where things are (updated 2026-12-01, afternoon)

- Plan `docs/superpowers/plans/2026-11-14-rebuild-04-transfer.md`, as-built notes in `-revisions.md`. Design 04
  updated for Rulings 17-22 and as-built Tasks 5, 6, 13, 21, 22.
- `rebuild` pushed at 4077aefd; landed on top, not pushed: Task 23 (5bd4da97, a7ad2688). CI for 4077aefd: read once.
- Closed: Tasks 0-23 except 24, 25 (and 4, 27 folded); fix batches 1-3. Running at writing: Task 24 (FluidiTy-fix,
  GPU GridToParticles), Task 25 (FluidiTy-proof, cells on both processors). Then 26 (failure contract, material sets),
  28 (main's test values), 29 (final review), the as-built audit and fix batch 4.
- Fix batch 4 (parked): Task 22 check minors 1-6 (comments in grid_to_particles.test.cc, transfer_scenes.cc:1824,
  transfer_scenes.h:457, grid_to_particles_cpu.cc:235 NOLINT reason, a unit); Task 19's
  ObliqueSolid_OtherAxisSourcesAtFourWidths_AreUsed 50-64 ms. Task 26 gets: linear-field and angular-momentum GPU
  scenes (Task 18 m5); uncounted particles never read (Task 23 M3).
- Every transfer task adds lines to the CMakeLists files: add-only, both sides kept at landing.
- Lessons: reviews found real defects in almost every task; agents stop when the gate moves to the background (brief:
  no sleep loop) and are resumed when it ends; the coordinator fixes comment-only findings itself; a gate run must
  not overlap a cherry-pick in the clone.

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

- From the final review (open, for the step module or a transfer follow-up): M6 a GridToParticles in a solved cell
  can read `filled_from_solved` entries an earlier try wrote when this try saved with `was_solved` null (smallest fix:
  SaveGridAfterPressure with null `was_solved` writes kNoSolvedSource over the range); M7 an empty side slot
  `{0, kNoPlate}` matches a no-plate particle (fix: pass `sides_reaching` into ComputeGridAtParticle, an API change);
  M9 duplicated helpers. First-GPU-run checks: in the final review (`final-review.md`, last section).
- Too-long material mask reports its length (design silent; written down as built). GPU face-sum bound scales by
  the array maximum (accepted).
- ASK (Task 19 check I1): at a size step, step 4 of a fill misses other-axis sources design 5.4 uses (the face search
  is relative to its start; quarter starts of another level read the radius in the wrong widths). Recommendation: a
  grid face search around a given centre and size level (design 02 line), one search per other axis from the filled
  face. Alternative: record the approximation in 5.4. The case is a DISABLED test in grid_snapshot.test.cc.
- The session link for git notes: none recorded this session (local CLI session f42f5f69-...). Commits without a note:
  rebuild 02115830, a244c147..f3e1e455 (8), ec610d3d when landed; planning 27008ca4, 9f7deb54, a98c74fb, cf9519e1.
  Ask once; add notes with `tools/add_session_note.py` (models: claude-opus-5-5, claude-sonnet-5-5).
- Told, not asked (owner may overturn): Rulings 9, 10, 11, 15, 16, 17, 19, 20, 21, 22; kNoFailureKey ~0 in the status record; kSolidVelocity kept where a solid is at a face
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
