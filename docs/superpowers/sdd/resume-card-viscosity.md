# Resume card: viscosity (written 2026-12-21)

For a fresh coordinator session. Read this, then `how-to-run-a-module.md` and `dispatch-template.md` beside it,
then the ledger `../FluidiTy-rebuild/.superpowers/sdd/2026-12-21-rebuild-06-viscosity/progress.md` ("Rulings" and
its last lines), then `git -C ../FluidiTy-rebuild log --oneline c4f976ff..`.

## Where things are

- `rebuild`: origin at c4f976ff (pressure closed). Local commits on top: Task 0 (gate tooling) a7b8cbff, 69c080d9,
  6967caee — complete, reviewed. NOT PUSHED: push only at the module end (last task) after a full gate.
- CI of c4f976ff (run 49384854298): red on macOS release only (`std::ranges::iota`), fixed by Task 0.
- Planning (`rebuild-planning`, pushed): pre-flight (0ab39e7d), Fable cross-check (4d02380b), wall-rules
  investigation, plan + design 06 + design 08 + revisions (5e50e5e4). The plan is approved after nine review rounds:
  `docs/superpowers/plans/2026-11-14-rebuild-06-viscosity.md`, Tasks 0-43 with 14a, 900 lines; device tasks 19, 20,
  34, 35, 40; "CUDA check" lines mark where the coordinator runs `--speed gpu`.
- Workspace helpers (in the ledger's folder): `mkbrief.py N [notes]` writes task-N-brief.md (task text + Global
  Constraints); `implementer-rules.md` is the fixed rules block every implementer reads first. Reports go to
  task-N-report.md, review packages task-N-package.diff (`git log`, `--stat`, `-U10` of BASE..HEAD).

## The gate (since Task 0)

- `--speed commit` defers CUDA (`DEFERRED cuda`, exit 0). `--speed gpu` = the one-architecture cuda step; the
  coordinator runs it after each device task's implementer commits (before review) and after every ~5 GPU-touching
  tasks (the plan's "CUDA check" lines). `--speed full` (four architectures, warmed first with the job cap, heavy file
  alone) only before a push: `env -u VIRTUAL_ENV uv run python tools/check_commit.py --speed full && git push origin
  rebuild; echo "exit $?"`. The commit gate takes ~3-5 min and the harness backgrounds it; wait for the notice.
- One gate at a time. Reviews run in parallel. Pipeline task N+1's implementer while task N is in review.

## Owner decisions of this module (2026-12-21, all recommended options)

Pre-flight: Q2 own solid records; Q4 batched layout deferred (`kSolveInBatchesNotSupported`); Q5 the joint solve
writes `pressure::SolvedArrays` + an extra record; Q7 each lift its own task, a miss lands known-open.
Cross-check: O1 two parts inside viscosity/ (only the joint part includes pressure's solve headers; a rule checks
it); O2 joint solve only; O3 three lean solid records; O4 diagonal outer direction, print counts; O5 lift targets
5 / 10 / 10 %; O6 `point_weight`; O7 own batch error. Wall rules: W1 option D (exact edge rule at lattice walls only,
fitted points off the lattice behind Task 38's lift); W2 slip coefficient 0.5/sqrt(d(d+lambda)); W3 5 %; W4 fixed
off-lattice solids rejected with driven ones; W5 thin solid own exclusion; W6 exact off-lattice rule after solids.

## Rulings (details in the ledger)

1 Task 0 in parallel with the pre-flight. 2-10 pre-flight rulings (rate points, six free motions, fit reference,
kWrongGridVersion, ViscosityFailure = PressureFailure's fields, total map). 11-22 rewrite's R1-R12. 23 scene sizes
<= 60 s release CPU, design sizes to docs/gpu-runs.md. 24-36 plan-review rulings (scenes, slip boxes, held pose,
two-cell channels). 37, 44 superseded by W1. 38 +infinity slip gives no solid point. 39-43, 45-57 plan details
(snap to exact 0 in every scene with a solid plane, CheckSolidFacesClosed, EdgeRuleSceneData, solid-flow face).

## Owner items to raise at the module end

- The wall rules are new method beyond main (main has no production wall shear term).
- Task 38's lift also opens off-plane solids 1-2 cells thick (Ruling 49).
- Rulings 69, 70/75: edge rule (b) departs from main.
- Ruling 79: a fitted point with too few nearby faces fails the build; surface cells at a size change (a pour or
  splash entering new space) hit it (1.7% of fitted cells on random grids). Fallback rule or wider reach?
- Rulings 86, 88: where edge points meet fitted points (a size change) the operator does not hold a linear shear
  steady (a constant stress gives a force there); main shares it. Also open given domain sides beside a fitted point.
  The size-change linear-shear test is a pin (2e-2, interior 2.5e-3) until the owner rules.
- Ruling 90: a free solid's stretch part read at the motion before pressure (lag; spurious inertia 2 mu dt V/h^2
  per stretch point, 2 kg at 1000 Pa s). Ruling 93: a blocking material face must join wet quarters (departs from
  Ruling 69's open connection). Design D sign/name lines and the centre-of-mass condition go to as-built section 12.
- Ruling 92 (a) with 101-103: a partly blocking material face crosses its cells; a fitted cell owning any near face
  sticks to the lowest-place own near face of each axis (face centre, its own velocity). Owner may prefer the
  blocked part's centre.
- N4 (Task 27): a material surface on a size change from the fine side fails kTooFewNearbyFaces (pinned as an
  unsupported layout, rate_points.h). Options: wider fit window at a size change, a neighbour's face, or the
  edge-style stick at h/2.
- Task 31 (Ruling 112): the dragged-layer test's design size (4 cells along x) misses its 2% at the free-slip x
  ends with half-weight edge points (4.47%, ends 8.3% low); it runs at 16 cells. The same end effect appears in
  Tasks 23 and 30; Ruling 113 applies it to Task 32. Owner: accept the size, or change the scenes' ends.
- Task 30 (C1): a rate point stores the lowest-index solid with a nonzero coefficient (a +infinity side is read
  by no point); a Plan decision outside the touch list, in a shared header.
- Ruling 115 (supersedes Ruling 90's owner item): a free solid's closed pieces and a near face's blocked part are
  now columns in E (solved), not a source at the motion before pressure; the lag made the drag stop growing with mu.
  Pieces only partly covered by a free solid still lag (D5 step 2 as amended): owner item.
- Ruling 116: pressure's push on a free solid gives buoyancy (n+1)/n rho g V for a solid n cells deep (50% high at
  2 cells, 12.5% at 8); tests derive their expected values from it. Pressure is closed: owner item.
- Ruling 118: at a corner edge line where two stick solids meet, A60 stores one solid and folds the other at its
  known velocity, so the other's force there is lost (the sheared plate reads 15/16); for a free solid it lags.
- Ruling 113: free-slip x ends spoil 1D profiles within about 3 cells; several design sizes miss (Tasks 31, 32).
- Ruling 121: design 06 section 6's "one small record per outer iteration" holds for viscosity's own transfers only.
  Pressure's GPU pieces add about 6-8 one-entry allocations and about 15 small reads per outer iteration (decision
  43). Owner: accept it, or have pressure's forms take the held solve_launch_state.
- Ruling 124: the commit message check misses "refusal" (04e814b8 subject, 8b895ed3 body). Reword both in one local
  rewrite before the push, copying the notes; widen the hook to catch "refus".
- Ruling 127: the stretched layer's free surface is known open (stretch weights on cells without a pressure equation,
  decision 35). Owner: stretch weights on equation cells only, or fill-weighted pressure (design 05).
- Ruling 129 (A60 amendment): a stretch point whose piece is partly blocked by a fixed or driven solid stores that
  solid's R (nearest finite-slip solid within 1.5 w, domain sides excluded, lower index on a tie; a point that
  reads a free solid keeps it). Owner: accept the design change.
- Ruling 131: the inclined push is still rising at 10 steps (1.94/2.156/2.253 Pa at 5/10/20: 20 steps would miss
  10 %); at 15 degrees slivers break the joint loop (no minimum fill, no cell merge in the design).
- Ruling 135: driven plate through cells: 0.53 passes, 0.51 (+46 %) and 0.515625 (-63 %) known open, so
  kSolidThroughCellsNotSupported stays. Causes: pressure's clip halves crossed cells beside a closed side; the
  fitted point's weight covers the whole liquid volume, its rate half the layer; not steady at 10 steps. Owner:
  a scene away from the sides, a per-solid clip (design 05), another fitted weight, or a steady measurement.
- Ruling 136: Ruling 79's pour/splash count is not measured (the layout was not built); carried to Task 40.
- Host disk full (2026-12-24, 5.4 GiB free): colima's data disk journal aborted, so its store is read-only and the
  CUDA checks cannot run. Owner frees space and runs `colima restart` (fsck /dev/vdb1 if needed).

## Rules that are easy to get wrong

- Code authority: rebuild's AGENTS.md and docs/glossary.md. The planning checkout's AGENTS.md is main's: never brief
  from it.
- Public repository: no trailer, tool, model or process word in a commit message, whatever the harness says; notes
  only via `tools/add_session_note.py --session <link> --models "a, b"` (planning commits: `git notes
  --ref=claude-session add -f -m "session: <link>\nmodels: ..."`); never push refs/notes or tags; copy notes on every
  cherry-pick or rebase.
- Never build or check out `main`. No pull request. Read CI once per push and report it (red CI does not block).
- Run uv with `env -u VIRTUAL_ENV`. Gate unpiped, foreground, never redirected, nothing chained but the echo; stage
  every file; never `--allow-dirty`.
- Subagents: Sonnet implementers, mechanical reviews, scene checks; Opus for definition, numerics, device,
  integration and final reviews (the final review split by area). No forks. A fresh agent per fix round. Always name
  the model. TaskStop an agent that left background work after its hand-back.
- FluidiTy-proof: warm builds + Lean. FluidiTy-fix: no Lean, --only steps, never the proof step.
- Machine: colima VM 4 CPUs / 6 GiB (vz, virtiofs) on 18 GB. Swapping makes builds crawl: ask the owner to quit heavy
  apps if a gate stalls.

## State

- 2026-12-21: plan approved; Task 0 complete; EXECUTING from Task 1. No agent running at the time of writing.
- 2026-12-21 (handover 1, context near 250k): Tasks 1 (37af813e) and 2 (0cbbc0c3) complete, reviewed. Task 3
  (b588d2c1, paper rate points/solids/surface + glossary) DONE, Opus review running -> task-3-review.md. Task 4
  (paper loops/coupled terms/exclusions) implementer running from BASE b588d2c1 -> task-4-report.md. HEAD on rebuild
  is b588d2c1 or Task 4's commit; LOCAL, NOT PUSHED. Task 3 review: Needs fixes (4 I, ledger); fix round 1 by a fresh Sonnet
  AFTER Task 4 commits (same .typ), then a scoped re-review; package Task 4 (BASE
  b588d2c1) and Opus numerics review; then Tasks 5 (figures) and 6 (errors + build lines) — briefs task-5/6-brief.md
  written (`python3 mkbrief.py N` rewrites them). Dispatch prompts: "Read first implementer-rules.md, then the
  brief, BASE, model id, report path, notes"; reviews get brief + report + package + the plan's review questions.
  Parked minors so far: Task 1 step_try wording; Task 2 m1-m3 (ledger). If a finished agent leaves background
  work, TaskStop it.
- 2026-12-21 (handover 1b): Task 4 DONE_WITH_CONCERNS 2b5434f5; Opus review running -> task-4-review.md (judges its
  three own decisions, incl. the advice "lower bound" wording that may need a design change). Task 3 fix round 1
  (fresh Sonnet, FIX_BASE 2b5434f5) running -> appends "Fix round 1" to task-3-report.md; then a scoped Sonnet
  re-review of FIX_BASE..its commit (task-3-review.md findings I1-I4, M1-M4, M6, M7). Then Tasks 5 and 6.
- 2026-12-21 (handover 1c): Task 4 review: Needs fixes (4 I, ledger). ORDER: wait for Task 3 fix round 1's commit
  -> scoped Sonnet re-review of Task 3; then Task 4 fix round 1 (fresh Sonnet, all of task-4-review.md's I1-I4 and
  M1-M7, FIX_BASE = Task 3 fix commit) -> scoped re-review; then Tasks 5, 6. Ruling 58 (normalise the outer
  direction as main) goes into Task 23's brief. Design wording changes listed in the ledger for the as-built.
- 2026-12-21 (handover 1d): Task 3 fix round 1 committed ef9e9f99; scoped Sonnet re-review running ->
  task-3-rereview-1.md. Task 4 fix round 1 (fresh Sonnet, FIX_BASE ef9e9f99) running -> "Fix round 1" in
  task-4-report.md; then package FIX_BASE..its commit and a scoped re-review against task-4-review.md (I1-I4,
  M1-M7). When both are clean: ledger "Task 3/4: complete", then Tasks 5 and 6 (briefs written).
- 2026-12-21 (handover 1e): Task 3 complete (re-review approved; one minor parked). Waiting only on Task 4 fix
  round 1 (FIX_BASE ef9e9f99).
- 2026-12-21 (handover 1f): Task 4 fix round 1 committed 8b638317 (HEAD, local). Scoped Sonnet re-review running ->
  task-4-rereview-1.md. If approved: ledger "Task 4: complete (b588d2c..2b5434f + 8b63831)", then Tasks 5 and 6.
- 2026-12-21 (handover 2, final of session 1): Tasks 0-4 complete and reviewed; HEAD 8b638317 on rebuild, LOCAL, NOT
  PUSHED. No agent running. NEXT: Task 5 (figures, mechanical, Sonnet review) and Task 6 (errors + build lines,
  mechanical): briefs task-5-brief.md and task-6-brief.md exist; set BASE 8b638317. Their Touches are disjoint, but
  run them one after the other (one gate at a time); pipeline 6's implementer while 5 is in review.
- 2026-12-22 (session 2): Task 5 committed 6ff84604 (figures); Sonnet review running -> task-5-review.md. Task 6
  implementer running (BASE 6ff84604; Ruling 59 in ledger: maps as pressure's failure_mapping.h). Its shared
  header's gpu_compile test is compiled at the CUDA check after Task 10. A Task 5 fix round, if any, waits for
  Task 6's commit (one gate at a time).
- 2026-12-22 (session 2, handover 1): Task 6 complete (26e4a639). Task 5 fix round 2 c83a79a4, re-review 2 running.
  Task 7 (9486052c) Opus review Needs fixes (1 I); fix round 1 running (FIX_BASE c83a79a4) -> then a scoped
  re-review. Briefs ready: task-8 (Ruling 60, "upper bound"), task-9 (reference of the fit's candidates; creates
  fluidity_viscosity_test_support). CUDA check after Task 10 (covers 6, 7, 10 shared headers). Carried: mean-by-mass
  pin into the BuildRatePoints task (ledger, Task 7 review M4).
- 2026-12-22 (session 2, handover 2): Tasks 5, 6, 7 complete; Task 8 approved (eeefdf10) with a comment follow-up
  running (Ruling 61, FIX_BASE 9a060a8b). Task 9 committed 9a060a8b; Opus review running -> task-9-review.md.
  Task 10 brief ready (task-10-brief.md, BASE at dispatch). After Task 10: the coordinator's CUDA check
  (`--speed gpu`, covers Tasks 6, 7, 10 shared headers), then Task 10's review.
- 2026-12-22 (session 2, handover 3): Tasks 0-9 complete. Task 10 f4e594cc + CUDA fix 640b626e; CUDA check 2 PASS at
  640b626e (first CUDA check failed: nvcc #177-D on locals used only in designated initializers — warn device
  implementers). Task 10 Opus review running -> task-10-review.md. Task 11 implementer running (BASE 640b626e).
  Task 12 next (brief not yet written). implementer-rules.md now forbids piping the gate.
- 2026-12-22 (session 2, handover 4): Tasks 0-10 complete. Task 11 approved; follow-up f21dd041 in scoped re-review.
  Task 12 implementer running (BASE f21dd041; Ruling 62: the GPU stack entry waits for Task 20). Task 13 brief
  ready. Pattern this session: an Opus review that approves with untrue comments gets a small follow-up commit
  (Ruling 61) and a scoped Sonnet check.
- 2026-12-22 (session 2, handover 5): Tasks 0-11 complete. Task 12 (4ef27a8b) Needs fixes: fix round 1 running
  (FIX_BASE 15cf6206) -> scoped re-review. Task 13 (15cf6206) Sonnet review running; Ruling 64 moves the two
  FloatingCube units (~60 ms) to a functional test in Task 13's next commit. Ruling 63 carries the buffers' status
  record to a shared header, the grouped-array layout and the work arrays the design's table misses to Task 19 /
  the first task that uses each. Task 14 brief ready.
- 2026-12-22 (session 2, handover 6): Tasks 0-14 complete (12: 32e72b2f; 13: 88ed4b22; 14: 853987ec). Task 14a
  (2d46418c + fix 41103ce6) Needs fix round 2 per Rulings 69-71 (open connection = the rebuild's wet set; a
  derivative with no face pair contributes nothing, kNoFacePairForShear not returned; ties by the pair's lower face)
  — dispatch after Task 15's commit. Task 15 (stretch points) implementer running, BASE 41103ce6. Owner items at
  module end now also: Rulings 69-70 (edge rule (b) departs from main). Rulings 63-71 in the ledger.
- 2026-12-22 (session 2, handover 7): Tasks 0-15 and 14a complete (14a: ee6ed38c; 15: e7ed776a). Task 16 (611a2a26,
  fix 1 bb5c68af) in fix round 2 per Ruling 75 (an edge with a no-pair derivative makes no rate point; touches the
  build and both references; rigid rotation unit) -> then ONE scoped re-review of 611a2a26..fix-2 head. Task 17 brief
  ready (Rulings 63, 72, 74 carried). CUDA check after Task 19. Owner items now: wall rules beyond main; Task 38
  lift; Rulings 69, 70/75 (edge rule (b) departs from main). Rulings to 75 in the ledger.
- 2026-12-22 (session 2, handover 8): Tasks 0-18 complete (16: b54ee99b; 17: 1ed30d4d after 1 fix round; 18:
  ddac5061). Task 19 (rate points on GPU, first device task) implementer running, BASE ddac5061; its first commit is
  Task 18's follow-up (Ruling 80). NEXT: on its report, the coordinator's CUDA check (`--speed gpu`, unpiped; covers
  the shared steps of Tasks 15-18 and Task 17 m5), fixes as new commits of Task 19, then the Opus device review.
  Carried: Task 18 m7 (one source of "given face") to the joint-solve task; the power lost's stored partial array
  to Task 20; Ruling 79 build runs over a pour/splash step into Tasks 26 and 38. Rulings to 80 in the ledger.
- 2026-12-22 (session 2, handover 9): Tasks 0-20 complete (19: d5261fdc after 3 CUDA fixes + 1 fix round; 20:
  3269d355 after 2 CUDA fixes). Task 21 (velocity solve, CPU) implementer running, BASE 3269d355; first commit is
  Task 20's follow-up (Ruling 84). Its first commit edits a GPU test file: the next CUDA check covers it. Items for
  later briefs are in the workspace file carry-to-later-briefs.md (Tasks 23, 26, 34, 38): read it when writing those
  briefs. CUDA checks: GPU-only branches fail container clang-tidy the local gate cannot see (include-cleaner,
  swappable params, signed bitwise, unchecked optional, const, push_back in a loop); the GPU figure is 1,317,113,088
  bytes, CPU 1,287,005,696; kViscosityStackBytes 7776 (sm_120). Owner items now also Ruling 79. Rulings to 84.
- 2026-12-22 (session 2, handover 10): Tasks 0-23 complete (21: 3a15d23f; 22: 9bd521fd with Task 21's follow-up
  03ce528a; 23: 464bf4d6 after 1 fix round). HEAD 464bf4d6, LOCAL, NOT PUSHED. NEXT: Task 24 (coupled terms on a
  small dense system); its first commit fixes Task 23 re-review n2, n3, n4 (Ruling 88). OuterCountProbe: 19 outer on
  both scenes (decision 36 not hit). Agents keep piping the gate through grep: restate it in every dispatch.
  Rulings to 88.
- 2026-12-22 (session 2, handover 11): Tasks 0-23 complete. Task 24 (coupled terms dense reference) c95e92db +
  fix 1 d0b22901; fix rounds 2 and 3 BLOCKED (near face can be neither partial nor closed in a buildable 2x2x2
  scene); fix round 4 (Opus, escalation) running per Ruling 93 (reference with face 13 fully blocked, builder check
  on an open twin of the scene; full check disabled until near faces reach the rate points). After it: a scoped
  Opus re-review; round 5 is the last before the breaker. Carry file holds Task 25/27/29/34/38 items. Rulings to 93.
- 2026-12-23 (session 2, handover 12): Tasks 0-27 complete (24: 24e9e257; 25: 3ff9f02e; 26: dbd32bf6; 27:
  0e10a1c8 after 5 fix rounds, Rulings 100-104, N4 pinned as unsupported). HEAD 0e10a1c8, LOCAL, NOT PUSHED
  (origin/rebuild c4f976ff). CUDA checks to 18 pass. Task 28 (velocity solve with solids) implementer running,
  BASE 0e10a1c8; first commit Task 27 N2 + N7. Fix agents must compile viscosity/ with clang -Wshadow-all (the
  container GCC fails lambda shadowing; check 16). Carry file: Tasks 29, 34, 35, 38. Rulings to 104.
- 2026-12-23 (session 3, handover 13): Tasks 0-31 complete (28: 330ba262; 29: 23443120; 30: 99552c47 after 1
  fix round; 31: 13b741af after 1 fix round). HEAD 13b741af, LOCAL, NOT PUSHED (origin/rebuild c4f976ff). CUDA
  checks to 21 pass (21 is the group check of Tasks 26-30). Task 32 (solids in syrup, force on solids) implementer
  running, BASE 13b741af; first commit Task 31 minors. Carry file: Tasks 34, 35, 38. As-built lines grow in the
  ledger (C1 storing rule, M11 unpinnable, decay test stop rules). Rulings to 113.
- 2026-12-23 (session 3, handover 14): Tasks 0-32 complete (32: 13b741af..c9bd4e3b, including the Ruling 115
  rule change 9ab0d8e3..3a0eb5df, reviewed apart, and 1 fix round each). HEAD c9bd4e3b, LOCAL, NOT PUSHED. CUDA
  checks to 23 pass. Task 33 (errors and cancel) implementer running, BASE c9bd4e3b. Carry file: Tasks 34, 35
  (incl. the GPU failure scratch size, Ruling 117), 38. For the final review: free-solid drag magnitude is checked
  by ratios only. Rulings to 118.
- 2026-12-24 (session 3, handover 15): Tasks 0-35 reviewed. 33: c9bd4e3b..ff473f0f; 34: ff473f0f..e2a8a9ed
  (GPU joint solve, 2 fix rounds, CUDA check 26 pass, stacks measured 512); 35: e2a8a9ed..3c7ed4f5 (coupled GPU,
  three implementer parts, 1 fix round, re-review clean). Task 35 closes only after a CUDA check passes: the last,
  27, compiled part 1 on three architectures (inner stack 800 B) and then hit the full disk. HEAD 3c7ed4f5, LOCAL,
  NOT PUSHED (origin/rebuild c4f976ff). Task 36 (analytic tests, CPU) implementer running from 3c7ed4f5 (Ruling
  125). Carry file: Task 38 (Ruling 79). Rulings to 125.
- 2026-12-24 (session 3, handover 16): Tasks 0-38 reviewed. 36: 3c7ed4f5..46e23df0 (free surface known open,
  Ruling 127); 37: 46e23df0..e53871d8 (inclined lifted: 2.156 Pa, +7.8 %; A60 amendment and joint-loop sealed
  share, Rulings 129-133; 2 fix rounds); 38: e53871d8..69621952 (scene bug fixed; flag kept, Ruling 135; 3 fix
  rounds). Task 35 still waits for a CUDA check (disk full); the next must be --speed full and cover 35-38 and
  measure kRatePointStackBytes 7776 and kJointSolveStackBytes 512 (Ruling 133). HEAD 69621952, LOCAL, NOT PUSHED.
  Task 39 (round solids, below the capability check, Ruling 138) implementer running from 69621952. Module-end
  local rewrite (Ruling 124) also rewords c40ccfec's "Lift" subject and adds "GPU: compiled, not run" to 3b1b5a28.
  Rulings to 138.
- 2026-12-24 (session 3, handover 17): Tasks 0-42 reviewed, Task 43 part A committed. 39: 69621952..18122cd4
  (round solids, both force tests known open, Rulings 139-142); 40: 18122cd4..e57e37a0 (size change: fix B in
  FindFittedSolidPoint, flag kept for cause A, long channel n 32 known open; 2 fix rounds, Rulings 143-147); 41:
  2dfaaffb (11 GPU tests, NOT compiled; its Opus review waits for the CUDA check, Ruling 148); 42:
  2dfaaffb..77b115cf (comparison with main agrees, 1 fix round); 43 part A: 77b115cf..9682be66 (comments,
  known-open, no decision numbers left in code; Ruling 149 splits Task 43). HEAD 9682be66, LOCAL, NOT PUSHED.
  Final review running as 4 Opus reviewers -> $W/final-review-{operator,joint,tests-unit,tests-functional}.md.
  NEXT: one fix agent for all their findings, one scoped re-review; then design 06 section 12 (planning
  checkout); then, once the disk is freed and colima restarted, a --speed full CUDA check covering Tasks 35-43
  (fixes by agents, Task 41's Opus review, stacks repinned), the Ruling 124 local reword (also 17bf6eb2 "Lift"
  and 96c96aab "The other eleven"), the full gate and push, CI read once, owner items (add 144, 145, 147's
  length dependence). Rulings to 149.
- 2026-12-24 (session 3, handover 18): ALL TASKS AND THE FINAL REVIEW DONE except what needs the CUDA check.
  Final review (4 Opus areas) -> one fix wave 659c302c, 934c14db, d89b1af8 + residuals 1bdd366d (Ruling 150,
  151); scoped re-reviews clean. Design 06 section 12 committed in planning. HEAD 1bdd366d, LOCAL, NOT PUSHED.
  BLOCKED: host disk ~4 GiB free; colima's /var/lib/docker gives Input/output error (owner must free space and
  `colima restart`). NEXT, in order: (1) coordinator CUDA check `--speed full` (Tasks 35-43 + fix wave); fixes by
  an agent; repin kRatePointStackBytes, kJointSolveStackBytes, kVelocitySolveStackBytes, kViscousPushStackBytes;
  (2) Task 41's Opus device review (and Task 35 closes); (3) update section 12's GPU figures; (4) Ruling 124 local
  reword with notes copied (04e814b8 subject, 8b895ed3 body, c40ccfec and 17bf6eb2 "Lift", 3b1b5a28 GPU line,
  96c96aab "The other eleven", joint m10's other banned words in final-review-joint.md) and widen the hook;
  (5) full gate && push; read CI once (Windows C4127); (6) final message with every ledger "Ruling:" line and the
  owner items. Rulings to 151.
- 2026-12-25 (session 3, handover 19): MODULE PUSHED. The owner freed disk (59 GiB) and colima was restarted.
  CUDA checks 28-33: 4 GPU-test tidy errors and one naming error fixed by agents; kRatePointStackBytes 7776 ->
  10256 (the frame was 10,192-10,512 since CUDA check 24, from PointSolid in the per-point structs; the old pin
  was below the measured frame) and kViscosityPassStackBytes 0 -> 512. Task 41's Opus device review: C1 (whole-
  buffer ReadBuffer with a shorter span, so four GPU tests could not pass), I1-I3, 10 minors; 2 fix rounds, 3
  minors parked; Task 41 and Task 35 complete. Ruling 124 done: 14 messages reworded by one rebase, trees
  unchanged, notes copied; all commit ids from Task 0 on changed (old -> new map: $W/reword-map.txt; backup
  branch backup/rebuild-before-reword). Ids in this card before this line are the OLD ids. Full gate exit 0,
  pushed c4f976ff..7a97a8bc; CI run 51791208199 read once. Section 12 updated (stacks, GPU status, 2 owner items:
  stack reduction + a ptxas-against-pin gate step; the GPU push bound). NEXT: the final message only.
