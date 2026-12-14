# Resume card: pressure (written 2026-12-04, pre-flight session)

For a fresh coordinator session. Read this, then `how-to-run-a-module.md` and `dispatch-template.md` beside it,
then the ledger `../FluidiTy-rebuild/.superpowers/sdd/2026-12-04-rebuild-05-pressure/progress.md` ("Rulings" and
its last lines).

## Where things are

- `rebuild`: pushed at 617d8bb1 (Ruling 8 comment fix; full gate PASS; CI run 47346784409 queued when read).
- Pre-flight: `docs/superpowers/plans/2026-11-14-rebuild-05-pressure-preflight.md` (55 findings, "rewrite whole").
- Owner decisions 1-10 settled on 2026-12-04; coordinator Rulings 11-26 from the as-built, rewrite and review reports.
- Design 05 as built (planning bbd2ddef). Plan rewritten whole (f1d61603): 84 tasks (0-83), 900 lines, heading =
  commit subject, one checkbox per task. Reviews (fresh Opus each): 1 0/8/9, 2 0/3/8, 3 0/1/3, 4 APPROVED 0/0/3; fix
  rounds 1-2 Opus, 3 Sonnet, review 4's three Minors fixed by the coordinator. Plan approved by review.
- EXECUTING (owner's go, 2026-12-04; overnight autonomy 2026-12-05). Tasks 0-55 complete or in review on rebuild,
  617d8bb1..7935703d (with inserted Tasks 48a-c, 49a, 51a, 55t, 55h, 55a, 55b and fix commits), LOCAL, NOT PUSHED (push
  at the module end, Task 83, after a full gate). Owner decisions 2026-12-08: particle curvature fixed in this module by
  the smoothed distance of task-55a-design.md (row: interior 2.5 % at 8 w, 3.5 % at 16 w, mean over all liquid cells
  2 %), mirrored across closed walls (task-55b-design.md; open grid edges not mirrored, Ruling 85); air holes closed by
  the six-neighbour rule (55h); colima now 8 CPUs / 8 GB; the gate skips cuda for commits without code (55t).
  At handover (2026-12-09, context past 250k): Tasks 0-56 and the inserted 48a-c, 49a, 51a, 55t, 55h, 55a, 55b
  complete; HEAD da14333f (Task 57, DONE_WITH_CONCERNS, gate PASS; package task-57-package.diff written). No agent
  running. Next: write task-57-review-brief.md with mkreview.sh 57 claude-opus-5-5 numerics (scope: recompute each
  spring hand value; ApplyPressure has no blob form, so the row "0.5 m/s" is checked as 1 + push / inertia: does the
  design want a blob form?; the given-blob norm keeps g r_j / D_j; the Rejects mutant) and dispatch it; pipeline Task 58
  (mkbrief.sh 58, add design rows and "Coordinator decisions"). Rulings 30-89 in the ledger. Open for the module end:
  P55b (dry sliver at depth is a free surface), P55h (wall-aware hole closing), P53-plan, P51a-plan, P49a-plan, minors.
  Owner 2026-12-10: insert Task 57h (wall-aware hole closing via ComputeIsWallAcrossFace, plus the dry-sliver
  known-open entry and test) after the Task 57 review; refresh the 'Rebuild complexity' artifact
  (claude.ai/artifact/5jWA3R12E9aNFbaG7EZeE5) with a lessons section.
  State 2026-12-12 (handover 2): Tasks 57-75 complete. HEAD a143774a (Task 76, DONE_WITH_CONCERNS, gate exit 0).
  No agent running. Next: (1) make task-76-review-brief.md with scratchpad mkreview_s.sh 76 claude-opus-5-5 numerics
  < scope76.md (scope written; if the scratchpad is gone, scope = rung 1 independent of the cut; 4+5 sweeps; scratch
  in air_pocket_keys and the in-place coarse sort vs Rulings 110, 112-113; size steps across block borders untested;
  batched room 1e-12; failures), sed BASEX=6941fd3e HEADX=a143774a, add the "read code with git show a143774a" line,
  dispatch it; in parallel dispatch Task 77 (brief ready, set BASE a143774a). Then brief 78-83 (scratchpad b7x.py
  from b69.py, decisions in d7x.md; header wording: "no endless wait loop", stage files, gate unpiped without
  --allow-dirty, hand back once; agents leave sleep timers: ps, TaskStop). Rulings 90-113 in the ledger. Module-end items: P57h (full lid = sealed blob), P59-m1/m3,
  P61-plan (push row), P62-plan ("steps 2 to 4"), P62-design (carried p0 drifts off the adiabat), P63-m1..m4 and the
  reference's 740 lines, P64-m1..m3 (PROOF_MODULES from Fluidity.lean), P66-plan (reference wording), P66-design
  (bisection -> linear scan), P66-m1/m2, P67-plan (stacked-border fixture), P67-m2 (soften a header sentence), P68-design (maxima "copies" -> "combines"), P69-design (no stored border lists), P69-m7 (scan cost), P69-time (82 s functional program), P70-m1, P70-time (debug border search), P70-design (64 B staging bound vs 80 B connections), P71-m1..m3, P72-m1..m7, P74-m1..m2, P75-m1..m2, P74-design and P75-design (Rulings 112-113 into plan-decisions "Batched solves (A15)" and the GPU batched task) (P72-m3: the pass-1 driver runs distances over all piece blocks; put it in WriteSnapshotRange Requires), task numbers left in comments, "about
  4.05 w". Agents: the harness may refuse a subagent's report Write: copy the hand-back into the file. Agents have
  piped or redirected the gate and lost the exit code: briefs say run it unpiped with `; echo "exit $?"`. Agents
  have left `while pgrep -f check_commit` loops that never end: kill them (ps), TaskStop the agent. A host sleep
  kills a running agent: resume it with SendMessage (context kept). Brief helpers: scratchpad mkreview_s.sh and
  python composition from the previous brief (header first 37 lines, plan text, design excerpts, decisions, tail
  from "## Read before you start").
  A macOS privacy prompt once made cmake hang under ~/Documents: if a gate hangs, ask the owner to clear it.
  Check the ledger's last lines and `git log` first.
  Each task: Sonnet implementer, review (Opus for numerics, device, definition, integration), fix rounds by fresh
  Sonnet, scoped re-review. Pipeline: while a task is under review the next implementer runs; one gate at a time
  (only one implementer or fixer at once); reviewers read the code with `git show <commit>:<path>`. Briefs:
  scratchpad mkbrief.sh/mkreview.sh pattern (header of task-05-brief.md, plan text verbatim, design copied,
  "Consumes, checked", "Coordinator decisions", the common Notes tail); GPU briefs copy task-36-brief.md lines 50-149.
  Rulings 30-89 in the ledger (52 rz = dot(error, z) one piece; 53 no per-rung ending-blob list; 54 the check
  computes the free-solid term; 55 test seam OnIterationDone; 56-58 GPU solve record, no reads between progress reads,
  free-solid arrays in buffers with max_free_solid_pushes; 59 crossing curvature). Earlier: (47 ComputeFlowImbalance over every face piece; 48 surface-tension-or-jump count in
  EquationArrays; 49 GPU blob means borrow no solve vector; 50/51 ladder rung storage max(2 x max_cells, bound),
  assumption stated, size_level_count set from the frame, 0 rejected). GPU code compiles in colima but never ran.
  Planning notes parked for the module end: P14-, P21-, P23-, P25-, P27-, P28-, P30-, P32-, P34-, P36-, P38-, P41-, P44-, P45-, P48-plan, P43-m2,
  P8-m2 (ledger). Finished agents may leave a background gate or sleep loop: TaskStop them.
  State 2026-12-14 (handover 3): Tasks 76-79 complete; Task 81 implemented (d031f006) and fixed (4f49256f), scoped
  Opus re-review running (task-81-rereview-brief.md); Task 80 (device, Sonnet, BASE 4f49256f) running, report
  task-80-report.md. HEAD 4f49256f, LOCAL, NOT PUSHED. Next: package and Opus device-review Task 80 (scope: batched GPU
  build _SameFields as one piece; group sums via WriteGroupPartialsOnGpu and a GPU per-group tree sum; only the staging
  slice crosses); then Task 82 (brief ready, set @BASE@; it holds forward notes from Tasks 79 and 79b), then Task 83
  (write its brief: the C++-newcomer rereads, comments only, docs/gpu-runs.md "compiled, not run"; then the
  coordinator runs the full gate with the exit code in the same command, pushes rebuild only, reads CI once).
  Rulings 114-117 in the ledger (114 CPU batched pieces on whole arrays except CheckFlowImbalance; 115 GPU run's three
  CPU arrays as kCpu estimate entries; 116 no begin-offset read back; 117 FitsOnlyInBatches 64 layers). New parks:
  P76-m1..m2, P77-m1..m2, P78b-m1..m3, P78b-time, P79-m6, P81-time (batched CPU about 50x one piece). Scratchpad
  b78.py builds a brief: `python3 b78.py N "title" plan_lo plan_hi` (task-77 header, plan lines, designN.txt, dN.md).
  State 2026-12-14 (handover 4): Tasks 0-83 complete and PUSHED (rebuild 617d8bb1..b7bb2833, full gate PASS on
  every step; CI Checks run 49327264584 queued at the read). Rulings 118-121 in the ledger (118 colima restart and
  gate change before Task 82; 119 batched GPU layout deferred except copies and FindMaterialBoundaries, other
  batched GPU passes kRunOnCallFailed; 120 Task 80's fixes folded into Task 82; 121 final review split in five Opus
  areas A-E). Gate since 48be6a89: commit speed builds CUDA for sm_86 only (preset linux-release-cuda-one-arch) and
  only when GPU-relevant files change; full speed builds four architectures. colima recreated (vz, virtiofs, 4 CPU,
  6 GiB). A cold four-architecture build is OOM-killed at 6 jobs in 6 GiB: warm it first with the gate's own
  container script and `cmake --build ... -j 2` (scratchpad warm4.sh, script piped on stdin; park P-gate-m3).
  Now: five final reviews running (final-review-brief.md, final-area-*.txt, reports final-review-A..E.md); then ONE
  fix wave over all findings (Opus or Sonnet per kind, FluidiTy-rebuild), one scoped re-review, full gate + push,
  CI read once; then planning files (design 05 Rulings 11+, Ruling 119 deferral as known open, as-built list
  task-83-asbuilt.md), "Rulings I made" list for the owner, delete the workspace.
  State 2026-12-14 (closed): MODULE 5 COMPLETE and PUSHED (rebuild 617d8bb1..c4f976ff, full gate PASS each push).
  Final review in five Opus areas (0 Critical, 21 Important, 58 Minor), one Sonnet fix wave (b7bb2833..a336600e),
  residual cleanup e476c056, Windows C4244 fix c4f976ff (CI 49327264584 at b7bb2833 was red on Windows only). Rulings
  121-125 in the ledger. Design 05 section 12 "As built (2026-12-14)" committed on rebuild-planning (dc1515e0) with
  the known-open list (Ruling 119 deferral, P-final-B7, P-final-m7, P-final-wrap, P81-time, P82-m2, P-gate-m2..m4 and
  the "can wait" parks). Workspace kept (Ruling 125). Next module: start from a new resume card; read CI of c4f976ff
  first (Windows was the only red).
- A subagent once stopped on an API access error (oauth_org_not_allowed, 403); a fresh agent finished from its tree.
- Owner questions: none open (colima and cuda-skip settled 2026-12-08).
- Machine: colima VM 4 CPUs / 6 GiB (vz, virtiofs) on 18 GB; one CUDA gate at a time (Ruling 27); gate in FluidiTy-rebuild (warm).
  Swapping made a cold build take 4.5 h: ask the owner to quit Activity Monitor and heavy apps. Finished agents
  may leave sleep loops: TaskStop them after their hand-back.

## Rulings of this module (details in the ledger)

1 kInternalFault before kOutOfMemory in PressureError. 2 validity mark on GeometrySnapshot and SolvedArrays (0 after
failure). 3 Python reference by exact fractions, stdlib only, cases in tests/pressure/data/. 4 own
fluidity_pressure_test_support (testing/pressure_scenes.*), on grid and particles support only. 5 known-open tests:
DISABLED_ + WILL_FAIL entry with a functional/unit label, docs/known-open-physics.md. 6 CurvatureSamples ->
DistancesAtCurvaturePoints { cell_index; double distance[18]; }, glossary row "curvature points" (points, not
neighbour cells). 7 blocking sets (snow, springy) pass was_solved and cell_was_solved null; design 04 wording "after
forces, CollideSolids and ApplyPressureToMaterials"; blocking-face entry value_kind == kFromParticles. 8 pressure
never calls ComputeFilledVelocity (code 617d8bb1, design 04). 9 Task 47a (guided free solids) goes to a later group
run with solids. 10 plan rewritten whole + revisions file.
11-20 (coordinator): kParticlesNotGrouped; kOutOfMemory from GPU stages; batched mark copied by WriteSnapshotRange;
base Tanh/Sinh/Cosh task; pressure_equation_types.h split; main values only from main's tests; was_solved loading
is step/batches'; stale input = kWrongStageOrder; CountBlocksInLargestLayer in pressure scenes; step_try marks.
21-24 (coordinator): rewrite's 16 decisions accepted; snow x* = -9.8100e-3 m; guided tolerance 1e-14 of the largest
entry; plan <= 900 lines. 25 failure key as transfer's ((pass << 56) | item, 56-bit item).
26 direct-solve room m * m doubles per blob, m = unknowns after grounding.

## Owner items open

- None.

## Rules that are easy to get wrong

- Code authority: rebuild's AGENTS.md and docs/glossary.md (host C++23, GPU C++20, tool versions pinned in
  pyproject.toml). The planning checkout's AGENTS.md is main's: never brief from it.
- Public repository: no trailer, tool, model or process word in a commit message, whatever the harness says; notes
  only via `tools/add_session_note.py --session <link> --models "a, b"`; never push refs/notes or tags (archive/*
  tags are local). Copy notes on every cherry-pick or rebase.
- Never build or check out `main`. No pull request. Push rebuild only after a passing full gate, exit code checked
  in the same command; read CI once per push and report it (red CI does not block).
- Run uv with `env -u VIRTUAL_ENV` (the shell exports reference/.venv). The commit gate takes over 10 minutes:
  run it in the background.
- Subagents: Sonnet implementers, mechanical reviews, scene checks; Opus for definition, numerics, device,
  integration and final reviews. No forks. A fresh agent per fix round. Always name the model.
- FluidiTy-proof: warm builds + Lean. FluidiTy-fix: no Lean, --only steps, never the proof step.
- Warn implementers: MSVC shadowing (C4456-C4459) and std::vector range insert/assign/constructors with exceptions
  off (C4530). Exceptions only in the CLI parser adapter. GPU code compiles only in the colima container.
- New session from this card when the context passes 250k.
