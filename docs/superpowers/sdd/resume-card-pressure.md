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
- A subagent once stopped on an API access error (oauth_org_not_allowed, 403); a fresh agent finished from its tree.
- Owner questions: none open (colima and cuda-skip settled 2026-12-08).
- Machine: colima VM 8 CPUs / 8 GB on 18 GB; one CUDA gate at a time (Ruling 27); gate in FluidiTy-rebuild (warm).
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
