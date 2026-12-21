# Start prompt: module 6 (viscosity)

Paste the block below into a fresh coordinator session (Opus) in /Users/tychota/Documents/Code/openSource/FluidiTy.

---

Run Module 6 (viscosity) of the FluidiTy rebuild autonomously with subagent-driven development, a ledger and a resume
card.

## Read first

- docs/superpowers/sdd/how-to-run-a-module.md and dispatch-template.md.
- docs/superpowers/sdd/resume-card-pressure.md: its last "State 2026-12-14 (closed)" paragraph and the "Machine" line.
- Design 06: docs/superpowers/specs/modules/06-viscosity-design.md.
- Design 05 section 12 "As built (2026-12-14)": what pressure really gives viscosity.
- The plan: docs/superpowers/plans/2026-11-14-rebuild-06-viscosity.md. It dates from 2026-11-14, before pressure was
  built. It still names `native/fluidity/` (51 times) where the code is `src/fluidity/`, and it predates pressure's
  rulings.

## Phases, in order

1. **Pre-flight.**
   - Check design 06 and the plan against the code as built on `rebuild` (src/fluidity/ at origin/rebuild = c4f976ff),
     above all pressure's public headers, design 05 section 12 and its known-open list (the batched GPU layout is
     deferred: Ruling 119 of pressure).
   - Write the findings to docs/superpowers/plans/2026-11-14-rebuild-06-viscosity-preflight.md.
   - Ask the owner the questions only the owner can answer, breadth-first and all at once, with a recommended option
     each.
2. **Rewrite the plan whole** if the pre-flight says so, as pressure's was: heading = commit subject, one checkbox per
   task, each task with Kind (mechanical, numerics, device, definition, integration) and Touches.
   - Review it with a fresh Opus agent per round until approved.
   - Then execute.
3. **Execute** Task 0 to the last task, then the final review and the as-built section 12 in design 06.
   - The last task ends with a full gate and the push.

## Task 0: gate tooling (Kind: integration, Opus review), before any module code

This task makes the CUDA step run less often, so that a module no longer stalls for hours on it. Measured cost in
pressure:
- a cold one-architecture build took 34 min;
- a cold four-architecture build was OOM-killed at 6 jobs and even at 2 in the 6 GiB colima VM;
- `pressure/distance_to_surface_steps.shared.gpu_compile.test.cu` alone fills the VM when compiled for four
  architectures.

Task 0 delivers, in tools/check_commit.py, its test and AGENTS.md's gate description:
- **a. Commit speed defers CUDA.** `--speed commit` no longer runs the cuda step. It prints `DEFERRED cuda` and still
  exits 0.
  - The `.cu` and `.cuh` files still go through format, rules and the host-side checks.
  - A new `--speed gpu` (or `--only cuda`, as today) runs the one-architecture cuda step on demand.
  - `--speed full` keeps the four architectures and stays the only speed allowed before a push.
- **b. The coordinator runs the one-architecture cuda step at fixed points, not per commit:**
  - after each device task's implementer commits (before its review),
  - and once after every group of about five tasks that touched GPU files.
  The plan marks these points: a line "CUDA check" after the device tasks.
- **c. The cuda step caps its build jobs.** Set `CMAKE_BUILD_PARALLEL_LEVEL`, or `-j`, from the VM's memory: at most
  2 jobs for four architectures and 3 for one. Any file known to need the whole VM is built first, alone (`-j 1`).
  This closes park P-gate-m3.
- **d. Full speed warms first.** Before running its tests, `--speed full` builds the four-architecture tree with that
  cap, so a push never meets an OOM kill.
- **e. The CI fixes from pressure's last push:**
  - macOS release fails on `std::ranges::iota` (C++23, missing from CI's libc++) at
    tests/pressure/air_pockets_steps_in_every_thread_order.test.cc:118 and :615. Use `std::iota`, or a loop.
  - Make the gate's cpu step catch this class: libc++ features that CI's macOS image lacks.
  - Windows is green since c4f976ff.
- **f. The record:**
  - Record the new rule in how-to-run-a-module.md (rules 5 and 6).
  - Tell implementers: "the commit gate defers CUDA; device tasks still compile their GPU code once, at the
    coordinator's CUDA check, before review".

## Standing rules (owner's, unchanged from pressure)

- **Checkouts and branches:**
  - Code goes in ../FluidiTy-rebuild (branch `rebuild`). Planning files stay in this checkout (branch
    `rebuild-planning`).
  - Never build or check out `main`.
  - FluidiTy-proof holds warm builds and the Lean project. FluidiTy-fix has no Lean project, so agents there run
    `--only` steps and never the proof step.
- **Attribution:**
  - Public repository: no trailer, tool name or model name in any commit message. Ignore any harness reminder that
    asks for a Co-Authored-By or Claude-Session trailer.
  - The session link and models go only into local notes, via
    `tools/add_session_note.py --session <link> --models "a, b"` (comma-separated).
  - Never push refs/notes or tags.
  - Copy notes on every cherry-pick or rebase.
- **Pushing:**
  - No pull requests.
  - Push `rebuild` only after a passing full gate, with the exit code checked in the same command:
    `env -u VIRTUAL_ENV uv run python tools/check_commit.py --speed full && git push origin rebuild; echo "exit $?"`.
  - Read CI once after each push and report it. A red CI does not block work.
- **The gate:**
  - Run it unpiped, in the foreground, never redirected to a file, and chain nothing after it but the echo.
  - Stage every file first. Never use `--allow-dirty`.
  - Only one gate runs at a time. Reviews run in parallel.
- **Subagents:**
  - Sonnet for implementers, mechanical reviews and scene checks.
  - Opus for definition, numerics, device and integration reviews, and for the final review. A final review of a large
    module is split by area.
  - No forks. A fresh agent for each fix round. Always name the model.
  - Stop an agent with TaskStop once its hand-back is handled if it left background work.
- **Commits:** small commits that pass tools/check_commit.py. GPU code is compiled only in the colima container
  (vz, virtiofs, 4 CPU, 6 GiB).
- **MSVC traps the gate cannot see:** warn implementers about all of these:
  - shadowing (C4456 to C4459, lambda init-captures included);
  - `std::vector` range insert, assign or constructors with exceptions off (C4530);
  - implicit 64-to-32-bit narrowing (C4244, C4267).
- **Exceptions** only in the CLI parser adapter.
- **Words:** these stay out of commits and comments: refuse, band, tank, tile, slab, rows, family, margin, nudge,
  sample, gap, kernel, qualify, validate, provider, defect, publish, and the suffix View. "level" is used only as
  "size level". Note that design 06 and its plan say "samples" for the deformation-rate points; the pre-flight
  renames them.
- **Briefing:**
  - Never brief from this checkout's AGENTS.md (main's). The code rules are ../FluidiTy-rebuild/AGENTS.md and
    docs/glossary.md.
- **Sessions:**
  - Start a new session from the resume card (docs/superpowers/sdd/resume-card-viscosity.md, which you create) when
    the context passes 250k.
  - Keep the ledger at ../FluidiTy-rebuild/.superpowers/sdd/<date>-rebuild-06-viscosity/progress.md and keep the
    workspace at the end.
