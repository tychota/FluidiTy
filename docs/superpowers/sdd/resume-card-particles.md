# Resume card: particles, built (written 2026-11-29, end of the second build session)

For a fresh coordinator session. Read this, then `how-to-run-a-module.md` and `dispatch-template.md` beside it,
then the ledger (its "Tasks" part and the "Session 1, after the resume card" lines hold every hand-back).

## Where things are

- The particles module is BUILT: Tasks 1 to 24 on `rebuild`, pushed at `cd569b97` (history rewritten on 2026-11-30 at
  the owner's request to fold the comment pass into its owning commits; notes copied), CI green on all nine jobs.
- GPU code is compiled, not run: `docs/gpu-runs.md` lists the nine gpu test programs for the owner's hardware run.
- Estimate page: https://claude.ai/artifact/5jWA3R12E9aNFbaG7EZeE5.

## What is left for the particles module

1. Bring the design (03-particles-design.md) to as-built: Task 24's report (`task-24-report.md`, as-built list) plus the
   ledger's audit lines and Rulings 8 to 20; the plan's ChunkOutcome -> ChunkFate; docs/design/programme.md row 2b still
   names SplitParticle and MergeParticles.
2. Owner questions still open: (a) the batches design: state that no stage of a batched pass reads particle values of
   border blocks an earlier range of the same pass wrote (true today), with a guard test; (b) the one-line
   `_HAS_EXCEPTIONS=0` for MSVC targets without exceptions (ends C4530 for good).
3. Parked Minors are in the ledger by task (each with file:line); fold them into the next module's first fix batch.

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
- 17 (coordinator): the try keeps a per-block byte "adjusted since the last grouping"; a count pass over an
  adjusted block is kGroupingStale. 18: ids go block by block, then material inside a block. 19: across range cuts,
  arrays, ids and counts match by bytes, the result's energies within the float tolerance.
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

- MSVC C4456-C4459 (local hiding a local, parameter, member or namespace name) reached CI twice; tell every agent,
  and consider adding clang's -Wshadow checks to the gate (owner to decide).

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
