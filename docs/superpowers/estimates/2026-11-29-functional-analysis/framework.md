# Functional analysis of the FluidiTy rebuild (shared framework)

Goal: estimate how much of the whole rebuild is done, by FUNCTIONAL complexity, not by task counts. Every reader
uses exactly this framework so the three parts can be added.

Sources (read only): planning checkout the planning checkout.
- Designs: docs/superpowers/specs/modules/NN-*-design.md (read your modules' designs IN FULL: they hold the
  functional content). Also foundation-rulings.md, 01b-mesh-solids-cross-module.md, literature-*.md where cited.
- Plans: docs/superpowers/plans/2026-11-1*-rebuild-*.md (read task headings, Kinds and Review lines; read bodies
  where a function's difficulty is unclear).
- Method paper (what is written so far): ../FluidiTy-rebuild/docs/method-paper/fluidity-method.typ
- Built code: ../FluidiTy-rebuild/src/fluidity/{base,contact,grid,particles}
  (particles: Tasks 1 to 13 of 24 done; Task 14 running). Nothing else is built.

## 1. Decompose each module into functions

List the module's functions (a function = one thing the module must achieve, not one C++ function; typically 5 to
20 per module). Class each with the functional basis:
- Convert (transformation: computes new values from inputs, e.g. a solve, a fit, a formula)
- Store (provision: holds state, buffers, snapshots, layouts)
- Transfer (channel: moves values between places/processors/representations, e.g. particle-to-grid, CPU-GPU copy)
- Regulate (control magnitude: limits, step sizes, sizing rules, tolerances, hysteresis)
- Signal (information: checks, failures, reports, digests, events)
- Structure (branch / connect / support: topology, indexing, grouping, ordering, the try/commit frame, glue)
Give each function its component(s): grid, particles, solver, mesh tree, buffers, scene file, add-on UI, etc.

## 2. Score each function (integers)

- C, intrinsic complexity 1-5: 1 trivial formula or copy; 3 a real algorithm with several cases; 5 a coupled
  multi-part algorithm (e.g. a coupled linear solve, a sparse mixed-size structure built in parallel).
- K, knownness 1-5 (how much is unknown): 1 textbook with a clear formula in the papers the design cites and a
  ported implementation; 3 known in the literature but its application here is new (new coupling, new
  discretisation, GPU form); 5 research: no paper gives it, behaviour must be found by experiment.
- F, failure modes 1-5: think hard about how it can fail in production and in tests: wrong bytes across CPU/GPU or
  across block cuts, instability, non-convergence, leaks through solids, mass loss, sizing that cannot be met,
  cascades (a resize that triggers another), memory exhaustion, ordering bugs. 1 failures are obvious and caught by a
  unit test; 3 subtle but bounded; 5 failures are silent, emergent, scene-dependent, or the design itself lists
  open risks. Name the main failure modes (one line each).
- P, feasibility / performance risk 1-5: 1 no risk; 3 must meet a time or memory budget or a GPU constraint; 5 may
  not be feasible as designed (register pressure, determinism without atomics, external library or Blender).
Function score S = C x (1 + (K-1)/2) x (1 + (F-1)/4) x (1 + (P-1)/4). (K weighs most: unknowns cost most.)
Module score = sum of S over its functions.

## 3. Engineering already done (design and plan), weighted by papers

For each module count the papers / external references its design cites (author-year, numbered refs, named
methods, literature-*.md sections it relies on) and how many of its sections the method paper already covers.
Engineering credit for a written design+plan = 0.15 x module score x (1 + min(papers, 10)/10). Say for each
module: design written (yes), plan written (yes), paper sections written (count or "none").

## 4. Built fraction

For each module, the fraction of its FUNCTIONS (weighted by S) that are built and tested in the rebuild tree
(check the code; particles is partial; contact, grid, foundation are done; others 0).

## Output

Write two files in docs/superpowers/estimates/2026-11-29-functional-analysis/:
- `<group>.json`: {"modules":[{"id":"02","name":"grid","functions":[{"name":...,"class":...,"components":[...],
  "C":..,"K":..,"F":..,"P":..,"S":..,"failure_modes":[...],"built":true|false}],"module_score":..,
  "papers":..,"paper_sections_written":..,"engineering_credit":..,"built_fraction":..,"hardest":"...",
  "summary":"two sentences"}]}
- `<group>.md`: a readable version (one table per module plus the failure modes), at most 250 lines.
Reply with only a 10-line summary (module scores, built fractions) — the files carry the rest.
Read-only on the repositories: write only those two files.
